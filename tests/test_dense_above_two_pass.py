"""CPU unit tests for decoupled two-pass `SGLANG_SPARSE_DENSE_ABOVE_LEN` attention.

Covers:
  1. Env flag parsing (`SGLANG_SPARSE_DENSE_ABOVE_BACKEND`, `SPLITS`, `MAX_SLOTS`,
     `FA3_SPLITS`, `FA3_PACK_GQA`) and `_SglangSparseRuntimeState` buffer gating.
  2. `dense_slot_ids` assignment & overflow guard (`0`, `1`, `8`, and `20 > MAX_DENSE_SLOTS=16`
     simultaneous dense requests, plus padded `raw_len <= 0` handling and `write_fa3_cseq=True`).
  3. Exact FP32 online-softmax & bottom-right causal mask parity (`q_per_req=1` and `q_per_req=4`)
     between Pass-2 128-split `page_size=64` (scrambled physical pages + partial tail page) and
     Pass-1 legacy `_sgl_sparse_gqa_d256_splitk_kernel`.
  4. End-to-end Pass-2 + Pass-1 composition through `run_sgl_sparse_gqa_multi_q` across
     `triton_p64`, `fa3`, `auto` (with & without FA3 preconditions), `legacy`, `dense_above_len=0`,
     and `20 > MAX_DENSE_SLOTS` overflow fallback with strict zero-OOB verification.
  5. AST & math-hygiene invariants: zero `.item()` syncs, zero `fast_expf`, both production
     call sites (MTP draft + Target Verify/Decode) forwarding `fa_page_table`/`page_size`/buffers.
"""

from __future__ import annotations

import ast
import importlib
import math
from pathlib import Path
import random
import sys
import types
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

SPARSE_PY = REPO_ROOT / "sparseattn" / "decode" / "sglang_qwen38_sparse.py"


# ---------------------------------------------------------------------------
# Pure-Python Torch / Triton shims (zero-torch CPU safe)
# ---------------------------------------------------------------------------


class _FakeDType:
    def __init__(self, name: str):
        self.name = name

    def __repr__(self) -> str:
        return f"torch.{self.name}"


_DTYPES = {
    "float32": _FakeDType("float32"),
    "float16": _FakeDType("float16"),
    "bfloat16": _FakeDType("bfloat16"),
    "float8_e4m3fn": _FakeDType("float8_e4m3fn"),
    "int32": _FakeDType("int32"),
    "int64": _FakeDType("int64"),
    "bool": _FakeDType("bool"),
}


class _MiniTensor:
    def __init__(
        self,
        data: Any = None,
        *,
        shape: tuple[int, ...] | None = None,
        dtype: _FakeDType = _DTYPES["int32"],
        device: str = "cpu",
        strides: tuple[int, ...] | None = None,
    ):
        self.dtype = dtype
        self.device = device
        if data is not None:
            if isinstance(data, _MiniTensor):
                self._data = data._data
                self.shape = tuple(data.shape) if shape is None else tuple(shape)
            else:
                self._data = list(data)
                self.shape = shape if shape is not None else (len(self._data),)
        else:
            assert shape is not None
            self.shape = tuple(shape)
            n = 1
            for d in self.shape:
                n *= d
            self._data = [0] * n
        if strides is not None:
            self._strides = tuple(strides)
        else:
            st = []
            acc = 1
            for d in reversed(self.shape):
                st.append(acc)
                acc *= max(1, d)
            self._strides = tuple(reversed(st))

    @property
    def ndim(self) -> int:
        return len(self.shape)

    def stride(self, dim: int) -> int:
        return self._strides[dim]

    def to(self, dtype: _FakeDType) -> "_MiniTensor":
        if dtype in (_DTYPES["int64"], _DTYPES["int32"]):
            return _MiniTensor([int(x) for x in self._data], shape=self.shape, dtype=dtype, device=self.device)
        if dtype is _DTYPES["bool"]:
            return _MiniTensor([bool(x) for x in self._data], shape=self.shape, dtype=dtype, device=self.device)
        return _MiniTensor(list(self._data), shape=self.shape, dtype=dtype, device=self.device)

    def contiguous(self) -> "_MiniTensor":
        return self

    def view(self, *shape: int) -> "_MiniTensor":
        # Share underlying list so in-place writes to a view mutate the parent tensor.
        return _MiniTensor(self, shape=tuple(shape), dtype=self.dtype, device=self.device)

    def reshape(self, *shape: int) -> "_MiniTensor":
        if len(shape) == 1 and isinstance(shape[0], tuple):
            shape = shape[0]
        return self.view(*shape)

    def copy_(self, other: "_MiniTensor") -> "_MiniTensor":
        self._data[:] = list(other._data)
        return self

    def __getitem__(self, item: Any) -> "_MiniTensor":
        if isinstance(item, slice):
            start, stop, step = item.indices(self.shape[0])
            new_shape = (len(range(start, stop, step)),) + self.shape[1:]
            if len(self.shape) == 1:
                sub = self._data[start:stop:step]
                return _MiniTensor(sub, shape=new_shape, dtype=self.dtype, device=self.device)
            return _MiniTensor(self, shape=new_shape, dtype=self.dtype, device=self.device)
        return self

    def _binop(self, other: Any, fn, dtype: _FakeDType) -> "_MiniTensor":
        if isinstance(other, _MiniTensor):
            vals = [fn(a, b) for a, b in zip(self._data, other._data)]
        else:
            vals = [fn(a, other) for a in self._data]
        return _MiniTensor(vals, shape=self.shape, dtype=dtype, device=self.device)

    def __gt__(self, other: Any) -> "_MiniTensor":
        return self._binop(other, lambda a, b: a > b, _DTYPES["bool"])

    def __ge__(self, other: Any) -> "_MiniTensor":
        return self._binop(other, lambda a, b: a >= b, _DTYPES["bool"])

    def __lt__(self, other: Any) -> "_MiniTensor":
        return self._binop(other, lambda a, b: a < b, _DTYPES["bool"])

    def __le__(self, other: Any) -> "_MiniTensor":
        return self._binop(other, lambda a, b: a <= b, _DTYPES["bool"])

    def __and__(self, other: Any) -> "_MiniTensor":
        return self._binop(other, lambda a, b: bool(a) and bool(b), _DTYPES["bool"])

    def __or__(self, other: Any) -> "_MiniTensor":
        return self._binop(other, lambda a, b: bool(a) or bool(b), _DTYPES["bool"])

    def __sub__(self, other: Any) -> "_MiniTensor":
        return self._binop(other, lambda a, b: a - b, self.dtype)

    def tolist(self) -> list[Any]:
        return list(self._data)


class _FakeTritonKernel:
    def __init__(self, fn):
        self.fn = fn
        self.__name__ = fn.__name__
        self.calls: list[tuple[Any, tuple[Any, ...], dict[str, Any]]] = []
        self.hook = None

    def __getitem__(self, grid):
        def _launcher(*args, **kwargs):
            self.calls.append((grid, args, kwargs))
            if self.hook is not None:
                return self.hook(grid, args, kwargs)
            return None

        return _launcher


def _make_stubs() -> dict[str, types.ModuleType]:
    torch_mod = types.ModuleType("torch")
    torch_mod.Tensor = _MiniTensor
    for name, dt in _DTYPES.items():
        setattr(torch_mod, name, dt)
    torch_mod.device = lambda spec="cpu": str(spec)

    def _where(cond: _MiniTensor, x: Any, y: Any) -> _MiniTensor:
        out = []
        for i, c in enumerate(cond._data):
            xv = x._data[i] if isinstance(x, _MiniTensor) else x
            yv = y._data[i] if isinstance(y, _MiniTensor) else y
            out.append(xv if c else yv)
        out_dt = x.dtype if isinstance(x, _MiniTensor) else (y.dtype if isinstance(y, _MiniTensor) else _DTYPES["int64"])
        return _MiniTensor(out, shape=cond.shape, dtype=out_dt, device=cond.device)

    def _cumsum(x: _MiniTensor, dim: int = 0) -> _MiniTensor:
        assert dim == 0
        out = []
        acc = 0
        for v in x._data:
            acc += v
            out.append(acc)
        return _MiniTensor(out, shape=x.shape, dtype=x.dtype, device=x.device)

    torch_mod.where = _where
    torch_mod.cumsum = _cumsum
    torch_mod.empty = lambda shape, dtype=_DTYPES["float32"], device="cpu": _MiniTensor(shape=shape, dtype=dtype, device=device)
    torch_mod.zeros = lambda shape, dtype=_DTYPES["float32"], device="cpu": _MiniTensor(shape=shape, dtype=dtype, device=device)
    torch_mod.full = lambda shape, fill_value, dtype=_DTYPES["float32"], device="cpu": _MiniTensor(
        [fill_value] * math.prod(shape), shape=shape, dtype=dtype, device=device
    )
    torch_mod.tensor = lambda data, dtype=_DTYPES["int32"], device="cpu": _MiniTensor(data, dtype=dtype, device=device)
    torch_mod.cuda = types.SimpleNamespace(
        Stream=object,
        is_available=lambda: False,
        get_device_capability=lambda dev=None: (9, 0),
        current_stream=lambda dev=None: types.SimpleNamespace(cuda_stream=0),
    )
    torch_mod.load = lambda *a, **kw: {}

    nn_mod = types.ModuleType("torch.nn")
    f_mod = types.ModuleType("torch.nn.functional")
    nn_mod.functional = f_mod
    torch_mod.nn = nn_mod

    triton_mod = types.ModuleType("triton")
    triton_mod.jit = lambda fn=None, **kw: (
        _FakeTritonKernel(fn) if fn is not None else (lambda f: _FakeTritonKernel(f))
    )
    triton_mod.cdiv = lambda a, b: (a + b - 1) // b
    triton_mod.next_power_of_2 = lambda n: 1 if n <= 1 else 1 << (int(n) - 1).bit_length()
    tl_mod = types.ModuleType("triton.language")
    tl_mod.constexpr = Any
    triton_mod.language = tl_mod

    return {
        "torch": torch_mod,
        "torch.nn": nn_mod,
        "torch.nn.functional": f_mod,
        "triton": triton_mod,
        "triton.language": tl_mod,
    }


@pytest.fixture(scope="module")
def sp_mod():
    saved: dict[str, Any] = {}
    stubs = _make_stubs()
    target_names = list(stubs.keys()) + [
        "sparseattn.decode._native_fa3_gqa",
        "sparseattn.decode.sglang_qwen38_sparse",
    ]
    for name in target_names:
        saved[name] = sys.modules.get(name)
    try:
        for name, mod in stubs.items():
            sys.modules[name] = mod
        sys.modules.pop("sparseattn.decode._native_fa3_gqa", None)
        sys.modules.pop("sparseattn.decode.sglang_qwen38_sparse", None)
        mod = importlib.import_module("sparseattn.decode.sglang_qwen38_sparse")
        yield mod
    finally:
        for name, orig in saved.items():
            if orig is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = orig


# ---------------------------------------------------------------------------
# 1. Env flag parsing
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw_val", "expected"),
    [
        (None, "auto"),
        ("", "auto"),
        ("   ", "auto"),
        ("auto", "auto"),
        ("AUTO", "auto"),
        ("fa3", "fa3"),
        (" FA3 ", "fa3"),
        ("triton_p64", "triton_p64"),
        ("TRITON_P64", "triton_p64"),
        ("legacy", "legacy"),
        ("LEGACY", "legacy"),
    ],
)
def test_parse_dense_above_backend(sp_mod, monkeypatch, raw_val, expected):
    if raw_val is None:
        monkeypatch.delenv("SGLANG_SPARSE_DENSE_ABOVE_BACKEND", raising=False)
    else:
        monkeypatch.setenv("SGLANG_SPARSE_DENSE_ABOVE_BACKEND", raw_val)
    assert sp_mod._parse_sparse_dense_above_backend() == expected


def test_parse_dense_above_backend_invalid(sp_mod, monkeypatch):
    monkeypatch.setenv("SGLANG_SPARSE_DENSE_ABOVE_BACKEND", "flashinfer_bogus")
    with pytest.raises(ValueError, match="SGLANG_SPARSE_DENSE_ABOVE_BACKEND"):
        sp_mod._parse_sparse_dense_above_backend()


def test_parse_dense_above_tuning_envs(sp_mod, monkeypatch):
    monkeypatch.delenv("SGLANG_SPARSE_DENSE_ABOVE_SPLITS", raising=False)
    monkeypatch.delenv("SGLANG_SPARSE_DENSE_ABOVE_MAX_SLOTS", raising=False)
    monkeypatch.delenv("SGLANG_SPARSE_DENSE_ABOVE_FA3_SPLITS", raising=False)
    monkeypatch.delenv("SGLANG_SPARSE_DENSE_ABOVE_FA3_PACK_GQA", raising=False)

    assert sp_mod._parse_sparse_dense_above_splits() == 128
    assert sp_mod._parse_sparse_dense_above_max_slots() == 16
    assert sp_mod._parse_sparse_dense_above_fa3_splits() == 64
    assert sp_mod._parse_sparse_dense_above_fa3_pack_gqa() is None

    monkeypatch.setenv("SGLANG_SPARSE_DENSE_ABOVE_SPLITS", "96")
    assert sp_mod._parse_sparse_dense_above_splits() == 128
    monkeypatch.setenv("SGLANG_SPARSE_DENSE_ABOVE_SPLITS", "8")
    assert sp_mod._parse_sparse_dense_above_splits() == 16
    monkeypatch.setenv("SGLANG_SPARSE_DENSE_ABOVE_SPLITS", "512")
    assert sp_mod._parse_sparse_dense_above_splits() == 256

    monkeypatch.setenv("SGLANG_SPARSE_DENSE_ABOVE_MAX_SLOTS", "0")
    assert sp_mod._parse_sparse_dense_above_max_slots() == 1
    monkeypatch.setenv("SGLANG_SPARSE_DENSE_ABOVE_MAX_SLOTS", "100")
    assert sp_mod._parse_sparse_dense_above_max_slots() == 64

    monkeypatch.setenv("SGLANG_SPARSE_DENSE_ABOVE_FA3_SPLITS", "0")
    assert sp_mod._parse_sparse_dense_above_fa3_splits() == 0
    monkeypatch.setenv("SGLANG_SPARSE_DENSE_ABOVE_FA3_SPLITS", "128")
    assert sp_mod._parse_sparse_dense_above_fa3_splits() == 128

    monkeypatch.setenv("SGLANG_SPARSE_DENSE_ABOVE_FA3_PACK_GQA", "1")
    assert sp_mod._parse_sparse_dense_above_fa3_pack_gqa() is True
    monkeypatch.setenv("SGLANG_SPARSE_DENSE_ABOVE_FA3_PACK_GQA", "false")
    assert sp_mod._parse_sparse_dense_above_fa3_pack_gqa() is False
    monkeypatch.setenv("SGLANG_SPARSE_DENSE_ABOVE_FA3_PACK_GQA", "auto")
    assert sp_mod._parse_sparse_dense_above_fa3_pack_gqa() is None
    monkeypatch.setenv("SGLANG_SPARSE_DENSE_ABOVE_FA3_PACK_GQA", "invalid")
    with pytest.raises(ValueError, match="SGLANG_SPARSE_DENSE_ABOVE_FA3_PACK_GQA"):
        sp_mod._parse_sparse_dense_above_fa3_pack_gqa()


# ---------------------------------------------------------------------------
# 2. dense_slot_ids assignment & overflow guard
# ---------------------------------------------------------------------------


def test_dense_slot_ids_zero_one_eight_and_overflow(sp_mod):
    thr = 180000

    # 0 dense requests (including a padded row whose total_len >= 180000!)
    rsl_0 = _MiniTensor([1000, 50000, 179999, 0], dtype=_DTYPES["int32"])
    tl_0 = _MiniTensor([1000, 50000, 179999, 220000], dtype=_DTYPES["int32"])
    slots_0, cseq_0 = sp_mod._compute_dense_above_slots(rsl_0, tl_0, dense_above_len=thr, write_fa3_cseq=False)
    assert slots_0.tolist() == [-1, -1, -1, -1]
    assert cseq_0 is None

    slots_0_fa3, cseq_0_fa3 = sp_mod._compute_dense_above_slots(rsl_0, tl_0, dense_above_len=thr, write_fa3_cseq=True)
    assert slots_0_fa3.tolist() == [-1, -1, -1, -1]
    assert cseq_0_fa3.tolist() == [0, 0, 0, 0]

    # 1 dense request
    rsl_1 = _MiniTensor([0, 179999, 180000, 50000], dtype=_DTYPES["int32"])
    tl_1 = _MiniTensor([190000, 179999, 180000, 50000], dtype=_DTYPES["int32"])
    slots_1, _ = sp_mod._compute_dense_above_slots(rsl_1, tl_1, dense_above_len=thr, write_fa3_cseq=False)
    assert slots_1.tolist() == [-1, -1, 0, -1]

    # 8 dense requests interleaved with sparse and padded rows
    rsl_8_list = []
    tl_8_list = []
    expected_8 = []
    nxt = 0
    for i in range(16):
        if i % 2 == 0:
            rsl_8_list.append(180000 + i * 100)
            tl_8_list.append(180000 + i * 100)
            expected_8.append(nxt)
            nxt += 1
        elif i == 5:
            rsl_8_list.append(0)
            tl_8_list.append(250000)
            expected_8.append(-1)
        else:
            rsl_8_list.append(50000)
            tl_8_list.append(50000)
            expected_8.append(-1)
    slots_8, _ = sp_mod._compute_dense_above_slots(
        _MiniTensor(rsl_8_list, dtype=_DTYPES["int32"]),
        _MiniTensor(tl_8_list, dtype=_DTYPES["int32"]),
        dense_above_len=thr,
        write_fa3_cseq=False,
    )
    assert slots_8.tolist() == expected_8
    assert max(slots_8.tolist()) == 7

    # 20 > MAX_DENSE_SLOTS=16 dense requests (overflow!)
    rsl_20 = _MiniTensor([200000 + i for i in range(20)], dtype=_DTYPES["int32"])
    tl_20 = _MiniTensor([200000 + i for i in range(20)], dtype=_DTYPES["int32"])
    slots_20, _ = sp_mod._compute_dense_above_slots(rsl_20, tl_20, dense_above_len=thr, write_fa3_cseq=False)
    assert slots_20.tolist() == list(range(20))
    # Verify Pass-2 / Pass-1 partition with MAX_DENSE_SLOTS=16:
    max_slots = 16
    pass2_handled = [b for b, s in enumerate(slots_20.tolist()) if 0 <= s < max_slots]
    pass1_overflow = [b for b, s in enumerate(slots_20.tolist()) if s >= max_slots]
    assert pass2_handled == list(range(16))
    assert pass1_overflow == [16, 17, 18, 19]

    # FA3 mode has no slot-count overflow: all 20 get slot=0 and exact cseq
    slots_20_fa3, cseq_20_fa3 = sp_mod._compute_dense_above_slots(
        rsl_20, tl_20, dense_above_len=thr, write_fa3_cseq=True
    )
    assert slots_20_fa3.tolist() == [0] * 20
    assert cseq_20_fa3.tolist() == [200000 + i for i in range(20)]


# ---------------------------------------------------------------------------
# 3. Exact causal mask & 128-split FP32 online softmax parity
# ---------------------------------------------------------------------------


def _ref_single_pass_dense_splitk(
    q_rows: list[list[float]],
    k_pool: list[list[float]],
    v_pool: list[list[float]],
    rtt_row: list[int],
    total_len: int,
    q_per_req: int,
    group_size: int,
    scale: float,
    num_splits: int,
    block_n: int = 64,
) -> list[list[float]]:
    """Exact Python mirror of `_sgl_sparse_gqa_d256_splitk_kernel` (use_dense_direct=True) + merge."""
    m_rows = q_per_req * group_size
    head_dim = len(q_rows[0])
    d_chunk = (((total_len + num_splits - 1) // num_splits + block_n - 1) // block_n) * block_n
    part_m = [[-float("inf")] * m_rows for _ in range(num_splits)]
    part_l = [[0.0] * m_rows for _ in range(num_splits)]
    part_acc = [[[0.0] * head_dim for _ in range(m_rows)] for _ in range(num_splits)]

    for s in range(num_splits):
        k_start = s * d_chunk
        k_end = min(total_len, k_start + d_chunk)
        for m in range(m_rows):
            q_off = m // group_size
            row_q_pos = total_len - q_per_req + q_off
            m_i = -float("inf")
            l_i = 0.0
            acc = [0.0] * head_dim
            for start in range(k_start, k_end, block_n):
                end_blk = min(k_end, start + block_n)
                qks = []
                slots = []
                for pos in range(start, end_blk):
                    if pos <= row_q_pos:
                        sl = rtt_row[pos]
                        dot = sum(q_rows[m][d] * k_pool[sl][d] for d in range(head_dim)) * scale
                        qks.append(dot)
                        slots.append(sl)
                    else:
                        qks.append(-float("inf"))
                        slots.append(-1)
                blk_max = max(qks) if qks else -float("inf")
                m_new = max(m_i, blk_max)
                m_safe = 0.0 if m_new == -float("inf") else m_new
                alpha = 0.0 if m_i == -float("inf") else math.exp(m_i - m_safe)
                acc = [a * alpha for a in acc]
                l_i *= alpha
                for qk_val, sl in zip(qks, slots):
                    if qk_val > -float("inf"):
                        p = math.exp(qk_val - m_safe)
                        l_i += p
                        v_vec = v_pool[sl]
                        for d in range(head_dim):
                            acc[d] += p * v_vec[d]
                m_i = m_new
            part_m[s][m] = m_i
            part_l[s][m] = l_i
            part_acc[s][m] = acc

    out = []
    for m in range(m_rows):
        m_global = max(part_m[s][m] for s in range(num_splits))
        m_safe = 0.0 if m_global == -float("inf") else m_global
        l_global = 0.0
        acc = [0.0] * head_dim
        for s in range(num_splits):
            ms = part_m[s][m]
            ls = part_l[s][m]
            if ms > -float("inf") and ls > 0.0:
                f = math.exp(ms - m_safe)
                l_global += ls * f
                for d in range(head_dim):
                    acc[d] += part_acc[s][m][d] * f
        inv_l = 1.0 / (1.0 if l_global == 0.0 else l_global)
        out.append([a * inv_l for a in acc])
    return out


def _ref_pass2_p64_splitk(
    q_rows: list[list[float]],
    k_pool: list[list[float]],
    v_pool: list[list[float]],
    page_table_row: list[int],
    total_len: int,
    q_per_req: int,
    group_size: int,
    scale: float,
    dense_splits: int = 128,
    block_n: int = 64,
) -> list[list[float]]:
    """Exact Python mirror of `_sgl_dense_above_p64_splitk_kernel` + `_sgl_dense_above_merge_kernel`."""
    m_rows = q_per_req * group_size
    head_dim = len(q_rows[0])
    d_chunk = (((total_len + dense_splits - 1) // dense_splits + block_n - 1) // block_n) * block_n
    part_m = [[-float("inf")] * m_rows for _ in range(dense_splits)]
    part_l = [[0.0] * m_rows for _ in range(dense_splits)]
    part_acc = [[[0.0] * head_dim for _ in range(m_rows)] for _ in range(dense_splits)]

    for s in range(dense_splits):
        k_start = s * d_chunk
        k_end = min(total_len, k_start + d_chunk)
        if k_start >= k_end:
            continue
        for m in range(m_rows):
            q_off = m // group_size
            row_q_pos = total_len - q_per_req + q_off
            m_i = -float("inf")
            l_i = 0.0
            acc = [0.0] * head_dim
            for start in range(k_start, k_end, block_n):
                assert start % 64 == 0
                page_base_slot = page_table_row[start // 64] * 64
                end_blk = min(k_end, start + block_n)
                qks = []
                slots = []
                for r in range(end_blk - start):
                    pos = start + r
                    if pos <= row_q_pos:
                        sl = page_base_slot + r
                        dot = sum(q_rows[m][d] * k_pool[sl][d] for d in range(head_dim)) * scale
                        qks.append(dot)
                        slots.append(sl)
                    else:
                        qks.append(-float("inf"))
                        slots.append(-1)
                blk_max = max(qks) if qks else -float("inf")
                m_new = max(m_i, blk_max)
                m_safe = 0.0 if m_new == -float("inf") else m_new
                alpha = 0.0 if m_i == -float("inf") else math.exp(m_i - m_safe)
                acc = [a * alpha for a in acc]
                l_i *= alpha
                for qk_val, sl in zip(qks, slots):
                    if qk_val > -float("inf"):
                        p = math.exp(qk_val - m_safe)
                        l_i += p
                        v_vec = v_pool[sl]
                        for d in range(head_dim):
                            acc[d] += p * v_vec[d]
                m_i = m_new
            part_m[s][m] = m_i
            part_l[s][m] = l_i
            part_acc[s][m] = acc

    out = []
    for m in range(m_rows):
        m_global = max(part_m[s][m] for s in range(dense_splits))
        m_safe = 0.0 if m_global == -float("inf") else m_global
        l_global = 0.0
        acc = [0.0] * head_dim
        for s in range(dense_splits):
            ms = part_m[s][m]
            ls = part_l[s][m]
            if ms > -float("inf") and ls > 0.0:
                f = math.exp(ms - m_safe)
                l_global += ls * f
                for d in range(head_dim):
                    acc[d] += part_acc[s][m][d] * f
        inv_l = 1.0 / (1.0 if l_global == 0.0 else l_global)
        out.append([a * inv_l for a in acc])
    return out


@pytest.mark.parametrize(("q_per_req", "total_len"), [(1, 205), (4, 205), (1, 128), (4, 260), (4, 65)])
def test_causal_mask_and_128split_page64_parity(q_per_req, total_len):
    rng = random.Random(42 + q_per_req * 1000 + total_len)
    group_size = 2
    head_dim = 8
    scale = 1.0 / math.sqrt(head_dim)
    num_pages = (total_len + 63) // 64
    # Scrambled physical page IDs to catch any page_size=64 addressing bug
    phys_pages = list(range(num_pages + 3))
    rng.shuffle(phys_pages)
    page_table_row = phys_pages[:num_pages]
    pool_slots = (num_pages + 3) * 64
    rtt_row = [page_table_row[pos // 64] * 64 + (pos % 64) for pos in range(total_len)]

    q_rows = [[rng.uniform(-0.8, 0.8) for _ in range(head_dim)] for _ in range(q_per_req * group_size)]
    k_pool = [[rng.uniform(-0.8, 0.8) for _ in range(head_dim)] for _ in range(pool_slots)]
    v_pool = [[rng.uniform(-0.8, 0.8) for _ in range(head_dim)] for _ in range(pool_slots)]

    ref_legacy = _ref_single_pass_dense_splitk(
        q_rows, k_pool, v_pool, rtt_row, total_len, q_per_req, group_size, scale, num_splits=4
    )
    out_p2 = _ref_pass2_p64_splitk(
        q_rows, k_pool, v_pool, page_table_row, total_len, q_per_req, group_size, scale, dense_splits=128
    )

    max_diff = max(
        abs(ref_legacy[m][d] - out_p2[m][d])
        for m in range(q_per_req * group_size)
        for d in range(head_dim)
    )
    assert max_diff < 1e-6, f"q_per_req={q_per_req}, total_len={total_len}: max_diff={max_diff}"

    # Verify exact causal positions for q_per_req == 4: modifying future draft token pos == total_len - 1
    # MUST NOT affect q_idx in {0, 1, 2}, and MUST affect q_idx == 3.
    if q_per_req == 4:
        v_pool_mod = [list(row) for row in v_pool]
        last_slot = rtt_row[total_len - 1]
        v_pool_mod[last_slot] = [x + 10.0 for x in v_pool_mod[last_slot]]
        out_p2_mod = _ref_pass2_p64_splitk(
            q_rows, k_pool, v_pool_mod, page_table_row, total_len, q_per_req, group_size, scale, dense_splits=128
        )
        for q_idx in (0, 1, 2):
            for h in range(group_size):
                m = q_idx * group_size + h
                assert out_p2_mod[m] == out_p2[m], f"Causal leak into q_idx={q_idx}!"
        last_diff = max(
            abs(out_p2_mod[3 * group_size + h][d] - out_p2[3 * group_size + h][d])
            for h in range(group_size)
            for d in range(head_dim)
        )
        assert last_diff > 1e-3, "Last query token did not attend to final KV position!"


# ---------------------------------------------------------------------------
# 4. End-to-end Pass-2 + Pass-1 composition tests (CPU mock execution)
# ---------------------------------------------------------------------------


def _install_composition_hooks(sp_mod, *, row_tags: dict[int, str], oob_errors: list[str], out_per_req: list[str]):
    """Attach executable mock hooks mirroring exact Pass-2 and Pass-1 skip/write predicates."""

    def _p2_splitk_hook(grid, args, kwargs):
        bs_g, _, dense_splits = grid
        dense_slot_ids = args[7].tolist()
        max_slots = kwargs["MAX_DENSE_SLOTS"]
        part_out_shape = args[8].shape
        for b in range(bs_g):
            sl = dense_slot_ids[b]
            if sl < 0 or sl >= max_slots:
                continue
            if sl >= part_out_shape[0]:
                oob_errors.append(f"Pass-2 splitk OOB: slot={sl} >= part_out[0]={part_out_shape[0]}")

    def _p2_merge_hook(grid, args, kwargs):
        bs_hk, _ = grid
        hk = kwargs["HK_LOCAL"]
        bs_g = bs_hk // hk
        dense_slot_ids = args[2].tolist()
        max_slots = kwargs["MAX_DENSE_SLOTS"]
        for b in range(bs_g):
            sl = dense_slot_ids[b]
            if sl < 0 or sl >= max_slots:
                continue
            out_per_req[b] = f"pass2_triton(slot={sl})"
            row_tags[b] = "pass2_triton"

    def _p1_splitk_hook(grid, args, kwargs):
        bs_g, _, _ = grid
        rsl = args[4].tolist()
        tl = args[5].tolist()
        dense_slot_ids = args[23].tolist()
        skip = kwargs["SKIP_DENSE_ABOVE"]
        max_slots = kwargs["MAX_DENSE_SLOTS"]
        num_splits = kwargs["NUM_SPLITS"]
        dense_max = kwargs["DENSE_MAX_LEN"]
        dense_above = kwargs["DENSE_ABOVE_LEN"]
        for b in range(bs_g):
            if skip:
                sl = dense_slot_ids[b]
                if 0 <= sl < max_slots:
                    continue
            if rsl[b] <= 0 or tl[b] <= 0:
                if num_splits == 1:
                    out_per_req[b] = "zero_padded"
                    row_tags[b] = "zero_padded"
                continue
            use_dense = ((dense_max > 0) and (tl[b] <= dense_max)) or ((dense_above > 0) and (tl[b] >= dense_above))
            if num_splits == 1:
                tag = "pass1_dense_fallback" if use_dense else "pass1_sparse"
                out_per_req[b] = tag
                row_tags[b] = tag

    def _p1_merge_hook(grid, args, kwargs):
        bs_hk, _ = grid
        hk = kwargs["HK_LOCAL"]
        bs_g = bs_hk // hk
        rsl = args[2].tolist()
        dense_slot_ids = args[6].tolist()
        skip = kwargs["SKIP_DENSE_ABOVE"]
        max_slots = kwargs["MAX_DENSE_SLOTS"]
        # Read DENSE_MAX_LEN / DENSE_ABOVE_LEN / TOTAL_LENS from last splitk call
        _, sk_args, sk_kw = sp_mod._sgl_sparse_gqa_d256_splitk_kernel.calls[-1]
        tl = sk_args[5].tolist()
        dense_max = sk_kw["DENSE_MAX_LEN"]
        dense_above = sk_kw["DENSE_ABOVE_LEN"]
        for b in range(bs_g):
            if skip:
                sl = dense_slot_ids[b]
                if 0 <= sl < max_slots:
                    continue
            if rsl[b] <= 0 or tl[b] <= 0:
                out_per_req[b] = "zero_padded"
                row_tags[b] = "zero_padded"
                continue
            use_dense = ((dense_max > 0) and (tl[b] <= dense_max)) or ((dense_above > 0) and (tl[b] >= dense_above))
            tag = "pass1_dense_fallback" if use_dense else "pass1_sparse"
            out_per_req[b] = tag
            row_tags[b] = tag

    sp_mod._sgl_dense_above_p64_splitk_kernel.hook = _p2_splitk_hook
    sp_mod._sgl_dense_above_merge_kernel.hook = _p2_merge_hook
    sp_mod._sgl_sparse_gqa_d256_splitk_kernel.hook = _p1_splitk_hook
    sp_mod._sgl_sparse_gqa_merge_kernel.hook = _p1_merge_hook


def _clear_hooks_and_calls(sp_mod):
    for k in (
        sp_mod._sgl_dense_above_p64_splitk_kernel,
        sp_mod._sgl_dense_above_merge_kernel,
        sp_mod._sgl_sparse_gqa_d256_splitk_kernel,
        sp_mod._sgl_sparse_gqa_merge_kernel,
    ):
        k.hook = None
        k.calls.clear()


def _make_batch_tensors(bs: int, q_per_req: int = 4, k_eff: int = 2048, pool_slots: int = 256):
    h_local, hk_local, d = 6, 1, 256
    q_3d = _MiniTensor(shape=(bs * q_per_req, h_local, d), dtype=_DTYPES["bfloat16"])
    k_buf = _MiniTensor(shape=(pool_slots, hk_local, d), dtype=_DTYPES["bfloat16"])
    v_buf = _MiniTensor(shape=(pool_slots, hk_local, d), dtype=_DTYPES["bfloat16"])
    sel_packed = _MiniTensor(shape=(bs, hk_local, k_eff), dtype=_DTYPES["int64"])
    out_3d = _MiniTensor(shape=(bs * q_per_req, h_local, d), dtype=_DTYPES["bfloat16"])
    part_out = _MiniTensor(shape=(131072, 256), dtype=_DTYPES["float32"])
    part_ml = _MiniTensor(shape=(131072, 2), dtype=_DTYPES["float32"])
    rpi = _MiniTensor(list(range(bs)), dtype=_DTYPES["int32"])
    rtt = _MiniTensor(shape=(max(bs, 8), 262144), dtype=_DTYPES["int32"], strides=(262144, 1))
    fa_pt = _MiniTensor(shape=(bs, 4096), dtype=_DTYPES["int32"], strides=(4096, 1))
    return q_3d, k_buf, v_buf, sel_packed, out_3d, part_out, part_ml, rpi, rtt, fa_pt


def test_e2e_two_pass_triton_p64_mixed_batch(sp_mod):
    bs = 6
    q_3d, k_buf, v_buf, sel_packed, out_3d, part_out, part_ml, rpi, rtt, fa_pt = _make_batch_tensors(bs)
    rsl = _MiniTensor([0, 1024, 50000, 179999, 180000, 220000], dtype=_DTYPES["int32"])
    tl = _MiniTensor([200000, 1024, 50000, 179999, 180000, 220000], dtype=_DTYPES["int32"])

    row_tags: dict[int, str] = {}
    oob_errors: list[str] = []
    out_per_req = ["UNSET"] * bs
    _clear_hooks_and_calls(sp_mod)
    _install_composition_hooks(sp_mod, row_tags=row_tags, oob_errors=oob_errors, out_per_req=out_per_req)
    try:
        sp_mod.run_sgl_sparse_gqa_multi_q(
            q_3d, k_buf, v_buf, sel_packed, rsl, tl, out_3d, part_out, part_ml,
            q_per_req=4, scale=0.0625,
            req_pool_indices=rpi, req_to_token=rtt,
            dense_max_len=8192, dense_above_len=180000,
            native_fa3_enabled=False,
            fa_page_table=fa_pt, page_size=64,
            dense_above_backend="triton_p64",
        )
        assert oob_errors == []
        assert len(sp_mod._sgl_dense_above_p64_splitk_kernel.calls) == 1
        assert len(sp_mod._sgl_dense_above_merge_kernel.calls) == 1
        p2_grid, _, p2_kw = sp_mod._sgl_dense_above_p64_splitk_kernel.calls[-1]
        assert p2_grid == (bs, 1, 128)
        assert p2_kw["USE_PAGE64"] is True
        assert p2_kw["USE_PAGE_TABLE"] is True
        assert p2_kw["DENSE_SPLITS"] == 128

        # Verify exact per-row ownership:
        # 0: padded (rsl=0 even with tl=200K) -> zeroed by Pass 1
        # 1: short dense (1024 <= 8192) -> Pass 1 dense_direct
        # 2, 3: sparse (50000, 179999 < 180000) -> Pass 1 sparse
        # 4, 5: >=180000 -> Pass 2 triton_p64 (untouched by Pass 1!)
        assert out_per_req == [
            "zero_padded",
            "pass1_dense_fallback",
            "pass1_sparse",
            "pass1_sparse",
            "pass2_triton(slot=0)",
            "pass2_triton(slot=1)",
        ]
    finally:
        _clear_hooks_and_calls(sp_mod)


def test_e2e_two_pass_fa3_and_auto_fallback(sp_mod, monkeypatch):
    bs = 6
    q_3d, k_buf, v_buf, sel_packed, out_3d, part_out, part_ml, rpi, rtt, fa_pt = _make_batch_tensors(bs)
    rsl = _MiniTensor([0, 1024, 50000, 179999, 180000, 220000], dtype=_DTYPES["int32"])
    tl = _MiniTensor([200000, 1024, 50000, 179999, 180000, 220000], dtype=_DTYPES["int32"])

    fa3_calls = []
    out_per_req = ["UNSET"] * bs

    def _mock_fa3(q, k_cache, v_cache, *, cache_seqlens=None, page_table=None, softmax_scale=None, causal=False, num_splits=0, pack_gqa=None, out=None):
        fa3_calls.append(
            {
                "q_shape": q.shape,
                "k_shape": k_cache.shape,
                "v_shape": v_cache.shape,
                "cache_seqlens": cache_seqlens.tolist(),
                "pt_shape": page_table.shape,
                "causal": causal,
                "num_splits": num_splits,
                "pack_gqa": pack_gqa,
                "has_out": out is not None,
            }
        )
        for b, cs in enumerate(cache_seqlens.tolist()):
            if cs > 0:
                out_per_req[b] = f"pass2_fa3(len={cs})"
            else:
                out_per_req[b] = "fa3_zero_temp"
        return out

    fa3_params = frozenset(("cache_seqlens", "page_table", "softmax_scale", "causal", "num_splits", "pack_gqa", "out"))
    monkeypatch.setattr(sp_mod, "_get_native_fa3_fn", lambda: (_mock_fa3, fa3_params))

    row_tags: dict[int, str] = {}
    oob_errors: list[str] = []
    _clear_hooks_and_calls(sp_mod)
    _install_composition_hooks(sp_mod, row_tags=row_tags, oob_errors=oob_errors, out_per_req=out_per_req)
    try:
        # auto with page_size=64 + fa_page_table + mock FA3 -> picks FA3!
        sp_mod.run_sgl_sparse_gqa_multi_q(
            q_3d, k_buf, v_buf, sel_packed, rsl, tl, out_3d, part_out, part_ml,
            q_per_req=4, scale=0.0625,
            req_pool_indices=rpi, req_to_token=rtt,
            dense_max_len=0, dense_above_len=180000,
            native_fa3_enabled=False,
            fa_page_table=fa_pt, page_size=64,
            dense_above_backend="auto",
        )
        assert len(fa3_calls) == 1
        assert len(sp_mod._sgl_dense_above_p64_splitk_kernel.calls) == 0
        c = fa3_calls[0]
        assert c["q_shape"] == (6, 4, 6, 256)
        assert c["k_shape"] == (4, 64, 1, 256)
        assert c["v_shape"] == (4, 64, 1, 256)
        assert c["cache_seqlens"] == [0, 0, 0, 0, 180000, 220000]
        assert c["causal"] is True
        assert c["num_splits"] == 64
        assert c["has_out"] is True
        assert out_per_req == [
            "zero_padded",
            "pass1_sparse",
            "pass1_sparse",
            "pass1_sparse",
            "pass2_fa3(len=180000)",
            "pass2_fa3(len=220000)",
        ]

        # auto without fa_page_table -> cleanly falls back to triton_p64!
        fa3_calls.clear()
        out_per_req[:] = ["UNSET"] * bs
        sp_mod._sgl_dense_above_p64_splitk_kernel.calls.clear()
        sp_mod.run_sgl_sparse_gqa_multi_q(
            q_3d, k_buf, v_buf, sel_packed, rsl, tl, out_3d, part_out, part_ml,
            q_per_req=1, scale=0.0625,
            req_pool_indices=rpi, req_to_token=rtt,
            dense_max_len=0, dense_above_len=180000,
            native_fa3_enabled=False,
            fa_page_table=None, page_size=64,
            dense_above_backend="fa3",
        )
        assert len(fa3_calls) == 0
        assert len(sp_mod._sgl_dense_above_p64_splitk_kernel.calls) == 1
        assert out_per_req[4] == "pass2_triton(slot=0)"
        assert out_per_req[5] == "pass2_triton(slot=1)"
        assert out_per_req[0] == "zero_padded"
    finally:
        _clear_hooks_and_calls(sp_mod)


def test_e2e_overflow_20_dense_reqs_no_oob_and_legacy_fallback(sp_mod):
    bs = 22
    q_3d, k_buf, v_buf, sel_packed, out_3d, part_out, part_ml, rpi, rtt, fa_pt = _make_batch_tensors(bs)
    # Row 0: padded; Row 1: sparse; Rows 2..21: 20 simultaneous >=180K dense requests!
    rsl = _MiniTensor([0, 50000] + [185000 + i for i in range(20)], dtype=_DTYPES["int32"])
    tl = _MiniTensor([200000, 50000] + [185000 + i for i in range(20)], dtype=_DTYPES["int32"])

    row_tags: dict[int, str] = {}
    oob_errors: list[str] = []
    out_per_req = ["UNSET"] * bs
    _clear_hooks_and_calls(sp_mod)
    _install_composition_hooks(sp_mod, row_tags=row_tags, oob_errors=oob_errors, out_per_req=out_per_req)
    try:
        sp_mod.run_sgl_sparse_gqa_multi_q(
            q_3d, k_buf, v_buf, sel_packed, rsl, tl, out_3d, part_out, part_ml,
            q_per_req=4, scale=0.0625,
            req_pool_indices=rpi, req_to_token=rtt,
            dense_max_len=0, dense_above_len=180000,
            native_fa3_enabled=False,
            fa_page_table=fa_pt, page_size=64,
            dense_above_backend="triton_p64",
            dense_above_max_slots=16,
        )
        assert oob_errors == []
        assert out_per_req[0] == "zero_padded"
        assert out_per_req[1] == "pass1_sparse"
        for i in range(16):
            assert out_per_req[2 + i] == f"pass2_triton(slot={i})"
        # Overflow rows 18..21 (slots 16..19 >= MAX_DENSE_SLOTS=16) MUST be handled by Pass-1 dense fallback!
        for i in range(16, 20):
            assert out_per_req[2 + i] == "pass1_dense_fallback"
    finally:
        _clear_hooks_and_calls(sp_mod)


def test_e2e_legacy_and_disabled_zero_regression(sp_mod):
    bs = 4
    q_3d, k_buf, v_buf, sel_packed, out_3d, part_out, part_ml, rpi, rtt, fa_pt = _make_batch_tensors(bs)
    rsl = _MiniTensor([1000, 50000, 180000, 220000], dtype=_DTYPES["int32"])
    tl = _MiniTensor([1000, 50000, 180000, 220000], dtype=_DTYPES["int32"])

    _clear_hooks_and_calls(sp_mod)
    # 1. Explicit legacy mode -> Pass 2 skipped, Pass 1 SKIP_DENSE_ABOVE=False
    sp_mod.run_sgl_sparse_gqa_multi_q(
        q_3d, k_buf, v_buf, sel_packed, rsl, tl, out_3d, part_out, part_ml,
        q_per_req=4, scale=0.0625,
        req_pool_indices=rpi, req_to_token=rtt,
        dense_max_len=0, dense_above_len=180000,
        native_fa3_enabled=False,
        fa_page_table=fa_pt, page_size=64,
        dense_above_backend="legacy",
    )
    assert len(sp_mod._sgl_dense_above_p64_splitk_kernel.calls) == 0
    _, _, p1_kw = sp_mod._sgl_sparse_gqa_d256_splitk_kernel.calls[-1]
    assert p1_kw["DENSE_ABOVE_LEN"] == 180000
    assert p1_kw["SKIP_DENSE_ABOVE"] is False
    assert p1_kw["MAX_DENSE_SLOTS"] == 0

    # 2. Disabled (dense_above_len=0) -> Pass 2 skipped, SKIP_DENSE_ABOVE=False
    _clear_hooks_and_calls(sp_mod)
    sp_mod.run_sgl_sparse_gqa_multi_q(
        q_3d, k_buf, v_buf, sel_packed, rsl, tl, out_3d, part_out, part_ml,
        q_per_req=4, scale=0.0625,
        req_pool_indices=rpi, req_to_token=rtt,
        dense_max_len=0, dense_above_len=0,
        native_fa3_enabled=False,
        fa_page_table=fa_pt, page_size=64,
        dense_above_backend="auto",
    )
    assert len(sp_mod._sgl_dense_above_p64_splitk_kernel.calls) == 0
    _, _, p1_kw0 = sp_mod._sgl_sparse_gqa_d256_splitk_kernel.calls[-1]
    assert p1_kw0["DENSE_ABOVE_LEN"] == 0
    assert p1_kw0["SKIP_DENSE_ABOVE"] is False


# ---------------------------------------------------------------------------
# 5. AST, zero-sync, FP32 math hygiene, and production callsite wiring
# ---------------------------------------------------------------------------


def test_ast_zero_sync_fp32_hygiene_and_callsites():
    src = SPARSE_PY.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(SPARSE_PY))

    def _find_fn(name: str) -> ast.FunctionDef:
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name == name:
                return node
        raise AssertionError(f"Function {name!r} not found")

    # Zero `.item()` in all new runtime functions & run_sgl_sparse_gqa_multi_q
    for fname in (
        "_compute_dense_above_slots",
        "_can_use_dense_above_fa3",
        "_dispatch_dense_above_pass2",
        "run_sgl_sparse_gqa_multi_q",
    ):
        fdef = _find_fn(fname)
        for node in ast.walk(fdef):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                assert node.func.attr != "item", f"Forbidden .item() sync in {fname}"

    # Strict FP32 math hygiene in new Triton kernels: no fast_expf / fast_math calls or kwargs
    for kname in (
        "_sgl_dense_above_p64_splitk_kernel",
        "_sgl_dense_above_merge_kernel",
    ):
        fdef = _find_fn(kname)
        for node in ast.walk(fdef):
            if isinstance(node, ast.Attribute):
                assert node.attr not in ("fast_expf", "fast_dividef", "fast_math")
            if isinstance(node, ast.Call):
                for kw in node.keywords:
                    assert kw.arg != "fast_math"
        ksrc = ast.get_source_segment(src, fdef) or ""
        assert "out_dtype=tl.float32" in ksrc or "dtype=tl.float32" in ksrc

    # Both production callers of run_sgl_sparse_gqa_multi_q forward Pass-2 metadata/buffers
    self_test_line = _find_fn("_run_self_test").lineno
    calls = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "run_sgl_sparse_gqa_multi_q":
            if node.lineno < self_test_line:
                calls.append((node.lineno, {kw.arg for kw in node.keywords if kw.arg is not None}))
    assert len(calls) == 2
    for ln, kws in calls:
        for req_kw in (
            "dense_above_len",
            "fa_page_table",
            "page_size",
            "dense_above_backend",
            "dense_slot_buf",
            "dense_fa3_cseq_buf",
        ):
            assert req_kw in kws, f"run_sgl_sparse_gqa_multi_q call at line {ln} missing {req_kw}"
