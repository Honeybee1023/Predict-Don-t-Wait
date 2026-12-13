"""CPU/mock unit tests for Native SGLang FA3 Sparse-GQA & Zero-Retrain Induction Cursor wiring.

Runs cleanly in zero-torch / zero-numpy CPU environments (e.g. web-runtime pytest)
by installing a scoped pure-Python `torch` + `triton` shim that is torn down after
each test/module so sibling tests never see polluted `sys.modules`.
"""

from __future__ import annotations

import ast
import importlib
import json
import math
from pathlib import Path
import sys
import types
from typing import Any, Optional

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

SGLANG_SPARSE_PATH = REPO_ROOT / "sparseattn" / "decode" / "sglang_qwen38_sparse.py"


# ---------------------------------------------------------------------------
# Scoped pure-Python Torch + Triton shim
# ---------------------------------------------------------------------------


class _FakeDType:
    def __init__(self, name: str):
        self.name = name

    def __repr__(self) -> str:
        return f"torch.{self.name}"


class _FakeDevice:
    def __init__(self, spec: Any = "cpu"):
        if isinstance(spec, _FakeDevice):
            self.type = spec.type
            self.index = spec.index
        else:
            s = str(spec)
            if ":" in s:
                t, idx = s.split(":", 1)
                self.type = t
                self.index = int(idx)
            else:
                self.type = s
                self.index = 0 if s == "cuda" else None

    def __eq__(self, other: Any) -> bool:
        if isinstance(other, _FakeDevice):
            return self.type == other.type and self.index == other.index
        return self == _FakeDevice(other)

    def __repr__(self) -> str:
        return f"{self.type}:{self.index}" if self.index is not None else self.type


def _prod(shape: tuple[int, ...]) -> int:
    n = 1
    for s in shape:
        n *= int(s)
    return n


def _flatten(x: Any) -> list[Any]:
    if isinstance(x, list):
        out: list[Any] = []
        for item in x:
            out.extend(_flatten(item))
        return out
    return [x]


def _infer_shape(x: Any) -> tuple[int, ...]:
    if isinstance(x, list):
        if len(x) == 0:
            return (0,)
        return (len(x),) + _infer_shape(x[0])
    return ()


def _nest(flat: list[Any], shape: tuple[int, ...]) -> Any:
    if len(shape) == 0:
        return flat[0]
    if len(shape) == 1:
        return list(flat[: shape[0]])
    stride = _prod(shape[1:])
    return [_nest(flat[i * stride : (i + 1) * stride], shape[1:]) for i in range(shape[0])]


class _FakeTensor:
    _next_ptr = 0x30000000

    def __init__(
        self,
        data: list[Any],
        shape: tuple[int, ...],
        dtype: _FakeDType,
        device: _FakeDevice = _FakeDevice("cpu"),
        *,
        contig: bool = True,
        ptr: Optional[int] = None,
        storage: Optional[list[Any]] = None,
        offset: int = 0,
    ):
        self.shape = tuple(int(s) for s in shape)
        self.dtype = dtype
        self.device = _FakeDevice(device)
        self._contig = contig
        if storage is None:
            self._storage = list(data)
            self._offset = 0
            if ptr is None:
                _FakeTensor._next_ptr += 0x10000
                self._ptr = _FakeTensor._next_ptr
            else:
                self._ptr = int(ptr)
        else:
            self._storage = storage
            self._offset = int(offset)
            self._ptr = int(ptr) if ptr is not None else _FakeTensor._next_ptr

    @property
    def ndim(self) -> int:
        return len(self.shape)

    @property
    def is_cuda(self) -> bool:
        return self.device.type == "cuda"

    def numel(self) -> int:
        return _prod(self.shape)

    def is_contiguous(self) -> bool:
        return self._contig

    def contiguous(self) -> "_FakeTensor":
        if self._contig:
            return self
        return _FakeTensor(self._flat_copy(), self.shape, self.dtype, self.device, contig=True)

    def data_ptr(self) -> int:
        return self._ptr

    def stride(self, dim: Optional[int] = None) -> Any:
        strides = []
        s = 1
        for d in reversed(self.shape):
            strides.append(s)
            s *= d
        strides.reverse()
        if dim is None:
            return tuple(strides)
        return strides[dim]

    def _flat_copy(self) -> list[Any]:
        n = self.numel()
        return list(self._storage[self._offset : self._offset + n])

    def view(self, *shape: Any) -> "_FakeTensor":
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            raw = list(shape[0])
        else:
            raw = list(shape)
        total = self.numel()
        neg = [i for i, d in enumerate(raw) if int(d) == -1]
        if neg:
            known = 1
            for i, d in enumerate(raw):
                if i != neg[0]:
                    known *= int(d)
            raw[neg[0]] = total // max(1, known)
        new_shape = tuple(int(d) for d in raw)
        assert _prod(new_shape) == total, f"view mismatch {self.shape} -> {new_shape}"
        return _FakeTensor(
            [],
            new_shape,
            self.dtype,
            self.device,
            contig=self._contig,
            ptr=self._ptr,
            storage=self._storage,
            offset=self._offset,
        )

    def reshape(self, *shape: Any) -> "_FakeTensor":
        return self.view(*shape)

    def to(self, *args: Any, **kwargs: Any) -> "_FakeTensor":
        dtype = kwargs.get("dtype", self.dtype)
        device = kwargs.get("device", self.device)
        for a in args:
            if isinstance(a, _FakeDType):
                dtype = a
            elif isinstance(a, (_FakeDevice, str)):
                device = _FakeDevice(a)
        cast = self._flat_copy()
        if dtype.name in ("int32", "int64", "uint8"):
            cast = [int(v) for v in cast]
        elif dtype.name == "bool":
            cast = [bool(v) for v in cast]
        else:
            cast = [float(v) for v in cast]
        return _FakeTensor(cast, self.shape, dtype, device)

    def long(self) -> "_FakeTensor":
        return self.to(_FAKE_DTYPE_I64)

    def float(self) -> "_FakeTensor":
        return self.to(_FAKE_DTYPE_F32)

    def clamp(self, min_v: Any = None, max_v: Any = None) -> "_FakeTensor":
        out = []
        for v in self._flat_copy():
            if min_v is not None and v < min_v:
                v = min_v
            if max_v is not None and v > max_v:
                v = max_v
            out.append(v)
        return _FakeTensor(out, self.shape, self.dtype, self.device)

    def index_fill_(self, dim: int, index: "_FakeTensor", value: Any) -> "_FakeTensor":
        assert dim == 0 and self.ndim == 1
        idxs = [int(i) for i in index._flat_copy()]
        for idx in idxs:
            self._storage[self._offset + idx] = value
        return self

    def copy_(self, src: "_FakeTensor") -> "_FakeTensor":
        src_vals = src._flat_copy()
        n = self.numel()
        assert len(src_vals) == n, f"copy_ size mismatch {len(src_vals)} != {n}"
        for i in range(n):
            v = src_vals[i]
            if self.dtype.name in ("int32", "int64", "uint8"):
                v = int(v)
            else:
                v = float(v)
            self._storage[self._offset + i] = v
        return self

    def fill_(self, val: Any) -> "_FakeTensor":
        n = self.numel()
        for i in range(n):
            self._storage[self._offset + i] = val
        return self

    def tolist(self) -> Any:
        return _nest(self._flat_copy(), self.shape)

    def __getitem__(self, key: Any) -> "_FakeTensor":
        if isinstance(key, _FakeTensor) and key.dtype.name == "bool":
            mask = key._flat_copy()
            vals = self._flat_copy()
            picked = [v for v, m in zip(vals, mask) if m]
            return _FakeTensor(picked, (len(picked),), self.dtype, self.device)
        if isinstance(key, int):
            idx = key if key >= 0 else self.shape[0] + key
            sub_stride = _prod(self.shape[1:])
            return _FakeTensor(
                [],
                self.shape[1:],
                self.dtype,
                self.device,
                contig=self._contig,
                ptr=self._ptr + idx * sub_stride * 4,
                storage=self._storage,
                offset=self._offset + idx * sub_stride,
            )
        if isinstance(key, slice):
            start, stop, step = key.indices(self.shape[0])
            assert step == 1
            sub_stride = _prod(self.shape[1:])
            new_shape = (max(0, stop - start),) + self.shape[1:]
            return _FakeTensor(
                [],
                new_shape,
                self.dtype,
                self.device,
                contig=self._contig,
                ptr=self._ptr + start * sub_stride * 4,
                storage=self._storage,
                offset=self._offset + start * sub_stride,
            )
        if isinstance(key, tuple) and len(key) == 2 and self.ndim == 2:
            r_key, c_key = key
            assert isinstance(r_key, slice) and isinstance(c_key, slice)
            r0, r1, rs = r_key.indices(self.shape[0])
            c0, c1, cs = c_key.indices(self.shape[1])
            assert rs == 1 and cs == 1
            cols = self.shape[1]
            if c0 == 0 and c1 == cols:
                return _FakeTensor(
                    [],
                    (max(0, r1 - r0), cols),
                    self.dtype,
                    self.device,
                    contig=True,
                    ptr=self._ptr + r0 * cols * 4,
                    storage=self._storage,
                    offset=self._offset + r0 * cols,
                )
            # Sub-column slice: return backing view only if contiguous, else copy
            rows = []
            for r in range(r0, r1):
                base = self._offset + r * cols
                rows.extend(self._storage[base + c0 : base + c1])
            return _FakeTensor(rows, (max(0, r1 - r0), max(0, c1 - c0)), self.dtype, self.device)
        raise NotImplementedError(f"Unsupported index {key!r} on shape {self.shape}")

    def _binop(self, other: Any, fn: Any, out_dtype: Optional[_FakeDType] = None) -> "_FakeTensor":
        a = self._flat_copy()
        if isinstance(other, _FakeTensor):
            b = other._flat_copy()
            vals = [fn(x, y) for x, y in zip(a, b)]
        else:
            vals = [fn(x, other) for x in a]
        return _FakeTensor(vals, self.shape, out_dtype or self.dtype, self.device)

    def __gt__(self, other: Any) -> "_FakeTensor":
        return self._binop(other, lambda x, y: x > y, _FAKE_DTYPE_BOOL)

    def __ge__(self, other: Any) -> "_FakeTensor":
        return self._binop(other, lambda x, y: x >= y, _FAKE_DTYPE_BOOL)

    def __lt__(self, other: Any) -> "_FakeTensor":
        return self._binop(other, lambda x, y: x < y, _FAKE_DTYPE_BOOL)

    def __le__(self, other: Any) -> "_FakeTensor":
        return self._binop(other, lambda x, y: x <= y, _FAKE_DTYPE_BOOL)

    def __and__(self, other: Any) -> "_FakeTensor":
        return self._binop(other, lambda x, y: bool(x) and bool(y), _FAKE_DTYPE_BOOL)

    def __add__(self, other: Any) -> "_FakeTensor":
        return self._binop(other, lambda x, y: x + y)

    def __sub__(self, other: Any) -> "_FakeTensor":
        return self._binop(other, lambda x, y: x - y)


_FAKE_DTYPE_F32 = _FakeDType("float32")
_FAKE_DTYPE_F16 = _FakeDType("float16")
_FAKE_DTYPE_BF16 = _FakeDType("bfloat16")
_FAKE_DTYPE_FP8 = _FakeDType("float8_e4m3fn")
_FAKE_DTYPE_I32 = _FakeDType("int32")
_FAKE_DTYPE_I64 = _FakeDType("int64")
_FAKE_DTYPE_U8 = _FakeDType("uint8")
_FAKE_DTYPE_BOOL = _FakeDType("bool")


def _build_fake_torch_and_triton():
    torch_mod = types.ModuleType("torch")
    torch_mod.Tensor = _FakeTensor
    torch_mod.float32 = _FAKE_DTYPE_F32
    torch_mod.float16 = _FAKE_DTYPE_F16
    torch_mod.bfloat16 = _FAKE_DTYPE_BF16
    torch_mod.float8_e4m3fn = _FAKE_DTYPE_FP8
    torch_mod.int32 = _FAKE_DTYPE_I32
    torch_mod.int64 = _FAKE_DTYPE_I64
    torch_mod.uint8 = _FAKE_DTYPE_U8
    torch_mod.bool = _FAKE_DTYPE_BOOL
    torch_mod.device = _FakeDevice

    def _norm_shape(shape: Any) -> tuple[int, ...]:
        if isinstance(shape, int):
            return (shape,)
        return tuple(int(s) for s in shape)

    def _empty(shape: Any, *, dtype: _FakeDType = _FAKE_DTYPE_F32, device: Any = "cpu") -> _FakeTensor:
        sh = _norm_shape(shape)
        fill = 0 if dtype.name in ("int32", "int64", "uint8") else 0.0
        return _FakeTensor([fill] * _prod(sh), sh, dtype, _FakeDevice(device))

    def _zeros(shape: Any, *, dtype: _FakeDType = _FAKE_DTYPE_F32, device: Any = "cpu") -> _FakeTensor:
        return _empty(shape, dtype=dtype, device=device)

    def _ones(shape: Any, *, dtype: _FakeDType = _FAKE_DTYPE_F32, device: Any = "cpu") -> _FakeTensor:
        sh = _norm_shape(shape)
        fill = 1 if dtype.name in ("int32", "int64", "uint8") else 1.0
        return _FakeTensor([fill] * _prod(sh), sh, dtype, _FakeDevice(device))

    def _full(shape: Any, fill_value: Any, *, dtype: _FakeDType = _FAKE_DTYPE_F32, device: Any = "cpu") -> _FakeTensor:
        sh = _norm_shape(shape)
        v = int(fill_value) if dtype.name in ("int32", "int64", "uint8") else float(fill_value)
        return _FakeTensor([v] * _prod(sh), sh, dtype, _FakeDevice(device))

    def _tensor(data: Any, *, dtype: Optional[_FakeDType] = None, device: Any = "cpu") -> _FakeTensor:
        sh = _infer_shape(data)
        flat = _flatten(data)
        if dtype is None:
            dtype = _FAKE_DTYPE_I64 if (flat and isinstance(flat[0], int)) else _FAKE_DTYPE_F32
        if dtype.name in ("int32", "int64", "uint8"):
            flat = [int(v) for v in flat]
        elif dtype.name == "bool":
            flat = [bool(v) for v in flat]
        else:
            flat = [float(v) for v in flat]
        return _FakeTensor(flat, sh, dtype, _FakeDevice(device))

    def _where(cond: _FakeTensor, x: Any, y: Any) -> _FakeTensor:
        c_vals = cond._flat_copy()
        x_vals = x._flat_copy() if isinstance(x, _FakeTensor) else [x] * len(c_vals)
        y_vals = y._flat_copy() if isinstance(y, _FakeTensor) else [y] * len(c_vals)
        out = [xv if cv else yv for cv, xv, yv in zip(c_vals, x_vals, y_vals)]
        dt = x.dtype if isinstance(x, _FakeTensor) else (y.dtype if isinstance(y, _FakeTensor) else _FAKE_DTYPE_I64)
        return _FakeTensor(out, cond.shape, dt, cond.device)

    def _zeros_like(t: _FakeTensor) -> _FakeTensor:
        return _zeros(t.shape, dtype=t.dtype, device=t.device)

    def _empty_like(t: _FakeTensor) -> _FakeTensor:
        return _empty(t.shape, dtype=t.dtype, device=t.device)

    def _cumsum(t: _FakeTensor, dim: int = 0, dtype: Optional[_FakeDType] = None) -> _FakeTensor:
        vals = t._flat_copy()
        acc = 0
        out = []
        for v in vals:
            acc += int(v)
            out.append(acc)
        return _FakeTensor(out, t.shape, dtype or t.dtype, t.device)

    torch_mod.empty = _empty
    torch_mod.zeros = _zeros
    torch_mod.ones = _ones
    torch_mod.full = _full
    torch_mod.tensor = _tensor
    torch_mod.where = _where
    torch_mod.zeros_like = _zeros_like
    torch_mod.empty_like = _empty_like
    torch_mod.cumsum = _cumsum

    class _FakeStream:
        def __init__(self, device: Any = "cpu", priority: int = 0):
            self.device = device
            self.priority = priority
            self.cuda_stream = 0x1234

    cuda_mod = types.ModuleType("torch.cuda")
    cuda_mod.Stream = _FakeStream
    cuda_mod.is_available = lambda: False
    cuda_mod.is_current_stream_capturing = lambda: False
    cuda_mod.current_stream = lambda dev=None: _FakeStream(dev)
    torch_mod.cuda = cuda_mod

    nn_mod = types.ModuleType("torch.nn")
    f_mod = types.ModuleType("torch.nn.functional")
    nn_mod.functional = f_mod
    torch_mod.nn = nn_mod

    class _FakeKernel:
        def __init__(self, fn: Any):
            self.fn = fn
            self.calls: list[tuple[Any, tuple, dict]] = []

        def __getitem__(self, grid: Any):
            def _launcher(*args: Any, **kwargs: Any):
                self.calls.append((grid, args, kwargs))
                return None

            return _launcher

    triton_mod = types.ModuleType("triton")
    triton_mod.jit = lambda fn=None, **kw: (
        _FakeKernel(fn) if fn is not None else (lambda f: _FakeKernel(f))
    )
    triton_mod.cdiv = lambda a, b: (int(a) + int(b) - 1) // int(b)
    triton_mod.next_power_of_2 = lambda n: 1 << (max(1, int(n)) - 1).bit_length()
    tl_mod = types.ModuleType("triton.language")
    tl_mod.constexpr = int
    triton_mod.language = tl_mod

    return {
        "torch": torch_mod,
        "torch.cuda": cuda_mod,
        "torch.nn": nn_mod,
        "torch.nn.functional": f_mod,
        "triton": triton_mod,
        "triton.language": tl_mod,
    }


@pytest.fixture(autouse=True)
def _scoped_fake_env(monkeypatch):
    """Install pure-Python torch/triton shims for each test and restore sys.modules afterward."""
    saved = {}
    tracked = (
        "torch",
        "torch.cuda",
        "torch.nn",
        "torch.nn.functional",
        "triton",
        "triton.language",
        "sgl_kernel",
        "sgl_kernel.flash_attn",
        "sparseattn.decode.sglang_qwen38_sparse",
        "sparseattn.decode.induction_cursor_proto",
        "sparseattn.decode.c2f_topk_cuda",
        "sparseattn.decode.d16_p64_cuda",
    )
    for name in tracked:
        saved[name] = sys.modules.get(name)
        sys.modules.pop(name, None)

    shims = _build_fake_torch_and_triton()
    for name, mod in shims.items():
        sys.modules[name] = mod

    for env_key in (
        "SGLANG_SPARSE_NATIVE_FA3_GQA",
        "SGLANG_SPARSE_NATIVE_FA3_SPLITS",
        "SGLANG_SPARSE_NATIVE_FA3_PACK_GQA",
        "SGLANG_SPARSE_INDUCTION_CURSOR",
        "SGLANG_SPARSE_CURSOR_M",
        "SGLANG_SPARSE_CURSOR_W",
        "SGLANG_SPARSE_C2F_TOPK",
        "SGLANG_SPARSE_SUBPAGE_G",
        "SGLANG_SPARSE_MIN_LEN",
        "STUDY_FLOOR",
    ):
        monkeypatch.delenv(env_key, raising=False)

    yield shims["torch"]

    for name in tracked:
        sys.modules.pop(name, None)
        if saved[name] is not None:
            sys.modules[name] = saved[name]


def _load_sparse_mod():
    sys.modules.pop("sparseattn.decode.sglang_qwen38_sparse", None)
    return importlib.import_module("sparseattn.decode.sglang_qwen38_sparse")


def _install_fake_sgl_kernel_fa3(fn: Any) -> None:
    pkg = types.ModuleType("sgl_kernel")
    sub = types.ModuleType("sgl_kernel.flash_attn")
    sub.flash_attn_with_kvcache = fn
    pkg.flash_attn = sub
    sys.modules["sgl_kernel"] = pkg
    sys.modules["sgl_kernel.flash_attn"] = sub


def _make_runtime_state(mod, *, k_budget: int = 16, stats_dir: str = ""):
    st = mod._SglangSparseRuntimeState()
    st.k_budget = k_budget
    st.stride = 1
    st.attn_layers = (3, 7, 11, 15)
    st.sink_tokens = 4
    st.local_window = 12
    st.g_local = 1
    st.k_groups = 1
    st.key_dim = 16
    st.r_heads = 8
    st.rel_rank = 0
    st.ik_fp8 = False
    st.use_dg_mqa = False
    st.use_d32_int4 = False
    st.stats_dir = stats_dir
    return st


# ---------------------------------------------------------------------------
# 1. Defaults OFF + Zero Lazy Imports + Zero Behavior Change
# ---------------------------------------------------------------------------


def test_defaults_off_and_zero_lazy_imports(_scoped_fake_env):
    fake_torch = _scoped_fake_env
    mod = _load_sparse_mod()

    assert mod._NATIVE_FA3_GQA is False
    assert mod._NATIVE_FA3_SPLITS == 0
    assert mod._NATIVE_FA3_PACK_GQA is False
    assert mod._INDUCTION_CURSOR is False
    assert mod._CURSOR_M == 8
    assert mod._CURSOR_W == 8
    assert "sgl_kernel.flash_attn" not in sys.modules
    assert "sparseattn.decode.induction_cursor_proto" not in sys.modules

    st = _make_runtime_state(mod, k_budget=16)
    st.ensure_static_pools(
        total_kv_slots=128,
        max_bs=4,
        max_ctx_len=256,
        dev=fake_torch.device("cpu"),
        max_reqs=16,
        page_size=64,
    )
    assert st._fa3_page_table_buf is None
    assert st._fa3_cache_seqlens_buf is None
    assert st._induction_cursor is None
    assert "sgl_kernel.flash_attn" not in sys.modules
    assert "sparseattn.decode.induction_cursor_proto" not in sys.modules

    # Calling run_sgl_sparse_gqa_multi_q with defaults dispatches to Triton, never imports FA3
    bs, q_per_req, h_local, hk_local, d_head, k_eff = 2, 1, 6, 1, 256, 8
    q_3d = fake_torch.zeros((bs * q_per_req, h_local, d_head), dtype=fake_torch.bfloat16)
    k_buf = fake_torch.zeros((64, hk_local, d_head), dtype=fake_torch.bfloat16)
    v_buf = fake_torch.zeros((64, hk_local, d_head), dtype=fake_torch.bfloat16)
    sel_packed = fake_torch.full((bs, hk_local, k_eff), 0, dtype=fake_torch.int64)
    raw_seq_lens = fake_torch.tensor([16, 16], dtype=fake_torch.int32)
    total_lens = fake_torch.tensor([16, 16], dtype=fake_torch.int32)
    out_3d = fake_torch.zeros_like(q_3d)
    part_out = fake_torch.zeros((1024, d_head), dtype=fake_torch.float32)
    part_ml = fake_torch.zeros((1024, 2), dtype=fake_torch.float32)

    mod.run_sgl_sparse_gqa_multi_q(
        q_3d,
        k_buf,
        v_buf,
        sel_packed,
        raw_seq_lens,
        total_lens,
        out_3d,
        part_out,
        part_ml,
        q_per_req=q_per_req,
        scale=1.0 / math.sqrt(d_head),
        sel_is_sorted_packed=True,
    )
    assert len(mod._sgl_sparse_gqa_d256_splitk_kernel.calls) == 1
    assert "sgl_kernel.flash_attn" not in sys.modules


# ---------------------------------------------------------------------------
# 2. Native SGLang FA3 Sparse-GQA Opt-In Tests
# ---------------------------------------------------------------------------


def test_native_fa3_env_flags_pointer_stability_banner_and_dump_stats(
    _scoped_fake_env, monkeypatch, capsys, tmp_path
):
    fake_torch = _scoped_fake_env
    monkeypatch.setenv("SGLANG_SPARSE_NATIVE_FA3_GQA", "1")
    monkeypatch.setenv("SGLANG_SPARSE_NATIVE_FA3_SPLITS", "4")
    monkeypatch.setenv("SGLANG_SPARSE_NATIVE_FA3_PACK_GQA", "1")

    mod = _load_sparse_mod()
    assert mod._NATIVE_FA3_GQA is True
    assert mod._NATIVE_FA3_SPLITS == 4
    assert mod._NATIVE_FA3_PACK_GQA is True

    st = _make_runtime_state(mod, k_budget=16, stats_dir=str(tmp_path))
    st.ensure_static_pools(
        total_kv_slots=128,
        max_bs=4,
        max_ctx_len=256,
        dev=fake_torch.device("cpu"),
        max_reqs=16,
        page_size=64,
    )
    captured = capsys.readouterr().out
    assert "Native FA3 Sparse-GQA enabled" in captured
    assert "splits=4" in captured
    assert "pack_gqa=1" in captured

    pt_buf_1 = st._fa3_page_table_buf
    cseq_buf_1 = st._fa3_cache_seqlens_buf
    assert pt_buf_1 is not None and pt_buf_1.shape == (128, 16) and pt_buf_1.dtype == fake_torch.int32
    assert cseq_buf_1 is not None and cseq_buf_1.shape == (128,) and cseq_buf_1.dtype == fake_torch.int32

    # Repeated ensure_static_pools with <= caps preserves exact buffer objects (CUDA-graph pointer stability)
    st.ensure_static_pools(
        total_kv_slots=128,
        max_bs=4,
        max_ctx_len=256,
        dev=fake_torch.device("cpu"),
        max_reqs=16,
        page_size=64,
    )
    assert st._fa3_page_table_buf is pt_buf_1
    assert st._fa3_cache_seqlens_buf is cseq_buf_1

    st.dump_stats()
    files = list(tmp_path.glob("sparse_sglang_rank*.json"))
    assert len(files) == 1
    payload = json.loads(files[0].read_text())
    assert payload["native_fa3_gqa"] is True
    assert payload["native_fa3_splits"] == 4
    assert payload["native_fa3_pack_gqa"] is True


def test_native_fa3_q1_decode_dispatch_exact_args_and_out_inplace(_scoped_fake_env, monkeypatch):
    fake_torch = _scoped_fake_env
    monkeypatch.setenv("SGLANG_SPARSE_NATIVE_FA3_GQA", "1")
    monkeypatch.setenv("SGLANG_SPARSE_NATIVE_FA3_SPLITS", "4")
    monkeypatch.setenv("SGLANG_SPARSE_NATIVE_FA3_PACK_GQA", "1")
    mod = _load_sparse_mod()

    fa3_calls = []

    def _mock_fa3(
        q,
        k_cache,
        v_cache,
        *,
        cache_seqlens=None,
        page_table=None,
        softmax_scale=None,
        causal=False,
        num_splits=0,
        pack_gqa=False,
        out=None,
    ):
        fa3_calls.append(
            {
                "q_shape": q.shape,
                "k_shape": k_cache.shape,
                "v_shape": v_cache.shape,
                "cache_seqlens": cache_seqlens.tolist(),
                "cache_seqlens_dtype": cache_seqlens.dtype,
                "page_table": page_table.tolist(),
                "page_table_dtype": page_table.dtype,
                "softmax_scale": softmax_scale,
                "causal": causal,
                "num_splits": num_splits,
                "pack_gqa": pack_gqa,
                "has_out": out is not None,
                "out_shape": out.shape if out is not None else None,
            }
        )
        assert out is not None
        out.fill_(2.5)
        return out

    _install_fake_sgl_kernel_fa3(_mock_fa3)

    bs, q_per_req, h_local, hk_local, d_head, k_eff = 3, 1, 6, 1, 256, 8
    pool_slots = 64
    q_3d = fake_torch.zeros((bs * q_per_req, h_local, d_head), dtype=fake_torch.bfloat16)
    k_buf = fake_torch.zeros((pool_slots, hk_local, d_head), dtype=fake_torch.bfloat16)
    v_buf = fake_torch.zeros((pool_slots, hk_local, d_head), dtype=fake_torch.bfloat16)
    # req0: long (tl=5000 > k_eff=8), req1: short (tl=5 < k_eff=8, trailing -1), req2: inactive (rsl=0)
    sel_packed = fake_torch.tensor(
        [
            [[(10 + j) << 20 | (100 * j) for j in range(k_eff)]],
            [[(30 + j) << 20 | j if j < 5 else -1 for j in range(k_eff)]],
            [[-1 for _ in range(k_eff)]],
        ],
        dtype=fake_torch.int64,
    )
    raw_seq_lens = fake_torch.tensor([5000, 5, 0], dtype=fake_torch.int32)
    total_lens = fake_torch.tensor([5000, 5, 0], dtype=fake_torch.int32)
    out_3d = fake_torch.zeros_like(q_3d)
    part_out = fake_torch.zeros((1024, d_head), dtype=fake_torch.float32)
    part_ml = fake_torch.zeros((1024, 2), dtype=fake_torch.float32)
    pt_buf = fake_torch.zeros((4, k_eff), dtype=fake_torch.int32)
    cseq_buf = fake_torch.zeros((4,), dtype=fake_torch.int32)
    scale = 1.0 / math.sqrt(d_head)

    mod.run_sgl_sparse_gqa_multi_q(
        q_3d,
        k_buf,
        v_buf,
        sel_packed,
        raw_seq_lens,
        total_lens,
        out_3d,
        part_out,
        part_ml,
        q_per_req=q_per_req,
        scale=scale,
        sel_is_sorted_packed=True,
        sink_tokens=4,
        local_window=124,
        fa3_pt_buf=pt_buf,
        fa3_cseq_buf=cseq_buf,
    )

    assert len(fa3_calls) == 1
    assert len(mod._sgl_sparse_gqa_d256_splitk_kernel.calls) == 0
    c = fa3_calls[0]
    assert c["q_shape"] == (3, 1, 6, 256)
    assert c["k_shape"] == (64, 1, 1, 256)
    assert c["v_shape"] == (64, 1, 1, 256)
    assert c["out_shape"] == (3, 1, 6, 256)
    assert c["cache_seqlens"] == [8, 5, 0]
    assert c["cache_seqlens_dtype"] == fake_torch.int32
    assert c["page_table"] == [
        [10, 11, 12, 13, 14, 15, 16, 17],
        [30, 31, 32, 33, 34, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 0, 0],
    ]
    assert c["page_table_dtype"] == fake_torch.int32
    assert c["causal"] is True
    assert abs(c["softmax_scale"] - scale) < 1e-12
    assert c["num_splits"] == 4
    assert c["pack_gqa"] is True
    assert out_3d.tolist()[0][0][0] == 2.5


def test_native_fa3_return_copy_when_out_kwarg_absent(_scoped_fake_env, monkeypatch):
    fake_torch = _scoped_fake_env
    monkeypatch.setenv("SGLANG_SPARSE_NATIVE_FA3_GQA", "1")
    mod = _load_sparse_mod()

    seen_kwargs = []

    def _minimal_fa3(q, k_cache, v_cache, cache_seqlens=None, page_table=None, softmax_scale=None, causal=False):
        seen_kwargs.append((q.shape, cache_seqlens.tolist(), page_table.tolist(), causal))
        return fake_torch.full(q.shape, 7.0, dtype=fake_torch.bfloat16)

    _install_fake_sgl_kernel_fa3(_minimal_fa3)

    bs, q_per_req, h_local, hk_local, d_head, k_eff = 2, 1, 6, 1, 256, 4
    q_3d = fake_torch.zeros((bs, h_local, d_head), dtype=fake_torch.bfloat16)
    k_buf = fake_torch.zeros((16, hk_local, d_head), dtype=fake_torch.bfloat16)
    v_buf = fake_torch.zeros((16, hk_local, d_head), dtype=fake_torch.bfloat16)
    sel_packed = fake_torch.tensor(
        [[[1 << 20 | 0, 2 << 20 | 1, 3 << 20 | 2, 4 << 20 | 3]], [[5 << 20 | 0, 6 << 20 | 1, -1, -1]]],
        dtype=fake_torch.int64,
    )
    raw_seq_lens = fake_torch.tensor([10, 2], dtype=fake_torch.int32)
    total_lens = fake_torch.tensor([10, 2], dtype=fake_torch.int32)
    out_3d = fake_torch.zeros_like(q_3d)
    part_out = fake_torch.zeros((256, d_head), dtype=fake_torch.float32)
    part_ml = fake_torch.zeros((256, 2), dtype=fake_torch.float32)

    mod.run_sgl_sparse_gqa_multi_q(
        q_3d,
        k_buf,
        v_buf,
        sel_packed,
        raw_seq_lens,
        total_lens,
        out_3d,
        part_out,
        part_ml,
        q_per_req=1,
        scale=0.0625,
        sel_is_sorted_packed=True,
    )
    assert len(seen_kwargs) == 1
    assert seen_kwargs[0] == ((2, 1, 6, 256), [4, 2], [[1, 2, 3, 4], [5, 6, 0, 0]], True)
    assert out_3d.tolist()[1][5][255] == 7.0


def test_native_fa3_q4_verify_causality_proof_and_all_fallbacks(_scoped_fake_env, monkeypatch):
    fake_torch = _scoped_fake_env
    monkeypatch.setenv("SGLANG_SPARSE_NATIVE_FA3_GQA", "1")
    mod = _load_sparse_mod()

    fa3_calls = []

    def _mock_fa3(q, k_cache, v_cache, *, cache_seqlens=None, page_table=None, softmax_scale=None, causal=False, out=None):
        fa3_calls.append((q.shape, cache_seqlens.tolist(), page_table.tolist(), causal))
        out.fill_(1.25)
        return out

    _install_fake_sgl_kernel_fa3(_mock_fa3)

    # 1. Exact q=4 verify causality mathematical check for both short (tl <= k) and long (tl > k)
    for tl, k_eff, sink, local in [(10, 16, 2, 4), (500, 16, 2, 4)]:
        eff_local = local + 4 - 1
        if tl <= k_eff:
            sel_pos = list(range(tl))
        else:
            # Sorted hole-free floor + arbitrary interior tokens
            floor_sinks = list(range(sink))
            floor_local = list(range(tl - eff_local, tl))
            n_int = k_eff - len(floor_sinks) - len(floor_local)
            interior = [50 + 7 * i for i in range(n_int)]
            sel_pos = sorted(floor_sinks + interior + floor_local)
        l_b = min(tl, k_eff)
        assert len(sel_pos) == l_b
        for qi in range(4):
            q_abs = tl - 4 + qi
            exact_mask = [p <= q_abs for p in sel_pos]
            fa3_bottom_right_mask = [j <= (l_b - 4 + qi) for j in range(l_b)]
            assert exact_mask == fa3_bottom_right_mask, (
                f"Causality mismatch for tl={tl}, qi={qi}: {exact_mask} vs {fa3_bottom_right_mask}"
            )

    # 2. Eligible q=4 verify dispatches to FA3
    bs, q_per_req, h_local, hk_local, d_head, k_eff = 2, 4, 6, 1, 256, 16
    q_3d = fake_torch.zeros((bs * q_per_req, h_local, d_head), dtype=fake_torch.bfloat16)
    k_buf = fake_torch.zeros((64, hk_local, d_head), dtype=fake_torch.bfloat16)
    v_buf = fake_torch.zeros((64, hk_local, d_head), dtype=fake_torch.bfloat16)
    sel_packed = fake_torch.tensor(
        [
            [[(j + 1) << 20 | j for j in range(k_eff)]],
            [[(j + 20) << 20 | j if j < 10 else -1 for j in range(k_eff)]],
        ],
        dtype=fake_torch.int64,
    )
    raw_seq_lens = fake_torch.tensor([500, 10], dtype=fake_torch.int32)
    total_lens = fake_torch.tensor([500, 10], dtype=fake_torch.int32)
    out_3d = fake_torch.zeros_like(q_3d)
    part_out = fake_torch.zeros((1024, d_head), dtype=fake_torch.float32)
    part_ml = fake_torch.zeros((1024, 2), dtype=fake_torch.float32)

    mod.run_sgl_sparse_gqa_multi_q(
        q_3d,
        k_buf,
        v_buf,
        sel_packed,
        raw_seq_lens,
        total_lens,
        out_3d,
        part_out,
        part_ml,
        q_per_req=4,
        scale=0.0625,
        sel_is_sorted_packed=True,
        sink_tokens=2,
        local_window=4,
    )
    assert len(fa3_calls) == 1
    assert fa3_calls[0][0] == (2, 4, 6, 256)
    assert fa3_calls[0][1] == [16, 10]
    assert fa3_calls[0][3] is True
    assert len(mod._sgl_sparse_gqa_d256_splitk_kernel.calls) == 0

    # 3. Clean fallbacks to Triton for every ineligible condition:
    # (a) sel_is_sorted_packed=False (MTP layer 64 / subpage / STUDY_FLOOR)
    mod.run_sgl_sparse_gqa_multi_q(
        q_3d, k_buf, v_buf, sel_packed, raw_seq_lens, total_lens, out_3d, part_out, part_ml,
        q_per_req=4, scale=0.0625, sel_is_sorted_packed=False, sink_tokens=2, local_window=4,
    )
    assert len(fa3_calls) == 1 and len(mod._sgl_sparse_gqa_d256_splitk_kernel.calls) == 1

    # (b) dense_max_len > k_eff (SGLANG_SPARSE_MIN_LEN > k)
    rtt = fake_torch.zeros((8, 32), dtype=fake_torch.int32)
    rpi = fake_torch.tensor([0, 1], dtype=fake_torch.int32)
    mod.run_sgl_sparse_gqa_multi_q(
        q_3d, k_buf, v_buf, sel_packed, raw_seq_lens, total_lens, out_3d, part_out, part_ml,
        q_per_req=4, scale=0.0625, req_pool_indices=rpi, req_to_token=rtt, dense_max_len=32,
        sel_is_sorted_packed=True, sink_tokens=2, local_window=4,
    )
    assert len(fa3_calls) == 1 and len(mod._sgl_sparse_gqa_d256_splitk_kernel.calls) == 2

    # (c) q=4 with local_window=0 (verify tokens not guaranteed in floor)
    mod.run_sgl_sparse_gqa_multi_q(
        q_3d, k_buf, v_buf, sel_packed, raw_seq_lens, total_lens, out_3d, part_out, part_ml,
        q_per_req=4, scale=0.0625, sel_is_sorted_packed=True, sink_tokens=2, local_window=0,
    )
    assert len(fa3_calls) == 1 and len(mod._sgl_sparse_gqa_d256_splitk_kernel.calls) == 3

    # (d) q=4 with floor overflow (sink + local + q - 1 > k_eff)
    mod.run_sgl_sparse_gqa_multi_q(
        q_3d, k_buf, v_buf, sel_packed, raw_seq_lens, total_lens, out_3d, part_out, part_ml,
        q_per_req=4, scale=0.0625, sel_is_sorted_packed=True, sink_tokens=4, local_window=12,
    )
    assert len(fa3_calls) == 1 and len(mod._sgl_sparse_gqa_d256_splitk_kernel.calls) == 4

    # (e) hk_local > 1 (TP=1/2 multi-KV-head)
    k_buf_2 = fake_torch.zeros((64, 2, d_head), dtype=fake_torch.bfloat16)
    v_buf_2 = fake_torch.zeros((64, 2, d_head), dtype=fake_torch.bfloat16)
    sel_2 = fake_torch.zeros((bs, 2, k_eff), dtype=fake_torch.int64)
    mod.run_sgl_sparse_gqa_multi_q(
        q_3d, k_buf_2, v_buf_2, sel_2, raw_seq_lens, total_lens, out_3d, part_out, part_ml,
        q_per_req=4, scale=0.0625, sel_is_sorted_packed=True, sink_tokens=2, local_window=4,
    )
    assert len(fa3_calls) == 1 and len(mod._sgl_sparse_gqa_d256_splitk_kernel.calls) == 5

    # (f) Missing sgl_kernel -> graceful Triton fallback
    sys.modules.pop("sgl_kernel.flash_attn", None)
    sys.modules.pop("sgl_kernel", None)
    mod._reset_native_fa3_cache()
    mod.run_sgl_sparse_gqa_multi_q(
        q_3d, k_buf, v_buf, sel_packed, raw_seq_lens, total_lens, out_3d, part_out, part_ml,
        q_per_req=4, scale=0.0625, sel_is_sorted_packed=True, sink_tokens=2, local_window=4,
    )
    assert len(fa3_calls) == 1 and len(mod._sgl_sparse_gqa_d256_splitk_kernel.calls) == 6


def test_native_fa3_output_compatible_with_bf16_and_fp8_gated_o_proj(_scoped_fake_env, monkeypatch):
    fake_torch = _scoped_fake_env
    monkeypatch.setenv("SGLANG_SPARSE_NATIVE_FA3_GQA", "1")
    mod = _load_sparse_mod()

    def _mock_fa3(q, k_cache, v_cache, *, cache_seqlens=None, page_table=None, softmax_scale=None, causal=False, out=None):
        out.fill_(3.0)
        return out

    _install_fake_sgl_kernel_fa3(_mock_fa3)

    bs, q_per_req, h_local, hk_local, d_head, k_eff = 2, 4, 6, 1, 256, 16
    n_tok = bs * q_per_req  # 8 >= 4 (triggers FP8 gated o_proj path when enabled)
    q_3d = fake_torch.zeros((n_tok, h_local, d_head), dtype=fake_torch.bfloat16)
    k_buf = fake_torch.zeros((32, hk_local, d_head), dtype=fake_torch.bfloat16)
    v_buf = fake_torch.zeros((32, hk_local, d_head), dtype=fake_torch.bfloat16)
    sel_packed = fake_torch.zeros((bs, hk_local, k_eff), dtype=fake_torch.int64)
    raw_seq_lens = fake_torch.tensor([20, 20], dtype=fake_torch.int32)
    total_lens = fake_torch.tensor([20, 20], dtype=fake_torch.int32)
    out_3d = fake_torch.zeros_like(q_3d)
    part_out = fake_torch.zeros((512, d_head), dtype=fake_torch.float32)
    part_ml = fake_torch.zeros((512, 2), dtype=fake_torch.float32)

    mod.run_sgl_sparse_gqa_multi_q(
        q_3d, k_buf, v_buf, sel_packed, raw_seq_lens, total_lens, out_3d, part_out, part_ml,
        q_per_req=q_per_req, scale=0.0625, sel_is_sorted_packed=True, sink_tokens=2, local_window=4,
    )
    attn_output = out_3d.view(n_tok, -1)
    # Exact contract checked by `_run_gated_o_proj` for BOTH BF16 `fused_sigmoid_mul`
    # and FP8 `fused_sigmoid_mul_group128_fp8`:
    assert attn_output.ndim == 2
    assert attn_output.shape == (8, 6 * 256)
    assert attn_output.shape[0] >= 4
    assert attn_output.shape[1] % 128 == 0
    assert attn_output.dtype == fake_torch.bfloat16
    assert attn_output.is_contiguous()
    assert attn_output.tolist()[0][0] == 3.0


# ---------------------------------------------------------------------------
# 3. Zero-Retrain Induction Cursor Opt-In Tests
# ---------------------------------------------------------------------------


def test_induction_cursor_lazy_init_pointer_stability_banner_and_stats(
    _scoped_fake_env, monkeypatch, capsys, tmp_path
):
    fake_torch = _scoped_fake_env
    monkeypatch.setenv("SGLANG_SPARSE_INDUCTION_CURSOR", "1")
    monkeypatch.setenv("SGLANG_SPARSE_CURSOR_M", "4")
    monkeypatch.setenv("SGLANG_SPARSE_CURSOR_W", "6")

    mod = _load_sparse_mod()
    assert mod._INDUCTION_CURSOR is True
    assert mod._CURSOR_M == 4
    assert mod._CURSOR_W == 6
    # Proto module is STILL not imported at module import time — strictly lazy!
    assert "sparseattn.decode.induction_cursor_proto" not in sys.modules

    st = _make_runtime_state(mod, k_budget=32, stats_dir=str(tmp_path))
    st.ensure_static_pools(
        total_kv_slots=128,
        max_bs=4,
        max_ctx_len=256,
        dev=fake_torch.device("cpu"),
        max_reqs=16,
        page_size=64,
    )
    captured = capsys.readouterr().out
    assert "Zero-Retrain Induction Cursor enabled" in captured
    assert "M=4, W=6" in captured
    assert "sparseattn.decode.induction_cursor_proto" in sys.modules

    cur1 = st._induction_cursor
    assert cur1 is not None
    assert cur1.req_seeds.shape == (4, 512, 1, 4)
    assert cur1.req_valid_len.shape == (4, 512)
    assert cur1.req_base_len.shape == (4, 512)
    assert cur1.cursor_sentinel == 1.0e20
    assert cur1.floor_sentinel == 1.0e30
    assert cur1.cursor_sentinel < cur1.floor_sentinel

    # Repeated ensure_static_pools preserves exact InductionCursorState object & tensor pointers
    st.ensure_static_pools(
        total_kv_slots=128,
        max_bs=4,
        max_ctx_len=256,
        dev=fake_torch.device("cpu"),
        max_reqs=16,
        page_size=64,
    )
    assert st._induction_cursor is cur1

    st.dump_stats()
    files = list(tmp_path.glob("sparse_sglang_rank*.json"))
    assert len(files) == 1
    payload = json.loads(files[0].read_text())
    assert payload["induction_cursor"] is True
    assert payload["cursor_m"] == 4
    assert payload["cursor_w"] == 6


def test_induction_cursor_multi_step_boost_floor_protection_dedup_and_restore(_scoped_fake_env, monkeypatch):
    fake_torch = _scoped_fake_env
    monkeypatch.setenv("SGLANG_SPARSE_INDUCTION_CURSOR", "1")
    mod = _load_sparse_mod()

    cursor = mod.InductionCursorState(
        n_slots=2,
        max_reqs_cap=16,
        bs_cap=4,
        g_local=1,
        num_seeds=2,
        lookahead_window=3,
        k_budget=16,
        sink_tokens=4,
        local_window=10,
        device=fake_torch.device("cpu"),
    )

    score_stride = 64
    k_eff = 16
    c2f_g = 8
    chunk_stride = score_stride // c2f_g

    # Step 1 (tl=50, q=1, req slot 3): no prior seeds -> no boost; extract top-2 interior seeds
    sc1_vals = [0.1] * score_stride
    for s in range(4):
        sc1_vals[s] = 1.0e30  # sink floor
    for loc in range(40, 50):
        sc1_vals[loc] = 1.0e30  # local floor
    # Interior [4..39]: top-2 are pos 12 (9.0) and pos 14 (8.0) (overlapping continuations!)
    sc1_vals[12] = 9.0
    sc1_vals[14] = 8.0
    sc1_vals[25] = 7.0
    scores_1 = fake_torch.tensor([[sc1_vals]], dtype=fake_torch.bfloat16)
    cm_1 = fake_torch.tensor([[0.1] * chunk_stride], dtype=fake_torch.float32)
    rpi = fake_torch.tensor([3], dtype=fake_torch.int32)
    rsl = fake_torch.tensor([50], dtype=fake_torch.int32)
    tl_1 = fake_torch.tensor([50], dtype=fake_torch.int32)

    cursor.apply_pre_topk_boost(
        scores_1, rpi, rsl, tl_1,
        slot_id=0, k_skip=k_eff, sink_tokens=4, local_window=10, q_per_req=1,
        c2f_chunk_max=cm_1, c2f_g=c2f_g,
    )
    assert scores_1.tolist()[0][0] == sc1_vals  # zero changes on first step

    # Simulate Top-K selecting floor + [12, 14, 25]
    sel_pos_1 = [0, 1, 2, 3, 12, 14, 25, 40, 41, 42, 43, 44, 45, 46, 47, 48]
    sel_packed_1 = fake_torch.tensor([[[((p + 1) << 20) | p for p in sel_pos_1]]], dtype=fake_torch.int64)
    cursor.restore_and_extract_seeds(
        scores_1, sel_packed_1, rpi, rsl, tl_1,
        slot_id=0, k_skip=k_eff, sink_tokens=4, local_window=10, q_per_req=1,
    )
    assert cursor.req_seeds[0].tolist()[3][0] == [12, 14]
    assert cursor.req_valid_len[0].tolist()[3] == 50
    assert cursor.req_base_len[0].tolist()[3] == 49
    # Independent slot_id=1 must remain untouched
    assert cursor.req_valid_len[1].tolist()[3] == 0

    # Step 2 (tl=51, q=1, delta=1, shift=0):
    # Seed 12 boosts [13, 14, 15]; seed 14 boosts [15(dup!), 16, 17] -> unique boosted {13, 14, 15, 16, 17}
    sc2_orig = [0.2] * score_stride
    for s in range(4):
        sc2_orig[s] = 1.0e30
    for loc in range(41, 51):
        sc2_orig[loc] = 1.0e30
    sc2_orig[13] = 1.5
    sc2_orig[15] = 2.5
    sc2_orig[30] = 6.0  # true highest unboosted interior token at step 2
    sc2_orig[31] = 5.0
    scores_2 = fake_torch.tensor([[list(sc2_orig)]], dtype=fake_torch.bfloat16)
    cm_2 = fake_torch.tensor([[0.2] * chunk_stride], dtype=fake_torch.float32)
    rsl_2 = fake_torch.tensor([51], dtype=fake_torch.int32)
    tl_2 = fake_torch.tensor([51], dtype=fake_torch.int32)

    cursor.apply_pre_topk_boost(
        scores_2, rpi, rsl_2, tl_2,
        slot_id=0, k_skip=k_eff, sink_tokens=4, local_window=10, q_per_req=1,
        c2f_chunk_max=cm_2, c2f_g=c2f_g,
    )
    boosted_row = scores_2.tolist()[0][0]
    for p in (13, 14, 15, 16, 17):
        assert boosted_row[p] == 1.0e20
    # Floor tokens strictly preserved at 1e30 (never downgraded to 1e20)
    for s in range(4):
        assert boosted_row[s] == 1.0e30
    for loc in range(41, 51):
        assert boosted_row[loc] == 1.0e30
    # C2F chunk_max updated for chunks containing 13..17 (chunk 1 = [8..15], chunk 2 = [16..23])
    cm_row = cm_2.tolist()[0]
    assert cm_row[1] == 1.0e20
    assert cm_row[2] == 1.0e20
    assert cm_row[3] == 0.2

    # Post-TopK restores exact original unboosted scores (including duplicate pos 15 == 2.5, NOT 1e20!)
    # and extracts true unboosted top-2 seeds [30, 31] (NO 1e20 self-feedback loop!)
    sel_pos_2 = [0, 1, 2, 3, 13, 14, 15, 16, 17, 30, 31, 45, 46, 47, 48, 49]
    sel_packed_2 = fake_torch.tensor([[[((p + 1) << 20) | p for p in sel_pos_2]]], dtype=fake_torch.int64)
    cursor.restore_and_extract_seeds(
        scores_2, sel_packed_2, rpi, rsl_2, tl_2,
        slot_id=0, k_skip=k_eff, sink_tokens=4, local_window=10, q_per_req=1,
    )
    assert scores_2.tolist()[0][0] == sc2_orig
    assert cursor.req_seeds[0].tolist()[3][0] == [30, 31]


def test_induction_cursor_eagle3_q4_verify_accept_len_shift_and_lookahead(_scoped_fake_env, monkeypatch):
    fake_torch = _scoped_fake_env
    monkeypatch.setenv("SGLANG_SPARSE_INDUCTION_CURSOR", "1")
    mod = _load_sparse_mod()

    cursor = mod.InductionCursorState(
        n_slots=1,
        max_reqs_cap=8,
        bs_cap=2,
        g_local=1,
        num_seeds=1,
        lookahead_window=4,
        k_budget=16,
        sink_tokens=4,
        local_window=10,
        device=fake_torch.device("cpu"),
    )

    score_stride = 128
    rpi = fake_torch.tensor([2], dtype=fake_torch.int32)
    rsl = fake_torch.tensor([80], dtype=fake_torch.int32)

    # Step t-1: q=4, tl=84 -> prev_blen = 80, seed p*=20
    sc_prev = [0.1] * score_stride
    sc_prev[20] = 5.0
    scores_prev = fake_torch.tensor([[sc_prev]], dtype=fake_torch.bfloat16)
    sel_prev = fake_torch.tensor([[[(21 << 20) | 20] + [-1] * 15]], dtype=fake_torch.int64)
    cursor.restore_and_extract_seeds(
        scores_prev, sel_prev, rpi, rsl, fake_torch.tensor([84], dtype=fake_torch.int32),
        slot_id=0, k_skip=16, sink_tokens=4, local_window=10, q_per_req=4,
    )
    assert cursor.req_seeds[0].tolist()[2][0] == [20]
    assert cursor.req_base_len[0].tolist()[2] == 80

    # Step t: EAGLE-3 accepted 3 tokens -> q=4, tl=87 -> cur_blen=83 -> delta=3 -> shift=2, W_eff=4+3=7
    # Boosted positions must be 20 + 2 + [1..7] = [23, 24, 25, 26, 27, 28, 29]
    sc_cur = [0.1] * score_stride
    scores_cur = fake_torch.tensor([[sc_cur]], dtype=fake_torch.bfloat16)
    cursor.apply_pre_topk_boost(
        scores_cur, rpi, rsl, fake_torch.tensor([87], dtype=fake_torch.int32),
        slot_id=0, k_skip=16, sink_tokens=4, local_window=10, q_per_req=4,
    )
    row = scores_cur.tolist()[0][0]
    boosted = [i for i, v in enumerate(row) if v == 1.0e20]
    assert boosted == [23, 24, 25, 26, 27, 28, 29]

    # Step with out-of-range jump (delta=25 > 16, e.g. recycled slot) -> safely skips boosting
    scores_jump = fake_torch.tensor([[list(sc_cur)]], dtype=fake_torch.bfloat16)
    cursor.apply_pre_topk_boost(
        scores_jump, rpi, rsl, fake_torch.tensor([109], dtype=fake_torch.int32),
        slot_id=0, k_skip=16, sink_tokens=4, local_window=10, q_per_req=4,
    )
    assert all(v != 1.0e20 for v in scores_jump.tolist()[0][0])


def test_induction_cursor_prefill_reset_and_minus_one_sentinel_safety(_scoped_fake_env, monkeypatch):
    fake_torch = _scoped_fake_env
    monkeypatch.setenv("SGLANG_SPARSE_INDUCTION_CURSOR", "1")
    mod = _load_sparse_mod()

    cursor = mod.InductionCursorState(
        n_slots=2,
        max_reqs_cap=8,
        bs_cap=4,
        g_local=1,
        num_seeds=2,
        lookahead_window=4,
        k_budget=16,
        sink_tokens=4,
        local_window=10,
        device=fake_torch.device("cpu"),
    )
    # Seed slots 0, 2, 5 in layer slot 0
    cursor.req_valid_len[0].copy_(fake_torch.tensor([100, 0, 200, 0, 0, 300, 0, 0], dtype=fake_torch.int32))
    cursor.req_base_len[0].copy_(fake_torch.tensor([99, 0, 199, 0, 0, 299, 0, 0], dtype=fake_torch.int32))
    cursor.req_valid_len[1].copy_(fake_torch.tensor([111, 0, 222, 0, 0, 333, 0, 0], dtype=fake_torch.int32))

    # Reset with -1 sentinel, valid slot 2, and out-of-bounds slot 999
    cursor.reset_req_slots(fake_torch.tensor([-1, 2, 999], dtype=fake_torch.int32), bs=3, slot_id=0)
    assert cursor.req_valid_len[0].tolist() == [100, 0, 0, 0, 0, 300, 0, 0]
    assert cursor.req_base_len[0].tolist() == [99, 0, 0, 0, 0, 299, 0, 0]
    # Layer slot 1 was not reset
    assert cursor.req_valid_len[1].tolist()[2] == 222


def test_induction_cursor_wired_into_sync_c2f_and_sr3_selectors(_scoped_fake_env, monkeypatch):
    fake_torch = _scoped_fake_env
    monkeypatch.setenv("SGLANG_SPARSE_INDUCTION_CURSOR", "1")
    mod = _load_sparse_mod()

    cursor = mod.InductionCursorState(
        n_slots=2,
        max_reqs_cap=8,
        bs_cap=2,
        g_local=1,
        num_seeds=1,
        lookahead_window=2,
        k_budget=8,
        sink_tokens=2,
        local_window=4,
        device=fake_torch.device("cpu"),
    )
    # Pre-seed slot_id=1, req_slot=1 with seed p*=10 at prev_blen=29 (tl=30, q=1)
    seeds_init = cursor.req_seeds[1].tolist()
    seeds_init[1][0] = [10]
    cursor.req_seeds[1].copy_(fake_torch.tensor(seeds_init, dtype=fake_torch.int32))
    vlen_init = cursor.req_valid_len[1].tolist()
    vlen_init[1] = 30
    cursor.req_valid_len[1].copy_(fake_torch.tensor(vlen_init, dtype=fake_torch.int32))
    blen_init = cursor.req_base_len[1].tolist()
    blen_init[1] = 29
    cursor.req_base_len[1].copy_(fake_torch.tensor(blen_init, dtype=fake_torch.int32))

    # --- A. Sync-sliced C2F (`run_sr3_topk_and_map` with `use_c2f_topk=True`) ---
    score_stride = 64
    k_eff = 8
    c2f_g = 8
    sc_orig = [0.5] * score_stride
    sc_orig[11] = 0.2  # cursor-boosted from seed 10 -> 10+1
    sc_orig[12] = 0.3  # cursor-boosted from seed 10 -> 10+2
    sc_orig[20] = 9.0  # true highest unboosted interior token at this step
    sc_bf16 = fake_torch.tensor([[list(sc_orig)]], dtype=fake_torch.bfloat16)
    cm_f32 = fake_torch.tensor([[0.5] * (score_stride // c2f_g)], dtype=fake_torch.float32)
    sel_packed_out = fake_torch.full((1, 1, k_eff), -1, dtype=fake_torch.int64)
    rpi = fake_torch.tensor([1], dtype=fake_torch.int32)
    rsl = fake_torch.tensor([31], dtype=fake_torch.int32)
    tl = fake_torch.tensor([31], dtype=fake_torch.int32)
    rtt = fake_torch.zeros((8, 64), dtype=fake_torch.int32)

    observed_in_c2f = {}

    def _mock_c2f(
        scores_bf16, chunk_max_f32, seq_lens, req_to_token, req_pool_indices,
        *, sel_packed=None, raw_seq_lens=None, compact_page_table=None,
        k_budget=8, cand_tokens=16, chunk_g=8, local_window=4, sink_tokens=2, q_per_req=1, use_pdl=False,
    ):
        row = scores_bf16.tolist()[0][0]
        observed_in_c2f["pos11"] = row[11]
        observed_in_c2f["pos12"] = row[12]
        observed_in_c2f["chunk1"] = chunk_max_f32.tolist()[0][1]
        # Top-K selects sinks [0,1], cursor [11,12], top interior [20], local [28,29,30]
        chosen = [0, 1, 11, 12, 20, 28, 29, 30]
        sel_packed.copy_(fake_torch.tensor([[[((p + 1) << 20) | p for p in chosen]]], dtype=fake_torch.int64))

    c2f_mod = types.ModuleType("sparseattn.decode.c2f_topk_cuda")
    c2f_mod.launch_c2f_topk_gather = _mock_c2f
    sys.modules["sparseattn.decode.c2f_topk_cuda"] = c2f_mod

    job_c2f = {
        "bs": 1,
        "g_local": 1,
        "k_eff": k_eff,
        "sel_packed_out": sel_packed_out,
        "req_last_pair_packed": None,
        "req_last_pair_valid_len": None,
        "use_subpage_cuda": False,
        "use_c2f_topk": True,
        "use_d32_int4": False,
        "wgmma_mode": "",
        "wgmma_compact_pt": None,
        "d16_rpi_i32": rpi,
        "d16_rsl_i32": rsl,
        "d16_eff_rsl_i32": rsl,
        "d16_tl_i32": tl,
        "sc_bf16": sc_bf16,
        "c2f_chunk_max": cm_f32,
        "req_to_token": rtt,
        "c2f_cand": 16,
        "c2f_g": c2f_g,
        "c2f_pdl": False,
        "sink_tokens": 2,
        "local_window": 4,
        "q_per_req": 1,
        "cursor_state": cursor,
        "cursor_slot_id": 1,
    }
    mod.run_sr3_topk_and_map(job_c2f)
    assert observed_in_c2f == {"pos11": 1.0e20, "pos12": 1.0e20, "chunk1": 1.0e20}
    # Scores restored to unboosted values after C2F TopK
    assert sc_bf16.tolist()[0][0][11] == 0.2
    assert sc_bf16.tolist()[0][0][12] == 0.3
    # New Mode B seed extracted from unboosted scores -> pos 20!
    assert cursor.req_seeds[1].tolist()[1][0] == [20]
    assert cursor.req_base_len[1].tolist()[1] == 30

    # --- B. Sync-sliced SR3 (`run_sr3_topk_and_map` with `use_c2f_topk=False`) ---
    # Next step tl=32 (delta=1, shift=0): seed 20 boosts [21, 22]!
    sc_sr3_orig = [0.4] * score_stride
    sc_sr3_orig[21] = 0.1
    sc_sr3_orig[22] = 0.2
    sc_sr3_orig[15] = 11.0  # true highest unboosted interior token
    sc_sr3 = fake_torch.tensor([[list(sc_sr3_orig)]], dtype=fake_torch.bfloat16)
    sm_f32 = fake_torch.zeros((1, 1, 8), dtype=fake_torch.float32)
    sel_pos_buf = fake_torch.zeros((1, 1, k_eff), dtype=fake_torch.int64)
    sel_packed_sr3 = fake_torch.full((1, 1, k_eff), -1, dtype=fake_torch.int64)
    active_pos = fake_torch.tensor([31], dtype=fake_torch.int64)
    tl_32 = fake_torch.tensor([32], dtype=fake_torch.int32)
    rsl_32 = fake_torch.tensor([32], dtype=fake_torch.int32)

    observed_in_sr3 = {}

    class _FakeSR3Lib:
        def fast_paged_sr_dtype_launch(self, *args):
            row = sc_sr3.tolist()[0][0]
            observed_in_sr3["pos21"] = row[21]
            observed_in_sr3["pos22"] = row[22]
            # Simulate mapping writing selected packed entries into sel_packed_sr3
            chosen = [0, 1, 15, 21, 22, 29, 30, 31]
            sel_packed_sr3.copy_(fake_torch.tensor([[[((p + 1) << 20) | p for p in chosen]]], dtype=fake_torch.int64))
            return 0

    class _FakeFastSel:
        lib = _FakeSR3Lib()

        @staticmethod
        def sr_config(rows, g_local, k_eff):
            return (1, 256, 4096)

    job_sr3 = {
        "iq": fake_torch.zeros((1, 1, 8, 16), dtype=fake_torch.bfloat16),
        "bs": 1,
        "g_local": 1,
        "k_eff": k_eff,
        "score_stride": score_stride,
        "sample_stride": 8,
        "sc_bf16": sc_sr3,
        "sm_f32": sm_f32,
        "active_pos": active_pos,
        "fast_selector": _FakeFastSel(),
        "sel_pos_i32_buf": None,
        "sel_pos_buf": sel_pos_buf,
        "sel_packed_out": sel_packed_sr3,
        "req_last_pair_packed": None,
        "req_last_pair_valid_len": None,
        "req_pool_indices": rpi,
        "raw_seq_lens": rsl_32,
        "total_lens": tl_32,
        "req_to_token": rtt,
        "use_subpage_cuda": False,
        "use_c2f_topk": False,
        "sink_tokens": 2,
        "local_window": 4,
        "q_per_req": 1,
        "cursor_state": cursor,
        "cursor_slot_id": 1,
    }
    mod.run_sr3_topk_and_map(job_sr3)
    assert observed_in_sr3 == {"pos21": 1.0e20, "pos22": 1.0e20}
    assert sc_sr3.tolist()[0][0][21] == 0.1
    assert sc_sr3.tolist()[0][0][22] == 0.2
    assert cursor.req_seeds[1].tolist()[1][0] == [15]
    assert cursor.req_base_len[1].tolist()[1] == 31


# ---------------------------------------------------------------------------
# 4. Static AST Audit: ZERO `.item()` Calls & Complete Call-Site Wiring
# ---------------------------------------------------------------------------


def test_ast_zero_dot_item_in_all_new_symbols_and_callsite_wiring():
    src = SGLANG_SPARSE_PATH.read_text(encoding="utf-8")
    tree = ast.parse(src)

    target_names = {
        "_sgl_extract_fa3_pt_seqlens_kernel",
        "_sgl_induction_cursor_boost_kernel",
        "_sgl_induction_cursor_extract_kernel",
        "_reset_native_fa3_cache",
        "_get_native_fa3_fn",
        "_can_use_native_fa3_gqa",
        "_build_fa3_page_table_and_seqlens",
        "_load_induction_cursor_proto",
        "InductionCursorState",
        "run_sgl_sparse_gqa_multi_q",
    }
    found = set()
    dot_item_hits = []

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.name in target_names:
            found.add(node.name)
            for child in ast.walk(node):
                if (
                    isinstance(child, ast.Call)
                    and isinstance(child.func, ast.Attribute)
                    and child.func.attr == "item"
                ):
                    dot_item_hits.append((node.name, getattr(child, "lineno", -1)))

    assert found == target_names, f"Missing expected symbols: {target_names - found}"
    assert dot_item_hits == [], f"Forbidden .item() calls found in new hot-path code: {dot_item_hits}"

    # Verify all 4 selector call sites pass cursor_state and prefill resets cursor slots
    assert src.count("cursor_state=(_STATE._induction_cursor if _INDUCTION_CURSOR else None),") == 4
    assert "_STATE._induction_cursor.reset_req_slots(" in src
    # Verify MTP GQA explicitly disables FA3 while main full-attn GQA gates on sorted/packed
    assert "sel_is_sorted_packed=False," in src
    assert "os.environ.get(\"STUDY_FLOOR\") != \"1\"" in src
    assert "and not _layer_uses_subpage(self, q_per_req)" in src
