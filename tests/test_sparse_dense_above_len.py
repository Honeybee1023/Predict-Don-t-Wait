"""CPU unit tests for SGLANG_SPARSE_DENSE_ABOVE_LEN per-request dense guard.

Verifies all 6 touchpoints across `sparseattn/decode/sglang_qwen38_sparse.py` and
`sparseattn/decode/_native_fa3_gqa.py` without requiring a GPU:
  1. Env parsing (`SGLANG_SPARSE_DENSE_ABOVE_LEN` default 0, empty/whitespace/negative clamping,
     positive ints) & `_SglangSparseRuntimeState` exposure / banner logging.
  2. Native FA3 guard (`_can_use_native_fa3_gqa` & `dispatch_native_fa3_gqa`) returning False
     when `dense_above_len > 0` and True when `0` (or omitted).
  3. AST & signature verification that all target Triton kernels define
     `DENSE_ABOVE_LEN: tl.constexpr = 0`, all production call sites forward
     `DENSE_ABOVE_LEN` / `dense_above_len`, `_fast_cpt` is gated off when `_dense_above > 0`,
     and zero host-GPU `.item()` syncs exist in the modified runtime helpers.
  4. CPU/mock runtime & math verification of per-request bypass predicates for mixed batches
     (`[1024, 50000, 179999, 180000, 220000]`), `compute_step_active_pos` (kernel & fallback),
     `_mask_dense_bypass_rsl_i32`, and `run_sgl_sparse_gqa_multi_q` dispatch arguments.
"""

from __future__ import annotations

import ast
import importlib
import inspect
from pathlib import Path
import sys
import types
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

SPARSE_PY = REPO_ROOT / "sparseattn" / "decode" / "sglang_qwen38_sparse.py"
FA3_PY = REPO_ROOT / "sparseattn" / "decode" / "_native_fa3_gqa.py"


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
                self._data = list(data._data)
                self.shape = tuple(data.shape)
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

    def stride(self, dim: int) -> int:
        return self._strides[dim]

    def to(self, dtype: _FakeDType) -> "_MiniTensor":
        if dtype is _DTYPES["int64"] or dtype is _DTYPES["int32"]:
            return _MiniTensor([int(x) for x in self._data], shape=self.shape, dtype=dtype, device=self.device)
        if dtype is _DTYPES["bool"]:
            return _MiniTensor([bool(x) for x in self._data], shape=self.shape, dtype=dtype, device=self.device)
        return _MiniTensor(list(self._data), shape=self.shape, dtype=dtype, device=self.device)

    def contiguous(self) -> "_MiniTensor":
        return self

    def view(self, *shape: int) -> "_MiniTensor":
        return _MiniTensor(self._data, shape=tuple(shape), dtype=self.dtype, device=self.device)

    def __getitem__(self, item: Any) -> "_MiniTensor":
        if isinstance(item, slice):
            start, stop, step = item.indices(self.shape[0])
            new_shape = (len(range(start, stop, step)),) + self.shape[1:]
            sub = self._data[start:stop:step] if len(self.shape) == 1 else self._data
            return _MiniTensor(sub, shape=new_shape, dtype=self.dtype, device=self.device)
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

    def __getitem__(self, grid):
        def _launcher(*args, **kwargs):
            self.calls.append((grid, args, kwargs))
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

    torch_mod.where = _where
    torch_mod.empty = lambda shape, dtype=_DTYPES["float32"], device="cpu": _MiniTensor(shape=shape, dtype=dtype, device=device)
    torch_mod.zeros = lambda shape, dtype=_DTYPES["float32"], device="cpu": _MiniTensor(shape=shape, dtype=dtype, device=device)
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
def loaded_mods():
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
        fa3_mod = importlib.import_module("sparseattn.decode._native_fa3_gqa")
        sp_mod = importlib.import_module("sparseattn.decode.sglang_qwen38_sparse")
        yield sp_mod, fa3_mod
    finally:
        for name, orig in saved.items():
            if orig is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = orig


# ---------------------------------------------------------------------------
# 1. Env parsing & _SglangSparseRuntimeState exposure
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw_val", "expected"),
    [
        (None, 0),
        ("", 0),
        ("   ", 0),
        ("0", 0),
        ("-1", 0),
        ("-180000", 0),
        ("1", 1),
        ("180000", 180000),
        (" 180000 ", 180000),
        ("262144", 262144),
    ],
)
def test_parse_sparse_dense_above_len(loaded_mods, monkeypatch, raw_val, expected):
    sp_mod, _ = loaded_mods
    if raw_val is None:
        monkeypatch.delenv("SGLANG_SPARSE_DENSE_ABOVE_LEN", raising=False)
    else:
        monkeypatch.setenv("SGLANG_SPARSE_DENSE_ABOVE_LEN", raw_val)
    assert sp_mod._parse_sparse_dense_above_len() == expected


def test_runtime_state_exposes_default_zero(loaded_mods):
    sp_mod, _ = loaded_mods
    st = sp_mod._SglangSparseRuntimeState()
    assert st.sparse_dense_above_len == 0
    assert hasattr(sp_mod._STATE, "sparse_dense_above_len")


# ---------------------------------------------------------------------------
# 2. Native FA3 guard tests
# ---------------------------------------------------------------------------


def _valid_fa3_kwargs(**overrides: Any) -> dict[str, Any]:
    base = dict(
        bs=4,
        q_per_req=4,
        h_local=6,
        hk_local=1,
        head_dim=256,
        k_eff=2048,
        dense_max_len=0,
        sel_is_sorted_packed=True,
        sink_tokens=4,
        local_window=124,
        q_is_bf16=True,
        k_is_bf16=True,
        v_is_bf16=True,
        enabled=True,
    )
    base.update(overrides)
    return base


def test_can_use_native_fa3_gqa_guard(loaded_mods):
    sp_mod, fa3_mod = loaded_mods
    # Default omitted -> True (exact backwards-compatible no-op)
    assert fa3_mod._can_use_native_fa3_gqa(**_valid_fa3_kwargs()) is True
    assert sp_mod._can_use_native_fa3_gqa(**_valid_fa3_kwargs()) is True

    # Explicit 0 / negative -> True
    assert fa3_mod._can_use_native_fa3_gqa(**_valid_fa3_kwargs(dense_above_len=0)) is True
    assert sp_mod._can_use_native_fa3_gqa(**_valid_fa3_kwargs(dense_above_len=0)) is True
    assert fa3_mod._can_use_native_fa3_gqa(**_valid_fa3_kwargs(dense_above_len=-1)) is True

    # Positive dense_above_len -> False (matches dense_max_len > k_eff)
    for thr in (1, 2048, 180000):
        assert fa3_mod._can_use_native_fa3_gqa(**_valid_fa3_kwargs(dense_above_len=thr)) is False
        assert sp_mod._can_use_native_fa3_gqa(**_valid_fa3_kwargs(dense_above_len=thr)) is False


def test_dispatch_native_fa3_gqa_blocked_when_dense_above_positive(loaded_mods):
    _, fa3_mod = loaded_mods
    bs, q_per_req, h_local, hk_local, d, k_eff = 2, 1, 6, 1, 256, 2048
    q_3d = _MiniTensor(shape=(bs * q_per_req, h_local, d), dtype=_DTYPES["bfloat16"])
    k_buf = _MiniTensor(shape=(64, hk_local, d), dtype=_DTYPES["bfloat16"])
    v_buf = _MiniTensor(shape=(64, hk_local, d), dtype=_DTYPES["bfloat16"])
    sel_packed = _MiniTensor(shape=(bs, hk_local, k_eff), dtype=_DTYPES["int64"])
    rsl = _MiniTensor([100, 200000], dtype=_DTYPES["int32"])
    tl = _MiniTensor([100, 200000], dtype=_DTYPES["int32"])
    out_3d = _MiniTensor(shape=(bs * q_per_req, h_local, d), dtype=_DTYPES["bfloat16"])

    called = {"n": 0}

    def _fake_fa3(*args, **kwargs):
        called["n"] += 1
        return None

    # Blocked when dense_above_len > 0
    handled = fa3_mod.dispatch_native_fa3_gqa(
        q_3d,
        k_buf,
        v_buf,
        sel_packed,
        rsl,
        tl,
        out_3d,
        q_per_req=q_per_req,
        scale=0.0625,
        dense_max_len=0,
        dense_above_len=180000,
        sel_is_sorted_packed=True,
        enabled=True,
        get_fa3_fn=lambda: (_fake_fa3, frozenset(("out",))),
    )
    assert handled is False
    assert called["n"] == 0

    # Allowed when dense_above_len == 0
    handled_zero = fa3_mod.dispatch_native_fa3_gqa(
        q_3d,
        k_buf,
        v_buf,
        sel_packed,
        rsl,
        tl,
        out_3d,
        q_per_req=q_per_req,
        scale=0.0625,
        dense_max_len=0,
        dense_above_len=0,
        sel_is_sorted_packed=True,
        enabled=True,
        get_fa3_fn=lambda: (_fake_fa3, frozenset(("out",))),
        build_pt_fn=lambda *a, **kw: (_MiniTensor(shape=(bs, k_eff)), _MiniTensor(shape=(bs,))),
    )
    assert handled_zero is True
    assert called["n"] == 1


# ---------------------------------------------------------------------------
# 3. AST & signature verification of all kernels & call sites
# ---------------------------------------------------------------------------


def _parse_ast(path: Path) -> ast.Module:
    return ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


def _find_func(tree: ast.AST, name: str) -> ast.FunctionDef:
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise AssertionError(f"Function {name!r} not found")


def _get_kw_names_in_calls(tree: ast.AST, target_name: str) -> list[tuple[int, set[str]]]:
    found: list[tuple[int, set[str]]] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        fn = node.func
        # Handle both direct `foo(...)` and Triton `foo[grid](...)` and `mod.foo(...)`
        if isinstance(fn, ast.Subscript):
            fn = fn.value
        name = None
        if isinstance(fn, ast.Name):
            name = fn.id
        elif isinstance(fn, ast.Attribute):
            name = fn.attr
        if name == target_name:
            kws = {kw.arg for kw in node.keywords if kw.arg is not None}
            found.append((node.lineno, kws))
    return found


def test_ast_all_kernels_and_call_sites_wire_dense_above_len():
    sp_tree = _parse_ast(SPARSE_PY)
    fa3_tree = _parse_ast(FA3_PY)

    # 3a. Every target Triton kernel defines DENSE_ABOVE_LEN: tl.constexpr = 0
    expected_kernels = [
        "_compute_step_active_pos_kernel",
        "_map_sgl_pos_to_packed_slot_pos_kernel",
        "_save_sel_packed_to_req_pool_kernel",
        "_build_mtp_shared_sparse_packed_kernel",
        "_sgl_sparse_gqa_d256_splitk_kernel",
        "_dg_mqa_build_bt_cl_kernel",
        "_dg_mqa_sink_local_inplace_kernel",
        "_dg_mqa_max_sink_local_kernel",
    ]
    for kname in expected_kernels:
        fdef = _find_func(sp_tree, kname)
        arg_names = [a.arg for a in fdef.args.args]
        assert "DENSE_ABOVE_LEN" in arg_names, f"{kname} missing DENSE_ABOVE_LEN parameter"
        idx = arg_names.index("DENSE_ABOVE_LEN")
        # Default must be 0
        default_offset = len(fdef.args.args) - len(fdef.args.defaults)
        assert idx >= default_offset, f"{kname}.DENSE_ABOVE_LEN must have default 0"
        default_node = fdef.args.defaults[idx - default_offset]
        assert isinstance(default_node, ast.Constant) and default_node.value == 0

    # 3b. Native FA3 helpers & run_sgl_sparse_gqa_multi_q define dense_above_len=0
    for tree, fname in [
        (fa3_tree, "_can_use_native_fa3_gqa"),
        (fa3_tree, "dispatch_native_fa3_gqa"),
        (sp_tree, "_can_use_native_fa3_gqa"),
        (sp_tree, "run_sgl_sparse_gqa_multi_q"),
    ]:
        fdef = _find_func(tree, fname)
        kw_names = [a.arg for a in fdef.args.kwonlyargs]
        assert "dense_above_len" in kw_names, f"{fname} missing kw-only dense_above_len"
        kidx = kw_names.index("dense_above_len")
        dnode = fdef.args.kw_defaults[kidx]
        assert isinstance(dnode, ast.Constant) and dnode.value == 0

    # 3c. All production call sites pass DENSE_ABOVE_LEN / dense_above_len
    self_test_line = _find_func(sp_tree, "_run_self_test").lineno
    prefill_fn = _find_func(sp_tree, "select_sgl_prefill_packed_chunks")
    prefill_lines = range(prefill_fn.lineno, prefill_fn.end_lineno + 1)

    for kernel_name, skip_lines in [
        ("_compute_step_active_pos_kernel", set()),
        ("_save_sel_packed_to_req_pool_kernel", set()),
        ("_dg_mqa_build_bt_cl_kernel", set()),
        ("_dg_mqa_sink_local_inplace_kernel", set()),
        ("_dg_mqa_max_sink_local_kernel", set()),
        ("_map_sgl_pos_to_packed_slot_pos_kernel", set(prefill_lines)),
        ("_build_mtp_shared_sparse_packed_kernel", set()),
        ("_sgl_sparse_gqa_d256_splitk_kernel", set()),
    ]:
        calls = [
            (ln, kws)
            for ln, kws in _get_kw_names_in_calls(sp_tree, kernel_name)
            if ln < self_test_line and ln not in skip_lines
        ]
        assert calls, f"No production call sites found for {kernel_name}"
        for ln, kws in calls:
            assert "DENSE_ABOVE_LEN" in kws, f"{kernel_name} call at line {ln} missing DENSE_ABOVE_LEN"

    # Production run_sgl_sparse_gqa_multi_q calls (MTP + main decode/verify)
    gqa_calls = [
        (ln, kws)
        for ln, kws in _get_kw_names_in_calls(sp_tree, "run_sgl_sparse_gqa_multi_q")
        if ln < self_test_line
    ]
    assert len(gqa_calls) == 2, f"Expected 2 production run_sgl_sparse_gqa_multi_q calls, got {gqa_calls}"
    for ln, kws in gqa_calls:
        assert "dense_above_len" in kws, f"run_sgl_sparse_gqa_multi_q call at line {ln} missing dense_above_len"

    # Zero `.item()` syncs in the modified runtime functions
    for fname in ("compute_step_active_pos", "run_sgl_sparse_gqa_multi_q", "_mask_dense_bypass_rsl_i32"):
        fdef = _find_func(sp_tree, fname)
        for node in ast.walk(fdef):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                assert node.func.attr != "item", f"Forbidden host-GPU .item() sync in {fname}"

    # `_fast_cpt` must be gated off when `_dense_above > 0` in both select and run_sr3
    src = SPARSE_PY.read_text(encoding="utf-8")
    assert src.count("_FAST_MAP_POS and _dense_above <= 0") == 2


# ---------------------------------------------------------------------------
# 4. Mixed-batch CPU/mock math & runtime dispatch tests
# ---------------------------------------------------------------------------


def _ref_per_request_decisions(
    raw_lens: list[int],
    total_lens: list[int],
    *,
    k_eff: int,
    sparse_min_len: int = 0,
    dense_above_len: int = 0,
    block_s: int = 128,
) -> dict[str, list[Any]]:
    """Exact Python mirror of all 5 Triton kernel per-request predicates."""
    k_thresh = max(k_eff, sparse_min_len)
    k_skip = k_thresh if k_thresh > k_eff else 0
    dense_max_len = k_thresh if k_thresh > k_eff else 0
    active_pos: list[int] = []
    n_tiles: list[int] = []
    n_pages: list[int] = []
    skip_map_and_clear_vlen: list[bool] = []
    use_dense_direct: list[bool] = []
    mtp_early_return: list[bool] = []

    for r, t in zip(raw_lens, total_lens):
        if r <= 0 or t <= 0:
            active_pos.append(-1)
            n_tiles.append(0)
            n_pages.append(0)
            skip_map_and_clear_vlen.append(False)
            use_dense_direct.append(False)
            mtp_early_return.append(True)
            continue

        is_dense_hi = (dense_above_len > 0) and (t >= dense_above_len)
        is_dense_lo = (k_skip > k_eff) and (t <= k_skip)
        active = (t > k_thresh) and (not is_dense_hi)
        active_pos.append(t - 1 if active else -1)
        n_tiles.append((t + block_s - 1) // block_s if active else 0)
        n_pages.append((t + 63) // 64 if active else 0)
        skip_map_and_clear_vlen.append(is_dense_lo or is_dense_hi)
        use_dense_direct.append(((dense_max_len > 0) and (t <= dense_max_len)) or is_dense_hi)
        mtp_early_return.append(
            ((dense_max_len > 0) and (t <= dense_max_len + 16)) or is_dense_hi
        )

    return {
        "active_pos": active_pos,
        "n_tiles": n_tiles,
        "n_pages": n_pages,
        "skip_map_and_clear_vlen": skip_map_and_clear_vlen,
        "use_dense_direct": use_dense_direct,
        "mtp_early_return": mtp_early_return,
    }


def test_mixed_batch_predicates_and_boundaries():
    raw_lens = [1024, 50000, 179999, 180000, 220000]
    total_lens = [1024, 50000, 179999, 180000, 220000]

    # Disabled (dense_above_len = 0): exact baseline behavior
    off = _ref_per_request_decisions(raw_lens, total_lens, k_eff=2048, sparse_min_len=0, dense_above_len=0)
    assert off["active_pos"] == [-1, 49999, 179998, 179999, 219999]
    assert off["use_dense_direct"] == [False, False, False, False, False]
    assert off["skip_map_and_clear_vlen"] == [False, False, False, False, False]

    # Enabled at 180000: 179999 stays sparse, >=180000 skips indexer/map/MTP and runs dense GQA
    on = _ref_per_request_decisions(raw_lens, total_lens, k_eff=2048, sparse_min_len=0, dense_above_len=180000)
    assert on["active_pos"] == [-1, 49999, 179998, -1, -1]
    assert on["n_tiles"][0] == 0 and on["n_tiles"][1] > 0 and on["n_tiles"][2] > 0
    assert on["n_tiles"][3] == 0 and on["n_tiles"][4] == 0
    assert on["n_pages"][3] == 0 and on["n_pages"][4] == 0
    assert on["skip_map_and_clear_vlen"] == [False, False, False, True, True]
    assert on["use_dense_direct"] == [False, False, False, True, True]
    assert on["mtp_early_return"] == [False, False, False, True, True]

    # Combined sparse_min_len=8192 + dense_above_len=180000: band-pass sparse on (8192, 180000)
    both = _ref_per_request_decisions(
        [1024, 8192, 8193, 50000, 179999, 180000, 220000],
        [1024, 8192, 8193, 50000, 179999, 180000, 220000],
        k_eff=2048,
        sparse_min_len=8192,
        dense_above_len=180000,
    )
    assert both["active_pos"] == [-1, -1, 8192, 49999, 179998, -1, -1]
    assert both["skip_map_and_clear_vlen"] == [True, True, False, False, False, True, True]
    assert both["use_dense_direct"] == [True, True, False, False, False, True, True]


def test_mask_dense_bypass_rsl_i32_mixed_batch(loaded_mods):
    sp_mod, _ = loaded_mods
    rsl = _MiniTensor([1024, 5000, 50000, 179999, 180000, 220000, 0], dtype=_DTYPES["int32"])
    tl = _MiniTensor([1024, 5000, 50000, 179999, 180000, 220000, 200000], dtype=_DTYPES["int32"])

    # No-op when k_skip <= k_eff and dense_above == 0 (returns identical object!)
    out_noop = sp_mod._mask_dense_bypass_rsl_i32(rsl, tl, k_eff=2048, k_skip=2048, dense_above=0)
    assert out_noop is rsl

    # Only dense_above=180000: keeps <=k_eff (1024) and sparse (5000..179999), zeros >=180000
    out_hi = sp_mod._mask_dense_bypass_rsl_i32(rsl, tl, k_eff=2048, k_skip=2048, dense_above=180000)
    assert out_hi.tolist() == [1024, 5000, 50000, 179999, 0, 0, 0]

    # Only k_skip=8192: zeros (2048, 8192], keeps <=2048 and >8192
    out_lo = sp_mod._mask_dense_bypass_rsl_i32(rsl, tl, k_eff=2048, k_skip=8192, dense_above=0)
    assert out_lo.tolist() == [1024, 0, 50000, 179999, 180000, 220000, 0]

    # Both k_skip=8192 and dense_above=180000
    out_both = sp_mod._mask_dense_bypass_rsl_i32(rsl, tl, k_eff=2048, k_skip=8192, dense_above=180000)
    assert out_both.tolist() == [1024, 0, 50000, 179999, 0, 0, 0]


def test_compute_step_active_pos_fallback_and_kernel_dispatch(loaded_mods):
    sp_mod, _ = loaded_mods
    st = sp_mod._SglangSparseRuntimeState()
    st.k_budget = 2048
    st.sparse_min_len = 2048

    rsl = _MiniTensor([1024, 50000, 179999, 180000, 220000, 0], dtype=_DTYPES["int32"])
    tl = _MiniTensor([1024, 50000, 179999, 180000, 220000, 50000], dtype=_DTYPES["int32"])

    # Eager fallback (no static buffer): dense_above=0
    st.sparse_dense_above_len = 0
    assert st.compute_step_active_pos(rsl, tl).tolist() == [-1, 49999, 179998, 179999, 219999, -1]

    # Eager fallback: dense_above=180000
    st.sparse_dense_above_len = 180000
    assert st.compute_step_active_pos(rsl, tl).tolist() == [-1, 49999, 179998, -1, -1, -1]

    # Static-buffer Triton kernel path: verify DENSE_ABOVE_LEN kwarg passed
    st._step_active_pos_buf = _MiniTensor(shape=(16,), dtype=_DTYPES["int64"], device="cpu")
    sp_mod._compute_step_active_pos_kernel.calls.clear()
    st.compute_step_active_pos(rsl, tl)
    assert len(sp_mod._compute_step_active_pos_kernel.calls) == 1
    _, _, kw = sp_mod._compute_step_active_pos_kernel.calls[-1]
    assert kw["DENSE_ABOVE_LEN"] == 180000


def test_run_sgl_sparse_gqa_multi_q_dense_above_dispatch(loaded_mods):
    sp_mod, _ = loaded_mods
    bs, q_per_req, h_local, hk_local, d, k_eff = 5, 4, 6, 1, 256, 2048
    q_3d = _MiniTensor(shape=(bs * q_per_req, h_local, d), dtype=_DTYPES["bfloat16"])
    k_buf = _MiniTensor(shape=(64, hk_local, d), dtype=_DTYPES["bfloat16"])
    v_buf = _MiniTensor(shape=(64, hk_local, d), dtype=_DTYPES["bfloat16"])
    sel_packed = _MiniTensor(shape=(bs, hk_local, k_eff), dtype=_DTYPES["int64"])
    rsl = _MiniTensor([1024, 50000, 179999, 180000, 220000], dtype=_DTYPES["int32"])
    tl = _MiniTensor([1024, 50000, 179999, 180000, 220000], dtype=_DTYPES["int32"])
    out_3d = _MiniTensor(shape=(bs * q_per_req, h_local, d), dtype=_DTYPES["bfloat16"])
    part_out = _MiniTensor(shape=(65536, 256), dtype=_DTYPES["float32"])
    part_ml = _MiniTensor(shape=(65536, 2), dtype=_DTYPES["float32"])
    rpi = _MiniTensor([0, 1, 2, 3, 4], dtype=_DTYPES["int32"])
    rtt = _MiniTensor(shape=(8, 262144), dtype=_DTYPES["int32"], strides=(262144, 1))

    # Case 1: Default disabled (0, 0) -> use_dense_bypass=False
    sp_mod._sgl_sparse_gqa_d256_splitk_kernel.calls.clear()
    sp_mod.run_sgl_sparse_gqa_multi_q(
        q_3d, k_buf, v_buf, sel_packed, rsl, tl, out_3d, part_out, part_ml,
        q_per_req=q_per_req, scale=0.0625, req_pool_indices=rpi, req_to_token=rtt,
        dense_max_len=0, dense_above_len=0, native_fa3_enabled=False,
    )
    _, args1, kw1 = sp_mod._sgl_sparse_gqa_d256_splitk_kernel.calls[-1]
    assert args1[6] is rsl and args1[7] is rsl and args1[19] == 1
    assert kw1["DENSE_MAX_LEN"] == 0 and kw1["DENSE_ABOVE_LEN"] == 0

    # Case 2: dense_above_len=180000, dense_max_len=0 -> use_dense_bypass=True, FA3 disabled even if requested
    sp_mod._sgl_sparse_gqa_d256_splitk_kernel.calls.clear()
    sp_mod.run_sgl_sparse_gqa_multi_q(
        q_3d, k_buf, v_buf, sel_packed, rsl, tl, out_3d, part_out, part_ml,
        q_per_req=q_per_req, scale=0.0625, req_pool_indices=rpi, req_to_token=rtt,
        dense_max_len=0, dense_above_len=180000,
        sel_is_sorted_packed=True, native_fa3_enabled=True,
    )
    _, args2, kw2 = sp_mod._sgl_sparse_gqa_d256_splitk_kernel.calls[-1]
    assert args2[6] is rpi and args2[7] is rtt and args2[19] == 262144
    assert kw2["DENSE_MAX_LEN"] == 0 and kw2["DENSE_ABOVE_LEN"] == 180000

    # Case 3: dense_max_len=2048 (== k_eff) + dense_above_len=180000 -> DENSE_MAX_LEN stays 0
    sp_mod._sgl_sparse_gqa_d256_splitk_kernel.calls.clear()
    sp_mod.run_sgl_sparse_gqa_multi_q(
        q_3d, k_buf, v_buf, sel_packed, rsl, tl, out_3d, part_out, part_ml,
        q_per_req=q_per_req, scale=0.0625, req_pool_indices=rpi, req_to_token=rtt,
        dense_max_len=2048, dense_above_len=180000, native_fa3_enabled=False,
    )
    _, args3, kw3 = sp_mod._sgl_sparse_gqa_d256_splitk_kernel.calls[-1]
    assert args3[6] is rpi and args3[7] is rtt and args3[19] == 262144
    assert kw3["DENSE_MAX_LEN"] == 0 and kw3["DENSE_ABOVE_LEN"] == 180000

    # Case 4: Both dense_max_len=8192 (> k_eff) + dense_above_len=180000
    sp_mod._sgl_sparse_gqa_d256_splitk_kernel.calls.clear()
    sp_mod.run_sgl_sparse_gqa_multi_q(
        q_3d, k_buf, v_buf, sel_packed, rsl, tl, out_3d, part_out, part_ml,
        q_per_req=q_per_req, scale=0.0625, req_pool_indices=rpi, req_to_token=rtt,
        dense_max_len=8192, dense_above_len=180000, native_fa3_enabled=False,
    )
    _, args4, kw4 = sp_mod._sgl_sparse_gqa_d256_splitk_kernel.calls[-1]
    assert args4[6] is rpi and args4[7] is rtt and args4[19] == 262144
    assert kw4["DENSE_MAX_LEN"] == 8192 and kw4["DENSE_ABOVE_LEN"] == 180000

    # Case 5: Missing req_pool_indices or req_to_token -> safe disable (no OOB)
    sp_mod._sgl_sparse_gqa_d256_splitk_kernel.calls.clear()
    sp_mod.run_sgl_sparse_gqa_multi_q(
        q_3d, k_buf, v_buf, sel_packed, rsl, tl, out_3d, part_out, part_ml,
        q_per_req=q_per_req, scale=0.0625, req_pool_indices=None, req_to_token=rtt,
        dense_max_len=0, dense_above_len=180000, native_fa3_enabled=False,
    )
    _, args5, kw5 = sp_mod._sgl_sparse_gqa_d256_splitk_kernel.calls[-1]
    assert args5[6] is rsl and args5[7] is rsl and args5[19] == 1
    assert kw5["DENSE_MAX_LEN"] == 0 and kw5["DENSE_ABOVE_LEN"] == 0
