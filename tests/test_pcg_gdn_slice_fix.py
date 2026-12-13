"""Pure-CPU unit tests for PR #9 Fix #1 (SGLANG_PCG_GDN_SLICE_EXTEND=1).

Verifies:
1. Default-off no-op & graceful missing-sglang fallback.
2. Idempotent install with single banner & zero double-wrapping.
3. Padded breakable-PCG replay (`ext=96, bkt=128` + TB2.1 shapes with NaN/Inf/garbage
   in `[ext:bkt]`) matches unpadded eager `ext` bit-for-bit on `[:, :ext]` and
   strictly zeroes `[:, ext:bkt]`.
4. Unpadded `ext == bkt` is a strict zero-copy pass-through (input/output object
   identity preserved, zero `new_zeros` allocations).
5. `TARGET_VERIFY`, CUDA stream capture (`is_current_stream_capturing() == True`),
   and edge cases (`extend_num_tokens` is `None`, `<= 0`, or `>= seq_len`) pass
   through safely.
6. Commutative composition with a second `GDNAttnBackend.forward_extend` wrapper
   (mirroring PR #15 `SGLANG_GDN_SYNCFREE_CHUNK_META=1`) in either install order.
7. Structural audit of `docs/upstream_prs/v0_5_17/pr9_breakable_pcg_gdn_eagle_fix.patch`
   (all 9 target files + all 39 FLA `padding_option="zero"` sites).
"""

from __future__ import annotations

import copy
import importlib.util
import logging
import math
import sys
import types
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterator, List, Optional, Tuple

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
PATCH_MODULE_PATH = REPO_ROOT / "sparseattn" / "decode" / "sglang_scheduler_patches.py"
PR9_PATCH_PATH = (
    REPO_ROOT / "docs" / "upstream_prs" / "v0_5_17" / "pr9_breakable_pcg_gdn_eagle_fix.patch"
)


# ---------------------------------------------------------------------------
# Lightweight pure-Python float tensor stub (zero external torch dependency)
# ---------------------------------------------------------------------------


def _zeros_nested(shape: Tuple[int, ...]) -> Any:
    if len(shape) == 0:
        return 0.0
    if len(shape) == 1:
        return [0.0] * shape[0]
    return [_zeros_nested(shape[1:]) for _ in range(shape[0])]


def _flatten(obj: Any) -> List[float]:
    if not isinstance(obj, list):
        return [float(obj)]
    out: List[float] = []
    for elem in obj:
        out.extend(_flatten(elem))
    return out


class FloatFakeTensor:
    """Minimal multi-dim float tensor supporting slicing, new_zeros, copy_, is_cuda."""

    new_zeros_calls: int = 0

    def __init__(
        self,
        data: Any,
        *,
        is_cuda: bool = False,
        dtype: str = "bfloat16",
    ):
        self._data = copy.deepcopy(data)
        self.is_cuda = is_cuda
        self.dtype = dtype

    @property
    def shape(self) -> Tuple[int, ...]:
        dims: List[int] = []
        cur: Any = self._data
        while isinstance(cur, list):
            dims.append(len(cur))
            if len(cur) == 0:
                break
            cur = cur[0]
        return tuple(dims)

    @property
    def ndim(self) -> int:
        return len(self.shape)

    def __getitem__(self, idx: Any) -> "FloatFakeTensor":
        if isinstance(idx, tuple):
            return _TensorSliceView(self, idx)
        if isinstance(idx, slice):
            return _TensorSliceView(self, (idx,))
        return FloatFakeTensor(self._data[idx], is_cuda=self.is_cuda, dtype=self.dtype)

    def new_zeros(self, shape: Tuple[int, ...]) -> "FloatFakeTensor":
        FloatFakeTensor.new_zeros_calls += 1
        return FloatFakeTensor(
            _zeros_nested(tuple(shape)), is_cuda=self.is_cuda, dtype=self.dtype
        )

    def data_ptr(self) -> int:
        return id(self._data)

    def numel(self) -> int:
        total = 1
        for d in self.shape:
            total *= d
        return total

    def view(self, *shape: Any) -> "FloatFakeTensor":
        return self

    def zero_(self) -> "FloatFakeTensor":
        def _zero_in_place(obj: Any) -> None:
            for i, elem in enumerate(obj):
                if isinstance(elem, list):
                    _zero_in_place(elem)
                else:
                    obj[i] = 0.0

        _zero_in_place(self._data)
        return self

    def tolist(self) -> Any:
        return copy.deepcopy(self._data)

    def flat(self) -> List[float]:
        return _flatten(self._data)


class _TensorSliceView(FloatFakeTensor):
    """Leading 1D `(slice,)` or 2D `(slice(None), slice)` view supporting `.copy_()` & `.zero_()`."""

    def __init__(self, parent: FloatFakeTensor, idx: Tuple[Any, ...]):
        self._parent = parent
        self._idx = idx
        sub = self._extract(parent._data, idx)
        super().__init__(sub, is_cuda=parent.is_cuda, dtype=parent.dtype)

    @staticmethod
    def _extract(data: Any, idx: Tuple[Any, ...]) -> Any:
        if not idx:
            return copy.deepcopy(data)
        head, *tail = idx
        if isinstance(head, slice):
            sliced = data[head]
            if not tail:
                return copy.deepcopy(sliced)
            return [_TensorSliceView._extract(row, tuple(tail)) for row in sliced]
        return _TensorSliceView._extract(data[head], tuple(tail))

    def copy_(self, src: FloatFakeTensor) -> "_TensorSliceView":
        src_data = src.tolist()
        if len(self._idx) == 1 and isinstance(self._idx[0], slice):
            self._parent._data[self._idx[0]] = copy.deepcopy(src_data)
            self._data = self._extract(self._parent._data, self._idx)
            return self
        assert len(self._idx) == 2
        s0, s1 = self._idx
        assert s0 == slice(None) and isinstance(s1, slice)
        assert len(self._parent._data) == len(src_data)
        for b_idx in range(len(src_data)):
            self._parent._data[b_idx][s1] = copy.deepcopy(src_data[b_idx])
        self._data = self._extract(self._parent._data, self._idx)
        return self

    def zero_(self) -> "_TensorSliceView":
        super().zero_()
        if len(self._idx) == 1 and isinstance(self._idx[0], slice):
            self._parent._data[self._idx[0]] = copy.deepcopy(self._data)
        elif len(self._idx) == 2 and self._idx[0] == slice(None) and isinstance(self._idx[1], slice):
            for b_idx in range(len(self._data)):
                self._parent._data[b_idx][self._idx[1]] = copy.deepcopy(self._data[b_idx])
        return self


def _load_patches_module() -> types.ModuleType:
    mod_name = "_test_pcg_gdn_slice_patches_mod"
    sys.modules.pop(mod_name, None)
    spec = importlib.util.spec_from_file_location(mod_name, PATCH_MODULE_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _make_inputs(
    ext: int,
    bkt: int,
    *,
    qkv_dim: int = 8,
    num_v_heads: int = 2,
    is_cuda: bool = False,
    poison_tail: bool = True,
) -> Tuple[FloatFakeTensor, FloatFakeTensor, FloatFakeTensor]:
    """Build deterministic `[bkt, ...]` tensors with optional NaN/Inf tail in `[ext:bkt]`."""
    qkv_rows: List[List[float]] = []
    a_rows: List[List[float]] = []
    b_rows: List[List[float]] = []
    for t in range(bkt):
        if t < ext:
            qkv_rows.append([float((t * 17 + d * 3) % 29) * 0.125 - 1.0 for d in range(qkv_dim)])
            a_rows.append([float((t * 7 + h * 5) % 13) * 0.1 - 0.5 for h in range(num_v_heads)])
            b_rows.append([float((t * 11 + h * 2) % 17) * 0.05 + 0.1 for h in range(num_v_heads)])
        elif poison_tail:
            # Mix NaN, +Inf, -Inf, and huge floats (simulating uninitialized GPU mempool)
            poison = [float("nan"), float("inf"), float("-inf"), 1e30]
            qkv_rows.append([poison[(t + d) % 4] for d in range(qkv_dim)])
            a_rows.append([poison[(t + h) % 4] for h in range(num_v_heads)])
            b_rows.append([poison[(t + h + 1) % 4] for h in range(num_v_heads)])
        else:
            qkv_rows.append([0.0] * qkv_dim)
            a_rows.append([0.0] * num_v_heads)
            b_rows.append([0.0] * num_v_heads)
    return (
        FloatFakeTensor(qkv_rows, is_cuda=is_cuda),
        FloatFakeTensor(a_rows, is_cuda=is_cuda),
        FloatFakeTensor(b_rows, is_cuda=is_cuda),
    )


def _simulate_gdn_extend_math(
    mixed_qkv: FloatFakeTensor,
    a: FloatFakeTensor,
    b: FloatFakeTensor,
    *,
    num_v_heads: int = 2,
    head_v_dim: int = 4,
) -> FloatFakeTensor:
    """Faithfully models GDN extend's chunk-64 contraction sensitivity to padded `[ext:bkt]` tail.

    Computes per-token output from `mixed_qkv`, `a`, `b` AND mixes a chunk-64 cross-token
    contraction term (mimicking FLA `chunk_fwd` / `wy_fast` / `chunk_delta_h` / `chunk_o`
    when `T = seq_len > ext` exposes uninitialized `[ext:bkt]` rows in the final partial
    chunk). When `seq_len == ext`, all rows are valid and the result matches eager bit-for-bit.
    """
    seq_len = mixed_qkv.shape[0]
    qkv_data = mixed_qkv.tolist()
    a_data = a.tolist()
    b_data = b.tolist()

    # Chunk-64 reduction mirrors partial-chunk contraction across all rows passed in.
    num_chunks = (seq_len + 63) // 64
    chunk_tail_mix: List[float] = []
    for c in range(num_chunks):
        lo = c * 64
        hi = min(seq_len, (c + 1) * 64)
        # Sum across all rows in this 64-token chunk (so NaN/Inf in [ext:bkt] poisons the chunk!)
        acc = 0.0
        for r in range(lo, hi):
            acc += qkv_data[r][0] * 1e-4 + a_data[r][0] * 1e-4 + b_data[r][0] * 1e-4
        chunk_tail_mix.append(acc)

    out_tokens: List[List[List[float]]] = []
    for t in range(seq_len):
        c_mix = chunk_tail_mix[t // 64]
        heads: List[List[float]] = []
        for h in range(num_v_heads):
            gate = a_data[t][h] + 0.5 * b_data[t][h]
            vec = [
                qkv_data[t][(h * head_v_dim + d) % len(qkv_data[t])] * (1.0 + gate)
                + c_mix * 0.0  # IEEE-754: 0.0 * NaN == NaN, 0.0 * Inf == NaN!
                + (c_mix if not math.isfinite(c_mix) else 0.0)
                for d in range(head_v_dim)
            ]
            heads.append(vec)
        out_tokens.append(heads)
    return FloatFakeTensor([out_tokens], is_cuda=mixed_qkv.is_cuda)


@contextmanager
def gdn_stub_environment(
    *,
    include_forward_extend: bool = True,
    cuda_capturing: bool = False,
) -> Iterator[SimpleNamespace]:
    """Install minimal fake `torch` and `sglang...gdn_backend` modules in `sys.modules`."""
    saved_modules = {}
    module_names = [
        "torch",
        "sglang",
        "sglang.srt",
        "sglang.srt.layers",
        "sglang.srt.layers.attention",
        "sglang.srt.layers.attention.linear",
        "sglang.srt.layers.attention.linear.gdn_backend",
    ]
    for name in module_names:
        if name in sys.modules:
            saved_modules[name] = sys.modules[name]

    state = SimpleNamespace(
        cuda_capturing=cuda_capturing,
        calls=[],
    )

    fake_torch = types.ModuleType("torch")
    fake_torch.Tensor = FloatFakeTensor
    fake_cuda = types.SimpleNamespace(
        is_current_stream_capturing=lambda: state.cuda_capturing,
    )
    fake_torch.cuda = fake_cuda

    class GDNAttnBackend:
        pass

    if include_forward_extend:

        def forward_extend(self, layer, forward_batch, mixed_qkv, a, b, **kwargs):
            out = _simulate_gdn_extend_math(mixed_qkv, a, b)
            state.calls.append(
                SimpleNamespace(
                    mixed_qkv=mixed_qkv,
                    a=a,
                    b=b,
                    kwargs=dict(kwargs),
                    raw_out=out,
                )
            )
            return out

        GDNAttnBackend.forward_extend = forward_extend

    sglang_pkg = types.ModuleType("sglang")
    srt_pkg = types.ModuleType("sglang.srt")
    layers_pkg = types.ModuleType("sglang.srt.layers")
    attn_pkg = types.ModuleType("sglang.srt.layers.attention")
    linear_pkg = types.ModuleType("sglang.srt.layers.attention.linear")
    gdn_mod = types.ModuleType("sglang.srt.layers.attention.linear.gdn_backend")
    gdn_mod.GDNAttnBackend = GDNAttnBackend
    linear_pkg.gdn_backend = gdn_mod

    sys.modules["torch"] = fake_torch
    sys.modules["sglang"] = sglang_pkg
    sys.modules["sglang.srt"] = srt_pkg
    sys.modules["sglang.srt.layers"] = layers_pkg
    sys.modules["sglang.srt.layers.attention"] = attn_pkg
    sys.modules["sglang.srt.layers.attention.linear"] = linear_pkg
    sys.modules["sglang.srt.layers.attention.linear.gdn_backend"] = gdn_mod

    try:
        state.GDNAttnBackend = GDNAttnBackend
        yield state
    finally:
        for name in module_names:
            if name in saved_modules:
                sys.modules[name] = saved_modules[name]
            else:
                sys.modules.pop(name, None)


def _make_forward_batch(
    extend_num_tokens: Optional[int],
    *,
    is_target_verify: bool = False,
) -> SimpleNamespace:
    return SimpleNamespace(
        forward_mode=SimpleNamespace(is_target_verify=lambda: is_target_verify),
        extend_num_tokens=extend_num_tokens,
    )


# ---------------------------------------------------------------------------
# 1. Default-off, missing-sglang fallback, and idempotent install
# ---------------------------------------------------------------------------


def test_default_off_noop_and_missing_sglang_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    patches = _load_patches_module()
    monkeypatch.delenv("SGLANG_PCG_GDN_SLICE_EXTEND", raising=False)

    with gdn_stub_environment() as env:
        orig_fn = env.GDNAttnBackend.forward_extend
        assert patches.install_sglang_scheduler_patches() is False
        assert patches.get_installed_patches()["pcg_gdn_slice_extend"] is False
        assert env.GDNAttnBackend.forward_extend is orig_fn

    # Missing forward_extend method -> graceful False
    monkeypatch.setenv("SGLANG_PCG_GDN_SLICE_EXTEND", "1")
    with gdn_stub_environment(include_forward_extend=False):
        assert patches.install_sglang_scheduler_patches() is False
        assert patches.get_installed_patches()["pcg_gdn_slice_extend"] is False

    # Missing sglang entirely -> graceful False
    assert patches.install_sglang_scheduler_patches() is False
    assert patches.get_installed_patches()["pcg_gdn_slice_extend"] is False


def test_idempotent_install_and_single_banner(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    patches = _load_patches_module()
    monkeypatch.setenv("SGLANG_PCG_GDN_SLICE_EXTEND", "1")

    with gdn_stub_environment() as env:
        with caplog.at_level(logging.INFO):
            assert patches.install_sglang_scheduler_patches() is True
            wrapped_once = env.GDNAttnBackend.forward_extend
            assert patches.install_sglang_scheduler_patches() is True
            assert env.GDNAttnBackend.forward_extend is wrapped_once
        banners = [
            rec.message
            for rec in caplog.records
            if "[sglang_scheduler_patches] Installed:" in rec.message
        ]
        assert len(banners) == 1
        assert "pcg_gdn_slice_extend" in banners[0]
        assert patches.get_installed_patches()["pcg_gdn_slice_extend"] is True


# ---------------------------------------------------------------------------
# 2. Padded ext < bkt with NaN/Inf garbage matches eager bit-for-bit
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("ext", "bkt"),
    [
        (96, 128),   # Classic non-64-aligned partial chunk (ext%64=32)
        (112, 128),  # TB2.1 T1.0 (ext%64=48)
        (80, 128),   # TB2.1 T1.1 (ext%64=16)
        (16, 128),   # TB2.1 T3.0..7 (ext%64=16, ext<=32 BT drift case)
        (192, 256),  # TB2.1 T2.1 (ext%64=0, pad=64)
        (248, 256),  # TB2.1 T2.2 (ext%64=56)
        (1, 64),     # Extreme 1-token extend in 64-token bucket
    ],
)
def test_padded_nan_tail_matches_eager_bit_for_bit_and_zeros_tail(
    monkeypatch: pytest.MonkeyPatch, ext: int, bkt: int
) -> None:
    patches = _load_patches_module()
    monkeypatch.setenv("SGLANG_PCG_GDN_SLICE_EXTEND", "1")

    with gdn_stub_environment() as env:
        backend = env.GDNAttnBackend()
        layer = SimpleNamespace(layer_id=0)
        qkv_eager, a_eager, b_eager = _make_inputs(ext, ext, poison_tail=False)
        qkv_pad, a_pad, b_pad = _make_inputs(ext, bkt, poison_tail=True)

        # Reference eager output before installing patch
        eager_out = backend.forward_extend(
            layer, _make_forward_batch(ext), qkv_eager, a_eager, b_eager
        )

        # Sanity check: unpatched padded call with ext%64 != 0 IS corrupted by NaN/Inf tail
        if ext % 64 != 0:
            broken_out = backend.forward_extend(
                layer, _make_forward_batch(ext), qkv_pad, a_pad, b_pad
            )
            broken_real_vals = broken_out[:, :ext].flat()
            assert any(math.isnan(v) for v in broken_real_vals), (
                "Sanity check failed: unpatched partial-chunk padded tail should corrupt real tokens"
            )

        # Install Fix #1
        env.calls.clear()
        assert patches.install_sglang_scheduler_patches() is True

        fixed_out = backend.forward_extend(
            layer, _make_forward_batch(ext), qkv_pad, a_pad, b_pad, extra_kw=42
        )

        # Underlying forward_extend saw EXACTLY [:ext] slices and forwarded kwargs
        assert len(env.calls) == 1
        assert env.calls[0].mixed_qkv.shape == (ext, qkv_pad.shape[1])
        assert env.calls[0].a.shape == (ext, a_pad.shape[1])
        assert env.calls[0].b.shape == (ext, b_pad.shape[1])
        assert env.calls[0].kwargs == {"extra_kw": 42}

        # Returned shape preserves bucket width (1, bkt, HV, V)
        assert fixed_out.shape == (1, bkt, 2, 4)

        # Real token slice [:, :ext] matches eager bit-for-bit (0 ULP)
        assert fixed_out[:, :ext].tolist() == eager_out.tolist()
        assert all(math.isfinite(v) for v in fixed_out[:, :ext].flat())

        # Padded tail [:, ext:bkt] is strictly 0.0 (no NaN, no Inf, no garbage)
        tail_vals = fixed_out[:, ext:].flat()
        assert len(tail_vals) == (bkt - ext) * 2 * 4
        assert all(v == 0.0 and not math.isnan(v) for v in tail_vals)


# ---------------------------------------------------------------------------
# 3. Zero-copy pass-through for unpadded, TARGET_VERIFY, capture, edge cases
# ---------------------------------------------------------------------------


def test_unpadded_ext_eq_bkt_is_zero_copy_passthrough(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    patches = _load_patches_module()
    monkeypatch.setenv("SGLANG_PCG_GDN_SLICE_EXTEND", "1")

    with gdn_stub_environment() as env:
        assert patches.install_sglang_scheduler_patches() is True
        backend = env.GDNAttnBackend()
        qkv, a, b = _make_inputs(96, 96, poison_tail=False)
        FloatFakeTensor.new_zeros_calls = 0

        out = backend.forward_extend(
            SimpleNamespace(layer_id=0), _make_forward_batch(96), qkv, a, b
        )

        assert len(env.calls) == 1
        assert env.calls[0].mixed_qkv is qkv
        assert env.calls[0].a is a
        assert env.calls[0].b is b
        assert out is env.calls[0].raw_out
        assert FloatFakeTensor.new_zeros_calls == 0


def test_target_verify_and_edge_extend_num_tokens_passthrough(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    patches = _load_patches_module()
    monkeypatch.setenv("SGLANG_PCG_GDN_SLICE_EXTEND", "1")

    with gdn_stub_environment() as env:
        assert patches.install_sglang_scheduler_patches() is True
        backend = env.GDNAttnBackend()
        qkv, a, b = _make_inputs(64, 64, poison_tail=False)

        for fb in (
            _make_forward_batch(32, is_target_verify=True),
            _make_forward_batch(None),
            _make_forward_batch(0),
            _make_forward_batch(-4),
            _make_forward_batch(128),
        ):
            env.calls.clear()
            FloatFakeTensor.new_zeros_calls = 0
            out = backend.forward_extend(SimpleNamespace(layer_id=0), fb, qkv, a, b)
            assert env.calls[0].mixed_qkv is qkv
            assert out is env.calls[0].raw_out
            assert FloatFakeTensor.new_zeros_calls == 0


def test_cuda_stream_capture_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    patches = _load_patches_module()
    monkeypatch.setenv("SGLANG_PCG_GDN_SLICE_EXTEND", "1")

    with gdn_stub_environment(cuda_capturing=True) as env:
        assert patches.install_sglang_scheduler_patches() is True
        backend = env.GDNAttnBackend()
        qkv, a, b = _make_inputs(96, 128, is_cuda=True, poison_tail=True)

        # During capture: do NOT slice dynamically
        FloatFakeTensor.new_zeros_calls = 0
        out_cap = backend.forward_extend(
            SimpleNamespace(layer_id=0), _make_forward_batch(96), qkv, a, b
        )
        assert env.calls[-1].mixed_qkv is qkv
        assert out_cap is env.calls[-1].raw_out
        assert FloatFakeTensor.new_zeros_calls == 0

        # Outside capture (breakable PCG replay on CUDA): DO slice & zero-pad tail
        env.cuda_capturing = False
        out_replay = backend.forward_extend(
            SimpleNamespace(layer_id=0), _make_forward_batch(96), qkv, a, b
        )
        assert env.calls[-1].mixed_qkv.shape == (96, qkv.shape[1])
        assert out_replay.shape == (1, 128, 2, 4)
        assert all(math.isfinite(v) for v in out_replay[:, :96].flat())
        assert all(v == 0.0 for v in out_replay[:, 96:].flat())
        assert FloatFakeTensor.new_zeros_calls == 1


# ---------------------------------------------------------------------------
# 4. Commutative composition with PR #15-style forward_extend wrapper
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("order", ["pr9_first", "pr15_first"])
def test_composes_commutatively_with_pr15_forward_extend_wrapper(
    monkeypatch: pytest.MonkeyPatch, order: str
) -> None:
    patches = _load_patches_module()
    monkeypatch.setenv("SGLANG_PCG_GDN_SLICE_EXTEND", "1")

    def _install_fake_pr15_wrapper(cls: type, seen_tags: List[str]) -> None:
        orig = cls.forward_extend

        def _wrapped(self, layer, forward_batch, mixed_qkv, a, b, **kwargs):
            seen_tags.append(f"pr15_enter:{mixed_qkv.shape[0]}")
            return orig(self, layer, forward_batch, mixed_qkv, a, b, **kwargs)

        cls.forward_extend = _wrapped

    with gdn_stub_environment() as env:
        seen_tags: List[str] = []
        if order == "pr9_first":
            assert patches.install_pcg_gdn_slice_extend() is True
            _install_fake_pr15_wrapper(env.GDNAttnBackend, seen_tags)
        else:
            _install_fake_pr15_wrapper(env.GDNAttnBackend, seen_tags)
            assert patches.install_pcg_gdn_slice_extend() is True

        backend = env.GDNAttnBackend()
        qkv_eager, a_eager, b_eager = _make_inputs(96, 96, poison_tail=False)
        qkv_pad, a_pad, b_pad = _make_inputs(96, 128, poison_tail=True)

        eager_out = backend.forward_extend(
            SimpleNamespace(layer_id=0), _make_forward_batch(96), qkv_eager, a_eager, b_eager
        )
        pad_out = backend.forward_extend(
            SimpleNamespace(layer_id=0), _make_forward_batch(96), qkv_pad, a_pad, b_pad
        )

        assert len(seen_tags) == 2
        assert env.calls[-1].mixed_qkv.shape == (96, qkv_pad.shape[1])
        assert pad_out.shape == (1, 128, 2, 4)
        assert pad_out[:, :96].tolist() == eager_out.tolist()
        assert all(v == 0.0 for v in pad_out[:, 96:].flat())


# ---------------------------------------------------------------------------
# 5. RadixAttention.forward & PrefillCudaGraphRunner.load_batch PCG tests
# ---------------------------------------------------------------------------


@contextmanager
def radix_attention_stub_environment() -> Iterator[SimpleNamespace]:
    """Install minimal fake `torch`, `radix_attention`, and `prefill_cuda_graph_runner`."""
    saved_modules = {}
    module_names = [
        "torch",
        "sglang",
        "sglang.srt",
        "sglang.srt.layers",
        "sglang.srt.layers.radix_attention",
        "sglang.srt.model_executor",
        "sglang.srt.model_executor.runner",
        "sglang.srt.model_executor.runner.prefill_cuda_graph_runner",
    ]
    for name in module_names:
        if name in sys.modules:
            saved_modules[name] = sys.modules[name]

    state = SimpleNamespace(
        context=None,
        in_breakable=True,
        backend_calls=[],
        kv_pool={},  # slot_id -> list[row]
        output_poison=True,
    )

    fake_torch = types.ModuleType("torch")
    fake_torch.Tensor = FloatFakeTensor
    fake_torch.cuda = SimpleNamespace(is_current_stream_capturing=lambda: False)

    def _empty_like(t: FloatFakeTensor, dtype: Any = None) -> FloatFakeTensor:
        if state.output_poison:
            rows = [
                [float("nan"), float("inf"), float("-inf"), 1e30][: t.shape[1]]
                for _ in range(t.shape[0])
            ]
        else:
            rows = [[0.0] * t.shape[1] for _ in range(t.shape[0])]
        return FloatFakeTensor(rows, is_cuda=t.is_cuda, dtype=dtype or t.dtype)

    fake_torch.empty_like = _empty_like

    class _FakeFA3Backend:
        def forward(
            self,
            query,
            key,
            value,
            attention_layer,
            forward_batch,
            save_kv_cache,
            **kwargs,
        ):
            # Mirror set_kv_buffer: write every k row at forward_batch.out_cache_loc[i]
            locs = forward_batch.out_cache_loc.tolist()
            if save_kv_cache and key is not None:
                k_rows = key.tolist()
                assert len(locs) >= len(k_rows)
                for loc, k_row in zip(locs, k_rows):
                    state.kv_pool[int(loc)] = list(k_row)

            # Mirror FA3 output: deterministic function of q, k, v rows
            q_rows = query.tolist()
            k_rows = key.tolist() if key is not None else q_rows
            v_rows = value.tolist() if value is not None else q_rows
            out_rows = []
            for i in range(len(q_rows)):
                kr = k_rows[i] if i < len(k_rows) else [0.0] * len(q_rows[i])
                vr = v_rows[i] if i < len(v_rows) else [0.0] * len(q_rows[i])
                out_rows.append([q_rows[i][d] + 0.5 * kr[d] + 0.25 * vr[d] for d in range(len(q_rows[i]))])
            ret = FloatFakeTensor(out_rows, is_cuda=query.is_cuda, dtype=query.dtype)

            state.backend_calls.append(
                SimpleNamespace(
                    q_len=query.shape[0],
                    k_len=key.shape[0] if key is not None else None,
                    v_len=value.shape[0] if value is not None else None,
                    out_cache_loc=list(locs),
                    attn_output_len=(
                        forward_batch._attn_output.shape[0]
                        if getattr(forward_batch, "_attn_output", None) is not None
                        else None
                    ),
                    kwargs={
                        k: (v.shape[0] if isinstance(v, FloatFakeTensor) else v)
                        for k, v in kwargs.items()
                    },
                    num_token_non_padded_cpu=forward_batch.num_token_non_padded_cpu,
                )
            )
            if getattr(forward_batch, "mha_return_lse", False):
                lse = FloatFakeTensor(
                    [[float(i) * 0.1] for i in range(query.shape[0])],
                    is_cuda=query.is_cuda,
                )
                return ret, lse
            return ret

    backend = _FakeFA3Backend()
    radix_mod = types.ModuleType("sglang.srt.layers.radix_attention")
    radix_mod.get_tc_piecewise_forward_context = lambda: state.context
    radix_mod.get_attn_backend = lambda: backend
    radix_mod.is_in_breakable_cuda_graph = lambda: state.in_breakable

    def _eager_on_graph(enable: bool):
        def _dec(fn):
            def _wrap(*args, **kwargs):
                return fn(*args, **kwargs)

            _wrap.__wrapped__ = fn
            return _wrap

        return _dec

    radix_mod.eager_on_graph = _eager_on_graph

    def _zero_padded_pcg_tail(buf: FloatFakeTensor, context: Any) -> None:
        pcg_static_tokens = context.num_tokens
        actual_tokens = context.raw_num_tokens
        if (
            pcg_static_tokens is not None
            and actual_tokens is not None
            and pcg_static_tokens > actual_tokens
        ):
            buf[actual_tokens:].zero_()

    radix_mod._zero_padded_pcg_tail = _zero_padded_pcg_tail

    def _unified_attention_with_output_impl(
        query,
        key,
        value,
        output,
        save_kv_cache,
        layer_id,
        use_mha_companion,
        return_lse,
        *,
        key_value_num_tokens=None,
        q_rope=None,
        k_rope=None,
        topk_indices=None,
    ):
        context = radix_mod.get_tc_piecewise_forward_context()
        forward_batch = context.forward_batch
        attention_layer = context.attention_layers[layer_id]
        real_query_num_tokens = forward_batch.num_token_non_padded_cpu
        if key_value_num_tokens is None:
            key_value_num_tokens = real_query_num_tokens

        query = query[:real_query_num_tokens]
        if key is not None:
            key = key[:key_value_num_tokens]
        if value is not None:
            value = value[:key_value_num_tokens]

        kwargs = {}
        if q_rope is not None:
            kwargs["q_rope"] = q_rope[:real_query_num_tokens]
        if k_rope is not None:
            kwargs["k_rope"] = k_rope[:key_value_num_tokens]
        if topk_indices is not None:
            kwargs["topk_indices"] = topk_indices[:real_query_num_tokens]

        original_out_cache_loc = forward_batch.out_cache_loc
        forward_batch.out_cache_loc = original_out_cache_loc[:real_query_num_tokens]
        forward_batch._attn_output = output[:real_query_num_tokens]

        ret = radix_mod.get_attn_backend().forward(
            query,
            key,
            value,
            attention_layer,
            forward_batch,
            save_kv_cache,
            **kwargs,
        )
        forward_batch.out_cache_loc = original_out_cache_loc

        lse = None
        if return_lse:
            ret, lse = ret

        if ret.data_ptr() != output.data_ptr():
            output[:real_query_num_tokens].view(ret.shape).copy_(ret)

        radix_mod._zero_padded_pcg_tail(output, context)
        if lse is not None and lse.shape[0] != output.shape[0]:
            padded_lse = lse.new_zeros((output.shape[0], *lse.shape[1:]))
            padded_lse[:real_query_num_tokens].copy_(lse)
            lse = padded_lse
        return lse

    radix_mod._unified_attention_with_output_impl = _unified_attention_with_output_impl

    def unified_attention_with_output(
        query, key, value, output, save_kv_cache, layer_id, *, use_mha_companion=False, **kwargs
    ):
        # Dynamic global lookup mirrors real SGLang custom-op dispatch
        radix_mod._unified_attention_with_output_impl(
            query, key, value, output, save_kv_cache, layer_id, use_mha_companion, False, **kwargs
        )

    def unified_attention_with_output_and_lse(
        query, key, value, output, save_kv_cache, layer_id, *, use_mha_companion=False, **kwargs
    ):
        return radix_mod._unified_attention_with_output_impl(
            query, key, value, output, save_kv_cache, layer_id, use_mha_companion, True, **kwargs
        )

    radix_mod.unified_attention_with_output = unified_attention_with_output
    radix_mod.unified_attention_with_output_and_lse = unified_attention_with_output_and_lse
    radix_mod.breakable_unified_attention_with_output = _eager_on_graph(True)(
        unified_attention_with_output
    )
    radix_mod.breakable_unified_attention_with_output_and_lse = _eager_on_graph(True)(
        unified_attention_with_output_and_lse
    )

    def attention_with_output_extra_kwargs(
        query, key, value, output, save_kv_cache, layer_id, extra_kwargs
    ):
        context = radix_mod.get_tc_piecewise_forward_context()
        forward_batch = context.forward_batch
        attention_layer = context.attention_layers[layer_id]
        real_num_tokens = forward_batch.num_token_non_padded_cpu

        query = query[:real_num_tokens]
        if key is not None:
            key = key[:real_num_tokens]
        if value is not None:
            value = value[:real_num_tokens]

        kwargs = dict(extra_kwargs)
        aux_tensors = kwargs.get("aux_tensors")
        if aux_tensors is not None:
            kwargs["aux_tensors"] = [t[:real_num_tokens] for t in aux_tensors]

        original_out_cache_loc = forward_batch.out_cache_loc
        forward_batch.out_cache_loc = original_out_cache_loc[:real_num_tokens]
        forward_batch._attn_output = output[:real_num_tokens]
        ret = radix_mod.get_attn_backend().forward(
            query, key, value, attention_layer, forward_batch, save_kv_cache, **kwargs
        )
        forward_batch.out_cache_loc = original_out_cache_loc
        if ret.data_ptr() != output.data_ptr():
            output[:real_num_tokens].view(ret.shape).copy_(ret)
        radix_mod._zero_padded_pcg_tail(output, context)

    radix_mod.attention_with_output_extra_kwargs = attention_with_output_extra_kwargs
    radix_mod.breakable_attention_with_output_extra_kwargs = _eager_on_graph(True)(
        attention_with_output_extra_kwargs
    )

    class RadixAttention:
        def __init__(self, layer_id: int = 0):
            self.layer_id = layer_id

        def forward(
            self,
            q,
            k,
            v,
            forward_batch,
            save_kv_cache: bool = True,
            key_value_num_tokens: Optional[int] = None,
            **kwargs,
        ):
            context = radix_mod.get_tc_piecewise_forward_context()
            if forward_batch.forward_mode.is_extend() and context is not None:
                output = fake_torch.empty_like(q)
                if "aux_tensors" in kwargs or "score_mod" in kwargs:
                    op = (
                        radix_mod.breakable_attention_with_output_extra_kwargs
                        if radix_mod.is_in_breakable_cuda_graph()
                        else radix_mod.attention_with_output_extra_kwargs
                    )
                    op(q, k, v, output, save_kv_cache, self.layer_id, kwargs)
                    return output
                return_lse = bool(getattr(forward_batch, "mha_return_lse", False))
                if radix_mod.is_in_breakable_cuda_graph():
                    op = (
                        radix_mod.breakable_unified_attention_with_output_and_lse
                        if return_lse
                        else radix_mod.breakable_unified_attention_with_output
                    )
                else:
                    op = (
                        radix_mod.unified_attention_with_output_and_lse
                        if return_lse
                        else radix_mod.unified_attention_with_output
                    )
                lse = op(
                    q,
                    k,
                    v,
                    output,
                    save_kv_cache,
                    self.layer_id,
                    key_value_num_tokens=key_value_num_tokens,
                    **kwargs,
                )
                if return_lse:
                    return output, lse
                return output
            return radix_mod.get_attn_backend().forward(
                q, k, v, self, forward_batch, save_kv_cache, **kwargs
            )

    radix_mod.RadixAttention = RadixAttention

    class PrefillCudaGraphRunner:
        def __init__(self):
            self.raw_num_tokens = 0

        def load_batch(self, forward_batch, **kwargs):
            self.raw_num_tokens = len(forward_batch.input_ids)
            return SimpleNamespace(
                num_token_non_padded_cpu=forward_batch.num_token_non_padded_cpu,
                raw_len=self.raw_num_tokens,
            )

    pcg_runner_mod = types.ModuleType(
        "sglang.srt.model_executor.runner.prefill_cuda_graph_runner"
    )
    pcg_runner_mod.PrefillCudaGraphRunner = PrefillCudaGraphRunner

    sglang_pkg = types.ModuleType("sglang")
    srt_pkg = types.ModuleType("sglang.srt")
    layers_pkg = types.ModuleType("sglang.srt.layers")
    layers_pkg.radix_attention = radix_mod
    me_pkg = types.ModuleType("sglang.srt.model_executor")
    runner_pkg = types.ModuleType("sglang.srt.model_executor.runner")
    runner_pkg.prefill_cuda_graph_runner = pcg_runner_mod

    sys.modules["torch"] = fake_torch
    sys.modules["sglang"] = sglang_pkg
    sys.modules["sglang.srt"] = srt_pkg
    sys.modules["sglang.srt.layers"] = layers_pkg
    sys.modules["sglang.srt.layers.radix_attention"] = radix_mod
    sys.modules["sglang.srt.model_executor"] = me_pkg
    sys.modules["sglang.srt.model_executor.runner"] = runner_pkg
    sys.modules["sglang.srt.model_executor.runner.prefill_cuda_graph_runner"] = (
        pcg_runner_mod
    )

    try:
        state.radix_mod = radix_mod
        state.RadixAttention = RadixAttention
        state.PrefillCudaGraphRunner = PrefillCudaGraphRunner
        yield state
    finally:
        for name in module_names:
            if name in saved_modules:
                sys.modules[name] = saved_modules[name]
            else:
                sys.modules.pop(name, None)


def _make_qkv_and_locs(
    raw: int,
    bkt: int,
    *,
    dim: int = 4,
    poison_tail: bool = True,
) -> Tuple[FloatFakeTensor, FloatFakeTensor, FloatFakeTensor, FloatFakeTensor]:
    q_rows, k_rows, v_rows, locs = [], [], [], []
    for t in range(bkt):
        if t < raw:
            q_rows.append([float((t * 13 + d) % 19) * 0.1 for d in range(dim)])
            k_rows.append([float((t * 7 + d * 3) % 17) * 0.1 + 0.5 for d in range(dim)])
            v_rows.append([float((t * 5 + d * 2) % 11) * 0.1 - 0.25 for d in range(dim)])
            locs.append(t + 1)  # Real KV slots start at 1 (slot 0 is reserved/dummy)
        else:
            if poison_tail:
                poison = [float("nan"), float("inf"), float("-inf"), 1e30]
                q_rows.append([poison[(t + d) % 4] for d in range(dim)])
                k_rows.append([poison[(t + d + 1) % 4] for d in range(dim)])
                v_rows.append([poison[(t + d + 2) % 4] for d in range(dim)])
            else:
                q_rows.append([0.0] * dim)
                k_rows.append([0.0] * dim)
                v_rows.append([0.0] * dim)
            locs.append(0)  # PaddingPolicy.ZERO pads out_cache_loc tail with 0
    return (
        FloatFakeTensor(q_rows),
        FloatFakeTensor(k_rows),
        FloatFakeTensor(v_rows),
        FloatFakeTensor(locs),
    )


@pytest.mark.parametrize(
    ("raw", "bkt"),
    [
        (65, 128),   # Non-64-aligned short extend
        (96, 128),   # ext % 64 == 32
        (128, 256),  # ext % 64 == 0 (mirrors T3.0 7808->8192 where GDN alone wasn't enough!)
        (208, 256),  # Scaled T1.0 (4144->8192)
        (1, 64),     # Extreme 1-token extend in 64-token bucket
    ],
)
def test_radix_attention_forward_padded_slices_qkv_and_out_cache_loc_and_zeros_tail(
    monkeypatch: pytest.MonkeyPatch, raw: int, bkt: int
) -> None:
    patches = _load_patches_module()
    monkeypatch.setenv("SGLANG_PCG_GDN_SLICE_EXTEND", "1")

    with radix_attention_stub_environment() as env:
        attn = env.RadixAttention(layer_id=0)
        q_eager, k_eager, v_eager, loc_eager = _make_qkv_and_locs(raw, raw, poison_tail=False)
        q_pad, k_pad, v_pad, loc_pad = _make_qkv_and_locs(raw, bkt, poison_tail=True)

        # Reference unpadded eager output (context=None)
        fb_eager = SimpleNamespace(
            forward_mode=SimpleNamespace(is_extend=lambda: True),
            out_cache_loc=loc_eager,
            num_token_non_padded_cpu=None,
            mha_return_lse=False,
        )
        env.context = None
        eager_out = attn.forward(q_eager, k_eager, v_eager, fb_eager, save_kv_cache=True)
        eager_kv_snapshot = copy.deepcopy(env.kv_pool)
        assert 0 not in eager_kv_snapshot

        # Sanity check BEFORE patch: num_token_non_padded_cpu is None -> full [bkt] passed
        # to FA3 and padded out_cache_loc tail writes garbage into KV slot 0!
        fb_pcg = SimpleNamespace(
            forward_mode=SimpleNamespace(is_extend=lambda: True),
            out_cache_loc=loc_pad,
            num_token_non_padded_cpu=None,
            mha_return_lse=False,
        )
        env.context = SimpleNamespace(
            forward_batch=fb_pcg,
            attention_layers={0: attn},
            num_tokens=bkt,
            raw_num_tokens=raw,
        )
        env.kv_pool.clear()
        env.backend_calls.clear()
        attn.forward(q_pad, k_pad, v_pad, fb_pcg, save_kv_cache=True)
        assert env.backend_calls[-1].q_len == bkt
        assert env.backend_calls[-1].k_len == bkt
        assert len(env.backend_calls[-1].out_cache_loc) == bkt
        assert 0 in env.kv_pool, "Unpatched PCG should have polluted KV cache slot 0!"

        # Install PR #9 runtime hook under SGLANG_PCG_GDN_SLICE_EXTEND=1
        assert patches.install_sglang_scheduler_patches() is True
        env.kv_pool.clear()
        env.backend_calls.clear()

        q_rope = FloatFakeTensor([[float(t)] for t in range(bkt)])
        k_rope = FloatFakeTensor([[float(t) + 0.5] for t in range(bkt)])
        topk_indices = FloatFakeTensor([[t] for t in range(bkt)])
        fixed_out = attn.forward(
            q_pad,
            k_pad,
            v_pad,
            fb_pcg,
            save_kv_cache=True,
            q_rope=q_rope,
            k_rope=k_rope,
            topk_indices=topk_indices,
        )

        # FA3 backend saw exact [:raw] slices for q, k, v, out_cache_loc, _attn_output, & kwargs
        call = env.backend_calls[-1]
        assert call.q_len == raw
        assert call.k_len == raw
        assert call.v_len == raw
        assert call.attn_output_len == raw
        assert call.out_cache_loc == list(range(1, raw + 1))
        assert call.kwargs == {"q_rope": raw, "k_rope": raw, "topk_indices": raw}
        assert call.num_token_non_padded_cpu == raw

        # KV cache matches unpadded eager bit-for-bit and slot 0 was NEVER touched
        assert 0 not in env.kv_pool
        assert env.kv_pool == eager_kv_snapshot

        # Returned output keeps bucket shape (bkt, dim), [:raw] matches eager bit-for-bit,
        # and [raw:bkt] is strictly zeroed (zero NaN/Inf mempool garbage)
        assert fixed_out.shape == (bkt, 4)
        assert fixed_out[:raw].tolist() == eager_out.tolist()
        assert all(v == 0.0 and not math.isnan(v) for v in fixed_out[raw:].flat())

        # ForwardBatch fields restored cleanly after call
        assert fb_pcg.out_cache_loc is loc_pad
        assert fb_pcg.num_token_non_padded_cpu is None


def test_radix_attention_preserves_explicit_kv_num_tokens_dp_count_lse_and_extra_kwargs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    patches = _load_patches_module()
    monkeypatch.setenv("SGLANG_PCG_GDN_SLICE_EXTEND", "1")

    with radix_attention_stub_environment() as env:
        assert patches.install_sglang_scheduler_patches() is True
        # Idempotent second install does not double-wrap
        wrapped_impl = env.radix_mod._unified_attention_with_output_impl
        wrapped_extra = env.radix_mod.attention_with_output_extra_kwargs
        assert patches.install_pcg_gdn_slice_extend() is True
        assert env.radix_mod._unified_attention_with_output_impl is wrapped_impl
        assert env.radix_mod.attention_with_output_extra_kwargs is wrapped_extra

        attn = env.RadixAttention(layer_id=0)
        q_pad, k_pad, v_pad, loc_pad = _make_qkv_and_locs(64, 128, poison_tail=False)

        # 1. Explicit prefix-MHA key_value_num_tokens=96 must NOT be overwritten by raw=64
        fb = SimpleNamespace(
            forward_mode=SimpleNamespace(is_extend=lambda: True),
            out_cache_loc=loc_pad,
            num_token_non_padded_cpu=None,
            mha_return_lse=True,
        )
        env.context = SimpleNamespace(
            forward_batch=fb,
            attention_layers={0: attn},
            num_tokens=128,
            raw_num_tokens=64,
        )
        out, lse = attn.forward(
            q_pad, k_pad, v_pad, fb, save_kv_cache=False, key_value_num_tokens=96
        )
        assert env.backend_calls[-1].q_len == 64
        assert env.backend_calls[-1].k_len == 96
        assert env.backend_calls[-1].v_len == 96
        assert out.shape == (128, 4)
        assert lse.shape == (128, 1)
        assert all(v == 0.0 for v in lse[64:].flat())

        # 2. Existing DP num_token_non_padded_cpu=40 (< raw=64) must NOT be overridden
        fb.num_token_non_padded_cpu = 40
        fb.mha_return_lse = False
        attn.forward(q_pad, k_pad, v_pad, fb, save_kv_cache=False)
        assert env.backend_calls[-1].q_len == 40
        assert fb.num_token_non_padded_cpu == 40

        # 3. Extra-kwargs breakable path slices q/k/v/out_cache_loc/aux_tensors to [:raw]
        fb.num_token_non_padded_cpu = None
        aux = [FloatFakeTensor([[float(i)] for i in range(128)])]
        out_extra = attn.forward(
            q_pad, k_pad, v_pad, fb, save_kv_cache=False, aux_tensors=aux
        )
        assert env.backend_calls[-1].q_len == 64
        assert env.backend_calls[-1].k_len == 64
        assert len(env.backend_calls[-1].out_cache_loc) == 64
        assert env.backend_calls[-1].kwargs["aux_tensors"][0].shape == (64, 1)
        assert all(v == 0.0 for v in out_extra[64:].flat())
        assert fb.num_token_non_padded_cpu is None

        # 4. Capture-time (raw_num_tokens=None) & unpadded (raw==bkt) pass through untouched
        for raw_n in (None, 128):
            env.context.raw_num_tokens = raw_n
            env.context.num_tokens = None if raw_n is None else 128
            attn.forward(q_pad, k_pad, v_pad, fb, save_kv_cache=False)
            assert env.backend_calls[-1].q_len == 128


def test_prefill_cuda_graph_runner_load_batch_backfills_non_padded_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    patches = _load_patches_module()
    monkeypatch.setenv("SGLANG_PCG_GDN_SLICE_EXTEND", "1")

    with radix_attention_stub_environment() as env:
        assert patches.install_sglang_scheduler_patches() is True
        wrapped_lb = env.PrefillCudaGraphRunner.load_batch
        assert patches.install_pcg_gdn_slice_extend() is True
        assert env.PrefillCudaGraphRunner.load_batch is wrapped_lb

        runner = env.PrefillCudaGraphRunner()
        # Non-DP None -> backfilled with raw_num_tokens (len(input_ids))
        fb_none = SimpleNamespace(input_ids=[1] * 4144, num_token_non_padded_cpu=None)
        static_fb = runner.load_batch(fb_none)
        assert static_fb.num_token_non_padded_cpu == 4144

        # DP non-None (< raw_num_tokens) -> preserved verbatim
        fb_dp = SimpleNamespace(input_ids=[1] * 4144, num_token_non_padded_cpu=3000)
        static_fb_dp = runner.load_batch(fb_dp)
        assert static_fb_dp.num_token_non_padded_cpu == 3000


# ---------------------------------------------------------------------------
# 6. Upstream PR #9 patch structural audit
# ---------------------------------------------------------------------------


def test_pr9_patch_contains_gdn_slice_and_all_39_fla_padding_option_zero() -> None:
    text = PR9_PATCH_PATH.read_text(encoding="utf-8")
    expected_files = [
        "b/python/sglang/srt/layers/radix_attention.py",
        "b/python/sglang/srt/layers/radix_linear_attention.py",
        "b/python/sglang/srt/model_executor/runner/prefill_cuda_graph_runner.py",
        "b/python/sglang/srt/layers/attention/linear/gdn_backend.py",
        "b/python/sglang/kernels/ops/attention/fla/chunk_fwd.py",
        "b/python/sglang/kernels/ops/attention/fla/wy_fast.py",
        "b/python/sglang/kernels/ops/attention/fla/chunk_delta_h.py",
        "b/python/sglang/kernels/ops/attention/fla/chunk_o.py",
        "b/python/sglang/kernels/ops/attention/fla/cumsum.py",
        "b/python/sglang/kernels/ops/attention/fla/l2norm.py",
    ]
    for f in expected_files:
        assert f"+++ {f}" in text, f"PR #9 patch missing target file {f}"

    assert "def _resolve_real_num_tokens(" in text
    assert text.count("_resolve_real_num_tokens(") >= 4  # 1 def + 3 split-op call sites
    assert "else num_tokens" in text
    assert "real_num_tokens = context.raw_num_tokens" in text
    assert "extend_num_tokens = forward_batch.extend_num_tokens" in text
    assert "padded_out[:, :seq_len].copy_(core_attn_out)" in text

    added_pad_zero_lines = [
        line
        for line in text.splitlines()
        if line.startswith("+") and 'padding_option="zero"' in line
    ]
    assert len(added_pad_zero_lines) == 39, (
        f"Expected 39 added FLA padding_option=\"zero\" lines, got {len(added_pad_zero_lines)}"
    )
