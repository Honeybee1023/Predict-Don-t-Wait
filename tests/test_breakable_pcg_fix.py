"""CPU unit tests for ``sparseattn.decode.sglang_breakable_pcg_fix``.

Uses real ``torch`` when available, and falls back to a faithful shared-storage
pure-Python tensor shim so ``uv run --with pytest pytest -q`` runs cleanly on
CPU-only hosts without PyTorch installed.
"""

from __future__ import annotations

import builtins
import math
import sys
import types
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from sparseattn.decode import sglang_breakable_pcg_fix as fix

try:
    import torch as _real_torch
except ImportError:
    _real_torch = None


class _MiniTensor:
    """Minimal shared-storage N-D tensor shim matching PyTorch slicing semantics."""

    def __init__(
        self,
        shape: tuple[int, ...],
        *,
        dtype: str = "float32",
        storage: Optional[list[Any]] = None,
        offset: int = 0,
        strides: Optional[tuple[int, ...]] = None,
    ):
        self.shape = tuple(shape)
        self.ndim = len(self.shape)
        self.dtype = dtype
        if strides is None:
            st = []
            acc = 1
            for dim in reversed(self.shape):
                st.append(acc)
                acc *= dim
            self._strides = tuple(reversed(st))
        else:
            self._strides = tuple(strides)
        self._offset = offset
        if storage is None:
            total = 1
            for d in self.shape:
                total *= d
            default_val: Any = False if dtype == "bool" else (0 if "int" in dtype else 0.0)
            self._storage: list[Any] = [default_val] * total
        else:
            self._storage = storage

    def _cast(self, val: Any) -> Any:
        if self.dtype == "bool":
            return bool(val)
        if "int" in self.dtype:
            return int(val)
        return float(val)

    def _indices(self):
        if self.ndim == 0:
            yield self._offset
            return
        total = 1
        for d in self.shape:
            total *= d
        for flat in range(total):
            idx = self._offset
            tmp = flat
            for dim, stride in zip(reversed(self.shape), reversed(self._strides)):
                coord = tmp % dim
                tmp //= dim
                idx += coord * stride
            yield idx

    def _slice_view(self, key) -> "_MiniTensor":
        if not isinstance(key, tuple):
            key = (key,)
        full_key = list(key) + [slice(None)] * (self.ndim - len(key))
        new_offset = self._offset
        new_shape = []
        new_strides = []
        for k, dim, stride in zip(full_key, self.shape, self._strides):
            if isinstance(k, int):
                if k < 0:
                    k += dim
                new_offset += k * stride
            elif isinstance(k, slice):
                start, stop, step = k.indices(dim)
                assert step == 1
                new_offset += start * stride
                new_shape.append(max(0, stop - start))
                new_strides.append(stride)
            else:
                raise TypeError(f"Unsupported index type: {type(k)}")
        return _MiniTensor(
            tuple(new_shape),
            dtype=self.dtype,
            storage=self._storage,
            offset=new_offset,
            strides=tuple(new_strides),
        )

    def __getitem__(self, key) -> "_MiniTensor":
        return self._slice_view(key)

    def __setitem__(self, key, value: Any) -> None:
        view = self._slice_view(key)
        if isinstance(value, _MiniTensor):
            view.copy_(value)
        else:
            view.fill_(value)

    def zero_(self) -> "_MiniTensor":
        return self.fill_(0)

    def fill_(self, value: Any) -> "_MiniTensor":
        casted = self._cast(value)
        for idx in self._indices():
            self._storage[idx] = casted
        return self

    def copy_(self, other: "_MiniTensor") -> "_MiniTensor":
        assert self.shape == other.shape, f"Shape mismatch: {self.shape} vs {other.shape}"
        for dst_i, src_i in zip(self._indices(), other._indices()):
            self._storage[dst_i] = self._cast(other._storage[src_i])
        return self

    def clone(self) -> "_MiniTensor":
        out = _MiniTensor(self.shape, dtype=self.dtype)
        out.copy_(self)
        return out

    def data_ptr(self) -> int:
        return id(self._storage) + self._offset

    def values(self) -> list[Any]:
        return [self._storage[i] for i in self._indices()]

    def any(self) -> bool:
        return any(bool(v) for v in self.values())

    def all(self) -> bool:
        return all(bool(v) for v in self.values())


# Backend helpers that work identically with real torch or _MiniTensor.
_DTYPE_F32 = _real_torch.float32 if _real_torch is not None else "float32"
_DTYPE_I64 = _real_torch.int64 if _real_torch is not None else "int64"
_DTYPE_I32 = _real_torch.int32 if _real_torch is not None else "int32"
_DTYPE_BOOL = _real_torch.bool if _real_torch is not None else "bool"


def _zeros(shape: tuple[int, ...], dtype=_DTYPE_F32):
    if _real_torch is not None:
        return _real_torch.zeros(shape, dtype=dtype)
    return _MiniTensor(shape, dtype=dtype)


def _full(shape: tuple[int, ...], fill_value: float, dtype=_DTYPE_F32):
    if _real_torch is not None:
        return _real_torch.full(shape, fill_value, dtype=dtype)
    return _MiniTensor(shape, dtype=dtype).fill_(fill_value)


def _tensor(vals: list[Any], dtype):
    if _real_torch is not None:
        return _real_torch.tensor(vals, dtype=dtype)
    t = _MiniTensor((len(vals),), dtype=dtype)
    for i, v in enumerate(vals):
        t._storage[i] = t._cast(v)
    return t


def _arange_shaped(shape: tuple[int, ...], scale: float = 0.01, dtype=_DTYPE_F32):
    total = 1
    for d in shape:
        total *= d
    if _real_torch is not None:
        return (_real_torch.arange(1, 1 + total, dtype=dtype).reshape(shape) * scale)
    t = _MiniTensor(shape, dtype=dtype)
    for i in range(total):
        t._storage[i] = t._cast((i + 1) * scale)
    return t


def _equal(a, b) -> bool:
    if _real_torch is not None:
        return bool(_real_torch.equal(a, b))
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    for va, vb in zip(a.values(), b.values()):
        if isinstance(va, float) and math.isnan(va):
            if not (isinstance(vb, float) and math.isnan(vb)):
                return False
        elif va != vb:
            return False
    return True


def _all_finite(t) -> bool:
    if _real_torch is not None:
        return bool(_real_torch.isfinite(t).all())
    return all(math.isfinite(v) for v in t.values())


def _all_nan(t) -> bool:
    if _real_torch is not None:
        return bool(_real_torch.isnan(t).all())
    return all(math.isnan(v) for v in t.values())


def _all_positive(t) -> bool:
    if _real_torch is not None:
        return bool((t > 0).all())
    return all(v > 0 for v in t.values())


@dataclass
class _FakeContext:
    forward_batch: Any
    num_tokens: Optional[int]
    raw_num_tokens: Optional[int]


@dataclass
class _FakeForwardBatch:
    batch_size: int
    num_token_non_padded_cpu: Optional[int] = None
    mamba_track_indices: Optional[Any] = None
    mamba_track_mask: Optional[Any] = None
    mamba_track_seqlens: Optional[Any] = None


class _FakeSlot:
    def __init__(self, buffer: Any):
        self.buffer = buffer

    def slice_for(self, bs: int, static_num_tokens: int) -> Any:
        return self.buffer[:bs]


class _FakeRegistry:
    def __init__(self, enable_mamba_track: bool, max_bs: int = 8):
        self._slots: dict[str, _FakeSlot] = {}
        if enable_mamba_track:
            self._slots["mamba_track_indices"] = _FakeSlot(_zeros((max_bs,), _DTYPE_I64))
            self._slots["mamba_track_mask"] = _FakeSlot(_zeros((max_bs,), _DTYPE_BOOL))
            self._slots["mamba_track_seqlens"] = _FakeSlot(_zeros((max_bs,), _DTYPE_I32))

    def has_slot(self, name: str) -> bool:
        return name in self._slots

    def get_slot(self, name: str) -> _FakeSlot:
        return self._slots[name]

    def fill_from(self, forward_batch: _FakeForwardBatch, raw_bs: int) -> None:
        for name, slot in self._slots.items():
            src = getattr(forward_batch, name, None)
            if src is not None:
                slot.buffer[:raw_bs].copy_(src)


def _make_mock_rla_module(*, wrap_as_custom_op: bool = False):
    """Build a minimal mock mirroring sglang/srt/layers/radix_linear_attention.py."""
    mod = types.ModuleType("mock_radix_linear_attention")
    state = {"ctx": None, "orig_calls": 0, "eager_wraps": 0}

    def get_tc_piecewise_forward_context():
        return state["ctx"]

    def eager_on_graph(enable: bool):
        def decorator(inner):
            state["eager_wraps"] += 1

            def wrapper(*args, **kwargs):
                return inner(*args, **kwargs)

            wrapper._wrapped_inner = inner
            return wrapper

        return decorator

    def unified_linear_attention_with_output(mixed_qkv, a, b, output, layer_id):
        state["orig_calls"] += 1
        ctx = get_tc_piecewise_forward_context()
        real_n = ctx.forward_batch.num_token_non_padded_cpu
        # Write finite values ONLY into [:real_n], leaving [real_n:] untouched garbage.
        output[:, :real_n].copy_(
            _arange_shaped((1, real_n, output.shape[2], output.shape[3]), scale=0.01)
        )

    op = unified_linear_attention_with_output
    if wrap_as_custom_op:
        class _FakeCustomOp:
            def __call__(self, *args, **kwargs):
                return unified_linear_attention_with_output(*args, **kwargs)

        op = _FakeCustomOp()
        mod._fake_custom_op_cls = _FakeCustomOp

    mod.state = state
    mod.get_tc_piecewise_forward_context = get_tc_piecewise_forward_context
    mod.eager_on_graph = eager_on_graph
    mod.unified_linear_attention_with_output = op
    mod.bcg_unified_linear_attention_with_output = eager_on_graph(True)(op)
    return mod


def _make_mock_pcg_module():
    """Build a minimal mock mirroring sglang/.../prefill_cuda_graph_runner.py."""
    mod = types.ModuleType("mock_prefill_cuda_graph_runner")

    class PrefillCudaGraphRunner:
        def __init__(
            self,
            *,
            enable_mamba_extra_buffer: bool = True,
            disable_radix_cache: bool = False,
            spec_is_none: bool = False,
            is_draft_worker: bool = False,
            enable_cp_v2_bcg_capture: bool = False,
            allocate_slots_from_method: bool = True,
            force_no_slots: bool = False,
        ):
            server_args = types.SimpleNamespace(
                enable_mamba_extra_buffer=lambda: enable_mamba_extra_buffer,
                disable_radix_cache=disable_radix_cache,
            )
            spec_algorithm = types.SimpleNamespace(is_none=lambda: spec_is_none)
            self.model_runner = types.SimpleNamespace(
                server_args=server_args,
                spec_algorithm=spec_algorithm,
                is_draft_worker=is_draft_worker,
            )
            self.enable_cp_v2_bcg_capture = enable_cp_v2_bcg_capture
            self.load_batch_calls = 0
            self.seen_cp_v2_mask_in_metadata: Optional[Any] = None
            if force_no_slots:
                self.mamba_track_enabled = False
            elif allocate_slots_from_method:
                self.mamba_track_enabled = self._is_mamba_track_enabled()
            else:
                self.mamba_track_enabled = False
            self.buffer_registry = _FakeRegistry(
                enable_mamba_track=self.mamba_track_enabled
            )

        def _is_mamba_track_enabled(self) -> bool:
            return (
                self.model_runner.server_args.enable_mamba_extra_buffer()
                and not self.model_runner.server_args.disable_radix_cache
                and self.model_runner.spec_algorithm.is_none()
            )

        def load_batch(self, forward_batch: _FakeForwardBatch, **kwargs):
            self.load_batch_calls += 1
            bs = forward_batch.batch_size
            registry = self.buffer_registry
            registry.fill_from(forward_batch, raw_bs=bs)

            def _slot(name: str) -> Any:
                return registry.get_slot(name).slice_for(bs, 64)

            mamba_track_indices = (
                _slot("mamba_track_indices")
                if registry.has_slot("mamba_track_indices")
                else None
            )
            mamba_track_mask = (
                _slot("mamba_track_mask")
                if registry.has_slot("mamba_track_mask")
                else None
            )
            mamba_track_seqlens = (
                _slot("mamba_track_seqlens")
                if registry.has_slot("mamba_track_seqlens")
                else None
            )
            static_fb = _FakeForwardBatch(
                batch_size=bs,
                num_token_non_padded_cpu=forward_batch.num_token_non_padded_cpu,
                mamba_track_indices=mamba_track_indices,
                mamba_track_mask=mamba_track_mask,
                mamba_track_seqlens=mamba_track_seqlens,
            )
            if self.enable_cp_v2_bcg_capture and static_fb.mamba_track_mask is not None:
                self.seen_cp_v2_mask_in_metadata = static_fb.mamba_track_mask.clone()
            return static_fb

    mod.PrefillCudaGraphRunner = PrefillCudaGraphRunner
    return mod


# ---------------------------------------------------------------------------
# Bug #1 Tests: zero_padded_linear_pcg_tail & patch_radix_linear_attention
# ---------------------------------------------------------------------------


def test_zero_padded_linear_pcg_tail_zeroes_only_padded_slice_4d():
    raw, static = 96, 128
    out = _full((1, static, 4, 8), float("nan"))
    out[:, raw + 1] = float("inf")
    out[:, raw + 2] = -1e30
    expected_head = _arange_shaped((1, raw, 4, 8), scale=0.25)
    out[:, :raw].copy_(expected_head)

    ctx = _FakeContext(
        forward_batch=_FakeForwardBatch(batch_size=1, num_token_non_padded_cpu=raw),
        num_tokens=static,
        raw_num_tokens=raw,
    )
    did_zero = fix.zero_padded_linear_pcg_tail(out, ctx, real_num_tokens=raw)

    assert did_zero is True
    assert _equal(out[:, :raw], expected_head)
    assert _equal(out[:, raw:], _zeros((1, static - raw, 4, 8)))
    assert _all_finite(out)


def test_zero_padded_linear_pcg_tail_noop_when_aligned_or_non_pcg():
    # Case 1: 64-aligned raw == static (e.g. T2.1 = 192 -> bucket 192)
    out = _arange_shaped((1, 192, 2, 4), scale=0.1)
    snap = out.clone()
    ctx_aligned = _FakeContext(
        forward_batch=_FakeForwardBatch(batch_size=1, num_token_non_padded_cpu=192),
        num_tokens=192,
        raw_num_tokens=192,
    )
    assert fix.zero_padded_linear_pcg_tail(out, ctx_aligned, real_num_tokens=192) is False
    assert _equal(out, snap)

    # Case 2: capture mode (num_tokens / raw_num_tokens are None)
    ctx_capture = _FakeContext(
        forward_batch=_FakeForwardBatch(batch_size=1, num_token_non_padded_cpu=192),
        num_tokens=None,
        raw_num_tokens=None,
    )
    assert fix.zero_padded_linear_pcg_tail(out, ctx_capture, real_num_tokens=192) is False
    assert _equal(out, snap)

    # Case 3: non-PCG (context is None)
    assert fix.zero_padded_linear_pcg_tail(out, None) is False
    assert _equal(out, snap)


def test_zero_padded_linear_pcg_tail_dp_padding_and_3d_fallback():
    # DP padding: real_num_tokens (80) < raw_num_tokens (96) < static (128)
    out4 = _full((1, 128, 2, 4), float("nan"))
    head4 = _arange_shaped((1, 80, 2, 4), scale=0.5)
    out4[:, :80].copy_(head4)
    ctx = _FakeContext(
        forward_batch=_FakeForwardBatch(batch_size=1, num_token_non_padded_cpu=80),
        num_tokens=128,
        raw_num_tokens=96,
    )
    assert fix.zero_padded_linear_pcg_tail(out4, ctx, real_num_tokens=80) is True
    assert _equal(out4[:, :80], head4)
    assert _equal(out4[:, 80:], _zeros((1, 48, 2, 4)))

    # 3D (seq_len, H, D) defensive fallback
    out3 = _full((128, 2, 4), float("inf"))
    head3 = _arange_shaped((96, 2, 4), scale=0.5)
    out3[:96].copy_(head3)
    assert fix.zero_padded_linear_pcg_tail(out3, ctx, real_num_tokens=96) is True
    assert _equal(out3[:96], head3)
    assert _equal(out3[96:], _zeros((32, 2, 4)))


def test_patch_radix_linear_attention_fixes_bcg_replay_and_is_idempotent():
    rla = _make_mock_rla_module()
    dummy = _zeros((128, 8))

    # Reproduce Bug #1 BEFORE patch: padded tail retains NaN/Inf garbage.
    out_unpatched = _full((1, 128, 2, 4), float("nan"))
    rla.state["ctx"] = _FakeContext(
        forward_batch=_FakeForwardBatch(batch_size=1, num_token_non_padded_cpu=96),
        num_tokens=128,
        raw_num_tokens=96,
    )
    rla.bcg_unified_linear_attention_with_output(dummy, dummy, dummy, out_unpatched, 0)
    assert _all_finite(out_unpatched[:, :96])
    assert _all_nan(out_unpatched[:, 96:])

    # Install patch -> re-wraps bcg_unified_linear_attention_with_output.
    assert fix.patch_radix_linear_attention(rla) is True
    # Idempotency: second call is a no-op and does not double-wrap.
    wrapped_fn = rla.bcg_unified_linear_attention_with_output
    assert fix.patch_radix_linear_attention(rla) is False
    assert rla.bcg_unified_linear_attention_with_output is wrapped_fn

    # Simulate repeated BCG replays on the SAME static bridge buffer with
    # different raw_num_tokens (96, 128, 73) and stale garbage between replays.
    bridge = _full((1, 128, 2, 4), float("nan"))
    for raw in (96, 128, 73):
        calls_before = rla.state["orig_calls"]
        # Re-poison the tail to simulate shared CUDA-graph mempool reuse.
        if raw < 128:
            bridge[:, raw:] = float("inf")
        rla.state["ctx"] = _FakeContext(
            forward_batch=_FakeForwardBatch(batch_size=1, num_token_non_padded_cpu=raw),
            num_tokens=128,
            raw_num_tokens=raw,
        )
        rla.bcg_unified_linear_attention_with_output(dummy, dummy, dummy, bridge, 0)
        assert rla.state["orig_calls"] == calls_before + 1  # no double call
        assert _all_finite(bridge)
        assert _all_positive(bridge[:, :raw])
        if raw < 128:
            assert _equal(bridge[:, raw:], _zeros((1, 128 - raw, 2, 4)))


def test_patch_radix_linear_attention_preserves_torch_custom_op(monkeypatch):
    rla = _make_mock_rla_module(wrap_as_custom_op=True)
    orig_op = rla.unified_linear_attention_with_output
    fake_torch = types.SimpleNamespace(
        _ops=types.SimpleNamespace(OpOverload=rla._fake_custom_op_cls)
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    assert fix.patch_radix_linear_attention(rla) is True
    # torch.compile split custom-op identity on unified_linear_attention_with_output preserved
    assert rla.unified_linear_attention_with_output is orig_op
    # BCG wrapper IS updated and zeroes the padded tail
    out = _full((1, 128, 2, 4), float("nan"))
    rla.state["ctx"] = _FakeContext(
        forward_batch=_FakeForwardBatch(batch_size=1, num_token_non_padded_cpu=96),
        num_tokens=128,
        raw_num_tokens=96,
    )
    dummy = _zeros((128, 8))
    rla.bcg_unified_linear_attention_with_output(dummy, dummy, dummy, out, 0)
    assert _equal(out[:, 96:], _zeros((1, 32, 2, 4)))


# ---------------------------------------------------------------------------
# Bug #2 Tests: PrefillCudaGraphRunner mamba_track propagation under EAGLE
# ---------------------------------------------------------------------------


def test_patch_pcg_runner_enables_mamba_track_under_eagle_and_skips_draft():
    pcg = _make_mock_pcg_module()

    # Before patch: EAGLE target worker wrongly disables mamba tracking.
    eagle_before = pcg.PrefillCudaGraphRunner(
        enable_mamba_extra_buffer=True,
        disable_radix_cache=False,
        spec_is_none=False,
        is_draft_worker=False,
    )
    assert eagle_before._is_mamba_track_enabled() is False

    assert fix.patch_prefill_cuda_graph_runner(pcg) is True
    # Idempotency check
    load_batch_ref = pcg.PrefillCudaGraphRunner.load_batch
    assert fix.patch_prefill_cuda_graph_runner(pcg) is False
    assert pcg.PrefillCudaGraphRunner.load_batch is load_batch_ref

    # EAGLE target worker -> enabled
    eagle_target = pcg.PrefillCudaGraphRunner(
        enable_mamba_extra_buffer=True,
        disable_radix_cache=False,
        spec_is_none=False,
        is_draft_worker=False,
    )
    assert eagle_target._is_mamba_track_enabled() is True
    assert eagle_target.buffer_registry.has_slot("mamba_track_indices")

    # Non-EAGLE target worker -> enabled
    non_eagle = pcg.PrefillCudaGraphRunner(
        enable_mamba_extra_buffer=True,
        disable_radix_cache=False,
        spec_is_none=True,
        is_draft_worker=False,
    )
    assert non_eagle._is_mamba_track_enabled() is True

    # EAGLE draft worker -> disabled (no wasted buffers)
    eagle_draft = pcg.PrefillCudaGraphRunner(
        enable_mamba_extra_buffer=True,
        disable_radix_cache=False,
        spec_is_none=False,
        is_draft_worker=True,
    )
    assert eagle_draft._is_mamba_track_enabled() is False

    # Radix cache disabled -> disabled
    no_radix = pcg.PrefillCudaGraphRunner(
        enable_mamba_extra_buffer=True,
        disable_radix_cache=True,
        spec_is_none=False,
        is_draft_worker=False,
    )
    assert no_radix._is_mamba_track_enabled() is False


def test_patch_pcg_runner_load_batch_propagates_and_clears_across_replays():
    pcg = _make_mock_pcg_module()
    fix.patch_prefill_cuda_graph_runner(pcg)

    # 1) EAGLE target worker WITH static slots: sequential replays update static slots
    #    and clear to None when a batch omits mamba_track_*.
    runner = pcg.PrefillCudaGraphRunner(
        spec_is_none=False, is_draft_worker=False, enable_cp_v2_bcg_capture=True
    )
    fb1 = _FakeForwardBatch(
        batch_size=2,
        mamba_track_indices=_tensor([5, 9], _DTYPE_I64),
        mamba_track_mask=_tensor([True, False], _DTYPE_BOOL),
        mamba_track_seqlens=_tensor([256, 128], _DTYPE_I64),
    )
    s1 = runner.load_batch(fb1)
    assert runner.load_batch_calls == 1
    assert _equal(s1.mamba_track_indices, _tensor([5, 9], _DTYPE_I64))
    assert _equal(s1.mamba_track_mask, _tensor([True, False], _DTYPE_BOOL))
    assert _equal(s1.mamba_track_seqlens, _tensor([256, 128], _DTYPE_I32))
    # Static slot storage address stability across replay 2
    slot_ptr = s1.mamba_track_indices.data_ptr()

    fb2 = _FakeForwardBatch(
        batch_size=2,
        mamba_track_indices=_tensor([11, 13], _DTYPE_I64),
        mamba_track_mask=_tensor([False, True], _DTYPE_BOOL),
        mamba_track_seqlens=_tensor([512, 768], _DTYPE_I64),
    )
    s2 = runner.load_batch(fb2)
    assert s2.mamba_track_indices.data_ptr() == slot_ptr
    assert _equal(s2.mamba_track_indices, _tensor([11, 13], _DTYPE_I64))
    assert _equal(s2.mamba_track_mask, _tensor([False, True], _DTYPE_BOOL))
    assert _equal(s2.mamba_track_seqlens, _tensor([512, 768], _DTYPE_I32))

    # Replay 3: untracked batch (None) must NOT leak stale True mask from fb2!
    fb3 = _FakeForwardBatch(batch_size=2)
    s3 = runner.load_batch(fb3)
    assert s3.mamba_track_indices is None
    assert s3.mamba_track_mask is None
    assert s3.mamba_track_seqlens is None
    # Under CP-v2 BCG, even metadata prep inside orig_load_batch saw all-False mask.
    assert runner.seen_cp_v2_mask_in_metadata is not None
    assert not runner.seen_cp_v2_mask_in_metadata.any()

    # 2) Fallback when runner was instantiated WITHOUT mamba slots (e.g. patched late):
    #    must propagate live tensors instead of clobbering to None.
    no_slot_runner = pcg.PrefillCudaGraphRunner(
        spec_is_none=False, force_no_slots=True
    )
    assert not no_slot_runner.buffer_registry.has_slot("mamba_track_indices")
    s_fallback = no_slot_runner.load_batch(fb1)
    assert s_fallback.mamba_track_indices is fb1.mamba_track_indices
    assert s_fallback.mamba_track_mask is fb1.mamba_track_mask
    assert s_fallback.mamba_track_seqlens is fb1.mamba_track_seqlens


# ---------------------------------------------------------------------------
# Env-flag gating, SGLang-absent safety, banner, and end-to-end install tests
# ---------------------------------------------------------------------------


def test_env_flag_gating_and_sglang_absent_safety(monkeypatch, capsys):
    # Default unset -> disabled
    monkeypatch.delenv(fix.ENV_FLAG, raising=False)
    assert fix.is_breakable_pcg_gdn_fix_enabled() is False
    assert fix.install_breakable_pcg_gdn_fix() is False
    assert capsys.readouterr().out == ""

    for disabled_val in ("0", "false", "no", "off", ""):
        monkeypatch.setenv(fix.ENV_FLAG, disabled_val)
        assert fix.is_breakable_pcg_gdn_fix_enabled() is False
        assert fix.install_breakable_pcg_gdn_fix() is False

    for enabled_val in ("1", "true", "YES", "on"):
        monkeypatch.setenv(fix.ENV_FLAG, enabled_val)
        assert fix.is_breakable_pcg_gdn_fix_enabled() is True

    # Simulate SGLang absent (ImportError) -> returns False cleanly, no crash.
    real_import = builtins.__import__

    def _block_sglang(name, *args, **kwargs):
        if name == "sglang" or name.startswith("sglang."):
            raise ImportError("No module named 'sglang'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setenv(fix.ENV_FLAG, "1")
    monkeypatch.setattr(builtins, "__import__", _block_sglang)
    assert fix.install_breakable_pcg_gdn_fix() is False
    assert capsys.readouterr().out == ""


def test_install_breakable_pcg_gdn_fix_end_to_end_banner_and_idempotency(
    monkeypatch, capsys
):
    rla = _make_mock_rla_module()
    pcg = _make_mock_pcg_module()

    # Build a clean fake sglang.srt module hierarchy in sys.modules.
    sglang_pkg = types.ModuleType("sglang")
    srt_pkg = types.ModuleType("sglang.srt")
    layers_pkg = types.ModuleType("sglang.srt.layers")
    me_pkg = types.ModuleType("sglang.srt.model_executor")
    runner_pkg = types.ModuleType("sglang.srt.model_executor.runner")

    sglang_pkg.srt = srt_pkg
    srt_pkg.layers = layers_pkg
    srt_pkg.model_executor = me_pkg
    layers_pkg.radix_linear_attention = rla
    me_pkg.runner = runner_pkg
    runner_pkg.prefill_cuda_graph_runner = pcg

    for name, mod in [
        ("sglang", sglang_pkg),
        ("sglang.srt", srt_pkg),
        ("sglang.srt.layers", layers_pkg),
        ("sglang.srt.layers.radix_linear_attention", rla),
        ("sglang.srt.model_executor", me_pkg),
        ("sglang.srt.model_executor.runner", runner_pkg),
        ("sglang.srt.model_executor.runner.prefill_cuda_graph_runner", pcg),
    ]:
        monkeypatch.setitem(sys.modules, name, mod)

    # Disabled by default -> returns False, leaves modules untouched.
    monkeypatch.setenv(fix.ENV_FLAG, "0")
    assert fix.install_breakable_pcg_gdn_fix() is False
    assert not getattr(rla, fix._SENTINEL_ATTR, False)
    assert not getattr(pcg.PrefillCudaGraphRunner, fix._SENTINEL_ATTR, False)
    assert capsys.readouterr().out == ""

    # Enabled -> installs both fixes, prints banner once.
    monkeypatch.setenv(fix.ENV_FLAG, "1")
    assert fix.install_breakable_pcg_gdn_fix() is True
    out1 = capsys.readouterr().out
    assert "[sglang_breakable_pcg_fix] Installed:" in out1
    assert getattr(rla, fix._SENTINEL_ATTR, False) is True
    assert getattr(pcg.PrefillCudaGraphRunner, fix._SENTINEL_ATTR, False) is True

    # Idempotent repeat call -> returns True, NO second banner, NO double-wrap.
    assert fix.install_breakable_pcg_gdn_fix() is True
    assert capsys.readouterr().out == ""
