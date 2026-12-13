"""Opt-in runtime fix for SGLang 0.5.23 breakable Prefill CUDA Graph (PCG)
bugs on hybrid GDN/Mamba models with EAGLE speculative decoding.

100% sparse-decoupled and gated behind ``SGLANG_FIX_BREAKABLE_PCG_GDN=1``
(default ``"0"``).

Bugs fixed (verified against SGLang 0.5.23):
1. ``sglang/srt/layers/radix_linear_attention.py:92-157``:
   ``RadixLinearAttention.forward`` allocates ``output = torch.empty((1, seq_len,
   num_v_heads, head_v_dim))`` in the captured CUDA-graph mempool, and
   ``unified_linear_attention_with_output`` only copies ``output[:, :real_num_tokens]``,
   omitting the padded-tail zeroing that ``radix_attention.py:57-70,391`` performs
   via ``_zero_padded_pcg_tail(output, context)``. Under breakable PCG replay when
   ``raw_num_tokens < static_num_tokens`` (e.g. ``raw_num_tokens % 64 != 0``),
   uninitialized mempool garbage (NaN/Inf/huge floats) in ``output[:, raw_num_tokens:]``
   flows into ``RMSNormGated`` and downstream FP8/DeepGEMM 64/128-token M-tiles,
   corrupting the final partial tile of real tokens.
   Fix: re-wrap ``bcg_unified_linear_attention_with_output`` via
   ``eager_on_graph(True)`` so the eager break zeroes the padded token tail along
   dim 1 (``output[:, actual_tokens:].zero_()``) with zero CPU-GPU sync.
2. ``sglang/srt/model_executor/runner/prefill_cuda_graph_runner.py:537-542,1436-1448``:
   ``_is_mamba_track_enabled()`` gated Mamba radix-checkpoint tracking on
   ``spec_algorithm.is_none()``, and ``load_batch()`` unconditionally set
   ``static_forward_batch.mamba_track_{indices,mask,seqlens} = None`` when slots
   were absent (unlike ``eager_runner.py:191-195`` via ``extract_buffer``). Under
   EAGLE, Mamba radix checkpoints were silently skipped during breakable prefill CG,
   causing subsequent radix-hit turns to diverge. Conversely, when slots WERE
   registered and a batch had ``mamba_track_* = None``, ``load_batch()`` exposed
   stale slot contents from the previous iteration.
   Fix: enable ``_is_mamba_track_enabled()`` for target workers regardless of
   ``spec_algorithm`` (excluding only ``is_draft_worker``), and propagate/clear
   ``mamba_track_{indices,mask,seqlens}`` faithfully in ``load_batch()``.

Non-defect verified & intentionally untouched:
3. ``sglang/srt/model_executor/runner_utils/capture_mode.py:39-40``
   (``get_is_capture_mode()`` returning ``is_capture_mode or is_in_breakable_cuda_graph()``):
   - Required during BCG capture (``BreakableCudaGraphBackend.capture_session`` enters
     ``enable_breakable_cuda_graph()``, not ``model_capture_mode()``) to preserve
     dual-stream overlap in ``qwen3_5.py:563,605,989`` and 20+ other models.
   - Harmless during BCG replay: ``qwen3_5.py:563,989`` are baked into captured graph
     segments (never re-entered in Python), and ``memory_pool.py:183`` is bypassed on
     CUDA by ``store_cache`` (line 157) and properly fork/join synchronized via
     ``alt_stream.wait_stream`` / ``current_stream.wait_stream`` on fallbacks.
"""

from __future__ import annotations

import functools
import os
import sys
from typing import TYPE_CHECKING, Any, Optional

if TYPE_CHECKING:
    import torch

ENV_FLAG = "SGLANG_FIX_BREAKABLE_PCG_GDN"
_SENTINEL_ATTR = "_sglang_breakable_pcg_fix_installed"
_MAMBA_TRACK_FIELDS = (
    "mamba_track_indices",
    "mamba_track_mask",
    "mamba_track_seqlens",
)


def is_breakable_pcg_gdn_fix_enabled() -> bool:
    """Return True iff ``SGLANG_FIX_BREAKABLE_PCG_GDN`` opts into the fix."""
    val = os.environ.get(ENV_FLAG, "0").strip().lower()
    return val in ("1", "true", "yes", "on")


def zero_padded_linear_pcg_tail(
    output: torch.Tensor,
    context: Any,
    real_num_tokens: Optional[int] = None,
) -> bool:
    """Zero the padded token tail of linear-attention ``output`` under PCG replay.

    ``RadixLinearAttention.forward`` allocates ``output`` as
    ``(1, seq_len, num_v_heads, head_v_dim)`` with token axis on dim 1 (unlike
    ``RadixAttention`` which uses dim 0). This helper mirrors
    ``sglang.srt.layers.radix_attention._zero_padded_pcg_tail`` along the token
    axis with zero CPU-GPU sync and zero extra allocation.

    Returns True if a non-empty padded tail was zeroed, False if no-op.
    """
    if context is None:
        return False
    pcg_static_tokens = getattr(context, "num_tokens", None)
    actual_tokens = getattr(context, "raw_num_tokens", None)
    if (
        pcg_static_tokens is None
        or actual_tokens is None
        or pcg_static_tokens <= actual_tokens
    ):
        return False

    tail_start = actual_tokens
    if real_num_tokens is not None and real_num_tokens < tail_start:
        tail_start = real_num_tokens
    if tail_start < 0:
        tail_start = 0

    if output.ndim == 4 and output.shape[0] == 1:
        if tail_start < output.shape[1]:
            output[:, tail_start:].zero_()
            return True
        return False

    if output.ndim >= 1 and tail_start < output.shape[0]:
        output[tail_start:].zero_()
        return True
    return False


def propagate_mamba_track_fields(
    forward_batch: Any,
    static_forward_batch: Any,
) -> None:
    """Ensure ``static_forward_batch.mamba_track_{indices,mask,seqlens}`` match
    ``forward_batch``'s presence semantics during ``PrefillCudaGraphRunner.load_batch``.

    - If ``forward_batch.<field>`` is ``None``: clear ``static_forward_batch.<field>``
      to ``None`` so a stale static slot from a prior batch is never exposed.
    - If ``forward_batch.<field>`` is a tensor and ``static_forward_batch.<field>``
      was clobbered to ``None`` (e.g. slots absent): propagate the live tensor
      directly (mirroring ``eager_runner.py:191-195`` via ``extract_buffer``).
    - If both are non-``None`` (static slot populated by ``registry.fill_from``):
      preserve the static slot view on ``static_forward_batch``.
    """
    for field in _MAMBA_TRACK_FIELDS:
        src = getattr(forward_batch, field, None)
        if src is None:
            if getattr(static_forward_batch, field, None) is not None:
                setattr(static_forward_batch, field, None)
        elif getattr(static_forward_batch, field, None) is None:
            setattr(static_forward_batch, field, src)


def _is_torch_custom_op(obj: Any) -> bool:
    torch_mod = sys.modules.get("torch")
    if torch_mod is None:
        return False
    ops_mod = getattr(torch_mod, "_ops", None)
    if ops_mod is None:
        return False
    op_types = tuple(
        t
        for t in (
            getattr(ops_mod, "OpOverload", None),
            getattr(ops_mod, "OpOverloadPacket", None),
        )
        if t is not None
    )
    return bool(op_types) and isinstance(obj, op_types)


def patch_radix_linear_attention(rla_mod: Optional[Any] = None) -> bool:
    """Patch ``radix_linear_attention`` to zero padded PCG output tails.

    Returns True if patched now, False if already patched.
    """
    if rla_mod is None:
        from sglang.srt.layers import radix_linear_attention as rla_mod

    if getattr(rla_mod, _SENTINEL_ATTR, False):
        return False

    orig_op = rla_mod.unified_linear_attention_with_output
    eager_on_graph = rla_mod.eager_on_graph

    def _patched_unified_linear_attention_with_output(
        mixed_qkv: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        output: torch.Tensor,
        layer_id: int,
    ) -> None:
        orig_op(mixed_qkv, a, b, output, layer_id)
        ctx = rla_mod.get_tc_piecewise_forward_context()
        fb = getattr(ctx, "forward_batch", None) if ctx is not None else None
        real_n = (
            getattr(fb, "num_token_non_padded_cpu", None) if fb is not None else None
        )
        zero_padded_linear_pcg_tail(output, ctx, real_num_tokens=real_n)

    setattr(_patched_unified_linear_attention_with_output, _SENTINEL_ATTR, True)
    rla_mod._orig_unified_linear_attention_with_output = orig_op
    rla_mod._orig_bcg_unified_linear_attention_with_output = (
        rla_mod.bcg_unified_linear_attention_with_output
    )

    # Re-wrap bcg_unified_linear_attention_with_output because the original
    # eager_on_graph(True)(...) closure captured orig_op at module import time.
    rla_mod.bcg_unified_linear_attention_with_output = eager_on_graph(True)(
        _patched_unified_linear_attention_with_output
    )

    # Leave torch._ops custom ops intact on unified_linear_attention_with_output
    # so torch.compile / tc_piecewise split-op matching is never disturbed; for
    # plain Python callables (e.g. tests or non-custom-op builds), wrap too.
    if not _is_torch_custom_op(orig_op):
        rla_mod.unified_linear_attention_with_output = (
            _patched_unified_linear_attention_with_output
        )

    setattr(rla_mod, _SENTINEL_ATTR, True)
    return True


def patch_prefill_cuda_graph_runner(pcg_mod: Optional[Any] = None) -> bool:
    """Patch ``PrefillCudaGraphRunner`` to preserve Mamba radix tracking under EAGLE.

    Returns True if patched now, False if already patched.
    """
    if pcg_mod is None:
        from sglang.srt.model_executor.runner import (
            prefill_cuda_graph_runner as pcg_mod,
        )

    runner_cls = pcg_mod.PrefillCudaGraphRunner
    if getattr(runner_cls, _SENTINEL_ATTR, False):
        return False

    orig_is_mamba_track_enabled = runner_cls._is_mamba_track_enabled
    orig_load_batch = runner_cls.load_batch

    @functools.wraps(orig_is_mamba_track_enabled)
    def _patched_is_mamba_track_enabled(self: Any) -> bool:
        mr = self.model_runner
        return (
            mr.server_args.enable_mamba_extra_buffer()
            and not mr.server_args.disable_radix_cache
            and not getattr(mr, "is_draft_worker", False)
        )

    @functools.wraps(orig_load_batch)
    def _patched_load_batch(self: Any, forward_batch: Any, **kwargs: Any) -> Any:
        # Under CP-v2 BCG, _prepare_forward_metadata_for_replay reads
        # static_forward_batch before orig_load_batch returns. Clear any stale
        # static mask slot up front when forward_batch carries no tracking mask.
        if (
            getattr(self, "enable_cp_v2_bcg_capture", False)
            and getattr(forward_batch, "mamba_track_mask", None) is None
        ):
            registry = getattr(self, "buffer_registry", None)
            if registry is not None and registry.has_slot("mamba_track_mask"):
                bs = forward_batch.batch_size
                registry.get_slot("mamba_track_mask").buffer[:bs].fill_(False)

        static_forward_batch = orig_load_batch(self, forward_batch, **kwargs)
        propagate_mamba_track_fields(forward_batch, static_forward_batch)
        return static_forward_batch

    runner_cls._orig_is_mamba_track_enabled = orig_is_mamba_track_enabled
    runner_cls._orig_load_batch = orig_load_batch
    runner_cls._is_mamba_track_enabled = _patched_is_mamba_track_enabled
    runner_cls.load_batch = _patched_load_batch
    setattr(runner_cls, _SENTINEL_ATTR, True)
    return True


def install_breakable_pcg_gdn_fix(*, force: bool = False) -> bool:
    """Idempotently install both breakable-PCG GDN/EAGLE fixes into SGLang.

    Gated by ``SGLANG_FIX_BREAKABLE_PCG_GDN=1`` unless ``force=True``.
    Safe no-op returning ``False`` when disabled or when SGLang is not installed.
    Returns ``True`` when the fix is active (both on first install and on
    subsequent idempotent calls).
    """
    if not force and not is_breakable_pcg_gdn_fix_enabled():
        return False

    try:
        from sglang.srt.layers import radix_linear_attention as rla_mod
        from sglang.srt.model_executor.runner import (
            prefill_cuda_graph_runner as pcg_mod,
        )
    except ImportError:
        return False

    patched_rla = patch_radix_linear_attention(rla_mod)
    patched_pcg = patch_prefill_cuda_graph_runner(pcg_mod)

    if patched_rla or patched_pcg:
        print(
            "[sglang_breakable_pcg_fix] Installed: "
            "Bug#1 RadixLinearAttention PCG padded-tail zeroing + "
            "Bug#2 PrefillCudaGraphRunner Mamba radix-track propagation under EAGLE "
            f"(env {ENV_FLAG}=1)",
            flush=True,
        )
    return True
