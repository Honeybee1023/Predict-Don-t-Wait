"""SGLang scheduler & MambaRadixCache patches for short-EXTEND coalescing and O(1) chunk caching.

Opt-in runtime patches (all disabled by default) targeting two bottlenecks observed
on multi-turn agent workloads (e.g., Terminal-Bench 2.1 on Qwen3.8-27B TP=4):

1. ``SGLANG_PREFILL_DELAYER_FIX=1`` — Fixes three bugs in SGLang's
   ``PrefillDelayer`` and ``Scheduler`` prefill admission path:
   - Bug 1 (EMA decay + token-unaware queue trigger): Decouples queue-based
     coalescing from ``Scheduler.max_prefill_bs`` EMA decay (which decays to
     ``<= 1`` during decode stretches and disables coalescing) and adds
     ``queued_extend_tokens`` awareness so tiny 56-200 token tool-output EXTEND
     turns coalesce briefly while real prefills (``>= min_extend_tokens``) fire
     immediately with zero delay.
   - Bug 2 (Redundant CPU Gloo ``all_gather`` when ``dp_size == 1``): Uses a
     zero-collective local path when ``dp_size == 1``.
   - Bug 3 (Wasted pre-delay scheduler work): Short-circuits delayed passes in
     ``Scheduler._get_new_batch_prefill_raw`` *before* ``calc_priority()``,
     ``req.init_next_round_input()``, and Mamba/KV allocation churn.

   TP=4 Determinism Invariant (``dp_size == 1``, ``attn_tp_size > 1``):
   All TP ranks MUST make the exact same delay/allow decision on every forward
   pass or TP NCCL collectives will deadlock (rank 0 running EXTEND while rank 1
   runs DECODE). Because ``SchedulerRequestReceiver.recv_requests()`` broadcasts
   identical input requests from TP rank 0 to ranks 1..TP-1 before
   ``get_next_batch_to_run()``, all TP ranks hold identical ``waiting_queue``,
   ``running_batch``, ``chunked_req``, ``tree_cache``, pool usage counters, and
   ``PrefillDelayer._curr_state.delayed_count``. Therefore, when
   ``dp_size == 1`` and ``attn_tp_size > 1``, this patch NEVER branches on local
   ``time.perf_counter()`` (wall clock is recorded purely for metrics); the delay
   cap is strictly the deterministic integer counter
   ``prev_delayed_count < max_delay_passes`` — guaranteeing 100% TP determinism
   with ZERO Gloo communication.

2. ``SGLANG_MAMBA_CACHE_SKIP_REDUNDANT_MATCH=1`` — Eliminates the redundant
   ``match_prefix()`` full-sequence walk immediately after ``insert()`` in
   ``MambaRadixCache.cache_unfinished_req()``. Collects matched ``node.value``
   tensors and ``last_node`` during the single ``_insert_helper`` traversal, then
   performs the exact O(tree depth) LRU/timestamp refresh so tree topology,
   ``prefix_indices``, lock refcounts, evictable sizes, and Mamba states remain
   bit-for-bit identical.

3. ``SGLANG_UNIFIED_RADIX_SYNCFREE_EVICT=1`` — Eliminates two upstream
   ``UnifiedRadixCache`` eviction stalls (verified 28x slower per evict at
   ``page_size=64`` in SGLang 0.5.23):
   - Bug #1 (``FullComponent.apply_component_action``): Routes page-aligned
     ``FreeComponentDeviceSlot`` frees to ``free_segment(indices, start_pos=0)``
     instead of ``free(indices)``, eliminating per-leaf ``torch.unique`` ->
     ``cudaStreamSynchronize()`` stalls behind in-flight decode/prefill kernels.
     Safely falls back to ``free()`` if ``free_segment`` is absent or if
     ``indices`` is not a multiple of ``page_size``.
   - Bug #2 (``UnifiedRadixCache._evict_components`` + ``MambaSlotAllocator``):
     Wraps multi-leaf eviction loops in ``free_group_begin()/free_group_end()``
     (guarded against nested free groups and guaranteed closed via ``finally``),
     collapsing N per-leaf ``torch.cat`` reallocations into a single batched
     release for KV pages and Mamba slots.

4. ``SGLANG_UNIFIED_RADIX_SINGLE_WALK=1`` — Eliminates the redundant second
   ``match_prefix()`` full-sequence walk immediately after ``insert()`` in
   ``UnifiedRadixCache.cache_unfinished_req()``. Uses ``resolve_inserted_device_match``
   to evaluate component validators top-down along the O(tree depth) ancestor
   chain from ``root_node`` to ``result.last_device_node`` (including hybrid
   Mamba/SWA ancestor fallback and exact ``MATCH_END`` LRU/timestamp updates),
   with safe fallback to ``match_prefix()`` on non-Python tree cores.

5. ``SGLANG_MAMBA_FIX_BRANCHING_DOUBLE_MISS=1`` — Fixes SGLang 0.5.23's
   ``ScheduleBatch._mamba_radix_cache_v2_req_prepare_for_extend`` double-miss
   bug (PR #11). On a mid-sequence prefix-cache miss, ``match_prefix()`` rolls
   back Mamba to the last live checkpoint and sets ``req.mamba_branching_seqlen``
   to the aligned Full-KV hit. Upstream unconditionally overwrites the sole
   tracked Mamba checkpoint slot on extend with ``req.mamba_branching_seqlen``,
   discarding the entire recomputed tail ``[branching .. end_aligned]``; if
   decode does not cross ``mamba_track_interval`` (256 tokens), the next turn
   double-misses the entire tail. This patch preserves branching-point tracking
   on intermediate chunked-prefill chunks (free, since a later chunk tracks
   end-of-prefill) and on short-tail sibling forks
   (``tail_tokens <= max_branch_tail`` and ``tail_tokens <= branch_gain``),
   while preserving the end-of-prefill checkpoint otherwise. 100% deterministic
   across TP ranks and leaves ping-pong slot ownership completely invariant.

6. ``SGLANG_MAMBA_SYNCFREE_TRACK_INDICES=1`` — Eliminates host-GPU sync stalls
   in the Mamba/GDN/KDA EXTEND prefix-cache tracking path (PR #12):
   - Preserves host-side ``mamba_track_mask_cpu`` and ``mamba_track_seqlens_cpu``
     mirrors already built in ``ScheduleBatch.prepare_for_extend`` (and
     ``mamba_track_mask_cpu`` in ``prepare_for_decode``), eliminating per-request
     ``.item()`` syncs on ``req.mamba_ping_pong_track_buffer`` during extend prep.
   - Replaces the 6 consecutive blocking ``.cpu()`` D2H syncs in
     ``MambaAttnBackendBase._init_track_ssm_indices`` with a pure-CPU row
     classification pass (using existing ``extend_seq_lens_cpu``,
     ``extend_prefix_lens_cpu``, ``mamba_track_mask_cpu``, and
     ``mamba_track_seqlens_cpu``) + ONE packed non-blocking H2D transfer +
     sync-free GPU integer gathers on ``mamba_cache_indices`` and
     ``forward_batch.mamba_track_indices`` (preserving virtual->physical
     translation under ``UnifiedHybridReqToTokenPool``).
   - Eliminates ``bool(forward_batch.mamba_track_mask.any())`` in
     ``_forward_metadata``, CUDA boolean-mask ``nonzero`` sync in
     ``_init_track_conv_indices``, ``mamba_track_mask.nonzero()`` syncs in
     ``GDNAttnBackend`` / ``KDAAttnBackend`` / ``Mamba2Metadata``, and the 4
     ``.to("cpu")`` syncs in FlashInfer GDN's
     ``maybe_build_flashinfer_checkpoint_plan``. Gracefully falls back to
     upstream whenever CPU mirrors are absent or length-mismatched.

7. ``SGLANG_EAGLE_SYNCFREE_H2D=1`` — Eliminates pageable H2D stream-sync
   bubbles on every EAGLE-3 decode/verify step and every EXTEND prefill step
   (PR #13):
   - ``speculative/eagle_utils.py`` (``eagle_prepare_for_decode``): Early-returns
     with zero tensor allocation and zero H2D when ``num_needed_tokens == 0``
     (~85-95% of decode steps at ``page_size=64``, while preserving the
     ``max(nxt_kv_lens) <= row_width`` fail-fast assert in pure Python); when
     ``num_needed_tokens > 0``, packs ``[cur_kv_lens, nxt_kv_lens]`` into ONE
     pinned ``int32`` host tensor (``pin_memory=is_pin_memory_available(...)``)
     and copies via a single truly async ``non_blocking=True`` DMA.
   - ``mem_cache/allocation.py`` (``alloc_for_extend``): Runs
     ``alloc_req_slots`` first and packs ``[prefix_lens, extend_lens,
     req_pool_indices]`` into ONE pinned ``int64`` tensor + single async H2D
     (replacing 3 unpinned pageable H2Ds per EXTEND).
   - ``model_executor/forward_batch_info.py`` (``ForwardBatch.init_new``):
     Packs ``[extend_seq_lens, extend_prefix_lens]`` into ONE pinned ``int32``
     tensor + single async H2D (and pins ``global_num_tokens*`` on DP batches)
     while preserving full ``*args, **kwargs`` forwarding, ``*_cpu`` mirrors,
     mRoPE safety, and PR #12 composability in either install order.

8. ``SGLANG_EAGLE_FAST_DRAFT_EXTEND=1`` — Eliminates two EAGLE-3 draft-extend
   hot-path bottlenecks (PR #14 Parts A & B):
   - Part A (``layers/attention/flashattention_backend.py``,
     ``_apply_cuda_graph_metadata`` for ``DRAFT_EXTEND_V2``): Under sync-free
     overlap (``seq_lens_cpu is None``), replaces the full-width
     ``max_context_len`` page-table slice (4 PyTorch ops + 2 full-width
     ``[bs, max_num_pages]`` temp allocs every decode step) with on-device
     ``build_trtllm_mha_page_table(...)`` (0 temp allocs, touches only active
     pages, with clean fallback for ``UnifiedSWAKVPool`` when
     ``full_to_swa_index_mapping is None``) and reuses the in-place precomputed
     uniform ``cu_seqlens_q`` buffer when ``extend_seq_lens`` is constant
     (preserving exact CUDA-Graph buffer pointer stability).
   - Part B (``speculative/eagle_worker_v2.py``,
     ``_draft_extend_for_prefill``): Replaces the per-request Python ``for``
     loop (``2*B`` kernel launches + ``B`` temp ``torch.cat`` allocs) with 2
     vectorized GPU ops (``new_input_ids[:-1].copy_(batch.input_ids[1:])`` +
     vectorized ``index_copy_`` tail scatter with single pinned async H2D of
     tail positions; 0 H2D for ``bs == 1`` or all-length-1 batches).

9. ``SGLANG_EAGLE_ZEROALLOC_SAMPLE=1`` — Eliminates a ~254 MB transient
   scaled-logits allocation and 2 redundant NCCL TP broadcasts on non-greedy
   EAGLE-3 ``TARGET_VERIFY`` (PR #14 Part C, ``speculative/eagle_utils.py``
   ``eagle_sample``):
   - (a) Preserves full-shape ``draft_probs = torch.zeros_like(target_probs)``
     when ``not use_rejection_sampling`` because
     ``sgl_kernel.tree_speculative_sampling_target_only`` mutates
     ``draft_probs`` in-place on candidate rejection and reads the full vocab
     during residual ``max(q - p, 0)`` sampling (an undersized ``(1, 1, 1)``
     tensor causes CUDA OOB write/read corruption).
   - (b) Uses in-place ``next_token_logits.div_(expanded_temperature)`` ONLY
     when provably safe (``not batch.return_logprob``, ``SIMULATE_ACC_LEN <= 0``,
     floating-point without dtype upcast, and non-zero strides), eliminating
     the 254 MB scaled-logits allocation without corrupting logprobs or
     truncating BF16/FP16 logits.
   - (c) Allocates ``predict``, ``accept_index``, and ``num_correct_drafts``
     as C-contiguous slices of ONE flat ``int32`` buffer so TP synchronization
     issues ONE ``tp_group.broadcast(packed, src=0)`` instead of three.
   - Composes cleanly with ``sglang_qwen38_fastpath``
     (``SHARD_GREEDY_VERIFY=0/1``) in either installation order.

10. ``SGLANG_GDN_SYNCFREE_CHUNK_META=1`` — Eliminates the mid-forward
    ``cudaStreamSynchronize()`` in FLA ``prepare_chunk_indices`` (``tolist()``)
    and redundant per-layer ``prepare_chunk_offsets`` / ``chunk_fwd_o`` /
    autograd wrapper overhead on Triton GDN ``EXTEND`` steps (PR #15 Part A):
    - Precomputes ``chunk_indices`` (``[total_chunks, 2]``, ``query_start_loc.dtype``)
      and ``chunk_offsets`` (``[bs + 1]``, ``int64``) ONCE on CPU from
      ``forward_batch.extend_seq_lens_cpu`` in ``GDNAttnBackend.init_forward_metadata``,
      uploading both in ONE packed pinned async H2D transfer.
    - Threads optional ``chunk_indices`` / ``chunk_offsets`` through
      ``TritonGDNKernel.extend -> chunk_gated_delta_rule ->
      chunk_gated_delta_rule_fwd -> chunk_gated_delta_rule_fwd_h / chunk_fwd_o``,
      falling back identically when ``None`` (standalone callers, CPU/NPU,
      CUDA-Graph capture, or missing ``extend_seq_lens_cpu``).
    - Bypasses ``ChunkGatedDeltaRuleFunction.apply`` autograd overhead when
      ``not torch.is_grad_enabled()`` while preserving exact ``@input_guard``
      (contiguity + device context) and ``@autocast_custom_fwd`` semantics.

11. ``SGLANG_MAMBA_LAZY_SYNCFREE_TRACK=1`` — Eliminates lazy-mode Mamba
    ping-pong ``.item()`` ``cudaStreamSynchronize()`` stalls across decode &
    speculative verify steps (PR #15 Part B):
    - Maintains a 2-element Python ``list[int]`` CPU mirror
      (``req.mamba_ping_pong_track_buffer_cpu``) updated sync-free in
      ``HybridReqToTokenPool._alloc_ping_pong_buffer``,
      ``set_mamba_ping_pong_slot``, ``free_mamba_cache``,
      ``Req.reset_for_retract``, and ``SessionSlot`` (exact ``int`` on CPU/int
      writes, ``1`` occupied sentinel on CUDA tensor writes, ``-1`` on clear).
    - Reads the CPU mirror instead of GPU ``.item()`` in
      ``ScheduleBatch.mamba_lazy_prealloc_at_boundary``,
      ``ScheduleBatch.mamba_lazy_spec_prepare``,
      ``SchedulerBatchResultProcessor._mamba_lazy_spec_update``, and
      ``SchedulerBatchResultProcessor.mamba_lazy_post_decode_at_boundary``
      (falling back to ``.item()`` if the mirror is ``None``).

Environment variables (all opt-in, default disabled):
  - ``SGLANG_PREFILL_DELAYER_FIX`` (default ``"0"``)
  - ``SGLANG_PREFILL_DELAYER_MIN_QUEUE`` (default ``"4"``)
  - ``SGLANG_PREFILL_DELAYER_MIN_EXTEND_TOKENS`` (default ``"1024"``)
  - ``SGLANG_PREFILL_DELAYER_MAX_PASSES`` (default ``"4"``)
  - ``SGLANG_PREFILL_DELAYER_MAX_DELAY_MS`` (default ``"50"``)
  - ``SGLANG_MAMBA_CACHE_SKIP_REDUNDANT_MATCH`` (default ``"0"``)
  - ``SGLANG_UNIFIED_RADIX_SYNCFREE_EVICT`` (default ``"0"``)
  - ``SGLANG_UNIFIED_RADIX_SINGLE_WALK`` (default ``"0"``)
  - ``SGLANG_MAMBA_FIX_BRANCHING_DOUBLE_MISS`` (default ``"0"``)
  - ``SGLANG_MAMBA_BRANCHING_MAX_TAIL`` (optional int; default ``server_args.mamba_track_interval`` or ``256``)
  - ``SGLANG_MAMBA_SYNCFREE_TRACK_INDICES`` (default ``"0"``)
  - ``SGLANG_EAGLE_SYNCFREE_H2D`` (default ``"0"``)
  - ``SGLANG_EAGLE_FAST_DRAFT_EXTEND`` (default ``"0"``)
  - ``SGLANG_EAGLE_ZEROALLOC_SAMPLE`` (default ``"0"``)
  - ``SGLANG_GDN_SYNCFREE_CHUNK_META`` (default ``"0"``)
  - ``SGLANG_MAMBA_LAZY_SYNCFREE_TRACK`` (default ``"0"``)
  - ``SGLANG_EAGLE_STATIC_CHAIN_FASTPATH`` (default ``"0"``)
  - ``SGLANG_PCG_GDN_SLICE_EXTEND`` (default ``"0"``)

12. ``SGLANG_EAGLE_STATIC_CHAIN_FASTPATH=1`` — Eliminates per-step EAGLE-3
    ``topk == 1`` tree-building allocations/kernels and ``topk > 1`` FA3
    ``DRAFT_DECODE`` full-width page-table copies (PR #16):
    - Part A (``speculative/eagle_utils.py`` ``build_tree_kernel_efficient`` &
      ``speculative/eagle_worker_common.py`` ``build_eagle_verify_input``):
      For standard linear-chain verification (``topk == 1`` and
      ``num_verify_tokens == spec_steps + 1``), caches immutable contiguous
      static tables per ``(device, num_verify_tokens)`` (``retrieve_index``,
      ``retrieve_next_token``, ``retrieve_next_sibling``, causal lower-triangular
      ``QLEN_ONLY`` ``tree_mask``, and step/full-mask offset vectors), slicing
      ``[:bs]`` with ZERO allocations, ZERO ``torch.full(-1)`` memsets, and ZERO
      ``sgl_build_tree_kernel_efficient`` launches. ``positions`` and
      ``draft_tokens`` are freshly computed per step (zero overlap aliasing).
      When ``verify_mask.is_read`` is ``False`` in ``QLEN_ONLY`` mode, skips
      mutating ``verify_mask.buffer`` altogether; falls back identically for
      ``topk > 1``, ``QLEN_ONLY_BITPACKING``, or non-standard shapes.
    - Part B (``layers/attention/flashattention_backend.py``,
      ``_apply_cuda_graph_metadata`` ``DRAFT_DECODE`` ``topk > 1`` branch):
      Replaces the full-width ``max_context_len`` ``req_to_token`` gather +
      floor-div + copy with on-device ``build_trtllm_mha_page_table(...)``
      sliced to ``min(page_table.shape[1], max_num_pages)`` (0 temp allocations,
      touches only active ``cache_seqlens`` pages, guarded by
      ``(not has_swa or full_to_swa is not None) and (4096 % page_size == 0)``
      with clean ``UnifiedSWAKVPool`` / non-divisor fallback).

13. ``SGLANG_PCG_GDN_SLICE_EXTEND=1`` — Fixes breakable Prefill CUDA Graph
    padded-tail divergence across full attention (``radix_attention.py``),
    ``GDNAttnBackend.forward_extend``, and ``PrefillCudaGraphRunner.load_batch``
    (PR #9):
    - Under non-DP breakable PCG replay, ``forward_batch.num_token_non_padded_cpu``
      can be ``None`` while ``context.raw_num_tokens < bucket``. Without a
      fallback to ``context.raw_num_tokens``, ``radix_attention.py`` slices
      with ``[:None]`` and passes full padded ``q/k/v``, padded ``_attn_output``,
      and zero-padded ``out_cache_loc`` into ``set_kv_buffer`` and FA3.
      Wraps ``radix_attention._unified_attention_with_output_impl``,
      ``radix_attention.attention_with_output_extra_kwargs``, and
      ``PrefillCudaGraphRunner.load_batch`` to fall back to
      ``context.raw_num_tokens`` / ``self.raw_num_tokens`` when
      ``num_token_non_padded_cpu is None``.
    - In ``GDNAttnBackend.forward_extend``, when ``not is_target_verify`` and
      ``0 < extend_num_tokens < seq_len`` (outside CUDA graph capture), slices
      ``mixed_qkv[:ext]``, ``a[:ext]``, ``b[:ext]`` so ``causal_conv1d_fn`` and
      FLA chunk kernels run on exact length ``ext``, then returns a zero-tailed
      ``(1, seq_len, HV, V)`` tensor. Unpadded ``ext == seq_len`` and
      ``TARGET_VERIFY`` are zero-copy pass-throughs.
"""

from __future__ import annotations

import contextlib
import logging
import math
import os
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

_INSTALLED_STATE: Dict[str, bool] = {
    "prefill_delayer_fix": False,
    "mamba_cache_skip_redundant_match": False,
    "unified_radix_syncfree_evict": False,
    "unified_radix_single_walk": False,
    "mamba_fix_branching_double_miss": False,
    "mamba_syncfree_track_indices": False,
    "eagle_syncfree_h2d": False,
    "eagle_fast_draft_extend": False,
    "eagle_zeroalloc_sample": False,
    "gdn_syncfree_chunk_meta": False,
    "mamba_lazy_syncfree_track": False,
    "eagle_static_chain_fastpath": False,
    "pcg_gdn_slice_extend": False,
}

_PATCH_ATTR_DELAYER = "_sparseattn_prefill_delayer_fix_v1"
_PATCH_ATTR_SCHEDULER = "_sparseattn_scheduler_delayer_fix_v1"
_PATCH_ATTR_MAMBA = "_sparseattn_mamba_skip_redundant_match_v1"
_PATCH_ATTR_UNIFIED_FULL_EVICT = "_sparseattn_unified_full_syncfree_evict_v1"
_PATCH_ATTR_UNIFIED_CACHE_EVICT = "_sparseattn_unified_cache_evict_group_v1"
_PATCH_ATTR_MAMBA_SLOT_GROUP = "_sparseattn_mamba_slot_free_group_v1"
_PATCH_ATTR_UNIFIED_SINGLE_WALK = "_sparseattn_unified_single_walk_v1"
_PATCH_ATTR_MAMBA_BRANCHING_DOUBLE_MISS = (
    "_sparseattn_mamba_fix_branching_double_miss_v1"
)
_PATCH_ATTR_MAMBA_SYNCFREE_SB = "_sparseattn_mamba_syncfree_sb_v1"
_PATCH_ATTR_MAMBA_SYNCFREE_FB = "_sparseattn_mamba_syncfree_fb_v1"
_PATCH_ATTR_MAMBA_SYNCFREE_PCG = "_sparseattn_mamba_syncfree_pcg_v1"
_PATCH_ATTR_MAMBA_SYNCFREE_SPEC = "_sparseattn_mamba_syncfree_spec_v1"
_PATCH_ATTR_MAMBA_SYNCFREE_BACKEND = "_sparseattn_mamba_syncfree_backend_v1"
_PATCH_ATTR_MAMBA_SYNCFREE_GDN = "_sparseattn_mamba_syncfree_gdn_v1"
_PATCH_ATTR_MAMBA_SYNCFREE_KDA = "_sparseattn_mamba_syncfree_kda_v1"
_PATCH_ATTR_MAMBA_SYNCFREE_MAMBA2_META = "_sparseattn_mamba_syncfree_mamba2_meta_v1"
_PATCH_ATTR_MAMBA_SYNCFREE_FI_GDN = "_sparseattn_mamba_syncfree_fi_gdn_v1"
_PATCH_ATTR_EAGLE_SYNCFREE_UTILS = "_sparseattn_eagle_syncfree_h2d_utils_v1"
_PATCH_ATTR_EAGLE_SYNCFREE_ALLOC = "_sparseattn_eagle_syncfree_h2d_alloc_v1"
_PATCH_ATTR_EAGLE_SYNCFREE_FB = "_sparseattn_eagle_syncfree_h2d_fb_v1"
_PATCH_ATTR_EAGLE_FAST_DE_FA3 = "_sparseattn_eagle_fast_draft_extend_fa3_v1"
_PATCH_ATTR_EAGLE_FAST_DE_WORKER = "_sparseattn_eagle_fast_draft_extend_worker_v1"
_PATCH_ATTR_EAGLE_ZEROALLOC_SAMPLE = "_sparseattn_eagle_zeroalloc_sample_v1"
_PATCH_ATTR_GDN_CHUNK_META_INDEX = "_sparseattn_gdn_chunk_meta_index_v1"
_PATCH_ATTR_GDN_CHUNK_META_O = "_sparseattn_gdn_chunk_meta_o_v1"
_PATCH_ATTR_GDN_CHUNK_META_H = "_sparseattn_gdn_chunk_meta_h_v1"
_PATCH_ATTR_GDN_CHUNK_META_CHUNK = "_sparseattn_gdn_chunk_meta_chunk_v1"
_PATCH_ATTR_GDN_CHUNK_META_TRITON = "_sparseattn_gdn_chunk_meta_triton_v1"
_PATCH_ATTR_GDN_CHUNK_META_BACKEND = "_sparseattn_gdn_chunk_meta_backend_v1"
_PATCH_ATTR_MAMBA_LAZY_POOL = "_sparseattn_mamba_lazy_syncfree_pool_v1"
_PATCH_ATTR_MAMBA_LAZY_SB = "_sparseattn_mamba_lazy_syncfree_sb_v1"
_PATCH_ATTR_MAMBA_LAZY_BRP = "_sparseattn_mamba_lazy_syncfree_brp_v1"
_PATCH_ATTR_MAMBA_LAZY_SESSION = "_sparseattn_mamba_lazy_syncfree_session_v1"
_PATCH_ATTR_EAGLE_STATIC_CHAIN_UTILS = "_sparseattn_eagle_static_chain_utils_v1"
_PATCH_ATTR_EAGLE_STATIC_CHAIN_COMMON = "_sparseattn_eagle_static_chain_common_v1"
_PATCH_ATTR_EAGLE_STATIC_CHAIN_FA3 = "_sparseattn_eagle_static_chain_fa3_v1"
_PATCH_ATTR_PCG_GDN_SLICE_EXTEND = "_sparseattn_pcg_gdn_slice_extend_v1"
_PATCH_ATTR_PCG_RADIX_ATTN_SLICE = "_sparseattn_pcg_radix_attn_slice_v1"
_PATCH_ATTR_PCG_RUNNER_NONPADDED = "_sparseattn_pcg_runner_nonpadded_v1"


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return int(raw.strip())
    except ValueError:
        logger.warning("Invalid integer for %s=%r; using default %d", name, raw, default)
        return default


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return float(raw.strip())
    except ValueError:
        logger.warning("Invalid float for %s=%r; using default %s", name, raw, default)
        return default


def get_installed_patches() -> Dict[str, bool]:
    """Return a copy of the currently installed patch status flags."""
    return dict(_INSTALLED_STATE)


# ---------------------------------------------------------------------------
# Pure read-only prefix-length probe & extend-token estimator
# ---------------------------------------------------------------------------


def _req_token_ids(req: Any) -> Optional[Sequence[int]]:
    """Return a request's full prompt+output token sequence without mutating req."""
    origin = getattr(req, "origin_input_ids", None)
    output = getattr(req, "output_ids", None)
    if origin is not None:
        if output:
            return list(origin) + list(output)
        return origin
    fill_ids = getattr(req, "fill_ids", None)
    if fill_ids is not None:
        return fill_ids
    return None


def _readonly_match_prefix_len(
    tree_cache: Any,
    token_ids: Sequence[int],
    extra_key: Any = None,
) -> int:
    """Estimate cached prefix length in ``tree_cache`` with ZERO side effects.

    Unlike ``tree_cache.match_prefix()``, this probe NEVER splits tree nodes,
    NEVER mutates LRU lists or timestamps, and NEVER allocates Mamba COW slots.
    Because all TP ranks (when ``dp_size == 1``) share identical ``tree_cache``
    topology, this returns the exact same integer on every TP rank.
    """
    if tree_cache is None or getattr(tree_cache, "disable", False):
        return 0
    root_node = getattr(tree_cache, "root_node", None)
    if root_node is None or not getattr(root_node, "children", None):
        return 0

    page_size = int(getattr(tree_cache, "page_size", 1) or 1)
    total_len = len(token_ids)
    aligned_len = (total_len // page_size) * page_size
    if aligned_len <= 0:
        return 0

    is_mamba = False
    supports_mamba_fn = getattr(tree_cache, "supports_mamba", None)
    if callable(supports_mamba_fn):
        try:
            is_mamba = bool(supports_mamba_fn())
        except Exception:
            is_mamba = False

    # Construct a compatible RadixKey using root_node.key's own class when
    # available so we never depend on a specific import path.
    root_key = getattr(root_node, "key", None)
    if root_key is not None and hasattr(root_key, "child_key") and hasattr(root_key, "match"):
        key_cls = type(root_key)
        key = key_cls(token_ids[:aligned_len], extra_key)
        node = root_node
        matched_len = 0
        best_matched_len = 0
        while len(key) >= page_size:
            child_key = key.child_key(page_size)
            child = node.children.get(child_key)
            if child is None:
                break
            if is_mamba and getattr(node, "mamba_value", None) is not None:
                best_matched_len = matched_len
            prefix_len = int(child.key.match(key, page_size=page_size))
            if prefix_len <= 0:
                break
            matched_len += prefix_len
            if prefix_len < len(child.key):
                # In MambaRadixCache, a partial edge match creates a tombstone
                # (mamba_value=None), so the usable prefix stays at the last
                # ancestor with a live mamba checkpoint.
                if not is_mamba:
                    best_matched_len = matched_len
                return best_matched_len
            node = child
            key = key[prefix_len:]
        if not is_mamba or getattr(node, "mamba_value", None) is not None:
            best_matched_len = matched_len
        return best_matched_len

    # Fallback for plain sequence-keyed radix caches (tuple/list keys).
    seq = token_ids[:aligned_len]
    pos = 0
    node = root_node
    matched_len = 0
    best_matched_len = 0
    while aligned_len - pos >= page_size:
        child_key = tuple(seq[pos : pos + page_size]) if page_size > 1 else seq[pos]
        child = node.children.get(child_key)
        if child is None:
            break
        if is_mamba and getattr(node, "mamba_value", None) is not None:
            best_matched_len = matched_len
        ck = child.key
        max_cmp = min(len(ck), aligned_len - pos)
        i = 0
        while i < max_cmp and ck[i] == seq[pos + i]:
            i += 1
        prefix_len = (i // page_size) * page_size
        if prefix_len <= 0:
            break
        matched_len += prefix_len
        pos += prefix_len
        if prefix_len < len(ck):
            if not is_mamba:
                best_matched_len = matched_len
            return best_matched_len
        node = child
    if not is_mamba or getattr(node, "mamba_value", None) is not None:
        best_matched_len = matched_len
    return best_matched_len


def estimate_queued_extend_tokens(
    waiting_queue: Sequence[Any],
    tree_cache: Any = None,
    limit: Optional[int] = None,
) -> int:
    """Estimate total uncached extend tokens across ``waiting_queue``.

    Pure read-only and 100% deterministic across TP ranks when ``dp_size == 1``.
    Short-circuits as soon as accumulated tokens reach ``limit`` (if given).
    """
    total_extend = 0
    for req in waiting_queue:
        token_ids = _req_token_ids(req)
        prefix_indices = getattr(req, "prefix_indices", None)
        if token_ids is not None:
            total_len = len(token_ids)
            if total_len == 0:
                est = 0
            elif prefix_indices is not None and len(prefix_indices) > 0:
                est = max(0, total_len - len(prefix_indices))
            else:
                # Avoid even walking the radix tree if raw total_len cannot push
                # the queue to `limit` and tree_cache is None.
                if tree_cache is not None and not getattr(tree_cache, "disable", False):
                    matched = _readonly_match_prefix_len(
                        tree_cache,
                        token_ids,
                        extra_key=getattr(req, "extra_key", None),
                    )
                    est = max(0, total_len - matched)
                else:
                    est = total_len
        else:
            est = max(0, int(getattr(req, "extend_input_len", 0) or 0))
        total_extend += est
        if limit is not None and limit > 0 and total_extend >= limit:
            return total_extend
    return total_extend


# ---------------------------------------------------------------------------
# Patch 1: PrefillDelayer & Scheduler fixes (Bugs 1, 2, 3)
# ---------------------------------------------------------------------------


def _resolve_delayer_config(
    delayer: Any,
    *,
    default_min_queue: int,
    default_min_extend_tokens: int,
    default_max_passes: int,
    default_max_delay_ms: float,
    env_max_passes_explicit: bool,
    env_max_delay_ms_explicit: bool,
) -> Tuple[int, int, int, float, int]:
    """Resolve effective config for a PrefillDelayer instance."""
    min_queue = getattr(delayer, "_sparseattn_min_queue", default_min_queue)
    min_extend_tokens = getattr(
        delayer, "_sparseattn_min_extend_tokens", default_min_extend_tokens
    )

    if hasattr(delayer, "_sparseattn_max_delay_passes"):
        max_delay_passes = int(delayer._sparseattn_max_delay_passes)
    else:
        raw_passes = int(getattr(delayer, "_max_delay_passes", default_max_passes))
        if env_max_passes_explicit:
            max_delay_passes = max(0, default_max_passes)
        elif raw_passes <= 0:
            max_delay_passes = 0
        else:
            max_delay_passes = min(raw_passes, default_max_passes)

    if hasattr(delayer, "_sparseattn_max_delay_ms"):
        max_delay_ms = float(delayer._sparseattn_max_delay_ms)
    else:
        raw_ms = float(getattr(delayer, "_max_delay_ms", default_max_delay_ms))
        if env_max_delay_ms_explicit:
            max_delay_ms = max(0.0, default_max_delay_ms)
        else:
            max_delay_ms = min(raw_ms, default_max_delay_ms)

    attn_tp_size = getattr(delayer, "attn_tp_size", None)
    if attn_tp_size is None:
        buf = getattr(delayer, "_global_info_buffer", None)
        if buf is not None and hasattr(buf, "shape") and len(buf.shape) >= 2:
            attn_tp_size = int(buf.shape[1])
        else:
            attn_tp_size = 1

    return min_queue, min_extend_tokens, max_delay_passes, max_delay_ms, int(attn_tp_size)


def install_prefill_delayer_fix(
    *,
    min_queue: Optional[int] = None,
    min_extend_tokens: Optional[int] = None,
    max_delay_passes: Optional[int] = None,
    max_delay_ms: Optional[float] = None,
) -> bool:
    """Install fixes for PrefillDelayer Bugs 1, 2, 3 onto imported SGLang classes.

    Idempotent per target class. Returns ``True`` if patched (or already patched),
    ``False`` if SGLang modules are unavailable or incompatible.
    """
    try:
        import sglang.srt.managers.prefill_delayer as pd_mod
    except Exception:
        return False

    PrefillDelayer = getattr(pd_mod, "PrefillDelayer", None)
    SinglePass = getattr(pd_mod, "PrefillDelayerSinglePassExecutor", None)
    _State = getattr(pd_mod, "_State", None)
    _NegotiateOutput = getattr(pd_mod, "_NegotiateOutput", None)
    if None in (PrefillDelayer, SinglePass, _State, _NegotiateOutput):
        return False

    eff_min_queue = (
        max(0, int(min_queue))
        if min_queue is not None
        else max(0, _env_int("SGLANG_PREFILL_DELAYER_MIN_QUEUE", 4))
    )
    eff_min_extend_tokens = (
        max(0, int(min_extend_tokens))
        if min_extend_tokens is not None
        else max(0, _env_int("SGLANG_PREFILL_DELAYER_MIN_EXTEND_TOKENS", 1024))
    )
    env_max_passes_explicit = (
        max_delay_passes is not None
        or os.environ.get("SGLANG_PREFILL_DELAYER_MAX_PASSES") is not None
    )
    eff_max_passes = (
        max(0, int(max_delay_passes))
        if max_delay_passes is not None
        else max(0, _env_int("SGLANG_PREFILL_DELAYER_MAX_PASSES", 4))
    )
    env_max_delay_ms_explicit = (
        max_delay_ms is not None
        or os.environ.get("SGLANG_PREFILL_DELAYER_MAX_DELAY_MS") is not None
    )
    eff_max_delay_ms = (
        max(0.0, float(max_delay_ms))
        if max_delay_ms is not None
        else max(0.0, _env_float("SGLANG_PREFILL_DELAYER_MAX_DELAY_MS", 50.0))
    )

    if not getattr(PrefillDelayer, _PATCH_ATTR_DELAYER, False):
        orig_init = PrefillDelayer.__init__

        def _patched_init(
            self,
            dp_size: int,
            attn_tp_size: int,
            cpu_group,
            server_args,
            max_delay_passes: int,
            token_usage_low_watermark: Optional[float],
            metrics_collector=None,
            device="cpu",
            device_group=None,
        ):
            orig_init(
                self,
                dp_size=dp_size,
                attn_tp_size=attn_tp_size,
                cpu_group=cpu_group,
                server_args=server_args,
                max_delay_passes=max_delay_passes,
                token_usage_low_watermark=token_usage_low_watermark,
                metrics_collector=metrics_collector,
                device=device,
                device_group=device_group,
            )
            self.attn_tp_size = int(attn_tp_size)
            self._sparseattn_min_queue = eff_min_queue
            self._sparseattn_min_extend_tokens = eff_min_extend_tokens
            if env_max_passes_explicit:
                self._sparseattn_max_delay_passes = eff_max_passes
            elif max_delay_passes <= 0:
                self._sparseattn_max_delay_passes = 0
            else:
                self._sparseattn_max_delay_passes = min(
                    int(max_delay_passes), eff_max_passes
                )
            if env_max_delay_ms_explicit:
                self._sparseattn_max_delay_ms = eff_max_delay_ms
            else:
                self._sparseattn_max_delay_ms = min(
                    float(self._max_delay_ms), eff_max_delay_ms
                )
            if eff_min_queue > 0:
                self._queue_trigger_enabled = True

            # Resize gather buffer to 7 columns when dp_size > 1 so DP ranks
            # also synchronize queued_extend_tokens and wall_clock_expired.
            if self.dp_size > 1:
                import torch

                dp_size_dim = dp_size if self.enable_dp_attention else 1
                self._global_info_buffer = torch.empty(
                    (dp_size_dim, attn_tp_size, 7),
                    dtype=torch.int64,
                    device=self._gather_device,
                )

        def _patched_gather_info(
            self,
            local_prefillable: bool,
            local_token_watermark_force_allow: bool,
            running_batch: int = 0,
            max_prefill_bs: int = 0,
            waiting_queue_len: int = 0,
            queued_extend_tokens: int = -1,
            local_wall_clock_expired: int = 0,
        ):
            import torch

            # Bug 2 fix: when dp_size == 1, all TP ranks hold identical
            # scheduler state; skip torch.distributed.all_gather_into_tensor!
            if self.dp_size == 1:
                return torch.tensor(
                    [
                        [
                            int(local_prefillable),
                            int(local_token_watermark_force_allow),
                            int(running_batch),
                            int(max_prefill_bs),
                            int(waiting_queue_len),
                            int(queued_extend_tokens),
                            int(local_wall_clock_expired),
                        ]
                    ],
                    device=self._gather_device,
                    dtype=torch.int64,
                )

            if self._global_info_buffer.shape[-1] != 7:
                dp_dim, tp_dim = (
                    self._global_info_buffer.shape[0],
                    self._global_info_buffer.shape[1],
                )
                self._global_info_buffer = torch.empty(
                    (dp_dim, tp_dim, 7),
                    dtype=torch.int64,
                    device=self._gather_device,
                )

            local_info = torch.tensor(
                [
                    int(local_prefillable),
                    int(local_token_watermark_force_allow),
                    int(running_batch),
                    int(max_prefill_bs),
                    int(waiting_queue_len),
                    int(queued_extend_tokens),
                    int(local_wall_clock_expired),
                ],
                device=self._gather_device,
                dtype=torch.int64,
            )
            torch.distributed.all_gather_into_tensor(
                self._global_info_buffer.flatten(),
                local_info,
                group=self._gather_group,
            )
            return self._global_info_buffer[:, 0, :]

        def _patched_negotiate_should_allow_prefill(
            self,
            local_prefillable: bool,
            token_usage: float,
            running_batch: int = 0,
            max_prefill_bs: int = 0,
            max_running_requests: int = 0,
            waiting_queue_len: int = 0,
            queued_extend_tokens: Optional[int] = None,
            chunked_in_flight: bool = False,
        ):
            out = self._negotiate_should_allow_prefill_pure(
                prev_state=self._curr_state,
                local_prefillable=local_prefillable,
                token_usage=token_usage,
                running_batch=running_batch,
                max_prefill_bs=max_prefill_bs,
                max_running_requests=max_running_requests,
                waiting_queue_len=waiting_queue_len,
                queued_extend_tokens=queued_extend_tokens,
                chunked_in_flight=chunked_in_flight,
            )
            self._curr_state = out.next_state
            return out

        def _patched_negotiate_should_allow_prefill_pure(
            self,
            prev_state,
            local_prefillable: bool,
            token_usage: float,
            running_batch: int = 0,
            max_prefill_bs: int = 0,
            max_running_requests: int = 0,
            waiting_queue_len: int = 0,
            queued_extend_tokens: Optional[int] = None,
            chunked_in_flight: bool = False,
        ):
            (
                cfg_min_queue,
                cfg_min_extend_tokens,
                cfg_max_passes,
                cfg_max_delay_ms,
                attn_tp_size,
            ) = _resolve_delayer_config(
                self,
                default_min_queue=eff_min_queue,
                default_min_extend_tokens=eff_min_extend_tokens,
                default_max_passes=eff_max_passes,
                default_max_delay_ms=eff_max_delay_ms,
                env_max_passes_explicit=env_max_passes_explicit,
                env_max_delay_ms_explicit=env_max_delay_ms_explicit,
            )

            # Metrics-only wall-clock observation (never used for TP>1 branching).
            wait_info = dict(
                wait_forward_passes=prev_state.delayed_count if prev_state else 0,
                wait_seconds=(
                    (time.perf_counter() - prev_state.start_time) if prev_state else 0.0
                ),
            )

            local_token_watermark_force_allow = (
                local_prefillable
                and ((x := self._token_usage_low_watermark) is not None)
                and (token_usage < x)
            )
            packed_extend_tokens = (
                -1 if queued_extend_tokens is None else int(queued_extend_tokens)
            )

            # TP=4 Determinism Invariant:
            # - dp_size == 1, attn_tp_size > 1: NEVER branch on local perf_counter().
            #   Only deterministic config (max_delay_ms <= 0) or integer
            #   delayed_count < max_delay_passes bounds the wait.
            # - dp_size == 1, attn_tp_size == 1: single rank -> wall clock is safe.
            # - dp_size > 1: wall-clock flag is synchronized across ranks via
            #   all_gather_into_tensor in _gather_info().
            if self.dp_size == 1:
                if attn_tp_size > 1:
                    global_wall_clock_expired = cfg_max_delay_ms <= 0.0
                else:
                    global_wall_clock_expired = cfg_max_delay_ms <= 0.0 or (
                        prev_state is not None
                        and (wait_info["wait_seconds"] * 1000.0) >= cfg_max_delay_ms
                    )

                prefillable_status = "all" if local_prefillable else "none"
                global_exists_token_watermark_force_allow = (
                    local_token_watermark_force_allow
                )
                global_running_batch_max = int(running_batch)
                global_max_prefill_bs_max = int(max_prefill_bs)
                global_waiting_queue_max = int(waiting_queue_len)
                global_queued_extend_tokens_max = packed_extend_tokens
                debug_info = dict(
                    input_estimation=prefillable_status,
                    num_prefillable=int(local_prefillable),
                    num_token_watermark_force_allow=int(
                        local_token_watermark_force_allow
                    ),
                )
            else:
                local_wall_clock_expired = int(
                    cfg_max_delay_ms <= 0.0
                    or (
                        prev_state is not None
                        and (wait_info["wait_seconds"] * 1000.0) >= cfg_max_delay_ms
                    )
                )
                tp0_info = self._gather_info(
                    local_prefillable=local_prefillable,
                    local_token_watermark_force_allow=(
                        local_token_watermark_force_allow or chunked_in_flight
                    ),
                    running_batch=running_batch,
                    max_prefill_bs=max_prefill_bs,
                    waiting_queue_len=waiting_queue_len,
                    queued_extend_tokens=packed_extend_tokens,
                    local_wall_clock_expired=local_wall_clock_expired,
                )
                global_prefillable = tp0_info[:, 0]
                global_token_watermark_force_allow = tp0_info[:, 1]
                global_running_batch = tp0_info[:, 2]
                global_max_prefill_bs = tp0_info[:, 3]
                global_waiting_queue_len = tp0_info[:, 4]
                global_queued_extend_tokens = tp0_info[:, 5]
                global_wall_clock_col = tp0_info[:, 6]

                if global_prefillable.min().item() > 0:
                    prefillable_status = "all"
                elif global_prefillable.max().item() == 0:
                    prefillable_status = "none"
                else:
                    prefillable_status = "mixed"
                global_exists_token_watermark_force_allow = (
                    global_token_watermark_force_allow.max().item() > 0
                )
                global_running_batch_max = int(global_running_batch.max().item())
                global_max_prefill_bs_max = int(global_max_prefill_bs.max().item())
                global_waiting_queue_max = int(global_waiting_queue_len.max().item())
                global_queued_extend_tokens_max = int(
                    global_queued_extend_tokens.max().item()
                )
                global_wall_clock_expired = (
                    global_wall_clock_col.max().item() > 0
                )
                debug_info = dict(
                    input_estimation=prefillable_status,
                    num_prefillable=int(global_prefillable.sum().item()),
                    num_token_watermark_force_allow=int(
                        global_token_watermark_force_allow.sum().item()
                    ),
                )

            if prefillable_status == "none":
                return _NegotiateOutput(
                    next_state=None,
                    output_allow=True,
                    output_reason="",
                    **debug_info,
                    **wait_info,
                )

            if prefillable_status == "all":
                # Never delay an in-flight chunked prefill.
                if chunked_in_flight:
                    return _NegotiateOutput(
                        next_state=None,
                        output_allow=True,
                        output_reason="wait_success" if prev_state is not None else "no_wait",
                        **debug_info,
                        **wait_info,
                    )

                # Safety valve: low KV usage forces immediate prefill.
                if global_exists_token_watermark_force_allow:
                    return _NegotiateOutput(
                        next_state=None,
                        output_allow=True,
                        output_reason="token_watermark",
                        **debug_info,
                        **wait_info,
                    )

                # Never delay when running_batch is empty (GPU would sit idle).
                if global_running_batch_max <= 0:
                    return _NegotiateOutput(
                        next_state=None,
                        output_allow=True,
                        output_reason="wait_success" if prev_state is not None else "no_wait",
                        **debug_info,
                        **wait_info,
                    )

                # Real prefill (>= min_extend_tokens) fires immediately with 0 delay.
                if (
                    cfg_min_extend_tokens > 0
                    and global_queued_extend_tokens_max >= cfg_min_extend_tokens
                ):
                    return _NegotiateOutput(
                        next_state=None,
                        output_allow=True,
                        output_reason="wait_success" if prev_state is not None else "no_wait",
                        **debug_info,
                        **wait_info,
                    )

                # Bug 1 fix: decouple queue_min_effective from max_prefill_bs EMA decay.
                queue_min_effective = 0
                if self._queue_trigger_enabled or cfg_min_queue > 0:
                    if self._queue_min_ratio is not None:
                        ratio_target = int(
                            global_running_batch_max * self._queue_min_ratio
                        )
                        if global_max_prefill_bs_max > 0:
                            ratio_target = min(
                                ratio_target,
                                max(global_max_prefill_bs_max, cfg_min_queue),
                            )
                        queue_min_effective = max(cfg_min_queue, ratio_target)
                    else:
                        queue_min_effective = cfg_min_queue

                queue_condition = (
                    queue_min_effective > 0
                    and global_waiting_queue_max < queue_min_effective
                    and not global_wall_clock_expired
                )

                if not self.enable_dp_attention:
                    eff_max_running = (
                        max_running_requests + self.dp_size - 1
                    ) // self.dp_size
                else:
                    eff_max_running = max_running_requests

                # Legacy slot_condition only applies when queue coalescing is
                # disabled and max_running_requests is explicitly provided.
                slot_condition = (
                    queue_min_effective == 0
                    and eff_max_running > 0
                    and global_max_prefill_bs_max > 0
                    and (
                        eff_max_running - global_running_batch_max
                        < global_max_prefill_bs_max
                    )
                )

                if slot_condition or queue_condition:
                    if slot_condition and not queue_condition and self.skip_first_delayer:
                        self.skip_first_delayer = False
                    else:
                        prev_delayed_count = (
                            prev_state.delayed_count if prev_state else 0
                        )
                        if prev_delayed_count < cfg_max_passes:
                            next_state = (prev_state or _State()).bump_delayed_count()
                            return _NegotiateOutput(
                                next_state=next_state,
                                output_allow=False,
                                output_reason="delay",
                                **debug_info,
                            )
                        return _NegotiateOutput(
                            next_state=None,
                            output_allow=True,
                            output_reason="wait_timeout",
                            **debug_info,
                            **wait_info,
                        )

                return _NegotiateOutput(
                    next_state=None,
                    output_allow=True,
                    output_reason="wait_success" if prev_state is not None else "no_wait",
                    **debug_info,
                    **wait_info,
                )

            if prefillable_status == "mixed":
                if global_exists_token_watermark_force_allow:
                    return _NegotiateOutput(
                        next_state=None,
                        output_allow=True,
                        output_reason="token_watermark",
                        **debug_info,
                        **wait_info,
                    )
                prev_delayed_count = prev_state.delayed_count if prev_state else 0
                if prev_delayed_count < cfg_max_passes:
                    next_state = (prev_state or _State()).bump_delayed_count()
                    return _NegotiateOutput(
                        next_state=next_state,
                        output_allow=False,
                        output_reason="delay",
                        **debug_info,
                    )
                return _NegotiateOutput(
                    next_state=None,
                    output_allow=True,
                    output_reason="wait_timeout",
                    **debug_info,
                    **wait_info,
                )

            raise NotImplementedError

        def _patched_single_pass_negotiate(
            self,
            local_prefillable: bool,
            running_batch: int = 0,
            max_prefill_bs: int = 0,
            max_running_requests: int = 0,
            waiting_queue_len: int = 0,
            queued_extend_tokens: Optional[int] = None,
            chunked_in_flight: bool = False,
        ) -> bool:
            if not self._called:
                self._result = self._prefill_delayer._negotiate_should_allow_prefill(
                    local_prefillable=local_prefillable,
                    token_usage=self._token_usage,
                    running_batch=running_batch,
                    max_prefill_bs=max_prefill_bs,
                    max_running_requests=max_running_requests,
                    waiting_queue_len=waiting_queue_len,
                    queued_extend_tokens=queued_extend_tokens,
                    chunked_in_flight=chunked_in_flight,
                )
            return self._result.output_allow

        PrefillDelayer.__init__ = _patched_init
        PrefillDelayer._gather_info = _patched_gather_info
        PrefillDelayer._negotiate_should_allow_prefill = (
            _patched_negotiate_should_allow_prefill
        )
        PrefillDelayer._negotiate_should_allow_prefill_pure = (
            _patched_negotiate_should_allow_prefill_pure
        )
        SinglePass.negotiate_should_allow_prefill = _patched_single_pass_negotiate
        setattr(PrefillDelayer, _PATCH_ATTR_DELAYER, True)

    # Patch Scheduler (Bug 1 EMA decay protection + Bug 3 early short-circuit).
    try:
        import sglang.srt.managers.scheduler as sched_mod
    except Exception:
        sched_mod = None

    Scheduler = getattr(sched_mod, "Scheduler", None) if sched_mod is not None else None
    if Scheduler is not None and not getattr(Scheduler, _PATCH_ATTR_SCHEDULER, False):
        orig_get_new_batch_prefill = getattr(Scheduler, "get_new_batch_prefill", None)
        orig_get_new_batch_prefill_raw = getattr(
            Scheduler, "_get_new_batch_prefill_raw", None
        )

        if callable(orig_get_new_batch_prefill) and callable(
            orig_get_new_batch_prefill_raw
        ):

            def _patched_get_new_batch_prefill(self, running_batch):
                # Bug 1 fix: prevent unconditional per-pass EMA decay during
                # pure-decode/idle passes from collapsing max_prefill_bs to <= 1.
                prev_max_bs = getattr(self, "max_prefill_bs", 0.0)
                plan = orig_get_new_batch_prefill(self, running_batch)
                if getattr(self, "prefill_delayer", None) is not None:
                    if getattr(plan, "batch_to_run", None) is None:
                        # No prefill ran on this pass: restore max_prefill_bs so
                        # pure-decode stretches do not decay it toward zero.
                        self.max_prefill_bs = prev_max_bs
                    elif eff_min_queue > 0 and prev_max_bs >= eff_min_queue:
                        self.max_prefill_bs = max(
                            float(self.max_prefill_bs), float(eff_min_queue)
                        )
                return plan

            def _patched_get_new_batch_prefill_raw(
                self,
                prefill_delayer_single_pass,
                running_batch,
            ):
                delayer = getattr(self, "prefill_delayer", None)
                if (
                    prefill_delayer_single_pass is not None
                    and delayer is not None
                    and getattr(delayer, "dp_size", 1) == 1
                ):
                    # Drain any ready grammar requests into waiting_queue first
                    # (identical to lines 3099-3102 of scheduler.py).
                    gm = getattr(self, "grammar_manager", None)
                    if gm is not None and gm.has_waiting_grammars():
                        for req in gm.get_ready_grammar_requests():
                            self._add_request_to_queue(req)

                    chunked_req = getattr(self, "chunked_req", None)
                    waiting_queue = getattr(self, "waiting_queue", ())
                    running_reqs = getattr(running_batch, "reqs", ())
                    running_bs = len(running_reqs)

                    if chunked_req is not None:
                        # In-flight chunked prefill: force immediate allow and
                        # reset any accumulated delay state.
                        prefill_delayer_single_pass.negotiate_should_allow_prefill(
                            local_prefillable=True,
                            running_batch=running_bs,
                            max_prefill_bs=int(getattr(self, "max_prefill_bs", 0)),
                            max_running_requests=int(
                                getattr(self, "max_running_requests", 0)
                            ),
                            waiting_queue_len=len(waiting_queue),
                            chunked_in_flight=True,
                        )
                        return orig_get_new_batch_prefill_raw(
                            self, prefill_delayer_single_pass, running_batch
                        )

                    # Bug 3 fix: early short-circuit BEFORE calc_priority(),
                    # PrefillAdder, init_next_round_input(), and Mamba/KV allocs.
                    batch_is_full = bool(getattr(running_batch, "batch_is_full", False))
                    enable_priority_preemption = bool(
                        getattr(self, "enable_priority_preemption", False)
                    )
                    in_test_retract = bool(
                        getattr(sched_mod, "TEST_RETRACT", False)
                        and running_bs
                        > int(getattr(sched_mod, "TEST_RETRACT_NO_PREFILL_BS", 0))
                    )
                    if (
                        len(waiting_queue) > 0
                        and not batch_is_full
                        and not enable_priority_preemption
                        and not in_test_retract
                    ):
                        # Respect min_free_slots_delayer if configured.
                        mf_delayer = getattr(self, "min_free_slots_delayer", None)
                        get_allocatable = getattr(
                            self, "get_num_allocatable_reqs", None
                        )
                        num_allocatable = (
                            int(get_allocatable(running_bs))
                            if callable(get_allocatable)
                            else 1
                        )
                        if num_allocatable > 0 and (
                            mf_delayer is None
                            or not mf_delayer.should_delay(
                                running_bs=running_bs,
                                num_allocatable_reqs=num_allocatable,
                            )
                        ):
                            has_finished = any(
                                callable(getattr(r, "finished", None)) and r.finished()
                                for r in waiting_queue
                            )
                            if not has_finished:
                                (
                                    cfg_min_q,
                                    cfg_min_toks,
                                    _,
                                    _,
                                    _,
                                ) = _resolve_delayer_config(
                                    delayer,
                                    default_min_queue=eff_min_queue,
                                    default_min_extend_tokens=eff_min_extend_tokens,
                                    default_max_passes=eff_max_passes,
                                    default_max_delay_ms=eff_max_delay_ms,
                                    env_max_passes_explicit=env_max_passes_explicit,
                                    env_max_delay_ms_explicit=env_max_delay_ms_explicit,
                                )
                                # Only walk tree_cache read-only when running_bs > 0
                                # and queue length is below the coalescing target.
                                est_extend: Optional[int] = None
                                if (
                                    running_bs > 0
                                    and cfg_min_toks > 0
                                    and (
                                        cfg_min_q <= 0
                                        or len(waiting_queue) < cfg_min_q
                                    )
                                ):
                                    est_extend = estimate_queued_extend_tokens(
                                        waiting_queue,
                                        tree_cache=getattr(self, "tree_cache", None),
                                        limit=cfg_min_toks,
                                    )
                                allow = prefill_delayer_single_pass.negotiate_should_allow_prefill(
                                    local_prefillable=True,
                                    running_batch=running_bs,
                                    max_prefill_bs=int(
                                        getattr(self, "max_prefill_bs", 0)
                                    ),
                                    max_running_requests=int(
                                        getattr(self, "max_running_requests", 0)
                                    ),
                                    waiting_queue_len=len(waiting_queue),
                                    queued_extend_tokens=est_extend,
                                    chunked_in_flight=False,
                                )
                                if not allow:
                                    return None, running_batch

                return orig_get_new_batch_prefill_raw(
                    self, prefill_delayer_single_pass, running_batch
                )

            Scheduler.get_new_batch_prefill = _patched_get_new_batch_prefill
            Scheduler._get_new_batch_prefill_raw = _patched_get_new_batch_prefill_raw
            setattr(Scheduler, _PATCH_ATTR_SCHEDULER, True)

    _INSTALLED_STATE["prefill_delayer_fix"] = True
    return True


# ---------------------------------------------------------------------------
# Patch 2: MambaRadixCache.cache_unfinished_req single-walk insert (Bug 4)
# ---------------------------------------------------------------------------


def _get_sglang_server_args() -> Optional[Any]:
    """Best-effort lookup of active SGLang server_args without side effects."""
    for mod_name, fn_name in (
        ("sglang.srt.runtime_context", "get_server_args"),
        ("sglang.srt.server_args", "get_global_server_args"),
    ):
        try:
            mod = __import__(mod_name, fromlist=[fn_name])
            fn = getattr(mod, fn_name, None)
            if callable(fn):
                sa = fn()
                if sa is not None:
                    return sa
        except Exception:
            continue
    return None


def _detect_unsupported_mamba_radix_mode(cache_obj: Any = None) -> Optional[str]:
    """Return a reason string if `cache_obj` or `server_args` uses an unsupported Mamba radix mode.

    `SGLANG_MAMBA_CACHE_SKIP_REDUNDANT_MATCH=1` assumes classic `MambaRadixCache`
    (`extra_buffer` or `no_buffer`) where `_alloc_mamba_slot()` is valid in
    `cache_unfinished_req`. It MUST NOT run under `extra_buffer_lazy` or
    `UnifiedRadixTree`, which have distinct lazy slot-allocation invariants.
    """
    if cache_obj is not None:
        for cls in type(cache_obj).__mro__:
            if cls.__name__ == "UnifiedRadixTree":
                return f"cache class is {cls.__name__}"
        if getattr(cache_obj, "use_unified_radix_tree", False) or getattr(
            cache_obj, "enable_unified_radix_tree", False
        ):
            return "UnifiedRadixTree enabled on cache"
        for tree_attr in ("unified_radix_tree", "radix_tree"):
            sub_tree = getattr(cache_obj, tree_attr, None)
            if sub_tree is not None and any(
                cls.__name__ == "UnifiedRadixTree" for cls in type(sub_tree).__mro__
            ):
                return f"{tree_attr} is UnifiedRadixTree"
        for obj, prefix in (
            (cache_obj, ""),
            (getattr(cache_obj, "req_to_token_pool", None), "req_to_token_pool."),
        ):
            if obj is None:
                continue
            if getattr(obj, "enable_mamba_extra_buffer_lazy", False):
                return f"{prefix}enable_mamba_extra_buffer_lazy=True"
            if getattr(obj, "lazy_extra_buffer", False):
                return f"{prefix}lazy_extra_buffer=True"
            strat = getattr(obj, "mamba_radix_cache_strategy", None)
            if (
                isinstance(strat, str)
                and strat.strip().lower() == "extra_buffer_lazy"
            ):
                return f"{prefix}mamba_radix_cache_strategy='extra_buffer_lazy'"

    sa = _get_sglang_server_args()
    if sa is not None:
        if getattr(sa, "enable_mamba_extra_buffer_lazy", False):
            return "server_args.enable_mamba_extra_buffer_lazy=True"
        strat = getattr(sa, "mamba_radix_cache_strategy", None)
        if isinstance(strat, str) and strat.strip().lower() == "extra_buffer_lazy":
            return "server_args.mamba_radix_cache_strategy='extra_buffer_lazy'"
        if getattr(sa, "enable_unified_radix_tree", False) or getattr(
            sa, "use_unified_radix_tree", False
        ):
            return "server_args UnifiedRadixTree enabled"
        rc_type = getattr(sa, "radix_cache_type", None)
        if isinstance(rc_type, str) and rc_type.strip().lower() == "unified":
            return "server_args.radix_cache_type='unified'"

    return None


def install_mamba_cache_skip_redundant_match() -> bool:
    """Eliminate redundant ``match_prefix()`` walk in ``MambaRadixCache.cache_unfinished_req``.

    Proved equivalent to ``insert() + match_prefix()``:
    - Collects every matched ``node.value`` and final ``last_node`` during the
      single ``_insert_helper`` traversal (zero extra token comparisons).
    - Applies the exact O(tree depth) ``full_lru_list`` / ``mamba_lru_list`` MRU
      and ``last_access_time`` refresh that ``_match_post_processor`` would
      perform, preserving exact LRU ordering, ``sanity_check()`` invariants,
      lock refcounts, evictable sizes, and Mamba slot ownership across new-leaf,
      node-split, tombstone-revival, duplicate-hit, and zero-length cases.
    """
    try:
        import sglang.srt.mem_cache.mamba_radix_cache as mrc_mod
    except Exception:
        return False

    MambaRadixCache = getattr(mrc_mod, "MambaRadixCache", None)
    TreeNode = getattr(mrc_mod, "TreeNode", None)
    RadixKey = getattr(mrc_mod, "RadixKey", None)
    get_last_access_time = getattr(mrc_mod, "get_last_access_time", None)
    if None in (MambaRadixCache, TreeNode, RadixKey, get_last_access_time):
        return False

    install_unsupported = _detect_unsupported_mamba_radix_mode()
    if install_unsupported is not None:
        logger.warning(
            "[sglang_scheduler_patches] Refusing to enable "
            "SGLANG_MAMBA_CACHE_SKIP_REDUNDANT_MATCH=1 (%s); keeping original "
            "MambaRadixCache.cache_unfinished_req",
            install_unsupported,
        )
        return False

    if getattr(MambaRadixCache, _PATCH_ATTR_MAMBA, False):
        _INSTALLED_STATE["mamba_cache_skip_redundant_match"] = True
        return True

    orig_insert = MambaRadixCache.insert
    orig_cache_unfinished_req = MambaRadixCache.cache_unfinished_req

    def _insert_helper_with_matched(
        self,
        node,
        key,
        value,
        mamba_value,
        chunked: bool = False,
        prev_prefix_len: int = 0,
    ):
        assert mamba_value is not None, "Mamba value should not be None here."
        node.last_access_time = get_last_access_time()
        if node != self.root_node:
            self.full_lru_list.reset_node_mru(node)
        if len(key) == 0:
            return 0, True, [], self.root_node

        child_key = key.child_key(self.page_size)
        total_prefix_length = 0
        matched_values: List[Any] = []

        while len(key) > 0 and child_key in node.children.keys():
            node = node.children[child_key]
            node.last_access_time = get_last_access_time()
            self.full_lru_list.reset_node_mru(node)
            prefix_len = node.key.match(key, page_size=self.page_size)

            if prev_prefix_len < total_prefix_length + prefix_len:
                start = max(0, prev_prefix_len - total_prefix_length)
                self.token_to_kv_pool_allocator.free_segment(
                    value[start:prefix_len],
                    start_pos=total_prefix_length + start,
                )

            total_prefix_length += prefix_len
            key = key[prefix_len:]
            value = value[prefix_len:]

            if prefix_len < len(node.key):
                new_node = self._split_node(node.key, node, prefix_len)
                node = new_node

            matched_values.append(node.value)

            if len(key):
                child_key = key.child_key(self.page_size)

        mamba_value_exist = False
        if len(key):
            new_node = TreeNode()
            new_node.parent = node
            new_node.key = key
            new_node.value = value.clone()
            new_node.mamba_value = mamba_value
            self.full_lru_list.insert_mru(new_node)
            self.mamba_lru_list.insert_mru(new_node)
            node.children[child_key] = new_node
            self.full_evictable_size_ += len(value)
            self.mamba_evictable_size_ += len(mamba_value)
            self._record_store_event(new_node)
            last_node = new_node
            matched_values.append(new_node.value)
        elif node.mamba_value is None:  # revive mamba tombstone
            node.mamba_value = mamba_value
            self.full_lru_list.reset_node_mru(node)
            self.mamba_lru_list.insert_mru(node)
            self.mamba_evictable_size_ += len(mamba_value)
            node.last_access_time = get_last_access_time()
            last_node = node
        else:  # mamba value already exists
            mamba_value_exist = True
            self.full_lru_list.reset_node_mru(node)
            node.last_access_time = get_last_access_time()
            last_node = node

        return total_prefix_length, mamba_value_exist, matched_values, last_node

    def _patched_cache_unfinished_req(self, req, chunked=False) -> None:
        # Guard: never run on extra_buffer_lazy or UnifiedRadixTree — delegate
        # straight to the original cache_unfinished_req with a one-time warning.
        unsupported_reason = _detect_unsupported_mamba_radix_mode(self)
        if unsupported_reason is not None:
            if not getattr(self, "_sparseattn_warned_unsupported_mamba_mode", False):
                setattr(self, "_sparseattn_warned_unsupported_mamba_mode", True)
                logger.warning(
                    "[sglang_scheduler_patches] Disabling "
                    "SGLANG_MAMBA_CACHE_SKIP_REDUNDANT_MATCH for %s (%s); "
                    "delegating to original cache_unfinished_req",
                    type(self).__name__,
                    unsupported_reason,
                )
            return orig_cache_unfinished_req(self, req, chunked=chunked)

        # Guard: if a subclass overrode insert(), fall back to original behavior.
        if type(self).insert is not orig_insert:
            return orig_cache_unfinished_req(self, req, chunked=chunked)

        import torch

        def _skip_cache_unfinished_req(r) -> None:
            kv_indices = self.req_to_token_pool.req_to_token[
                r.req_pool_idx, : r.extend_range.end
            ]
            r.prefix_indices = kv_indices.to(dtype=torch.int64, copy=True)
            return

        token_ids = req.get_fill_ids()
        cache_len = (
            req.mamba_last_track_seqlen
            if self.enable_mamba_extra_buffer
            else len(token_ids)
        )
        if self.disable or cache_len is None:
            return _skip_cache_unfinished_req(req)

        kv_indices_orig = self.req_to_token_pool.req_to_token[
            req.req_pool_idx, : len(token_ids)
        ]
        kv_indices = kv_indices_orig[:cache_len]
        if self.page_size != 1:
            page_aligned_len = len(kv_indices) // self.page_size * self.page_size
            page_aligned_kv_indices = kv_indices[:page_aligned_len].to(
                dtype=torch.int64, copy=True
            )
        else:
            page_aligned_len = len(kv_indices)
            page_aligned_kv_indices = kv_indices.to(dtype=torch.int64, copy=True)

        assert page_aligned_len == len(kv_indices), (
            f"page_aligned_len != len(kv_indices), {page_aligned_len=}, "
            f"{len(kv_indices)=}, {cache_len=}, {self.page_size=}, "
            f"{self.mamba_cache_chunk_size=}"
        )

        page_aligned_token_ids = token_ids[:page_aligned_len]

        if self.int8_ckpt_pool is not None:
            if self.enable_mamba_extra_buffer:
                new_slot = self._alloc_mamba_slot()
                src_active = self.req_to_token_pool.donate_mamba_ping_pong_slot(
                    req, new_slot
                )
                mamba_value_donated = self._commit_int8_checkpoint(src_active)
                self.req_to_token_pool.mamba_allocator.free(src_active)
            else:
                mamba_value_donated = self._commit_int8_checkpoint(
                    req.mamba_pool_idx.view(-1)
                )
        elif self.enable_mamba_extra_buffer:
            new_slot = self._alloc_mamba_slot()
            mamba_value_donated = self.req_to_token_pool.donate_mamba_ping_pong_slot(
                req, new_slot
            )
        else:
            mamba_value_donated = self._alloc_mamba_slot()
            translate = self.req_to_token_pool.translate_mamba_indices
            self.req_to_token_pool.mamba_pool.copy_from(
                translate(req.mamba_pool_idx.unsqueeze(0)),
                translate(mamba_value_donated),
            )

        (
            new_prefix_len,
            mamba_exist,
            matched_values,
            new_last_node,
        ) = self._insert_helper_with_matched(
            self.root_node,
            RadixKey(page_aligned_token_ids, req.extra_key),
            page_aligned_kv_indices,
            mamba_value_donated,
            chunked,
            req.cache_protected_len,
        )
        if mamba_exist:
            self._free_mamba_value(mamba_value_donated)

        # Exact O(tree depth) equivalent of match_prefix()'s _match_post_processor
        # (cow_mamba=False, req=None), avoiding a second full-sequence walk.
        if new_last_node is not self.root_node:
            self.full_lru_list.reset_node_and_parents_mru(
                new_last_node, self.root_node
            )
            if new_last_node.mamba_value is not None:
                self.mamba_lru_list.reset_node_mru(new_last_node)
            cur_time = get_last_access_time()
            node_update = new_last_node
            while node_update:
                node_update.last_access_time = cur_time
                cur_time -= 0.00001
                node_update = node_update.parent

        if matched_values:
            new_indices = torch.cat(matched_values)
        else:
            new_indices = torch.empty((0,), dtype=torch.int64, device=self.device)

        if not mamba_exist:
            assert torch.equal(new_last_node.mamba_value, mamba_value_donated)

        assert req.cache_protected_len <= len(new_indices) + self.page_size - 1, (
            f"{req.cache_protected_len=}, {len(new_indices)=}, "
            f"{len(page_aligned_token_ids)=}, {mamba_exist=}"
        )
        assert new_prefix_len <= len(
            new_indices
        ), f"{new_prefix_len=}, {len(new_indices)=}"

        self.req_to_token_pool.write(
            (req.req_pool_idx, slice(req.cache_protected_len, len(new_indices))),
            new_indices[req.cache_protected_len :],
        )

        self.dec_lock_ref(req.last_node)
        self.inc_lock_ref(new_last_node)

        req.prefix_indices = torch.cat(
            [new_indices, kv_indices_orig[len(new_indices) :]]
        )
        req.cache_protected_len = len(new_indices)
        req.mamba_last_track_seqlen = None
        req.last_node = new_last_node

    MambaRadixCache._insert_helper_with_matched = _insert_helper_with_matched
    MambaRadixCache.cache_unfinished_req = _patched_cache_unfinished_req
    setattr(MambaRadixCache, _PATCH_ATTR_MAMBA, True)
    _INSTALLED_STATE["mamba_cache_skip_redundant_match"] = True
    return True


# ---------------------------------------------------------------------------
# Patch 3: UnifiedRadixCache sync-free page_size>1 eviction & free-group batching
#          (Bugs #1 & #2)
# ---------------------------------------------------------------------------


def _tensor_numel(tensor: Any) -> int:
    numel_fn = getattr(tensor, "numel", None)
    if callable(numel_fn):
        return int(numel_fn())
    return len(tensor)


def _patch_mamba_slot_allocator_free_group() -> bool:
    """Add ``free_group_begin()/free_group_end()`` batching to ``MambaSlotAllocator``."""
    try:
        import sglang.srt.mem_cache.allocator.mamba as mamba_alloc_mod
    except Exception:
        return False

    MambaSlotAllocator = getattr(mamba_alloc_mod, "MambaSlotAllocator", None)
    if MambaSlotAllocator is None:
        return False
    if getattr(MambaSlotAllocator, _PATCH_ATTR_MAMBA_SLOT_GROUP, False):
        return True
    if callable(getattr(MambaSlotAllocator, "free_group_begin", None)) and callable(
        getattr(MambaSlotAllocator, "free_group_end", None)
    ):
        return True

    orig_free = getattr(MambaSlotAllocator, "free", None)
    orig_clear = getattr(MambaSlotAllocator, "clear", None)
    if not callable(orig_free):
        return False

    def _mamba_free_group_begin(self) -> None:
        self.is_not_in_free_group = False
        self.free_group = list(getattr(self, "free_group", None) or [])

    def _mamba_free_group_end(self) -> None:
        self.is_not_in_free_group = True
        pending = getattr(self, "free_group", None)
        if not pending:
            self.free_group = []
            return
        self.free_group = []
        try:
            if len(pending) == 1:
                orig_free(self, pending[0])
            else:
                import torch

                orig_free(self, torch.cat(pending))
        except Exception:
            self.free_group = pending + list(getattr(self, "free_group", None) or [])
            raise

    def _mamba_patched_free(self, free_index) -> None:
        if _tensor_numel(free_index) == 0:
            return
        if not getattr(self, "is_not_in_free_group", True):
            buf = getattr(self, "free_group", None)
            if buf is None:
                buf = []
                self.free_group = buf
            buf.append(free_index)
            return
        orig_free(self, free_index)

    MambaSlotAllocator.free_group_begin = _mamba_free_group_begin
    MambaSlotAllocator.free_group_end = _mamba_free_group_end
    MambaSlotAllocator.free = _mamba_patched_free

    if callable(orig_clear):

        def _mamba_patched_clear(self) -> None:
            orig_clear(self)
            self.is_not_in_free_group = True
            self.free_group = []

        MambaSlotAllocator.clear = _mamba_patched_clear

    setattr(MambaSlotAllocator, _PATCH_ATTR_MAMBA_SLOT_GROUP, True)
    return True


def install_unified_radix_syncfree_evict() -> bool:
    """Fix UnifiedRadixCache eviction sync stalls & per-leaf free churn (Bugs #1 & #2).

    - Bug #1 (``FullComponent.apply_component_action``): Routes page-aligned
      ``FreeComponentDeviceSlot`` frees to ``free_segment(indices, start_pos=0)``
      when the target allocator implements ``free_segment`` and
      ``page_size == 1 or numel % page_size == 0``; otherwise safely falls back
      to ``free(indices)``. Eliminates per-leaf ``torch.unique`` ->
      ``cudaStreamSynchronize()`` stalls on ``PagedTokenToKVPoolAllocator``.
    - Bug #2 (``UnifiedRadixCache._evict_components``): Wraps multi-leaf
      evictions in ``free_group_begin()/free_group_end()`` (skipping allocators
      already inside an outer free group, and closing every opened group in
      ``finally``), batching KV page and Mamba slot releases into a single
      ``torch.cat`` per eviction call.

    Idempotent per target class. Returns ``True`` if patched (or already patched),
    ``False`` if SGLang's ``UnifiedRadixCache`` / ``FullComponent`` modules are
    unavailable.
    """
    patched_any = False

    # Bug #1: FullComponent.apply_component_action -> free_segment(..., start_pos=0)
    try:
        import sglang.srt.mem_cache.unified_cache.components.full_component as fc_mod
    except Exception:
        fc_mod = None

    if fc_mod is not None:
        FullComponent = getattr(fc_mod, "FullComponent", None)
        FreeComponentDeviceSlot = getattr(fc_mod, "FreeComponentDeviceSlot", None)
        orig_apply = (
            getattr(FullComponent, "apply_component_action", None)
            if FullComponent is not None
            else None
        )
        if (
            FullComponent is not None
            and FreeComponentDeviceSlot is not None
            and callable(orig_apply)
        ):
            if getattr(FullComponent, _PATCH_ATTR_UNIFIED_FULL_EVICT, False):
                patched_any = True
            else:

                def _patched_full_apply_component_action(self, action) -> None:
                    if isinstance(action, FreeComponentDeviceSlot):
                        alloc = self.cache.token_to_kv_pool_allocator
                        target_alloc = (
                            alloc.full_attn_allocator
                            if getattr(self.cache, "is_swa_enabled", False)
                            else alloc
                        )
                        free_segment = getattr(target_alloc, "free_segment", None)
                        has_free_segment = callable(free_segment)
                        page_size = int(getattr(target_alloc, "page_size", 1) or 1)
                        for indices in action.indices:
                            if has_free_segment and (
                                page_size == 1
                                or (_tensor_numel(indices) % page_size == 0)
                            ):
                                free_segment(indices, start_pos=0)
                            else:
                                target_alloc.free(indices)
                        return
                    return orig_apply(self, action)

                FullComponent.apply_component_action = (
                    _patched_full_apply_component_action
                )
                setattr(FullComponent, _PATCH_ATTR_UNIFIED_FULL_EVICT, True)
                patched_any = True

    # Bug #2: UnifiedRadixCache._evict_components free-group batching (+ MambaSlotAllocator)
    _patch_mamba_slot_allocator_free_group()

    try:
        import sglang.srt.mem_cache.unified_radix_cache as urc_mod
    except Exception:
        urc_mod = None

    if urc_mod is not None:
        UnifiedRadixCache = getattr(urc_mod, "UnifiedRadixCache", None)
        orig_evict_components = (
            getattr(UnifiedRadixCache, "_evict_components", None)
            if UnifiedRadixCache is not None
            else None
        )
        if UnifiedRadixCache is not None and callable(orig_evict_components):
            if getattr(UnifiedRadixCache, _PATCH_ATTR_UNIFIED_CACHE_EVICT, False):
                patched_any = True
            else:

                def _collect_evict_group_allocators(cache_self) -> List[Any]:
                    candidates: List[Any] = []
                    kv_alloc = getattr(cache_self, "token_to_kv_pool_allocator", None)
                    if kv_alloc is not None:
                        if getattr(cache_self, "is_swa_enabled", False):
                            candidates.append(
                                getattr(kv_alloc, "full_attn_allocator", None)
                            )
                            candidates.append(
                                getattr(kv_alloc, "swa_attn_allocator", None)
                            )
                        else:
                            candidates.append(kv_alloc)
                    if getattr(cache_self, "is_mamba_enabled", False):
                        req_pool = getattr(cache_self, "req_to_token_pool", None)
                        mamba_alloc = getattr(req_pool, "mamba_allocator", None)
                        if mamba_alloc is not None:
                            if callable(
                                getattr(mamba_alloc, "free_group_begin", None)
                            ) and callable(
                                getattr(mamba_alloc, "free_group_end", None)
                            ):
                                candidates.append(mamba_alloc)
                            else:
                                mea = getattr(
                                    mamba_alloc, "_multi_ended_allocator", None
                                )
                                if mea is not None:
                                    candidates.append(mea)
                    return candidates

                def _patched_evict_components(self, request_by_type, tracker) -> None:
                    tree_components = getattr(self, "tree_components", ())
                    if tree_components and all(
                        tracker.get(ct, 0) >= request_by_type.get(ct, 0)
                        for ct in tree_components
                    ):
                        return orig_evict_components(self, request_by_type, tracker)

                    opened: List[Any] = []
                    seen_ids = set()
                    body_exc: Optional[BaseException] = None
                    try:
                        for alloc in _collect_evict_group_allocators(self):
                            if alloc is None or id(alloc) in seen_ids:
                                continue
                            if (
                                callable(getattr(alloc, "free_group_begin", None))
                                and callable(getattr(alloc, "free_group_end", None))
                                and getattr(alloc, "is_not_in_free_group", True)
                            ):
                                seen_ids.add(id(alloc))
                                alloc.free_group_begin()
                                opened.append(alloc)
                        return orig_evict_components(self, request_by_type, tracker)
                    except BaseException as exc:
                        body_exc = exc
                        raise
                    finally:
                        close_exc: Optional[BaseException] = None
                        for alloc in reversed(opened):
                            try:
                                alloc.free_group_end()
                            except BaseException as exc:
                                if close_exc is None:
                                    close_exc = exc
                                else:
                                    logger.exception(
                                        "[sglang_scheduler_patches] Secondary error "
                                        "in free_group_end()"
                                    )
                        if close_exc is not None and body_exc is None:
                            raise close_exc

                UnifiedRadixCache._evict_components = _patched_evict_components
                setattr(UnifiedRadixCache, _PATCH_ATTR_UNIFIED_CACHE_EVICT, True)
                patched_any = True

    if patched_any:
        _INSTALLED_STATE["unified_radix_syncfree_evict"] = True
    return patched_any


# ---------------------------------------------------------------------------
# Patch 4: UnifiedRadixCache.cache_unfinished_req single-walk resolve (Bug #3)
# ---------------------------------------------------------------------------


def resolve_inserted_device_match(
    tree_core: Any,
    target_node_id: Any,
) -> Optional[Tuple[Any, Any]]:
    """O(tree depth) exact equivalent of ``match_prefix(MatchPrefixParams(key=radix_key))``
    immediately after ``UnifiedRadixCache.insert()`` returned ``target_node_id``.

    Walks ``parent`` pointers from ``target_node`` up to ``root_node`` (zero token
    comparisons, zero ``RadixKey`` slicing/hashing), reverses the ancestor chain,
    evaluates every component's match validator in exact top-down order (handling
    hybrid Mamba missing-state ancestor fallback, stateful SWA sliding-window
    validators, and HiCache separate device/host validators), refreshes ``MATCH_END``
    LRUs and ``last_access_time`` identically to ``_match_post_processor``, and
    concatenates Full device KV indices up to ``best_match_device_node``.

    Returns ``(device_indices, last_device_node_id)`` on success, or ``None`` if
    ``tree_core`` does not expose the Python ``UnifiedTreeCore`` internals
    (signaling the caller to fall back to full ``match_prefix()``).
    """
    if tree_core is None or target_node_id is None:
        return None
    root_node = getattr(tree_core, "root_node", None)
    components = getattr(tree_core, "components", None)
    node_by_id = getattr(tree_core, "node_by_id", None)
    empty_match_result = getattr(tree_core, "empty_match_result", None)
    if (
        root_node is None
        or components is None
        or not callable(node_by_id)
        or empty_match_result is None
    ):
        return None

    try:
        from sglang.srt.mem_cache.unified_cache.components import (
            BASE_COMPONENT_TYPE,
            LRURefreshPhase,
            get_and_increase_time_counter,
        )
    except Exception:
        return None

    try:
        target_node = node_by_id(target_node_id)
    except (KeyError, IndexError):
        return None

    # Exact match to unified_tree_core.py:600-604 (len(key) == 0 fast return).
    if target_node is root_node:
        return empty_match_result.device_indices, root_node.id

    chain: List[Any] = []
    cur = target_node
    while cur is not None and cur is not root_node:
        chain.append(cur)
        cur = getattr(cur, "parent", None)
    if cur is not root_node:
        return None
    chain.reverse()

    separate_device_match = bool(getattr(tree_core, "enable_hicache", False))
    if separate_device_match:
        validators = tuple(comp.create_match_validator() for comp in components)
        device_validators = tuple(
            comp.create_match_validator(match_device_only=True) for comp in components
        )
    else:
        validators = tuple(
            comp.create_match_validator(match_device_only=True) for comp in components
        )
        device_validators = validators

    value_chunks: List[Any] = []
    best_match_node = root_node
    best_match_device_node = root_node
    best_match_device_value_len = 0

    for node in chain:
        is_evicted = bool(getattr(node, "evicted", False))
        if is_evicted and not bool(getattr(node, "backuped", False)):
            break
        if not is_evicted:
            val = node.component_data[BASE_COMPONENT_TYPE].value
            if val is None:
                return None
            value_chunks.append(val)

        # IMPORTANT: Use list comprehension (non-short-circuiting), identical to
        # unified_tree_core.py:660, because stateful validators (e.g. SWAComponent)
        # MUST observe every node along the path even when another component returns False.
        matched = all([v(node) for v in validators])
        if matched:
            best_match_node = node
        if not separate_device_match:
            if matched:
                best_match_device_value_len = len(value_chunks)
                best_match_device_node = node
        elif all([v(node) for v in device_validators]):
            best_match_device_value_len = len(value_chunks)
            best_match_device_node = node

    # Exact mirror of UnifiedTreeCore._match_post_processor (lines 721-732).
    node_update = best_match_node
    for comp in components:
        if comp.component_type == BASE_COMPONENT_TYPE:
            continue  # Full uses last_access_time, not LRU
        comp.refresh_lru(LRURefreshPhase.MATCH_END, node_update, root_node)

    cur_time = get_and_increase_time_counter()
    while node_update is not None:
        node_update.last_access_time = cur_time
        cur_time -= 0.00001
        node_update = node_update.parent

    if best_match_device_value_len > 0:
        import torch

        device_indices = torch.cat(value_chunks[:best_match_device_value_len])
    else:
        device_indices = empty_match_result.device_indices

    return device_indices, best_match_device_node.id


def install_unified_radix_single_walk() -> bool:
    """Eliminate redundant 2nd ``match_prefix()`` walk in ``UnifiedRadixCache.cache_unfinished_req`` (Bug #3).

    Uses a tightly scoped single-shot hook between ``insert()`` and the immediately
    following ``match_prefix(MatchPrefixParams(key=radix_key))`` inside
    ``cache_unfinished_req()``. Resolves ``(device_indices, last_device_node)`` in
    O(tree depth) via ``resolve_inserted_device_match()`` with zero token comparisons,
    and cleanly falls back to full ``match_prefix()`` on non-Python tree cores or
    subclass overrides.

    Idempotent per target class. Returns ``True`` if patched (or already patched),
    ``False`` if SGLang's ``UnifiedRadixCache`` module is unavailable.
    """
    try:
        import sglang.srt.mem_cache.base_prefix_cache as bpc_mod
        import sglang.srt.mem_cache.unified_radix_cache as urc_mod
    except Exception:
        return False

    UnifiedRadixCache = getattr(urc_mod, "UnifiedRadixCache", None)
    MatchResult = getattr(bpc_mod, "MatchResult", None)
    if UnifiedRadixCache is None or MatchResult is None:
        return False

    if getattr(UnifiedRadixCache, _PATCH_ATTR_UNIFIED_SINGLE_WALK, False):
        _INSTALLED_STATE["unified_radix_single_walk"] = True
        return True

    orig_cache_unfinished_req = getattr(UnifiedRadixCache, "cache_unfinished_req", None)
    orig_insert = getattr(UnifiedRadixCache, "insert", None)
    orig_match_prefix = getattr(UnifiedRadixCache, "match_prefix", None)
    if not all(
        callable(fn)
        for fn in (orig_cache_unfinished_req, orig_insert, orig_match_prefix)
    ):
        return False

    def _patched_unified_insert(self, params):
        result = orig_insert(self, params)
        if getattr(self, "_sparseattn_single_walk_armed", False):
            self._sparseattn_single_walk_armed = False
            self._sparseattn_single_walk_pending = (
                getattr(params, "key", None),
                getattr(result, "last_device_node", None),
            )
        return result

    def _patched_unified_match_prefix(self, params):
        pending = getattr(self, "_sparseattn_single_walk_pending", None)
        if pending is not None:
            self._sparseattn_single_walk_pending = None
            pending_key, pending_node_id = pending
            if (
                pending_key is not None
                and getattr(params, "key", None) is pending_key
                and not getattr(params, "cow_mamba", False)
                and getattr(params, "req", None) is None
                and not getattr(self, "disable", False)
            ):
                resolved = resolve_inserted_device_match(
                    getattr(self, "tree_core", None),
                    pending_node_id,
                )
                if resolved is not None:
                    device_indices, last_device_node_id = resolved
                    return MatchResult(
                        device_indices=device_indices,
                        last_device_node=last_device_node_id,
                        last_host_node=last_device_node_id,
                        best_match_node=last_device_node_id,
                    )
        return orig_match_prefix(self, params)

    def _patched_unified_cache_unfinished_req(self, req, chunked: bool = False, **kwargs):
        if (
            getattr(self, "disable", False)
            or type(self).match_prefix is not _patched_unified_match_prefix
            or type(self).insert is not _patched_unified_insert
            or not callable(getattr(getattr(self, "tree_core", None), "node_by_id", None))
        ):
            return orig_cache_unfinished_req(self, req, chunked=chunked, **kwargs)

        self._sparseattn_single_walk_armed = True
        self._sparseattn_single_walk_pending = None
        try:
            return orig_cache_unfinished_req(self, req, chunked=chunked, **kwargs)
        finally:
            self._sparseattn_single_walk_armed = False
            self._sparseattn_single_walk_pending = None

    UnifiedRadixCache.insert = _patched_unified_insert
    UnifiedRadixCache.match_prefix = _patched_unified_match_prefix
    UnifiedRadixCache.cache_unfinished_req = _patched_unified_cache_unfinished_req
    setattr(UnifiedRadixCache, _PATCH_ATTR_UNIFIED_SINGLE_WALK, True)
    _INSTALLED_STATE["unified_radix_single_walk"] = True
    return True


# ---------------------------------------------------------------------------
# Patch 5: Fix mamba_branching_seqlen double-miss on recompute prefill (PR #11)
# ---------------------------------------------------------------------------


def _should_track_mamba_branching_point(
    *,
    batch: Any,
    req: Any,
    prefix_len: int,
    extend_len: int,
    chunk_size: int,
    max_branch_tail: int,
) -> bool:
    """Decide whether to override extend tracking with ``req.mamba_branching_seqlen``.

    Returns ``True`` (allow upstream branching override) when:
    - This is an intermediate chunk of a chunked prefill (a subsequent chunk
      will still checkpoint end-of-prefill, so caching the branch point now
      costs nothing to Turn k+1), OR
    - On the final/single extend chunk, the discarded tail
      ``tail_tokens = end_aligned - branching`` is bounded by BOTH
      ``max_branch_tail`` (default ``server_args.mamba_track_interval`` = 256)
      and ``branch_gain = branching - prefix_len``.

    Returns ``False`` (keep end-of-prefill checkpoint ``end_aligned``) when
    overwriting the sole tracked slot on the final/single extend chunk would
    discard a large tail and cause a double-miss on Turn k+1 if decode does not
    cross ``mamba_track_interval``.

    100% deterministic across TP ranks (pure integer function of replicated
    request/scheduler state and immutable config).
    """
    branching = getattr(req, "mamba_branching_seqlen", None)
    if branching is None or chunk_size <= 0 or extend_len < chunk_size:
        return True

    end_aligned = prefix_len + (extend_len // chunk_size) * chunk_size
    if (
        branching <= prefix_len
        or branching >= end_aligned
        or (branching - prefix_len) % chunk_size != 0
    ):
        # Upstream either won't trigger (branching <= prefix_len, unaligned, or
        # branching >= prefix_len + extend_len) or tail_tokens == 0
        # (branching == end_aligned) where zero tokens are lost.
        return True

    extend_range = getattr(req, "extend_range", None)
    extend_end = (
        int(extend_range.end)
        if extend_range is not None and getattr(extend_range, "end", None) is not None
        else prefix_len + extend_len
    )
    full_ids = getattr(req, "full_untruncated_fill_ids", None)
    is_intermediate_chunk = getattr(batch, "chunked_req", None) is req or (
        full_ids is not None and len(full_ids) > 0 and extend_end < len(full_ids)
    )
    if is_intermediate_chunk:
        return True

    tail_tokens = end_aligned - branching
    branch_gain = branching - prefix_len
    return tail_tokens <= max_branch_tail and tail_tokens <= branch_gain


def install_mamba_fix_branching_double_miss(
    *,
    max_branch_tail: Optional[int] = None,
) -> bool:
    """Fix SGLang 0.5.23 ``mamba_branching_seqlen`` double-miss in ``ScheduleBatch``.

    Wraps ``ScheduleBatch._mamba_radix_cache_v2_req_prepare_for_extend`` so
    that on the final/single extend chunk, ``req.mamba_branching_seqlen`` only
    replaces the end-of-prefill Mamba checkpoint when ``tail_tokens`` is small
    (``<= max_branch_tail`` and ``<= branch_gain``). On intermediate chunked
    prefill chunks, branching-point tracking is always preserved because a
    subsequent chunk checkpoints end-of-prefill.

    When suppressing the branching override, temporarily clears
    ``req.mamba_branching_seqlen`` around the original method inside a
    ``try/finally`` block so ping-pong slot ownership (eager and lazy modes),
    ``_force_track_h`` alignment math, ``mamba_next_track_idx``, and all
    linear-attention backend invariants remain 100% identical to upstream.

    Idempotent per target class. Returns ``True`` if patched (or already
    patched), ``False`` if SGLang's ``ScheduleBatch`` is unavailable or
    incompatible.
    """
    try:
        import sglang.srt.managers.schedule_batch as sb_mod
    except Exception:
        return False

    ScheduleBatch = getattr(sb_mod, "ScheduleBatch", None)
    if ScheduleBatch is None:
        return False

    orig_prepare = getattr(
        ScheduleBatch, "_mamba_radix_cache_v2_req_prepare_for_extend", None
    )
    if not callable(orig_prepare):
        return False

    if getattr(ScheduleBatch, _PATCH_ATTR_MAMBA_BRANCHING_DOUBLE_MISS, False):
        _INSTALLED_STATE["mamba_fix_branching_double_miss"] = True
        return True

    env_max_tail_raw = os.environ.get("SGLANG_MAMBA_BRANCHING_MAX_TAIL")
    explicit_max_tail: Optional[int] = None
    if max_branch_tail is not None:
        explicit_max_tail = max(0, int(max_branch_tail))
    elif env_max_tail_raw is not None and env_max_tail_raw.strip() != "":
        explicit_max_tail = max(
            0, _env_int("SGLANG_MAMBA_BRANCHING_MAX_TAIL", 256)
        )

    def _patched_mamba_prepare_for_extend(self, req):
        branching = getattr(req, "mamba_branching_seqlen", None)
        if branching is None:
            return orig_prepare(self, req)

        get_sa = getattr(sb_mod, "get_server_args", None)
        server_args = get_sa() if callable(get_sa) else _get_sglang_server_args()
        chunk_size = int(getattr(server_args, "mamba_cache_chunk_size", 0) or 0)
        extend_range = getattr(req, "extend_range", None)
        prefix_indices = getattr(req, "prefix_indices", None)
        if (
            chunk_size <= 0
            or extend_range is None
            or prefix_indices is None
            or extend_range.length < chunk_size
        ):
            return orig_prepare(self, req)

        if explicit_max_tail is not None:
            eff_max_tail = explicit_max_tail
        else:
            raw_interval = getattr(server_args, "mamba_track_interval", None)
            eff_max_tail = 256 if raw_interval is None else max(0, int(raw_interval))

        if _should_track_mamba_branching_point(
            batch=self,
            req=req,
            prefix_len=len(prefix_indices),
            extend_len=int(extend_range.length),
            chunk_size=chunk_size,
            max_branch_tail=eff_max_tail,
        ):
            return orig_prepare(self, req)

        req.mamba_branching_seqlen = None
        try:
            return orig_prepare(self, req)
        finally:
            req.mamba_branching_seqlen = branching

    ScheduleBatch._mamba_radix_cache_v2_req_prepare_for_extend = (
        _patched_mamba_prepare_for_extend
    )
    setattr(ScheduleBatch, _PATCH_ATTR_MAMBA_BRANCHING_DOUBLE_MISS, True)
    _INSTALLED_STATE["mamba_fix_branching_double_miss"] = True
    return True


# ---------------------------------------------------------------------------
# Patch 6: Sync-free Mamba/GDN EXTEND track index computation (PR #12)
# ---------------------------------------------------------------------------


def _is_cpu_device(device: Any) -> bool:
    if device is None:
        return True
    dev_type = getattr(device, "type", None)
    if dev_type is not None:
        return str(dev_type) == "cpu"
    return str(device).startswith("cpu")


def _extract_cpu_bool_list(raw: Any, expected_len: int) -> Optional[List[bool]]:
    """Extract a host-side ``List[bool]`` of length ``expected_len`` without GPU sync."""
    if raw is None:
        return None
    if hasattr(raw, "device"):
        if not _is_cpu_device(raw.device):
            return None
        shape = getattr(raw, "shape", None)
        if shape is None or len(shape) != 1 or int(shape[0]) != expected_len:
            return None
        return [bool(v) for v in raw.tolist()]
    if isinstance(raw, (list, tuple)):
        if len(raw) != expected_len:
            return None
        return [bool(v) for v in raw]
    return None


def _extract_cpu_int_list(raw: Any, expected_len: int) -> Optional[List[int]]:
    """Extract a host-side ``List[int]`` of length ``expected_len`` without GPU sync."""
    if raw is None:
        return None
    if hasattr(raw, "device"):
        if not _is_cpu_device(raw.device):
            return None
        shape = getattr(raw, "shape", None)
        if shape is None or len(shape) != 1 or int(shape[0]) != expected_len:
            return None
        return [int(v) for v in raw.tolist()]
    if isinstance(raw, (list, tuple)):
        if len(raw) != expected_len:
            return None
        return [int(v) for v in raw]
    return None


def _cpu_int64_to_device(values: List[int], device: Any, torch_mod: Any) -> Any:
    """Create an int64 tensor on ``device`` via pinned async H2D when on CUDA."""
    if not values:
        return torch_mod.empty((0,), dtype=torch_mod.int64, device=device)
    if _is_cpu_device(device):
        return torch_mod.tensor(values, dtype=torch_mod.int64, device=device)
    cuda_mod = getattr(torch_mod, "cuda", None)
    cuda_avail = bool(
        cuda_mod is not None
        and callable(getattr(cuda_mod, "is_available", None))
        and cuda_mod.is_available()
    )
    use_pin = str(device).startswith("cuda") and cuda_avail
    if use_pin:
        return torch_mod.tensor(
            values, dtype=torch_mod.int64, pin_memory=True
        ).to(device, non_blocking=True)
    return torch_mod.tensor(values, dtype=torch_mod.int64).to(
        device, non_blocking=True
    )


def compute_syncfree_track_ssm_indices(
    mamba_cache_indices: Any,
    forward_batch: Any,
    *,
    mamba_cache_chunk_size: int,
    is_mamba2: bool,
    device: Any,
    torch_mod: Any = None,
) -> Optional[Tuple[Any, Any, Any, Any]]:
    """Bit-exact, zero-sync replacement for ``MambaAttnBackendBase._init_track_ssm_indices``.

    Computes ``(track_ssm_h_src, track_ssm_h_dst, track_ssm_final_src,
    track_ssm_final_dst)`` using host-side CPU mirrors (``mamba_track_mask_cpu``,
    ``mamba_track_seqlens_cpu``, ``extend_seq_lens_cpu``,
    ``extend_prefix_lens_cpu``) + ONE packed non-blocking H2D transfer +
    sync-free GPU integer gathers on ``mamba_cache_indices`` and
    ``forward_batch.mamba_track_indices`` (which preserves GPU virtual->physical
    translation under ``UnifiedHybridReqToTokenPool``).

    Returns ``None`` if any required CPU mirror is unavailable or length-mismatched,
    signaling the caller to fall back cleanly to the upstream implementation.
    """
    if torch_mod is None:
        import torch as torch_mod

    mask_dev = getattr(forward_batch, "mamba_track_mask", None)
    seqlens_dev = getattr(forward_batch, "mamba_track_seqlens", None)
    track_indices_dev = getattr(forward_batch, "mamba_track_indices", None)
    extend_seq_lens_dev = getattr(forward_batch, "extend_seq_lens", None)
    extend_prefix_lens_dev = getattr(forward_batch, "extend_prefix_lens", None)
    if (
        mask_dev is None
        or seqlens_dev is None
        or track_indices_dev is None
        or extend_seq_lens_dev is None
        or extend_prefix_lens_dev is None
        or mamba_cache_indices is None
        or mamba_cache_chunk_size <= 0
    ):
        return None

    bs = int(mask_dev.shape[0])
    if (
        int(seqlens_dev.shape[0]) != bs
        or int(track_indices_dev.shape[0]) != bs
        or int(extend_seq_lens_dev.shape[0]) != bs
        or int(extend_prefix_lens_dev.shape[0]) != bs
        or int(mamba_cache_indices.shape[0]) != bs
    ):
        return None

    mask_cpu = _extract_cpu_bool_list(
        getattr(forward_batch, "mamba_track_mask_cpu", None), bs
    )
    seqlens_cpu = _extract_cpu_int_list(
        getattr(forward_batch, "mamba_track_seqlens_cpu", None), bs
    )
    extend_seq_lens_cpu = _extract_cpu_int_list(
        getattr(forward_batch, "extend_seq_lens_cpu", None), bs
    )
    extend_prefix_lens_cpu = _extract_cpu_int_list(
        getattr(forward_batch, "extend_prefix_lens_cpu", None), bs
    )
    if (
        mask_cpu is None
        or seqlens_cpu is None
        or extend_seq_lens_cpu is None
        or extend_prefix_lens_cpu is None
    ):
        return None

    aligned_rows: List[int] = []
    unaligned_rows: List[int] = []
    h_src_list: List[int] = []
    offset = 0
    chunk_size = int(mamba_cache_chunk_size)

    for i in range(bs):
        ext_len = extend_seq_lens_cpu[i]
        if mask_cpu[i]:
            lens_to_track = seqlens_cpu[i] - extend_prefix_lens_cpu[i]
            if (lens_to_track % chunk_size) == 0:
                aligned_rows.append(i)
            else:
                unaligned_rows.append(i)
                h_src_list.append(offset + (lens_to_track // chunk_size))
        if is_mamba2:
            offset += ext_len // chunk_size
        else:
            offset += (ext_len - 1) // chunk_size + 1

    promote = getattr(torch_mod, "promote_types", None)
    if callable(promote):
        h_src_dtype = promote(
            promote(extend_seq_lens_dev.dtype, seqlens_dev.dtype),
            extend_prefix_lens_dev.dtype,
        )
    else:
        h_src_dtype = seqlens_dev.dtype

    n_aligned = len(aligned_rows)
    n_unaligned = len(unaligned_rows)

    if n_aligned == 0 and n_unaligned == 0:
        return (
            torch_mod.empty((0,), dtype=h_src_dtype, device=device),
            torch_mod.empty((0,), dtype=track_indices_dev.dtype, device=device),
            torch_mod.empty((0,), dtype=mamba_cache_indices.dtype, device=device),
            torch_mod.empty((0,), dtype=track_indices_dev.dtype, device=device),
        )

    packed = aligned_rows + unaligned_rows + h_src_list
    packed_dev = _cpu_int64_to_device(packed, device, torch_mod)

    if n_unaligned > 0:
        unaligned_rows_dev = packed_dev[n_aligned : n_aligned + n_unaligned]
        h_src_raw = packed_dev[n_aligned + n_unaligned :]
        track_ssm_h_src = (
            h_src_raw if h_src_raw.dtype == h_src_dtype else h_src_raw.to(dtype=h_src_dtype)
        )
        track_ssm_h_dst = track_indices_dev[unaligned_rows_dev]
    else:
        track_ssm_h_src = torch_mod.empty((0,), dtype=h_src_dtype, device=device)
        track_ssm_h_dst = torch_mod.empty(
            (0,), dtype=track_indices_dev.dtype, device=device
        )

    if n_aligned > 0:
        aligned_rows_dev = packed_dev[:n_aligned]
        track_ssm_final_src = mamba_cache_indices[aligned_rows_dev]
        track_ssm_final_dst = track_indices_dev[aligned_rows_dev]
    else:
        track_ssm_final_src = torch_mod.empty(
            (0,), dtype=mamba_cache_indices.dtype, device=device
        )
        track_ssm_final_dst = torch_mod.empty(
            (0,), dtype=track_indices_dev.dtype, device=device
        )

    return (
        track_ssm_h_src,
        track_ssm_h_dst,
        track_ssm_final_src,
        track_ssm_final_dst,
    )


def compute_syncfree_track_conv_indices(
    query_start_loc: Any,
    forward_batch: Any,
    *,
    conv_state_len: int,
    mamba_cache_chunk_size: int,
    device: Any,
    track_mask_indices: Any = None,
    torch_mod: Any = None,
) -> Optional[Any]:
    """Bit-exact, zero-sync replacement for ``MambaAttnBackendBase._init_track_conv_indices``.

    Replaces CUDA boolean-mask indexing (``start_indices[forward_batch.mamba_track_mask]``,
    which triggers an implicit ``at::nonzero_cuda`` ``cudaStreamSynchronize()``)
    with a zero-sync GPU integer gather ``start_indices[track_mask_indices]``.
    """
    if torch_mod is None:
        import torch as torch_mod

    mask_dev = getattr(forward_batch, "mamba_track_mask", None)
    if mask_dev is None or mamba_cache_chunk_size <= 0:
        return None

    if track_mask_indices is None:
        bs = int(mask_dev.shape[0])
        mask_cpu = _extract_cpu_bool_list(
            getattr(forward_batch, "mamba_track_mask_cpu", None), bs
        )
        if mask_cpu is None:
            return None
        tracked_rows = [i for i, flag in enumerate(mask_cpu) if flag]
        track_mask_indices = _cpu_int64_to_device(tracked_rows, device, torch_mod)

    lens_to_track = (
        forward_batch.mamba_track_seqlens - forward_batch.extend_prefix_lens
    )
    aligned_len = (lens_to_track // mamba_cache_chunk_size) * mamba_cache_chunk_size
    start_indices = query_start_loc[:-1] + aligned_len - conv_state_len
    start_indices = start_indices[track_mask_indices]

    indices = start_indices.unsqueeze(-1) + torch_mod.arange(
        conv_state_len,
        device=device,
        dtype=start_indices.dtype,
    )
    return indices.clamp(0, query_start_loc[-1] - 1)


def compute_syncfree_flashinfer_checkpoint_plan(
    forward_batch: Any,
    forward_metadata: Any,
    device: Any,
    *,
    checkpoint_every_n_tokens: int,
    torch_mod: Any = None,
) -> bool:
    """Bit-exact, zero-sync replacement for ``maybe_build_flashinfer_checkpoint_plan``.

    Eliminates all 4 blocking ``.to(device="cpu")`` calls in
    ``gdn_flashinfer.py:54-58`` using the host-side CPU mirrors. Returns
    ``True`` if handled (including no-op when ``track_ssm_h_src`` is empty),
    or ``False`` if CPU mirrors are unavailable (signaling fallback).
    """
    if torch_mod is None:
        import torch as torch_mod

    h_src = getattr(forward_metadata, "track_ssm_h_src", None)
    if h_src is None or _tensor_numel(h_src) == 0:
        return True

    mask_dev = getattr(forward_batch, "mamba_track_mask", None)
    seqlens_dev = getattr(forward_batch, "mamba_track_seqlens", None)
    extend_seq_lens_dev = getattr(forward_batch, "extend_seq_lens", None)
    extend_prefix_lens_dev = getattr(forward_batch, "extend_prefix_lens", None)
    if (
        mask_dev is None
        or seqlens_dev is None
        or extend_seq_lens_dev is None
        or extend_prefix_lens_dev is None
        or checkpoint_every_n_tokens <= 0
    ):
        return False

    bs = int(mask_dev.shape[0])
    if (
        int(seqlens_dev.shape[0]) != bs
        or int(extend_seq_lens_dev.shape[0]) != bs
        or int(extend_prefix_lens_dev.shape[0]) != bs
    ):
        return False

    mask_cpu = _extract_cpu_bool_list(
        getattr(forward_batch, "mamba_track_mask_cpu", None), bs
    )
    seqlens_cpu = _extract_cpu_int_list(
        getattr(forward_batch, "mamba_track_seqlens_cpu", None), bs
    )
    extend_seq_lens_cpu = _extract_cpu_int_list(
        getattr(forward_batch, "extend_seq_lens_cpu", None), bs
    )
    extend_prefix_lens_cpu = _extract_cpu_int_list(
        getattr(forward_batch, "extend_prefix_lens_cpu", None), bs
    )
    if (
        mask_cpu is None
        or seqlens_cpu is None
        or extend_seq_lens_cpu is None
        or extend_prefix_lens_cpu is None
    ):
        return False

    step = int(checkpoint_every_n_tokens)
    checkpoint_cu_starts: List[int] = [0]
    track_checkpoint_src: List[int] = []
    running = 0
    for i in range(bs):
        if mask_cpu[i]:
            rel_len = seqlens_cpu[i] - extend_prefix_lens_cpu[i]
            if (rel_len % step) != 0:
                idx = running + (rel_len // step - 1)
                if idx < 0:
                    raise ValueError(
                        "Tracked GDN state precedes the first FlashInfer checkpoint."
                    )
                track_checkpoint_src.append(idx)
        running += extend_seq_lens_cpu[i] // step
        checkpoint_cu_starts.append(running)

    assert len(track_checkpoint_src) == _tensor_numel(forward_metadata.track_ssm_h_dst)

    n_src = len(track_checkpoint_src)
    packed_dev = _cpu_int64_to_device(
        track_checkpoint_src + checkpoint_cu_starts, device, torch_mod
    )
    forward_metadata.track_ssm_h_src = (
        packed_dev[:n_src]
        if n_src > 0
        else torch_mod.empty((0,), dtype=torch_mod.int64, device=device)
    )
    forward_metadata.state_checkpoint_cu_starts = packed_dev[n_src:]
    forward_metadata.num_state_checkpoints = int(running)
    forward_metadata.state_checkpoint_every_n_tokens = step
    return True


def install_mamba_syncfree_track_indices() -> bool:
    """Install sync-free Mamba/GDN/KDA EXTEND track-index patches (PR #12).

    Eliminates:
      - Per-request ``.item()`` syncs on ``req.mamba_ping_pong_track_buffer`` in
        ``ScheduleBatch.prepare_for_extend`` / ``_mamba_radix_cache_v2_req_prepare_for_extend``.
      - ``bool(forward_batch.mamba_track_mask.any())`` in
        ``MambaAttnBackendBase._forward_metadata``.
      - Implicit ``at::nonzero_cuda`` sync in ``_init_track_conv_indices`` and
        ``GDNAttnBackend`` / ``KDAAttnBackend`` / ``Mamba2Metadata``.
      - The 6 consecutive blocking ``.cpu()`` D2H syncs in
        ``MambaAttnBackendBase._init_track_ssm_indices``.
      - The 4 blocking ``.to("cpu")`` syncs in FlashInfer GDN's
        ``maybe_build_flashinfer_checkpoint_plan``.

    100% compatible with ``SGLANG_MAMBA_FIX_BRANCHING_DOUBLE_MISS`` (PR #11) in
    either installation order, ``extra_buffer`` and ``extra_buffer_lazy``,
    ``UnifiedHybridReqToTokenPool`` virtual->physical translation, chunked
    prefill, DP padding, Breakable Prefill CUDA Graphs, and speculative decode.

    Idempotent per target class/module. Returns ``True`` if at least one hook
    is active, ``False`` if SGLang modules are unavailable.
    """
    patched_any = False

    # 1. ScheduleBatch: capture CPU track mirrors & eliminate per-req .item() sync
    try:
        import sglang.srt.managers.schedule_batch as sb_mod
    except Exception:
        sb_mod = None

    if sb_mod is not None:
        ScheduleBatch = getattr(sb_mod, "ScheduleBatch", None)
        if ScheduleBatch is not None:
            if getattr(ScheduleBatch, _PATCH_ATTR_MAMBA_SYNCFREE_SB, False):
                patched_any = True
            else:
                orig_prepare_for_extend = getattr(
                    ScheduleBatch, "prepare_for_extend", None
                )
                orig_req_prepare = getattr(
                    ScheduleBatch,
                    "_mamba_radix_cache_v2_req_prepare_for_extend",
                    None,
                )
                orig_prepare_for_decode = getattr(
                    ScheduleBatch, "prepare_for_decode", None
                )
                orig_filter_batch = getattr(ScheduleBatch, "filter_batch", None)
                orig_merge_batch = getattr(ScheduleBatch, "merge_batch", None)
                orig_copy = getattr(ScheduleBatch, "copy", None)

                if callable(orig_prepare_for_extend) and callable(orig_req_prepare):

                    def _patched_req_prepare(self, req):
                        capture = getattr(self, "_sparseattn_track_capture", None)
                        if capture is None:
                            return orig_req_prepare(self, req)

                        masks_cap, seqlens_cap, idx_tensors_cap = capture
                        buf = getattr(req, "mamba_ping_pong_track_buffer", None)
                        track_pos = getattr(req, "mamba_next_track_idx", None)
                        swapped = False
                        if (
                            buf is not None
                            and track_pos is not None
                            and hasattr(buf, "device")
                            and not _is_cpu_device(buf.device)
                        ):
                            import torch

                            idx_tensors_cap.append(buf[track_pos])
                            dummy_len = max(int(buf.shape[0]), int(track_pos) + 1)
                            req.mamba_ping_pong_track_buffer = torch.zeros(
                                (dummy_len,), dtype=torch.int64
                            )
                            swapped = True
                        try:
                            entry = orig_req_prepare(self, req)
                        finally:
                            if swapped:
                                req.mamba_ping_pong_track_buffer = buf

                        masks_cap.append(bool(entry.track_mask))
                        seqlens_cap.append(int(entry.track_seqlen))
                        if not swapped:
                            if buf is not None and track_pos is not None and hasattr(buf, "shape"):
                                idx_tensors_cap.append(buf[track_pos])
                            else:
                                idx_tensors_cap.append(int(entry.track_index))
                        return entry

                    def _patched_prepare_for_extend(self, *args, **kwargs):
                        masks_cap: List[bool] = []
                        seqlens_cap: List[int] = []
                        idx_tensors_cap: List[Any] = []
                        self._sparseattn_track_capture = (
                            masks_cap,
                            seqlens_cap,
                            idx_tensors_cap,
                        )
                        try:
                            res = orig_prepare_for_extend(self, *args, **kwargs)
                        finally:
                            if hasattr(self, "_sparseattn_track_capture"):
                                delattr(self, "_sparseattn_track_capture")

                        mask_dev = getattr(self, "mamba_track_mask", None)
                        if mask_dev is not None and len(masks_cap) == int(mask_dev.shape[0]):
                            self.mamba_track_mask_cpu = masks_cap
                            self.mamba_track_seqlens_cpu = seqlens_cap
                            if idx_tensors_cap and hasattr(idx_tensors_cap[0], "device"):
                                import torch

                                self.mamba_track_indices = torch.stack(
                                    idx_tensors_cap
                                ).to(dtype=torch.int64, device=self.device)
                        else:
                            self.mamba_track_mask_cpu = None
                            self.mamba_track_seqlens_cpu = None
                        return res

                    ScheduleBatch._mamba_radix_cache_v2_req_prepare_for_extend = (
                        _patched_req_prepare
                    )
                    ScheduleBatch.prepare_for_extend = _patched_prepare_for_extend

                if callable(orig_prepare_for_decode):

                    def _patched_prepare_for_decode(self, *args, **kwargs):
                        res = orig_prepare_for_decode(self, *args, **kwargs)
                        mask_dev = getattr(self, "mamba_track_mask", None)
                        seq_lens_cpu = getattr(self, "seq_lens_cpu", None)
                        if (
                            mask_dev is not None
                            and seq_lens_cpu is not None
                            and _is_cpu_device(getattr(seq_lens_cpu, "device", None))
                            and int(seq_lens_cpu.shape[0]) == int(mask_dev.shape[0])
                        ):
                            interval = None
                            get_exec_fn = getattr(sb_mod, "get_exec", None)
                            if callable(get_exec_fn):
                                try:
                                    interval = get_exec_fn().mamba.mamba_track_interval
                                except Exception:
                                    interval = None
                            if interval is None:
                                sa = _get_sglang_server_args()
                                interval = getattr(sa, "mamba_track_interval", None)
                            if interval is not None and int(interval) > 0:
                                self.mamba_track_mask_cpu = (
                                    seq_lens_cpu % int(interval) == 0
                                )
                            else:
                                self.mamba_track_mask_cpu = None
                        else:
                            self.mamba_track_mask_cpu = None
                        self.mamba_track_seqlens_cpu = None
                        return res

                    ScheduleBatch.prepare_for_decode = _patched_prepare_for_decode

                if callable(orig_filter_batch):

                    def _patched_filter_batch(self, *args, **kwargs):
                        res = orig_filter_batch(self, *args, **kwargs)
                        self.mamba_track_mask_cpu = None
                        self.mamba_track_seqlens_cpu = None
                        return res

                    ScheduleBatch.filter_batch = _patched_filter_batch

                if callable(orig_merge_batch):

                    def _patched_merge_batch(self, *args, **kwargs):
                        res = orig_merge_batch(self, *args, **kwargs)
                        self.mamba_track_mask_cpu = None
                        self.mamba_track_seqlens_cpu = None
                        return res

                    ScheduleBatch.merge_batch = _patched_merge_batch

                if callable(orig_copy):

                    def _patched_copy(self, *args, **kwargs):
                        copied = orig_copy(self, *args, **kwargs)
                        copied.mamba_track_mask_cpu = getattr(
                            self, "mamba_track_mask_cpu", None
                        )
                        copied.mamba_track_seqlens_cpu = getattr(
                            self, "mamba_track_seqlens_cpu", None
                        )
                        return copied

                    ScheduleBatch.copy = _patched_copy

                setattr(ScheduleBatch, _PATCH_ATTR_MAMBA_SYNCFREE_SB, True)
                patched_any = True

    # 1b. spec_utils.prepare_mamba_track_for_verify: clear stale CPU mirrors
    try:
        import sglang.srt.speculative.spec_utils as spec_utils_mod
    except Exception:
        spec_utils_mod = None

    if spec_utils_mod is not None:
        orig_prep_verify = getattr(
            spec_utils_mod, "prepare_mamba_track_for_verify", None
        )
        if callable(orig_prep_verify) and not getattr(
            orig_prep_verify, _PATCH_ATTR_MAMBA_SYNCFREE_SPEC, False
        ):

            def _patched_prepare_mamba_track_for_verify(batch, *args, **kwargs):
                res = orig_prep_verify(batch, *args, **kwargs)
                batch.mamba_track_mask_cpu = None
                batch.mamba_track_seqlens_cpu = None
                return res

            setattr(
                _patched_prepare_mamba_track_for_verify,
                _PATCH_ATTR_MAMBA_SYNCFREE_SPEC,
                True,
            )
            spec_utils_mod.prepare_mamba_track_for_verify = (
                _patched_prepare_mamba_track_for_verify
            )

    # 2. ForwardBatch: propagate & pad CPU track mirrors
    try:
        import sglang.srt.model_executor.forward_batch_info as fb_mod
    except Exception:
        fb_mod = None

    if fb_mod is not None:
        ForwardBatch = getattr(fb_mod, "ForwardBatch", None)
        if ForwardBatch is not None:
            if getattr(ForwardBatch, _PATCH_ATTR_MAMBA_SYNCFREE_FB, False):
                patched_any = True
            else:
                orig_init_new = getattr(ForwardBatch, "init_new", None)
                orig_pad_inputs = getattr(ForwardBatch, "_pad_inputs_to_size", None)

                if callable(orig_init_new):

                    @classmethod
                    def _patched_init_new(cls, batch, model_runner, *args, **kwargs):
                        ret = orig_init_new.__func__(
                            cls, batch, model_runner, *args, **kwargs
                        )
                        ret.mamba_track_mask_cpu = (
                            getattr(batch, "mamba_track_mask_cpu", None)
                            if getattr(ret, "mamba_track_mask", None) is not None
                            else None
                        )
                        ret.mamba_track_seqlens_cpu = (
                            getattr(batch, "mamba_track_seqlens_cpu", None)
                            if getattr(ret, "mamba_track_seqlens", None) is not None
                            else None
                        )
                        return ret

                    if hasattr(orig_init_new, "__func__"):
                        ForwardBatch.init_new = _patched_init_new
                    else:

                        def _patched_init_new_fn(batch, model_runner, *args, **kwargs):
                            ret = orig_init_new(batch, model_runner, *args, **kwargs)
                            ret.mamba_track_mask_cpu = (
                                getattr(batch, "mamba_track_mask_cpu", None)
                                if getattr(ret, "mamba_track_mask", None) is not None
                                else None
                            )
                            ret.mamba_track_seqlens_cpu = (
                                getattr(batch, "mamba_track_seqlens_cpu", None)
                                if getattr(ret, "mamba_track_seqlens", None) is not None
                                else None
                            )
                            return ret

                        ForwardBatch.init_new = staticmethod(_patched_init_new_fn)

                if callable(orig_pad_inputs):

                    def _patched_pad_inputs_to_size(
                        self, model_runner, num_tokens, bs, *args, **kwargs
                    ):
                        res = orig_pad_inputs(
                            self, model_runner, num_tokens, bs, *args, **kwargs
                        )
                        mask_cpu = getattr(self, "mamba_track_mask_cpu", None)
                        if mask_cpu is not None:
                            cur_len = (
                                int(mask_cpu.shape[0])
                                if hasattr(mask_cpu, "shape")
                                else len(mask_cpu)
                            )
                            if cur_len < bs:
                                mask_list = (
                                    mask_cpu.tolist()
                                    if hasattr(mask_cpu, "tolist")
                                    and _is_cpu_device(getattr(mask_cpu, "device", None))
                                    else list(mask_cpu)
                                )
                                self.mamba_track_mask_cpu = mask_list + [False] * (
                                    bs - cur_len
                                )
                        seqlens_cpu = getattr(self, "mamba_track_seqlens_cpu", None)
                        if seqlens_cpu is not None:
                            cur_len = (
                                int(seqlens_cpu.shape[0])
                                if hasattr(seqlens_cpu, "shape")
                                else len(seqlens_cpu)
                            )
                            if cur_len < bs:
                                sl_list = (
                                    seqlens_cpu.tolist()
                                    if hasattr(seqlens_cpu, "tolist")
                                    and _is_cpu_device(
                                        getattr(seqlens_cpu, "device", None)
                                    )
                                    else list(seqlens_cpu)
                                )
                                self.mamba_track_seqlens_cpu = sl_list + [0] * (
                                    bs - cur_len
                                )
                        return res

                    ForwardBatch._pad_inputs_to_size = _patched_pad_inputs_to_size

                setattr(ForwardBatch, _PATCH_ATTR_MAMBA_SYNCFREE_FB, True)
                patched_any = True

    # 2b. PrefillCudaGraphRunner.load_batch: propagate CPU mirrors to static_forward_batch
    try:
        import sglang.srt.model_executor.runner.prefill_cuda_graph_runner as pcg_mod
    except Exception:
        pcg_mod = None

    if pcg_mod is not None:
        PCGRunner = getattr(pcg_mod, "PrefillCudaGraphRunner", None)
        orig_load_batch = (
            getattr(PCGRunner, "load_batch", None) if PCGRunner is not None else None
        )
        if (
            PCGRunner is not None
            and callable(orig_load_batch)
            and not getattr(PCGRunner, _PATCH_ATTR_MAMBA_SYNCFREE_PCG, False)
        ):

            def _patched_pcg_load_batch(self, forward_batch, **kwargs):
                static_fb = orig_load_batch(self, forward_batch, **kwargs)
                if getattr(static_fb, "mamba_track_mask", None) is not None:
                    static_fb.mamba_track_mask_cpu = getattr(
                        forward_batch, "mamba_track_mask_cpu", None
                    )
                if getattr(static_fb, "mamba_track_seqlens", None) is not None:
                    static_fb.mamba_track_seqlens_cpu = getattr(
                        forward_batch, "mamba_track_seqlens_cpu", None
                    )
                return static_fb

            PCGRunner.load_batch = _patched_pcg_load_batch
            setattr(PCGRunner, _PATCH_ATTR_MAMBA_SYNCFREE_PCG, True)

    # 3. MambaAttnBackendBase: sync-free _forward_metadata, _init_track_conv_indices, _init_track_ssm_indices
    try:
        import sglang.srt.layers.attention.hybrid_linear_attn_backend as hlab_mod
    except Exception:
        hlab_mod = None

    if hlab_mod is not None:
        MambaAttnBackendBase = getattr(hlab_mod, "MambaAttnBackendBase", None)
        Mamba2AttnBackend = getattr(hlab_mod, "Mamba2AttnBackend", None)
        if MambaAttnBackendBase is not None:
            if getattr(MambaAttnBackendBase, _PATCH_ATTR_MAMBA_SYNCFREE_BACKEND, False):
                patched_any = True
            else:
                orig_forward_metadata = getattr(
                    MambaAttnBackendBase, "_forward_metadata", None
                )
                orig_init_track_conv = getattr(
                    MambaAttnBackendBase, "_init_track_conv_indices", None
                )
                orig_init_track_ssm = getattr(
                    MambaAttnBackendBase, "_init_track_ssm_indices", None
                )

                if callable(orig_init_track_ssm):

                    def _patched_init_track_ssm_indices(
                        self, mamba_cache_indices, forward_batch
                    ):
                        get_sa = getattr(hlab_mod, "get_server_args", None)
                        server_args = (
                            get_sa() if callable(get_sa) else _get_sglang_server_args()
                        )
                        chunk_size = int(
                            getattr(server_args, "mamba_cache_chunk_size", 0) or 0
                        )
                        is_mamba2 = (
                            Mamba2AttnBackend is not None
                            and isinstance(self, Mamba2AttnBackend)
                        )
                        res = compute_syncfree_track_ssm_indices(
                            mamba_cache_indices,
                            forward_batch,
                            mamba_cache_chunk_size=chunk_size,
                            is_mamba2=is_mamba2,
                            device=self.device,
                        )
                        if res is not None:
                            return res
                        return orig_init_track_ssm(
                            self, mamba_cache_indices, forward_batch
                        )

                    MambaAttnBackendBase._init_track_ssm_indices = (
                        _patched_init_track_ssm_indices
                    )

                if callable(orig_init_track_conv):

                    def _patched_init_track_conv_indices(
                        self, query_start_loc, forward_batch
                    ):
                        get_sa = getattr(hlab_mod, "get_server_args", None)
                        server_args = (
                            get_sa() if callable(get_sa) else _get_sglang_server_args()
                        )
                        chunk_size = int(
                            getattr(server_args, "mamba_cache_chunk_size", 0) or 0
                        )
                        cached_indices = getattr(
                            forward_batch,
                            "_sparseattn_mamba_track_mask_indices",
                            None,
                        )
                        res = compute_syncfree_track_conv_indices(
                            query_start_loc,
                            forward_batch,
                            conv_state_len=int(self.conv_states_shape[-1]),
                            mamba_cache_chunk_size=chunk_size,
                            device=self.device,
                            track_mask_indices=cached_indices,
                        )
                        if res is not None:
                            return res
                        return orig_init_track_conv(
                            self, query_start_loc, forward_batch
                        )

                    MambaAttnBackendBase._init_track_conv_indices = (
                        _patched_init_track_conv_indices
                    )

                if callable(orig_forward_metadata):

                    def _patched_forward_metadata(self, forward_batch):
                        orig_mask = getattr(forward_batch, "mamba_track_mask", None)
                        if orig_mask is None:
                            return orig_forward_metadata(self, forward_batch)
                        if (
                            callable(orig_init_track_conv)
                            and type(self)._init_track_conv_indices
                            is not _patched_init_track_conv_indices
                        ) or (
                            callable(orig_init_track_ssm)
                            and type(self)._init_track_ssm_indices
                            is not _patched_init_track_ssm_indices
                        ):
                            return orig_forward_metadata(self, forward_batch)
                        bs = int(orig_mask.shape[0])
                        mask_cpu = _extract_cpu_bool_list(
                            getattr(forward_batch, "mamba_track_mask_cpu", None), bs
                        )
                        if mask_cpu is None:
                            return orig_forward_metadata(self, forward_batch)

                        import torch

                        tracked_rows = [i for i, flag in enumerate(mask_cpu) if flag]
                        has_any = len(tracked_rows) > 0
                        tracked_rows_dev = (
                            _cpu_int64_to_device(tracked_rows, self.device, torch)
                            if has_any
                            else None
                        )
                        # Swap mamba_track_mask to a 1-element CPU bool tensor
                        # around orig_forward_metadata so line 106's
                        # `forward_batch.mamba_track_mask.any()` evaluates on CPU
                        # with 0 CUDA syncs; restore original tensor in finally.
                        # Note: _init_track_ssm_indices checks mask_dev.shape[0],
                        # so we match shape via a CPU bool tensor of length bs.
                        forward_batch.mamba_track_mask = torch.tensor(
                            mask_cpu, dtype=torch.bool
                        )
                        forward_batch._sparseattn_mamba_track_mask_indices = (
                            tracked_rows_dev
                        )
                        try:
                            meta = orig_forward_metadata(self, forward_batch)
                        finally:
                            forward_batch.mamba_track_mask = orig_mask
                            if hasattr(
                                forward_batch, "_sparseattn_mamba_track_mask_indices"
                            ):
                                delattr(
                                    forward_batch,
                                    "_sparseattn_mamba_track_mask_indices",
                                )
                        if has_any and hasattr(meta, "mamba_track_mask_indices"):
                            meta.mamba_track_mask_indices = tracked_rows_dev
                        return meta

                    MambaAttnBackendBase._forward_metadata = _patched_forward_metadata

                setattr(MambaAttnBackendBase, _PATCH_ATTR_MAMBA_SYNCFREE_BACKEND, True)
                patched_any = True

    # 4. GDNAttnBackend / KDAAttnBackend / Mamba2Metadata: reuse precomputed mamba_track_mask_indices
    try:
        import sglang.srt.layers.attention.linear.gdn_backend as gdn_mod
    except Exception:
        gdn_mod = None

    if gdn_mod is not None:
        GDNAttnBackend = getattr(gdn_mod, "GDNAttnBackend", None)
        if GDNAttnBackend is not None and not getattr(
            GDNAttnBackend, _PATCH_ATTR_MAMBA_SYNCFREE_GDN, False
        ):
            orig_gdn_init_meta = getattr(GDNAttnBackend, "init_forward_metadata", None)
            if callable(orig_gdn_init_meta):

                def _patched_gdn_init_forward_metadata(self, forward_batch):
                    super(GDNAttnBackend, self).init_forward_metadata(forward_batch)
                    if self.forward_metadata.has_mamba_track_mask:
                        if self.forward_metadata.mamba_track_mask_indices is None:
                            self.forward_metadata.mamba_track_mask_indices = (
                                forward_batch.mamba_track_mask.nonzero(as_tuple=True)[0]
                            )
                        self.forward_metadata.conv_states_mask_indices = (
                            forward_batch.mamba_track_indices[
                                self.forward_metadata.mamba_track_mask_indices
                            ]
                        )
                        kd = getattr(self, "kernel_dispatcher", None)
                        if kd is not None and getattr(
                            kd, "extend_uses_state_checkpoints", False
                        ):
                            from sglang.srt.layers.attention.linear.kernels.gdn_flashinfer import (
                                maybe_build_flashinfer_checkpoint_plan,
                            )

                            maybe_build_flashinfer_checkpoint_plan(
                                forward_batch, self.forward_metadata, self.device
                            )

                GDNAttnBackend.init_forward_metadata = (
                    _patched_gdn_init_forward_metadata
                )
                setattr(GDNAttnBackend, _PATCH_ATTR_MAMBA_SYNCFREE_GDN, True)
                patched_any = True

    try:
        import sglang.srt.layers.attention.linear.kda_backend as kda_mod
    except Exception:
        kda_mod = None

    if kda_mod is not None:
        KDAAttnBackend = getattr(kda_mod, "KDAAttnBackend", None)
        if KDAAttnBackend is not None and not getattr(
            KDAAttnBackend, _PATCH_ATTR_MAMBA_SYNCFREE_KDA, False
        ):
            orig_kda_init_meta = getattr(KDAAttnBackend, "init_forward_metadata", None)
            if callable(orig_kda_init_meta):

                def _patched_kda_init_forward_metadata(self, forward_batch):
                    super(KDAAttnBackend, self).init_forward_metadata(forward_batch)
                    if self.forward_metadata.has_mamba_track_mask:
                        if self.forward_metadata.mamba_track_mask_indices is None:
                            self.forward_metadata.mamba_track_mask_indices = (
                                forward_batch.mamba_track_mask.nonzero(as_tuple=True)[0]
                            )
                        self.forward_metadata.conv_states_mask_indices = (
                            forward_batch.mamba_track_indices[
                                self.forward_metadata.mamba_track_mask_indices
                            ]
                        )

                KDAAttnBackend.init_forward_metadata = (
                    _patched_kda_init_forward_metadata
                )
                setattr(KDAAttnBackend, _PATCH_ATTR_MAMBA_SYNCFREE_KDA, True)
                patched_any = True

    try:
        import sglang.srt.layers.attention.mamba.mamba2_metadata as m2_mod
    except Exception:
        m2_mod = None

    if m2_mod is not None:
        Mamba2Metadata = getattr(m2_mod, "Mamba2Metadata", None)
        if Mamba2Metadata is not None and not getattr(
            Mamba2Metadata, _PATCH_ATTR_MAMBA_SYNCFREE_MAMBA2_META, False
        ):
            orig_prepare_mixed = getattr(Mamba2Metadata, "prepare_mixed", None)
            if callable(orig_prepare_mixed) and hasattr(orig_prepare_mixed, "__func__"):
                orig_prepare_mixed_fn = orig_prepare_mixed.__func__

                @classmethod
                def _patched_prepare_mixed(
                    cls, forward_metadata, chunk_size, forward_batch
                ):
                    precomputed = getattr(
                        forward_metadata, "mamba_track_mask_indices", None
                    )
                    if not (
                        getattr(forward_metadata, "has_mamba_track_mask", False)
                        and precomputed is not None
                    ):
                        return orig_prepare_mixed_fn(
                            cls, forward_metadata, chunk_size, forward_batch
                        )
                    forward_metadata.has_mamba_track_mask = False
                    try:
                        res = orig_prepare_mixed_fn(
                            cls, forward_metadata, chunk_size, forward_batch
                        )
                    finally:
                        forward_metadata.has_mamba_track_mask = True
                    res.has_mamba_track_mask = True
                    res.mamba_track_mask_indices = precomputed
                    res.conv_states_mask_indices = forward_batch.mamba_track_indices[
                        precomputed
                    ]
                    return res

                Mamba2Metadata.prepare_mixed = _patched_prepare_mixed
                setattr(Mamba2Metadata, _PATCH_ATTR_MAMBA_SYNCFREE_MAMBA2_META, True)
                patched_any = True

    # 5. FlashInfer GDN checkpoint plan: eliminate 4 .to("cpu") syncs
    try:
        import sglang.srt.layers.attention.linear.kernels.gdn_flashinfer as fi_gdn_mod
    except Exception:
        fi_gdn_mod = None

    if fi_gdn_mod is not None:
        orig_fi_plan = getattr(
            fi_gdn_mod, "maybe_build_flashinfer_checkpoint_plan", None
        )
        if callable(orig_fi_plan) and not getattr(
            orig_fi_plan, _PATCH_ATTR_MAMBA_SYNCFREE_FI_GDN, False
        ):

            def _patched_maybe_build_flashinfer_checkpoint_plan(
                forward_batch, forward_metadata, device
            ):
                get_sa = getattr(fi_gdn_mod, "get_server_args", None)
                server_args = (
                    get_sa() if callable(get_sa) else _get_sglang_server_args()
                )
                step = int(getattr(server_args, "mamba_cache_chunk_size", 0) or 0)
                if compute_syncfree_flashinfer_checkpoint_plan(
                    forward_batch,
                    forward_metadata,
                    device,
                    checkpoint_every_n_tokens=step,
                ):
                    return
                return orig_fi_plan(forward_batch, forward_metadata, device)

            setattr(
                _patched_maybe_build_flashinfer_checkpoint_plan,
                _PATCH_ATTR_MAMBA_SYNCFREE_FI_GDN,
                True,
            )
            fi_gdn_mod.maybe_build_flashinfer_checkpoint_plan = (
                _patched_maybe_build_flashinfer_checkpoint_plan
            )
            patched_any = True

    if patched_any:
        _INSTALLED_STATE["mamba_syncfree_track_indices"] = True
    return patched_any


# ---------------------------------------------------------------------------
# Patch 7: Sync-free pinned H2D for EAGLE decode & EXTEND paths (PR #13)
# ---------------------------------------------------------------------------


def _resolve_pin_memory(
    device: Any,
    torch_mod: Any,
    sglang_pin_fn: Optional[Any] = None,
) -> bool:
    """Resolve whether ``pin_memory=True`` is supported for ``device``."""
    if _is_cpu_device(device):
        return False
    if callable(sglang_pin_fn):
        try:
            return bool(sglang_pin_fn(device))
        except Exception:
            pass
    cuda_mod = getattr(torch_mod, "cuda", None)
    cuda_avail = bool(
        cuda_mod is not None
        and callable(getattr(cuda_mod, "is_available", None))
        and cuda_mod.is_available()
    )
    return str(device).startswith("cuda") and cuda_avail


def _as_host_int_list(seq: Any) -> List[int]:
    if isinstance(seq, list):
        return seq
    if hasattr(seq, "tolist") and _is_cpu_device(getattr(seq, "device", None)):
        return list(seq.tolist())
    return list(seq)


def install_eagle_syncfree_h2d() -> bool:
    """Eliminate pageable H2D stream-sync bubbles on EAGLE-3 decode & EXTEND steps (PR #13).

    Patches three SGLang 0.5.23 sites:
      1. ``sglang.srt.speculative.eagle_utils.eagle_prepare_for_decode``:
         - Runs ``max(nxt_kv_lens) <= row_width`` fail-fast assertion in pure Python.
         - Early-returns with 0 tensor allocs and 0 H2D copies when
           ``num_needed_tokens == 0`` (~85-95% of steps at ``page_size=64``).
         - When ``num_needed_tokens > 0``, packs ``[cur_kv_lens, nxt_kv_lens]``
           into ONE pinned ``int32`` host tensor and issues a single truly
           non-blocking H2D DMA.
      2. ``sglang.srt.mem_cache.allocation.alloc_for_extend`` (and rebinds
         ``schedule_batch.alloc_for_extend`` if already loaded in ``sys.modules``):
         - Runs ``alloc_req_slots`` first (avoiding pinned alloc on OOM) and
           packs ``[prefix_lens, extend_lens, req_pool_indices]`` into ONE
           pinned ``int64`` host tensor + single truly non-blocking H2D DMA
           (replacing 3 pageable H2D copies per EXTEND).
      3. ``sglang.srt.model_executor.forward_batch_info.ForwardBatch.init_new``:
         - Packs ``[extend_seq_lens, extend_prefix_lens]`` into ONE pinned
           ``int32`` host tensor + single truly non-blocking H2D DMA (and pins
           ``global_num_tokens*`` on DP batches) while preserving full
           ``*args, **kwargs`` forwarding, ``*_cpu`` mirrors, mRoPE safety, and
           PR #12 composability in either install order.

    Zero circular imports under ``_sitecustomize_boot.py`` (never force-imports
    ``schedule_batch``). Idempotent per target function/class. Returns ``True``
    if at least one hook is active, ``False`` if SGLang modules are unavailable.
    """
    patched_any = False

    sglang_pin_fn = None
    try:
        import sglang.srt.utils.common as sgl_common_mod

        sglang_pin_fn = getattr(sgl_common_mod, "is_pin_memory_available", None)
    except Exception:
        sglang_pin_fn = None

    # 1. speculative/eagle_utils.py: eagle_prepare_for_decode
    try:
        import sglang.srt.speculative.eagle_utils as eagle_mod
    except Exception:
        eagle_mod = None

    if eagle_mod is not None:
        orig_eagle_prepare = getattr(eagle_mod, "eagle_prepare_for_decode", None)
        if callable(orig_eagle_prepare):
            if getattr(orig_eagle_prepare, _PATCH_ATTR_EAGLE_SYNCFREE_UTILS, False):
                patched_any = True
            else:

                def _patched_eagle_prepare_for_decode(batch, *args, **kwargs):
                    if args or kwargs:
                        return orig_eagle_prepare(batch, *args, **kwargs)

                    batch.maybe_evict_swa()

                    bs = batch.batch_size()

                    if batch.sampling_info.penalizer_orchestrator.is_required:
                        batch.cumulate_penalty_output_tokens()

                    page_size = batch.token_to_kv_pool_allocator.page_size
                    double_alloc = eagle_mod.get_alloc_reserve_per_decode()

                    cur_kv_lens = [0] * bs
                    nxt_kv_lens = [0] * bs
                    num_needed_tokens = 0
                    for i, r in enumerate(batch.reqs):
                        cur = r.kv.kv_allocated_len
                        nxt = max(
                            cur,
                            (r.kv_committed_len + double_alloc + page_size - 1)
                            // page_size
                            * page_size,
                        )
                        cur_kv_lens[i] = cur
                        nxt_kv_lens[i] = nxt
                        num_needed_tokens += nxt - cur

                    if page_size > 1 and nxt_kv_lens:
                        max_alloc_len = max(nxt_kv_lens)
                        row_width = batch.req_to_token_pool.req_to_token.shape[1]
                        if max_alloc_len > row_width:
                            raise AssertionError(
                                f"spec v2 draft over-allocation ({max_alloc_len}) exceeds "
                                f"req_to_token row width ({row_width}); page_size={page_size}. "
                                "Widen the row to hold committed + get_alloc_reserve_per_decode (PR #26972)."
                            )

                    for r in batch.reqs:
                        r.decode_batch_idx += 1

                    # Fast path: when num_needed_tokens == 0, every request has
                    # nxt == cur == r.kv.kv_allocated_len, so alloc_for_spec_decode
                    # is a complete no-op; skip tensor creation and H2D entirely.
                    if num_needed_tokens == 0:
                        return

                    import torch

                    pin_fn = getattr(
                        eagle_mod, "is_pin_memory_available", sglang_pin_fn
                    )
                    use_pin = _resolve_pin_memory(batch.device, torch, pin_fn)
                    kv_lens_cpu = torch.tensor(
                        [cur_kv_lens, nxt_kv_lens],
                        dtype=torch.int32,
                        pin_memory=use_pin,
                    )
                    kv_lens_device = kv_lens_cpu.to(
                        device=batch.device, non_blocking=True
                    )
                    cur_kv_lens_cpu, nxt_kv_lens_cpu = kv_lens_cpu[0], kv_lens_cpu[1]
                    cur_kv_lens_device, nxt_kv_lens_device = (
                        kv_lens_device[0],
                        kv_lens_device[1],
                    )
                    eagle_mod.alloc_for_spec_decode(
                        batch.tree_cache,
                        batch.req_to_token_pool,
                        reqs=batch.reqs,
                        req_pool_indices=batch.req_pool_indices,
                        cur_kv_lens=cur_kv_lens_device,
                        cur_kv_lens_cpu=cur_kv_lens_cpu,
                        nxt_kv_lens=nxt_kv_lens_device,
                        nxt_kv_lens_cpu=nxt_kv_lens_cpu,
                        num_needed_tokens=num_needed_tokens,
                        batch=batch,
                    )

                setattr(
                    _patched_eagle_prepare_for_decode,
                    _PATCH_ATTR_EAGLE_SYNCFREE_UTILS,
                    True,
                )
                eagle_mod.eagle_prepare_for_decode = _patched_eagle_prepare_for_decode
                patched_any = True

    # 2. mem_cache/allocation.py: alloc_for_extend (+ schedule_batch binding if loaded)
    try:
        import sglang.srt.mem_cache.allocation as alloc_mod
    except Exception:
        alloc_mod = None

    if alloc_mod is not None:
        orig_alloc_for_extend = getattr(alloc_mod, "alloc_for_extend", None)
        if callable(orig_alloc_for_extend):
            if getattr(orig_alloc_for_extend, _PATCH_ATTR_EAGLE_SYNCFREE_ALLOC, False):
                patched_alloc_fn = orig_alloc_for_extend
                patched_any = True
            else:

                def _patched_alloc_for_extend(batch, *args, **kwargs):
                    if args or kwargs:
                        return orig_alloc_for_extend(batch, *args, **kwargs)

                    import torch

                    batch.maybe_evict_swa()

                    prefix_tensors = [r.prefix_indices for r in batch.reqs]

                    reuse_kv = None
                    if batch.is_dllm():
                        reuse_kv = [
                            r.req_pool_idx is not None and bool(r.dllm_incomplete_ids)
                            for r in batch.reqs
                        ]

                    # Allocate req slots first (fail-loud before any pinned alloc)
                    req_pool_indices = alloc_mod.alloc_req_slots(
                        batch.req_to_token_pool, batch.reqs, batch.tree_cache
                    )

                    pin_fn = getattr(
                        alloc_mod, "is_pin_memory_available", sglang_pin_fn
                    )
                    use_pin = _resolve_pin_memory(batch.device, torch, pin_fn)
                    packed_cpu = torch.tensor(
                        [
                            _as_host_int_list(batch.prefix_lens),
                            _as_host_int_list(batch.extend_lens),
                            _as_host_int_list(req_pool_indices),
                        ],
                        dtype=torch.int64,
                        pin_memory=use_pin,
                    )
                    packed_device = packed_cpu.to(batch.device, non_blocking=True)
                    prefix_lens_cpu, extend_lens_cpu, req_pool_indices_cpu = (
                        packed_cpu[0],
                        packed_cpu[1],
                        packed_cpu[2],
                    )
                    prefix_lens_device, extend_lens_device, req_pool_indices_device = (
                        packed_device[0],
                        packed_device[1],
                        packed_device[2],
                    )

                    alloc_page_size = alloc_mod._alloc_page_size(batch)
                    if reuse_kv is not None and any(reuse_kv):
                        out_cache_loc = alloc_mod._alloc_extend_loc_with_kv_reuse(
                            batch,
                            reuse_kv,
                            req_pool_indices_cpu,
                            prefix_lens_cpu,
                            extend_lens_cpu,
                            req_pool_indices_device,
                            alloc_page_size,
                        )
                    elif alloc_page_size == 1:
                        out_cache_loc = alloc_mod.alloc_token_slots(
                            batch.tree_cache, batch.extend_num_tokens
                        )
                    else:
                        last_loc = [
                            (
                                t[-1:]
                                if len(t) > 0
                                else torch.full((1,), -1, device=batch.device)
                            )
                            for t in prefix_tensors
                        ]
                        out_cache_loc = alloc_mod.alloc_paged_token_slots_extend(
                            tree_cache=batch.tree_cache,
                            prefix_lens=prefix_lens_device,
                            prefix_lens_cpu=prefix_lens_cpu,
                            seq_lens=batch.seq_lens,
                            seq_lens_cpu=batch.seq_lens_cpu,
                            last_loc=torch.cat(last_loc),
                            extend_num_tokens=batch.extend_num_tokens,
                            req_pool_indices=req_pool_indices_device,
                            dsv4_state_lens=alloc_mod._compute_dsv4_state_lens(
                                batch, is_decode=False
                            ),
                            batch=batch,
                        )

                    alloc_mod.write_cache_indices(
                        out_cache_loc,
                        req_pool_indices_device,
                        req_pool_indices_cpu,
                        prefix_lens_device,
                        prefix_lens_cpu,
                        batch.seq_lens,
                        batch.seq_lens_cpu,
                        extend_lens_device,
                        extend_lens_cpu,
                        prefix_tensors,
                        batch.req_to_token_pool,
                    )

                    if getattr(alloc_mod, "_is_npu", False):
                        alloc_mod.maybe_write_dsv4_extend(
                            batch,
                            req_pool_indices_cpu,
                            prefix_lens_cpu,
                            batch.seq_lens_cpu,
                        )

                    from sglang.srt.managers.schedule_batch import ReqKvInfo

                    for req, seq_len in zip(batch.reqs, batch.seq_lens_cpu.tolist()):
                        if req.kv is None:
                            req.kv = ReqKvInfo(
                                kv_allocated_len=seq_len, swa_evicted_seqlen=0
                            )
                        else:
                            req.kv.kv_allocated_len = seq_len

                    return out_cache_loc, req_pool_indices_device, req_pool_indices_cpu

                setattr(
                    _patched_alloc_for_extend,
                    _PATCH_ATTR_EAGLE_SYNCFREE_ALLOC,
                    True,
                )
                alloc_mod.alloc_for_extend = _patched_alloc_for_extend
                patched_alloc_fn = _patched_alloc_for_extend
                patched_any = True

            # Rebind schedule_batch.alloc_for_extend ONLY if already imported
            # (avoids circular imports during _sitecustomize_boot.py).
            sb_loaded = sys.modules.get("sglang.srt.managers.schedule_batch")
            if sb_loaded is not None:
                sb_alloc = getattr(sb_loaded, "alloc_for_extend", None)
                if callable(sb_alloc) and not getattr(
                    sb_alloc, _PATCH_ATTR_EAGLE_SYNCFREE_ALLOC, False
                ):
                    sb_loaded.alloc_for_extend = patched_alloc_fn

    # 3. model_executor/forward_batch_info.py: ForwardBatch.init_new (+ mRoPE restore)
    try:
        import sglang.srt.model_executor.forward_batch_info as fb_mod
    except Exception:
        fb_mod = None

    if fb_mod is not None:
        ForwardBatch = getattr(fb_mod, "ForwardBatch", None)
        if ForwardBatch is not None:
            if getattr(ForwardBatch, _PATCH_ATTR_EAGLE_SYNCFREE_FB, False):
                patched_any = True
            else:
                orig_init_new = getattr(ForwardBatch, "init_new", None)
                orig_compute_mrope = getattr(
                    ForwardBatch, "_compute_mrope_positions", None
                )

                if callable(orig_compute_mrope):

                    def _patched_compute_mrope_positions(
                        self, model_runner, batch, *args, **kwargs
                    ):
                        saved_ext = getattr(
                            batch, "_sparseattn_orig_extend_lens", None
                        )
                        saved_pre = getattr(
                            batch, "_sparseattn_orig_prefix_lens", None
                        )
                        if saved_ext is None or saved_pre is None:
                            return orig_compute_mrope(
                                self, model_runner, batch, *args, **kwargs
                            )
                        cur_ext = batch.extend_lens
                        cur_pre = batch.prefix_lens
                        batch.extend_lens = saved_ext
                        batch.prefix_lens = saved_pre
                        try:
                            return orig_compute_mrope(
                                self, model_runner, batch, *args, **kwargs
                            )
                        finally:
                            batch.extend_lens = cur_ext
                            batch.prefix_lens = cur_pre

                    ForwardBatch._compute_mrope_positions = (
                        _patched_compute_mrope_positions
                    )

                if callable(orig_init_new):

                    def _run_init_new_syncfree(
                        invoke_orig, batch, model_runner, *args, **kwargs
                    ):
                        import torch

                        device = getattr(model_runner, "device", None)
                        pin_fn = getattr(
                            fb_mod, "is_pin_memory_available", sglang_pin_fn
                        )
                        use_pin = _resolve_pin_memory(device, torch, pin_fn)

                        fm = getattr(batch, "forward_mode", None)
                        is_extend_init = (
                            fm is not None
                            and not (
                                callable(getattr(fm, "is_decode_or_idle", None))
                                and fm.is_decode_or_idle()
                            )
                            and not (
                                callable(getattr(fm, "is_decode", None))
                                and fm.is_decode()
                            )
                            and not (
                                callable(getattr(fm, "is_target_verify", None))
                                and fm.is_target_verify()
                            )
                            and not (
                                callable(getattr(fm, "is_idle", None)) and fm.is_idle()
                            )
                        )

                        orig_extend_lens = getattr(batch, "extend_lens", None)
                        orig_prefix_lens = getattr(batch, "prefix_lens", None)
                        swap_extend = (
                            is_extend_init
                            and device is not None
                            and isinstance(orig_extend_lens, list)
                            and isinstance(orig_prefix_lens, list)
                            and len(orig_extend_lens) == len(orig_prefix_lens)
                        )

                        orig_global_num_tokens = getattr(
                            batch, "global_num_tokens", None
                        )
                        swap_global = (
                            orig_global_num_tokens is not None and device is not None
                        )
                        g_tokens = None
                        g_tokens_lp = None
                        if swap_global:
                            orig_global_lp = getattr(
                                batch, "global_num_tokens_for_logprob", None
                            )
                            assert orig_global_lp is not None
                            if getattr(batch, "spec_info", None) is not None:
                                from sglang.srt.speculative.spec_info import (
                                    spec_scale_global_num_tokens,
                                )

                                g_tokens, g_tokens_lp = spec_scale_global_num_tokens(
                                    batch.spec_info,
                                    orig_global_num_tokens,
                                    orig_global_lp,
                                )
                            else:
                                g_tokens = orig_global_num_tokens
                                g_tokens_lp = orig_global_lp

                        if swap_extend:
                            packed_ext = torch.tensor(
                                [orig_extend_lens, orig_prefix_lens],
                                dtype=torch.int32,
                                pin_memory=use_pin,
                            ).to(device, non_blocking=True)
                            batch._sparseattn_orig_extend_lens = orig_extend_lens
                            batch._sparseattn_orig_prefix_lens = orig_prefix_lens
                            batch.extend_lens = packed_ext[0]
                            batch.prefix_lens = packed_ext[1]
                        if swap_global:
                            batch.global_num_tokens = None

                        try:
                            ret = invoke_orig(batch, model_runner, *args, **kwargs)
                        finally:
                            if swap_extend:
                                batch.extend_lens = orig_extend_lens
                                batch.prefix_lens = orig_prefix_lens
                                if hasattr(batch, "_sparseattn_orig_extend_lens"):
                                    delattr(batch, "_sparseattn_orig_extend_lens")
                                if hasattr(batch, "_sparseattn_orig_prefix_lens"):
                                    delattr(batch, "_sparseattn_orig_prefix_lens")
                            if swap_global:
                                batch.global_num_tokens = orig_global_num_tokens

                        if swap_extend:
                            ret.extend_seq_lens_cpu = orig_extend_lens
                            ret.extend_prefix_lens_cpu = orig_prefix_lens

                        if swap_global:
                            ret.original_global_num_tokens_cpu = orig_global_num_tokens
                            ret.global_num_tokens_cpu = g_tokens
                            ret.global_num_tokens_for_logprob_cpu = g_tokens_lp
                            if len(g_tokens) == len(g_tokens_lp):
                                packed_g = torch.tensor(
                                    [g_tokens, g_tokens_lp],
                                    dtype=torch.int64,
                                    pin_memory=use_pin,
                                ).to(device, non_blocking=True)
                                ret.global_num_tokens_gpu = packed_g[0]
                                ret.global_num_tokens_for_logprob_gpu = packed_g[1]
                            else:
                                ret.global_num_tokens_gpu = torch.tensor(
                                    g_tokens, dtype=torch.int64, pin_memory=use_pin
                                ).to(device, non_blocking=True)
                                ret.global_num_tokens_for_logprob_gpu = torch.tensor(
                                    g_tokens_lp, dtype=torch.int64, pin_memory=use_pin
                                ).to(device, non_blocking=True)

                        return ret

                    if hasattr(orig_init_new, "__func__"):
                        orig_init_new_fn = orig_init_new.__func__

                        @classmethod
                        def _patched_init_new_h2d(
                            cls, batch, model_runner, *args, **kwargs
                        ):
                            return _run_init_new_syncfree(
                                lambda b, mr, *a, **kw: orig_init_new_fn(
                                    cls, b, mr, *a, **kw
                                ),
                                batch,
                                model_runner,
                                *args,
                                **kwargs,
                            )

                        ForwardBatch.init_new = _patched_init_new_h2d
                    else:

                        def _patched_init_new_h2d_fn(
                            batch, model_runner, *args, **kwargs
                        ):
                            return _run_init_new_syncfree(
                                orig_init_new,
                                batch,
                                model_runner,
                                *args,
                                **kwargs,
                            )

                        ForwardBatch.init_new = staticmethod(_patched_init_new_h2d_fn)

                    setattr(ForwardBatch, _PATCH_ATTR_EAGLE_SYNCFREE_FB, True)
                    patched_any = True

    if patched_any:
        _INSTALLED_STATE["eagle_syncfree_h2d"] = True
    return patched_any


# ---------------------------------------------------------------------------
# Patch 8: Fast EAGLE-3 Draft-Extend CG Replay & Vectorized Prefill Rotation
#          (PR #14 Parts A & B: SGLANG_EAGLE_FAST_DRAFT_EXTEND=1)
# ---------------------------------------------------------------------------

_TRTLLM_MHA_KV_INDEX_BLOCK_TOKENS = 4096


def apply_fast_draft_extend_v2_metadata(
    backend: Any,
    *,
    bs: int,
    req_pool_indices: Any,
    seq_lens: Any,
    encoder_lens: Optional[Any],
    spec_info: Any,
    seq_lens_cpu: Optional[Any],
    out_cache_loc: Optional[Any] = None,
    build_page_table_fn: Optional[Any] = None,
    torch_mod: Any = None,
) -> Any:
    """Zero-alloc sync-free ``DRAFT_EXTEND_V2`` CG replay metadata update (PR #14 Part A).

    Replaces the full-width ``max_context_len`` page-table slice under sync-free
    overlap (``seq_lens_cpu is None``) with on-device ``build_trtllm_mha_page_table``
    (0 temp allocations, touches only active pages) and reuses the in-place
    precomputed uniform ``cu_seqlens_q`` buffer when ``extend_seq_lens`` is
    constant, strictly preserving CUDA-Graph buffer pointer stability.

    Falls back cleanly to the ``translate_loc_from_full_to_swa`` slice path when
    SWA is enabled without a raw ``full_to_swa_index_mapping`` tensor (e.g.,
    ``UnifiedSWAKVPool``) or if ``page_size`` does not divide 4096.
    """
    if torch_mod is None:
        import torch as torch_mod

    seq_lens = seq_lens[:bs]
    seq_lens_cpu = seq_lens_cpu[:bs] if seq_lens_cpu is not None else None
    req_pool_indices = req_pool_indices[:bs]
    device = seq_lens.device

    if backend.use_sliding_window_kv_pool and out_cache_loc is not None:
        n = out_cache_loc.shape[0]
        backend.swa_out_cache_loc_buf[n:].zero_()
        backend.swa_out_cache_loc_buf[:n].copy_(
            backend.token_to_kv_pool.translate_loc_from_full_to_swa(out_cache_loc)
        )

    metadata = backend.draft_extend_metadata[bs]
    metadata.cache_seqlens_int32.copy_(seq_lens)

    # Keep static max_seq_len_k bound without forcing a D2H sync (used only if
    # encoder_lens is present or inspected externally).
    metadata.max_seq_len_k = (
        seq_lens_cpu.max().item()
        if seq_lens_cpu is not None
        else backend.max_context_len
    )
    metadata.cu_seqlens_k[1:].copy_(
        torch_mod.cumsum(metadata.cache_seqlens_int32, dim=0, dtype=torch_mod.int32)
    )

    extend_seq_lens_tensor = getattr(spec_info, "extend_seq_lens_tensor", None)
    extend_seq_lens_cpu_raw = getattr(spec_info, "extend_seq_lens_cpu", None)
    if (
        extend_seq_lens_cpu_raw is not None
        and hasattr(extend_seq_lens_cpu_raw, "tolist")
        and _is_cpu_device(getattr(extend_seq_lens_cpu_raw, "device", None))
    ):
        extend_seq_lens_cpu = [int(x) for x in extend_seq_lens_cpu_raw.tolist()]
    else:
        extend_seq_lens_cpu = extend_seq_lens_cpu_raw

    uniform_extend: Optional[int] = None
    if extend_seq_lens_cpu is not None and len(extend_seq_lens_cpu) == bs:
        if bs == 0:
            uniform_extend = int(spec_info.num_tokens_per_req)
        else:
            first_len = int(extend_seq_lens_cpu[0])
            if all(int(x) == first_len for x in extend_seq_lens_cpu):
                uniform_extend = first_len
    elif extend_seq_lens_tensor is None and extend_seq_lens_cpu is None:
        uniform_extend = int(spec_info.num_tokens_per_req)

    if uniform_extend is not None:
        metadata.max_seq_len_q = uniform_extend
        if (
            backend.draft_extend_metadata.get("cu_seqlens_q_uniform_step")
            != uniform_extend
        ):
            # Populate the shared backing buffer IN PLACE so every captured
            # metadata.cu_seqlens_q slice preserves its exact CG data_ptr().
            cu_q_buf = backend.draft_extend_metadata["cu_seqlens_q"]
            if uniform_extend == 0:
                cu_q_buf.zero_()
            else:
                cu_q_buf.copy_(
                    torch_mod.arange(
                        0,
                        cu_q_buf.shape[0] * uniform_extend,
                        step=uniform_extend,
                        dtype=torch_mod.int32,
                        device=device,
                    )
                )
            backend.draft_extend_metadata["cu_seqlens_q_uniform_step"] = uniform_extend
    else:
        if extend_seq_lens_tensor is not None:
            extend_seq_lens = extend_seq_lens_tensor.to(torch_mod.int32)
        elif extend_seq_lens_cpu is not None:
            extend_seq_lens = torch_mod.as_tensor(
                extend_seq_lens_cpu,
                dtype=torch_mod.int32,
                device=device,
            )
        else:
            default_extend = spec_info.num_tokens_per_req
            extend_seq_lens = torch_mod.full(
                (bs,), default_extend, dtype=torch_mod.int32, device=device
            )
            extend_seq_lens_cpu = [default_extend] * bs

        if extend_seq_lens_cpu is not None and len(extend_seq_lens_cpu) > 0:
            metadata.max_seq_len_q = int(max(extend_seq_lens_cpu))
        else:
            metadata.max_seq_len_q = spec_info.num_tokens_per_req

        backend.draft_extend_metadata["cu_seqlens_q_uniform_step"] = None
        metadata.cu_seqlens_q[1:].copy_(
            torch_mod.cumsum(extend_seq_lens, dim=0, dtype=torch_mod.int32)
        )

    has_swa = bool(
        backend.use_sliding_window_kv_pool and metadata.swa_page_table is not None
    )
    full_to_swa = (
        getattr(backend.token_to_kv_pool, "full_to_swa_index_mapping", None)
        if has_swa
        else None
    )
    can_use_triton_page_table = (
        callable(build_page_table_fn)
        and (not has_swa or full_to_swa is not None)
        and (_TRTLLM_MHA_KV_INDEX_BLOCK_TOKENS % backend.page_size == 0)
    )
    if can_use_triton_page_table:
        build_page_table_fn(
            req_to_token=backend.req_to_token,
            req_pool_indices=req_pool_indices,
            cache_seqlens=metadata.cache_seqlens_int32,
            page_table=metadata.page_table,
            page_size=backend.page_size,
            swa_page_table=metadata.swa_page_table if has_swa else None,
            full_to_swa=full_to_swa,
        )
    else:
        max_seq_pages = (
            metadata.max_seq_len_k + backend.page_size - 1
        ) // backend.page_size
        page_indices = backend.req_to_token[
            req_pool_indices[:, None],
            backend.draft_extend_metadata["strided_indices"][:max_seq_pages],
        ]
        if has_swa:
            swa_page_indices = backend.token_to_kv_pool.translate_loc_from_full_to_swa(
                page_indices
            )
            metadata.swa_page_table[:, :max_seq_pages].copy_(
                swa_page_indices // backend.page_size
            )
        metadata.page_table[:, :max_seq_pages].copy_(
            page_indices // backend.page_size
        )

    if encoder_lens is not None:
        metadata.encoder_max_seq_len_k = int(encoder_lens.max().item())
        metadata.encoder_lens_int32[:bs].copy_(encoder_lens[:bs].to(torch_mod.int32))
        metadata.encoder_cu_seqlens_k[1 : bs + 1].copy_(
            torch_mod.cumsum(
                metadata.encoder_lens_int32[:bs], dim=0, dtype=torch_mod.int32
            )
        )
        metadata.encoder_page_table[:bs, : metadata.encoder_max_seq_len_k].copy_(
            backend.req_to_token[req_pool_indices, : metadata.encoder_max_seq_len_k]
        )
        text_max = metadata.max_seq_len_k
        arange_text = torch_mod.arange(text_max, device=req_pool_indices.device)
        text_col = encoder_lens[:bs].long().unsqueeze(1) + arange_text.unsqueeze(0)
        text_row = req_pool_indices.unsqueeze(1).expand(-1, text_max)
        metadata.page_table[:bs, :text_max].copy_(
            backend.req_to_token[text_row, text_col]
        )

    backend.forward_metadata = metadata
    backend.forward_metadata_spec_decode_expand = None
    return metadata


def rotate_prefill_input_ids_vectorized(
    input_ids: Any,
    extend_lens: Any,
    tail_tokens: Any,
    *,
    pin_memory_fn: Optional[Any] = None,
    torch_mod: Any = None,
) -> Any:
    """Vectorized 2-op replacement for the per-request loop in ``_draft_extend_for_prefill``.

    For each request ``i`` occupying slice ``[start_i, end_i)`` of ``input_ids``,
    produces ``cat(input_ids[start_i + 1 : end_i], tail_tokens[i:i+1])`` using
    at most 2 GPU ops (``new_input_ids[:-1].copy_(input_ids[1:])`` +
    ``new_input_ids.index_copy_(0, tail_pos, tail_tokens[:bs])``) instead of
    ``2*B`` kernel launches and ``B`` temporary ``torch.cat`` allocations.
    """
    if torch_mod is None:
        import torch as torch_mod

    total_tokens = int(input_ids.numel())
    new_input_ids = torch_mod.empty_like(input_ids)
    device = input_ids.device

    if isinstance(extend_lens, torch_mod.Tensor):
        bs = int(extend_lens.numel())
        if bs == 0:
            assert total_tokens == 0
            return new_input_ids
        tail_src = tail_tokens[:bs].reshape(bs)
        if tail_src.dtype != input_ids.dtype or tail_src.device != device:
            tail_src = tail_src.to(dtype=input_ids.dtype, device=device)
        if bs == 1:
            if total_tokens > 1:
                new_input_ids[:-1].copy_(input_ids[1:])
            if total_tokens > 0:
                new_input_ids[-1:].copy_(tail_src)
            return new_input_ids
        if total_tokens > 1:
            new_input_ids[:-1].copy_(input_ids[1:])
        ext_dev = (
            extend_lens
            if extend_lens.device == device
            else extend_lens.to(device=device, non_blocking=True)
        )
        tail_pos = torch_mod.cumsum(ext_dev, dim=0, dtype=torch_mod.int64) - 1
        new_input_ids.index_copy_(0, tail_pos, tail_src)
        return new_input_ids

    pt = 0
    tail_pos_list: List[int] = []
    all_ones = True
    for extend_len in extend_lens:
        ext = int(extend_len)
        if ext < 0:
            raise ValueError(f"Negative extend_len {ext} in _draft_extend_for_prefill")
        pt += ext
        if ext != 1:
            all_ones = False
        tail_pos_list.append(pt - 1)
    assert pt == total_tokens, f"extend_lens sum {pt} != input_ids.numel() {total_tokens}"

    bs = len(tail_pos_list)
    if total_tokens == 0 or bs == 0:
        return new_input_ids

    tail_src = tail_tokens[:bs].reshape(bs)
    if tail_src.dtype != input_ids.dtype or tail_src.device != device:
        tail_src = tail_src.to(dtype=input_ids.dtype, device=device)

    if all_ones:
        new_input_ids.copy_(tail_src)
        return new_input_ids

    if total_tokens > 1:
        new_input_ids[:-1].copy_(input_ids[1:])

    if bs == 1:
        new_input_ids[-1:].copy_(tail_src)
        return new_input_ids

    use_pin = _resolve_pin_memory(device, torch_mod, pin_memory_fn)
    if _is_cpu_device(device):
        tail_pos = torch_mod.tensor(tail_pos_list, dtype=torch_mod.int64, device=device)
    else:
        tail_pos = torch_mod.tensor(
            tail_pos_list, dtype=torch_mod.int64, pin_memory=use_pin
        ).to(device=device, non_blocking=True)
    new_input_ids.index_copy_(0, tail_pos, tail_src)
    return new_input_ids


def install_eagle_fast_draft_extend() -> bool:
    """Install fast EAGLE-3 draft-extend CG replay & vectorized prefill rotation (PR #14 Parts A & B).

    Patches two SGLang 0.5.23 sites:
      1. ``sglang.srt.layers.attention.flashattention_backend.FlashAttentionBackend``:
         - ``_apply_cuda_graph_metadata`` (``DRAFT_EXTEND_V2`` branch): replaces the
           full-width ``max_context_len`` fallback slice with on-device
           ``build_trtllm_mha_page_table`` and reuses in-place precomputed uniform
           ``cu_seqlens_q``.
         - ``init_forward_metadata_in_graph``: invalidates the cached uniform step
           marker when in-graph ``DRAFT_EXTEND_V2`` metadata runs at capture time.
      2. ``sglang.srt.speculative.eagle_worker_v2.EagleDraftWorker._draft_extend_for_prefill``:
         - Replaces the per-request Python ``for`` loop (``2*B`` ops + ``B`` temp
           ``torch.cat`` allocs) with ``rotate_prefill_input_ids_vectorized`` (2 GPU ops).

    Idempotent per target class. Returns ``True`` if at least one hook is active,
    ``False`` if SGLang modules are unavailable.
    """
    patched_any = False

    sglang_pin_fn = None
    try:
        import sglang.srt.utils.common as sgl_common_mod

        sglang_pin_fn = getattr(sgl_common_mod, "is_pin_memory_available", None)
    except Exception:
        sglang_pin_fn = None

    # Part A: FlashAttentionBackend._apply_cuda_graph_metadata (DRAFT_EXTEND_V2)
    try:
        import sglang.srt.layers.attention.flashattention_backend as fa_mod
    except Exception:
        fa_mod = None

    if fa_mod is not None:
        FlashAttentionBackend = getattr(fa_mod, "FlashAttentionBackend", None)
        if FlashAttentionBackend is not None:
            if getattr(FlashAttentionBackend, _PATCH_ATTR_EAGLE_FAST_DE_FA3, False):
                patched_any = True
            else:
                orig_apply_cg = getattr(
                    FlashAttentionBackend, "_apply_cuda_graph_metadata", None
                )
                orig_in_graph = getattr(
                    FlashAttentionBackend, "init_forward_metadata_in_graph", None
                )
                if callable(orig_apply_cg):

                    def _patched_apply_cuda_graph_metadata(
                        self,
                        bs,
                        req_pool_indices,
                        seq_lens,
                        seq_lens_sum,
                        encoder_lens,
                        forward_mode,
                        spec_info,
                        seq_lens_cpu,
                        out_cache_loc=None,
                    ):
                        if forward_mode.is_draft_extend_v2():
                            build_fn = getattr(
                                fa_mod, "build_trtllm_mha_page_table", None
                            )
                            apply_fast_draft_extend_v2_metadata(
                                self,
                                bs=bs,
                                req_pool_indices=req_pool_indices,
                                seq_lens=seq_lens,
                                encoder_lens=encoder_lens,
                                spec_info=spec_info,
                                seq_lens_cpu=seq_lens_cpu,
                                out_cache_loc=out_cache_loc,
                                build_page_table_fn=build_fn,
                            )
                            return
                        return orig_apply_cg(
                            self,
                            bs=bs,
                            req_pool_indices=req_pool_indices,
                            seq_lens=seq_lens,
                            seq_lens_sum=seq_lens_sum,
                            encoder_lens=encoder_lens,
                            forward_mode=forward_mode,
                            spec_info=spec_info,
                            seq_lens_cpu=seq_lens_cpu,
                            out_cache_loc=out_cache_loc,
                        )

                    FlashAttentionBackend._apply_cuda_graph_metadata = (
                        _patched_apply_cuda_graph_metadata
                    )

                    if callable(orig_in_graph):

                        def _patched_init_forward_metadata_in_graph(
                            self, forward_batch
                        ):
                            if forward_batch.forward_mode.is_draft_extend_v2():
                                de_meta = getattr(self, "draft_extend_metadata", None)
                                if isinstance(de_meta, dict):
                                    de_meta["cu_seqlens_q_uniform_step"] = None
                            return orig_in_graph(self, forward_batch)

                        FlashAttentionBackend.init_forward_metadata_in_graph = (
                            _patched_init_forward_metadata_in_graph
                        )

                    setattr(
                        FlashAttentionBackend, _PATCH_ATTR_EAGLE_FAST_DE_FA3, True
                    )
                    patched_any = True

    # Part B: EagleDraftWorker._draft_extend_for_prefill
    try:
        import sglang.srt.speculative.eagle_worker_v2 as ew_mod
    except Exception:
        ew_mod = None

    if ew_mod is not None:
        EagleDraftWorker = getattr(ew_mod, "EagleDraftWorker", None)
        if EagleDraftWorker is not None:
            if getattr(EagleDraftWorker, _PATCH_ATTR_EAGLE_FAST_DE_WORKER, False):
                patched_any = True
            else:
                orig_draft_extend_prefill = getattr(
                    EagleDraftWorker, "_draft_extend_for_prefill", None
                )
                if callable(orig_draft_extend_prefill):

                    def _patched_draft_extend_for_prefill(
                        self,
                        batch,
                        target_hidden_states,
                        next_token_ids,
                        mm_input_embeds=None,
                    ):
                        import contextlib
                        import torch

                        if not batch.forward_mode.is_idle():
                            tail_tokens = ew_mod._eagle_prefill_tail_tokens(
                                batch, next_token_ids
                            )
                            pin_fn = getattr(
                                ew_mod, "is_pin_memory_available", sglang_pin_fn
                            )
                            batch.input_ids = rotate_prefill_input_ids_vectorized(
                                batch.input_ids,
                                batch.extend_lens,
                                tail_tokens,
                                pin_memory_fn=pin_fn,
                                torch_mod=torch,
                            )

                        batch.spec_info = ew_mod.EagleDraftExtendInput(
                            hidden_states=target_hidden_states,
                            num_tokens_per_req=1,
                            num_tokens_for_logprob_per_req=1,
                        )

                        capture_hidden_mode = (
                            ew_mod.CaptureHiddenMode.NULL
                            if self.speculative_algorithm.is_standalone()
                            else ew_mod.CaptureHiddenMode.LAST
                        )
                        forward_batch = ew_mod.ForwardBatch.init_new(
                            batch,
                            self.draft_runner,
                            capture_hidden_mode=capture_hidden_mode,
                            return_hidden_states_before_norm=False,
                        )
                        forward_batch.return_logprob = False
                        if mm_input_embeds is not None:
                            forward_batch.mm_input_embeds = mm_input_embeds

                        seed_from_extend = (
                            self.seed_dsa_topk_from_draft_extend
                            and not forward_batch.forward_mode.is_idle()
                        )
                        if seed_from_extend:
                            bs = forward_batch.batch_size
                            forward_batch.spec_info.dsa_seed_topk_capture = (
                                self._get_dsa_extend_topk_buf(bs)
                            )
                            forward_batch.spec_info.dsa_seed_topk_select = (
                                torch.cumsum(forward_batch.extend_seq_lens, dim=0) - 1
                            ).long()

                        canary_ctx = (
                            ew_mod.context_tuple(
                                c.with_ops_outside_graph(
                                    single_forward_indices=[0],
                                    maybe_inaccurate_forward_batch=forward_batch,
                                ),
                                c.with_active_single_forward_manager(0),
                            )
                            if (c := self.draft_runner.canary_manager) is not None
                            else contextlib.nullcontext()
                        )
                        with canary_ctx:
                            logits_output = self.draft_runner.forward(
                                forward_batch
                            ).logits_output
                        ew_mod.maybe_detect_nan(
                            logits_output.next_token_logits, "draft_extend_for_prefill"
                        )
                        ew_mod.maybe_detect_inf(
                            logits_output.next_token_logits, "draft_extend_for_prefill"
                        )

                        prefill_dsa_topk = None
                        if seed_from_extend:
                            prefill_dsa_topk = self.dsa_extend_topk_buf[:bs].clone()

                        use_rejection_sampling = (
                            ew_mod.get_spec().speculative_use_rejection_sampling
                        )
                        probs = ew_mod.renorm_draft_probs(
                            logits_output.next_token_logits,
                            batch.sampling_info,
                            use_rejection_sampling,
                        )
                        if use_rejection_sampling:
                            topk_p, topk_index = ew_mod.fast_sample(probs, num_samples=1)
                        else:
                            topk_p, topk_index = ew_mod.fast_topk(
                                probs, self.topk, dim=-1
                            )
                        return ew_mod.EagleDraftInput(
                            topk_p=topk_p,
                            topk_index=topk_index,
                            draft_probs=probs if use_rejection_sampling else None,
                            hidden_states=logits_output.hidden_states,
                            bonus_tokens=next_token_ids,
                            num_tokens_per_req=1,
                            num_tokens_for_logprob_per_req=1,
                            dsa_topk_indices=prefill_dsa_topk,
                        )

                    EagleDraftWorker._draft_extend_for_prefill = (
                        _patched_draft_extend_for_prefill
                    )
                    setattr(
                        EagleDraftWorker, _PATCH_ATTR_EAGLE_FAST_DE_WORKER, True
                    )
                    patched_any = True

    if patched_any:
        _INSTALLED_STATE["eagle_fast_draft_extend"] = True
    return patched_any


# ---------------------------------------------------------------------------
# Patch 9: Zero-Alloc Non-Greedy EAGLE-3 TARGET_VERIFY Sampling & Packed TP
#          Broadcast (PR #14 Part C: SGLANG_EAGLE_ZEROALLOC_SAMPLE=1)
# ---------------------------------------------------------------------------
# Note: ``sgl_kernel.tree_speculative_sampling_target_only`` mutates
# ``draft_probs`` in-place on candidate rejection and reads the full vocab
# slice during residual ``max(q - p, 0)`` sampling, so ``draft_probs`` MUST
# remain a fresh full-shape ``torch.zeros_like(target_probs)`` per step.


def can_div_logits_inplace(
    next_token_logits: Any,
    expanded_temperature: Any,
    batch: Any,
    simulate_acc_len: int = 0,
    torch_mod: Any = None,
) -> bool:
    """Return True iff ``next_token_logits.div_(expanded_temperature)`` is bit-exact and safe."""
    if torch_mod is None:
        import torch as torch_mod

    if getattr(batch, "return_logprob", False):
        return False
    if int(simulate_acc_len) > 0:
        return False
    if not next_token_logits.is_floating_point():
        return False
    if (
        torch_mod.promote_types(next_token_logits.dtype, expanded_temperature.dtype)
        != next_token_logits.dtype
    ):
        return False
    if any(s == 0 for s in next_token_logits.stride()):
        return False
    return True


def allocate_packed_verify_outputs(
    predict_shape: Sequence[int],
    bs: int,
    max_tree_depth: int,
    device: Any,
    torch_mod: Any = None,
) -> Tuple[Any, Any, Any, Any]:
    """Allocate ``(packed, predict, accept_index, num_correct_drafts)`` in ONE flat ``int32`` buffer.

    Every view is C-contiguous and strictly disjoint so a single
    ``tp_group.broadcast(packed, src=0)`` synchronizes all three tensors across
    TP ranks with zero extra copies or allocations.
    """
    if torch_mod is None:
        import torch as torch_mod

    predict_numel = int(math.prod(predict_shape)) if predict_shape else 0
    accept_numel = int(bs) * int(max_tree_depth)
    total_numel = predict_numel + accept_numel + int(bs)

    packed = torch_mod.empty((total_numel,), dtype=torch_mod.int32, device=device)
    predict = packed[:predict_numel]
    if predict_numel > 0:
        predict.zero_()
    accept_index = packed[predict_numel : predict_numel + accept_numel].view(
        int(bs), int(max_tree_depth)
    )
    if accept_numel > 0:
        accept_index.fill_(-1)
    num_correct_drafts = packed[predict_numel + accept_numel :]
    return packed, predict, accept_index, num_correct_drafts


def _make_zeroalloc_eagle_sample(eagle_mod: Any):
    def _resolve_dep(attr_name: str, mod_path: str, sym_name: Optional[str] = None):
        val = getattr(eagle_mod, attr_name, None)
        if val is not None:
            return val
        mod = __import__(mod_path, fromlist=[sym_name or attr_name])
        return getattr(mod, sym_name or attr_name)

    def _patched_eagle_sample(
        verify_input,
        batch,
        logits_output,
        grammar_mask=None,
    ):
        import torch
        import torch.nn.functional as F

        get_tp_group = _resolve_dep("get_tp_group", "sglang.srt.distributed")
        is_dp_attention_enabled = _resolve_dep(
            "is_dp_attention_enabled", "sglang.srt.layers.dp_attention"
        )
        apply_scaling_penalties = _resolve_dep(
            "apply_scaling_penalties",
            "sglang.srt.sampling.penaltylib.repetition_penalty",
        )
        SIMULATE_ACC_LEN = _resolve_dep(
            "SIMULATE_ACC_LEN", "sglang.srt.speculative.spec_utils"
        )
        SIMULATE_ACC_TOKEN_MODE = _resolve_dep(
            "SIMULATE_ACC_TOKEN_MODE", "sglang.srt.speculative.spec_utils"
        )
        generate_simulated_accept_index = _resolve_dep(
            "generate_simulated_accept_index", "sglang.srt.speculative.spec_utils"
        )
        maybe_detect_nan = _resolve_dep(
            "maybe_detect_nan", "sglang.srt.utils.async_probe"
        )
        sanitize_nan_logits = _resolve_dep(
            "sanitize_nan_logits", "sglang.srt.utils.async_probe"
        )

        device = batch.device
        if batch.forward_mode.is_idle():
            predict = torch.empty(0, dtype=torch.int32, device=device)
            num_correct_drafts = torch.empty(0, dtype=torch.int32, device=device)
            accept_index = torch.empty(0, dtype=torch.int32, device=device)
            return predict, num_correct_drafts, accept_index

        bs = len(batch.seq_lens)
        sampling_info = batch.sampling_info
        next_token_logits = logits_output.next_token_logits

        sanitize_nan_logits(next_token_logits, "verify: target model logits")

        if sampling_info.acc_additive_penalties is not None:
            next_token_logits.add_(
                torch.repeat_interleave(
                    sampling_info.acc_additive_penalties,
                    verify_input.draft_token_num,
                    dim=0,
                )
            )
        if sampling_info.acc_scaling_penalties is not None:
            apply_scaling_penalties(
                next_token_logits,
                torch.repeat_interleave(
                    sampling_info.acc_scaling_penalties,
                    verify_input.draft_token_num,
                    dim=0,
                ),
            )
        if sampling_info.logit_bias is not None:
            next_token_logits.add_(
                torch.repeat_interleave(
                    sampling_info.logit_bias,
                    verify_input.draft_token_num,
                    dim=0,
                )
            )

        if grammar_mask is not None:
            grammar_mask.apply(next_token_logits)

        candidates = verify_input.draft_token.reshape(bs, verify_input.draft_token_num)
        predict_shape = list(next_token_logits.shape)[:-1]
        packed, predict, accept_index, num_correct_drafts = (
            allocate_packed_verify_outputs(
                predict_shape,
                bs=bs,
                max_tree_depth=verify_input.max_tree_depth,
                device=device,
                torch_mod=torch,
            )
        )

        target_predict = None
        if (
            sampling_info.is_all_greedy
            or getattr(eagle_mod, "_is_cpu", False)
            or getattr(eagle_mod, "_is_npu", False)
            or getattr(eagle_mod, "_is_hip", False)
            or getattr(eagle_mod, "_is_xpu", False)
        ):
            target_predict = torch.argmax(next_token_logits, dim=-1)
            target_predict = target_predict.reshape(bs, verify_input.draft_token_num)
            predict, accept_index, num_correct_drafts = (
                eagle_mod.verify_tree_greedy_func(
                    predicts=predict,
                    accept_index=accept_index,
                    accept_token_num=num_correct_drafts,
                    candidates=candidates,
                    retrieve_index=verify_input.retrieve_index,
                    retrieve_next_token=verify_input.retrieve_next_token,
                    retrieve_next_sibling=verify_input.retrieve_next_sibling,
                    target_predict=target_predict,
                    topk=verify_input.tree_topk,
                )
            )
        else:
            top_k_renorm_prob = _resolve_dep("top_k_renorm_prob", "sgl_kernel")
            top_p_renorm_prob = _resolve_dep("top_p_renorm_prob", "sgl_kernel")
            tree_speculative_sampling_target_only = _resolve_dep(
                "tree_speculative_sampling_target_only", "sgl_kernel"
            )
            chain_speculative_sampling_triton = _resolve_dep(
                "chain_speculative_sampling_triton",
                "sglang.kernels.ops.speculative.reject_sampling",
            )

            spec_cfg = eagle_mod.get_spec()
            use_rejection_sampling = spec_cfg.speculative_use_rejection_sampling

            expanded_temperature = torch.repeat_interleave(
                sampling_info.temperatures, verify_input.draft_token_num, dim=0
            )
            if can_div_logits_inplace(
                next_token_logits,
                expanded_temperature,
                batch,
                simulate_acc_len=SIMULATE_ACC_LEN,
                torch_mod=torch,
            ):
                scaled_logits = next_token_logits.div_(expanded_temperature)
            else:
                scaled_logits = next_token_logits / expanded_temperature

            target_probs = F.softmax(scaled_logits, dim=-1)
            maybe_detect_nan(target_probs, "v2 verify: target_probs after softmax")
            if sampling_info.need_top_k_sampling:
                target_probs = top_k_renorm_prob(
                    target_probs,
                    torch.repeat_interleave(
                        sampling_info.top_ks, verify_input.draft_token_num, dim=0
                    ),
                )
                maybe_detect_nan(
                    target_probs, "v2 verify: target_probs after top_k_renorm"
                )
            if sampling_info.need_top_p_sampling:
                target_probs = top_p_renorm_prob(
                    target_probs,
                    torch.repeat_interleave(
                        sampling_info.top_ps, verify_input.draft_token_num, dim=0
                    ),
                )
                maybe_detect_nan(
                    target_probs, "v2 verify: target_probs after top_p_renorm"
                )
            target_probs = target_probs.reshape(bs, verify_input.draft_token_num, -1)
            draft_probs = (
                verify_input.draft_probs
                if use_rejection_sampling
                else torch.zeros_like(target_probs)
            )
            if use_rejection_sampling and (
                draft_probs is None or draft_probs.shape[-1] != target_probs.shape[-1]
            ):
                raise ValueError(
                    "Rejection sampling requires a target-vocab draft proposal "
                    "distribution; the current speculative algorithm/draft worker "
                    "does not produce one (draft_probs missing or vocab-mismatched)."
                )

            coins, coins_for_final_sampling = eagle_mod._verify_coins(
                sampling_info=sampling_info,
                seq_lens=batch.seq_lens,
                draft_token_num=verify_input.draft_token_num,
                candidates=candidates,
                device=device,
            )

            sampling_fn = (
                chain_speculative_sampling_triton
                if use_rejection_sampling
                else tree_speculative_sampling_target_only
            )
            sampling_fn(
                predicts=predict,
                accept_index=accept_index,
                accept_token_num=num_correct_drafts,
                candidates=candidates,
                retrive_index=verify_input.retrieve_index,
                retrive_next_token=verify_input.retrieve_next_token,
                retrive_next_sibling=verify_input.retrieve_next_sibling,
                uniform_samples=coins,
                uniform_samples_for_final_sampling=coins_for_final_sampling,
                target_probs=target_probs,
                draft_probs=draft_probs,
                threshold_single=spec_cfg.speculative_accept_threshold_single,
                threshold_acc=spec_cfg.speculative_accept_threshold_acc,
                deterministic=True,
            )

            tp_group = (
                eagle_mod.get_parallel().attn_tp_group
                if is_dp_attention_enabled()
                else get_tp_group()
            )
            if tp_group.world_size > 1:
                tp_group.broadcast(packed, src=0)

        if SIMULATE_ACC_LEN > 0:
            if SIMULATE_ACC_TOKEN_MODE not in ("fixed", "real-draft-token"):
                raise ValueError(
                    "Invalid SGLANG_SIMULATE_ACC_TOKEN_MODE "
                    f"{SIMULATE_ACC_TOKEN_MODE!r}; expected 'fixed' or "
                    "'real-draft-token'."
                )
            if SIMULATE_ACC_TOKEN_MODE == "real-draft-token":
                if verify_input.tree_topk != 1:
                    raise ValueError(
                        "SGLANG_SIMULATE_ACC_LEN with real draft tokens currently "
                        "requires speculative_eagle_topk=1."
                    )
                if target_predict is None:
                    target_predict = torch.argmax(next_token_logits, dim=-1).reshape(
                        bs, verify_input.draft_token_num
                    )
            accept_index = generate_simulated_accept_index(
                accept_index=accept_index,
                predict=predict,
                num_correct_drafts=num_correct_drafts,
                candidates=candidates,
                target_predict=target_predict,
                simulate_acc_len=SIMULATE_ACC_LEN,
                simulate_acc_token_mode=SIMULATE_ACC_TOKEN_MODE,
                bs=bs,
                spec_steps=verify_input.max_tree_depth - 1,
            )

        return predict, num_correct_drafts + 1, accept_index

    setattr(_patched_eagle_sample, _PATCH_ATTR_EAGLE_ZEROALLOC_SAMPLE, True)
    return _patched_eagle_sample


def install_eagle_zeroalloc_sample() -> bool:
    """Install zero-alloc non-greedy EAGLE-3 ``eagle_sample`` & packed TP broadcast (PR #14 Part C).

    Safe to combine with ``sglang_qwen38_fastpath`` (``SHARD_GREEDY_VERIFY=0/1``)
    in either installation order:
      - If installed BEFORE ``_patch_eagle_verify_sampler()``, the fastpath wrapper
        automatically captures this function as its fallback ``orig_eagle_sample``.
      - If installed AFTER ``_patch_eagle_verify_sampler()`` (detected via
        ``eagle_utils._fastpath_eagle_sample_patched``), patches ONLY the inner
        ``orig_eagle_sample`` closure cell without clobbering the sharded fastpath.

    Rebinds ``eagle_worker_common.eagle_sample`` and ``ngram_worker.eagle_sample``
    only if already imported in ``sys.modules`` (avoiding circular boot imports).
    Idempotent. Returns ``True`` if active, ``False`` if SGLang is unavailable.
    """
    try:
        import sglang.srt.speculative.eagle_utils as eagle_mod
    except Exception:
        return False

    cur_fn = getattr(eagle_mod, "eagle_sample", None)
    if not callable(cur_fn):
        return False

    if getattr(cur_fn, _PATCH_ATTR_EAGLE_ZEROALLOC_SAMPLE, False):
        _INSTALLED_STATE["eagle_zeroalloc_sample"] = True
        return True

    # Handle reverse install order: sglang_qwen38_fastpath already wrapped eagle_sample
    if getattr(eagle_mod, "_fastpath_eagle_sample_patched", False):
        freevars = getattr(getattr(cur_fn, "__code__", None), "co_freevars", ())
        closure = getattr(cur_fn, "__closure__", None) or ()
        for var_name, cell in zip(freevars, closure):
            if var_name == "orig_eagle_sample":
                inner = cell.cell_contents
                if getattr(inner, _PATCH_ATTR_EAGLE_ZEROALLOC_SAMPLE, False):
                    _INSTALLED_STATE["eagle_zeroalloc_sample"] = True
                    return True
                cell.cell_contents = _make_zeroalloc_eagle_sample(eagle_mod)
                _INSTALLED_STATE["eagle_zeroalloc_sample"] = True
                return True
        logger.warning(
            "[sglang_scheduler_patches] Skipping eagle_zeroalloc_sample overwrite: "
            "fastpath wrapper already active without orig_eagle_sample cell."
        )
        return False

    patched_fn = _make_zeroalloc_eagle_sample(eagle_mod)
    eagle_mod.eagle_sample = patched_fn

    for mod_name in (
        "sglang.srt.speculative.eagle_worker_common",
        "sglang.srt.speculative.ngram_worker",
    ):
        loaded = sys.modules.get(mod_name)
        if loaded is not None:
            existing = getattr(loaded, "eagle_sample", None)
            if existing is cur_fn and not getattr(
                existing, _PATCH_ATTR_EAGLE_ZEROALLOC_SAMPLE, False
            ):
                loaded.eagle_sample = patched_fn

    _INSTALLED_STATE["eagle_zeroalloc_sample"] = True
    return True


# ---------------------------------------------------------------------------
# Patch 10: Sync-Free GDN EXTEND Chunk Metadata & Autograd Bypass
#           (PR #15 Part A: SGLANG_GDN_SYNCFREE_CHUNK_META=1)
# ---------------------------------------------------------------------------


def _prepare_gdn_chunk_indices_and_offsets_from_seq_lens(
    seq_lens_cpu: Any,
    chunk_size: int,
    device: Any,
    indices_dtype: Any,
    *,
    pin_memory: bool = False,
) -> Tuple[Optional[Any], Optional[Any]]:
    """Precompute FLA ``chunk_indices`` & ``chunk_offsets`` on CPU with 1 async H2D.

    Produces outputs bit-exact and dtype-exact with upstream
    ``prepare_chunk_indices(cu_seqlens, chunk_size)`` (``[total_chunks, 2]``,
    ``cu_seqlens.dtype``) and ``prepare_chunk_offsets(cu_seqlens, chunk_size)``
    (``[bs + 1]``, ``torch.int64``), without any GPU-to-CPU ``.tolist()`` sync.

    Returns ``(None, None)`` when ``seq_lens_cpu`` is empty, contains any
    non-positive length, resides on a non-CPU device, or when the current CUDA
    stream is capturing a graph so callers fall back cleanly to upstream.
    """
    import torch

    if seq_lens_cpu is None or chunk_size <= 0:
        return None, None

    if isinstance(seq_lens_cpu, torch.Tensor):
        if seq_lens_cpu.device.type != "cpu":
            return None, None
        seq_lens = seq_lens_cpu.tolist()
    else:
        seq_lens = seq_lens_cpu

    if len(seq_lens) == 0:
        return None, None

    dev_type = getattr(device, "type", str(device))
    if dev_type == "cuda":
        is_capturing = getattr(torch.cuda, "is_current_stream_capturing", None)
        if is_capturing is not None and is_capturing():
            return None, None

    flat_idx: List[int] = []
    offsets: List[int] = [0]
    acc = 0
    for seq_id, raw_len in enumerate(seq_lens):
        seq_len = int(raw_len)
        if seq_len <= 0:
            return None, None
        n_chunks = (seq_len + chunk_size - 1) // chunk_size
        for chunk_id in range(n_chunks):
            flat_idx.append(seq_id)
            flat_idx.append(chunk_id)
        acc += n_chunks
        offsets.append(acc)

    packed = flat_idx + offsets
    use_pin = bool(pin_memory) and dev_type != "cpu"
    packed_cpu = torch.tensor(packed, dtype=indices_dtype, pin_memory=use_pin)
    packed_dev = (
        packed_cpu.to(device=device, non_blocking=True)
        if dev_type != "cpu"
        else packed_cpu
    )
    split_at = 2 * acc
    chunk_indices = packed_dev[:split_at].view(acc, 2)
    chunk_offsets = packed_dev[split_at:]
    if chunk_offsets.dtype != torch.int64:
        chunk_offsets = chunk_offsets.to(torch.int64)
    return chunk_indices, chunk_offsets


def install_gdn_syncfree_chunk_meta() -> bool:
    """Install sync-free GDN EXTEND chunk metadata & autograd bypass (PR #15 Part A).

    Eliminates the Layer-0 mid-forward ``cudaStreamSynchronize()`` inside
    ``fla.index.prepare_chunk_indices`` (``tolist()``), 48x redundant
    ``chunk_fwd_o`` / ``prepare_chunk_offsets`` lookups, and 48x autograd
    ``ChunkGatedDeltaRuleFunction.apply`` overhead under inference mode.

    Idempotent and safe when SGLang/FLA is unavailable. Composes cleanly with
    PR #12 (``install_mamba_syncfree_track_indices``) in either install order.
    """
    try:
        import torch
        import triton
        import sglang.kernels.ops.attention.fla.chunk as fla_chunk_mod
        import sglang.kernels.ops.attention.fla.chunk_delta_h as fla_chunk_h_mod
        import sglang.kernels.ops.attention.fla.chunk_o as fla_chunk_o_mod
        import sglang.kernels.ops.attention.fla.index as fla_index_mod
        import sglang.kernels.ops.attention.fla.utils as fla_utils_mod
        import sglang.srt.layers.attention.linear.gdn_backend as gdn_backend_mod
        import sglang.srt.layers.attention.linear.kernels.gdn_triton as gdn_triton_mod
    except Exception as exc:
        logger.debug("Skipping gdn_syncfree_chunk_meta patch: %s", exc)
        return False

    # 1. Expose CPU helper on fla.index
    if not getattr(fla_index_mod, _PATCH_ATTR_GDN_CHUNK_META_INDEX, False):
        fla_index_mod.prepare_chunk_indices_and_offsets_from_seq_lens = (
            _prepare_gdn_chunk_indices_and_offsets_from_seq_lens
        )
        setattr(fla_index_mod, _PATCH_ATTR_GDN_CHUNK_META_INDEX, True)

    # 2. Patch fla.chunk_o.chunk_fwd_o to accept precomputed chunk_indices
    orig_chunk_fwd_o = getattr(fla_chunk_o_mod, "chunk_fwd_o", None)
    if orig_chunk_fwd_o is not None and not getattr(
        orig_chunk_fwd_o, _PATCH_ATTR_GDN_CHUNK_META_O, False
    ):
        kernel_o = fla_chunk_o_mod.chunk_fwd_kernel_o
        prep_ci_o = fla_chunk_o_mod.prepare_chunk_indices

        def _syncfree_chunk_fwd_o(
            q: torch.Tensor,
            k: torch.Tensor,
            v: torch.Tensor,
            h: torch.Tensor,
            g: Optional[torch.Tensor] = None,
            scale: Optional[float] = None,
            cu_seqlens: Optional[torch.LongTensor] = None,
            chunk_size: int = 64,
            chunk_indices: Optional[torch.LongTensor] = None,
        ) -> torch.Tensor:
            if chunk_indices is None or cu_seqlens is None:
                return orig_chunk_fwd_o(
                    q=q,
                    k=k,
                    v=v,
                    h=h,
                    g=g,
                    scale=scale,
                    cu_seqlens=cu_seqlens,
                    chunk_size=chunk_size,
                )
            B, T, Hg, K, V = *q.shape, v.shape[-1]
            H = v.shape[-2]
            BT = min(chunk_size, max(16, triton.next_power_of_2(T)))
            if BT < chunk_size and T > BT:
                chunk_indices = prep_ci_o(cu_seqlens, BT)
            NT = len(chunk_indices)
            if scale is None:
                scale = k.shape[-1] ** -0.5
            o = torch.zeros_like(v)

            def grid(meta):
                return (triton.cdiv(V, meta["BV"]), NT, B * H)

            kernel_o[grid](
                q,
                k,
                v,
                h,
                g,
                o,
                cu_seqlens,
                chunk_indices,
                scale,
                T=T,
                H=H,
                Hg=Hg,
                K=K,
                V=V,
                BT=BT,
                BK=128,
                BV=64,
                USE_G=g is not None,
                IS_VARLEN=True,
                num_warps=4,
                num_stages=2,
            )
            return o

        setattr(_syncfree_chunk_fwd_o, _PATCH_ATTR_GDN_CHUNK_META_O, True)
        fla_chunk_o_mod.chunk_fwd_o = _syncfree_chunk_fwd_o

    # 3. Patch fla.chunk_delta_h.chunk_gated_delta_rule_fwd_h to accept chunk_offsets
    orig_fwd_h = getattr(fla_chunk_h_mod, "chunk_gated_delta_rule_fwd_h", None)
    if orig_fwd_h is not None and not getattr(
        orig_fwd_h, _PATCH_ATTR_GDN_CHUNK_META_H, False
    ):
        kernel_h = fla_chunk_h_mod.chunk_gated_delta_rule_fwd_kernel_h_blockdim64
        prep_ci_h = fla_chunk_h_mod.prepare_chunk_indices
        h_chunk_size = fla_chunk_h_mod.CHUNK_SIZE

        def _syncfree_chunk_gated_delta_rule_fwd_h(
            k: torch.Tensor,
            w: torch.Tensor,
            u: torch.Tensor,
            g: Optional[torch.Tensor] = None,
            gk: Optional[torch.Tensor] = None,
            initial_state: Optional[torch.Tensor] = None,
            initial_state_indices: Optional[torch.Tensor] = None,
            save_new_value: bool = True,
            cu_seqlens: Optional[torch.LongTensor] = None,
            chunk_indices: Optional[torch.LongTensor] = None,
            use_exp2: bool = False,
            chunk_offsets: Optional[torch.LongTensor] = None,
        ):
            if chunk_offsets is None or cu_seqlens is None:
                return orig_fwd_h(
                    k=k,
                    w=w,
                    u=u,
                    g=g,
                    gk=gk,
                    initial_state=initial_state,
                    initial_state_indices=initial_state_indices,
                    save_new_value=save_new_value,
                    cu_seqlens=cu_seqlens,
                    chunk_indices=chunk_indices,
                    use_exp2=use_exp2,
                )
            assert not (
                use_exp2 and g is not None
            ), "use_exp2 covers only the per-channel gk path; scalar g stays natural-exp"
            B, T, Hg, K, V = *k.shape, u.shape[-1]
            H = u.shape[-2]
            BT = h_chunk_size

            if chunk_indices is None:
                chunk_indices = prep_ci_h(cu_seqlens, h_chunk_size)
            N = len(cu_seqlens) - 1
            NT = len(chunk_indices)
            assert (
                K <= 256
            ), "current kernel does not support head dimension larger than 256."

            h = k.new_empty(B, NT, H, V, K)
            v_new = torch.empty_like(u) if save_new_value else None

            def grid(meta):
                return (triton.cdiv(V, meta["BV"]), N * H)

            kernel_h[grid](
                k=k,
                v=u,
                w=w,
                v_new=v_new,
                g=g,
                gk=gk,
                h=h,
                initial_state=initial_state,
                initial_state_indices=initial_state_indices,
                stride_init_state=(
                    initial_state.stride(0) if initial_state is not None else 0
                ),
                cu_seqlens=cu_seqlens,
                chunk_offsets=chunk_offsets,
                T=T,
                H=H,
                Hg=Hg,
                K=K,
                V=V,
                BT=BT,
                USE_G=g is not None,
                USE_GK=gk is not None,
                USE_INITIAL_STATE=initial_state is not None,
                INPLACE_UPDATE=True,
                SAVE_NEW_VALUE=v_new is not None,
                IS_VARLEN=True,
                NT_BUCKET=(0 if NT <= 32 else (1 if NT <= 128 else 2)),
                USE_EXP2=use_exp2,
            )
            return h, v_new

        setattr(_syncfree_chunk_gated_delta_rule_fwd_h, _PATCH_ATTR_GDN_CHUNK_META_H, True)
        fla_chunk_h_mod.chunk_gated_delta_rule_fwd_h = (
            _syncfree_chunk_gated_delta_rule_fwd_h
        )

    # 4. Patch fla.chunk (chunk_gated_delta_rule_fwd, Function, chunk_gated_delta_rule)
    is_intel_fla = bool(getattr(fla_chunk_mod, "is_intel", False))
    fla_chunk_mod.chunk_fwd_o = fla_chunk_o_mod.chunk_fwd_o
    if not is_intel_fla:
        fla_chunk_mod.chunk_gated_delta_rule_fwd_h = (
            fla_chunk_h_mod.chunk_gated_delta_rule_fwd_h
        )

    if not getattr(fla_chunk_mod, _PATCH_ATTR_GDN_CHUNK_META_CHUNK, False):
        chunk_size_const = fla_chunk_mod.CHUNK_SIZE
        suppress_level = getattr(fla_chunk_mod, "SUPPRESS_LEVEL", 0)
        custom_device_ctx = getattr(fla_utils_mod, "custom_device_ctx", None)
        input_guard_dec = getattr(fla_chunk_mod, "input_guard", None)
        autocast_fwd_dec = getattr(fla_chunk_mod, "autocast_custom_fwd", None)

        def _syncfree_chunk_gated_delta_rule_fwd(
            q: torch.Tensor,
            k: torch.Tensor,
            v: torch.Tensor,
            g: torch.Tensor,
            beta: torch.Tensor,
            scale: float,
            initial_state: torch.Tensor,
            initial_state_indices: torch.Tensor,
            cu_seqlens: Optional[torch.LongTensor] = None,
            chunk_indices: Optional[torch.LongTensor] = None,
            chunk_offsets: Optional[torch.LongTensor] = None,
        ):
            g = fla_chunk_mod.chunk_local_cumsum(
                g,
                chunk_size=chunk_size_const,
                cu_seqlens=cu_seqlens,
                chunk_indices=chunk_indices,
            )
            w, u, A = fla_chunk_mod.chunk_gated_delta_rule_fwd_intra(
                k=k,
                v=v,
                g=g,
                beta=beta,
                cu_seqlens=cu_seqlens,
                chunk_indices=chunk_indices,
            )
            fwd_h_kwargs: Dict[str, Any] = {}
            if chunk_offsets is not None and not is_intel_fla:
                fwd_h_kwargs["chunk_offsets"] = chunk_offsets
            h, v_new = fla_chunk_mod.chunk_gated_delta_rule_fwd_h(
                k=k,
                w=w,
                u=u,
                g=g,
                initial_state=initial_state,
                initial_state_indices=initial_state_indices,
                cu_seqlens=cu_seqlens,
                chunk_indices=chunk_indices,
                **fwd_h_kwargs,
            )
            o = fla_chunk_mod.chunk_fwd_o(
                q=q,
                k=k,
                v=v_new,
                h=h,
                g=g,
                scale=scale,
                cu_seqlens=cu_seqlens,
                chunk_indices=chunk_indices,
            )
            if suppress_level < 3:
                return g, o, A, None, h, None
            return g, o, A, w, h, v_new

        def _run_chunk_gdn_forward_body(
            q: torch.Tensor,
            k: torch.Tensor,
            v: torch.Tensor,
            g: torch.Tensor,
            beta: torch.Tensor,
            scale: float,
            initial_state: Optional[torch.Tensor],
            initial_state_indices: Optional[torch.Tensor],
            cu_seqlens: Optional[torch.LongTensor] = None,
            use_qk_l2norm_in_kernel: bool = False,
            chunk_indices: Optional[torch.LongTensor] = None,
            chunk_offsets: Optional[torch.LongTensor] = None,
        ):
            if use_qk_l2norm_in_kernel:
                q = fla_chunk_mod.l2norm_fwd(q)
                k = fla_chunk_mod.l2norm_fwd(k)
            if chunk_indices is None and cu_seqlens is not None:
                chunk_indices = fla_chunk_mod.prepare_chunk_indices(
                    cu_seqlens, chunk_size_const
                )
            _, o, _, _, h, _ = fla_chunk_mod.chunk_gated_delta_rule_fwd(
                q=q,
                k=k,
                v=v,
                g=g,
                beta=beta,
                scale=scale,
                initial_state=initial_state,
                initial_state_indices=initial_state_indices,
                cu_seqlens=cu_seqlens,
                chunk_indices=chunk_indices,
                chunk_offsets=chunk_offsets,
            )
            return o.to(q.dtype), h

        def _autograd_forward(
            ctx,
            q: torch.Tensor,
            k: torch.Tensor,
            v: torch.Tensor,
            g: torch.Tensor,
            beta: torch.Tensor,
            scale: float,
            initial_state: torch.Tensor,
            initial_state_indices: torch.Tensor,
            cu_seqlens: Optional[torch.LongTensor] = None,
            use_qk_l2norm_in_kernel: bool = False,
            chunk_indices: Optional[torch.LongTensor] = None,
            chunk_offsets: Optional[torch.LongTensor] = None,
        ):
            return _run_chunk_gdn_forward_body(
                q=q,
                k=k,
                v=v,
                g=g,
                beta=beta,
                scale=scale,
                initial_state=initial_state,
                initial_state_indices=initial_state_indices,
                cu_seqlens=cu_seqlens,
                use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
                chunk_indices=chunk_indices,
                chunk_offsets=chunk_offsets,
            )

        if autocast_fwd_dec is not None:
            _autograd_forward = autocast_fwd_dec(_autograd_forward)
        if input_guard_dec is not None:
            _autograd_forward = input_guard_dec(_autograd_forward)
        fla_chunk_mod.ChunkGatedDeltaRuleFunction.forward = staticmethod(
            _autograd_forward
        )
        fla_chunk_mod.chunk_gated_delta_rule_fwd = _syncfree_chunk_gated_delta_rule_fwd

        def _is_autocast_active(device_type: str) -> bool:
            checker = getattr(torch, "is_autocast_enabled", None)
            if checker is None:
                return False
            try:
                return bool(checker(device_type))
            except TypeError:
                return bool(checker())

        def _syncfree_chunk_gated_delta_rule(
            q: torch.Tensor,
            k: torch.Tensor,
            v: torch.Tensor,
            g: torch.Tensor,
            beta: torch.Tensor,
            scale: float = None,
            initial_state: torch.Tensor = None,
            initial_state_indices: torch.Tensor = None,
            cu_seqlens: Optional[torch.LongTensor] = None,
            head_first: bool = False,
            use_qk_l2norm_in_kernel: bool = False,
            chunk_indices: Optional[torch.LongTensor] = None,
            chunk_offsets: Optional[torch.LongTensor] = None,
        ):
            assert q.dtype == k.dtype == v.dtype
            assert (
                q.dtype != torch.float32
            ), "ChunkGatedDeltaRuleFunction does not support float32. Please use bfloat16."
            assert (
                len(beta.shape) == 3
            ), "beta must be of shape [B, T, H] if head_first=False, or [B, H, T] otherwise."

            if head_first:
                raise DeprecationWarning(
                    "head_first is deprecated and will be removed in a future version. "
                    "Please use head_first=False for now instead."
                )

            if cu_seqlens is not None:
                if q.shape[0] != 1:
                    raise ValueError(
                        f"The batch size is expected to be 1 rather than {q.shape[0]} when using `cu_seqlens`."
                        "Please flatten variable-length inputs before processing."
                    )
                if (
                    initial_state_indices is not None
                    and initial_state_indices.shape[0] != len(cu_seqlens) - 1
                ):
                    raise ValueError(
                        f"The number of initial states is expected to be equal to the number of input sequences, "
                        f"i.e., {len(cu_seqlens) - 1} rather than {initial_state_indices.shape[0]}."
                    )
            if scale is None:
                scale = k.shape[-1] ** -0.5

            if not torch.is_grad_enabled():
                # Fast inference path: bypass autograd Function.apply wrapper while
                # preserving exact @input_guard (contiguous + device context) and
                # @autocast_custom_fwd (disable autocast) invariants.
                q = q.contiguous()
                k = k.contiguous()
                v = v.contiguous()
                g = g.contiguous()
                beta = beta.contiguous()
                if initial_state is not None:
                    initial_state = initial_state.contiguous()
                if initial_state_indices is not None:
                    initial_state_indices = initial_state_indices.contiguous()
                if cu_seqlens is not None:
                    cu_seqlens = cu_seqlens.contiguous()
                if chunk_indices is not None:
                    chunk_indices = chunk_indices.contiguous()
                if chunk_offsets is not None:
                    chunk_offsets = chunk_offsets.contiguous()

                dev_type = q.device.type
                dev_ctx = (
                    custom_device_ctx(q.device.index)
                    if (
                        custom_device_ctx is not None
                        and dev_type != "cpu"
                        and q.device.index is not None
                    )
                    else contextlib.nullcontext()
                )
                amp_ctx = (
                    torch.amp.autocast(device_type=dev_type, enabled=False)
                    if _is_autocast_active(dev_type)
                    else contextlib.nullcontext()
                )
                with dev_ctx, amp_ctx:
                    o, h = _run_chunk_gdn_forward_body(
                        q=q,
                        k=k,
                        v=v,
                        g=g,
                        beta=beta,
                        scale=scale,
                        initial_state=initial_state,
                        initial_state_indices=initial_state_indices,
                        cu_seqlens=cu_seqlens,
                        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
                        chunk_indices=chunk_indices,
                        chunk_offsets=chunk_offsets,
                    )
            else:
                o, h = fla_chunk_mod.ChunkGatedDeltaRuleFunction.apply(
                    q,
                    k,
                    v,
                    g,
                    beta,
                    scale,
                    initial_state,
                    initial_state_indices,
                    cu_seqlens,
                    use_qk_l2norm_in_kernel,
                    chunk_indices,
                    chunk_offsets,
                )
            return o, None, h

        compiler_disable = getattr(getattr(torch, "compiler", None), "disable", None)
        if compiler_disable is not None:
            _syncfree_chunk_gated_delta_rule = compiler_disable(
                _syncfree_chunk_gated_delta_rule
            )
        fla_chunk_mod.chunk_gated_delta_rule = _syncfree_chunk_gated_delta_rule
        setattr(fla_chunk_mod, _PATCH_ATTR_GDN_CHUNK_META_CHUNK, True)

    # 5. Patch TritonGDNKernel.extend & rebind module-level chunk_gated_delta_rule
    is_cpu_fn = getattr(gdn_triton_mod, "is_cpu", lambda: False)
    is_npu_fn = getattr(gdn_triton_mod, "is_npu", lambda: False)
    if not is_cpu_fn() and not is_npu_fn():
        gdn_triton_mod.chunk_gated_delta_rule = fla_chunk_mod.chunk_gated_delta_rule

    triton_cls = getattr(gdn_triton_mod, "TritonGDNKernel", None)
    if triton_cls is not None and not getattr(
        triton_cls.extend, _PATCH_ATTR_GDN_CHUNK_META_TRITON, False
    ):
        orig_triton_extend = triton_cls.extend

        def _syncfree_triton_extend(
            self,
            q: torch.Tensor,
            k: torch.Tensor,
            v: torch.Tensor,
            g: torch.Tensor,
            beta: torch.Tensor,
            *,
            ssm_states: torch.Tensor,
            cache_indices: torch.Tensor,
            query_start_loc: torch.Tensor,
            **kwargs,
        ) -> tuple:
            if is_cpu_fn() or is_npu_fn():
                return orig_triton_extend(
                    self,
                    q,
                    k,
                    v,
                    g,
                    beta,
                    ssm_states=ssm_states,
                    cache_indices=cache_indices,
                    query_start_loc=query_start_loc,
                    **kwargs,
                )
            extra_chunk_args: Dict[str, Any] = {}
            chunk_indices = kwargs.get("chunk_indices")
            chunk_offsets = kwargs.get("chunk_offsets")
            if chunk_indices is not None:
                extra_chunk_args["chunk_indices"] = chunk_indices
            if chunk_offsets is not None:
                extra_chunk_args["chunk_offsets"] = chunk_offsets
            return gdn_triton_mod.chunk_gated_delta_rule(
                q=q,
                k=k,
                v=v,
                g=g,
                beta=beta,
                initial_state=ssm_states,
                cu_seqlens=query_start_loc,
                head_first=False,
                use_qk_l2norm_in_kernel=True,
                initial_state_indices=cache_indices,
                **extra_chunk_args,
            )

        setattr(_syncfree_triton_extend, _PATCH_ATTR_GDN_CHUNK_META_TRITON, True)
        triton_cls.extend = _syncfree_triton_extend

    # 6. Patch GDNAttnBackend & GDNKernelDispatcher to precompute & thread metadata
    gdn_backend_cls = getattr(gdn_backend_mod, "GDNAttnBackend", None)
    gdn_disp_cls = getattr(gdn_backend_mod, "GDNKernelDispatcher", None)
    if (
        gdn_backend_cls is not None
        and gdn_disp_cls is not None
        and not getattr(
            gdn_backend_cls.init_forward_metadata,
            _PATCH_ATTR_GDN_CHUNK_META_BACKEND,
            False,
        )
    ):
        orig_gdn_init = gdn_backend_cls.init_forward_metadata
        orig_gdn_forward_extend = gdn_backend_cls.forward_extend
        orig_disp_extend = gdn_disp_cls.extend
        backend_is_cpu = getattr(gdn_backend_mod, "is_cpu", lambda: False)
        backend_is_npu = getattr(gdn_backend_mod, "is_npu", lambda: False)
        fla_chunk_sz = getattr(
            gdn_backend_mod, "FLA_CHUNK_SIZE", getattr(fla_chunk_mod, "CHUNK_SIZE", 64)
        )
        try:
            from sglang.srt.utils.common import is_pin_memory_available as _pin_avail
        except Exception:
            _pin_avail = lambda: False  # noqa: E731

        def _syncfree_gdn_init_forward_metadata(self, forward_batch):
            orig_gdn_init(self, forward_batch)
            fm = self.forward_metadata
            fm.gdn_chunk_indices = None
            fm.gdn_chunk_offsets = None
            if backend_is_cpu() or backend_is_npu():
                return
            mode = getattr(forward_batch, "forward_mode", None)
            if (
                mode is None
                or not mode.is_extend()
                or mode.is_target_verify()
                or mode.is_draft_extend_v2()
            ):
                return
            ext_kernel = getattr(
                getattr(self, "kernel_dispatcher", None), "extend_kernel", None
            )
            if triton_cls is not None and not isinstance(ext_kernel, triton_cls):
                return
            qsl = getattr(fm, "query_start_loc", None)
            extend_seq_lens_cpu = getattr(forward_batch, "extend_seq_lens_cpu", None)
            if (
                qsl is None
                or extend_seq_lens_cpu is None
                or len(extend_seq_lens_cpu) != qsl.shape[0] - 1
            ):
                return
            ci, co = _prepare_gdn_chunk_indices_and_offsets_from_seq_lens(
                extend_seq_lens_cpu,
                fla_chunk_sz,
                device=qsl.device,
                indices_dtype=qsl.dtype,
                pin_memory=_pin_avail(),
            )
            fm.gdn_chunk_indices = ci
            fm.gdn_chunk_offsets = co

        def _syncfree_gdn_forward_extend(
            self, layer, forward_batch, mixed_qkv, a, b, **kwargs
        ):
            disp = getattr(self, "kernel_dispatcher", None)
            fm = getattr(self, "forward_metadata", None)
            if disp is not None and fm is not None:
                prev_meta = getattr(disp, "_pr15_chunk_meta", None)
                disp._pr15_chunk_meta = (
                    getattr(fm, "gdn_chunk_indices", None),
                    getattr(fm, "gdn_chunk_offsets", None),
                )
                try:
                    return orig_gdn_forward_extend(
                        self, layer, forward_batch, mixed_qkv, a, b, **kwargs
                    )
                finally:
                    disp._pr15_chunk_meta = prev_meta
            return orig_gdn_forward_extend(
                self, layer, forward_batch, mixed_qkv, a, b, **kwargs
            )

        def _syncfree_disp_extend(
            self,
            q,
            k,
            v,
            g,
            beta,
            *,
            ssm_states,
            cache_indices,
            query_start_loc,
            **kwargs,
        ):
            active_meta = getattr(self, "_pr15_chunk_meta", None)
            if active_meta is not None:
                ci, co = active_meta
                if "chunk_indices" not in kwargs and ci is not None:
                    kwargs["chunk_indices"] = ci
                if "chunk_offsets" not in kwargs and co is not None:
                    kwargs["chunk_offsets"] = co
            return orig_disp_extend(
                self,
                q,
                k,
                v,
                g,
                beta,
                ssm_states=ssm_states,
                cache_indices=cache_indices,
                query_start_loc=query_start_loc,
                **kwargs,
            )

        setattr(
            _syncfree_gdn_init_forward_metadata,
            _PATCH_ATTR_GDN_CHUNK_META_BACKEND,
            True,
        )
        setattr(
            _syncfree_gdn_forward_extend,
            _PATCH_ATTR_GDN_CHUNK_META_BACKEND,
            True,
        )
        setattr(_syncfree_disp_extend, _PATCH_ATTR_GDN_CHUNK_META_BACKEND, True)
        gdn_backend_cls.init_forward_metadata = _syncfree_gdn_init_forward_metadata
        gdn_backend_cls.forward_extend = _syncfree_gdn_forward_extend
        gdn_disp_cls.extend = _syncfree_disp_extend

    _INSTALLED_STATE["gdn_syncfree_chunk_meta"] = True
    return True


# ---------------------------------------------------------------------------
# Patch 11: Sync-Free Lazy Mamba Ping-Pong Track Mirror
#           (PR #15 Part B: SGLANG_MAMBA_LAZY_SYNCFREE_TRACK=1)
# ---------------------------------------------------------------------------


def _mamba_lazy_set_cpu_mirror_slot(req: Any, idx: int, value: Any) -> None:
    """Update ``req.mamba_ping_pong_track_buffer_cpu[idx]`` with zero GPU sync.

    Stores exact ``int`` values when ``value`` is a Python int or CPU tensor,
    and stores sentinel ``1`` (meaning occupied, i.e. ``!= -1``) when ``value``
    is a CUDA/non-CPU tensor (which always comes from ``mamba_allocator.alloc``
    with slot id >= 1) so no ``cudaStreamSynchronize()`` is ever issued.
    """
    cpu_buf = getattr(req, "mamba_ping_pong_track_buffer_cpu", None)
    if cpu_buf is None:
        return
    if hasattr(value, "item") and hasattr(value, "device"):
        dev_type = getattr(value.device, "type", str(value.device))
        cpu_buf[idx] = int(value.item()) if dev_type == "cpu" else 1
    else:
        cpu_buf[idx] = int(value)


def install_mamba_lazy_syncfree_track() -> bool:
    """Install sync-free CPU mirror for lazy Mamba ping-pong tracking (PR #15 Part B).

    Eliminates per-step GPU ``.item()`` ``cudaStreamSynchronize()`` calls in:
      - ``ScheduleBatch.mamba_lazy_prealloc_at_boundary``
      - ``ScheduleBatch.mamba_lazy_spec_prepare``
      - ``SchedulerBatchResultProcessor._mamba_lazy_spec_update``
      - ``SchedulerBatchResultProcessor.mamba_lazy_post_decode_at_boundary``

    Idempotent and safe when SGLang is unavailable. Falls back cleanly to
    ``.item()`` whenever ``req.mamba_ping_pong_track_buffer_cpu`` is ``None``.
    """
    try:
        import sglang.srt.managers.schedule_batch as sb_mod
        import sglang.srt.managers.scheduler_components.batch_result_processor as brp_mod
        import sglang.srt.mem_cache.memory_pool as mp_mod
    except Exception as exc:
        logger.debug("Skipping mamba_lazy_syncfree_track patch: %s", exc)
        return False

    pool_cls = getattr(mp_mod, "HybridReqToTokenPool", None)
    sb_cls = getattr(sb_mod, "ScheduleBatch", None)
    req_cls = getattr(sb_mod, "Req", None)
    brp_cls = getattr(brp_mod, "SchedulerBatchResultProcessor", None) or getattr(
        brp_mod, "BatchResultProcessor", None
    )
    if pool_cls is None or sb_cls is None or brp_cls is None:
        return False

    # 1. HybridReqToTokenPool: maintain req.mamba_ping_pong_track_buffer_cpu sync-free
    if not getattr(pool_cls._alloc_ping_pong_buffer, _PATCH_ATTR_MAMBA_LAZY_POOL, False):
        orig_alloc_pp = pool_cls._alloc_ping_pong_buffer
        orig_set_pp = pool_cls.set_mamba_ping_pong_slot
        orig_free_mamba = pool_cls.free_mamba_cache

        def _syncfree_alloc_ping_pong_buffer(self, req):
            orig_alloc_pp(self, req)
            buf = req.mamba_ping_pong_track_buffer
            buf_size = self.mamba_ping_pong_track_buffer_size
            n = 1 if self.enable_mamba_extra_buffer_lazy else buf_size
            dev = getattr(buf, "device", "cpu")
            dev_type = getattr(dev, "type", str(dev))
            if dev_type == "cpu":
                req.mamba_ping_pong_track_buffer_cpu = [
                    int(x) for x in buf[:n].tolist()
                ] + [-1] * (buf_size - n)
            else:
                req.mamba_ping_pong_track_buffer_cpu = [1] * n + [-1] * (buf_size - n)

        def _syncfree_set_mamba_ping_pong_slot(self, req, idx: int, value):
            _mamba_lazy_set_cpu_mirror_slot(req, idx, value)
            return orig_set_pp(self, req, idx, value)

        def _syncfree_free_mamba_cache(
            self, req, mamba_ping_pong_track_buffer_to_keep=None
        ):
            res = orig_free_mamba(
                self,
                req,
                mamba_ping_pong_track_buffer_to_keep=mamba_ping_pong_track_buffer_to_keep,
            )
            if self.enable_mamba_extra_buffer:
                req.mamba_ping_pong_track_buffer_cpu = None
            return res

        setattr(_syncfree_alloc_ping_pong_buffer, _PATCH_ATTR_MAMBA_LAZY_POOL, True)
        setattr(_syncfree_set_mamba_ping_pong_slot, _PATCH_ATTR_MAMBA_LAZY_POOL, True)
        setattr(_syncfree_free_mamba_cache, _PATCH_ATTR_MAMBA_LAZY_POOL, True)
        pool_cls._alloc_ping_pong_buffer = _syncfree_alloc_ping_pong_buffer
        pool_cls.set_mamba_ping_pong_slot = _syncfree_set_mamba_ping_pong_slot
        pool_cls.free_mamba_cache = _syncfree_free_mamba_cache

    # 2. ScheduleBatch & Req: read CPU mirror instead of GPU .item()
    if req_cls is not None and hasattr(req_cls, "reset_for_retract"):
        if not getattr(req_cls.reset_for_retract, _PATCH_ATTR_MAMBA_LAZY_SB, False):
            orig_reset_retract = req_cls.reset_for_retract

            def _syncfree_reset_for_retract(self):
                res = orig_reset_retract(self)
                self.mamba_ping_pong_track_buffer_cpu = None
                return res

            setattr(_syncfree_reset_for_retract, _PATCH_ATTR_MAMBA_LAZY_SB, True)
            req_cls.reset_for_retract = _syncfree_reset_for_retract

    if hasattr(sb_cls, "mamba_lazy_prealloc_at_boundary") and not getattr(
        sb_cls.mamba_lazy_prealloc_at_boundary, _PATCH_ATTR_MAMBA_LAZY_SB, False
    ):
        def _syncfree_mamba_lazy_prealloc_at_boundary(
            self, mamba_track_interval: int
        ):
            pool = self.req_to_token_pool
            envs_obj = sb_mod.envs
            for i, req in enumerate(self.reqs):
                buf = req.mamba_ping_pong_track_buffer
                assert buf is not None
                if self.seq_lens_cpu[i].item() % mamba_track_interval != 0:
                    continue
                other_idx = 1 - req.mamba_next_track_idx
                cpu_buf = getattr(req, "mamba_ping_pong_track_buffer_cpu", None)
                other_occupied = (
                    cpu_buf[other_idx] != -1
                    if cpu_buf is not None
                    else buf[other_idx].item() != -1
                )
                if other_occupied:
                    continue
                if envs_obj.SGLANG_TEST_MAMBA_LAZY_ALLOC_FAIL.get():
                    new_slot = None
                else:
                    new_slot = pool.mamba_allocator.alloc(1)
                if new_slot is not None:
                    pool.set_mamba_ping_pong_slot(req, other_idx, new_slot[0])
                    req.mamba_next_track_idx = other_idx

        setattr(
            _syncfree_mamba_lazy_prealloc_at_boundary, _PATCH_ATTR_MAMBA_LAZY_SB, True
        )
        sb_cls.mamba_lazy_prealloc_at_boundary = (
            _syncfree_mamba_lazy_prealloc_at_boundary
        )

    if hasattr(sb_cls, "mamba_lazy_spec_prepare") and not getattr(
        sb_cls.mamba_lazy_spec_prepare, _PATCH_ATTR_MAMBA_LAZY_SB, False
    ):
        def _syncfree_mamba_lazy_spec_prepare(
            self, mamba_track_interval: int, max_draft_tokens: int
        ):
            pool = self.req_to_token_pool
            envs_obj = sb_mod.envs
            in_window_fn = sb_mod.mamba_lazy_spec_in_window
            track_positions: List[int] = []
            for req in self.reqs:
                buf = req.mamba_ping_pong_track_buffer
                assert buf is not None
                if not in_window_fn(req, mamba_track_interval, max_draft_tokens):
                    track_positions.append(req.mamba_next_track_idx)
                    continue
                other_idx = 1 - req.mamba_next_track_idx
                cpu_buf = getattr(req, "mamba_ping_pong_track_buffer_cpu", None)
                has_pending = (
                    cpu_buf[other_idx] != -1
                    if cpu_buf is not None
                    else buf[other_idx].item() != -1
                )
                if not has_pending:
                    if envs_obj.SGLANG_TEST_MAMBA_LAZY_ALLOC_FAIL.get():
                        new_slot = None
                    else:
                        new_slot = pool.mamba_allocator.alloc(1)
                    if new_slot is not None:
                        pool.set_mamba_ping_pong_slot(req, other_idx, new_slot[0])
                        has_pending = True
                track_positions.append(
                    other_idx if has_pending else req.mamba_next_track_idx
                )
            self.mamba_lazy_spec_track_positions_cpu = track_positions

        setattr(_syncfree_mamba_lazy_spec_prepare, _PATCH_ATTR_MAMBA_LAZY_SB, True)
        sb_cls.mamba_lazy_spec_prepare = _syncfree_mamba_lazy_spec_prepare

    # 3. SchedulerBatchResultProcessor: read CPU mirror instead of GPU .item()
    if hasattr(brp_cls, "_mamba_lazy_spec_update") and not getattr(
        brp_cls._mamba_lazy_spec_update, _PATCH_ATTR_MAMBA_LAZY_BRP, False
    ):
        def _syncfree_mamba_lazy_spec_update(
            self, req, batch, i: int, crossed: bool, track_seqlen: int
        ) -> None:
            positions = batch.mamba_lazy_spec_track_positions_cpu
            planned_pos = (
                positions[i]
                if positions is not None and i < len(positions)
                else None
            )

            if req.finished():
                keep_written_by_this_step = (
                    crossed and planned_pos == req.mamba_next_track_idx
                )
                server_args = brp_mod.get_server_args()
                other_idx = 1 - req.mamba_next_track_idx
                cpu_buf = getattr(req, "mamba_ping_pong_track_buffer_cpu", None)
                other_is_empty = (
                    cpu_buf[other_idx] == -1
                    if cpu_buf is not None
                    else req.mamba_ping_pong_track_buffer[other_idx].item() == -1
                )
                keep_may_be_written_in_flight = (
                    other_is_empty
                    and brp_mod.mamba_lazy_spec_in_window(
                        req,
                        brp_mod.get_exec().mamba.mamba_track_interval,
                        server_args.max_speculative_num_draft_tokens,
                    )
                )
                if (
                    planned_pos is None
                    or keep_written_by_this_step
                    or keep_may_be_written_in_flight
                ):
                    req.mamba_lazy_is_insert = False
                return

            if not crossed or planned_pos is None:
                return
            if planned_pos != req.mamba_next_track_idx:
                pool = batch.req_to_token_pool
                keep_idx = req.mamba_next_track_idx
                keep_val = req.mamba_ping_pong_track_buffer[keep_idx]
                pool.mamba_allocator.free(keep_val.unsqueeze(0))
                pool.set_mamba_ping_pong_slot(req, keep_idx, -1)
                req.mamba_next_track_idx = planned_pos
            req.mamba_last_track_seqlen = track_seqlen

        setattr(_syncfree_mamba_lazy_spec_update, _PATCH_ATTR_MAMBA_LAZY_BRP, True)
        brp_cls._mamba_lazy_spec_update = _syncfree_mamba_lazy_spec_update

    if hasattr(brp_cls, "mamba_lazy_post_decode_at_boundary") and not getattr(
        brp_cls.mamba_lazy_post_decode_at_boundary, _PATCH_ATTR_MAMBA_LAZY_BRP, False
    ):
        def _syncfree_mamba_lazy_post_decode_at_boundary(self, req, batch):
            other_idx = 1 - req.mamba_next_track_idx
            cpu_buf = getattr(req, "mamba_ping_pong_track_buffer_cpu", None)
            other_val = (
                cpu_buf[other_idx]
                if cpu_buf is not None
                else req.mamba_ping_pong_track_buffer[other_idx].item()
            )
            if other_val != -1:
                pool = batch.req_to_token_pool
                pool.mamba_allocator.free(
                    req.mamba_ping_pong_track_buffer[other_idx].unsqueeze(0)
                )
                pool.set_mamba_ping_pong_slot(req, other_idx, -1)
            elif req.finished():
                req.mamba_lazy_is_insert = False

        setattr(
            _syncfree_mamba_lazy_post_decode_at_boundary,
            _PATCH_ATTR_MAMBA_LAZY_BRP,
            True,
        )
        brp_cls.mamba_lazy_post_decode_at_boundary = (
            _syncfree_mamba_lazy_post_decode_at_boundary
        )

    # 4. Optional: keep StreamingSession SessionSlot consistent across save/restore
    try:
        import sglang.srt.session.streaming_session as ss_mod

        slot_cls = getattr(ss_mod, "SessionSlot", None)
        if slot_cls is not None and not getattr(
            slot_cls.save_from_req, _PATCH_ATTR_MAMBA_LAZY_SESSION, False
        ):
            orig_save = slot_cls.save_from_req
            orig_restore = slot_cls.restore_to_req

            def _syncfree_save_from_req(self, req, is_first: bool):
                cpu_buf = getattr(req, "mamba_ping_pong_track_buffer_cpu", None)
                self.mamba_ping_pong_track_buffer_cpu = (
                    list(cpu_buf) if cpu_buf is not None else None
                )
                res = orig_save(self, req, is_first)
                req.mamba_ping_pong_track_buffer_cpu = None
                return res

            def _syncfree_restore_to_req(self, req):
                res = orig_restore(self, req)
                cpu_buf = getattr(self, "mamba_ping_pong_track_buffer_cpu", None)
                req.mamba_ping_pong_track_buffer_cpu = (
                    list(cpu_buf) if cpu_buf is not None else None
                )
                return res

            setattr(_syncfree_save_from_req, _PATCH_ATTR_MAMBA_LAZY_SESSION, True)
            setattr(_syncfree_restore_to_req, _PATCH_ATTR_MAMBA_LAZY_SESSION, True)
            slot_cls.save_from_req = _syncfree_save_from_req
            slot_cls.restore_to_req = _syncfree_restore_to_req
    except Exception:
        pass

    _INSTALLED_STATE["mamba_lazy_syncfree_track"] = True
    return True


# ---------------------------------------------------------------------------
# PR #16: Static topk==1 EAGLE chain fast-path + FA3 DRAFT_DECODE topk>1
#         fused page-table builder (SGLANG_EAGLE_STATIC_CHAIN_FASTPATH=1)
# ---------------------------------------------------------------------------

_TOPK1_CHAIN_MIN_CAP = 64
_TOPK1_STATIC_CHAIN_CACHE: Dict[Tuple[Any, int], "_Topk1StaticChainTables"] = {}


class _Topk1StaticChainTables:
    """Immutable per-(device, num_verify_tokens) constant tables for topk==1 chains.

    All tensors stored here are strictly read-only mathematical constants:
      - ``retrieve_index``: ``(bs_cap, D)`` int64, row ``b`` is ``[b*D .. b*D+D-1]``
      - ``retrieve_next_token``: ``(bs_cap, D)`` int64, every row ``[1, ..., D-1, -1]``
      - ``retrieve_next_sibling``: ``(bs_cap, D)`` int64, all ``-1``
      - ``qlen_tree_mask``: ``(bs_cap * D * D,)`` bool, repeated causal ``D x D`` tril
      - ``step_offsets``: ``(1, D)`` int64, ``[[0, 1, ..., D-1]]``
      - ``batch_offsets_dd``: ``(bs_cap,)`` int64, ``[0, D*D, 2*D*D, ...]``
      - ``upper_row_mult`` / ``upper_col_off``: ``(1, D*(D-1)//2)`` int64 for FULL_MASK
      - ``all_row_mult`` / ``all_col_off``: ``(1, D*D)`` int64 for unfilled FULL_MASK

    Because these tables are never mutated after creation (and capacity growth
    replaces the cache entry with a new object without touching older slices),
    returning ``[:bs]`` views is 100% overlap-schedule safe across in-flight steps.
    Dynamic outputs (``positions``, ``draft_tokens``, ``FULL_MASK`` ``tree_mask``)
    are freshly allocated per call and NEVER alias across steps.
    """

    __slots__ = (
        "bs_cap",
        "retrieve_index",
        "retrieve_next_token",
        "retrieve_next_sibling",
        "qlen_tree_mask",
        "step_offsets",
        "batch_offsets_dd",
        "upper_row_mult",
        "upper_col_off",
        "all_row_mult",
        "all_col_off",
    )

    def __init__(self, device: Any, num_verify_tokens: int, bs_cap: int, torch_mod: Any):
        d = int(num_verify_tokens)
        cap = max(int(bs_cap), 1)
        self.bs_cap = cap

        self.retrieve_index = torch_mod.arange(
            cap * d, dtype=torch_mod.long, device=device
        ).view(cap, d)

        if d > 1:
            next_row = list(range(1, d)) + [-1]
        else:
            next_row = [-1]
        self.retrieve_next_token = torch_mod.tensor(
            [next_row] * cap, dtype=torch_mod.long, device=device
        )
        self.retrieve_next_sibling = torch_mod.full(
            (cap, d), -1, dtype=torch_mod.long, device=device
        )

        tril_row = [c <= r for r in range(d) for c in range(d)]
        self.qlen_tree_mask = torch_mod.tensor(
            tril_row * cap, dtype=torch_mod.bool, device=device
        )
        self.step_offsets = torch_mod.arange(
            d, dtype=torch_mod.long, device=device
        ).view(1, d)
        self.batch_offsets_dd = (
            torch_mod.arange(cap, dtype=torch_mod.long, device=device) * (d * d)
        )

        upper_rm: List[int] = []
        upper_co: List[int] = []
        all_rm: List[int] = []
        all_co: List[int] = []
        for r in range(d):
            for c in range(d):
                all_rm.append(r + 1)
                all_co.append(r * d + c)
                if r < c:
                    upper_rm.append(r + 1)
                    upper_co.append(r * d + c)

        self.upper_row_mult = torch_mod.tensor(
            [upper_rm], dtype=torch_mod.long, device=device
        )
        self.upper_col_off = torch_mod.tensor(
            [upper_co], dtype=torch_mod.long, device=device
        )
        self.all_row_mult = torch_mod.tensor(
            [all_rm], dtype=torch_mod.long, device=device
        )
        self.all_col_off = torch_mod.tensor(
            [all_co], dtype=torch_mod.long, device=device
        )


def clear_topk1_static_chain_cache() -> None:
    """Clear the cached static ``topk == 1`` chain tables (primarily for tests)."""
    _TOPK1_STATIC_CHAIN_CACHE.clear()


def _get_topk1_static_chain_tables(
    device: Any,
    num_verify_tokens: int,
    min_bs: int,
    *,
    torch_mod: Any = None,
) -> _Topk1StaticChainTables:
    """Return cached immutable static chain tables with capacity >= ``min_bs``."""
    if torch_mod is None:
        import torch as torch_mod

    key = (device, int(num_verify_tokens))
    tables = _TOPK1_STATIC_CHAIN_CACHE.get(key)
    if tables is None or min_bs > tables.bs_cap:
        prev_cap = tables.bs_cap if tables is not None else _TOPK1_CHAIN_MIN_CAP
        new_cap = max(int(min_bs), _TOPK1_CHAIN_MIN_CAP)
        if tables is not None:
            new_cap = max(new_cap, prev_cap * 2)
        tables = _Topk1StaticChainTables(
            device=device,
            num_verify_tokens=num_verify_tokens,
            bs_cap=new_cap,
            torch_mod=torch_mod,
        )
        _TOPK1_STATIC_CHAIN_CACHE[key] = tables
    return tables


def _can_use_topk1_static_chain(
    bonus_tokens: Any,
    draft_tokens: Any,
    seq_lens: Any,
    topk: int,
    spec_steps: int,
    num_verify_tokens: int,
    tree_mask_mode: Any,
) -> bool:
    """Return True iff inputs guarantee a deterministic static topk==1 linear chain."""
    if topk != 1 or spec_steps < 0 or num_verify_tokens != spec_steps + 1:
        return False
    mode_val = int(tree_mask_mode)
    if mode_val not in (0, 1):  # 0 == FULL_MASK, 1 == QLEN_ONLY
        return False
    bs = int(seq_lens.numel())
    if getattr(bonus_tokens, "ndim", len(bonus_tokens.shape)) != 1:
        return False
    if getattr(draft_tokens, "ndim", len(draft_tokens.shape)) != 2:
        return False
    if bonus_tokens.shape[0] != bs or draft_tokens.shape[0] != bs:
        return False
    if draft_tokens.shape[1] != spec_steps:
        return False
    return True


def build_tree_topk1_static_chain(
    bonus_tokens: Any,
    draft_tokens: Any,
    seq_lens: Any,
    seq_lens_sum: int,
    num_verify_tokens: int,
    tree_mask_mode: Any,
    tree_mask_buf: Optional[Any] = None,
    fill_prefix_mask: bool = True,
    *,
    torch_mod: Any = None,
) -> Tuple[Any, Any, Any, Any, Any, Any]:
    """Zero-alloc static linear-chain replacement for ``build_tree_kernel_efficient``.

    Exact bit-for-bit parity with ``sgl_build_tree_kernel_efficient`` for
    ``topk == 1`` and ``num_verify_tokens == spec_steps + 1`` across both
    ``TreeMaskMode.QLEN_ONLY`` (1) and ``TreeMaskMode.FULL_MASK`` (0).
    """
    if torch_mod is None:
        import torch as torch_mod

    bs = int(seq_lens.numel())
    device = seq_lens.device
    d = int(num_verify_tokens)
    mode_val = int(tree_mask_mode)

    draft_tokens_flat = torch_mod.cat(
        (bonus_tokens.unsqueeze(1), draft_tokens), dim=1
    ).flatten()

    tables = _get_topk1_static_chain_tables(
        device, d, bs, torch_mod=torch_mod
    )
    retrieve_index = tables.retrieve_index[:bs]
    retrieve_next_token = tables.retrieve_next_token[:bs]
    retrieve_next_sibling = tables.retrieve_next_sibling[:bs]

    # Fresh per-call positions (single fused add+promotion to int64); zero overlap aliasing.
    positions = (seq_lens.reshape(bs, 1) + tables.step_offsets).reshape(-1)

    if mode_val == 1:  # TreeMaskMode.QLEN_ONLY
        n_cells = bs * d * d
        if tree_mask_buf is None or not fill_prefix_mask:
            tree_mask = tables.qlen_tree_mask[:n_cells]
            if tree_mask_buf is not None and tree_mask_buf.dtype != torch_mod.bool:
                tree_mask = tree_mask.to(tree_mask_buf.dtype)
        else:
            tree_mask = tree_mask_buf
            if n_cells > 0:
                src = tables.qlen_tree_mask[:n_cells]
                if tree_mask.dtype != torch_mod.bool:
                    src = src.to(tree_mask.dtype)
                tree_mask[:n_cells].copy_(src)
            if n_cells < int(tree_mask.numel()):
                tree_mask[n_cells:].fill_(True)
    elif mode_val == 0:  # TreeMaskMode.FULL_MASK
        if tree_mask_buf is not None:
            tree_mask = tree_mask_buf
            if fill_prefix_mask:
                tree_mask.fill_(True)
        else:
            mask_shape = (seq_lens_sum * d + d * d * bs,)
            tree_mask = (
                torch_mod.full(mask_shape, True, dtype=torch_mod.bool, device=device)
                if fill_prefix_mask
                else torch_mod.empty(mask_shape, dtype=torch_mod.bool, device=device)
            )

        if bs > 0:
            seq_lens_i64 = seq_lens.reshape(bs).to(torch_mod.long)
            prefix_sum = torch_mod.cumsum(seq_lens_i64, dim=0) - seq_lens_i64
            seq_tree_idx = tables.batch_offsets_dd[:bs] + prefix_sum * d
            if fill_prefix_mask:
                if int(tables.upper_row_mult.numel()) > 0:
                    false_idx = (
                        seq_tree_idx.unsqueeze(1)
                        + seq_lens_i64.unsqueeze(1) * tables.upper_row_mult
                        + tables.upper_col_off
                    ).reshape(-1)
                    tree_mask.index_fill_(0, false_idx, False)
            else:
                cell_idx = (
                    seq_tree_idx.unsqueeze(1)
                    + seq_lens_i64.unsqueeze(1) * tables.all_row_mult
                    + tables.all_col_off
                ).reshape(-1)
                vals = tables.qlen_tree_mask[: bs * d * d]
                if tree_mask.dtype != torch_mod.bool:
                    vals = vals.to(tree_mask.dtype)
                tree_mask[cell_idx] = vals
    else:
        raise NotImplementedError(f"Invalid tree mask: {tree_mask_mode=}")

    return (
        tree_mask,
        positions,
        retrieve_index,
        retrieve_next_token,
        retrieve_next_sibling,
        draft_tokens_flat,
    )


def apply_fast_draft_decode_topk_metadata(
    backend: Any,
    *,
    bs: int,
    req_pool_indices: Any,
    seq_lens: Any,
    encoder_lens: Any,
    seq_lens_cpu: Any,
    out_cache_loc: Any = None,
    build_page_table_fn: Optional[Any] = None,
    draft_decode_set_expand_fn: Optional[Any] = None,
    assert_buffer_fits_fn: Optional[Any] = None,
    torch_mod: Any = None,
) -> Tuple[Any, Any]:
    """Fast FA3 ``DRAFT_DECODE`` (``topk > 1``) CG replay metadata helper (PR #16 Part B).

    Replaces the full-width ``max_context_len`` ``req_to_token`` gather + floor-div
    + copy with on-device ``build_trtllm_mha_page_table(...)`` sliced to
    ``min(metadata.page_table.shape[1], max_num_pages)`` (zero temp allocations,
    touches only active ``cache_seqlens`` pages, preserves CG ``data_ptr()`` and
    row stride), cleanly falling back when ``UnifiedSWAKVPool`` lacks
    ``full_to_swa_index_mapping`` or ``4096 % page_size != 0``.
    """
    if torch_mod is None:
        import torch as torch_mod

    seq_lens = seq_lens[:bs]
    seq_lens_cpu = seq_lens_cpu[:bs] if seq_lens_cpu is not None else None
    req_pool_indices = req_pool_indices[:bs]

    if backend.use_sliding_window_kv_pool and out_cache_loc is not None:
        n = out_cache_loc.shape[0]
        backend.swa_out_cache_loc_buf[n:].zero_()
        backend.swa_out_cache_loc_buf[:n].copy_(
            backend.token_to_kv_pool.translate_loc_from_full_to_swa(out_cache_loc)
        )

    # 1. Prefix metadata
    metadata = backend.draft_decode_metadata_topk_normal[bs]
    last_page_lens = None
    if backend.page_size > 1:
        last_page_lens = seq_lens % backend.page_size
        seq_lens = seq_lens - last_page_lens
    metadata.cache_seqlens_int32.copy_(seq_lens)

    metadata.max_seq_len_k = (
        int(seq_lens_cpu.max().item())
        if seq_lens_cpu is not None
        else backend.max_context_len
    )

    has_swa = bool(
        backend.use_sliding_window_kv_pool and metadata.swa_page_table is not None
    )
    if has_swa:
        in_graph_fn = getattr(backend, "_in_graph_full_to_swa_index_mapping", None)
        full_to_swa = (
            in_graph_fn()
            if callable(in_graph_fn)
            else getattr(backend.token_to_kv_pool, "full_to_swa_index_mapping", None)
        )
    else:
        full_to_swa = None

    can_use_triton_page_table = (
        callable(build_page_table_fn)
        and (not has_swa or full_to_swa is not None)
        and (_TRTLLM_MHA_KV_INDEX_BLOCK_TOKENS % backend.page_size == 0)
    )
    if can_use_triton_page_table:
        max_num_pages = getattr(
            backend,
            "max_num_pages",
            (backend.max_context_len + backend.page_size - 1) // backend.page_size,
        )
        pt_width = min(int(metadata.page_table.shape[1]), int(max_num_pages))
        swa_pt_view = metadata.swa_page_table[:, :pt_width] if has_swa else None
        build_page_table_fn(
            req_to_token=backend.req_to_token,
            req_pool_indices=req_pool_indices,
            cache_seqlens=metadata.cache_seqlens_int32,
            page_table=metadata.page_table[:, :pt_width],
            page_size=backend.page_size,
            swa_page_table=swa_pt_view,
            full_to_swa=full_to_swa,
        )
    else:
        max_seq_pages = (
            metadata.max_seq_len_k + backend.page_size - 1
        ) // backend.page_size
        strided_indices = backend.decode_cuda_graph_metadata["strided_indices"][
            :max_seq_pages
        ]
        page_indices = backend.req_to_token[
            req_pool_indices[:, None],
            strided_indices[None, :],
        ]
        if has_swa:
            swa_page_indices = backend.token_to_kv_pool.translate_loc_from_full_to_swa(
                page_indices
            )
            metadata.swa_page_table[:, :max_seq_pages].copy_(
                swa_page_indices // backend.page_size
            )
        metadata.page_table[:, :max_seq_pages].copy_(
            page_indices // backend.page_size
        )

    # 2. Expand metadata for draft tokens
    metadata_expand = backend.draft_decode_metadata_topk_expand[bs]
    decode_length = backend.speculative_step_id + 1
    cache_loc = out_cache_loc.view(-1, backend.speculative_num_steps)
    if backend.page_size > 1:
        cache_loc = cache_loc[:, :decode_length]
        if callable(assert_buffer_fits_fn):
            assert_buffer_fits_fn(
                cache_loc.shape[1],
                metadata_expand.page_table.shape[1],
                "draft expand page_table (width decode_length + 1)",
            )
        if callable(draft_decode_set_expand_fn):
            draft_decode_set_expand_fn(
                cache_seqlens_int32=metadata_expand.cache_seqlens_int32,
                page_table=metadata_expand.page_table,
                last_page_lens=last_page_lens,
                decode_length=decode_length,
                cache_loc=cache_loc,
                topk=backend.topk,
                page_size=backend.page_size,
            )
    else:
        num_seqs = cache_loc.shape[0]
        metadata_expand.page_table[:num_seqs, :decode_length].copy_(
            cache_loc[:, :decode_length]
        )

    if encoder_lens is not None:
        metadata.encoder_max_seq_len_k = int(encoder_lens.max().item())
        metadata.encoder_lens_int32[:bs].copy_(encoder_lens[:bs].to(torch_mod.int32))
        metadata.encoder_cu_seqlens_k[1 : bs + 1].copy_(
            torch_mod.cumsum(
                metadata.encoder_lens_int32[:bs], dim=0, dtype=torch_mod.int32
            )
        )
        metadata.encoder_page_table[:bs, : metadata.encoder_max_seq_len_k].copy_(
            backend.req_to_token[req_pool_indices, : metadata.encoder_max_seq_len_k]
        )
        text_max = metadata.max_seq_len_k
        arange_text = torch_mod.arange(text_max, device=req_pool_indices.device)
        text_col = encoder_lens[:bs].long().unsqueeze(1) + arange_text.unsqueeze(0)
        text_row = req_pool_indices.unsqueeze(1).expand(-1, text_max)
        metadata.page_table[:bs, :text_max].copy_(
            backend.req_to_token[text_row, text_col]
        )

    backend.forward_metadata = metadata
    backend.forward_metadata_spec_decode_expand = metadata_expand
    return metadata, metadata_expand


def install_eagle_static_chain_fastpath() -> bool:
    """Install PR #16 static ``topk == 1`` chain fast-path & FA3 ``DRAFT_DECODE`` PT builder.

    Patches three SGLang 0.5.23 sites:
      1. ``sglang.srt.speculative.eagle_utils.build_tree_kernel_efficient``
         (and rebinds module-level imports in ``eagle_worker_common`` and
         already-imported ``frozen_kv_mtp_worker_v2``).
      2. ``sglang.srt.speculative.eagle_worker_common.build_eagle_verify_input``
         (skips passing ``verify_mask.buffer`` when ``topk == 1`` and unread
         ``QLEN_ONLY``, rebinding ``eagle_worker_v2`` / ``multi_layer_eagle_worker_v2``
         if already imported).
      3. ``sglang.srt.layers.attention.flashattention_backend.FlashAttentionBackend._apply_cuda_graph_metadata``
         (``DRAFT_DECODE`` ``topk > 1`` branch: replaces full-width gather/div/copy
         with on-device ``build_trtllm_mha_page_table``). Composes cleanly with
         PR #14's ``install_eagle_fast_draft_extend()`` in either install order.

    Idempotent and returns ``False`` without raising if SGLang modules are absent.
    """
    patched_any = False

    # Part A1: eagle_utils.build_tree_kernel_efficient
    wrapped_build_tree = None
    try:
        import sglang.srt.speculative.eagle_utils as eu_mod
    except Exception:
        eu_mod = None

    if eu_mod is not None:
        orig_build_tree = getattr(eu_mod, "build_tree_kernel_efficient", None)
        if callable(orig_build_tree):
            if getattr(orig_build_tree, _PATCH_ATTR_EAGLE_STATIC_CHAIN_UTILS, False):
                wrapped_build_tree = orig_build_tree
                patched_any = True
            else:

                def _static_chain_build_tree_kernel_efficient(
                    bonus_tokens,
                    parent_list,
                    top_scores_index,
                    draft_tokens,
                    seq_lens,
                    seq_lens_sum,
                    topk,
                    spec_steps,
                    num_verify_tokens,
                    tree_mask_mode=None,
                    tree_mask_buf=None,
                    fill_prefix_mask=True,
                ):
                    if tree_mask_mode is None:
                        tree_mask_mode = eu_mod.TreeMaskMode.FULL_MASK
                    if _can_use_topk1_static_chain(
                        bonus_tokens=bonus_tokens,
                        draft_tokens=draft_tokens,
                        seq_lens=seq_lens,
                        topk=topk,
                        spec_steps=spec_steps,
                        num_verify_tokens=num_verify_tokens,
                        tree_mask_mode=tree_mask_mode,
                    ):
                        return build_tree_topk1_static_chain(
                            bonus_tokens=bonus_tokens,
                            draft_tokens=draft_tokens,
                            seq_lens=seq_lens,
                            seq_lens_sum=seq_lens_sum,
                            num_verify_tokens=num_verify_tokens,
                            tree_mask_mode=tree_mask_mode,
                            tree_mask_buf=tree_mask_buf,
                            fill_prefix_mask=fill_prefix_mask,
                        )
                    return orig_build_tree(
                        bonus_tokens,
                        parent_list,
                        top_scores_index,
                        draft_tokens,
                        seq_lens,
                        seq_lens_sum,
                        topk,
                        spec_steps,
                        num_verify_tokens,
                        tree_mask_mode,
                        tree_mask_buf,
                        fill_prefix_mask=fill_prefix_mask,
                    )

                setattr(
                    _static_chain_build_tree_kernel_efficient,
                    _PATCH_ATTR_EAGLE_STATIC_CHAIN_UTILS,
                    True,
                )
                eu_mod.build_tree_kernel_efficient = (
                    _static_chain_build_tree_kernel_efficient
                )
                wrapped_build_tree = _static_chain_build_tree_kernel_efficient
                patched_any = True

    # Part A2: eagle_worker_common.build_eagle_verify_input (+ module-global rebinds)
    try:
        import sglang.srt.speculative.eagle_worker_common as ewc_mod
    except Exception:
        ewc_mod = None

    if ewc_mod is not None:
        if wrapped_build_tree is not None and hasattr(
            ewc_mod, "build_tree_kernel_efficient"
        ):
            ewc_mod.build_tree_kernel_efficient = wrapped_build_tree

        orig_build_verify = getattr(ewc_mod, "build_eagle_verify_input", None)
        if callable(orig_build_verify):
            if getattr(orig_build_verify, _PATCH_ATTR_EAGLE_STATIC_CHAIN_COMMON, False):
                wrapped_build_verify = orig_build_verify
                patched_any = True
            else:

                def _static_chain_build_eagle_verify_input(
                    batch,
                    draft_input,
                    parent_list,
                    top_scores_index,
                    draft_tokens,
                    draft_probs,
                    *,
                    target_worker,
                    topk,
                    num_steps,
                    num_draft_tokens,
                    tree_mask_mode,
                    device,
                ):
                    if batch.forward_mode.is_idle():
                        return ewc_mod.EagleVerifyInput.create_idle_input(
                            topk,
                            num_steps,
                            num_draft_tokens,
                            device,
                        )

                    bs = batch.seq_lens.shape[0]
                    target_attn_backend = target_worker.model_runner.attn_backend
                    verify_mask = target_attn_backend.verify_mask
                    if verify_mask is None:
                        tree_mask_buf, mask_mode, fill_mask = (
                            None,
                            tree_mask_mode,
                            True,
                        )
                    else:
                        mask_mode, fill_mask = verify_mask.mode, verify_mask.is_read
                        if (
                            topk == 1
                            and num_draft_tokens == num_steps + 1
                            and int(mask_mode) == 1  # TreeMaskMode.QLEN_ONLY
                            and not fill_mask
                        ):
                            tree_mask_buf = None
                        else:
                            tree_mask_buf = (
                                verify_mask.buffer if verify_mask.fits(bs) else None
                            )

                    seq_lens_sum = batch.seq_lens_sum
                    if seq_lens_sum is None:
                        if (
                            tree_mask_buf is not None
                            or int(mask_mode) == 1  # TreeMaskMode.QLEN_ONLY
                        ):
                            seq_lens_sum = 0
                        else:
                            seq_lens_sum = bs * target_attn_backend.max_context_len

                    build_fn = getattr(
                        ewc_mod, "build_tree_kernel_efficient", wrapped_build_tree
                    )
                    (
                        tree_mask,
                        position,
                        retrieve_index,
                        retrieve_next_token,
                        retrieve_next_sibling,
                        draft_tokens_out,
                    ) = build_fn(
                        draft_input.bonus_tokens,
                        parent_list,
                        top_scores_index,
                        draft_tokens,
                        batch.seq_lens,
                        seq_lens_sum,
                        topk,
                        num_steps,
                        num_draft_tokens,
                        mask_mode,
                        tree_mask_buf,
                        fill_prefix_mask=fill_mask,
                    )

                    return ewc_mod.EagleVerifyInput(
                        draft_token=draft_tokens_out,
                        custom_mask=tree_mask,
                        positions=position,
                        retrieve_index=retrieve_index,
                        retrieve_next_token=retrieve_next_token,
                        retrieve_next_sibling=retrieve_next_sibling,
                        retrieve_cum_len=None,
                        spec_steps=num_steps,
                        topk=topk,
                        draft_token_num=num_draft_tokens,
                        capture_hidden_mode=None,
                        seq_lens_sum=None,
                        seq_lens_cpu=None,
                        draft_probs=draft_probs,
                    )

                setattr(
                    _static_chain_build_eagle_verify_input,
                    _PATCH_ATTR_EAGLE_STATIC_CHAIN_COMMON,
                    True,
                )
                ewc_mod.build_eagle_verify_input = (
                    _static_chain_build_eagle_verify_input
                )
                wrapped_build_verify = _static_chain_build_eagle_verify_input
                patched_any = True

            # Rebind callers that already imported build_eagle_verify_input by value.
            for mod_name in (
                "sglang.srt.speculative.eagle_worker_v2",
                "sglang.srt.speculative.multi_layer_eagle_worker_v2",
            ):
                m = sys.modules.get(mod_name)
                if m is not None and hasattr(m, "build_eagle_verify_input"):
                    setattr(m, "build_eagle_verify_input", wrapped_build_verify)

    if wrapped_build_tree is not None:
        frozen_mod = sys.modules.get("sglang.srt.speculative.frozen_kv_mtp_worker_v2")
        if frozen_mod is not None and hasattr(
            frozen_mod, "build_tree_kernel_efficient"
        ):
            frozen_mod.build_tree_kernel_efficient = wrapped_build_tree

    # Part B: FlashAttentionBackend._apply_cuda_graph_metadata (DRAFT_DECODE topk>1)
    try:
        import sglang.srt.layers.attention.flashattention_backend as fa_mod
    except Exception:
        fa_mod = None

    if fa_mod is not None:
        FlashAttentionBackend = getattr(fa_mod, "FlashAttentionBackend", None)
        if FlashAttentionBackend is not None:
            if getattr(FlashAttentionBackend, _PATCH_ATTR_EAGLE_STATIC_CHAIN_FA3, False):
                patched_any = True
            else:
                orig_apply_cg = getattr(
                    FlashAttentionBackend, "_apply_cuda_graph_metadata", None
                )
                if callable(orig_apply_cg):

                    def _patched_apply_cg_draft_decode_pt(
                        self,
                        bs,
                        req_pool_indices,
                        seq_lens,
                        seq_lens_sum,
                        encoder_lens,
                        forward_mode,
                        spec_info,
                        seq_lens_cpu,
                        out_cache_loc=None,
                    ):
                        if (
                            forward_mode.is_decode_or_idle()
                            and spec_info is not None
                            and self.topk > 1
                        ):
                            build_fn = getattr(
                                fa_mod, "build_trtllm_mha_page_table", None
                            )
                            expand_fn = getattr(
                                fa_mod, "draft_decode_set_expand_metadata", None
                            )
                            assert_fits_fn = getattr(
                                fa_mod, "assert_buffer_fits", None
                            )
                            apply_fast_draft_decode_topk_metadata(
                                self,
                                bs=bs,
                                req_pool_indices=req_pool_indices,
                                seq_lens=seq_lens,
                                encoder_lens=encoder_lens,
                                seq_lens_cpu=seq_lens_cpu,
                                out_cache_loc=out_cache_loc,
                                build_page_table_fn=build_fn,
                                draft_decode_set_expand_fn=expand_fn,
                                assert_buffer_fits_fn=assert_fits_fn,
                            )
                            return
                        return orig_apply_cg(
                            self,
                            bs=bs,
                            req_pool_indices=req_pool_indices,
                            seq_lens=seq_lens,
                            seq_lens_sum=seq_lens_sum,
                            encoder_lens=encoder_lens,
                            forward_mode=forward_mode,
                            spec_info=spec_info,
                            seq_lens_cpu=seq_lens_cpu,
                            out_cache_loc=out_cache_loc,
                        )

                    FlashAttentionBackend._apply_cuda_graph_metadata = (
                        _patched_apply_cg_draft_decode_pt
                    )
                    setattr(
                        FlashAttentionBackend, _PATCH_ATTR_EAGLE_STATIC_CHAIN_FA3, True
                    )
                    patched_any = True

    if patched_any:
        _INSTALLED_STATE["eagle_static_chain_fastpath"] = True
    return patched_any


# ---------------------------------------------------------------------------
# Patch 13: Breakable PCG Full-Attn & GDN Extend [:raw_num_tokens] Slice
#           (PR #9: SGLANG_PCG_GDN_SLICE_EXTEND=1)
# ---------------------------------------------------------------------------


def install_pcg_gdn_slice_extend() -> bool:
    """Slice padded breakable-PCG full-attention and GDN extend inputs to real tokens.

    Under non-DP breakable Prefill CUDA Graph replay:
    1. ``forward_batch.num_token_non_padded_cpu`` can be ``None`` while
       ``context.raw_num_tokens < bucket``. Without a fallback,
       ``radix_attention._unified_attention_with_output_impl`` (and
       ``attention_with_output_extra_kwargs``) slices with ``[:None]``, passing
       full bucket-padded ``q/k/v``, padded ``_attn_output``, and zero-padded
       ``out_cache_loc`` (``[raw:bkt] == 0``) into ``set_kv_buffer`` and FA3.
       Wraps ``radix_attention._unified_attention_with_output_impl``,
       ``radix_attention.attention_with_output_extra_kwargs`` (+ its
       ``breakable_*`` wrapper), and ``PrefillCudaGraphRunner.load_batch`` so
       ``num_token_non_padded_cpu`` falls back to ``context.raw_num_tokens`` /
       ``self.raw_num_tokens`` when ``None``.
    2. In ``GDNAttnBackend.forward_extend``, ``mixed_qkv``, ``a``, and ``b``
       arrive padded to ``bkt > ext`` while ``forward_batch.extend_num_tokens == ext``.
       Slices ``mixed_qkv[:ext]``, ``a[:ext]``, ``b[:ext]`` (when
       ``not is_target_verify`` and outside CUDA graph capture) and returns a
       zero-tailed ``(1, seq_len, HV, V)`` tensor.

    Idempotent, composable with PR #12/#15 and ``sglang_breakable_pcg_fix`` in
    either install order, and a zero-copy pass-through when unpadded or during
    ``TARGET_VERIFY`` / CUDA-graph capture.
    """
    try:
        import torch
    except Exception:
        return False

    patched_any = False

    # Part A: GDNAttnBackend.forward_extend [:ext] slice + zero-padded return
    try:
        from sglang.srt.layers.attention.linear import gdn_backend as gdn_mod
    except Exception:
        gdn_mod = None

    gdn_backend_cls = (
        getattr(gdn_mod, "GDNAttnBackend", None) if gdn_mod is not None else None
    )
    orig_forward_extend = (
        getattr(gdn_backend_cls, "forward_extend", None)
        if gdn_backend_cls is not None
        else None
    )
    if orig_forward_extend is not None:
        if getattr(orig_forward_extend, _PATCH_ATTR_PCG_GDN_SLICE_EXTEND, False):
            patched_any = True
        else:

            def _is_cuda_stream_capturing(tensor: Any) -> bool:
                if not getattr(tensor, "is_cuda", False):
                    return False
                cuda_mod = getattr(torch, "cuda", None)
                cap_fn = getattr(cuda_mod, "is_current_stream_capturing", None)
                if cap_fn is None:
                    return False
                return bool(cap_fn())

            def _pcg_slice_gdn_forward_extend(
                self,
                layer,
                forward_batch,
                mixed_qkv,
                a,
                b,
                **kwargs,
            ):
                forward_mode = getattr(forward_batch, "forward_mode", None)
                is_target_verify = (
                    bool(forward_mode.is_target_verify())
                    if forward_mode is not None
                    and hasattr(forward_mode, "is_target_verify")
                    else False
                )
                if not is_target_verify and isinstance(mixed_qkv, torch.Tensor):
                    seq_len = mixed_qkv.shape[0]
                    ext = getattr(forward_batch, "extend_num_tokens", None)
                    if (
                        ext is not None
                        and 0 < ext < seq_len
                        and not _is_cuda_stream_capturing(mixed_qkv)
                    ):
                        core_attn_out = orig_forward_extend(
                            self,
                            layer,
                            forward_batch,
                            mixed_qkv[:ext],
                            a[:ext],
                            b[:ext],
                            **kwargs,
                        )
                        if (
                            isinstance(core_attn_out, torch.Tensor)
                            and core_attn_out.ndim >= 2
                            and core_attn_out.shape[1] != seq_len
                        ):
                            valid_len = core_attn_out.shape[1]
                            padded_out = core_attn_out.new_zeros(
                                (
                                    core_attn_out.shape[0],
                                    seq_len,
                                    *core_attn_out.shape[2:],
                                )
                            )
                            padded_out[:, :valid_len].copy_(core_attn_out)
                            return padded_out
                        return core_attn_out
                return orig_forward_extend(
                    self,
                    layer,
                    forward_batch,
                    mixed_qkv,
                    a,
                    b,
                    **kwargs,
                )

            setattr(
                _pcg_slice_gdn_forward_extend, _PATCH_ATTR_PCG_GDN_SLICE_EXTEND, True
            )
            gdn_backend_cls.forward_extend = _pcg_slice_gdn_forward_extend
            patched_any = True

    # Part B: RadixAttention PCG split-op context.raw_num_tokens fallback
    # (when forward_batch.num_token_non_padded_cpu is None under non-DP PCG)
    try:
        from sglang.srt.layers import radix_attention as radix_mod
    except Exception:
        radix_mod = None

    if radix_mod is not None:

        def _wrap_radix_split_op(orig_fn):
            def _wrapped(query, *args, **kwargs):
                get_ctx = getattr(radix_mod, "get_tc_piecewise_forward_context", None)
                ctx = get_ctx() if callable(get_ctx) else None
                fb = getattr(ctx, "forward_batch", None) if ctx is not None else None
                raw_n = getattr(ctx, "raw_num_tokens", None) if ctx is not None else None
                if (
                    fb is not None
                    and getattr(fb, "num_token_non_padded_cpu", None) is None
                    and raw_n is not None
                    and isinstance(query, torch.Tensor)
                    and 0 < raw_n < query.shape[0]
                ):
                    fb.num_token_non_padded_cpu = raw_n
                    try:
                        return orig_fn(query, *args, **kwargs)
                    finally:
                        fb.num_token_non_padded_cpu = None
                return orig_fn(query, *args, **kwargs)

            setattr(_wrapped, _PATCH_ATTR_PCG_RADIX_ATTN_SLICE, True)
            return _wrapped

        orig_unified_impl = getattr(
            radix_mod, "_unified_attention_with_output_impl", None
        )
        if callable(orig_unified_impl):
            if getattr(orig_unified_impl, _PATCH_ATTR_PCG_RADIX_ATTN_SLICE, False):
                patched_any = True
            else:
                radix_mod._unified_attention_with_output_impl = _wrap_radix_split_op(
                    orig_unified_impl
                )
                patched_any = True

        orig_extra_kwargs = getattr(
            radix_mod, "attention_with_output_extra_kwargs", None
        )
        if callable(orig_extra_kwargs):
            if getattr(orig_extra_kwargs, _PATCH_ATTR_PCG_RADIX_ATTN_SLICE, False):
                patched_any = True
            else:
                wrapped_extra = _wrap_radix_split_op(orig_extra_kwargs)
                radix_mod.attention_with_output_extra_kwargs = wrapped_extra
                eager_on_graph_fn = getattr(radix_mod, "eager_on_graph", None)
                if callable(eager_on_graph_fn) and hasattr(
                    radix_mod, "breakable_attention_with_output_extra_kwargs"
                ):
                    radix_mod.breakable_attention_with_output_extra_kwargs = (
                        eager_on_graph_fn(True)(wrapped_extra)
                    )
                patched_any = True

    # Part C: PrefillCudaGraphRunner.load_batch fallback when
    # forward_batch.num_token_non_padded_cpu is None (mirrors capture time).
    try:
        from sglang.srt.model_executor.runner import (
            prefill_cuda_graph_runner as pcg_runner_mod,
        )
    except Exception:
        pcg_runner_mod = None

    runner_cls = (
        getattr(pcg_runner_mod, "PrefillCudaGraphRunner", None)
        if pcg_runner_mod is not None
        else None
    )
    orig_load_batch = (
        getattr(runner_cls, "load_batch", None) if runner_cls is not None else None
    )
    if callable(orig_load_batch):
        if getattr(orig_load_batch, _PATCH_ATTR_PCG_RUNNER_NONPADDED, False):
            patched_any = True
        else:

            def _pcg_load_batch_nonpadded(self, forward_batch, **kwargs):
                static_fb = orig_load_batch(self, forward_batch, **kwargs)
                if (
                    static_fb is not None
                    and getattr(static_fb, "num_token_non_padded_cpu", None) is None
                ):
                    raw_n = getattr(self, "raw_num_tokens", None)
                    if raw_n is not None and raw_n > 0:
                        static_fb.num_token_non_padded_cpu = raw_n
                return static_fb

            setattr(_pcg_load_batch_nonpadded, _PATCH_ATTR_PCG_RUNNER_NONPADDED, True)
            runner_cls.load_batch = _pcg_load_batch_nonpadded
            patched_any = True

    if patched_any:
        _INSTALLED_STATE["pcg_gdn_slice_extend"] = True
    return patched_any


# ---------------------------------------------------------------------------
# Unified entrypoint
# ---------------------------------------------------------------------------


def install_sglang_scheduler_patches() -> bool:
    """Install enabled opt-in SGLang scheduler and radix-cache patches.

    Idempotent and safe to call even when SGLang is not installed. Returns
    ``True`` if at least one patch is active after the call, ``False`` otherwise.
    """
    want_delayer = _env_bool("SGLANG_PREFILL_DELAYER_FIX", False)
    want_mamba = _env_bool("SGLANG_MAMBA_CACHE_SKIP_REDUNDANT_MATCH", False)
    want_unified_evict = _env_bool("SGLANG_UNIFIED_RADIX_SYNCFREE_EVICT", False)
    want_unified_single_walk = _env_bool("SGLANG_UNIFIED_RADIX_SINGLE_WALK", False)
    want_mamba_branching_fix = _env_bool(
        "SGLANG_MAMBA_FIX_BRANCHING_DOUBLE_MISS", False
    )
    want_mamba_syncfree_track = _env_bool(
        "SGLANG_MAMBA_SYNCFREE_TRACK_INDICES", False
    )
    want_eagle_syncfree_h2d = _env_bool("SGLANG_EAGLE_SYNCFREE_H2D", False)
    want_eagle_fast_draft_extend = _env_bool("SGLANG_EAGLE_FAST_DRAFT_EXTEND", False)
    want_eagle_zeroalloc_sample = _env_bool("SGLANG_EAGLE_ZEROALLOC_SAMPLE", False)
    want_gdn_syncfree_chunk_meta = _env_bool("SGLANG_GDN_SYNCFREE_CHUNK_META", False)
    want_mamba_lazy_syncfree_track = _env_bool(
        "SGLANG_MAMBA_LAZY_SYNCFREE_TRACK", False
    )
    want_eagle_static_chain = _env_bool("SGLANG_EAGLE_STATIC_CHAIN_FASTPATH", False)
    want_pcg_gdn_slice_extend = _env_bool("SGLANG_PCG_GDN_SLICE_EXTEND", False)
    if (
        not want_delayer
        and not want_mamba
        and not want_unified_evict
        and not want_unified_single_walk
        and not want_mamba_branching_fix
        and not want_mamba_syncfree_track
        and not want_eagle_syncfree_h2d
        and not want_eagle_fast_draft_extend
        and not want_eagle_zeroalloc_sample
        and not want_gdn_syncfree_chunk_meta
        and not want_mamba_lazy_syncfree_track
        and not want_eagle_static_chain
        and not want_pcg_gdn_slice_extend
    ):
        return False

    newly_installed: List[str] = []
    any_active = False

    if want_delayer:
        was_active = _INSTALLED_STATE["prefill_delayer_fix"]
        if install_prefill_delayer_fix():
            any_active = True
            if not was_active:
                newly_installed.append(
                    f"prefill_delayer_fix("
                    f"min_queue={_env_int('SGLANG_PREFILL_DELAYER_MIN_QUEUE', 4)},"
                    f"min_extend_tokens={_env_int('SGLANG_PREFILL_DELAYER_MIN_EXTEND_TOKENS', 1024)},"
                    f"max_passes={_env_int('SGLANG_PREFILL_DELAYER_MAX_PASSES', 4)},"
                    f"max_delay_ms={_env_float('SGLANG_PREFILL_DELAYER_MAX_DELAY_MS', 50.0):g})"
                )
    if want_mamba:
        was_active = _INSTALLED_STATE["mamba_cache_skip_redundant_match"]
        if install_mamba_cache_skip_redundant_match():
            any_active = True
            if not was_active:
                newly_installed.append("mamba_cache_skip_redundant_match")
    if want_unified_evict:
        was_active = _INSTALLED_STATE["unified_radix_syncfree_evict"]
        if install_unified_radix_syncfree_evict():
            any_active = True
            if not was_active:
                newly_installed.append("unified_radix_syncfree_evict")
    if want_unified_single_walk:
        was_active = _INSTALLED_STATE["unified_radix_single_walk"]
        if install_unified_radix_single_walk():
            any_active = True
            if not was_active:
                newly_installed.append("unified_radix_single_walk")
    if want_mamba_branching_fix:
        was_active = _INSTALLED_STATE["mamba_fix_branching_double_miss"]
        if install_mamba_fix_branching_double_miss():
            any_active = True
            if not was_active:
                raw_tail = os.environ.get("SGLANG_MAMBA_BRANCHING_MAX_TAIL")
                if raw_tail is not None and raw_tail.strip() != "":
                    newly_installed.append(
                        f"mamba_fix_branching_double_miss("
                        f"max_tail={max(0, _env_int('SGLANG_MAMBA_BRANCHING_MAX_TAIL', 256))})"
                    )
                else:
                    newly_installed.append("mamba_fix_branching_double_miss")
    if want_mamba_syncfree_track:
        was_active = _INSTALLED_STATE["mamba_syncfree_track_indices"]
        if install_mamba_syncfree_track_indices():
            any_active = True
            if not was_active:
                newly_installed.append("mamba_syncfree_track_indices")
    if want_eagle_syncfree_h2d:
        was_active = _INSTALLED_STATE["eagle_syncfree_h2d"]
        if install_eagle_syncfree_h2d():
            any_active = True
            if not was_active:
                newly_installed.append("eagle_syncfree_h2d")
    if want_eagle_fast_draft_extend:
        was_active = _INSTALLED_STATE["eagle_fast_draft_extend"]
        if install_eagle_fast_draft_extend():
            any_active = True
            if not was_active:
                newly_installed.append("eagle_fast_draft_extend")
    if want_eagle_zeroalloc_sample:
        was_active = _INSTALLED_STATE["eagle_zeroalloc_sample"]
        if install_eagle_zeroalloc_sample():
            any_active = True
            if not was_active:
                newly_installed.append("eagle_zeroalloc_sample")
    if want_gdn_syncfree_chunk_meta:
        was_active = _INSTALLED_STATE["gdn_syncfree_chunk_meta"]
        if install_gdn_syncfree_chunk_meta():
            any_active = True
            if not was_active:
                newly_installed.append("gdn_syncfree_chunk_meta")
    if want_mamba_lazy_syncfree_track:
        was_active = _INSTALLED_STATE["mamba_lazy_syncfree_track"]
        if install_mamba_lazy_syncfree_track():
            any_active = True
            if not was_active:
                newly_installed.append("mamba_lazy_syncfree_track")
    if want_eagle_static_chain:
        was_active = _INSTALLED_STATE["eagle_static_chain_fastpath"]
        if install_eagle_static_chain_fastpath():
            any_active = True
            if not was_active:
                newly_installed.append("eagle_static_chain_fastpath")
    if want_pcg_gdn_slice_extend:
        was_active = _INSTALLED_STATE["pcg_gdn_slice_extend"]
        if install_pcg_gdn_slice_extend():
            any_active = True
            if not was_active:
                newly_installed.append("pcg_gdn_slice_extend")

    if newly_installed:
        msg = f"[sglang_scheduler_patches] Installed: {', '.join(newly_installed)}"
        logger.info("%s", msg)
        print(msg, flush=True)
    return any_active
