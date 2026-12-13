"""General SGLang TP-Sharded EAGLE-3 Verification & MTP Logit/FC Hotpath.

Self-contained, sparse-indexer-free extraction (Upstream SGLang PR #5 prep) of:
1. TP-sharded argmax & greedy chain verification (`sharded_argmax_allgather`,
   `_fused_chain_greedy_verify_kernel`, `_ShardedArgmaxProxy`, `_PreSelectedDraftLogits`).
2. MTP pre-FC dual-GemmaRMSNorm + concat (`fused_mtp_dual_gemma_rmsnorm_cat_any_slice`),
   TP-sharded MTP logits/FC (`_patch_mtp_module`, `_patch_mtp_draft_topk1_postprocess`),
   and pruned/sharded DRAFT_EXTEND CUDA graph wrappers (`_patch_de_graph_wrapper`,
   `_patch_eagle_draft_extend_cuda_graph`).
3. TP-sharded TARGET_VERIFY LogitsProcessor & 1-warp Top-K / Radix Top-P verification
   (`_patch_target_logits_processors_in_tree`, `apply_broadcast_vocab_mods_inplace`,
   `_patch_eagle_verify_sampler`).

Zero imports from `sglang_qwen38_sparse.py` or any sparse-attention indexer module.
"""

from __future__ import annotations

import os
import sys
import threading
import time
from typing import Optional

import torch
from torch import Tensor, nn
import torch.nn.functional as F
import triton
import triton.language as tl

__all__ = [
    "_sharded_argmax_partial_kernel",
    "_sharded_argmax_pack_splits_kernel",
    "_sharded_argmax_finalize_kernel",
    "_fused_chain_greedy_verify_kernel",
    "sharded_argmax_allgather",
    "_ShardedArgmaxProxy",
    "_PreSelectedDraftLogits",
    "_IN_DE_GRAPH_CAPTURE",
    "_LAST_DE_CAPTURE_PRUNED",
    "_patch_mtp_draft_topk1_postprocess",
    "_patch_mtp_module",
    "_fused_mtp_dual_gemma_rmsnorm_cat_masked_kernel",
    "fused_mtp_dual_gemma_rmsnorm_cat_any_slice",
    "_pack_local_topk_fp32_kernel",
    "_local_shard_lse_kernel",
    "_pack_local_topk_lse_fp32_kernel",
    "_fused_chain_target_only_verify_from_topk_kernel",
    "_patch_target_logits_processors_in_tree",
    "_apply_broadcast_vocab_mods_inplace_kernel",
    "apply_broadcast_vocab_mods_inplace",
    "_patch_eagle_verify_sampler",
    "_patch_de_graph_wrapper",
    "_patch_eagle_draft_extend_cuda_graph",
]


@triton.jit
def _sharded_argmax_partial_kernel(
    LOGITS,          # [N, VOCAB_SHARD] bf16/fp32
    PARTIAL_VALS,    # [N, NUM_SPLITS] fp32
    PARTIAL_IDS,     # [N, NUM_SPLITS] int32
    STRIDE_L,
    VOCAB_SHARD,
    NUM_SPLITS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    split_id = tl.program_id(1)
    offs = split_id * BLOCK + tl.arange(0, BLOCK)
    m = offs < VOCAB_SHARD
    v = tl.load(LOGITS + row * STRIDE_L + offs, mask=m, other=-float("inf")).to(tl.float32)
    v = tl.where(v == v, v, -float("inf"))
    max_v = tl.max(v, axis=0)
    hit = tl.where(m & (v == max_v), offs, VOCAB_SHARD)
    best_idx = tl.min(hit, axis=0).to(tl.int32)
    tl.store(PARTIAL_VALS + row * NUM_SPLITS + split_id, max_v)
    tl.store(PARTIAL_IDS + row * NUM_SPLITS + split_id, best_idx)


@triton.jit
def _sharded_argmax_pack_splits_kernel(
    PARTIAL_VALS,    # [N, NUM_SPLITS] fp32
    PARTIAL_IDS,     # [N, NUM_SPLITS] int32
    PACKED_OUT,      # [N, 2] fp32 -> [max_val, bitcast_f32(global_id)]
    ID_OFFSET,
    VOCAB_SHARD,
    NUM_SPLITS: tl.constexpr,
    BLOCK_S: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_S)
    m = offs < NUM_SPLITS
    vals = tl.load(PARTIAL_VALS + row * NUM_SPLITS + offs, mask=m, other=-float("inf")).to(tl.float32)
    ids = tl.load(PARTIAL_IDS + row * NUM_SPLITS + offs, mask=m, other=VOCAB_SHARD).to(tl.int32)
    max_v = tl.max(vals, axis=0)
    hit = tl.where(m & (vals == max_v), ids, VOCAB_SHARD)
    best_local = tl.min(hit, axis=0).to(tl.int32)
    best_local = tl.where(best_local < VOCAB_SHARD, best_local, 0)
    gid = (best_local + ID_OFFSET).to(tl.int32)
    tl.store(PACKED_OUT + row * 2 + 0, max_v)
    tl.store(PACKED_OUT + row * 2 + 1, gid.to(tl.float32, bitcast=True))


@triton.jit
def _sharded_argmax_finalize_kernel(
    GATHERED,          # [N, WORLD_SIZE * 2] fp32
    OUT_INDEX,         # [N] int64 or int32
    TOPK_P,            # [N] fp32 (unused unless WRITE_TOPK_P)
    POSITIONS,         # [N] int64/int32 (unused unless ADVANCE_POS)
    DRAFT_TOKENS,      # [N, D] int64 (unused unless WRITE_DRAFT_TOKEN)
    STRIDE_DT,
    DRAFT_COL,
    WORLD_SIZE: tl.constexpr,
    WRITE_TOPK_P: tl.constexpr,
    ADVANCE_POS: tl.constexpr,
    WRITE_DRAFT_TOKEN: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    base = row * (WORLD_SIZE * 2)
    best_v = tl.load(GATHERED + base + 0).to(tl.float32)
    best_id = tl.load(GATHERED + base + 1).to(tl.int32, bitcast=True)
    for r in tl.static_range(1, WORLD_SIZE):
        v = tl.load(GATHERED + base + r * 2 + 0).to(tl.float32)
        gid = tl.load(GATHERED + base + r * 2 + 1).to(tl.int32, bitcast=True)
        take = (v > best_v) | ((v == best_v) & (gid < best_id))
        best_v = tl.where(take, v, best_v)
        best_id = tl.where(take, gid, best_id)
    tl.store(OUT_INDEX + row, best_id.to(OUT_INDEX.dtype.element_ty))
    if WRITE_TOPK_P:
        tl.store(TOPK_P + row, 1.0)
    if ADVANCE_POS:
        pos = tl.load(POSITIONS + row)
        tl.store(POSITIONS + row, pos + 1)
    if WRITE_DRAFT_TOKEN:
        tl.store(DRAFT_TOKENS + row * STRIDE_DT + DRAFT_COL, best_id.to(DRAFT_TOKENS.dtype.element_ty))


@triton.jit
def _fused_chain_greedy_verify_kernel(
    TARGET_IDS,    # [BS * D] int32 (exact global argmax for each draft position)
    CANDIDATES,    # [BS, D] int64/int32 (col 0 root, cols 1..D-1 draft tokens)
    RETR_IDX,      # [BS, D] int64/int32
    PREDICTS,      # [BS * D] int32 mutable (pre-zeroed)
    ACCEPT_INDEX,  # [BS, MAX_DEPTH] int32 mutable
    ACCEPT_NUM,    # [BS] int32 mutable
    D: tl.constexpr,
    MAX_DEPTH: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    n_rows = tl.num_programs(0).to(tl.int32) * D
    for d in tl.static_range(0, MAX_DEPTH):
        tl.store(ACCEPT_INDEX + b * MAX_DEPTH + d, -1)
    root_global = tl.load(RETR_IDX + b * D + 0).to(tl.int32)
    tl.store(ACCEPT_INDEX + b * MAX_DEPTH + 0, root_global)
    last_global = root_global
    num_acc = 0
    alive = 1
    for step in tl.static_range(1, D):
        if alive == 1:
            t_id = tl.load(TARGET_IDS + b * D + (step - 1)).to(tl.int32)
            cand = tl.load(CANDIDATES + b * D + step).to(tl.int32)
            if t_id == cand:
                if (last_global >= 0) & (last_global < n_rows):
                    tl.store(PREDICTS + last_global, cand)
                num_acc += 1
                cur_global = tl.load(RETR_IDX + b * D + step).to(tl.int32)
                tl.store(ACCEPT_INDEX + b * MAX_DEPTH + num_acc, cur_global)
                last_global = cur_global
            else:
                alive = 0
    bonus_tok = tl.load(TARGET_IDS + b * D + num_acc).to(tl.int32)
    if (last_global >= 0) & (last_global < n_rows):
        tl.store(PREDICTS + last_global, bonus_tok)
    tl.store(ACCEPT_NUM + b, num_acc)


def sharded_argmax_allgather(
    local_logits: Tensor,
    *,
    tp_rank: int,
    world_size: int,
    all_gather_fn,
    out_dtype: torch.dtype = torch.int64,
    write_topk_p: bool = False,
    positions: Optional[Tensor] = None,
    draft_tokens: Optional[Tensor] = None,
    draft_token_column: int = 0,
):
    """Bitwise-exact TP-sharded argmax over [N, V_shard] -> global argmax via [N, 2] FP32 AllGather."""
    n_rows, vocab_shard = int(local_logits.shape[0]), int(local_logits.shape[1])
    dev = local_logits.device
    out_idx = torch.empty((n_rows,), dtype=out_dtype, device=dev)
    topk_p = torch.empty((n_rows, 1), dtype=torch.float32, device=dev) if write_topk_p else None
    if n_rows == 0:
        return (topk_p, out_idx.view(0, 1)) if write_topk_p else out_idx

    if positions is not None and (not positions.is_contiguous() or int(positions.numel()) < n_rows):
        raise ValueError(f"positions must be contiguous with >= {n_rows} elements")
    if draft_tokens is not None:
        if (
            draft_tokens.ndim != 2
            or int(draft_tokens.shape[0]) < n_rows
            or int(draft_tokens.stride(1)) != 1
            or not (0 <= int(draft_token_column) < int(draft_tokens.shape[1]))
        ):
            raise ValueError(
                f"draft_tokens shape={tuple(draft_tokens.shape)} stride={draft_tokens.stride()} "
                f"invalid for n_rows={n_rows}, col={draft_token_column}"
            )

    block = 4096
    num_splits = triton.cdiv(vocab_shard, block)
    p_vals = torch.empty((n_rows, num_splits), dtype=torch.float32, device=dev)
    p_ids = torch.empty((n_rows, num_splits), dtype=torch.int32, device=dev)
    _sharded_argmax_partial_kernel[(n_rows, num_splits)](
        local_logits,
        p_vals,
        p_ids,
        local_logits.stride(0),
        vocab_shard,
        NUM_SPLITS=num_splits,
        BLOCK=block,
        num_warps=8,
    )
    local_packed = torch.empty((n_rows, 2), dtype=torch.float32, device=dev)
    _sharded_argmax_pack_splits_kernel[(n_rows,)](
        p_vals,
        p_ids,
        local_packed,
        int(tp_rank * vocab_shard),
        vocab_shard,
        NUM_SPLITS=num_splits,
        BLOCK_S=triton.next_power_of_2(num_splits),
        num_warps=1,
    )
    gathered = all_gather_fn(local_packed)
    adv_pos = positions is not None
    w_dt = draft_tokens is not None
    _sharded_argmax_finalize_kernel[(n_rows,)](
        gathered,
        out_idx,
        topk_p if write_topk_p else local_packed,
        positions if adv_pos else out_idx,
        draft_tokens if w_dt else out_idx,
        draft_tokens.stride(0) if w_dt else 0,
        int(draft_token_column),
        WORLD_SIZE=int(world_size),
        WRITE_TOPK_P=write_topk_p,
        ADVANCE_POS=adv_pos,
        WRITE_DRAFT_TOKEN=w_dt,
        num_warps=1,
    )
    if write_topk_p:
        return topk_p, out_idx.view(n_rows, 1)
    return out_idx


class _ShardedArgmaxProxy:
    """Lightweight proxy for sharded [bs, vocab_shard] draft-extend logits.
    Intercepts `torch.argmax(x, dim=-1, keepdim=...)` via 128B-AllGather sharded argmax;
    transparently materializes full all-gathered logits for any other op (safe fallback!)."""

    __slots__ = ("_tensor", "_tp_rank", "_world_size", "_vocab_size")

    def __init__(self, tensor: Tensor, tp_rank: int, world_size: int, vocab_size: int) -> None:
        self._tensor = tensor
        self._tp_rank = int(tp_rank)
        self._world_size = int(world_size)
        self._vocab_size = int(vocab_size)

    def _materialize(self) -> Tensor:
        from sglang.srt.distributed import tensor_model_parallel_all_gather

        return tensor_model_parallel_all_gather(self._tensor)[:, : self._vocab_size]

    def __getitem__(self, item):
        sub = self._tensor[item]
        if isinstance(sub, Tensor) and sub.ndim == 2 and int(sub.shape[1]) == int(self._tensor.shape[1]):
            return _ShardedArgmaxProxy(sub, self._tp_rank, self._world_size, self._vocab_size)
        return self._materialize()[item]

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func is torch.argmax and len(args) >= 1 and isinstance(args[0], cls):
            proxy: _ShardedArgmaxProxy = args[0]
            dim = kwargs.get("dim", args[1] if len(args) > 1 else None)
            keepdim = bool(kwargs.get("keepdim", args[2] if len(args) > 2 else False))
            if dim in (-1, proxy._tensor.ndim - 1) and proxy._tensor.ndim == 2:
                from sglang.srt.distributed import tensor_model_parallel_all_gather

                idx = sharded_argmax_allgather(
                    proxy._tensor,
                    tp_rank=proxy._tp_rank,
                    world_size=proxy._world_size,
                    all_gather_fn=tensor_model_parallel_all_gather,
                    out_dtype=torch.int64,
                )
                return idx.unsqueeze(-1) if keepdim else idx
        new_args = tuple(a._materialize() if isinstance(a, cls) else a for a in args)
        new_kwargs = {k: (v._materialize() if isinstance(v, cls) else v) for k, v in kwargs.items()}
        return func(*new_args, **new_kwargs)

    @property
    def shape(self):
        return (self._tensor.shape[0], self._vocab_size)

    @property
    def dtype(self):
        return self._tensor.dtype

    @property
    def device(self):
        return self._tensor.device

    @property
    def ndim(self):
        return self._tensor.ndim


class _PreSelectedDraftLogits:
    """Zero-copy wrapper around pre-selected [bs, vocab] (or sharded [bs, vocab_shard])
    draft-extend logits so upstream `draft_logits_output.next_token_logits[select_index]` unwraps in O(1)."""

    __slots__ = ("_tensor", "_sharded_meta")

    def __init__(self, tensor: Tensor, sharded_meta: Optional[tuple[int, int, int]] = None) -> None:
        self._tensor = tensor
        self._sharded_meta = sharded_meta  # (tp_rank, world_size, vocab_size) or None

    def _wrap(self, sub: Tensor):
        if self._sharded_meta is not None:
            r, w, vs = self._sharded_meta
            return _ShardedArgmaxProxy(sub, r, w, vs)
        return sub

    def __getitem__(self, item):
        if isinstance(item, slice):
            return _PreSelectedDraftLogits(self._tensor[item], sharded_meta=self._sharded_meta)
        if isinstance(item, Tensor) and item.ndim == 1:
            if item.dtype == torch.bool:
                return self._wrap(self._tensor[item])
            # `self._tensor` is already pre-selected by `select_index` (whose entries are
            # unpruned token offsets >= len(self._tensor)), so 1D integer index unwraps in O(1)
            # with zero CPU-GPU sync.
            return self._wrap(self._tensor[: int(item.shape[0])])
        return self._wrap(self._tensor)[item]

    @property
    def shape(self):
        return self._tensor.shape

    @property
    def dtype(self):
        return self._tensor.dtype

    @property
    def device(self):
        return self._tensor.device

    @property
    def ndim(self):
        return self._tensor.ndim


_IN_DE_GRAPH_CAPTURE: bool = False
_LAST_DE_CAPTURE_PRUNED: bool = False


def _patch_mtp_draft_topk1_postprocess(vocab_size: int) -> None:
    from sglang.srt.distributed import (
        get_tensor_model_parallel_rank,
        get_tensor_model_parallel_world_size,
        tensor_model_parallel_all_gather,
    )
    from sglang.srt.speculative import eagle_worker_v2 as ew2

    if getattr(ew2, "_fastpath_sharded_draft_topk1_patched", False):
        return
    orig_fn = getattr(ew2, "draft_topk1_postprocess", None)
    if orig_fn is None:
        return
    tp_size = int(get_tensor_model_parallel_world_size())
    tp_rank = int(get_tensor_model_parallel_rank())
    if tp_size <= 1 or int(vocab_size) % tp_size != 0:
        return
    shard_vocab = int(vocab_size) // tp_size

    def _sharded_draft_topk1_postprocess(
        next_token_logits: torch.Tensor,
        positions: torch.Tensor,
        draft_tokens: torch.Tensor | None = None,
        draft_token_column: int = 0,
    ):
        if (
            next_token_logits.is_cuda
            and next_token_logits.ndim == 2
            and int(next_token_logits.shape[1]) == shard_vocab
            and next_token_logits.stride(1) == 1
        ):
            return sharded_argmax_allgather(
                next_token_logits,
                tp_rank=tp_rank,
                world_size=tp_size,
                all_gather_fn=tensor_model_parallel_all_gather,
                out_dtype=torch.int64,
                write_topk_p=True,
                positions=positions,
                draft_tokens=draft_tokens,
                draft_token_column=draft_token_column,
            )
        return orig_fn(
            next_token_logits,
            positions,
            draft_tokens=draft_tokens,
            draft_token_column=draft_token_column,
        )

    ew2.draft_topk1_postprocess = _sharded_draft_topk1_postprocess
    ew2._fastpath_sharded_draft_topk1_patched = True


def _patch_mtp_module(
    mtp_mod: nn.Module,
    *,
    fuse_pre_fc: bool,
    shard_fc: bool,
    prune_draft_extend_lm_head: bool = False,
    shard_mtp_logits: bool = False,
) -> None:
    if getattr(mtp_mod, "_fastpath_mtp_patched", False):
        return
    fc = getattr(mtp_mod, "fc", None)
    if fc is None or getattr(fc, "weight", None) is None or fc.weight.dtype != torch.bfloat16:
        return

    from sglang.srt.distributed import (
        get_tensor_model_parallel_rank,
        get_tensor_model_parallel_world_size,
        tensor_model_parallel_all_reduce,
    )
    from sglang.srt.environ import envs as sgl_envs
    from sglang.srt.eplb.expert_distribution import get_global_expert_distribution_recorder

    tp_size = get_tensor_model_parallel_world_size()
    tp_rank = get_tensor_model_parallel_rank()
    h = int(mtp_mod.config.hidden_size)
    async_assert_on = bool(sgl_envs.SGLANG_ENABLE_ASYNC_ASSERT.get())
    lp = mtp_mod.logits_processor
    lp_dp_gather = bool(getattr(lp, "do_tensor_parallel_all_gather_dp_attn", False))

    # Optionally shard MTP LM-Head logits (DECODE + pruned DRAFT_EXTEND_V2) to eliminate
    # 3x-4x full [bs, 248320] AllGathers per step!
    can_shard_mtp_lp = (
        shard_mtp_logits
        and tp_size > 1
        and not async_assert_on
        and bool(getattr(lp, "do_tensor_parallel_all_gather", False))
        and not lp_dp_gather
        and not bool(getattr(lp, "use_attn_tp_group", False))
        and not bool(getattr(lp, "final_logit_softcapping", False))
        and int(getattr(lp, "vocab_size", 0)) > 0
        and int(getattr(lp, "vocab_size", 0)) % tp_size == 0
    )
    mtp_vocab_size = int(getattr(lp, "vocab_size", 0))
    if can_shard_mtp_lp and not getattr(lp, "_fastpath_mtp_lp_sharded", False):
        orig_mtp_get_logits = lp._get_logits

        def _sharded_mtp_get_logits(
            hidden_states: torch.Tensor,
            lm_head,
            logits_metadata,
            embedding_bias: Optional[torch.Tensor] = None,
            use_logits_buffer: bool = True,
        ) -> torch.Tensor:
            fmode = logits_metadata.forward_mode
            if fmode.is_decode() or (prune_draft_extend_lm_head and fmode.is_draft_extend_v2()):
                hs, _ = lp._gather_dp_attn_hidden_states(hidden_states, logits_metadata)
                logits = lp._compute_lm_head(hs, lm_head, embedding_bias)
                if lp.logit_scale is not None:
                    logits.mul_(lp.logit_scale)
                return logits
            return orig_mtp_get_logits(
                hidden_states,
                lm_head,
                logits_metadata,
                embedding_bias=embedding_bias,
                use_logits_buffer=use_logits_buffer,
            )

        lp._get_logits = _sharded_mtp_get_logits
        lp._fastpath_mtp_lp_sharded = True
        _patch_mtp_draft_topk1_postprocess(mtp_vocab_size)
    mtp_sharded_meta = (
        (int(tp_rank), int(tp_size), mtp_vocab_size) if can_shard_mtp_lp else None
    )

    # Note: Triton `tl.arange(0, SLICE_H)` requires `SLICE_H` to be a power of 2!
    # At H=5120, TP=4 -> SLICE_H=1280 (NOT a power of 2: 1024 + 256!). Handle non-power-of-2 SLICE_H cleanly!
    slice_h = (h // tp_size) if (shard_fc and tp_size > 1 and (h % tp_size == 0)) else h
    col_off = tp_rank * slice_h if slice_h < h else 0

    if slice_h < h:
        w_full = fc.weight.data  # [H, 2*H]
        w_sharded = torch.cat(
            [
                w_full[:, col_off : col_off + slice_h],
                w_full[:, h + col_off : h + col_off + slice_h],
            ],
            dim=1,
        ).contiguous()
        del mtp_mod.fc
        mtp_mod._sharded_fc_weight = nn.Parameter(w_sharded, requires_grad=False)
    else:
        mtp_mod._sharded_fc_weight = None

    mtp_mod._fastpath_mtp_patched = True

    @torch.no_grad()
    def _fast_mtp_forward(
        input_ids: Tensor,
        positions: Tensor,
        forward_batch,
        input_embeds: Optional[Tensor] = None,
        **kwargs,
    ):
        global _LAST_DE_CAPTURE_PRUNED
        assert input_embeds is None
        input_embeds = forward_batch.mm_input_embeds
        if (
            forward_batch.forward_mode.is_extend()
            and forward_batch.contains_mm_inputs()
            and not forward_batch.forward_mode.is_draft_extend_v2()
        ):
            assert input_embeds is not None
            last_indices = (
                forward_batch.extend_start_loc + forward_batch.extend_seq_lens - 1
            ).long()
            input_embeds[last_indices] = mtp_mod.model.embed_tokens(
                input_ids[last_indices]
            )
        if input_embeds is None:
            input_embeds = mtp_mod.model.embed_tokens(input_ids)

        hidden_states = forward_batch.spec_info.hidden_states
        is_idle = bool(forward_batch.forward_mode.is_idle())

        n_emb = int(input_embeds.shape[0])
        n_hid = int(hidden_states.shape[0])
        if n_emb != n_hid:
            if n_emb > n_hid:
                _cap_fn = getattr(
                    getattr(torch, "cuda", None), "is_current_stream_capturing", None
                )
                try:
                    _is_cap_mtp = bool(
                        getattr(input_embeds, "is_cuda", False)
                        and callable(_cap_fn)
                        and _cap_fn()
                    )
                except Exception:
                    _is_cap_mtp = False
                if _is_cap_mtp:
                    # During graph capture, downstream captured buffers expect static_num_tokens rows;
                    # zero-pad the hidden_states tail cleanly (zero sync, zero OOB read).
                    hs_padded = torch.zeros(
                        (n_emb, hidden_states.shape[1]),
                        dtype=hidden_states.dtype,
                        device=hidden_states.device,
                    )
                    if n_hid > 0:
                        hs_padded[:n_hid].copy_(hidden_states)
                    hidden_states = hs_padded
                else:
                    # Breakable PCG replay / eager: match replay_layer_forward's
                    # `[:ie.shape[0]].copy_(ie)` semantics (zero sync, zero alloc).
                    input_embeds = input_embeds[:n_hid]
                    if input_ids is not None and int(input_ids.shape[0]) > n_hid:
                        input_ids = input_ids[:n_hid]
                    if positions is not None and int(positions.shape[0]) > n_hid:
                        positions = positions[:n_hid]
            else:
                hidden_states = hidden_states[:n_emb]

        if fuse_pre_fc:
            cat_in = fused_mtp_dual_gemma_rmsnorm_cat_any_slice(
                input_embeds,
                hidden_states,
                mtp_mod.pre_fc_norm_embedding.weight.data,
                mtp_mod.pre_fc_norm_hidden.weight.data,
                mtp_mod.pre_fc_norm_embedding.variance_epsilon,
                is_idle=is_idle,
                col_offset=col_off,
                slice_h=slice_h,
            )
        else:
            if not is_idle:
                input_embeds = mtp_mod.pre_fc_norm_embedding(input_embeds)
                hidden_states = mtp_mod.pre_fc_norm_hidden(hidden_states)
            if slice_h < h:
                cat_in = torch.cat(
                    [
                        input_embeds[:, col_off : col_off + slice_h],
                        hidden_states[:, col_off : col_off + slice_h],
                    ],
                    dim=-1,
                )
            else:
                cat_in = torch.cat([input_embeds, hidden_states], dim=-1)

        if mtp_mod._sharded_fc_weight is not None:
            hidden_states = F.linear(cat_in, mtp_mod._sharded_fc_weight)
            if tp_size > 1:
                hidden_states = tensor_model_parallel_all_reduce(hidden_states)
        else:
            hidden_states = mtp_mod.fc(cat_in)

        with get_global_expert_distribution_recorder().disable_this_region():
            hidden_states = mtp_mod.model(
                input_ids,
                positions,
                forward_batch,
                hidden_states,
            )

        spec = forward_batch.spec_info
        if (
            prune_draft_extend_lm_head
            and not is_idle
            and not async_assert_on
            and not lp_dp_gather
            and forward_batch.forward_mode.is_draft_extend_v2()
            and spec is not None
            and getattr(spec, "select_index", None) is None
            and getattr(spec, "num_accept_tokens", None) is not None
        ):
            d_toks = int(getattr(spec, "num_tokens_per_req", 0))
            bs_de = int(spec.num_accept_tokens.shape[0])
            if d_toks > 1 and bs_de > 0 and int(hidden_states.shape[0]) == bs_de * d_toks:
                sel_idx = (
                    torch.arange(
                        0,
                        bs_de * d_toks,
                        d_toks,
                        device=hidden_states.device,
                    )
                    + torch.clamp(spec.num_accept_tokens, min=1, max=d_toks)
                    - 1
                )
                orig_ntlb = getattr(forward_batch, "next_token_logits_buffer", None)
                spec.select_index = sel_idx
                if orig_ntlb is not None and int(orig_ntlb.shape[0]) >= bs_de:
                    forward_batch.next_token_logits_buffer = orig_ntlb[:bs_de]
                try:
                    lp_out = mtp_mod.logits_processor(
                        input_ids, hidden_states, mtp_mod.lm_head, forward_batch
                    )
                finally:
                    spec.select_index = None
                    if orig_ntlb is not None:
                        forward_batch.next_token_logits_buffer = orig_ntlb
                if _IN_DE_GRAPH_CAPTURE:
                    _LAST_DE_CAPTURE_PRUNED = True
                    return lp_out
                if lp_out.next_token_logits is not None and int(lp_out.next_token_logits.shape[0]) == bs_de:
                    use_meta = (
                        mtp_sharded_meta
                        if (
                            mtp_sharded_meta is not None
                            and int(lp_out.next_token_logits.shape[1]) * tp_size == mtp_vocab_size
                        )
                        else None
                    )
                    lp_out.next_token_logits = _PreSelectedDraftLogits(
                        lp_out.next_token_logits, sharded_meta=use_meta
                    )
                if lp_out.hidden_states is not None and int(lp_out.hidden_states.shape[0]) == bs_de:
                    lp_out.hidden_states = _PreSelectedDraftLogits(lp_out.hidden_states)
                return lp_out

        return mtp_mod.logits_processor(
            input_ids, hidden_states, mtp_mod.lm_head, forward_batch
        )

    mtp_mod.forward = _fast_mtp_forward


@triton.jit
def _fused_mtp_dual_gemma_rmsnorm_cat_masked_kernel(
    EMB_IN,
    HID_IN,
    W_EMB,
    W_HID,
    OUT,
    STRIDE_E,
    STRIDE_H,
    EPS,
    COL_OFFSET,
    IS_IDLE: tl.constexpr,
    H: tl.constexpr,
    SLICE_H: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_S: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offs_full = tl.arange(0, BLOCK_H)
    m_full = offs_full < H

    offs_s = tl.arange(0, BLOCK_S)
    m_s = offs_s < SLICE_H
    src_cols = COL_OFFSET + offs_s

    if IS_IDLE:
        es = tl.load(EMB_IN + row * STRIDE_E + src_cols, mask=m_s, other=0.0).to(tl.bfloat16)
        hs = tl.load(HID_IN + row * STRIDE_H + src_cols, mask=m_s, other=0.0).to(tl.bfloat16)
        tl.store(OUT + row * (2 * SLICE_H) + offs_s, es, mask=m_s)
        tl.store(OUT + row * (2 * SLICE_H) + SLICE_H + offs_s, hs, mask=m_s)
        return

    e_full = tl.load(EMB_IN + row * STRIDE_E + offs_full, mask=m_full, other=0.0).to(tl.float32)
    h_full = tl.load(HID_IN + row * STRIDE_H + offs_full, mask=m_full, other=0.0).to(tl.float32)
    inv_rms_e = tl.rsqrt(tl.sum(e_full * e_full, axis=0) / H + EPS)
    inv_rms_h = tl.rsqrt(tl.sum(h_full * h_full, axis=0) / H + EPS)

    if SLICE_H == H:
        we = tl.load(W_EMB + offs_full, mask=m_full, other=0.0).to(tl.float32) + 1.0
        wh = tl.load(W_HID + offs_full, mask=m_full, other=0.0).to(tl.float32) + 1.0
        e_norm = (e_full * inv_rms_e * we).to(tl.bfloat16)
        h_norm = (h_full * inv_rms_h * wh).to(tl.bfloat16)
        tl.store(OUT + row * (2 * H) + offs_full, e_norm, mask=m_full)
        tl.store(OUT + row * (2 * H) + H + offs_full, h_norm, mask=m_full)
    else:
        es = tl.load(EMB_IN + row * STRIDE_E + src_cols, mask=m_s, other=0.0).to(tl.float32)
        hs = tl.load(HID_IN + row * STRIDE_H + src_cols, mask=m_s, other=0.0).to(tl.float32)
        we = tl.load(W_EMB + src_cols, mask=m_s, other=0.0).to(tl.float32) + 1.0
        wh = tl.load(W_HID + src_cols, mask=m_s, other=0.0).to(tl.float32) + 1.0
        e_norm = (es * inv_rms_e * we).to(tl.bfloat16)
        h_norm = (hs * inv_rms_h * wh).to(tl.bfloat16)
        tl.store(OUT + row * (2 * SLICE_H) + offs_s, e_norm, mask=m_s)
        tl.store(OUT + row * (2 * SLICE_H) + SLICE_H + offs_s, h_norm, mask=m_s)


def fused_mtp_dual_gemma_rmsnorm_cat_any_slice(
    input_embeds: Tensor,
    hidden_states: Tensor,
    w_emb: Tensor,
    w_hid: Tensor,
    eps: float,
    *,
    is_idle: bool = False,
    col_offset: int = 0,
    slice_h: Optional[int] = None,
) -> Tensor:
    n_emb, h = input_embeds.shape
    n_hid = int(hidden_states.shape[0])
    n_tok = n_emb if n_emb <= n_hid else n_hid
    if n_emb != n_tok:
        input_embeds = input_embeds[:n_tok]
    if n_hid != n_tok:
        hidden_states = hidden_states[:n_tok]
    sh = h if slice_h is None else int(slice_h)
    out = torch.empty((n_tok, 2 * sh), dtype=input_embeds.dtype, device=input_embeds.device)
    if n_tok > 0:
        block_h = triton.next_power_of_2(h)
        block_s = triton.next_power_of_2(sh)
        _fused_mtp_dual_gemma_rmsnorm_cat_masked_kernel[(n_tok,)](
            input_embeds,
            hidden_states,
            w_emb,
            w_hid,
            out,
            input_embeds.stride(0),
            hidden_states.stride(0),
            float(eps),
            int(col_offset),
            IS_IDLE=bool(is_idle),
            H=h,
            SLICE_H=sh,
            BLOCK_H=block_h,
            BLOCK_S=block_s,
            num_warps=8 if block_h >= 4096 else 4,
        )
    return out


@triton.jit
def _pack_local_topk_fp32_kernel(
    VALS_IN,        # [N, K_CAP] bf16/fp32
    IDS_IN,         # [N, K_CAP] int32/int64
    PACKED_OUT,     # [N, 2 * K_CAP] fp32 (first K_CAP: sanitized vals, next K_CAP: bitcast global int32 ids)
    ID_OFFSET,
    K_CAP: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_K)
    m = offs < K_CAP
    v = tl.load(VALS_IN + row * K_CAP + offs, mask=m, other=-float("inf")).to(tl.float32)
    v = tl.where(v == v, v, -float("inf"))
    idx = tl.load(IDS_IN + row * K_CAP + offs, mask=m, other=0).to(tl.int32) + ID_OFFSET
    idx_bits = idx.to(tl.float32, bitcast=True)
    tl.store(PACKED_OUT + row * (2 * K_CAP) + offs, v, mask=m)
    tl.store(PACKED_OUT + row * (2 * K_CAP) + K_CAP + offs, idx_bits, mask=m)


@triton.jit
def _local_shard_lse_kernel(
    LOGITS_IN,      # [N, V_SHARD] bf16/fp32 contiguous
    TEMPS,          # [BS] fp32
    OUT_MAX,        # [N] fp32
    OUT_SUM_EXP,    # [N] fp32
    STRIDE_N,
    V_SHARD,
    D: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    """Single-pass online softmax (m_local, s_local) over each TP rank's logit shard."""
    row = tl.program_id(0).to(tl.int64)
    b = row // D
    temp = tl.maximum(tl.load(TEMPS + b).to(tl.float32), 1e-6)
    inv_temp = 1.0 / temp

    m_acc = -float("inf")
    s_acc = 0.0
    row_ptr = LOGITS_IN + row * STRIDE_N
    offs = tl.arange(0, BLOCK_V)
    for start in range(0, V_SHARD, BLOCK_V):
        idx = start + offs
        mask = idx < V_SHARD
        v = tl.load(row_ptr + idx, mask=mask, other=-float("inf")).to(tl.float32)
        v = tl.where((v == v) & mask, v * inv_temp, -float("inf"))
        blk_max = tl.max(v, axis=0)
        new_m = tl.maximum(m_acc, blk_max)
        # Guard against -inf - (-inf) = NaN when all elements are -inf
        scale_old = tl.where(m_acc > -float("inf"), tl.exp(m_acc - new_m), 0.0)
        blk_exp = tl.where(v > -float("inf"), tl.exp(v - new_m), 0.0)
        s_acc = s_acc * scale_old + tl.sum(blk_exp, axis=0)
        m_acc = new_m

    tl.store(OUT_MAX + row, m_acc)
    tl.store(OUT_SUM_EXP + row, s_acc)


@triton.jit
def _pack_local_topk_lse_fp32_kernel(
    VALS_IN,        # [N, K_CAP] bf16/fp32
    IDS_IN,         # [N, K_CAP] int32/int64
    LMAX_IN,        # [N] fp32
    LSUM_IN,        # [N] fp32
    PACKED_OUT,     # [N, 2 * K_CAP + 2] fp32
    ID_OFFSET,
    K_CAP: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_K)
    m = offs < K_CAP
    stride = 2 * K_CAP + 2
    v = tl.load(VALS_IN + row * K_CAP + offs, mask=m, other=-float("inf")).to(tl.float32)
    v = tl.where(v == v, v, -float("inf"))
    idx = tl.load(IDS_IN + row * K_CAP + offs, mask=m, other=0).to(tl.int32) + ID_OFFSET
    idx_bits = idx.to(tl.float32, bitcast=True)
    base = PACKED_OUT + row * stride
    tl.store(base + offs, v, mask=m)
    tl.store(base + K_CAP + offs, idx_bits, mask=m)
    lmax = tl.load(LMAX_IN + row)
    lsum = tl.load(LSUM_IN + row)
    tl.store(base + 2 * K_CAP, lmax)
    tl.store(base + 2 * K_CAP + 1, lsum)


@triton.jit
def _fused_chain_target_only_verify_from_topk_kernel(
    TOP_VALS,       # [BS * D, K_CAP] bf16/fp32 sorted descending
    TOP_IDS,        # [BS * D, K_CAP] int32/int64
    TEMPS,          # [BS] fp32
    TOP_KS,         # [BS] int32
    TOP_PS,         # [BS] fp32
    CANDIDATES,     # [BS, D] int64/int32 (col 0 root, cols 1..D-1 draft tokens)
    RETR_IDX,       # [BS, D] int64/int32
    COINS,          # [BS, D] fp32
    COINS_FINAL,    # [BS] fp32
    PREDICTS,       # [BS * D] int32 mutable (pre-zeroed slice of `packed`)
    ACCEPT_INDEX,   # [BS, MAX_DEPTH] int32 mutable (slice of `packed`)
    ACCEPT_NUM,     # [BS] int32 mutable (slice of `packed`)
    GLOBAL_MAX,     # [BS * D] fp32 (used when HAS_GLOBAL_Z and req_k unbounded)
    GLOBAL_Z,       # [BS * D] fp32 (used when HAS_GLOBAL_Z and req_k unbounded)
    THRESH_SINGLE,
    THRESH_ACC,
    D: tl.constexpr,
    MAX_DEPTH: tl.constexpr,
    K_CAP: tl.constexpr,
    BLOCK_K: tl.constexpr,
    HAS_GLOBAL_Z: tl.constexpr = False,
):
    b = tl.program_id(0).to(tl.int64)
    n_rows = tl.num_programs(0).to(tl.int32) * D
    offs_k = tl.arange(0, BLOCK_K)
    m_cap = offs_k < K_CAP

    temp = tl.maximum(tl.load(TEMPS + b).to(tl.float32), 1e-6)
    orig_req_k = tl.load(TOP_KS + b).to(tl.int32)
    unbounded_k = (orig_req_k <= 0) | (orig_req_k > K_CAP)
    req_k = tl.where(unbounded_k, K_CAP, orig_req_k)
    req_p = tl.load(TOP_PS + b).to(tl.float32)

    for d in tl.static_range(0, MAX_DEPTH):
        tl.store(ACCEPT_INDEX + b * MAX_DEPTH + d, -1)

    root_global = tl.load(RETR_IDX + b * D + 0).to(tl.int32)
    tl.store(ACCEPT_INDEX + b * MAX_DEPTH + 0, root_global)
    last_global = root_global
    num_acc = 0
    alive = 1
    rej_cand = -1

    for step in tl.static_range(1, D):
        if alive == 1:
            row = b * D + (step - 1)
            vals = tl.load(TOP_VALS + row * K_CAP + offs_k, mask=m_cap, other=-float("inf")).to(tl.float32)
            vals = tl.where(vals == vals, vals, -float("inf"))
            ids = tl.load(TOP_IDS + row * K_CAP + offs_k, mask=m_cap, other=-1).to(tl.int32)
            m_k = m_cap & (offs_k < req_k)
            vals_k = tl.where(m_k, vals / temp, -float("inf"))
            if HAS_GLOBAL_Z:
                gmax = tl.load(GLOBAL_MAX + row).to(tl.float32)
                gz = tl.load(GLOBAL_Z + row).to(tl.float32)
                vmax_loc = tl.max(vals_k, axis=0)
                vmax = tl.where(unbounded_k, gmax, vmax_loc)
                vmax_ok = (vmax > -float("inf")) & (vmax < float("inf"))
                exps = tl.where(m_k & vmax_ok & (vals_k > -float("inf")), tl.exp(vals_k - tl.where(vmax_ok, vmax, 0.0)), 0.0)
                denom = tl.where(unbounded_k, gz, tl.sum(exps, axis=0))
            else:
                vmax = tl.max(vals_k, axis=0)
                vmax_ok = (vmax > -float("inf")) & (vmax < float("inf"))
                exps = tl.where(m_k & vmax_ok & (vals_k > -float("inf")), tl.exp(vals_k - tl.where(vmax_ok, vmax, 0.0)), 0.0)
                denom = tl.sum(exps, axis=0)
            probs = exps / tl.maximum(denom, 1e-20)

            csum = tl.cumsum(probs, axis=0)
            keep_p = m_k & ((csum - probs) < req_p)
            probs_p = tl.where(keep_p, probs, 0.0)
            probs_p = probs_p / tl.maximum(tl.sum(probs_p, axis=0), 1e-20)

            cand = tl.load(CANDIDATES + b * D + step).to(tl.int32)
            p_cand = tl.sum(tl.where(ids == cand, probs_p, 0.0), axis=0)
            coin = tl.load(COINS + b * D + (step - 1)).to(tl.float32)

            do_acc = (p_cand >= THRESH_SINGLE) | (coin * THRESH_ACC <= p_cand)
            if do_acc & (p_cand > 0.0):
                if (last_global >= 0) & (last_global < n_rows):
                    tl.store(PREDICTS + last_global, cand)
                num_acc += 1
                cur_global = tl.load(RETR_IDX + b * D + step).to(tl.int32)
                tl.store(ACCEPT_INDEX + b * MAX_DEPTH + num_acc, cur_global)
                last_global = cur_global
            else:
                alive = 0
                rej_cand = cand

    frow = b * D + num_acc
    fvals = tl.load(TOP_VALS + frow * K_CAP + offs_k, mask=m_cap, other=-float("inf")).to(tl.float32)
    fvals = tl.where(fvals == fvals, fvals, -float("inf"))
    fids = tl.load(TOP_IDS + frow * K_CAP + offs_k, mask=m_cap, other=-1).to(tl.int32)
    fm_k = m_cap & (offs_k < req_k)
    fvals_k = tl.where(fm_k, fvals / temp, -float("inf"))
    if HAS_GLOBAL_Z:
        fgmax = tl.load(GLOBAL_MAX + frow).to(tl.float32)
        fgz = tl.load(GLOBAL_Z + frow).to(tl.float32)
        fvmax_loc = tl.max(fvals_k, axis=0)
        fvmax = tl.where(unbounded_k, fgmax, fvmax_loc)
        fvmax_ok = (fvmax > -float("inf")) & (fvmax < float("inf"))
        fexps = tl.where(fm_k & fvmax_ok & (fvals_k > -float("inf")), tl.exp(fvals_k - tl.where(fvmax_ok, fvmax, 0.0)), 0.0)
        fdenom = tl.where(unbounded_k, fgz, tl.sum(fexps, axis=0))
    else:
        fvmax = tl.max(fvals_k, axis=0)
        fvmax_ok = (fvmax > -float("inf")) & (fvmax < float("inf"))
        fexps = tl.where(fm_k & fvmax_ok & (fvals_k > -float("inf")), tl.exp(fvals_k - tl.where(fvmax_ok, fvmax, 0.0)), 0.0)
        fdenom = tl.sum(fexps, axis=0)
    fprobs = fexps / tl.maximum(fdenom, 1e-20)
    fcsum = tl.cumsum(fprobs, axis=0)
    fkeep_p = fm_k & ((fcsum - fprobs) < req_p)
    fprobs_p = tl.where(fkeep_p, fprobs, 0.0)

    res_p = tl.where((rej_cand >= 0) & (fids == rej_cand), 0.0, fprobs_p)
    res_sum = tl.sum(res_p, axis=0)
    use_p = tl.where(
        res_sum > 1e-12,
        res_p / tl.maximum(res_sum, 1e-20),
        fprobs_p / tl.maximum(tl.sum(fprobs_p, axis=0), 1e-20),
    )

    cf = tl.load(COINS_FINAL + b).to(tl.float32)
    rcdf = tl.cumsum(use_p, axis=0)
    hit = (use_p > 0.0) & (rcdf >= cf)
    best_pos = tl.min(tl.where(hit, offs_k, BLOCK_K), axis=0)
    best_pos = tl.where(best_pos < BLOCK_K, best_pos, 0)
    bonus_tok = tl.sum(tl.where(offs_k == best_pos, fids, 0), axis=0)

    if (last_global >= 0) & (last_global < n_rows):
        tl.store(PREDICTS + last_global, bonus_tok)
    tl.store(ACCEPT_NUM + b, num_acc)


def _patch_target_logits_processors_in_tree(root: nn.Module) -> int:
    from sglang.srt.distributed import get_tensor_model_parallel_world_size
    from sglang.srt.layers.logits_processor import LogitsProcessor

    tp_size = int(get_tensor_model_parallel_world_size())
    if tp_size <= 1:
        return 0

    patched = 0
    for mod in root.modules():
        if not isinstance(mod, LogitsProcessor):
            continue
        if getattr(mod, "_fastpath_target_lp_patched", False):
            continue
        can_shard = (
            bool(mod.do_tensor_parallel_all_gather)
            and not bool(mod.do_tensor_parallel_all_gather_dp_attn)
            and not bool(mod.use_attn_tp_group)
            and not bool(mod.final_logit_softcapping)
            and int(mod.vocab_size) % tp_size == 0
        )
        if not can_shard:
            continue

        orig_get_logits = mod._get_logits

        def _make_sharded_get_logits(lp: LogitsProcessor, orig_fn):
            def _fast_get_logits(
                hidden_states: torch.Tensor,
                lm_head,
                logits_metadata,
                embedding_bias: Optional[torch.Tensor] = None,
                use_logits_buffer: bool = True,
            ) -> torch.Tensor:
                if (
                    use_logits_buffer
                    and logits_metadata.forward_mode.is_target_verify()
                    and not getattr(logits_metadata, "return_logprob", False)
                ):
                    hs, _ = lp._gather_dp_attn_hidden_states(hidden_states, logits_metadata)
                    logits = lp._compute_lm_head(hs, lm_head, embedding_bias)
                    if lp.logit_scale is not None:
                        logits.mul_(lp.logit_scale)
                    return logits
                return orig_fn(
                    hidden_states,
                    lm_head,
                    logits_metadata,
                    embedding_bias=embedding_bias,
                    use_logits_buffer=use_logits_buffer,
                )

            return _fast_get_logits

        mod._get_logits = _make_sharded_get_logits(mod, orig_get_logits)
        mod._fastpath_target_lp_patched = True
        patched += 1
    return patched


@triton.jit
def _apply_broadcast_vocab_mods_inplace_kernel(
    LOGITS,         # [BS * D_NUM, VOCAB] fp32/bf16 mutable
    ADD_PEN,        # [BS, VOCAB] fp32/bf16 (or dummy when HAS_ADD == False)
    SCALE_PEN,      # [BS, VOCAB] fp32/bf16 (or dummy when HAS_SCALE == False)
    BIAS,           # [BS, VOCAB] fp32/bf16 (or dummy when HAS_BIAS == False)
    STRIDE_L,
    STRIDE_ADD,
    STRIDE_SCALE,
    STRIDE_BIAS,
    VOCAB_SIZE,
    D_NUM: tl.constexpr,
    HAS_ADD: tl.constexpr,
    HAS_SCALE: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    pid_v = tl.program_id(0).to(tl.int64)
    row = tl.program_id(1).to(tl.int64)
    req_idx = row // D_NUM
    cols = pid_v * BLOCK_V + tl.arange(0, BLOCK_V)
    m = cols < VOCAB_SIZE

    l_ptrs = LOGITS + row * STRIDE_L + cols
    x = tl.load(l_ptrs, mask=m, other=0.0).to(tl.float32)
    if HAS_ADD:
        x = x + tl.load(ADD_PEN + req_idx * STRIDE_ADD + cols, mask=m, other=0.0).to(tl.float32)
    if HAS_SCALE:
        sp = tl.load(SCALE_PEN + req_idx * STRIDE_SCALE + cols, mask=m, other=1.0).to(tl.float32)
        x = tl.where(x < 0.0, x * sp, x / sp)
    if HAS_BIAS:
        x = x + tl.load(BIAS + req_idx * STRIDE_BIAS + cols, mask=m, other=0.0).to(tl.float32)
    tl.store(l_ptrs, x, mask=m)


def apply_broadcast_vocab_mods_inplace(
    logits: Tensor,
    d_num: int,
    acc_additive_penalties: Optional[Tensor] = None,
    acc_scaling_penalties: Optional[Tensor] = None,
    logit_bias: Optional[Tensor] = None,
) -> None:
    has_add = acc_additive_penalties is not None
    has_scale = acc_scaling_penalties is not None
    has_bias = logit_bias is not None
    if not (has_add or has_scale or has_bias):
        return
    if logits.ndim != 2 or int(logits.stride(1)) != 1:
        raise ValueError(f"logits must be 2D with unit inner stride, got shape={tuple(logits.shape)} stride={logits.stride()}")
    n_rows, vocab_size = int(logits.shape[0]), int(logits.shape[1])
    if n_rows <= 0 or vocab_size <= 0:
        return
    d_num_i = int(d_num)
    if d_num_i <= 0:
        raise ValueError(f"d_num must be > 0, got {d_num_i}")
    req_rows = (n_rows + d_num_i - 1) // d_num_i

    def _validate_mod(name: str, t: Optional[Tensor]) -> Tensor:
        if t is None:
            return logits
        if t.ndim != 2 or int(t.shape[1]) < vocab_size or int(t.shape[0]) < req_rows:
            raise ValueError(
                f"{name} shape {tuple(t.shape)} incompatible with req_rows={req_rows}, vocab_size={vocab_size}"
            )
        if int(t.stride(1)) != 1:
            t = t.contiguous()
        return t

    add_t = _validate_mod("acc_additive_penalties", acc_additive_penalties)
    scale_t = _validate_mod("acc_scaling_penalties", acc_scaling_penalties)
    bias_t = _validate_mod("logit_bias", logit_bias)
    block_v = 1024
    _apply_broadcast_vocab_mods_inplace_kernel[(triton.cdiv(vocab_size, block_v), n_rows)](
        logits,
        add_t,
        scale_t,
        bias_t,
        logits.stride(0),
        add_t.stride(0) if has_add else 0,
        scale_t.stride(0) if has_scale else 0,
        bias_t.stride(0) if has_bias else 0,
        vocab_size,
        D_NUM=d_num_i,
        HAS_ADD=has_add,
        HAS_SCALE=has_scale,
        HAS_BIAS=has_bias,
        BLOCK_V=block_v,
        num_warps=4,
    )


class _VerifyStageBreadcrumb:
    """Rank-local enqueue markers. Only the watchdog queries device progress."""

    _STAGES = ("post_graph", "post_topk", "post_pack", "post_gather", "post_verify")

    def __init__(self, rank: int, threshold: float):
        self.rank = rank
        self.threshold = threshold
        self.events = {
            name: torch.cuda.Event(enable_timing=False)
            for name in self._STAGES
        }
        self.state = {}
        self.reported_step = 0

    def begin(self, bs: int, n_rows: int, is_sharded: bool, branch: str = "init"):
        state = {
            "step": self.state.get("step", 0) + 1,
            "branch": branch,
            "bs": bs, "n_rows": n_rows, "k_cap": 0, "is_sharded": is_sharded,
            "ts_mono": time.monotonic(), "recorded": (), "returned": False,
        }
        self.state = state
        self.record("post_graph")
        return state

    def record(self, stage: str):
        self.events[stage].record()
        self.state["recorded"] = self.state["recorded"] + (stage,)

    def finish(self, state_ref):
        if state_ref is not None and state_ref is self.state:
            try:
                self.record("post_verify")
            except Exception:
                pass
            state_ref["returned"] = True

    def stall_line(self, now: float):
        state = self.state
        if not state or self.reported_step == state["step"]:
            return None
        elapsed = now - state["ts_mono"]
        if elapsed < self.threshold:
            return None
        recorded, returned = state["recorded"], state["returned"]
        recorded_set = set(recorded)
        statuses = {}
        for stage, event in self.events.items():
            if stage not in recorded_set:
                statuses[stage] = "unrecorded"
                continue
            try:
                statuses[stage] = event.query()
            except Exception as exc:
                statuses[stage] = f"query_error({type(exc).__name__})"
        # The serving thread can advance while a driver query releases the GIL.
        if state is not self.state or (recorded, returned) != (state["recorded"], state["returned"]):
            return None
        self.reported_step = state["step"]
        if returned and "post_verify" in recorded_set and all(statuses[s] is True for s in recorded):
            return None  # A completed batch can be followed by a long idle period.
        fields = " ".join(
            f"{k}={state.get(k, '')}" for k in ("step", "bs", "n_rows", "k_cap", "is_sharded", "branch")
        )
        stages = " ".join(f"{k}={v}" for k, v in statuses.items())
        return f"[verify_stall] rank={self.rank} pid={os.getpid()} {fields} elapsed_s={elapsed:.1f} {stages}"

    def watch(self):
        while True:
            time.sleep(15)
            line = self.stall_line(time.monotonic())
            if line:
                print(line, file=sys.stderr, flush=True)


def _patch_eagle_verify_sampler() -> None:
    from flashinfer import topk as fi_topk
    from sglang.srt.distributed import get_tp_group, tensor_model_parallel_all_gather
    from sglang.srt.layers.dp_attention import is_dp_attention_enabled
    from sglang.srt.runtime_context import get_parallel, get_spec
    from sglang.srt.speculative import eagle_utils, eagle_worker_common
    from sglang.srt.speculative.spec_utils import SIMULATE_ACC_LEN

    if getattr(eagle_utils, "_fastpath_eagle_sample_patched", False):
        return

    orig_eagle_sample = eagle_utils.eagle_sample
    verify_coins_fn = eagle_utils._verify_coins

    def _materialize_full_fp32_logits_if_sharded(logits_output, sampling_info, world_size: int) -> Tensor:
        ntl = logits_output.next_token_logits
        if (
            world_size > 1
            and ntl is not None
            and ntl.is_cuda
            and ntl.ndim == 2
            and int(ntl.shape[1]) * world_size == int(sampling_info.vocab_size)
        ):
            full = tensor_model_parallel_all_gather(ntl)[:, : int(sampling_info.vocab_size)].float()
            logits_output.next_token_logits = full
            return full
        return ntl

    trace_enabled = os.environ.get("SGLANG_VERIFY_STAGE_BREADCRUMB", "1") == "1"
    breadcrumb = None
    _is_capturing = getattr(torch.cuda, "is_current_stream_capturing", None)

    def _fast_eagle_sample(verify_input, batch, logits_output, grammar_mask=None, _call_state_out=None):
        nonlocal breadcrumb
        tp_group = get_parallel().attn_tp_group if is_dp_attention_enabled() else get_tp_group()
        world_size = int(tp_group.world_size)
        tp_rank = int(tp_group.rank_in_group)
        sampling_info = batch.sampling_info

        next_token_logits = logits_output.next_token_logits
        bs = len(batch.seq_lens) if batch.seq_lens is not None else 0
        shard_vocab = int(next_token_logits.shape[1]) if (next_token_logits is not None and next_token_logits.ndim == 2) else 0
        is_sharded = world_size > 1 and shard_vocab * world_size == int(sampling_info.vocab_size)
        trace = None
        capturing = bool(_is_capturing()) if callable(_is_capturing) else False
        if trace_enabled and not capturing and next_token_logits is not None and next_token_logits.is_cuda:
            if breadcrumb is None:
                threshold = float(os.environ.get("SGLANG_VERIFY_STALL_LOG_SEC", "90"))
                breadcrumb = _VerifyStageBreadcrumb(tp_rank, threshold)
                threading.Thread(target=breadcrumb.watch, name="verify-stage-watchdog", daemon=True).start()
            trace = breadcrumb
            call_state = trace.begin(
                bs,
                int(next_token_logits.shape[0]) if next_token_logits.ndim >= 1 else 0,
                is_sharded,
            )
            if _call_state_out is not None:
                _call_state_out.append(call_state)

        if batch.forward_mode.is_idle():
            if trace is not None:
                trace.state["branch"] = "idle"
            _materialize_full_fp32_logits_if_sharded(logits_output, sampling_info, world_size)
            return orig_eagle_sample(verify_input, batch, logits_output, grammar_mask)

        if getattr(batch, "return_logprob", False):
            if trace is not None:
                trace.state["branch"] = "return_logprob"
            _materialize_full_fp32_logits_if_sharded(logits_output, sampling_info, world_size)
            return orig_eagle_sample(verify_input, batch, logits_output, grammar_mask)

        reqs = getattr(batch, "reqs", None)
        d_num = int(verify_input.draft_token_num)
        max_depth = int(verify_input.max_tree_depth)
        spec_cfg = get_spec()
        has_vocab_mods = (
            (sampling_info.acc_additive_penalties is not None)
            or (sampling_info.acc_scaling_penalties is not None)
            or (sampling_info.logit_bias is not None)
            or (grammar_mask is not None)
        )
        # Fast-path A: Sharded Greedy TARGET_VERIFY (eliminates 31.8MB+ NCCL RING_LL AllGather +
        # 3x full-vocab FP32 sweeps -> 512B AllGather + 1-warp exact chain verify on all ranks!)
        if (
            sampling_info.is_all_greedy
            and is_sharded
            and (not has_vocab_mods)
            and (SIMULATE_ACC_LEN <= 0)
            and (not spec_cfg.speculative_use_rejection_sampling)
            and int(verify_input.tree_topk) == 1
            and bs > 0
            and (2 <= d_num <= 8)
            and (max_depth == d_num)
            and next_token_logits.is_cuda
            and next_token_logits.ndim == 2
            and int(next_token_logits.shape[0]) == bs * d_num
            and tuple(verify_input.retrieve_index.shape) == (bs, d_num)
            and os.environ.get("SGLANG_FASTPATH_SHARD_GREEDY_VERIFY", "1") == "1"
        ):
            if trace is not None:
                trace.state["branch"] = "greedy"
            device = batch.device
            n_rows = bs * d_num
            total_ints = bs * (d_num + max_depth + 1)
            target_ids = sharded_argmax_allgather(
                next_token_logits,
                tp_rank=tp_rank,
                world_size=world_size,
                all_gather_fn=tensor_model_parallel_all_gather,
                out_dtype=torch.int32,
            )
            packed = torch.zeros((total_ints,), dtype=torch.int32, device=device)
            predict = packed[:n_rows]
            accept_index = packed[n_rows : bs * (d_num + max_depth)].view(bs, max_depth)
            num_correct_drafts = packed[bs * (d_num + max_depth) :]
            candidates = verify_input.draft_token.reshape(bs, d_num).contiguous()
            _fused_chain_greedy_verify_kernel[(bs,)](
                target_ids,
                candidates,
                verify_input.retrieve_index.contiguous(),
                predict,
                accept_index,
                num_correct_drafts,
                D=d_num,
                MAX_DEPTH=max_depth,
                num_warps=1,
            )
            return predict, num_correct_drafts + 1, accept_index

        shard_topp_enabled = os.environ.get("SGLANG_FASTPATH_SHARD_VERIFY_TOPP", "0") == "1"
        has_unbounded_k = (
            reqs is not None
            and any(int(r.sampling_params.top_k) <= 0 or int(r.sampling_params.top_k) > 64 for r in reqs)
        )
        top_k_or_topp_ok = False
        if reqs is not None and len(reqs) == bs:
            if not has_unbounded_k:
                top_k_or_topp_ok = all(0.0 < float(r.sampling_params.top_p) <= 1.0 for r in reqs)
            elif (
                shard_topp_enabled
                and is_sharded
                and (not has_vocab_mods)
                and all(
                    (1 <= int(r.sampling_params.top_k) <= 64)
                    or (0.0 < float(r.sampling_params.top_p) <= 1.0)
                    for r in reqs
                )
            ):
                top_k_or_topp_ok = True

        can_fast = (
            (not sampling_info.is_all_greedy)
            and (SIMULATE_ACC_LEN <= 0)
            and (not spec_cfg.speculative_use_rejection_sampling)
            and (not sampling_info.need_min_p_sampling)
            and int(verify_input.tree_topk) == 1
            and bs > 0
            and reqs is not None
            and len(reqs) == bs
            and (2 <= d_num <= 8)
            and (max_depth == d_num)
            and next_token_logits.is_cuda
            and next_token_logits.ndim == 2
            and int(next_token_logits.shape[0]) == bs * d_num
            and tuple(verify_input.retrieve_index.shape) == (bs, d_num)
            and top_k_or_topp_ok
        )
        if not can_fast:
            if trace is not None:
                trace.state["branch"] = "fallback"
            _materialize_full_fp32_logits_if_sharded(logits_output, sampling_info, world_size)
            return orig_eagle_sample(verify_input, batch, logits_output, grammar_mask)

        device = batch.device
        temps_1d = sampling_info.temperatures.reshape(-1).contiguous()

        if is_sharded and has_unbounded_k:
            # Fast-path B (P3_2v2): Zero-sync, zero-fallback 2-stage 16-bit BF16 radix sharded top_p!
            # Handles pure unbounded top_k (<=0 or >=vocab_size) and top_p in (0, 1] with 0 .item() syncs.
            all_unbounded_topp = (
                next_token_logits.dtype == torch.bfloat16
                and all(
                    (int(r.sampling_params.top_k) <= 0 or int(r.sampling_params.top_k) >= int(sampling_info.vocab_size))
                    and (0.0 < float(r.sampling_params.top_p) <= 1.0)
                    for r in reqs
                )
            )
            if all_unbounded_topp:
                if trace is not None:
                    trace.state["branch"] = "radix_topp"
                from sparseattn.decode.radix_sharded_topp import sharded_radix_topp_eagle_verify

                candidates = verify_input.draft_token.reshape(bs, d_num)
                coins, coins_for_final_sampling = verify_coins_fn(
                    sampling_info=sampling_info,
                    seq_lens=batch.seq_lens,
                    draft_token_num=d_num,
                    candidates=candidates,
                    device=device,
                )

                def _ar_fp32(t: Tensor) -> Tensor:
                    return tp_group.all_reduce(t)

                def _bcast_rank0(t: Tensor) -> Tensor:
                    tp_group.broadcast(t, src=0)
                    return t

                return sharded_radix_topp_eagle_verify(
                    sharded_logits=next_token_logits,
                    temps_1d=temps_1d,
                    top_ps_1d=sampling_info.top_ps.reshape(-1).contiguous(),
                    candidates=candidates,
                    retr_idx=verify_input.retrieve_index,
                    coins=coins,
                    coins_final=coins_for_final_sampling,
                    thresh_single=float(spec_cfg.speculative_accept_threshold_single),
                    thresh_acc=float(spec_cfg.speculative_accept_threshold_acc),
                    tp_rank=tp_rank,
                    world_size=world_size,
                    vocab_size=int(sampling_info.vocab_size),
                    max_depth=max_depth,
                    all_gather_fn=tensor_model_parallel_all_gather,
                    all_reduce_fn=_ar_fp32,
                    broadcast_fn=_bcast_rank0,
                )

            # Mixed batch (some top_k<=64 + some unbounded top_p): safe exact fallback
            if trace is not None:
                trace.state["branch"] = "mixed_fallback"
            _materialize_full_fp32_logits_if_sharded(logits_output, sampling_info, world_size)
            return orig_eagle_sample(verify_input, batch, logits_output, grammar_mask)

        total_ints = bs * (d_num + max_depth + 1)
        n_rows = bs * d_num
        max_k = max(int(r.sampling_params.top_k) for r in reqs)
        k_cap = max(16, max_k)
        block_k = 32 if k_cap <= 32 else 64
        if trace is not None:
            trace.state["branch"] = "bounded_topk"
            trace.state["k_cap"] = k_cap

        if is_sharded and has_vocab_mods:
            next_token_logits = _materialize_full_fp32_logits_if_sharded(
                logits_output, sampling_info, world_size
            )
            is_sharded = False

        global_max = temps_1d  # placeholder tensor when HAS_GLOBAL_Z=False
        global_z = temps_1d
        top_vals = None
        top_ids = None

        if is_sharded:
            # Each TP rank extracts Top-K on its local BF16 shard [72, 62080] (29.9 us),
            # then All-Gathers only [72, 2 * k_cap] FP32 (46 KB total vs 35.76 MB)!
            local_vals, local_ids = fi_topk.top_k(
                next_token_logits, k_cap, sorted=False, deterministic=False
            )
            if trace is not None:
                trace.record("post_topk")
            local_packed = torch.empty((n_rows, 2 * k_cap), dtype=torch.float32, device=device)
            _pack_local_topk_fp32_kernel[(n_rows,)](
                local_vals,
                local_ids,
                local_packed,
                tp_rank * shard_vocab,
                K_CAP=k_cap,
                BLOCK_K=block_k,
                num_warps=1,
            )
            if trace is not None:
                trace.record("post_pack")
            gathered_packed = tensor_model_parallel_all_gather(local_packed)
            if trace is not None:
                trace.record("post_gather")
        else:
            gathered_packed = None

        # CRITICAL: All TP ranks must call verify_coins_fn in lockstep!
        # SGLang's target prefill Sampler.forward() relies on synchronized global
        # PyTorch CUDA Philox RNG across TP ranks (SYNC_TOKEN_IDS_ACROSS_TP=False).
        candidates = verify_input.draft_token.reshape(bs, d_num).contiguous()
        coins, coins_for_final_sampling = verify_coins_fn(
            sampling_info=sampling_info,
            seq_lens=batch.seq_lens,
            draft_token_num=d_num,
            candidates=candidates,
            device=device,
        )

        if tp_rank == 0:
            if is_sharded:
                g4 = gathered_packed.view(n_rows, world_size, 2, k_cap)
                cand_vals = g4[:, :, 0, :].reshape(n_rows, world_size * k_cap)
                cand_ids = g4[:, :, 1, :].reshape(n_rows, world_size * k_cap).view(torch.int32)
                top_vals, rel_idx = torch.topk(
                    cand_vals, k_cap, dim=-1, largest=True, sorted=True
                )
                top_ids = torch.gather(cand_ids, 1, rel_idx)
            else:
                # Apply presence/repetition/bias/grammar ONLY on Rank 0 (Ranks 1..3 never read logits!),
                # fused into 1 coalesced broadcast pass with zero 71.5 MB repeat_interleave allocation!
                if has_vocab_mods:
                    apply_broadcast_vocab_mods_inplace(
                        next_token_logits,
                        d_num=d_num,
                        acc_additive_penalties=sampling_info.acc_additive_penalties,
                        acc_scaling_penalties=sampling_info.acc_scaling_penalties,
                        logit_bias=sampling_info.logit_bias,
                    )
                    if grammar_mask is not None:
                        grammar_mask.apply(next_token_logits)
                # Unlock Hopper SM90 `topk_clusters_exact` (`deterministic=False, sorted=False`,
                # 86.9 us vs 165.5 us) and sort only the tiny [n_rows, k_cap] output!
                raw_vals, raw_ids = fi_topk.top_k(
                    next_token_logits, k_cap, sorted=False, deterministic=False
                )
                if trace is not None:
                    trace.record("post_topk")
                clean_vals = torch.nan_to_num(raw_vals.float(), nan=-float("inf"))
                top_vals, sort_idx = torch.sort(clean_vals, dim=-1, descending=True)
                top_ids = torch.gather(raw_ids, 1, sort_idx)

            packed = torch.zeros((total_ints,), dtype=torch.int32, device=device)
            predict = packed[:n_rows]
            accept_index = packed[n_rows : bs * (d_num + max_depth)].view(bs, max_depth)
            num_correct_drafts = packed[bs * (d_num + max_depth) :]

            _fused_chain_target_only_verify_from_topk_kernel[(bs,)](
                top_vals,
                top_ids,
                temps_1d,
                sampling_info.top_ks,
                sampling_info.top_ps,
                candidates,
                verify_input.retrieve_index.contiguous(),
                coins,
                coins_for_final_sampling,
                predict,
                accept_index,
                num_correct_drafts,
                global_max,
                global_z,
                float(spec_cfg.speculative_accept_threshold_single),
                float(spec_cfg.speculative_accept_threshold_acc),
                D=d_num,
                MAX_DEPTH=max_depth,
                K_CAP=k_cap,
                BLOCK_K=block_k,
                HAS_GLOBAL_Z=False,
                num_warps=1,
            )
        else:
            packed = torch.empty((total_ints,), dtype=torch.int32, device=device)
            predict = packed[:n_rows]
            accept_index = packed[n_rows : bs * (d_num + max_depth)].view(bs, max_depth)
            num_correct_drafts = packed[bs * (d_num + max_depth) :]

        if world_size > 1:
            tp_group.broadcast(packed, src=0)
        return predict, num_correct_drafts + 1, accept_index

    def tracked_sample(verify_input, batch, logits_output, grammar_mask=None):
        call_state_out = []
        try:
            return _fast_eagle_sample(
                verify_input, batch, logits_output, grammar_mask, _call_state_out=call_state_out
            )
        finally:
            if breadcrumb is not None and call_state_out:
                breadcrumb.finish(call_state_out[0])

    sampler = tracked_sample if trace_enabled else _fast_eagle_sample
    eagle_utils.eagle_sample = sampler
    eagle_worker_common.eagle_sample = sampler
    try:
        from sglang.srt.speculative import ngram_worker

        if hasattr(ngram_worker, "eagle_sample"):
            ngram_worker.eagle_sample = sampler
    except Exception:
        pass
    eagle_utils._fastpath_eagle_sample_patched = True
    print(
        f"[sglang_qwen38_fastpath] Patched eagle_sample with Rank-0 Broadcast Mods + SM90 Cluster Top-K + 1-Warp Verify (pid={os.getpid()})",
        flush=True,
    )


def _patch_de_graph_wrapper() -> None:
    from sglang.srt.distributed import (
        get_tensor_model_parallel_rank,
        get_tensor_model_parallel_world_size,
    )
    from sglang.srt.layers.logits_processor import LogitsProcessorOutput
    from sglang.srt.speculative.eagle_worker_v2 import EAGLEDraftExtendCudaGraphRunner

    if getattr(EAGLEDraftExtendCudaGraphRunner, "_fastpath_pruned_de_patched", False):
        return
    orig_de_capture_one = EAGLEDraftExtendCudaGraphRunner.capture_one_shape
    orig_de_execute = EAGLEDraftExtendCudaGraphRunner.execute

    def _patched_de_capture_one_shape(self, *args, **kwargs):
        global _IN_DE_GRAPH_CAPTURE, _LAST_DE_CAPTURE_PRUNED
        _IN_DE_GRAPH_CAPTURE = True
        _LAST_DE_CAPTURE_PRUNED = False
        try:
            res = orig_de_capture_one(self, *args, **kwargs)
        finally:
            _IN_DE_GRAPH_CAPTURE = False
        if _LAST_DE_CAPTURE_PRUNED:
            self._fastpath_pruned_de_graph = True
        return res

    def _patched_de_execute(self, forward_batch):
        out = orig_de_execute(self, forward_batch)
        ntl = out.next_token_logits
        hs = out.hidden_states
        vocab_size = int(getattr(self.model_runner.model_config, "vocab_size", 0))
        tp_size = int(get_tensor_model_parallel_world_size())
        tp_rank = int(get_tensor_model_parallel_rank())
        sharded_meta = (
            (tp_rank, tp_size, vocab_size)
            if (
                ntl is not None
                and isinstance(ntl, Tensor)
                and ntl.ndim == 2
                and tp_size > 1
                and vocab_size > 0
                and int(ntl.shape[1]) * tp_size == vocab_size
            )
            else None
        )
        if getattr(self, "_fastpath_pruned_de_graph", False):
            raw_bs = int(self.raw_bs)
            return LogitsProcessorOutput(
                next_token_logits=(
                    _PreSelectedDraftLogits(ntl[:raw_bs], sharded_meta=sharded_meta)
                    if ntl is not None
                    else None
                ),
                hidden_states=(
                    _PreSelectedDraftLogits(hs[:raw_bs]) if hs is not None else None
                ),
            )
        if sharded_meta is not None:
            return LogitsProcessorOutput(
                next_token_logits=_ShardedArgmaxProxy(ntl, *sharded_meta),
                hidden_states=hs,
            )
        return out

    EAGLEDraftExtendCudaGraphRunner.capture_one_shape = _patched_de_capture_one_shape
    EAGLEDraftExtendCudaGraphRunner.execute = _patched_de_execute
    EAGLEDraftExtendCudaGraphRunner._fastpath_pruned_de_patched = True


def _patch_eagle_draft_extend_cuda_graph() -> None:
    import time as _time
    from sglang.srt.environ import envs as sgl_envs
    from sglang.srt.layers.attention.flashattention_backend import FlashAttentionBackend
    from sglang.srt.model_executor.cuda_graph_config import (
        Backend,
        Phase,
        check_cuda_graph_backend,
    )
    from sglang.srt.speculative.eagle_worker_v2 import (
        EAGLEDraftExtendCudaGraphRunner,
        EagleDraftWorker,
    )
    from sglang.srt.utils import get_available_gpu_memory

    if getattr(EagleDraftWorker, "_fastpath_fa3_draft_extend_cg_patched", False):
        return

    _patch_de_graph_wrapper()

    orig_draft = EagleDraftWorker.draft

    def _patched_draft(self, batch):
        # When speculative_num_steps == 1 (MTP-1), draft_forward executes zero
        # model layers (token 1 was already emitted by DRAFT_EXTEND); bypass the
        # no-op EAGLEDraftCudaGraphRunner replay + buffer padding overhead.
        if int(getattr(self, "speculative_num_steps", 0)) == 1 and self.cuda_graph_runner is not None:
            saved_cgr = self.cuda_graph_runner
            self.cuda_graph_runner = None
            try:
                return orig_draft(self, batch)
            finally:
                self.cuda_graph_runner = saved_cgr
        return orig_draft(self, batch)

    EagleDraftWorker.draft = _patched_draft

    orig_capture = EagleDraftWorker._capture_cuda_graphs

    def _patched_capture_cuda_graphs(self):
        orig_capture(self)
        if self.cuda_graph_runner_for_draft_extend is not None:
            return
        if check_cuda_graph_backend(Phase.DECODE, Backend.DISABLED):
            return
        if sgl_envs.SGLANG_DISABLE_DRAFT_EXTEND_CUDA_GRAPH.get():
            return
        de_be = self.draft_extend_attn_backend
        if de_be is None:
            return
        inner_be = getattr(de_be, "full_attn_backend", None) or getattr(de_be, "attn_backend", None) or de_be
        if not isinstance(inner_be, FlashAttentionBackend):
            return
        tic = _time.perf_counter()
        before_mem = get_available_gpu_memory(self.device, self.gpu_id)
        print(
            f"[sglang_qwen38_fastpath] Capturing FA3 EAGLEDraftExtendCudaGraphRunner "
            f"(num_tokens_per_req={self.speculative_num_draft_tokens}, avail_mem={before_mem:.2f} GB, pid={os.getpid()})...",
            flush=True,
        )
        self.cuda_graph_runner_for_draft_extend = EAGLEDraftExtendCudaGraphRunner(self)
        after_mem = get_available_gpu_memory(self.device, self.gpu_id)
        dt = _time.perf_counter() - tic
        self._specialized_graph_memory_usage["draft_extend"] = (
            self._specialized_graph_memory_usage.get("draft_extend", 0.0) + before_mem - after_mem
        )
        self._specialized_graph_time_usage["draft_extend"] = (
            self._specialized_graph_time_usage.get("draft_extend", 0.0) + dt
        )
        print(
            f"[sglang_qwen38_fastpath] Captured FA3 EAGLEDraftExtendCudaGraphRunner in {dt:.2f}s "
            f"(mem={before_mem - after_mem:.2f} GB, avail={after_mem:.2f} GB, pid={os.getpid()})",
            flush=True,
        )

    EagleDraftWorker._capture_cuda_graphs = _patched_capture_cuda_graphs
    EagleDraftWorker._fastpath_fa3_draft_extend_cg_patched = True
