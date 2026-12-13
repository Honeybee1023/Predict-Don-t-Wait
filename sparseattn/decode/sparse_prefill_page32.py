"""Page-32 Hopper FA3 Sparse Prefill for SGLang Qwen3.8-27B EXTEND batches.

Uses SGLang's native `sgl_kernel.flash_attn.flash_attn_with_kvcache(..., causal=True)`
with Page-32 selected KV tables (`K=4096` -> `M=128` pages per `q_blk=64` query block).

Key properties:
  - Compatible with SGLang's `page_size=1` KV cache & RadixCache (zero change to decode!)
  - Zero-copy KV when `prefix_len == 0` and `ext_len % 32 == 0` under TP=4 (`G=1`),
    and a ~15us contiguous gather when `prefix_len > 0` (chunked / warm-KV multi-turn extend).
  - 100% exact bottom-right causality for ARBITRARY `prefix_len` and `ext_len`
    (including unaligned `prefix_len % 32 != 0` and partial tail blocks `ext_len % 64 != 0`).
  - Supports both FP8 (`float8_e4m3fn` + `ik_scale_pool`) and BF16 `ik_pool`.
  - Pair-shared plan: leader layer builds the Page-32 `page_table` plan ONCE per pair;
    follower layer reuses it with zero extra indexer/scoring work.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Tuple

import torch
from torch import Tensor


@dataclass
class ReqPage32Plan:
    req_slot: int
    q_off: int
    pref_l: int
    ext_l: int
    tot_l: int
    use_sparse: bool
    tok_locs: Optional[Tensor] = None             # [tot_l] int64
    full_page_table: Optional[Tensor] = None      # [G * N_full, M] int32
    full_seqlens: Optional[Tensor] = None         # [G * N_full] int32
    n_full: int = 0
    rem_page_table: Optional[Tensor] = None       # [G, M] int32
    rem_seqlens: Optional[Tensor] = None          # [G] int32
    rem_len: int = 0
    n_pages: int = 0


def _apply_rope_2d(
    x: Tensor,
    cos: Tensor,
    sin: Tensor,
    rope_dim: int,
    sign: float = 1.0,
) -> Tensor:
    if rope_dim <= 0:
        return x
    half = rope_dim // 2
    x1 = x[..., :half]
    x2 = x[..., half:rope_dim]
    c = cos.to(x.dtype)
    s = (sin * sign).to(x.dtype)
    y1 = x1 * c - x2 * s
    y2 = x2 * c + x1 * s
    if rope_dim < x.shape[-1]:
        return torch.cat([y1, y2, x[..., rope_dim:]], dim=-1)
    return torch.cat([y1, y2], dim=-1)


def _score_activation(dots: Tensor, w: Tensor, act_mode: int) -> Tensor:
    """Compute per-head aggregated score from `dots` [G, R, Q, P] and `w` [G, R, Q, 1]."""
    if act_mode == 1:
        # Mean + LSE (default for s2_ti_rope64_d128_muon_1e3_tok64M.pt)
        u = dots * w
        return 0.5 * u.mean(dim=1) + 0.5 * torch.logsumexp(u, dim=1)
    elif act_mode == 0:
        return (torch.relu(dots) * w).sum(dim=1)
    elif act_mode == 2:
        return (dots * w).sum(dim=1)
    elif act_mode == 3:
        return (torch.nn.functional.silu(dots) * w).sum(dim=1)
    elif act_mode == 4:
        return torch.logsumexp(dots * w, dim=1)
    else:
        return (dots * w).amax(dim=1)


def _select_blocks_general(
    mode: str,
    iq_r: Tensor,             # [e_l, G, R, D] BF16 (post-RoPE)
    iw_r: Tensor,             # [e_l, G, R] FP32
    k_pages: Tensor,          # [G, N_pages, D] BF16 (center-RoPE)
    rope_cos: Optional[Tensor],
    rope_sin: Optional[Tensor],
    rope_dim: int,
    pref_l: int,
    q_blk: int,
    page_size: int,
    k_keep: int,
    local_window: int,
    act_mode: int,
) -> Tuple[Optional[Tensor], Optional[Tensor], int, Optional[Tensor], Optional[Tensor], int]:
    """Build exact-causality Page-32 tables for full q_blk blocks + optional partial tail block."""
    dev = iq_r.device
    e_l, G, R, D = iq_r.shape
    N_pages = int(k_pages.shape[1])
    M = max(4, k_keep // page_size)
    local_blks = max(1, local_window // page_size)
    p_idx = torch.arange(N_pages, device=dev, dtype=torch.int32)

    def _build_for_ranges(
        q_slice: Tensor,        # [N_b, L_q, G, R, D]
        w_slice: Tensor,        # [N_b, L_q, G, R]
        abs_starts: Tensor,     # [N_b] int64
        L_q: int,
    ) -> Tuple[Tensor, Tensor]:
        N_b = int(q_slice.shape[0])
        if mode == "dual_center" and rope_dim > 0 and rope_cos is not None and rope_sin is not None:
            pos_q = abs_starts[:, None] + torch.arange(L_q, device=dev, dtype=torch.int64)[None, :]
            half = rope_dim // 2
            c_q = rope_cos[pos_q].view(N_b, L_q, 1, 1, half)
            s_q = rope_sin[pos_q].view(N_b, L_q, 1, 1, half)
            q_un = _apply_rope_2d(q_slice, c_q, s_q, rope_dim, sign=-1.0)
            q_mean = q_un.mean(dim=1)  # [N_b, G, R, D]
            pos_qm = (abs_starts + L_q // 2).clamp(0, rope_cos.shape[0] - 1)
            q_rep = _apply_rope_2d(
                q_mean,
                rope_cos[pos_qm].view(N_b, 1, 1, half),
                rope_sin[pos_qm].view(N_b, 1, 1, half),
                rope_dim,
                sign=+1.0,
            )
            q_rep = q_rep.permute(1, 2, 0, 3).contiguous()  # [G, R, N_b, D]
            w_rep = w_slice.mean(dim=1).permute(1, 2, 0).unsqueeze(-1).contiguous()  # [G, R, N_b, 1]
            dots = torch.matmul(q_rep, k_pages.unsqueeze(1).transpose(-1, -2)).float()
            scores = _score_activation(dots, w_rep, act_mode)  # [G, N_b, N_pages]
        else:
            # stridedq4 (or fewer strides if L_q < 4)
            if L_q >= 4:
                s_idx = torch.tensor([0, L_q // 4, L_q // 2, (3 * L_q) // 4], device=dev, dtype=torch.long)
            else:
                s_idx = torch.arange(L_q, device=dev, dtype=torch.long)
            n_st = int(s_idx.numel())
            q_rep = (
                q_slice[:, s_idx]
                .reshape(N_b * n_st, G, R, D)
                .permute(1, 2, 0, 3)
                .contiguous()
            )  # [G, R, N_b*n_st, D]
            w_rep = (
                w_slice[:, s_idx]
                .reshape(N_b * n_st, G, R)
                .permute(1, 2, 0)
                .unsqueeze(-1)
                .contiguous()
            )  # [G, R, N_b*n_st, 1]
            dots = torch.matmul(q_rep, k_pages.unsqueeze(1).transpose(-1, -2)).float()
            sc = _score_activation(dots, w_rep, act_mode)  # [G, N_b*n_st, N_pages]
            scores = sc.view(G, N_b, n_st, N_pages).amax(dim=2)  # [G, N_b, N_pages]

        # Exact causality page geometry for arbitrary abs_starts & L_q:
        abs_ends = abs_starts + L_q
        p_starts = (abs_starts // page_size).to(torch.int32)         # [N_b]
        p_ends_incl = ((abs_ends - 1) // page_size).to(torch.int32)  # [N_b]
        n_cur_per_b = (p_ends_incl - p_starts + 1)                   # [N_b] (usually 2, at most 3 when unaligned)
        max_n_cur = int(n_cur_per_b.max().item())
        # Reserve `max_n_cur` trailing slots for current pages so ALL blocks share one width M
        M_eff = max(M, max_n_cur + 1)
        n_past_target = M_eff - max_n_cur

        # Strictly past pages: p < p_start
        not_past = p_idx[None, :] >= p_starts[:, None]  # [N_b, N_pages]
        must_keep = (
            (p_idx[None, :] == 0) | (p_idx[None, :] >= (p_starts[:, None] - local_blks))
        ) & (~not_past)
        scores = scores.masked_fill(not_past.unsqueeze(0), -1e9)
        scores = scores.masked_fill(must_keep.unsqueeze(0), 1e4)

        k_topk = min(n_past_target, N_pages)
        top_past = torch.topk(scores, k=k_topk, dim=-1, sorted=False).indices.to(torch.int32)  # [G, N_b, k_topk]
        if k_topk < n_past_target:
            pad_z = torch.zeros((G, N_b, n_past_target - k_topk), device=dev, dtype=torch.int32)
            top_past = torch.cat([top_past, pad_z], dim=-1)

        # Build page_ids [G, N_b, M_eff] and exact seqlens [N_b]
        page_ids = torch.zeros((G, N_b, M_eff), device=dev, dtype=torch.int32)
        seqlens_1d = torch.empty((N_b,), device=dev, dtype=torch.int32)

        # Common fast path: all blocks have same n_cur (always true when L_q % page_size == 0 and aligned!)
        cur_offs = torch.arange(max_n_cur, device=dev, dtype=torch.int32)[None, :]  # [1, max_n_cur]
        cur_pages = (p_starts[:, None] + cur_offs).clamp(max=N_pages - 1)           # [N_b, max_n_cur]

        # Dense mask: when all pages 0..p_ends_incl fit in M_eff, run exact dense over [0..p_ends_incl]!
        # Otherwise p_ends_incl >= M_eff => p_starts >= n_past_target + 1 > n_past_target strictly past pages.
        is_dense = p_ends_incl < M_eff  # [N_b]
        # Sparse row: [top_past (n_past_target), cur_pages (max_n_cur)]
        # Note: if a block has n_cur < max_n_cur (rare mixed unaligned), shift cur_pages left so actual
        # cur_pages sit at [n_past_target .. n_past_target + n_cur - 1] and seqlens stops at exact abs_end!
        page_ids[:, :, :n_past_target] = top_past
        page_ids[:, :, n_past_target:] = cur_pages.unsqueeze(0).expand(G, -1, -1)
        sparse_seqlens = (n_past_target * page_size + (abs_ends - p_starts.to(torch.int64) * page_size)).to(torch.int32)
        dense_seqlens = abs_ends.to(torch.int32)
        seqlens_1d = torch.where(is_dense, dense_seqlens, sparse_seqlens)

        if bool(is_dense.any().item()):
            dense_seq = torch.arange(M_eff, device=dev, dtype=torch.int32).clamp(max=N_pages - 1)
            page_ids[:, is_dense, :] = dense_seq[None, None, :]

        seqlens = seqlens_1d.unsqueeze(0).expand(G, -1).reshape(G * N_b).contiguous()
        if G > 1:
            g_off = (torch.arange(G, device=dev, dtype=torch.int32) * N_pages)[:, None, None]
            page_table = (page_ids + g_off).reshape(G * N_b, M_eff).contiguous()
        else:
            page_table = page_ids.reshape(N_b, M_eff).contiguous()
        return page_table, seqlens

    n_full = e_l // q_blk
    rem_len = e_l % q_blk

    full_pt, full_sl = None, None
    if n_full > 0:
        q_full = iq_r[: n_full * q_blk].view(n_full, q_blk, G, R, D)
        w_full = iw_r[: n_full * q_blk].view(n_full, q_blk, G, R)
        abs_starts = pref_l + torch.arange(n_full, device=dev, dtype=torch.int64) * q_blk
        full_pt, full_sl = _build_for_ranges(q_full, w_full, abs_starts, q_blk)

    rem_pt, rem_sl = None, None
    if rem_len > 0:
        q_rem = iq_r[n_full * q_blk :].view(1, rem_len, G, R, D)
        w_rem = iw_r[n_full * q_blk :].view(1, rem_len, G, R)
        abs_start_rem = torch.tensor([pref_l + n_full * q_blk], device=dev, dtype=torch.int64)
        rem_pt, rem_sl = _build_for_ranges(q_rem, w_rem, abs_start_rem, rem_len)

    return full_pt, full_sl, n_full, rem_pt, rem_sl, rem_len


def build_page32_prefill_plan(
    *,
    iq: Tensor,                     # [n_tok, G, R, D_idx] BF16
    iw: Tensor,                     # [n_tok, G, R] FP32
    ik_pool: Tensor,                # [pool_slots, G, D_idx] FP8 or BF16
    ik_scale_pool: Optional[Tensor],# [pool_slots, G] FP32 or None
    req_slots_cpu: List[int],
    pref_lens_cpu: List[int],
    ext_lens_cpu: List[int],
    req_to_token: Tensor,
    rope_cos: Optional[Tensor],
    rope_sin: Optional[Tensor],
    rope_dim: int,
    k_keep: int = 4096,
    q_blk: int = 64,
    page_size: int = 32,
    local_window: int = 128,
    min_len: int = 8192,
    mode: str = "stridedq4",
    act_mode: int = 1,
) -> List[ReqPage32Plan]:
    """Build Page-32 sparse prefill plans for all requests in an EXTEND batch."""
    dev = iq.device
    G = int(iq.shape[1])
    D_idx = int(iq.shape[-1])
    ik_is_fp8 = ik_pool.dtype == torch.float8_e4m3fn
    plans: List[ReqPage32Plan] = []
    q_off = 0

    for req_slot, pref_l, ext_l in zip(req_slots_cpu, pref_lens_cpu, ext_lens_cpu):
        tot_l = pref_l + ext_l
        if tot_l <= max(k_keep, min_len) or ext_l < q_blk:
            plans.append(
                ReqPage32Plan(
                    req_slot=req_slot,
                    q_off=q_off,
                    pref_l=pref_l,
                    ext_l=ext_l,
                    tot_l=tot_l,
                    use_sparse=False,
                )
            )
            q_off += ext_l
            continue

        tok_locs = req_to_token[req_slot, :tot_l].to(torch.int64)
        n_pages = (tot_l + page_size - 1) // page_size
        tot_pad = n_pages * page_size

        # Gather and dequantize ik [tot_l, G, D_idx] -> BF16
        ik_raw = ik_pool.index_select(0, tok_locs)
        if ik_is_fp8 and ik_scale_pool is not None:
            sc = ik_scale_pool.index_select(0, tok_locs)  # [tot_l, K_G]
            if sc.shape[1] == 1 and G > 1:
                sc = sc.expand(-1, G)
            ik_bf16 = (ik_raw.to(torch.float32) * sc.unsqueeze(-1)).to(torch.bfloat16)
        else:
            ik_bf16 = ik_raw.to(torch.bfloat16)
        if ik_bf16.shape[1] == 1 and G > 1:
            ik_bf16 = ik_bf16.expand(-1, G, -1).contiguous()

        # Un-RoPE -> Page-32 mean -> Re-RoPE at page center
        if rope_dim > 0 and rope_cos is not None and rope_sin is not None:
            half = rope_dim // 2
            pos_k = torch.arange(tot_l, device=dev, dtype=torch.int64).clamp(max=rope_cos.shape[0] - 1)
            k_un = _apply_rope_2d(
                ik_bf16,
                rope_cos[pos_k].view(tot_l, 1, half),
                rope_sin[pos_k].view(tot_l, 1, half),
                rope_dim,
                sign=-1.0,
            )
        else:
            k_un = ik_bf16

        if tot_pad > tot_l:
            k_pad = torch.zeros((tot_pad, G, D_idx), device=dev, dtype=torch.bfloat16)
            k_pad[:tot_l] = k_un
            k_mean = k_pad.view(n_pages, page_size, G, D_idx).sum(dim=1)
            rem_tok = tot_l - (n_pages - 1) * page_size
            k_mean[:-1] *= (1.0 / page_size)
            k_mean[-1] *= (1.0 / max(1, rem_tok))
        else:
            k_mean = k_un.view(n_pages, page_size, G, D_idx).mean(dim=1)

        if rope_dim > 0 and rope_cos is not None and rope_sin is not None:
            half = rope_dim // 2
            pos_kp = (torch.arange(n_pages, device=dev, dtype=torch.int64) * page_size + page_size // 2).clamp(
                max=rope_cos.shape[0] - 1
            )
            k_pages = _apply_rope_2d(
                k_mean,
                rope_cos[pos_kp].view(n_pages, 1, half),
                rope_sin[pos_kp].view(n_pages, 1, half),
                rope_dim,
                sign=+1.0,
            )
        else:
            k_pages = k_mean
        k_pages = k_pages.permute(1, 0, 2).contiguous()  # [G, N_pages, D_idx]

        iq_r = iq[q_off : q_off + ext_l]
        iw_r = iw[q_off : q_off + ext_l]
        full_pt, full_sl, n_full, rem_pt, rem_sl, rem_len = _select_blocks_general(
            mode=mode,
            iq_r=iq_r,
            iw_r=iw_r,
            k_pages=k_pages,
            rope_cos=rope_cos,
            rope_sin=rope_sin,
            rope_dim=rope_dim,
            pref_l=pref_l,
            q_blk=q_blk,
            page_size=page_size,
            k_keep=k_keep,
            local_window=local_window,
            act_mode=act_mode,
        )
        plans.append(
            ReqPage32Plan(
                req_slot=req_slot,
                q_off=q_off,
                pref_l=pref_l,
                ext_l=ext_l,
                tot_l=tot_l,
                use_sparse=True,
                tok_locs=tok_locs,
                full_page_table=full_pt,
                full_seqlens=full_sl,
                n_full=n_full,
                rem_page_table=rem_pt,
                rem_seqlens=rem_sl,
                rem_len=rem_len,
                n_pages=n_pages,
            )
        )
        q_off += ext_l

    return plans


def execute_page32_sparse_prefill(
    *,
    q_3d: Tensor,         # [n_tok, Hq, D] BF16
    k_3d: Tensor,         # [n_tok, G, D] BF16 (current chunk K, used zero-copy if pref_l==0)
    v_3d: Tensor,         # [n_tok, G, D] BF16
    k_buf_3d: Tensor,     # [pool_slots, G, D] BF16
    v_buf_3d: Tensor,     # [pool_slots, G, D] BF16
    plans: List[ReqPage32Plan],
    req_to_token: Tensor,
    scale: float,
    q_blk: int = 64,
    page_size: int = 32,
) -> Tensor:
    """Execute FA3 Page-32 sparse prefill (with exact Dense FA3 fallback for short seqs)."""
    from sgl_kernel.flash_attn import flash_attn_varlen_func, flash_attn_with_kvcache

    n_tok, Hq, D = q_3d.shape
    G = int(k_3d.shape[1])
    Hg = Hq // G
    out_3d = torch.empty_like(q_3d)

    for pl in plans:
        q_r = q_3d[pl.q_off : pl.q_off + pl.ext_l]
        if not pl.use_sparse:
            # Exact Dense FA3 fallback for short sequences
            if pl.pref_l == 0:
                k_seq = k_3d[pl.q_off : pl.q_off + pl.ext_l]
                v_seq = v_3d[pl.q_off : pl.q_off + pl.ext_l]
            else:
                locs = req_to_token[pl.req_slot, : pl.tot_l].to(torch.int64)
                k_seq = k_buf_3d.index_select(0, locs)
                v_seq = v_buf_3d.index_select(0, locs)
            cu_q = torch.tensor([0, pl.ext_l], device=q_3d.device, dtype=torch.int32)
            cu_k = torch.tensor([0, pl.tot_l], device=q_3d.device, dtype=torch.int32)
            o_r = flash_attn_varlen_func(
                q_r,
                k_seq,
                v_seq,
                cu_seqlens_q=cu_q,
                cu_seqlens_k=cu_k,
                max_seqlen_q=pl.ext_l,
                max_seqlen_k=pl.tot_l,
                softmax_scale=scale,
                causal=True,
            )
            out_3d[pl.q_off : pl.q_off + pl.ext_l] = o_r[0] if isinstance(o_r, tuple) else o_r
            continue

        tot_pad = pl.n_pages * page_size
        # Zero-copy K/V when prefix==0 and aligned; ~15us contiguous gather otherwise
        if pl.pref_l == 0 and tot_pad == pl.tot_l and k_3d.is_contiguous() and v_3d.is_contiguous():
            k_seq = k_3d[pl.q_off : pl.q_off + pl.ext_l]
            v_seq = v_3d[pl.q_off : pl.q_off + pl.ext_l]
        else:
            k_raw = k_buf_3d.index_select(0, pl.tok_locs)
            v_raw = v_buf_3d.index_select(0, pl.tok_locs)
            if tot_pad > pl.tot_l:
                k_seq = torch.zeros((tot_pad, G, D), device=q_3d.device, dtype=q_3d.dtype)
                v_seq = torch.zeros((tot_pad, G, D), device=q_3d.device, dtype=q_3d.dtype)
                k_seq[: pl.tot_l] = k_raw
                v_seq[: pl.tot_l] = v_raw
            else:
                k_seq = k_raw
                v_seq = v_raw

        if G == 1:
            k_p = k_seq.view(pl.n_pages, page_size, 1, D)
            v_p = v_seq.view(pl.n_pages, page_size, 1, D)
        else:
            k_p = k_seq.view(pl.n_pages, page_size, G, D).permute(2, 0, 1, 3).reshape(G * pl.n_pages, page_size, 1, D).contiguous()
            v_p = v_seq.view(pl.n_pages, page_size, G, D).permute(2, 0, 1, 3).reshape(G * pl.n_pages, page_size, 1, D).contiguous()

        if pl.n_full > 0:
            n_full_tok = pl.n_full * q_blk
            if G == 1:
                q_b = q_r[:n_full_tok].view(pl.n_full, q_blk, Hg, D)
                o_b = flash_attn_with_kvcache(
                    q=q_b,
                    k_cache=k_p,
                    v_cache=v_p,
                    cache_seqlens=pl.full_seqlens,
                    page_table=pl.full_page_table,
                    softmax_scale=scale,
                    causal=True,
                )
                o_b = o_b[0] if isinstance(o_b, tuple) else o_b
                out_3d[pl.q_off : pl.q_off + n_full_tok] = o_b.view(n_full_tok, Hq, D)
            else:
                q_b = (
                    q_r[:n_full_tok]
                    .view(pl.n_full, q_blk, G, Hg, D)
                    .permute(2, 0, 1, 3, 4)
                    .reshape(G * pl.n_full, q_blk, Hg, D)
                    .contiguous()
                )
                o_b = flash_attn_with_kvcache(
                    q=q_b,
                    k_cache=k_p,
                    v_cache=v_p,
                    cache_seqlens=pl.full_seqlens,
                    page_table=pl.full_page_table,
                    softmax_scale=scale,
                    causal=True,
                )
                o_b = o_b[0] if isinstance(o_b, tuple) else o_b
                out_3d[pl.q_off : pl.q_off + n_full_tok] = (
                    o_b.view(G, pl.n_full, q_blk, Hg, D)
                    .permute(1, 2, 0, 3, 4)
                    .reshape(n_full_tok, Hq, D)
                )

        if pl.rem_len > 0:
            rem_off = pl.n_full * q_blk
            if G == 1:
                q_rem = q_r[rem_off:].view(1, pl.rem_len, Hg, D)
                o_rem = flash_attn_with_kvcache(
                    q=q_rem,
                    k_cache=k_p,
                    v_cache=v_p,
                    cache_seqlens=pl.rem_seqlens,
                    page_table=pl.rem_page_table,
                    softmax_scale=scale,
                    causal=True,
                )
                o_rem = o_rem[0] if isinstance(o_rem, tuple) else o_rem
                out_3d[pl.q_off + rem_off : pl.q_off + pl.ext_l] = o_rem.view(pl.rem_len, Hq, D)
            else:
                q_rem = (
                    q_r[rem_off:]
                    .view(1, pl.rem_len, G, Hg, D)
                    .permute(2, 0, 1, 3, 4)
                    .reshape(G, pl.rem_len, Hg, D)
                    .contiguous()
                )
                o_rem = flash_attn_with_kvcache(
                    q=q_rem,
                    k_cache=k_p,
                    v_cache=v_p,
                    cache_seqlens=pl.rem_seqlens,
                    page_table=pl.rem_page_table,
                    softmax_scale=scale,
                    causal=True,
                )
                o_rem = o_rem[0] if isinstance(o_rem, tuple) else o_rem
                out_3d[pl.q_off + rem_off : pl.q_off + pl.ext_l] = (
                    o_rem.view(G, 1, pl.rem_len, Hg, D)
                    .permute(1, 2, 0, 3, 4)
                    .reshape(pl.rem_len, Hq, D)
                )

    return out_3d
