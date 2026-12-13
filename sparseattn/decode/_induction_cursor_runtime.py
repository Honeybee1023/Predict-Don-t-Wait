"""Zero-Retrain Induction Cursor CUDA-Graph-safe runtime and Triton kernels.

Extracted from `sparseattn.decode.sglang_qwen38_sparse` for modularity and upstream
PR-readiness. Strictly lazy-imports `sparseattn.decode.induction_cursor_proto` ONLY
when `InductionCursorState` is instantiated (`SGLANG_SPARSE_INDUCTION_CURSOR=1`).
Zero `.item()` calls; 100% CUDA-Graph safe with pre-allocated static buffers.
"""

from __future__ import annotations

from typing import Callable, Optional, Tuple

import torch
from torch import Tensor
import triton
import triton.language as tl

__all__ = [
    "_sgl_induction_cursor_boost_kernel",
    "_sgl_induction_cursor_extract_kernel",
    "_load_induction_cursor_proto",
    "InductionCursorState",
]


def _default_zero_valid_req_slots(
    valid_len_buf: Tensor, req_pool_indices: Tensor, bs: int
) -> None:
    """Zero `valid_len_buf[r]` only for in-bounds `0 <= r < cap_r`, never clobbering slot 0 on `-1` sentinels."""
    cap_r = int(valid_len_buf.shape[0])
    if cap_r <= 0 or bs <= 0:
        return
    r = req_pool_indices[:bs].long()
    in_bounds = (r >= 0) & (r < cap_r)
    if r.is_cuda and torch.cuda.is_current_stream_capturing():
        safe_r = r.clamp(0, cap_r - 1)
        prev = valid_len_buf.index_select(0, safe_r)
        upd = torch.where(in_bounds, torch.zeros_like(prev), prev)
        valid_len_buf.scatter_reduce_(0, safe_r, upd, reduce="amin", include_self=True)
        return
    valid_r = r[in_bounds]
    if valid_r.numel() > 0:
        valid_len_buf.index_fill_(0, valid_r, 0)


@triton.jit
def _sgl_induction_cursor_boost_kernel(
    SCORES,             # [BS, G_LOCAL, SCORE_STRIDE] bf16 or fp32
    CHUNK_MAX,          # [BS, CHUNK_STRIDE] fp32 (or dummy when HAS_CHUNK_MAX=False)
    REQ_POOL_INDICES,   # [BS] int32/int64
    RAW_SEQ_LENS,       # [BS] int32/int64
    TOTAL_LENS,         # [BS] int32/int64
    REQ_SEEDS,          # [N_SLOTS, MAX_REQS_CAP, G_LOCAL, M_SEEDS] int32
    REQ_VALID_LEN,      # [N_SLOTS, MAX_REQS_CAP] int32
    REQ_BASE_LEN,       # [N_SLOTS, MAX_REQS_CAP] int32
    SAVED_POS,          # [BS_CAP, G_LOCAL, MAX_PINS] int32
    SAVED_VAL,          # [BS_CAP, G_LOCAL, MAX_PINS] fp32
    slot_id,
    max_reqs_cap,
    score_stride,
    chunk_stride,
    k_skip,
    sink_tokens,
    local_window,
    q_per_req,
    max_pins,
    cursor_sentinel,
    c2f_g,
    G_LOCAL: tl.constexpr,
    M_SEEDS: tl.constexpr,
    W_BASE: tl.constexpr,
    W_MAX_STEP: tl.constexpr,
    MAX_PINS_CAP: tl.constexpr,
    IS_BF16: tl.constexpr,
    HAS_CHUNK_MAX: tl.constexpr,
):
    """Pre-TopK Zero-Retrain Induction Cursor boost (`p* + shift + 1 .. + W_eff` -> `CURSOR_SENTINEL`)."""
    bg = tl.program_id(0)
    b = bg // G_LOCAL
    g = bg % G_LOCAL

    save_row_base = bg.to(tl.int64) * max_pins
    pin_offs = tl.arange(0, MAX_PINS_CAP)
    tl.store(SAVED_POS + save_row_base + pin_offs, -1, mask=pin_offs < max_pins)

    r = tl.load(REQ_POOL_INDICES + b).to(tl.int32)
    rsl = tl.load(RAW_SEQ_LENS + b).to(tl.int32)
    tl_v = tl.load(TOTAL_LENS + b).to(tl.int32)
    if (r < 0) or (r >= max_reqs_cap) or (rsl <= 0) or (tl_v <= k_skip):
        return

    req_meta_off = slot_id.to(tl.int64) * max_reqs_cap + r
    prev_vlen = tl.load(REQ_VALID_LEN + req_meta_off)
    prev_blen = tl.load(REQ_BASE_LEN + req_meta_off)
    cur_blen = tl_v - q_per_req
    delta = cur_blen - prev_blen
    if (prev_vlen <= 0) or (delta <= 0) or (delta > 16):
        return

    shift = delta - 1
    w_eff = W_BASE + tl.maximum(0, q_per_req - 1)
    eff_local = tl.maximum(0, local_window + q_per_req - 1)
    interior_hi = tl_v - eff_local
    if interior_hi <= sink_tokens:
        return

    half_cursor = cursor_sentinel * 0.5
    seed_base = (req_meta_off * G_LOCAL + g) * M_SEEDS
    score_row_base = bg.to(tl.int64) * score_stride
    out_idx = 0

    for mi in range(0, M_SEEDS):
        p = tl.load(REQ_SEEDS + seed_base + mi)
        if p >= 0:
            for off in range(1, W_MAX_STEP + 1):
                if (off <= w_eff) and (out_idx < max_pins):
                    pos = p + shift + off
                    if (pos >= sink_tokens) and (pos < interior_hi) and (pos < score_stride):
                        sc_ptr = SCORES + score_row_base + pos
                        orig = tl.load(sc_ptr).to(tl.float32)
                        if orig < half_cursor:
                            tl.store(SAVED_POS + save_row_base + out_idx, pos)
                            tl.store(SAVED_VAL + save_row_base + out_idx, orig)
                            boost_v = tl.full((), cursor_sentinel, dtype=tl.float32)
                            if IS_BF16:
                                tl.store(sc_ptr, boost_v.to(tl.bfloat16))
                            else:
                                tl.store(sc_ptr, boost_v)
                            if HAS_CHUNK_MAX and (c2f_g > 0):
                                c_idx = pos // c2f_g
                                if c_idx < chunk_stride:
                                    cm_ptr = CHUNK_MAX + b.to(tl.int64) * chunk_stride + c_idx
                                    old_cm = tl.load(cm_ptr)
                                    tl.store(cm_ptr, tl.maximum(old_cm, cursor_sentinel))
                            out_idx += 1


@triton.jit
def _sgl_induction_cursor_extract_kernel(
    SCORES,             # [BS, G_LOCAL, SCORE_STRIDE] bf16 or fp32
    SEL_PACKED,         # [BS, G_LOCAL, K_EFF] int64
    REQ_POOL_INDICES,   # [BS] int32/int64
    RAW_SEQ_LENS,       # [BS] int32/int64
    TOTAL_LENS,         # [BS] int32/int64
    REQ_SEEDS,          # [N_SLOTS, MAX_REQS_CAP, G_LOCAL, M_SEEDS] int32
    REQ_VALID_LEN,      # [N_SLOTS, MAX_REQS_CAP] int32
    REQ_BASE_LEN,       # [N_SLOTS, MAX_REQS_CAP] int32
    SAVED_POS,          # [BS_CAP, G_LOCAL, MAX_PINS] int32
    SAVED_VAL,          # [BS_CAP, G_LOCAL, MAX_PINS] fp32
    slot_id,
    max_reqs_cap,
    score_stride,
    k_eff,
    k_skip,
    sink_tokens,
    local_window,
    q_per_req,
    max_pins,
    cursor_sentinel,
    G_LOCAL: tl.constexpr,
    M_SEEDS: tl.constexpr,
    BLOCK_K: tl.constexpr,
    IS_BF16: tl.constexpr,
):
    """Post-TopK score restoration + Mode B Top-M interior seed extraction from `SEL_PACKED`."""
    bg = tl.program_id(0)
    b = bg // G_LOCAL
    g = bg % G_LOCAL

    score_row_base = bg.to(tl.int64) * score_stride
    save_row_base = bg.to(tl.int64) * max_pins

    # 1. Restore all boosted positions to their original unboosted scores
    for i in range(0, max_pins):
        pos = tl.load(SAVED_POS + save_row_base + i)
        if pos >= 0:
            orig_v = tl.load(SAVED_VAL + save_row_base + i)
            sc_ptr = SCORES + score_row_base + pos
            if IS_BF16:
                tl.store(sc_ptr, orig_v.to(tl.bfloat16))
            else:
                tl.store(sc_ptr, orig_v)
            tl.store(SAVED_POS + save_row_base + i, -1)

    r = tl.load(REQ_POOL_INDICES + b).to(tl.int32)
    rsl = tl.load(RAW_SEQ_LENS + b).to(tl.int32)
    tl_v = tl.load(TOTAL_LENS + b).to(tl.int32)
    if (r < 0) or (r >= max_reqs_cap) or (rsl <= 0):
        return

    req_meta_off = slot_id.to(tl.int64) * max_reqs_cap + r
    seed_base = (req_meta_off * G_LOCAL + g) * M_SEEDS
    if tl_v <= k_skip:
        for mi in range(0, M_SEEDS):
            tl.store(REQ_SEEDS + seed_base + mi, -1)
        if g == 0:
            tl.store(REQ_VALID_LEN + req_meta_off, 0)
            tl.store(REQ_BASE_LEN + req_meta_off, 0)
        return

    eff_local = tl.maximum(0, local_window + q_per_req - 1)
    interior_hi = tl_v - eff_local
    half_cursor = cursor_sentinel * 0.5
    sel_row_base = bg.to(tl.int64) * k_eff
    offs_r = tl.arange(0, BLOCK_K)
    neg_inf = -float("inf")
    int32_max = 2147483647

    prev_best_val = float("inf")
    prev_best_pos = -1

    # 2. Extract exact Top-M interior seeds with deterministic (score desc, pos asc) tie-breaking
    for mi in range(0, M_SEEDS):
        cur_best_val = neg_inf
        cur_best_pos = int32_max
        for start in range(0, k_eff, BLOCK_K):
            offs_k = start + offs_r
            in_k = offs_k < k_eff
            packed = tl.load(SEL_PACKED + sel_row_base + offs_k, mask=in_k, other=-1)
            valid_p = in_k & (packed >= 0)
            pos = tl.where(valid_p, (packed & 0xFFFFF).to(tl.int32), -1)
            is_int = valid_p & (pos >= sink_tokens) & (pos < interior_hi) & (pos < score_stride)
            safe_pos = tl.where(is_int, pos, 0)
            sc = tl.load(SCORES + score_row_base + safe_pos, mask=is_int, other=neg_inf).to(tl.float32)
            elig = is_int & (sc < half_cursor) & (
                (sc < prev_best_val) | ((sc == prev_best_val) & (pos > prev_best_pos))
            )
            cand_sc = tl.where(elig, sc, neg_inf)
            chunk_max = tl.max(cand_sc, axis=0)
            is_tie = elig & (cand_sc == chunk_max)
            chunk_min_pos = tl.min(tl.where(is_tie, pos, int32_max), axis=0)
            better = (chunk_max > cur_best_val) | (
                (chunk_max == cur_best_val) & (chunk_min_pos < cur_best_pos)
            )
            cur_best_val = tl.where(better, chunk_max, cur_best_val)
            cur_best_pos = tl.where(better, chunk_min_pos, cur_best_pos)
        if cur_best_pos < int32_max:
            tl.store(REQ_SEEDS + seed_base + mi, cur_best_pos)
            prev_best_val = cur_best_val
            prev_best_pos = cur_best_pos
        else:
            tl.store(REQ_SEEDS + seed_base + mi, -1)
            prev_best_val = neg_inf
            prev_best_pos = int32_max

    if g == 0:
        tl.store(REQ_VALID_LEN + req_meta_off, tl_v)
        tl.store(REQ_BASE_LEN + req_meta_off, tl_v - q_per_req)


def _load_induction_cursor_proto():
    """Lazily import induction cursor constants/config ONLY when `SGLANG_SPARSE_INDUCTION_CURSOR=1`."""
    from sparseattn.decode.induction_cursor_proto import (
        CURSOR_SENTINEL,
        FLOOR_SENTINEL,
        InductionCursorConfig,
    )

    return CURSOR_SENTINEL, FLOOR_SENTINEL, InductionCursorConfig


class InductionCursorState:
    """CUDA-Graph-safe per-(layer-slot, request-slot) Zero-Retrain Induction Cursor state.

    Tracks the top-`M` unboosted interior indexer positions (Mode B) from step `t-1` per
    full-attention layer slot `slot_id in [0 .. n_slots-1]` and boosts their forward
    continuation `[p* + shift + 1 .. p* + shift + W_eff]` to `CURSOR_SENTINEL = 1e20`
    (strictly below `FLOOR_SENTINEL = 1e30`) prior to Top-K, then restores exact unboosted
    scores before extracting the next step's top-`M` interior seeds.

    Automatically handles EAGLE-3 `q=4` target verify via `shift = delta - 1` where
    `delta = (total_len_t - q_t) - (total_len_{t-1} - q_{t-1})` equals exact `accept_len`,
    and expands lookahead to `W_eff = W + max(0, q_per_req - 1)`.
    """

    def __init__(
        self,
        *,
        n_slots: int,
        max_reqs_cap: int,
        bs_cap: int,
        g_local: int,
        num_seeds: int = 8,
        lookahead_window: int = 8,
        k_budget: int = 2048,
        sink_tokens: int = 4,
        local_window: int = 124,
        device: object = "cpu",
        zero_valid_req_slots_fn: Optional[Callable[[Tensor, Tensor, int], None]] = None,
        load_proto_fn: Optional[Callable[[], Tuple[float, float, type]]] = None,
    ) -> None:
        proto_loader = load_proto_fn if load_proto_fn is not None else _load_induction_cursor_proto
        cursor_sentinel, floor_sentinel, cfg_cls = proto_loader()
        self._zero_valid_req_slots_fn: Callable[[Tensor, Tensor, int], None] = (
            zero_valid_req_slots_fn
            if zero_valid_req_slots_fn is not None
            else _default_zero_valid_req_slots
        )
        self.cursor_sentinel: float = float(cursor_sentinel)
        self.floor_sentinel: float = float(floor_sentinel)
        self.config = cfg_cls(
            num_seeds=int(num_seeds),
            lookahead_window=int(lookahead_window),
            k_budget=int(k_budget),
            sink_tokens=int(sink_tokens),
            local_window=int(local_window),
            seed_mode="indexer_score",
            pin_strategy="sentinel_boost",
            expand_verify_lookahead=True,
        )
        self.n_slots: int = max(1, int(n_slots))
        self.max_reqs_cap: int = max(1, int(max_reqs_cap))
        self.bs_cap: int = max(1, int(bs_cap))
        self.g_local: int = max(1, int(g_local))
        self.num_seeds: int = int(num_seeds)
        self.lookahead_window: int = int(lookahead_window)
        self.k_budget: int = int(k_budget)
        self.sink_tokens: int = int(sink_tokens)
        self.local_window: int = int(local_window)
        self.device = device
        self.max_pins: int = max(1, self.num_seeds * (self.lookahead_window + 7))

        self.req_seeds: Tensor = torch.full(
            (self.n_slots, self.max_reqs_cap, self.g_local, max(1, self.num_seeds)),
            -1,
            dtype=torch.int32,
            device=device,
        )
        self.req_valid_len: Tensor = torch.zeros(
            (self.n_slots, self.max_reqs_cap), dtype=torch.int32, device=device
        )
        self.req_base_len: Tensor = torch.zeros(
            (self.n_slots, self.max_reqs_cap), dtype=torch.int32, device=device
        )
        self.saved_pos: Tensor = torch.full(
            (self.bs_cap, self.g_local, self.max_pins), -1, dtype=torch.int32, device=device
        )
        self.saved_val: Tensor = torch.zeros(
            (self.bs_cap, self.g_local, self.max_pins), dtype=torch.float32, device=device
        )

    def reset_req_slots(
        self,
        req_pool_indices: Optional[Tensor],
        bs: int,
        *,
        slot_id: Optional[int] = None,
    ) -> None:
        """Reset cursor tracking on prefill/extend via CUDA-Graph-safe `_zero_valid_req_slots`."""
        if req_pool_indices is None or int(bs) <= 0:
            return
        if slot_id is None:
            sids = range(self.n_slots)
        else:
            sid_i = int(slot_id)
            if sid_i < 0 or sid_i >= self.n_slots:
                return
            sids = (sid_i,)
        for sid in sids:
            self._zero_valid_req_slots_fn(self.req_valid_len[sid], req_pool_indices, int(bs))
            self._zero_valid_req_slots_fn(self.req_base_len[sid], req_pool_indices, int(bs))

    def apply_pre_topk_boost(
        self,
        scores: Tensor,
        req_pool_indices: Tensor,
        raw_seq_lens: Tensor,
        total_lens: Tensor,
        *,
        slot_id: int = 0,
        k_skip: int = 0,
        sink_tokens: int = 4,
        local_window: int = 124,
        q_per_req: int = 1,
        c2f_chunk_max: Optional[Tensor] = None,
        c2f_g: int = 0,
    ) -> None:
        """Boost step `t-1` seed continuations `[p*+shift+1 .. p*+shift+W_eff]` to `CURSOR_SENTINEL`."""
        if self.num_seeds <= 0 or self.lookahead_window <= 0:
            return
        sid = int(slot_id)
        if sid < 0 or sid >= self.n_slots:
            return
        bs = int(total_lens.shape[0])
        if bs <= 0 or bs > self.bs_cap:
            return
        g_local = self.g_local
        score_stride = int(scores.shape[-1])
        scores_3d = scores.view(bs, g_local, score_stride)
        is_bf16 = scores_3d.dtype == torch.bfloat16
        has_cm = (c2f_chunk_max is not None) and (int(c2f_g) > 0) and (g_local == 1)
        cm_stride = int(c2f_chunk_max.shape[-1]) if has_cm else 1
        cm_arg = c2f_chunk_max if has_cm else self.saved_val

        dev = scores_3d.device
        if getattr(dev, "type", str(dev)) == "cuda" and torch.cuda.is_available():
            max_pins_cap = max(16, triton.next_power_of_2(self.max_pins))
            w_max_step = self.lookahead_window + 7
            _sgl_induction_cursor_boost_kernel[(bs * g_local,)](
                scores_3d,
                cm_arg,
                req_pool_indices,
                raw_seq_lens,
                total_lens,
                self.req_seeds,
                self.req_valid_len,
                self.req_base_len,
                self.saved_pos,
                self.saved_val,
                sid,
                self.max_reqs_cap,
                score_stride,
                cm_stride,
                int(k_skip),
                int(sink_tokens),
                int(local_window),
                int(q_per_req),
                self.max_pins,
                float(self.cursor_sentinel),
                int(c2f_g) if has_cm else 0,
                G_LOCAL=g_local,
                M_SEEDS=self.num_seeds,
                W_BASE=self.lookahead_window,
                W_MAX_STEP=w_max_step,
                MAX_PINS_CAP=max_pins_cap,
                IS_BF16=is_bf16,
                HAS_CHUNK_MAX=has_cm,
                num_warps=2,
            )
            return

        # CPU / mock fallback (exact bit-for-bit semantics, zero `.item()` calls)
        sc_list = scores_3d.tolist()
        cm_list = c2f_chunk_max.view(bs, cm_stride).tolist() if has_cm else None
        rpi_list = req_pool_indices.tolist()
        rsl_list = raw_seq_lens.tolist()
        tl_list = total_lens.tolist()
        seeds_slot = self.req_seeds[sid].tolist()
        vlen_slot = self.req_valid_len[sid].tolist()
        blen_slot = self.req_base_len[sid].tolist()
        sp_rows = [[[-1] * self.max_pins for _ in range(g_local)] for _ in range(bs)]
        sv_rows = [[[0.0] * self.max_pins for _ in range(g_local)] for _ in range(bs)]

        half_cursor = 0.5 * self.cursor_sentinel
        w_eff = self.lookahead_window + max(0, int(q_per_req) - 1)
        eff_local = max(0, int(local_window) + int(q_per_req) - 1)
        scores_changed = False
        cm_changed = False

        for b in range(bs):
            r = int(rpi_list[b])
            rsl = int(rsl_list[b])
            tl_v = int(tl_list[b])
            if r < 0 or r >= self.max_reqs_cap or rsl <= 0 or tl_v <= int(k_skip):
                continue
            prev_vlen = int(vlen_slot[r])
            prev_blen = int(blen_slot[r])
            cur_blen = tl_v - int(q_per_req)
            delta = cur_blen - prev_blen
            if prev_vlen <= 0 or delta <= 0 or delta > 16:
                continue
            shift = delta - 1
            interior_hi = tl_v - eff_local
            if interior_hi <= int(sink_tokens):
                continue
            for g in range(g_local):
                out_idx = 0
                for mi in range(self.num_seeds):
                    p = int(seeds_slot[r][g][mi])
                    if p < 0:
                        continue
                    for off in range(1, w_eff + 1):
                        if out_idx >= self.max_pins:
                            break
                        pos = p + shift + off
                        if int(sink_tokens) <= pos < interior_hi and pos < score_stride:
                            orig = float(sc_list[b][g][pos])
                            if orig < half_cursor:
                                sp_rows[b][g][out_idx] = pos
                                sv_rows[b][g][out_idx] = orig
                                sc_list[b][g][pos] = float(self.cursor_sentinel)
                                scores_changed = True
                                if cm_list is not None and int(c2f_g) > 0:
                                    c_idx = pos // int(c2f_g)
                                    if c_idx < cm_stride and float(cm_list[b][c_idx]) < self.cursor_sentinel:
                                        cm_list[b][c_idx] = float(self.cursor_sentinel)
                                        cm_changed = True
                                out_idx += 1

        self.saved_pos[:bs].copy_(torch.tensor(sp_rows, dtype=torch.int32, device=dev))
        self.saved_val[:bs].copy_(torch.tensor(sv_rows, dtype=torch.float32, device=dev))
        if scores_changed:
            scores_3d.copy_(torch.tensor(sc_list, dtype=scores_3d.dtype, device=dev))
        if cm_changed and cm_list is not None and c2f_chunk_max is not None:
            c2f_chunk_max.view(bs, cm_stride).copy_(
                torch.tensor(cm_list, dtype=c2f_chunk_max.dtype, device=dev)
            )

    def restore_and_extract_seeds(
        self,
        scores: Tensor,
        sel_packed: Tensor,
        req_pool_indices: Tensor,
        raw_seq_lens: Tensor,
        total_lens: Tensor,
        *,
        slot_id: int = 0,
        k_skip: int = 0,
        sink_tokens: int = 4,
        local_window: int = 124,
        q_per_req: int = 1,
    ) -> None:
        """Restore exact unboosted scores and extract Mode B top-`M` interior seeds from `sel_packed`."""
        if self.num_seeds <= 0 or self.lookahead_window <= 0:
            return
        sid = int(slot_id)
        if sid < 0 or sid >= self.n_slots:
            return
        bs = int(total_lens.shape[0])
        if bs <= 0 or bs > self.bs_cap:
            return
        g_local = self.g_local
        score_stride = int(scores.shape[-1])
        scores_3d = scores.view(bs, g_local, score_stride)
        k_eff = int(sel_packed.shape[-1])
        sel_3d = sel_packed.view(bs, g_local, k_eff)
        is_bf16 = scores_3d.dtype == torch.bfloat16

        dev = scores_3d.device
        if getattr(dev, "type", str(dev)) == "cuda" and torch.cuda.is_available():
            block_k = 256 if k_eff >= 256 else 128
            _sgl_induction_cursor_extract_kernel[(bs * g_local,)](
                scores_3d,
                sel_3d,
                req_pool_indices,
                raw_seq_lens,
                total_lens,
                self.req_seeds,
                self.req_valid_len,
                self.req_base_len,
                self.saved_pos,
                self.saved_val,
                sid,
                self.max_reqs_cap,
                score_stride,
                k_eff,
                int(k_skip),
                int(sink_tokens),
                int(local_window),
                int(q_per_req),
                self.max_pins,
                float(self.cursor_sentinel),
                G_LOCAL=g_local,
                M_SEEDS=self.num_seeds,
                BLOCK_K=block_k,
                IS_BF16=is_bf16,
                num_warps=4,
            )
            return

        # CPU / mock fallback (exact bit-for-bit semantics, zero `.item()` calls)
        sc_list = scores_3d.tolist()
        sel_list = sel_3d.tolist()
        sp_rows = self.saved_pos[:bs].tolist()
        sv_rows = self.saved_val[:bs].tolist()
        rpi_list = req_pool_indices.tolist()
        rsl_list = raw_seq_lens.tolist()
        tl_list = total_lens.tolist()
        seeds_slot = self.req_seeds[sid].tolist()
        vlen_slot = self.req_valid_len[sid].tolist()
        blen_slot = self.req_base_len[sid].tolist()

        scores_restored = False
        for b in range(bs):
            for g in range(g_local):
                for i in range(self.max_pins):
                    pos = int(sp_rows[b][g][i])
                    if pos >= 0:
                        if pos < score_stride:
                            sc_list[b][g][pos] = float(sv_rows[b][g][i])
                            scores_restored = True
                        sp_rows[b][g][i] = -1

        if scores_restored:
            scores_3d.copy_(torch.tensor(sc_list, dtype=scores_3d.dtype, device=dev))
        self.saved_pos[:bs].copy_(torch.tensor(sp_rows, dtype=torch.int32, device=dev))

        half_cursor = 0.5 * self.cursor_sentinel
        eff_local = max(0, int(local_window) + int(q_per_req) - 1)
        for b in range(bs):
            r = int(rpi_list[b])
            rsl = int(rsl_list[b])
            tl_v = int(tl_list[b])
            if r < 0 or r >= self.max_reqs_cap or rsl <= 0:
                continue
            if tl_v <= int(k_skip):
                for g in range(g_local):
                    seeds_slot[r][g] = [-1] * self.num_seeds
                vlen_slot[r] = 0
                blen_slot[r] = 0
                continue
            interior_hi = tl_v - eff_local
            for g in range(g_local):
                seen: set = set()
                cands = []
                for packed in sel_list[b][g]:
                    pv = int(packed)
                    if pv < 0:
                        continue
                    pos = pv & 0xFFFFF
                    if pos in seen:
                        continue
                    if int(sink_tokens) <= pos < interior_hi and pos < score_stride:
                        sc_v = float(sc_list[b][g][pos])
                        if sc_v < half_cursor:
                            seen.add(pos)
                            cands.append((sc_v, pos))
                cands.sort(key=lambda pair: (-pair[0], pair[1]))
                top_pos = [int(p) for _, p in cands[: self.num_seeds]]
                while len(top_pos) < self.num_seeds:
                    top_pos.append(-1)
                seeds_slot[r][g] = top_pos
            vlen_slot[r] = tl_v
            blen_slot[r] = tl_v - int(q_per_req)

        self.req_seeds[sid].copy_(torch.tensor(seeds_slot, dtype=torch.int32, device=dev))
        self.req_valid_len[sid].copy_(torch.tensor(vlen_slot, dtype=torch.int32, device=dev))
        self.req_base_len[sid].copy_(torch.tensor(blen_slot, dtype=torch.int32, device=dev))
