"""Fused Triton arbitrary-R-head non-local KL + backward kernel with lower-triangle skip.

Supports:
  - Arbitrary power-of-2 `R_HEADS` (e.g., R=1, 2, 4, 8)
  - `activation`: "lse" (with optional temperature `tau`) and "mix_lse"
  - Optional per-head bias `b_r(q)`
  - Optional R-Head Dropout mask `keep_mask` [G, R, Qs]
  - Optional Z_q calibration (`z_cal_weight * lse_k^2`)
  - Exact lower-triangle / segment-boundary masking via `STARTS` & `POS`, cutting
    both cuBLAS GEMMs and elementwise HBM traffic by ~2x on average while avoiding
    all 512MB+ FP32 intermediate allocations.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
from torch import Tensor

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None
    tl = None


if triton is not None:

    @triton.jit(do_not_specialize=["Q_BEGIN", "QS", "KLEN", "STRIDE_R", "TAU", "INV_TAU", "Z_CAL"])
    def _fused_rhead_kl_bwd_kernel(
        DOTS,       # [G, R, QS, KLEN] bf16
        P_NL,       # [G, QS, KLEN] fp32 (already normalized over non-local keys, 0 elsewhere)
        VALID_Q,    # [G, QS] fp32 (1.0 or 0.0)
        H_P,        # [G, QS] fp32 (sum_k p * log(p))
        W,          # [G, R, QS] fp32
        B,          # [G, R, QS] fp32 (dummy if not HAS_B)
        KEEP,       # [G, R, QS] uint8 (dummy if not HAS_KEEP)
        STARTS,     # [N] int32
        POS,        # [N] int32
        D_DOTS,     # [G, R, QS, KLEN] bf16 (dummy if not DO_BWD)
        ROW_KL,     # [G, QS] fp32
        DW,         # [G, R, QS] fp32 (dummy if not DO_BWD)
        DB,         # [G, R, QS] fp32 (dummy if not DO_BWD)
        ROW_SHARE,  # [G, R, QS] fp32 (dummy if not DO_SHARE)
        Q_BEGIN,
        QS,
        KLEN,
        STRIDE_R,
        TAU,
        INV_TAU,
        Z_CAL,
        SINK: tl.constexpr,
        LOCAL: tl.constexpr,
        R_HEADS: tl.constexpr,
        P_PAIRS: tl.constexpr,
        MODE: tl.constexpr,      # 0=lse, 1=mix_lse, 2=relu, 3=max, 4=leaky_relu, 5=reglu, 6=leaky_reglu, 7=sqrelu
        HAS_B: tl.constexpr,
        HAS_KEEP: tl.constexpr,
        DO_BWD: tl.constexpr,
        DO_SHARE: tl.constexpr,
        BK: tl.constexpr,
    ):
        rq = tl.program_id(0)
        g = tl.program_id(1)
        row = Q_BEGIN + rq

        start = tl.load(STARTS + row).to(tl.int32)
        qpos = tl.load(POS + row).to(tl.int32)
        g_qs = g.to(tl.int64) * QS + rq
        vq = tl.load(VALID_Q + g_qs).to(tl.float32)

        offs_r = tl.arange(0, R_HEADS)  # [R]
        w_idx = (g.to(tl.int64) * R_HEADS + offs_r.to(tl.int64)) * QS + rq
        stride_r = tl.cast(STRIDE_R, tl.int64)
        base_g = g.to(tl.int64) * R_HEADS * stride_r + rq.to(tl.int64) * KLEN
        base_p = g_qs * KLEN
        n_blk = tl.cdiv(KLEN, BK)

        if vq < 0.5 or qpos < SINK + LOCAL:
            tl.store(ROW_KL + g_qs, 0.0)
            if DO_SHARE:
                tl.store(ROW_SHARE + w_idx, tl.zeros([R_HEADS], dtype=tl.float32))
            if DO_BWD:
                zeros_r = tl.zeros([R_HEADS], dtype=tl.float32)
                tl.store(DW + w_idx, zeros_r)
                if HAS_B:
                    tl.store(DB + w_idx, zeros_r)
                z_tile = tl.zeros([R_HEADS, BK], dtype=tl.bfloat16)
                for it in range(0, n_blk):
                    rk = it * BK + tl.arange(0, BK)
                    cmask = rk < KLEN
                    ptrs = D_DOTS + base_g + offs_r[:, None].to(tl.int64) * stride_r + rk[None, :]
                    tl.store(ptrs, z_tile, mask=cmask[None, :])
            return

        w_r = tl.load(W + w_idx).to(tl.float32)[:, None]  # [R, 1]
        if HAS_B:
            b_r = tl.load(B + w_idx).to(tl.float32)[:, None]
        else:
            b_r = tl.zeros([R_HEADS, 1], dtype=tl.float32)

        if HAS_KEEP:
            keep_r = (tl.load(KEEP + w_idx) > 0)[:, None]  # [R, 1] bool
            keep_cnt = tl.maximum(tl.sum(keep_r.to(tl.float32), axis=0), 1.0)
        else:
            keep_r = (offs_r >= 0)[:, None]
            keep_cnt = float(R_HEADS)

        if MODE == 5 or MODE == 6:
            offs_p = tl.arange(0, P_PAIRS)
            w_p_idx = (g.to(tl.int64) * R_HEADS + (2 * offs_p).to(tl.int64)) * QS + rq
            w_o_idx = (g.to(tl.int64) * R_HEADS + (2 * offs_p + 1).to(tl.int64)) * QS + rq
            w_p = tl.load(W + w_p_idx).to(tl.float32)[:, None]
            if HAS_B:
                b_p = tl.load(B + w_p_idx).to(tl.float32)[:, None]
            else:
                b_p = tl.zeros([P_PAIRS, 1], dtype=tl.float32)
            if HAS_KEEP:
                keep_p = (tl.load(KEEP + w_p_idx) > 0)[:, None]
            else:
                keep_p = (offs_p >= 0)[:, None]

        k_lo = tl.maximum(start + SINK, 0)
        k_hi = tl.minimum(row - LOCAL + 1, KLEN)
        rk_lo = tl.maximum(k_lo // BK, 0)
        rk_hi = tl.cdiv(tl.maximum(k_hi, 0), BK)

        if DO_BWD:
            z_tile = tl.zeros([R_HEADS, BK], dtype=tl.bfloat16)
            for it in range(0, rk_lo):
                rk = it * BK + tl.arange(0, BK)
                cmask = rk < KLEN
                ptrs = D_DOTS + base_g + offs_r[:, None].to(tl.int64) * stride_r + rk[None, :]
                tl.store(ptrs, z_tile, mask=cmask[None, :])
            for it in range(rk_hi, n_blk):
                rk = it * BK + tl.arange(0, BK)
                cmask = rk < KLEN
                ptrs = D_DOTS + base_g + offs_r[:, None].to(tl.int64) * stride_r + rk[None, :]
                tl.store(ptrs, z_tile, mask=cmask[None, :])

        # Pass 1: online LSE over valid non-local keys
        m_k = -float("inf")
        l_k = 0.0
        for it in range(rk_lo, rk_hi):
            rk = it * BK + tl.arange(0, BK)
            cmask = rk < KLEN
            kpos = tl.load(POS + rk, mask=cmask, other=0).to(tl.int32)
            work = cmask & (rk >= start) & (rk <= row) & (kpos >= SINK) & (kpos <= qpos - LOCAL)

            if MODE == 5 or MODE == 6:
                a_ptrs = DOTS + base_g + (2 * offs_p)[:, None].to(tl.int64) * stride_r + rk[None, :]
                b_ptrs = DOTS + base_g + (2 * offs_p + 1)[:, None].to(tl.int64) * stride_r + rk[None, :]
                a_pk = tl.load(a_ptrs, mask=cmask[None, :], other=0.0).to(tl.float32)
                b_pk = tl.load(b_ptrs, mask=cmask[None, :], other=0.0).to(tl.float32)
                if MODE == 5:
                    gate_pk = tl.maximum(a_pk, 0.0)
                else:
                    gate_pk = tl.where(a_pk > 0.0, a_pk, a_pk * TAU)
                prod_pk = gate_pk * b_pk
                score = tl.sum(tl.where(keep_p, prod_pk * w_p + b_p, 0.0), axis=0)
            else:
                d_ptrs = DOTS + base_g + offs_r[:, None].to(tl.int64) * stride_r + rk[None, :]
                dots_rk = tl.load(d_ptrs, mask=cmask[None, :], other=0.0).to(tl.float32)
                sr = dots_rk * w_r + b_r

                if MODE == 0:
                    sr_t = tl.where(keep_r, sr * INV_TAU, -1e9)
                    m_r = tl.max(sr_t, axis=0)
                    exp_r = tl.where(keep_r, tl.exp(sr_t - m_r[None, :]), 0.0)
                    sum_exp_r = tl.maximum(tl.sum(exp_r, axis=0), 1e-30)
                    score = TAU * (m_r + tl.log(sum_exp_r))
                elif MODE == 1:
                    sr_e = tl.where(keep_r, sr, -1e9)
                    m_r = tl.max(sr_e, axis=0)
                    exp_r = tl.where(keep_r, tl.exp(sr_e - m_r[None, :]), 0.0)
                    sum_exp_r = tl.maximum(tl.sum(exp_r, axis=0), 1e-30)
                    lse_v = m_r + tl.log(sum_exp_r)
                    mean_v = tl.sum(tl.where(keep_r, sr, 0.0), axis=0) / keep_cnt
                    score = 0.5 * mean_v + 0.5 * lse_v
                elif MODE == 2:
                    relu_d = tl.maximum(dots_rk, 0.0)
                    score = tl.sum(tl.where(keep_r, relu_d * w_r + b_r, 0.0), axis=0)
                elif MODE == 4:
                    lrelu_d = tl.where(dots_rk > 0.0, dots_rk, dots_rk * TAU)
                    score = tl.sum(tl.where(keep_r, lrelu_d * w_r + b_r, 0.0), axis=0)
                elif MODE == 7:
                    relu_d = tl.maximum(dots_rk, 0.0)
                    sq_d = relu_d * relu_d
                    score = tl.sum(tl.where(keep_r, sq_d * w_r + b_r, 0.0), axis=0)
                else:
                    sr_m = tl.where(keep_r, sr, -1e9)
                    score = tl.max(sr_m, axis=0)

            s_m = tl.where(work, score, -float("inf"))
            m_tile = tl.max(s_m, axis=0)
            m_new = tl.maximum(m_k, m_tile)
            m_safe = tl.where(m_new == -float("inf"), 0.0, m_new)
            l_k = l_k * tl.exp(m_k - m_safe) + tl.sum(tl.where(work, tl.exp(s_m - m_safe), 0.0), axis=0)
            m_k = m_new

        lse_k = tl.where(l_k > 0.0, m_k + tl.log(tl.maximum(l_k, 1e-30)), 0.0)

        # Pass 2: exact KL + optional backward (d_dots, dw, db) + optional head share
        h_p_row = tl.load(H_P + g_qs).to(tl.float32)
        p_dot_s = 0.0
        dw_acc = tl.zeros([R_HEADS], dtype=tl.float32)
        db_acc = tl.zeros([R_HEADS], dtype=tl.float32)
        share_acc = tl.zeros([R_HEADS], dtype=tl.float32)
        if MODE == 5 or MODE == 6:
            dw_p_acc = tl.zeros([P_PAIRS], dtype=tl.float32)
            db_p_acc = tl.zeros([P_PAIRS], dtype=tl.float32)
            share_p_acc = tl.zeros([P_PAIRS], dtype=tl.float32)

        for it in range(rk_lo, rk_hi):
            rk = it * BK + tl.arange(0, BK)
            cmask = rk < KLEN
            kpos = tl.load(POS + rk, mask=cmask, other=0).to(tl.int32)
            work = cmask & (rk >= start) & (rk <= row) & (kpos >= SINK) & (kpos <= qpos - LOCAL)

            if MODE == 5 or MODE == 6:
                a_ptrs = DOTS + base_g + (2 * offs_p)[:, None].to(tl.int64) * stride_r + rk[None, :]
                b_ptrs = DOTS + base_g + (2 * offs_p + 1)[:, None].to(tl.int64) * stride_r + rk[None, :]
                a_pk = tl.load(a_ptrs, mask=cmask[None, :], other=0.0).to(tl.float32)
                b_pk = tl.load(b_ptrs, mask=cmask[None, :], other=0.0).to(tl.float32)
                if MODE == 5:
                    gate_pk = tl.maximum(a_pk, 0.0)
                    slope_a = tl.where(a_pk > 0.0, 1.0, 0.0)
                else:
                    gate_pk = tl.where(a_pk > 0.0, a_pk, a_pk * TAU)
                    slope_a = tl.where(a_pk > 0.0, 1.0, TAU)
                prod_pk = gate_pk * b_pk
                score = tl.sum(tl.where(keep_p, prod_pk * w_p + b_p, 0.0), axis=0)
                p = tl.where(work, tl.load(P_NL + base_p + rk, mask=cmask, other=0.0).to(tl.float32), 0.0)
                p_dot_s += tl.sum(tl.where(work, p * score, 0.0), axis=0)
                if DO_SHARE:
                    alpha_p = tl.where(keep_p & (a_pk > 0.0), 1.0, 0.0)
                    share_p_acc += tl.sum(p[None, :] * alpha_p, axis=1)
                if DO_BWD:
                    q_prob = tl.where(work, tl.exp(score - lse_k), 0.0)
                    d_score = tl.where(work, (q_prob - p) + (2.0 * Z_CAL * lse_k) * q_prob, 0.0)
                    dw_p_acc += tl.sum(d_score[None, :] * tl.where(keep_p, prod_pk, 0.0), axis=1)
                    if HAS_B:
                        db_p_acc += tl.sum(d_score[None, :] * tl.where(keep_p, 1.0, 0.0), axis=1)
                    da_pk = d_score[None, :] * tl.where(keep_p, w_p * slope_a * b_pk, 0.0)
                    db_pk = d_score[None, :] * tl.where(keep_p, w_p * gate_pk, 0.0)
                    da_ptrs = D_DOTS + base_g + (2 * offs_p)[:, None].to(tl.int64) * stride_r + rk[None, :]
                    db_ptrs = D_DOTS + base_g + (2 * offs_p + 1)[:, None].to(tl.int64) * stride_r + rk[None, :]
                    tl.store(da_ptrs, da_pk.to(tl.bfloat16), mask=cmask[None, :])
                    tl.store(db_ptrs, db_pk.to(tl.bfloat16), mask=cmask[None, :])
            else:
                d_ptrs = DOTS + base_g + offs_r[:, None].to(tl.int64) * stride_r + rk[None, :]
                dots_rk = tl.load(d_ptrs, mask=cmask[None, :], other=0.0).to(tl.float32)
                sr = dots_rk * w_r + b_r

                if MODE == 0:
                    sr_t = tl.where(keep_r, sr * INV_TAU, -1e9)
                    m_r = tl.max(sr_t, axis=0)
                    exp_r = tl.where(keep_r, tl.exp(sr_t - m_r[None, :]), 0.0)
                    sum_exp_r = tl.maximum(tl.sum(exp_r, axis=0), 1e-30)
                    score = TAU * (m_r + tl.log(sum_exp_r))
                    alpha_r = exp_r / sum_exp_r[None, :]
                elif MODE == 1:
                    sr_e = tl.where(keep_r, sr, -1e9)
                    m_r = tl.max(sr_e, axis=0)
                    exp_r = tl.where(keep_r, tl.exp(sr_e - m_r[None, :]), 0.0)
                    sum_exp_r = tl.maximum(tl.sum(exp_r, axis=0), 1e-30)
                    lse_v = m_r + tl.log(sum_exp_r)
                    mean_v = tl.sum(tl.where(keep_r, sr, 0.0), axis=0) / keep_cnt
                    score = 0.5 * mean_v + 0.5 * lse_v
                    alpha_r = tl.where(keep_r, (0.5 / keep_cnt) + 0.5 * (exp_r / sum_exp_r[None, :]), 0.0)
                elif MODE == 2:
                    relu_d = tl.maximum(dots_rk, 0.0)
                    score = tl.sum(tl.where(keep_r, relu_d * w_r + b_r, 0.0), axis=0)
                    alpha_r = tl.where(keep_r & (dots_rk > 0.0), 1.0, 0.0)
                elif MODE == 4:
                    lrelu_d = tl.where(dots_rk > 0.0, dots_rk, dots_rk * TAU)
                    score = tl.sum(tl.where(keep_r, lrelu_d * w_r + b_r, 0.0), axis=0)
                    alpha_r = tl.where(keep_r & (dots_rk > 0.0), 1.0, 0.0)
                elif MODE == 7:
                    relu_d = tl.maximum(dots_rk, 0.0)
                    sq_d = relu_d * relu_d
                    score = tl.sum(tl.where(keep_r, sq_d * w_r + b_r, 0.0), axis=0)
                    alpha_r = tl.where(keep_r & (dots_rk > 0.0), 1.0, 0.0)
                else:
                    sr_m = tl.where(keep_r, sr, -1e9)
                    score = tl.max(sr_m, axis=0)
                    is_max = keep_r & (sr_m >= score[None, :] - 1e-6)
                    cnt_max = tl.maximum(tl.sum(is_max.to(tl.float32), axis=0), 1.0)
                    alpha_r = is_max.to(tl.float32) / cnt_max[None, :]

                p = tl.where(work, tl.load(P_NL + base_p + rk, mask=cmask, other=0.0).to(tl.float32), 0.0)
                p_dot_s += tl.sum(tl.where(work, p * score, 0.0), axis=0)
                if DO_SHARE:
                    share_acc += tl.sum(p[None, :] * alpha_r, axis=1)

                if DO_BWD:
                    q_prob = tl.where(work, tl.exp(score - lse_k), 0.0)
                    d_score = tl.where(work, (q_prob - p) + (2.0 * Z_CAL * lse_k) * q_prob, 0.0)
                    if MODE == 2:
                        relu_d2 = tl.maximum(dots_rk, 0.0)
                        d_sr = d_score[None, :] * tl.where(keep_r & (dots_rk > 0.0), 1.0, 0.0)
                        dw_acc += tl.sum(d_score[None, :] * tl.where(keep_r, relu_d2, 0.0), axis=1)
                        if HAS_B:
                            db_acc += tl.sum(d_score[None, :] * tl.where(keep_r, 1.0, 0.0), axis=1)
                        dd_ptrs = D_DOTS + base_g + offs_r[:, None].to(tl.int64) * stride_r + rk[None, :]
                        tl.store(dd_ptrs, (d_sr * w_r).to(tl.bfloat16), mask=cmask[None, :])
                    elif MODE == 4:
                        lrelu_d2 = tl.where(dots_rk > 0.0, dots_rk, dots_rk * TAU)
                        slope_d = tl.where(dots_rk > 0.0, 1.0, TAU)
                        d_sr = d_score[None, :] * tl.where(keep_r, slope_d, 0.0)
                        dw_acc += tl.sum(d_score[None, :] * tl.where(keep_r, lrelu_d2, 0.0), axis=1)
                        if HAS_B:
                            db_acc += tl.sum(d_score[None, :] * tl.where(keep_r, 1.0, 0.0), axis=1)
                        dd_ptrs = D_DOTS + base_g + offs_r[:, None].to(tl.int64) * stride_r + rk[None, :]
                        tl.store(dd_ptrs, (d_sr * w_r).to(tl.bfloat16), mask=cmask[None, :])
                    elif MODE == 7:
                        relu_d2 = tl.maximum(dots_rk, 0.0)
                        sq_d2 = relu_d2 * relu_d2
                        d_sr = d_score[None, :] * tl.where(keep_r, 2.0 * relu_d2, 0.0)
                        dw_acc += tl.sum(d_score[None, :] * tl.where(keep_r, sq_d2, 0.0), axis=1)
                        if HAS_B:
                            db_acc += tl.sum(d_score[None, :] * tl.where(keep_r, 1.0, 0.0), axis=1)
                        dd_ptrs = D_DOTS + base_g + offs_r[:, None].to(tl.int64) * stride_r + rk[None, :]
                        tl.store(dd_ptrs, (d_sr * w_r).to(tl.bfloat16), mask=cmask[None, :])
                    else:
                        d_sr = d_score[None, :] * alpha_r
                        dw_acc += tl.sum(d_sr * dots_rk, axis=1)
                        if HAS_B:
                            db_acc += tl.sum(d_sr, axis=1)
                        dd_ptrs = D_DOTS + base_g + offs_r[:, None].to(tl.int64) * stride_r + rk[None, :]
                        tl.store(dd_ptrs, (d_sr * w_r).to(tl.bfloat16), mask=cmask[None, :])

        tl.store(ROW_KL + g_qs, h_p_row + lse_k - p_dot_s)
        if MODE == 5 or MODE == 6:
            zeros_p = tl.zeros([P_PAIRS], dtype=tl.float32)
            if DO_SHARE:
                tl.store(ROW_SHARE + w_p_idx, share_p_acc)
                tl.store(ROW_SHARE + w_o_idx, share_p_acc)
            if DO_BWD:
                tl.store(DW + w_p_idx, dw_p_acc)
                tl.store(DW + w_o_idx, zeros_p)
                if HAS_B:
                    tl.store(DB + w_p_idx, db_p_acc)
                    tl.store(DB + w_o_idx, zeros_p)
        else:
            if DO_SHARE:
                tl.store(ROW_SHARE + w_idx, share_acc)
            if DO_BWD:
                tl.store(DW + w_idx, dw_acc)
                if HAS_B:
                    tl.store(DB + w_idx, db_acc)


def fused_rhead_stripe_kl(
    dots_bf16: Tensor,           # [G, R, QS, KLEN] bf16 contiguous
    p_nl_norm: Tensor,           # [G, QS, KLEN] fp32 contiguous
    valid_q: Tensor,             # [G, QS] fp32 contiguous
    h_p: Tensor,                 # [G, QS] fp32 contiguous
    w_s: Tensor,                 # [G, R, QS] fp32 contiguous
    b_s: Optional[Tensor],       # [G, R, QS] fp32 contiguous or None
    keep_mask: Optional[Tensor], # [G, R, QS] uint8 contiguous or None
    starts_i32: Tensor,          # [N] int32
    pos_i32: Tensor,             # [N] int32
    *,
    qs: int,
    sink: int,
    local: int,
    activation: str,
    lse_tau: float = 1.0,
    z_cal_weight: float = 0.0,
    backward: bool = True,
    share_out: Optional[Tensor] = None,
) -> Tuple[Tensor, Optional[Tensor], Optional[Tensor], Optional[Tensor]]:
    """Run fused Triton R-head KL + optional backward for one query stripe.

    Returns: (row_kl [G, QS] fp32, d_dots [G, R, QS, KLEN] bf16 or None,
              dw [G, R, QS] fp32 or None, db [G, R, QS] fp32 or None).
    If `share_out` ([G, R, QS] fp32 contiguous) is provided, fills it in-place with
    teacher-mass-weighted head responsibility sum_k p_k * alpha_{r,k}.
    """
    assert triton is not None, "Triton is required for fused_rhead_stripe_kl"
    g, r, qlen, klen = dots_bf16.shape
    assert r in (1, 2, 4, 8, 16, 32), f"R={r} must be a power of 2 in 1..32"
    act_to_mode = {
        "lse": 0,
        "mix_lse": 1,
        "relu": 2,
        "max": 3,
        "leaky_relu": 4,
        "reglu": 5,
        "leaky_reglu": 6,
        "sqrelu": 7,
    }
    if activation not in act_to_mode:
        raise ValueError(f"Unsupported activation {activation!r}")
    mode = act_to_mode[activation]
    if mode in (5, 6):
        assert r >= 2 and (r % 2 == 0), f"ReGLU requires even R>=2, got R={r}"

    row_kl = torch.empty((g, qlen), device=dots_bf16.device, dtype=torch.float32)
    if backward:
        d_dots = torch.empty_like(dots_bf16)
        dw = torch.empty((g, r, qlen), device=dots_bf16.device, dtype=torch.float32)
        db = torch.empty((g, r, qlen), device=dots_bf16.device, dtype=torch.float32) if b_s is not None else dw
    else:
        d_dots = dots_bf16
        dw = row_kl
        db = row_kl

    b_arg = b_s if b_s is not None else w_s
    keep_arg = keep_mask if keep_mask is not None else starts_i32
    share_arg = share_out if share_out is not None else row_kl

    bk = 128 if r <= 4 else (64 if r <= 8 else (32 if r <= 16 else 16))
    num_warps = 4
    grid = (qlen, g)
    _fused_rhead_kl_bwd_kernel[grid](
        dots_bf16,
        p_nl_norm,
        valid_q,
        h_p,
        w_s,
        b_arg,
        keep_arg,
        starts_i32,
        pos_i32,
        d_dots,
        row_kl,
        dw,
        db,
        share_arg,
        int(qs),
        int(qlen),
        int(klen),
        int(qlen) * int(klen),
        float(lse_tau),
        1.0 / max(float(lse_tau), 1e-6),
        float(z_cal_weight),
        SINK=int(sink),
        LOCAL=int(local),
        R_HEADS=int(r),
        P_PAIRS=max(1, int(r) // 2),
        MODE=int(mode),
        HAS_B=(b_s is not None),
        HAS_KEEP=(keep_mask is not None),
        DO_BWD=bool(backward),
        DO_SHARE=(share_out is not None),
        BK=int(bk),
        num_warps=num_warps,
    )
    if not backward:
        return row_kl, None, None, None
    return row_kl, d_dots, dw, (db if b_s is not None else None)
