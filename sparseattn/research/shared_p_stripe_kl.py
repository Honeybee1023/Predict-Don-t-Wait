"""Stripe-Decoupled Shared-Teacher Multi-Student KL Kernel (v4: cuBLAS FP32-out + Zero-Spill Triton).

Architecture for training M students simultaneously on one frozen Teacher layer:
Per query stripe `[q_begin, q_end)` (auto-capped so workspace <= ~2.5 GB even at 64K):
  1. Teacher (1x per stripe, shared across ALL M students):
     - `cuBLAS` `bmm(TQ_stripe, TK_stripe^T, out_dtype=fp32)` -> exact FP32 logits.
     - `_v4_teacher_reduce_kernel`: zero-spill streaming reduction producing BF16 (or FP32)
       `P_STRIPE [G, QS, P_STRIDE]`, exact FP32 `MASS [G, QS]`, and exact FP32 `H_P [G, QS]`.
  2. Per Student (M students reuse `P_STRIPE`, `MASS`, `H_P`):
     - `cuBLAS` `mm`/`bmm(Q_stripe, K_slice^T, out_dtype=fp32)` -> exact FP32 `RAB [G, 2, QS, KLEN]`.
     - `_v4_student_row_kl_kernel`: zero-spill, zero-atomic row-wise streaming kernel
       computing exact online `lse_s`, `row_kl`, `dw`, optional `drb`, and writing masked
       BF16 `GAB [G, 2, QS, KLEN]` (0.0 outside valid mask; Inkling `REL_E=1024` has ~0 overhead).
     - `cuBLAS` `mm`/`bmm(GAB, K_slice, out_dtype=fp32)` -> exact `dQ` in one GEMM.
     - `cuBLAS` `mm`/`bmm(GAB^T, Q_stripe, out_dtype=fp32)` -> exact `dK` in one GEMM
       (automatically sums across groups and R=2 heads for shared-K with zero atomics!).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch import Tensor

from .fused_group_kl import (
    HAS_TRITON,
    _SCORE_MODE_MAP,
    _check_inputs,
)

if HAS_TRITON:
    import triton
    import triton.language as tl

    _LOG2E = tl.constexpr(1.4426950408889634)
    _LN2 = tl.constexpr(0.6931471805599453)

    @triton.jit(do_not_specialize=["N", "Q_BEGIN", "QS", "K_BEGIN", "KLEN", "P_STRIDE"])
    def _v4_teacher_reduce_kernel(
        LOGITS,   # [G, HG, QS, KLEN] fp32
        LSE_T,    # [G*HG, N] fp32
        STARTS,
        POS,
        P_STRIPE, # [G, QS, P_STRIDE] bf16 or fp32
        MASS,     # [G, QS] fp32
        H_P,      # [G, QS] fp32
        N,
        Q_BEGIN,
        QS,
        K_BEGIN,
        KLEN,
        P_STRIDE,
        SINK: tl.constexpr,
        LOCAL: tl.constexpr,
        G: tl.constexpr,
        HG: tl.constexpr,
        TD: tl.constexpr,
        BK: tl.constexpr,
    ):
        # Longest causal rows first for balanced SM wave completion.
        rq = tl.num_programs(0) - 1 - tl.program_id(0)
        g = tl.program_id(1)
        row = Q_BEGIN + rq
        start = tl.load(STARTS + row)
        qpos = tl.load(POS + row)
        out_off = g.to(tl.int64) * QS + rq
        if qpos <= SINK + LOCAL:
            tl.store(MASS + out_off, 0.0)
            tl.store(H_P + out_off, 0.0)
            return

        k_lo = tl.maximum(start + SINK, K_BEGIN)
        k_hi = tl.minimum(row - LOCAL + 1, K_BEGIN + KLEN)
        rk_lo = tl.maximum((k_lo - K_BEGIN) // BK, 0)
        rk_hi = tl.cdiv(tl.maximum(k_hi - K_BEGIN, 0), BK)

        scale2 = (TD ** -0.5) * 1.4426950408889634
        inv_hg = 1.0 / HG
        mass = 0.0
        h_p = 0.0
        ps = tl.multiple_of(P_STRIDE, 64)
        base_p = (g.to(tl.int64) * QS + rq) * ps
        stride_h = QS.to(tl.int64) * KLEN
        row_l = rq.to(tl.int64) * KLEN

        for it in range(rk_lo, rk_hi):
            rk = it * BK + tl.arange(0, BK)
            cmask = rk < KLEN
            cols = K_BEGIN + rk
            kpos = tl.load(POS + cols, mask=cmask, other=0)
            work = cmask & (cols <= row) & (cols >= start) & (kpos >= SINK) & (kpos <= qpos - LOCAL)
            p = tl.zeros([BK], dtype=tl.float32)
            for h in tl.static_range(HG):
                head = g * HG + h
                lh = tl.load(LSE_T + head.to(tl.int64) * N + row) * 1.4426950408889634
                l_off = (g.to(tl.int64) * HG + h) * stride_h + row_l + rk
                lg = tl.load(LOGITS + l_off, mask=cmask, other=0.0).to(tl.float32)
                p += tl.math.exp2(lg * scale2 - lh)
            p = tl.where(work, p * inv_hg, 0.0)
            tl.store(P_STRIPE + base_p + rk, p.to(P_STRIPE.dtype.element_ty), mask=cmask)
            mass += tl.sum(p, 0)
            h_p += tl.sum(tl.where(work, p * (tl.math.log2(tl.maximum(p, 1e-30)) * _LN2), 0.0), 0)

        log_mass = tl.math.log2(tl.maximum(mass, 1e-30)) * _LN2
        tl.store(MASS + out_off, mass)
        tl.store(H_P + out_off, h_p - mass * log_mass)

    @triton.jit(do_not_specialize=["N", "Q_BEGIN", "QS", "K_BEGIN", "KLEN", "P_STRIDE", "GRAD_SCALE"])
    def _v4_student_row_kl_kernel(
        RAB,      # [G, 2, QS, KLEN] fp32
        P_STRIPE, # [G, QS, P_STRIDE] bf16 or fp32
        MASS,     # [G, QS] fp32
        H_P,      # [G, QS] fp32
        W,        # [N, G, 2] fp32
        STARTS,
        POS,
        REL_B,    # [G, N, REL_E] fp32
        GAB_OUT,  # [G, 2, QS, KLEN] bf16 (or fp32)
        ROW_KL,   # [G, N] fp32
        DW,       # [N, G, 2] fp32
        DRB,      # [G, N, REL_E] fp32
        N,
        Q_BEGIN,
        QS,
        K_BEGIN,
        KLEN,
        P_STRIDE,
        GRAD_SCALE,
        SINK: tl.constexpr,
        LOCAL: tl.constexpr,
        G: tl.constexpr,
        REL_E: tl.constexpr,
        NEG_SLOPE: tl.constexpr,
        SCORE_MODE: tl.constexpr,
        BK: tl.constexpr,
        UNWEIGHTED: tl.constexpr = 0,
    ):
        rq = tl.num_programs(0) - 1 - tl.program_id(0)
        g = tl.program_id(1)
        row = Q_BEGIN + rq
        start = tl.load(STARTS + row)
        qpos = tl.load(POS + row)
        wbase = (row * G + g) * 2
        stride_r = QS.to(tl.int64) * KLEN
        base_a = (g.to(tl.int64) * 2) * stride_r + rq.to(tl.int64) * KLEN
        base_b = base_a + stride_r
        ps = tl.multiple_of(P_STRIDE, 64)
        base_p = (g.to(tl.int64) * QS + rq) * ps
        n_blk = tl.cdiv(KLEN, BK)
        z_out = tl.zeros([BK], dtype=GAB_OUT.dtype.element_ty)

        if qpos <= SINK + LOCAL:
            tl.store(ROW_KL + g.to(tl.int64) * N + row, 0.0)
            tl.store(DW + wbase, 0.0)
            tl.store(DW + wbase + 1, 0.0)
            for it in range(0, n_blk):
                rk = it * BK + tl.arange(0, BK)
                cmask = rk < KLEN
                tl.store(GAB_OUT + base_a + rk, z_out, mask=cmask)
                tl.store(GAB_OUT + base_b + rk, z_out, mask=cmask)
            return

        w_a = tl.load(W + wbase)
        w_b = tl.load(W + wbase + 1)
        out_off = g.to(tl.int64) * QS + rq
        mass = tl.load(MASS + out_off)
        h_p = tl.load(H_P + out_off)

        k_lo = tl.maximum(start + SINK, K_BEGIN)
        k_hi = tl.minimum(row - LOCAL + 1, K_BEGIN + KLEN)
        rk_lo = tl.maximum((k_lo - K_BEGIN) // BK, 0)
        rk_hi = tl.cdiv(tl.maximum(k_hi - K_BEGIN, 0), BK)

        # Guarantee exact 0.0 outside [rk_lo, rk_hi) for downstream cuBLAS GEMMs
        for it in range(0, rk_lo):
            rk = it * BK + tl.arange(0, BK)
            cmask = rk < KLEN
            tl.store(GAB_OUT + base_a + rk, z_out, mask=cmask)
            tl.store(GAB_OUT + base_b + rk, z_out, mask=cmask)
        for it in range(rk_hi, n_blk):
            rk = it * BK + tl.arange(0, BK)
            cmask = rk < KLEN
            tl.store(GAB_OUT + base_a + rk, z_out, mask=cmask)
            tl.store(GAB_OUT + base_b + rk, z_out, mask=cmask)

        # Pass 1: online LSE
        m_s = -float("inf")
        l_s = 0.0
        for it in range(rk_lo, rk_hi):
            rk = it * BK + tl.arange(0, BK)
            cmask = rk < KLEN
            cols = K_BEGIN + rk
            kpos = tl.load(POS + cols, mask=cmask, other=0)
            work = cmask & (cols <= row) & (cols >= start) & (kpos >= SINK) & (kpos <= qpos - LOCAL)
            ra_raw = tl.load(RAB + base_a + rk, mask=cmask, other=0.0).to(tl.float32)
            rb_raw = tl.load(RAB + base_b + rk, mask=cmask, other=0.0).to(tl.float32)

            if SCORE_MODE == 0:
                if NEG_SLOPE == 0.0:
                    ra = tl.maximum(ra_raw, 0.0)
                    rb = tl.maximum(rb_raw, 0.0)
                elif NEG_SLOPE == 1.0:
                    ra = ra_raw
                    rb = rb_raw
                else:
                    ra = tl.where(ra_raw > 0.0, ra_raw, NEG_SLOPE * ra_raw)
                    rb = tl.where(rb_raw > 0.0, rb_raw, NEG_SLOPE * rb_raw)
                s = w_a * ra + w_b * rb
            elif SCORE_MODE == 1:
                sa = 1.0 / (1.0 + tl.math.exp2(-ra_raw * _LOG2E))
                sb = 1.0 / (1.0 + tl.math.exp2(-rb_raw * _LOG2E))
                s = w_a * (ra_raw * sa) + w_b * (rb_raw * sb)
            elif SCORE_MODE == 2:
                ua = w_a * ra_raw
                vb = w_b * rb_raw
                m_uv = tl.maximum(ua, vb)
                e_uv = tl.math.exp2(-tl.abs(ua - vb) * _LOG2E)
                s = m_uv + tl.math.log2(1.0 + e_uv) * _LN2
            elif SCORE_MODE == 3:
                s = tl.maximum(w_a * ra_raw, w_b * rb_raw)
            else:
                ua = w_a * ra_raw
                vb = w_b * rb_raw
                m_uv = tl.maximum(ua, vb)
                e_uv = tl.math.exp2(-tl.abs(ua - vb) * _LOG2E)
                s = 0.25 * (ua + vb) + 0.5 * (m_uv + tl.math.log2(1.0 + e_uv) * _LN2)

            if REL_E > 0:
                if row - (K_BEGIN + it * BK) - BK + 1 < REL_E:
                    dist = row - cols
                    band = work & (dist < REL_E)
                    s += tl.load(REL_B + (g.to(tl.int64) * N + row) * REL_E + dist, mask=band, other=0.0)

            s_m = tl.where(work, s, -float("inf"))
            m_tile = tl.max(s_m, 0)
            m_new = tl.maximum(m_s, m_tile)
            m_safe = tl.where(m_new == -float("inf"), 0.0, m_new)
            l_s = l_s * tl.math.exp2((m_s - m_safe) * _LOG2E) + tl.sum(
                tl.where(work, tl.math.exp2((s_m - m_safe) * _LOG2E), 0.0), 0
            )
            m_s = m_new

        lse_s = tl.where(l_s > 0.0, m_s + tl.math.log2(tl.maximum(l_s, 1e-30)) * _LN2, 0.0)

        # Pass 2: exact KL + DW + DRB + GA/GB
        p_dot_s = 0.0
        dw_a = 0.0
        dw_b = 0.0
        for it in range(rk_lo, rk_hi):
            rk = it * BK + tl.arange(0, BK)
            cmask = rk < KLEN
            cols = K_BEGIN + rk
            kpos = tl.load(POS + cols, mask=cmask, other=0)
            work = cmask & (cols <= row) & (cols >= start) & (kpos >= SINK) & (kpos <= qpos - LOCAL)
            ra_raw = tl.load(RAB + base_a + rk, mask=cmask, other=0.0).to(tl.float32)
            rb_raw = tl.load(RAB + base_b + rk, mask=cmask, other=0.0).to(tl.float32)
            p = tl.where(work, tl.load(P_STRIPE + base_p + rk, mask=cmask, other=0.0).to(tl.float32), 0.0)

            if SCORE_MODE == 0:
                if NEG_SLOPE == 0.0:
                    ra = tl.maximum(ra_raw, 0.0)
                    rb = tl.maximum(rb_raw, 0.0)
                elif NEG_SLOPE == 1.0:
                    ra = ra_raw
                    rb = rb_raw
                else:
                    ra = tl.where(ra_raw > 0.0, ra_raw, NEG_SLOPE * ra_raw)
                    rb = tl.where(rb_raw > 0.0, rb_raw, NEG_SLOPE * rb_raw)
                s = w_a * ra + w_b * rb
            elif SCORE_MODE == 1:
                sa = 1.0 / (1.0 + tl.math.exp2(-ra_raw * _LOG2E))
                sb = 1.0 / (1.0 + tl.math.exp2(-rb_raw * _LOG2E))
                ra = ra_raw * sa
                rb = rb_raw * sb
                s = w_a * ra + w_b * rb
            elif SCORE_MODE == 2:
                ua = w_a * ra_raw
                vb = w_b * rb_raw
                m_uv = tl.maximum(ua, vb)
                e_uv = tl.math.exp2(-tl.abs(ua - vb) * _LOG2E)
                s = m_uv + tl.math.log2(1.0 + e_uv) * _LN2
            elif SCORE_MODE == 3:
                ua = w_a * ra_raw
                vb = w_b * rb_raw
                s = tl.maximum(ua, vb)
            else:
                ua = w_a * ra_raw
                vb = w_b * rb_raw
                m_uv = tl.maximum(ua, vb)
                e_uv = tl.math.exp2(-tl.abs(ua - vb) * _LOG2E)
                s = 0.25 * (ua + vb) + 0.5 * (m_uv + tl.math.log2(1.0 + e_uv) * _LN2)

            if REL_E > 0:
                if row - (K_BEGIN + it * BK) - BK + 1 < REL_E:
                    dist = row - cols
                    band = work & (dist < REL_E)
                    s += tl.load(REL_B + (g.to(tl.int64) * N + row) * REL_E + dist, mask=band, other=0.0)

            qprob = tl.where(work, tl.math.exp2((s - lse_s) * _LOG2E), 0.0)
            p_dot_s += tl.sum(tl.where(work, p * s, 0.0), 0)
            if UNWEIGHTED:
                valid_row = mass > 1e-6
                inv_m = tl.where(valid_row, 1.0 / tl.maximum(mass, 1e-12), 0.0)
                gs = tl.where(work & valid_row, (qprob - p * inv_m) * GRAD_SCALE, 0.0)
            else:
                gs = tl.where(work, (mass * qprob - p) * GRAD_SCALE, 0.0)

            if REL_E > 0:
                if row - (K_BEGIN + it * BK) - BK + 1 < REL_E:
                    dist = row - cols
                    band = cmask & (dist >= 0) & (dist < REL_E)
                    tl.store(DRB + (g.to(tl.int64) * N + row) * REL_E + dist, gs, mask=band)

            if SCORE_MODE == 0:
                dw_a += tl.sum(gs * ra, 0)
                dw_b += tl.sum(gs * rb, 0)
                if NEG_SLOPE == 0.0:
                    ga = tl.where(ra_raw > 0.0, gs * w_a, 0.0)
                    gb = tl.where(rb_raw > 0.0, gs * w_b, 0.0)
                elif NEG_SLOPE == 1.0:
                    ga = gs * w_a
                    gb = gs * w_b
                else:
                    ga = tl.where(ra_raw > 0.0, gs * w_a, gs * (w_a * NEG_SLOPE))
                    gb = tl.where(rb_raw > 0.0, gs * w_b, gs * (w_b * NEG_SLOPE))
            elif SCORE_MODE == 1:
                dw_a += tl.sum(gs * ra, 0)
                dw_b += tl.sum(gs * rb, 0)
                ga = gs * w_a * (sa * (1.0 + ra_raw * (1.0 - sa)))
                gb = gs * w_b * (sb * (1.0 + rb_raw * (1.0 - sb)))
            elif SCORE_MODE == 2:
                inv_1pe = 1.0 / (1.0 + e_uv)
                pa = tl.where(ua >= vb, inv_1pe, e_uv * inv_1pe)
                gu = gs * pa
                gv = gs * (1.0 - pa)
                dw_a += tl.sum(gu * ra_raw, 0)
                dw_b += tl.sum(gv * rb_raw, 0)
                ga = gu * w_a
                gb = gv * w_b
            elif SCORE_MODE == 3:
                pa = tl.where(ua >= vb, 1.0, 0.0)
                gu = gs * pa
                gv = gs * (1.0 - pa)
                dw_a += tl.sum(gu * ra_raw, 0)
                dw_b += tl.sum(gv * rb_raw, 0)
                ga = gu * w_a
                gb = gv * w_b
            else:
                inv_1pe = 1.0 / (1.0 + e_uv)
                sig_uv = tl.where(ua >= vb, inv_1pe, e_uv * inv_1pe)
                pa = 0.25 + 0.5 * sig_uv
                gu = gs * pa
                gv = gs * (1.0 - pa)
                dw_a += tl.sum(gu * ra_raw, 0)
                dw_b += tl.sum(gv * rb_raw, 0)
                ga = gu * w_a
                gb = gv * w_b

            tl.store(GAB_OUT + base_a + rk, ga.to(GAB_OUT.dtype.element_ty), mask=cmask)
            tl.store(GAB_OUT + base_b + rk, gb.to(GAB_OUT.dtype.element_ty), mask=cmask)

        if UNWEIGHTED:
            valid_row = mass > 1e-6
            inv_m = tl.where(valid_row, 1.0 / tl.maximum(mass, 1e-12), 0.0)
            row_kl = tl.where(valid_row, (h_p + mass * lse_s - p_dot_s) * inv_m, 0.0)
        else:
            row_kl = tl.where(mass > 0.0, h_p + mass * lse_s - p_dot_s, 0.0)
        tl.store(ROW_KL + g.to(tl.int64) * N + row, row_kl)
        tl.store(DW + wbase, dw_a)
        tl.store(DW + wbase + 1, dw_b)


@dataclass
class StudentKLInput:
    q: Tensor  # [N, G, 2, D] bf16
    k: Tensor  # [N, D] or [N, G, D] bf16
    w: Tensor  # [N, G, 2] fp32
    grad_scale: float
    rel_bias: Optional[Tensor] = None
    negative_slope: float = 0.0
    score_mode: str = "mix_lse"
    unweighted_kl: bool = False


def shared_p_stripe_multi_student_kl(
    tq: Tensor,
    tk: Tensor,
    teacher_lse: Tensor,
    starts: Tensor,
    positions: Tensor,
    students: Sequence[StudentKLInput],
    *,
    sink: int,
    local: int,
    starts_cpu: Optional[np.ndarray] = None,
    stripe_q: int = 1024,
    block_q: int = 64,
    block_k: int = 512,
    num_warps: int = 4,
    num_stages: int = 2,
    p_dtype: torch.dtype = torch.bfloat16,
    exact_fp32: bool = False,
) -> List[Tuple[Tensor, Tensor, Tensor, Tensor, Optional[Tensor]]]:
    """Compute `(loss, dq, dk, dw, drb)` for M students sharing ONE Teacher P_stripe pass.

    Default (`exact_fp32=False`): FP32 cuBLAS forward logits/scores, BF16 `P_STRIPE` & `GAB`
    with FP32 `dq`/`dk` cuBLAS accumulation (`|dL| ~ 1e-6`, `dq/dk cos > 0.99998`, ~8.4ms/L/stu).
    `exact_fp32=True`: FP32 `P_STRIPE` & FP32 `GAB` (`|dL| ~ 1e-8`, `dq/dk rel ~ 1e-6`).
    """
    if not HAS_TRITON:
        raise RuntimeError("shared_p_stripe_multi_student_kl requires Triton")
    if not students:
        return []

    tq = tq.contiguous()
    n = int(tq.shape[1])
    g = int(tk.shape[0])
    td = int(tq.shape[2])
    hg = int(tq.shape[0]) // g
    tk = tk[:, :n].contiguous()
    tq_4d = tq.view(g, hg, n, td)
    lse_t = teacher_lse.float().contiguous()
    starts32 = starts.to(torch.int32).contiguous()
    pos32 = positions.to(torch.int32).contiguous()
    if starts_cpu is None:
        starts_cpu = starts.detach().cpu().numpy()

    dev = tq.device
    any_unweighted = any(bool(st.unweighted_kl) for st in students)
    eff_p_dtype = torch.float32 if (exact_fp32 or any_unweighted) else p_dtype
    gab_dtype = torch.float32 if exact_fp32 else torch.bfloat16

    # Cap stripe_q so teacher logits [G, HG, QS, N] FP32 stays <= 1.6 GiB (1024 at 16K, 256 at 64K)
    max_sq_by_mem = max(64, int((1600 * 1024 * 1024) // max(1, 4 * g * hg * n)))
    max_sq_by_mem = (max_sq_by_mem // 64) * 64 or 64
    eff_stripe_q = min(int(stripe_q), max_sq_by_mem)

    # Pre-allocate per-student outputs and contiguous [G, 2, N, D] / [G, N, D] views
    prepped = []
    for st in students:
        q_c = st.q.contiguous()
        k_c = st.k.contiguous()
        w_c = st.w.float().contiguous()
        _check_inputs(tq, tk, q_c, k_c, w_c)
        if q_c.shape[2] != 2:
            raise ValueError(f"shared_p_stripe_multi_student_kl supports R=2, got R={q_c.shape[2]}")
        if st.score_mode not in _SCORE_MODE_MAP or _SCORE_MODE_MAP[st.score_mode] >= 5:
            raise ValueError(f"Unsupported score_mode={st.score_mode!r} in v4 r2 kernel")
        rb_c = None if st.rel_bias is None else st.rel_bias.float().contiguous()
        per_group_k = k_c.ndim == 3
        q_perm = q_c.permute(1, 2, 0, 3).contiguous()  # [G, 2, N, D] bf16
        k_perm = k_c.permute(1, 0, 2).contiguous() if per_group_k else k_c  # [G, N, D] or [N, D]
        row_kl = torch.empty((g, n), device=dev, dtype=torch.float32)
        dq = torch.empty_like(q_c, dtype=torch.float32)
        dw = torch.empty_like(w_c, dtype=torch.float32)
        dk_acc = torch.zeros_like(k_perm, dtype=torch.float32)
        drb = None if rb_c is None else torch.zeros_like(rb_c)
        prepped.append((st, q_perm, k_perm, w_c, rb_c, per_group_k, row_kl, dq, dw, dk_acc, drb))

    # Reusable stripe scratch buffers (zero reallocation across stripes and students)
    max_p_stride = ((n + 63) // 64) * 64
    p_buf = torch.empty(g * eff_stripe_q * max_p_stride, device=dev, dtype=eff_p_dtype)
    gab_buf = torch.empty(g * 2 * eff_stripe_q * n, device=dev, dtype=gab_dtype)
    mass_buf = torch.empty((g, eff_stripe_q), device=dev, dtype=torch.float32)
    h_p_buf = torch.empty((g, eff_stripe_q), device=dev, dtype=torch.float32)
    total_valid_gpu = torch.zeros((), device=dev, dtype=torch.int64) if any_unweighted else None

    t_bk = 1024
    s_bk = int(block_k)

    for q_begin in range(0, n, eff_stripe_q):
        q_end = min(q_begin + eff_stripe_q, n)
        qs = q_end - q_begin
        k_begin = int(starts_cpu[q_begin:q_end].min())
        k_len = q_end - k_begin
        p_stride = ((k_len + 63) // 64) * 64

        p_stripe = p_buf[: g * qs * p_stride].view(g, qs, p_stride)
        mass = mass_buf[:, :qs]
        h_p = h_p_buf[:, :qs]

        # 1) Teacher logits via cuBLAS (exact FP32 output) + streaming reduction to P_STRIPE
        tq_s = tq_4d[:, :, q_begin:q_end, :].reshape(g, hg * qs, td)
        tk_s = tk[:, k_begin:q_end, :].transpose(1, 2)  # [G, TD, KLEN]
        logits_t = torch.bmm(tq_s, tk_s, out_dtype=torch.float32).view(g, hg, qs, k_len)
        _v4_teacher_reduce_kernel[(qs, g)](
            logits_t,
            lse_t,
            starts32,
            pos32,
            p_stripe,
            mass,
            h_p,
            n,
            q_begin,
            qs,
            k_begin,
            k_len,
            p_stride,
            SINK=int(sink),
            LOCAL=int(local),
            G=g,
            HG=hg,
            TD=td,
            BK=t_bk,
            num_warps=4,
        )
        del logits_t
        if total_valid_gpu is not None:
            total_valid_gpu += (mass > 1e-6).sum()

        # 2) All M students share P_STRIPE, MASS, H_P
        gab = gab_buf[: g * 2 * qs * k_len].view(g, 2, qs, k_len)
        for st, q_perm, k_perm, w_c, rb_c, per_group_k, row_kl, dq, dw, dk_acc, drb in prepped:
            d = int(q_perm.shape[3])
            rel_e = 0 if rb_c is None else int(rb_c.shape[2])
            rb_arg = mass if rb_c is None else rb_c
            drb_arg = mass if drb is None else drb
            sc_mode = _SCORE_MODE_MAP[st.score_mode]
            neg_s = float(st.negative_slope)
            is_unw = bool(st.unweighted_kl)
            g_scale = 1.0 if is_unw else float(st.grad_scale)

            # 2a) Student scores via cuBLAS (exact FP32 output)
            if per_group_k:
                q_s = q_perm[:, :, q_begin:q_end, :].reshape(g, 2 * qs, d)
                k_s = k_perm[:, k_begin:q_end, :]  # [G, KLEN, D]
                rab = torch.bmm(q_s, k_s.transpose(1, 2), out_dtype=torch.float32).view(g, 2, qs, k_len)
            else:
                q_s = q_perm[:, :, q_begin:q_end, :].reshape(2 * g * qs, d)
                k_s = k_perm[k_begin:q_end, :]  # [KLEN, D]
                rab = torch.mm(q_s, k_s.T, out_dtype=torch.float32).view(g, 2, qs, k_len)

            # 2b) Fused row-wise LSE + KL + DW + DRB + masked GA/GB
            _v4_student_row_kl_kernel[(qs, g)](
                rab,
                p_stripe,
                mass,
                h_p,
                w_c,
                starts32,
                pos32,
                rb_arg,
                gab,
                row_kl,
                dw,
                drb_arg,
                n,
                q_begin,
                qs,
                k_begin,
                k_len,
                p_stride,
                g_scale,
                SINK=int(sink),
                LOCAL=int(local),
                G=g,
                REL_E=rel_e,
                NEG_SLOPE=neg_s,
                SCORE_MODE=sc_mode,
                BK=s_bk,
                UNWEIGHTED=1 if is_unw else 0,
                num_warps=num_warps,
            )
            del rab

            # 2c) dQ and dK via cuBLAS (zero atomics, FP32 output!)
            if per_group_k:
                gab3d = gab.view(g, 2 * qs, k_len)
                if exact_fp32:
                    dq_s = torch.bmm(gab3d, k_s.float())
                    dk_acc[:, k_begin:q_end, :].add_(torch.bmm(gab3d.transpose(1, 2), q_s.float()))
                else:
                    dq_s = torch.bmm(gab3d, k_s, out_dtype=torch.float32)
                    dk_acc[:, k_begin:q_end, :].add_(torch.bmm(gab3d.transpose(1, 2), q_s, out_dtype=torch.float32))
                dq[q_begin:q_end].copy_(dq_s.view(g, 2, qs, d).permute(2, 0, 1, 3))
            else:
                gab2d = gab.view(2 * g * qs, k_len)
                if exact_fp32:
                    dq_s = torch.mm(gab2d, k_s.float())
                    dk_acc[k_begin:q_end, :].add_(torch.mm(gab2d.T, q_s.float()))
                else:
                    dq_s = torch.mm(gab2d, k_s, out_dtype=torch.float32)
                    dk_acc[k_begin:q_end, :].add_(torch.mm(gab2d.T, q_s, out_dtype=torch.float32))
                dq[q_begin:q_end].copy_(dq_s.view(g, 2, qs, d).permute(2, 0, 1, 3))

    results = []
    valid_denom_f64 = total_valid_gpu.to(torch.float64).clamp_min(1.0) if total_valid_gpu is not None else None
    valid_inv_f32 = (1.0 / valid_denom_f64.to(torch.float32)) if valid_denom_f64 is not None else None
    for st, _, _, _, _, per_group_k, row_kl, dq, dw, dk_acc, drb in prepped:
        if st.unweighted_kl:
            assert valid_denom_f64 is not None and valid_inv_f32 is not None
            loss = row_kl.to(torch.float64).sum() / valid_denom_f64
            g_mult = valid_inv_f32 * float(st.grad_scale)
            dq.mul_(g_mult)
            dw.mul_(g_mult)
            dk_acc.mul_(g_mult)
            if drb is not None:
                drb.mul_(g_mult)
        else:
            loss = row_kl.to(torch.float64).sum() / float(g * n)
        dk = dk_acc.permute(1, 0, 2).contiguous() if per_group_k else dk_acc
        results.append((loss, dq, dk, dw, drb))
    return results
