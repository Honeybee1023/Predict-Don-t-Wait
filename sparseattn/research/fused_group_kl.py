"""Fused per-group distillation KL for `CleanGroupIndexer` training (`--fused-loss`).

`compute_layer_striped_loss` materializes, per 256-query stripe, the teacher
group probabilities `[8, q, s]`, the student scores `[8, q, s]` and their
gradient, then calls autograd: 64 stripes x 36 layers = 2,304 stripes and
~140K kernel launches per 16K pack.  This module computes the same loss and the
same gradients w.r.t. the indexer projections `(q, k, w)` with zero full `[q, s]`
score matrices across the sequence.  The teacher log-sum-exp `teacher_lse [H, N]`
is an input: the backbone's flash attention already computes it
(`varlen_attn(..., return_aux=AuxRequest(lse=True))`).

On Hopper (SM90+) with Triton 2D hardware TMA (`TensorDescriptor`) and
`wgmma.mma_async` (`BQ = 64`), the forward/backward executes with zero register
spills (`STACK = 0`) and zero global atomics (`RED.E.ADD = 0`, bitwise
deterministic `dk`):

1. Pass 1 (query-major, `BQ = 64`):
   - `_outside_mass_kernel` (`BK = 32`): computes teacher mass on `R_q` as one
     minus teacher mass on excluded sink and local keys.
   - `_lse_interior_kernel` (`BK = 128`) + `_lse_boundary_kernel` (`BK = 64`):
     computes student log-sum-exp over `R_q` with branchless interior `wgmma`
     pipelining (`num_stages = 3`) and exact masked boundary handling.
2. Pass 2 (bounded 2D `(stripe_q, stripe_k)` workspace `<= 2–4 GiB`):
   - `_teacher_gs_interior_kernel` + `_teacher_gs_boundary_kernel` (`BQ = 64,
     BK = 32`): computes teacher `p` and student `q` once, accumulates exact
     `row_kl`, `dw` and optional `d_rel_bias`, and stores the fp32 score
     gradient `gs = (mass * q - p) * grad_scale` via 2D TMA (`UTMASTG`).
   - `_student_dq_tma_kernel` (`BQ = 64, BK = 64, num_stages = 3`): query-major
     `wgmma` pass accumulating `dq` using bf16 hi+lo gradient splitting (~16
     mantissa bits).
   - `_student_dk_interior_kernel` (`BK = 64, BQ = 64, num_stages = 3`) +
     `_student_dk_boundary_kernel` (`BK = 64, BQ = 64`): key-major `wgmma` pass
     accumulating per-group `dk_part [G, N, D]` without atomics, summed once at
     the end (`dk = dk_part.sum(0)`).

On pre-Hopper GPUs (`< SM90`), the module falls back cleanly to the two-kernel
`_prep_kernel` + `_grad_kernel` implementation.

Semantics match `objectives._masked_kl_kernel` (conditional KL on `R_q`; a row
counts only with `>= 2` candidates and positive teacher mass).  `R_q` is the
causal same-document set, minus keys at positions `< sink` and keys within
`local` of the query (`sink = local = 0` gives `full_kl`).  Scale is fixed at
`TD ** -0.5` (teacher) and `1.0` (student, matching `CleanGroupIndexer`).

With `rope_mode='inkling'`, `CleanGroupIndexer` adds a query-dependent band
bias `rel_bias[g, i, i - j]` to student score `(g, i, j)` when `0 <= i - j < E`
(`rel_bias: [G, N, E]` fp32).  Its score gradient at `(g, i, j)` equals `gs`
for `j = i - d` (`0 <= d < E`) and zero outside `R_q` (`gs` is already zero
there), so `d_rel_bias[g, i, d] = gs[g, i, i - d]` is written directly in
`_teacher_gs_boundary_kernel` (or `_grad_kernel` on `< SM90`) with no atomic.
"""
from __future__ import annotations

import os
from typing import Dict, Optional, Tuple

import torch
from torch import Tensor

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:  # pragma: no cover - CPU test environments without Triton
    HAS_TRITON = False

try:
    from triton.tools.tensor_descriptor import TensorDescriptor

    HAS_TENSOR_DESCRIPTOR = True
except ImportError:  # pragma: no cover
    TensorDescriptor = None  # type: ignore[assignment]
    HAS_TENSOR_DESCRIPTOR = False


_GS_WS_CACHE: Dict[Optional[int], Tensor] = {}


def _get_gs_workspace(dev: torch.device, numel: int) -> Tensor:
    key = dev.index
    buf = _GS_WS_CACHE.get(key)
    if buf is None or buf.device != dev or buf.numel() < numel:
        buf = torch.empty(numel, device=dev, dtype=torch.float32)
        _GS_WS_CACHE[key] = buf
    return buf


def _can_use_sm90_tma(dev: torch.device, hg: int, td: int, d: int, sink: int, local: int) -> bool:
    if not (HAS_TRITON and HAS_TENSOR_DESCRIPTOR) or dev.type != "cuda":
        return False
    env = os.environ.get("SPARSE_FUSED_KL_TMA", "").strip()
    if env == "0":
        return False
    if sink < 0 or local < 0 or hg != 4:
        return False
    if td < 16 or d < 16 or (td % 16) != 0 or (d % 16) != 0:
        return False
    major, _ = torch.cuda.get_device_capability(dev)
    if env == "1":
        return major >= 9
    return major == 9


if HAS_TRITON:

    # =========================================================================
    # Hopper SM90+ 2D-TMA + wgmma Zero-Spill Split Pipeline
    # =========================================================================

    @triton.jit
    def _outside_mass_kernel(
        desc_tq2d,
        desc_tk2d,
        STARTS,
        POS,
        LSE_T,
        MASS_OUT,
        N,
        SINK: tl.constexpr,
        LOCAL: tl.constexpr,
        G: tl.constexpr,
        HG: tl.constexpr,
        TD: tl.constexpr,
        BQ: tl.constexpr,
        BK: tl.constexpr,
    ):
        g = tl.program_id(1)
        q0 = tl.program_id(0) * BQ
        rows = q0 + tl.arange(0, BQ)
        rmask = rows < N
        starts = tl.load(STARTS + rows, mask=rmask, other=0)
        qpos = tl.load(POS + rows, mask=rmask, other=0)
        cnt_ok = rmask & (qpos - LOCAL - SINK + 1 >= 2)
        if tl.sum(cnt_ok.to(tl.int32), 0) == 0:
            tl.store(MASS_OUT + g.to(tl.int64) * N + rows, tl.zeros((BQ,), tl.float32), mask=rmask)
            return

        h0 = g * HG
        lb = LSE_T + h0.to(tl.int64) * N + rows
        l0 = tl.load(lb, mask=rmask, other=0.0) * 1.4426950408889634
        l1 = tl.load(lb + N, mask=rmask, other=0.0) * 1.4426950408889634
        l2 = tl.load(lb + 2 * N, mask=rmask, other=0.0) * 1.4426950408889634
        l3 = tl.load(lb + 3 * N, mask=rmask, other=0.0) * 1.4426950408889634

        tq0 = desc_tq2d.load([h0 * N + q0, 0])
        tq1 = desc_tq2d.load([(h0 + 1) * N + q0, 0])
        tq2 = desc_tq2d.load([(h0 + 2) * N + q0, 0])
        tq3 = desc_tq2d.load([(h0 + 3) * N + q0, 0])
        scale2 = TD ** -0.5 * 1.4426950408889634
        tk_g_row0 = g * N
        p_out = tl.zeros((BQ,), tl.float32)

        if SINK > 0:
            min_s = tl.min(tl.where(cnt_ok, starts, N), 0)
            max_s = tl.max(tl.where(cnt_ok, starts, 0), 0)
            s_t0 = min_s // BK
            s_t1 = tl.cdiv(tl.minimum(max_s + SINK, N), BK)
            for st in range(s_t0, s_t1):
                start = st * BK
                cols = start + tl.arange(0, BK)
                cmask = cols < N
                kpos = tl.load(POS + cols, mask=cmask, other=SINK)
                valid = (
                    cnt_ok[:, None]
                    & cmask[None, :]
                    & (cols[None, :] <= rows[:, None])
                    & (cols[None, :] >= starts[:, None])
                )
                sink_m = valid & (kpos[None, :] < SINK)
                kt = tl.trans(desc_tk2d.load([tk_g_row0 + start, 0]))
                p = tl.math.exp2(tl.dot(tq0, kt) * scale2 - l0[:, None])
                p += tl.math.exp2(tl.dot(tq1, kt) * scale2 - l1[:, None])
                p += tl.math.exp2(tl.dot(tq2, kt) * scale2 - l2[:, None])
                p = (p + tl.math.exp2(tl.dot(tq3, kt) * scale2 - l3[:, None])) * 0.25
                p_out += tl.sum(tl.where(sink_m, p, 0.0), 1)

        if LOCAL > 0:
            l_t0 = tl.maximum(q0 - LOCAL + 1, 0) // BK
            l_t1 = tl.cdiv(tl.minimum(q0 + BQ, N), BK)
            for lt in range(l_t0, l_t1):
                start = lt * BK
                cols = start + tl.arange(0, BK)
                cmask = cols < N
                kpos = tl.load(POS + cols, mask=cmask, other=0)
                valid = (
                    cnt_ok[:, None]
                    & cmask[None, :]
                    & (cols[None, :] <= rows[:, None])
                    & (cols[None, :] >= starts[:, None])
                )
                loc_m = valid & (kpos[None, :] >= SINK) & (kpos[None, :] > qpos[:, None] - LOCAL)
                kt = tl.trans(desc_tk2d.load([tk_g_row0 + start, 0]))
                p = tl.math.exp2(tl.dot(tq0, kt) * scale2 - l0[:, None])
                p += tl.math.exp2(tl.dot(tq1, kt) * scale2 - l1[:, None])
                p += tl.math.exp2(tl.dot(tq2, kt) * scale2 - l2[:, None])
                p = (p + tl.math.exp2(tl.dot(tq3, kt) * scale2 - l3[:, None])) * 0.25
                p_out += tl.sum(tl.where(loc_m, p, 0.0), 1)

        mass = tl.where(cnt_ok, tl.maximum(1.0 - p_out, 0.0), 0.0)
        tl.store(MASS_OUT + g.to(tl.int64) * N + rows, mass, mask=rmask)

    @triton.jit
    def _lse_interior_kernel(
        desc_q2d,
        desc_k2d,
        W,
        STARTS,
        POS,
        MS_OUT,
        ZS_OUT,
        N,
        SINK: tl.constexpr,
        LOCAL: tl.constexpr,
        G: tl.constexpr,
        D: tl.constexpr,
        BQ: tl.constexpr,
        BK: tl.constexpr,
        REL_E: tl.constexpr,
    ):
        g = tl.program_id(1)
        q0 = (tl.num_programs(0) - 1 - tl.program_id(0)) * BQ
        rows = q0 + tl.arange(0, BQ)
        rmask = rows < N
        starts = tl.load(STARTS + rows, mask=rmask, other=N)
        qpos = tl.load(POS + rows, mask=rmask, other=0)

        cnt_ok = rmask & (qpos - LOCAL - SINK + 1 >= 2)
        min_s = tl.min(tl.where(cnt_ok, starts, N), 0)
        max_s = tl.max(tl.where(cnt_ok, starts, -1), 0)
        full_q = (q0 + BQ <= N) & (tl.sum(cnt_ok.to(tl.int32), 0) == BQ) & (min_s == max_s)

        c_lo = (min_s + SINK + BK - 1) // BK
        k_clean_lim = q0 - tl.maximum(LOCAL, REL_E) + 1
        c_hi = tl.where(k_clean_lim >= BK, k_clean_lim // BK, 0)
        has_clean = full_q & (c_lo < c_hi)

        neg = -float("inf")
        ms = tl.full((BQ,), neg, tl.float32)
        zs = tl.zeros((BQ,), tl.float32)

        if has_clean:
            q_a = desc_q2d.load([(g * 2) * N + q0, 0])
            q_b = desc_q2d.load([(g * 2 + 1) * N + q0, 0])
            wbase = (rows * G + g) * 2
            w_a = tl.load(W + wbase)
            w_b = tl.load(W + wbase + 1)
            for it in range(c_lo, c_hi):
                start = it * BK
                ks = tl.trans(desc_k2d.load([start, 0]))
                s = w_a[:, None] * tl.maximum(tl.dot(q_a, ks), 0.0)
                s += w_b[:, None] * tl.maximum(tl.dot(q_b, ks), 0.0)
                nm = tl.maximum(ms, tl.max(s, 1))
                alpha = tl.where(ms == neg, 0.0, tl.exp(ms - nm))
                zs = zs * alpha + tl.sum(tl.exp(s - nm[:, None]), 1)
                ms = nm

        tl.store(MS_OUT + g.to(tl.int64) * N + rows, ms, mask=rmask)
        tl.store(ZS_OUT + g.to(tl.int64) * N + rows, zs, mask=rmask)

    @triton.jit
    def _lse_boundary_kernel(
        desc_q2d,
        desc_k2d,
        W,
        STARTS,
        POS,
        RB,
        MS_IN,
        ZS_IN,
        LSE_OUT,
        N,
        SINK: tl.constexpr,
        LOCAL: tl.constexpr,
        G: tl.constexpr,
        D: tl.constexpr,
        BQ: tl.constexpr,
        BK: tl.constexpr,
        REL_E: tl.constexpr,
        CLEAN_BK: tl.constexpr,
    ):
        g = tl.program_id(1)
        q0 = (tl.num_programs(0) - 1 - tl.program_id(0)) * BQ
        rows_off = tl.arange(0, BQ)
        rows = q0 + rows_off
        rmask = rows < N
        starts = tl.load(STARTS + rows, mask=rmask, other=N)
        qpos = tl.load(POS + rows, mask=rmask, other=0)

        cnt_ok = rmask & (qpos - LOCAL - SINK + 1 >= 2)
        neg = -float("inf")
        ms = tl.load(MS_IN + g.to(tl.int64) * N + rows, mask=rmask, other=neg)
        zs = tl.load(ZS_IN + g.to(tl.int64) * N + rows, mask=rmask, other=0.0)

        min_s = tl.min(tl.where(cnt_ok, starts, N), 0)
        max_s = tl.max(tl.where(cnt_ok, starts, -1), 0)
        k_lo_raw = min_s + SINK
        k_hi_raw = tl.minimum(q0 + BQ - LOCAL, N)
        t_lo = tl.maximum(k_lo_raw // BK, 0)
        t_hi = tl.where(k_hi_raw > k_lo_raw, (k_hi_raw + BK - 1) // BK, t_lo)

        full_q = (q0 + BQ <= N) & (tl.sum(cnt_ok.to(tl.int32), 0) == BQ) & (min_s == max_s)
        c_lo_c = (k_lo_raw + CLEAN_BK - 1) // CLEAN_BK
        k_clean_lim = q0 - tl.maximum(LOCAL, REL_E) + 1
        c_hi_c = tl.where(k_clean_lim >= CLEAN_BK, k_clean_lim // CLEAN_BK, 0)
        has_clean = full_q & (c_lo_c < c_hi_c)
        mul = CLEAN_BK // BK
        skip_lo = tl.where(has_clean, c_lo_c * mul, t_hi)
        skip_hi = tl.where(has_clean, c_hi_c * mul, t_hi)
        n_bnd = (t_hi - t_lo) - (skip_hi - skip_lo)

        if n_bnd > 0:
            q_a = desc_q2d.load([(g * 2) * N + q0, 0])
            q_b = desc_q2d.load([(g * 2 + 1) * N + q0, 0])
            wbase = (rows * G + g) * 2
            w_a = tl.load(W + wbase, mask=rmask, other=0.0)
            w_b = tl.load(W + wbase + 1, mask=rmask, other=0.0)
            rb_base = RB + (g.to(tl.int64) * N + q0.to(tl.int64)) * REL_E

            for b_idx in range(0, n_bnd):
                it = t_lo + b_idx
                it = tl.where(it >= skip_lo, it + (skip_hi - skip_lo), it)
                start = it * BK
                cols = start + tl.arange(0, BK)
                cmask = cols < N
                kpos = tl.load(POS + cols, mask=cmask, other=0)
                ks = tl.trans(desc_k2d.load([start, 0]))
                s = w_a[:, None] * tl.maximum(tl.dot(q_a, ks), 0.0)
                s += w_b[:, None] * tl.maximum(tl.dot(q_b, ks), 0.0)
                if REL_E > 0:
                    dist = rows[:, None] - cols[None, :]
                    band = rmask[:, None] & cmask[None, :] & (dist >= 0) & (dist < REL_E)
                    s += tl.load(rb_base + (rows_off[:, None] * REL_E + dist), mask=band, other=0.0)
                reg = (
                    cnt_ok[:, None]
                    & cmask[None, :]
                    & (cols[None, :] <= rows[:, None])
                    & (cols[None, :] >= starts[:, None])
                    & (kpos[None, :] >= SINK)
                    & (kpos[None, :] <= qpos[:, None] - LOCAL)
                )
                s = tl.where(reg, s, neg)
                nm = tl.maximum(ms, tl.max(s, 1))
                safe = tl.where(nm == neg, 0.0, nm)
                alpha = tl.where(ms == neg, 0.0, tl.exp(ms - safe))
                zs = zs * alpha + tl.sum(tl.exp(s - safe[:, None]), 1)
                ms = nm

        ok_s = cnt_ok & (zs > 0.0)
        tl.store(LSE_OUT + g.to(tl.int64) * N + rows, tl.where(ok_s, ms + tl.log(tl.where(ok_s, zs, 1.0)), 0.0), mask=rmask)

    @triton.jit
    def _teacher_gs_interior_kernel(
        desc_tq2d,
        desc_tk2d,
        desc_q2d,
        desc_k2d,
        desc_gs2d,
        W,
        STARTS,
        POS,
        LSE_T,
        MASS,
        LSE_S,
        ROW_KL,
        DW,
        Q_TLO,
        Q_THI,
        N,
        Q_BASE,
        S_PAD,
        K_BASE,
        K_END,
        GRAD_SCALE,
        SINK: tl.constexpr,
        LOCAL: tl.constexpr,
        G: tl.constexpr,
        HG: tl.constexpr,
        TD: tl.constexpr,
        D: tl.constexpr,
        BQ: tl.constexpr,
        BK: tl.constexpr,
        REL_E: tl.constexpr,
        HAS_MASS: tl.constexpr,
        ACCUM_Q: tl.constexpr,
    ):
        g = tl.program_id(1)
        qb_local = tl.num_programs(0) - 1 - tl.program_id(0)
        q_local = qb_local * BQ
        q0 = Q_BASE + q_local
        rows = q0 + tl.arange(0, BQ)
        rmask = rows < N
        starts = tl.load(STARTS + rows, mask=rmask, other=N)
        qpos = tl.load(POS + rows, mask=rmask, other=0)
        cnt_ok = rmask & (qpos - LOCAL - SINK + 1 >= 2)
        if HAS_MASS:
            mass = tl.load(MASS + g.to(tl.int64) * N + rows, mask=rmask, other=0.0)
        else:
            mass = tl.where(rmask, 1.0, 0.0)
        work_row = cnt_ok & (mass > 0.0)

        min_s = tl.min(tl.where(cnt_ok, starts, N), 0)
        max_s = tl.max(tl.where(cnt_ok, starts, -1), 0)
        k_lo_raw = min_s + SINK
        k_hi_raw = tl.minimum(q0 + BQ - LOCAL, N)
        if not ACCUM_Q:
            t_lo_64 = tl.maximum(k_lo_raw // 64, 0)
            t_hi_64 = tl.where(k_hi_raw > k_lo_raw, (k_hi_raw + 63) // 64, t_lo_64)
            qblk_global = q0 // BQ
            n_qblks = tl.cdiv(N, BQ)
            tl.store(Q_TLO + g * n_qblks + qblk_global, t_lo_64 * 64)
            tl.store(Q_THI + g * n_qblks + qblk_global, t_hi_64 * 64)

        full_q = (q0 + BQ <= N) & (tl.sum(work_row.to(tl.int32), 0) == BQ) & (min_s == max_s)
        c_lo = tl.maximum((k_lo_raw + BK - 1) // BK, K_BASE // BK)
        k_clean_lim = q0 - tl.maximum(LOCAL, REL_E) + 1
        c_hi_g = tl.where(k_clean_lim >= BK, k_clean_lim // BK, 0)
        c_hi = tl.minimum(c_hi_g, K_END // BK)
        has_clean = full_q & (c_lo < c_hi)

        if ACCUM_Q and not has_clean:
            return

        row_kl = tl.zeros((BQ,), tl.float32)
        dw_a = tl.zeros((BQ,), tl.float32)
        dw_b = tl.zeros((BQ,), tl.float32)

        if has_clean:
            q_a = desc_q2d.load([(g * 2) * N + q0, 0])
            q_b = desc_q2d.load([(g * 2 + 1) * N + q0, 0])
            wbase = (rows * G + g) * 2
            w_a = tl.load(W + wbase)
            w_b = tl.load(W + wbase + 1)
            lse_s = tl.load(LSE_S + g.to(tl.int64) * N + rows)
            lse_s_adj = lse_s - tl.log(tl.maximum(mass, 1e-30))
            h0 = g * HG
            lb = LSE_T + h0.to(tl.int64) * N + rows
            l0 = tl.load(lb) * 1.4426950408889634
            l1 = tl.load(lb + N) * 1.4426950408889634
            l2 = tl.load(lb + 2 * N) * 1.4426950408889634
            l3 = tl.load(lb + 3 * N) * 1.4426950408889634
            tq0 = desc_tq2d.load([h0 * N + q0, 0])
            tq1 = desc_tq2d.load([(h0 + 1) * N + q0, 0])
            tq2 = desc_tq2d.load([(h0 + 2) * N + q0, 0])
            tq3 = desc_tq2d.load([(h0 + 3) * N + q0, 0])
            scale2 = TD ** -0.5 * 1.4426950408889634
            tk_g_row0 = g * N
            gs_row0 = g * S_PAD + q_local

            for it in range(c_lo, c_hi):
                start = it * BK
                kt = tl.trans(desc_tk2d.load([tk_g_row0 + start, 0]))
                p = tl.math.exp2(tl.dot(tq0, kt) * scale2 - l0[:, None])
                p += tl.math.exp2(tl.dot(tq1, kt) * scale2 - l1[:, None])
                p += tl.math.exp2(tl.dot(tq2, kt) * scale2 - l2[:, None])
                p = (p + tl.math.exp2(tl.dot(tq3, kt) * scale2 - l3[:, None])) * 0.25

                ks = tl.trans(desc_k2d.load([start, 0]))
                ra = tl.maximum(tl.dot(q_a, ks), 0.0)
                rb = tl.maximum(tl.dot(q_b, ks), 0.0)
                s_tot = w_a[:, None] * ra + w_b[:, None] * rb
                log_q = s_tot - lse_s[:, None]
                row_kl += tl.sum(p * (tl.log(tl.maximum(p, 1e-30)) - (s_tot - lse_s_adj[:, None])), 1)
                gs = (mass[:, None] * tl.exp(log_q) - p) * GRAD_SCALE
                desc_gs2d.store([gs_row0, start - K_BASE], gs)
                dw_a += tl.sum(gs * ra, 1)
                dw_b += tl.sum(gs * rb, 1)

        wbase = (rows * G + g) * 2
        r_idx = g.to(tl.int64) * N + rows
        if ACCUM_Q:
            row_kl += tl.load(ROW_KL + r_idx, mask=rmask, other=0.0)
            dw_a += tl.load(DW + wbase, mask=rmask, other=0.0)
            dw_b += tl.load(DW + wbase + 1, mask=rmask, other=0.0)
        tl.store(ROW_KL + r_idx, row_kl, mask=rmask)
        tl.store(DW + wbase, dw_a, mask=rmask)
        tl.store(DW + wbase + 1, dw_b, mask=rmask)

    @triton.jit
    def _teacher_gs_boundary_kernel(
        desc_tq2d,
        desc_tk2d,
        desc_q2d,
        desc_k2d,
        desc_gs2d,
        W,
        STARTS,
        POS,
        LSE_T,
        MASS,
        LSE_S,
        RB,
        ROW_KL,
        DW,
        DRB,
        N,
        Q_BASE,
        S_PAD,
        K_BASE,
        K_END,
        GRAD_SCALE,
        SINK: tl.constexpr,
        LOCAL: tl.constexpr,
        G: tl.constexpr,
        HG: tl.constexpr,
        TD: tl.constexpr,
        D: tl.constexpr,
        BQ: tl.constexpr,
        BK: tl.constexpr,
        REL_E: tl.constexpr,
        HAS_MASS: tl.constexpr,
        CLEAN_BK: tl.constexpr,
    ):
        g = tl.program_id(1)
        qb_local = tl.num_programs(0) - 1 - tl.program_id(0)
        q_local = qb_local * BQ
        q0 = Q_BASE + q_local
        rows_off = tl.arange(0, BQ)
        rows = q0 + rows_off
        rmask = rows < N
        starts = tl.load(STARTS + rows, mask=rmask, other=N)
        qpos = tl.load(POS + rows, mask=rmask, other=0)
        cnt_ok = rmask & (qpos - LOCAL - SINK + 1 >= 2)
        if HAS_MASS:
            mass = tl.load(MASS + g.to(tl.int64) * N + rows, mask=rmask, other=0.0)
        else:
            mass = tl.where(rmask, 1.0, 0.0)
        work_row = cnt_ok & (mass > 0.0)

        min_s = tl.min(tl.where(cnt_ok, starts, N), 0)
        max_s = tl.max(tl.where(cnt_ok, starts, -1), 0)
        k_lo_raw = min_s + SINK
        k_hi_raw = tl.minimum(q0 + BQ - LOCAL, N)
        t_lo_g = tl.maximum((k_lo_raw // 64) * (64 // BK), 0)
        t_hi_g = tl.where(k_hi_raw > k_lo_raw, ((k_hi_raw + 63) // 64) * (64 // BK), t_lo_g)

        full_q = (q0 + BQ <= N) & (tl.sum(work_row.to(tl.int32), 0) == BQ) & (min_s == max_s)
        c_lo_c = (k_lo_raw + CLEAN_BK - 1) // CLEAN_BK
        k_clean_lim = q0 - tl.maximum(LOCAL, REL_E) + 1
        c_hi_c = tl.where(k_clean_lim >= CLEAN_BK, k_clean_lim // CLEAN_BK, 0)
        has_clean_g = full_q & (c_lo_c < c_hi_c)
        mul = CLEAN_BK // BK
        i1_lo = t_lo_g
        i1_hi = tl.where(has_clean_g, c_lo_c * mul, t_hi_g)
        i2_lo = tl.where(has_clean_g, c_hi_c * mul, t_hi_g)
        i2_hi = t_hi_g

        kb_lo = K_BASE // BK
        kb_hi = K_END // BK
        b1_lo = tl.maximum(i1_lo, kb_lo)
        b1_hi = tl.minimum(i1_hi, kb_hi)
        n1 = tl.maximum(b1_hi - b1_lo, 0)
        b2_lo = tl.maximum(i2_lo, kb_lo)
        b2_hi = tl.minimum(i2_hi, kb_hi)
        n2 = tl.maximum(b2_hi - b2_lo, 0)
        n_bnd = n1 + n2
        if n_bnd <= 0:
            return

        r_idx = g.to(tl.int64) * N + rows
        wbase = (rows * G + g) * 2
        row_kl = tl.load(ROW_KL + r_idx, mask=rmask, other=0.0)
        dw_a = tl.load(DW + wbase, mask=rmask, other=0.0)
        dw_b = tl.load(DW + wbase + 1, mask=rmask, other=0.0)

        q_a = desc_q2d.load([(g * 2) * N + q0, 0])
        q_b = desc_q2d.load([(g * 2 + 1) * N + q0, 0])
        w_a = tl.load(W + wbase, mask=rmask, other=0.0)
        w_b = tl.load(W + wbase + 1, mask=rmask, other=0.0)
        lse_s = tl.load(LSE_S + r_idx, mask=rmask, other=0.0)
        lse_s_adj = lse_s - tl.log(tl.maximum(mass, 1e-30))
        h0 = g * HG
        lb = LSE_T + h0.to(tl.int64) * N + rows
        l0 = tl.load(lb, mask=rmask, other=0.0) * 1.4426950408889634
        l1 = tl.load(lb + N, mask=rmask, other=0.0) * 1.4426950408889634
        l2 = tl.load(lb + 2 * N, mask=rmask, other=0.0) * 1.4426950408889634
        l3 = tl.load(lb + 3 * N, mask=rmask, other=0.0) * 1.4426950408889634
        tq0 = desc_tq2d.load([h0 * N + q0, 0])
        tq1 = desc_tq2d.load([(h0 + 1) * N + q0, 0])
        tq2 = desc_tq2d.load([(h0 + 2) * N + q0, 0])
        tq3 = desc_tq2d.load([(h0 + 3) * N + q0, 0])
        scale2 = TD ** -0.5 * 1.4426950408889634
        tk_g_row0 = g * N
        gs_row0 = g * S_PAD + q_local
        rb_ptr_base = RB + (g.to(tl.int64) * N + q0.to(tl.int64)) * REL_E
        drb_ptr_base = DRB + (g.to(tl.int64) * N + q0.to(tl.int64)) * REL_E

        for b_idx in range(0, n_bnd):
            it = tl.where(b_idx < n1, b1_lo + b_idx, b2_lo + (b_idx - n1))
            start = it * BK
            cols = start + tl.arange(0, BK)
            cmask = cols < N
            kpos = tl.load(POS + cols, mask=cmask, other=0)
            valid = (
                rmask[:, None]
                & cmask[None, :]
                & (cols[None, :] <= rows[:, None])
                & (cols[None, :] >= starts[:, None])
            )
            work = valid & work_row[:, None] & (kpos[None, :] >= SINK) & (kpos[None, :] <= qpos[:, None] - LOCAL)

            kt = tl.trans(desc_tk2d.load([tk_g_row0 + start, 0]))
            p = tl.math.exp2(tl.dot(tq0, kt) * scale2 - l0[:, None])
            p += tl.math.exp2(tl.dot(tq1, kt) * scale2 - l1[:, None])
            p += tl.math.exp2(tl.dot(tq2, kt) * scale2 - l2[:, None])
            p = (p + tl.math.exp2(tl.dot(tq3, kt) * scale2 - l3[:, None])) * 0.25
            p = tl.where(work, p, 0.0)

            ks = tl.trans(desc_k2d.load([start, 0]))
            ra = tl.maximum(tl.dot(q_a, ks), 0.0)
            rb_act = tl.maximum(tl.dot(q_b, ks), 0.0)
            s_tot = w_a[:, None] * ra + w_b[:, None] * rb_act
            if REL_E > 0:
                dist = rows[:, None] - cols[None, :]
                band = rmask[:, None] & cmask[None, :] & (dist >= 0) & (dist < REL_E)
                s_tot += tl.load(rb_ptr_base + (rows_off[:, None] * REL_E + dist), mask=band, other=0.0)
            log_q = s_tot - lse_s[:, None]
            qprob = tl.where(work, tl.exp(log_q), 0.0)
            row_kl += tl.sum(tl.where(work, p * (tl.log(tl.maximum(p, 1e-30)) - (s_tot - lse_s_adj[:, None])), 0.0), 1)
            gs = (mass[:, None] * qprob - p) * GRAD_SCALE
            if REL_E > 0:
                tl.store(drb_ptr_base + (rows_off[:, None] * REL_E + dist), gs, mask=band)
            desc_gs2d.store([gs_row0, start - K_BASE], gs)
            dw_a += tl.sum(gs * ra, 1)
            dw_b += tl.sum(gs * rb_act, 1)

        tl.store(ROW_KL + r_idx, tl.where(work_row, row_kl, 0.0), mask=rmask)
        tl.store(DW + wbase, dw_a, mask=rmask)
        tl.store(DW + wbase + 1, dw_b, mask=rmask)

    @triton.jit
    def _student_dq_tma_kernel(
        desc_q2d,
        desc_k2d,
        desc_gs2d,
        W,
        Q_TLO,
        Q_THI,
        DQ,
        N,
        Q_BASE,
        S_PAD,
        K_BASE,
        K_END,
        G: tl.constexpr,
        D: tl.constexpr,
        BQ: tl.constexpr,
        BK: tl.constexpr,
        ACCUM_Q: tl.constexpr,
    ):
        g = tl.program_id(1)
        qb_local = tl.num_programs(0) - 1 - tl.program_id(0)
        q_local = qb_local * BQ
        q0 = Q_BASE + q_local
        rows = q0 + tl.arange(0, BQ)
        rmask = rows < N

        n_qblks = tl.cdiv(N, BQ)
        qblk = q0 // BQ
        k_lo = tl.maximum(tl.load(Q_TLO + g * n_qblks + qblk), K_BASE)
        k_hi = tl.minimum(tl.load(Q_THI + g * n_qblks + qblk), K_END)
        if ACCUM_Q and k_lo >= k_hi:
            return

        dq_a = tl.zeros((BQ, D), tl.float32)
        dq_b = tl.zeros((BQ, D), tl.float32)

        if k_lo < k_hi:
            q_a = desc_q2d.load([(g * 2) * N + q0, 0])
            q_b = desc_q2d.load([(g * 2 + 1) * N + q0, 0])
            wbase = (rows * G + g) * 2
            w_a = tl.load(W + wbase, mask=rmask, other=0.0)
            w_b = tl.load(W + wbase + 1, mask=rmask, other=0.0)
            gs_row0 = g * S_PAD + q_local

            for start in range(k_lo, k_hi, BK):
                gs = desc_gs2d.load([gs_row0, start - K_BASE])
                ks_row = desc_k2d.load([start, 0])
                ks = tl.trans(ks_row)

                a_pos = tl.dot(q_a, ks) > 0.0
                ga = tl.where(a_pos, gs * w_a[:, None], 0.0)
                ga_hi = ga.to(tl.bfloat16)
                ga_lo = (ga - ga_hi.to(tl.float32)).to(tl.bfloat16)
                dq_a = tl.dot(ga_hi, ks_row, dq_a)
                dq_a = tl.dot(ga_lo, ks_row, dq_a)

                b_pos = tl.dot(q_b, ks) > 0.0
                gb = tl.where(b_pos, gs * w_b[:, None], 0.0)
                gb_hi = gb.to(tl.bfloat16)
                gb_lo = (gb - gb_hi.to(tl.float32)).to(tl.bfloat16)
                dq_b = tl.dot(gb_hi, ks_row, dq_b)
                dq_b = tl.dot(gb_lo, ks_row, dq_b)

        dd = tl.arange(0, D)
        qbase = (rows[:, None].to(tl.int64) * G + g) * 2
        if ACCUM_Q:
            dq_a += tl.load(DQ + qbase * D + dd[None, :], mask=rmask[:, None], other=0.0)
            dq_b += tl.load(DQ + (qbase + 1) * D + dd[None, :], mask=rmask[:, None], other=0.0)
        tl.store(DQ + qbase * D + dd[None, :], dq_a, mask=rmask[:, None])
        tl.store(DQ + (qbase + 1) * D + dd[None, :], dq_b, mask=rmask[:, None])

    @triton.jit
    def _student_dk_interior_kernel(
        desc_q2d,
        desc_k2d,
        desc_gs2d,
        W,
        STARTS,
        POS,
        DK_PART,
        N,
        Q_BASE,
        Q_END,
        S_PAD,
        K_BASE,
        SINK: tl.constexpr,
        LOCAL: tl.constexpr,
        G: tl.constexpr,
        D: tl.constexpr,
        BK: tl.constexpr,
        BQ: tl.constexpr,
    ):
        k_local = tl.program_id(0) * BK
        k0 = K_BASE + k_local
        if k0 >= Q_END - LOCAL:
            return
        k_max = tl.minimum(k0 + BK - 1, N - 1)
        if tl.load(STARTS + Q_BASE) > k_max:
            return

        k_min_s = tl.load(STARTS + k0, mask=k0 < N, other=-1)
        k_max_s = tl.load(STARTS + k_max, mask=k_max < N, other=-2)
        full_k = (k0 + BK <= N) & (k_min_s == k_max_s) & (k0 >= k_min_s + SINK)
        if not full_k:
            return

        lo = k_max
        hi = N
        for _ in tl.static_range(22):
            mid = (lo + hi) // 2
            s_mid = tl.load(STARTS + mid, mask=mid < N, other=N + 1)
            hi = tl.where(s_mid <= k_max, hi, mid)
            lo = tl.where(s_mid <= k_max, mid + 1, lo)
        q_doc_hi = lo

        min_clean_q0 = tl.maximum(k_min_s + LOCAL + SINK + 1, k0 + BK - 1 + LOCAL)
        c_lo = tl.maximum((min_clean_q0 + BQ - 1) // BQ, Q_BASE // BQ)
        c_hi = tl.minimum(q_doc_hi // BQ, Q_END // BQ)
        if c_lo >= c_hi:
            return

        g = tl.program_id(1)
        cols = k0 + tl.arange(0, BK)
        dd = tl.arange(0, D)
        dk_ptr = DK_PART + (g.to(tl.int64) * N + cols[:, None]) * D + dd[None, :]
        dk = tl.load(dk_ptr)
        ks = desc_k2d.load([k0, 0])
        rows_off = tl.arange(0, BQ)

        for qblk in range(c_lo, c_hi):
            q0 = qblk * BQ
            q_local = q0 - Q_BASE
            rows = q0 + rows_off
            gs = tl.trans(desc_gs2d.load([g * S_PAD + q_local, k_local]))

            qa_row = desc_q2d.load([(g * 2) * N + q0, 0])
            qb_row = desc_q2d.load([(g * 2 + 1) * N + q0, 0])
            wbase = (rows * G + g) * 2
            w_a = tl.load(W + wbase)
            w_b = tl.load(W + wbase + 1)

            a_pos = tl.dot(ks, tl.trans(qa_row)) > 0.0
            ga = tl.where(a_pos, gs * w_a[None, :], 0.0)
            ga_hi = ga.to(tl.bfloat16)
            ga_lo = (ga - ga_hi.to(tl.float32)).to(tl.bfloat16)
            dk = tl.dot(ga_hi, qa_row, dk)
            dk = tl.dot(ga_lo, qa_row, dk)

            b_pos = tl.dot(ks, tl.trans(qb_row)) > 0.0
            gb = tl.where(b_pos, gs * w_b[None, :], 0.0)
            gb_hi = gb.to(tl.bfloat16)
            gb_lo = (gb - gb_hi.to(tl.float32)).to(tl.bfloat16)
            dk = tl.dot(gb_hi, qb_row, dk)
            dk = tl.dot(gb_lo, qb_row, dk)

        tl.store(dk_ptr, dk)

    @triton.jit
    def _student_dk_boundary_kernel(
        desc_q2d,
        desc_k2d,
        desc_gs2d,
        W,
        STARTS,
        POS,
        Q_TLO,
        Q_THI,
        DK_PART,
        N,
        Q_BASE,
        Q_END,
        S_PAD,
        K_BASE,
        SINK: tl.constexpr,
        LOCAL: tl.constexpr,
        G: tl.constexpr,
        D: tl.constexpr,
        BK: tl.constexpr,
        BQ: tl.constexpr,
    ):
        k_local = tl.program_id(0) * BK
        k0 = K_BASE + k_local
        if k0 >= Q_END - LOCAL:
            return
        k_max = tl.minimum(k0 + BK - 1, N - 1)
        if tl.load(STARTS + Q_BASE) > k_max:
            return

        cols = k0 + tl.arange(0, BK)
        cmask = cols < N
        kpos = tl.load(POS + cols, mask=cmask, other=-1)
        if tl.max(kpos, 0) < SINK:
            return

        lo = k_max
        hi = N
        for _ in tl.static_range(22):
            mid = (lo + hi) // 2
            s_mid = tl.load(STARTS + mid, mask=mid < N, other=N + 1)
            hi = tl.where(s_mid <= k_max, hi, mid)
            lo = tl.where(s_mid <= k_max, mid + 1, lo)
        q_doc_hi = lo

        qb_lo = tl.maximum((k0 + LOCAL) // BQ, Q_BASE // BQ)
        qb_hi = tl.minimum((q_doc_hi + BQ - 1) // BQ, (Q_END + BQ - 1) // BQ)
        if qb_lo >= qb_hi:
            return

        k_min_s = tl.load(STARTS + k0, mask=k0 < N, other=-1)
        k_max_s = tl.load(STARTS + k_max, mask=k_max < N, other=-2)
        full_k = (k0 + BK <= N) & (k_min_s == k_max_s) & (k0 >= k_min_s + SINK)
        min_clean_q0 = tl.maximum(k_min_s + LOCAL + SINK + 1, k0 + BK - 1 + LOCAL)
        c_lo = tl.maximum((min_clean_q0 + BQ - 1) // BQ, Q_BASE // BQ)
        c_hi = tl.minimum(q_doc_hi // BQ, Q_END // BQ)
        has_clean = full_k & (c_lo < c_hi)
        skip_lo = tl.where(has_clean, c_lo, qb_hi)
        skip_hi = tl.where(has_clean, c_hi, qb_hi)
        n_bnd = (qb_hi - qb_lo) - (skip_hi - skip_lo)
        if n_bnd <= 0:
            return

        g = tl.program_id(1)
        dd = tl.arange(0, D)
        dk_ptr = DK_PART + (g.to(tl.int64) * N + cols[:, None]) * D + dd[None, :]
        dk = tl.load(dk_ptr, mask=cmask[:, None], other=0.0)
        ks = desc_k2d.load([k0, 0])
        n_qblks = tl.cdiv(N, BQ)
        rows_off = tl.arange(0, BQ)

        for b_idx in range(0, n_bnd):
            qblk = qb_lo + b_idx
            qblk = tl.where(qblk >= skip_lo, qblk + (skip_hi - skip_lo), qblk)
            t_lo = tl.load(Q_TLO + g * n_qblks + qblk)
            t_hi = tl.load(Q_THI + g * n_qblks + qblk)
            if (t_lo < t_hi) & (k0 + BK > t_lo) & (k0 < t_hi):
                q0 = qblk * BQ
                q_local = q0 - Q_BASE
                rows = q0 + rows_off
                rmask = rows < N
                gs = tl.trans(desc_gs2d.load([g * S_PAD + q_local, k_local]))

                qa_row = desc_q2d.load([(g * 2) * N + q0, 0])
                qb_row = desc_q2d.load([(g * 2 + 1) * N + q0, 0])
                wbase = (rows * G + g) * 2
                w_a = tl.load(W + wbase, mask=rmask, other=0.0)
                w_b = tl.load(W + wbase + 1, mask=rmask, other=0.0)

                a_pos = tl.dot(ks, tl.trans(qa_row)) > 0.0
                ga = tl.where(a_pos, gs * w_a[None, :], 0.0)
                ga_hi = ga.to(tl.bfloat16)
                ga_lo = (ga - ga_hi.to(tl.float32)).to(tl.bfloat16)
                dk = tl.dot(ga_hi, qa_row, dk)
                dk = tl.dot(ga_lo, qa_row, dk)

                b_pos = tl.dot(ks, tl.trans(qb_row)) > 0.0
                gb = tl.where(b_pos, gs * w_b[None, :], 0.0)
                gb_hi = gb.to(tl.bfloat16)
                gb_lo = (gb - gb_hi.to(tl.float32)).to(tl.bfloat16)
                dk = tl.dot(gb_hi, qb_row, dk)
                dk = tl.dot(gb_lo, qb_row, dk)

        tl.store(dk_ptr, dk, mask=cmask[:, None])

    # =========================================================================
    # Pre-Hopper (< SM90) Two-Kernel Fallback
    # =========================================================================

    @triton.jit
    def _teacher_p(
        TQ,
        TK,
        LSE_T,
        g,
        rows,
        rmask,
        cols,
        cmask,
        valid,
        N,
        HG: tl.constexpr,
        TD: tl.constexpr,
        BQ: tl.constexpr,
        BK: tl.constexpr,
    ):
        td = tl.arange(0, TD)
        scale2 = TD ** -0.5 * 1.4426950408889634
        kt = tl.load(
            TK + (g.to(tl.int64) * N + cols[None, :]) * TD + td[:, None],
            mask=cmask[None, :],
            other=0.0,
        )
        p = tl.zeros((BQ, BK), tl.float32)
        for h in tl.static_range(HG):
            head = g * HG + h
            qh = tl.load(
                TQ + (head.to(tl.int64) * N + rows[:, None]) * TD + td[None, :],
                mask=rmask[:, None],
                other=0.0,
            )
            lh = tl.load(LSE_T + head.to(tl.int64) * N + rows, mask=rmask, other=0.0) * 1.4426950408889634
            p += tl.math.exp2(tl.dot(qh, kt) * scale2 - lh[:, None])
        return tl.where(valid, p * (1.0 / HG), 0.0)

    @triton.jit
    def _prep_kernel(
        TQ,
        TK,
        Q,
        K,
        W,
        STARTS,
        POS,
        LSE_T,
        RB,
        MASS,
        LSE_S,
        N,
        SINK: tl.constexpr,
        LOCAL: tl.constexpr,
        G: tl.constexpr,
        HG: tl.constexpr,
        TD: tl.constexpr,
        D: tl.constexpr,
        BQ: tl.constexpr,
        BK: tl.constexpr,
        REL_E: tl.constexpr,
        NEG_SLOPE: tl.constexpr,
        PER_GROUP_K: tl.constexpr,
        SCORE_MODE: tl.constexpr,
    ):
        qb = tl.num_programs(0) - 1 - tl.program_id(0)
        g = tl.program_id(1)
        q0 = qb * BQ
        rows = q0 + tl.arange(0, BQ)
        rmask = rows < N
        starts = tl.load(STARTS + rows, mask=rmask, other=N)
        qpos = tl.load(POS + rows, mask=rmask, other=0)
        dd = tl.arange(0, D)

        cnt_ok = rmask & (qpos - LOCAL - SINK + 1 >= 2)
        if tl.sum(cnt_ok.to(tl.int32), 0) == 0:
            z = tl.zeros((BQ,), tl.float32)
            tl.store(MASS + g.to(tl.int64) * N + rows, z, mask=rmask)
            tl.store(LSE_S + g.to(tl.int64) * N + rows, z, mask=rmask)
            return

        p_out = tl.zeros((BQ,), tl.float32)
        if SINK > 0:
            min_s = tl.min(tl.where(cnt_ok, starts, N), 0)
            max_s = tl.max(tl.where(cnt_ok, starts, 0), 0)
            for st in range(min_s // BK, tl.cdiv(tl.minimum(max_s + SINK, N), BK)):
                cols = st * BK + tl.arange(0, BK)
                cmask = cols < N
                kpos = tl.load(POS + cols, mask=cmask, other=SINK)
                valid = (
                    cnt_ok[:, None]
                    & cmask[None, :]
                    & (cols[None, :] <= rows[:, None])
                    & (cols[None, :] >= starts[:, None])
                )
                sink_m = valid & (kpos[None, :] < SINK)
                p = _teacher_p(TQ, TK, LSE_T, g, rows, rmask, cols, cmask, sink_m, N, HG, TD, BQ, BK)
                p_out += tl.sum(p, 1)
        if LOCAL > 0:
            l_lo = tl.maximum(q0 - LOCAL + 1, 0)
            l_hi = tl.minimum(q0 + BQ, N)
            for lt in range(l_lo // BK, tl.cdiv(l_hi, BK)):
                cols = lt * BK + tl.arange(0, BK)
                cmask = cols < N
                kpos = tl.load(POS + cols, mask=cmask, other=0)
                valid = (
                    cnt_ok[:, None]
                    & cmask[None, :]
                    & (cols[None, :] <= rows[:, None])
                    & (cols[None, :] >= starts[:, None])
                )
                loc_m = valid & (kpos[None, :] >= SINK) & (kpos[None, :] > qpos[:, None] - LOCAL)
                p = _teacher_p(TQ, TK, LSE_T, g, rows, rmask, cols, cmask, loc_m, N, HG, TD, BQ, BK)
                p_out += tl.sum(p, 1)
        mass = tl.where(cnt_ok, tl.maximum(1.0 - p_out, 0.0), 0.0)
        tl.store(MASS + g.to(tl.int64) * N + rows, mass, mask=rmask)

        qbase = (rows[:, None].to(tl.int64) * G + g) * 2
        q_a = tl.load(Q + qbase * D + dd[None, :], mask=rmask[:, None], other=0.0)
        q_b = tl.load(Q + (qbase + 1) * D + dd[None, :], mask=rmask[:, None], other=0.0)
        wbase = (rows * G + g) * 2
        w_a = tl.load(W + wbase, mask=rmask, other=0.0)
        w_b = tl.load(W + wbase + 1, mask=rmask, other=0.0)

        neg = -float("inf")
        ms = tl.full((BQ,), neg, tl.float32)
        zs = tl.zeros((BQ,), tl.float32)
        k_lo = tl.min(tl.where(cnt_ok, starts, N), 0) + SINK
        k_hi = tl.minimum(q0 + BQ - LOCAL, N)
        t_lo = tl.maximum(k_lo // BK, 0)
        t_hi = tl.cdiv(tl.maximum(k_hi, 0), BK)
        for it in range(0, t_hi - t_lo):
            start = (t_hi - 1 - it) * BK
            cols = start + tl.arange(0, BK)
            cmask = cols < N
            kpos = tl.load(POS + cols, mask=cmask, other=0)
            valid = (
                rmask[:, None]
                & cmask[None, :]
                & (cols[None, :] <= rows[:, None])
                & (cols[None, :] >= starts[:, None])
            )
            reg = valid & cnt_ok[:, None] & (kpos[None, :] >= SINK) & (kpos[None, :] <= qpos[:, None] - LOCAL)

            if PER_GROUP_K:
                k_off = (cols[None, :].to(tl.int64) * G + g) * D + dd[:, None]
            else:
                k_off = cols[None, :].to(tl.int64) * D + dd[:, None]
            ks = tl.load(K + k_off, mask=cmask[None, :], other=0.0)
            ra_raw = tl.dot(q_a, ks)
            rb_raw = tl.dot(q_b, ks)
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
                s = w_a[:, None] * ra + w_b[:, None] * rb
            elif SCORE_MODE == 1:
                ra = ra_raw * tl.sigmoid(ra_raw)
                rb = rb_raw * tl.sigmoid(rb_raw)
                s = w_a[:, None] * ra + w_b[:, None] * rb
            elif SCORE_MODE == 2:
                ua = w_a[:, None] * ra_raw
                vb = w_b[:, None] * rb_raw
                m_uv = tl.maximum(ua, vb)
                s = m_uv + tl.log(1.0 + tl.exp(-tl.abs(ua - vb)))
            elif SCORE_MODE == 3:
                ua = w_a[:, None] * ra_raw
                vb = w_b[:, None] * rb_raw
                s = tl.maximum(ua, vb)
            else:
                ua = w_a[:, None] * ra_raw
                vb = w_b[:, None] * rb_raw
                m_uv = tl.maximum(ua, vb)
                lse_uv = m_uv + tl.log(1.0 + tl.exp(-tl.abs(ua - vb)))
                s = 0.25 * (ua + vb) + 0.5 * lse_uv
            if REL_E > 0:
                if q0 - start - BK + 1 < REL_E:
                    dist = rows[:, None] - cols[None, :]
                    band = reg & (dist < REL_E)
                    rb_idx = (g.to(tl.int64) * N + rows[:, None].to(tl.int64)) * REL_E + dist
                    s += tl.load(RB + rb_idx, mask=band, other=0.0)
            s = tl.where(reg, s, neg)
            nm = tl.maximum(ms, tl.max(s, 1))
            safe = tl.where(nm == neg, 0.0, nm)
            alpha = tl.where(ms == neg, 0.0, tl.exp(ms - safe))
            zs = zs * alpha + tl.sum(tl.exp(s - safe[:, None]), 1)
            ms = nm

        ok_s = cnt_ok & (zs > 0.0)
        lse_s = tl.where(ok_s, ms + tl.log(tl.where(ok_s, zs, 1.0)), 0.0)
        tl.store(LSE_S + g.to(tl.int64) * N + rows, lse_s, mask=rmask)

    @triton.jit
    def _grad_kernel(
        TQ,
        TK,
        Q,
        K,
        W,
        STARTS,
        POS,
        LSE_T,
        MASS,
        LSE_S,
        RB,
        ROW_KL,
        DQ,
        DW,
        DK,
        DRB,
        N,
        GRAD_SCALE,
        SINK: tl.constexpr,
        LOCAL: tl.constexpr,
        G: tl.constexpr,
        HG: tl.constexpr,
        TD: tl.constexpr,
        D: tl.constexpr,
        BQ: tl.constexpr,
        BK: tl.constexpr,
        REL_E: tl.constexpr,
        NEG_SLOPE: tl.constexpr,
        PER_GROUP_K: tl.constexpr,
        SCORE_MODE: tl.constexpr,
    ):
        qb = tl.num_programs(0) - 1 - tl.program_id(0)
        g = tl.program_id(1)
        q0 = qb * BQ
        rows = q0 + tl.arange(0, BQ)
        rmask = rows < N
        starts = tl.load(STARTS + rows, mask=rmask, other=N)
        qpos = tl.load(POS + rows, mask=rmask, other=0)
        dd = tl.arange(0, D)

        mass = tl.load(MASS + g.to(tl.int64) * N + rows, mask=rmask, other=0.0)
        lse_s = tl.load(LSE_S + g.to(tl.int64) * N + rows, mask=rmask, other=0.0)
        work_row = rmask & (qpos - LOCAL - SINK + 1 >= 2) & (mass > 0.0)

        dq_a = tl.zeros((BQ, D), tl.float32)
        dq_b = tl.zeros((BQ, D), tl.float32)
        dw_a = tl.zeros((BQ,), tl.float32)
        dw_b = tl.zeros((BQ,), tl.float32)
        row_kl = tl.zeros((BQ,), tl.float32)
        p_sum = tl.zeros((BQ,), tl.float32)

        if tl.sum(work_row.to(tl.int32), 0) == 0:
            qbase = (rows[:, None].to(tl.int64) * G + g) * 2
            wbase = (rows * G + g) * 2
            tl.store(ROW_KL + g.to(tl.int64) * N + rows, row_kl, mask=rmask)
            tl.store(DQ + qbase * D + dd[None, :], dq_a, mask=rmask[:, None])
            tl.store(DQ + (qbase + 1) * D + dd[None, :], dq_b, mask=rmask[:, None])
            tl.store(DW + wbase, dw_a, mask=rmask)
            tl.store(DW + wbase + 1, dw_b, mask=rmask)
            return

        qbase = (rows[:, None].to(tl.int64) * G + g) * 2
        q_a = tl.load(Q + qbase * D + dd[None, :], mask=rmask[:, None], other=0.0)
        q_b = tl.load(Q + (qbase + 1) * D + dd[None, :], mask=rmask[:, None], other=0.0)
        wbase = (rows * G + g) * 2
        w_a = tl.load(W + wbase, mask=rmask, other=0.0)
        w_b = tl.load(W + wbase + 1, mask=rmask, other=0.0)

        k_lo = tl.min(tl.where(work_row, starts, N), 0) + SINK
        k_hi = tl.minimum(q0 + BQ - LOCAL, N)
        t_lo = tl.maximum(k_lo // BK, 0)
        t_hi = tl.cdiv(tl.maximum(k_hi, 0), BK)
        for it in range(0, t_hi - t_lo):
            start = (t_hi - 1 - it) * BK
            cols = start + tl.arange(0, BK)
            cmask = cols < N
            kpos = tl.load(POS + cols, mask=cmask, other=0)
            valid = (
                rmask[:, None]
                & cmask[None, :]
                & (cols[None, :] <= rows[:, None])
                & (cols[None, :] >= starts[:, None])
            )
            work = valid & work_row[:, None] & (kpos[None, :] >= SINK) & (kpos[None, :] <= qpos[:, None] - LOCAL)

            p = _teacher_p(TQ, TK, LSE_T, g, rows, rmask, cols, cmask, work, N, HG, TD, BQ, BK)
            if PER_GROUP_K:
                k_off = (cols[None, :].to(tl.int64) * G + g) * D + dd[:, None]
            else:
                k_off = cols[None, :].to(tl.int64) * D + dd[:, None]
            ks = tl.load(K + k_off, mask=cmask[None, :], other=0.0)
            ra_raw = tl.dot(q_a, ks)
            rb_raw = tl.dot(q_b, ks)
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
                s = w_a[:, None] * ra + w_b[:, None] * rb
            elif SCORE_MODE == 1:
                sa = tl.sigmoid(ra_raw)
                sb = tl.sigmoid(rb_raw)
                ra = ra_raw * sa
                rb = rb_raw * sb
                s = w_a[:, None] * ra + w_b[:, None] * rb
            elif SCORE_MODE == 2:
                ua = w_a[:, None] * ra_raw
                vb = w_b[:, None] * rb_raw
                m_uv = tl.maximum(ua, vb)
                s = m_uv + tl.log(1.0 + tl.exp(-tl.abs(ua - vb)))
            elif SCORE_MODE == 3:
                ua = w_a[:, None] * ra_raw
                vb = w_b[:, None] * rb_raw
                s = tl.maximum(ua, vb)
            else:
                ua = w_a[:, None] * ra_raw
                vb = w_b[:, None] * rb_raw
                m_uv = tl.maximum(ua, vb)
                lse_uv = m_uv + tl.log(1.0 + tl.exp(-tl.abs(ua - vb)))
                s = 0.25 * (ua + vb) + 0.5 * lse_uv
            if REL_E > 0:
                if q0 - start - BK + 1 < REL_E:
                    dist = rows[:, None] - cols[None, :]
                    band = work & (dist < REL_E)
                    rb_idx = (g.to(tl.int64) * N + rows[:, None].to(tl.int64)) * REL_E + dist
                    s += tl.load(RB + rb_idx, mask=band, other=0.0)
            log_q = s - lse_s[:, None]
            qprob = tl.where(work, tl.exp(log_q), 0.0)

            row_kl += tl.sum(tl.where(work, p * (tl.log(tl.maximum(p, 1e-30)) - log_q), 0.0), 1)
            p_sum += tl.sum(p, 1)

            gs = (mass[:, None] * qprob - p) * GRAD_SCALE
            if REL_E > 0:
                if q0 - start - BK + 1 < REL_E:
                    dist = rows[:, None] - cols[None, :]
                    band = rmask[:, None] & cmask[None, :] & (dist >= 0) & (dist < REL_E)
                    rb_idx = (g.to(tl.int64) * N + rows[:, None].to(tl.int64)) * REL_E + dist
                    tl.store(DRB + rb_idx, gs, mask=band)
            if SCORE_MODE == 0:
                dw_a += tl.sum(gs * ra, 1)
                dw_b += tl.sum(gs * rb, 1)
                if NEG_SLOPE == 0.0:
                    ga = tl.where(ra_raw > 0.0, gs * w_a[:, None], 0.0)
                    gb = tl.where(rb_raw > 0.0, gs * w_b[:, None], 0.0)
                elif NEG_SLOPE == 1.0:
                    ga = gs * w_a[:, None]
                    gb = gs * w_b[:, None]
                else:
                    ga = tl.where(ra_raw > 0.0, gs * w_a[:, None], NEG_SLOPE * gs * w_a[:, None])
                    gb = tl.where(rb_raw > 0.0, gs * w_b[:, None], NEG_SLOPE * gs * w_b[:, None])
            elif SCORE_MODE == 1:
                dw_a += tl.sum(gs * ra, 1)
                dw_b += tl.sum(gs * rb, 1)
                ga = gs * w_a[:, None] * (sa * (1.0 + ra_raw * (1.0 - sa)))
                gb = gs * w_b[:, None] * (sb * (1.0 + rb_raw * (1.0 - sb)))
            elif SCORE_MODE == 2:
                pa = tl.sigmoid(ua - vb)
                gu = gs * pa
                gv = gs * (1.0 - pa)
                dw_a += tl.sum(gu * ra_raw, 1)
                dw_b += tl.sum(gv * rb_raw, 1)
                ga = gu * w_a[:, None]
                gb = gv * w_b[:, None]
            elif SCORE_MODE == 3:
                pa = tl.where(ua >= vb, 1.0, 0.0)
                gu = gs * pa
                gv = gs * (1.0 - pa)
                dw_a += tl.sum(gu * ra_raw, 1)
                dw_b += tl.sum(gv * rb_raw, 1)
                ga = gu * w_a[:, None]
                gb = gv * w_b[:, None]
            else:
                pa = 0.25 + 0.5 * tl.sigmoid(ua - vb)
                gu = gs * pa
                gv = gs * (1.0 - pa)
                dw_a += tl.sum(gu * ra_raw, 1)
                dw_b += tl.sum(gv * rb_raw, 1)
                ga = gu * w_a[:, None]
                gb = gv * w_b[:, None]

            ga_hi = ga.to(tl.bfloat16)
            ga_lo = (ga - ga_hi.to(tl.float32)).to(tl.bfloat16)
            gb_hi = gb.to(tl.bfloat16)
            gb_lo = (gb - gb_hi.to(tl.float32)).to(tl.bfloat16)
            ks_t = tl.trans(ks)
            dq_a = tl.dot(ga_hi, ks_t, dq_a)
            dq_a = tl.dot(ga_lo, ks_t, dq_a)
            dq_b = tl.dot(gb_hi, ks_t, dq_b)
            dq_b = tl.dot(gb_lo, ks_t, dq_b)
            dk = tl.dot(tl.trans(ga_hi), q_a)
            dk = tl.dot(tl.trans(ga_lo), q_a, dk)
            dk = tl.dot(tl.trans(gb_hi), q_b, dk)
            dk = tl.dot(tl.trans(gb_lo), q_b, dk)
            if PER_GROUP_K:
                dk_off = (cols[:, None].to(tl.int64) * G + g) * D + dd[None, :]
            else:
                dk_off = cols[:, None].to(tl.int64) * D + dd[None, :]
            tl.atomic_add(DK + dk_off, dk, mask=cmask[:, None], sem="relaxed")

        log_mass = tl.log(tl.maximum(mass, 1e-30))
        row_kl = tl.where(work_row, row_kl - p_sum * log_mass, 0.0)
        tl.store(ROW_KL + g.to(tl.int64) * N + rows, row_kl, mask=rmask)
        tl.store(DQ + qbase * D + dd[None, :], dq_a, mask=rmask[:, None])
        tl.store(DQ + (qbase + 1) * D + dd[None, :], dq_b, mask=rmask[:, None])
        tl.store(DW + wbase, dw_a, mask=rmask)
        tl.store(DW + wbase + 1, dw_b, mask=rmask)

    @triton.jit
    def _prep_kernel_gen(
        TQ,
        TK,
        Q,
        K,
        W,
        STARTS,
        POS,
        LSE_T,
        RB,
        MASS,
        LSE_S,
        N,
        SINK: tl.constexpr,
        LOCAL: tl.constexpr,
        G: tl.constexpr,
        HG: tl.constexpr,
        TD: tl.constexpr,
        R: tl.constexpr,
        D: tl.constexpr,
        BQ: tl.constexpr,
        BK: tl.constexpr,
        REL_E: tl.constexpr,
        NEG_SLOPE: tl.constexpr,
        PER_GROUP_K: tl.constexpr,
        SCORE_MODE: tl.constexpr,
        SQRT_D: tl.constexpr,
        INV_SQRT_D: tl.constexpr,
    ):
        qb = tl.num_programs(0) - 1 - tl.program_id(0)
        g = tl.program_id(1)
        q0 = qb * BQ
        rows = q0 + tl.arange(0, BQ)
        rmask = rows < N
        starts = tl.load(STARTS + rows, mask=rmask, other=N)
        qpos = tl.load(POS + rows, mask=rmask, other=0)
        dd = tl.arange(0, D)

        cnt_ok = rmask & (qpos - LOCAL - SINK + 1 >= 2)
        if tl.sum(cnt_ok.to(tl.int32), 0) == 0:
            z = tl.zeros((BQ,), tl.float32)
            tl.store(MASS + g.to(tl.int64) * N + rows, z, mask=rmask)
            tl.store(LSE_S + g.to(tl.int64) * N + rows, z, mask=rmask)
            return

        p_out = tl.zeros((BQ,), tl.float32)
        if SINK > 0:
            min_s = tl.min(tl.where(cnt_ok, starts, N), 0)
            max_s = tl.max(tl.where(cnt_ok, starts, 0), 0)
            for st in range(min_s // BK, tl.cdiv(tl.minimum(max_s + SINK, N), BK)):
                cols = st * BK + tl.arange(0, BK)
                cmask = cols < N
                kpos = tl.load(POS + cols, mask=cmask, other=SINK)
                valid = (
                    cnt_ok[:, None]
                    & cmask[None, :]
                    & (cols[None, :] <= rows[:, None])
                    & (cols[None, :] >= starts[:, None])
                )
                sink_m = valid & (kpos[None, :] < SINK)
                p = _teacher_p(TQ, TK, LSE_T, g, rows, rmask, cols, cmask, sink_m, N, HG, TD, BQ, BK)
                p_out += tl.sum(p, 1)
        if LOCAL > 0:
            l_lo = tl.maximum(q0 - LOCAL + 1, 0)
            l_hi = tl.minimum(q0 + BQ, N)
            for lt in range(l_lo // BK, tl.cdiv(l_hi, BK)):
                cols = lt * BK + tl.arange(0, BK)
                cmask = cols < N
                kpos = tl.load(POS + cols, mask=cmask, other=0)
                valid = (
                    cnt_ok[:, None]
                    & cmask[None, :]
                    & (cols[None, :] <= rows[:, None])
                    & (cols[None, :] >= starts[:, None])
                )
                loc_m = valid & (kpos[None, :] >= SINK) & (kpos[None, :] > qpos[:, None] - LOCAL)
                p = _teacher_p(TQ, TK, LSE_T, g, rows, rmask, cols, cmask, loc_m, N, HG, TD, BQ, BK)
                p_out += tl.sum(p, 1)
        mass = tl.where(cnt_ok, tl.maximum(1.0 - p_out, 0.0), 0.0)
        tl.store(MASS + g.to(tl.int64) * N + rows, mass, mask=rmask)

        qbase = (rows[:, None].to(tl.int64) * G + g) * R
        wbase = (rows * G + g) * R

        neg = -float("inf")
        ms = tl.full((BQ,), neg, tl.float32)
        zs = tl.zeros((BQ,), tl.float32)
        k_lo = tl.min(tl.where(cnt_ok, starts, N), 0) + SINK
        k_hi = tl.minimum(q0 + BQ - LOCAL, N)
        t_lo = tl.maximum(k_lo // BK, 0)
        t_hi = tl.cdiv(tl.maximum(k_hi, 0), BK)
        for it in range(0, t_hi - t_lo):
            start = (t_hi - 1 - it) * BK
            cols = start + tl.arange(0, BK)
            cmask = cols < N
            kpos = tl.load(POS + cols, mask=cmask, other=0)
            valid = (
                rmask[:, None]
                & cmask[None, :]
                & (cols[None, :] <= rows[:, None])
                & (cols[None, :] >= starts[:, None])
            )
            reg = valid & cnt_ok[:, None] & (kpos[None, :] >= SINK) & (kpos[None, :] <= qpos[:, None] - LOCAL)

            if PER_GROUP_K:
                k_off = (cols[None, :].to(tl.int64) * G + g) * D + dd[:, None]
            else:
                k_off = cols[None, :].to(tl.int64) * D + dd[:, None]
            ks = tl.load(K + k_off, mask=cmask[None, :], other=0.0)

            if SCORE_MODE == 2 or SCORE_MODE == 3 or SCORE_MODE == 4:
                m_uv = tl.full((BQ, BK), neg, tl.float32)
                z_uv = tl.zeros((BQ, BK), tl.float32)
                sum_u = tl.zeros((BQ, BK), tl.float32)
                for h in range(R):
                    q_h = tl.load(Q + (qbase + h) * D + dd[None, :], mask=rmask[:, None], other=0.0)
                    w_h = tl.load(W + wbase + h, mask=rmask, other=0.0)
                    u_h = w_h[:, None] * tl.dot(q_h, ks)
                    sum_u += u_h
                    nm_uv = tl.maximum(m_uv, u_h)
                    z_uv = z_uv * tl.exp(m_uv - nm_uv) + tl.exp(u_h - nm_uv)
                    m_uv = nm_uv
                if SCORE_MODE == 2:
                    s = m_uv + tl.log(z_uv)
                elif SCORE_MODE == 3:
                    s = m_uv
                else:
                    s = (0.5 / R) * sum_u + 0.5 * (m_uv + tl.log(z_uv))
            else:
                s = tl.zeros((BQ, BK), tl.float32)
                for h in range(R):
                    q_h = tl.load(Q + (qbase + h) * D + dd[None, :], mask=rmask[:, None], other=0.0)
                    w_h = tl.load(W + wbase + h, mask=rmask, other=0.0)
                    raw = tl.dot(q_h, ks)
                    if SCORE_MODE == 0:
                        if NEG_SLOPE == 0.0:
                            act = tl.maximum(raw, 0.0)
                        elif NEG_SLOPE == 1.0:
                            act = raw
                        else:
                            act = tl.where(raw > 0.0, raw, NEG_SLOPE * raw)
                        s += w_h[:, None] * act
                    elif SCORE_MODE == 1:
                        s += w_h[:, None] * (raw * tl.sigmoid(raw))
                    elif SCORE_MODE == 5:
                        z = raw * INV_SQRT_D
                        s += (w_h[:, None] * SQRT_D) * (z * tl.sigmoid(z))
                    elif SCORE_MODE == 6:
                        z = raw * INV_SQRT_D
                        s += (w_h[:, None] * SQRT_D) * (z * tl.sigmoid(1.702 * z))
                    elif SCORE_MODE == 7:
                        z = raw * INV_SQRT_D
                        sp_z = tl.maximum(z, 0.0) + tl.log(1.0 + tl.exp(-tl.abs(z)))
                        s += (w_h[:, None] * SQRT_D) * (0.25 * z + 0.75 * sp_z)
                    else:  # SCORE_MODE == 8: scaled_posw_silu
                        z = raw * INV_SQRT_D
                        we = w_h[:, None] * SQRT_D
                        sp_w = tl.maximum(we, 0.0) + tl.log(1.0 + tl.exp(-tl.abs(we)))
                        s += sp_w * (z * tl.sigmoid(z))

            if REL_E > 0:
                if q0 - start - BK + 1 < REL_E:
                    dist = rows[:, None] - cols[None, :]
                    band = reg & (dist < REL_E)
                    rb_idx = (g.to(tl.int64) * N + rows[:, None].to(tl.int64)) * REL_E + dist
                    s += tl.load(RB + rb_idx, mask=band, other=0.0)
            s = tl.where(reg, s, neg)
            nm = tl.maximum(ms, tl.max(s, 1))
            safe = tl.where(nm == neg, 0.0, nm)
            alpha = tl.where(ms == neg, 0.0, tl.exp(ms - safe))
            zs = zs * alpha + tl.sum(tl.exp(s - safe[:, None]), 1)
            ms = nm

        ok_s = cnt_ok & (zs > 0.0)
        lse_s = tl.where(ok_s, ms + tl.log(tl.where(ok_s, zs, 1.0)), 0.0)
        tl.store(LSE_S + g.to(tl.int64) * N + rows, lse_s, mask=rmask)

    @triton.jit
    def _grad_kernel_gen(
        TQ,
        TK,
        Q,
        K,
        W,
        STARTS,
        POS,
        LSE_T,
        MASS,
        LSE_S,
        RB,
        ROW_KL,
        DQ,
        DW,
        DK,
        DRB,
        N,
        GRAD_SCALE,
        SINK: tl.constexpr,
        LOCAL: tl.constexpr,
        G: tl.constexpr,
        HG: tl.constexpr,
        TD: tl.constexpr,
        R: tl.constexpr,
        D: tl.constexpr,
        BQ: tl.constexpr,
        BK: tl.constexpr,
        REL_E: tl.constexpr,
        NEG_SLOPE: tl.constexpr,
        PER_GROUP_K: tl.constexpr,
        SCORE_MODE: tl.constexpr,
        SQRT_D: tl.constexpr,
        INV_SQRT_D: tl.constexpr,
    ):
        qb = tl.num_programs(0) - 1 - tl.program_id(0)
        g = tl.program_id(1)
        q0 = qb * BQ
        rows = q0 + tl.arange(0, BQ)
        rmask = rows < N
        starts = tl.load(STARTS + rows, mask=rmask, other=N)
        qpos = tl.load(POS + rows, mask=rmask, other=0)
        dd = tl.arange(0, D)

        mass = tl.load(MASS + g.to(tl.int64) * N + rows, mask=rmask, other=0.0)
        lse_s = tl.load(LSE_S + g.to(tl.int64) * N + rows, mask=rmask, other=0.0)
        work_row = rmask & (qpos - LOCAL - SINK + 1 >= 2) & (mass > 0.0)

        row_kl = tl.zeros((BQ,), tl.float32)
        p_sum = tl.zeros((BQ,), tl.float32)

        if tl.sum(work_row.to(tl.int32), 0) == 0:
            tl.store(ROW_KL + g.to(tl.int64) * N + rows, row_kl, mask=rmask)
            return

        qbase = (rows[:, None].to(tl.int64) * G + g) * R
        wbase = (rows * G + g) * R
        neg = -float("inf")

        k_lo = tl.min(tl.where(work_row, starts, N), 0) + SINK
        k_hi = tl.minimum(q0 + BQ - LOCAL, N)
        t_lo = tl.maximum(k_lo // BK, 0)
        t_hi = tl.cdiv(tl.maximum(k_hi, 0), BK)
        for it in range(0, t_hi - t_lo):
            start = (t_hi - 1 - it) * BK
            cols = start + tl.arange(0, BK)
            cmask = cols < N
            kpos = tl.load(POS + cols, mask=cmask, other=0)
            valid = (
                rmask[:, None]
                & cmask[None, :]
                & (cols[None, :] <= rows[:, None])
                & (cols[None, :] >= starts[:, None])
            )
            work = valid & work_row[:, None] & (kpos[None, :] >= SINK) & (kpos[None, :] <= qpos[:, None] - LOCAL)

            p = _teacher_p(TQ, TK, LSE_T, g, rows, rmask, cols, cmask, work, N, HG, TD, BQ, BK)
            if PER_GROUP_K:
                k_off = (cols[None, :].to(tl.int64) * G + g) * D + dd[:, None]
            else:
                k_off = cols[None, :].to(tl.int64) * D + dd[:, None]
            ks = tl.load(K + k_off, mask=cmask[None, :], other=0.0)

            m_uv = tl.full((BQ, BK), neg, tl.float32)
            z_uv = tl.zeros((BQ, BK), tl.float32)
            sum_u = tl.zeros((BQ, BK), tl.float32)
            if SCORE_MODE == 2 or SCORE_MODE == 3 or SCORE_MODE == 4:
                for h in range(R):
                    q_h = tl.load(Q + (qbase + h) * D + dd[None, :], mask=rmask[:, None], other=0.0)
                    w_h = tl.load(W + wbase + h, mask=rmask, other=0.0)
                    u_h = w_h[:, None] * tl.dot(q_h, ks)
                    sum_u += u_h
                    nm_uv = tl.maximum(m_uv, u_h)
                    z_uv = z_uv * tl.exp(m_uv - nm_uv) + tl.exp(u_h - nm_uv)
                    m_uv = nm_uv
                if SCORE_MODE == 2:
                    s = m_uv + tl.log(z_uv)
                elif SCORE_MODE == 3:
                    s = m_uv
                else:
                    s = (0.5 / R) * sum_u + 0.5 * (m_uv + tl.log(z_uv))
            else:
                s = tl.zeros((BQ, BK), tl.float32)
                for h in range(R):
                    q_h = tl.load(Q + (qbase + h) * D + dd[None, :], mask=rmask[:, None], other=0.0)
                    w_h = tl.load(W + wbase + h, mask=rmask, other=0.0)
                    raw = tl.dot(q_h, ks)
                    if SCORE_MODE == 0:
                        if NEG_SLOPE == 0.0:
                            act = tl.maximum(raw, 0.0)
                        elif NEG_SLOPE == 1.0:
                            act = raw
                        else:
                            act = tl.where(raw > 0.0, raw, NEG_SLOPE * raw)
                        s += w_h[:, None] * act
                    elif SCORE_MODE == 1:
                        s += w_h[:, None] * (raw * tl.sigmoid(raw))
                    elif SCORE_MODE == 5:
                        z = raw * INV_SQRT_D
                        s += (w_h[:, None] * SQRT_D) * (z * tl.sigmoid(z))
                    elif SCORE_MODE == 6:
                        z = raw * INV_SQRT_D
                        s += (w_h[:, None] * SQRT_D) * (z * tl.sigmoid(1.702 * z))
                    elif SCORE_MODE == 7:
                        z = raw * INV_SQRT_D
                        sp_z = tl.maximum(z, 0.0) + tl.log(1.0 + tl.exp(-tl.abs(z)))
                        s += (w_h[:, None] * SQRT_D) * (0.25 * z + 0.75 * sp_z)
                    else:
                        z = raw * INV_SQRT_D
                        we = w_h[:, None] * SQRT_D
                        sp_w = tl.maximum(we, 0.0) + tl.log(1.0 + tl.exp(-tl.abs(we)))
                        s += sp_w * (z * tl.sigmoid(z))

            if REL_E > 0:
                if q0 - start - BK + 1 < REL_E:
                    dist = rows[:, None] - cols[None, :]
                    band = work & (dist < REL_E)
                    rb_idx = (g.to(tl.int64) * N + rows[:, None].to(tl.int64)) * REL_E + dist
                    s += tl.load(RB + rb_idx, mask=band, other=0.0)
            log_q = s - lse_s[:, None]
            qprob = tl.where(work, tl.exp(log_q), 0.0)

            row_kl += tl.sum(tl.where(work, p * (tl.log(tl.maximum(p, 1e-30)) - log_q), 0.0), 1)
            p_sum += tl.sum(p, 1)

            gs = (mass[:, None] * qprob - p) * GRAD_SCALE
            if REL_E > 0:
                if q0 - start - BK + 1 < REL_E:
                    dist = rows[:, None] - cols[None, :]
                    band = rmask[:, None] & cmask[None, :] & (dist >= 0) & (dist < REL_E)
                    rb_idx = (g.to(tl.int64) * N + rows[:, None].to(tl.int64)) * REL_E + dist
                    tl.store(DRB + rb_idx, gs, mask=band)

            ks_t = tl.trans(ks)
            dk = tl.zeros((BK, D), tl.float32)
            for h in range(R):
                q_ptr = Q + (qbase + h) * D + dd[None, :]
                dq_ptr = DQ + (qbase + h) * D + dd[None, :]
                w_ptr = W + wbase + h
                dw_ptr = DW + wbase + h
                q_h = tl.load(q_ptr, mask=rmask[:, None], other=0.0)
                w_h = tl.load(w_ptr, mask=rmask, other=0.0)
                raw = tl.dot(q_h, ks)
                if SCORE_MODE == 0:
                    if NEG_SLOPE == 0.0:
                        act = tl.maximum(raw, 0.0)
                        ga = tl.where(raw > 0.0, gs * w_h[:, None], 0.0)
                    elif NEG_SLOPE == 1.0:
                        act = raw
                        ga = gs * w_h[:, None]
                    else:
                        act = tl.where(raw > 0.0, raw, NEG_SLOPE * raw)
                        ga = tl.where(raw > 0.0, gs * w_h[:, None], NEG_SLOPE * gs * w_h[:, None])
                    dw_step = tl.sum(gs * act, 1)
                elif SCORE_MODE == 1:
                    sa = tl.sigmoid(raw)
                    act = raw * sa
                    dw_step = tl.sum(gs * act, 1)
                    ga = gs * w_h[:, None] * (sa * (1.0 + raw * (1.0 - sa)))
                elif SCORE_MODE == 2:
                    u_h = w_h[:, None] * raw
                    ph = tl.exp(u_h - m_uv) / z_uv
                    gu = gs * ph
                    dw_step = tl.sum(gu * raw, 1)
                    ga = gu * w_h[:, None]
                elif SCORE_MODE == 3:
                    u_h = w_h[:, None] * raw
                    ph = tl.where(u_h == m_uv, 1.0, 0.0)
                    gu = gs * ph
                    dw_step = tl.sum(gu * raw, 1)
                    ga = gu * w_h[:, None]
                elif SCORE_MODE == 4:
                    u_h = w_h[:, None] * raw
                    ph = (0.5 / R) + 0.5 * (tl.exp(u_h - m_uv) / z_uv)
                    gu = gs * ph
                    dw_step = tl.sum(gu * raw, 1)
                    ga = gu * w_h[:, None]
                elif SCORE_MODE == 5:
                    z = raw * INV_SQRT_D
                    sz = tl.sigmoid(z)
                    act = z * sz
                    dw_step = tl.sum(gs * act, 1) * SQRT_D
                    ga = gs * w_h[:, None] * (sz * (1.0 + z * (1.0 - sz)))
                elif SCORE_MODE == 6:
                    z = raw * INV_SQRT_D
                    sz = tl.sigmoid(1.702 * z)
                    act = z * sz
                    dw_step = tl.sum(gs * act, 1) * SQRT_D
                    ga = gs * w_h[:, None] * (sz * (1.0 + 1.702 * z * (1.0 - sz)))
                elif SCORE_MODE == 7:
                    z = raw * INV_SQRT_D
                    sp_z = tl.maximum(z, 0.0) + tl.log(1.0 + tl.exp(-tl.abs(z)))
                    act = 0.25 * z + 0.75 * sp_z
                    dw_step = tl.sum(gs * act, 1) * SQRT_D
                    ga = gs * w_h[:, None] * (0.25 + 0.75 * tl.sigmoid(z))
                else:  # SCORE_MODE == 8: scaled_posw_silu
                    z = raw * INV_SQRT_D
                    we = w_h[:, None] * SQRT_D
                    sp_w = tl.maximum(we, 0.0) + tl.log(1.0 + tl.exp(-tl.abs(we)))
                    sig_w = tl.sigmoid(we)
                    sz = tl.sigmoid(z)
                    act = z * sz
                    dw_step = tl.sum(gs * act * sig_w, 1) * SQRT_D
                    ga = gs * (sp_w * INV_SQRT_D) * (sz * (1.0 + z * (1.0 - sz)))

                dw_prev = tl.load(dw_ptr, mask=rmask, other=0.0)
                tl.store(dw_ptr, dw_prev + dw_step, mask=rmask)
                ga_hi = ga.to(tl.bfloat16)
                ga_lo = (ga - ga_hi.to(tl.float32)).to(tl.bfloat16)
                dq_prev = tl.load(dq_ptr, mask=rmask[:, None], other=0.0)
                dq_prev = tl.dot(ga_hi, ks_t, dq_prev)
                dq_prev = tl.dot(ga_lo, ks_t, dq_prev)
                tl.store(dq_ptr, dq_prev, mask=rmask[:, None])
                dk = tl.dot(tl.trans(ga_hi), q_h, dk)
                dk = tl.dot(tl.trans(ga_lo), q_h, dk)

            if PER_GROUP_K:
                dk_off = (cols[:, None].to(tl.int64) * G + g) * D + dd[None, :]
            else:
                dk_off = cols[:, None].to(tl.int64) * D + dd[None, :]
            tl.atomic_add(DK + dk_off, dk, mask=cmask[:, None], sem="relaxed")

        log_mass = tl.log(tl.maximum(mass, 1e-30))
        row_kl = tl.where(work_row, row_kl - p_sum * log_mass, 0.0)
        tl.store(ROW_KL + g.to(tl.int64) * N + rows, row_kl, mask=rmask)


def _check_inputs(tq: Tensor, tk: Tensor, q: Tensor, k: Tensor, w: Tensor) -> Tuple[int, int, int, int, int]:
    n, g, r, d = q.shape
    h, n_t, td = tq.shape
    if r < 1:
        raise ValueError(f"fused_group_kl requires heads_per_group >= 1, got {r}")
    if h % g != 0:  # 4 for Qwen3-4B (32/8), 6 for Qwen3.8-27B (24/4); the SM90 TMA path is 4-only
        raise ValueError(f"fused_group_kl needs whole teacher groups, got {h} heads for {g} groups")
    if tk.shape[0] != g or n_t != n or tk.shape[1] < n or tk.shape[2] != td:
        raise ValueError(f"teacher shapes tq={tuple(tq.shape)} tk={tuple(tk.shape)} do not match q={tuple(q.shape)}")
    if k.shape not in ((n, d), (n, g, d)) or w.shape != (n, g, r):
        raise ValueError(f"student shapes k={tuple(k.shape)} w={tuple(w.shape)} do not match q={tuple(q.shape)}")
    return n, g, d, h // g, td


def teacher_lse_varlen(tq: Tensor, tk: Tensor, cu_seqlens: Tensor, max_seqlen: int) -> Tensor:
    """`[H, N]` causal same-document teacher log-sum-exp (natural log, scale `TD ** -0.5`).

    The same flash call the backbone makes, with `return_aux`; `tk` stands in for
    the values, which the log-sum-exp does not depend on.
    """
    from torch.nn.attention.varlen import AuxRequest, varlen_attn

    n, td = tq.shape[1], tq.shape[2]
    kt = tk[:, :n].transpose(0, 1).contiguous()
    _, lse = varlen_attn(
        tq.transpose(0, 1).contiguous(),
        kt,
        kt,
        cu_seqlens,
        cu_seqlens,
        max_seqlen,
        max_seqlen,
        return_aux=AuxRequest(lse=True),
        window_size=(-1, 0),
        scale=td ** -0.5,
    )
    return lse


def _fused_group_kl_sm90(
    tq: Tensor,
    tk: Tensor,
    q: Tensor,
    k: Tensor,
    w: Tensor,
    starts32: Tensor,
    pos32: Tensor,
    lse_t: Tensor,
    *,
    sink: int,
    local: int,
    grad_scale: float,
    rel_bias: Optional[Tensor],
    n: int,
    g: int,
    d: int,
    hg: int,
    td: int,
) -> Tuple[Tensor, Tensor, Tensor, Tensor, Optional[Tensor]]:
    dev = q.device
    drb: Optional[Tensor] = None
    rel_e = 0
    rb = lse_t  # unread placeholder pointer when rel_e == 0
    if rel_bias is not None:
        rb_c = rel_bias.float().contiguous()
        drb = torch.zeros_like(rb_c)
        if int(rb_c.shape[2]) > local:
            rb = rb_c
            rel_e = int(rb_c.shape[2])

    if n - local - sink < 2:
        return (
            torch.zeros((), device=dev, dtype=torch.float64),
            torch.zeros((n, g, 2, d), device=dev, dtype=torch.float32),
            torch.zeros((n, d), device=dev, dtype=torch.float32),
            torch.zeros((n, g, 2), device=dev, dtype=torch.float32),
            drb,
        )

    q_gr = q.permute(1, 2, 0, 3).contiguous()
    tq_2d = tq.view((g * hg) * n, td)
    tk_2d = tk.view(g * n, td)
    q_2d = q_gr.view((g * 2) * n, d)

    dtq2d_64 = TensorDescriptor.from_tensor(tq_2d, [64, td])
    dtk2d_32 = TensorDescriptor.from_tensor(tk_2d, [32, td])
    dq2d_64 = TensorDescriptor.from_tensor(q_2d, [64, d])
    dk2d_128 = TensorDescriptor.from_tensor(k, [128, d])
    dk2d_64 = TensorDescriptor.from_tensor(k, [64, d])
    dk2d_32 = TensorDescriptor.from_tensor(k, [32, d])

    n_qb = triton.cdiv(n, 64)
    has_mass = (sink > 0) or (local > 0)
    if has_mass:
        mass = torch.empty((g, n), device=dev, dtype=torch.float32)
        _outside_mass_kernel[(n_qb, g)](
            dtq2d_64,
            dtk2d_32,
            starts32,
            pos32,
            lse_t,
            mass,
            n,
            SINK=sink,
            LOCAL=local,
            G=g,
            HG=hg,
            TD=td,
            BQ=64,
            BK=32,
            num_warps=4,
            num_stages=2,
        )
    else:
        mass = lse_t

    ms_buf = torch.empty((g, n), device=dev, dtype=torch.float32)
    zs_buf = torch.empty((g, n), device=dev, dtype=torch.float32)
    lse_s = torch.empty((g, n), device=dev, dtype=torch.float32)
    _lse_interior_kernel[(n_qb, g)](
        dq2d_64,
        dk2d_128,
        w,
        starts32,
        pos32,
        ms_buf,
        zs_buf,
        n,
        SINK=sink,
        LOCAL=local,
        G=g,
        D=d,
        BQ=64,
        BK=128,
        REL_E=rel_e,
        num_warps=4,
        num_stages=3,
    )
    _lse_boundary_kernel[(n_qb, g)](
        dq2d_64,
        dk2d_64,
        w,
        starts32,
        pos32,
        rb,
        ms_buf,
        zs_buf,
        lse_s,
        n,
        SINK=sink,
        LOCAL=local,
        G=g,
        D=d,
        BQ=64,
        BK=64,
        REL_E=rel_e,
        CLEAN_BK=128,
        num_warps=4,
        num_stages=2,
    )

    row_kl = torch.empty((g, n), device=dev, dtype=torch.float32)
    dq = torch.empty((n, g, 2, d), device=dev, dtype=torch.float32)
    dw = torch.empty((n, g, 2), device=dev, dtype=torch.float32)
    dk_part = torch.empty((g, n, d), device=dev, dtype=torch.float32)
    q_tlo = torch.empty((g, n_qb), device=dev, dtype=torch.int32)
    q_thi = torch.empty((g, n_qb), device=dev, dtype=torch.int32)

    total_mem = torch.cuda.get_device_properties(dev).total_memory
    if total_mem >= 60 * (1024 ** 3):
        stripe_q = 8192
        stripe_k = 16384 if n <= 16384 else 8192
    else:
        stripe_q = 4096
        stripe_k = 8192

    max_q_pad = min(stripe_q, n_qb * 64)
    max_k_pad = min(stripe_k, n_qb * 64)
    gs_flat = _get_gs_workspace(dev, g * max_q_pad * max(max_k_pad, 64))
    k_init_tiles = 0

    for q_base in range(0, n, stripe_q):
        s_len = min(stripe_q, n - q_base)
        q_end = q_base + s_len
        k_lim = max(min(q_end - local, n), 0)
        if k_lim <= sink:
            row_kl[:, q_base:q_end].zero_()
            dq[q_base:q_end].zero_()
            dw[q_base:q_end].zero_()
            continue

        n_qb_s = triton.cdiv(s_len, 64)
        s_pad = n_qb_s * 64

        for k_base in range(0, k_lim, stripe_k):
            k_end_raw = min(k_base + stripe_k, k_lim)
            n_k_tiles = triton.cdiv(k_end_raw - k_base, 64)
            k_stride = max(n_k_tiles * 64, 64)
            k_end = k_base + k_stride
            accum_q = k_base > 0

            gs_2d = gs_flat[: g * s_pad * k_stride].view(g * s_pad, k_stride)
            dgs_64x32 = TensorDescriptor.from_tensor(gs_2d, [64, 32])
            dgs_64x64 = TensorDescriptor.from_tensor(gs_2d, [64, 64])

            _teacher_gs_interior_kernel[(n_qb_s, g)](
                dtq2d_64,
                dtk2d_32,
                dq2d_64,
                dk2d_32,
                dgs_64x32,
                w,
                starts32,
                pos32,
                lse_t,
                mass,
                lse_s,
                row_kl,
                dw,
                q_tlo,
                q_thi,
                n,
                q_base,
                s_pad,
                k_base,
                k_end,
                float(grad_scale),
                SINK=sink,
                LOCAL=local,
                G=g,
                HG=hg,
                TD=td,
                D=d,
                BQ=64,
                BK=32,
                REL_E=rel_e,
                HAS_MASS=has_mass,
                ACCUM_Q=accum_q,
                num_warps=4,
                num_stages=2,
            )
            _teacher_gs_boundary_kernel[(n_qb_s, g)](
                dtq2d_64,
                dtk2d_32,
                dq2d_64,
                dk2d_32,
                dgs_64x32,
                w,
                starts32,
                pos32,
                lse_t,
                mass,
                lse_s,
                rb,
                row_kl,
                dw,
                lse_t if drb is None else drb,
                n,
                q_base,
                s_pad,
                k_base,
                k_end,
                float(grad_scale),
                SINK=sink,
                LOCAL=local,
                G=g,
                HG=hg,
                TD=td,
                D=d,
                BQ=64,
                BK=32,
                REL_E=rel_e,
                HAS_MASS=has_mass,
                CLEAN_BK=32,
                num_warps=4,
                num_stages=2,
            )
            _student_dq_tma_kernel[(n_qb_s, g)](
                dq2d_64,
                dk2d_64,
                dgs_64x64,
                w,
                q_tlo,
                q_thi,
                dq,
                n,
                q_base,
                s_pad,
                k_base,
                k_end,
                G=g,
                D=d,
                BQ=64,
                BK=64,
                ACCUM_Q=accum_q,
                num_warps=4,
                num_stages=3,
            )

            kt1 = (k_base // 64) + n_k_tiles
            if kt1 > k_init_tiles:
                dk_part[:, k_init_tiles * 64 : min(kt1 * 64, n)].zero_()
                k_init_tiles = kt1

            _student_dk_interior_kernel[(n_k_tiles, g)](
                dq2d_64,
                dk2d_64,
                dgs_64x64,
                w,
                starts32,
                pos32,
                dk_part,
                n,
                q_base,
                q_end,
                s_pad,
                k_base,
                SINK=sink,
                LOCAL=local,
                G=g,
                D=d,
                BK=64,
                BQ=64,
                num_warps=4,
                num_stages=3,
            )
            _student_dk_boundary_kernel[(n_k_tiles, g)](
                dq2d_64,
                dk2d_64,
                dgs_64x64,
                w,
                starts32,
                pos32,
                q_tlo,
                q_thi,
                dk_part,
                n,
                q_base,
                q_end,
                s_pad,
                k_base,
                SINK=sink,
                LOCAL=local,
                G=g,
                D=d,
                BK=64,
                BQ=64,
                num_warps=4,
                num_stages=2,
            )

    if k_init_tiles == 0:
        dk = torch.zeros((n, d), device=dev, dtype=torch.float32)
    else:
        valid_k = min(k_init_tiles * 64, n)
        if valid_k < n:
            dk = torch.zeros((n, d), device=dev, dtype=torch.float32)
            dk[:valid_k] = dk_part[:, :valid_k].sum(0)
        else:
            dk = dk_part.sum(0)
    loss = row_kl.to(torch.float64).sum() / float(g * n)
    return loss, dq, dk, dw, drb


_FITTING_STAGES: Dict[Tuple[str, int, int, int, int, int], int] = {}


def _launch_fitting(kernel, grid, num_stages: int, *args, **kwargs) -> None:
    """Launch with `num_stages`, or fewer when that does not fit in shared memory (head dim 256 at 3 stages needs
    297 KB on H200, limit 232 KB). The first fitting count is remembered per (kernel, TD, HG, BK, D, R)."""
    key = (
        kernel.fn.__name__ if hasattr(kernel, "fn") else str(kernel),
        kwargs["TD"],
        kwargs["HG"],
        kwargs["BK"],
        kwargs["D"],
        kwargs.get("R", 2),
    )
    start = _FITTING_STAGES.get(key, num_stages)
    for stages in range(start, 0, -1):
        try:
            kernel[grid](*args, num_stages=stages, **kwargs)
        except triton.runtime.errors.OutOfResources:
            if stages == 1:
                raise
            continue
        _FITTING_STAGES[key] = stages
        return


_SCORE_MODE_MAP = {
    "linear": 0,
    "silu": 1,
    "lse": 2,
    "max": 3,
    "mix_lse": 4,
    "scaled_silu": 5,
    "scaled_gelu": 6,
    "scaled_lsoftplus": 7,
    "scaled_posw_silu": 8,
}


def fused_group_kl(
    tq: Tensor,
    tk: Tensor,
    q: Tensor,
    k: Tensor,
    w: Tensor,
    starts: Tensor,
    positions: Tensor,
    teacher_lse: Tensor,
    *,
    sink: int,
    local: int,
    grad_scale: float,
    block_q: int = 32,
    block_k: int = 64,
    num_warps: int = 4,
    num_stages: int = 3,
    prep_block_k: int = 64,
    prep_num_warps: int = 4,
    rel_bias: Optional[Tensor] = None,
    negative_slope: float = 0.0,
    score_mode: str = "linear",
) -> Tuple[Tensor, Tensor, Tensor, Tensor, Optional[Tensor]]:
    """Return `(loss, dq, dk, dw, d_rel_bias)` for one layer (Triton, CUDA).

    `tq [H, N, TD]`, `tk [G, N, TD]` teacher Q/K after RoPE (bf16) and
    `teacher_lse [H, N]` their causal same-document log-sum-exp (fp32, natural
    log, scale `TD ** -0.5`); `q [N, G, R, D]`, `k [N, D]` or `[N, G, D]` (bf16) and
    `w [N, G, R]` (fp32) indexer projections; `starts`, `positions` `[N]`
    per-token document start and segment-relative position.  `loss` is a float64
    scalar without `layer_weight`; the gradients already include `grad_scale`.
    `rel_bias [G, N, E]` (fp32, optional): band score bias, see the module doc;
    `d_rel_bias` is its gradient (None without it).
    `score_mode`: 'linear' (uses negative_slope: 0=ReLU, 1=Identity, else LeakyReLU),
    'silu', 'lse' (LogSumExp), 'max', 'mix_lse' (0.5*mean(u)+0.5*LSE(u)),
    'scaled_silu', 'scaled_gelu', 'scaled_lsoftplus', or 'scaled_posw_silu'.
    """
    if not HAS_TRITON:
        raise RuntimeError("fused_group_kl requires Triton")
    if score_mode not in _SCORE_MODE_MAP:
        raise ValueError(f"Unsupported score_mode={score_mode!r}, expected one of {sorted(_SCORE_MODE_MAP)}")
    score_mode_id = _SCORE_MODE_MAP[score_mode]
    n, g, d, hg, td = _check_inputs(tq, tk, q, k, w)
    r = int(q.shape[2])
    if teacher_lse.shape != (g * hg, n):
        raise ValueError(f"teacher_lse must be [{g * hg}, {n}], got {tuple(teacher_lse.shape)}")
    if rel_bias is not None:
        if rel_bias.dim() != 3 or tuple(rel_bias.shape[:2]) != (g, n) or rel_bias.shape[2] < 1:
            raise ValueError(f"rel_bias must be [{g}, {n}, E], got {tuple(rel_bias.shape)}")

    dev = q.device
    tq = tq.contiguous()
    tk = tk[:, :n].contiguous()
    q = q.contiguous()
    k = k.contiguous()
    w = w.float().contiguous()
    lse_t = teacher_lse.float().contiguous()
    starts32 = starts.to(torch.int32).contiguous()
    pos32 = positions.to(torch.int32).contiguous()
    per_group_k = k.ndim == 3
    neg_slope = float(negative_slope)

    if (
        r == 2
        and score_mode_id == 0
        and (not per_group_k)
        and neg_slope == 0.0
        and _can_use_sm90_tma(dev, hg, td, d, int(sink), int(local))
    ):
        return _fused_group_kl_sm90(
            tq,
            tk,
            q,
            k,
            w,
            starts32,
            pos32,
            lse_t,
            sink=int(sink),
            local=int(local),
            grad_scale=float(grad_scale),
            rel_bias=rel_bias,
            n=n,
            g=g,
            d=d,
            hg=hg,
            td=td,
        )

    use_gen = (r != 2) or (score_mode_id >= 5)
    mass = torch.empty((g, n), device=dev, dtype=torch.float32)
    lse_s = torch.empty((g, n), device=dev, dtype=torch.float32)
    row_kl = torch.empty((g, n), device=dev, dtype=torch.float32)
    if use_gen:
        dq = torch.zeros((n, g, r, d), device=dev, dtype=torch.float32)
        dw = torch.zeros((n, g, r), device=dev, dtype=torch.float32)
    else:
        dq = torch.empty((n, g, 2, d), device=dev, dtype=torch.float32)
        dw = torch.empty((n, g, 2), device=dev, dtype=torch.float32)
    dk = torch.zeros_like(k, dtype=torch.float32)
    rb, drb = mass, None
    if rel_bias is not None:
        rb = rel_bias.float().contiguous()
        drb = torch.zeros_like(rb)

    shape = dict(
        SINK=int(sink),
        LOCAL=int(local),
        G=g,
        HG=hg,
        TD=td,
        D=d,
        BQ=block_q,
        REL_E=0 if rel_bias is None else int(rb.shape[2]),
        NEG_SLOPE=neg_slope,
        PER_GROUP_K=per_group_k,
        SCORE_MODE=score_mode_id,
    )
    if use_gen:
        shape["R"] = r
        shape["SQRT_D"] = float(d) ** 0.5
        shape["INV_SQRT_D"] = float(d) ** -0.5
    prep_fn = _prep_kernel_gen if use_gen else _prep_kernel
    grad_fn = _grad_kernel_gen if use_gen else _grad_kernel
    grid = (triton.cdiv(n, block_q), g)
    _launch_fitting(
        prep_fn,
        grid,
        num_stages,
        tq,
        tk,
        q,
        k,
        w,
        starts32,
        pos32,
        lse_t,
        rb,
        mass,
        lse_s,
        n,
        BK=prep_block_k,
        num_warps=prep_num_warps,
        **shape,
    )
    _launch_fitting(
        grad_fn,
        grid,
        num_stages,
        tq,
        tk,
        q,
        k,
        w,
        starts32,
        pos32,
        lse_t,
        mass,
        lse_s,
        rb,
        row_kl,
        dq,
        dw,
        dk,
        mass if drb is None else drb,
        n,
        float(grad_scale),
        BK=block_k,
        num_warps=num_warps,
        **shape,
    )
    loss = row_kl.to(torch.float64).sum() / float(g * n)
    return loss, dq, dk, dw, drb


def fused_group_kl_reference(
    tq: Tensor,
    tk: Tensor,
    q: Tensor,
    k: Tensor,
    w: Tensor,
    starts: Tensor,
    positions: Tensor,
    *,
    sink: int,
    local: int,
    grad_scale: float,
    rel_bias: Optional[Tensor] = None,
    negative_slope: float = 0.0,
    score_mode: str = "linear",
) -> Tuple[Tensor, Tensor, Tensor, Tensor, Optional[Tensor]]:
    """Same contract as `fused_group_kl`, dense PyTorch in float64 (small N only).

    Computes its own exact teacher log-sum-exp and the region mass as a direct sum.
    """
    n, g, d, hg, td = _check_inputs(tq, tk, q, k, w)
    idx = torch.arange(n, device=q.device)
    pos = positions.long()
    valid = (idx[None, :] <= idx[:, None]) & (idx[None, :] >= starts.long()[:, None])
    region = valid & (pos[None, :] >= sink) & (pos[None, :] <= pos[:, None] - local)
    n_cand = region.sum(-1)

    logits = torch.einsum("ghqd,gsd->ghqs", tq.double().view(g, hg, n, td), tk[:, :n].double()) * td ** -0.5
    logits = logits.masked_fill(~valid, -torch.inf)
    p = logits.softmax(-1).mean(1).masked_fill(~region, 0.0)  # [G, N, N]
    mass = p.sum(-1)  # [G, N]

    qd = q.double().detach().requires_grad_(True)
    kd = k.double().detach().requires_grad_(True)
    wd = w.double().detach().requires_grad_(True)
    raw = torch.einsum("qgrd,sgd->grqs", qd, kd) if kd.ndim == 3 else torch.einsum("qgrd,sd->grqs", qd, kd)
    if score_mode == "linear":
        neg_slope = float(negative_slope)
        if neg_slope == 0.0:
            act = torch.relu(raw)
        elif neg_slope == 1.0:
            act = raw
        else:
            act = torch.where(raw >= 0.0, raw, raw * neg_slope)
        s = torch.einsum("qgr,grqs->gqs", wd, act)
    elif score_mode == "silu":
        act = torch.nn.functional.silu(raw)
        s = torch.einsum("qgr,grqs->gqs", wd, act)
    elif score_mode in ("lse", "max", "mix_lse"):
        scaled = raw * wd.permute(1, 2, 0).unsqueeze(-1)  # [G, R, Q, S]
        if score_mode == "lse":
            s = torch.logsumexp(scaled, dim=1)
        elif score_mode == "max":
            s = scaled.max(dim=1).values
        else:
            s = 0.5 * scaled.mean(dim=1) + 0.5 * torch.logsumexp(scaled, dim=1)
    elif score_mode in ("scaled_silu", "scaled_gelu", "scaled_lsoftplus", "scaled_posw_silu"):
        sqrt_d = float(d) ** 0.5
        z = raw * (1.0 / sqrt_d)
        w_eff = wd.permute(1, 2, 0) * sqrt_d  # [G, R, Q]
        if score_mode == "scaled_silu":
            act = torch.nn.functional.silu(z)
        elif score_mode == "scaled_gelu":
            act = z * torch.sigmoid(1.702 * z)
        elif score_mode == "scaled_lsoftplus":
            act = 0.25 * z + 0.75 * torch.nn.functional.softplus(z)
        else:
            act = torch.nn.functional.silu(z)
            w_eff = torch.nn.functional.softplus(w_eff)
        s = (act * w_eff.unsqueeze(-1)).sum(dim=1)
    else:
        raise ValueError(f"Unsupported score_mode={score_mode!r}")
    rbd = None
    if rel_bias is not None:
        rbd = rel_bias.double().detach().requires_grad_(True)
        e = rbd.shape[2]
        dist = idx[:, None] - idx[None, :]
        inside = ((dist >= 0) & (dist < e)).double()
        s = s + torch.gather(rbd, 2, dist.clamp(0, e - 1)[None].expand(g, -1, -1)) * inside[None]
    work = region[None] & ((n_cand >= 2)[None, :, None]) & (mass > 0)[:, :, None]
    s_safe = torch.where(work, s, torch.full_like(s, -torch.inf))
    s_safe = torch.where(work.any(-1, keepdim=True), s_safe, torch.zeros_like(s))
    log_q = s_safe.log_softmax(-1)
    log_q = torch.where(work, log_q, torch.zeros_like(log_q))
    log_p = p.clamp_min(1e-30).log() - mass.clamp_min(1e-30).log()[:, :, None]
    terms = torch.where(work, p * (log_p - log_q), torch.zeros_like(p))
    loss = terms.sum() / float(g * n)
    (loss * (grad_scale * g * n)).backward()
    return loss.detach(), qd.grad.float(), kd.grad.float(), wd.grad.float(), None if rbd is None else rbd.grad.float()
