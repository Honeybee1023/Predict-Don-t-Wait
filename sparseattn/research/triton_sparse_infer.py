"""Fused Triton Inference Kernels for 128K Sparse Prefill & Decode (`sparseattn.research.triton_sparse_infer`).

Eliminates the two multi-gigabyte global HBM bottlenecks in 128K all-sparse evaluation:
1. `triton_score_tokens_masked`: computes `CleanGroupIndexer` group scores `[G, Q, S]` directly from
   `q [Q, G, R, D]`, `k [S, D]`, `w [Q, G, R]` with exact IEEE FP32 dot products, activation
   (`softplus` / `relu` / `leaky_relu`), optional `log_distance` bias, causal visibility mask, and
   `(sink_tokens, local_window)` `+1e30` floor in a single pass — zero `[G, R, Q, S]` HBM allocation
   and CTA-uniform scalar tile bounds (no cross-warp reduction divergence).
2. `triton_grouped_selected_attention`: computes exact GQA causal attention over `[G, T, K]` selected
   token indices with online FP32 softmax and register-resident strided KV gather — zero `[G, T, K, D]`
   HBM allocation and zero `.contiguous()` KV cache copies on prefix slices.
"""

from __future__ import annotations

from typing import Optional

import torch
from torch import Tensor

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except Exception:  # pragma: no cover
    triton = None
    tl = None
    HAS_TRITON = False


if HAS_TRITON:

    @triton.jit
    def _score_masked_fwd_kernel(
        q_ptr,            # [G, R, Q, D] float32 contiguous
        k_ptr,            # [S, D] bf16/fp16/fp32 with stride (STRIDE_KS, 1)
        w_ptr,            # [G, R, Q] float32 contiguous
        q_pos_ptr,        # [Q] float32 contiguous
        k_pos_ptr,        # [S] float32 contiguous
        tile_q_max_ptr,   # [cdiv(Q, BLOCK_Q)] float32 scalar per Q-tile (CTA-uniform!)
        tile_k_min_ptr,   # [cdiv(S, BLOCK_S)] float32 scalar per S-tile (CTA-uniform!)
        slope_ptr,        # [G] float32 (used when HAS_LOG_DIST)
        tau_ptr,          # [G] float32 (used when HAS_LOG_DIST)
        out_ptr,          # [G, Q, S] float32 contiguous
        Q_LEN,
        S_LEN,
        STRIDE_KS,
        SINK_TOKENS,
        LOCAL_WINDOW,
        NEG_SLOPE,
        USE_BF16_TC: tl.constexpr,
        HAS_LOG_DIST: tl.constexpr,
        ACT_MODE: tl.constexpr,   # 0=softplus, 1=relu, 2=leaky_relu
        R_HEADS: tl.constexpr,
        D_DIM: tl.constexpr,
        BLOCK_Q: tl.constexpr,
        BLOCK_S: tl.constexpr,
    ):
        pid_qs = tl.program_id(0)
        g_idx = tl.program_id(1)
        num_s_blocks = tl.cdiv(S_LEN, BLOCK_S)
        pid_q = pid_qs // num_s_blocks
        pid_s = pid_qs % num_s_blocks

        offs_q = pid_q * BLOCK_Q + tl.arange(0, BLOCK_Q)
        offs_s = pid_s * BLOCK_S + tl.arange(0, BLOCK_S)
        offs_d = tl.arange(0, D_DIM)

        mask_q = offs_q < Q_LEN
        mask_s = offs_s < S_LEN

        # Pure 0-D scalar loads guarantee identical predicate across all warps (no bar.sync divergence).
        max_qp = tl.load(tile_q_max_ptr + pid_q)
        min_kp = tl.load(tile_k_min_ptr + pid_s)
        if min_kp > max_qp:
            out_offs = (g_idx * Q_LEN + offs_q[:, None]) * S_LEN + offs_s[None, :]
            tl.store(
                out_ptr + out_offs,
                tl.full((BLOCK_Q, BLOCK_S), -float("inf"), dtype=tl.float32),
                mask=mask_q[:, None] & mask_s[None, :],
            )
            return

        qp = tl.load(q_pos_ptr + offs_q, mask=mask_q, other=-1.0)
        kp = tl.load(k_pos_ptr + offs_s, mask=mask_s, other=1e30)
        vis = kp[None, :] <= qp[:, None]

        k_raw = tl.load(
            k_ptr + offs_s[:, None] * STRIDE_KS + offs_d[None, :],
            mask=mask_s[:, None],
            other=0.0,
        )
        k_tile = k_raw if USE_BF16_TC else k_raw.to(tl.float32)
        acc = tl.zeros((BLOCK_Q, BLOCK_S), dtype=tl.float32)

        for r in tl.static_range(0, R_HEADS):
            gr = g_idx * R_HEADS + r
            q_base = q_ptr + (gr * Q_LEN + offs_q[:, None]) * D_DIM + offs_d[None, :]
            q_raw = tl.load(q_base, mask=mask_q[:, None], other=0.0)
            w_vec = tl.load(w_ptr + gr * Q_LEN + offs_q, mask=mask_q, other=0.0)
            if USE_BF16_TC:
                dots = tl.dot(q_raw, tl.trans(k_tile), out_dtype=tl.float32)
            else:
                dots = tl.dot(q_raw.to(tl.float32), tl.trans(k_tile), input_precision="ieee")
            if ACT_MODE == 0:
                act = tl.where(dots > 20.0, dots, tl.log(1.0 + tl.exp(dots)))
            elif ACT_MODE == 1:
                act = tl.maximum(dots, 0.0)
            else:
                act = tl.where(dots >= 0.0, dots, dots * NEG_SLOPE)
            acc += w_vec[:, None] * act

        if HAS_LOG_DIST:
            slope = tl.load(slope_ptr + g_idx)
            tau = tl.load(tau_ptr + g_idx)
            delta = tl.maximum(qp[:, None] - kp[None, :], 0.0)
            acc -= slope * tl.log(1.0 + delta / tau)

        if SINK_TOKENS > 0 or LOCAL_WINDOW > 0:
            floor = vis & ((kp[None, :] < SINK_TOKENS) | (kp[None, :] > (qp[:, None] - LOCAL_WINDOW)))
            acc = tl.where(floor, 1e30, acc)
        acc = tl.where(vis, acc, -float("inf"))

        out_offs = (g_idx * Q_LEN + offs_q[:, None]) * S_LEN + offs_s[None, :]
        tl.store(out_ptr + out_offs, acc, mask=mask_q[:, None] & mask_s[None, :])

    @triton.jit
    def _grouped_selected_attn_kernel(
        q_ptr,          # [G, T, R, D] contiguous
        k_ptr,          # [G, S, D] with strides (STRIDE_KG, D, 1)
        v_ptr,          # [G, S, D] with strides (STRIDE_VG, D, 1)
        idx_ptr,        # [G, T, K] int64 contiguous
        pos_ptr,        # [T] int64 contiguous
        out_ptr,        # [G, T, R, D] contiguous
        STRIDE_KG,
        STRIDE_VG,
        K_SEL,
        SCALE,
        USE_BF16_TC: tl.constexpr,
        R_HEADS: tl.constexpr,
        M_PAD: tl.constexpr,
        D_DIM: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        t_idx = tl.program_id(0)
        g_idx = tl.program_id(1)
        t_total = tl.num_programs(0)
        offs_d = tl.arange(0, D_DIM)
        offs_m = tl.arange(0, M_PAD)
        mask_m = offs_m < R_HEADS
        safe_m = tl.minimum(offs_m, R_HEADS - 1)
        pos_t = tl.load(pos_ptr + t_idx)

        gt_idx = g_idx * t_total + t_idx
        q_base = q_ptr + (gt_idx * R_HEADS + safe_m[:, None]) * D_DIM + offs_d[None, :]
        q_raw = tl.load(q_base, mask=mask_m[:, None], other=0.0)
        q_tile = q_raw if USE_BF16_TC else (q_raw.to(tl.float32) * SCALE)

        m_i = tl.full((M_PAD,), -float("inf"), dtype=tl.float32)
        l_i = tl.zeros((M_PAD,), dtype=tl.float32)
        acc = tl.zeros((M_PAD, D_DIM), dtype=tl.float32)

        idx_base = idx_ptr + gt_idx * K_SEL
        k_g_base = g_idx.to(tl.int64) * STRIDE_KG
        v_g_base = g_idx.to(tl.int64) * STRIDE_VG

        for k_start in range(0, K_SEL, BLOCK_K):
            offs_k = k_start + tl.arange(0, BLOCK_K)
            mask_k = offs_k < K_SEL
            sel_idx = tl.load(idx_base + offs_k, mask=mask_k, other=0)
            valid = mask_k & (sel_idx <= pos_t)
            safe_idx = tl.where(mask_k, sel_idx, 0).to(tl.int64)

            row_off = safe_idx[:, None] * D_DIM + offs_d[None, :]
            k_raw = tl.load(k_ptr + k_g_base + row_off, mask=mask_k[:, None], other=0.0)
            v_raw = tl.load(v_ptr + v_g_base + row_off, mask=mask_k[:, None], other=0.0)

            if USE_BF16_TC:
                scores = tl.dot(q_tile, tl.trans(k_raw), out_dtype=tl.float32) * SCALE
            else:
                scores = tl.dot(q_tile, tl.trans(k_raw.to(tl.float32)), input_precision="ieee")
            scores = tl.where(valid[None, :] & mask_m[:, None], scores, -float("inf"))

            block_max = tl.max(scores, axis=1)
            m_new = tl.maximum(m_i, block_max)
            m_safe = tl.where(m_new == -float("inf"), 0.0, m_new)
            m_prev_safe = tl.where(m_i == -float("inf"), 0.0, m_i)
            alpha = tl.where(m_i == -float("inf"), 0.0, tl.exp(m_prev_safe - m_safe))
            p = tl.where(valid[None, :] & mask_m[:, None], tl.exp(scores - m_safe[:, None]), 0.0)

            l_i = l_i * alpha + tl.sum(p, axis=1)
            if USE_BF16_TC:
                pv = tl.dot(p.to(v_raw.dtype), v_raw, out_dtype=tl.float32)
            else:
                pv = tl.dot(p, v_raw.to(tl.float32), input_precision="ieee")
            acc = acc * alpha[:, None] + pv
            m_i = m_new

        out_val = acc / tl.maximum(l_i[:, None], 1e-20)
        tl.store(
            out_ptr + (gt_idx * R_HEADS + safe_m[:, None]) * D_DIM + offs_d[None, :],
            out_val.to(out_ptr.dtype.element_ty),
            mask=mask_m[:, None],
        )


def can_use_triton_score_masked(q: Tensor, k: Tensor) -> bool:
    d = q.shape[-1]
    return (
        HAS_TRITON
        and q.is_cuda
        and not torch.is_grad_enabled()
        and q.shape[0] >= 16
        and k.shape[0] >= 512
        and d in (16, 32, 64, 128)
        and q.shape[2] <= 16
    )


def triton_score_tokens_masked(
    q: Tensor,
    k: Tensor,
    w: Tensor,
    query_positions: Tensor,
    key_positions: Tensor,
    *,
    activation: str = "softplus",
    negative_slope: float = 0.01,
    sink_tokens: int = 4,
    local_window: int = 124,
    log_dist_slope: Optional[Tensor] = None,
    log_dist_tau: Optional[Tensor] = None,
) -> Tensor:
    """Compute masked/floored `[G, Q, S]` FP32 scores in one Triton pass."""
    q_len, g, r, d = q.shape
    s_len = k.shape[0]
    act_map = {"softplus": 0, "relu": 1, "leaky_relu": 2}
    act_mode = act_map[activation]

    use_bf16_tc = q.dtype in (torch.bfloat16, torch.float16) and k.dtype == q.dtype
    q_gqr = q.permute(1, 2, 0, 3).contiguous() if use_bf16_tc else q.permute(1, 2, 0, 3).float().contiguous()
    if use_bf16_tc:
        k_mat = k if k.stride(-1) == 1 else k.contiguous()
    else:
        k_mat = k.float().contiguous()
    w_gqr = w.permute(1, 2, 0).float().contiguous()
    qp_f = query_positions.float().contiguous()
    kp_f = key_positions.float().contiguous()

    block_q = 64 if q_len >= 64 else 32
    block_s = 128
    num_q_blocks = triton.cdiv(q_len, block_q)
    num_s_blocks = triton.cdiv(s_len, block_s)

    q_pad = num_q_blocks * block_q - q_len
    qp_padded = torch.nn.functional.pad(qp_f, (0, q_pad), value=-float("inf")) if q_pad > 0 else qp_f
    tile_q_max = qp_padded.view(num_q_blocks, block_q).amax(dim=-1).contiguous()

    s_pad = num_s_blocks * block_s - s_len
    kp_padded = torch.nn.functional.pad(kp_f, (0, s_pad), value=float("inf")) if s_pad > 0 else kp_f
    tile_k_min = kp_padded.view(num_s_blocks, block_s).amin(dim=-1).contiguous()

    out = torch.empty((g, q_len, s_len), device=q.device, dtype=torch.float32)

    has_ld = log_dist_slope is not None and log_dist_tau is not None
    slope_t = log_dist_slope.float().contiguous() if has_ld else out
    tau_t = log_dist_tau.float().contiguous() if has_ld else out

    grid = (num_q_blocks * num_s_blocks, g)
    _score_masked_fwd_kernel[grid](
        q_gqr,
        k_mat,
        w_gqr,
        qp_f,
        kp_f,
        tile_q_max,
        tile_k_min,
        slope_t,
        tau_t,
        out,
        q_len,
        s_len,
        int(k_mat.stride(0)),
        int(sink_tokens),
        int(local_window),
        float(negative_slope),
        USE_BF16_TC=use_bf16_tc,
        HAS_LOG_DIST=has_ld,
        ACT_MODE=act_mode,
        R_HEADS=r,
        D_DIM=d,
        BLOCK_Q=block_q,
        BLOCK_S=block_s,
    )
    return out


def can_use_triton_grouped_attn(q: Tensor, indices: Tensor, g: int) -> bool:
    h, _, d = q.shape
    r = h // g
    return (
        HAS_TRITON
        and q.is_cuda
        and not torch.is_grad_enabled()
        and indices.shape[0] == g
        and d in (16, 32, 64, 128)
        and (r & (r - 1)) == 0
        and r <= 16
    )


def triton_grouped_selected_attention(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    indices: Tensor,
    positions: Tensor,
    scale: float,
) -> Tensor:
    """Compute exact selected GQA causal attention without materializing `k_sel / v_sel` in HBM."""
    h, t, d = q.shape
    g, _, _ = k.shape
    r = h // g
    k_sel = indices.shape[-1]

    use_bf16_tc = q.dtype in (torch.bfloat16, torch.float16) and k.dtype == q.dtype and v.dtype == q.dtype
    k_view = k if (k.stride(1) == d and k.stride(2) == 1) else k.contiguous()
    v_view = v if (v.stride(1) == d and v.stride(2) == 1) else v.contiguous()

    q_gtrd = q.reshape(g, r, t, d).permute(0, 2, 1, 3).contiguous()
    out_gtrd = torch.empty_like(q_gtrd)
    block_k = 64 if k_sel >= 256 else 32
    m_pad = max(16, r)
    _grouped_selected_attn_kernel[(t, g)](
        q_gtrd,
        k_view,
        v_view,
        indices.contiguous(),
        positions.contiguous(),
        out_gtrd,
        int(k_view.stride(0)),
        int(v_view.stride(0)),
        k_sel,
        float(scale),
        USE_BF16_TC=use_bf16_tc,
        R_HEADS=r,
        M_PAD=m_pad,
        D_DIM=d,
        BLOCK_K=block_k,
    )
    return out_gtrd.permute(0, 2, 1, 3).reshape(h, t, d)
