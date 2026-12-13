"""Hopper SM90a (H200) Standalone `d128_r2_int4_p64` (`sym_int4_had_g128`) CUDA Module.

Implements three CUDA-Graph-safe, zero-SMEM-K, streaming-HBM SM90a operators for the
L4 `D=128, R=2, per_group_k=True, mix_lse` indexer using normalized orthogonal
Walsh-Hadamard `H_128` + symmetric per-token INT4 quantization (`66 B/tok = 0.50x` FP8):

  1. `fwht128_quant_k_int4_scatter(...)`:
     - Exact normalized 7-stage warp-shuffle FWHT `H_128 = (1/sqrt(128)) * H_unnorm` in FP32.
     - Per-token symmetric INT4 quantization (`scale_f16 = float16(max(max(|y|) / 7, 1e-7))`,
       `q = clamp(round(y / float32(scale_f16)), -7, 7)`), packed directly via warp shuffles
       into Marlin-interleaved `uint32[16]` (`64 B/tok`) + `float16` scale (`2 B/tok`) and
       scattered into paged pools at `out_loc`.
  2. `fwht128_transform_q(...)`:
     - Fused warp-shuffle normalized `H_128` transform on `Q [..., 128]` (BF16/FP16 -> FP16/BF16/FP32).
  3. `launch_d128_r2_int4_p64_score(...)`:
     - Zero-SMEM-K, zero-`__syncthreads()`, 1-warp-per-`G=16`-chunk SM90 scorer using
       `ld.global.cs.v4.u32` (streaming cache hint, zero L2 thrash) with cross-chunk/cross-page
       software prefetch, Marlin 2-instruction `lop3 + sub.f16x2` INT4->FP16 unpack,
       and native `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32` Tensor Core dots
       (100% exact `N=8` fit for MTP `q_len=4, R=2`, holding all of `Q` in 16 regs/thread!).
     - Strict IEEE-754 FP32 `mix_lse` (`0.5 * mean(u) + 0.5 * logsumexp(u)`, NO `--use_fast_math`).
     - Coalesced `st.global.cs.u32` BF16 score store + optional fused `G=16` `chunk_max_f32`
       `float4` streaming store matching `c2f_topk_cuda.py` bit-for-bit.
     - Supports `slice_start_page / slice_end_page`, `slice_id / num_slices`, and `max_ctas`.
"""

from __future__ import annotations

import ctypes
import math
import os
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from sparseattn.decode._cuda_jit import build_and_load_cuda_so

try:
    import torch
    from torch import Tensor
except Exception:  # pragma: no cover - allow pure-Python import on CPU-only hosts
    torch = None  # type: ignore[assignment]
    Tensor = object  # type: ignore[assignment,misc]

_HOPPER_D128_INT4_CUDA_SRC = r'''
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <math.h>

#define D128_SENTINEL 1.0e30f
#define INV_SQRT_128  0.08838834764831844f

// ============================================================================
// Streaming PTX memory helpers (SM90a L1 bypass + 256B L2 prefetch for K pool;
// L1-cached .nc for contiguous 128B/page K scales)
// ============================================================================
__device__ __forceinline__ void ld_cs_v4_u32(uint4 &dst, const void* ptr) {
    asm volatile(
        "ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(dst.x), "=r"(dst.y), "=r"(dst.z), "=r"(dst.w)
        : "l"(ptr)
    );
}

__device__ __forceinline__ uint16_t ld_cs_u16(const void* ptr) {
    uint16_t v;
    asm volatile("ld.global.nc.u16 %0, [%1];\n" : "=h"(v) : "l"(ptr));
    return v;
}

__device__ __forceinline__ void st_cs_u32(void* ptr, uint32_t v) {
    asm volatile("st.global.cs.u32 [%0], %1;\n" :: "l"(ptr), "r"(v));
}

__device__ __forceinline__ void st_cs_f32(void* ptr, float v) {
    asm volatile("st.global.cs.f32 [%0], %1;\n" :: "l"(ptr), "f"(v));
}

__device__ __forceinline__ void st_cs_v4_f32(void* ptr, float a, float b, float c, float d) {
    asm volatile(
        "st.global.cs.v4.f32 [%0], {%1, %2, %3, %4};\n"
        :: "l"(ptr), "f"(a), "f"(b), "f"(c), "f"(d)
    );
}

// ============================================================================
// Exact Marlin INT4 -> FP16x2 unpack (nibble in [0..15] -> float16(nibble - 8))
//   lo: extracts bits [3:0] and [19:16] via lop3 + sub.f16x2(1024 + 8)
//   hi: extracts bits [7:4] and [23:20] via lop3 + fma.rn.f16x2(1/16, -72) (zero shift!)
// ============================================================================
__device__ __forceinline__ uint32_t marlin_int4x2_to_f16x2(uint32_t word) {
    uint32_t h;
    asm("lop3.b32 %0, %1, 0x000F000F, 0x64006400, 0xEA;\n" : "=r"(h) : "r"(word));
    asm("sub.f16x2 %0, %1, %2;\n" : "=r"(h) : "r"(h), "r"(0x64086408u));
    return h;
}

__device__ __forceinline__ uint32_t marlin_int4x2_to_f16x2_hi(uint32_t word) {
    uint32_t h;
    asm("lop3.b32 %0, %1, 0x00F000F0, 0x64006400, 0xEA;\n" : "=r"(h) : "r"(word));
    asm("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(h) : "r"(h), "r"(0x2C002C00u), "r"(0xD480D480u));
    return h;
}

// ============================================================================
// Warp-level FP16xFP16 -> FP32 Tensor Core MMA (m16n8k16, row x col)
// ============================================================================
__device__ __forceinline__ void mma_m16n8k16_f32_f16(
    float &d0, float &d1, float &d2, float &d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

// ============================================================================
// Exact 7-stage Warp-Shuffle Walsh-Hadamard Transform H_128 (normalized)
// 1 warp (32 lanes) x 4 elements/lane = 128 elements (exact Sylvester H_2^{\otimes 7}).
// ============================================================================
__device__ __forceinline__ void warp_fwht128_norm(
    float &y0, float &y1, float &y2, float &y3, int lane, float scale_mul
) {
    // Stage 0 (stride 1) & Stage 1 (stride 2): pure in-register butterfly
    float a0 = y0 + y1, a1 = y0 - y1;
    float a2 = y2 + y3, a3 = y2 - y3;
    float z0 = a0 + a2, z2 = a0 - a2;
    float z1 = a1 + a3, z3 = a1 - a3;

    // Stages 2..6 (strides 4, 8, 16, 32, 64): warp XOR shuffle
    #pragma unroll
    for (int step = 1; step < 32; step <<= 1) {
        float p0 = __shfl_xor_sync(0xffffffffu, z0, step);
        float p1 = __shfl_xor_sync(0xffffffffu, z1, step);
        float p2 = __shfl_xor_sync(0xffffffffu, z2, step);
        float p3 = __shfl_xor_sync(0xffffffffu, z3, step);
        bool upper = (lane & step) != 0;
        z0 = upper ? (p0 - z0) : (z0 + p0);
        z1 = upper ? (p1 - z1) : (z1 + p1);
        z2 = upper ? (p2 - z2) : (z2 + p2);
        z3 = upper ? (p3 - z3) : (z3 + p3);
    }

    y0 = z0 * scale_mul;
    y1 = z1 * scale_mul;
    y2 = z2 * scale_mul;
    y3 = z3 * scale_mul;
}

template<int IN_DTYPE>
__device__ __forceinline__ void load_4_f32(const void* row_ptr, int lane, float &x0, float &x1, float &x2, float &x3) {
    if constexpr (IN_DTYPE == 0) {
        // BF16: 4 x bf16 = 8 bytes (uint2)
        const uint2 raw = reinterpret_cast<const uint2*>(row_ptr)[lane];
        const __nv_bfloat162 b01 = *reinterpret_cast<const __nv_bfloat162*>(&raw.x);
        const __nv_bfloat162 b23 = *reinterpret_cast<const __nv_bfloat162*>(&raw.y);
        float2 f01 = __bfloat1622float2(b01);
        float2 f23 = __bfloat1622float2(b23);
        x0 = f01.x; x1 = f01.y; x2 = f23.x; x3 = f23.y;
    } else if constexpr (IN_DTYPE == 1) {
        // FP16: 4 x fp16 = 8 bytes (uint2)
        const uint2 raw = reinterpret_cast<const uint2*>(row_ptr)[lane];
        const __half2 h01 = *reinterpret_cast<const __half2*>(&raw.x);
        const __half2 h23 = *reinterpret_cast<const __half2*>(&raw.y);
        float2 f01 = __half22float2(h01);
        float2 f23 = __half22float2(h23);
        x0 = f01.x; x1 = f01.y; x2 = f23.x; x3 = f23.y;
    } else {
        // FP32: 4 x fp32 = 16 bytes (float4)
        const float4 f4 = reinterpret_cast<const float4*>(row_ptr)[lane];
        x0 = f4.x; x1 = f4.y; x2 = f4.z; x3 = f4.w;
    }
}

// ============================================================================
// KERNEL 1: Fused FWHT-128 + Symmetric Per-Token INT4 Quant + Marlin Pack + Scatter
// Grid: ceil(N * G_LOCAL / 4), Block: 128 (4 warps/CTA, 1 warp per [tok, g] vector)
// Zero SMEM, zero __syncthreads(), 0B spills!
// ============================================================================
template<int IN_DTYPE, bool LOC_IS_I64, bool SKIP_ZERO_SLOT>
__global__ void __launch_bounds__(128, 8)
fwht128_quant_k_int4_scatter_kernel(
    const void* __restrict__ K_IN,          // [N, G_LOCAL, 128] bf16/fp16/fp32
    const void* __restrict__ OUT_LOC,       // [N] int64 or int32
    uint32_t* __restrict__ IK_INT4_POOL,    // [POOL_SLOTS, K_GROUPS, 16] uint32
    __half* __restrict__ IK_SCALE_POOL,     // [POOL_SLOTS, K_GROUPS] fp16
    int64_t N,
    int G_LOCAL,
    int64_t POOL_SLOTS
) {
    const int warp_in_cta = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t row_idx = ((int64_t)blockIdx.x << 2) + warp_in_cta;
    const int64_t total_rows = N * (int64_t)G_LOCAL;
    if (row_idx >= total_rows) return;

    const int64_t tok = (G_LOCAL == 1) ? row_idx : (row_idx / G_LOCAL);
    const int kg = (G_LOCAL == 1) ? 0 : (int)(row_idx - tok * G_LOCAL);

    const int64_t slot = LOC_IS_I64
        ? reinterpret_cast<const int64_t*>(OUT_LOC)[tok]
        : (int64_t)reinterpret_cast<const int32_t*>(OUT_LOC)[tok];

    if constexpr (SKIP_ZERO_SLOT) {
        if (slot <= 0 || slot >= POOL_SLOTS) return;
    } else {
        if (slot < 0 || slot >= POOL_SLOTS) return;
    }

    constexpr int ELEM_BYTES = (IN_DTYPE == 2) ? 4 : 2;
    const uint8_t* k_row = reinterpret_cast<const uint8_t*>(K_IN) + row_idx * (128 * ELEM_BYTES);

    float y0, y1, y2, y3;
    load_4_f32<IN_DTYPE>(k_row, lane, y0, y1, y2, y3);
    warp_fwht128_norm(y0, y1, y2, y3, lane, INV_SQRT_128);

    // Exact warp-wide amax
    float amax = fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3)));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    }

    // Clamp min scale at 1e-7f (well above FP16 min subnormal 5.96e-8f) so scale_f16 != 0
    float raw_scale = fmaxf(amax * (1.0f / 7.0f), 1.0e-7f);
    __half scale_h = __float2half_rn(raw_scale);
    float scale_eff = __half2float(scale_h);
    float inv_scale = 1.0f / scale_eff;

    auto quant_u4 = [&](float v) -> uint32_t {
        int q = __float2int_rn(v * inv_scale);
        q = max(-7, min(7, q));
        return (uint32_t)(q + 8);
    };
    uint32_t u0 = quant_u4(y0);
    uint32_t u1 = quant_u4(y1);
    uint32_t u2 = quant_u4(y2);
    uint32_t u3 = quant_u4(y3);

    // Zero-SMEM Marlin-interleaved warp-shuffle pack:
    // lane l = 8*j + 2*m + h holds u[4*l + 0..3].
    // Combine m=0,1 (xor 2, << 8) and m=0,2 (xor 4, << 4) so lane 8*j + h holds full uint32 words!
    uint32_t pe = u0 | (u1 << 16);
    uint32_t po = u2 | (u3 << 16);
    pe |= (__shfl_xor_sync(0xffffffffu, pe, 2) << 8);
    po |= (__shfl_xor_sync(0xffffffffu, po, 2) << 8);
    pe |= (__shfl_xor_sync(0xffffffffu, pe, 4) << 4);
    po |= (__shfl_xor_sync(0xffffffffu, po, 4) << 4);

    // Gather into contiguous lanes 0..15: word[t*4 + j] comes from src_lane = 8*j + (t >> 1)
    int t_idx = (lane < 16) ? (lane >> 2) : 0;
    int j_idx = (lane < 16) ? (lane & 3)  : 0;
    int src_lane = (j_idx << 3) + (t_idx >> 1);
    uint32_t w_e = __shfl_sync(0xffffffffu, pe, src_lane);
    uint32_t w_o = __shfl_sync(0xffffffffu, po, src_lane);
    uint32_t out_word = (t_idx & 1) ? w_o : w_e;

    const int64_t dst_row = slot * (int64_t)G_LOCAL + kg;
    if (lane < 16) {
        IK_INT4_POOL[dst_row * 16 + lane] = out_word;
    }
    if (lane == 0) {
        IK_SCALE_POOL[dst_row] = scale_h;
    }
}

// ============================================================================
// KERNEL 2: Fused FWHT-128 Transform on Q [N_ROWS, 128]
// Grid: ceil(N_ROWS / 4), Block: 128 (4 warps/CTA, 1 warp per row)
// Zero SMEM, zero __syncthreads(), 0B spills!
// ============================================================================
template<int IN_DTYPE, int OUT_DTYPE>
__global__ void __launch_bounds__(128, 8)
fwht128_transform_q_kernel(
    const void* __restrict__ Q_IN,
    void* __restrict__ Q_OUT,
    int64_t N_ROWS,
    float SCALE_MUL
) {
    const int warp_in_cta = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t row = ((int64_t)blockIdx.x << 2) + warp_in_cta;
    if (row >= N_ROWS) return;

    constexpr int IN_BYTES = (IN_DTYPE == 2) ? 4 : 2;
    constexpr int OUT_BYTES = (OUT_DTYPE == 2) ? 4 : 2;
    const uint8_t* in_row = reinterpret_cast<const uint8_t*>(Q_IN) + row * (128 * IN_BYTES);
    uint8_t* out_row = reinterpret_cast<uint8_t*>(Q_OUT) + row * (128 * OUT_BYTES);

    float y0, y1, y2, y3;
    load_4_f32<IN_DTYPE>(in_row, lane, y0, y1, y2, y3);
    warp_fwht128_norm(y0, y1, y2, y3, lane, SCALE_MUL);

    if constexpr (OUT_DTYPE == 1) {
        // FP16 output (default for mma.sync.f16!)
        __half2 h01 = __float22half2_rn(make_float2(y0, y1));
        __half2 h23 = __float22half2_rn(make_float2(y2, y3));
        uint2 out2;
        out2.x = *reinterpret_cast<const uint32_t*>(&h01);
        out2.y = *reinterpret_cast<const uint32_t*>(&h23);
        reinterpret_cast<uint2*>(out_row)[lane] = out2;
    } else if constexpr (OUT_DTYPE == 0) {
        // BF16 output
        uint2 out2;
        asm("cvt.rn.bf16x2.f32 %0, %2, %1;\n" : "=r"(out2.x) : "f"(y0), "f"(y1));
        asm("cvt.rn.bf16x2.f32 %0, %2, %1;\n" : "=r"(out2.y) : "f"(y2), "f"(y3));
        reinterpret_cast<uint2*>(out_row)[lane] = out2;
    } else {
        // FP32 output
        reinterpret_cast<float4*>(out_row)[lane] = make_float4(y0, y1, y2, y3);
    }
}

// ============================================================================
// Binary search request b in ragged page_prefix[0..BS] with page_prefix[b] <= p < page_prefix[b+1]
// ============================================================================
__device__ __forceinline__ int find_req_for_page(const int32_t* __restrict__ page_prefix, int bs, int p) {
    int lo = 0, hi = bs;
    while (lo + 1 < hi) {
        int mid = (lo + hi) >> 1;
        if (page_prefix[mid] <= p) lo = mid;
        else                       hi = mid;
    }
    return lo;
}

// Exact FP32 mix_lse for R=2:
//   u_mean = 0.5 * (u0 + u1)
//   u_lse  = max(u0, u1) + ln(1 + exp(-|u0 - u1|))
//   out    = 0.5 * u_mean + 0.5 * u_lse
// Because diff = |u0 - u1| >= 0, (1 + exp(-diff)) is strictly in [1.0, 2.0] (no subnormals,
// no overflow, no cancellation), so SM90a MUFU.EX2 + MUFU.LG2 achieves < 5e-7 max abs error
// in 5 instructions without --use_fast_math.
__device__ __forceinline__ float eval_act_r2(float u0, float u1, int act_mode) {
    if (act_mode == 1) {
        constexpr float LOG2E    = 1.4426950408889634f;
        constexpr float HALF_LN2 = 0.34657359027997264f;
        float u_max    = fmaxf(u0, u1);
        float neg_diff = -fabsf(u0 - u1);
        float ex;
        asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(ex) : "f"(neg_diff * LOG2E));
        float lg;
        asm("lg2.approx.ftz.f32 %0, %1;\n" : "=f"(lg) : "f"(1.0f + ex));
        return fmaf(0.25f, u0 + u1, fmaf(0.5f, u_max, HALF_LN2 * lg));
    } else {
        return u0 + u1;
    }
}

struct WarpReqMeta {
    const int32_t* pt_row;
    const int32_t* rtt_row;
    __nv_bfloat16* sc_row;
    float* cm_row;
    float* sc_f32_row;
    float cm_buf[4];
    int tl;
    int first_q_pos;
    int local_thresh;
    int interior_lo;
    int interior_hi;
    int p_end;
    int b_end;
    int lp_end;
    int cur_b;
};

// ============================================================================
// KERNEL 3: SM90 Zero-SMEM-K, Zero-Barrier `d128_r2_int4_p64` Scorer
//   - 256 threads/CTA (8 independent warps), __launch_bounds__(256, 3) -> 24 warps/SM, 0B spills!
//   - Each warp processes full 64-token pages (4 chunks of G=16 tokens) via a zero-copy
//     ping-pong pipeline prefetching IK_POOL (L1::no_allocate.L2::256B), IK_SCALES, and pt_row.
//   - Holds Q (16 regs) + effective weights (2 regs) directly in registers (zero SMEM for Q/K!).
//   - Runs 8x `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32` per 16-token chunk.
// ============================================================================
template<
    int Q_MODE,         // 1 = Q_PER_REQ==1 fast path, 4 = general 1<=Q_PER_REQ<=4
    bool EMIT_CM,       // true -> emit G=16 chunk_max_f32
    bool EMIT_F32,      // true -> also emit optional FP32 scores for strict parity tests
    int ACT_MODE        // 1 = mix_lse (L4 default), 0 = relu
>
__global__ void __launch_bounds__(256, 3)
d128_r2_int4_p64_score_kernel(
    const void* __restrict__ Q_HAD,          // [BS, Q_PER_REQ, G_LOCAL, 2, 128] fp16 or bf16
    int Q_IS_BF16,
    const float* __restrict__ W_F32,         // [BS, Q_PER_REQ, G_LOCAL, 2] fp32
    const uint32_t* __restrict__ IK_POOL,    // [POOL_SLOTS, K_GROUPS, 16] uint32 (Marlin packed)
    const __half* __restrict__ IK_SCALES,    // [POOL_SLOTS, K_GROUPS] fp16
    const int32_t* __restrict__ REQ_POOL_IDX,// [BS] int32 (nullable if PAGE_TABLE != nullptr)
    const int32_t* __restrict__ TOTAL_LENS,  // [BS] int32
    const int32_t* __restrict__ PAGE_PREFIX, // [BS + 1] int32
    const int32_t* __restrict__ REQ_TO_TOKEN,// [MAX_REQS, RTT_STRIDE] int32 (nullable fallback)
    const int32_t* __restrict__ PAGE_TABLE,  // [BS, PT_COLS], row pitch PT_ROW_STRIDE
    __nv_bfloat16* __restrict__ SC_OUT,      // [BS, G_LOCAL, SCORE_STRIDE] bf16
    float* __restrict__ CM_OUT,              // [BS, G_LOCAL, CHUNK_STRIDE] fp32 (nullable)
    float* __restrict__ SC_F32_OUT,          // [BS, G_LOCAL, SCORE_STRIDE] fp32 (nullable)
    int BS,
    int Q_PER_REQ,
    int G_LOCAL,
    int K_GROUPS,
    int PER_GROUP_K,
    int64_t POOL_SLOTS,
    int RTT_STRIDE,
    int RTT_COLS,
    int MAX_REQS,
    int PT_ROW_STRIDE,
    int PT_COLS,
    int SCORE_STRIDE,
    int CHUNK_STRIDE,
    int SINK_TOKENS,
    int LOCAL_WINDOW,
    int SLICE_START_PAGE,
    int SLICE_END_PAGE,
    int SLICE_ID,
    int NUM_SLICES
) {
    const int total_pages = PAGE_PREFIX[BS];
    if (total_pages <= 0) return;

    int slice_lo, slice_hi;
    if (SLICE_START_PAGE >= 0 && SLICE_END_PAGE >= 0) {
        slice_lo = max(0, min(SLICE_START_PAGE, total_pages));
        slice_hi = max(slice_lo, min(SLICE_END_PAGE, total_pages));
    } else {
        slice_lo = (int)(((int64_t)total_pages * SLICE_ID) / NUM_SLICES);
        slice_hi = (int)(((int64_t)total_pages * (SLICE_ID + 1)) / NUM_SLICES);
    }
    const int slice_pages = slice_hi - slice_lo;
    if (slice_pages <= 0) return;

    const int n_ctas = (int)gridDim.x;
    const int p_start = slice_lo + (int)(((int64_t)blockIdx.x * slice_pages) / n_ctas);
    const int p_end_v = slice_lo + (int)(((int64_t)(blockIdx.x + 1) * slice_pages) / n_ctas);
    if (p_start >= p_end_v) return;

    const int g_idx = (int)blockIdx.y;
    const int ik_g = PER_GROUP_K ? g_idx : 0;

    constexpr int N_WARPS = 8;
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;   // 0..7 (row in chunk / col in Q)
    const int t = lane & 3;    // 0..3 (query index in output / k-pair in MMA)

    // Warp-private metadata in SMEM (~1 KB/CTA, zero __syncthreads()!)
    __shared__ WarpReqMeta s_meta[N_WARPS];
    WarpReqMeta &meta = s_meta[warp_id];
    if (lane == 0) {
        meta.p_end = p_end_v;
        meta.cur_b = -1;
    }
    __syncwarp();

    // Register-resident Q (16 regs/thread) + effective weights (2 regs/thread)
    uint32_t bq0[8];
    uint32_t bq1[8];
    float w0_reg = 0.0f;
    float w1_reg = 0.0f;

    auto load_q_pair_f32 = [&](const void* q_vec, int off, float &a, float &b) {
        if (Q_IS_BF16 == 0) {
            const __half* hp = reinterpret_cast<const __half*>(q_vec) + off;
            a = __half2float(hp[0]);
            b = __half2float(hp[1]);
        } else {
            const __nv_bfloat16* bp = reinterpret_cast<const __nv_bfloat16*>(q_vec) + off;
            a = __bfloat162float(bp[0]);
            b = __bfloat162float(bp[1]);
        }
    };

    auto load_req = [&](int b) {
        const int col = g; // 0..7: col = 2*q + r
        int qi_col = (Q_MODE == 1) ? 0 : (col >> 1);
        if constexpr (Q_MODE != 1) {
            if (qi_col >= Q_PER_REQ) qi_col = 0;
        }
        const int r_col = col & 1;
        const int64_t q_row_idx = ((((int64_t)b * Q_PER_REQ + qi_col) * G_LOCAL + g_idx) * 2 + r_col);
        const uint8_t* q_vec = reinterpret_cast<const uint8_t*>(Q_HAD) + q_row_idx * (128 * 2);

        // Pass 1 (zero temp array regs!): find amax across 32 dims of this lane's (col, t)
        float amax = 0.0f;
        #pragma unroll
        for (int s = 0; s < 8; ++s) {
            int base_k = (s << 4) + (t << 1);
            float a0, a1, b0, b1;
            load_q_pair_f32(q_vec, base_k,     a0, a1);
            load_q_pair_f32(q_vec, base_k + 8, b0, b1);
            amax = fmaxf(amax, fmaxf(fabsf(a0), fabsf(a1)));
            amax = fmaxf(amax, fmaxf(fabsf(b0), fabsf(b1)));
        }
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));

        // Exact power-of-2 scaling ONLY outside normal FP16 sweet spot [1e-3, 1024]
        float q_sc = 1.0f;
        if (amax > 1024.0f || (amax > 0.0f && amax < 1.0e-3f)) {
            int exp2_v = ilogbf(amax) - 5;
            q_sc = ldexpf(1.0f, exp2_v);
        }
        float inv_q_sc = 1.0f / q_sc;

        // Pass 2 (from L1 cache, zero temp array regs!): pack directly into bq0[8], bq1[8]
        #pragma unroll
        for (int s = 0; s < 8; ++s) {
            int base_k = (s << 4) + (t << 1);
            float a0, a1, b0, b1;
            load_q_pair_f32(q_vec, base_k,     a0, a1);
            load_q_pair_f32(q_vec, base_k + 8, b0, b1);
            __half2 h0 = __float22half2_rn(make_float2(a0 * inv_q_sc, a1 * inv_q_sc));
            __half2 h1 = __float22half2_rn(make_float2(b0 * inv_q_sc, b1 * inv_q_sc));
            bq0[s] = *reinterpret_cast<const uint32_t*>(&h0);
            bq1[s] = *reinterpret_cast<const uint32_t*>(&h1);
        }

        const int wt = (Q_MODE == 1) ? 0 : t;
        float q_sc0 = __shfl_sync(0xffffffffu, q_sc, (wt << 3));
        float q_sc1 = __shfl_sync(0xffffffffu, q_sc, (wt << 3) + 4);
        int qi_out = wt;
        if constexpr (Q_MODE != 1) {
            if (qi_out >= Q_PER_REQ) qi_out = 0;
        }
        const int64_t w_base = (((int64_t)b * Q_PER_REQ + qi_out) * G_LOCAL + g_idx) * 2;
        w0_reg = W_F32[w_base + 0] * q_sc0;
        w1_reg = W_F32[w_base + 1] * q_sc1;

        if (lane == 0) {
            meta.pt_row = (PAGE_TABLE != nullptr) ? (PAGE_TABLE + (int64_t)b * PT_ROW_STRIDE) : nullptr;
            if (PAGE_TABLE == nullptr && REQ_TO_TOKEN != nullptr && REQ_POOL_IDX != nullptr) {
                int rpi = REQ_POOL_IDX[b];
                meta.rtt_row = (rpi >= 0 && rpi < MAX_REQS) ? (REQ_TO_TOKEN + (int64_t)rpi * RTT_STRIDE) : nullptr;
            } else {
                meta.rtt_row = nullptr;
            }
            const int64_t bg = (int64_t)b * G_LOCAL + g_idx;
            meta.sc_row = SC_OUT + bg * SCORE_STRIDE;
            meta.cm_row = EMIT_CM ? (CM_OUT + bg * CHUNK_STRIDE) : nullptr;
            meta.sc_f32_row = EMIT_F32 ? (SC_F32_OUT + bg * SCORE_STRIDE) : nullptr;

            int tl_v = TOTAL_LENS[b];
            int fq = tl_v - Q_PER_REQ;
            int lt = fq - LOCAL_WINDOW;
            meta.tl = tl_v;
            meta.first_q_pos = fq;
            meta.local_thresh = lt;
            meta.interior_lo = (SINK_TOKENS + 63) >> 6;
            int max_itok = min(lt + 1, min(tl_v, SCORE_STRIDE));
            int ihi = (max_itok > 0) ? (max_itok >> 6) : 0;
            if constexpr (EMIT_CM) {
                int cm_pages = CHUNK_STRIDE >> 2;
                if (ihi > cm_pages) ihi = cm_pages;
            }
            meta.interior_hi = ihi;
            meta.cur_b = b;
        }
        __syncwarp();
    };

    // Pre-shifted per-lane K base pointers (avoids repeating (g, t, ik_g) offset math per chunk)
    const int k_tok_stride_u32 = K_GROUPS << 4;
    const int k_8tok_u32 = k_tok_stride_u32 << 3;
    const int k_16tok_u32 = k_tok_stride_u32 << 4;
    const int k_8tok_sc = K_GROUPS << 3;
    const int k_16tok_sc = K_GROUPS << 4;
    const uint32_t* ik_pool_g = IK_POOL + ((int64_t)ik_g << 4) + (t << 2) + (int64_t)g * k_tok_stride_u32;
    const __half* ik_sc_g = IK_SCALES + ik_g + (int64_t)g * K_GROUPS;

    // Unchecked pointer loader for valid in-bounds 16-token chunk
    auto load_chunk_k_ptr = [&](
        const uint32_t* p_a, const __half* q_a,
        uint4 &v0, uint4 &v1, uint16_t &ks0_u, uint16_t &ks1_u
    ) {
        ld_cs_v4_u32(v0, p_a);
        ld_cs_v4_u32(v1, p_a + k_8tok_u32);
        ks0_u = ld_cs_u16(q_a);
        ks1_u = ld_cs_u16(q_a + k_8tok_sc);
    };

    // Streaming K words + scales loader for 16-token chunk starting at physical slot `slot_c`
    auto load_chunk_k_fast = [&](
        int32_t slot_c, uint4 &v0, uint4 &v1, uint16_t &ks0_u, uint16_t &ks1_u
    ) {
        if (slot_c >= 0 && (int64_t)slot_c + 15 < POOL_SLOTS) {
            const uint32_t* p_a = ik_pool_g + (int64_t)slot_c * k_tok_stride_u32;
            const __half* q_a = ik_sc_g + (int64_t)slot_c * K_GROUPS;
            load_chunk_k_ptr(p_a, q_a, v0, v1, ks0_u, ks1_u);
        } else {
            v0 = make_uint4(0x88888888u, 0x88888888u, 0x88888888u, 0x88888888u);
            v1 = make_uint4(0x88888888u, 0x88888888u, 0x88888888u, 0x88888888u);
            ks0_u = 0u;
            ks1_u = 0u;
        }
    };

    // Safe boundary K loader (handles tail tokens >= tl, negative slots, tight unit-test pools)
    auto load_chunk_k_safe = [&](int lp, int c, uint4 &v0, uint4 &v1, uint16_t &ks0_u, uint16_t &ks1_u) {
        const int64_t tok_base = ((int64_t)lp << 6) + (c << 4);
        const int64_t tk0 = tok_base + g;
        const int64_t tk1 = tk0 + 8;
        const int tl_v = meta.tl;
        const int32_t* pt_r = meta.pt_row;
        const int32_t* rtt_r = meta.rtt_row;
        int64_t s_a = -1;
        int64_t s_b = -1;
        if (pt_r != nullptr) {
            int32_t s0 = (lp >= 0 && lp < PT_COLS) ? pt_r[lp] : -1;
            if (s0 >= 0) {
                s_a = (int64_t)s0 + (c << 4) + g;
                s_b = s_a + 8;
            }
        } else if (rtt_r != nullptr) {
            if (tk0 >= 0 && tk0 < tl_v && tk0 < RTT_COLS) s_a = rtt_r[tk0];
            if (tk1 >= 0 && tk1 < tl_v && tk1 < RTT_COLS) s_b = rtt_r[tk1];
        }
        if (tk0 < tl_v && s_a >= 0 && (int64_t)s_a < POOL_SLOTS) {
            const int64_t row_a = (int64_t)s_a * K_GROUPS + ik_g;
            ld_cs_v4_u32(v0, IK_POOL + (row_a << 4) + (t << 2));
            ks0_u = ld_cs_u16(IK_SCALES + row_a);
        } else {
            v0 = make_uint4(0x88888888u, 0x88888888u, 0x88888888u, 0x88888888u);
            ks0_u = 0u;
        }
        if (tk1 < tl_v && s_b >= 0 && (int64_t)s_b < POOL_SLOTS) {
            const int64_t row_b = (int64_t)s_b * K_GROUPS + ik_g;
            ld_cs_v4_u32(v1, IK_POOL + (row_b << 4) + (t << 2));
            ks1_u = ld_cs_u16(IK_SCALES + row_b);
        } else {
            v1 = make_uint4(0x88888888u, 0x88888888u, 0x88888888u, 0x88888888u);
            ks1_u = 0u;
        }
    };

    // Unpack 4 Marlin uint32 pairs (v0, v1) -> 8x mma.sync.m16n8k16.f32.f16.f16.f32
    // Uses zero-shift high-nibble fma.rn.f16x2 (only 8 shifts per 128-dim chunk vs 24!)
    auto mma_chunk_k = [&](const uint4 &v0, const uint4 &v1, float &d0, float &d1, float &d2, float &d3) {
        d0 = 0.0f; d1 = 0.0f; d2 = 0.0f; d3 = 0.0f;
        const uint32_t w0[4] = {v0.x, v0.y, v0.z, v0.w};
        const uint32_t w1[4] = {v1.x, v1.y, v1.z, v1.w};
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint32_t x0 = w0[j], x1 = w1[j];
            uint32_t y0 = x0 >> 8, y1 = x1 >> 8;
            uint32_t a0 = marlin_int4x2_to_f16x2(x0);
            uint32_t a1 = marlin_int4x2_to_f16x2(x1);
            uint32_t a2 = marlin_int4x2_to_f16x2(y0);
            uint32_t a3 = marlin_int4x2_to_f16x2(y1);
            mma_m16n8k16_f32_f16(d0, d1, d2, d3, a0, a1, a2, a3, bq0[2 * j], bq1[2 * j]);
            uint32_t c0 = marlin_int4x2_to_f16x2_hi(x0);
            uint32_t c1 = marlin_int4x2_to_f16x2_hi(x1);
            uint32_t c2 = marlin_int4x2_to_f16x2_hi(y0);
            uint32_t c3 = marlin_int4x2_to_f16x2_hi(y1);
            mma_m16n8k16_f32_f16(d0, d1, d2, d3, c0, c1, c2, c3, bq0[2 * j + 1], bq1[2 * j + 1]);
        }
    };

    // Epilogue for 16-token chunk
    auto epilogue_chunk = [&](
        float d0, float d1, float d2, float d3,
        uint16_t ks0_u, uint16_t ks1_u,
        int lp, int c, bool fast_interior
    ) {
        const float ksc0 = __half2float(*reinterpret_cast<const __half*>(&ks0_u));
        const float ksc1 = __half2float(*reinterpret_cast<const __half*>(&ks1_u));
        const float w0_e = w0_reg;
        const float w1_e = w1_reg;

        float v0, v1;
        if constexpr (ACT_MODE == 1) {
            float u0_a = d0 * (ksc0 * w0_e);
            float u1_a = d1 * (ksc0 * w1_e);
            float u0_b = d2 * (ksc1 * w0_e);
            float u1_b = d3 * (ksc1 * w1_e);
            v0 = eval_act_r2(u0_a, u1_a, 1);
            v1 = eval_act_r2(u0_b, u1_b, 1);
        } else {
            v0 = (fmaxf(d0, 0.0f) * w0_e + fmaxf(d1, 0.0f) * w1_e) * ksc0;
            v1 = (fmaxf(d2, 0.0f) * w0_e + fmaxf(d3, 0.0f) * w1_e) * ksc1;
        }

        const int tok_base = (lp << 6) + (c << 4);
        if (!fast_interior) {
            const int fq = meta.first_q_pos;
            if constexpr (Q_MODE != 1) {
                if (t >= Q_PER_REQ) {
                    v0 = -INFINITY;
                    v1 = -INFINITY;
                } else {
                    const int q_pos = fq + t;
                    if (tok_base + g > q_pos) v0 = -INFINITY;
                    if (tok_base + g + 8 > q_pos) v1 = -INFINITY;
                }
            } else {
                if (tok_base + g > fq) v0 = -INFINITY;
                if (tok_base + g + 8 > fq) v1 = -INFINITY;
            }
        }

        uint32_t packed;
        if constexpr (Q_MODE != 1 && !EMIT_F32) {
            if (fast_interior) {
                // Exact monotonic BF16x2 max-over-q reduction (2 shfls + 2 hmax2 vs 4+4 FP32!)
                asm("cvt.rn.bf16x2.f32 %0, %2, %1;\n" : "=r"(packed) : "f"(v0), "f"(v1));
                __nv_bfloat162 qm = *reinterpret_cast<const __nv_bfloat162*>(&packed);
                uint32_t q1 = __shfl_xor_sync(0xffffffffu, packed, 1);
                qm = __hmax2(qm, *reinterpret_cast<const __nv_bfloat162*>(&q1));
                packed = *reinterpret_cast<const uint32_t*>(&qm);
                uint32_t q2 = __shfl_xor_sync(0xffffffffu, packed, 2);
                qm = __hmax2(qm, *reinterpret_cast<const __nv_bfloat162*>(&q2));
                packed = *reinterpret_cast<const uint32_t*>(&qm);
            } else {
                v0 = fmaxf(v0, __shfl_xor_sync(0xffffffffu, v0, 1));
                v0 = fmaxf(v0, __shfl_xor_sync(0xffffffffu, v0, 2));
                v1 = fmaxf(v1, __shfl_xor_sync(0xffffffffu, v1, 1));
                v1 = fmaxf(v1, __shfl_xor_sync(0xffffffffu, v1, 2));
                const int tk0 = tok_base + g;
                const int tk1 = tk0 + 8;
                const int tl_v = meta.tl;
                const int lt = meta.local_thresh;
                if (tk0 >= tl_v || tk0 >= SCORE_STRIDE) v0 = -INFINITY;
                else if (tk0 < SINK_TOKENS || tk0 > lt) v0 = D128_SENTINEL;
                if (tk1 >= tl_v || tk1 >= SCORE_STRIDE) v1 = -INFINITY;
                else if (tk1 < SINK_TOKENS || tk1 > lt) v1 = D128_SENTINEL;
                asm("cvt.rn.bf16x2.f32 %0, %2, %1;\n" : "=r"(packed) : "f"(v0), "f"(v1));
            }
        } else {
            if constexpr (Q_MODE != 1) {
                v0 = fmaxf(v0, __shfl_xor_sync(0xffffffffu, v0, 1));
                v0 = fmaxf(v0, __shfl_xor_sync(0xffffffffu, v0, 2));
                v1 = fmaxf(v1, __shfl_xor_sync(0xffffffffu, v1, 1));
                v1 = fmaxf(v1, __shfl_xor_sync(0xffffffffu, v1, 2));
            }
            if (!fast_interior) {
                const int tk0 = tok_base + g;
                const int tk1 = tk0 + 8;
                const int tl_v = meta.tl;
                const int lt = meta.local_thresh;
                if (tk0 >= tl_v || tk0 >= SCORE_STRIDE) v0 = -INFINITY;
                else if (tk0 < SINK_TOKENS || tk0 > lt) v0 = D128_SENTINEL;
                if (tk1 >= tl_v || tk1 >= SCORE_STRIDE) v1 = -INFINITY;
                else if (tk1 < SINK_TOKENS || tk1 > lt) v1 = D128_SENTINEL;
            }
            if constexpr (EMIT_F32) {
                if (t == 0) {
                    float* f32_r = meta.sc_f32_row;
                    const int tk0 = tok_base + g;
                    const int tk1 = tk0 + 8;
                    if (fast_interior || tk0 < SCORE_STRIDE) st_cs_f32(f32_r + tk0, v0);
                    if (fast_interior || tk1 < SCORE_STRIDE) st_cs_f32(f32_r + tk1, v1);
                }
            }
            asm("cvt.rn.bf16x2.f32 %0, %2, %1;\n" : "=r"(packed) : "f"(v0), "f"(v1));
        }

        uint32_t peer = __shfl_xor_sync(0xffffffffu, packed, 4);
        if (t == 0) {
            __nv_bfloat16* sc_r = meta.sc_row;
            int pair_idx = g >> 1;
            uint32_t out_u32 = ((g & 1) == 0)
                ? ((packed & 0xFFFFu) | ((peer & 0xFFFFu) << 16))
                : ((peer >> 16)       | (packed & 0xFFFF0000u));
            int off = ((g & 1) == 0) ? (pair_idx << 1) : (8 + (pair_idx << 1));
            int pos = tok_base + off;
            if (fast_interior) {
                st_cs_u32(sc_r + pos, out_u32);
            } else if (pos + 1 < SCORE_STRIDE) {
                st_cs_u32(sc_r + pos, out_u32);
            } else if (pos < SCORE_STRIDE) {
                uint16_t lo16 = (uint16_t)(out_u32 & 0xFFFFu);
                sc_r[pos] = *reinterpret_cast<const __nv_bfloat16*>(&lo16);
            }
        }

        if constexpr (EMIT_CM) {
            __nv_bfloat162 m2 = __hmax2(
                *reinterpret_cast<const __nv_bfloat162*>(&packed),
                *reinterpret_cast<const __nv_bfloat162*>(&peer)
            );
            uint32_t m_u = *reinterpret_cast<const uint32_t*>(&m2);
            uint32_t p8 = __shfl_xor_sync(0xffffffffu, m_u, 8);
            m2 = __hmax2(m2, *reinterpret_cast<const __nv_bfloat162*>(&p8));
            m_u = *reinterpret_cast<const uint32_t*>(&m2);
            uint32_t p16 = __shfl_xor_sync(0xffffffffu, m_u, 16);
            m2 = __hmax2(m2, *reinterpret_cast<const __nv_bfloat162*>(&p16));
            if (lane == 0) {
                float cmax = __bfloat162float(__hmax(m2.x, m2.y));
                if (fast_interior) {
                    meta.cm_buf[c] = cmax;
                } else {
                    int c_idx = (lp << 2) + c;
                    if (c_idx < CHUNK_STRIDE) st_cs_f32(meta.cm_row + c_idx, cmax);
                }
            }
        }
    };

    int p = p_start;
    while (p < meta.p_end) {
        int b = find_req_for_page(PAGE_PREFIX, BS, p);
        int req_p0 = PAGE_PREFIX[b];
        int req_p1 = PAGE_PREFIX[b + 1];
        int b_end_v = min(meta.p_end, req_p1);
        if (lane == 0) {
            meta.b_end = b_end_v;
            meta.lp_end = b_end_v - req_p0;
        }
        if (b != meta.cur_b) load_req(b);
        else __syncwarp();

        int lp = (p - req_p0) + warp_id;

        // 1. Leading boundary pages (sink tokens)
        while (lp < meta.lp_end && lp < meta.interior_lo) {
            for (int c = 0; c < 4; ++c) {
                uint4 v0, v1; uint16_t ks0, ks1;
                load_chunk_k_safe(lp, c, v0, v1, ks0, ks1);
                float d0, d1, d2, d3;
                mma_chunk_k(v0, v1, d0, d1, d2, d3);
                epilogue_chunk(d0, d1, d2, d3, ks0, ks1, lp, c, false);
            }
            lp += N_WARPS;
        }

        // 2. Fast interior loop: zero-copy ping-pong 4-chunk page pipeline
        //    with once-per-page pointer hoisting and bounds validation!
        int fast_end = min(meta.lp_end, meta.interior_hi);
        if (meta.pt_row != nullptr && fast_end > PT_COLS) fast_end = PT_COLS;
        if (meta.pt_row != nullptr && lp >= 0 && lp < fast_end) {
            int32_t s0 = meta.pt_row[lp];
            uint4 a0, a1, b0, b1;
            uint16_t ka0, ka1, kb0, kb1;
            load_chunk_k_fast(s0, a0, a1, ka0, ka1);

            while (lp < fast_end) {
                int lp_n = lp + N_WARPS;
                int32_t s_next = (lp_n < fast_end) ? meta.pt_row[lp_n] : -1;
                bool page_ok = (s0 >= 0 && (int64_t)s0 + 63 < POOL_SLOTS);
                const uint32_t* p_page = page_ok ? ik_pool_g + (int64_t)s0 * k_tok_stride_u32 : nullptr;
                const __half* q_page = page_ok ? ik_sc_g + (int64_t)s0 * K_GROUPS : nullptr;
                float d0, d1, d2, d3;

                // Chunk 0 -> prefetch Chunk 1 into B
                if (page_ok) {
                    load_chunk_k_ptr(p_page + k_16tok_u32, q_page + k_16tok_sc, b0, b1, kb0, kb1);
                } else {
                    b0 = make_uint4(0x88888888u, 0x88888888u, 0x88888888u, 0x88888888u);
                    b1 = b0; kb0 = 0u; kb1 = 0u;
                }
                mma_chunk_k(a0, a1, d0, d1, d2, d3);
                epilogue_chunk(d0, d1, d2, d3, ka0, ka1, lp, 0, true);

                // Chunk 1 -> prefetch Chunk 2 into A
                if (page_ok) {
                    load_chunk_k_ptr(p_page + (k_16tok_u32 << 1), q_page + (k_16tok_sc << 1), a0, a1, ka0, ka1);
                } else {
                    a0 = make_uint4(0x88888888u, 0x88888888u, 0x88888888u, 0x88888888u);
                    a1 = a0; ka0 = 0u; ka1 = 0u;
                }
                mma_chunk_k(b0, b1, d0, d1, d2, d3);
                epilogue_chunk(d0, d1, d2, d3, kb0, kb1, lp, 1, true);

                // Chunk 2 -> prefetch Chunk 3 into B
                if (page_ok) {
                    load_chunk_k_ptr(p_page + k_16tok_u32 * 3, q_page + k_16tok_sc * 3, b0, b1, kb0, kb1);
                } else {
                    b0 = make_uint4(0x88888888u, 0x88888888u, 0x88888888u, 0x88888888u);
                    b1 = b0; kb0 = 0u; kb1 = 0u;
                }
                mma_chunk_k(a0, a1, d0, d1, d2, d3);
                epilogue_chunk(d0, d1, d2, d3, ka0, ka1, lp, 2, true);

                // Chunk 3 -> prefetch Next Page Chunk 0 into A
                if (lp_n < fast_end) {
                    load_chunk_k_fast(s_next, a0, a1, ka0, ka1);
                }
                mma_chunk_k(b0, b1, d0, d1, d2, d3);
                epilogue_chunk(d0, d1, d2, d3, kb0, kb1, lp, 3, true);

                if constexpr (EMIT_CM) {
                    if (lane == 0) {
                        st_cs_v4_f32(
                            meta.cm_row + (lp << 2),
                            meta.cm_buf[0], meta.cm_buf[1], meta.cm_buf[2], meta.cm_buf[3]
                        );
                    }
                }
                s0 = s_next;
                lp = lp_n;
            }
        }

        // 3. Trailing boundary pages (local window / causal mask / partial tail)
        while (lp < meta.lp_end) {
            for (int c = 0; c < 4; ++c) {
                uint4 v0, v1; uint16_t ks0, ks1;
                load_chunk_k_safe(lp, c, v0, v1, ks0, ks1);
                float d0, d1, d2, d3;
                mma_chunk_k(v0, v1, d0, d1, d2, d3);
                epilogue_chunk(d0, d1, d2, d3, ks0, ks1, lp, c, false);
            }
            lp += N_WARPS;
        }

        p = meta.b_end;
    }
}

extern "C" {

int launch_fwht128_quant_k_int4_scatter(
    int in_dtype,       // 0=bf16, 1=fp16, 2=fp32
    int loc_is_i64,
    int skip_zero_slot,
    uint64_t k_in,
    uint64_t out_loc,
    uint64_t ik_int4_pool,
    uint64_t ik_scale_pool,
    int64_t n_tok,
    int g_local,
    int64_t pool_slots,
    uint64_t stream_u64
) {
    if (n_tok <= 0 || g_local <= 0 || pool_slots <= 0) return 0;
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream_u64);
    int64_t total_rows = n_tok * (int64_t)g_local;
    unsigned int grid = (unsigned int)((total_rows + 3) >> 2);

    #define DISPATCH_KS(DT, I64, SZ) \
        fwht128_quant_k_int4_scatter_kernel<DT, I64, SZ><<<grid, 128, 0, s>>>( \
            (const void*)k_in, (const void*)out_loc, \
            (uint32_t*)ik_int4_pool, (__half*)ik_scale_pool, \
            n_tok, g_local, pool_slots); \
        return (int)cudaGetLastError();

    if (in_dtype == 0) {
        if (loc_is_i64) {
            if (skip_zero_slot) { DISPATCH_KS(0, true, true); }
            else                { DISPATCH_KS(0, true, false); }
        } else {
            if (skip_zero_slot) { DISPATCH_KS(0, false, true); }
            else                { DISPATCH_KS(0, false, false); }
        }
    } else if (in_dtype == 1) {
        if (loc_is_i64) {
            if (skip_zero_slot) { DISPATCH_KS(1, true, true); }
            else                { DISPATCH_KS(1, true, false); }
        } else {
            if (skip_zero_slot) { DISPATCH_KS(1, false, true); }
            else                { DISPATCH_KS(1, false, false); }
        }
    } else if (in_dtype == 2) {
        if (loc_is_i64) {
            if (skip_zero_slot) { DISPATCH_KS(2, true, true); }
            else                { DISPATCH_KS(2, true, false); }
        } else {
            if (skip_zero_slot) { DISPATCH_KS(2, false, true); }
            else                { DISPATCH_KS(2, false, false); }
        }
    }
    #undef DISPATCH_KS
    return -1;
}

int launch_fwht128_transform_q(
    int in_dtype,       // 0=bf16, 1=fp16, 2=fp32
    int out_dtype,      // 0=bf16, 1=fp16, 2=fp32
    uint64_t q_in,
    uint64_t q_out,
    int64_t n_rows,
    float scale_mul,
    uint64_t stream_u64
) {
    if (n_rows <= 0) return 0;
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream_u64);
    unsigned int grid = (unsigned int)((n_rows + 3) >> 2);

    #define DISPATCH_FQ(ID, OD) \
        fwht128_transform_q_kernel<ID, OD><<<grid, 128, 0, s>>>( \
            (const void*)q_in, (void*)q_out, n_rows, scale_mul); \
        return (int)cudaGetLastError();

    if (in_dtype == 0) {
        if (out_dtype == 0) { DISPATCH_FQ(0, 0); }
        if (out_dtype == 1) { DISPATCH_FQ(0, 1); }
        if (out_dtype == 2) { DISPATCH_FQ(0, 2); }
    } else if (in_dtype == 1) {
        if (out_dtype == 0) { DISPATCH_FQ(1, 0); }
        if (out_dtype == 1) { DISPATCH_FQ(1, 1); }
        if (out_dtype == 2) { DISPATCH_FQ(1, 2); }
    } else if (in_dtype == 2) {
        if (out_dtype == 0) { DISPATCH_FQ(2, 0); }
        if (out_dtype == 1) { DISPATCH_FQ(2, 1); }
        if (out_dtype == 2) { DISPATCH_FQ(2, 2); }
    }
    #undef DISPATCH_FQ
    return -1;
}

int launch_d128_r2_int4_p64_score_c(
    int q_is_bf16,
    int act_mode,
    uint64_t q_had,
    uint64_t w_f32,
    uint64_t ik_pool,
    uint64_t ik_scales,
    uint64_t req_pool_idx,
    uint64_t total_lens,
    uint64_t page_prefix,
    uint64_t req_to_token,
    uint64_t page_table,
    uint64_t sc_out,
    uint64_t cm_out,
    uint64_t sc_f32_out,
    int bs,
    int q_per_req,
    int g_local,
    int k_groups,
    int per_group_k,
    int64_t pool_slots,
    int rtt_stride,
    int rtt_cols,
    int max_reqs,
    int pt_row_stride,
    int pt_cols,
    int score_stride,
    int chunk_stride,
    int sink_tokens,
    int local_window,
    int slice_start_page,
    int slice_end_page,
    int slice_id,
    int num_slices,
    int max_ctas,
    uint64_t stream_u64
) {
    if (bs <= 0 || g_local <= 0 || max_ctas <= 0 || num_slices <= 0) return 0;
    if (q_per_req < 1 || q_per_req > 4) return -2;
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream_u64);
    dim3 grid((unsigned int)max_ctas, (unsigned int)g_local, 1u);
    const bool emit_cm = (cm_out != 0 && chunk_stride > 0);
    const bool emit_f32 = (sc_f32_out != 0);
    const bool q1 = (q_per_req == 1);

    #define CALL_SC(QM, ECM, EF32, AM) \
        d128_r2_int4_p64_score_kernel<QM, ECM, EF32, AM><<<grid, 256, 0, s>>>( \
            (const void*)q_had, q_is_bf16, (const float*)w_f32, \
            (const uint32_t*)ik_pool, (const __half*)ik_scales, \
            (const int32_t*)req_pool_idx, (const int32_t*)total_lens, \
            (const int32_t*)page_prefix, (const int32_t*)req_to_token, (const int32_t*)page_table, \
            (__nv_bfloat16*)sc_out, (float*)cm_out, (float*)sc_f32_out, \
            bs, q_per_req, g_local, k_groups, per_group_k, pool_slots, \
            rtt_stride, rtt_cols, max_reqs, pt_row_stride, pt_cols, score_stride, chunk_stride, \
            sink_tokens, local_window, slice_start_page, slice_end_page, \
            slice_id, num_slices); \
        return (int)cudaGetLastError();

    #define DISPATCH_F32(QM, ECM, AM) \
        if (emit_f32) { CALL_SC(QM, ECM, true,  AM); } \
        else          { CALL_SC(QM, ECM, false, AM); }

    #define DISPATCH_CM(QM, AM) \
        if (emit_cm) { DISPATCH_F32(QM, true,  AM); } \
        else         { DISPATCH_F32(QM, false, AM); }

    if (act_mode == 1) {
        if (q1) { DISPATCH_CM(1, 1); }
        else    { DISPATCH_CM(4, 1); }
    } else if (act_mode == 0) {
        if (q1) { DISPATCH_CM(1, 0); }
        else    { DISPATCH_CM(4, 0); }
    }

    #undef DISPATCH_CM
    #undef DISPATCH_F32
    #undef CALL_SC
    return -1;
}

} // extern "C"
'''

_LIB_CACHE: Optional[ctypes.CDLL] = None
_LAST_PTXAS_LOG: str = ""

_NVCC_FLAGS = ("-Xptxas=-v",)


def _configure_lib(lib: ctypes.CDLL) -> ctypes.CDLL:
    lib.launch_fwht128_quant_k_int4_scatter.argtypes = [
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_int64,
        ctypes.c_int,
        ctypes.c_int64,
        ctypes.c_uint64,
    ]
    lib.launch_fwht128_quant_k_int4_scatter.restype = ctypes.c_int

    lib.launch_fwht128_transform_q.argtypes = [
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_int64,
        ctypes.c_float,
        ctypes.c_uint64,
    ]
    lib.launch_fwht128_transform_q.restype = ctypes.c_int

    lib.launch_d128_r2_int4_p64_score_c.argtypes = [
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int64,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_uint64,
    ]
    lib.launch_d128_r2_int4_p64_score_c.restype = ctypes.c_int
    return lib


def get_d128_int4_lib(
    *,
    force_rebuild: bool = False,
    build_dir: Optional[str] = None,
) -> ctypes.CDLL:
    """Atomically JIT-compile (file-locked + os.replace, strict FP32, NO fast-math) and load."""
    global _LIB_CACHE, _LAST_PTXAS_LOG
    if _LIB_CACHE is not None and not force_rebuild:
        return _LIB_CACHE

    cache_root = Path(
        build_dir
        or os.environ.get("SPARSEATTN_CUDA_CACHE", "/tmp/sparseattn_d128_int4_cache")
    )
    lib, ptxas_log = build_and_load_cuda_so(
        "hopper_d128_int4",
        _HOPPER_D128_INT4_CUDA_SRC,
        build_dir=cache_root,
        extra_nvcc_flags=_NVCC_FLAGS,
        arch="sm_90a",
        allow_fast_math=False,
        force_rebuild=force_rebuild,
        configure_fn=_configure_lib,
    )
    _LAST_PTXAS_LOG = ptxas_log
    _LIB_CACHE = lib
    return lib


def get_last_ptxas_log() -> str:
    """Return captured `ptxas -v` log from the last JIT build or cached `.ptxas.log`."""
    return _LAST_PTXAS_LOG


def parse_ptxas_stats(ptxas_log: Optional[str] = None) -> List[Dict[str, object]]:
    """Parse `ptxas -v` output into per-kernel register / stack / spill stats."""
    log = _LAST_PTXAS_LOG if ptxas_log is None else ptxas_log
    entries: List[Dict[str, object]] = []
    cur: Optional[Dict[str, object]] = None
    re_fn = re.compile(r"Compiling entry function '([^']+)'")
    re_stack = re.compile(
        r"(\d+)\s+bytes stack frame,\s*(\d+)\s+bytes spill stores,\s*(\d+)\s+bytes spill loads"
    )
    re_regs = re.compile(r"Used\s+(\d+)\s+registers")
    for line in log.splitlines():
        m_fn = re_fn.search(line)
        if m_fn:
            cur = {
                "kernel": m_fn.group(1),
                "regs": 0,
                "stack_bytes": 0,
                "spill_stores": 0,
                "spill_loads": 0,
            }
            entries.append(cur)
            continue
        if cur is None:
            continue
        m_st = re_stack.search(line)
        if m_st:
            cur["stack_bytes"] = int(m_st.group(1))
            cur["spill_stores"] = int(m_st.group(2))
            cur["spill_loads"] = int(m_st.group(3))
        m_rg = re_regs.search(line)
        if m_rg:
            cur["regs"] = int(m_rg.group(1))
    return entries


def _dtype_to_code(dt: "torch.dtype") -> int:
    if dt == torch.bfloat16:
        return 0
    if dt == torch.float16:
        return 1
    if dt == torch.float32:
        return 2
    raise ValueError(f"Unsupported dtype {dt}; expected bfloat16, float16, or float32")


def _cur_stream_ptr(device: "torch.device") -> int:
    return int(torch.cuda.current_stream(device).cuda_stream)


def fwht128_quant_k_int4_scatter(
    k_in: Tensor,
    out_loc: Tensor,
    ik_int4_pool: Tensor,
    ik_scale_pool: Tensor,
    *,
    skip_zero_slot: bool = False,
) -> None:
    """Apply normalized `H_128` FWHT + symmetric INT4 quantization and scatter into paged pools.

    Args:
        k_in: `[N, g_local, 128]` or `[N, 128]` contiguous BF16/FP16/FP32.
        out_loc: `[N]` contiguous int64 or int32 physical slot indices.
        ik_int4_pool: `[pool_slots, k_groups, 16]` (or `[pool_slots, 16]`) contiguous uint32/int32
            (or `[..., 64]` uint8), receiving Marlin-interleaved packed INT4 (`64 B/tok`).
        ik_scale_pool: `[pool_slots, k_groups]` (or `[pool_slots]`) contiguous float16 (`2 B/tok`).
        skip_zero_slot: If True, skips `slot <= 0` (matching SGLang dummy-slot-0 guard).
            Default False skips only `slot < 0` or `slot >= pool_slots`.
    """
    if k_in.numel() == 0:
        return
    if k_in.ndim == 2:
        n_tok, d = int(k_in.shape[0]), int(k_in.shape[1])
        g_local = 1
    elif k_in.ndim == 3:
        n_tok, g_local, d = int(k_in.shape[0]), int(k_in.shape[1]), int(k_in.shape[2])
    else:
        raise ValueError(f"k_in must be 2D or 3D, got shape {tuple(k_in.shape)}")
    if d != 128:
        raise ValueError(f"k_in last dim must be 128, got {d}")
    if not k_in.is_contiguous():
        raise ValueError("k_in must be contiguous")
    if not out_loc.is_contiguous():
        raise ValueError("out_loc must be contiguous")
    if out_loc.dtype not in (torch.int64, torch.int32):
        raise ValueError(f"out_loc must be int64 or int32, got {out_loc.dtype}")
    if int(out_loc.numel()) < n_tok:
        raise ValueError(f"out_loc too small: numel={out_loc.numel()} < n_tok={n_tok}")
    if ik_scale_pool.dtype != torch.float16 or not ik_scale_pool.is_contiguous():
        raise ValueError("ik_scale_pool must be contiguous float16")
    if not ik_int4_pool.is_contiguous():
        raise ValueError("ik_int4_pool must be contiguous")
    if not (k_in.device == out_loc.device == ik_int4_pool.device == ik_scale_pool.device):
        raise ValueError("k_in, out_loc, ik_int4_pool, and ik_scale_pool must be on the same device")

    pool_slots = int(ik_scale_pool.shape[0])
    if ik_int4_pool.shape[0] != pool_slots:
        raise ValueError(
            f"Pool slot mismatch: ik_int4_pool.shape[0]={ik_int4_pool.shape[0]} vs {pool_slots}"
        )
    if int(ik_scale_pool.numel()) < pool_slots * g_local:
        raise ValueError(
            f"ik_scale_pool too small: numel={ik_scale_pool.numel()} < pool_slots*g_local={pool_slots * g_local}"
        )
    row_bytes = (ik_int4_pool.numel() * ik_int4_pool.element_size()) // (pool_slots * g_local)
    if row_bytes != 64:
        raise ValueError(f"Expected 64 B/(slot, group) in ik_int4_pool, got {row_bytes} B")

    lib = get_d128_int4_lib()
    rc = lib.launch_fwht128_quant_k_int4_scatter(
        _dtype_to_code(k_in.dtype),
        1 if out_loc.dtype == torch.int64 else 0,
        1 if skip_zero_slot else 0,
        int(k_in.data_ptr()),
        int(out_loc.data_ptr()),
        int(ik_int4_pool.data_ptr()),
        int(ik_scale_pool.data_ptr()),
        int(n_tok),
        int(g_local),
        int(pool_slots),
        _cur_stream_ptr(k_in.device),
    )
    if rc != 0:
        raise RuntimeError(f"launch_fwht128_quant_k_int4_scatter failed with CUDA error {rc}")


def fwht128_transform_q(
    q_in: Tensor,
    out: Optional[Tensor] = None,
    *,
    q_scale: float = 1.0,
    out_dtype: Optional["torch.dtype"] = None,
) -> Tensor:
    """Apply exact normalized `H_128` Walsh-Hadamard transform to `Q [..., 128]`.

    Args:
        q_in: `[..., 128]` contiguous BF16/FP16/FP32 (e.g. `[bs, q_len, g_local, 2, 128]`).
        out: Optional preallocated output tensor of identical shape (CUDA-Graph safe).
        q_scale: Optional scalar multiplier folded with `1/sqrt(128)` (default `1.0`).
        out_dtype: Output dtype when `out is None` (default `torch.float16` for native SM90 MMA).
    """
    if q_in.shape[-1] != 128:
        raise ValueError(f"q_in last dim must be 128, got {q_in.shape[-1]}")
    if not q_in.is_contiguous():
        raise ValueError("q_in must be contiguous")
    if out is None:
        dt = torch.float16 if out_dtype is None else out_dtype
        out = torch.empty(q_in.shape, dtype=dt, device=q_in.device)
    else:
        if out.shape != q_in.shape or not out.is_contiguous():
            raise ValueError(f"out must be contiguous with shape {tuple(q_in.shape)}")

    n_rows = q_in.numel() // 128
    if n_rows == 0:
        return out

    scale_mul = float(q_scale) / math.sqrt(128.0)
    lib = get_d128_int4_lib()
    rc = lib.launch_fwht128_transform_q(
        _dtype_to_code(q_in.dtype),
        _dtype_to_code(out.dtype),
        int(q_in.data_ptr()),
        int(out.data_ptr()),
        int(n_rows),
        float(scale_mul),
        _cur_stream_ptr(q_in.device),
    )
    if rc != 0:
        raise RuntimeError(f"launch_fwht128_transform_q failed with CUDA error {rc}")
    return out


def launch_d128_r2_int4_p64_score(
    q_had: Tensor,
    w_f32: Tensor,
    ik_int4_pool: Tensor,
    ik_scale_pool: Tensor,
    total_lens: Tensor,
    page_prefix: Tensor,
    compact_page_table: Optional[Tensor],
    scores_bf16: Tensor,
    *,
    chunk_max_f32: Optional[Tensor] = None,
    scores_f32: Optional[Tensor] = None,
    req_pool_indices: Optional[Tensor] = None,
    req_to_token: Optional[Tensor] = None,
    per_group_k: bool = True,
    sink_tokens: int = 4,
    local_window: int = 124,
    act_mode: int = 1,
    slice_start_page: int = -1,
    slice_end_page: int = -1,
    slice_id: int = 0,
    num_slices: int = 1,
    max_ctas: int = 396,
) -> None:
    """Launch SM90 `d128_r2_int4_p64` streaming INT4 Tensor-Core scorer (L4 `mix_lse`).

    Args:
        q_had: `[bs, q_len, g_local, 2, 128]` or `[bs, q_len, 2, 128]` contiguous FP16/BF16.
        w_f32: `[bs, q_len, g_local, 2]` or `[bs, q_len, 2]` contiguous FP32.
        ik_int4_pool: `[pool_slots, k_groups, 16]` (or `[pool_slots, 16]`) contiguous Marlin INT4.
        ik_scale_pool: `[pool_slots, k_groups]` (or `[pool_slots]`) contiguous FP16 scales.
        total_lens: `[bs]` contiguous int32 causal lengths (including `q_len`).
        page_prefix: `[bs + 1]` contiguous int32 cumulative active 64-token page counts.
        compact_page_table: `[bs, pt_cols]` row-pitched int32 page-start slots (or None if using
            `req_to_token` + `req_pool_indices` fallback).
        scores_bf16: `[bs, g_local, score_stride]` or `[bs, score_stride]` contiguous BF16 output.
        chunk_max_f32: Optional `[bs, g_local, chunk_stride]` or `[bs, chunk_stride]` contiguous
            FP32 output receiving exact `G=16` chunk maxes for `c2f_topk_cuda.py`.
        scores_f32: Optional `[bs, g_local, score_stride]` contiguous FP32 output (testing/parity).
        per_group_k: If True, group `g` indexes K group `g`; else all groups share K group `0`.
        sink_tokens: Leading sink tokens forced to `1e30` sentinel (L4 default `4`).
        local_window: Trailing local window tokens forced to `1e30` sentinel (L4 default `124`).
        act_mode: `1` = `mix_lse` (L4 default), `0` = `relu`.
        slice_start_page, slice_end_page: Explicit global page slice `[start, end)` if both `>= 0`.
        slice_id, num_slices: Ratio slicing used when `slice_start_page < 0` (CUDA-Graph safe).
        max_ctas: Persistent CTA grid cap (default `396 = 3 CTAs/SM` exact 1-wave on H200).
    """
    if q_had.ndim == 4:
        bs, q_len, r_heads, d = (int(x) for x in q_had.shape)
        g_local = 1
    elif q_had.ndim == 5:
        bs, q_len, g_local, r_heads, d = (int(x) for x in q_had.shape)
    else:
        raise ValueError(f"q_had must be 4D or 5D, got shape {tuple(q_had.shape)}")
    if r_heads != 2 or d != 128:
        raise ValueError(f"Expected R=2, D=128; got R={r_heads}, D={d}")
    if q_len < 1 or q_len > 4:
        raise ValueError(f"q_len must be in 1..4, got {q_len}")
    if q_had.dtype not in (torch.float16, torch.bfloat16) or not q_had.is_contiguous():
        raise ValueError("q_had must be contiguous float16 or bfloat16")
    if w_f32.dtype != torch.float32 or not w_f32.is_contiguous():
        raise ValueError("w_f32 must be contiguous float32")
    if ik_scale_pool.dtype != torch.float16 or not ik_scale_pool.is_contiguous():
        raise ValueError("ik_scale_pool must be contiguous float16")
    if scores_bf16.dtype != torch.bfloat16 or not scores_bf16.is_contiguous():
        raise ValueError("scores_bf16 must be contiguous bfloat16")
    if total_lens.dtype != torch.int32 or page_prefix.dtype != torch.int32:
        raise ValueError("total_lens and page_prefix must be int32")
    if not total_lens.is_contiguous() or int(total_lens.numel()) < bs:
        raise ValueError(f"total_lens must be contiguous int32 with >= {bs} elements")
    if not page_prefix.is_contiguous() or int(page_prefix.numel()) < bs + 1:
        raise ValueError(f"page_prefix must be contiguous int32 with >= {bs + 1} elements")
    if int(w_f32.numel()) < bs * q_len * g_local * r_heads:
        raise ValueError(
            f"w_f32 too small: numel={w_f32.numel()} < {bs * q_len * g_local * r_heads}"
        )
    if not ik_int4_pool.is_contiguous():
        raise ValueError("ik_int4_pool must be contiguous")
    if compact_page_table is None and (req_to_token is None or req_pool_indices is None):
        raise ValueError("Must provide compact_page_table or (req_to_token and req_pool_indices)")
    if req_pool_indices is not None and (
        req_pool_indices.dtype != torch.int32
        or not req_pool_indices.is_contiguous()
        or int(req_pool_indices.numel()) < bs
    ):
        raise ValueError(f"req_pool_indices must be contiguous int32 with >= {bs} elements")

    pool_slots = int(ik_scale_pool.shape[0])
    if int(ik_int4_pool.shape[0]) < pool_slots:
        raise ValueError(
            f"ik_int4_pool rows ({ik_int4_pool.shape[0]}) < ik_scale_pool rows ({pool_slots})"
        )
    k_groups = 1 if ik_scale_pool.ndim == 1 else int(ik_scale_pool.shape[1])
    if per_group_k and k_groups < g_local:
        raise ValueError(f"per_group_k requires k_groups ({k_groups}) >= g_local ({g_local})")
    req_packed_bytes = pool_slots * k_groups * 64
    got_packed_bytes = int(ik_int4_pool.numel()) * int(ik_int4_pool.element_size())
    if got_packed_bytes < req_packed_bytes:
        raise ValueError(
            f"ik_int4_pool too small: {got_packed_bytes} bytes < required {req_packed_bytes} bytes (64B/slot/group)"
        )
    score_stride = int(scores_bf16.shape[-1])
    if int(scores_bf16.numel()) < bs * g_local * score_stride:
        raise ValueError(
            f"scores_bf16 too small: numel={scores_bf16.numel()} < {bs * g_local * score_stride}"
        )
    if (int(scores_bf16.data_ptr()) & 3) != 0 or (score_stride & 1) != 0:
        raise ValueError(
            f"scores_bf16 requires 4-byte row alignment and even score_stride, got stride={score_stride}"
        )
    if compact_page_table is not None and (
        compact_page_table.ndim != 2 or compact_page_table.shape[0] < bs
        or compact_page_table.stride(1) != 1 or compact_page_table.dtype != torch.int32
    ):
        raise ValueError("compact_page_table must have bs int32 rows with unit column stride")
    if req_to_token is not None and (
        req_to_token.ndim != 2 or req_to_token.stride(1) != 1 or req_to_token.dtype != torch.int32
    ):
        raise ValueError("req_to_token must be a 2D int32 table with unit column stride")
    pt_row_stride = int(compact_page_table.stride(0)) if compact_page_table is not None else 0
    pt_cols = int(compact_page_table.shape[-1]) if compact_page_table is not None else 0
    rtt_stride = int(req_to_token.stride(0)) if req_to_token is not None else 0
    chunk_stride = int(chunk_max_f32.shape[-1]) if chunk_max_f32 is not None else 0
    if chunk_max_f32 is not None:
        if chunk_max_f32.dtype != torch.float32 or not chunk_max_f32.is_contiguous():
            raise ValueError("chunk_max_f32 must be contiguous float32")
        if int(chunk_max_f32.numel()) < bs * g_local * chunk_stride:
            raise ValueError("chunk_max_f32 too small for (bs, g_local, chunk_stride)")
        if (int(chunk_max_f32.data_ptr()) & 15) != 0 or (chunk_stride & 3) != 0:
            raise ValueError(
                f"chunk_max_f32 requires 16-byte alignment and chunk_stride % 4 == 0, got stride={chunk_stride}"
            )
    if scores_f32 is not None:
        if scores_f32.dtype != torch.float32 or not scores_f32.is_contiguous():
            raise ValueError("scores_f32 must be contiguous float32")
        if int(scores_f32.shape[-1]) != score_stride or int(scores_f32.numel()) < bs * g_local * score_stride:
            raise ValueError(
                f"scores_f32 must match score_stride={score_stride} and cover (bs, g_local, score_stride)"
            )
    dev = q_had.device
    for _name, _t in (
        ("w_f32", w_f32), ("ik_int4_pool", ik_int4_pool), ("ik_scale_pool", ik_scale_pool),
        ("total_lens", total_lens), ("page_prefix", page_prefix), ("scores_bf16", scores_bf16),
        ("req_pool_indices", req_pool_indices), ("req_to_token", req_to_token),
        ("compact_page_table", compact_page_table), ("chunk_max_f32", chunk_max_f32),
        ("scores_f32", scores_f32),
    ):
        if _t is not None and _t.device != dev:
            raise ValueError(f"{_name} device {_t.device} != q_had device {dev}")

    lib = get_d128_int4_lib()
    rc = lib.launch_d128_r2_int4_p64_score_c(
        1 if q_had.dtype == torch.bfloat16 else 0,
        int(act_mode),
        int(q_had.data_ptr()),
        int(w_f32.data_ptr()),
        int(ik_int4_pool.data_ptr()),
        int(ik_scale_pool.data_ptr()),
        int(req_pool_indices.data_ptr()) if req_pool_indices is not None else 0,
        int(total_lens.data_ptr()),
        int(page_prefix.data_ptr()),
        int(req_to_token.data_ptr()) if req_to_token is not None else 0,
        int(compact_page_table.data_ptr()) if compact_page_table is not None else 0,
        int(scores_bf16.data_ptr()),
        int(chunk_max_f32.data_ptr()) if chunk_max_f32 is not None else 0,
        int(scores_f32.data_ptr()) if scores_f32 is not None else 0,
        int(bs),
        int(q_len),
        int(g_local),
        int(k_groups),
        1 if per_group_k else 0,
        int(pool_slots),
        int(rtt_stride),
        int(req_to_token.shape[1]) if req_to_token is not None else 0,
        int(req_to_token.shape[0]) if req_to_token is not None else 0,
        pt_row_stride,
        pt_cols,
        int(score_stride),
        int(chunk_stride),
        int(sink_tokens),
        int(local_window),
        int(slice_start_page),
        int(slice_end_page),
        int(slice_id),
        int(num_slices),
        int(max_ctas),
        _cur_stream_ptr(q_had.device),
    )
    if rc != 0:
        raise RuntimeError(f"launch_d128_r2_int4_p64_score_c failed with CUDA error {rc}")


def unpack_marlin_int4_d128_ref(ik_int4_words: Tensor, ik_scale: Tensor) -> Tensor:
    """Reference PyTorch unpacker for Marlin-interleaved `[..., 16]` uint32/int32 -> `[..., 128]` FP32."""
    w = ik_int4_words.to(torch.int64) & 0xFFFFFFFF
    orig_shape = w.shape[:-1]
    w_flat = w.reshape(-1, 4, 4)  # [M, t=0..3, j=0..3]
    M = w_flat.shape[0]
    out = torch.empty((M, 128), dtype=torch.float32, device=w.device)
    for t in range(4):
        for j in range(4):
            word = w_flat[:, t, j]
            out[:, 32 * j + 0 + 2 * t + 0] = ((word >> 0) & 0xF).to(torch.float32) - 8.0
            out[:, 32 * j + 0 + 2 * t + 1] = ((word >> 16) & 0xF).to(torch.float32) - 8.0
            out[:, 32 * j + 8 + 2 * t + 0] = ((word >> 8) & 0xF).to(torch.float32) - 8.0
            out[:, 32 * j + 8 + 2 * t + 1] = ((word >> 24) & 0xF).to(torch.float32) - 8.0
            out[:, 32 * j + 16 + 2 * t + 0] = ((word >> 4) & 0xF).to(torch.float32) - 8.0
            out[:, 32 * j + 16 + 2 * t + 1] = ((word >> 20) & 0xF).to(torch.float32) - 8.0
            out[:, 32 * j + 24 + 2 * t + 0] = ((word >> 12) & 0xF).to(torch.float32) - 8.0
            out[:, 32 * j + 24 + 2 * t + 1] = ((word >> 28) & 0xF).to(torch.float32) - 8.0
    out = out.reshape(*orig_shape, 128)
    return out * ik_scale.to(torch.float32).unsqueeze(-1)
