"""Hopper SM90a Lossless Fused GemmaRMSNorm + Group-128 FP8 + `in_proj_ba` CUDA Kernels.

Eliminates the 48-layer GDN `in_proj_ba` (`[M, 5120] @ [24, 5120]^T` BF16) cuBLASLt
2-kernel split-K storm (`nvjet + splitKreduce`, 96 launches/step) AND removes the
extra `WRITE_BF16=1` HBM round-trip (`252 MB/step` at `M=256`):

1. `launch_fused_gemma_add_rmsnorm_fp8_and_ba`:
   - Single-launch fused Add + GemmaRMSNorm + Group-128 TMA-aligned FP8 quantization
     + BF16 `ba_out = y_bf16 @ w_ba^T` (`WRITE_BF16=0`, ZERO split-K).
   - Preserves 0-bit exact `fp8_norm_cuda.cu` `cute_5120=1` numerics: 2 warps/row x
     10 vectors of 8 elements, ascending-XOR warp reduction, PTX `rsqrt.approx.ftz.f32`
     (or IEEE `rsqrtf`), BF16 rounding before group-128 half-warp amax quant.
   - Tiles `BM in {1, 2, 4, 8}` rows per CTA (`2 * BM` warps) with double-buffered
     64B-padded bank-conflict-free SMEM (`Y_STRIDE = 544`), reusing `w_ba` (`245.76 KB`)
     across rows in L2/registers and computing `ba` via Tensor Core
     `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` (FP32 accumulation, single
     BF16 output rounding).

2. `launch_fast_in_proj_ba_bf16`:
   - Standalone single-launch, zero-split-K Hopper BF16 GEMM `x[M, K] @ w_ba[N, K]^T`
     for clean A/B comparison against cuBLASLt split-K:
     - `n_parallel` (`M <= 16`): `N` CTAs (24 SMs streaming `w_ba` in parallel, 0 split-K).
     - `mma_bm4` / `mma_bm8`: direct-register `mma.sync.m16n8k16` (`A = w_ba, B = x`).
     - `mma_bm16_n8`: direct-register `mma.sync.m16n8k16` (`A = x[16], B = w_ba[8]`,
       100% Tensor Core utilization with zero N-padding for `N = 24`).

Compiled directly via `nvcc --shared -Xcompiler -fPIC -O3 -arch=sm_90a -std=c++17`
and loaded via `ctypes.CDLL` with `fcntl.flock` (zero `torch/types.h` injection,
STRICTLY NO `--use_fast_math`).
"""

from __future__ import annotations

import ctypes
import os
from pathlib import Path
from typing import Optional, Tuple

from sparseattn.decode._cuda_jit import (
    build_and_load_cuda_so,
    build_nvcc_cmd,
    compute_cuda_cache_key,
)

try:
    import torch
    from torch import Tensor
except Exception:  # pragma: no cover - allow pure-Python import on CPU-only hosts
    torch = None  # type: ignore[assignment]
    Tensor = object  # type: ignore[assignment,misc]

HIDDEN_SIZE_CUTE_5120: int = 5120
FP8_GROUP_SIZE: int = 128
FP8_NUM_GROUPS_5120: int = HIDDEN_SIZE_CUTE_5120 // FP8_GROUP_SIZE
DEFAULT_BA_DIM: int = 24
VALID_FUSED_BLOCK_M: Tuple[int, ...] = (1, 2, 4, 8)
VALID_STANDALONE_VARIANTS: Tuple[str, ...] = (
    "auto",
    "n_parallel",
    "mma_bm4",
    "mma_bm8",
    "mma_bm16_n8",
)

_CUDA_LIB_CACHE: Optional[ctypes.CDLL] = None

CUDA_SRC = r"""
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <stdint.h>
#include <math.h>

namespace gdn_in_proj_ba {

constexpr int H_5120 = 5120;
constexpr int K_TILE = 512;
constexpr int Y_STRIDE = 544;  // 512 + 32 BF16 (64B padded): 0 bank conflicts on LDS.128 quarter-warps
constexpr int MAX_GENERIC_N = 64;
constexpr int MAX_GENERIC_NTILES = 4;  // 4 * 16 = 64

__device__ __forceinline__ float _rsqrt_exact_match(float x) {
    // Bit-exact match with FlashInfer `math::rsqrt` and `fp8_norm_cuda.cu`
    float y;
    asm volatile("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ uint4 ld_global_cs_u4(const void* ptr) {
    uint4 v;
    asm volatile(
        "ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(ptr)
    );
    return v;
}

__device__ __forceinline__ uint4 ld_global_nc_u4(const void* ptr) {
    uint4 v;
    asm volatile(
        "ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(ptr)
    );
    return v;
}

__device__ __forceinline__ void st_global_cs_u4(void* ptr, const uint4& v) {
    asm volatile(
        "st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
        :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
        : "memory"
    );
}

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float (&d)[4],
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

// ============================================================================
// KERNEL 1: Fused Add + GemmaRMSNorm (cute_5120 exact) + Group-128 FP8 + BA
// ============================================================================
//
// Each CTA processes BM rows using NUM_WARPS = 2 * BM warps:
//   - Pass 1: Each row r in [0, BM) is owned by its dedicated 2-warp team
//     (64 threads x 10 vectors x 8 elems = 5120), computing the EXACT same
//     FP32 residual sum, BF16 residual store, and ascending-XOR sum_sq
//     reduction as `fp8_norm_cuda.cu` (`cute_5120=1`).
//   - Pass 2 (loop t = 0..9, 512 K-elements per step):
//     1. Each 2-warp team computes normalized BF16 `y_b[0..7]`, stores it into
//        double-buffered SMEM `smem_buf.y[t & 1][r][col_local]`, performs the
//        exact half-warp amax reduction, and writes `q_fp8` and `s_col` to HBM
//        (ZERO `hs_bf16` HBM write!).
//     2. Single `__syncthreads()` per `t` (safe due to double-buffering).
//     3. All `2 * BM` warps cooperatively compute the `k32` slices of
//        `ba_out += smem_y @ w_ba^T` via `mma.sync.aligned.m16n8k16` (A = w_ba,
//        B = smem_y), reading `w_ba` once per CTA via L1/L2 cached `ld.global.nc`.
//   - Epilogue: Reuse `smem_buf` to reduce FP32 accumulators across the
//     `2 * BM` warps in deterministic ascending warp order, round once to BF16,
//     and write `ba_out[row, n]`.

template <
    bool HAS_RESIDUAL,
    bool ADD_ONE,
    bool USE_APPROX_RSQRT,
    int BM,
    bool EXACT_N24,
    int MIN_BLOCKS
>
__global__ void __launch_bounds__(BM * 64, MIN_BLOCKS)
fused_gemma_add_rmsnorm_fp8_and_ba_kernel(
    const __nv_bfloat16* __restrict__ x_ptr,
    __nv_bfloat16* __restrict__ res_ptr,
    const __nv_bfloat16* __restrict__ w_ptr,
    const __nv_bfloat16* __restrict__ w_ba_ptr,
    __nv_fp8_e4m3* __restrict__ q_out_ptr,
    float* __restrict__ s_col_ptr,
    __nv_bfloat16* __restrict__ ba_out_ptr,
    int m,
    int m_pad,
    int n_ba,
    float eps
) {
    constexpr int NUM_WARPS = 2 * BM;
    constexpr int THREADS = NUM_WARPS * 32;
    constexpr int RED_COLS = EXACT_N24 ? 24 : 16;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int row_local = warp_id >> 1;          // 0 .. BM - 1
    const int row_warp = warp_id & 1;            // 0 or 1
    const int row_tid = row_warp * 32 + lane;    // 0 .. 63
    const int row_base = blockIdx.x * BM;
    const int row = row_base + row_local;

    __shared__ float smem_sq[BM][2];
    __shared__ alignas(16) union {
        uint16_t y[2][BM][Y_STRIDE];
        float red[NUM_WARPS][BM][RED_COLS];
    } smem_buf;

    // ------------------------------------------------------------------------
    // Pass 1: Residual add + sum_sq (0-bit exact match to fp8_norm_cuda.cu)
    // ------------------------------------------------------------------------
    float x_reg[10][8];
    float sum_sq = 0.0f;

    if (row < m) {
        #pragma unroll
        for (int t = 0; t < 10; ++t) {
            const int col_base = (row_tid + t * 64) * 8;
            const int64_t off = (int64_t)row * H_5120 + col_base;
            uint4 ux = ld_global_cs_u4(x_ptr + off);
            const __nv_bfloat16* xb = reinterpret_cast<const __nv_bfloat16*>(&ux);

            if constexpr (HAS_RESIDUAL) {
                uint4 ur = ld_global_cs_u4(res_ptr + off);
                __nv_bfloat16* rb = reinterpret_cast<__nv_bfloat16*>(&ur);
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    float v = __bfloat162float(xb[j]) + __bfloat162float(rb[j]);
                    sum_sq += v * v;
                    rb[j] = __float2bfloat16(v);
                    x_reg[t][j] = v;
                }
                st_global_cs_u4(res_ptr + off, ur);
            } else {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    float v = __bfloat162float(xb[j]);
                    sum_sq += v * v;
                    x_reg[t][j] = v;
                }
            }
        }

        // Exact FlashInfer CuTe ascending-XOR warp reduction (offsets 1, 2, 4, 8, 16)
        #pragma unroll
        for (int stage = 0; stage < 5; ++stage) {
            sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, 1 << stage);
        }
        if (lane == 0) {
            smem_sq[row_local][row_warp] = sum_sq;
        }
    } else {
        if (row < m_pad) {
            // Exact TMA-aligned padding rows: q_fp8 = 0, s_col = 1.0f
            #pragma unroll
            for (int t = 0; t < 10; ++t) {
                const int col_base = (row_tid + t * 64) * 8;
                *reinterpret_cast<uint2*>(q_out_ptr + (int64_t)row * H_5120 + col_base) = make_uint2(0u, 0u);
                if ((lane & 15) == 0) {
                    s_col_ptr[(int64_t)(col_base / 128) * m_pad + row] = 1.0f;
                }
            }
        }
        if (lane == 0) {
            smem_sq[row_local][row_warp] = 0.0f;
        }
    }

    __syncthreads();

    const float row_sum_sq = smem_sq[row_local][0] + smem_sq[row_local][1];
    const float mean_sq = row_sum_sq / static_cast<float>(H_5120) + eps;
    const float rms_rcp = USE_APPROX_RSQRT ? _rsqrt_exact_match(mean_sq) : rsqrtf(mean_sq);

    // ------------------------------------------------------------------------
    // Pass 2: Normalize + Group-128 FP8 quant + Cooperative Tensor Core BA
    // ------------------------------------------------------------------------
    const int mma_g = lane >> 2;  // 0..7
    const int mma_t = lane & 3;   // 0..3
    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);

    float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc_gen[MAX_GENERIC_NTILES][4];
    const int n_tiles = EXACT_N24 ? 2 : ((n_ba + 15) >> 4);
    if constexpr (!EXACT_N24) {
        #pragma unroll
        for (int nt = 0; nt < MAX_GENERIC_NTILES; ++nt) {
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                acc_gen[nt][e] = 0.0f;
            }
        }
    }

    const int col_local = row_tid * 8;  // 0..504

    #pragma unroll
    for (int t = 0; t < 10; ++t) {
        const int buf = t & 1;
        const int col_base = t * K_TILE + col_local;

        if (row < m) {
            const int group = col_base / 128;
            const int64_t off = (int64_t)row * H_5120 + col_base;
            uint4 uw = ld_global_nc_u4(w_ptr + col_base);
            const __nv_bfloat16* wb = reinterpret_cast<const __nv_bfloat16*>(&uw);

            uint4 uy_bf16;
            __nv_bfloat16* yb = reinterpret_cast<__nv_bfloat16*>(&uy_bf16);
            float y_reg[8];
            float amax = 0.0f;

            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                float wv = ADD_ONE ? (1.0f + __bfloat162float(wb[j])) : __bfloat162float(wb[j]);
                float yf = x_reg[t][j] * rms_rcp * wv;
                __nv_bfloat16 y_b = __float2bfloat16(yf);
                yb[j] = y_b;
                float yr = __bfloat162float(y_b);
                y_reg[j] = yr;
                amax = fmaxf(amax, fabsf(yr));
            }

            // Stage exact BF16 normalized row in SMEM (zero HBM write!)
            *reinterpret_cast<uint4*>(&smem_buf.y[buf][row_local][col_local]) = uy_bf16;

            // Exact half-warp (16 threads x 8 = 128 elements) amax reduction
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 8));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
            amax = fmaxf(amax, 1.0e-10f);

            constexpr float MAX_8BIT_INV = 1.0f / 448.0f;
            const float scale = amax * MAX_8BIT_INV;
            const float inv_scale = USE_APPROX_RSQRT ? __fdividef(448.0f, amax) : (448.0f / amax);

            uint2 uq;
            __nv_fp8_e4m3* qb = reinterpret_cast<__nv_fp8_e4m3*>(&uq);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                float qv = fminf(fmaxf(y_reg[j] * inv_scale, -448.0f), 448.0f);
                qb[j] = __nv_fp8_e4m3(qv);
            }
            *reinterpret_cast<uint2*>(q_out_ptr + off) = uq;

            if ((lane & 15) == 0) {
                s_col_ptr[(int64_t)group * m_pad + row] = scale;
            }
        } else {
            *reinterpret_cast<uint4*>(&smem_buf.y[buf][row_local][col_local]) = zero4;
        }

        // Single sync per t: smem_buf.y[buf] ready AND prior smem_buf.y[buf^1] reads finished
        __syncthreads();

        // Cooperative MMA across all NUM_WARPS warps: 16 k32-blocks per 512-element K_TILE
        constexpr int K32_PER_WARP = 16 / NUM_WARPS;
        #pragma unroll
        for (int ki = 0; ki < K32_PER_WARP; ++ki) {
            const int k_blk = warp_id + ki * NUM_WARPS;
            const int k_local = k_blk * 32;
            const int k_global = t * K_TILE + k_local + mma_t * 8;

            const uint4 yy = (mma_g < BM)
                ? *reinterpret_cast<const uint4*>(&smem_buf.y[buf][mma_g][k_local + mma_t * 8])
                : zero4;

            if constexpr (EXACT_N24) {
                const uint4 w0 = ld_global_nc_u4(w_ba_ptr + (int64_t)mma_g * H_5120 + k_global);
                const uint4 w1 = ld_global_nc_u4(w_ba_ptr + (int64_t)(mma_g + 8) * H_5120 + k_global);
                const uint4 w2 = ld_global_nc_u4(w_ba_ptr + (int64_t)(mma_g + 16) * H_5120 + k_global);

                mma_m16n8k16_bf16(acc0, w0.x, w1.x, w0.y, w1.y, yy.x, yy.y);
                mma_m16n8k16_bf16(acc0, w0.z, w1.z, w0.w, w1.w, yy.z, yy.w);
                mma_m16n8k16_bf16(acc1, w2.x, 0u,   w2.y, 0u,   yy.x, yy.y);
                mma_m16n8k16_bf16(acc1, w2.z, 0u,   w2.w, 0u,   yy.z, yy.w);
            } else {
                #pragma unroll
                for (int nt = 0; nt < MAX_GENERIC_NTILES; ++nt) {
                    if (nt < n_tiles) {
                        const int n0 = nt * 16 + mma_g;
                        const int n1 = n0 + 8;
                        const uint4 w0 = (n0 < n_ba)
                            ? ld_global_nc_u4(w_ba_ptr + (int64_t)n0 * H_5120 + k_global)
                            : zero4;
                        const uint4 w1 = (n1 < n_ba)
                            ? ld_global_nc_u4(w_ba_ptr + (int64_t)n1 * H_5120 + k_global)
                            : zero4;
                        mma_m16n8k16_bf16(acc_gen[nt], w0.x, w1.x, w0.y, w1.y, yy.x, yy.y);
                        mma_m16n8k16_bf16(acc_gen[nt], w0.z, w1.z, w0.w, w1.w, yy.z, yy.w);
                    }
                }
            }
        }
    }

    // ------------------------------------------------------------------------
    // Epilogue: Deterministic FP32 warp reduction -> BF16 ba_out[M, N]
    // ------------------------------------------------------------------------
    __syncthreads();  // Done reading smem_buf.y; safe to alias smem_buf.red

    const int r0 = 2 * mma_t;
    const int r1 = r0 + 1;

    if constexpr (EXACT_N24) {
        if (r0 < BM) {
            smem_buf.red[warp_id][r0][mma_g]      = acc0[0];
            smem_buf.red[warp_id][r0][mma_g + 8]  = acc0[2];
            smem_buf.red[warp_id][r0][mma_g + 16] = acc1[0];
        }
        if (r1 < BM) {
            smem_buf.red[warp_id][r1][mma_g]      = acc0[1];
            smem_buf.red[warp_id][r1][mma_g + 8]  = acc0[3];
            smem_buf.red[warp_id][r1][mma_g + 16] = acc1[1];
        }
        __syncthreads();

        for (int idx = tid; idx < BM * 24; idx += THREADS) {
            const int r = idx / 24;
            const int n = idx - r * 24;
            const int out_row = row_base + r;
            if (out_row < m) {
                float sum = smem_buf.red[0][r][n];
                #pragma unroll
                for (int w = 1; w < NUM_WARPS; ++w) {
                    sum += smem_buf.red[w][r][n];
                }
                ba_out_ptr[(int64_t)out_row * 24 + n] = __float2bfloat16_rn(sum);
            }
        }
    } else {
        for (int nt = 0; nt < n_tiles; ++nt) {
            if (r0 < BM) {
                smem_buf.red[warp_id][r0][mma_g]     = acc_gen[nt][0];
                smem_buf.red[warp_id][r0][mma_g + 8] = acc_gen[nt][2];
            }
            if (r1 < BM) {
                smem_buf.red[warp_id][r1][mma_g]     = acc_gen[nt][1];
                smem_buf.red[warp_id][r1][mma_g + 8] = acc_gen[nt][3];
            }
            __syncthreads();

            for (int idx = tid; idx < BM * 16; idx += THREADS) {
                const int r = idx >> 4;
                const int nl = idx & 15;
                const int n = nt * 16 + nl;
                const int out_row = row_base + r;
                if (out_row < m && n < n_ba) {
                    float sum = smem_buf.red[0][r][nl];
                    #pragma unroll
                    for (int w = 1; w < NUM_WARPS; ++w) {
                        sum += smem_buf.red[w][r][nl];
                    }
                    ba_out_ptr[(int64_t)out_row * n_ba + n] = __float2bfloat16_rn(sum);
                }
            }
            if (nt + 1 < n_tiles) {
                __syncthreads();
            }
        }
    }
}

// ============================================================================
// KERNEL 2: Standalone Non-Split-K Hopper BF16 `in_proj_ba` GEMM
//           out[M, N] = x[M, K] @ w_ba[N, K]^T
// ============================================================================

// Variant 0 (n_parallel): 1 CTA per output channel n (24 CTAs for N=24),
// 4 warps = 128 threads, zero split-K, zero atomics. Ideal for small M <= 16.
template <int M_CAP>
__global__ void __launch_bounds__(128, 4)
fast_in_proj_ba_n_parallel_kernel(
    const __nv_bfloat16* __restrict__ x_ptr,
    const __nv_bfloat16* __restrict__ w_ba_ptr,
    __nv_bfloat16* __restrict__ out_ptr,
    int m,
    int n_ba,
    int k_dim
) {
    const int n = blockIdx.x;
    if (n >= n_ba) return;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    float acc[M_CAP];
    #pragma unroll
    for (int r = 0; r < M_CAP; ++r) {
        acc[r] = 0.0f;
    }

    const __nv_bfloat16* w_row = w_ba_ptr + (int64_t)n * k_dim;
    for (int k = tid * 8; k < k_dim; k += 128 * 8) {
        uint4 uw = ld_global_nc_u4(w_row + k);
        const __nv_bfloat16* wb = reinterpret_cast<const __nv_bfloat16*>(&uw);
        float wf[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            wf[j] = __bfloat162float(wb[j]);
        }
        #pragma unroll
        for (int r = 0; r < M_CAP; ++r) {
            if (r < m) {
                uint4 ux = ld_global_nc_u4(x_ptr + (int64_t)r * k_dim + k);
                const __nv_bfloat16* xb = reinterpret_cast<const __nv_bfloat16*>(&ux);
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    acc[r] += __bfloat162float(xb[j]) * wf[j];
                }
            }
        }
    }

    __shared__ float smem_red[4][M_CAP];
    #pragma unroll
    for (int r = 0; r < M_CAP; ++r) {
        if (r < m) {
            float v = acc[r];
            #pragma unroll
            for (int offset = 16; offset >= 1; offset >>= 1) {
                v += __shfl_xor_sync(0xffffffffu, v, offset);
            }
            if (lane == 0) {
                smem_red[warp_id][r] = v;
            }
        }
    }
    __syncthreads();

    if (tid < m) {
        float sum = smem_red[0][tid] + smem_red[1][tid] + smem_red[2][tid] + smem_red[3][tid];
        out_ptr[(int64_t)tid * n_ba + n] = __float2bfloat16_rn(sum);
    }
}

// Variant 1/2 (mma_bm4 / mma_bm8): Direct-register mma.sync.m16n8k16
// (A = w_ba, B = x), zero SMEM staging in K-loop, single __syncthreads() epilogue.
template <int BM, int NUM_WARPS, bool EXACT_N24>
__global__ void __launch_bounds__(NUM_WARPS * 32, 2)
fast_in_proj_ba_mma_bm_kernel(
    const __nv_bfloat16* __restrict__ x_ptr,
    const __nv_bfloat16* __restrict__ w_ba_ptr,
    __nv_bfloat16* __restrict__ out_ptr,
    int m,
    int n_ba,
    int k_dim
) {
    constexpr int THREADS = NUM_WARPS * 32;
    constexpr int OUT_COLS = EXACT_N24 ? 24 : 16;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int mma_g = lane >> 2;  // 0..7
    const int mma_t = lane & 3;   // 0..3

    const int row_base = blockIdx.x * BM;
    const int n_base = EXACT_N24 ? 0 : (blockIdx.y * 16);
    const int k_blocks = k_dim >> 5;  // k_dim / 32
    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);

    float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    const bool valid_x_row = (mma_g < BM) && ((row_base + mma_g) < m);
    const __nv_bfloat16* x_row_ptr = valid_x_row ? (x_ptr + (int64_t)(row_base + mma_g) * k_dim) : nullptr;

    #pragma unroll 4
    for (int k_blk = warp_id; k_blk < k_blocks; k_blk += NUM_WARPS) {
        const int k_off = k_blk * 32 + mma_t * 8;
        const uint4 xx = valid_x_row ? ld_global_cs_u4(x_row_ptr + k_off) : zero4;

        if constexpr (EXACT_N24) {
            const uint4 w0 = ld_global_nc_u4(w_ba_ptr + (int64_t)mma_g * k_dim + k_off);
            const uint4 w1 = ld_global_nc_u4(w_ba_ptr + (int64_t)(mma_g + 8) * k_dim + k_off);
            const uint4 w2 = ld_global_nc_u4(w_ba_ptr + (int64_t)(mma_g + 16) * k_dim + k_off);
            mma_m16n8k16_bf16(acc0, w0.x, w1.x, w0.y, w1.y, xx.x, xx.y);
            mma_m16n8k16_bf16(acc0, w0.z, w1.z, w0.w, w1.w, xx.z, xx.w);
            mma_m16n8k16_bf16(acc1, w2.x, 0u,   w2.y, 0u,   xx.x, xx.y);
            mma_m16n8k16_bf16(acc1, w2.z, 0u,   w2.w, 0u,   xx.z, xx.w);
        } else {
            const int n0 = n_base + mma_g;
            const int n1 = n0 + 8;
            const uint4 w0 = (n0 < n_ba) ? ld_global_nc_u4(w_ba_ptr + (int64_t)n0 * k_dim + k_off) : zero4;
            const uint4 w1 = (n1 < n_ba) ? ld_global_nc_u4(w_ba_ptr + (int64_t)n1 * k_dim + k_off) : zero4;
            mma_m16n8k16_bf16(acc0, w0.x, w1.x, w0.y, w1.y, xx.x, xx.y);
            mma_m16n8k16_bf16(acc0, w0.z, w1.z, w0.w, w1.w, xx.z, xx.w);
        }
    }

    __shared__ float smem_red[NUM_WARPS][BM][OUT_COLS];
    const int r0 = 2 * mma_t;
    const int r1 = r0 + 1;
    if (r0 < BM) {
        smem_red[warp_id][r0][mma_g]     = acc0[0];
        smem_red[warp_id][r0][mma_g + 8] = acc0[2];
        if constexpr (EXACT_N24) {
            smem_red[warp_id][r0][mma_g + 16] = acc1[0];
        }
    }
    if (r1 < BM) {
        smem_red[warp_id][r1][mma_g]     = acc0[1];
        smem_red[warp_id][r1][mma_g + 8] = acc0[3];
        if constexpr (EXACT_N24) {
            smem_red[warp_id][r1][mma_g + 16] = acc1[1];
        }
    }
    __syncthreads();

    for (int idx = tid; idx < BM * OUT_COLS; idx += THREADS) {
        const int r = idx / OUT_COLS;
        const int nl = idx - r * OUT_COLS;
        const int out_row = row_base + r;
        const int out_n = n_base + nl;
        if (out_row < m && out_n < n_ba) {
            float sum = smem_red[0][r][nl];
            #pragma unroll
            for (int w = 1; w < NUM_WARPS; ++w) {
                sum += smem_red[w][r][nl];
            }
            out_ptr[(int64_t)out_row * n_ba + out_n] = __float2bfloat16_rn(sum);
        }
    }
}

// Variant 3 (mma_bm16_n8): Direct-register mma.sync.m16n8k16 (A = x[16], B = w_ba[8]),
// 100% Tensor Core efficiency with zero N-padding for N=24 (3 n8-tiles) and high SM occupancy.
template <int NUM_WARPS>
__global__ void __launch_bounds__(NUM_WARPS * 32, 2)
fast_in_proj_ba_mma_bm16_n8_kernel(
    const __nv_bfloat16* __restrict__ x_ptr,
    const __nv_bfloat16* __restrict__ w_ba_ptr,
    __nv_bfloat16* __restrict__ out_ptr,
    int m,
    int n_ba,
    int k_dim
) {
    constexpr int THREADS = NUM_WARPS * 32;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int mma_g = lane >> 2;  // 0..7
    const int mma_t = lane & 3;   // 0..3

    const int row_base = blockIdx.x * 16;
    const int n_base = blockIdx.y * 8;
    const int k_blocks = k_dim >> 5;
    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);

    const int row0 = row_base + mma_g;
    const int row1 = row0 + 8;
    const int col_n = n_base + mma_g;
    const bool v_r0 = row0 < m;
    const bool v_r1 = row1 < m;
    const bool v_n  = col_n < n_ba;

    const __nv_bfloat16* x0_ptr = v_r0 ? (x_ptr + (int64_t)row0 * k_dim) : nullptr;
    const __nv_bfloat16* x1_ptr = v_r1 ? (x_ptr + (int64_t)row1 * k_dim) : nullptr;
    const __nv_bfloat16* w0_ptr = v_n  ? (w_ba_ptr + (int64_t)col_n * k_dim) : nullptr;

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    #pragma unroll 4
    for (int k_blk = warp_id; k_blk < k_blocks; k_blk += NUM_WARPS) {
        const int k_off = k_blk * 32 + mma_t * 8;
        const uint4 x0 = v_r0 ? ld_global_nc_u4(x0_ptr + k_off) : zero4;
        const uint4 x1 = v_r1 ? ld_global_nc_u4(x1_ptr + k_off) : zero4;
        const uint4 w0 = v_n  ? ld_global_nc_u4(w0_ptr + k_off) : zero4;

        mma_m16n8k16_bf16(acc, x0.x, x1.x, x0.y, x1.y, w0.x, w0.y);
        mma_m16n8k16_bf16(acc, x0.z, x1.z, x0.w, x1.w, w0.z, w0.w);
    }

    __shared__ float smem_red[NUM_WARPS][16][8];
    smem_red[warp_id][mma_g][2 * mma_t]         = acc[0];
    smem_red[warp_id][mma_g][2 * mma_t + 1]     = acc[1];
    smem_red[warp_id][mma_g + 8][2 * mma_t]     = acc[2];
    smem_red[warp_id][mma_g + 8][2 * mma_t + 1] = acc[3];
    __syncthreads();

    for (int idx = tid; idx < 16 * 8; idx += THREADS) {
        const int r = idx >> 3;
        const int nl = idx & 7;
        const int out_row = row_base + r;
        const int out_n = n_base + nl;
        if (out_row < m && out_n < n_ba) {
            float sum = smem_red[0][r][nl];
            #pragma unroll
            for (int w = 1; w < NUM_WARPS; ++w) {
                sum += smem_red[w][r][nl];
            }
            out_ptr[(int64_t)out_row * n_ba + out_n] = __float2bfloat16_rn(sum);
        }
    }
}

template <int BM, int MIN_BLOCKS, bool EXACT_N24>
void dispatch_fused_flags(
    const __nv_bfloat16* x,
    __nv_bfloat16* res,
    const __nv_bfloat16* w,
    const __nv_bfloat16* w_ba,
    __nv_fp8_e4m3* q,
    float* s_col,
    __nv_bfloat16* ba,
    int m,
    int m_pad,
    int n_ba,
    float eps,
    bool has_residual,
    bool add_one,
    bool use_approx_rsqrt,
    cudaStream_t stream
) {
    const int grid_x = (m_pad + BM - 1) / BM;
    const int block_x = BM * 64;
    const int key = ((has_residual ? 1 : 0) << 2)
                  | ((add_one ? 1 : 0) << 1)
                  | (use_approx_rsqrt ? 1 : 0);

#define LAUNCH_FUSED(HR, AO, AR) \
    fused_gemma_add_rmsnorm_fp8_and_ba_kernel<HR, AO, AR, BM, EXACT_N24, MIN_BLOCKS> \
        <<<grid_x, block_x, 0, stream>>>(x, res, w, w_ba, q, s_col, ba, m, m_pad, n_ba, eps); \
    break;

    switch (key) {
        case 0: LAUNCH_FUSED(false, false, false)
        case 1: LAUNCH_FUSED(false, false, true)
        case 2: LAUNCH_FUSED(false, true,  false)
        case 3: LAUNCH_FUSED(false, true,  true)
        case 4: LAUNCH_FUSED(true,  false, false)
        case 5: LAUNCH_FUSED(true,  false, true)
        case 6: LAUNCH_FUSED(true,  true,  false)
        case 7: LAUNCH_FUSED(true,  true,  true)
        default: break;
    }
#undef LAUNCH_FUSED
}

}  // namespace gdn_in_proj_ba

extern "C" int launch_fused_gemma_add_rmsnorm_fp8_and_ba_raw(
    const void* x_ptr,
    void* res_ptr,
    int has_residual,
    const void* w_ptr,
    const void* w_ba_ptr,
    void* q_out_ptr,
    void* s_col_ptr,
    void* ba_out_ptr,
    int m,
    int m_pad,
    int n_ba,
    float eps,
    int add_one,
    int use_approx_rsqrt,
    int block_m,
    void* stream_ptr
) {
    using namespace gdn_in_proj_ba;
    cudaStream_t stream = static_cast<cudaStream_t>(stream_ptr);
    const auto* x_p = static_cast<const __nv_bfloat16*>(x_ptr);
    auto* r_p = static_cast<__nv_bfloat16*>(res_ptr);
    const auto* w_p = static_cast<const __nv_bfloat16*>(w_ptr);
    const auto* wba_p = static_cast<const __nv_bfloat16*>(w_ba_ptr);
    auto* q_p = static_cast<__nv_fp8_e4m3*>(q_out_ptr);
    auto* s_p = static_cast<float*>(s_col_ptr);
    auto* ba_p = static_cast<__nv_bfloat16*>(ba_out_ptr);

    const bool hr = (has_residual != 0);
    const bool ao = (add_one != 0);
    const bool ar = (use_approx_rsqrt != 0);
    const bool exact_24 = (n_ba == 24);

    if (exact_24) {
        switch (block_m) {
            case 1:
                dispatch_fused_flags<1, 4, true>(x_p, r_p, w_p, wba_p, q_p, s_p, ba_p, m, m_pad, n_ba, eps, hr, ao, ar, stream);
                break;
            case 2:
                dispatch_fused_flags<2, 4, true>(x_p, r_p, w_p, wba_p, q_p, s_p, ba_p, m, m_pad, n_ba, eps, hr, ao, ar, stream);
                break;
            case 4:
                dispatch_fused_flags<4, 2, true>(x_p, r_p, w_p, wba_p, q_p, s_p, ba_p, m, m_pad, n_ba, eps, hr, ao, ar, stream);
                break;
            case 8:
                dispatch_fused_flags<8, 1, true>(x_p, r_p, w_p, wba_p, q_p, s_p, ba_p, m, m_pad, n_ba, eps, hr, ao, ar, stream);
                break;
            default:
                return -1;
        }
    } else {
        switch (block_m) {
            case 1:
                dispatch_fused_flags<1, 4, false>(x_p, r_p, w_p, wba_p, q_p, s_p, ba_p, m, m_pad, n_ba, eps, hr, ao, ar, stream);
                break;
            case 2:
                dispatch_fused_flags<2, 4, false>(x_p, r_p, w_p, wba_p, q_p, s_p, ba_p, m, m_pad, n_ba, eps, hr, ao, ar, stream);
                break;
            case 4:
                dispatch_fused_flags<4, 2, false>(x_p, r_p, w_p, wba_p, q_p, s_p, ba_p, m, m_pad, n_ba, eps, hr, ao, ar, stream);
                break;
            case 8:
                dispatch_fused_flags<8, 1, false>(x_p, r_p, w_p, wba_p, q_p, s_p, ba_p, m, m_pad, n_ba, eps, hr, ao, ar, stream);
                break;
            default:
                return -1;
        }
    }

    cudaError_t err = cudaGetLastError();
    return (err == cudaSuccess) ? 0 : static_cast<int>(err);
}

extern "C" int launch_fast_in_proj_ba_bf16_raw(
    const void* x_ptr,
    const void* w_ba_ptr,
    void* out_ptr,
    int m,
    int n_ba,
    int k_dim,
    int variant_id,
    void* stream_ptr
) {
    using namespace gdn_in_proj_ba;
    cudaStream_t stream = static_cast<cudaStream_t>(stream_ptr);
    const auto* x_p = static_cast<const __nv_bfloat16*>(x_ptr);
    const auto* w_p = static_cast<const __nv_bfloat16*>(w_ba_ptr);
    auto* o_p = static_cast<__nv_bfloat16*>(out_ptr);

    // variant_id: 0 = n_parallel (M <= 16), 1 = mma_bm4, 2 = mma_bm8, 3 = mma_bm16_n8
    if (variant_id == 0) {
        if (m > 16) return -1;
        if (m <= 4) {
            fast_in_proj_ba_n_parallel_kernel<4><<<n_ba, 128, 0, stream>>>(x_p, w_p, o_p, m, n_ba, k_dim);
        } else if (m <= 8) {
            fast_in_proj_ba_n_parallel_kernel<8><<<n_ba, 128, 0, stream>>>(x_p, w_p, o_p, m, n_ba, k_dim);
        } else {
            fast_in_proj_ba_n_parallel_kernel<16><<<n_ba, 128, 0, stream>>>(x_p, w_p, o_p, m, n_ba, k_dim);
        }
    } else if (variant_id == 1) {
        if (n_ba == 24) {
            dim3 grid((m + 3) / 4, 1);
            fast_in_proj_ba_mma_bm_kernel<4, 8, true><<<grid, 256, 0, stream>>>(x_p, w_p, o_p, m, n_ba, k_dim);
        } else {
            dim3 grid((m + 3) / 4, (n_ba + 15) / 16);
            fast_in_proj_ba_mma_bm_kernel<4, 8, false><<<grid, 256, 0, stream>>>(x_p, w_p, o_p, m, n_ba, k_dim);
        }
    } else if (variant_id == 2) {
        if (n_ba == 24) {
            dim3 grid((m + 7) / 8, 1);
            fast_in_proj_ba_mma_bm_kernel<8, 8, true><<<grid, 256, 0, stream>>>(x_p, w_p, o_p, m, n_ba, k_dim);
        } else {
            dim3 grid((m + 7) / 8, (n_ba + 15) / 16);
            fast_in_proj_ba_mma_bm_kernel<8, 8, false><<<grid, 256, 0, stream>>>(x_p, w_p, o_p, m, n_ba, k_dim);
        }
    } else if (variant_id == 3) {
        dim3 grid((m + 15) / 16, (n_ba + 7) / 8);
        fast_in_proj_ba_mma_bm16_n8_kernel<8><<<grid, 256, 0, stream>>>(x_p, w_p, o_p, m, n_ba, k_dim);
    } else {
        return -1;
    }

    cudaError_t err = cudaGetLastError();
    return (err == cudaSuccess) ? 0 : static_cast<int>(err);
}
"""


def extra_cuda_cflags() -> list[str]:
    """Compiler flags for SM90a direct nvcc build: strict IEEE FP32 (NO --use_fast_math)."""
    return ["-O3", "-arch=sm_90a", "-std=c++17"]


def _nvcc_build_cmd(src_path: Path, out_so: Path, nvcc_bin: Optional[str] = None) -> list[str]:
    """Construct direct `nvcc --shared` command (avoids `load_inline`'s `torch/types.h` injection)."""
    return build_nvcc_cmd(
        src_path,
        out_so,
        arch="sm_90a",
        extra_nvcc_flags=(),
        allow_fast_math=False,
        nvcc_bin=nvcc_bin,
    )


def compute_m_pad(m: int) -> int:
    """TMA-aligned M padding (multiple of 4) matching DeepGEMM and fp8_quant_fusion."""
    if m <= 0:
        raise ValueError(f"M must be positive, got {m}")
    return ((int(m) + 3) // 4) * 4


def select_fused_block_m(m: int) -> int:
    """Heuristic CTA row tile `BM in {1, 2, 4, 8}` balancing SM occupancy and L2 `w_ba` reuse.

    - M <= 8   (c=1..2): BM=1 -> 4 CTAs across 4 SMs at M=4 (vs 1 SM at BM=4).
    - M <= 128 (c=8..32): BM=2 -> 16/32/64 CTAs, L2 w_ba traffic capped at 15.7 MB.
    - M <= 256 (c=64): BM=4 -> 64 CTAs x 8 warps = 512 warps, L2 w_ba = 15.7 MB.
    - M >  256 (c=128): BM=8 -> 64+ CTAs x 16 warps, L2 w_ba = 15.7 MB at M=512.
    """
    m_i = int(m)
    if m_i <= 8:
        return 1
    if m_i <= 128:
        return 2
    if m_i <= 256:
        return 4
    return 8


def select_standalone_variant(m: int, n_ba: int = DEFAULT_BA_DIM) -> str:
    """Heuristic kernel variant selector for standalone `launch_fast_in_proj_ba_bf16`.

    H200 48L CUDA-Graph benchmarks (`[M, 5120] @ [24, 5120]^T` BF16):
    - `M <= 16`: `n_parallel` (`125.0 us` @ `M=4` vs `275.0 us` cuBLASLt, 0 ULP exact).
    - `M >  16`: `mma_bm16_n8` strictly beats `mma_bm4` at every `M >= 32`
      (`235.3` vs `282.7 us` @ `M=32`, `279.4` vs `291.6 us` @ `M=64`,
      `284.1` vs `295.3 us` @ `M=128`, `289.9` vs `303.8 us` @ `M=256`,
      `313.3` vs `396.2 us` @ `M=512`; `<= 1 ULP`, `99.9%` 0-bit).
    """
    m_i = int(m)
    env_variant = os.environ.get("SGLANG_FASTPATH_GDN_FAST_BA_VARIANT", "").strip()
    if env_variant and env_variant != "auto" and env_variant in VALID_STANDALONE_VARIANTS:
        if not (env_variant == "n_parallel" and m_i > 16):
            return env_variant
    if m_i <= 16:
        return "n_parallel"
    return "mma_bm16_n8"


_VARIANT_TO_ID = {
    "n_parallel": 0,
    "mma_bm4": 1,
    "mma_bm8": 2,
    "mma_bm16_n8": 3,
}


def _source_digest() -> str:
    return compute_cuda_cache_key(CUDA_SRC, arch="sm_90a", extra_nvcc_flags=())


def _configure_lib_signatures(lib: ctypes.CDLL) -> ctypes.CDLL:
    lib.launch_fused_gemma_add_rmsnorm_fp8_and_ba_raw.argtypes = [
        ctypes.c_void_p,  # x_ptr
        ctypes.c_void_p,  # res_ptr
        ctypes.c_int,     # has_residual
        ctypes.c_void_p,  # w_ptr
        ctypes.c_void_p,  # w_ba_ptr
        ctypes.c_void_p,  # q_out_ptr
        ctypes.c_void_p,  # s_col_ptr
        ctypes.c_void_p,  # ba_out_ptr
        ctypes.c_int,     # m
        ctypes.c_int,     # m_pad
        ctypes.c_int,     # n_ba
        ctypes.c_float,   # eps
        ctypes.c_int,     # add_one
        ctypes.c_int,     # use_approx_rsqrt
        ctypes.c_int,     # block_m
        ctypes.c_void_p,  # stream_ptr
    ]
    lib.launch_fused_gemma_add_rmsnorm_fp8_and_ba_raw.restype = ctypes.c_int

    lib.launch_fast_in_proj_ba_bf16_raw.argtypes = [
        ctypes.c_void_p,  # x_ptr
        ctypes.c_void_p,  # w_ba_ptr
        ctypes.c_void_p,  # out_ptr
        ctypes.c_int,     # m
        ctypes.c_int,     # n_ba
        ctypes.c_int,     # k_dim
        ctypes.c_int,     # variant_id
        ctypes.c_void_p,  # stream_ptr
    ]
    lib.launch_fast_in_proj_ba_bf16_raw.restype = ctypes.c_int
    return lib


def _get_cuda_lib() -> ctypes.CDLL:
    """Compile (once, file-locked, direct `nvcc --shared -O3 -arch=sm_90a -std=c++17`) and load via `ctypes.CDLL`."""
    global _CUDA_LIB_CACHE
    if _CUDA_LIB_CACHE is not None:
        return _CUDA_LIB_CACHE

    cache_dir = Path(
        os.environ.get("GDN_IN_PROJ_BA_CUDA_CACHE_DIR", "/tmp/gdn_in_proj_ba_cuda_cache")
    )
    lib, _ = build_and_load_cuda_so(
        "gdn_in_proj_ba_sm90a",
        CUDA_SRC,
        build_dir=cache_dir,
        extra_nvcc_flags=(),
        arch="sm_90a",
        allow_fast_math=False,
        configure_fn=_configure_lib_signatures,
    )
    _CUDA_LIB_CACHE = lib
    return lib


def supports_fused_norm_ba_layout(x, residual, norm_w, w_ba) -> bool:
    """Return True if tensors satisfy exact layout, dtype, shape, and 16B alignment contracts."""
    if torch is None:
        bf16_dtype = getattr(x, "dtype", None)
    else:
        bf16_dtype = torch.bfloat16
    if (
        not getattr(x, "is_cuda", False)
        or getattr(x, "dtype", None) != bf16_dtype
        or not x.is_contiguous()
        or getattr(x, "ndim", len(x.shape)) != 2
        or int(x.shape[0]) <= 0
        or int(x.shape[1]) != HIDDEN_SIZE_CUTE_5120
    ):
        return False
    if (
        getattr(norm_w, "device", None) != x.device
        or getattr(norm_w, "dtype", None) != bf16_dtype
        or not norm_w.is_contiguous()
        or int(norm_w.numel()) != HIDDEN_SIZE_CUTE_5120
    ):
        return False
    if (
        getattr(w_ba, "device", None) != x.device
        or getattr(w_ba, "dtype", None) != bf16_dtype
        or not w_ba.is_contiguous()
        or getattr(w_ba, "ndim", len(w_ba.shape)) != 2
        or int(w_ba.shape[1]) != HIDDEN_SIZE_CUTE_5120
        or not (1 <= int(w_ba.shape[0]) <= 64)
    ):
        return False
    if residual is not None:
        if (
            getattr(residual, "device", None) != x.device
            or getattr(residual, "dtype", None) != bf16_dtype
            or not residual.is_contiguous()
            or tuple(residual.shape) != tuple(x.shape)
        ):
            return False
    return all(
        (int(t.data_ptr()) & 15) == 0
        for t in (x, residual, norm_w, w_ba)
        if t is not None
    )


def _current_cuda_stream_ptr(device) -> int:
    return int(torch.cuda.current_stream(device).cuda_stream)


def launch_fused_gemma_add_rmsnorm_fp8_and_ba(
    x: Tensor,
    residual: Optional[Tensor],
    norm_w: Tensor,
    w_ba: Tensor,
    *,
    eps: float = 1e-6,
    add_one_to_weight: bool = True,
    use_approx_rsqrt: bool = True,
    block_m: int = 0,
    out_q_fp8: Optional[Tensor] = None,
    out_s_col: Optional[Tensor] = None,
    out_ba: Optional[Tensor] = None,
) -> Tuple[Tensor, Tensor, Tensor, Optional[Tensor]]:
    """Launch fused Add + GemmaRMSNorm (`cute_5120` exact) + Group-128 FP8 + BF16 `ba`.

    Updates `residual` in-place when provided. Writes ZERO `hs_bf16` to HBM.

    Returns:
        `(q_fp8[:M], x_scale_col_major.t()[:M], ba_out, residual)`
        matching `fp8_quant_fusion.fused_add_rmsnorm_group128_fp8` TMA scale layout
        (`stride == (1, M_pad)`).
    """
    if not supports_fused_norm_ba_layout(x, residual, norm_w, w_ba):
        raise ValueError(
            "Unsupported layout for launch_fused_gemma_add_rmsnorm_fp8_and_ba: "
            "requires 16B-aligned contiguous CUDA BF16 tensors with H=5120 and 1 <= N <= 64"
        )
    m = int(x.shape[0])
    n_ba = int(w_ba.shape[0])
    m_pad = compute_m_pad(m)
    bm = select_fused_block_m(m) if int(block_m) == 0 else int(block_m)
    if bm not in VALID_FUSED_BLOCK_M:
        raise ValueError(f"block_m must be 0 (auto) or in {VALID_FUSED_BLOCK_M}, got {block_m}")

    if out_q_fp8 is None:
        q_full = torch.empty((m_pad, HIDDEN_SIZE_CUTE_5120), dtype=torch.float8_e4m3fn, device=x.device)
    else:
        if (
            out_q_fp8.device != x.device
            or out_q_fp8.dtype != torch.float8_e4m3fn
            or not out_q_fp8.is_contiguous()
            or tuple(out_q_fp8.shape) != (m_pad, HIDDEN_SIZE_CUTE_5120)
            or (int(out_q_fp8.data_ptr()) & 7) != 0
        ):
            raise ValueError(
                f"out_q_fp8 must be 8B-aligned contiguous [{m_pad}, {HIDDEN_SIZE_CUTE_5120}] float8_e4m3fn on {x.device}"
            )
        q_full = out_q_fp8
    if out_s_col is None:
        s_col = torch.empty((FP8_NUM_GROUPS_5120, m_pad), dtype=torch.float32, device=x.device)
    else:
        if (
            out_s_col.device != x.device
            or out_s_col.dtype != torch.float32
            or not out_s_col.is_contiguous()
            or tuple(out_s_col.shape) != (FP8_NUM_GROUPS_5120, m_pad)
        ):
            raise ValueError(
                f"out_s_col must be contiguous [{FP8_NUM_GROUPS_5120}, {m_pad}] float32 on {x.device}"
            )
        s_col = out_s_col
    if out_ba is None:
        ba_out = torch.empty((m, n_ba), dtype=torch.bfloat16, device=x.device)
    else:
        if (
            out_ba.device != x.device
            or out_ba.dtype != torch.bfloat16
            or not out_ba.is_contiguous()
            or tuple(out_ba.shape) != (m, n_ba)
        ):
            raise ValueError(f"out_ba must be contiguous [{m}, {n_ba}] bfloat16 on {x.device}")
        ba_out = out_ba

    has_res = residual is not None
    lib = _get_cuda_lib()
    stream_ptr = _current_cuda_stream_ptr(x.device)
    rc = lib.launch_fused_gemma_add_rmsnorm_fp8_and_ba_raw(
        int(x.data_ptr()),
        int(residual.data_ptr()) if has_res else 0,
        1 if has_res else 0,
        int(norm_w.data_ptr()),
        int(w_ba.data_ptr()),
        int(q_full.data_ptr()),
        int(s_col.data_ptr()),
        int(ba_out.data_ptr()),
        m,
        m_pad,
        n_ba,
        float(eps),
        1 if add_one_to_weight else 0,
        1 if use_approx_rsqrt else 0,
        int(bm),
        stream_ptr,
    )
    if rc != 0:
        raise RuntimeError(f"launch_fused_gemma_add_rmsnorm_fp8_and_ba_raw failed with rc={rc}")
    return q_full[:m], s_col.t()[:m], ba_out, residual


def launch_fast_in_proj_ba_bf16(
    x: Tensor,
    w_ba: Tensor,
    *,
    out: Optional[Tensor] = None,
    variant: str = "auto",
) -> Tensor:
    """Launch standalone single-kernel, non-split-K Hopper BF16 `x[M, K] @ w_ba[N, K]^T`."""
    if variant not in VALID_STANDALONE_VARIANTS:
        raise ValueError(f"variant must be one of {VALID_STANDALONE_VARIANTS}, got {variant!r}")
    if (
        not getattr(x, "is_cuda", False)
        or not getattr(w_ba, "is_cuda", False)
        or getattr(x, "device", None) != getattr(w_ba, "device", None)
    ):
        raise ValueError("x and w_ba must be on the same CUDA device")
    if torch is not None and (x.dtype != torch.bfloat16 or w_ba.dtype != torch.bfloat16):
        raise ValueError("x and w_ba must be bfloat16")
    if getattr(x, "ndim", len(x.shape)) != 2 or getattr(w_ba, "ndim", len(w_ba.shape)) != 2:
        raise ValueError("x and w_ba must be 2D tensors")
    m, k = int(x.shape[0]), int(x.shape[1])
    n_ba, k_w = int(w_ba.shape[0]), int(w_ba.shape[1])
    if m <= 0 or n_ba <= 0 or k != k_w or k <= 0 or (k & 31) != 0:
        raise ValueError(f"Expected matching K % 32 == 0, got x={tuple(x.shape)}, w_ba={tuple(w_ba.shape)}")
    if not x.is_contiguous() or not w_ba.is_contiguous():
        raise ValueError("x and w_ba must be contiguous")
    if ((int(x.data_ptr()) | int(w_ba.data_ptr())) & 15) != 0:
        raise ValueError("x and w_ba must be 16-byte aligned")

    chosen = select_standalone_variant(m, n_ba) if variant == "auto" else variant
    if chosen == "n_parallel" and m > 16:
        raise ValueError(f"variant='n_parallel' only supports M <= 16, got M={m}")

    if out is None:
        ba_out = torch.empty((m, n_ba), dtype=torch.bfloat16, device=x.device)
    else:
        if (
            out.device != x.device
            or (torch is not None and out.dtype != torch.bfloat16)
            or not out.is_contiguous()
            or tuple(out.shape) != (m, n_ba)
        ):
            raise ValueError(f"out must be contiguous [{m}, {n_ba}] bfloat16 on {x.device}")
        ba_out = out

    lib = _get_cuda_lib()
    stream_ptr = _current_cuda_stream_ptr(x.device)
    rc = lib.launch_fast_in_proj_ba_bf16_raw(
        int(x.data_ptr()),
        int(w_ba.data_ptr()),
        int(ba_out.data_ptr()),
        m,
        n_ba,
        k,
        int(_VARIANT_TO_ID[chosen]),
        stream_ptr,
    )
    if rc != 0:
        raise RuntimeError(f"launch_fast_in_proj_ba_bf16_raw failed with rc={rc}")
    return ba_out
