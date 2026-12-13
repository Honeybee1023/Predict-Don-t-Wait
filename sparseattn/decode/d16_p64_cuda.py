"""High-throughput Hopper SM90 CUDA D=16 page-size=64 FP8 Indexer scorer.

Uses register-pinned Q/W across pages, coalesced 128B `ld.global.cs.u32` K loads
(zero warp shuffles for K, zero SMEM reads in the hot loop), hardware
`cvt.rn.f16x2.e4m3x2`, and FP16-accumulated `mma.sync.aligned.m16n8k16` +
packed `half2` (`__hmax2`/`__hfma2`) ReLU epilogue.

Matches `_w7_inkling_score_balanced_fp8_kernel` (ACT_MODE=0 ReLU, page_size=64,
G_LOCAL=1, K_GROUPS=1, D=16, HAS_INKLING=False) for both serial and sliced
execution, writing `sc_bf16`, optional `sm_f32` (8 samples per 128 tokens) for
`fast_paged_sr_dtype_launch`, and optional free dual-output `chunk_max_out`
(`float32` `[BS, max_chunks]` for `chunk_g in {16, 64}`, computed in registers
from `__bfloat162float(bf)` with zero extra global reads) for 2-stage
coarse-to-fine exact Top-K (`c2f_topk_cuda.py`).
"""

from __future__ import annotations

import ctypes
import math
import os
import struct
from pathlib import Path
from typing import Any, Optional, Sequence, Tuple

from sparseattn.decode._cuda_jit import build_and_load_cuda_so, build_nvcc_cmd

try:
    import torch
    from torch import Tensor
except ImportError:  # pragma: no cover - CPU-only login environments without PyTorch
    torch = None  # type: ignore[assignment]
    Tensor = Any  # type: ignore[misc,assignment]

_CUDA_SRC = r"""
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <math.h>

__device__ __forceinline__ uint32_t cvt_fp8x2_to_fp16x2(uint16_t x) {
    uint32_t out;
    asm volatile("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(out) : "h"(x));
    return out;
}

__device__ __forceinline__ void mma_m16n8k16_f16_f16(
    uint32_t &d01, uint32_t &d23,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    uint32_t z = 0u;
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
        "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%8, %9};\n"
        : "=r"(d01), "=r"(d23)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "r"(z), "r"(z)
    );
}

// Convert IQ [BS, Q_PER_REQ, R_ACT, 16] bf16 + IW [BS, Q_PER_REQ, R_ACT] fp32
// into Q_H [BS, Q_PER_REQ, R_PAD, 16] fp16 (scaled by q_mul) + W_H [BS, Q_PER_REQ, R_PAD] fp16.
// Zero-pads r >= R_ACT. Tiny launch: BS * Q_PER_REQ blocks (e.g. 256 blocks, <2us).
__global__ void prep_d16_qw_fp16_kernel(
    const __nv_bfloat16* __restrict__ IQ,   // [BS * Q_PER_REQ, R_ACT, 16]
    const float* __restrict__ IW,           // [BS * Q_PER_REQ, R_ACT]
    __half* __restrict__ Q_H,               // [BS * Q_PER_REQ, R_PAD, 16]
    __half* __restrict__ W_H,               // [BS * Q_PER_REQ, R_PAD]
    int N_TOK, int R_ACT, int R_PAD, float q_mul
) {
    int tok = blockIdx.x;
    if (tok >= N_TOK) return;
    int tid = threadIdx.x;
    int total_q = R_PAD * 16;
    for (int i = tid; i < total_q; i += blockDim.x) {
        int r = i >> 4;
        int d = i & 15;
        float v = 0.0f;
        if (r < R_ACT) {
            v = __bfloat162float(IQ[((size_t)tok * R_ACT + r) * 16 + d]) * q_mul;
        }
        Q_H[((size_t)tok * R_PAD + r) * 16 + d] = __float2half(v);
    }
    for (int r = tid; r < R_PAD; r += blockDim.x) {
        float w = (r < R_ACT) ? IW[(size_t)tok * R_ACT + r] : 0.0f;
        W_H[(size_t)tok * R_PAD + r] = __float2half(w);
    }
}

// Compute active page prefix sum [BS + 1] (1 page = 64 tokens) for ragged batches.
// Single block (BS <= 256).
__global__ void build_d16_page_prefix_kernel(
    const int32_t* __restrict__ RAW_SEQ_LENS,
    const int32_t* __restrict__ TOTAL_LENS,
    int32_t* __restrict__ PAGE_PREFIX,
    int BS, int K_EFF
) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        int32_t acc = 0;
        PAGE_PREFIX[0] = 0;
        for (int b = 0; b < BS; ++b) {
            int32_t rsl = (RAW_SEQ_LENS != nullptr) ? RAW_SEQ_LENS[b] : 1;
            int32_t tl = TOTAL_LENS[b];
            int32_t np = (rsl > 0 && tl > K_EFF) ? ((tl + 63) >> 6) : 0;
            acc += np;
            PAGE_PREFIX[b + 1] = acc;
        }
    }
}

__device__ __forceinline__ uint32_t d16_ordered_bf16_u32(uint16_t raw) {
    uint32_t r = (uint32_t)raw;
    if ((r & 0x7FFFu) > 0x7F80u) return 0u;  // NaN -> 0 (loses to every non-NaN incl. -inf=0x007F)
    return (r & 0x8000u) ? ((~r) & 0xFFFFu) : (r | 0x8000u);
}

__device__ __forceinline__ float d16_ordered_bf16_to_f32(uint32_t ord) {
    if (ord == 0u) return __uint_as_float(0x7FC00000u);  // quiet NaN if all 16 lanes were NaN
    uint32_t raw = (ord >= 0x8000u) ? (ord & 0x7FFFu) : ((~ord) & 0xFFFFu);
    return __uint_as_float(raw << 16);
}

__device__ __forceinline__ uint32_t d16_warp16_max_u32(uint32_t ord) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    return __reduce_max_sync(0x0000ffffu, ord);
#else
    ord = max(ord, __shfl_xor_sync(0x0000ffffu, ord, 8));
    ord = max(ord, __shfl_xor_sync(0x0000ffffu, ord, 4));
    ord = max(ord, __shfl_xor_sync(0x0000ffffu, ord, 2));
    ord = max(ord, __shfl_xor_sync(0x0000ffffu, ord, 1));
    return ord;
#endif
}

// Independent 4-warp (128-thread) named barriers for sub_pg 0 and sub_pg 1 so the
// two pages in a CTA never stall each other inside the 2-stage pipelined fast loop.
__device__ __forceinline__ void d16_sync_page_warps(int sub_pg) {
    if (sub_pg == 0) {
        asm volatile("bar.sync 1, 128;" ::: "memory");
    } else {
        asm volatile("bar.sync 2, 128;" ::: "memory");
    }
}

// L2-cached, L1-bypassed (cache-global) stores for chunk_max_out: keeps L1 clean for
// rtt_row/K while landing chunk_max_out warm in L2 for the immediately following C2F Top-K.
__device__ __forceinline__ void d16_st_cg_f4(float* ptr, float4 v) {
    asm volatile(
        "st.global.cg.v4.f32 [%0], {%1, %2, %3, %4};"
        :: "l"(ptr), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w)
        : "memory"
    );
}

__device__ __forceinline__ void d16_st_cg_f1(float* ptr, float v) {
    asm volatile(
        "st.global.cg.f32 [%0], %1;"
        :: "l"(ptr), "f"(v)
        : "memory"
    );
}

// Persistent balanced D=16 page-64 FP8 scorer with optional free dual-output `CHUNK_MAX_OUT`.
// 8 warps (256 threads) per CTA -> 2 pages (128 tokens) per inner step.
// CHUNK_G == 0  : full-token `sc_bf16` + optional `sm_f32` (zero extra overhead).
// CHUNK_G == 16 : ALSO writes `chunk_max_out[b, lp*4 + 0..3]` via SM90 `redux.sync.max.u32`
//                 + per-page `bar.sync 1/2, 128` + single coalesced 16B `st.global.cg.v4.f32`.
// CHUNK_G == 64 : ALSO writes `chunk_max_out[b, lp]` via SM90 `redux.sync.max.u32`
//                 + per-page `bar.sync 1/2, 128` + `st.global.cg.f32`.
template<int R_PAD, int Q_PER_REQ, bool USE_K_SCALE, int CHUNK_G>
__global__ void __launch_bounds__(256, (R_PAD == 32 && Q_PER_REQ == 4) ? 2 : 4)
d16_p64_score_ragged_kernel(
    const __half* __restrict__ Q_H,            // [BS, Q_PER_REQ, R_PAD, 16]
    const __half* __restrict__ W_H,            // [BS, Q_PER_REQ, R_PAD]
    const uint8_t* __restrict__ IK_POOL,       // [POOL_SLOTS, 16] (page_size=64 contiguous)
    const float* __restrict__ IK_SCALES,       // [POOL_SLOTS] (only if USE_K_SCALE)
    const int32_t* __restrict__ REQ_POOL_IDX,  // [BS]
    const int32_t* __restrict__ TOTAL_LENS,    // [BS]
    const int32_t* __restrict__ PAGE_PREFIX,   // [BS + 1]
    const int32_t* __restrict__ REQ_TO_TOKEN,  // [MAX_REQS, RTT_STRIDE]
    __nv_bfloat16* __restrict__ SC_BF16,       // [BS, SCORE_STRIDE]
    float* __restrict__ SM_F32,                // [BS, SAMPLE_STRIDE] (nullable)
    float* __restrict__ CHUNK_MAX_OUT,         // [BS, CHUNK_STRIDE] (only if CHUNK_G in {16, 64})
    int BS, int RTT_STRIDE, int SCORE_STRIDE, int SAMPLE_STRIDE,
    int CHUNK_STRIDE,
    int SINK_TOKENS, int LOCAL_WINDOW,
    int SLICE_ID, int NUM_SLICES
) {
    static_assert(CHUNK_G == 0 || CHUNK_G == 16 || CHUNK_G == 64, "CHUNK_G must be 0, 16, or 64");
    constexpr int NR = R_PAD / 8;
    int total_pages = PAGE_PREFIX[BS];
    if (total_pages <= 0) return;

    int slice_start = (int)(((int64_t)total_pages * SLICE_ID) / NUM_SLICES);
    int slice_end   = (int)(((int64_t)total_pages * (SLICE_ID + 1)) / NUM_SLICES);
    int slice_pages = slice_end - slice_start;
    if (slice_pages <= 0) return;

    // Exact balanced partitioning in 2-page chunks (each CTA processes 2 pages = 128 tokens across 8 warps)
    int num_ctas = gridDim.x;
    int n_pairs = (slice_pages + 1) >> 1;
    int base_pairs = n_pairs / num_ctas;
    int rem_pairs  = n_pairs % num_ctas;
    int bid = blockIdx.x;
    int pair_start = bid * base_pairs + min(bid, rem_pairs);
    int pair_cnt   = base_pairs + (bid < rem_pairs ? 1 : 0);
    if (pair_cnt <= 0) return;
    int p_start = slice_start + pair_start * 2;
    int p_end   = min(p_start + pair_cnt * 2, slice_end);
    if (p_start >= p_end) return;

    // 16B-aligned double-buffered 64B SMEM scratch for CHUNK_G in {16, 64} (4 warps per 64-token page).
    alignas(16) __shared__ float smem_pg_max[2][2][4];
    int ping = 0;

    int tid = threadIdx.x;
    int warp_id = tid >> 5;     // 0..7
    int lane = tid & 31;
    int group_id = lane >> 2;   // 0..7
    int tid_in_grp = lane & 3;  // 0..3
    int sub_pg = warp_id >> 2;  // 0 or 1
    int sub_w  = warp_id & 3;   // 0..3

    uint32_t reg_b0[Q_PER_REQ][NR];
    uint32_t reg_b1[Q_PER_REQ][NR];
    __half2  reg_w2[Q_PER_REQ][NR];
    const __half2 zero2 = __float2half2_rn(0.0f);

    int b_p0 = 0;
    int b_p1 = 0;
    int tl = 0;
    int local_thresh = 0;
    const int32_t* rtt_row = nullptr;
    __nv_bfloat16* sc_row = nullptr;
    float* sm_row = nullptr;
    float* cmax_row = nullptr;
    bool cmax_aligned16 = false;

    auto load_req = [&](int b) {
        b_p0 = PAGE_PREFIX[b];
        b_p1 = PAGE_PREFIX[b + 1];
        int req_idx = REQ_POOL_IDX[b];
        tl = TOTAL_LENS[b];
        local_thresh = (tl - Q_PER_REQ) - LOCAL_WINDOW;
        rtt_row = REQ_TO_TOKEN + (size_t)req_idx * RTT_STRIDE;
        sc_row = SC_BF16 + (size_t)b * SCORE_STRIDE;
        sm_row = (SM_F32 != nullptr) ? (SM_F32 + (size_t)b * SAMPLE_STRIDE) : nullptr;
        if constexpr (CHUNK_G == 16 || CHUNK_G == 64) {
            cmax_row = (CHUNK_MAX_OUT != nullptr) ? (CHUNK_MAX_OUT + (size_t)b * CHUNK_STRIDE) : nullptr;
            if constexpr (CHUNK_G == 16) {
                cmax_aligned16 = (cmax_row != nullptr) && ((((uintptr_t)cmax_row) & 15u) == 0u);
            }
        }
        const uint32_t* q_req = reinterpret_cast<const uint32_t*>(Q_H + (size_t)b * (Q_PER_REQ * R_PAD * 16));
        const __half2*  w_req = reinterpret_cast<const __half2*>(W_H + (size_t)b * (Q_PER_REQ * R_PAD));
        #pragma unroll
        for (int qi = 0; qi < Q_PER_REQ; ++qi) {
            #pragma unroll
            for (int ri = 0; ri < NR; ++ri) {
                int q_row = qi * R_PAD + ri * 8 + group_id;
                reg_b0[qi][ri] = q_req[q_row * 8 + 2 * tid_in_grp];
                reg_b1[qi][ri] = q_req[q_row * 8 + 2 * tid_in_grp + 1];
                reg_w2[qi][ri] = w_req[(qi * R_PAD + ri * 8) / 2 + tid_in_grp];
            }
        }
    };

    auto find_req = [&](int p_global) -> int {
        int lo = 0, hi = BS - 1;
        while (lo < hi) {
            int mid = (lo + hi + 1) >> 1;
            if (PAGE_PREFIX[mid] <= p_global) lo = mid;
            else hi = mid - 1;
        }
        return lo;
    };

    auto score_and_store_pair = [&](uint32_t kr0, uint32_t kr1, int lp, int32_t slot0) {
        uint32_t a0 = cvt_fp8x2_to_fp16x2((uint16_t)(kr0 & 0xffffu));
        uint32_t a2 = cvt_fp8x2_to_fp16x2((uint16_t)(kr0 >> 16));
        uint32_t a1 = cvt_fp8x2_to_fp16x2((uint16_t)(kr1 & 0xffffu));
        uint32_t a3 = cvt_fp8x2_to_fp16x2((uint16_t)(kr1 >> 16));

        __half2 max01 = zero2;
        #pragma unroll
        for (int qi = 0; qi < Q_PER_REQ; ++qi) {
            __half2 acc0 = zero2;
            __half2 acc1 = zero2;
            #pragma unroll
            for (int ri = 0; ri < NR; ++ri) {
                uint32_t d01, d23;
                mma_m16n8k16_f16_f16(d01, d23, a0, a1, a2, a3, reg_b0[qi][ri], reg_b1[qi][ri]);
                __half2 h01 = __hmax2(*reinterpret_cast<__half2*>(&d01), zero2);
                __half2 h23 = __hmax2(*reinterpret_cast<__half2*>(&d23), zero2);
                acc0 = __hfma2(h01, reg_w2[qi][ri], acc0);
                acc1 = __hfma2(h23, reg_w2[qi][ri], acc1);
            }
            __half2 s01 = __halves2half2(
                __hadd(__low2half(acc0), __high2half(acc0)),
                __hadd(__low2half(acc1), __high2half(acc1))
            );
            s01 = __hadd2(s01, __shfl_xor_sync(0xffffffff, s01, 1));
            s01 = __hadd2(s01, __shfl_xor_sync(0xffffffff, s01, 2));
            max01 = (qi == 0) ? s01 : __hmax2(max01, s01);
        }

        __half2 v01 = __shfl_sync(0xffffffff, max01, (lane & 7) * 4);
        float val_out = (lane < 8) ? __half2float(__low2half(v01)) : __half2float(__high2half(v01));
        if (lane < 16) {
            int pos = lp * 64 + sub_w * 16 + lane;
            if constexpr (USE_K_SCALE) {
                val_out *= IK_SCALES[(int64_t)slot0 + sub_w * 16 + lane];
            }
            if (pos >= tl) {
                val_out = -INFINITY;
            } else if (pos < SINK_TOKENS || pos > local_thresh) {
                val_out = 1.0e30f;
            }
            __nv_bfloat16 bf = __float2bfloat16(val_out);
            uint16_t bf_u16 = *reinterpret_cast<uint16_t*>(&bf);
            uint16_t bf_hi = __shfl_down_sync(0x0000ffffu, bf_u16, 1);
            if (((lane & 1) == 0) && (pos + 1 < SCORE_STRIDE)) {
                uint32_t packed = ((uint32_t)bf_hi << 16) | (uint32_t)bf_u16;
                *reinterpret_cast<uint32_t*>(sc_row + pos) = packed;
            } else if ((pos < SCORE_STRIDE) && (pos + 1 >= SCORE_STRIDE)) {
                sc_row[pos] = bf;
            }
            if (((lp & 1) == 0) && sub_w == 0 && lane < 8 && pos < SCORE_STRIDE) {
                int sm_idx = (lp >> 1) * 8 + lane;
                if (sm_row != nullptr && sm_idx < SAMPLE_STRIDE) {
                    sm_row[sm_idx] = __bfloat162float(bf);
                }
            }
            if constexpr (CHUNK_G == 16) {
                uint32_t ord_max = d16_warp16_max_u32(d16_ordered_bf16_u32(bf_u16));
                if (lane == 0 && cmax_row != nullptr) {
                    int c_idx = lp * 4 + sub_w;
                    if (c_idx < CHUNK_STRIDE) {
                        d16_st_cg_f1(cmax_row + c_idx, d16_ordered_bf16_to_f32(ord_max));
                    }
                }
            } else if constexpr (CHUNK_G == 64) {
                uint32_t ord_max = d16_warp16_max_u32(d16_ordered_bf16_u32(bf_u16));
                if (lane == 0) {
                    smem_pg_max[ping][sub_pg][sub_w] = d16_ordered_bf16_to_f32(ord_max);
                }
            }
        }
        if constexpr (CHUNK_G == 64) {
            d16_sync_page_warps(sub_pg);
            if (sub_w == 0 && lane == 0 && cmax_row != nullptr) {
                float4 v4 = *reinterpret_cast<const float4*>(&smem_pg_max[ping][sub_pg][0]);
                float pmax = fmaxf(fmaxf(v4.x, v4.y), fmaxf(v4.z, v4.w));
                if (lp < CHUNK_STRIDE) {
                    d16_st_cg_f1(cmax_row + lp, pmax);
                }
            }
            ping ^= 1;
        }
    };

    int p = p_start;
    while (p < p_end) {
        if (p >= b_p1) {
            load_req(find_req(p));
        }
        int seg_end = min(p_end, b_p1);

        // 2-stage register software-pipelined loop (2 pages = 128 tokens/step, zero register spills at R=16 Q=4)
        // Only runs for interior pages strictly below the final partial/causal page (seg_end - 2 >= b_p1 - 1 guarded by tail check).
        int fast_end = min(seg_end, b_p1 - 1);
        if (p + 2 <= fast_end) {
            int lp_cur = (p - b_p0) + sub_pg;
            int32_t slot0_cur = rtt_row[(size_t)lp_cur * 64];
            const uint8_t* k_base = IK_POOL + ((int64_t)slot0_cur + sub_w * 16) * 16;
            const uint32_t* p0 = reinterpret_cast<const uint32_t*>(k_base + group_id * 16 + tid_in_grp * 4);
            const uint32_t* p1 = reinterpret_cast<const uint32_t*>(k_base + (group_id + 8) * 16 + tid_in_grp * 4);
            uint32_t kr0_cur, kr1_cur;
            asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(kr0_cur) : "l"(p0));
            asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(kr1_cur) : "l"(p1));

            while (p + 4 <= fast_end) {
                int lp_nxt = lp_cur + 2;
                int32_t slot0_nxt = rtt_row[(size_t)lp_nxt * 64];
                const uint8_t* k_base_n = IK_POOL + ((int64_t)slot0_nxt + sub_w * 16) * 16;
                const uint32_t* p0_n = reinterpret_cast<const uint32_t*>(k_base_n + group_id * 16 + tid_in_grp * 4);
                const uint32_t* p1_n = reinterpret_cast<const uint32_t*>(k_base_n + (group_id + 8) * 16 + tid_in_grp * 4);
                uint32_t kr0_nxt, kr1_nxt;
                asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(kr0_nxt) : "l"(p0_n));
                asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(kr1_nxt) : "l"(p1_n));

                score_and_store_pair(kr0_cur, kr1_cur, lp_cur, slot0_cur);

                kr0_cur = kr0_nxt;
                kr1_cur = kr1_nxt;
                lp_cur = lp_nxt;
                slot0_cur = slot0_nxt;
                p += 2;
            }
            score_and_store_pair(kr0_cur, kr1_cur, lp_cur, slot0_cur);
            p += 2;
        }

        // Tail loop (1..2 pages remaining in segment, including final causal/partial page)
        int first_q_pos = tl - Q_PER_REQ;
        while (p < seg_end) {
            int p_my = p + sub_pg;
            int lp = p_my - b_p0;
            float cmax16 = -INFINITY;
            if (p_my < seg_end) {
                int64_t slot0 = (int64_t)rtt_row[(size_t)lp * 64];
                int64_t sb = slot0 + sub_w * 16;
                int base_pos = lp * 64 + sub_w * 16;

                uint32_t kr0 = 0u, kr1 = 0u;
                if (slot0 >= 0) {
                    const uint8_t* k_base = IK_POOL + sb * 16;
                    const uint32_t* p0 = reinterpret_cast<const uint32_t*>(k_base + group_id * 16 + tid_in_grp * 4);
                    const uint32_t* p1 = reinterpret_cast<const uint32_t*>(k_base + (group_id + 8) * 16 + tid_in_grp * 4);
                    asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(kr0) : "l"(p0));
                    asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(kr1) : "l"(p1));
                }

                uint32_t a0 = cvt_fp8x2_to_fp16x2((uint16_t)(kr0 & 0xffffu));
                uint32_t a2 = cvt_fp8x2_to_fp16x2((uint16_t)(kr0 >> 16));
                uint32_t a1 = cvt_fp8x2_to_fp16x2((uint16_t)(kr1 & 0xffffu));
                uint32_t a3 = cvt_fp8x2_to_fp16x2((uint16_t)(kr1 >> 16));

                float max_row0 = -INFINITY;
                float max_row1 = -INFINITY;
                int tok0 = base_pos + group_id;
                int tok1 = base_pos + group_id + 8;

                #pragma unroll
                for (int qi = 0; qi < Q_PER_REQ; ++qi) {
                    __half2 acc0 = zero2;
                    __half2 acc1 = zero2;
                    #pragma unroll
                    for (int ri = 0; ri < NR; ++ri) {
                        uint32_t d01, d23;
                        mma_m16n8k16_f16_f16(d01, d23, a0, a1, a2, a3, reg_b0[qi][ri], reg_b1[qi][ri]);
                        __half2 h01 = __hmax2(*reinterpret_cast<__half2*>(&d01), zero2);
                        __half2 h23 = __hmax2(*reinterpret_cast<__half2*>(&d23), zero2);
                        acc0 = __hfma2(h01, reg_w2[qi][ri], acc0);
                        acc1 = __hfma2(h23, reg_w2[qi][ri], acc1);
                    }
                    __half2 s01 = __halves2half2(
                        __hadd(__low2half(acc0), __high2half(acc0)),
                        __hadd(__low2half(acc1), __high2half(acc1))
                    );
                    s01 = __hadd2(s01, __shfl_xor_sync(0xffffffff, s01, 1));
                    s01 = __hadd2(s01, __shfl_xor_sync(0xffffffff, s01, 2));
                    float s0 = __half2float(__low2half(s01));
                    float s1 = __half2float(__high2half(s01));
                    int q_pos = first_q_pos + qi;
                    if (tok0 <= q_pos) max_row0 = fmaxf(max_row0, s0);
                    if (tok1 <= q_pos) max_row1 = fmaxf(max_row1, s1);
                }

                float v0 = __shfl_sync(0xffffffff, max_row0, (lane & 7) * 4);
                float v1 = __shfl_sync(0xffffffff, max_row1, (lane & 7) * 4);
                float val_out = (lane < 8) ? v0 : v1;
                if (lane < 16) {
                    int pos = base_pos + lane;
                    uint32_t ord_u32 = 0x007Fu;  // -INFINITY default if pos >= SCORE_STRIDE
                    if constexpr (USE_K_SCALE) {
                        if (slot0 >= 0 && pos < tl) {
                            val_out *= IK_SCALES[sb + lane];
                        }
                    }
                    if (pos >= tl) {
                        val_out = -INFINITY;
                    } else if (pos < SINK_TOKENS || pos > local_thresh) {
                        val_out = 1.0e30f;
                    }
                    if (pos < SCORE_STRIDE) {
                        __nv_bfloat16 bf = __float2bfloat16(val_out);
                        uint16_t bf_u16 = *reinterpret_cast<uint16_t*>(&bf);
                        sc_row[pos] = bf;
                        if constexpr (CHUNK_G == 16 || CHUNK_G == 64) {
                            ord_u32 = d16_ordered_bf16_u32(bf_u16);
                        }
                        if (((lp & 1) == 0) && sub_w == 0 && lane < 8) {
                            int sm_idx = (lp >> 1) * 8 + lane;
                            if (sm_row != nullptr && sm_idx < SAMPLE_STRIDE) {
                                sm_row[sm_idx] = __bfloat162float(bf);
                            }
                        }
                    }
                    if constexpr (CHUNK_G == 16 || CHUNK_G == 64) {
                        uint32_t ord_max = d16_warp16_max_u32(ord_u32);
                        if (lane == 0) {
                            cmax16 = d16_ordered_bf16_to_f32(ord_max);
                        }
                    }
                }
            }
            if constexpr (CHUNK_G == 16) {
                if (p_my < seg_end && lane == 0 && cmax_row != nullptr) {
                    int c_idx = lp * 4 + sub_w;
                    if (c_idx < CHUNK_STRIDE) {
                        d16_st_cg_f1(cmax_row + c_idx, cmax16);
                    }
                }
            }
            if constexpr (CHUNK_G == 64) {
                if (lane == 0) {
                    smem_pg_max[ping][sub_pg][sub_w] = cmax16;
                }
                __syncthreads();
                if (p_my < seg_end && sub_w == 0 && lane == 0 && cmax_row != nullptr) {
                    float4 v4 = *reinterpret_cast<const float4*>(&smem_pg_max[ping][sub_pg][0]);
                    float pmax = fmaxf(fmaxf(v4.x, v4.y), fmaxf(v4.z, v4.w));
                    int chunk_idx = lp;
                    if (chunk_idx < CHUNK_STRIDE) {
                        d16_st_cg_f1(cmax_row + chunk_idx, pmax);
                    }
                }
                ping ^= 1;
            }
            p = min(p + 2, seg_end);
        }
    }
}

extern "C" int d16_prep_qw_and_prefix(
    const void* iq_bf16, const void* iw_f32,
    void* q_h_out, void* w_h_out,
    const void* raw_seq_lens, const void* total_lens,
    void* page_prefix_out,
    int bs, int q_per_req, int r_act, int r_pad, int k_eff,
    float q_mul, cudaStream_t stream
) {
    int n_tok = bs * q_per_req;
    if (n_tok > 0) {
        prep_d16_qw_fp16_kernel<<<n_tok, 128, 0, stream>>>(
            (const __nv_bfloat16*)iq_bf16, (const float*)iw_f32,
            (__half*)q_h_out, (__half*)w_h_out,
            n_tok, r_act, r_pad, q_mul
        );
    }
    build_d16_page_prefix_kernel<<<1, 1, 0, stream>>>(
        (const int32_t*)raw_seq_lens, (const int32_t*)total_lens,
        (int32_t*)page_prefix_out, bs, k_eff
    );
    return (int)cudaGetLastError();
}

template<int R_PAD, int Q_PER_REQ, int CHUNK_G>
static void dispatch_scale(
    bool use_k_scale, int grid, cudaStream_t stream,
    const __half* q_h, const __half* w_h, const uint8_t* ik_pool, const float* ik_scales,
    const int32_t* req_pool_idx, const int32_t* total_lens, const int32_t* page_prefix,
    const int32_t* req_to_token, __nv_bfloat16* sc_bf16, float* sm_f32, float* chunk_max_out,
    int bs, int rtt_stride, int score_stride, int sample_stride, int chunk_stride,
    int sink_tokens, int local_window, int slice_id, int num_slices
) {
    if (use_k_scale) {
        d16_p64_score_ragged_kernel<R_PAD, Q_PER_REQ, true, CHUNK_G><<<grid, 256, 0, stream>>>(
            q_h, w_h, ik_pool, ik_scales, req_pool_idx, total_lens, page_prefix,
            req_to_token, sc_bf16, sm_f32, chunk_max_out,
            bs, rtt_stride, score_stride, sample_stride, chunk_stride,
            sink_tokens, local_window, slice_id, num_slices
        );
    } else {
        d16_p64_score_ragged_kernel<R_PAD, Q_PER_REQ, false, CHUNK_G><<<grid, 256, 0, stream>>>(
            q_h, w_h, ik_pool, ik_scales, req_pool_idx, total_lens, page_prefix,
            req_to_token, sc_bf16, sm_f32, chunk_max_out,
            bs, rtt_stride, score_stride, sample_stride, chunk_stride,
            sink_tokens, local_window, slice_id, num_slices
        );
    }
}

template<int CHUNK_G>
static int dispatch_rq(
    int r_pad, int q_per_req, bool use_k_scale, int grid, cudaStream_t stream,
    const __half* q_h, const __half* w_h, const uint8_t* ik_pool, const float* ik_scales,
    const int32_t* req_pool_idx, const int32_t* total_lens, const int32_t* page_prefix,
    const int32_t* req_to_token, __nv_bfloat16* sc_bf16, float* sm_f32, float* chunk_max_out,
    int bs, int rtt_stride, int score_stride, int sample_stride, int chunk_stride,
    int sink_tokens, int local_window, int slice_id, int num_slices
) {
    if (r_pad == 8 && q_per_req == 4) {
        dispatch_scale<8, 4, CHUNK_G>(use_k_scale, grid, stream, q_h, w_h, ik_pool, ik_scales, req_pool_idx, total_lens, page_prefix, req_to_token, sc_bf16, sm_f32, chunk_max_out, bs, rtt_stride, score_stride, sample_stride, chunk_stride, sink_tokens, local_window, slice_id, num_slices);
    } else if (r_pad == 16 && q_per_req == 4) {
        dispatch_scale<16, 4, CHUNK_G>(use_k_scale, grid, stream, q_h, w_h, ik_pool, ik_scales, req_pool_idx, total_lens, page_prefix, req_to_token, sc_bf16, sm_f32, chunk_max_out, bs, rtt_stride, score_stride, sample_stride, chunk_stride, sink_tokens, local_window, slice_id, num_slices);
    } else if (r_pad == 32 && q_per_req == 4) {
        dispatch_scale<32, 4, CHUNK_G>(use_k_scale, grid, stream, q_h, w_h, ik_pool, ik_scales, req_pool_idx, total_lens, page_prefix, req_to_token, sc_bf16, sm_f32, chunk_max_out, bs, rtt_stride, score_stride, sample_stride, chunk_stride, sink_tokens, local_window, slice_id, num_slices);
    } else if (r_pad == 8 && q_per_req == 1) {
        dispatch_scale<8, 1, CHUNK_G>(use_k_scale, grid, stream, q_h, w_h, ik_pool, ik_scales, req_pool_idx, total_lens, page_prefix, req_to_token, sc_bf16, sm_f32, chunk_max_out, bs, rtt_stride, score_stride, sample_stride, chunk_stride, sink_tokens, local_window, slice_id, num_slices);
    } else if (r_pad == 16 && q_per_req == 1) {
        dispatch_scale<16, 1, CHUNK_G>(use_k_scale, grid, stream, q_h, w_h, ik_pool, ik_scales, req_pool_idx, total_lens, page_prefix, req_to_token, sc_bf16, sm_f32, chunk_max_out, bs, rtt_stride, score_stride, sample_stride, chunk_stride, sink_tokens, local_window, slice_id, num_slices);
    } else if (r_pad == 32 && q_per_req == 1) {
        dispatch_scale<32, 1, CHUNK_G>(use_k_scale, grid, stream, q_h, w_h, ik_pool, ik_scales, req_pool_idx, total_lens, page_prefix, req_to_token, sc_bf16, sm_f32, chunk_max_out, bs, rtt_stride, score_stride, sample_stride, chunk_stride, sink_tokens, local_window, slice_id, num_slices);
    } else {
        return -1;
    }
    return 0;
}

extern "C" int d16_p64_score_launch(
    const void* q_h, const void* w_h, const void* ik_pool, const void* ik_scales,
    const void* req_pool_idx, const void* total_lens, const void* page_prefix,
    const void* req_to_token, void* sc_bf16, void* sm_f32, void* chunk_max_out,
    int bs, int rtt_stride, int score_stride, int sample_stride,
    int chunk_stride, int chunk_g,
    int sink_tokens, int local_window, int slice_id, int num_slices,
    int r_pad, int q_per_req, int use_k_scale, int grid, cudaStream_t stream
) {
    if (bs <= 0 || grid <= 0) return 0;
    if (num_slices <= 0 || slice_id < 0 || slice_id >= num_slices) return -2;
    if (score_stride < 0 || (score_stride & 1) != 0 || sample_stride < 0 || chunk_stride < 0) return -2;
    bool ks = (use_k_scale != 0);
    int rc = -1;
    if (chunk_g == 0) {
        rc = dispatch_rq<0>(
            r_pad, q_per_req, ks, grid, stream,
            (const __half*)q_h, (const __half*)w_h, (const uint8_t*)ik_pool, (const float*)ik_scales,
            (const int32_t*)req_pool_idx, (const int32_t*)total_lens, (const int32_t*)page_prefix,
            (const int32_t*)req_to_token, (__nv_bfloat16*)sc_bf16, (float*)sm_f32, nullptr,
            bs, rtt_stride, score_stride, sample_stride, 0,
            sink_tokens, local_window, slice_id, num_slices
        );
    } else if (chunk_g == 16) {
        if (chunk_max_out == nullptr) return -2;
        rc = dispatch_rq<16>(
            r_pad, q_per_req, ks, grid, stream,
            (const __half*)q_h, (const __half*)w_h, (const uint8_t*)ik_pool, (const float*)ik_scales,
            (const int32_t*)req_pool_idx, (const int32_t*)total_lens, (const int32_t*)page_prefix,
            (const int32_t*)req_to_token, (__nv_bfloat16*)sc_bf16, (float*)sm_f32, (float*)chunk_max_out,
            bs, rtt_stride, score_stride, sample_stride, chunk_stride,
            sink_tokens, local_window, slice_id, num_slices
        );
    } else if (chunk_g == 64) {
        if (chunk_max_out == nullptr) return -2;
        rc = dispatch_rq<64>(
            r_pad, q_per_req, ks, grid, stream,
            (const __half*)q_h, (const __half*)w_h, (const uint8_t*)ik_pool, (const float*)ik_scales,
            (const int32_t*)req_pool_idx, (const int32_t*)total_lens, (const int32_t*)page_prefix,
            (const int32_t*)req_to_token, (__nv_bfloat16*)sc_bf16, (float*)sm_f32, (float*)chunk_max_out,
            bs, rtt_stride, score_stride, sample_stride, chunk_stride,
            sink_tokens, local_window, slice_id, num_slices
        );
    } else {
        return -2;
    }
    if (rc != 0) return rc;
    return (int)cudaGetLastError();
}
"""

D16_CUDA_SRC: str = _CUDA_SRC

_LIB: Optional[ctypes.CDLL] = None
_LAST_PTXAS_LOG: str = ""


def compute_d16_chunk_stride(max_seq_len: int, chunk_g: int) -> int:
    """Compute chunk score stride `ceil(max_seq_len / chunk_g)` for `chunk_g in (16, 64)`."""
    if chunk_g not in (16, 64):
        raise ValueError(f"Unsupported chunk_g={chunk_g}; expected 16 or 64")
    if max_seq_len <= 0:
        return 0
    return (max_seq_len + chunk_g - 1) // chunk_g


_D16_EXTRA_NVCC_FLAGS: Tuple[str, ...] = ("--use_fast_math", "--ptxas-options=-v")


def _nvcc_build_cmd(cu_path: Path, so_path: Path, nvcc_bin: Optional[str] = None) -> list[str]:
    return build_nvcc_cmd(
        cu_path,
        so_path,
        arch="sm_90a",
        extra_nvcc_flags=_D16_EXTRA_NVCC_FLAGS,
        allow_fast_math=True,
        nvcc_bin=nvcc_bin,
    )


def get_last_ptxas_log() -> str:
    return _LAST_PTXAS_LOG


def _configure_lib_signatures(lib: ctypes.CDLL) -> ctypes.CDLL:
    lib.d16_prep_qw_and_prefix.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_float,
        ctypes.c_void_p,
    ]
    lib.d16_prep_qw_and_prefix.restype = ctypes.c_int
    lib.d16_p64_score_launch.argtypes = [
        ctypes.c_void_p,  # q_h
        ctypes.c_void_p,  # w_h
        ctypes.c_void_p,  # ik_pool
        ctypes.c_void_p,  # ik_scales
        ctypes.c_void_p,  # req_pool_idx
        ctypes.c_void_p,  # total_lens
        ctypes.c_void_p,  # page_prefix
        ctypes.c_void_p,  # req_to_token
        ctypes.c_void_p,  # sc_bf16
        ctypes.c_void_p,  # sm_f32 (nullable)
        ctypes.c_void_p,  # chunk_max_out (nullable)
        ctypes.c_int,     # bs
        ctypes.c_int,     # rtt_stride
        ctypes.c_int,     # score_stride
        ctypes.c_int,     # sample_stride
        ctypes.c_int,     # chunk_stride
        ctypes.c_int,     # chunk_g (0, 16, or 64)
        ctypes.c_int,     # sink_tokens
        ctypes.c_int,     # local_window
        ctypes.c_int,     # slice_id
        ctypes.c_int,     # num_slices
        ctypes.c_int,     # r_pad
        ctypes.c_int,     # q_per_req
        ctypes.c_int,     # use_k_scale
        ctypes.c_int,     # grid
        ctypes.c_void_p,  # stream
    ]
    lib.d16_p64_score_launch.restype = ctypes.c_int
    return lib


def get_d16_cuda_lib(force_rebuild: bool = False) -> ctypes.CDLL:
    global _LIB, _LAST_PTXAS_LOG
    if _LIB is not None and not force_rebuild:
        return _LIB
    build_dir = Path(os.environ.get("SPARSE_BUILD_DIR", "/tmp/pdw/build"))
    lib, ptxas_log = build_and_load_cuda_so(
        "d16_p64_score",
        _CUDA_SRC,
        build_dir=build_dir,
        extra_nvcc_flags=_D16_EXTRA_NVCC_FLAGS,
        arch="sm_90a",
        allow_fast_math=True,
        force_rebuild=force_rebuild,
        configure_fn=_configure_lib_signatures,
    )
    _LAST_PTXAS_LOG = ptxas_log
    _LIB = lib
    return lib


def resolve_d16_r_pad(r_heads: int) -> int:
    if r_heads <= 8:
        return 8
    if r_heads <= 16:
        return 16
    if r_heads <= 32:
        return 32
    return 0


def prep_d16_cuda_inputs(
    iq: Tensor,
    iw: Tensor,
    raw_seq_lens: Optional[Tensor],
    total_lens: Tensor,
    k_eff: int,
    q_per_req: int,
    r_heads: int,
    q_mul: float = 1.0,
) -> tuple[Tensor, Tensor, Tensor, int]:
    """Prepare FP16 Q/W and ragged 64-token page prefix for CUDA D=16 scorer."""
    if torch is None:
        raise RuntimeError("PyTorch is required to call prep_d16_cuda_inputs")
    r_pad = resolve_d16_r_pad(r_heads)
    if r_pad <= 0:
        raise ValueError(f"Unsupported r_heads={r_heads} for CUDA D=16 scorer")
    if total_lens.dtype != torch.int32 or (raw_seq_lens is not None and raw_seq_lens.dtype != torch.int32):
        raise TypeError(
            f"raw_seq_lens and total_lens must be torch.int32, got "
            f"{None if raw_seq_lens is None else raw_seq_lens.dtype}, {total_lens.dtype}"
        )
    n_tok = int(iq.shape[0])
    bs = n_tok // q_per_req
    dev = iq.device
    q_h = torch.empty((n_tok, r_pad, 16), dtype=torch.float16, device=dev)
    w_h = torch.empty((n_tok, r_pad), dtype=torch.float16, device=dev)
    page_prefix = torch.empty((bs + 1,), dtype=torch.int32, device=dev)
    if bs <= 0:
        page_prefix.zero_()
        return q_h, w_h, page_prefix, r_pad
    lib = get_d16_cuda_lib()
    stream = torch.cuda.current_stream(dev).cuda_stream
    rc = lib.d16_prep_qw_and_prefix(
        iq.data_ptr(),
        iw.data_ptr(),
        q_h.data_ptr(),
        w_h.data_ptr(),
        raw_seq_lens.data_ptr() if raw_seq_lens is not None else 0,
        total_lens.data_ptr(),
        page_prefix.data_ptr(),
        bs,
        q_per_req,
        r_heads,
        r_pad,
        k_eff,
        float(q_mul),
        ctypes.c_void_p(stream),
    )
    if rc != 0:
        raise RuntimeError(f"d16_prep_qw_and_prefix failed with cudaError={rc}")
    return q_h, w_h, page_prefix, r_pad


def launch_d16_cuda_score(
    q_h: Tensor,
    w_h: Tensor,
    ik_pool: Tensor,
    ik_sc_t: Optional[Tensor],
    req_pool_indices: Tensor,
    total_lens: Tensor,
    page_prefix: Tensor,
    req_to_token: Tensor,
    sc_bf16: Tensor,
    sm_f32: Optional[Tensor],
    bs: int,
    score_stride: int,
    sample_stride: int,
    sink_tokens: int,
    local_window: int,
    slice_id: int,
    num_slices: int,
    r_pad: int,
    q_per_req: int,
    use_k_scale: bool,
    grid_ctas: int = 1056,
    chunk_max_out: Optional[Tensor] = None,
    chunk_g: int = 0,
    chunk_stride: Optional[int] = None,
) -> None:
    """Launch SM90 D=16 page-64 FP8 scorer with optional free dual-output `chunk_max_out`.

    When `chunk_g == 0` (default), `chunk_max_out` is ignored and execution is 100%
    backward-compatible with v2 (zero extra instructions/registers).
    When `chunk_g in (16, 64)`, `chunk_max_out` (`float32`, `[bs, max_chunks]` or
    `[bs, 1, max_chunks]`) MUST be provided and receives the bit-exact per-chunk max
    of the BF16 token scores written to `sc_bf16` with zero extra global reads.
    """
    if torch is None:
        raise RuntimeError("PyTorch is required to call launch_d16_cuda_score")
    if int(chunk_g) not in (0, 16, 64):
        raise ValueError(f"Unsupported chunk_g={chunk_g}; expected 0, 16, or 64")
    if int(bs) <= 0:
        return
    if int(score_stride) < 0 or int(score_stride) % 2 != 0:
        raise ValueError(f"score_stride must be non-negative and even for 32-bit bf16x2 stores, got {score_stride}")
    if int(sample_stride) < 0:
        raise ValueError(f"sample_stride must be >= 0, got {sample_stride}")
    if int(num_slices) <= 0 or int(slice_id) < 0 or int(slice_id) >= int(num_slices):
        raise ValueError(f"Invalid slice_id={slice_id} / num_slices={num_slices}")
    if req_pool_indices.dtype != torch.int32 or total_lens.dtype != torch.int32 or page_prefix.dtype != torch.int32:
        raise TypeError("req_pool_indices, total_lens, and page_prefix must be torch.int32")
    if use_k_scale and (ik_sc_t is None or ik_sc_t.dtype != torch.float32):
        raise TypeError("ik_sc_t must be a torch.float32 tensor when use_k_scale=True")

    cmax_ptr = 0
    eff_chunk_stride = 0
    eff_chunk_g = int(chunk_g)
    if eff_chunk_g in (16, 64):
        if chunk_max_out is None:
            raise ValueError(f"chunk_max_out must be provided when chunk_g={eff_chunk_g}")
        if chunk_max_out.ndim not in (2, 3) or (chunk_max_out.ndim == 3 and int(chunk_max_out.shape[1]) != 1):
            raise ValueError(
                f"chunk_max_out must have shape [bs, max_chunks] or [bs, 1, max_chunks], "
                f"got {tuple(chunk_max_out.shape)}"
            )
        if chunk_max_out.dtype != torch.float32 or int(chunk_max_out.stride(-1)) != 1:
            raise ValueError(
                f"chunk_max_out must be float32 contiguous on last dim, got dtype={chunk_max_out.dtype} "
                f"strides={chunk_max_out.stride()}"
            )
        if int(chunk_max_out.shape[0]) < int(bs):
            raise ValueError(f"chunk_max_out.shape[0]={chunk_max_out.shape[0]} < bs={bs}")
        eff_chunk_stride = (
            int(chunk_stride) if chunk_stride is not None else int(chunk_max_out.shape[-1])
        )
        if eff_chunk_stride < 0 or eff_chunk_stride > int(chunk_max_out.shape[-1]):
            raise ValueError(
                f"chunk_stride={eff_chunk_stride} out of bounds for chunk_max_out.shape[-1]={chunk_max_out.shape[-1]}"
            )
        if int(bs) > 1 and int(chunk_max_out.stride(0)) != eff_chunk_stride:
            raise ValueError(
                f"chunk_max_out row stride ({chunk_max_out.stride(0)}) must equal chunk_stride ({eff_chunk_stride})"
            )
        cmax_ptr = chunk_max_out.data_ptr()

    sm_ptr = sm_f32.data_ptr() if sm_f32 is not None else 0
    eff_sample_stride = int(sample_stride) if sm_f32 is not None else 0

    lib = get_d16_cuda_lib()
    stream = torch.cuda.current_stream(q_h.device).cuda_stream
    rc = lib.d16_p64_score_launch(
        q_h.data_ptr(),
        w_h.data_ptr(),
        ik_pool.data_ptr(),
        ik_sc_t.data_ptr() if (use_k_scale and ik_sc_t is not None) else 0,
        req_pool_indices.data_ptr(),
        total_lens.data_ptr(),
        page_prefix.data_ptr(),
        req_to_token.data_ptr(),
        sc_bf16.data_ptr(),
        sm_ptr,
        cmax_ptr,
        int(bs),
        int(req_to_token.stride(0)),
        int(score_stride),
        eff_sample_stride,
        eff_chunk_stride,
        eff_chunk_g,
        int(sink_tokens),
        int(local_window),
        int(slice_id),
        int(num_slices),
        int(r_pad),
        int(q_per_req),
        1 if use_k_scale else 0,
        max(1, int(grid_ctas)),
        ctypes.c_void_p(stream),
    )
    if rc != 0:
        raise RuntimeError(f"d16_p64_score_launch failed with cudaError={rc}")


def _f32_to_bf16_f32_py(x: float) -> float:
    """Bit-exact round-to-nearest-even mirror of `__bfloat162float(__float2bfloat16(x))`."""
    if math.isnan(x):
        return float("nan")
    if math.isinf(x):
        return x
    u32 = struct.unpack("<I", struct.pack("<f", float(x)))[0]
    rounding_bias = 0x7FFF + ((u32 >> 16) & 1)
    u32_r = (u32 + rounding_bias) & 0xFFFF0000
    return float(struct.unpack("<f", struct.pack("<I", u32_r))[0])


def ref_d16_dual_chunk_max_py(
    sc_bf16_rows: Sequence[Sequence[float]],
    total_lens: Sequence[int],
    chunk_g: int = 16,
    chunk_stride: Optional[int] = None,
) -> list[list[float]]:
    """Pure-Python bit-exact mirror of D=16 dual-output `chunk_max_out` (`G in {16, 64}`)."""
    if chunk_g not in (16, 64):
        raise ValueError(f"Unsupported chunk_g={chunk_g}; expected 16 or 64")
    out: list[list[float]] = []
    for row, tl in zip(sc_bf16_rows, total_lens):
        n_tok = len(row)
        n_chunks = compute_d16_chunk_stride(n_tok, chunk_g)
        stride = int(chunk_stride) if chunk_stride is not None else n_chunks
        c_row: list[float] = []
        for c in range(stride):
            base = c * chunk_g
            cmax = float("-inf")
            for t in range(chunk_g):
                pos = base + t
                if pos < n_tok and pos < int(tl):
                    v = _f32_to_bf16_f32_py(float(row[pos]))
                    if not math.isnan(v) and v > cmax:
                        cmax = v
            c_row.append(cmax)
        out.append(c_row)
    return out

