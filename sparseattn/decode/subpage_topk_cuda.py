"""Hopper SM90 Subpage-16 / Page-64 Max-Reduce Scoring + 1-Block L2 TopK + Fused Gather.

Zero-retrain sparse decode selector combining two specialized SM90 CUDA kernels:

1. **Kernel 1 (`d16_p64_subpage_score_launch`)**:
   - Builds on `d16_p64_cuda.py` v2's zero-spill (`__launch_bounds__(256, 4)`, 64 regs/thread,
     4 CTAs/SM) 2-stage software-pipelined D=16 FP8 scorer (`R_PAD in {8, 16, 32}`,
     `Q_PER_REQ in {1, 4}`, 2 pages = 128 tokens/step across 8 warps).
   - Performs in-register warp max-reduction over contiguous `G=16` (subpage-16, zero SMEM,
     zero barriers in the hot loop) or `G=64` (page-64, 64-byte double-buffered SMEM) chunks
     before global write.
   - Writes only `ceil(tl / G)` `float32` chunk scores per request (`64 x 128K`: `2.0 MB` at
     `G=16` or `0.5 MB` at `G=64` — 100% L2-resident on H200's 50 MB L2).
   - Applies chunk-level sink & local masking: any valid chunk overlapping `[0, sink_tokens)`
     or `[tl - q_per_req - local_window + 1, tl)` receives `SUBPAGE_SENTINEL` (`1.0e30f`).

2. **Kernel 2 (`subpage_topk_gather_launch`)**:
   - Launches 1 CTA per request (`grid = bs`, 256 threads, zero cluster barriers, `< 41 KB`
     static SMEM).
   - Runs a 3-pass (11+11+10-bit) ordered-FP32 radix select with warp-aggregated SMEM atomics
     (`__match_any_sync`) and early exit (typically 1-2 passes), caching up to `8192` keys
     (`32 KB`) in SMEM and streaming seamlessly from L2 for longer contexts.
   - Compacts selected chunk indices in strictly ascending order with deterministic
     lowest-chunk-index tie-breaking via `__syncthreads_or` empty-tile skip + `__ballot_sync`.
   - Fuses `_map_sgl_pos` into the epilogue: expands each selected chunk `c` into
     `pos = c * G + t` (`t in 0..G-1`), masks `pos >= tl` to `-1`, gathers
     `req_to_token[req_pool_indices[b], pos]`, and writes `int32` physical slot IDs to
     `topk_slots[b, 0:k_budget]` (and optionally `int64` packed `(slot << 20) | (pos & 0xFFFFF)`
     to `sel_packed[b, 0:k_budget]`). Handles `tl <= k_budget` and inactive (`raw_seq_lens <= 0`)
     requests via zero-read fast paths.
"""

from __future__ import annotations

import ctypes
import math
import os
import struct
from pathlib import Path
from typing import Any, Optional, Sequence, Tuple, Union

from sparseattn.decode._cuda_jit import build_and_load_cuda_so, build_nvcc_cmd

try:
    import torch
    from torch import Tensor
except ImportError:  # pragma: no cover - CPU-only login environments without PyTorch
    torch = None  # type: ignore[assignment]
    Tensor = Any  # type: ignore[misc,assignment]

SUBPAGE_SENTINEL: float = 1.0e30
MAX_K_CHUNKS: int = 2048
SMEM_KEY_CACHE_CAP: int = 8192

SUBPAGE_TOPK_CUDA_SRC = r"""
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <math.h>

#define SUBPAGE_SENTINEL 1.0e30f
#define SUBPAGE_SMEM_KEY_CAP 8192
#define SUBPAGE_MAX_K_CHUNKS 2048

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

// Convert IQ [BS * Q_PER_REQ, R_ACT, 16] bf16 + IW [BS * Q_PER_REQ, R_ACT] fp32
// into Q_H [BS * Q_PER_REQ, R_PAD, 16] fp16 (scaled by q_mul) + W_H [BS * Q_PER_REQ, R_PAD] fp16.
__global__ void subpage_prep_d16_qw_fp16_kernel(
    const __nv_bfloat16* __restrict__ IQ,
    const float* __restrict__ IW,
    __half* __restrict__ Q_H,
    __half* __restrict__ W_H,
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

// Compute active 64-token page prefix sum [BS + 1] for ragged batches.
__global__ void subpage_build_d16_page_prefix_kernel(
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

// ============================================================================
// Kernel 1: Zero-Spill 2-Stage Pipelined D=16 Page-64 FP8 Subpage/Page Scorer
// ============================================================================
// 8 warps (256 threads) per CTA -> 2 pages (128 tokens) per inner step (UNROLL=2
// 2-stage software-pipelined prefetch). Each warp scores 16 tokens (`sub_w = 0..3`
// inside page `sub_pg = 0..1`) and performs in-register max-reduction over `G=16`
// (or 4-warp SMEM max-reduction over `G=64`) before writing float32 chunk scores.
template<int R_PAD, int Q_PER_REQ, int CHUNK_G, bool USE_K_SCALE>
__global__ void __launch_bounds__(256, 4)
d16_p64_subpage_score_ragged_kernel(
    const __half* __restrict__ Q_H,            // [BS, Q_PER_REQ, R_PAD, 16]
    const __half* __restrict__ W_H,            // [BS, Q_PER_REQ, R_PAD]
    const uint8_t* __restrict__ IK_POOL,       // [POOL_SLOTS, 16] (page_size=64 contiguous)
    const float* __restrict__ IK_SCALES,       // [POOL_SLOTS] (only if USE_K_SCALE)
    const int32_t* __restrict__ REQ_POOL_IDX,  // [BS]
    const int32_t* __restrict__ TOTAL_LENS,    // [BS]
    const int32_t* __restrict__ PAGE_PREFIX,   // [BS + 1]
    const int32_t* __restrict__ REQ_TO_TOKEN,  // [MAX_REQS, RTT_STRIDE]
    float* __restrict__ CHUNK_SCORES,          // [BS, CHUNK_STRIDE]
    int BS, int RTT_STRIDE, int CHUNK_STRIDE,
    int SINK_TOKENS, int LOCAL_WINDOW,
    int SLICE_ID, int NUM_SLICES
) {
    static_assert(CHUNK_G == 16 || CHUNK_G == 64, "CHUNK_G must be 16 or 64");
    constexpr int NR = R_PAD / 8;

    int total_pages = PAGE_PREFIX[BS];
    if (total_pages <= 0) return;

    int slice_start = (int)(((int64_t)total_pages * SLICE_ID) / NUM_SLICES);
    int slice_end   = (int)(((int64_t)total_pages * (SLICE_ID + 1)) / NUM_SLICES);
    int slice_pages = slice_end - slice_start;
    if (slice_pages <= 0) return;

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

    // Double-buffered 64-byte SMEM scratch used only for CHUNK_G == 64 (4 warps/page).
    __shared__ float smem_pg_max[2][2][4];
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

    int cur_b = -1;
    int b_p0 = 0;
    int b_p1 = 0;
    int req_idx = 0;
    int tl = 0;
    int first_q_pos = 0;
    int local_thresh = 0;

    auto load_req = [&](int b) {
        cur_b = b;
        b_p0 = PAGE_PREFIX[b];
        b_p1 = PAGE_PREFIX[b + 1];
        req_idx = REQ_POOL_IDX[b];
        tl = TOTAL_LENS[b];
        first_q_pos = tl - Q_PER_REQ;
        local_thresh = first_q_pos - LOCAL_WINDOW;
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

    // Fast-path interior page scorer (all 64 tokens strictly < tl, all Q causally valid).
    auto score_and_store_pair = [&](
        uint32_t kr0, uint32_t kr1, int lp, int32_t slot0, float* chunk_row
    ) {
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
            s01 = __hadd2(s01, __shfl_xor_sync(0xffffffffu, s01, 1));
            s01 = __hadd2(s01, __shfl_xor_sync(0xffffffffu, s01, 2));
            max01 = (qi == 0) ? s01 : __hmax2(max01, s01);
        }

        __half2 v01 = __shfl_sync(0xffffffffu, max01, (lane & 7) * 4);
        float val_out = (lane < 8) ? __half2float(__low2half(v01)) : __half2float(__high2half(v01));
        if (lane < 16) {
            if constexpr (USE_K_SCALE) {
                val_out *= IK_SCALES[(int64_t)slot0 + sub_w * 16 + lane];
            }
        }

        // In-register 16-lane max reduction across lanes 0..15.
        float cmax16 = (lane < 16) ? val_out : -INFINITY;
        cmax16 = fmaxf(cmax16, __shfl_xor_sync(0xffffffffu, cmax16, 8));
        cmax16 = fmaxf(cmax16, __shfl_xor_sync(0xffffffffu, cmax16, 4));
        cmax16 = fmaxf(cmax16, __shfl_xor_sync(0xffffffffu, cmax16, 2));
        cmax16 = fmaxf(cmax16, __shfl_xor_sync(0xffffffffu, cmax16, 1));

        if constexpr (CHUNK_G == 16) {
            if (lane == 0) {
                int chunk_idx = lp * 4 + sub_w;
                int chunk_start = chunk_idx * 16;
                int chunk_last = chunk_start + 15;
                if (chunk_last > local_thresh) {
                    cmax16 = 2.0f * SUBPAGE_SENTINEL;
                } else if (chunk_start < SINK_TOKENS) {
                    cmax16 = SUBPAGE_SENTINEL;
                } else {
                    cmax16 = fminf(cmax16, 1.0e29f);
                }
                if (chunk_idx < CHUNK_STRIDE) {
                    chunk_row[chunk_idx] = cmax16;
                }
            }
        } else {
            if (lane == 0) {
                smem_pg_max[ping][sub_pg][sub_w] = cmax16;
            }
            __syncthreads();
            if (sub_w == 0 && lane == 0) {
                float pmax = fmaxf(
                    fmaxf(smem_pg_max[ping][sub_pg][0], smem_pg_max[ping][sub_pg][1]),
                    fmaxf(smem_pg_max[ping][sub_pg][2], smem_pg_max[ping][sub_pg][3])
                );
                int chunk_idx = lp;
                int chunk_start = lp * 64;
                int chunk_last = chunk_start + 63;
                if (chunk_last > local_thresh) {
                    pmax = 2.0f * SUBPAGE_SENTINEL;
                } else if (chunk_start < SINK_TOKENS) {
                    pmax = SUBPAGE_SENTINEL;
                } else {
                    pmax = fminf(pmax, 1.0e29f);
                }
                if (chunk_idx < CHUNK_STRIDE) {
                    chunk_row[chunk_idx] = pmax;
                }
            }
            ping ^= 1;
        }
    };

    int p = p_start;
    while (p < p_end) {
        if (cur_b < 0 || p >= b_p1) {
            load_req(find_req(p));
        }
        int seg_end = min(p_end, b_p1);
        const int32_t* rtt_row = REQ_TO_TOKEN + (size_t)req_idx * RTT_STRIDE;
        float* chunk_row = CHUNK_SCORES + (size_t)cur_b * CHUNK_STRIDE;

        // 2-stage register software-pipelined loop (2 pages = 128 tokens/step).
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

                score_and_store_pair(kr0_cur, kr1_cur, lp_cur, slot0_cur, chunk_row);

                kr0_cur = kr0_nxt;
                kr1_cur = kr1_nxt;
                lp_cur = lp_nxt;
                slot0_cur = slot0_nxt;
                p += 2;
            }
            score_and_store_pair(kr0_cur, kr1_cur, lp_cur, slot0_cur, chunk_row);
            p += 2;
        }

        // Tail loop (1..2 pages remaining in segment, including final causal/partial page).
        while (p < seg_end) {
            int p_my = p + sub_pg;
            int lp = p_my - b_p0;
            float cmax16 = -INFINITY;

            if (p_my < seg_end) {
                int64_t slot0 = (int64_t)rtt_row[(size_t)lp * 64];
                int64_t sb = slot0 + sub_w * 16;
                int base_pos = lp * 64 + sub_w * 16;

                uint32_t kr0 = 0u, kr1 = 0u;
                if (slot0 >= 0 && base_pos < tl) {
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
                    s01 = __hadd2(s01, __shfl_xor_sync(0xffffffffu, s01, 1));
                    s01 = __hadd2(s01, __shfl_xor_sync(0xffffffffu, s01, 2));
                    float s0 = __half2float(__low2half(s01));
                    float s1 = __half2float(__high2half(s01));
                    int q_pos = first_q_pos + qi;
                    if (tok0 <= q_pos) max_row0 = fmaxf(max_row0, s0);
                    if (tok1 <= q_pos) max_row1 = fmaxf(max_row1, s1);
                }

                float v0 = __shfl_sync(0xffffffffu, max_row0, (lane & 7) * 4);
                float v1 = __shfl_sync(0xffffffffu, max_row1, (lane & 7) * 4);
                float val_out = (lane < 8) ? v0 : v1;
                if (lane < 16) {
                    int pos = base_pos + lane;
                    if (pos >= tl) {
                        val_out = -INFINITY;
                    } else if constexpr (USE_K_SCALE) {
                        if (slot0 >= 0) {
                            val_out *= IK_SCALES[sb + lane];
                        }
                    }
                } else {
                    val_out = -INFINITY;
                }

                cmax16 = val_out;
                cmax16 = fmaxf(cmax16, __shfl_xor_sync(0xffffffffu, cmax16, 8));
                cmax16 = fmaxf(cmax16, __shfl_xor_sync(0xffffffffu, cmax16, 4));
                cmax16 = fmaxf(cmax16, __shfl_xor_sync(0xffffffffu, cmax16, 2));
                cmax16 = fmaxf(cmax16, __shfl_xor_sync(0xffffffffu, cmax16, 1));

                if constexpr (CHUNK_G == 16) {
                    if (lane == 0) {
                        int chunk_idx = lp * 4 + sub_w;
                        if (base_pos < tl) {
                            int chunk_last = min(base_pos + 16, tl) - 1;
                            if (chunk_last > local_thresh) {
                                cmax16 = 2.0f * SUBPAGE_SENTINEL;
                            } else if (base_pos < SINK_TOKENS) {
                                cmax16 = SUBPAGE_SENTINEL;
                            } else {
                                cmax16 = fminf(cmax16, 1.0e29f);
                            }
                            if (chunk_idx < CHUNK_STRIDE) {
                                chunk_row[chunk_idx] = cmax16;
                            }
                        } else if (chunk_idx < CHUNK_STRIDE) {
                            chunk_row[chunk_idx] = -INFINITY;
                        }
                    }
                }
            }

            if constexpr (CHUNK_G == 64) {
                if (lane == 0) {
                    smem_pg_max[ping][sub_pg][sub_w] = cmax16;
                }
                __syncthreads();
                if (p_my < seg_end && sub_w == 0 && lane == 0) {
                    int chunk_idx = lp;
                    int chunk_start = lp * 64;
                    if (chunk_start < tl) {
                        float pmax = fmaxf(
                            fmaxf(smem_pg_max[ping][sub_pg][0], smem_pg_max[ping][sub_pg][1]),
                            fmaxf(smem_pg_max[ping][sub_pg][2], smem_pg_max[ping][sub_pg][3])
                        );
                        int chunk_last = min(chunk_start + 64, tl) - 1;
                        if (chunk_last > local_thresh) {
                            pmax = 2.0f * SUBPAGE_SENTINEL;
                        } else if (chunk_start < SINK_TOKENS) {
                            pmax = SUBPAGE_SENTINEL;
                        } else {
                            pmax = fminf(pmax, 1.0e29f);
                        }
                        if (chunk_idx < CHUNK_STRIDE) {
                            chunk_row[chunk_idx] = pmax;
                        }
                    } else if (chunk_idx < CHUNK_STRIDE) {
                        chunk_row[chunk_idx] = -INFINITY;
                    }
                }
                ping ^= 1;
            }
            p = min(p + 2, seg_end);
        }
    }
}

// ============================================================================
// Kernel 2: 1-Block L2 Ordered-FP32 Radix TopK + Fused req_to_token Gather
// ============================================================================

__device__ __forceinline__ uint32_t ordered_fp32(float x) {
    if (isnan(x)) return 0u;
    if (x == 0.0f) x = 0.0f;  // normalize -0.0f -> +0.0f
    uint32_t u = __float_as_uint(x);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

// SM90 ITS-safe warp-aggregated histogram increment (collapses identical bins in 1 atomic).
__device__ __forceinline__ void warp_hist_add(uint32_t* hist, uint32_t bin, bool valid) {
    unsigned int active = __ballot_sync(0xffffffffu, valid);
    if (valid) {
        unsigned int same = __match_any_sync(active, bin);
        int leader = __ffs(same) - 1;
        if ((threadIdx.x & 31) == leader) {
            atomicAdd(&hist[bin], (uint32_t)__popc(same));
        }
    }
}

// Block-wide descending prefix scan over `NBINS` (2048 or 1024) histogram bins
// with 256 threads. Finds the unique pivot bin containing rank `rem` (1-indexed).
template<int NBINS>
__device__ __forceinline__ void select_radix_pivot_256(
    const uint32_t* __restrict__ hist,
    uint32_t rem,
    uint32_t* __restrict__ s_warp_scan,
    uint32_t* __restrict__ s_state
) {
    constexpr int E = NBINS / 256;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    uint32_t local_cnt[E];
    uint32_t t_sum = 0u;
    #pragma unroll
    for (int i = 0; i < E; ++i) {
        int d = tid * E + i;
        uint32_t c = hist[(NBINS - 1) - d];
        local_cnt[i] = c;
        t_sum += c;
    }

    uint32_t w_inc = t_sum;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        uint32_t prev = __shfl_up_sync(0xffffffffu, w_inc, off);
        if (lane >= off) w_inc += prev;
    }
    if (lane == 31) s_warp_scan[warp_id] = w_inc;
    __syncthreads();

    if (warp_id == 0) {
        uint32_t wv = (lane < 8) ? s_warp_scan[lane] : 0u;
        uint32_t w_pref = wv;
        #pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            uint32_t prev = __shfl_up_sync(0xffffffffu, w_pref, off);
            if (lane >= off) w_pref += prev;
        }
        if (lane < 8) s_warp_scan[lane] = w_pref - wv;
    }
    __syncthreads();

    uint32_t running = s_warp_scan[warp_id] + (w_inc - t_sum);
    #pragma unroll
    for (int i = 0; i < E; ++i) {
        uint32_t c = local_cnt[i];
        uint32_t next = running + c;
        if (running < rem && next >= rem) {
            int bin = (NBINS - 1) - (tid * E + i);
            s_state[0] = (uint32_t)bin;
            s_state[1] = rem - running;
            s_state[2] = c;
        }
        running = next;
    }
    __syncthreads();
}

template<int CHUNK_G>
__global__ void __launch_bounds__(256, 2)
subpage_topk_gather_kernel(
    const float* __restrict__ CHUNK_SCORES,    // [BS, CHUNK_STRIDE]
    const int32_t* __restrict__ REQ_POOL_IDX,  // [BS]
    const int32_t* __restrict__ RAW_SEQ_LENS,  // [BS] (nullable)
    const int32_t* __restrict__ TOTAL_LENS,    // [BS]
    const int32_t* __restrict__ REQ_TO_TOKEN,  // [MAX_REQS, RTT_STRIDE]
    int32_t* __restrict__ TOPK_SLOTS,          // [BS, K_BUDGET] (nullable)
    int64_t* __restrict__ SEL_PACKED,          // [BS, K_BUDGET] (nullable)
    int BS, int CHUNK_STRIDE, int RTT_STRIDE, int K_BUDGET
) {
    static_assert(CHUNK_G == 16 || CHUNK_G == 64, "CHUNK_G must be 16 or 64");
    const int b = blockIdx.x;
    if (b >= BS) return;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const int32_t rsl = (RAW_SEQ_LENS != nullptr) ? RAW_SEQ_LENS[b] : 1;
    const int32_t tl = TOTAL_LENS[b];

    int32_t* slots_row = (TOPK_SLOTS != nullptr) ? (TOPK_SLOTS + (size_t)b * K_BUDGET) : nullptr;
    int64_t* packed_row = (SEL_PACKED != nullptr) ? (SEL_PACKED + (size_t)b * K_BUDGET) : nullptr;

    // Fast path 1: inactive/padded request -> fill -1.
    if (rsl <= 0 || tl <= 0) {
        for (int i = tid; i < K_BUDGET; i += 256) {
            if (slots_row != nullptr) slots_row[i] = -1;
            if (packed_row != nullptr) packed_row[i] = -1;
        }
        return;
    }

    const int32_t req_idx = REQ_POOL_IDX[b];
    const int32_t* rtt_row = REQ_TO_TOKEN + (size_t)req_idx * RTT_STRIDE;

    // Fast path 2: short sequence (tl <= K_BUDGET) -> copy 0..tl-1 directly, pad -1.
    if (tl <= K_BUDGET) {
        for (int i = tid; i < K_BUDGET; i += 256) {
            int32_t slot = -1;
            int64_t packed = -1;
            if (i < tl) {
                slot = __ldg(rtt_row + i);
                packed = (((int64_t)slot) << 20) | ((int64_t)i & 0xFFFFF);
            }
            if (slots_row != nullptr) slots_row[i] = slot;
            if (packed_row != nullptr) packed_row[i] = packed;
        }
        return;
    }

    // Long sequence (tl > K_BUDGET): select top k_chunks chunks in 1 CTA (< 41 KB static SMEM).
    alignas(16) __shared__ uint32_t s_keys[SUBPAGE_SMEM_KEY_CAP];
    __shared__ union {
        uint32_t hist[2048];
        int32_t sel_chunks[SUBPAGE_MAX_K_CHUNKS];
    } s_work;
    __shared__ uint32_t s_warp_scan[8];
    __shared__ uint32_t s_warp_eq[8];
    __shared__ uint32_t s_warp_sel[8];
    __shared__ uint32_t s_state[4];

    const int n_chunks = (tl + CHUNK_G - 1) / CHUNK_G;
    const int eff_chunks = min(n_chunks, CHUNK_STRIDE);
    if (eff_chunks <= 0) {
        for (int i = tid; i < K_BUDGET; i += 256) {
            if (slots_row != nullptr) slots_row[i] = -1;
            if (packed_row != nullptr) packed_row[i] = -1;
        }
        return;
    }
    int k_chunks = K_BUDGET / CHUNK_G;
    if (k_chunks <= 0) k_chunks = 1;
    if (k_chunks > eff_chunks) k_chunks = eff_chunks;
    if (k_chunks > SUBPAGE_MAX_K_CHUNKS) k_chunks = SUBPAGE_MAX_K_CHUNKS;

    const float* chunk_row = CHUNK_SCORES + (size_t)b * CHUNK_STRIDE;

    if (k_chunks >= eff_chunks) {
        for (int i = tid; i < eff_chunks; i += 256) {
            s_work.sel_chunks[i] = i;
        }
        __syncthreads();
    } else {
        const bool use_smem_keys = (eff_chunks <= SUBPAGE_SMEM_KEY_CAP);
        const bool aligned16 = ((((uintptr_t)chunk_row) & 15u) == 0u);
        const int n_pad = (eff_chunks + 255) & ~255;

        // ---- Pass 1: Top 11 bits [31:21] (2048 bins) ----
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            s_work.hist[tid + i * 256] = 0u;
        }
        __syncthreads();

        if (aligned16) {
            const int n_vec4 = eff_chunks >> 2;
            const int n_vec4_pad = (n_vec4 + 255) & ~255;
            const float4* row_v4 = reinterpret_cast<const float4*>(chunk_row);
            uint4* smem_v4 = reinterpret_cast<uint4*>(s_keys);
            for (int vi = tid; vi < n_vec4_pad; vi += 256) {
                bool ok = (vi < n_vec4);
                uint32_t k0 = 0u, k1 = 0u, k2 = 0u, k3 = 0u;
                if (ok) {
                    float4 fv = __ldg(row_v4 + vi);
                    k0 = ordered_fp32(fv.x);
                    k1 = ordered_fp32(fv.y);
                    k2 = ordered_fp32(fv.z);
                    k3 = ordered_fp32(fv.w);
                    if (use_smem_keys) {
                        smem_v4[vi] = make_uint4(k0, k1, k2, k3);
                    }
                }
                warp_hist_add(s_work.hist, k0 >> 21, ok);
                warp_hist_add(s_work.hist, k1 >> 21, ok);
                warp_hist_add(s_work.hist, k2 >> 21, ok);
                warp_hist_add(s_work.hist, k3 >> 21, ok);
            }
            const int rem_start = n_vec4 << 2;
            if (rem_start < eff_chunks) {
                int c = rem_start + tid;
                bool ok = (c < eff_chunks);
                uint32_t k = ok ? ordered_fp32(__ldg(chunk_row + c)) : 0u;
                if (ok && use_smem_keys) s_keys[c] = k;
                warp_hist_add(s_work.hist, k >> 21, ok);
            }
        } else {
            for (int c = tid; c < n_pad; c += 256) {
                bool ok = (c < eff_chunks);
                uint32_t k = ok ? ordered_fp32(__ldg(chunk_row + c)) : 0u;
                if (ok && use_smem_keys) s_keys[c] = k;
                warp_hist_add(s_work.hist, k >> 21, ok);
            }
        }
        __syncthreads();

        select_radix_pivot_256<2048>(s_work.hist, (uint32_t)k_chunks, s_warp_scan, s_state);
        uint32_t b0 = s_state[0];
        uint32_t rem = s_state[1];
        uint32_t cnt = s_state[2];

        uint32_t threshold_key = 0u;
        uint32_t rem_ties = 0u;
        bool resolved = false;

        if (cnt == rem) {
            // Exact boundary between top-11-bit bins (k_chunks < eff_chunks => b0 > 0).
            threshold_key = (b0 << 21) - 1u;
            rem_ties = 0u;
            resolved = true;
        }

        // ---- Pass 2: Middle 11 bits [20:10] (2048 bins) ----
        if (!resolved) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                s_work.hist[tid + i * 256] = 0u;
            }
            __syncthreads();

            for (int c = tid; c < n_pad; c += 256) {
                bool ok = (c < eff_chunks);
                uint32_t k = ok ? (use_smem_keys ? s_keys[c] : ordered_fp32(__ldg(chunk_row + c))) : 0u;
                bool match = ok && ((k >> 21) == b0);
                warp_hist_add(s_work.hist, (k >> 10) & 0x7ffu, match);
            }
            __syncthreads();

            select_radix_pivot_256<2048>(s_work.hist, rem, s_warp_scan, s_state);
            uint32_t b1 = s_state[0];
            rem = s_state[1];
            cnt = s_state[2];
            uint32_t prefix22 = (b0 << 21) | (b1 << 10);

            if (cnt == rem) {
                threshold_key = prefix22 - 1u;
                rem_ties = 0u;
                resolved = true;
            }

            // ---- Pass 3: Low 10 bits [9:0] (1024 bins) ----
            if (!resolved) {
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    s_work.hist[tid + i * 256] = 0u;
                }
                __syncthreads();

                uint32_t prefix_hi22 = (b0 << 11) | b1;
                for (int c = tid; c < n_pad; c += 256) {
                    bool ok = (c < eff_chunks);
                    uint32_t k = ok ? (use_smem_keys ? s_keys[c] : ordered_fp32(__ldg(chunk_row + c))) : 0u;
                    bool match = ok && ((k >> 10) == prefix_hi22);
                    warp_hist_add(s_work.hist, k & 0x3ffu, match);
                }
                __syncthreads();

                select_radix_pivot_256<1024>(s_work.hist, rem, s_warp_scan, s_state);
                uint32_t b2 = s_state[0];
                rem = s_state[1];
                threshold_key = prefix22 | b2;
                rem_ties = rem;
            }
        }

        // ---- Pass 4: Strictly ascending compaction into s_work.sel_chunks ----
        // Wait: Pass 1/2/3 ended with __syncthreads(), so s_work.hist is now free to reuse.
        uint32_t out_cnt = 0u;
        uint32_t eq_taken = 0u;
        for (int base = 0; base < eff_chunks; base += 256) {
            int c = base + tid;
            bool ok = (c < eff_chunks);
            uint32_t k = ok ? (use_smem_keys ? s_keys[c] : ordered_fp32(__ldg(chunk_row + c))) : 0u;
            bool is_gt = ok && (k > threshold_key);
            bool is_eq = ok && (eq_taken < rem_ties) && (k == threshold_key);

            if (!__syncthreads_or(is_gt || is_eq)) {
                continue;
            }

            bool sel = is_gt;
            if (eq_taken < rem_ties) {
                uint32_t eq_ballot = __ballot_sync(0xffffffffu, is_eq);
                uint32_t eq_in_warp = (uint32_t)__popc(eq_ballot & ((1u << lane) - 1u));
                if (lane == 0) s_warp_eq[warp_id] = (uint32_t)__popc(eq_ballot);
                __syncthreads();

                uint32_t eq_before_warp = 0u;
                uint32_t eq_tile_total = 0u;
                #pragma unroll
                for (int w = 0; w < 8; ++w) {
                    uint32_t cw = s_warp_eq[w];
                    if (w < warp_id) eq_before_warp += cw;
                    eq_tile_total += cw;
                }
                if (is_eq && (eq_taken + eq_before_warp + eq_in_warp < rem_ties)) {
                    sel = true;
                }
                eq_taken += eq_tile_total;
            }

            uint32_t sel_ballot = __ballot_sync(0xffffffffu, sel);
            uint32_t sel_in_warp = (uint32_t)__popc(sel_ballot & ((1u << lane) - 1u));
            if (lane == 0) s_warp_sel[warp_id] = (uint32_t)__popc(sel_ballot);
            __syncthreads();

            uint32_t sel_before_warp = 0u;
            uint32_t sel_tile_total = 0u;
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                uint32_t cw = s_warp_sel[w];
                if (w < warp_id) sel_before_warp += cw;
                sel_tile_total += cw;
            }
            if (sel) {
                uint32_t out_pos = out_cnt + sel_before_warp + sel_in_warp;
                if (out_pos < (uint32_t)k_chunks) {
                    s_work.sel_chunks[out_pos] = c;
                }
            }
            out_cnt += sel_tile_total;
            if (out_cnt >= (uint32_t)k_chunks) {
                break;
            }
        }
        __syncthreads();
    }

    // ---- Fused Epilogue: Expand chunks -> req_to_token gather -> coalesced store ----
    const int n_expand = k_chunks * CHUNK_G;
    for (int i = tid; i < K_BUDGET; i += 256) {
        int32_t out_slot = -1;
        int64_t out_packed = -1;
        if (i < n_expand) {
            int c_ord = i / CHUNK_G;
            int t_in_c = i & (CHUNK_G - 1);
            int c_idx = s_work.sel_chunks[c_ord];
            int pos = c_idx * CHUNK_G + t_in_c;
            if (pos < tl) {
                out_slot = __ldg(rtt_row + pos);
                out_packed = (((int64_t)out_slot) << 20) | ((int64_t)pos & 0xFFFFF);
            }
        }
        if (slots_row != nullptr) slots_row[i] = out_slot;
        if (packed_row != nullptr) packed_row[i] = out_packed;
    }
}

// ============================================================================
// C ABI Launch Entry Points
// ============================================================================

extern "C" int subpage_prep_qw_and_prefix(
    const void* iq_bf16, const void* iw_f32,
    void* q_h_out, void* w_h_out,
    const void* raw_seq_lens, const void* total_lens,
    void* page_prefix_out,
    int bs, int q_per_req, int r_act, int r_pad, int k_eff,
    float q_mul, cudaStream_t stream
) {
    int n_tok = bs * q_per_req;
    if (n_tok > 0) {
        subpage_prep_d16_qw_fp16_kernel<<<n_tok, 128, 0, stream>>>(
            (const __nv_bfloat16*)iq_bf16, (const float*)iw_f32,
            (__half*)q_h_out, (__half*)w_h_out,
            n_tok, r_act, r_pad, q_mul
        );
    }
    if (bs > 0) {
        subpage_build_d16_page_prefix_kernel<<<1, 1, 0, stream>>>(
            (const int32_t*)raw_seq_lens, (const int32_t*)total_lens,
            (int32_t*)page_prefix_out, bs, k_eff
        );
    }
    return (int)cudaGetLastError();
}

template<int R_PAD, int Q_PER_REQ, int CHUNK_G>
static void dispatch_subpage_scale(
    bool use_k_scale, int grid, cudaStream_t stream,
    const __half* q_h, const __half* w_h, const uint8_t* ik_pool, const float* ik_scales,
    const int32_t* req_pool_idx, const int32_t* total_lens, const int32_t* page_prefix,
    const int32_t* req_to_token, float* chunk_scores,
    int bs, int rtt_stride, int chunk_stride,
    int sink_tokens, int local_window, int slice_id, int num_slices
) {
    if (use_k_scale) {
        d16_p64_subpage_score_ragged_kernel<R_PAD, Q_PER_REQ, CHUNK_G, true><<<grid, 256, 0, stream>>>(
            q_h, w_h, ik_pool, ik_scales, req_pool_idx, total_lens, page_prefix,
            req_to_token, chunk_scores, bs, rtt_stride, chunk_stride,
            sink_tokens, local_window, slice_id, num_slices
        );
    } else {
        d16_p64_subpage_score_ragged_kernel<R_PAD, Q_PER_REQ, CHUNK_G, false><<<grid, 256, 0, stream>>>(
            q_h, w_h, ik_pool, ik_scales, req_pool_idx, total_lens, page_prefix,
            req_to_token, chunk_scores, bs, rtt_stride, chunk_stride,
            sink_tokens, local_window, slice_id, num_slices
        );
    }
}

template<int CHUNK_G>
static int dispatch_subpage_rq(
    int r_pad, int q_per_req, bool use_k_scale, int grid, cudaStream_t stream,
    const __half* q_h, const __half* w_h, const uint8_t* ik_pool, const float* ik_scales,
    const int32_t* req_pool_idx, const int32_t* total_lens, const int32_t* page_prefix,
    const int32_t* req_to_token, float* chunk_scores,
    int bs, int rtt_stride, int chunk_stride,
    int sink_tokens, int local_window, int slice_id, int num_slices
) {
    if (r_pad == 8 && q_per_req == 4) {
        dispatch_subpage_scale<8, 4, CHUNK_G>(use_k_scale, grid, stream, q_h, w_h, ik_pool, ik_scales, req_pool_idx, total_lens, page_prefix, req_to_token, chunk_scores, bs, rtt_stride, chunk_stride, sink_tokens, local_window, slice_id, num_slices);
    } else if (r_pad == 16 && q_per_req == 4) {
        dispatch_subpage_scale<16, 4, CHUNK_G>(use_k_scale, grid, stream, q_h, w_h, ik_pool, ik_scales, req_pool_idx, total_lens, page_prefix, req_to_token, chunk_scores, bs, rtt_stride, chunk_stride, sink_tokens, local_window, slice_id, num_slices);
    } else if (r_pad == 32 && q_per_req == 4) {
        dispatch_subpage_scale<32, 4, CHUNK_G>(use_k_scale, grid, stream, q_h, w_h, ik_pool, ik_scales, req_pool_idx, total_lens, page_prefix, req_to_token, chunk_scores, bs, rtt_stride, chunk_stride, sink_tokens, local_window, slice_id, num_slices);
    } else if (r_pad == 8 && q_per_req == 1) {
        dispatch_subpage_scale<8, 1, CHUNK_G>(use_k_scale, grid, stream, q_h, w_h, ik_pool, ik_scales, req_pool_idx, total_lens, page_prefix, req_to_token, chunk_scores, bs, rtt_stride, chunk_stride, sink_tokens, local_window, slice_id, num_slices);
    } else if (r_pad == 16 && q_per_req == 1) {
        dispatch_subpage_scale<16, 1, CHUNK_G>(use_k_scale, grid, stream, q_h, w_h, ik_pool, ik_scales, req_pool_idx, total_lens, page_prefix, req_to_token, chunk_scores, bs, rtt_stride, chunk_stride, sink_tokens, local_window, slice_id, num_slices);
    } else if (r_pad == 32 && q_per_req == 1) {
        dispatch_subpage_scale<32, 1, CHUNK_G>(use_k_scale, grid, stream, q_h, w_h, ik_pool, ik_scales, req_pool_idx, total_lens, page_prefix, req_to_token, chunk_scores, bs, rtt_stride, chunk_stride, sink_tokens, local_window, slice_id, num_slices);
    } else {
        return -1;
    }
    return 0;
}

extern "C" int d16_p64_subpage_score_launch(
    const void* q_h, const void* w_h, const void* ik_pool, const void* ik_scales,
    const void* req_pool_idx, const void* total_lens, const void* page_prefix,
    const void* req_to_token, void* chunk_scores,
    int bs, int rtt_stride, int chunk_stride,
    int sink_tokens, int local_window, int slice_id, int num_slices,
    int r_pad, int q_per_req, int chunk_g, int use_k_scale, int grid, cudaStream_t stream
) {
    if (bs <= 0 || grid <= 0) return 0;
    bool ks = (use_k_scale != 0);
    int rc = -1;
    if (chunk_g == 16) {
        rc = dispatch_subpage_rq<16>(
            r_pad, q_per_req, ks, grid, stream,
            (const __half*)q_h, (const __half*)w_h, (const uint8_t*)ik_pool, (const float*)ik_scales,
            (const int32_t*)req_pool_idx, (const int32_t*)total_lens, (const int32_t*)page_prefix,
            (const int32_t*)req_to_token, (float*)chunk_scores,
            bs, rtt_stride, chunk_stride, sink_tokens, local_window, slice_id, num_slices
        );
    } else if (chunk_g == 64) {
        rc = dispatch_subpage_rq<64>(
            r_pad, q_per_req, ks, grid, stream,
            (const __half*)q_h, (const __half*)w_h, (const uint8_t*)ik_pool, (const float*)ik_scales,
            (const int32_t*)req_pool_idx, (const int32_t*)total_lens, (const int32_t*)page_prefix,
            (const int32_t*)req_to_token, (float*)chunk_scores,
            bs, rtt_stride, chunk_stride, sink_tokens, local_window, slice_id, num_slices
        );
    } else {
        return -1;
    }
    if (rc != 0) return rc;
    return (int)cudaGetLastError();
}

extern "C" int subpage_topk_gather_launch(
    const void* chunk_scores,
    const void* req_pool_idx,
    const void* raw_seq_lens,
    const void* total_lens,
    const void* req_to_token,
    void* topk_slots_out,
    void* sel_packed_out,
    int bs, int chunk_stride, int rtt_stride,
    int k_budget, int chunk_g,
    cudaStream_t stream
) {
    if (bs <= 0) return 0;
    if (k_budget <= 0) return -2;
    if (chunk_g == 16) {
        if ((k_budget / 16) > SUBPAGE_MAX_K_CHUNKS) return -2;
        subpage_topk_gather_kernel<16><<<bs, 256, 0, stream>>>(
            (const float*)chunk_scores,
            (const int32_t*)req_pool_idx,
            (const int32_t*)raw_seq_lens,
            (const int32_t*)total_lens,
            (const int32_t*)req_to_token,
            (int32_t*)topk_slots_out,
            (int64_t*)sel_packed_out,
            bs, chunk_stride, rtt_stride, k_budget
        );
    } else if (chunk_g == 64) {
        if ((k_budget / 64) > SUBPAGE_MAX_K_CHUNKS) return -2;
        subpage_topk_gather_kernel<64><<<bs, 256, 0, stream>>>(
            (const float*)chunk_scores,
            (const int32_t*)req_pool_idx,
            (const int32_t*)raw_seq_lens,
            (const int32_t*)total_lens,
            (const int32_t*)req_to_token,
            (int32_t*)topk_slots_out,
            (int64_t*)sel_packed_out,
            bs, chunk_stride, rtt_stride, k_budget
        );
    } else {
        return -1;
    }
    return (int)cudaGetLastError();
}
"""

_LIB: Optional[ctypes.CDLL] = None
_LAST_PTXAS_LOG: str = ""


def resolve_d16_r_pad(r_heads: int) -> int:
    if r_heads <= 8:
        return 8
    if r_heads <= 16:
        return 16
    if r_heads <= 32:
        return 32
    return 0


def compute_chunk_stride(max_seq_len: int, chunk_g: int) -> int:
    if chunk_g not in (16, 64):
        raise ValueError(f"Unsupported chunk_g={chunk_g}; expected 16 or 64")
    if max_seq_len <= 0:
        return 0
    return (max_seq_len + chunk_g - 1) // chunk_g


_SUBPAGE_EXTRA_NVCC_FLAGS: Tuple[str, ...] = ("--use_fast_math", "--ptxas-options=-v")


def _nvcc_build_cmd(cu_path: Path, so_path: Path, nvcc_bin: Optional[str] = None) -> list[str]:
    cmd = build_nvcc_cmd(
        cu_path,
        so_path,
        arch="sm_90a",
        extra_nvcc_flags=_SUBPAGE_EXTRA_NVCC_FLAGS,
        allow_fast_math=True,
        nvcc_bin=nvcc_bin,
    )
    return ["-shared" if fl == "--shared" else fl for fl in cmd]


def get_last_ptxas_log() -> str:
    return _LAST_PTXAS_LOG


def _configure_lib_signatures(lib: ctypes.CDLL) -> ctypes.CDLL:
    lib.subpage_prep_qw_and_prefix.argtypes = [
        ctypes.c_void_p,  # iq_bf16
        ctypes.c_void_p,  # iw_f32
        ctypes.c_void_p,  # q_h_out
        ctypes.c_void_p,  # w_h_out
        ctypes.c_void_p,  # raw_seq_lens
        ctypes.c_void_p,  # total_lens
        ctypes.c_void_p,  # page_prefix_out
        ctypes.c_int,     # bs
        ctypes.c_int,     # q_per_req
        ctypes.c_int,     # r_act
        ctypes.c_int,     # r_pad
        ctypes.c_int,     # k_eff
        ctypes.c_float,   # q_mul
        ctypes.c_void_p,  # stream
    ]
    lib.subpage_prep_qw_and_prefix.restype = ctypes.c_int

    lib.d16_p64_subpage_score_launch.argtypes = [
        ctypes.c_void_p,  # q_h
        ctypes.c_void_p,  # w_h
        ctypes.c_void_p,  # ik_pool
        ctypes.c_void_p,  # ik_scales
        ctypes.c_void_p,  # req_pool_idx
        ctypes.c_void_p,  # total_lens
        ctypes.c_void_p,  # page_prefix
        ctypes.c_void_p,  # req_to_token
        ctypes.c_void_p,  # chunk_scores
        ctypes.c_int,     # bs
        ctypes.c_int,     # rtt_stride
        ctypes.c_int,     # chunk_stride
        ctypes.c_int,     # sink_tokens
        ctypes.c_int,     # local_window
        ctypes.c_int,     # slice_id
        ctypes.c_int,     # num_slices
        ctypes.c_int,     # r_pad
        ctypes.c_int,     # q_per_req
        ctypes.c_int,     # chunk_g
        ctypes.c_int,     # use_k_scale
        ctypes.c_int,     # grid
        ctypes.c_void_p,  # stream
    ]
    lib.d16_p64_subpage_score_launch.restype = ctypes.c_int

    lib.subpage_topk_gather_launch.argtypes = [
        ctypes.c_void_p,  # chunk_scores
        ctypes.c_void_p,  # req_pool_idx
        ctypes.c_void_p,  # raw_seq_lens (nullable)
        ctypes.c_void_p,  # total_lens
        ctypes.c_void_p,  # req_to_token
        ctypes.c_void_p,  # topk_slots_out (nullable)
        ctypes.c_void_p,  # sel_packed_out (nullable)
        ctypes.c_int,     # bs
        ctypes.c_int,     # chunk_stride
        ctypes.c_int,     # rtt_stride
        ctypes.c_int,     # k_budget
        ctypes.c_int,     # chunk_g
        ctypes.c_void_p,  # stream
    ]
    lib.subpage_topk_gather_launch.restype = ctypes.c_int
    return lib


def build_subpage_topk_cuda_lib(force_rebuild: bool = False) -> ctypes.CDLL:
    """JIT-compile and load `libsubpage_topk_sm90_<hash>.so` via `_cuda_jit` (`-arch=sm_90a`)."""
    global _LIB, _LAST_PTXAS_LOG
    if _LIB is not None and not force_rebuild:
        return _LIB

    build_dir = Path(os.environ.get("SPARSE_BUILD_DIR", "/tmp/pdw/build"))
    lib, ptxas_log = build_and_load_cuda_so(
        "subpage_topk_sm90",
        SUBPAGE_TOPK_CUDA_SRC,
        build_dir=build_dir,
        extra_nvcc_flags=_SUBPAGE_EXTRA_NVCC_FLAGS,
        arch="sm_90a",
        allow_fast_math=True,
        force_rebuild=force_rebuild,
        configure_fn=_configure_lib_signatures,
    )
    _LAST_PTXAS_LOG = ptxas_log
    _LIB = lib
    return lib


def get_subpage_topk_cuda_lib() -> ctypes.CDLL:
    return build_subpage_topk_cuda_lib(force_rebuild=False)


def prep_subpage_cuda_inputs(
    iq: Tensor,
    iw: Tensor,
    raw_seq_lens: Optional[Tensor],
    total_lens: Tensor,
    k_eff: int,
    q_per_req: int,
    r_heads: int,
    q_mul: float = 1.0,
) -> Tuple[Tensor, Tensor, Tensor, int]:
    """Prepare FP16 Q/W and ragged 64-token page prefix for Kernel 1."""
    r_pad = resolve_d16_r_pad(r_heads)
    if r_pad <= 0:
        raise ValueError(f"Unsupported r_heads={r_heads} for CUDA D=16 subpage scorer")
    n_tok = int(iq.shape[0])
    bs = n_tok // q_per_req
    dev = iq.device
    q_h = torch.empty((n_tok, r_pad, 16), dtype=torch.float16, device=dev)
    w_h = torch.empty((n_tok, r_pad), dtype=torch.float16, device=dev)
    page_prefix = torch.empty((bs + 1,), dtype=torch.int32, device=dev)
    lib = get_subpage_topk_cuda_lib()
    stream = torch.cuda.current_stream(dev).cuda_stream
    rc = lib.subpage_prep_qw_and_prefix(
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
        raise RuntimeError(f"subpage_prep_qw_and_prefix failed with cudaError={rc}")
    return q_h, w_h, page_prefix, r_pad


def launch_d16_subpage_score(
    q_h: Tensor,
    w_h: Tensor,
    ik_pool: Tensor,
    ik_sc_t: Optional[Tensor],
    req_pool_indices: Tensor,
    total_lens: Tensor,
    page_prefix: Tensor,
    req_to_token: Tensor,
    chunk_scores: Tensor,
    bs: int,
    chunk_stride: int,
    sink_tokens: int,
    local_window: int,
    r_pad: int,
    q_per_req: int,
    chunk_g: int = 16,
    use_k_scale: bool = False,
    slice_id: int = 0,
    num_slices: int = 1,
    grid_ctas: int = 1056,
) -> None:
    """Launch Kernel 1 (`d16_p64_subpage_score_launch`)."""
    if chunk_g not in (16, 64):
        raise ValueError(f"Unsupported chunk_g={chunk_g}; expected 16 or 64")
    if int(num_slices) <= 0:
        raise ValueError(f"num_slices must be > 0, got {num_slices}")
    if int(bs) <= 0:
        return
    if req_pool_indices.dtype != torch.int32 or total_lens.dtype != torch.int32 or page_prefix.dtype != torch.int32:
        raise TypeError("req_pool_indices, total_lens, and page_prefix must be torch.int32")
    if chunk_scores.ndim != 2 or chunk_scores.stride(1) != 1 or chunk_scores.dtype != torch.float32:
        raise ValueError(f"chunk_scores must be 2D float32 contiguous on dim 1, got shape={tuple(chunk_scores.shape)} strides={chunk_scores.stride()} dtype={chunk_scores.dtype}")
    if int(chunk_stride) > int(chunk_scores.shape[1]):
        raise ValueError(f"chunk_stride={chunk_stride} exceeds chunk_scores.shape[1]={chunk_scores.shape[1]}")
    lib = get_subpage_topk_cuda_lib()
    stream = torch.cuda.current_stream(q_h.device).cuda_stream
    rc = lib.d16_p64_subpage_score_launch(
        q_h.data_ptr(),
        w_h.data_ptr(),
        ik_pool.data_ptr(),
        ik_sc_t.data_ptr() if (use_k_scale and ik_sc_t is not None) else 0,
        req_pool_indices.data_ptr(),
        total_lens.data_ptr(),
        page_prefix.data_ptr(),
        req_to_token.data_ptr(),
        chunk_scores.data_ptr(),
        int(bs),
        int(req_to_token.stride(0)),
        int(chunk_stride),
        int(sink_tokens),
        int(local_window),
        int(slice_id),
        int(num_slices),
        int(r_pad),
        int(q_per_req),
        int(chunk_g),
        1 if use_k_scale else 0,
        max(1, int(grid_ctas)),
        ctypes.c_void_p(stream),
    )
    if rc != 0:
        raise RuntimeError(f"d16_p64_subpage_score_launch failed with cudaError={rc}")


def launch_subpage_topk_gather(
    chunk_scores: Tensor,
    req_pool_indices: Tensor,
    total_lens: Tensor,
    req_to_token: Tensor,
    topk_slots: Optional[Tensor],
    k_budget: int,
    chunk_g: int = 16,
    raw_seq_lens: Optional[Tensor] = None,
    sel_packed: Optional[Tensor] = None,
) -> None:
    """Launch Kernel 2 (`subpage_topk_gather_launch`)."""
    if chunk_g not in (16, 64):
        raise ValueError(f"Unsupported chunk_g={chunk_g}; expected 16 or 64")
    if topk_slots is None and sel_packed is None:
        raise ValueError("At least one of topk_slots or sel_packed must be provided")
    bs = int(total_lens.shape[0])
    if bs <= 0:
        return
    if req_pool_indices.dtype != torch.int32 or total_lens.dtype != torch.int32:
        raise TypeError("req_pool_indices and total_lens must be torch.int32")
    if raw_seq_lens is not None and raw_seq_lens.dtype != torch.int32:
        raise TypeError("raw_seq_lens must be torch.int32")
    if chunk_scores.ndim != 2 or chunk_scores.stride(1) != 1 or chunk_scores.dtype != torch.float32:
        raise ValueError(
            f"chunk_scores must be 2D float32 contiguous on dim 1, got shape={tuple(chunk_scores.shape)} strides={chunk_scores.stride()} dtype={chunk_scores.dtype}"
        )
    if chunk_scores.stride(0) != chunk_scores.shape[1]:
        raise ValueError(
            f"chunk_scores must be contiguous 2D (stride(0)={chunk_scores.stride(0)} != shape[1]={chunk_scores.shape[1]})"
        )
    chunk_stride = int(chunk_scores.shape[1])
    lib = get_subpage_topk_cuda_lib()
    stream = torch.cuda.current_stream(total_lens.device).cuda_stream
    rc = lib.subpage_topk_gather_launch(
        chunk_scores.data_ptr(),
        req_pool_indices.data_ptr(),
        raw_seq_lens.data_ptr() if raw_seq_lens is not None else 0,
        total_lens.data_ptr(),
        req_to_token.data_ptr(),
        topk_slots.data_ptr() if topk_slots is not None else 0,
        sel_packed.data_ptr() if sel_packed is not None else 0,
        bs,
        chunk_stride,
        int(req_to_token.stride(0)),
        int(k_budget),
        int(chunk_g),
        ctypes.c_void_p(stream),
    )
    if rc != 0:
        raise RuntimeError(f"subpage_topk_gather_launch failed with cudaError={rc}")


# ============================================================================
# Pure-PyTorch Exact Reference Implementations (CPU & GPU verifiable)
# ============================================================================

def _is_torch_tensor(x: Any) -> bool:
    return torch is not None and isinstance(x, torch.Tensor)


def ordered_fp32_key_scalar(x: float) -> int:
    """Bit-exact scalar equivalent of CUDA `ordered_fp32(float)`."""
    if math.isnan(x):
        return 0
    if x == 0.0:
        x = 0.0
    try:
        packed = struct.pack("<f", x)
    except OverflowError:
        packed = struct.pack("<f", math.copysign(float("inf"), x))
    u = struct.unpack("<I", packed)[0]
    return ((~u) & 0xFFFFFFFF) if (u & 0x80000000) else (u ^ 0x80000000)


def _ordered_fp32_keys(x: Any) -> Any:
    """Exact equivalent of CUDA `ordered_fp32(float)` for bit-exact tie/NaN order."""
    if _is_torch_tensor(x):
        x32 = x.to(torch.float32).clone()
        nan_mask = torch.isnan(x32)
        x32 = torch.where(x32 == 0.0, torch.zeros_like(x32), x32)
        u = x32.view(torch.int32).to(torch.int64) & 0xFFFFFFFF
        neg = (u & 0x80000000) != 0
        ordered = torch.where(neg, (~u) & 0xFFFFFFFF, u ^ 0x80000000)
        return torch.where(nan_mask, torch.zeros_like(ordered), ordered)
    return [ordered_fp32_key_scalar(float(v)) for v in x]


def ref_d16_subpage_score(
    iq: Any,
    iw: Any,
    ik_pool: Any,
    req_pool_indices: Any,
    total_lens: Any,
    req_to_token: Any,
    *,
    chunk_g: int = 16,
    q_per_req: int = 4,
    sink_tokens: int = 0,
    local_window: int = 0,
    k_budget: int = 0,
    raw_seq_lens: Optional[Any] = None,
    ik_scales: Optional[Any] = None,
    chunk_stride: Optional[int] = None,
    q_mul: float = 1.0,
) -> Any:
    """Pure-PyTorch (or pure-Python fallback) reference for Kernel 1 (`d16_p64_subpage_score_launch`).

    Computes ReLU-weighted D=16 Indexer scores pooled by max over `q_per_req` causal
    queries, max-reduces over contiguous `chunk_g`-token chunks (`G in {16, 64}`),
    and applies chunk-level sink/local sentinel (`SUBPAGE_SENTINEL = 1.0e30f`) to any
    valid chunk overlapping `[0, sink_tokens)` or `[tl - q_per_req - local_window + 1, tl)`.
    """
    if chunk_g not in (16, 64):
        raise ValueError(f"Unsupported chunk_g={chunk_g}; expected 16 or 64")

    if _is_torch_tensor(iq):
        bs = int(total_lens.shape[0])
        dev = iq.device
        max_tl = int(total_lens.max().item()) if bs > 0 else 0
        min_stride = compute_chunk_stride(max(1, max_tl), chunk_g)
        stride = int(chunk_stride) if chunk_stride is not None else min_stride

        out = torch.full((bs, stride), float("-inf"), dtype=torch.float32, device=dev)
        iq_3d = iq.reshape(bs, q_per_req, -1, 16).to(torch.float32) * float(q_mul)
        iw_3d = iw.reshape(bs, q_per_req, -1).to(torch.float32)
        ik_f32 = ik_pool.to(torch.float32)

        for b in range(bs):
            rsl = int(raw_seq_lens[b].item()) if raw_seq_lens is not None else 1
            tl = int(total_lens[b].item())
            if rsl <= 0 or tl <= 0 or (k_budget > 0 and tl <= k_budget):
                continue

            req_idx = int(req_pool_indices[b].item())
            slots = req_to_token[req_idx, :tl].to(torch.long)
            k_tok = ik_f32[slots]  # [tl, 16]
            q_b = iq_3d[b]         # [q_per_req, r, 16]
            w_b = iw_3d[b]         # [q_per_req, r]

            dots = torch.einsum("td,qrd->tqr", k_tok, q_b)
            relu_w = torch.relu(dots) * w_b.unsqueeze(0)
            q_scores = relu_w.sum(dim=-1)  # [tl, q_per_req]

            first_q_pos = tl - q_per_req
            pos_vec = torch.arange(tl, device=dev).unsqueeze(1)
            q_pos_vec = first_q_pos + torch.arange(q_per_req, device=dev).unsqueeze(0)
            causal_mask = pos_vec <= q_pos_vec
            q_scores = torch.where(causal_mask, q_scores, torch.full_like(q_scores, float("-inf")))
            tok_scores = q_scores.max(dim=-1).values

            if ik_scales is not None:
                tok_scores = tok_scores * ik_scales[slots].to(torch.float32)

            n_chunks = (tl + chunk_g - 1) // chunk_g
            local_thresh = first_q_pos - local_window
            eff_chunks = min(n_chunks, stride)
            for c in range(eff_chunks):
                c_start = c * chunk_g
                c_end = min(c_start + chunk_g, tl)
                c_last = c_end - 1
                if c_start < sink_tokens or c_last > local_thresh:
                    out[b, c] = SUBPAGE_SENTINEL
                else:
                    out[b, c] = tok_scores[c_start:c_end].max()
        return out

    # Pure-Python sequence fallback (zero external dependencies).
    bs = len(total_lens)
    max_tl = max((int(v) for v in total_lens), default=0)
    min_stride = compute_chunk_stride(max(1, max_tl), chunk_g)
    stride = int(chunk_stride) if chunk_stride is not None else min_stride
    out_py: list[list[float]] = [[float("-inf")] * stride for _ in range(bs)]

    for b in range(bs):
        rsl = int(raw_seq_lens[b]) if raw_seq_lens is not None else 1
        tl = int(total_lens[b])
        if rsl <= 0 or tl <= 0 or (k_budget > 0 and tl <= k_budget):
            continue
        req_idx = int(req_pool_indices[b])
        rtt_row = req_to_token[req_idx]
        first_q_pos = tl - q_per_req
        local_thresh = first_q_pos - local_window

        q_rows = [
            [[float(v) * float(q_mul) for v in head] for head in iq[b * q_per_req + qi]]
            for qi in range(q_per_req)
        ]
        w_rows = [
            [float(v) for v in iw[b * q_per_req + qi]]
            for qi in range(q_per_req)
        ]

        n_chunks = (tl + chunk_g - 1) // chunk_g
        eff_chunks = min(n_chunks, stride)
        for c in range(eff_chunks):
            c_start = c * chunk_g
            c_end = min(c_start + chunk_g, tl)
            c_last = c_end - 1
            if c_start < sink_tokens or c_last > local_thresh:
                out_py[b][c] = SUBPAGE_SENTINEL
                continue
            cmax = float("-inf")
            for pos in range(c_start, c_end):
                slot = int(rtt_row[pos])
                k_vec = ik_pool[slot]
                best = float("-inf")
                for qi in range(q_per_req):
                    if pos <= first_q_pos + qi:
                        s_q = 0.0
                        for q_h, w_h in zip(q_rows[qi], w_rows[qi]):
                            dot = sum(kv * qv for kv, qv in zip(k_vec, q_h))
                            if dot > 0.0:
                                s_q += dot * w_h
                        if s_q > best:
                            best = s_q
                if ik_scales is not None:
                    best *= float(ik_scales[slot])
                if best > cmax:
                    cmax = best
            out_py[b][c] = cmax
    return out_py


def ref_subpage_topk_gather(
    chunk_scores: Any,
    req_pool_indices: Any,
    total_lens: Any,
    req_to_token: Any,
    k_budget: int,
    chunk_g: int = 16,
    *,
    raw_seq_lens: Optional[Any] = None,
    return_packed: bool = False,
) -> Any:
    """Pure-PyTorch (or pure-Python fallback) exact reference for Kernel 2 (`subpage_topk_gather_launch`).

    Matches the CUDA kernel bit-for-bit on:
    - inactive/padded requests (`raw_seq_lens[b] <= 0` or `total_lens[b] <= 0`) -> all `-1`
    - short requests (`0 < tl <= k_budget`) -> direct `req_to_token[req_idx, 0..tl-1]` + `-1` pad
    - long requests (`tl > k_budget`) -> top `k_chunks = k_budget // chunk_g` chunks by exact
      IEEE-754 ordered-FP32 key (with lowest-chunk-index tie-breaking), sorted in strictly
      ascending chunk order, expanded to `pos = c * chunk_g + t` with `pos >= tl` masked to `-1`,
      and gathered through `req_to_token[req_pool_indices[b], pos]`.
    """
    if chunk_g not in (16, 64):
        raise ValueError(f"Unsupported chunk_g={chunk_g}; expected 16 or 64")
    if k_budget <= 0:
        raise ValueError(f"k_budget must be > 0, got {k_budget}")

    if _is_torch_tensor(total_lens):
        bs = int(total_lens.shape[0])
        dev = total_lens.device
        topk_slots = torch.full((bs, k_budget), -1, dtype=torch.int32, device=dev)
        sel_packed = torch.full((bs, k_budget), -1, dtype=torch.int64, device=dev) if return_packed else None

        chunk_stride = int(chunk_scores.shape[1]) if chunk_scores.ndim >= 2 else int(chunk_scores.shape[0])

        for b in range(bs):
            rsl = int(raw_seq_lens[b].item()) if raw_seq_lens is not None else 1
            tl = int(total_lens[b].item())
            if rsl <= 0 or tl <= 0:
                continue

            req_idx = int(req_pool_indices[b].item())
            rtt_row = req_to_token[req_idx]

            if tl <= k_budget:
                pos = torch.arange(tl, device=dev, dtype=torch.long)
                slots = rtt_row[pos].to(torch.int32)
                topk_slots[b, :tl] = slots
                if sel_packed is not None:
                    sel_packed[b, :tl] = (slots.to(torch.int64) << 20) | (pos & 0xFFFFF)
                continue

            n_chunks = (tl + chunk_g - 1) // chunk_g
            eff_chunks = min(n_chunks, chunk_stride)
            if eff_chunks <= 0:
                continue
            k_chunks = k_budget // chunk_g
            if k_chunks <= 0:
                k_chunks = 1
            k_chunks = min(k_chunks, eff_chunks, MAX_K_CHUNKS)

            if k_chunks >= eff_chunks:
                sel_chunks = torch.arange(eff_chunks, device=dev, dtype=torch.long)
            else:
                row_keys = _ordered_fp32_keys(chunk_scores[b, :eff_chunks])
                _, desc_idx = torch.sort(row_keys, descending=True, stable=True)
                sel_chunks = torch.sort(desc_idx[:k_chunks]).values.to(torch.long)

            offsets = torch.arange(chunk_g, device=dev, dtype=torch.long)
            positions = (sel_chunks.unsqueeze(1) * chunk_g + offsets.unsqueeze(0)).reshape(-1)
            n_out = min(int(positions.shape[0]), k_budget)
            positions = positions[:n_out]
            valid = positions < tl
            safe_pos = torch.where(valid, positions, torch.zeros_like(positions))
            gathered = rtt_row[safe_pos].to(torch.int32)
            topk_slots[b, :n_out] = torch.where(valid, gathered, torch.full_like(gathered, -1))
            if sel_packed is not None:
                packed = (gathered.to(torch.int64) << 20) | (safe_pos & 0xFFFFF)
                sel_packed[b, :n_out] = torch.where(valid, packed, torch.full_like(packed, -1))

        if return_packed:
            assert sel_packed is not None
            return topk_slots, sel_packed
        return topk_slots

    # Pure-Python sequence fallback (zero external dependencies).
    bs = len(total_lens)
    topk_slots_py: list[list[int]] = [[-1] * k_budget for _ in range(bs)]
    sel_packed_py: Optional[list[list[int]]] = (
        [[-1] * k_budget for _ in range(bs)] if return_packed else None
    )

    for b in range(bs):
        rsl = int(raw_seq_lens[b]) if raw_seq_lens is not None else 1
        tl = int(total_lens[b])
        if rsl <= 0 or tl <= 0:
            continue

        req_idx = int(req_pool_indices[b])
        rtt_row = req_to_token[req_idx]

        if tl <= k_budget:
            for pos in range(tl):
                slot = int(rtt_row[pos])
                topk_slots_py[b][pos] = slot
                if sel_packed_py is not None:
                    sel_packed_py[b][pos] = (slot << 20) | (pos & 0xFFFFF)
            continue

        row_scores = chunk_scores[b]
        n_chunks = (tl + chunk_g - 1) // chunk_g
        eff_chunks = min(n_chunks, len(row_scores))
        if eff_chunks <= 0:
            continue
        k_chunks = k_budget // chunk_g
        if k_chunks <= 0:
            k_chunks = 1
        k_chunks = min(k_chunks, eff_chunks, MAX_K_CHUNKS)

        if k_chunks >= eff_chunks:
            sel_chunks_py = list(range(eff_chunks))
        else:
            keys = [ordered_fp32_key_scalar(float(row_scores[c])) for c in range(eff_chunks)]
            # Python sort is Timsort (stable): sorting by (-key, c) picks highest keys,
            # breaking ties by lowest chunk index first.
            order = sorted(range(eff_chunks), key=lambda c: (-keys[c], c))
            sel_chunks_py = sorted(order[:k_chunks])

        out_i = 0
        for c in sel_chunks_py:
            base = c * chunk_g
            for t in range(chunk_g):
                if out_i >= k_budget:
                    break
                pos = base + t
                if pos < tl:
                    slot = int(rtt_row[pos])
                    topk_slots_py[b][out_i] = slot
                    if sel_packed_py is not None:
                        sel_packed_py[b][out_i] = (slot << 20) | (pos & 0xFFFFF)
                else:
                    topk_slots_py[b][out_i] = -1
                    if sel_packed_py is not None:
                        sel_packed_py[b][out_i] = -1
                out_i += 1
            if out_i >= k_budget:
                break

    if return_packed:
        assert sel_packed_py is not None
        return topk_slots_py, sel_packed_py
    return topk_slots_py
