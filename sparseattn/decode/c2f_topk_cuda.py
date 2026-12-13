"""Hopper SM90 Fused 2-Stage Coarse-to-Fine Exact Token Top-K + Physical Slot Packing.

Single-CTA-per-batch-row fused SM90 CUDA kernel (`grid = B`, `block = 1024` threads = 32 warps,
`45,520 B` static SMEM < 48 KB, zero intermediate global buffers, zero host sync, CUDA-Graph safe):

1. **Stage 1 (Coarse Chunk Selection — 16-bit Ordered-BF16 2-Pass 256-Bin Radix)**:
   - Reads `chunk_max_f32[b, 0..ceil(tl/G)-1]` (`32 KB/row` at `S=128K, G=16`, L2-resident!)
     using coalesced 128-bit `float4` loads, converts each `chunk_max` to a 16-bit ordered
     BF16 key (`cvt.rn.bf16.f32`, 100% lossless for BF16 token scores!), and caches up to
     `16,384` keys (`32 KB` SMEM, covering `S <= 256K` at `G=16` and `S <= 1M` at `G=64`).
   - Runs a lightweight 2-pass (8+8-bit, 256-bin) radix select using 4 bank-disjoint SMEM
     histogram copies (`s_hist_p0[4][264]`) + pre-zeroed 2-copy Pass-1 histogram
     (`s_hist_p1[2][264]`) + single-warp conflict-free early-break pivot scan (~60 cycles).
   - Compacts top `M_c = min(eff_chunks, ceil(cand_tokens / G))` chunk IDs in strictly ascending
     order with deterministic lowest-chunk-index tie-breaking via **1-barrier warp-contiguous
     bitmask compaction** into SMEM `uint16_t s_cand_chunks[3072]` (`6,144 B`, covering
     `S <= 1,048,576` at `G=16` and `S <= 4,194,304` at `G=64`), fusing Stage 2 histogram
     zeroing into the single post-Stage-1 barrier.

2. **Stage 2 (Exact Token BF16 Top-K + Fused `req_to_token` Gather & Packing)**:
   - Reuses the 32 KB SMEM key buffer (`s_keys[16384]`) to cache up to `16,384` candidate
     ordered-BF16 keys (`cand_tokens in {4096, 8192, 16384}` read ONCE via coalesced 128-bit
     `uint4` loads = 8 BF16s/load; `cand_tokens in {32768, 49152}` streams cleanly via `uint4`
     from L2 while still keeping compaction bitmasks in registers: `n_steps <= 48 <= 64`).
   - Runs a 2-pass (8+8-bit, 256-bin) exact ordered-BF16 radix select with warp-skip Pass 1
     and early exit.
   - Compacts exact top `k_budget` token positions in strictly ascending logical order with
     lowest-position tie-breaking via **1-barrier warp-contiguous bitmask compaction**, gathers
     `phys_slot = req_to_token[req_idx, pos]`, and writes:
       - `sel_packed` (`int64`, `(int64_t(phys_slot) << 20) | (pos & 0xFFFFF)`, or `-1`)
       - `topk_slots` (`int32`, `phys_slot`, or `-1`)
       - `topk_pos`   (`int32`, logical `pos`, or `-1`)
     matching `sglang_qwen38_sparse.py`'s `_map_sgl_pos_to_packed_slot_pos_kernel` and
     `subpage_topk_cuda.py` conventions bit-for-bit.

Total CTA barriers: **<= 12 `__syncthreads()`** worst-case across Stage 1 + Stage 2 + gather
(8-10 on Pass-0 early exit, 6 when Stage 1 is bypassed), down from 85-130 in v1.

Supports `chunk_g in {16, 64}`, `cand_tokens in {4096, 8192, 16384, 32768, 49152}` (and any valid
`cand_tokens >= k_budget` with `ceil(cand_tokens / chunk_g) <= 3072`, giving pigeonhole-provably
100% lossless exact Top-K for both `k=2048` @ `cand=32768` and `k=3072` @ `cand=49152` at `G=16`),
`local_window` & `sink_tokens` exact priority, `seq_len <= k_budget` / `seq_len == 0` / inactive
fast paths, `q_per_req` `req_pool_indices` mapping, and optional SM90 PDL
(`cudaLaunchAttributeProgrammaticStreamSerialization` + `cudaGridDependencySynchronize`).
"""

from __future__ import annotations

import ctypes
import fcntl
import math
import os
import struct
import subprocess
from pathlib import Path
from typing import Any, Optional, Sequence, Tuple, Union

from sparseattn.decode._cuda_jit import build_and_load_cuda_so, build_nvcc_cmd

try:
    import torch
    from torch import Tensor
except ImportError:  # pragma: no cover - CPU-only login environments without PyTorch
    torch = None  # type: ignore[assignment]
    Tensor = Any  # type: ignore[misc,assignment]

MAX_CAND_CHUNKS: int = 3072
SMEM_F32_KEY_CAP: int = 16384  # Backward-compatible alias: Stage 1 now caches 16,384 u16 ordered-BF16 keys (32 KB)
SMEM_STAGE1_KEY_CAP: int = 16384
SMEM_BF16_KEY_CAP: int = 16384
C2F_HIST_STRIDE: int = 264
SUPPORTED_CHUNK_G: Tuple[int, ...] = (16, 64)
DEFAULT_CAND_TOKENS: int = 8192

C2F_TOPK_CUDA_SRC = r"""
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <stddef.h>
#include <math.h>

#define C2F_THREADS 1024
#define C2F_WARPS 32
#define C2F_MAX_CAND_CHUNKS 3072
#define C2F_SMEM_KEY_CAP 16384
#define C2F_HIST_STRIDE 264

// Branchless monotonic uint16 key for raw BF16 bits:
// NaN -> 0, -inf -> 0x007F, -0.0 == +0.0 -> 0x8000, +inf -> 0xFF80 (< sink 0xFFFE < local 0xFFFF).
__device__ __forceinline__ uint16_t c2f_ordered_bf16(uint16_t raw_bits) {
    uint32_t r = (raw_bits == 0x8000u) ? 0u : (uint32_t)raw_bits;
    uint32_t mask = (r & 0x8000u) ? 0xFFFFu : 0x8000u;
    uint32_t ord = r ^ mask;
    return ((r & 0x7FFFu) > 0x7F80u) ? (uint16_t)0u : (uint16_t)ord;
}

// Convert float32 chunk_max -> BF16 (1 instruction: cvt.rn.bf16.f32) -> ordered uint16 key.
// 100% bit-exact lossless for chunk_max computed from BF16 token scores.
__device__ __forceinline__ uint16_t c2f_ordered_bf16_from_f32(float x) {
    __nv_bfloat16 bf = __float2bfloat16(x);
    uint16_t raw = *reinterpret_cast<const uint16_t*>(&bf);
    return c2f_ordered_bf16(raw);
}

__device__ __forceinline__ uint16_t c2f_chunk_key_u16(
    float raw_val, int c, int chunk_g, int tl, int sink_tokens, int local_start
) {
    int c_start = c * chunk_g;
    int c_end = min(c_start + chunk_g, tl);
    if (local_start < tl && c_end > local_start) return (uint16_t)0xFFFFu;
    if (sink_tokens > 0 && c_start < sink_tokens) return (uint16_t)0xFFFEu;
    return c2f_ordered_bf16_from_f32(raw_val);
}

__device__ __forceinline__ uint16_t c2f_tok_key(
    uint16_t raw_bits, int pos, int tl, int sink_tokens, int local_start
) {
    if (local_start < tl && pos >= local_start) return (uint16_t)0xFFFFu;
    if (sink_tokens > 0 && pos < sink_tokens) return (uint16_t)0xFFFEu;
    return c2f_ordered_bf16(raw_bits);
}

// Direct SM90 shared-memory atomicAdd (1.30x-1.33x faster than software-emulated __match_any_sync).
__device__ __forceinline__ void c2f_warp_hist_add(uint32_t* hist, uint32_t bin, bool valid) {
    if (valid) {
        atomicAdd(&hist[bin], 1u);
    }
}

// Zero both 4-copy Pass-0 (4*256) and 2-copy Pass-1 (2*256) histograms in <=2 branchless stores/thread (1024 threads).
__device__ __forceinline__ void c2f_zero_both_hists(
    uint32_t* __restrict__ hist_p0_base,
    uint32_t* __restrict__ hist_p1_base,
    int tid
) {
    const int c0 = tid >> 8;     // 0..3
    const int b0 = tid & 255;    // 0..255
    hist_p0_base[c0 * C2F_HIST_STRIDE + b0] = 0u;
    if (c0 < 2) {
        hist_p1_base[c0 * C2F_HIST_STRIDE + b0] = 0u;
    }
}

// Warp-0 conflict-free early-break descending 256-bin pivot scan over NCOPIES in {2, 4}.
// Writes s_state[0]=pivot_bin, s_state[1]=rem_in_pivot, s_state[2]=pivot_cnt.
// Caller must __syncthreads() before (histogram ready) and after (s_state visible).
template<int NCOPIES>
__device__ __forceinline__ void c2f_select_pivot_256(
    const uint32_t* __restrict__ hist_base,
    uint32_t rem,
    uint32_t* __restrict__ s_state
) {
    static_assert(NCOPIES == 2 || NCOPIES == 4, "NCOPIES must be 2 or 4");
    const int tid = threadIdx.x;
    if (tid < 32) {
        const int lane = tid;
        uint32_t running = 0u;
        #pragma unroll
        for (int blk = 0; blk < 8; ++blk) {
            int bin = 255 - (blk * 32 + lane);
            uint32_t c;
            if constexpr (NCOPIES == 4) {
                c = hist_base[0 * C2F_HIST_STRIDE + bin]
                  + hist_base[1 * C2F_HIST_STRIDE + bin]
                  + hist_base[2 * C2F_HIST_STRIDE + bin]
                  + hist_base[3 * C2F_HIST_STRIDE + bin];
            } else {
                c = hist_base[0 * C2F_HIST_STRIDE + bin]
                  + hist_base[1 * C2F_HIST_STRIDE + bin];
            }
            uint32_t w_inc = c;
            #pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                uint32_t prev = __shfl_up_sync(0xffffffffu, w_inc, off);
                if (lane >= off) w_inc += prev;
            }
            uint32_t blk_total = __shfl_sync(0xffffffffu, w_inc, 31);
            if (running + blk_total >= rem) {
                uint32_t r_before = running + (w_inc - c);
                if (r_before < rem && (r_before + c) >= rem) {
                    s_state[0] = (uint32_t)bin;
                    s_state[1] = rem - r_before;
                    s_state[2] = c;
                }
                break;
            }
            running += blk_total;
        }
    }
}

// Zero-barrier warp-shuffle prefix computation for 16-warp ascending compaction.
// Computes this warp's exact output start offset `out_pos`, tie quota `eq_rem`,
// and CTA-wide `total_out` directly from `s_warp_gt[16]` and `s_warp_eq[16]`.
__device__ __forceinline__ void c2f_warp_compact_prefix(
    const uint32_t* __restrict__ s_warp_gt,
    const uint32_t* __restrict__ s_warp_eq,
    uint32_t rem_ties,
    int warp_id,
    int lane,
    uint32_t& out_pos,
    uint32_t& eq_rem,
    uint32_t& total_out
) {
    uint32_t g = (lane < C2F_WARPS) ? s_warp_gt[lane] : 0u;
    uint32_t e = (lane < C2F_WARPS) ? s_warp_eq[lane] : 0u;

    uint32_t e_inc = e;
    #pragma unroll
    for (int off = 1; off < C2F_WARPS; off <<= 1) {
        uint32_t prev = __shfl_up_sync(0xffffffffu, e_inc, off);
        if (lane >= off) e_inc += prev;
    }
    uint32_t e_pre = e_inc - e;
    uint32_t e_take = (e_pre < rem_ties) ? min(e, rem_ties - e_pre) : 0u;

    uint32_t sel_u = g + e_take;
    uint32_t sel_inc = sel_u;
    #pragma unroll
    for (int off = 1; off < C2F_WARPS; off <<= 1) {
        uint32_t prev = __shfl_up_sync(0xffffffffu, sel_inc, off);
        if (lane >= off) sel_inc += prev;
    }
    uint32_t sel_pre = sel_inc - sel_u;

    out_pos   = __shfl_sync(0xffffffffu, sel_pre, warp_id);
    eq_rem    = __shfl_sync(0xffffffffu, e_take, warp_id);
    total_out = __shfl_sync(0xffffffffu, sel_inc, C2F_WARPS - 1);
}

// Compute exact 32-lane selection bitmask for one warp step given gt/eq bitmasks and warp tie quota.
__device__ __forceinline__ uint32_t c2f_step_sel_mask(
    uint32_t gmask, uint32_t emask, uint32_t& eq_rem, int lane
) {
    uint32_t sel_mask = gmask;
    if (eq_rem > 0u && emask != 0u) {
        uint32_t e_cnt = (uint32_t)__popc(emask);
        if (e_cnt <= eq_rem) {
            sel_mask |= emask;
            eq_rem -= e_cnt;
        } else {
            bool my_eq = ((emask >> lane) & 1u) != 0u;
            uint32_t e_rank = (uint32_t)__popc(emask & ((1u << lane) - 1u));
            uint32_t take_mask = __ballot_sync(0xffffffffu, my_eq && (e_rank < eq_rem));
            sel_mask |= take_mask;
            eq_rem = 0u;
        }
    }
    return sel_mask;
}

__device__ __forceinline__ int32_t c2f_lookup_slot(
    const int32_t* __restrict__ pt_row,
    const int32_t* __restrict__ rtt_row,
    int pos,
    int pt_stride
) {
    if (pt_row != nullptr) {
        int pg = pos >> 6;
        if (pg < pt_stride) {
            int32_t base = __ldg(pt_row + pg);
            if (base >= 0) return base + (pos & 63);
        }
    }
    return __ldg(rtt_row + pos);
}

template<int CHUNK_G, bool USE_PDL>
__global__ void __launch_bounds__(C2F_THREADS, 1)
c2f_topk_gather_kernel(
    const uint16_t* __restrict__ SCORES_BF16,  // [BS, SCORE_STRIDE] raw bf16 bits
    const float* __restrict__ CHUNK_MAX_F32,   // [BS, CHUNK_STRIDE]
    const int32_t* __restrict__ REQ_POOL_IDX,  // [BS / REQ_IDX_DIV]
    const int32_t* __restrict__ RAW_SEQ_LENS,  // [BS] (nullable)
    const int32_t* __restrict__ SEQ_LENS,      // [BS]
    const int32_t* __restrict__ REQ_TO_TOKEN,  // [MAX_REQS, RTT_STRIDE]
    const int32_t* __restrict__ PAGE_TABLE,    // [BS, PT_STRIDE] (nullable, page_size=64)
    int32_t* __restrict__ TOPK_SLOTS,          // [BS, K_BUDGET] (nullable)
    int64_t* __restrict__ SEL_PACKED,          // [BS, K_BUDGET] (nullable)
    int32_t* __restrict__ TOPK_POS,            // [BS, K_BUDGET] (nullable)
    int BS, int SCORE_STRIDE, int CHUNK_STRIDE, int RTT_STRIDE, int PT_STRIDE,
    int K_BUDGET, int CAND_TOKENS,
    int LOCAL_WINDOW, int SINK_TOKENS, int REQ_IDX_DIV
) {
    static_assert(CHUNK_G == 16 || CHUNK_G == 64, "CHUNK_G must be 16 or 64");
    constexpr int CHUNK_SHIFT = (CHUNK_G == 16) ? 4 : 6;

    const int b = blockIdx.x;
    if (b >= BS) return;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const int32_t rsl = (RAW_SEQ_LENS != nullptr) ? RAW_SEQ_LENS[b] : 1;
    const int32_t tl = SEQ_LENS[b];

    int32_t* slots_row  = (TOPK_SLOTS != nullptr) ? (TOPK_SLOTS + (size_t)b * K_BUDGET) : nullptr;
    int64_t* packed_row = (SEL_PACKED != nullptr) ? (SEL_PACKED + (size_t)b * K_BUDGET) : nullptr;
    int32_t* pos_row    = (TOPK_POS != nullptr)   ? (TOPK_POS   + (size_t)b * K_BUDGET) : nullptr;

    // Fast path 1: inactive/padded or empty sequence -> fill -1.
    if (rsl <= 0 || tl <= 0) {
#if __CUDA_ARCH__ >= 900
        if constexpr (USE_PDL) cudaGridDependencySynchronize();
#endif
        for (int i = tid; i < K_BUDGET; i += C2F_THREADS) {
            if (slots_row != nullptr) slots_row[i] = -1;
            if (packed_row != nullptr) packed_row[i] = -1;
            if (pos_row != nullptr) pos_row[i] = -1;
        }
        return;
    }

    const int32_t req_idx = REQ_POOL_IDX[(REQ_IDX_DIV > 1) ? (b / REQ_IDX_DIV) : b];
    const int32_t* rtt_row = REQ_TO_TOKEN + (size_t)req_idx * RTT_STRIDE;
    const int32_t* pt_row = (PAGE_TABLE != nullptr && PT_STRIDE > 0)
        ? (PAGE_TABLE + (size_t)b * PT_STRIDE)
        : nullptr;

    // Fast path 2: short sequence (tl <= K_BUDGET) -> emit 0..tl-1 packed, pad -1.
    if (tl <= K_BUDGET) {
#if __CUDA_ARCH__ >= 900
        if constexpr (USE_PDL) cudaGridDependencySynchronize();
#endif
        const int eff_tl_short = min(tl, RTT_STRIDE);
        for (int i = tid; i < K_BUDGET; i += C2F_THREADS) {
            int32_t slot = -1;
            int64_t packed = -1;
            int32_t pos_out = -1;
            if (i < eff_tl_short) {
                slot = __ldg(rtt_row + i);
                packed = (((int64_t)slot) << 20) | ((int64_t)i & 0xFFFFF);
                pos_out = i;
            }
            if (slots_row != nullptr) slots_row[i] = slot;
            if (packed_row != nullptr) packed_row[i] = packed;
            if (pos_row != nullptr) pos_row[i] = pos_out;
        }
        return;
    }

    // Main 2-Stage C2F Path (tl > K_BUDGET): 45,520 B (< 48 KB = 49,152 B) static SMEM total.
    alignas(16) __shared__ uint16_t s_keys[C2F_SMEM_KEY_CAP];           // 32,768 B (Stage 1 & Stage 2 u16 cache)
    alignas(16) __shared__ uint16_t s_cand_chunks[C2F_MAX_CAND_CHUNKS]; //  6,144 B (ascending candidate chunk IDs, <=65535)
    __shared__ uint32_t s_hist_p0[4][C2F_HIST_STRIDE];                  //  4,224 B (4 bank-disjoint Pass-0 copies)
    __shared__ uint32_t s_hist_p1[2][C2F_HIST_STRIDE];                  //  2,112 B (2 bank-disjoint Pass-1 copies)
    __shared__ uint32_t s_warp_gt[C2F_WARPS];                           //    128 B
    __shared__ uint32_t s_warp_eq[C2F_WARPS];                           //    128 B
    __shared__ uint32_t s_state[4];                                     //     16 B

#if __CUDA_ARCH__ >= 900
    if constexpr (USE_PDL) cudaGridDependencySynchronize();
#endif

    const int eff_tl = min(tl, min(SCORE_STRIDE, RTT_STRIDE));
    const int n_chunks = (eff_tl + CHUNK_G - 1) >> CHUNK_SHIFT;
    const int eff_chunks = min(n_chunks, CHUNK_STRIDE);
    if (eff_tl <= 0 || eff_chunks <= 0) {
        for (int i = tid; i < K_BUDGET; i += C2F_THREADS) {
            if (slots_row != nullptr) slots_row[i] = -1;
            if (packed_row != nullptr) packed_row[i] = -1;
            if (pos_row != nullptr) pos_row[i] = -1;
        }
        return;
    }

    const int local_start = (LOCAL_WINDOW > 0) ? max(0, eff_tl - LOCAL_WINDOW) : eff_tl;
    const int sink_t = (SINK_TOKENS > 0) ? SINK_TOKENS : 0;

    int m_c = (CAND_TOKENS + CHUNK_G - 1) >> CHUNK_SHIFT;
    if (m_c <= 0) m_c = 1;
    if (m_c > eff_chunks) m_c = eff_chunks;
    if (m_c > C2F_MAX_CAND_CHUNKS) m_c = C2F_MAX_CAND_CHUNKS;

    const float* chunk_row = CHUNK_MAX_F32 + (size_t)b * CHUNK_STRIDE;

    // ========================================================================
    // STAGE 1: Coarse Chunk Selection (16-bit ordered-BF16, 2-pass 256-bin)
    // ========================================================================
    if (m_c >= eff_chunks) {
        for (int i = tid; i < eff_chunks; i += C2F_THREADS) {
            s_cand_chunks[i] = (uint16_t)i;
        }
        // Pre-zero Stage 2 histograms in the same barrier window!
        c2f_zero_both_hists(&s_hist_p0[0][0], &s_hist_p1[0][0], tid);
        __syncthreads();
    } else {
        const bool use_smem_s1 = (eff_chunks <= C2F_SMEM_KEY_CAP);
        const bool cm_aligned16 = ((((uintptr_t)chunk_row) & 15u) == 0u);
        uint32_t* my_hist0 = s_hist_p0[warp_id & 3];
        uint32_t* my_hist1 = s_hist_p1[warp_id & 1];

        c2f_zero_both_hists(&s_hist_p0[0][0], &s_hist_p1[0][0], tid);
        __syncthreads();

        // ---- Stage 1 Pass 0: High 8 bits [15:8] (256 bins, 4 bank-disjoint copies) ----
        if (cm_aligned16) {
            const int n_vec4 = eff_chunks >> 2;
            const int n_vec4_pad = (n_vec4 + C2F_THREADS - 1) & ~(C2F_THREADS - 1);
            const float4* row_v4 = reinterpret_cast<const float4*>(chunk_row);
            uint2* smem_v4 = reinterpret_cast<uint2*>(s_keys);
            for (int vi = tid; vi < n_vec4_pad; vi += C2F_THREADS) {
                bool ok = (vi < n_vec4);
                uint16_t k0 = 0u, k1 = 0u, k2 = 0u, k3 = 0u;
                if (ok) {
                    int c0 = vi << 2;
                    float4 fv = __ldg(row_v4 + vi);
                    int base_tok = c0 << CHUNK_SHIFT;
                    if (base_tok >= sink_t && (base_tok + (4 << CHUNK_SHIFT)) <= local_start) {
                        k0 = c2f_ordered_bf16_from_f32(fv.x);
                        k1 = c2f_ordered_bf16_from_f32(fv.y);
                        k2 = c2f_ordered_bf16_from_f32(fv.z);
                        k3 = c2f_ordered_bf16_from_f32(fv.w);
                    } else {
                        k0 = c2f_chunk_key_u16(fv.x, c0 + 0, CHUNK_G, eff_tl, sink_t, local_start);
                        k1 = c2f_chunk_key_u16(fv.y, c0 + 1, CHUNK_G, eff_tl, sink_t, local_start);
                        k2 = c2f_chunk_key_u16(fv.z, c0 + 2, CHUNK_G, eff_tl, sink_t, local_start);
                        k3 = c2f_chunk_key_u16(fv.w, c0 + 3, CHUNK_G, eff_tl, sink_t, local_start);
                    }
                    if (use_smem_s1) {
                        smem_v4[vi] = make_uint2(
                            (uint32_t)k0 | ((uint32_t)k1 << 16),
                            (uint32_t)k2 | ((uint32_t)k3 << 16)
                        );
                    }
                }
                c2f_warp_hist_add(my_hist0, (uint32_t)(k0 >> 8), ok);
                c2f_warp_hist_add(my_hist0, (uint32_t)(k1 >> 8), ok);
                c2f_warp_hist_add(my_hist0, (uint32_t)(k2 >> 8), ok);
                c2f_warp_hist_add(my_hist0, (uint32_t)(k3 >> 8), ok);
            }
            const int rem_start = n_vec4 << 2;
            if (rem_start < eff_chunks) {
                int c = rem_start + tid;
                bool ok = (c < eff_chunks);
                uint16_t k = ok ? c2f_chunk_key_u16(__ldg(chunk_row + c), c, CHUNK_G, eff_tl, sink_t, local_start) : 0u;
                if (ok && use_smem_s1) s_keys[c] = k;
                c2f_warp_hist_add(my_hist0, (uint32_t)(k >> 8), ok);
            }
        } else {
            const int n_pad = (eff_chunks + C2F_THREADS - 1) & ~(C2F_THREADS - 1);
            for (int c = tid; c < n_pad; c += C2F_THREADS) {
                bool ok = (c < eff_chunks);
                uint16_t k = ok ? c2f_chunk_key_u16(__ldg(chunk_row + c), c, CHUNK_G, eff_tl, sink_t, local_start) : 0u;
                if (ok && use_smem_s1) s_keys[c] = k;
                c2f_warp_hist_add(my_hist0, (uint32_t)(k >> 8), ok);
            }
        }
        __syncthreads();

        c2f_select_pivot_256<4>(&s_hist_p0[0][0], (uint32_t)m_c, s_state);
        __syncthreads();
        uint32_t b0 = s_state[0];
        uint32_t rem = s_state[1];
        uint32_t cnt = s_state[2];

        uint32_t thresh_s1 = 0u;
        uint32_t rem_ties_s1 = 0u;

        if (cnt == rem) {
            thresh_s1 = (b0 << 8) - 1u;
            rem_ties_s1 = 0u;
        } else {
            // ---- Stage 1 Pass 1: Low 8 bits [7:0] (s_hist_p1 ALREADY ZEROED!) ----
            if (use_smem_s1) {
                const int n_vec8 = (eff_chunks + 7) >> 3;
                const int n_vec8_pad = (n_vec8 + C2F_THREADS - 1) & ~(C2F_THREADS - 1);
                const uint4* smem_v8 = reinterpret_cast<const uint4*>(s_keys);
                for (int vi = tid; vi < n_vec8_pad; vi += C2F_THREADS) {
                    bool v_ok = (vi < n_vec8);
                    int base_c = vi << 3;
                    uint4 kv = v_ok ? smem_v8[vi] : make_uint4(0u, 0u, 0u, 0u);
                    uint32_t k0 = kv.x & 0xFFFFu, k1 = kv.x >> 16;
                    uint32_t k2 = kv.y & 0xFFFFu, k3 = kv.y >> 16;
                    uint32_t k4 = kv.z & 0xFFFFu, k5 = kv.z >> 16;
                    uint32_t k6 = kv.w & 0xFFFFu, k7 = kv.w >> 16;
                    bool m0 = v_ok && (base_c + 0 < eff_chunks) && ((k0 >> 8) == b0);
                    bool m1 = v_ok && (base_c + 1 < eff_chunks) && ((k1 >> 8) == b0);
                    bool m2 = v_ok && (base_c + 2 < eff_chunks) && ((k2 >> 8) == b0);
                    bool m3 = v_ok && (base_c + 3 < eff_chunks) && ((k3 >> 8) == b0);
                    bool m4 = v_ok && (base_c + 4 < eff_chunks) && ((k4 >> 8) == b0);
                    bool m5 = v_ok && (base_c + 5 < eff_chunks) && ((k5 >> 8) == b0);
                    bool m6 = v_ok && (base_c + 6 < eff_chunks) && ((k6 >> 8) == b0);
                    bool m7 = v_ok && (base_c + 7 < eff_chunks) && ((k7 >> 8) == b0);
                    if (__any_sync(0xffffffffu, m0 || m1 || m2 || m3 || m4 || m5 || m6 || m7)) {
                        c2f_warp_hist_add(my_hist1, k0 & 0xFFu, m0);
                        c2f_warp_hist_add(my_hist1, k1 & 0xFFu, m1);
                        c2f_warp_hist_add(my_hist1, k2 & 0xFFu, m2);
                        c2f_warp_hist_add(my_hist1, k3 & 0xFFu, m3);
                        c2f_warp_hist_add(my_hist1, k4 & 0xFFu, m4);
                        c2f_warp_hist_add(my_hist1, k5 & 0xFFu, m5);
                        c2f_warp_hist_add(my_hist1, k6 & 0xFFu, m6);
                        c2f_warp_hist_add(my_hist1, k7 & 0xFFu, m7);
                    }
                }
            } else {
                const int n_pad = (eff_chunks + C2F_THREADS - 1) & ~(C2F_THREADS - 1);
                for (int c = tid; c < n_pad; c += C2F_THREADS) {
                    bool ok = (c < eff_chunks);
                    uint32_t k = ok ? (uint32_t)c2f_chunk_key_u16(__ldg(chunk_row + c), c, CHUNK_G, eff_tl, sink_t, local_start) : 0u;
                    bool match = ok && ((k >> 8) == b0);
                    c2f_warp_hist_add(my_hist1, k & 0xFFu, match);
                }
            }
            __syncthreads();

            c2f_select_pivot_256<2>(&s_hist_p1[0][0], rem, s_state);
            __syncthreads();
            uint32_t b1 = s_state[0];
            rem = s_state[1];
            thresh_s1 = (b0 << 8) | b1;
            rem_ties_s1 = rem;
        }

        // ---- Stage 1 Compaction: 1-Barrier Warp-Contiguous Ascending Compaction ----
        {
            const int cpw = (((eff_chunks + C2F_WARPS - 1) / C2F_WARPS) + 31) & ~31;
            const int w_start = warp_id * cpw;
            const int w_end = min(w_start + cpw, eff_chunks);
            const int n_steps = (w_end > w_start) ? ((w_end - w_start + 31) >> 5) : 0;
            const bool save_masks = (n_steps <= 64);

            uint32_t w_gt = 0u, w_eq = 0u;
            uint32_t saved_gmask0 = 0u, saved_gmask1 = 0u;
            uint32_t saved_emask0 = 0u, saved_emask1 = 0u;

            for (int s = 0; s < n_steps; ++s) {
                int c = w_start + (s << 5) + lane;
                bool ok = (c < w_end);
                uint32_t k = ok
                    ? (use_smem_s1
                        ? (uint32_t)s_keys[c]
                        : (uint32_t)c2f_chunk_key_u16(__ldg(chunk_row + c), c, CHUNK_G, eff_tl, sink_t, local_start))
                    : 0u;
                uint32_t gmask = __ballot_sync(0xffffffffu, ok && (k > thresh_s1));
                uint32_t emask = __ballot_sync(0xffffffffu, ok && (k == thresh_s1));
                w_gt += (uint32_t)__popc(gmask);
                w_eq += (uint32_t)__popc(emask);
                if (save_masks) {
                    if (s < 32) {
                        if (lane == s) { saved_gmask0 = gmask; saved_emask0 = emask; }
                    } else {
                        if (lane == (s - 32)) { saved_gmask1 = gmask; saved_emask1 = emask; }
                    }
                }
            }
            if (lane == 0) {
                s_warp_gt[warp_id] = w_gt;
                s_warp_eq[warp_id] = w_eq;
            }
            __syncthreads();

            uint32_t out_pos = 0u, eq_rem = 0u, total_out = 0u;
            c2f_warp_compact_prefix(s_warp_gt, s_warp_eq, rem_ties_s1, warp_id, lane, out_pos, eq_rem, total_out);

            for (int s = 0; s < n_steps; ++s) {
                uint32_t gmask, emask;
                if (save_masks) {
                    if (s < 32) {
                        gmask = __shfl_sync(0xffffffffu, saved_gmask0, s);
                        emask = __shfl_sync(0xffffffffu, saved_emask0, s);
                    } else {
                        gmask = __shfl_sync(0xffffffffu, saved_gmask1, s - 32);
                        emask = __shfl_sync(0xffffffffu, saved_emask1, s - 32);
                    }
                } else {
                    int c = w_start + (s << 5) + lane;
                    bool ok = (c < w_end);
                    uint32_t k = ok
                        ? (uint32_t)c2f_chunk_key_u16(__ldg(chunk_row + c), c, CHUNK_G, eff_tl, sink_t, local_start)
                        : 0u;
                    gmask = __ballot_sync(0xffffffffu, ok && (k > thresh_s1));
                    emask = __ballot_sync(0xffffffffu, ok && (k == thresh_s1));
                }
                if ((gmask | (eq_rem ? emask : 0u)) == 0u) continue;
                uint32_t sel_mask = c2f_step_sel_mask(gmask, emask, eq_rem, lane);
                if ((sel_mask >> lane) & 1u) {
                    uint32_t dst = out_pos + (uint32_t)__popc(sel_mask & ((1u << lane) - 1u));
                    if (dst < (uint32_t)m_c) {
                        s_cand_chunks[dst] = (uint16_t)(w_start + (s << 5) + lane);
                    }
                }
                out_pos += (uint32_t)__popc(sel_mask);
            }
        }
        // Pre-zero Stage 2 histograms before the single post-Stage-1 barrier!
        c2f_zero_both_hists(&s_hist_p0[0][0], &s_hist_p1[0][0], tid);
        __syncthreads();
    }

    // Exact valid token count across s_cand_chunks[0..m_c-1] (strictly ascending!).
    // All chunks 0..m_c-2 are strictly < eff_chunks - 1 => full CHUNK_G valid tokens;
    // only s_cand_chunks[m_c - 1] may be partial (last chunk of eff_tl).
    const int last_c = (int)s_cand_chunks[m_c - 1];
    const int last_c_valid = min(CHUNK_G, eff_tl - (last_c << CHUNK_SHIFT));
    const int n_cand_valid = ((m_c - 1) << CHUNK_SHIFT) + max(0, last_c_valid);

    // Fast path 3: candidate valid tokens <= K_BUDGET -> emit directly in ascending order, pad -1.
    if (n_cand_valid <= K_BUDGET) {
        for (int i = tid; i < K_BUDGET; i += C2F_THREADS) {
            int32_t out_slot = -1;
            int64_t out_packed = -1;
            int32_t out_pos = -1;
            if (i < n_cand_valid) {
                int c_ord = i >> CHUNK_SHIFT;
                int t_in_c = i & (CHUNK_G - 1);
                int pos = ((int)s_cand_chunks[c_ord] << CHUNK_SHIFT) + t_in_c;
                out_slot = c2f_lookup_slot(pt_row, rtt_row, pos, PT_STRIDE);
                out_packed = (((int64_t)out_slot) << 20) | ((int64_t)pos & 0xFFFFF);
                out_pos = pos;
            }
            if (slots_row != nullptr) slots_row[i] = out_slot;
            if (packed_row != nullptr) packed_row[i] = out_packed;
            if (pos_row != nullptr) pos_row[i] = out_pos;
        }
        return;
    }

    // ========================================================================
    // STAGE 2: Vectorized 128-bit Exact Token BF16 Top-K + Fused rtt Gather
    // ========================================================================
    // s_hist_p0 and s_hist_p1 are ALREADY ZEROED and s_keys is free to reuse!
    const uint16_t* score_row = SCORES_BF16 + (size_t)b * SCORE_STRIDE;
    const bool use_smem_s2 = (n_cand_valid <= C2F_SMEM_KEY_CAP);
    const bool sc_aligned16 = ((((uintptr_t)score_row) & 15u) == 0u);
    uint32_t* my_hist0 = s_hist_p0[warp_id & 3];
    uint32_t* my_hist1 = s_hist_p1[warp_id & 1];

    // ---- Stage 2 Pass 0: Top 8 bits [15:8] (128-bit uint4 = 8 BF16s/load!) ----
    {
        const int n_vec8 = (n_cand_valid + 7) >> 3;
        const int n_vec8_pad = (n_vec8 + C2F_THREADS - 1) & ~(C2F_THREADS - 1);
        uint4* smem_v8 = reinterpret_cast<uint4*>(s_keys);

        for (int vi = tid; vi < n_vec8_pad; vi += C2F_THREADS) {
            bool v_ok = (vi < n_vec8);
            uint16_t k0 = 0u, k1 = 0u, k2 = 0u, k3 = 0u;
            uint16_t k4 = 0u, k5 = 0u, k6 = 0u, k7 = 0u;
            bool ok0 = false, ok1 = false, ok2 = false, ok3 = false;
            bool ok4 = false, ok5 = false, ok6 = false, ok7 = false;

            if (v_ok) {
                int base_idx = vi << 3;
                int c_ord = base_idx >> CHUNK_SHIFT;
                int t_in_c = base_idx & (CHUNK_G - 1);
                int base_pos = ((int)s_cand_chunks[c_ord] << CHUNK_SHIFT) + t_in_c;

                if (sc_aligned16 && (base_pos + 8 <= eff_tl)) {
                    uint4 raw4 = __ldg(reinterpret_cast<const uint4*>(score_row + base_pos));
                    uint16_t r0 = (uint16_t)(raw4.x & 0xFFFFu), r1 = (uint16_t)(raw4.x >> 16);
                    uint16_t r2 = (uint16_t)(raw4.y & 0xFFFFu), r3 = (uint16_t)(raw4.y >> 16);
                    uint16_t r4 = (uint16_t)(raw4.z & 0xFFFFu), r5 = (uint16_t)(raw4.z >> 16);
                    uint16_t r6 = (uint16_t)(raw4.w & 0xFFFFu), r7 = (uint16_t)(raw4.w >> 16);
                    if (base_pos >= sink_t && (base_pos + 8) <= local_start) {
                        k0 = c2f_ordered_bf16(r0); k1 = c2f_ordered_bf16(r1);
                        k2 = c2f_ordered_bf16(r2); k3 = c2f_ordered_bf16(r3);
                        k4 = c2f_ordered_bf16(r4); k5 = c2f_ordered_bf16(r5);
                        k6 = c2f_ordered_bf16(r6); k7 = c2f_ordered_bf16(r7);
                    } else {
                        k0 = c2f_tok_key(r0, base_pos + 0, eff_tl, sink_t, local_start);
                        k1 = c2f_tok_key(r1, base_pos + 1, eff_tl, sink_t, local_start);
                        k2 = c2f_tok_key(r2, base_pos + 2, eff_tl, sink_t, local_start);
                        k3 = c2f_tok_key(r3, base_pos + 3, eff_tl, sink_t, local_start);
                        k4 = c2f_tok_key(r4, base_pos + 4, eff_tl, sink_t, local_start);
                        k5 = c2f_tok_key(r5, base_pos + 5, eff_tl, sink_t, local_start);
                        k6 = c2f_tok_key(r6, base_pos + 6, eff_tl, sink_t, local_start);
                        k7 = c2f_tok_key(r7, base_pos + 7, eff_tl, sink_t, local_start);
                    }
                    ok0 = ok1 = ok2 = ok3 = ok4 = ok5 = ok6 = ok7 = true;
                } else {
                    if (base_idx + 0 < n_cand_valid) { ok0 = true; k0 = c2f_tok_key(__ldg(score_row + base_pos + 0), base_pos + 0, eff_tl, sink_t, local_start); }
                    if (base_idx + 1 < n_cand_valid) { ok1 = true; k1 = c2f_tok_key(__ldg(score_row + base_pos + 1), base_pos + 1, eff_tl, sink_t, local_start); }
                    if (base_idx + 2 < n_cand_valid) { ok2 = true; k2 = c2f_tok_key(__ldg(score_row + base_pos + 2), base_pos + 2, eff_tl, sink_t, local_start); }
                    if (base_idx + 3 < n_cand_valid) { ok3 = true; k3 = c2f_tok_key(__ldg(score_row + base_pos + 3), base_pos + 3, eff_tl, sink_t, local_start); }
                    if (base_idx + 4 < n_cand_valid) { ok4 = true; k4 = c2f_tok_key(__ldg(score_row + base_pos + 4), base_pos + 4, eff_tl, sink_t, local_start); }
                    if (base_idx + 5 < n_cand_valid) { ok5 = true; k5 = c2f_tok_key(__ldg(score_row + base_pos + 5), base_pos + 5, eff_tl, sink_t, local_start); }
                    if (base_idx + 6 < n_cand_valid) { ok6 = true; k6 = c2f_tok_key(__ldg(score_row + base_pos + 6), base_pos + 6, eff_tl, sink_t, local_start); }
                    if (base_idx + 7 < n_cand_valid) { ok7 = true; k7 = c2f_tok_key(__ldg(score_row + base_pos + 7), base_pos + 7, eff_tl, sink_t, local_start); }
                }

                if (use_smem_s2) {
                    smem_v8[vi] = make_uint4(
                        (uint32_t)k0 | ((uint32_t)k1 << 16),
                        (uint32_t)k2 | ((uint32_t)k3 << 16),
                        (uint32_t)k4 | ((uint32_t)k5 << 16),
                        (uint32_t)k6 | ((uint32_t)k7 << 16)
                    );
                }
            }
            c2f_warp_hist_add(my_hist0, (uint32_t)(k0 >> 8), ok0);
            c2f_warp_hist_add(my_hist0, (uint32_t)(k1 >> 8), ok1);
            c2f_warp_hist_add(my_hist0, (uint32_t)(k2 >> 8), ok2);
            c2f_warp_hist_add(my_hist0, (uint32_t)(k3 >> 8), ok3);
            c2f_warp_hist_add(my_hist0, (uint32_t)(k4 >> 8), ok4);
            c2f_warp_hist_add(my_hist0, (uint32_t)(k5 >> 8), ok5);
            c2f_warp_hist_add(my_hist0, (uint32_t)(k6 >> 8), ok6);
            c2f_warp_hist_add(my_hist0, (uint32_t)(k7 >> 8), ok7);
        }
    }
    __syncthreads();

    c2f_select_pivot_256<4>(&s_hist_p0[0][0], (uint32_t)K_BUDGET, s_state);
    __syncthreads();
    uint32_t sb0 = s_state[0];
    uint32_t srem = s_state[1];
    uint32_t scnt = s_state[2];

    uint32_t thresh_bf16 = 0u;
    uint32_t rem_ties_bf16 = 0u;

    if (scnt == srem) {
        thresh_bf16 = (sb0 << 8) - 1u;
        rem_ties_bf16 = 0u;
    } else {
        // ---- Stage 2 Pass 1: Low 8 bits [7:0] (s_hist_p1 ALREADY ZEROED!) ----
        const int n_vec8 = (n_cand_valid + 7) >> 3;
        const int n_vec8_pad = (n_vec8 + C2F_THREADS - 1) & ~(C2F_THREADS - 1);
        if (use_smem_s2) {
            const uint4* smem_v8 = reinterpret_cast<const uint4*>(s_keys);
            for (int vi = tid; vi < n_vec8_pad; vi += C2F_THREADS) {
                bool v_ok = (vi < n_vec8);
                int base_idx = vi << 3;
                uint4 kv = v_ok ? smem_v8[vi] : make_uint4(0u, 0u, 0u, 0u);
                uint32_t k0 = kv.x & 0xFFFFu, k1 = kv.x >> 16;
                uint32_t k2 = kv.y & 0xFFFFu, k3 = kv.y >> 16;
                uint32_t k4 = kv.z & 0xFFFFu, k5 = kv.z >> 16;
                uint32_t k6 = kv.w & 0xFFFFu, k7 = kv.w >> 16;
                bool m0 = v_ok && (base_idx + 0 < n_cand_valid) && ((k0 >> 8) == sb0);
                bool m1 = v_ok && (base_idx + 1 < n_cand_valid) && ((k1 >> 8) == sb0);
                bool m2 = v_ok && (base_idx + 2 < n_cand_valid) && ((k2 >> 8) == sb0);
                bool m3 = v_ok && (base_idx + 3 < n_cand_valid) && ((k3 >> 8) == sb0);
                bool m4 = v_ok && (base_idx + 4 < n_cand_valid) && ((k4 >> 8) == sb0);
                bool m5 = v_ok && (base_idx + 5 < n_cand_valid) && ((k5 >> 8) == sb0);
                bool m6 = v_ok && (base_idx + 6 < n_cand_valid) && ((k6 >> 8) == sb0);
                bool m7 = v_ok && (base_idx + 7 < n_cand_valid) && ((k7 >> 8) == sb0);
                if (__any_sync(0xffffffffu, m0 || m1 || m2 || m3 || m4 || m5 || m6 || m7)) {
                    c2f_warp_hist_add(my_hist1, k0 & 0xFFu, m0);
                    c2f_warp_hist_add(my_hist1, k1 & 0xFFu, m1);
                    c2f_warp_hist_add(my_hist1, k2 & 0xFFu, m2);
                    c2f_warp_hist_add(my_hist1, k3 & 0xFFu, m3);
                    c2f_warp_hist_add(my_hist1, k4 & 0xFFu, m4);
                    c2f_warp_hist_add(my_hist1, k5 & 0xFFu, m5);
                    c2f_warp_hist_add(my_hist1, k6 & 0xFFu, m6);
                    c2f_warp_hist_add(my_hist1, k7 & 0xFFu, m7);
                }
            }
        } else {
            // Vectorized 128-bit L2 streaming for cand_tokens > 16384 (e.g. 32768).
            for (int vi = tid; vi < n_vec8_pad; vi += C2F_THREADS) {
                bool v_ok = (vi < n_vec8);
                uint32_t k0 = 0u, k1 = 0u, k2 = 0u, k3 = 0u;
                uint32_t k4 = 0u, k5 = 0u, k6 = 0u, k7 = 0u;
                bool m0 = false, m1 = false, m2 = false, m3 = false;
                bool m4 = false, m5 = false, m6 = false, m7 = false;
                if (v_ok) {
                    int base_idx = vi << 3;
                    int c_ord = base_idx >> CHUNK_SHIFT;
                    int t_in_c = base_idx & (CHUNK_G - 1);
                    int base_pos = ((int)s_cand_chunks[c_ord] << CHUNK_SHIFT) + t_in_c;
                    if (sc_aligned16 && (base_pos + 8 <= eff_tl)) {
                        uint4 raw4 = __ldg(reinterpret_cast<const uint4*>(score_row + base_pos));
                        uint16_t r0 = (uint16_t)(raw4.x & 0xFFFFu), r1 = (uint16_t)(raw4.x >> 16);
                        uint16_t r2 = (uint16_t)(raw4.y & 0xFFFFu), r3 = (uint16_t)(raw4.y >> 16);
                        uint16_t r4 = (uint16_t)(raw4.z & 0xFFFFu), r5 = (uint16_t)(raw4.z >> 16);
                        uint16_t r6 = (uint16_t)(raw4.w & 0xFFFFu), r7 = (uint16_t)(raw4.w >> 16);
                        if (base_pos >= sink_t && (base_pos + 8) <= local_start) {
                            k0 = c2f_ordered_bf16(r0); k1 = c2f_ordered_bf16(r1);
                            k2 = c2f_ordered_bf16(r2); k3 = c2f_ordered_bf16(r3);
                            k4 = c2f_ordered_bf16(r4); k5 = c2f_ordered_bf16(r5);
                            k6 = c2f_ordered_bf16(r6); k7 = c2f_ordered_bf16(r7);
                        } else {
                            k0 = c2f_tok_key(r0, base_pos + 0, eff_tl, sink_t, local_start);
                            k1 = c2f_tok_key(r1, base_pos + 1, eff_tl, sink_t, local_start);
                            k2 = c2f_tok_key(r2, base_pos + 2, eff_tl, sink_t, local_start);
                            k3 = c2f_tok_key(r3, base_pos + 3, eff_tl, sink_t, local_start);
                            k4 = c2f_tok_key(r4, base_pos + 4, eff_tl, sink_t, local_start);
                            k5 = c2f_tok_key(r5, base_pos + 5, eff_tl, sink_t, local_start);
                            k6 = c2f_tok_key(r6, base_pos + 6, eff_tl, sink_t, local_start);
                            k7 = c2f_tok_key(r7, base_pos + 7, eff_tl, sink_t, local_start);
                        }
                        m0 = ((k0 >> 8) == sb0); m1 = ((k1 >> 8) == sb0);
                        m2 = ((k2 >> 8) == sb0); m3 = ((k3 >> 8) == sb0);
                        m4 = ((k4 >> 8) == sb0); m5 = ((k5 >> 8) == sb0);
                        m6 = ((k6 >> 8) == sb0); m7 = ((k7 >> 8) == sb0);
                    } else {
                        if (base_idx + 0 < n_cand_valid) { k0 = c2f_tok_key(__ldg(score_row + base_pos + 0), base_pos + 0, eff_tl, sink_t, local_start); m0 = ((k0 >> 8) == sb0); }
                        if (base_idx + 1 < n_cand_valid) { k1 = c2f_tok_key(__ldg(score_row + base_pos + 1), base_pos + 1, eff_tl, sink_t, local_start); m1 = ((k1 >> 8) == sb0); }
                        if (base_idx + 2 < n_cand_valid) { k2 = c2f_tok_key(__ldg(score_row + base_pos + 2), base_pos + 2, eff_tl, sink_t, local_start); m2 = ((k2 >> 8) == sb0); }
                        if (base_idx + 3 < n_cand_valid) { k3 = c2f_tok_key(__ldg(score_row + base_pos + 3), base_pos + 3, eff_tl, sink_t, local_start); m3 = ((k3 >> 8) == sb0); }
                        if (base_idx + 4 < n_cand_valid) { k4 = c2f_tok_key(__ldg(score_row + base_pos + 4), base_pos + 4, eff_tl, sink_t, local_start); m4 = ((k4 >> 8) == sb0); }
                        if (base_idx + 5 < n_cand_valid) { k5 = c2f_tok_key(__ldg(score_row + base_pos + 5), base_pos + 5, eff_tl, sink_t, local_start); m5 = ((k5 >> 8) == sb0); }
                        if (base_idx + 6 < n_cand_valid) { k6 = c2f_tok_key(__ldg(score_row + base_pos + 6), base_pos + 6, eff_tl, sink_t, local_start); m6 = ((k6 >> 8) == sb0); }
                        if (base_idx + 7 < n_cand_valid) { k7 = c2f_tok_key(__ldg(score_row + base_pos + 7), base_pos + 7, eff_tl, sink_t, local_start); m7 = ((k7 >> 8) == sb0); }
                    }
                }
                if (__any_sync(0xffffffffu, m0 || m1 || m2 || m3 || m4 || m5 || m6 || m7)) {
                    c2f_warp_hist_add(my_hist1, k0 & 0xFFu, m0);
                    c2f_warp_hist_add(my_hist1, k1 & 0xFFu, m1);
                    c2f_warp_hist_add(my_hist1, k2 & 0xFFu, m2);
                    c2f_warp_hist_add(my_hist1, k3 & 0xFFu, m3);
                    c2f_warp_hist_add(my_hist1, k4 & 0xFFu, m4);
                    c2f_warp_hist_add(my_hist1, k5 & 0xFFu, m5);
                    c2f_warp_hist_add(my_hist1, k6 & 0xFFu, m6);
                    c2f_warp_hist_add(my_hist1, k7 & 0xFFu, m7);
                }
            }
        }
        __syncthreads();

        c2f_select_pivot_256<2>(&s_hist_p1[0][0], srem, s_state);
        __syncthreads();
        uint32_t sb1 = s_state[0];
        srem = s_state[1];
        thresh_bf16 = (sb0 << 8) | sb1;
        rem_ties_bf16 = srem;
    }

    // ---- Stage 2 Compaction + Fused req_to_token Gather (1 Barrier Total!) ----
    uint32_t total_out = 0u;
    {
        const int cpw = (((n_cand_valid + C2F_WARPS - 1) / C2F_WARPS) + 31) & ~31;
        const int w_start = warp_id * cpw;
        const int w_end = min(w_start + cpw, n_cand_valid);
        const int n_steps = (w_end > w_start) ? ((w_end - w_start + 31) >> 5) : 0;
        const bool save_masks = (n_steps <= 64);

        uint32_t w_gt = 0u, w_eq = 0u;
        uint32_t saved_gmask0 = 0u, saved_gmask1 = 0u;
        uint32_t saved_emask0 = 0u, saved_emask1 = 0u;

        for (int s = 0; s < n_steps; ++s) {
            int idx = w_start + (s << 5) + lane;
            bool ok = (idx < w_end);
            uint32_t k = 0u;
            if (ok) {
                if (use_smem_s2) {
                    k = (uint32_t)s_keys[idx];
                } else {
                    int c_ord = idx >> CHUNK_SHIFT;
                    int t_in_c = idx & (CHUNK_G - 1);
                    int pos = ((int)s_cand_chunks[c_ord] << CHUNK_SHIFT) + t_in_c;
                    k = (uint32_t)c2f_tok_key(__ldg(score_row + pos), pos, eff_tl, sink_t, local_start);
                }
            }
            uint32_t gmask = __ballot_sync(0xffffffffu, ok && (k > thresh_bf16));
            uint32_t emask = __ballot_sync(0xffffffffu, ok && (k == thresh_bf16));
            w_gt += (uint32_t)__popc(gmask);
            w_eq += (uint32_t)__popc(emask);
            if (save_masks) {
                if (s < 32) {
                    if (lane == s) { saved_gmask0 = gmask; saved_emask0 = emask; }
                } else {
                    if (lane == (s - 32)) { saved_gmask1 = gmask; saved_emask1 = emask; }
                }
            }
        }
        if (lane == 0) {
            s_warp_gt[warp_id] = w_gt;
            s_warp_eq[warp_id] = w_eq;
        }
        __syncthreads();

        uint32_t out_pos = 0u, eq_rem = 0u;
        c2f_warp_compact_prefix(s_warp_gt, s_warp_eq, rem_ties_bf16, warp_id, lane, out_pos, eq_rem, total_out);

        for (int s = 0; s < n_steps; ++s) {
            uint32_t gmask, emask;
            if (save_masks) {
                if (s < 32) {
                    gmask = __shfl_sync(0xffffffffu, saved_gmask0, s);
                    emask = __shfl_sync(0xffffffffu, saved_emask0, s);
                } else {
                    gmask = __shfl_sync(0xffffffffu, saved_gmask1, s - 32);
                    emask = __shfl_sync(0xffffffffu, saved_emask1, s - 32);
                }
            } else {
                int idx = w_start + (s << 5) + lane;
                bool ok = (idx < w_end);
                uint32_t k = 0u;
                if (ok) {
                    int c_ord = idx >> CHUNK_SHIFT;
                    int t_in_c = idx & (CHUNK_G - 1);
                    int pos = ((int)s_cand_chunks[c_ord] << CHUNK_SHIFT) + t_in_c;
                    k = (uint32_t)c2f_tok_key(__ldg(score_row + pos), pos, eff_tl, sink_t, local_start);
                }
                gmask = __ballot_sync(0xffffffffu, ok && (k > thresh_bf16));
                emask = __ballot_sync(0xffffffffu, ok && (k == thresh_bf16));
            }
            if ((gmask | (eq_rem ? emask : 0u)) == 0u) continue;
            uint32_t sel_mask = c2f_step_sel_mask(gmask, emask, eq_rem, lane);
            if ((sel_mask >> lane) & 1u) {
                uint32_t dst = out_pos + (uint32_t)__popc(sel_mask & ((1u << lane) - 1u));
                if (dst < (uint32_t)K_BUDGET) {
                    int idx = w_start + (s << 5) + lane;
                    int c_ord = idx >> CHUNK_SHIFT;
                    int t_in_c = idx & (CHUNK_G - 1);
                    int pos = ((int)s_cand_chunks[c_ord] << CHUNK_SHIFT) + t_in_c;
                    int32_t slot = c2f_lookup_slot(pt_row, rtt_row, pos, PT_STRIDE);
                    if (slots_row != nullptr) slots_row[dst] = slot;
                    if (packed_row != nullptr) {
                        packed_row[dst] = (((int64_t)slot) << 20) | ((int64_t)pos & 0xFFFFF);
                    }
                    if (pos_row != nullptr) pos_row[dst] = pos;
                }
            }
            out_pos += (uint32_t)__popc(sel_mask);
        }
    }

    if (total_out < (uint32_t)K_BUDGET) {
        for (int i = (int)total_out + tid; i < K_BUDGET; i += C2F_THREADS) {
            if (slots_row != nullptr) slots_row[i] = -1;
            if (packed_row != nullptr) packed_row[i] = -1;
            if (pos_row != nullptr) pos_row[i] = -1;
        }
    }
}

template<int CHUNK_G>
static cudaError_t dispatch_c2f_pdl(
    bool use_pdl, int bs, cudaStream_t stream,
    const uint16_t* scores_bf16,
    const float* chunk_max_f32,
    const int32_t* req_pool_idx,
    const int32_t* raw_seq_lens,
    const int32_t* seq_lens,
    const int32_t* req_to_token,
    const int32_t* page_table,
    int32_t* topk_slots_out,
    int64_t* sel_packed_out,
    int32_t* topk_pos_out,
    int score_stride, int chunk_stride, int rtt_stride, int pt_stride,
    int k_budget, int cand_tokens,
    int local_window, int sink_tokens, int req_idx_div
) {
    if (!use_pdl) {
        c2f_topk_gather_kernel<CHUNK_G, false><<<bs, C2F_THREADS, 0, stream>>>(
            scores_bf16, chunk_max_f32, req_pool_idx, raw_seq_lens, seq_lens, req_to_token,
            page_table,
            topk_slots_out, sel_packed_out, topk_pos_out,
            bs, score_stride, chunk_stride, rtt_stride, pt_stride,
            k_budget, cand_tokens, local_window, sink_tokens, req_idx_div
        );
        return cudaGetLastError();
    }
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3((unsigned int)bs, 1u, 1u);
    cfg.blockDim = dim3(C2F_THREADS, 1u, 1u);
    cfg.dynamicSmemBytes = 0;
    cfg.stream = stream;
    cudaLaunchAttribute attrs[1];
    attrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attrs[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attrs;
    cfg.numAttrs = 1;
    return cudaLaunchKernelEx(
        &cfg,
        c2f_topk_gather_kernel<CHUNK_G, true>,
        scores_bf16, chunk_max_f32, req_pool_idx, raw_seq_lens, seq_lens, req_to_token,
        page_table,
        topk_slots_out, sel_packed_out, topk_pos_out,
        bs, score_stride, chunk_stride, rtt_stride, pt_stride,
        k_budget, cand_tokens, local_window, sink_tokens, req_idx_div
    );
}

extern "C" int c2f_topk_gather_launch(
    const void* scores_bf16,
    const void* chunk_max_f32,
    const void* req_pool_idx,
    const void* raw_seq_lens,
    const void* seq_lens,
    const void* req_to_token,
    const void* page_table,
    void* topk_slots_out,
    void* sel_packed_out,
    void* topk_pos_out,
    int bs, int score_stride, int chunk_stride, int rtt_stride, int pt_stride,
    int k_budget, int cand_tokens, int chunk_g,
    int local_window, int sink_tokens, int req_idx_div,
    int use_pdl, cudaStream_t stream
) {
    if (bs <= 0) return 0;
    if (k_budget <= 0 || cand_tokens < k_budget) return -2;
    if (score_stride <= 0 || chunk_stride <= 0 || rtt_stride <= 0) return -2;
    if (local_window < 0 || sink_tokens < 0 || req_idx_div <= 0) return -2;
    if (topk_slots_out == nullptr && sel_packed_out == nullptr && topk_pos_out == nullptr) return -2;

    bool pdl = (use_pdl != 0);
    if (chunk_g == 16) {
        if (((cand_tokens + 15) >> 4) > C2F_MAX_CAND_CHUNKS) return -2;
        if (((score_stride + 15) >> 4) > 65536) return -2;
        return (int)dispatch_c2f_pdl<16>(
            pdl, bs, stream,
            (const uint16_t*)scores_bf16,
            (const float*)chunk_max_f32,
            (const int32_t*)req_pool_idx,
            (const int32_t*)raw_seq_lens,
            (const int32_t*)seq_lens,
            (const int32_t*)req_to_token,
            (const int32_t*)page_table,
            (int32_t*)topk_slots_out,
            (int64_t*)sel_packed_out,
            (int32_t*)topk_pos_out,
            score_stride, chunk_stride, rtt_stride, pt_stride,
            k_budget, cand_tokens, local_window, sink_tokens, req_idx_div
        );
    } else if (chunk_g == 64) {
        if (((cand_tokens + 63) >> 6) > C2F_MAX_CAND_CHUNKS) return -2;
        if (((score_stride + 63) >> 6) > 65536) return -2;
        return (int)dispatch_c2f_pdl<64>(
            pdl, bs, stream,
            (const uint16_t*)scores_bf16,
            (const float*)chunk_max_f32,
            (const int32_t*)req_pool_idx,
            (const int32_t*)raw_seq_lens,
            (const int32_t*)seq_lens,
            (const int32_t*)req_to_token,
            (const int32_t*)page_table,
            (int32_t*)topk_slots_out,
            (int64_t*)sel_packed_out,
            (int32_t*)topk_pos_out,
            score_stride, chunk_stride, rtt_stride, pt_stride,
            k_budget, cand_tokens, local_window, sink_tokens, req_idx_div
        );
    }
    return -1;
}
"""

_LIB: Optional[ctypes.CDLL] = None
_LAST_PTXAS_LOG: str = ""


def compute_c2f_chunk_stride(max_seq_len: int, chunk_g: int) -> int:
    """Compute chunk score stride `ceil(max_seq_len / chunk_g)` for `chunk_g in (16, 64)`."""
    if chunk_g not in SUPPORTED_CHUNK_G:
        raise ValueError(f"Unsupported chunk_g={chunk_g}; expected one of {SUPPORTED_CHUNK_G}")
    if max_seq_len <= 0:
        return 0
    return (max_seq_len + chunk_g - 1) // chunk_g


_C2F_EXTRA_NVCC_FLAGS: Tuple[str, ...] = ("--use_fast_math", "--ptxas-options=-v")


def _nvcc_build_cmd(cu_path: Path, so_path: Path, nvcc_bin: Optional[str] = None) -> list[str]:
    return build_nvcc_cmd(
        cu_path,
        so_path,
        arch="sm_90a",
        extra_nvcc_flags=_C2F_EXTRA_NVCC_FLAGS,
        allow_fast_math=True,
        nvcc_bin=nvcc_bin,
    )


def get_last_ptxas_log() -> str:
    return _LAST_PTXAS_LOG


def _configure_lib_signatures(lib: ctypes.CDLL) -> ctypes.CDLL:
    lib.c2f_topk_gather_launch.argtypes = [
        ctypes.c_void_p,  # scores_bf16
        ctypes.c_void_p,  # chunk_max_f32
        ctypes.c_void_p,  # req_pool_idx
        ctypes.c_void_p,  # raw_seq_lens (nullable)
        ctypes.c_void_p,  # seq_lens
        ctypes.c_void_p,  # req_to_token
        ctypes.c_void_p,  # page_table (nullable)
        ctypes.c_void_p,  # topk_slots_out (nullable)
        ctypes.c_void_p,  # sel_packed_out (nullable)
        ctypes.c_void_p,  # topk_pos_out (nullable)
        ctypes.c_int,     # bs
        ctypes.c_int,     # score_stride
        ctypes.c_int,     # chunk_stride
        ctypes.c_int,     # rtt_stride
        ctypes.c_int,     # pt_stride
        ctypes.c_int,     # k_budget
        ctypes.c_int,     # cand_tokens
        ctypes.c_int,     # chunk_g
        ctypes.c_int,     # local_window
        ctypes.c_int,     # sink_tokens
        ctypes.c_int,     # req_idx_div
        ctypes.c_int,     # use_pdl
        ctypes.c_void_p,  # stream
    ]
    lib.c2f_topk_gather_launch.restype = ctypes.c_int
    return lib


def build_c2f_topk_cuda_lib(force_rebuild: bool = False) -> ctypes.CDLL:
    """JIT-compile and load `libc2f_topk_sm90_<hash>.so` via `_cuda_jit` (`-arch=sm_90a`).

    Delegates to `sparseattn.decode._cuda_jit.build_and_load_cuda_so`, which serializes
    compilation with `fcntl.flock(lf.fileno(), fcntl.LOCK_EX)`, builds into a PID-unique
    `.tmp.so`, and commits atomically via `os.replace(tmp_so, so_path)`.
    """
    global _LIB, _LAST_PTXAS_LOG
    if _LIB is not None and not force_rebuild:
        return _LIB

    build_dir = Path(os.environ.get("SPARSE_BUILD_DIR", "/tmp/pdw/build"))
    lib, ptxas_log = build_and_load_cuda_so(
        "c2f_topk_sm90",
        C2F_TOPK_CUDA_SRC,
        build_dir=build_dir,
        extra_nvcc_flags=_C2F_EXTRA_NVCC_FLAGS,
        arch="sm_90a",
        allow_fast_math=True,
        force_rebuild=force_rebuild,
        configure_fn=_configure_lib_signatures,
    )
    _LAST_PTXAS_LOG = ptxas_log
    _LIB = lib
    return lib


def get_c2f_topk_cuda_lib() -> ctypes.CDLL:
    return build_c2f_topk_cuda_lib(force_rebuild=False)


def _validate_2d_or_3d_row_tensor(
    t: Tensor,
    name: str,
    expected_dtype: Any,
    bs: int,
    expected_last_dim: Optional[int] = None,
) -> int:
    """Validate `[B, D]` or `[B, 1, D]` contiguous row tensor and return `D`."""
    if t.ndim not in (2, 3) or (t.ndim == 3 and int(t.shape[1]) != 1):
        raise ValueError(
            f"{name} must have shape [bs, D] or [bs, 1, D], got {tuple(t.shape)}"
        )
    if t.dtype != expected_dtype:
        raise TypeError(f"{name} must have dtype {expected_dtype}, got {t.dtype}")
    if int(t.shape[0]) < bs:
        raise ValueError(f"{name}.shape[0]={t.shape[0]} < bs={bs}")
    last_dim = int(t.shape[-1])
    if expected_last_dim is not None and last_dim != expected_last_dim:
        raise ValueError(f"{name}.shape[-1]={last_dim} != expected {expected_last_dim}")
    if int(t.stride(-1)) != 1 or (bs > 1 and int(t.stride(0)) != last_dim):
        raise ValueError(
            f"{name} must be contiguous with row stride == last dim ({last_dim}), "
            f"got shape={tuple(t.shape)} strides={t.stride()}"
        )
    return last_dim


def launch_c2f_topk_gather(
    scores_bf16: Tensor,
    chunk_max_f32: Tensor,
    seq_lens: Tensor,
    req_to_token: Tensor,
    req_pool_indices: Tensor,
    *,
    sel_packed: Optional[Tensor] = None,
    topk_slots: Optional[Tensor] = None,
    topk_pos: Optional[Tensor] = None,
    raw_seq_lens: Optional[Tensor] = None,
    compact_page_table: Optional[Tensor] = None,
    k_budget: int = 2048,
    cand_tokens: int = DEFAULT_CAND_TOKENS,
    chunk_g: int = 16,
    local_window: int = 0,
    sink_tokens: int = 0,
    q_per_req: int = 1,
    use_pdl: bool = False,
) -> None:
    """Launch fused 2-Stage Coarse-to-Fine Exact Token Top-K + `req_to_token` gather kernel.

    Args:
        scores_bf16: `[B, score_stride]` or `[B, 1, score_stride]` contiguous `bfloat16`.
        chunk_max_f32: `[B, max_chunks]` or `[B, 1, max_chunks]` contiguous `float32`.
        seq_lens: `[B]` `int32` sequence lengths (`total_lens`).
        req_to_token: `[max_reqs, rtt_stride]` `int32` physical KV slot table.
        req_pool_indices: `[B]` or `[B // q_per_req]` `int32` request pool indices.
        sel_packed: Optional `[B, k_budget]` or `[B, 1, k_budget]` contiguous `int64`
            output receiving `(int64(phys_slot) << 20) | (pos & 0xFFFFF)` (or `-1`).
        topk_slots: Optional `[B, k_budget]` or `[B, 1, k_budget]` contiguous `int32`
            output receiving physical slot IDs (or `-1`).
        topk_pos: Optional `[B, k_budget]` or `[B, 1, k_budget]` contiguous `int32`
            output receiving logical token positions (or `-1`).
        raw_seq_lens: Optional `[B]` `int32` active-request mask (`<= 0` -> inactive, fills `-1`).
        compact_page_table: Optional `[B, max_pages]` `int32` L2-resident page-64 slot table
            (`compact_page_table[b, pos >> 6] + (pos & 63)`), avoiding 32 MB `req_to_token`
            random gathers in Stage 2.
        k_budget: Number of final exact tokens to select (default `2048`).
        cand_tokens: Stage 1 candidate token budget (e.g. `4096, 8192, 16384, 32768`).
        chunk_g: Chunk granularity (`16` or `64`).
        local_window: Optional recent-token priority window (`>= 0`).
        sink_tokens: Optional leading sink-token priority count (`>= 0`).
        q_per_req: Optional divisor mapping row `b` -> `req_pool_indices[b // q_per_req]`
            when `len(req_pool_indices) * q_per_req == B` (default `1`).
        use_pdl: Enable Hopper SM90 Programmatic Dependent Launch (`cudaLaunchKernelEx`).
    """
    if torch is None:
        raise RuntimeError("PyTorch is required to call launch_c2f_topk_gather")
    if int(chunk_g) not in SUPPORTED_CHUNK_G:
        raise ValueError(f"Unsupported chunk_g={chunk_g}; expected one of {SUPPORTED_CHUNK_G}")
    if int(k_budget) <= 0:
        raise ValueError(f"k_budget must be > 0, got {k_budget}")
    if int(cand_tokens) < int(k_budget):
        raise ValueError(f"cand_tokens ({cand_tokens}) must be >= k_budget ({k_budget})")
    cand_chunks = (int(cand_tokens) + int(chunk_g) - 1) // int(chunk_g)
    if cand_chunks > MAX_CAND_CHUNKS:
        raise ValueError(
            f"ceil(cand_tokens={cand_tokens} / chunk_g={chunk_g}) = {cand_chunks} "
            f"exceeds MAX_CAND_CHUNKS={MAX_CAND_CHUNKS}"
        )
    if int(local_window) < 0:
        raise ValueError(f"local_window must be >= 0, got {local_window}")
    if int(sink_tokens) < 0:
        raise ValueError(f"sink_tokens must be >= 0, got {sink_tokens}")
    if int(q_per_req) <= 0:
        raise ValueError(f"q_per_req must be > 0, got {q_per_req}")
    if sel_packed is None and topk_slots is None and topk_pos is None:
        raise ValueError("At least one of sel_packed, topk_slots, or topk_pos must be provided")

    if seq_lens.ndim != 1 or seq_lens.dtype != torch.int32 or not seq_lens.is_contiguous():
        raise TypeError(
            f"seq_lens must be 1D contiguous torch.int32, got shape={tuple(seq_lens.shape)} dtype={seq_lens.dtype}"
        )
    bs = int(seq_lens.shape[0])
    if bs <= 0:
        return

    if req_pool_indices.ndim != 1 or req_pool_indices.dtype != torch.int32 or not req_pool_indices.is_contiguous():
        raise TypeError(
            f"req_pool_indices must be 1D contiguous torch.int32, got "
            f"shape={tuple(req_pool_indices.shape)} dtype={req_pool_indices.dtype}"
        )
    n_rpi = int(req_pool_indices.shape[0])
    if n_rpi == bs:
        req_idx_div = 1
    elif int(q_per_req) > 1 and n_rpi * int(q_per_req) == bs:
        req_idx_div = int(q_per_req)
    else:
        raise ValueError(
            f"req_pool_indices length ({n_rpi}) must equal bs ({bs}) or bs // q_per_req "
            f"(bs={bs}, q_per_req={q_per_req})"
        )

    if raw_seq_lens is not None:
        if raw_seq_lens.ndim != 1 or raw_seq_lens.dtype != torch.int32 or not raw_seq_lens.is_contiguous():
            raise TypeError(
                f"raw_seq_lens must be 1D contiguous torch.int32, got "
                f"shape={tuple(raw_seq_lens.shape)} dtype={raw_seq_lens.dtype}"
            )
        if int(raw_seq_lens.shape[0]) < bs:
            raise ValueError(f"raw_seq_lens.shape[0]={raw_seq_lens.shape[0]} < bs={bs}")

    if req_to_token.ndim != 2 or req_to_token.dtype != torch.int32 or int(req_to_token.stride(1)) != 1:
        raise TypeError(
            f"req_to_token must be 2D torch.int32 contiguous on dim 1, got "
            f"shape={tuple(req_to_token.shape)} strides={req_to_token.stride()} dtype={req_to_token.dtype}"
        )
    rtt_stride = int(req_to_token.stride(0))
    if rtt_stride <= 0:
        raise ValueError(f"req_to_token stride(0) must be > 0, got {rtt_stride}")

    pt_ptr = 0
    pt_stride = 0
    if compact_page_table is not None:
        if (
            compact_page_table.ndim != 2
            or compact_page_table.dtype != torch.int32
            or int(compact_page_table.stride(1)) != 1
        ):
            raise TypeError(
                f"compact_page_table must be 2D torch.int32 contiguous on dim 1, got "
                f"shape={tuple(compact_page_table.shape)} strides={compact_page_table.stride()} "
                f"dtype={compact_page_table.dtype}"
            )
        if int(compact_page_table.shape[0]) < bs:
            raise ValueError(
                f"compact_page_table.shape[0]={compact_page_table.shape[0]} < bs={bs}"
            )
        pt_ptr = compact_page_table.data_ptr()
        pt_stride = int(compact_page_table.stride(0))

    score_stride = _validate_2d_or_3d_row_tensor(scores_bf16, "scores_bf16", torch.bfloat16, bs)
    chunk_stride = _validate_2d_or_3d_row_tensor(chunk_max_f32, "chunk_max_f32", torch.float32, bs)
    if score_stride <= 0 or chunk_stride <= 0:
        raise ValueError(f"score_stride ({score_stride}) and chunk_stride ({chunk_stride}) must be > 0")

    if sel_packed is not None:
        _validate_2d_or_3d_row_tensor(sel_packed, "sel_packed", torch.int64, bs, expected_last_dim=int(k_budget))
    if topk_slots is not None:
        _validate_2d_or_3d_row_tensor(topk_slots, "topk_slots", torch.int32, bs, expected_last_dim=int(k_budget))
    if topk_pos is not None:
        _validate_2d_or_3d_row_tensor(topk_pos, "topk_pos", torch.int32, bs, expected_last_dim=int(k_budget))

    lib = get_c2f_topk_cuda_lib()
    stream = torch.cuda.current_stream(seq_lens.device).cuda_stream
    rc = lib.c2f_topk_gather_launch(
        scores_bf16.data_ptr(),
        chunk_max_f32.data_ptr(),
        req_pool_indices.data_ptr(),
        raw_seq_lens.data_ptr() if raw_seq_lens is not None else 0,
        seq_lens.data_ptr(),
        req_to_token.data_ptr(),
        pt_ptr,
        topk_slots.data_ptr() if topk_slots is not None else 0,
        sel_packed.data_ptr() if sel_packed is not None else 0,
        topk_pos.data_ptr() if topk_pos is not None else 0,
        bs,
        score_stride,
        chunk_stride,
        rtt_stride,
        pt_stride,
        int(k_budget),
        int(cand_tokens),
        int(chunk_g),
        int(local_window),
        int(sink_tokens),
        req_idx_div,
        1 if use_pdl else 0,
        ctypes.c_void_p(stream),
    )
    if rc != 0:
        raise RuntimeError(f"c2f_topk_gather_launch failed with cudaError={rc}")


def c2f_topk_gather(
    scores_bf16: Tensor,
    chunk_max_f32: Tensor,
    seq_lens: Tensor,
    req_to_token: Tensor,
    req_pool_indices: Tensor,
    *,
    raw_seq_lens: Optional[Tensor] = None,
    k_budget: int = 2048,
    cand_tokens: int = DEFAULT_CAND_TOKENS,
    chunk_g: int = 16,
    local_window: int = 0,
    sink_tokens: int = 0,
    q_per_req: int = 1,
    use_pdl: bool = False,
    return_slots: bool = False,
) -> Union[Tensor, Tuple[Tensor, Tensor]]:
    """Allocate `sel_packed` (`[B, k_budget]` `int64`) and run `launch_c2f_topk_gather`."""
    if torch is None:
        raise RuntimeError("PyTorch is required to call c2f_topk_gather")
    bs = int(seq_lens.shape[0])
    dev = seq_lens.device
    sel_packed = torch.empty((bs, int(k_budget)), dtype=torch.int64, device=dev)
    topk_slots = torch.empty((bs, int(k_budget)), dtype=torch.int32, device=dev) if return_slots else None
    launch_c2f_topk_gather(
        scores_bf16=scores_bf16,
        chunk_max_f32=chunk_max_f32,
        seq_lens=seq_lens,
        req_to_token=req_to_token,
        req_pool_indices=req_pool_indices,
        sel_packed=sel_packed,
        topk_slots=topk_slots,
        raw_seq_lens=raw_seq_lens,
        k_budget=k_budget,
        cand_tokens=cand_tokens,
        chunk_g=chunk_g,
        local_window=local_window,
        sink_tokens=sink_tokens,
        q_per_req=q_per_req,
        use_pdl=use_pdl,
    )
    if return_slots:
        assert topk_slots is not None
        return sel_packed, topk_slots
    return sel_packed


# ============================================================================
# Bit-Exact Reference Implementations (PyTorch & Zero-Torch Pure-Python)
# ============================================================================

def _is_torch_tensor(x: Any) -> bool:
    return torch is not None and isinstance(x, torch.Tensor)


def ordered_fp32_key_scalar(x: float) -> int:
    """Bit-exact scalar mirror of CUDA `c2f_ordered_fp32(float)`."""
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


def f32_to_bf16_u16(x: float) -> int:
    """Bit-exact round-to-nearest-even float32 -> raw BF16 `uint16` bits."""
    if math.isnan(x):
        return 0x7FC0
    if math.isinf(x):
        return 0x7F80 if x > 0 else 0xFF80
    try:
        u32 = struct.unpack("<I", struct.pack("<f", float(x)))[0]
    except OverflowError:
        return 0x7F80 if x > 0 else 0xFF80
    rounding_bias = 0x7FFF + ((u32 >> 16) & 1)
    u32_r = (u32 + rounding_bias) & 0xFFFFFFFF
    return (u32_r >> 16) & 0xFFFF


def ordered_bf16_key_u16(raw_bits: int) -> int:
    """Bit-exact scalar mirror of CUDA `c2f_ordered_bf16(uint16_t)`."""
    raw = int(raw_bits) & 0xFFFF
    if (raw & 0x7FFF) > 0x7F80:
        return 0
    if raw == 0x8000:
        raw = 0
    return ((~raw) & 0xFFFF) if (raw & 0x8000) else (raw ^ 0x8000)


def ordered_bf16_key_scalar(x: float) -> int:
    """Convert float -> BF16 bits -> monotonic uint16 key."""
    return ordered_bf16_key_u16(f32_to_bf16_u16(x))


def pack_slot_pos(slot: int, pos: int) -> int:
    """Exact `int64` packing matching `_map_sgl_pos_to_packed_slot_pos_kernel` & `subpage_topk_cuda`."""
    return (int(slot) << 20) | (int(pos) & 0xFFFFF)


def ref_c2f_topk_gather(
    scores_bf16: Any,
    chunk_max_f32: Any,
    seq_lens: Any,
    req_to_token: Any,
    req_pool_indices: Any,
    *,
    raw_seq_lens: Optional[Any] = None,
    k_budget: int = 2048,
    cand_tokens: int = DEFAULT_CAND_TOKENS,
    chunk_g: int = 16,
    local_window: int = 0,
    sink_tokens: int = 0,
    q_per_req: int = 1,
) -> Tuple[Any, Any, Any]:
    """Bit-exact reference for `launch_c2f_topk_gather` (PyTorch Tensors or pure-Python lists).

    Returns `(sel_packed, topk_slots, topk_pos)`:
      - `sel_packed`: `[B, k_budget]` `int64` `(slot << 20) | (pos & 0xFFFFF)` or `-1`
      - `topk_slots`: `[B, k_budget]` `int32` physical slot IDs or `-1`
      - `topk_pos`:   `[B, k_budget]` `int32` logical positions (strictly ascending) or `-1`
    """
    if chunk_g not in SUPPORTED_CHUNK_G:
        raise ValueError(f"Unsupported chunk_g={chunk_g}; expected one of {SUPPORTED_CHUNK_G}")
    if k_budget <= 0:
        raise ValueError(f"k_budget must be > 0, got {k_budget}")
    if cand_tokens < k_budget:
        raise ValueError(f"cand_tokens ({cand_tokens}) must be >= k_budget ({k_budget})")
    cand_chunks = (cand_tokens + chunk_g - 1) // chunk_g
    if cand_chunks > MAX_CAND_CHUNKS:
        raise ValueError(
            f"ceil(cand_tokens={cand_tokens} / chunk_g={chunk_g}) = {cand_chunks} "
            f"exceeds MAX_CAND_CHUNKS={MAX_CAND_CHUNKS}"
        )
    if local_window < 0 or sink_tokens < 0 or q_per_req <= 0:
        raise ValueError("local_window >= 0, sink_tokens >= 0, and q_per_req > 0 are required")

    if _is_torch_tensor(scores_bf16):
        dev = seq_lens.device
        bs = int(seq_lens.shape[0])
        sc_2d = scores_bf16.reshape(bs, -1)
        cm_2d = chunk_max_f32.reshape(bs, -1)
        score_stride = int(sc_2d.shape[1])
        chunk_stride = int(cm_2d.shape[1])
        rtt_stride = int(req_to_token.shape[1])
        n_rpi = int(req_pool_indices.shape[0])
        req_idx_div = 1 if n_rpi == bs else q_per_req

        sel_packed = torch.full((bs, k_budget), -1, dtype=torch.int64, device=dev)
        topk_slots = torch.full((bs, k_budget), -1, dtype=torch.int32, device=dev)
        topk_pos = torch.full((bs, k_budget), -1, dtype=torch.int32, device=dev)

        sc_u16_all = sc_2d.to(torch.bfloat16).view(torch.int16).to(torch.int64) & 0xFFFF
        cm_u16_all = cm_2d.to(torch.float32).to(torch.bfloat16).view(torch.int16).to(torch.int64) & 0xFFFF

        for b in range(bs):
            rsl = int(raw_seq_lens[b].item()) if raw_seq_lens is not None else 1
            tl = int(seq_lens[b].item())
            if rsl <= 0 or tl <= 0:
                continue
            req_idx = int(req_pool_indices[b // req_idx_div].item())

            if tl <= k_budget:
                eff_tl_s = min(tl, rtt_stride)
                pos_t = torch.arange(eff_tl_s, dtype=torch.int64, device=dev)
                slots_t = req_to_token[req_idx, :eff_tl_s].to(torch.int64)
                topk_slots[b, :eff_tl_s] = slots_t.to(torch.int32)
                topk_pos[b, :eff_tl_s] = pos_t.to(torch.int32)
                sel_packed[b, :eff_tl_s] = (slots_t << 20) | (pos_t & 0xFFFFF)
                continue

            eff_tl = min(tl, score_stride, rtt_stride)
            eff_chunks = min((eff_tl + chunk_g - 1) // chunk_g, chunk_stride)
            if eff_tl <= 0 or eff_chunks <= 0:
                continue
            local_start = max(0, eff_tl - local_window) if local_window > 0 else eff_tl
            m_c = min(eff_chunks, max(1, min(cand_chunks, MAX_CAND_CHUNKS)))

            if m_c >= eff_chunks:
                cand_c = torch.arange(eff_chunks, dtype=torch.int64, device=dev)
            else:
                cm_u16 = cm_u16_all[b, :eff_chunks]
                nan_m = (cm_u16 & 0x7FFF) > 0x7F80
                cm_norm = torch.where(cm_u16 == 0x8000, torch.zeros_like(cm_u16), cm_u16)
                neg = (cm_norm & 0x8000) != 0
                c_keys = torch.where(neg, (~cm_norm) & 0xFFFF, cm_norm ^ 0x8000)
                c_keys = torch.where(nan_m, torch.zeros_like(c_keys), c_keys)
                c_ids = torch.arange(eff_chunks, dtype=torch.int64, device=dev)
                c_starts = c_ids * chunk_g
                c_ends = torch.clamp(c_starts + chunk_g, max=eff_tl)
                if sink_tokens > 0:
                    c_keys = torch.where(c_starts < sink_tokens, torch.full_like(c_keys, 0xFFFE), c_keys)
                if local_start < eff_tl:
                    c_keys = torch.where(c_ends > local_start, torch.full_like(c_keys, 0xFFFF), c_keys)
                # Lowest-chunk-index tie-breaking via descending key + ascending index
                max_c = eff_chunks
                sort_key = (c_keys << 20) | ((max_c - 1 - c_ids) & 0xFFFFF)
                top_c = torch.topk(sort_key, m_c, largest=True, sorted=False).indices
                cand_c = top_c.sort().values

            # Expand candidate chunks to valid positions in strictly ascending order
            offs = torch.arange(chunk_g, dtype=torch.int64, device=dev)[None, :]
            cand_pos = (cand_c[:, None] * chunk_g + offs).reshape(-1)
            cand_pos = cand_pos[cand_pos < eff_tl]
            n_cand_valid = int(cand_pos.numel())

            if n_cand_valid <= k_budget:
                sel_p = cand_pos
            else:
                raw_u16 = sc_u16_all[b, cand_pos]
                nan_m = (raw_u16 & 0x7FFF) > 0x7F80
                raw_norm = torch.where(raw_u16 == 0x8000, torch.zeros_like(raw_u16), raw_u16)
                neg = (raw_norm & 0x8000) != 0
                t_keys = torch.where(neg, (~raw_norm) & 0xFFFF, raw_norm ^ 0x8000)
                t_keys = torch.where(nan_m, torch.zeros_like(t_keys), t_keys)
                if sink_tokens > 0:
                    t_keys = torch.where(cand_pos < sink_tokens, torch.full_like(t_keys, 0xFFFE), t_keys)
                if local_start < eff_tl:
                    t_keys = torch.where(cand_pos >= local_start, torch.full_like(t_keys, 0xFFFF), t_keys)
                t_ord = torch.arange(n_cand_valid, dtype=torch.int64, device=dev)
                sort_k2 = (t_keys << 20) | ((n_cand_valid - 1 - t_ord) & 0xFFFFF)
                top_local = torch.topk(sort_k2, k_budget, largest=True, sorted=False).indices
                sel_p = cand_pos[top_local.sort().values]

            n_out = int(sel_p.numel())
            slots_t = req_to_token[req_idx, sel_p].to(torch.int64)
            topk_slots[b, :n_out] = slots_t.to(torch.int32)
            topk_pos[b, :n_out] = sel_p.to(torch.int32)
            sel_packed[b, :n_out] = (slots_t << 20) | (sel_p & 0xFFFFF)

        return sel_packed, topk_slots, topk_pos

    # Pure-Python sequence fallback (zero external dependencies, bit-exact with CUDA kernel).
    bs = len(seq_lens)
    n_rpi = len(req_pool_indices)
    req_idx_div = 1 if n_rpi == bs else q_per_req

    out_packed: list[list[int]] = []
    out_slots: list[list[int]] = []
    out_pos: list[list[int]] = []

    for b in range(bs):
        rsl = int(raw_seq_lens[b]) if raw_seq_lens is not None else 1
        tl = int(seq_lens[b])
        if rsl <= 0 or tl <= 0:
            out_packed.append([-1] * k_budget)
            out_slots.append([-1] * k_budget)
            out_pos.append([-1] * k_budget)
            continue

        req_idx = int(req_pool_indices[b // req_idx_div])
        rtt_row = req_to_token[req_idx]
        rtt_stride = len(rtt_row)

        if tl <= k_budget:
            eff_tl_s = min(tl, rtt_stride)
            p_row = [pack_slot_pos(rtt_row[i], i) for i in range(eff_tl_s)] + [-1] * (k_budget - eff_tl_s)
            s_row = [int(rtt_row[i]) for i in range(eff_tl_s)] + [-1] * (k_budget - eff_tl_s)
            pos_r = list(range(eff_tl_s)) + [-1] * (k_budget - eff_tl_s)
            out_packed.append(p_row)
            out_slots.append(s_row)
            out_pos.append(pos_r)
            continue

        sc_row = scores_bf16[b]
        cm_row = chunk_max_f32[b]
        eff_tl = min(tl, len(sc_row), rtt_stride)
        eff_chunks = min((eff_tl + chunk_g - 1) // chunk_g, len(cm_row))
        if eff_tl <= 0 or eff_chunks <= 0:
            out_packed.append([-1] * k_budget)
            out_slots.append([-1] * k_budget)
            out_pos.append([-1] * k_budget)
            continue

        local_start = max(0, eff_tl - local_window) if local_window > 0 else eff_tl
        m_c = min(eff_chunks, max(1, min(cand_chunks, MAX_CAND_CHUNKS)))

        if m_c >= eff_chunks:
            cand_c = list(range(eff_chunks))
        else:
            scored_c = []
            for c in range(eff_chunks):
                c_start = c * chunk_g
                c_end = min(c_start + chunk_g, eff_tl)
                if local_start < eff_tl and c_end > local_start:
                    ck = 0xFFFF
                elif sink_tokens > 0 and c_start < sink_tokens:
                    ck = 0xFFFE
                else:
                    ck = ordered_bf16_key_scalar(float(cm_row[c]))
                scored_c.append((-ck, c))
            scored_c.sort()
            cand_c = sorted(c for _, c in scored_c[:m_c])

        cand_pos = []
        for c in cand_c:
            base = c * chunk_g
            end = min(base + chunk_g, eff_tl)
            cand_pos.extend(range(base, end))

        if len(cand_pos) <= k_budget:
            sel_p = cand_pos
        else:
            scored_t = []
            for pos in cand_pos:
                if local_start < eff_tl and pos >= local_start:
                    tk = 0xFFFF
                elif sink_tokens > 0 and pos < sink_tokens:
                    tk = 0xFFFE
                else:
                    tk = ordered_bf16_key_scalar(float(sc_row[pos]))
                scored_t.append((-tk, pos))
            scored_t.sort()
            sel_p = sorted(pos for _, pos in scored_t[:k_budget])

        n_out = len(sel_p)
        p_row = [pack_slot_pos(rtt_row[pos], pos) for pos in sel_p] + [-1] * (k_budget - n_out)
        s_row = [int(rtt_row[pos]) for pos in sel_p] + [-1] * (k_budget - n_out)
        pos_r = list(sel_p) + [-1] * (k_budget - n_out)
        out_packed.append(p_row)
        out_slots.append(s_row)
        out_pos.append(pos_r)

    return out_packed, out_slots, out_pos
