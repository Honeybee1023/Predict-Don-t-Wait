"""Hopper SM90 (H100/H200) Zero-SMEM-K Direct-Register WGMMA Indexer Scorer (v3).

Delivers 1.45x–1.78x faster scoring (up to 3.21 TB/s on H200 for 32 B/tok D=32 FP8 and
2.18 TB/s for 16 B/tok D=16 FP8) by eliminating all four bottlenecks of the v2 mma.sync kernels:
  1. Compact once-per-step `page_table[bs, max_pages]` (4B stride vs 256B `req_to_token[lp*64]`
     pointer chasing; `<3 us` once per decode step across all 16 layers).
  2. Zero `smem_k` / zero `cp.async` / zero `bar.sync`:
     - `D=16 FP8` (16 B/tok): 2x `ld.global.cs.u32` (100% 128B coalesced) -> Native FP8 `WGMMA_RS`
       (`wgmma.mma_async.sync.aligned.m64n{32,64}k32.f16.e4m3.e4m3`, zero unpack).
     - `D=32 FP8` (32 B/tok): Q-dim permutation in `smem_q` once per request -> 2x `ld.global.cs.v2.u32`
       (100% 256B coalesced) -> Native FP8 `WGMMA_RS` (zero `smem_k`, zero unpack, zero SHFL).
     - `D=32 INT4` (16 B/tok): 2x `ld.global.cs.u32` (100% 128B coalesced Marlin words) ->
       Marlin FP16 unpack -> FP16 `WGMMA_RS` (`m64n{32,64}k16.f16`, ReLU & LSE).
  3. Exact per-(q, r) dynamic FP8 Q-quantization inside `load_req` (scale folded into `w`),
     making the kernel 100% drop-in compatible with existing FP16 `q_h` inputs.
  4. Permuted `smem_q` columns placing all `R` heads of query `qi` in the same thread
     (zero SHFL head reduction) + 1-SHFL coalesced BF16x2 `st.global.cs.u32` store +
     zero-SHFL exact stride-16 `sm_f32` point sampling.
"""

from __future__ import annotations

import ctypes
import fcntl
import os
import subprocess
from pathlib import Path
from typing import Optional

from sparseattn.decode._cuda_jit import build_and_load_cuda_so, build_nvcc_cmd, find_nvcc

try:
    import torch
    from torch import Tensor
except Exception:  # pragma: no cover - allow pure-Python import on CPU-only hosts
    torch = None  # type: ignore[assignment]
    Tensor = object  # type: ignore[assignment,misc]

_WGMMA_P64_CUDA_SRC = r'''
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <math.h>

#define WGMMA_SENTINEL 1.0e30f

__device__ __forceinline__ uint32_t cvt_smem_ptr(const void* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ uint64_t make_wgmma_desc(
    uint32_t smem_addr, uint32_t lbo_bytes, uint32_t sbo_bytes, uint64_t swizzle_mode
) {
    uint64_t d = 0;
    d |= (uint64_t)((smem_addr & 0x3FFFFu) >> 4);
    d |= (uint64_t)((lbo_bytes & 0x3FFFFu) >> 4) << 16;
    d |= (uint64_t)((sbo_bytes & 0x3FFFFu) >> 4) << 32;
    d |= (swizzle_mode & 0x3ull) << 62;
    return d;
}

__device__ __forceinline__ void ld_cs_u32(uint32_t &dst, const void* ptr) {
    asm volatile("ld.global.cs.u32 %0, [%1];\n" : "=r"(dst) : "l"(ptr));
}

__device__ __forceinline__ void ld_cs_v2(uint32_t &d0, uint32_t &d1, const void* ptr) {
    asm volatile("ld.global.cs.v2.u32 {%0, %1}, [%2];\n" : "=r"(d0), "=r"(d1) : "l"(ptr));
}

__device__ __forceinline__ void st_cs_u32(void* ptr, uint32_t v) {
    asm volatile("st.global.cs.u32 [%0], %1;\n" :: "l"(ptr), "r"(v) : "memory");
}

__device__ __forceinline__ void st_cs_f32(void* ptr, float v) {
    asm volatile("st.global.cs.f32 [%0], %1;\n" :: "l"(ptr), "f"(v) : "memory");
}

__device__ __forceinline__ void wgmma_fence()  { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template<int N> __device__ __forceinline__ void wgmma_wait() {
    asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory");
}
__device__ __forceinline__ void wgmma_reg_barrier8(uint32_t d[8]) {
    asm volatile("" : "+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3]),
                      "+r"(d[4]),"+r"(d[5]),"+r"(d[6]),"+r"(d[7]) :: "memory");
}
__device__ __forceinline__ void wgmma_src_barrier2(uint32_t a0, uint32_t a1) {
    asm volatile("" :: "r"(a0),"r"(a1) : "memory");
}
__device__ __forceinline__ void wgmma_src_barrier4(uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3) {
    asm volatile("" :: "r"(a0),"r"(a1),"r"(a2),"r"(a3) : "memory");
}

__device__ __forceinline__ uint32_t marlin_int4x2_to_f16x2(uint32_t shifted_word) {
    uint32_t h;
    asm("lop3.b32 %0, %1, 0x000F000F, 0x64006400, 0xEA;\n" : "=r"(h) : "r"(shifted_word));
    asm("sub.f16x2 %0, %1, %2;\n" : "=r"(h) : "r"(h), "r"(0x64086408u));
    return h;
}

__device__ __forceinline__ void unpack_int4_pair_to_f16_slices(
    uint32_t w0, uint32_t w1,
    uint32_t &a0, uint32_t &a1, uint32_t &a2, uint32_t &a3,
    uint32_t &c0, uint32_t &c1, uint32_t &c2, uint32_t &c3
) {
    a0 = marlin_int4x2_to_f16x2(w0);
    a1 = marlin_int4x2_to_f16x2(w1);
    a2 = marlin_int4x2_to_f16x2(w0 >> 8);
    a3 = marlin_int4x2_to_f16x2(w1 >> 8);
    c0 = marlin_int4x2_to_f16x2(w0 >> 4);
    c1 = marlin_int4x2_to_f16x2(w1 >> 4);
    c2 = marlin_int4x2_to_f16x2(w0 >> 12);
    c3 = marlin_int4x2_to_f16x2(w1 >> 12);
}

__device__ __forceinline__ uint8_t cvt_f32_to_e4m3(float x) {
    __half2 h2 = __float22half2_rn(make_float2(x, 0.0f));
    uint32_t hu = *reinterpret_cast<const uint32_t*>(&h2);
    uint16_t b2;
    asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(b2) : "r"(hu));
    return (uint8_t)(b2 & 0xFFu);
}

template<int SCALE_D>
__device__ __forceinline__ void wgmma_m64n32k32_rs_fp8(
    uint32_t d[8], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc_b
) {
    if constexpr (SCALE_D == 0) {
        asm volatile(
            "wgmma.mma_async.sync.aligned.m64n32k32.f16.e4m3.e4m3 "
            "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, %12, 0, 1, 1;\n"
            : "=r"(d[0]),"=r"(d[1]),"=r"(d[2]),"=r"(d[3]),"=r"(d[4]),"=r"(d[5]),"=r"(d[6]),"=r"(d[7])
            : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"l"(desc_b)
            : "memory");
    } else {
        asm volatile(
            "wgmma.mma_async.sync.aligned.m64n32k32.f16.e4m3.e4m3 "
            "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, %12, %13, 1, 1;\n"
            : "+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3]),"+r"(d[4]),"+r"(d[5]),"+r"(d[6]),"+r"(d[7])
            : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"l"(desc_b),"n"(SCALE_D)
            : "memory");
    }
}

template<int SCALE_D>
__device__ __forceinline__ void wgmma_m64n64k32_rs_fp8(
    uint32_t d[16], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc_b
) {
    if constexpr (SCALE_D == 0) {
        asm volatile(
            "wgmma.mma_async.sync.aligned.m64n64k32.f16.e4m3.e4m3 "
            "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16,%17,%18,%19}, %20, 0, 1, 1;\n"
            : "=r"(d[0]),"=r"(d[1]),"=r"(d[2]),"=r"(d[3]),"=r"(d[4]),"=r"(d[5]),"=r"(d[6]),"=r"(d[7]),
              "=r"(d[8]),"=r"(d[9]),"=r"(d[10]),"=r"(d[11]),"=r"(d[12]),"=r"(d[13]),"=r"(d[14]),"=r"(d[15])
            : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"l"(desc_b)
            : "memory");
    } else {
        asm volatile(
            "wgmma.mma_async.sync.aligned.m64n64k32.f16.e4m3.e4m3 "
            "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16,%17,%18,%19}, %20, %21, 1, 1;\n"
            : "+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3]),"+r"(d[4]),"+r"(d[5]),"+r"(d[6]),"+r"(d[7]),
              "+r"(d[8]),"+r"(d[9]),"+r"(d[10]),"+r"(d[11]),"+r"(d[12]),"+r"(d[13]),"+r"(d[14]),"+r"(d[15])
            : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"l"(desc_b),"n"(SCALE_D)
            : "memory");
    }
}

template<int SCALE_D>
__device__ __forceinline__ void wgmma_m64n32k16_rs_f16(
    uint32_t d[8], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc_b
) {
    if constexpr (SCALE_D == 0) {
        asm volatile(
            "wgmma.mma_async.sync.aligned.m64n32k16.f16.f16.f16 "
            "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, %12, 0, 1, 1, 0;\n"
            : "=r"(d[0]),"=r"(d[1]),"=r"(d[2]),"=r"(d[3]),"=r"(d[4]),"=r"(d[5]),"=r"(d[6]),"=r"(d[7])
            : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"l"(desc_b)
            : "memory");
    } else {
        asm volatile(
            "wgmma.mma_async.sync.aligned.m64n32k16.f16.f16.f16 "
            "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, %12, %13, 1, 1, 0;\n"
            : "+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3]),"+r"(d[4]),"+r"(d[5]),"+r"(d[6]),"+r"(d[7])
            : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"l"(desc_b),"n"(SCALE_D)
            : "memory");
    }
}

template<int SCALE_D>
__device__ __forceinline__ void wgmma_m64n64k16_rs_f16(
    uint32_t d[16], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc_b
) {
    if constexpr (SCALE_D == 0) {
        asm volatile(
            "wgmma.mma_async.sync.aligned.m64n64k16.f16.f16.f16 "
            "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16,%17,%18,%19}, %20, 0, 1, 1, 0;\n"
            : "=r"(d[0]),"=r"(d[1]),"=r"(d[2]),"=r"(d[3]),"=r"(d[4]),"=r"(d[5]),"=r"(d[6]),"=r"(d[7]),
              "=r"(d[8]),"=r"(d[9]),"=r"(d[10]),"=r"(d[11]),"=r"(d[12]),"=r"(d[13]),"=r"(d[14]),"=r"(d[15])
            : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"l"(desc_b)
            : "memory");
    } else {
        asm volatile(
            "wgmma.mma_async.sync.aligned.m64n64k16.f16.f16.f16 "
            "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16,%17,%18,%19}, %20, %21, 1, 1, 0;\n"
            : "+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3]),"+r"(d[4]),"+r"(d[5]),"+r"(d[6]),"+r"(d[7]),
              "+r"(d[8]),"+r"(d[9]),"+r"(d[10]),"+r"(d[11]),"+r"(d[12]),"+r"(d[13]),"+r"(d[14]),"+r"(d[15])
            : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"l"(desc_b),"n"(SCALE_D)
            : "memory");
    }
}

// Binary search request b in ragged page_prefix[0..BS] such that page_prefix[b] <= p < page_prefix[b+1]
__device__ __forceinline__ int find_req_for_page(const int32_t* __restrict__ page_prefix, int bs, int p) {
    int lo = 0, hi = bs;
    while (lo + 1 < hi) {
        int mid = (lo + hi) >> 1;
        if (page_prefix[mid] <= p) lo = mid;
        else                       hi = mid;
    }
    return lo;
}

// ============================================================================
// ONCE-PER-STEP COMPACT PAGE TABLE BUILDER (<3 us for 64x64K across all 16L!)
// Extracts req_to_token[req_pool_idx[b], lp * 64] into contiguous page_table[b, lp].
// ============================================================================
__global__ void build_compact_page_table_kernel(
    const int32_t* __restrict__ REQ_POOL_IDX,   // [BS]
    const int32_t* __restrict__ PAGE_PREFIX,    // [BS + 1]
    const int32_t* __restrict__ REQ_TO_TOKEN,   // [MAX_REQS, RTT_STRIDE]
    int32_t* __restrict__ PAGE_TABLE,           // [BS, PT_STRIDE] (writes [0..MAX_PAGES))
    int BS, int RTT_STRIDE, int PT_STRIDE, int MAX_PAGES, int MAX_REQS, int RTT_COLS
) {
    int b = (int)blockIdx.y;
    if (b >= BS) return;
    int64_t n_pages = (int64_t)PAGE_PREFIX[b + 1] - PAGE_PREFIX[b];
    if (n_pages <= 0) return;
    if (n_pages > MAX_PAGES) n_pages = MAX_PAGES;
    if (n_pages > PT_STRIDE) n_pages = PT_STRIDE;
    int rpi = REQ_POOL_IDX[b];
    int32_t* pt_row = PAGE_TABLE + (int64_t)b * PT_STRIDE;
    if (rpi < 0 || rpi >= MAX_REQS) {
        for (int lp = (int)(blockIdx.x * blockDim.x + threadIdx.x); lp < n_pages; lp += (int)(gridDim.x * blockDim.x)) {
            pt_row[lp] = -1;
        }
        return;
    }
    const int32_t* rtt_row = REQ_TO_TOKEN + (int64_t)rpi * RTT_STRIDE;
    const int64_t rtt_lim = RTT_COLS;
    for (int lp = (int)(blockIdx.x * blockDim.x + threadIdx.x); lp < n_pages; lp += (int)(gridDim.x * blockDim.x)) {
        const int64_t tok_off = (int64_t)lp * 64;
        pt_row[lp] = (tok_off < rtt_lim) ? rtt_row[tok_off] : -1;
    }
}

// ============================================================================
// FAST L2-RESIDENT COMPACT-PAGE-TABLE MAP_POS KERNEL (G_LOCAL == 1, page_size == 64)
// Replaces random 32MB req_to_token[req_slot, pos] gathers (~313 us @ 64x64K 16L)
// with 256KB L2-resident compact_page_table[b, pos >> 6] + (pos & 63) (~30-40 us!).
// Bit-for-bit identical to _map_sgl_pos_to_packed_slot_pos_kernel (g_local == 1).
// ============================================================================
__global__ void map_pos_compact_pt_kernel(
    const void* __restrict__ SEL_POS,               // [BS, K_EFF] int32 or int64
    const void* __restrict__ REQ_POOL_INDICES,      // [BS] int32 or int64
    const void* __restrict__ RAW_SEQ_LENS,          // [BS] int32 or int64
    const int32_t* __restrict__ TOTAL_LENS,         // [BS] int32
    const int32_t* __restrict__ REQ_TO_TOKEN,       // [MAX_REQS, RTT_STRIDE] int32
    const int32_t* __restrict__ COMPACT_PT,         // [BS, PT_STRIDE] int32 or nullptr
    int64_t* __restrict__ SEL_PACKED,               // [BS, K_EFF] int64
    int64_t* __restrict__ REQ_LAST_PAIR_PACKED,     // [MAX_REQS_CAP, K_EFF] int64
    int32_t* __restrict__ REQ_LAST_PAIR_VALID_LEN,  // [MAX_REQS_CAP] int32
    int BS,
    int K_EFF,
    int RTT_STRIDE,
    int PT_STRIDE,
    int MAX_PAGES,
    int MAX_REQS_CAP,
    int K_SKIP,
    int POS_IS_I32,
    int RPI_IS_I64,
    int RSL_IS_I64,
    int SAVE_REQ_POOL, int RTT_MAX_REQS, int RTT_COLS, int64_t KV_POOL_SLOTS
) {
    const int b = (int)blockIdx.x;
    if (b >= BS) return;
    const int tid = (int)threadIdx.x;

    const int64_t raw_len = RSL_IS_I64
        ? reinterpret_cast<const int64_t*>(RAW_SEQ_LENS)[b]
        : (int64_t)reinterpret_cast<const int32_t*>(RAW_SEQ_LENS)[b];
    const int64_t total_len = (int64_t)TOTAL_LENS[b];
    int64_t* out_row = SEL_PACKED + (int64_t)b * K_EFF;

    const int64_t req_slot = RPI_IS_I64
        ? reinterpret_cast<const int64_t*>(REQ_POOL_INDICES)[b]
        : (int64_t)reinterpret_cast<const int32_t*>(REQ_POOL_INDICES)[b];
    if (raw_len <= 0 || total_len <= 0 || req_slot < 0 || req_slot >= RTT_MAX_REQS) {
        for (int i = tid; i < K_EFF; i += blockDim.x) {
            out_row[i] = -1LL;
        }
        return;
    }

    const bool in_req = (SAVE_REQ_POOL != 0) && (req_slot >= 0) && (req_slot < (int64_t)MAX_REQS_CAP);

    if (K_SKIP > K_EFF && total_len <= (int64_t)K_SKIP) {
        if (in_req && tid == 0) {
            REQ_LAST_PAIR_VALID_LEN[req_slot] = 0;
        }
        return;
    }

    const bool short_seq = (total_len <= (int64_t)K_EFF);
    const int32_t* pt_row = (!short_seq && COMPACT_PT != nullptr)
        ? (COMPACT_PT + (int64_t)b * PT_STRIDE)
        : nullptr;
    const int32_t* rtt_row = REQ_TO_TOKEN + req_slot * (int64_t)RTT_STRIDE;
    const int32_t* pos32_row = POS_IS_I32 ? (reinterpret_cast<const int32_t*>(SEL_POS) + (int64_t)b * K_EFF) : nullptr;
    const int64_t* pos64_row = (!POS_IS_I32) ? (reinterpret_cast<const int64_t*>(SEL_POS) + (int64_t)b * K_EFF) : nullptr;
    int64_t* req_out_row = (in_req && !short_seq) ? (REQ_LAST_PAIR_PACKED + req_slot * (int64_t)K_EFF) : nullptr;

    for (int i = tid; i < K_EFF; i += blockDim.x) {
        int64_t pos = short_seq ? (int64_t)i : (POS_IS_I32 ? (int64_t)pos32_row[i] : pos64_row[i]);
        int64_t packed = -1LL;
        if (pos >= 0 && pos < total_len && pos < RTT_COLS) {
            int32_t page_id = (int32_t)(pos >> 6);
            int64_t flat_slot;
            if (pt_row != nullptr && page_id < MAX_PAGES) {
                const int64_t base = __ldg(pt_row + page_id);
                flat_slot = base < 0 ? -1 : base + (pos & 63);
            } else {
                flat_slot = __ldg(rtt_row + pos);
            }
            if (flat_slot >= 0 && (KV_POOL_SLOTS <= 0 || flat_slot < KV_POOL_SLOTS)) {
                packed = (flat_slot << 20) | (pos & 0xFFFFFLL);
            }
        }
        out_row[i] = packed;
        if (req_out_row != nullptr) {
            req_out_row[i] = packed;
        }
    }
    if (in_req && tid == 0) {
        REQ_LAST_PAIR_VALID_LEN[req_slot] = short_seq ? 0 : (int32_t)total_len;
    }
}

// Fast 1-SHFL coalesced BF16x2 store + ZERO-SHFL exact stride-16 sm_f32 point sample
// + optional ZERO-BARRIER 3-SHFL G=16 L2-resident chunk_max_f32 for C2F TopK!
// Matches d16_p64_cuda.py & d32_p64_cuda.py bit-for-bit:
//   - sc_row[pos] written as BF16 for pos < SCORE_STRIDE
//   - sm_row[(lp >> 1) * 8 + g] = __bfloat162float(b0) iff (lp & 1) == 0 && warp_in_wg == 0 && t == 0
//   - cm_row[lp * 4 + warp_in_wg] = max(bf16 scores in 16-token warp chunk) iff cm_row != nullptr
template<bool FAST_INTERIOR, bool USE_K_SCALE, int CM_MODE = 2, int K_SCALE_POW = 1>
__device__ __forceinline__ void store_warp16_v3_f2(
    float v0, float v1,
    int32_t slot0, const float* __restrict__ IK_SCALES,
    __nv_bfloat16* __restrict__ sc_row, float* __restrict__ sm_row,
    float* __restrict__ cm_row, int CHUNK_STRIDE,
    int lp, int warp_in_wg, int g, int t,
    int SINK_TOKENS, int local_thresh, int tl, int SCORE_STRIDE, int SAMPLE_STRIDE
) {
    int tok_base = lp * 64 + warp_in_wg * 16;
    if constexpr (USE_K_SCALE) {
        if constexpr (FAST_INTERIOR) {
            int64_t sb = (int64_t)slot0 + warp_in_wg * 16;
            float ks0 = IK_SCALES[sb + g];
            float ks1 = IK_SCALES[sb + g + 8];
            if constexpr (K_SCALE_POW == 2) { ks0 *= ks0; ks1 *= ks1; }
            v0 *= ks0;
            v1 *= ks1;
        } else {
            int tk0 = tok_base + g, tk1 = tok_base + g + 8;
            if (slot0 >= 0) {
                int64_t sb = (int64_t)slot0 + warp_in_wg * 16;
                if (tk0 < tl) {
                    float ks0 = IK_SCALES[sb + g];
                    if constexpr (K_SCALE_POW == 2) ks0 *= ks0;
                    v0 *= ks0;
                }
                if (tk1 < tl) {
                    float ks1 = IK_SCALES[sb + g + 8];
                    if constexpr (K_SCALE_POW == 2) ks1 *= ks1;
                    v1 *= ks1;
                }
            }
        }
    }
    if constexpr (!FAST_INTERIOR) {
        int tk0 = tok_base + g, tk1 = tok_base + g + 8;
        if (tk0 >= tl || tk0 >= SCORE_STRIDE) v0 = -INFINITY;
        else if (tk0 < SINK_TOKENS || tk0 > local_thresh) v0 = WGMMA_SENTINEL;
        if (tk1 >= tl || tk1 >= SCORE_STRIDE) v1 = -INFINITY;
        else if (tk1 < SINK_TOKENS || tk1 > local_thresh) v1 = WGMMA_SENTINEL;
    }
    uint32_t packed;
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;\n" : "=r"(packed) : "f"(v0), "f"(v1));
    uint32_t peer = __shfl_xor_sync(0xffffffffu, packed, 4);
    if (t == 0) {
        int pair_idx = g >> 1;
        uint32_t out_u32 = ((g & 1) == 0)
            ? ((packed & 0xFFFFu) | ((peer & 0xFFFFu) << 16))
            : ((peer >> 16)       | (packed & 0xFFFF0000u));
        int off = ((g & 1) == 0) ? (pair_idx * 2) : (8 + pair_idx * 2);
        int pos = tok_base + off;
        if constexpr (FAST_INTERIOR) {
            st_cs_u32(sc_row + pos, out_u32);
            if constexpr (CM_MODE != 1) {
                if (((lp & 1) == 0) && warp_in_wg == 0 && sm_row != nullptr) {
                    st_cs_f32(sm_row + ((lp >> 1) * 8 + g), __uint_as_float((packed & 0xFFFFu) << 16));
                }
            }
        } else {
            if (pos + 1 < SCORE_STRIDE) {
                st_cs_u32(sc_row + pos, out_u32);
            } else if (pos < SCORE_STRIDE) {
                uint16_t lo16 = (uint16_t)(out_u32 & 0xFFFFu);
                sc_row[pos] = *reinterpret_cast<const __nv_bfloat16*>(&lo16);
            }
            if constexpr (CM_MODE != 1) {
                if (((lp & 1) == 0) && warp_in_wg == 0 && sm_row != nullptr) {
                    int sm_idx = (lp >> 1) * 8 + g;
                    if (sm_idx < SAMPLE_STRIDE && (tok_base + g) < SCORE_STRIDE) {
                        st_cs_f32(sm_row + sm_idx, __uint_as_float((packed & 0xFFFFu) << 16));
                    }
                }
            }
        }
    }
    if constexpr (CM_MODE != 0) {
        if (CM_MODE == 1 || cm_row != nullptr) {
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
            if (g == 0 && t == 0) {
                float cmax = __bfloat162float(__hmax(m2.x, m2.y));
                int c_idx = lp * 4 + warp_in_wg;
                if constexpr (FAST_INTERIOR) {
                    cm_row[c_idx] = cmax;
                } else if (c_idx < CHUNK_STRIDE) {
                    cm_row[c_idx] = cmax;
                }
            }
        }
    }
}

struct WgmmaReqMeta {
    const int32_t* rtt_row;
    __nv_bfloat16* sc_row;
    float* sm_row;
    float* cm_row;
    int tl;
    int first_q_pos;
    int local_thresh;
    int interior_lo;
    int interior_hi;
    float w_scale;
};

template<int ACT_MODE> struct WgmmaAccType { using type = float; };
template<> struct WgmmaAccType<0> { using type = __half2; };

// ============================================================================
// KERNEL 1: PRODUCTION v3 ZERO-SMEM-K NATIVE FP8 WGMMA_RS (D=16 FP8 & D=32 FP8)
//   MODE=0: D=16 FP8 (16 B/tok) -> 2x ld.global.cs.u32,   OVERLAP=true  (0.555/0.706 ms @ 64x64K)
//   MODE=1: D=32 FP8 (32 B/tok) -> 2x ld.global.cs.v2.u32, OVERLAP=true  (0.749/0.916 ms @ 64x64K)
//   ACT_MODE: 0=relu, 1=reglu (sum_p w_{2p} * ReLU(d_{2p}) * d_{2p+1}), 2=sqrelu (sum_r w_r * ReLU(d_r)^2)
// ============================================================================
template<int MODE, int R_HEADS, bool USE_K_SCALE, bool OVERLAP, bool EMIT_CM, int ACT_MODE = 0>
__global__ void __launch_bounds__(256, (MODE == 0 && R_HEADS == 16 && USE_K_SCALE) ? 3 : 4)
wgmma_v3_fp8rs_kernel(
    const __half* __restrict__ Q_H,          // [BS, Q_PER_REQ, R_HEADS, D_Q]
    const void* __restrict__ W_PTR,          // [BS, Q_PER_REQ, R_HEADS] (fp16 if W_IS_F16 else fp32)
    int W_IS_F16,
    const uint8_t* __restrict__ IK_POOL,     // [NUM_SLOTS, D_Q] (e4m3)
    const float* __restrict__ IK_SCALES,     // [NUM_SLOTS] (only if USE_K_SCALE)
    const int32_t* __restrict__ REQ_POOL_IDX,// [BS]
    const int32_t* __restrict__ TOTAL_LENS,  // [BS]
    const int32_t* __restrict__ PAGE_PREFIX, // [BS + 1]
    const int32_t* __restrict__ REQ_TO_TOKEN,// [MAX_REQS, RTT_STRIDE] (fallback if PAGE_TABLE==null)
    const int32_t* __restrict__ PAGE_TABLE,  // [BS, PT_STRIDE] (nullable)
    __nv_bfloat16* __restrict__ SC_OUT,      // [BS, SCORE_STRIDE]
    float* __restrict__ SM_F32,              // [BS, SAMPLE_STRIDE] (nullable)
    float* __restrict__ CM_OUT,              // [BS, CHUNK_STRIDE] (nullable, G=16)
    int BS, int Q_PER_REQ, int RTT_STRIDE, int PT_STRIDE,
    int SCORE_STRIDE, int SAMPLE_STRIDE, int CHUNK_STRIDE,
    int SINK_TOKENS, int LOCAL_WINDOW,
    int SLICE_ID, int NUM_SLICES
) {
    constexpr int D_Q = (MODE == 0) ? 16 : 32;
    constexpr int N_COL = R_HEADS * 4;
    constexpr int N_REGS = (R_HEADS == 8) ? 8 : 16;
    constexpr int CM_MODE_EFF = (ACT_MODE == 0) ? (EMIT_CM ? 1 : 0) : 2;
    constexpr int KS_POW = (ACT_MODE == 0) ? 1 : 2;
    using AccT = typename WgmmaAccType<ACT_MODE>::type;

    const int total_pages = PAGE_PREFIX[BS];
    if (total_pages <= 0) return;

    const int slice_lo = (int)(((int64_t)total_pages * SLICE_ID) / NUM_SLICES);
    const int slice_hi = (int)(((int64_t)total_pages * (SLICE_ID + 1)) / NUM_SLICES);
    const int slice_pages = slice_hi - slice_lo;
    if (slice_pages <= 0) return;

    const int n_ctas = gridDim.x;
    const int p_start = slice_lo + (int)(((int64_t)blockIdx.x * slice_pages) / n_ctas);
    const int p_end   = slice_lo + (int)(((int64_t)(blockIdx.x + 1) * slice_pages) / n_ctas);
    if (p_start >= p_end) return;

    const int tid = threadIdx.x;
    const int wg_id = tid >> 7;
    const int warp_in_wg = (tid >> 5) & 3;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    alignas(128) __shared__ uint8_t smem_q[N_COL][32];
    __shared__ float smem_wq[4 * R_HEADS];
    __shared__ WgmmaReqMeta meta;

    const uint64_t desc_b = make_wgmma_desc(cvt_smem_ptr(&smem_q[0][0]), 16, 256, 3);
    const uint64_t desc_b1 = (R_HEADS == 16)
        ? make_wgmma_desc(cvt_smem_ptr(&smem_q[32][0]), 16, 256, 3)
        : desc_b;

    int cur_b = -1;
    __half2 reg_w2[R_HEADS / 2];
    float reg_wf[R_HEADS / 2];
    float w_scale = 1.0f;
    const int32_t* pt_row = nullptr;

    auto make_zero_acc = [&]() -> AccT {
        if constexpr (ACT_MODE == 0) return __float2half2_rn(0.0f);
        else                         return 0.0f;
    };

    auto load_req = [&](int b) {
        __syncthreads();
        const __half* q_req = Q_H + (int64_t)b * Q_PER_REQ * R_HEADS * D_Q;
        const __half* w_h_req = reinterpret_cast<const __half*>(W_PTR) + (int64_t)b * Q_PER_REQ * R_HEADS;
        const float*  w_f_req = reinterpret_cast<const float*>(W_PTR)  + (int64_t)b * Q_PER_REQ * R_HEADS;

        if (tid < N_COL) {
            int col = tid;
            int qi = (col & 7) >> 1;
            int rh = (col >> 3) * 2 + (col & 1);
            int qi_src = (Q_PER_REQ == 1) ? 0 : qi;
            const __half* qv = q_req + ((qi_src * R_HEADS) + rh) * D_Q;

            float amax = 0.0f;
            float qf[D_Q];
            #pragma unroll
            for (int d = 0; d < D_Q; ++d) {
                float v = __half2float(qv[d]);
                qf[d] = v;
                amax = fmaxf(amax, fabsf(v));
            }
            constexpr float Q_FP8_TARGET = (MODE == 0) ? 8.0f : 4.0f;
            float q_sc = (amax > 0.0f) ? (amax / Q_FP8_TARGET) : 1.0f;
            float inv_q_sc = 1.0f / q_sc;

            int c0_sw = 0 ^ ((col >> 2) & 1);
            int c1_sw = 1 ^ ((col >> 2) & 1);
            if constexpr (MODE == 0) {
                #pragma unroll
                for (int d = 0; d < 16; ++d) {
                    smem_q[col][c0_sw * 16 + d] = cvt_f32_to_e4m3(qf[d] * inv_q_sc);
                }
                *reinterpret_cast<uint4*>(&smem_q[col][c1_sw * 16]) = make_uint4(0u, 0u, 0u, 0u);
            } else {
                #pragma unroll
                for (int w = 0; w < 4; ++w) {
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        smem_q[col][c0_sw * 16 + w * 4 + j] = cvt_f32_to_e4m3(qf[w * 8 + j] * inv_q_sc);
                        smem_q[col][c1_sw * 16 + w * 4 + j] = cvt_f32_to_e4m3(qf[w * 8 + 4 + j] * inv_q_sc);
                    }
                }
            }
            float wv = W_IS_F16 ? __half2float(w_h_req[qi_src * R_HEADS + rh]) : w_f_req[qi_src * R_HEADS + rh];
            if constexpr (ACT_MODE == 0) {
                smem_wq[qi * R_HEADS + rh] = wv * q_sc;
            } else if constexpr (ACT_MODE == 1) {
                // ReGLU pair (2p, 2p+1) lives on adjacent lanes (col, col^1) inside full warp (N_COL is 32 or 64)
                float q_sc_peer = __shfl_xor_sync(0xffffffffu, q_sc, 1);
                smem_wq[qi * R_HEADS + rh] = ((rh & 1) == 0) ? (wv * q_sc * q_sc_peer) : 0.0f;
            } else {
                // SqReLU: w_r * ReLU(d_r * q_sc)^2 = (w_r * q_sc^2) * ReLU(d_r)^2
                smem_wq[qi * R_HEADS + rh] = wv * q_sc * q_sc;
            }
        }
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        __syncthreads();
        if (tid < 32) {
            float wm = 0.0f;
            for (int i = tid; i < 4 * R_HEADS; i += 32) wm = fmaxf(wm, fabsf(smem_wq[i]));
            for (int off = 16; off > 0; off >>= 1) wm = fmaxf(wm, __shfl_xor_sync(0xffffffffu, wm, off));
            if (tid == 0) {
                meta.w_scale = (wm > 0.0f) ? wm : 1.0f;
                int rpi = REQ_POOL_IDX[b];
                meta.rtt_row = REQ_TO_TOKEN + (int64_t)rpi * RTT_STRIDE;
                meta.sc_row = SC_OUT + (int64_t)b * SCORE_STRIDE;
                meta.sm_row = (SM_F32 != nullptr && SAMPLE_STRIDE > 0) ? (SM_F32 + (int64_t)b * SAMPLE_STRIDE) : nullptr;
                meta.cm_row = (CM_OUT != nullptr && CHUNK_STRIDE > 0) ? (CM_OUT + (int64_t)b * CHUNK_STRIDE) : nullptr;
                int tl_v = TOTAL_LENS[b];
                int fq = tl_v - Q_PER_REQ;
                int lt = fq - LOCAL_WINDOW;
                meta.tl = tl_v;
                meta.first_q_pos = fq;
                meta.local_thresh = lt;
                meta.interior_lo = (SINK_TOKENS + 63) >> 6;
                int max_itok = min(lt + 1, min(tl_v, SCORE_STRIDE));
                int ihi = (max_itok > 0) ? (max_itok >> 6) : 0;
                if (SM_F32 != nullptr && SAMPLE_STRIDE > 0) {
                    int sm_pages = (SAMPLE_STRIDE >> 3) * 2;
                    if (ihi > sm_pages) ihi = sm_pages;
                }
                if (CM_OUT != nullptr && CHUNK_STRIDE > 0) {
                    int cm_pages = CHUNK_STRIDE >> 2;
                    if (ihi > cm_pages) ihi = cm_pages;
                }
                meta.interior_hi = ihi;
            }
        }
        __syncthreads();
        if constexpr (ACT_MODE == 0) {
            constexpr float W_HEADROOM = (R_HEADS == 8) ? 8.0f : 16.0f;
            w_scale = meta.w_scale * W_HEADROOM;
            float inv_ws = 1.0f / w_scale;
            #pragma unroll
            for (int nc = 0; nc < R_HEADS / 2; ++nc) {
                reg_w2[nc] = __float22half2_rn(make_float2(
                    smem_wq[t * R_HEADS + 2 * nc + 0] * inv_ws,
                    smem_wq[t * R_HEADS + 2 * nc + 1] * inv_ws
                ));
            }
        } else if constexpr (ACT_MODE == 1) {
            #pragma unroll
            for (int nc = 0; nc < R_HEADS / 2; ++nc) {
                reg_wf[nc] = smem_wq[t * R_HEADS + 2 * nc + 0];
            }
        } else {
            w_scale = meta.w_scale;
            float inv_ws = 1.0f / w_scale;
            #pragma unroll
            for (int nc = 0; nc < R_HEADS / 2; ++nc) {
                reg_w2[nc] = __float22half2_rn(make_float2(
                    smem_wq[t * R_HEADS + 2 * nc + 0] * inv_ws,
                    smem_wq[t * R_HEADS + 2 * nc + 1] * inv_ws
                ));
            }
        }
        pt_row = (PAGE_TABLE != nullptr) ? (PAGE_TABLE + (int64_t)b * PT_STRIDE) : nullptr;
        cur_b = b;
    };

    const uint8_t* const ik_base = IK_POOL + ((MODE == 0)
        ? ((int64_t)(warp_in_wg * 16 + g) * 16 + t * 4)
        : ((int64_t)(warp_in_wg * 16 + g) * 32 + t * 8));

    // Boundary (safe) loaders: handle pt_row==null and s0<0
    auto issue_k_16_safe = [&](int lp, uint32_t &k0, uint32_t &k1, int32_t &s0_out) {
        int32_t s0 = (pt_row != nullptr) ? pt_row[lp] : meta.rtt_row[(int64_t)lp * 64];
        s0_out = s0;
        if (s0 >= 0) {
            const uint8_t* kb = ik_base + (int64_t)s0 * 16;
            ld_cs_u32(k0, kb);
            ld_cs_u32(k1, kb + 128);
        } else { k0 = 0u; k1 = 0u; }
    };
    auto issue_k_32_safe = [&](int lp, uint32_t &a0, uint32_t &a1, uint32_t &a2, uint32_t &a3, int32_t &s0_out) {
        int32_t s0 = (pt_row != nullptr) ? pt_row[lp] : meta.rtt_row[(int64_t)lp * 64];
        s0_out = s0;
        if (s0 >= 0) {
            const uint8_t* kb = ik_base + (int64_t)s0 * 32;
            ld_cs_v2(a0, a2, kb);
            ld_cs_v2(a1, a3, kb + 256);
        } else { a0 = 0u; a1 = 0u; a2 = 0u; a3 = 0u; }
    };

    // Branch-free fast-interior loaders (pt_row != nullptr, active page -> s0 >= 0 guaranteed!)
    auto issue_k_16_fast = [&](int lp, uint32_t &k0, uint32_t &k1, int32_t &s0_out) {
        int32_t s0 = pt_row[lp];
        if constexpr (USE_K_SCALE) s0_out = s0;
        const uint8_t* kb = ik_base + (int64_t)s0 * 16;
        ld_cs_u32(k0, kb);
        ld_cs_u32(k1, kb + 128);
    };
    auto issue_k_32_fast = [&](int lp, uint32_t &a0, uint32_t &a1, uint32_t &a2, uint32_t &a3, int32_t &s0_out) {
        int32_t s0 = pt_row[lp];
        if constexpr (USE_K_SCALE) s0_out = s0;
        const uint8_t* kb = ik_base + (int64_t)s0 * 32;
        ld_cs_v2(a0, a2, kb);
        ld_cs_v2(a1, a3, kb + 256);
    };

    auto issue_wgmma_16 = [&](uint32_t d[N_REGS], uint32_t k0, uint32_t k1) {
        wgmma_fence();
        if constexpr (R_HEADS == 8) wgmma_m64n32k32_rs_fp8<0>(d, k0, k1, 0u, 0u, desc_b);
        else                        wgmma_m64n64k32_rs_fp8<0>(d, k0, k1, 0u, 0u, desc_b);
        wgmma_commit();
    };

    auto issue_wgmma_32 = [&](uint32_t d[N_REGS], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3) {
        wgmma_fence();
        if constexpr (R_HEADS == 8) wgmma_m64n32k32_rs_fp8<0>(d, a0, a1, a2, a3, desc_b);
        else                        wgmma_m64n64k32_rs_fp8<0>(d, a0, a1, a2, a3, desc_b);
        wgmma_commit();
    };

    // Split-N half-tile (8 heads = N32) WGMMA helpers for R_HEADS == 16 (keeps 16 accum regs total -> 4 CTAs/SM!)
    auto issue_wgmma_16_n32 = [&](uint32_t d[8], uint32_t k0, uint32_t k1, uint64_t desc) {
        wgmma_fence();
        wgmma_m64n32k32_rs_fp8<0>(d, k0, k1, 0u, 0u, desc);
        wgmma_commit();
    };
    auto issue_wgmma_32_n32 = [&](uint32_t d[8], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
        wgmma_fence();
        wgmma_m64n32k32_rs_fp8<0>(d, a0, a1, a2, a3, desc);
        wgmma_commit();
    };
    auto accum_half8 = [&](const uint32_t dh[8], AccT &acc0, AccT &acc1, int w_off) {
        if constexpr (ACT_MODE == 0) {
            const __half2 zero2 = __float2half2_rn(0.0f);
            #pragma unroll
            for (int nc = 0; nc < 4; ++nc) {
                acc0 = __hfma2(__hmax2(*reinterpret_cast<const __half2*>(&dh[2 * nc + 0]), zero2), reg_w2[w_off + nc], acc0);
                acc1 = __hfma2(__hmax2(*reinterpret_cast<const __half2*>(&dh[2 * nc + 1]), zero2), reg_w2[w_off + nc], acc1);
            }
        } else if constexpr (ACT_MODE == 1) {
            #pragma unroll
            for (int nc = 0; nc < 4; ++nc) {
                float2 v0 = __half22float2(*reinterpret_cast<const __half2*>(&dh[2 * nc + 0]));
                float2 v1 = __half22float2(*reinterpret_cast<const __half2*>(&dh[2 * nc + 1]));
                float wp = reg_wf[w_off + nc];
                acc0 = fmaf(fmaxf(v0.x, 0.0f) * v0.y, wp, acc0);
                acc1 = fmaf(fmaxf(v1.x, 0.0f) * v1.y, wp, acc1);
            }
        } else {
            #pragma unroll
            for (int nc = 0; nc < 4; ++nc) {
                float2 v0 = __half22float2(*reinterpret_cast<const __half2*>(&dh[2 * nc + 0]));
                float2 v1 = __half22float2(*reinterpret_cast<const __half2*>(&dh[2 * nc + 1]));
                float2 wf = __half22float2(reg_w2[w_off + nc]);
                float r0x = fmaxf(v0.x, 0.0f), r0y = fmaxf(v0.y, 0.0f);
                float r1x = fmaxf(v1.x, 0.0f), r1y = fmaxf(v1.y, 0.0f);
                acc0 = fmaf(r0x * r0x, wf.x, fmaf(r0y * r0y, wf.y, acc0));
                acc1 = fmaf(r1x * r1x, wf.x, fmaf(r1y * r1y, wf.y, acc1));
            }
        }
    };
    auto finish_epilogue_fast_acc = [&](AccT acc0, AccT acc1, int lp, int32_t slot0) {
        if constexpr (ACT_MODE == 0) {
            __half2 s01 = __halves2half2(
                __hadd(__low2half(acc0), __high2half(acc0)),
                __hadd(__low2half(acc1), __high2half(acc1))
            );
            s01 = __hmax2(s01, __shfl_xor_sync(0xffffffffu, s01, 1));
            s01 = __hmax2(s01, __shfl_xor_sync(0xffffffffu, s01, 2));
            float2 fv = __half22float2(s01);
            store_warp16_v3_f2<true, USE_K_SCALE, CM_MODE_EFF, KS_POW>(
                fv.x * w_scale, fv.y * w_scale, slot0, IK_SCALES,
                meta.sc_row, meta.sm_row, meta.cm_row, CHUNK_STRIDE,
                lp, warp_in_wg, g, t,
                0, 0, 0, 0, 0
            );
        } else {
            float v0 = acc0, v1 = acc1;
            if constexpr (ACT_MODE == 2) { v0 *= w_scale; v1 *= w_scale; }
            v0 = fmaxf(v0, __shfl_xor_sync(0xffffffffu, v0, 1));
            v0 = fmaxf(v0, __shfl_xor_sync(0xffffffffu, v0, 2));
            v1 = fmaxf(v1, __shfl_xor_sync(0xffffffffu, v1, 1));
            v1 = fmaxf(v1, __shfl_xor_sync(0xffffffffu, v1, 2));
            store_warp16_v3_f2<true, USE_K_SCALE, CM_MODE_EFF, KS_POW>(
                v0, v1, slot0, IK_SCALES,
                meta.sc_row, meta.sm_row, meta.cm_row, CHUNK_STRIDE,
                lp, warp_in_wg, g, t,
                0, 0, 0, 0, 0
            );
        }
    };

    auto run_epilogue_fast = [&](const uint32_t d[N_REGS], int lp, int32_t slot0) {
        AccT acc0 = make_zero_acc(), acc1 = make_zero_acc();
        if constexpr (R_HEADS == 8) {
            accum_half8(d, acc0, acc1, 0);
        } else {
            accum_half8(d, acc0, acc1, 0);
            accum_half8(d + 8, acc0, acc1, 4);
        }
        finish_epilogue_fast_acc(acc0, acc1, lp, slot0);
    };

    auto run_epilogue_slow = [&](const uint32_t d[N_REGS], int lp, int32_t slot0) {
        AccT acc0 = make_zero_acc(), acc1 = make_zero_acc();
        if constexpr (R_HEADS == 8) {
            accum_half8(d, acc0, acc1, 0);
        } else {
            accum_half8(d, acc0, acc1, 0);
            accum_half8(d + 8, acc0, acc1, 4);
        }
        float v0, v1;
        if constexpr (ACT_MODE == 0) {
            __half2 s01 = __halves2half2(
                __hadd(__low2half(acc0), __high2half(acc0)),
                __hadd(__low2half(acc1), __high2half(acc1))
            );
            float2 fv = __half22float2(s01);
            v0 = fv.x * w_scale;
            v1 = fv.y * w_scale;
        } else if constexpr (ACT_MODE == 1) {
            v0 = acc0;
            v1 = acc1;
        } else {
            v0 = acc0 * w_scale;
            v1 = acc1 * w_scale;
        }
        int tok_base = lp * 64 + warp_in_wg * 16;
        int q_pos = meta.first_q_pos + ((Q_PER_REQ == 1) ? 0 : t);
        if (tok_base + g > q_pos) v0 = -INFINITY;
        if (tok_base + g + 8 > q_pos) v1 = -INFINITY;
        v0 = fmaxf(v0, __shfl_xor_sync(0xffffffffu, v0, 1));
        v0 = fmaxf(v0, __shfl_xor_sync(0xffffffffu, v0, 2));
        v1 = fmaxf(v1, __shfl_xor_sync(0xffffffffu, v1, 1));
        v1 = fmaxf(v1, __shfl_xor_sync(0xffffffffu, v1, 2));
        store_warp16_v3_f2<false, USE_K_SCALE, CM_MODE_EFF, KS_POW>(
            v0, v1, slot0, IK_SCALES,
            meta.sc_row, meta.sm_row, meta.cm_row, CHUNK_STRIDE,
            lp, warp_in_wg, g, t,
            SINK_TOKENS, meta.local_thresh, meta.tl, SCORE_STRIDE, SAMPLE_STRIDE
        );
    };

    int p = p_start;
    while (p < p_end) {
        int b = find_req_for_page(PAGE_PREFIX, BS, p);
        int req_p0 = PAGE_PREFIX[b];
        int req_p1 = PAGE_PREFIX[b + 1];
        int b_end = min(p_end, req_p1);
        if (b != cur_b) load_req(b);

        int lp = (p - req_p0) + wg_id;
        int lp_end = b_end - req_p0;
        int i_lo = meta.interior_lo;
        int i_hi = meta.interior_hi;

        if constexpr (MODE == 0) {
            while (lp < lp_end && lp < i_lo) {
                uint32_t k0, k1, d[N_REGS]; int32_t s0;
                issue_k_16_safe(lp, k0, k1, s0);
                issue_wgmma_16(d, k0, k1);
                wgmma_wait<0>();
                run_epilogue_slow(d, lp, s0);
                lp += 2;
            }
            int fast_end = min(lp_end, i_hi);
            if (pt_row != nullptr && lp < fast_end) {
                if constexpr (OVERLAP && R_HEADS == 16) {
                    // Split-N m64n32k32 ping-pong for D=16 R=16: 16 accum regs -> 4 CTAs/SM + TC/epilogue overlap!
                    const AccT zero2 = make_zero_acc();
                    uint32_t k0_0, k1_0, k0_1 = 0, k1_1 = 0;
                    int32_t s0_0 = 0, s0_1 = 0;
                    issue_k_16_fast(lp, k0_0, k1_0, s0_0);
                    if (lp + 2 < fast_end) issue_k_16_fast(lp + 2, k0_1, k1_1, s0_1);

                    uint32_t d0[8], d1[8];
                    issue_wgmma_16_n32(d0, k0_0, k1_0, desc_b);
                    issue_wgmma_16_n32(d1, k0_0, k1_0, desc_b1);
                    wgmma_wait<1>();
                    wgmma_reg_barrier8(d0);
                    AccT acc0 = zero2, acc1 = zero2;
                    accum_half8(d0, acc0, acc1, 0);
                    int lp_cur = lp;
                    int32_t s_cur = s0_0;
                    lp += 2;

                    while (lp + 2 < fast_end) {
                        wgmma_wait<0>();
                        wgmma_reg_barrier8(d1);
                        wgmma_src_barrier2(k0_0, k1_0);
                        int32_t s0_new = 0;
                        issue_k_16_fast(lp + 2, k0_0, k1_0, s0_new);
                        issue_wgmma_16_n32(d0, k0_1, k1_1, desc_b);
                        accum_half8(d1, acc0, acc1, 4);
                        finish_epilogue_fast_acc(acc0, acc1, lp_cur, s_cur);
                        issue_wgmma_16_n32(d1, k0_1, k1_1, desc_b1);
                        wgmma_wait<1>();
                        wgmma_reg_barrier8(d0);
                        acc0 = zero2; acc1 = zero2;
                        accum_half8(d0, acc0, acc1, 0);

                        wgmma_wait<0>();
                        wgmma_reg_barrier8(d1);
                        wgmma_src_barrier2(k0_1, k1_1);
                        int32_t s1_new = 0;
                        if (lp + 4 < fast_end) issue_k_16_fast(lp + 4, k0_1, k1_1, s1_new);
                        issue_wgmma_16_n32(d0, k0_0, k1_0, desc_b);
                        accum_half8(d1, acc0, acc1, 4);
                        finish_epilogue_fast_acc(acc0, acc1, lp, s0_1);
                        issue_wgmma_16_n32(d1, k0_0, k1_0, desc_b1);
                        wgmma_wait<1>();
                        wgmma_reg_barrier8(d0);
                        acc0 = zero2; acc1 = zero2;
                        accum_half8(d0, acc0, acc1, 0);

                        if constexpr (USE_K_SCALE) { s_cur = s0_new; s0_1 = s1_new; }
                        lp_cur = lp + 2;
                        lp += 4;
                    }
                    if (lp < fast_end) {
                        wgmma_wait<0>();
                        wgmma_reg_barrier8(d1);
                        issue_wgmma_16_n32(d0, k0_1, k1_1, desc_b);
                        accum_half8(d1, acc0, acc1, 4);
                        finish_epilogue_fast_acc(acc0, acc1, lp_cur, s_cur);
                        issue_wgmma_16_n32(d1, k0_1, k1_1, desc_b1);
                        wgmma_wait<1>();
                        wgmma_reg_barrier8(d0);
                        acc0 = zero2; acc1 = zero2;
                        accum_half8(d0, acc0, acc1, 0);
                        wgmma_wait<0>();
                        wgmma_reg_barrier8(d1);
                        accum_half8(d1, acc0, acc1, 4);
                        finish_epilogue_fast_acc(acc0, acc1, lp, s0_1);
                        lp += 2;
                    } else {
                        wgmma_wait<0>();
                        wgmma_reg_barrier8(d1);
                        accum_half8(d1, acc0, acc1, 4);
                        finish_epilogue_fast_acc(acc0, acc1, lp_cur, s_cur);
                    }
                } else if constexpr (OVERLAP) {
                    uint32_t k0_0, k1_0, k0_1 = 0, k1_1 = 0;
                    int32_t s0_0 = 0, s0_1 = 0;
                    issue_k_16_fast(lp, k0_0, k1_0, s0_0);
                    if (lp + 2 < fast_end) issue_k_16_fast(lp + 2, k0_1, k1_1, s0_1);

                    uint32_t d0[N_REGS], d1[N_REGS];
                    issue_wgmma_16(d0, k0_0, k1_0);
                    int lp_cur = lp;
                    int32_t s_cur = s0_0;
                    lp += 2;

                    while (lp + 2 < fast_end) {
                        // Launch d1 (reads k_1), wait for d0 -> d0 and k_0 are now 100% hazard-free!
                        issue_wgmma_16(d1, k0_1, k1_1);
                        wgmma_wait<1>();
                        wgmma_reg_barrier8(d0);
                        wgmma_src_barrier2(k0_0, k1_0);
                        int32_t s_next = s0_1;
                        int32_t s0_new = 0;
                        issue_k_16_fast(lp + 2, k0_0, k1_0, s0_new);
                        run_epilogue_fast(d0, lp_cur, s_cur);

                        // Launch d0 (reads new k_0), wait for d1 -> d1 and k_1 are now 100% hazard-free!
                        issue_wgmma_16(d0, k0_0, k1_0);
                        wgmma_wait<1>();
                        wgmma_reg_barrier8(d1);
                        wgmma_src_barrier2(k0_1, k1_1);
                        int32_t s1_new = 0;
                        if (lp + 4 < fast_end) issue_k_16_fast(lp + 4, k0_1, k1_1, s1_new);
                        run_epilogue_fast(d1, lp, s_next);

                        if constexpr (USE_K_SCALE) { s_cur = s0_new; s0_1 = s1_new; }
                        lp_cur = lp + 2;
                        lp += 4;
                    }
                    if (lp < fast_end) {
                        issue_wgmma_16(d1, k0_1, k1_1);
                        wgmma_wait<1>();
                        wgmma_reg_barrier8(d0);
                        wgmma_src_barrier2(k0_0, k1_0);
                        run_epilogue_fast(d0, lp_cur, s_cur);
                        wgmma_wait<0>();
                        wgmma_reg_barrier8(d1);
                        wgmma_src_barrier2(k0_1, k1_1);
                        run_epilogue_fast(d1, lp, s0_1);
                        lp += 2;
                    } else {
                        wgmma_wait<0>();
                        wgmma_reg_barrier8(d0);
                        wgmma_src_barrier2(k0_0, k1_0);
                        run_epilogue_fast(d0, lp_cur, s_cur);
                    }
                } else {
                    uint32_t k0_0, k1_0, k0_1 = 0, k1_1 = 0; int32_t s0_0 = 0, s0_1 = 0;
                    issue_k_16_fast(lp, k0_0, k1_0, s0_0);
                    if (lp + 2 < fast_end) issue_k_16_fast(lp + 2, k0_1, k1_1, s0_1);
                    while (lp + 4 < fast_end) {
                        uint32_t k0_2, k1_2, d[N_REGS]; int32_t s0_2 = 0;
                        issue_k_16_fast(lp + 4, k0_2, k1_2, s0_2);
                        issue_wgmma_16(d, k0_0, k1_0);
                        wgmma_wait<0>();
                        run_epilogue_fast(d, lp, s0_0);
                        k0_0 = k0_1; k1_0 = k1_1; k0_1 = k0_2; k1_1 = k1_2;
                        if constexpr (USE_K_SCALE) { s0_0 = s0_1; s0_1 = s0_2; }
                        lp += 2;
                    }
                    while (lp < fast_end) {
                        uint32_t d[N_REGS];
                        issue_wgmma_16(d, k0_0, k1_0);
                        wgmma_wait<0>();
                        run_epilogue_fast(d, lp, s0_0);
                        k0_0 = k0_1; k1_0 = k1_1;
                        if constexpr (USE_K_SCALE) { s0_0 = s0_1; }
                        lp += 2;
                    }
                }
            }
            while (lp < lp_end) {
                uint32_t k0, k1, d[N_REGS]; int32_t s0;
                issue_k_16_safe(lp, k0, k1, s0);
                issue_wgmma_16(d, k0, k1);
                wgmma_wait<0>();
                run_epilogue_slow(d, lp, s0);
                lp += 2;
            }
        } else {
            // MODE == 1: D=32 FP8 (32 B/tok) via 2x ld.global.cs.v2.u32 + hazard-free ping-pong WGMMA!
            while (lp < lp_end && lp < i_lo) {
                uint32_t a0, a1, a2, a3, d[N_REGS]; int32_t s0;
                issue_k_32_safe(lp, a0, a1, a2, a3, s0);
                issue_wgmma_32(d, a0, a1, a2, a3);
                wgmma_wait<0>();
                run_epilogue_slow(d, lp, s0);
                lp += 2;
            }
            int fast_end = min(lp_end, i_hi);
            if (pt_row != nullptr && lp < fast_end) {
                if constexpr (OVERLAP && R_HEADS == 16) {
                    // Split-N m64n32k32 ping-pong for D=32 FP8 R=16:
                    // Only 16 accum regs (d0[8] + d1[8]) -> 4 CTAs/SM (1024t/SM) + full TC/epilogue overlap!
                    const AccT zero2 = make_zero_acc();
                    uint32_t a0_0, a1_0, a2_0, a3_0, a0_1 = 0, a1_1 = 0, a2_1 = 0, a3_1 = 0;
                    int32_t s0_0 = 0, s0_1 = 0;
                    issue_k_32_fast(lp, a0_0, a1_0, a2_0, a3_0, s0_0);
                    if (lp + 2 < fast_end) issue_k_32_fast(lp + 2, a0_1, a1_1, a2_1, a3_1, s0_1);

                    uint32_t d0[8], d1[8];
                    issue_wgmma_32_n32(d0, a0_0, a1_0, a2_0, a3_0, desc_b);
                    issue_wgmma_32_n32(d1, a0_0, a1_0, a2_0, a3_0, desc_b1);
                    wgmma_wait<1>();
                    wgmma_reg_barrier8(d0);
                    AccT acc0 = zero2, acc1 = zero2;
                    accum_half8(d0, acc0, acc1, 0);
                    int lp_cur = lp;
                    int32_t s_cur = s0_0;
                    lp += 2;

                    while (lp + 2 < fast_end) {
                        wgmma_wait<0>();
                        wgmma_reg_barrier8(d1);
                        wgmma_src_barrier4(a0_0, a1_0, a2_0, a3_0);
                        int32_t s0_new = 0;
                        issue_k_32_fast(lp + 2, a0_0, a1_0, a2_0, a3_0, s0_new);
                        issue_wgmma_32_n32(d0, a0_1, a1_1, a2_1, a3_1, desc_b);
                        accum_half8(d1, acc0, acc1, 4);
                        finish_epilogue_fast_acc(acc0, acc1, lp_cur, s_cur);
                        issue_wgmma_32_n32(d1, a0_1, a1_1, a2_1, a3_1, desc_b1);
                        wgmma_wait<1>();
                        wgmma_reg_barrier8(d0);
                        acc0 = zero2; acc1 = zero2;
                        accum_half8(d0, acc0, acc1, 0);

                        wgmma_wait<0>();
                        wgmma_reg_barrier8(d1);
                        wgmma_src_barrier4(a0_1, a1_1, a2_1, a3_1);
                        int32_t s1_new = 0;
                        if (lp + 4 < fast_end) issue_k_32_fast(lp + 4, a0_1, a1_1, a2_1, a3_1, s1_new);
                        issue_wgmma_32_n32(d0, a0_0, a1_0, a2_0, a3_0, desc_b);
                        accum_half8(d1, acc0, acc1, 4);
                        finish_epilogue_fast_acc(acc0, acc1, lp, s0_1);
                        issue_wgmma_32_n32(d1, a0_0, a1_0, a2_0, a3_0, desc_b1);
                        wgmma_wait<1>();
                        wgmma_reg_barrier8(d0);
                        acc0 = zero2; acc1 = zero2;
                        accum_half8(d0, acc0, acc1, 0);

                        if constexpr (USE_K_SCALE) { s_cur = s0_new; s0_1 = s1_new; }
                        lp_cur = lp + 2;
                        lp += 4;
                    }
                    if (lp < fast_end) {
                        wgmma_wait<0>();
                        wgmma_reg_barrier8(d1);
                        issue_wgmma_32_n32(d0, a0_1, a1_1, a2_1, a3_1, desc_b);
                        accum_half8(d1, acc0, acc1, 4);
                        finish_epilogue_fast_acc(acc0, acc1, lp_cur, s_cur);
                        issue_wgmma_32_n32(d1, a0_1, a1_1, a2_1, a3_1, desc_b1);
                        wgmma_wait<1>();
                        wgmma_reg_barrier8(d0);
                        acc0 = zero2; acc1 = zero2;
                        accum_half8(d0, acc0, acc1, 0);
                        wgmma_wait<0>();
                        wgmma_reg_barrier8(d1);
                        accum_half8(d1, acc0, acc1, 4);
                        finish_epilogue_fast_acc(acc0, acc1, lp, s0_1);
                        lp += 2;
                    } else {
                        wgmma_wait<0>();
                        wgmma_reg_barrier8(d1);
                        accum_half8(d1, acc0, acc1, 4);
                        finish_epilogue_fast_acc(acc0, acc1, lp_cur, s_cur);
                    }
                } else if constexpr (OVERLAP) {
                    uint32_t a0_0, a1_0, a2_0, a3_0, a0_1 = 0, a1_1 = 0, a2_1 = 0, a3_1 = 0;
                    int32_t s0_0 = 0, s0_1 = 0;
                    issue_k_32_fast(lp, a0_0, a1_0, a2_0, a3_0, s0_0);
                    if (lp + 2 < fast_end) issue_k_32_fast(lp + 2, a0_1, a1_1, a2_1, a3_1, s0_1);

                    uint32_t d0[N_REGS], d1[N_REGS];
                    issue_wgmma_32(d0, a0_0, a1_0, a2_0, a3_0);
                    int lp_cur = lp;
                    int32_t s_cur = s0_0;
                    lp += 2;

                    while (lp + 2 < fast_end) {
                        // Launch d1 (reads a_1), wait for d0 -> d0 and a_0 are now 100% hazard-free!
                        issue_wgmma_32(d1, a0_1, a1_1, a2_1, a3_1);
                        wgmma_wait<1>();
                        wgmma_reg_barrier8(d0);
                        wgmma_src_barrier4(a0_0, a1_0, a2_0, a3_0);
                        int32_t s_next = s0_1;
                        int32_t s0_new = 0;
                        issue_k_32_fast(lp + 2, a0_0, a1_0, a2_0, a3_0, s0_new);
                        run_epilogue_fast(d0, lp_cur, s_cur);

                        // Launch d0 (reads new a_0), wait for d1 -> d1 and a_1 are now 100% hazard-free!
                        issue_wgmma_32(d0, a0_0, a1_0, a2_0, a3_0);
                        wgmma_wait<1>();
                        wgmma_reg_barrier8(d1);
                        wgmma_src_barrier4(a0_1, a1_1, a2_1, a3_1);
                        int32_t s1_new = 0;
                        if (lp + 4 < fast_end) issue_k_32_fast(lp + 4, a0_1, a1_1, a2_1, a3_1, s1_new);
                        run_epilogue_fast(d1, lp, s_next);

                        if constexpr (USE_K_SCALE) { s_cur = s0_new; s0_1 = s1_new; }
                        lp_cur = lp + 2;
                        lp += 4;
                    }
                    if (lp < fast_end) {
                        issue_wgmma_32(d1, a0_1, a1_1, a2_1, a3_1);
                        wgmma_wait<1>();
                        wgmma_reg_barrier8(d0);
                        wgmma_src_barrier4(a0_0, a1_0, a2_0, a3_0);
                        run_epilogue_fast(d0, lp_cur, s_cur);
                        wgmma_wait<0>();
                        wgmma_reg_barrier8(d1);
                        wgmma_src_barrier4(a0_1, a1_1, a2_1, a3_1);
                        run_epilogue_fast(d1, lp, s0_1);
                        lp += 2;
                    } else {
                        wgmma_wait<0>();
                        wgmma_reg_barrier8(d0);
                        wgmma_src_barrier4(a0_0, a1_0, a2_0, a3_0);
                        run_epilogue_fast(d0, lp_cur, s_cur);
                    }
                } else {
                    uint32_t a0_0, a1_0, a2_0, a3_0, a0_1 = 0, a1_1 = 0, a2_1 = 0, a3_1 = 0;
                    int32_t s0_0 = 0, s0_1 = 0;
                    issue_k_32_fast(lp, a0_0, a1_0, a2_0, a3_0, s0_0);
                    if (lp + 2 < fast_end) issue_k_32_fast(lp + 2, a0_1, a1_1, a2_1, a3_1, s0_1);
                    while (lp + 4 < fast_end) {
                        uint32_t a0_2, a1_2, a2_2, a3_2, d[N_REGS]; int32_t s0_2 = 0;
                        issue_k_32_fast(lp + 4, a0_2, a1_2, a2_2, a3_2, s0_2);
                        issue_wgmma_32(d, a0_0, a1_0, a2_0, a3_0);
                        wgmma_wait<0>();
                        run_epilogue_fast(d, lp, s0_0);
                        a0_0 = a0_1; a1_0 = a1_1; a2_0 = a2_1; a3_0 = a3_1;
                        a0_1 = a0_2; a1_1 = a1_2; a2_1 = a2_2; a3_1 = a3_2;
                        if constexpr (USE_K_SCALE) { s0_0 = s0_1; s0_1 = s0_2; }
                        lp += 2;
                    }
                    while (lp < fast_end) {
                        uint32_t d[N_REGS];
                        issue_wgmma_32(d, a0_0, a1_0, a2_0, a3_0);
                        wgmma_wait<0>();
                        run_epilogue_fast(d, lp, s0_0);
                        a0_0 = a0_1; a1_0 = a1_1; a2_0 = a2_1; a3_0 = a3_1;
                        if constexpr (USE_K_SCALE) { s0_0 = s0_1; }
                        lp += 2;
                    }
                }
            }
            while (lp < lp_end) {
                uint32_t a0, a1, a2, a3, d[N_REGS]; int32_t s0;
                issue_k_32_safe(lp, a0, a1, a2, a3, s0);
                issue_wgmma_32(d, a0, a1, a2, a3);
                wgmma_wait<0>();
                run_epilogue_slow(d, lp, s0);
                lp += 2;
            }
        }
        p = b_end;
    }
}

// ============================================================================
// KERNEL 2: PRODUCTION v3 ZERO-SMEM-K D=32 INT4 FP16-WGMMA_RS (ReLU & LSE!)
//   16 B/tok Marlin packed words -> 2x ld.global.cs.u32 -> 2x FP16 WGMMA_RS
// ============================================================================
template<int R_HEADS, bool USE_K_SCALE, bool ACT_LSE>
__global__ void __launch_bounds__(256, (R_HEADS == 16 || ACT_LSE) ? 3 : 4)
wgmma_v3_d32_int4_kernel(
    const __half* __restrict__ Q_H,          // [BS, Q_PER_REQ, R_HEADS, 32]
    const float* __restrict__ W_F32,         // [BS, Q_PER_REQ, R_HEADS]
    const uint8_t* __restrict__ IK_POOL,     // [NUM_SLOTS, 16] (Marlin packed INT4)
    const float* __restrict__ IK_SCALES,     // [NUM_SLOTS] (only if USE_K_SCALE)
    const int32_t* __restrict__ REQ_POOL_IDX,// [BS]
    const int32_t* __restrict__ TOTAL_LENS,  // [BS]
    const int32_t* __restrict__ PAGE_PREFIX, // [BS + 1]
    const int32_t* __restrict__ REQ_TO_TOKEN,// [MAX_REQS, RTT_STRIDE]
    const int32_t* __restrict__ PAGE_TABLE,  // [BS, PT_STRIDE] (nullable)
    __nv_bfloat16* __restrict__ SC_OUT,      // [BS, SCORE_STRIDE]
    float* __restrict__ SM_F32,              // [BS, SAMPLE_STRIDE] (nullable)
    float* __restrict__ CM_OUT,              // [BS, CHUNK_STRIDE] (nullable, G=16)
    int BS, int Q_PER_REQ, int R_ACT, int RTT_STRIDE, int PT_STRIDE,
    int SCORE_STRIDE, int SAMPLE_STRIDE, int CHUNK_STRIDE,
    int SINK_TOKENS, int LOCAL_WINDOW,
    int SLICE_ID, int NUM_SLICES
) {
    constexpr int N_CM = (R_HEADS == 8) ? 4 : 8;
    constexpr int N_REGS = (R_HEADS == 8) ? 8 : 16;

    const int total_pages = PAGE_PREFIX[BS];
    if (total_pages <= 0) return;

    const int slice_lo = (int)(((int64_t)total_pages * SLICE_ID) / NUM_SLICES);
    const int slice_hi = (int)(((int64_t)total_pages * (SLICE_ID + 1)) / NUM_SLICES);
    const int slice_pages = slice_hi - slice_lo;
    if (slice_pages <= 0) return;

    const int n_ctas = gridDim.x;
    const int p_start = slice_lo + (int)(((int64_t)blockIdx.x * slice_pages) / n_ctas);
    const int p_end   = slice_lo + (int)(((int64_t)(blockIdx.x + 1) * slice_pages) / n_ctas);
    if (p_start >= p_end) return;

    const int tid = threadIdx.x;
    const int wg_id = tid >> 7;
    const int warp_in_wg = (tid >> 5) & 3;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    alignas(128) __shared__ __half smem_q[2][N_CM][2][8][8];
    __shared__ WgmmaReqMeta meta;

    const uint64_t desc_b0 = make_wgmma_desc(cvt_smem_ptr(&smem_q[0][0][0][0][0]), 128, 256, 0);
    const uint64_t desc_b1 = make_wgmma_desc(cvt_smem_ptr(&smem_q[1][0][0][0][0]), 128, 256, 0);

    int cur_b = -1;
    __half2 reg_w2[R_HEADS / 2];
    float2 reg_wf2[ACT_LSE ? (R_HEADS / 2) : 1];
    float w_scale = 1.0f;
    const int32_t* pt_row = nullptr;

    auto load_req = [&](int b) {
        __syncthreads();
        const __half* q_req = Q_H + (int64_t)b * Q_PER_REQ * R_HEADS * 32;
        const float*  w_req = W_F32 + (int64_t)b * Q_PER_REQ * R_HEADS;
        for (int idx = tid; idx < 4 * R_HEADS * 32; idx += 256) {
            int col = idx >> 5;
            int d_idx = idx & 31;
            int sl = d_idx >> 4;
            int k_in = d_idx & 15;
            int n_cm = col >> 3;
            int r_in_8 = col & 7;
            int k_cm = k_in >> 3;
            int k_in_8 = k_in & 7;
            int qi = r_in_8 >> 1;
            int qi_src = (Q_PER_REQ == 1) ? 0 : qi;
            int rh = n_cm * 2 + (r_in_8 & 1);
            int d_src = k_cm * 16 + (k_in_8 >> 1) * 4 + sl * 2 + (k_in_8 & 1);
            smem_q[sl][n_cm][k_cm][r_in_8][k_in_8] = q_req[((qi_src * R_HEADS) + rh) * 32 + d_src];
        }
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        if (tid < 32) {
            float wm = 0.0f;
            if constexpr (!ACT_LSE) {
                for (int i = tid; i < Q_PER_REQ * R_HEADS; i += 32) wm = fmaxf(wm, fabsf(w_req[i]));
                for (int off = 16; off > 0; off >>= 1) wm = fmaxf(wm, __shfl_xor_sync(0xffffffffu, wm, off));
            }
            if (tid == 0) {
                meta.w_scale = (wm > 0.0f) ? wm : 1.0f;
                int rpi = REQ_POOL_IDX[b];
                meta.rtt_row = REQ_TO_TOKEN + (int64_t)rpi * RTT_STRIDE;
                meta.sc_row = SC_OUT + (int64_t)b * SCORE_STRIDE;
                meta.sm_row = (SM_F32 != nullptr && SAMPLE_STRIDE > 0) ? (SM_F32 + (int64_t)b * SAMPLE_STRIDE) : nullptr;
                meta.cm_row = (CM_OUT != nullptr && CHUNK_STRIDE > 0) ? (CM_OUT + (int64_t)b * CHUNK_STRIDE) : nullptr;
                int tl_v = TOTAL_LENS[b];
                int fq = tl_v - Q_PER_REQ;
                int lt = fq - LOCAL_WINDOW;
                meta.tl = tl_v;
                meta.first_q_pos = fq;
                meta.local_thresh = lt;
                meta.interior_lo = (SINK_TOKENS + 63) >> 6;
                int max_itok = min(lt + 1, min(tl_v, SCORE_STRIDE));
                int ihi = (max_itok > 0) ? (max_itok >> 6) : 0;
                if (SM_F32 != nullptr && SAMPLE_STRIDE > 0) {
                    int sm_pages = (SAMPLE_STRIDE >> 3) * 2;
                    if (ihi > sm_pages) ihi = sm_pages;
                }
                if (CM_OUT != nullptr && CHUNK_STRIDE > 0) {
                    int cm_pages = CHUNK_STRIDE >> 2;
                    if (ihi > cm_pages) ihi = cm_pages;
                }
                meta.interior_hi = ihi;
            }
        }
        __syncthreads();
        if constexpr (!ACT_LSE) {
            constexpr float W_HEADROOM = (R_HEADS == 8) ? 8.0f : 16.0f;
            w_scale = meta.w_scale * W_HEADROOM;
            float inv_ws = 1.0f / w_scale;
            int qi_src = (Q_PER_REQ == 1) ? 0 : t;
            #pragma unroll
            for (int nc = 0; nc < R_HEADS / 2; ++nc) {
                reg_w2[nc] = __float22half2_rn(make_float2(
                    w_req[qi_src * R_HEADS + 2 * nc + 0] * inv_ws,
                    w_req[qi_src * R_HEADS + 2 * nc + 1] * inv_ws
                ));
            }
        } else {
            constexpr float INV_LN2 = 1.4426950408889634f;
            int qi_src = (Q_PER_REQ == 1) ? 0 : t;
            #pragma unroll
            for (int nc = 0; nc < R_HEADS / 2; ++nc) {
                reg_wf2[nc] = make_float2(
                    w_req[qi_src * R_HEADS + 2 * nc + 0] * INV_LN2,
                    w_req[qi_src * R_HEADS + 2 * nc + 1] * INV_LN2
                );
            }
        }
        pt_row = (PAGE_TABLE != nullptr) ? (PAGE_TABLE + (int64_t)b * PT_STRIDE) : nullptr;
        cur_b = b;
    };

    const uint8_t* const ik_base = IK_POOL + ((int64_t)(warp_in_wg * 16 + g) * 16 + t * 4);
    auto issue_k_16_safe = [&](int lp, uint32_t &k0, uint32_t &k1, int32_t &s0_out) {
        int32_t s0 = (pt_row != nullptr) ? pt_row[lp] : meta.rtt_row[(int64_t)lp * 64];
        s0_out = s0;
        if (s0 >= 0) {
            const uint8_t* kb = ik_base + (int64_t)s0 * 16;
            ld_cs_u32(k0, kb);
            ld_cs_u32(k1, kb + 128);
        } else { k0 = 0u; k1 = 0u; }
    };
    auto issue_k_16_fast = [&](int lp, uint32_t &k0, uint32_t &k1, int32_t &s0_out) {
        int32_t s0 = pt_row[lp];
        if constexpr (USE_K_SCALE) s0_out = s0;
        const uint8_t* kb = ik_base + (int64_t)s0 * 16;
        ld_cs_u32(k0, kb);
        ld_cs_u32(k1, kb + 128);
    };

    auto issue_wgmma_16 = [&](uint32_t d[N_REGS], uint32_t k0, uint32_t k1,
                              uint32_t a[4], uint32_t c[4]) {
        unpack_int4_pair_to_f16_slices(k0, k1, a[0], a[1], a[2], a[3], c[0], c[1], c[2], c[3]);
        wgmma_fence();
        if constexpr (R_HEADS == 8) {
            wgmma_m64n32k16_rs_f16<0>(d, a[0], a[1], a[2], a[3], desc_b0);
            wgmma_m64n32k16_rs_f16<1>(d, c[0], c[1], c[2], c[3], desc_b1);
        } else {
            wgmma_m64n64k16_rs_f16<0>(d, a[0], a[1], a[2], a[3], desc_b0);
            wgmma_m64n64k16_rs_f16<1>(d, c[0], c[1], c[2], c[3], desc_b1);
        }
        wgmma_commit();
    };

    auto run_epilogue_fast = [&](const uint32_t d[N_REGS], int lp, int32_t slot0) {
        if constexpr (!ACT_LSE) {
            const __half2 zero2 = __float2half2_rn(0.0f);
            __half2 acc0 = zero2, acc1 = zero2;
            #pragma unroll
            for (int nc = 0; nc < R_HEADS / 2; ++nc) {
                acc0 = __hfma2(__hmax2(*reinterpret_cast<const __half2*>(&d[2 * nc + 0]), zero2), reg_w2[nc], acc0);
                acc1 = __hfma2(__hmax2(*reinterpret_cast<const __half2*>(&d[2 * nc + 1]), zero2), reg_w2[nc], acc1);
            }
            __half2 s01 = __halves2half2(
                __hadd(__low2half(acc0), __high2half(acc0)),
                __hadd(__low2half(acc1), __high2half(acc1))
            );
            s01 = __hmax2(s01, __shfl_xor_sync(0xffffffffu, s01, 1));
            s01 = __hmax2(s01, __shfl_xor_sync(0xffffffffu, s01, 2));
            float2 fv = __half22float2(s01);
            store_warp16_v3_f2<true, USE_K_SCALE>(
                fv.x * w_scale, fv.y * w_scale, slot0, IK_SCALES,
                meta.sc_row, meta.sm_row, meta.cm_row, CHUNK_STRIDE,
                lp, warp_in_wg, g, t, 0, 0, 0, 0, 0
            );
        } else {
            constexpr float LN2 = 0.6931471805599453f;
            float ksc0 = 1.0f, ksc1 = 1.0f;
            if constexpr (USE_K_SCALE) {
                int64_t sb = (int64_t)slot0 + warp_in_wg * 16;
                ksc0 = IK_SCALES[sb + g];
                ksc1 = IK_SCALES[sb + g + 8];
            }
            float u0[R_HEADS], u1[R_HEADS];
            float m0 = -INFINITY, m1 = -INFINITY;
            #pragma unroll
            for (int nc = 0; nc < R_HEADS / 2; ++nc) {
                float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&d[2 * nc + 0]));
                float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&d[2 * nc + 1]));
                float2 wf = reg_wf2[nc];
                int r0 = 2 * nc + 0, r1 = 2 * nc + 1;
                u0[r0] = (r0 < R_ACT) ? (f0.x * ksc0 * wf.x) : -INFINITY;
                u0[r1] = (r1 < R_ACT) ? (f0.y * ksc0 * wf.y) : -INFINITY;
                u1[r0] = (r0 < R_ACT) ? (f1.x * ksc1 * wf.x) : -INFINITY;
                u1[r1] = (r1 < R_ACT) ? (f1.y * ksc1 * wf.y) : -INFINITY;
                m0 = fmaxf(m0, fmaxf(u0[r0], u0[r1]));
                m1 = fmaxf(m1, fmaxf(u1[r0], u1[r1]));
            }
            const __half2 neg32 = __float2half2_rn(-32.0f);
            __half2 sum01 = __float2half2_rn(0.0f);
            #pragma unroll
            for (int r = 0; r < R_HEADS; ++r) {
                if (r < R_ACT) {
                    __half2 x = __hmax2(__float22half2_rn(make_float2(u0[r] - m0, u1[r] - m1)), neg32);
                    uint32_t xi = *reinterpret_cast<const uint32_t*>(&x), xo;
                    asm("ex2.approx.f16x2 %0, %1;" : "=r"(xo) : "r"(xi));
                    sum01 = __hadd2(sum01, *reinterpret_cast<const __half2*>(&xo));
                }
            }
            float l0 = (m0 + __log2f(fmaxf(__half2float(__low2half(sum01)), 1e-30f))) * LN2;
            float l1 = (m1 + __log2f(fmaxf(__half2float(__high2half(sum01)), 1e-30f))) * LN2;
            l0 = fmaxf(l0, __shfl_xor_sync(0xffffffffu, l0, 1));
            l0 = fmaxf(l0, __shfl_xor_sync(0xffffffffu, l0, 2));
            l1 = fmaxf(l1, __shfl_xor_sync(0xffffffffu, l1, 1));
            l1 = fmaxf(l1, __shfl_xor_sync(0xffffffffu, l1, 2));
            store_warp16_v3_f2<true, false>(
                l0, l1, slot0, nullptr, meta.sc_row, meta.sm_row, meta.cm_row, CHUNK_STRIDE,
                lp, warp_in_wg, g, t, 0, 0, 0, 0, 0
            );
        }
    };

    auto run_epilogue_slow = [&](const uint32_t d[N_REGS], int lp, int32_t slot0) {
        if constexpr (!ACT_LSE) {
            const __half2 zero2 = __float2half2_rn(0.0f);
            __half2 acc0 = zero2, acc1 = zero2;
            #pragma unroll
            for (int nc = 0; nc < R_HEADS / 2; ++nc) {
                acc0 = __hfma2(__hmax2(*reinterpret_cast<const __half2*>(&d[2 * nc + 0]), zero2), reg_w2[nc], acc0);
                acc1 = __hfma2(__hmax2(*reinterpret_cast<const __half2*>(&d[2 * nc + 1]), zero2), reg_w2[nc], acc1);
            }
            __half2 s01 = __halves2half2(
                __hadd(__low2half(acc0), __high2half(acc0)),
                __hadd(__low2half(acc1), __high2half(acc1))
            );
            float2 fv = __half22float2(s01);
            float v0 = fv.x * w_scale;
            float v1 = fv.y * w_scale;
            int tok_base = lp * 64 + warp_in_wg * 16;
            int q_pos = meta.first_q_pos + ((Q_PER_REQ == 1) ? 0 : t);
            if (tok_base + g > q_pos) v0 = -INFINITY;
            if (tok_base + g + 8 > q_pos) v1 = -INFINITY;
            v0 = fmaxf(v0, __shfl_xor_sync(0xffffffffu, v0, 1));
            v0 = fmaxf(v0, __shfl_xor_sync(0xffffffffu, v0, 2));
            v1 = fmaxf(v1, __shfl_xor_sync(0xffffffffu, v1, 1));
            v1 = fmaxf(v1, __shfl_xor_sync(0xffffffffu, v1, 2));
            store_warp16_v3_f2<false, USE_K_SCALE>(
                v0, v1, slot0, IK_SCALES, meta.sc_row, meta.sm_row, meta.cm_row, CHUNK_STRIDE,
                lp, warp_in_wg, g, t,
                SINK_TOKENS, meta.local_thresh, meta.tl, SCORE_STRIDE, SAMPLE_STRIDE
            );
        } else {
            constexpr float LN2 = 0.6931471805599453f;
            float ksc0 = 1.0f, ksc1 = 1.0f;
            if constexpr (USE_K_SCALE) {
                if (slot0 >= 0) {
                    int64_t sb = (int64_t)slot0 + warp_in_wg * 16;
                    int tok_base = lp * 64 + warp_in_wg * 16;
                    if ((tok_base + g) < meta.tl) ksc0 = IK_SCALES[sb + g];
                    if ((tok_base + g + 8) < meta.tl) ksc1 = IK_SCALES[sb + g + 8];
                }
            }
            float u0[R_HEADS], u1[R_HEADS];
            float m0 = -INFINITY, m1 = -INFINITY;
            #pragma unroll
            for (int nc = 0; nc < R_HEADS / 2; ++nc) {
                float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&d[2 * nc + 0]));
                float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&d[2 * nc + 1]));
                float2 wf = reg_wf2[nc];
                int r0 = 2 * nc + 0, r1 = 2 * nc + 1;
                u0[r0] = (r0 < R_ACT) ? (f0.x * ksc0 * wf.x) : -INFINITY;
                u0[r1] = (r1 < R_ACT) ? (f0.y * ksc0 * wf.y) : -INFINITY;
                u1[r0] = (r0 < R_ACT) ? (f1.x * ksc1 * wf.x) : -INFINITY;
                u1[r1] = (r1 < R_ACT) ? (f1.y * ksc1 * wf.y) : -INFINITY;
                m0 = fmaxf(m0, fmaxf(u0[r0], u0[r1]));
                m1 = fmaxf(m1, fmaxf(u1[r0], u1[r1]));
            }
            const __half2 neg32 = __float2half2_rn(-32.0f);
            __half2 sum01 = __float2half2_rn(0.0f);
            #pragma unroll
            for (int r = 0; r < R_HEADS; ++r) {
                if (r < R_ACT) {
                    __half2 x = __hmax2(__float22half2_rn(make_float2(u0[r] - m0, u1[r] - m1)), neg32);
                    uint32_t xi = *reinterpret_cast<const uint32_t*>(&x), xo;
                    asm("ex2.approx.f16x2 %0, %1;" : "=r"(xo) : "r"(xi));
                    sum01 = __hadd2(sum01, *reinterpret_cast<const __half2*>(&xo));
                }
            }
            float l0 = (m0 + __log2f(fmaxf(__half2float(__low2half(sum01)), 1e-30f))) * LN2;
            float l1 = (m1 + __log2f(fmaxf(__half2float(__high2half(sum01)), 1e-30f))) * LN2;
            int tok_base = lp * 64 + warp_in_wg * 16;
            int q_pos = meta.first_q_pos + ((Q_PER_REQ == 1) ? 0 : t);
            if (tok_base + g > q_pos) l0 = -INFINITY;
            if (tok_base + g + 8 > q_pos) l1 = -INFINITY;
            l0 = fmaxf(l0, __shfl_xor_sync(0xffffffffu, l0, 1));
            l0 = fmaxf(l0, __shfl_xor_sync(0xffffffffu, l0, 2));
            l1 = fmaxf(l1, __shfl_xor_sync(0xffffffffu, l1, 1));
            l1 = fmaxf(l1, __shfl_xor_sync(0xffffffffu, l1, 2));
            store_warp16_v3_f2<false, false>(
                l0, l1, slot0, nullptr, meta.sc_row, meta.sm_row, meta.cm_row, CHUNK_STRIDE,
                lp, warp_in_wg, g, t,
                SINK_TOKENS, meta.local_thresh, meta.tl, SCORE_STRIDE, SAMPLE_STRIDE
            );
        }
    };

    int p = p_start;
    while (p < p_end) {
        int b = find_req_for_page(PAGE_PREFIX, BS, p);
        int req_p0 = PAGE_PREFIX[b];
        int req_p1 = PAGE_PREFIX[b + 1];
        int b_end = min(p_end, req_p1);
        if (b != cur_b) load_req(b);

        int lp = (p - req_p0) + wg_id;
        int lp_end = b_end - req_p0;
        int i_lo = meta.interior_lo;
        int i_hi = meta.interior_hi;

        while (lp < lp_end && lp < i_lo) {
            uint32_t k0, k1, d[N_REGS], a[4], c[4]; int32_t s0;
            issue_k_16_safe(lp, k0, k1, s0);
            issue_wgmma_16(d, k0, k1, a, c);
            wgmma_wait<0>();
            wgmma_src_barrier4(a[0], a[1], a[2], a[3]);
            wgmma_src_barrier4(c[0], c[1], c[2], c[3]);
            run_epilogue_slow(d, lp, s0);
            lp += 2;
        }
        int fast_end = min(lp_end, i_hi);
        if (pt_row != nullptr && lp < fast_end) {
            if constexpr (!ACT_LSE) {
                uint32_t k0_0, k1_0, k0_1 = 0, k1_1 = 0;
                int32_t s0_0 = 0, s0_1 = 0;
                issue_k_16_fast(lp, k0_0, k1_0, s0_0);
                if (lp + 2 < fast_end) issue_k_16_fast(lp + 2, k0_1, k1_1, s0_1);

                uint32_t d0[N_REGS], d1[N_REGS];
                uint32_t a0[4], c0[4], a1[4], c1[4];
                issue_wgmma_16(d0, k0_0, k1_0, a0, c0);
                int lp_cur = lp; int32_t s_cur = s0_0;
                lp += 2;
                while (lp + 2 < fast_end) {
                    // Launch d1 (reads a1/c1), wait for d0 -> a0/c0 and k_0 are hazard-free!
                    issue_wgmma_16(d1, k0_1, k1_1, a1, c1);
                    wgmma_wait<1>();
                    wgmma_src_barrier4(a0[0], a0[1], a0[2], a0[3]);
                    wgmma_src_barrier4(c0[0], c0[1], c0[2], c0[3]);
                    int32_t s_next = s0_1;
                    int32_t s0_new = 0;
                    issue_k_16_fast(lp + 2, k0_0, k1_0, s0_new);
                    run_epilogue_fast(d0, lp_cur, s_cur);

                    // Launch d0 (reads new a0/c0), wait for d1 -> a1/c1 and k_1 are hazard-free!
                    issue_wgmma_16(d0, k0_0, k1_0, a0, c0);
                    wgmma_wait<1>();
                    wgmma_src_barrier4(a1[0], a1[1], a1[2], a1[3]);
                    wgmma_src_barrier4(c1[0], c1[1], c1[2], c1[3]);
                    int32_t s1_new = 0;
                    if (lp + 4 < fast_end) issue_k_16_fast(lp + 4, k0_1, k1_1, s1_new);
                    run_epilogue_fast(d1, lp, s_next);

                    if constexpr (USE_K_SCALE) { s_cur = s0_new; s0_1 = s1_new; }
                    lp_cur = lp + 2;
                    lp += 4;
                }
                if (lp < fast_end) {
                    issue_wgmma_16(d1, k0_1, k1_1, a1, c1);
                    wgmma_wait<1>();
                    wgmma_src_barrier4(a0[0], a0[1], a0[2], a0[3]);
                    wgmma_src_barrier4(c0[0], c0[1], c0[2], c0[3]);
                    run_epilogue_fast(d0, lp_cur, s_cur);
                    wgmma_wait<0>();
                    wgmma_src_barrier4(a1[0], a1[1], a1[2], a1[3]);
                    wgmma_src_barrier4(c1[0], c1[1], c1[2], c1[3]);
                    run_epilogue_fast(d1, lp, s0_1);
                    lp += 2;
                } else {
                    wgmma_wait<0>();
                    wgmma_src_barrier4(a0[0], a0[1], a0[2], a0[3]);
                    wgmma_src_barrier4(c0[0], c0[1], c0[2], c0[3]);
                    run_epilogue_fast(d0, lp_cur, s_cur);
                }
            } else {
                uint32_t k0_0, k1_0, k0_1 = 0, k1_1 = 0; int32_t s0_0 = 0, s0_1 = 0;
                issue_k_16_fast(lp, k0_0, k1_0, s0_0);
                if (lp + 2 < fast_end) issue_k_16_fast(lp + 2, k0_1, k1_1, s0_1);
                while (lp + 4 < fast_end) {
                    uint32_t k0_2, k1_2, d[N_REGS], a[4], c[4]; int32_t s0_2 = 0;
                    issue_k_16_fast(lp + 4, k0_2, k1_2, s0_2);
                    issue_wgmma_16(d, k0_0, k1_0, a, c);
                    wgmma_wait<0>();
                    wgmma_src_barrier4(a[0], a[1], a[2], a[3]);
                    wgmma_src_barrier4(c[0], c[1], c[2], c[3]);
                    run_epilogue_fast(d, lp, s0_0);
                    k0_0 = k0_1; k1_0 = k1_1; k0_1 = k0_2; k1_1 = k1_2;
                    if constexpr (USE_K_SCALE) { s0_0 = s0_1; s0_1 = s0_2; }
                    lp += 2;
                }
                while (lp < fast_end) {
                    uint32_t d[N_REGS], a[4], c[4];
                    issue_wgmma_16(d, k0_0, k1_0, a, c);
                    wgmma_wait<0>();
                    wgmma_src_barrier4(a[0], a[1], a[2], a[3]);
                    wgmma_src_barrier4(c[0], c[1], c[2], c[3]);
                    run_epilogue_fast(d, lp, s0_0);
                    k0_0 = k0_1; k1_0 = k1_1;
                    if constexpr (USE_K_SCALE) { s0_0 = s0_1; }
                    lp += 2;
                }
            }
        }
        while (lp < lp_end) {
            uint32_t k0, k1, d[N_REGS], a[4], c[4]; int32_t s0;
            issue_k_16_safe(lp, k0, k1, s0);
            issue_wgmma_16(d, k0, k1, a, c);
            wgmma_wait<0>();
            wgmma_src_barrier4(a[0], a[1], a[2], a[3]);
            wgmma_src_barrier4(c[0], c[1], c[2], c[3]);
            run_epilogue_slow(d, lp, s0);
            lp += 2;
        }
        p = b_end;
    }
}

extern "C" {

int launch_build_compact_page_table(
    uint64_t req_pool_idx, uint64_t page_prefix, uint64_t req_to_token, uint64_t page_table,
    int bs, int rtt_stride, int pt_stride, int max_pages, int max_reqs, int rtt_cols, uint64_t stream_u64
) {
    if (bs <= 0 || max_pages <= 0) return 0;
    if (pt_stride <= 0) pt_stride = max_pages;
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream_u64);
    int gx = (max_pages + 255) / 256;
    if (gx > 16) gx = 16;
    dim3 grid((unsigned)gx, (unsigned)bs, 1);
    build_compact_page_table_kernel<<<grid, 256, 0, s>>>(
        (const int32_t*)req_pool_idx,
        (const int32_t*)page_prefix,
        (const int32_t*)req_to_token,
        (int32_t*)page_table,
        bs, rtt_stride, pt_stride, max_pages, max_reqs, rtt_cols
    );
    return (int)cudaGetLastError();
}

int launch_map_pos_compact_pt(
    uint64_t sel_pos, uint64_t req_pool_indices, uint64_t raw_seq_lens,
    uint64_t total_lens, uint64_t req_to_token, uint64_t compact_pt,
    uint64_t sel_packed, uint64_t req_last_pair_packed, uint64_t req_last_pair_valid_len,
    int bs, int k_eff, int rtt_stride, int pt_stride, int max_pages,
    int max_reqs_cap, int k_skip, int pos_is_i32, int rpi_is_i64, int rsl_is_i64,
    int save_req_pool, int rtt_max_reqs, int rtt_cols, int64_t kv_pool_slots, uint64_t stream_u64
) {
    if (bs <= 0 || k_eff <= 0) return 0;
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream_u64);
    map_pos_compact_pt_kernel<<<(unsigned)bs, 256, 0, s>>>(
        (const void*)sel_pos,
        (const void*)req_pool_indices,
        (const void*)raw_seq_lens,
        (const int32_t*)total_lens,
        (const int32_t*)req_to_token,
        (const int32_t*)compact_pt,
        (int64_t*)sel_packed,
        (int64_t*)req_last_pair_packed,
        (int32_t*)req_last_pair_valid_len,
        bs, k_eff, rtt_stride, pt_stride, max_pages,
        max_reqs_cap, k_skip, pos_is_i32, rpi_is_i64, rsl_is_i64, save_req_pool,
        rtt_max_reqs, rtt_cols, kv_pool_slots
    );
    return (int)cudaGetLastError();
}

int launch_wgmma_v3_fp8(
    int mode, int r_pad, int use_k_scale, int w_is_f16, int act_mode,
    uint64_t q_h, uint64_t w_ptr, uint64_t ik_pool, uint64_t ik_scales,
    uint64_t req_pool_idx, uint64_t total_lens, uint64_t page_prefix,
    uint64_t req_to_token, uint64_t page_table,
    uint64_t sc_out, uint64_t sm_f32, uint64_t cm_out,
    int bs, int q_per_req, int rtt_stride, int pt_stride,
    int score_stride, int sample_stride, int chunk_stride,
    int sink_tokens, int local_window,
    int slice_id, int num_slices, int grid_ctas, uint64_t stream_u64
) {
    if (bs <= 0 || grid_ctas <= 0 || num_slices <= 0) return 0;
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream_u64);
    const bool emit_cm = (cm_out != 0 && chunk_stride > 0);
    #define DISPATCH_FP8_ACT(M, R, KS, OV, CM, AM) \
        wgmma_v3_fp8rs_kernel<M, R, KS, OV, CM, AM><<<grid_ctas, 256, 0, s>>>( \
            (const __half*)q_h, (const void*)w_ptr, w_is_f16, \
            (const uint8_t*)ik_pool, (const float*)ik_scales, \
            (const int32_t*)req_pool_idx, (const int32_t*)total_lens, \
            (const int32_t*)page_prefix, (const int32_t*)req_to_token, (const int32_t*)page_table, \
            (__nv_bfloat16*)sc_out, (float*)sm_f32, (float*)cm_out, \
            bs, q_per_req, rtt_stride, pt_stride, score_stride, sample_stride, chunk_stride, \
            sink_tokens, local_window, slice_id, num_slices); \
        return (int)cudaGetLastError();
    #define DISPATCH_FP8(M, R, KS, OV) \
        if (emit_cm) { DISPATCH_FP8_ACT(M, R, KS, OV, true,  0); } \
        else         { DISPATCH_FP8_ACT(M, R, KS, OV, false, 0); }
    if (act_mode == 0) {
        if (mode == 0) {
            if (r_pad == 8  && !use_k_scale) { DISPATCH_FP8(0, 8,  false, true); }
            if (r_pad == 8  &&  use_k_scale) { DISPATCH_FP8(0, 8,  true,  true); }
            if (r_pad == 16 && !use_k_scale) { DISPATCH_FP8(0, 16, false, true); }
            if (r_pad == 16 &&  use_k_scale) { DISPATCH_FP8(0, 16, true,  true); }
        } else if (mode == 1) {
            if (r_pad == 8  && !use_k_scale) { DISPATCH_FP8(1, 8,  false, true); }
            if (r_pad == 8  &&  use_k_scale) { DISPATCH_FP8(1, 8,  true,  true); }
            if (r_pad == 16 && !use_k_scale) { DISPATCH_FP8(1, 16, false, true); }
            if (r_pad == 16 &&  use_k_scale) { DISPATCH_FP8(1, 16, true,  true); }
        }
    } else if (mode == 1 && act_mode == 1) {
        // D=32 FP8 ReGLU (CM_MODE_EFF=2 handles both emit_cm=false and emit_cm=true dynamically)
        if (r_pad == 8  && !use_k_scale) { DISPATCH_FP8_ACT(1, 8,  false, true, true, 1); }
        if (r_pad == 8  &&  use_k_scale) { DISPATCH_FP8_ACT(1, 8,  true,  true, true, 1); }
        if (r_pad == 16 && !use_k_scale) { DISPATCH_FP8_ACT(1, 16, false, true, true, 1); }
        if (r_pad == 16 &&  use_k_scale) { DISPATCH_FP8_ACT(1, 16, true,  true, true, 1); }
    } else if (mode == 1 && act_mode == 2) {
        // D=32 FP8 SqReLU (CM_MODE_EFF=2 handles both emit_cm=false and emit_cm=true dynamically)
        if (r_pad == 8  && !use_k_scale) { DISPATCH_FP8_ACT(1, 8,  false, true, true, 2); }
        if (r_pad == 8  &&  use_k_scale) { DISPATCH_FP8_ACT(1, 8,  true,  true, true, 2); }
        if (r_pad == 16 && !use_k_scale) { DISPATCH_FP8_ACT(1, 16, false, true, true, 2); }
        if (r_pad == 16 &&  use_k_scale) { DISPATCH_FP8_ACT(1, 16, true,  true, true, 2); }
    }
    #undef DISPATCH_FP8
    #undef DISPATCH_FP8_ACT
    return -1;
}

int launch_wgmma_v3_d32_int4(
    int r_pad, int use_k_scale, int act_lse,
    uint64_t q_h, uint64_t w_f32, uint64_t ik_pool, uint64_t ik_scales,
    uint64_t req_pool_idx, uint64_t total_lens, uint64_t page_prefix,
    uint64_t req_to_token, uint64_t page_table,
    uint64_t sc_out, uint64_t sm_f32, uint64_t cm_out,
    int bs, int q_per_req, int r_act, int rtt_stride, int pt_stride,
    int score_stride, int sample_stride, int chunk_stride,
    int sink_tokens, int local_window,
    int slice_id, int num_slices, int grid_ctas, uint64_t stream_u64
) {
    if (bs <= 0 || grid_ctas <= 0 || num_slices <= 0) return 0;
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream_u64);
    #define DISPATCH_I4(R, KS, LSE) \
        wgmma_v3_d32_int4_kernel<R, KS, LSE><<<grid_ctas, 256, 0, s>>>( \
            (const __half*)q_h, (const float*)w_f32, \
            (const uint8_t*)ik_pool, (const float*)ik_scales, \
            (const int32_t*)req_pool_idx, (const int32_t*)total_lens, \
            (const int32_t*)page_prefix, (const int32_t*)req_to_token, (const int32_t*)page_table, \
            (__nv_bfloat16*)sc_out, (float*)sm_f32, (float*)cm_out, \
            bs, q_per_req, r_act, rtt_stride, pt_stride, score_stride, sample_stride, chunk_stride, \
            sink_tokens, local_window, slice_id, num_slices); \
        return (int)cudaGetLastError();
    if (!act_lse) {
        if (r_pad == 8  && !use_k_scale) { DISPATCH_I4(8,  false, false); }
        if (r_pad == 8  &&  use_k_scale) { DISPATCH_I4(8,  true,  false); }
        if (r_pad == 16 && !use_k_scale) { DISPATCH_I4(16, false, false); }
        if (r_pad == 16 &&  use_k_scale) { DISPATCH_I4(16, true,  false); }
    } else {
        if (r_pad == 8  && !use_k_scale) { DISPATCH_I4(8,  false, true); }
        if (r_pad == 8  &&  use_k_scale) { DISPATCH_I4(8,  true,  true); }
        if (r_pad == 16 && !use_k_scale) { DISPATCH_I4(16, false, true); }
        if (r_pad == 16 &&  use_k_scale) { DISPATCH_I4(16, true,  true); }
    }
    return -1;
}

}
'''

_LIB_CACHE: Optional[ctypes.CDLL] = None
_LAST_PTXAS_LOG: str = ""


_WGMMA_EXTRA_NVCC_FLAGS = (
    "-gencode=arch=compute_90a,code=sm_90a",
    "--use_fast_math",
    "-Xptxas=-v",
)


def _find_nvcc() -> str:
    return find_nvcc()


def _nvcc_build_cmd(cu_path: Path, so_path: Path, nvcc_bin: Optional[str] = None) -> list[str]:
    return build_nvcc_cmd(
        cu_path,
        so_path,
        arch="sm_90a",
        extra_nvcc_flags=_WGMMA_EXTRA_NVCC_FLAGS,
        allow_fast_math=True,
        nvcc_bin=nvcc_bin,
    )


def get_last_ptxas_log() -> str:
    return _LAST_PTXAS_LOG


def is_sm90a_available() -> bool:
    if torch is None or not torch.cuda.is_available():
        return False
    major, minor = torch.cuda.get_device_capability()
    return major == 9 and minor == 0


def compute_wgmma_v3_chunk_stride(max_seq_len: int, chunk_g: int = 16) -> int:
    if int(chunk_g) != 16:
        raise ValueError(f"wgmma_v3 chunk_max currently supports chunk_g=16, got {chunk_g}")
    if int(max_seq_len) <= 0:
        return 0
    return (int(max_seq_len) + 15) // 16


def resolve_wgmma_v3_grid(
    requested_ctas: int,
    *,
    d_dim: int,
    is_int4: bool,
    r_pad: int,
    act_lse: bool = False,
    num_sms: int = 132,
) -> int:
    """Avoid 2-wave tail on 3-CTA/SM Hopper specializations (`R=16` D16_FP8 / D32_INT4).

    On H200 (132 SMs), 3-CTA/SM kernels cap at `396` resident CTAs. Launching `528` CTAs
    forces a 2-wave tail (`396 + 132`) that is ~25% slower than `396`. Green-context
    launches (`<= 368` CTAs) are preserved unchanged.
    """
    ctas = max(1, int(requested_ctas))
    is_3_cta_per_sm = (int(r_pad) == 16) or (int(d_dim) == 32 and bool(is_int4) and bool(act_lse))
    if is_3_cta_per_sm:
        max_one_wave = max(1, int(num_sms)) * 3
        if ctas > max_one_wave:
            ctas = max_one_wave
    return ctas


def _configure_lib_signatures(lib: ctypes.CDLL) -> ctypes.CDLL:
    f_pt = lib.launch_build_compact_page_table
    f_pt.argtypes = [ctypes.c_uint64] * 4 + [ctypes.c_int] * 6 + [ctypes.c_uint64]
    f_pt.restype = ctypes.c_int

    f_mp = lib.launch_map_pos_compact_pt
    f_mp.argtypes = [ctypes.c_uint64] * 9 + [ctypes.c_int] * 13 + [ctypes.c_int64, ctypes.c_uint64]
    f_mp.restype = ctypes.c_int

    f_fp8 = lib.launch_wgmma_v3_fp8
    f_fp8.argtypes = (
        [ctypes.c_int] * 5
        + [ctypes.c_uint64] * 12
        + [ctypes.c_int] * 12
        + [ctypes.c_uint64]
    )
    f_fp8.restype = ctypes.c_int

    f_i4 = lib.launch_wgmma_v3_d32_int4
    f_i4.argtypes = (
        [ctypes.c_int] * 3
        + [ctypes.c_uint64] * 12
        + [ctypes.c_int] * 13
        + [ctypes.c_uint64]
    )
    f_i4.restype = ctypes.c_int
    return lib


def get_wgmma_v3_lib(force_rebuild: bool = False) -> ctypes.CDLL:
    """JIT-compile and load `libwgmma_v3_<hash>.so` via `_cuda_jit`.

    Delegates to `sparseattn.decode._cuda_jit.build_and_load_cuda_so`, which serializes
    compilation with `fcntl.flock(lf.fileno(), fcntl.LOCK_EX)`, builds into a PID-unique
    `.tmp.so`, and commits atomically via `os.replace(tmp_so, so_path)`.
    """
    global _LIB_CACHE, _LAST_PTXAS_LOG
    if _LIB_CACHE is not None and not force_rebuild:
        return _LIB_CACHE

    cache_root = Path(os.environ.get("SPARSEATTN_CUDA_CACHE", "/tmp/sparseattn_wgmma_v3_cache"))
    lib, ptxas_log = build_and_load_cuda_so(
        "wgmma_v3",
        _WGMMA_P64_CUDA_SRC,
        build_dir=cache_root,
        extra_nvcc_flags=_WGMMA_EXTRA_NVCC_FLAGS,
        arch="sm_90a",
        allow_fast_math=True,
        force_rebuild=force_rebuild,
        configure_fn=_configure_lib_signatures,
    )
    _LAST_PTXAS_LOG = ptxas_log
    _LIB_CACHE = lib
    return lib


def launch_build_compact_page_table(
    req_pool_idx: Tensor,
    page_prefix: Tensor,
    req_to_token: Tensor,
    page_table_out: Tensor,
    bs: int,
    max_pages: int,
    pt_stride: Optional[int] = None,
) -> None:
    if torch is None:
        raise RuntimeError("PyTorch is required to call launch_build_compact_page_table")
    if getattr(page_table_out, "ndim", 2) != 2 or int(page_table_out.stride(1)) != 1:
        raise ValueError(
            f"page_table_out must be 2D contiguous on dim 1, got "
            f"shape={getattr(page_table_out, 'shape', None)} "
            f"strides={page_table_out.stride()}"
        )
    actual_row_stride = int(page_table_out.stride(0))
    eff_pt_stride = (
        int(pt_stride)
        if (pt_stride is not None and int(pt_stride) > 0)
        else actual_row_stride
    )
    if eff_pt_stride != actual_row_stride:
        raise ValueError(
            f"page_table_out pt_stride ({eff_pt_stride}) != actual row stride ({actual_row_stride})"
        )
    if int(max_pages) > 0 and eff_pt_stride < int(max_pages):
        raise ValueError(
            f"page_table_out row stride ({eff_pt_stride}) < max_pages ({max_pages})"
        )
    if bs > page_table_out.shape[0] or max_pages > page_table_out.shape[1]:
        raise ValueError("compact page table view is smaller than the requested output")
    if req_to_token.stride(1) != 1:
        raise ValueError("req_to_token must have unit column stride")
    lib = get_wgmma_v3_lib()
    stream = torch.cuda.current_stream(req_to_token.device).cuda_stream
    rc = lib.launch_build_compact_page_table(
        int(req_pool_idx.data_ptr()),
        int(page_prefix.data_ptr()),
        int(req_to_token.data_ptr()),
        int(page_table_out.data_ptr()),
        int(bs),
        int(req_to_token.stride(0)),
        eff_pt_stride,
        int(max_pages),
        int(req_to_token.shape[0]),
        int(req_to_token.shape[1]),
        int(stream),
    )
    if rc != 0:
        raise RuntimeError(f"launch_build_compact_page_table failed with cudaError={rc}")


def launch_map_pos_compact_pt(
    sel_pos: Tensor,
    req_pool_indices: Tensor,
    raw_seq_lens: Tensor,
    total_lens: Tensor,
    req_to_token: Tensor,
    compact_page_table: Optional[Tensor],
    sel_packed_out: Tensor,
    req_last_pair_packed: Optional[Tensor],
    req_last_pair_valid_len: Optional[Tensor],
    *,
    bs: int,
    k_eff: int,
    max_reqs_cap: int = 0,
    save_req_pool: bool = False,
    k_skip: int = 0,
    kv_pool_slots: int = 0,
) -> None:
    """Fast L2-resident page-64 `map_pos` using `compact_page_table` (`g_local == 1`).

    Replaces random 32MB `req_to_token[req_slot, pos]` gathers with 256KB L2-resident
    `compact_page_table[b, pos >> 6] + (pos & 63)`, matching
    `_map_sgl_pos_to_packed_slot_pos_kernel` bit-for-bit.
    """
    if torch is None:
        raise RuntimeError("PyTorch is required to call launch_map_pos_compact_pt")
    lib = get_wgmma_v3_lib()
    stream = torch.cuda.current_stream(sel_packed_out.device).cuda_stream
    pos_is_i32 = 1 if sel_pos.dtype == torch.int32 else 0
    rpi_is_i64 = 1 if req_pool_indices.dtype == torch.int64 else 0
    rsl_is_i64 = 1 if raw_seq_lens.dtype == torch.int64 else 0
    tl_i32 = total_lens if total_lens.dtype == torch.int32 else total_lens.to(torch.int32)
    pt_ptr = int(compact_page_table.data_ptr()) if compact_page_table is not None else 0
    pt_stride = int(compact_page_table.stride(0)) if compact_page_table is not None else 0
    max_pages = int(compact_page_table.shape[1]) if compact_page_table is not None else 0
    rp_ptr = int(req_last_pair_packed.data_ptr()) if (save_req_pool and req_last_pair_packed is not None) else 0
    rv_ptr = int(req_last_pair_valid_len.data_ptr()) if (save_req_pool and req_last_pair_valid_len is not None) else 0
    rc = lib.launch_map_pos_compact_pt(
        int(sel_pos.data_ptr()),
        int(req_pool_indices.data_ptr()),
        int(raw_seq_lens.data_ptr()),
        int(tl_i32.data_ptr()),
        int(req_to_token.data_ptr()),
        pt_ptr,
        int(sel_packed_out.data_ptr()),
        rp_ptr,
        rv_ptr,
        int(bs),
        int(k_eff),
        int(req_to_token.stride(0)),
        pt_stride,
        max_pages,
        int(max_reqs_cap),
        int(k_skip),
        pos_is_i32,
        rpi_is_i64,
        rsl_is_i64,
        1 if save_req_pool else 0,
        int(req_to_token.shape[0]),
        int(req_to_token.shape[1]),
        int(kv_pool_slots),
        int(stream),
    )
    if rc != 0:
        raise RuntimeError(f"launch_map_pos_compact_pt failed with cudaError={rc}")


def launch_wgmma_v3_score(
    q_h: Tensor,
    w_t: Tensor,
    ik_pool: Tensor,
    ik_scales: Optional[Tensor],
    req_pool_idx: Tensor,
    total_lens: Tensor,
    page_prefix: Tensor,
    req_to_token: Tensor,
    sc_out: Tensor,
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
    *,
    d_dim: int,
    is_int4: bool = False,
    use_k_scale: bool = False,
    act_lse: bool = False,
    act_mode: int = 0,
    r_act: Optional[int] = None,
    grid_ctas: int = 528,
    compact_page_table: Optional[Tensor] = None,
    pt_stride: int = 0,
    num_sms: Optional[int] = None,
    chunk_max_out: Optional[Tensor] = None,
    chunk_max_stride: int = 0,
    chunk_max_g: int = 16,
) -> None:
    if torch is None:
        raise RuntimeError("PyTorch is required to call launch_wgmma_v3_score")
    if int(r_pad) not in (8, 16):
        raise ValueError(f"wgmma_v3 supports r_pad in (8, 16), got {r_pad}")
    if int(q_per_req) not in (1, 4):
        raise ValueError(f"wgmma_v3 supports q_per_req in (1, 4), got {q_per_req}")
    if int(d_dim) not in (16, 32):
        raise ValueError(f"wgmma_v3 supports d_dim in (16, 32), got {d_dim}")
    if is_int4 and int(d_dim) != 32:
        raise ValueError("wgmma_v3 INT4 requires d_dim == 32")
    if act_lse and not is_int4:
        raise ValueError("wgmma_v3 LSE is currently supported for D=32 INT4")
    if int(act_mode) not in (0, 1, 2):
        raise ValueError(f"wgmma_v3 supports act_mode in (0=relu, 1=reglu, 2=sqrelu), got {act_mode}")
    if int(act_mode) != 0 and (is_int4 or int(d_dim) != 32):
        raise ValueError(
            f"wgmma_v3 act_mode={act_mode} (ReGLU/SqReLU) currently requires D=32 FP8, "
            f"got d_dim={d_dim}, is_int4={is_int4}"
        )
    if chunk_max_out is not None:
        if not is_int4 and int(act_mode) == 0 and sm_f32 is not None:
            raise ValueError(
                "wgmma_v3 FP8 act_mode=0 (ReLU) does not support writing both sm_f32 and "
                "chunk_max_out simultaneously (CM_MODE=1 skips sm_f32 writes)"
            )
        if int(chunk_max_g) != 16:
            raise ValueError(f"wgmma_v3 chunk_max_out requires chunk_max_g=16, got {chunk_max_g}")
        if chunk_max_out.dtype != torch.float32 or not chunk_max_out.is_contiguous():
            raise TypeError(
                f"chunk_max_out must be contiguous float32, got dtype={chunk_max_out.dtype} "
                f"contiguous={chunk_max_out.is_contiguous()}"
            )

    lib = get_wgmma_v3_lib()
    dev = q_h.device
    stream = torch.cuda.current_stream(dev).cuda_stream
    eff_sms = (
        int(num_sms)
        if (num_sms is not None and int(num_sms) > 0)
        else int(torch.cuda.get_device_properties(dev).multi_processor_count)
    )
    eff_grid = resolve_wgmma_v3_grid(
        grid_ctas,
        d_dim=d_dim,
        is_int4=is_int4,
        r_pad=r_pad,
        act_lse=act_lse,
        num_sms=eff_sms,
    )
    pt_ptr = int(compact_page_table.data_ptr()) if compact_page_table is not None else 0
    eff_pt_stride = (
        int(pt_stride)
        if int(pt_stride) > 0
        else (int(compact_page_table.stride(0)) if compact_page_table is not None else 0)
    )
    sm_ptr = int(sm_f32.data_ptr()) if sm_f32 is not None else 0
    eff_sm_stride = int(sample_stride) if sm_f32 is not None else 0
    cm_ptr = int(chunk_max_out.data_ptr()) if chunk_max_out is not None else 0
    eff_cm_stride = (
        int(chunk_max_stride)
        if (chunk_max_out is not None and int(chunk_max_stride) > 0)
        else (int(chunk_max_out.shape[-1]) if chunk_max_out is not None else 0)
    )
    ks_ptr = int(ik_scales.data_ptr()) if (use_k_scale and ik_scales is not None) else 0
    eff_r_act = int(r_act) if r_act is not None else int(r_pad)

    if is_int4:
        w_f32 = w_t if w_t.dtype == torch.float32 else w_t.to(torch.float32)
        rc = lib.launch_wgmma_v3_d32_int4(
            int(r_pad),
            1 if use_k_scale else 0,
            1 if act_lse else 0,
            int(q_h.data_ptr()),
            int(w_f32.data_ptr()),
            int(ik_pool.data_ptr()),
            ks_ptr,
            int(req_pool_idx.data_ptr()),
            int(total_lens.data_ptr()),
            int(page_prefix.data_ptr()),
            int(req_to_token.data_ptr()),
            pt_ptr,
            int(sc_out.data_ptr()),
            sm_ptr,
            cm_ptr,
            int(bs),
            int(q_per_req),
            eff_r_act,
            int(req_to_token.stride(0)),
            eff_pt_stride,
            int(score_stride),
            eff_sm_stride,
            eff_cm_stride,
            int(sink_tokens),
            int(local_window),
            int(slice_id),
            int(num_slices),
            int(eff_grid),
            int(stream),
        )
    else:
        mode = 0 if int(d_dim) == 16 else 1
        w_fp = w_t if w_t.dtype in (torch.float16, torch.float32) else w_t.to(torch.float32)
        w_is_f16 = 1 if w_fp.dtype == torch.float16 else 0
        rc = lib.launch_wgmma_v3_fp8(
            mode,
            int(r_pad),
            1 if use_k_scale else 0,
            w_is_f16,
            int(act_mode),
            int(q_h.data_ptr()),
            int(w_fp.data_ptr()),
            int(ik_pool.data_ptr()),
            ks_ptr,
            int(req_pool_idx.data_ptr()),
            int(total_lens.data_ptr()),
            int(page_prefix.data_ptr()),
            int(req_to_token.data_ptr()),
            pt_ptr,
            int(sc_out.data_ptr()),
            sm_ptr,
            cm_ptr,
            int(bs),
            int(q_per_req),
            int(req_to_token.stride(0)),
            eff_pt_stride,
            int(score_stride),
            eff_sm_stride,
            eff_cm_stride,
            int(sink_tokens),
            int(local_window),
            int(slice_id),
            int(num_slices),
            int(eff_grid),
            int(stream),
        )
    if rc != 0:
        raise RuntimeError(
            f"launch_wgmma_v3_score failed (d_dim={d_dim}, is_int4={is_int4}, r_pad={r_pad}, "
            f"use_k_scale={use_k_scale}, act_lse={act_lse}, act_mode={act_mode}) with cudaError={rc}"
        )
