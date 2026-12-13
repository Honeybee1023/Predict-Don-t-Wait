"""Standalone Hopper SM90 (`sm_90a`) GDN Verify V7 & Persistent Track-Fold CUDA Kernels.

Targets `-0.55 to -1.05 ms/step` across 48 GDN layers (`bs=16/32/64/96`, `q=4`)
while preserving 100% lossless bit-accurate FP32 SSM state recurrence (NO
`--use_fast_math`):

1. `gdn_verify_v7_sub8_cuda_kernel`:
   - Fixes `gdn_verify_v6_sub8_cuda_kernel`'s `2.68 TB/s` stall (vs `3.96 TB/s`
     H200 pool-copy ceiling) by replacing blocking `ld.global.cs.v4.f32` +
     conflicting `prefetch.global.L1` with a **2-stage `cp.async.cg.shared.global`
     double-buffered SMEM pipeline** (`16 KB` per stage for `WARPS=8, BV=32`, or
     `8 KB` per stage for `WARPS=4, BV=16`).
   - Issues the next V-tile's `cp.async.cg` BEFORE pending-commit and `seq_len=4`
     verify compute so HBM reads overlap 100% with the recurrence FLOPs while
     keeping register pressure low (zero local spills).
   - Thread-private SMEM ownership per sub-warp-8 tile -> zero bank conflicts on
     128-bit `cp.async.cg` / `LDS.128` and ZERO extra `__syncthreads()` inside
     the `VTILES` loop!
   - Optional `FUSED_EPILOGUE`: fuses `RMSNormGated(dim=128, SiLU)` + TMA-aligned
     Group-128 FP8 E4M3 quantization directly at the end of `gdn_verify_v7`
     (matching `fastpath_cuda.cu`'s `launch_rms_norm_gated_v128_fp8` bit-for-bit,
     eliminating 48 `core_attn_out` BF16 global roundtrips and 48 kernel launches),
     alongside an exact unfused BF16 mode for clean A/B ablation.

2. `gdn_track_fold_v7_cuda_kernel`:
   - Replaces the `147,456` empty-CTA `_gdn_deferred_fold_all_layers_kernel<ONLY_TRACK=True>`
     storm (`~90 us` at `bs=64, 48L`) with a fixed `132`-CTA persistent CUDA kernel
     whose warps check `any(mamba_steps_to_track >= 0)` via `__any_sync` and return
     immediately with zero `__syncthreads()` (`~2-3 us`), while still folding any
     crossing slots across all 48 layers at full HBM bandwidth with exact FP32 parity.

Compiled via `sparseattn.decode._cuda_jit.build_and_load_cuda_so` (`-O3`, `-arch=sm_90a`,
`-Xptxas=-v`, `--expt-relaxed-constexpr`, `-std=c++17`, strictly `allow_fast_math=False`)
with `fcntl.flock` build locking and loaded via `ctypes.CDLL` (zero PyTorch/ATen headers).
"""

from __future__ import annotations

import ctypes
import os
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from sparseattn.decode._cuda_jit import (
    build_and_load_cuda_so,
    build_nvcc_cmd,
    compute_cuda_cache_key,
    find_nvcc,
)

try:
    import torch
    from torch import Tensor
except ImportError:  # pragma: no cover - CPU-only test environments without PyTorch
    torch = None  # type: ignore[assignment]
    Tensor = Any  # type: ignore[misc,assignment]


# Strictly NO `--use_fast_math` so FP32 SSM recurrence stays bit-accurate!
EXTRA_CUDA_CFLAGS: Tuple[str, ...] = (
    "-O3",
    "-arch=sm_90a",
    "-Xptxas=-v",
    "--expt-relaxed-constexpr",
    "-std=c++17",
)

# Named V7 kernel configuration table (matches C++ switch table below).
# Tuple: (name, warps, vtiles, prefetch_depth, min_cta, supports_fused)
V7_CONFIGS: Dict[int, Dict[str, Any]] = {
    0: {
        "name": "v7_w8_vt4_d1_mc3",
        "warps": 8,
        "vtiles": 4,
        "prefetch_depth": 1,
        "min_cta": 3,
        "cta_v": 128,
        "supports_fused": True,
    },
    1: {
        "name": "v7_w8_vt4_d2_mc3",
        "warps": 8,
        "vtiles": 4,
        "prefetch_depth": 2,
        "min_cta": 3,
        "cta_v": 128,
        "supports_fused": True,
    },
    2: {
        "name": "v7_w8_vt4_d2_mc3_nocs",
        "warps": 8,
        "vtiles": 4,
        "prefetch_depth": 2,
        "min_cta": 3,
        "cta_v": 128,
        "use_cs_store": False,
        "supports_fused": True,
    },
    3: {
        "name": "v7_w8_vt4_d2_mc4",
        "warps": 8,
        "vtiles": 4,
        "prefetch_depth": 2,
        "min_cta": 4,
        "cta_v": 128,
        "supports_fused": True,
    },
    4: {
        "name": "v7_w8_vt2_d1_mc4",
        "warps": 8,
        "vtiles": 2,
        "prefetch_depth": 1,
        "min_cta": 4,
        "cta_v": 64,
        "supports_fused": False,
    },
    5: {
        "name": "v7_w8_vt1_d1_mc4",
        "warps": 8,
        "vtiles": 1,
        "prefetch_depth": 1,
        "min_cta": 4,
        "cta_v": 32,
        "supports_fused": False,
    },
    6: {
        "name": "v7_w4_vt8_d2_mc6",
        "warps": 4,
        "vtiles": 8,
        "prefetch_depth": 2,
        "min_cta": 6,
        "cta_v": 128,
        "supports_fused": True,
    },
    7: {
        "name": "v7_w4_vt8_d1_mc6",
        "warps": 4,
        "vtiles": 8,
        "prefetch_depth": 1,
        "min_cta": 6,
        "cta_v": 128,
        "supports_fused": True,
    },
}

DEFAULT_TRACK_FOLD_CTAS: int = 132


def select_v7_cfg(bs: int, hv: int = 12, *, fused: bool = False) -> int:
    """Choose the default V7 kernel configuration for `(bs, hv, fused)`."""
    if fused:
        # Fused RMSNormGated(128) + Group-128 FP8 requires 1 CTA/head (CTA_V == 128).
        return 1
    total_heads = int(bs) * int(hv)
    if total_heads <= 144:
        return 5  # 4 CTAs/head (bs <= 12 at HV=12)
    if total_heads <= 240:
        return 4  # 2 CTAs/head (bs = 13..20 at HV=12, e.g. bs=16 -> 384 CTAs)
    return 1  # 1 CTA/head, 2-stage cp.async.cg depth=2 (bs >= 21, e.g. 32/64/96)


# Pure CUDA C++ kernels (standalone nvcc-compilable for ptxas register/spill audit).
_GDN_V7_KERNELS_CU = r"""
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <stdint.h>
#include <math.h>

namespace gdn_v7 {

__device__ __forceinline__ float warp_sum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 16);
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v;
}

__device__ __forceinline__ float sub8_sum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v;
}

// Match Triton / V6 FP32 reduction order and sqrt.approx + div.full exactly.
__device__ __forceinline__ float dot4(float4 a, float4 b) {
    float d = fmaf(a.x, b.x, __fmul_rn(a.y, b.y));
    return fmaf(a.w, b.w, fmaf(a.z, b.z, d));
}

__device__ __forceinline__ float div_full(float a, float b) {
    float result;
    asm("div.full.f32 %0, %1, %2;" : "=f"(result) : "f"(a), "f"(b));
    return result;
}

__device__ __forceinline__ float4 normalize(float4 v) {
    float sum = warp_sum(dot4(v, v)) + 1e-6f;
    float norm;
    asm("sqrt.approx.ftz.f32 %0, %1;" : "=f"(norm) : "f"(sum));
    return make_float4(
        div_full(v.x, norm),
        div_full(v.y, norm),
        div_full(v.z, norm),
        div_full(v.w, norm)
    );
}

__device__ __forceinline__ float triton_exp(float x) {
    float result;
    asm("ex2.approx.f32 %0, %1;" : "=f"(result) : "f"(x * 1.4426950408889634f));
    return result;
}

// Streaming 128-bit global store for committed h0 writeback (avoids L1/L2 pollution).
__device__ __forceinline__ void st_cs_f4(float* p, float4 v) {
    asm volatile(
        "st.global.cs.v4.f32 [%0], {%1, %2, %3, %4};"
        :: "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w)
        : "memory"
    );
}

// SM80+/SM90a 16-byte L2-cached asynchronous global->shared copy (bypasses L1!).
__device__ __forceinline__ void cp_async_cg_16(void* smem_ptr, const void* gmem_ptr) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16;\n"
        :: "r"(smem_addr), "l"(gmem_ptr)
        : "memory"
    );
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void cp_async_wait_group() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

__device__ __forceinline__ float4 load_bf16x4_as_f4(const __nv_bfloat16* p) {
    uint2 u = *reinterpret_cast<const uint2*>(p);
    __nv_bfloat162 a = *reinterpret_cast<const __nv_bfloat162*>(&u.x);
    __nv_bfloat162 b = *reinterpret_cast<const __nv_bfloat162*>(&u.y);
    float2 fa = __bfloat1622float2(a);
    float2 fb = __bfloat1622float2(b);
    return make_float4(fa.x, fa.y, fb.x, fb.y);
}

__device__ __forceinline__ void store_f4_as_bf16x4(__nv_bfloat16* p, float4 v) {
    __nv_bfloat162 a = __float22bfloat162_rn(make_float2(v.x, v.y));
    __nv_bfloat162 b = __float22bfloat162_rn(make_float2(v.z, v.w));
    uint2 u;
    u.x = *reinterpret_cast<unsigned int*>(&a);
    u.y = *reinterpret_cast<unsigned int*>(&b);
    *reinterpret_cast<uint2*>(p) = u;
}

__device__ __forceinline__ int64_t load_index(const void* ptr, int64_t off, int is_i64) {
    return is_i64 ? static_cast<const int64_t*>(ptr)[off]
                  : static_cast<int64_t>(static_cast<const int32_t*>(ptr)[off]);
}

__device__ __forceinline__ float load_scalar(const void* ptr, int64_t off, int is_f32) {
    return is_f32 ? static_cast<const float*>(ptr)[off]
                  : __bfloat162float(static_cast<const __nv_bfloat16*>(ptr)[off]);
}

template <int CTA_V, bool STORE_DST>
__device__ __forceinline__ void load_v_tile_to_smem(
    const __nv_bfloat16* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    float* __restrict__ sm_dst,
    int lane,
    bool do_store
) {
    if constexpr (CTA_V == 128) {
        uint2 raw = *reinterpret_cast<const uint2*>(src + lane * 4);
        if constexpr (STORE_DST) {
            if (do_store) *reinterpret_cast<uint2*>(dst + lane * 4) = raw;
        }
        __nv_bfloat162 a = *reinterpret_cast<const __nv_bfloat162*>(&raw.x);
        __nv_bfloat162 b = *reinterpret_cast<const __nv_bfloat162*>(&raw.y);
        float2 fa = __bfloat1622float2(a);
        float2 fb = __bfloat1622float2(b);
        *reinterpret_cast<float4*>(sm_dst + lane * 4) = make_float4(fa.x, fa.y, fb.x, fb.y);
    } else if constexpr (CTA_V == 64) {
        __nv_bfloat162 raw = *reinterpret_cast<const __nv_bfloat162*>(src + lane * 2);
        if constexpr (STORE_DST) {
            if (do_store) *reinterpret_cast<__nv_bfloat162*>(dst + lane * 2) = raw;
        }
        float2 fa = __bfloat1622float2(raw);
        *reinterpret_cast<float2*>(sm_dst + lane * 2) = fa;
    } else {
        if (lane < CTA_V) {
            __nv_bfloat16 raw = src[lane];
            if constexpr (STORE_DST) {
                if (do_store) dst[lane] = raw;
            }
            sm_dst[lane] = __bfloat162float(raw);
        }
    }
}

// ============================================================================
// V7 Sub-Warp-8 GDN Deferred-Commit + Speculative Verify Kernel (SM90a)
//   - 2-stage cp.async.cg.shared.global double-buffered SMEM for h0 tiles
//   - Eliminates V6's conflicting L1-prefetch + streaming-load pair
//   - Optional fused RMSNormGated(dim=128, SiLU) + TMA Group-128 FP8 E4M3
// ============================================================================
template <
    int WARPS,
    int VTILES,
    int PREFETCH_DEPTH,
    bool USE_CS_STORE,
    bool FUSED_EPILOGUE,
    int MIN_CTA
>
__global__ void __launch_bounds__(WARPS * 32, MIN_CTA)
gdn_verify_v7_sub8_cuda_kernel(
    const void* __restrict__ A_log, int a_log_f32,
    const void* __restrict__ a_in, int a_f32,
    const void* __restrict__ dt_bias, int dt_f32,
    float softplus_beta, float softplus_threshold,
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    const void* __restrict__ b_in, int b_f32,
    __nv_bfloat16* __restrict__ o_bf16,
    float* __restrict__ h0_all,
    int64_t num_slots, const void* __restrict__ h0_idx_ptr, int h0_idx_i64, int64_t stride_h0_slot,
    const void* __restrict__ cu_seqlens, int cu_i64, float scale,
    int64_t stride_qt, int64_t stride_qh,
    int64_t stride_kt, int64_t stride_kh,
    int64_t stride_vt, int64_t stride_vh,
    int64_t stride_bt, int64_t stride_at,
    __nv_bfloat16* __restrict__ rawv_0, __nv_bfloat16* __restrict__ rawk_0,
    float* __restrict__ g_0, float* __restrict__ beta_0,
    int64_t stride_rawv_slot, int64_t stride_rawk_slot,
    int64_t stride_g_slot, int64_t stride_beta_slot,
    __nv_bfloat16* __restrict__ rawv_1, __nv_bfloat16* __restrict__ rawk_1,
    float* __restrict__ g_1, float* __restrict__ beta_1,
    const int32_t* __restrict__ pending_len,
    const int32_t* __restrict__ pending_parity,
    int MAX_CACHE_LEN, int H, int HV, int use_l2norm,
    // Optional fused epilogue args (used iff FUSED_EPILOGUE == true)
    const __nv_bfloat16* __restrict__ z_ptr,
    int64_t stride_z_tok,
    int64_t stride_z_h,
    const void* __restrict__ norm_w_ptr,
    int norm_w_f32,
    uint8_t* __restrict__ o_fp8_ptr,
    int64_t stride_o_fp8_tok,
    float* __restrict__ o_scales_ptr,
    int scale_pitch,
    float rms_eps,
    int64_t total_tokens
) {
    static_assert(WARPS == 8 || WARPS == 4, "WARPS must be 4 or 8");
    static_assert(PREFETCH_DEPTH == 1 || PREFETCH_DEPTH == 2, "PREFETCH_DEPTH must be 1 or 2");
    static_assert(!FUSED_EPILOGUE || (WARPS * 4 * VTILES == 128), "FUSED_EPILOGUE requires CTA_V == 128");

    constexpr int K = 128;
    constexpr int V = 128;
    constexpr int MAX_S = 4;
    constexpr int BV = WARPS * 4;
    constexpr int CTA_V = BV * VTILES;
    constexpr int STAGES = (VTILES > 1) ? 2 : 1;

    const int i_v = blockIdx.x;
    const int i_nh = blockIdx.y;
    const int i_n = i_nh / HV;
    const int i_hv = i_nh - i_n * HV;
    const int i_h = i_hv / (HV / H);
    const int cta_v0 = i_v * CTA_V;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int sub_r = lane >> 3;
    const int sub_k = lane & 7;
    const int my_row_in_bv = warp * 4 + sub_r;

    const int64_t bos_i64 = load_index(cu_seqlens, i_n, cu_i64);
    const int64_t eos_i64 = load_index(cu_seqlens, i_n + 1, cu_i64);
    const bool valid_span = (bos_i64 >= 0) && (eos_i64 >= bos_i64) && (eos_i64 <= total_tokens);
    const int64_t span = valid_span ? (eos_i64 - bos_i64) : 0;
    const int64_t bos = valid_span ? bos_i64 : 0;
    const int seq_len = (span > (int64_t)MAX_S) ? MAX_S : (int)span;
    const int64_t slot = load_index(h0_idx_ptr, i_n, h0_idx_i64);
    const int64_t idx = (slot >= 0 && slot < num_slots) ? slot : -1;

    const int max_pend = (MAX_CACHE_LEN < MAX_S) ? MAX_CACHE_LEN : MAX_S;
    int n_pend = 0;
    int parity = 0;
    if (idx >= 0) {
        n_pend = pending_len[idx];
        parity = pending_parity[idx];
    }
    if (n_pend < 0) n_pend = 0;
    if (n_pend > max_pend) n_pend = max_pend;

    // 2-stage double-buffered SMEM for h0 V-tiles:
    //   WARPS=8 -> BV=32 -> 16 KB/stage (32 KB for 2 stages)
    //   WARPS=4 -> BV=16 ->  8 KB/stage (16 KB for 2 stages)
    // Each thread exclusively owns sm_h[stage][my_row_in_bv][c*8 + sub_k] ->
    // 100% coalesced 128B global transactions, 0 SMEM bank conflicts, 0 loop barriers!
    __shared__ __align__(16) float4 sm_h[STAGES][BV][32];
    __shared__ __align__(16) float4 sm_pk[MAX_S][32];
    __shared__ float  sm_pv[MAX_S][CTA_V];
    __shared__ float  sm_pg[MAX_S];
    __shared__ float  sm_pb[MAX_S];
    __shared__ __align__(16) float4 sm_vk[MAX_S][32];
    __shared__ __align__(16) float4 sm_vq[MAX_S][32];
    __shared__ float  sm_vv[MAX_S][CTA_V];
    __shared__ float  sm_vg[MAX_S];
    __shared__ float  sm_vb[MAX_S];
    __shared__ __align__(16) __nv_bfloat16 sm_o[FUSED_EPILOGUE ? MAX_S : 1][FUSED_EPILOGUE ? V : 1];

    float* h0_head = (idx >= 0) ? (h0_all + idx * stride_h0_slot + (int64_t)i_hv * V * K) : nullptr;

    auto cp_async_tile = [&](int vt, int stage) {
        if (idx >= 0) {
            const int v_row = cta_v0 + vt * BV + my_row_in_bv;
            const float* hp = h0_head + (int64_t)v_row * K;
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                const int k_vec = c * 8 + sub_k;
                cp_async_cg_16(&sm_h[stage][my_row_in_bv][k_vec], hp + k_vec * 4);
            }
        }
    };

    auto load_tile_from_smem = [&](int stage, float4 h_dst[4]) {
        if (idx >= 0) {
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                h_dst[c] = sm_h[stage][my_row_in_bv][c * 8 + sub_k];
            }
        } else {
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                h_dst[c] = make_float4(0.f, 0.f, 0.f, 0.f);
            }
        }
    };

    // 1. Issue initial cp.async.cg tile load(s) BEFORE prep so HBM latency overlaps prep!
    if (idx >= 0) {
        cp_async_tile(0, 0);
        cp_async_commit();
        if constexpr (PREFETCH_DEPTH == 2 && VTILES > 1) {
            cp_async_tile(1, 1);
            cp_async_commit();
        }
    }

    // 2. Parallel prep of pending k/v/g/beta and verify q/k/v/g/beta + raw ring writes
    auto prep_pending = [&](int pt) {
        const __nv_bfloat16* rv = (parity == 0 ? rawv_0 : rawv_1) + idx * stride_rawv_slot;
        const __nv_bfloat16* rk = (parity == 0 ? rawk_0 : rawk_1) + idx * stride_rawk_slot;
        const float* rg = (parity == 0 ? g_0 : g_1) + idx * stride_g_slot;
        const float* rb = (parity == 0 ? beta_0 : beta_1) + idx * stride_beta_slot;
        float4 pk = load_bf16x4_as_f4(rk + ((int64_t)i_h * MAX_CACHE_LEN + pt) * K + lane * 4);
        if (use_l2norm) {
            pk = normalize(pk);
        }
        sm_pk[pt][lane] = pk;
        load_v_tile_to_smem<CTA_V, false>(
            rv + ((int64_t)i_hv * MAX_CACHE_LEN + pt) * V + cta_v0,
            nullptr, sm_pv[pt], lane, false
        );
        if (lane == 0) {
            sm_pg[pt] = triton_exp(rg[(int64_t)i_hv * MAX_CACHE_LEN + pt]);
            sm_pb[pt] = rb[(int64_t)i_hv * MAX_CACHE_LEN + pt];
        }
    };

    auto prep_verify = [&](int step) {
        const int64_t tpos = bos + step;
        float4 bq = load_bf16x4_as_f4(q + tpos * stride_qt + (int64_t)i_h * stride_qh + lane * 4);
        float4 bk = load_bf16x4_as_f4(k + tpos * stride_kt + (int64_t)i_h * stride_kh + lane * 4);
        const bool can_write = (idx >= 0 && step < MAX_CACHE_LEN);
        __nv_bfloat16* rv_w = can_write
            ? ((parity == 0 ? rawv_1 : rawv_0) + idx * stride_rawv_slot + ((int64_t)i_hv * MAX_CACHE_LEN + step) * V + cta_v0)
            : nullptr;
        load_v_tile_to_smem<CTA_V, true>(
            v + tpos * stride_vt + (int64_t)i_hv * stride_vh + cta_v0,
            rv_w, sm_vv[step], lane, can_write
        );
        if (can_write && i_v == 0 && (i_hv % (HV / H) == 0)) {
            __nv_bfloat16* rk_w = (parity == 0 ? rawk_1 : rawk_0) + idx * stride_rawk_slot;
            store_f4_as_bf16x4(rk_w + ((int64_t)i_h * MAX_CACHE_LEN + step) * K + lane * 4, bk);
        }
        if (lane == 0) {
            const float exp_A = triton_exp(load_scalar(A_log, i_hv, a_log_f32));
            const float x = load_scalar(a_in, tpos * stride_at + i_hv, a_f32) + load_scalar(dt_bias, i_hv, dt_f32);
            const float bx = softplus_beta * x;
            const float spx = (bx <= softplus_threshold)
                ? (logf(1.f + triton_exp(bx)) * div_full(1.f, softplus_beta))
                : x;
            const float bg = -exp_A * spx;
            const float b_beta = div_full(1.f, 1.f + triton_exp(-load_scalar(b_in, tpos * stride_bt + i_hv, b_f32)));
            sm_vg[step] = triton_exp(bg);
            sm_vb[step] = b_beta;
            if (can_write && i_v == 0) {
                float* rg_w = (parity == 0 ? g_1 : g_0) + idx * stride_g_slot;
                float* rb_w = (parity == 0 ? beta_1 : beta_0) + idx * stride_beta_slot;
                rg_w[(int64_t)i_hv * MAX_CACHE_LEN + step] = bg;
                rb_w[(int64_t)i_hv * MAX_CACHE_LEN + step] = b_beta;
            }
        }
        if (use_l2norm) {
            bq = normalize(bq);
            bk = normalize(bk);
        }
        bq.x *= scale; bq.y *= scale; bq.z *= scale; bq.w *= scale;
        sm_vq[step][lane] = bq;
        sm_vk[step][lane] = bk;
    };

    if constexpr (WARPS == 8) {
        if (warp < 4) {
            if (idx >= 0) {
                for (int pt = warp; pt < n_pend && pt < max_pend; pt += 4) prep_pending(pt);
            }
        } else {
            for (int step = warp - 4; step < seq_len && step < MAX_S; step += 4) prep_verify(step);
        }
    } else {
        if (idx >= 0) {
            for (int pt = warp; pt < n_pend && pt < max_pend; pt += WARPS) prep_pending(pt);
        }
        for (int step = warp; step < seq_len && step < MAX_S; step += WARPS) prep_verify(step);
    }

    __syncthreads();  // Single sync for unfused mode!

    // 3. Double-buffered cp.async.cg VTILES recurrence loop
    float4 h[4];

    // Exact full-warp reduction order matching V6 & Triton bit-for-bit.
    auto reduce_row = [&](const float4* weights) -> float {
        float partial[4];
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            partial[c] = dot4(h[c], weights[c * 8 + sub_k]);
        }
        return sub8_sum((partial[0] + partial[2]) + (partial[1] + partial[3]));
    };

    auto update = [&](const float4* key, float decay, float value, float beta) {
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            h[c].x *= decay; h[c].y *= decay;
            h[c].z *= decay; h[c].w *= decay;
        }
        float delta = (value - reduce_row(key)) * beta;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            float4 kv = key[c * 8 + sub_k];
            h[c].x = fmaf(kv.x, delta, h[c].x);
            h[c].y = fmaf(kv.y, delta, h[c].y);
            h[c].z = fmaf(kv.z, delta, h[c].z);
            h[c].w = fmaf(kv.w, delta, h[c].w);
        }
    };

    auto emit_out = [&](int step, int v_row, float out) {
        if (sub_k == 0) {
            __nv_bfloat16 bf = __float2bfloat16_rn(out);
            if constexpr (FUSED_EPILOGUE) {
                sm_o[step][v_row] = bf;
            } else {
                o_bf16[((int64_t)(bos + step) * HV + i_hv) * V + v_row] = bf;
            }
        }
    };

    #pragma unroll
    for (int vt = 0; vt < VTILES; ++vt) {
        const int stage = (STAGES == 2) ? (vt & 1) : 0;
        const int sm_voff = vt * BV + my_row_in_bv;
        const int v_row = cta_v0 + sm_voff;

        // Wait for current tile's cp.async.cg into sm_h[stage], load into registers h[0..3],
        // and immediately issue next tile's cp.async.cg BEFORE pending & seq_len=4 compute!
        if constexpr (PREFETCH_DEPTH == 2 && VTILES > 1) {
            if (idx >= 0) {
                if (vt + 1 < VTILES) {
                    cp_async_wait_group<1>();
                } else {
                    cp_async_wait_group<0>();
                }
            }
            load_tile_from_smem(stage, h);
            if (vt + 2 < VTILES && idx >= 0) {
                cp_async_tile(vt + 2, (vt + 2) & 1);
                cp_async_commit();
            }
        } else {
            if (idx >= 0) {
                cp_async_wait_group<0>();
            }
            load_tile_from_smem(stage, h);
            if constexpr (VTILES > 1) {
                if (vt + 1 < VTILES && idx >= 0) {
                    cp_async_tile(vt + 1, (vt + 1) & 1);
                    cp_async_commit();
                }
            }
        }

        // Pending deferred-commit fold + single streaming writeback to h0_head
        if (idx >= 0 && n_pend > 0) {
            if (n_pend == 3) {
                update(sm_pk[0], sm_pg[0], sm_pv[0][sm_voff], sm_pb[0]);
                update(sm_pk[1], sm_pg[1], sm_pv[1][sm_voff], sm_pb[1]);
                update(sm_pk[2], sm_pg[2], sm_pv[2][sm_voff], sm_pb[2]);
            } else if (n_pend == 4) {
                update(sm_pk[0], sm_pg[0], sm_pv[0][sm_voff], sm_pb[0]);
                update(sm_pk[1], sm_pg[1], sm_pv[1][sm_voff], sm_pb[1]);
                update(sm_pk[2], sm_pg[2], sm_pv[2][sm_voff], sm_pb[2]);
                update(sm_pk[3], sm_pg[3], sm_pv[3][sm_voff], sm_pb[3]);
            } else {
                for (int pt = 0; pt < n_pend && pt < MAX_S; ++pt) {
                    update(sm_pk[pt], sm_pg[pt], sm_pv[pt][sm_voff], sm_pb[pt]);
                }
            }

            float* hp = h0_head + (int64_t)v_row * K;
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                float* p = hp + (c * 8 + sub_k) * 4;
                if constexpr (USE_CS_STORE) st_cs_f4(p, h[c]);
                else *reinterpret_cast<float4*>(p) = h[c];
            }
        }

        // Speculative verify recurrence (overlaps 100% with in-flight vt+1 / vt+2 cp.async.cg!)
        if (seq_len == 4) {
            #pragma unroll
            for (int step = 0; step < 4; ++step) {
                update(sm_vk[step], sm_vg[step], sm_vv[step][sm_voff], sm_vb[step]);
                emit_out(step, v_row, reduce_row(sm_vq[step]));
            }
        } else {
            for (int step = 0; step < seq_len && step < MAX_S; ++step) {
                update(sm_vk[step], sm_vg[step], sm_vv[step][sm_voff], sm_vb[step]);
                emit_out(step, v_row, reduce_row(sm_vq[step]));
            }
        }
    }

    // 4. Optional Fused Epilogue: RMSNormGated(dim=128, SiLU) + TMA-aligned Group-128 FP8 E4M3
    //    Matches `fastpath_cuda.cu::rms_norm_gated_v128_cuda_kernel<W_F32, true, true>` bit-for-bit!
    if constexpr (FUSED_EPILOGUE) {
        __syncthreads();
        if (warp < seq_len && warp < MAX_S) {
            const int step = warp;
            const int64_t tok = (int64_t)bos + step;
            const int64_t col = (int64_t)i_hv * V + lane * 4;

            float4 vx = load_bf16x4_as_f4(&sm_o[step][lane * 4]);
            float4 vz = load_bf16x4_as_f4(z_ptr + tok * stride_z_tok + (int64_t)i_hv * stride_z_h + lane * 4);
            float4 vw;
            if (norm_w_f32) {
                vw = *reinterpret_cast<const float4*>(static_cast<const float*>(norm_w_ptr) + lane * 4);
            } else {
                vw = load_bf16x4_as_f4(static_cast<const __nv_bfloat16*>(norm_w_ptr) + lane * 4);
            }

            const float ss = warp_sum(vx.x * vx.x + vx.y * vx.y + vx.z * vx.z + vx.w * vx.w);
            const float rstd = rsqrtf(ss * (1.0f / 128.0f) + rms_eps);

            auto apply_silu = [](float u) -> float {
                float s = 1.0f / (1.0f + expf(-u));
                return u * s;
            };

            float values[4];
            values[0] = (vx.x * rstd * vw.x) * apply_silu(vz.x);
            values[1] = (vx.y * rstd * vw.y) * apply_silu(vz.y);
            values[2] = (vx.z * rstd * vw.z) * apply_silu(vz.z);
            values[3] = (vx.w * rstd * vw.w) * apply_silu(vz.w);

            float amax = 1e-10f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                values[j] = __bfloat162float(__float2bfloat16_rn(values[j]));
                amax = fmaxf(amax, fabsf(values[j]));
            }
            #pragma unroll
            for (int off = 16; off >= 1; off >>= 1) {
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
            }
            const float factor = __fdividef(448.0f, amax);
            uint32_t packed;
            auto* bytes = reinterpret_cast<__nv_fp8_e4m3*>(&packed);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                bytes[j] = __nv_fp8_e4m3(fminf(values[j] * factor, 448.0f));
            }
            *reinterpret_cast<uint32_t*>(o_fp8_ptr + tok * stride_o_fp8_tok + col) = packed;
            if (lane == 0) {
                o_scales_ptr[(int64_t)i_hv * scale_pitch + tok] = amax * (1.0f / 448.0f);
            }
        }
    }
}

// ============================================================================
// Persistent / Early-Exit All-Layers GDN Deferred Track-Fold Kernel (V7)
//   - Fixed 132 CTAs (1 CTA/SM on H200) instead of 147,456 empty Triton CTAs!
//   - Warp-level `__any_sync` fast exit with ZERO `__syncthreads()` when no
//     slot crosses a radix track boundary (~90 us -> ~2-3 us!).
//   - Full HBM-bandwidth sub-warp-8 persistent fold when >=1 slot crosses!
// ============================================================================
__device__ __forceinline__ bool valid_fold_slot(int64_t slot, int64_t num_slots, int64_t null_block_id) {
    return slot >= 0 && slot < num_slots && slot > null_block_id;
}

__global__ void __launch_bounds__(256, 2)
gdn_track_fold_v7_cuda_kernel(
    float* __restrict__ h0,
    const __nv_bfloat16* __restrict__ rawv_0,
    const __nv_bfloat16* __restrict__ rawk_0,
    const float* __restrict__ g_0,
    const float* __restrict__ beta_0,
    const __nv_bfloat16* __restrict__ rawv_1,
    const __nv_bfloat16* __restrict__ rawk_1,
    const float* __restrict__ g_1,
    const float* __restrict__ beta_1,
    const void* __restrict__ ssm_state_indices, int idx_i64,
    const void* __restrict__ accept_lens, int acc_i64,
    const void* __restrict__ mamba_track_indices, int trk_i64,
    const void* __restrict__ mamba_steps_to_track, int stp_i64,
    const int32_t* __restrict__ pending_accept_lens,
    const int32_t* __restrict__ pending_parity,
    int64_t stride_state_slot,
    int64_t stride_rawv_slot,
    int64_t stride_rawk_slot,
    int64_t stride_g_slot,
    int64_t stride_beta_slot,
    int64_t stride_state_layer,
    int64_t stride_rawv_layer,
    int64_t stride_rawk_layer,
    int64_t stride_g_layer,
    int64_t stride_beta_layer,
    int64_t stride_indices,
    int64_t stride_accept,
    int64_t stride_track,
    int64_t stride_steps,
    int B, int NUM_LAYERS, int H, int HV, int MAX_CACHE_LEN,
    int use_l2norm, int64_t null_block_id, int only_track, int64_t num_slots
) {
    constexpr int K = 128;
    constexpr int V = 128;
    constexpr int BV = 32;
    constexpr int VTILES = 4;
    constexpr int MAX_S = 8;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    // 1. Ultra-fast warp-level early exit (ZERO __syncthreads(), ZERO SMEM writes!)
    bool any_active = false;
    if (only_track) {
        for (int i = lane; i < B; i += 32) {
            const int64_t track_step_i64 = load_index(mamba_steps_to_track, (int64_t)i * stride_steps, stp_i64);
            if (track_step_i64 >= 0 && track_step_i64 < MAX_CACHE_LEN) {
                const int64_t track_idx = load_index(mamba_track_indices, (int64_t)i * stride_track, trk_i64);
                const int64_t state_idx = load_index(ssm_state_indices, (int64_t)i * stride_indices, idx_i64);
                const int64_t n_commit_i64 = load_index(accept_lens, (int64_t)i * stride_accept, acc_i64);
                if (valid_fold_slot(track_idx, num_slots, null_block_id) &&
                    valid_fold_slot(state_idx, num_slots, null_block_id) && n_commit_i64 > 0) {
                    any_active = true;
                }
            }
        }
    } else {
        for (int i = lane; i < B; i += 32) {
            const int64_t state_idx = load_index(ssm_state_indices, (int64_t)i * stride_indices, idx_i64);
            if (valid_fold_slot(state_idx, num_slots, null_block_id) && pending_accept_lens[state_idx] > 0) {
                any_active = true;
            }
        }
    }
    if (!__any_sync(0xffffffffu, any_active)) {
        return;
    }

    // 2. Rare active path: compact active rows in chunks of 256 & persist across (active, layer, hv)
    const int sub_r = lane >> 3;
    const int sub_k = lane & 7;
    const int my_row_in_bv = warp * 4 + sub_r;

    __shared__ int sm_active_rows[256];
    __shared__ int sm_n_active;
    __shared__ __align__(16) float4 sm_h[2][BV][32];
    __shared__ __align__(16) float4 sm_k[MAX_S][32];
    __shared__ float sm_v[MAX_S][V];
    __shared__ float sm_eg[MAX_S];
    __shared__ float sm_bt[MAX_S];

    for (int b_base = 0; b_base < B; b_base += 256) {
        if (tid == 0) {
            int cnt = 0;
            const int b_end = (b_base + 256 < B) ? (b_base + 256) : B;
            for (int i = b_base; i < b_end; ++i) {
                if (only_track) {
                    const int64_t track_step_i64 = load_index(mamba_steps_to_track, (int64_t)i * stride_steps, stp_i64);
                    if (track_step_i64 < 0 || track_step_i64 >= MAX_CACHE_LEN) continue;
                    const int64_t track_idx = load_index(mamba_track_indices, (int64_t)i * stride_track, trk_i64);
                    if (!valid_fold_slot(track_idx, num_slots, null_block_id)) continue;
                    const int64_t state_idx = load_index(ssm_state_indices, (int64_t)i * stride_indices, idx_i64);
                    if (!valid_fold_slot(state_idx, num_slots, null_block_id)) continue;
                    const int64_t n_commit_i64 = load_index(accept_lens, (int64_t)i * stride_accept, acc_i64);
                    if (n_commit_i64 <= 0) continue;
                    sm_active_rows[cnt++] = i;
                } else {
                    const int64_t state_idx = load_index(ssm_state_indices, (int64_t)i * stride_indices, idx_i64);
                    if (!valid_fold_slot(state_idx, num_slots, null_block_id)) continue;
                    if (pending_accept_lens[state_idx] <= 0) continue;
                    sm_active_rows[cnt++] = i;
                }
            }
            sm_n_active = cnt;
        }
        __syncthreads();

        const int n_active = sm_n_active;
        if (n_active == 0) {
            __syncthreads();
            continue;
        }

        const int64_t total_work = (int64_t)n_active * NUM_LAYERS * HV;
        for (int64_t work = blockIdx.x; work < total_work; work += gridDim.x) {
            const int i_hv = (int)(work % HV);
            const int64_t tmp = work / HV;
            const int i_layer = (int)(tmp % NUM_LAYERS);
            const int a_idx = (int)(tmp / NUM_LAYERS);
            const int i_n = sm_active_rows[a_idx];
            const int i_h = i_hv / (HV / H);

            const int64_t state_idx = load_index(ssm_state_indices, (int64_t)i_n * stride_indices, idx_i64);
            if (!valid_fold_slot(state_idx, num_slots, null_block_id)) continue;
            int64_t track_idx = null_block_id;
            int32_t track_step = -1;
            int64_t n_commit_i64 = 0;
            int bank = 0;
            if (only_track) {
                track_idx = load_index(mamba_track_indices, (int64_t)i_n * stride_track, trk_i64);
                if (!valid_fold_slot(track_idx, num_slots, null_block_id)) continue;
                const int64_t track_step_i64 = load_index(mamba_steps_to_track, (int64_t)i_n * stride_steps, stp_i64);
                if (track_step_i64 < 0 || track_step_i64 >= MAX_CACHE_LEN) continue;
                track_step = (int32_t)track_step_i64;
                n_commit_i64 = load_index(accept_lens, (int64_t)i_n * stride_accept, acc_i64);
                bank = 1 - pending_parity[state_idx];
            } else {
                n_commit_i64 = (int64_t)pending_accept_lens[state_idx];
                bank = pending_parity[state_idx];
            }
            if (n_commit_i64 <= 0) continue;
            const int64_t max_commit = (MAX_CACHE_LEN < MAX_S) ? (int64_t)MAX_CACHE_LEN : (int64_t)MAX_S;
            if (n_commit_i64 > max_commit) n_commit_i64 = max_commit;
            const int32_t n_commit = (int32_t)n_commit_i64;

            float* h0_l = h0 + (int64_t)i_layer * stride_state_layer;
            float* h0_state = h0_l + state_idx * stride_state_slot + (int64_t)i_hv * V * K;
            float* h0_track = (only_track && track_idx > null_block_id)
                ? (h0_l + track_idx * stride_state_slot + (int64_t)i_hv * V * K)
                : nullptr;

            const __nv_bfloat16* rv = (bank == 0 ? rawv_0 : rawv_1) + (int64_t)i_layer * stride_rawv_layer + state_idx * stride_rawv_slot;
            const __nv_bfloat16* rk = (bank == 0 ? rawk_0 : rawk_1) + (int64_t)i_layer * stride_rawk_layer + state_idx * stride_rawk_slot;
            const float* rg = (bank == 0 ? g_0 : g_1) + (int64_t)i_layer * stride_g_layer + state_idx * stride_g_slot;
            const float* rb = (bank == 0 ? beta_0 : beta_1) + (int64_t)i_layer * stride_beta_layer + state_idx * stride_beta_slot;

            auto cp_async_tile = [&](int vt, int stage) {
                const int v_row = vt * BV + my_row_in_bv;
                const float* hp = h0_state + (int64_t)v_row * K;
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const int k_vec = c * 8 + sub_k;
                    cp_async_cg_16(&sm_h[stage][my_row_in_bv][k_vec], hp + k_vec * 4);
                }
            };

            // Overlap tile-0 load with k/v/g/beta prep
            cp_async_tile(0, 0);
            cp_async_commit();

            for (int t = warp; t < n_commit; t += 8) {
                float4 bk = load_bf16x4_as_f4(rk + ((int64_t)i_h * MAX_CACHE_LEN + t) * K + lane * 4);
                if (use_l2norm) {
                    bk = normalize(bk);
                }
                sm_k[t][lane] = bk;
                load_v_tile_to_smem<V, false>(
                    rv + ((int64_t)i_hv * MAX_CACHE_LEN + t) * V,
                    nullptr, sm_v[t], lane, false
                );
                if (lane == 0) {
                    sm_eg[t] = triton_exp(rg[(int64_t)i_hv * MAX_CACHE_LEN + t]);
                    sm_bt[t] = rb[(int64_t)i_hv * MAX_CACHE_LEN + t];
                }
            }
            __syncthreads();

            float4 h[4];
            #pragma unroll
            for (int vt = 0; vt < VTILES; ++vt) {
                const int stage = vt & 1;
                const int v_row = vt * BV + my_row_in_bv;

                cp_async_wait_group<0>();
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    h[c] = sm_h[stage][my_row_in_bv][c * 8 + sub_k];
                }
                if (vt + 1 < VTILES) {
                    cp_async_tile(vt + 1, (vt + 1) & 1);
                    cp_async_commit();
                }

                for (int t = 0; t < n_commit; ++t) {
                    const float decay = sm_eg[t];
                    const float beta = sm_bt[t];
                    const float val = sm_v[t][v_row];
                    const float4* key = sm_k[t];

                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        h[c].x *= decay; h[c].y *= decay;
                        h[c].z *= decay; h[c].w *= decay;
                    }
                    float partial[4];
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        partial[c] = dot4(h[c], key[c * 8 + sub_k]);
                    }
                    const float d = sub8_sum((partial[0] + partial[2]) + (partial[1] + partial[3]));
                    const float delta = (val - d) * beta;
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        float4 kv = key[c * 8 + sub_k];
                        h[c].x = fmaf(kv.x, delta, h[c].x);
                        h[c].y = fmaf(kv.y, delta, h[c].y);
                        h[c].z = fmaf(kv.z, delta, h[c].z);
                        h[c].w = fmaf(kv.w, delta, h[c].w);
                    }

                    if (only_track && t == track_step && h0_track != nullptr) {
                        float* ht = h0_track + (int64_t)v_row * K;
                        #pragma unroll
                        for (int c = 0; c < 4; ++c) {
                            st_cs_f4(ht + (c * 8 + sub_k) * 4, h[c]);
                        }
                    }
                }

                float* hp = h0_state + (int64_t)v_row * K;
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    st_cs_f4(hp + (c * 8 + sub_k) * 4, h[c]);
                }
            }
            __syncthreads();
        }
        __syncthreads();
    }
}

}  // namespace gdn_v7

extern "C" int launch_gdn_verify_v7_bounded(
    int cfg, int use_l2norm, int fused_epilogue,
    int bs, int H, int HV, int MAX_C,
    const void* A_log, int a_log_f32,
    const void* a, int a_f32,
    const void* dt_bias, int dt_f32,
    float sp_beta, float sp_thresh,
    const void* q, const void* k, const void* v,
    const void* b, int b_f32,
    void* o_bf16,
    float* h0, const void* h0_idx, int h0_idx_i64, int64_t stride_h0,
    const void* cu, int cu_i64, float scale,
    int64_t sqt, int64_t sqh,
    int64_t skt, int64_t skh,
    int64_t svt, int64_t svh,
    int64_t sbt, int64_t sat,
    void* rv0, void* rk0, float* g0, float* bt0,
    int64_t srv, int64_t srk, int64_t sg, int64_t sbt_s,
    void* rv1, void* rk1, float* g1, float* bt1,
    const int32_t* pend, const int32_t* par,
    const void* z_ptr, int64_t stride_z_tok, int64_t stride_z_h,
    const void* norm_w_ptr, int norm_w_f32,
    void* o_fp8_ptr, int64_t stride_o_fp8_tok,
    float* o_scales_ptr, int scale_pitch, float rms_eps,
    int64_t num_slots, int64_t total_tokens, void* stream
) {
    if (bs <= 0 || H <= 0 || HV <= 0 || (HV % H) != 0 || MAX_C > 4 || total_tokens < 0) {
        return (int)cudaErrorInvalidValue;
    }
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);

    #define RUN_GDN_V7(W, VT, PD, CS, FUSED, MC) do { \
        dim3 grid(128 / ((W) * 4 * (VT)), bs * HV); \
        dim3 block((W) * 32); \
        gdn_v7::gdn_verify_v7_sub8_cuda_kernel<W, VT, PD, CS, FUSED, MC><<<grid, block, 0, st>>>( \
            A_log, a_log_f32, a, a_f32, dt_bias, dt_f32, sp_beta, sp_thresh, \
            (const __nv_bfloat16*)q, (const __nv_bfloat16*)k, (const __nv_bfloat16*)v, \
            b, b_f32, (__nv_bfloat16*)o_bf16, \
            h0, num_slots, h0_idx, h0_idx_i64, stride_h0, cu, cu_i64, scale, \
            sqt, sqh, skt, skh, svt, svh, sbt, sat, \
            (__nv_bfloat16*)rv0, (__nv_bfloat16*)rk0, g0, bt0, srv, srk, sg, sbt_s, \
            (__nv_bfloat16*)rv1, (__nv_bfloat16*)rk1, g1, bt1, pend, par, MAX_C, H, HV, use_l2norm, \
            (const __nv_bfloat16*)z_ptr, stride_z_tok, stride_z_h, \
            norm_w_ptr, norm_w_f32, (uint8_t*)o_fp8_ptr, stride_o_fp8_tok, \
            o_scales_ptr, scale_pitch, rms_eps, total_tokens); \
    } while (0)

    if (fused_epilogue) {
        switch (cfg) {
            case 0: RUN_GDN_V7(8, 4, 1, true,  true, 3); break;
            case 1: RUN_GDN_V7(8, 4, 2, true,  true, 3); break;
            case 2: RUN_GDN_V7(8, 4, 2, false, true, 3); break;
            case 3: RUN_GDN_V7(8, 4, 2, true,  true, 4); break;
            case 6: RUN_GDN_V7(4, 8, 2, true,  true, 6); break;
            case 7: RUN_GDN_V7(4, 8, 1, true,  true, 6); break;
            default:
                return (int)cudaErrorInvalidValue;
        }
    } else {
        switch (cfg) {
            case 0: RUN_GDN_V7(8, 4, 1, true,  false, 3); break;
            case 1: RUN_GDN_V7(8, 4, 2, true,  false, 3); break;
            case 2: RUN_GDN_V7(8, 4, 2, false, false, 3); break;
            case 3: RUN_GDN_V7(8, 4, 2, true,  false, 4); break;
            case 4: RUN_GDN_V7(8, 2, 1, true,  false, 4); break;
            case 5: RUN_GDN_V7(8, 1, 1, true,  false, 4); break;
            case 6: RUN_GDN_V7(4, 8, 2, true,  false, 6); break;
            case 7: RUN_GDN_V7(4, 8, 1, true,  false, 6); break;
            default: RUN_GDN_V7(8, 4, 2, true, false, 3); break;
        }
    }
    #undef RUN_GDN_V7
    return (int)cudaGetLastError();
}

// Legacy dense-batch ABI. Arbitrary pool IDs use the bounded entry point above.
extern "C" int launch_gdn_verify_v7_raw(
    int cfg, int use_l2norm, int fused_epilogue,
    int bs, int H, int HV, int MAX_C,
    const void* A_log, int a_log_f32,
    const void* a, int a_f32,
    const void* dt_bias, int dt_f32,
    float sp_beta, float sp_thresh,
    const void* q, const void* k, const void* v,
    const void* b, int b_f32,
    void* o_bf16,
    float* h0, const void* h0_idx, int h0_idx_i64, int64_t stride_h0,
    const void* cu, int cu_i64, float scale,
    int64_t sqt, int64_t sqh,
    int64_t skt, int64_t skh,
    int64_t svt, int64_t svh,
    int64_t sbt, int64_t sat,
    void* rv0, void* rk0, float* g0, float* bt0,
    int64_t srv, int64_t srk, int64_t sg, int64_t sbt_s,
    void* rv1, void* rk1, float* g1, float* bt1,
    const int32_t* pend, const int32_t* par,
    const void* z_ptr, int64_t stride_z_tok, int64_t stride_z_h,
    const void* norm_w_ptr, int norm_w_f32,
    void* o_fp8_ptr, int64_t stride_o_fp8_tok,
    float* o_scales_ptr, int scale_pitch, float rms_eps,
    void* stream
) {
    return launch_gdn_verify_v7_bounded(
        cfg, use_l2norm, fused_epilogue, bs, H, HV, MAX_C, A_log, a_log_f32, a, a_f32, dt_bias,
        dt_f32, sp_beta, sp_thresh, q, k, v, b, b_f32, o_bf16, h0, h0_idx, h0_idx_i64,
        stride_h0, cu, cu_i64, scale, sqt, sqh, skt, skh, svt, svh, sbt, sat, rv0, rk0, g0, bt0,
        srv, srk, sg, sbt_s, rv1, rk1, g1, bt1, pend, par, z_ptr, stride_z_tok, stride_z_h,
        norm_w_ptr, norm_w_f32, o_fp8_ptr, stride_o_fp8_tok, o_scales_ptr, scale_pitch, rms_eps,
        bs, (int64_t)bs * 4, stream
    );
}

extern "C" int launch_gdn_track_fold_v7_bounded(
    int num_ctas,
    float* h0,
    const void* rawv_0, const void* rawk_0, const float* g_0, const float* beta_0,
    const void* rawv_1, const void* rawk_1, const float* g_1, const float* beta_1,
    const void* ssm_state_indices, int idx_i64,
    const void* accept_lens, int acc_i64,
    const void* mamba_track_indices, int trk_i64,
    const void* mamba_steps_to_track, int stp_i64,
    const int32_t* pending_accept_lens,
    const int32_t* pending_parity,
    int64_t stride_state_slot,
    int64_t stride_rawv_slot,
    int64_t stride_rawk_slot,
    int64_t stride_g_slot,
    int64_t stride_beta_slot,
    int64_t stride_state_layer,
    int64_t stride_rawv_layer,
    int64_t stride_rawk_layer,
    int64_t stride_g_layer,
    int64_t stride_beta_layer,
    int64_t stride_indices,
    int64_t stride_accept,
    int64_t stride_track,
    int64_t stride_steps,
    int B, int NUM_LAYERS, int H, int HV, int MAX_CACHE_LEN,
    int use_l2norm, int64_t null_block_id, int only_track,
    int64_t num_slots, void* stream
) {
    if (B <= 0 || NUM_LAYERS <= 0 || H <= 0 || HV <= 0 || (HV % H) != 0 || MAX_CACHE_LEN > 8) {
        return (int)cudaErrorInvalidValue;
    }
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    const int grid_x = (num_ctas > 0) ? num_ctas : 132;
    gdn_v7::gdn_track_fold_v7_cuda_kernel<<<dim3(grid_x), dim3(256), 0, st>>>(
        h0,
        (const __nv_bfloat16*)rawv_0, (const __nv_bfloat16*)rawk_0, g_0, beta_0,
        (const __nv_bfloat16*)rawv_1, (const __nv_bfloat16*)rawk_1, g_1, beta_1,
        ssm_state_indices, idx_i64,
        accept_lens, acc_i64,
        mamba_track_indices, trk_i64,
        mamba_steps_to_track, stp_i64,
        pending_accept_lens, pending_parity,
        stride_state_slot, stride_rawv_slot, stride_rawk_slot, stride_g_slot, stride_beta_slot,
        stride_state_layer, stride_rawv_layer, stride_rawk_layer, stride_g_layer, stride_beta_layer,
        stride_indices, stride_accept, stride_track, stride_steps,
        B, NUM_LAYERS, H, HV, MAX_CACHE_LEN,
        use_l2norm, null_block_id, only_track, num_slots
    );
    return (int)cudaGetLastError();
}

// Legacy dense-batch ABI. Arbitrary pool IDs use the bounded entry point above.
extern "C" int launch_gdn_track_fold_v7_raw(
    int num_ctas,
    float* h0,
    const void* rawv_0, const void* rawk_0, const float* g_0, const float* beta_0,
    const void* rawv_1, const void* rawk_1, const float* g_1, const float* beta_1,
    const void* ssm_state_indices, int idx_i64,
    const void* accept_lens, int acc_i64,
    const void* mamba_track_indices, int trk_i64,
    const void* mamba_steps_to_track, int stp_i64,
    const int32_t* pending_accept_lens,
    const int32_t* pending_parity,
    int64_t stride_state_slot,
    int64_t stride_rawv_slot,
    int64_t stride_rawk_slot,
    int64_t stride_g_slot,
    int64_t stride_beta_slot,
    int64_t stride_state_layer,
    int64_t stride_rawv_layer,
    int64_t stride_rawk_layer,
    int64_t stride_g_layer,
    int64_t stride_beta_layer,
    int64_t stride_indices,
    int64_t stride_accept,
    int64_t stride_track,
    int64_t stride_steps,
    int B, int NUM_LAYERS, int H, int HV, int MAX_CACHE_LEN,
    int use_l2norm, int64_t null_block_id, int only_track,
    void* stream
) {
    return launch_gdn_track_fold_v7_bounded(
        num_ctas, h0, rawv_0, rawk_0, g_0, beta_0, rawv_1, rawk_1, g_1, beta_1,
        ssm_state_indices, idx_i64, accept_lens, acc_i64, mamba_track_indices, trk_i64,
        mamba_steps_to_track, stp_i64, pending_accept_lens, pending_parity, stride_state_slot,
        stride_rawv_slot, stride_rawk_slot, stride_g_slot, stride_beta_slot, stride_state_layer,
        stride_rawv_layer, stride_rawk_layer, stride_g_layer, stride_beta_layer, stride_indices,
        stride_accept, stride_track, stride_steps, B, NUM_LAYERS, H, HV, MAX_CACHE_LEN,
        use_l2norm, null_block_id, only_track, B, stream
    );
}
"""

_GDN_V7_CUDA_SRC = _GDN_V7_KERNELS_CU

_GDN_V7_LIB: Optional[ctypes.CDLL] = None
_LAST_PTXAS_LOG: str = ""

_LAUNCH_VERIFY_V7_ARGTYPES = [
    ctypes.c_int, ctypes.c_int, ctypes.c_int,                                           # cfg, use_l2norm, fused_epilogue
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,                             # bs, H, HV, MAX_C
    ctypes.c_void_p, ctypes.c_int,                                                      # A_log, a_log_f32
    ctypes.c_void_p, ctypes.c_int,                                                      # a, a_f32
    ctypes.c_void_p, ctypes.c_int,                                                      # dt_bias, dt_f32
    ctypes.c_float, ctypes.c_float,                                                     # sp_beta, sp_thresh
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,                                  # q, k, v
    ctypes.c_void_p, ctypes.c_int,                                                      # b, b_f32
    ctypes.c_void_p,                                                                    # o_bf16
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int64,                     # h0, h0_idx, h0_idx_i64, stride_h0
    ctypes.c_void_p, ctypes.c_int, ctypes.c_float,                                      # cu, cu_i64, scale
    ctypes.c_int64, ctypes.c_int64,                                                     # sqt, sqh
    ctypes.c_int64, ctypes.c_int64,                                                     # skt, skh
    ctypes.c_int64, ctypes.c_int64,                                                     # svt, svh
    ctypes.c_int64, ctypes.c_int64,                                                     # sbt, sat
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,                 # rv0, rk0, g0, bt0
    ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,                     # srv, srk, sg, sbt_s
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,                 # rv1, rk1, g1, bt1
    ctypes.c_void_p, ctypes.c_void_p,                                                   # pend, par
    ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64,                                    # z_ptr, stride_z_tok, stride_z_h
    ctypes.c_void_p, ctypes.c_int,                                                      # norm_w_ptr, norm_w_f32
    ctypes.c_void_p, ctypes.c_int64,                                                    # o_fp8_ptr, stride_o_fp8_tok
    ctypes.c_void_p, ctypes.c_int, ctypes.c_float,                                      # o_scales_ptr, scale_pitch, rms_eps
    ctypes.c_void_p,                                                                    # stream
]

_LAUNCH_TRACK_FOLD_V7_ARGTYPES = [
    ctypes.c_int,                                                                       # num_ctas
    ctypes.c_void_p,                                                                    # h0
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,                 # rawv_0, rawk_0, g_0, beta_0
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,                 # rawv_1, rawk_1, g_1, beta_1
    ctypes.c_void_p, ctypes.c_int,                                                      # ssm_state_indices, idx_i64
    ctypes.c_void_p, ctypes.c_int,                                                      # accept_lens, acc_i64
    ctypes.c_void_p, ctypes.c_int,                                                      # mamba_track_indices, trk_i64
    ctypes.c_void_p, ctypes.c_int,                                                      # mamba_steps_to_track, stp_i64
    ctypes.c_void_p, ctypes.c_void_p,                                                   # pending_accept_lens, pending_parity
    ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,     # slot strides
    ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,     # layer strides
    ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,                     # indices/accept/track/steps strides
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,               # B, NUM_LAYERS, H, HV, MAX_CACHE_LEN
    ctypes.c_int, ctypes.c_int64, ctypes.c_int,                                         # use_l2norm, null_block_id, only_track
    ctypes.c_void_p,                                                                    # stream
]


def get_cuda_source() -> str:
    """Return the pure CUDA source string compiled directly by `nvcc`."""
    return _GDN_V7_CUDA_SRC


def get_pure_kernels_source() -> str:
    """Return the pure CUDA kernels source (zero PyTorch headers) for ptxas auditing."""
    return _GDN_V7_KERNELS_CU


def get_last_ptxas_log() -> str:
    """Return the captured `ptxas -v` compiler log from the latest build/load."""
    return _LAST_PTXAS_LOG


_V7_EXTRA_NVCC_FLAGS: Tuple[str, ...] = ("-Xptxas=-v", "--expt-relaxed-constexpr")


def get_extension_hash() -> str:
    """Deterministic short SHA256 hash of CUDA source + nvcc flags for cache isolation."""
    return compute_cuda_cache_key(
        _GDN_V7_CUDA_SRC,
        arch="sm_90a",
        extra_nvcc_flags=_V7_EXTRA_NVCC_FLAGS,
    )


def _nvcc_build_cmd(cu_path: Path, so_path: Path, *, nvcc_bin: Optional[str] = None) -> List[str]:
    """Construct the direct `nvcc --shared` command line (no `--use_fast_math`)."""
    return build_nvcc_cmd(
        cu_path,
        so_path,
        arch="sm_90a",
        extra_nvcc_flags=_V7_EXTRA_NVCC_FLAGS,
        allow_fast_math=False,
        nvcc_bin=nvcc_bin,
    )


def _configure_lib_signatures(lib: ctypes.CDLL) -> ctypes.CDLL:
    lib.launch_gdn_verify_v7_raw.argtypes = list(_LAUNCH_VERIFY_V7_ARGTYPES)
    lib.launch_gdn_verify_v7_raw.restype = ctypes.c_int
    lib.launch_gdn_verify_v7_bounded.argtypes = (
        _LAUNCH_VERIFY_V7_ARGTYPES[:-1] + [ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p]
    )
    lib.launch_gdn_verify_v7_bounded.restype = ctypes.c_int
    lib.launch_gdn_track_fold_v7_raw.argtypes = list(_LAUNCH_TRACK_FOLD_V7_ARGTYPES)
    lib.launch_gdn_track_fold_v7_raw.restype = ctypes.c_int
    lib.launch_gdn_track_fold_v7_bounded.argtypes = _LAUNCH_TRACK_FOLD_V7_ARGTYPES[:-1] + [ctypes.c_int64, ctypes.c_void_p]
    lib.launch_gdn_track_fold_v7_bounded.restype = ctypes.c_int
    return lib


def load_gdn_v7_lib(
    *,
    verbose: bool = False,
    force_rebuild: bool = False,
    nvcc_bin: Optional[str] = None,
) -> ctypes.CDLL:
    """Compile (once, file-locked) and load the pure SM90a CUDA `.so` via `ctypes.CDLL`."""
    global _GDN_V7_LIB, _LAST_PTXAS_LOG
    if _GDN_V7_LIB is not None and not force_rebuild:
        return _GDN_V7_LIB

    cache_dir = Path(os.environ.get("GDN_V7_BUILD_DIR", "/tmp/gdn_verify_v7_proto_build"))
    lib, build_log = build_and_load_cuda_so(
        "gdn_verify_v7_sm90a",
        _GDN_V7_CUDA_SRC,
        build_dir=cache_dir,
        extra_nvcc_flags=_V7_EXTRA_NVCC_FLAGS,
        arch="sm_90a",
        allow_fast_math=False,
        force_rebuild=force_rebuild,
        configure_fn=_configure_lib_signatures,
        nvcc_bin=nvcc_bin,
    )
    _LAST_PTXAS_LOG = build_log
    if verbose and build_log:
        print(build_log, flush=True)
    _GDN_V7_LIB = lib
    return lib


# Backward-compatible alias
load_gdn_v7_extension = load_gdn_v7_lib


def parse_ptxas_log(log_text: str) -> List[Dict[str, Any]]:
    """Parse `ptxas -v` compiler output into per-kernel register/SMEM/spill records."""
    records: List[Dict[str, Any]] = []
    cur: Optional[Dict[str, Any]] = None
    fn_re = re.compile(r"Compiling entry function '([^']+)'")
    stack_re = re.compile(
        r"(\d+)\s+bytes stack frame,\s+(\d+)\s+bytes spill stores,\s+(\d+)\s+bytes spill loads"
    )
    reg_re = re.compile(r"Used\s+(\d+)\s+registers(?:,\s+used\s+(\d+)\s+barriers)?")
    smem_re = re.compile(r"(\d+)\s+bytes smem")

    for line in log_text.splitlines():
        m_fn = fn_re.search(line)
        if m_fn:
            cur = {
                "function": m_fn.group(1),
                "registers": 0,
                "smem_bytes": 0,
                "stack_bytes": 0,
                "spill_stores": 0,
                "spill_loads": 0,
            }
            records.append(cur)
            continue
        if cur is None:
            continue
        m_st = stack_re.search(line)
        if m_st:
            cur["stack_bytes"] = int(m_st.group(1))
            cur["spill_stores"] = int(m_st.group(2))
            cur["spill_loads"] = int(m_st.group(3))
        m_rg = reg_re.search(line)
        if m_rg:
            cur["registers"] = int(m_rg.group(1))
        m_sm = smem_re.search(line)
        if m_sm:
            cur["smem_bytes"] = int(m_sm.group(1))
    return records


def audit_ptxas_spills(nvcc_bin: Optional[str] = None) -> Tuple[str, List[Dict[str, Any]]]:
    """Compile `_GDN_V7_KERNELS_CU` to a temporary cubin with `-Xptxas=-v` and return parsed stats."""
    nvcc = find_nvcc(nvcc_bin)
    if not os.path.exists(nvcc):
        raise FileNotFoundError(f"nvcc not found at {nvcc}")
    with tempfile.TemporaryDirectory(prefix="gdn_v7_ptxas_") as tmp:
        cu_path = Path(tmp) / "gdn_v7_kernels.cu"
        cubin_path = Path(tmp) / "gdn_v7_kernels.cubin"
        cu_path.write_text(_GDN_V7_KERNELS_CU, encoding="utf-8")
        cmd = [
            nvcc,
            "-cubin",
            *EXTRA_CUDA_CFLAGS,
            str(cu_path),
            "-o",
            str(cubin_path),
        ]
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=True)
        log = (proc.stdout or "") + "\n" + (proc.stderr or "")
        return log, parse_ptxas_log(log)


def _validate_verify_tensors(
    *,
    q: Tensor,
    k: Tensor,
    v: Tensor,
    ssm_states: Tensor,
    rawv_0: Tensor,
    rawk_0: Tensor,
    g_0: Tensor,
    beta_0: Tensor,
) -> Tuple[int, int, int, int]:
    if k.ndim != 4 or v.ndim != 4 or q.ndim != 4:
        raise ValueError(f"Expected 4D (1, T, H/HV, D) q/k/v, got {q.shape}, {k.shape}, {v.shape}")
    if q.shape[0] != 1 or k.shape[0] != 1 or v.shape[0] != 1:
        raise ValueError("Expected leading batch dim == 1 for varlen packed q/k/v")
    H, K = int(k.shape[2]), int(k.shape[3])
    HV, V = int(v.shape[2]), int(v.shape[3])
    if K != 128 or V != 128:
        raise ValueError(f"gdn_verify_v7 requires K=128, V=128, got K={K}, V={V}")
    if HV % H != 0:
        raise ValueError(f"HV ({HV}) must be divisible by H ({H})")
    max_cache_len = int(rawv_0.shape[-2])
    if max_cache_len > 4:
        raise ValueError(f"gdn_verify_v7 requires MAX_CACHE_LEN <= 4, got {max_cache_len}")
    if ssm_states.dtype != torch.float32:
        raise ValueError(f"Lossless FP32 SSM required; got ssm_states.dtype={ssm_states.dtype}")
    if (ssm_states.stride(0) & 3) != 0 or (ssm_states.data_ptr() & 15) != 0:
        raise ValueError("ssm_states must be 16-byte aligned for cp.async.cg.shared.global")
    if ssm_states.stride(-1) != 1 or ssm_states.stride(-2) != 128 or ssm_states.stride(-3) != 128 * 128:
        raise ValueError(f"Unexpected ssm_states strides: {ssm_states.stride()}")
    if (q.stride(1) & 3) != 0 or (k.stride(1) & 3) != 0 or (v.stride(1) & 3) != 0:
        raise ValueError("q/k/v token strides must be multiples of 4 for vectorized BF16 loads")
    if (rawv_0.stride(0) & 3) != 0 or (rawk_0.stride(0) & 3) != 0:
        raise ValueError("rawv/rawk slot strides must be multiples of 4")
    if g_0.dtype != torch.float32 or beta_0.dtype != torch.float32:
        raise ValueError("g_0/beta_0 must be float32")
    return H, HV, K, V


def launch_gdn_verify_v7_direct(
    lib: ctypes.CDLL,
    *,
    cfg_id: int,
    use_l2norm: bool,
    fused_epilogue: bool,
    A_log: Tensor,
    a: Tensor,
    dt_bias: Tensor,
    softplus_beta: float,
    softplus_threshold: float,
    q: Tensor,
    k: Tensor,
    v: Tensor,
    b: Tensor,
    o_bf16: Optional[Tensor],
    ssm_states: Tensor,
    cache_indices: Tensor,
    cu_seqlens: Tensor,
    scale: float,
    rawv_0: Tensor,
    rawk_0: Tensor,
    g_0: Tensor,
    beta_0: Tensor,
    rawv_1: Tensor,
    rawk_1: Tensor,
    g_1: Tensor,
    beta_1: Tensor,
    pending_accept_lens: Tensor,
    pending_parity: Tensor,
    z3: Optional[Tensor] = None,
    norm_weight: Optional[Tensor] = None,
    o_fp8: Optional[Tensor] = None,
    o_scales: Optional[Tensor] = None,
    rms_eps: float = 1e-6,
) -> None:
    """Low-overhead ctypes launcher suitable for CUDA Graph capture."""
    bs = int(cu_seqlens.shape[0]) - 1
    H = int(k.shape[2])
    HV = int(v.shape[2])
    max_c = int(rawv_0.shape[-2])
    stride_a = int(a.stride(1) if a.ndim == 4 else a.stride(-2))
    stride_b = int(b.stride(-2))
    stream = torch.cuda.current_stream(q.device).cuda_stream

    rc = lib.launch_gdn_verify_v7_bounded(
        int(cfg_id),
        1 if use_l2norm else 0,
        1 if fused_epilogue else 0,
        bs, H, HV, max_c,
        A_log.data_ptr(), 1 if A_log.dtype == torch.float32 else 0,
        a.data_ptr(), 1 if a.dtype == torch.float32 else 0,
        dt_bias.data_ptr(), 1 if dt_bias.dtype == torch.float32 else 0,
        float(softplus_beta), float(softplus_threshold),
        q.data_ptr(), k.data_ptr(), v.data_ptr(),
        b.data_ptr(), 1 if b.dtype == torch.float32 else 0,
        o_bf16.data_ptr() if o_bf16 is not None else 0,
        ssm_states.data_ptr(),
        cache_indices.data_ptr(), 1 if cache_indices.dtype == torch.int64 else 0,
        int(ssm_states.stride(0)),
        cu_seqlens.data_ptr(), 1 if cu_seqlens.dtype == torch.int64 else 0,
        float(scale),
        int(q.stride(1)), int(q.stride(2)),
        int(k.stride(1)), int(k.stride(2)),
        int(v.stride(1)), int(v.stride(2)),
        stride_b, stride_a,
        rawv_0.data_ptr(), rawk_0.data_ptr(), g_0.data_ptr(), beta_0.data_ptr(),
        int(rawv_0.stride(0)), int(rawk_0.stride(0)), int(g_0.stride(0)), int(beta_0.stride(0)),
        rawv_1.data_ptr(), rawk_1.data_ptr(), g_1.data_ptr(), beta_1.data_ptr(),
        pending_accept_lens.data_ptr(), pending_parity.data_ptr(),
        z3.data_ptr() if z3 is not None else 0,
        int(z3.stride(0)) if z3 is not None else 0,
        int(z3.stride(1)) if (z3 is not None and z3.ndim == 3) else 128,
        norm_weight.data_ptr() if norm_weight is not None else 0,
        1 if (norm_weight is not None and norm_weight.dtype == torch.float32) else 0,
        o_fp8.data_ptr() if o_fp8 is not None else 0,
        int(o_fp8.stride(0)) if o_fp8 is not None else 0,
        o_scales.data_ptr() if o_scales is not None else 0,
        int(o_scales.shape[1]) if o_scales is not None else 0,
        float(rms_eps),
        min(
            ssm_states.shape[0],
            rawv_0.shape[0],
            rawk_0.shape[0],
            g_0.shape[0],
            beta_0.shape[0],
            rawv_1.shape[0],
            rawk_1.shape[0],
            g_1.shape[0],
            beta_1.shape[0],
            pending_accept_lens.shape[0],
            pending_parity.shape[0],
        ),
        int(v.shape[1]),
        ctypes.c_void_p(stream),
    )
    if rc != 0:
        raise RuntimeError(f"launch_gdn_verify_v7_bounded failed with cudaError={rc}")


def run_gdn_verify_v7(
    *,
    A_log: Tensor,
    a: Tensor,
    dt_bias: Tensor,
    q: Tensor,
    k: Tensor,
    v: Tensor,
    b: Tensor,
    ssm_states: Tensor,
    cache_indices: Tensor,
    cu_seqlens: Tensor,
    rawv_0: Tensor,
    rawk_0: Tensor,
    g_0: Tensor,
    beta_0: Tensor,
    rawv_1: Tensor,
    rawk_1: Tensor,
    g_1: Tensor,
    beta_1: Tensor,
    pending_accept_lens: Tensor,
    pending_parity: Tensor,
    softplus_beta: float = 1.0,
    softplus_threshold: float = 20.0,
    use_qk_l2norm_in_kernel: bool = True,
    cfg: Optional[int] = None,
    out: Optional[Tensor] = None,
    # Optional fused epilogue: RMSNormGated(dim=128, SiLU) + TMA-aligned Group-128 FP8 E4M3
    fused_epilogue: bool = False,
    z: Optional[Tensor] = None,
    norm_weight: Optional[Tensor] = None,
    rms_eps: float = 1e-6,
    o_fp8: Optional[Tensor] = None,
    o_scales: Optional[Tensor] = None,
) -> Any:
    """Run GDN Verify V7 (unfused BF16 output OR fused RMSNormGated+Group-128 FP8).

    Returns:
      - If `fused_epilogue=False`: BF16 tensor `o` of shape `(1, T, HV, 128)`.
      - If `fused_epilogue=True`: `(q_fp8[:T], s_col.t()[:T])` matching
        `fp8_quant_fusion.fused_rms_norm_gated_group128_fp8` (DeepGEMM TMA-aligned layout).
    """
    H, HV, K, _ = _validate_verify_tensors(
        q=q, k=k, v=v, ssm_states=ssm_states,
        rawv_0=rawv_0, rawk_0=rawk_0, g_0=g_0, beta_0=beta_0,
    )
    bs = int(cu_seqlens.shape[0]) - 1
    total_tokens = int(v.shape[1])
    scale = float(K ** -0.5)
    cfg_id = select_v7_cfg(bs, HV, fused=fused_epilogue) if cfg is None else int(cfg)
    if cfg_id not in V7_CONFIGS:
        raise ValueError(f"Unknown V7 cfg={cfg_id}; valid: {sorted(V7_CONFIGS)}")

    lib = load_gdn_v7_lib()

    if not fused_epilogue:
        o_buf = q.new_empty(*v.shape) if out is None else out
        launch_gdn_verify_v7_direct(
            lib,
            cfg_id=cfg_id,
            use_l2norm=bool(use_qk_l2norm_in_kernel),
            fused_epilogue=False,
            A_log=A_log, a=a, dt_bias=dt_bias,
            softplus_beta=float(softplus_beta), softplus_threshold=float(softplus_threshold),
            q=q, k=k, v=v, b=b, o_bf16=o_buf,
            ssm_states=ssm_states, cache_indices=cache_indices, cu_seqlens=cu_seqlens, scale=scale,
            rawv_0=rawv_0, rawk_0=rawk_0, g_0=g_0, beta_0=beta_0,
            rawv_1=rawv_1, rawk_1=rawk_1, g_1=g_1, beta_1=beta_1,
            pending_accept_lens=pending_accept_lens, pending_parity=pending_parity,
        )
        return o_buf

    if not V7_CONFIGS[cfg_id]["supports_fused"]:
        raise ValueError(
            f"cfg={cfg_id} ({V7_CONFIGS[cfg_id]['name']}) has CTA_V={V7_CONFIGS[cfg_id]['cta_v']} != 128; "
            f"fused RMSNormGated+FP8 epilogue requires 1 CTA/head (CTA_V == 128)."
        )
    if z is None or norm_weight is None:
        raise ValueError("fused_epilogue=True requires `z` and `norm_weight` tensors")

    z3 = z.view(total_tokens, HV, 128) if z.ndim == 2 else z
    if z3.shape != (total_tokens, HV, 128):
        raise ValueError(f"Expected z shape {(total_tokens, HV, 128)}, got {z3.shape}")
    if z3.dtype != torch.bfloat16 or z3.stride(-1) != 1 or (z3.stride(0) & 3) != 0 or (z3.data_ptr() & 7) != 0:
        raise ValueError("z must be BF16 with contiguous last dim=128, token stride % 4 == 0, 8B aligned")
    if norm_weight.numel() != 128 or not norm_weight.is_contiguous() or (norm_weight.data_ptr() & 15) != 0:
        raise ValueError("norm_weight must be contiguous 128-element float32/bfloat16, 16B aligned")

    m_pad = (total_tokens + 3) & ~3
    q_buf = (
        torch.empty((m_pad, HV * 128), dtype=torch.float8_e4m3fn, device=q.device)
        if o_fp8 is None
        else o_fp8
    )
    s_col = (
        torch.empty((HV, m_pad), dtype=torch.float32, device=q.device)
        if o_scales is None
        else o_scales
    )
    launch_gdn_verify_v7_direct(
        lib,
        cfg_id=cfg_id,
        use_l2norm=bool(use_qk_l2norm_in_kernel),
        fused_epilogue=True,
        A_log=A_log, a=a, dt_bias=dt_bias,
        softplus_beta=float(softplus_beta), softplus_threshold=float(softplus_threshold),
        q=q, k=k, v=v, b=b, o_bf16=None,
        ssm_states=ssm_states, cache_indices=cache_indices, cu_seqlens=cu_seqlens, scale=scale,
        rawv_0=rawv_0, rawk_0=rawk_0, g_0=g_0, beta_0=beta_0,
        rawv_1=rawv_1, rawk_1=rawk_1, g_1=g_1, beta_1=beta_1,
        pending_accept_lens=pending_accept_lens, pending_parity=pending_parity,
        z3=z3, norm_weight=norm_weight, o_fp8=q_buf, o_scales=s_col, rms_eps=float(rms_eps),
    )
    return q_buf[:total_tokens], s_col.t()[:total_tokens]


def run_gdn_track_fold_v7(
    *,
    h0: Tensor,
    rawv_0: Tensor,
    rawk_0: Tensor,
    g_0: Tensor,
    beta_0: Tensor,
    rawv_1: Tensor,
    rawk_1: Tensor,
    g_1: Tensor,
    beta_1: Tensor,
    ssm_state_indices: Tensor,
    accept_lens: Tensor,
    mamba_track_indices: Tensor,
    mamba_steps_to_track: Tensor,
    pending_accept_lens: Tensor,
    pending_parity: Tensor,
    use_qk_l2norm_in_kernel: bool = True,
    null_block_id: int = -1,
    only_track: bool = True,
    num_ctas: int = DEFAULT_TRACK_FOLD_CTAS,
    lib: Optional[ctypes.CDLL] = None,
) -> None:
    """Launch the 132-CTA persistent early-exit all-layers deferred track-fold kernel."""
    cdll = load_gdn_v7_lib() if lib is None else lib
    B = int(ssm_state_indices.shape[0])
    num_layers = int(h0.shape[0])
    HV = int(h0.shape[2])
    H = int(rawk_0.shape[2])
    max_c = int(rawv_0.shape[-2])
    stream = torch.cuda.current_stream(h0.device).cuda_stream
    rc = cdll.launch_gdn_track_fold_v7_bounded(
        int(num_ctas),
        h0.data_ptr(),
        rawv_0.data_ptr(), rawk_0.data_ptr(), g_0.data_ptr(), beta_0.data_ptr(),
        rawv_1.data_ptr(), rawk_1.data_ptr(), g_1.data_ptr(), beta_1.data_ptr(),
        ssm_state_indices.data_ptr(), 1 if ssm_state_indices.dtype == torch.int64 else 0,
        accept_lens.data_ptr(), 1 if accept_lens.dtype == torch.int64 else 0,
        mamba_track_indices.data_ptr(), 1 if mamba_track_indices.dtype == torch.int64 else 0,
        mamba_steps_to_track.data_ptr(), 1 if mamba_steps_to_track.dtype == torch.int64 else 0,
        pending_accept_lens.data_ptr(), pending_parity.data_ptr(),
        int(h0.stride(1)),
        int(rawv_0.stride(1)), int(rawk_0.stride(1)), int(g_0.stride(1)), int(beta_0.stride(1)),
        int(h0.stride(0)),
        int(rawv_0.stride(0)), int(rawk_0.stride(0)), int(g_0.stride(0)), int(beta_0.stride(0)),
        int(ssm_state_indices.stride(0)),
        int(accept_lens.stride(0)),
        int(mamba_track_indices.stride(0)),
        int(mamba_steps_to_track.stride(0)),
        B, num_layers, H, HV, max_c,
        1 if use_qk_l2norm_in_kernel else 0,
        int(null_block_id),
        1 if only_track else 0,
        min(
            h0.shape[1],
            rawv_0.shape[1],
            rawk_0.shape[1],
            g_0.shape[1],
            beta_0.shape[1],
            rawv_1.shape[1],
            rawk_1.shape[1],
            g_1.shape[1],
            beta_1.shape[1],
            pending_accept_lens.shape[0],
            pending_parity.shape[0],
        ),
        ctypes.c_void_p(stream),
    )
    if rc != 0:
        raise RuntimeError(f"launch_gdn_track_fold_v7_bounded failed with cudaError={rc}")


def estimate_gdn_verify_bytes(
    *,
    bs: int,
    n_layers: int = 48,
    h: int = 4,
    hv: int = 12,
    k: int = 128,
    v: int = 128,
    seq_len: int = 4,
    n_pend: int = 3,
    fused_epilogue: bool = False,
) -> Dict[str, int]:
    """Compute exact minimum HBM traffic (bytes) for 48-layer GDN verify step.

    Returns dict with `ssm_bytes` (FP32 state read+write) and `total_bytes`
    (SSM + q/k/v/a/b/rawk/rawv/g/beta + BF16 o or fused z/o_fp8/scales).
    """
    ssm_per_head = k * v * 4 * (2 if n_pend > 0 else 1)
    ssm_bytes = n_layers * bs * hv * ssm_per_head

    # Per-layer, per-request IO bytes
    qk_bytes = 2 * seq_len * h * k * 2  # q, k BF16
    v_bytes = seq_len * hv * v * 2      # v BF16
    ab_bytes = 2 * seq_len * hv * 2     # a, b BF16
    rawk_bytes = (n_pend + seq_len) * h * k * 2
    rawv_bytes = (n_pend + seq_len) * hv * v * 2
    gb_bytes = (n_pend + seq_len) * hv * 4 * 2
    if fused_epilogue:
        # Reads z BF16, writes FP8 output + FP32 group-128 scales (no BF16 o!)
        epilogue_bytes = seq_len * hv * v * 2 + seq_len * hv * v * 1 + seq_len * hv * 4
    else:
        # Writes BF16 o
        epilogue_bytes = seq_len * hv * v * 2

    io_bytes = n_layers * bs * (qk_bytes + v_bytes + ab_bytes + rawk_bytes + rawv_bytes + gb_bytes + epilogue_bytes)
    return {
        "ssm_bytes": ssm_bytes,
        "io_bytes": io_bytes,
        "total_bytes": ssm_bytes + io_bytes,
    }


__all__ = [
    "EXTRA_CUDA_CFLAGS",
    "V7_CONFIGS",
    "DEFAULT_TRACK_FOLD_CTAS",
    "select_v7_cfg",
    "get_cuda_source",
    "get_pure_kernels_source",
    "get_last_ptxas_log",
    "get_extension_hash",
    "load_gdn_v7_lib",
    "load_gdn_v7_extension",
    "parse_ptxas_log",
    "audit_ptxas_spills",
    "launch_gdn_verify_v7_direct",
    "run_gdn_verify_v7",
    "run_gdn_track_fold_v7",
    "estimate_gdn_verify_bytes",
]
