// Native Hopper CUDA C++ GDN Single-Pass Deferred-Commit + Speculative Verify Kernel (V4).
//
// Drop-in bitwise/FP32-lossless replacement for Triton `_fused_gdn_verify_deferred_kernel`
// (K=128, V=128, FP32 SSM state, BF16 q/k/v/o).
//
// V4 architectural wins over Triton num_warps=1 and CUDA V1:
//  1. Wave-Matched V-Tiling (`VTILES`): picks CTA_V = WARPS * R * VTILES so total CTAs
//     `grid.x * bs * HV` matches H200's 132-SM wave granularity (e.g. 384 CTAs = 3 CTAs/SM),
//     eliminating tail waves AND eliminating 2x-8x redundant q/k/g/beta prep per head.
//  2. Single-wave parallel prep (for WARPS=8, warps 0..3 prep pending steps while warps 4..7
//     prep verify steps concurrently) overlapped with initial h0 float4 HBM loads -> ONE
//     `__syncthreads()` for the entire kernel!
//  3. Preloaded `sm_pv` / `sm_vv` + coalesced 128-bit/64-bit `rv_w` writes during prep,
//     removing all global `v` / `rv` pointer traffic from the inner recurrence loop.
//  4. 100% coalesced float4 (128-bit) LDG.128 / STG.128 on h0[slot, hv, v, k] along K=128
//     with optional double-buffering (`DBUF=true` for R=2, VT=2) and 2/4-row ILP `warp_sum`.

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <math.h>

__device__ __forceinline__ float warp_sum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 16);
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v;
}

// Match the reference Triton sizePerThread=4 FP32 reduction and its
// sqrt.approx followed by div.full. BF16 ties depend on the operation order.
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
    return make_float4(div_full(v.x, norm), div_full(v.y, norm),
                       div_full(v.z, norm), div_full(v.w, norm));
}

__device__ __forceinline__ float triton_exp(float x) {
    float result;
    asm("ex2.approx.f32 %0, %1;" : "=f"(result) : "f"(x * 1.4426950408889634f));
    return result;
}

__device__ __forceinline__ void warp_sum2(float &v0, float &v1) {
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        v0 += __shfl_xor_sync(0xffffffffu, v0, off);
        v1 += __shfl_xor_sync(0xffffffffu, v1, off);
    }
}

__device__ __forceinline__ void warp_sum4(float &v0, float &v1, float &v2, float &v3) {
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        v0 += __shfl_xor_sync(0xffffffffu, v0, off);
        v1 += __shfl_xor_sync(0xffffffffu, v1, off);
        v2 += __shfl_xor_sync(0xffffffffu, v2, off);
        v3 += __shfl_xor_sync(0xffffffffu, v3, off);
    }
}

__device__ __forceinline__ float4 ld_cs_f4(const float* p) {
    float4 r;
    asm volatile("ld.global.cs.v4.f32 {%0, %1, %2, %3}, [%4];"
                 : "=f"(r.x), "=f"(r.y), "=f"(r.z), "=f"(r.w) : "l"(p));
    return r;
}

__device__ __forceinline__ void st_cs_f4(float* p, float4 v) {
    asm volatile("st.global.cs.v4.f32 [%0], {%1, %2, %3, %4};"
                 :: "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w));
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

__device__ __forceinline__ int64_t load_index(const void* ptr, int i, int is_i64) {
    return is_i64 ? static_cast<const int64_t*>(ptr)[i]
                  : static_cast<int64_t>(static_cast<const int32_t*>(ptr)[i]);
}

__device__ __forceinline__ float load_scalar(const void* ptr, int64_t off, int is_f32) {
    return is_f32 ? static_cast<const float*>(ptr)[off]
                  : __bfloat162float(static_cast<const __nv_bfloat16*>(ptr)[off]);
}

// Coalesced warp-wide load of CTA_V bf16 elements into shared float array (and optional coalesced store to dst).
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

template <int R>
__device__ __forceinline__ void gdn_pend_step(
    float4 h[R],
    const float4 pk,
    const float exp_pg,
    const float pb,
    const float* __restrict__ sm_pv_row
) {
    if constexpr (R == 2) {
        h[0].x *= exp_pg; h[0].y *= exp_pg; h[0].z *= exp_pg; h[0].w *= exp_pg;
        h[1].x *= exp_pg; h[1].y *= exp_pg; h[1].z *= exp_pg; h[1].w *= exp_pg;
        float d0 = dot4(h[0], pk);
        float d1 = dot4(h[1], pk);
        warp_sum2(d0, d1);
        float dv0 = (sm_pv_row[0] - d0) * pb;
        float dv1 = (sm_pv_row[1] - d1) * pb;
        h[0].x += dv0 * pk.x; h[0].y += dv0 * pk.y; h[0].z += dv0 * pk.z; h[0].w += dv0 * pk.w;
        h[1].x += dv1 * pk.x; h[1].y += dv1 * pk.y; h[1].z += dv1 * pk.z; h[1].w += dv1 * pk.w;
    } else {
        #pragma unroll
        for (int r = 0; r < R; r += 4) {
            h[r+0].x *= exp_pg; h[r+0].y *= exp_pg; h[r+0].z *= exp_pg; h[r+0].w *= exp_pg;
            h[r+1].x *= exp_pg; h[r+1].y *= exp_pg; h[r+1].z *= exp_pg; h[r+1].w *= exp_pg;
            h[r+2].x *= exp_pg; h[r+2].y *= exp_pg; h[r+2].z *= exp_pg; h[r+2].w *= exp_pg;
            h[r+3].x *= exp_pg; h[r+3].y *= exp_pg; h[r+3].z *= exp_pg; h[r+3].w *= exp_pg;
            float d0 = dot4(h[r+0], pk);
            float d1 = dot4(h[r+1], pk);
            float d2 = dot4(h[r+2], pk);
            float d3 = dot4(h[r+3], pk);
            warp_sum4(d0, d1, d2, d3);
            float dv0 = (sm_pv_row[r + 0] - d0) * pb;
            float dv1 = (sm_pv_row[r + 1] - d1) * pb;
            float dv2 = (sm_pv_row[r + 2] - d2) * pb;
            float dv3 = (sm_pv_row[r + 3] - d3) * pb;
            h[r+0].x += dv0 * pk.x; h[r+0].y += dv0 * pk.y; h[r+0].z += dv0 * pk.z; h[r+0].w += dv0 * pk.w;
            h[r+1].x += dv1 * pk.x; h[r+1].y += dv1 * pk.y; h[r+1].z += dv1 * pk.z; h[r+1].w += dv1 * pk.w;
            h[r+2].x += dv2 * pk.x; h[r+2].y += dv2 * pk.y; h[r+2].z += dv2 * pk.z; h[r+2].w += dv2 * pk.w;
            h[r+3].x += dv3 * pk.x; h[r+3].y += dv3 * pk.y; h[r+3].z += dv3 * pk.z; h[r+3].w += dv3 * pk.w;
        }
    }
}

template <int R>
__device__ __forceinline__ void gdn_ver_step(
    float4 h[R],
    const float4 bk,
    const float4 bq,
    const float exp_bg,
    const float b_beta,
    const float* __restrict__ sm_vv_row,
    __nv_bfloat16* __restrict__ po,
    int lane
) {
    if constexpr (R == 2) {
        h[0].x *= exp_bg; h[0].y *= exp_bg; h[0].z *= exp_bg; h[0].w *= exp_bg;
        h[1].x *= exp_bg; h[1].y *= exp_bg; h[1].z *= exp_bg; h[1].w *= exp_bg;
        float d0 = dot4(h[0], bk);
        float d1 = dot4(h[1], bk);
        warp_sum2(d0, d1);
        float dv0 = (sm_vv_row[0] - d0) * b_beta;
        float dv1 = (sm_vv_row[1] - d1) * b_beta;
        h[0].x += dv0 * bk.x; h[0].y += dv0 * bk.y; h[0].z += dv0 * bk.z; h[0].w += dv0 * bk.w;
        h[1].x += dv1 * bk.x; h[1].y += dv1 * bk.y; h[1].z += dv1 * bk.z; h[1].w += dv1 * bk.w;
        float o0 = dot4(h[0], bq);
        float o1 = dot4(h[1], bq);
        warp_sum2(o0, o1);
        if (lane == 0) {
            *reinterpret_cast<__nv_bfloat162*>(po) = __float22bfloat162_rn(make_float2(o0, o1));
        }
    } else {
        #pragma unroll
        for (int r = 0; r < R; r += 4) {
            h[r+0].x *= exp_bg; h[r+0].y *= exp_bg; h[r+0].z *= exp_bg; h[r+0].w *= exp_bg;
            h[r+1].x *= exp_bg; h[r+1].y *= exp_bg; h[r+1].z *= exp_bg; h[r+1].w *= exp_bg;
            h[r+2].x *= exp_bg; h[r+2].y *= exp_bg; h[r+2].z *= exp_bg; h[r+2].w *= exp_bg;
            h[r+3].x *= exp_bg; h[r+3].y *= exp_bg; h[r+3].z *= exp_bg; h[r+3].w *= exp_bg;
            float d0 = dot4(h[r+0], bk);
            float d1 = dot4(h[r+1], bk);
            float d2 = dot4(h[r+2], bk);
            float d3 = dot4(h[r+3], bk);
            warp_sum4(d0, d1, d2, d3);
            float dv0 = (sm_vv_row[r + 0] - d0) * b_beta;
            float dv1 = (sm_vv_row[r + 1] - d1) * b_beta;
            float dv2 = (sm_vv_row[r + 2] - d2) * b_beta;
            float dv3 = (sm_vv_row[r + 3] - d3) * b_beta;
            h[r+0].x += dv0 * bk.x; h[r+0].y += dv0 * bk.y; h[r+0].z += dv0 * bk.z; h[r+0].w += dv0 * bk.w;
            h[r+1].x += dv1 * bk.x; h[r+1].y += dv1 * bk.y; h[r+1].z += dv1 * bk.z; h[r+1].w += dv1 * bk.w;
            h[r+2].x += dv2 * bk.x; h[r+2].y += dv2 * bk.y; h[r+2].z += dv2 * bk.z; h[r+2].w += dv2 * bk.w;
            h[r+3].x += dv3 * bk.x; h[r+3].y += dv3 * bk.y; h[r+3].z += dv3 * bk.z; h[r+3].w += dv3 * bk.w;
            float o0 = dot4(h[r+0], bq);
            float o1 = dot4(h[r+1], bq);
            float o2 = dot4(h[r+2], bq);
            float o3 = dot4(h[r+3], bq);
            warp_sum4(o0, o1, o2, o3);
            if (lane == 0) {
                store_f4_as_bf16x4(po + r, make_float4(o0, o1, o2, o3));
            }
        }
    }
}

template <int WARPS, int R, int VTILES, bool USE_CS, bool USE_L2NORM, bool DBUF, int MIN_CTA>
__global__ void __launch_bounds__(WARPS * 32, MIN_CTA)
gdn_verify_v4_cuda_kernel(
    const void* __restrict__ A_log,       int a_log_f32,
    const void* __restrict__ a_in,        int a_f32,
    const void* __restrict__ dt_bias,     int dt_f32,
    float softplus_beta,
    float softplus_threshold,
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    const void* __restrict__ b_in,        int b_f32,
    __nv_bfloat16* __restrict__ o,
    float* __restrict__ h0_source,
    const void* __restrict__ h0_indices,  int h0_idx_i64, int64_t num_slots,
    int64_t stride_h0_source,
    const void* __restrict__ cu_seqlens,  int cu_i64,
    float scale,
    int64_t stride_qt, int64_t stride_qh,
    int64_t stride_kt, int64_t stride_kh,
    int64_t stride_vt, int64_t stride_vh,
    int64_t stride_bt, int64_t stride_at,
    __nv_bfloat16* __restrict__ rawv_0, __nv_bfloat16* __restrict__ rawk_0,
    float* __restrict__ g_0, float* __restrict__ beta_0,
    int64_t stride_rawv_slot, int64_t stride_rawk_slot, int64_t stride_g_slot, int64_t stride_beta_slot,
    __nv_bfloat16* __restrict__ rawv_1, __nv_bfloat16* __restrict__ rawk_1,
    float* __restrict__ g_1, float* __restrict__ beta_1,
    const int32_t* __restrict__ pending_accept_lens,
    const int32_t* __restrict__ pending_parity,
    int MAX_CACHE_LEN, int H, int HV, int64_t total_tokens
) {
    constexpr int K = 128;
    constexpr int V = 128;
    constexpr int BV = WARPS * R;
    constexpr int CTA_V = BV * VTILES;
    constexpr int MAX_S = 8;

    const int i_v = blockIdx.x;
    const int i_nh = blockIdx.y;
    const int i_n = i_nh / HV;
    const int i_hv = i_nh % HV;
    const int i_h = i_hv / (HV / H);

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int cta_v0 = i_v * CTA_V;

    const int64_t bos_i64 = load_index(cu_seqlens, i_n, cu_i64);
    const int64_t eos_i64 = load_index(cu_seqlens, i_n + 1, cu_i64);
    const bool valid_span = (bos_i64 >= 0) && (eos_i64 >= bos_i64) && (eos_i64 <= total_tokens);
    const int64_t span = valid_span ? (eos_i64 - bos_i64) : 0;
    const int64_t bos = valid_span ? bos_i64 : 0;
    const int seq_len = (span > (int64_t)MAX_S) ? (MAX_S + 1) : (int)span;
    const int64_t slot = load_index(h0_indices, i_n, h0_idx_i64);
    const int64_t idx = (slot >= 0 && slot < num_slots) ? slot : -1;
    int n_pend = (idx >= 0) ? pending_accept_lens[idx] : 0;
    const int parity = (idx >= 0) ? pending_parity[idx] : 0;
    if (seq_len > MAX_S || n_pend > MAX_S) {
        __trap();
    }
    if (n_pend < 0) n_pend = 0;
    if (n_pend > MAX_CACHE_LEN) n_pend = MAX_CACHE_LEN;

    __shared__ float4 sm_pk[MAX_S][32];
    __shared__ float4 sm_vq[MAX_S][32];
    __shared__ float4 sm_vk[MAX_S][32];
    __shared__ float  sm_pv[MAX_S][CTA_V];
    __shared__ float  sm_vv[MAX_S][CTA_V];
    __shared__ float  sm_pg[MAX_S];
    __shared__ float  sm_pb[MAX_S];
    __shared__ float  sm_vg[MAX_S];
    __shared__ float  sm_vb[MAX_S];

    // 1. Issue initial h0 tile load(s) immediately to overlap HBM latency with prep!
    float4 h0_reg[R];
    float4 h1_reg[DBUF ? R : 1];
    float* h0_head = (idx >= 0) ? (h0_source + idx * stride_h0_source + (int64_t)i_hv * (K * V)) : nullptr;

    auto load_tile = [&](int vt, float4 dst[R]) {
        const int vb = cta_v0 + vt * BV + warp * R;
        if (idx >= 0) {
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                const float* hp = h0_head + (int64_t)(vb + r) * K + lane * 4;
                dst[r] = USE_CS ? ld_cs_f4(hp) : *reinterpret_cast<const float4*>(hp);
            }
        } else {
            #pragma unroll
            for (int r = 0; r < R; ++r) dst[r] = make_float4(0.f, 0.f, 0.f, 0.f);
        }
    };

    load_tile(0, h0_reg);
    if constexpr (DBUF && VTILES > 1) {
        load_tile(1, h1_reg);
    }

    // 2. Parallel prep of pending k/v/g/beta and verify q/k/v/g/beta (+ coalesced raw bank writes)
    auto prep_pending = [&](int pt) {
        const __nv_bfloat16* rk_r = (parity == 0 ? rawk_0 : rawk_1) + idx * stride_rawk_slot;
        const __nv_bfloat16* rv_r = (parity == 0 ? rawv_0 : rawv_1) + idx * stride_rawv_slot;
        const float* rg_r = (parity == 0 ? g_0 : g_1) + idx * stride_g_slot;
        const float* rb_r = (parity == 0 ? beta_0 : beta_1) + idx * stride_beta_slot;
        float4 pk = load_bf16x4_as_f4(rk_r + ((int64_t)i_h * MAX_CACHE_LEN + pt) * K + lane * 4);
        if constexpr (USE_L2NORM) {
            pk = normalize(pk);
        }
        sm_pk[pt][lane] = pk;
        load_v_tile_to_smem<CTA_V, false>(
            rv_r + ((int64_t)i_hv * MAX_CACHE_LEN + pt) * V + cta_v0,
            nullptr,
            sm_pv[pt],
            lane,
            false
        );
        if (lane == 0) {
            sm_pg[pt] = triton_exp(rg_r[(int64_t)i_hv * MAX_CACHE_LEN + pt]);
            sm_pb[pt] = rb_r[(int64_t)i_hv * MAX_CACHE_LEN + pt];
        }
    };

    auto prep_verify = [&](int step) {
        const int64_t tpos = bos + step;
        float4 bq = load_bf16x4_as_f4(q + tpos * stride_qt + (int64_t)i_h * stride_qh + lane * 4);
        float4 bk_raw = load_bf16x4_as_f4(k + tpos * stride_kt + (int64_t)i_h * stride_kh + lane * 4);
        const bool can_write = (idx >= 0 && step < MAX_CACHE_LEN);
        __nv_bfloat16* rv_w_ptr = can_write
            ? ((parity == 0 ? rawv_1 : rawv_0) + idx * stride_rawv_slot + ((int64_t)i_hv * MAX_CACHE_LEN + step) * V + cta_v0)
            : nullptr;
        load_v_tile_to_smem<CTA_V, true>(
            v + tpos * stride_vt + (int64_t)i_hv * stride_vh + cta_v0,
            rv_w_ptr,
            sm_vv[step],
            lane,
            can_write
        );
        if (can_write && i_v == 0 && (i_hv % (HV / H) == 0)) {
            __nv_bfloat16* rk_w = (parity == 0 ? rawk_1 : rawk_0) + idx * stride_rawk_slot;
            store_f4_as_bf16x4(rk_w + ((int64_t)i_h * MAX_CACHE_LEN + step) * K + lane * 4, bk_raw);
        }
        if (lane == 0) {
            const float exp_A = triton_exp(load_scalar(A_log, i_hv, a_log_f32));
            const float b_dt_bias = load_scalar(dt_bias, i_hv, dt_f32);
            const float bb = load_scalar(b_in, tpos * stride_bt + i_hv, b_f32);
            const float ba = load_scalar(a_in, tpos * stride_at + i_hv, a_f32);
            const float x = ba + b_dt_bias;
            const float bx = softplus_beta * x;
            const float spx = (bx <= softplus_threshold) ? (logf(1.f + triton_exp(bx)) * div_full(1.f, softplus_beta)) : x;
            const float bg = -exp_A * spx;
            const float b_beta = div_full(1.f, 1.f + triton_exp(-bb));
            sm_vg[step] = triton_exp(bg);
            sm_vb[step] = b_beta;
            if (can_write && i_v == 0) {
                float* rg_w = (parity == 0 ? g_1 : g_0) + idx * stride_g_slot;
                float* rb_w = (parity == 0 ? beta_1 : beta_0) + idx * stride_beta_slot;
                rg_w[(int64_t)i_hv * MAX_CACHE_LEN + step] = bg;
                rb_w[(int64_t)i_hv * MAX_CACHE_LEN + step] = b_beta;
            }
        }
        if constexpr (USE_L2NORM) {
            bq = normalize(bq);
            bk_raw = normalize(bk_raw);
        }
        bq.x *= scale; bq.y *= scale; bq.z *= scale; bq.w *= scale;
        sm_vq[step][lane] = bq;
        sm_vk[step][lane] = bk_raw;
    };

    if constexpr (WARPS == 8) {
        if (warp < 4) {
            if (idx >= 0) {
                for (int pt = warp; pt < n_pend && pt < MAX_S; pt += 4) {
                    prep_pending(pt);
                }
            }
        } else {
            for (int step = warp - 4; step < seq_len && step < MAX_S; step += 4) {
                prep_verify(step);
            }
        }
    } else {
        if (idx >= 0) {
            for (int pt = warp; pt < n_pend && pt < MAX_S; pt += WARPS) {
                prep_pending(pt);
            }
        }
        for (int step = warp; step < seq_len && step < MAX_S; step += WARPS) {
            prep_verify(step);
        }
    }

    __syncthreads();  // Single sync for the entire kernel!

    // 3. Process VTILES V-subtiles per CTA using preloaded smem q/k/v/g/beta
    auto process_tile = [&](int vt, float4 h[R]) {
        const int sm_voff = vt * BV + warp * R;
        const int v_base = cta_v0 + sm_voff;

        if (idx >= 0 && n_pend > 0) {
            if (n_pend == 3) {
                gdn_pend_step<R>(h, sm_pk[0][lane], sm_pg[0], sm_pb[0], &sm_pv[0][sm_voff]);
                gdn_pend_step<R>(h, sm_pk[1][lane], sm_pg[1], sm_pb[1], &sm_pv[1][sm_voff]);
                gdn_pend_step<R>(h, sm_pk[2][lane], sm_pg[2], sm_pb[2], &sm_pv[2][sm_voff]);
            } else {
                for (int pt = 0; pt < n_pend && pt < MAX_S; ++pt) {
                    gdn_pend_step<R>(h, sm_pk[pt][lane], sm_pg[pt], sm_pb[pt], &sm_pv[pt][sm_voff]);
                }
            }
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                float* hp = h0_head + (int64_t)(v_base + r) * K + lane * 4;
                if constexpr (USE_CS) st_cs_f4(hp, h[r]);
                else *reinterpret_cast<float4*>(hp) = h[r];
            }
        }

        if (seq_len == 4) {
            #pragma unroll
            for (int step = 0; step < 4; ++step) {
                const int64_t tpos = bos + step;
                __nv_bfloat16* po = o + (tpos * HV + i_hv) * V + v_base;
                gdn_ver_step<R>(h, sm_vk[step][lane], sm_vq[step][lane], sm_vg[step], sm_vb[step], &sm_vv[step][sm_voff], po, lane);
            }
        } else {
            for (int step = 0; step < seq_len && step < MAX_S; ++step) {
                const int64_t tpos = bos + step;
                __nv_bfloat16* po = o + (tpos * HV + i_hv) * V + v_base;
                gdn_ver_step<R>(h, sm_vk[step][lane], sm_vq[step][lane], sm_vg[step], sm_vb[step], &sm_vv[step][sm_voff], po, lane);
            }
        }
    };

    if constexpr (DBUF && VTILES == 2) {
        process_tile(0, h0_reg);
        process_tile(1, h1_reg);
    } else {
        #pragma unroll
        for (int vt = 0; vt < VTILES; ++vt) {
            if (vt > 0) load_tile(vt, h0_reg);
            process_tile(vt, h0_reg);
        }
    }
}

__device__ __forceinline__ float sub8_sum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v;
}

__device__ __forceinline__ void prefetch_l1(const void* p) {
    asm volatile("prefetch.global.L1 [%0];" :: "l"(p));
}

__device__ __forceinline__ void prefetch_l2(const void* p) {
    asm volatile("prefetch.global.L2 [%0];" :: "l"(p));
}

// V6 Sub-Warp-8 GDN Deferred-Commit + Speculative Verify Kernel (K=128, V=128, FP32 SSM, BF16 IO).
//
// Each 32-thread warp splits into 4 sub-warps of 8 threads: each 8-thread group owns 1 V-row
// across K=128 (4 float4s = 16 floats/thread). Reduce the four partials in the
// full-warp reference order before the three sub-warp shuffles.
//
// PF_MODE: 0=none, 1=L2, 2=L1.
template <int WARPS, int VTILES, int PF_MODE, bool USE_CS, bool USE_L2NORM, int MIN_CTA>
__global__ void __launch_bounds__(WARPS * 32, MIN_CTA)
gdn_verify_v6_sub8_cuda_kernel(
    const void* __restrict__ A_log, int a_log_f32,
    const void* __restrict__ a_in, int a_f32,
    const void* __restrict__ dt_bias, int dt_f32,
    float softplus_beta, float softplus_threshold,
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    const void* __restrict__ b_in, int b_f32,
    __nv_bfloat16* __restrict__ o,
    float* __restrict__ h0_all,
    const void* __restrict__ h0_idx_ptr, int h0_idx_i64, int64_t num_slots, int64_t stride_h0_slot,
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
    const int32_t* __restrict__ pending_len, const int32_t* __restrict__ pending_parity,
    int MAX_CACHE_LEN, int H, int HV, int64_t total_tokens
) {
    constexpr int K = 128, V = 128, MAX_S = 4;
    constexpr int BV = WARPS * 4;
    constexpr int CTA_V = BV * VTILES;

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
    const int seq_len = (span > (int64_t)MAX_S) ? (MAX_S + 1) : (int)span;
    const int64_t slot = load_index(h0_idx_ptr, i_n, h0_idx_i64);
    const int64_t idx = (slot >= 0 && slot < num_slots) ? slot : -1;

    int n_pend = 0, parity = 0;
    if (idx >= 0) {
        n_pend = pending_len[idx];
        parity = pending_parity[idx];
    }
    if (seq_len > MAX_S || n_pend > MAX_S) {
        __trap();
    }
    if (n_pend < 0) n_pend = 0;
    if (n_pend > MAX_CACHE_LEN) n_pend = MAX_CACHE_LEN;

    __shared__ float4 sm_pk[MAX_S][32];
    __shared__ float  sm_pv[MAX_S][CTA_V];
    __shared__ float  sm_pg[MAX_S];
    __shared__ float  sm_pb[MAX_S];
    __shared__ float4 sm_vk[MAX_S][32];
    __shared__ float4 sm_vq[MAX_S][32];
    __shared__ float  sm_vv[MAX_S][CTA_V];
    __shared__ float  sm_vg[MAX_S];
    __shared__ float  sm_vb[MAX_S];

    float* h0_head = (idx >= 0) ? (h0_all + idx * stride_h0_slot + (int64_t)i_hv * V * K) : nullptr;

    float4 h[4];
    auto load_row_gmem = [&](int v_row) {
        if (idx >= 0) {
            const float* hp = h0_head + (int64_t)v_row * K;
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                const float* p = hp + (c * 8 + sub_k) * 4;
                if constexpr (USE_CS) h[c] = ld_cs_f4(p);
                else h[c] = *reinterpret_cast<const float4*>(p);
            }
        } else {
            #pragma unroll
            for (int c = 0; c < 4; ++c) h[c] = make_float4(0.f, 0.f, 0.f, 0.f);
        }
    };

    // Issue tile-0 h0 load BEFORE prep to overlap HBM latency with q/k/g/beta prep.
    load_row_gmem(cta_v0 + my_row_in_bv);

    auto prep_pending = [&](int pt) {
        const __nv_bfloat16* rv = (parity == 0 ? rawv_0 : rawv_1) + idx * stride_rawv_slot;
        const __nv_bfloat16* rk = (parity == 0 ? rawk_0 : rawk_1) + idx * stride_rawk_slot;
        const float* rg = (parity == 0 ? g_0 : g_1) + idx * stride_g_slot;
        const float* rb = (parity == 0 ? beta_0 : beta_1) + idx * stride_beta_slot;
        float4 pk = load_bf16x4_as_f4(rk + ((int64_t)i_h * MAX_CACHE_LEN + pt) * K + lane * 4);
        if constexpr (USE_L2NORM) {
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
            const float spx = (bx <= softplus_threshold) ? (logf(1.f + triton_exp(bx)) * div_full(1.f, softplus_beta)) : x;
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
        if constexpr (USE_L2NORM) {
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
                for (int pt = warp; pt < n_pend && pt < MAX_S; pt += 4) prep_pending(pt);
            }
        } else {
            for (int step = warp - 4; step < seq_len && step < MAX_S; step += 4) prep_verify(step);
        }
    } else {
        if (idx >= 0) {
            for (int pt = warp; pt < n_pend && pt < MAX_S; pt += WARPS) prep_pending(pt);
        }
        for (int step = warp; step < seq_len && step < MAX_S; step += WARPS) prep_verify(step);
    }
    __syncthreads();

    #pragma unroll
    for (int vt = 0; vt < VTILES; ++vt) {
        const int sm_voff = vt * BV + my_row_in_bv;
        const int v_row = cta_v0 + sm_voff;
        if (vt > 0) load_row_gmem(v_row);

        if constexpr (PF_MODE == 1 || PF_MODE == 2) {
            if (vt + 1 < VTILES && idx >= 0) {
                const float* hp_next = h0_head + (int64_t)(v_row + BV) * K;
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    if constexpr (PF_MODE == 1) prefetch_l2(hp_next + (c * 8 + sub_k) * 4);
                    else prefetch_l1(hp_next + (c * 8 + sub_k) * 4);
                }
            }
        }

        // Logical lanes 0,8,16,24 reside in one physical lane in V6.
        // Perform the same 16-, 8-, then 4/2/1-lane butterfly as the full warp.
        auto reduce_row = [&](const float4* weights) {
            float partial[4];
            #pragma unroll
            for (int c = 0; c < 4; ++c)
                partial[c] = dot4(h[c], weights[c * 8 + sub_k]);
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
                float4 k = key[c * 8 + sub_k];
                h[c].x = fmaf(k.x, delta, h[c].x); h[c].y = fmaf(k.y, delta, h[c].y);
                h[c].z = fmaf(k.z, delta, h[c].z); h[c].w = fmaf(k.w, delta, h[c].w);
            }
        };
        if (idx >= 0 && n_pend > 0) {
            for (int pt = 0; pt < n_pend && pt < MAX_S; ++pt)
                update(sm_pk[pt], sm_pg[pt], sm_pv[pt][sm_voff], sm_pb[pt]);

            float* hp = h0_head + (int64_t)v_row * K;
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                float* p = hp + (c * 8 + sub_k) * 4;
                if constexpr (USE_CS) st_cs_f4(p, h[c]);
                else *reinterpret_cast<float4*>(p) = h[c];
            }
        }

        for (int step = 0; step < seq_len && step < MAX_S; ++step) {
            update(sm_vk[step], sm_vg[step], sm_vv[step][sm_voff], sm_vb[step]);
            const float out = reduce_row(sm_vq[step]);
            if (sub_k == 0)
                o[((bos + step) * HV + i_hv) * V + v_row] = __float2bfloat16_rn(out);
        }
    }
}

static int launch_gdn_verify_deferred_cuda_impl(
    int cfg, int use_l2norm,
    int bs, int H, int HV, int MAX_C, int max_seq_len, int64_t num_slots, int64_t total_tokens,
    const void* A_log, int a_log_f32,
    const void* a, int a_f32,
    const void* dt_bias, int dt_f32,
    float sp_beta, float sp_thresh,
    const void* q, const void* k, const void* v,
    const void* b, int b_f32,
    void* o,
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
    void* stream
) {
    constexpr int MAX_S_V4 = 8;
    constexpr int MAX_S_V6 = 4;
    const bool is_v6 = (cfg < 0 || cfg >= 6);
    const int max_s = is_v6 ? MAX_S_V6 : MAX_S_V4;
    if (bs <= 0 || H <= 0 || HV <= 0 || (HV % H) != 0 || MAX_C <= 0 || MAX_C > max_s) {
        return (int)cudaErrorInvalidValue;
    }
    if (max_seq_len < 0 || max_seq_len > max_s || total_tokens < 0) {
        return (int)cudaErrorInvalidValue;
    }
    cudaStream_t st = (cudaStream_t)stream;
    #define RUN_GDN_V4(W, R, VT, CS, L2, DB, MC) do { \
        dim3 grid(128 / ((W) * (R) * (VT)), bs * HV); \
        dim3 block((W) * 32); \
        gdn_verify_v4_cuda_kernel<W, R, VT, CS, L2, DB, MC><<<grid, block, 0, st>>>( \
            A_log, a_log_f32, a, a_f32, dt_bias, dt_f32, sp_beta, sp_thresh, \
            (const __nv_bfloat16*)q, (const __nv_bfloat16*)k, (const __nv_bfloat16*)v, \
            b, b_f32, (__nv_bfloat16*)o, \
            h0, h0_idx, h0_idx_i64, num_slots, stride_h0, cu, cu_i64, scale, \
            sqt, sqh, skt, skh, svt, svh, sbt, sat, \
            (__nv_bfloat16*)rv0, (__nv_bfloat16*)rk0, g0, bt0, srv, srk, sg, sbt_s, \
            (__nv_bfloat16*)rv1, (__nv_bfloat16*)rk1, g1, bt1, pend, par, MAX_C, H, HV, total_tokens); \
    } while(0)

    #define RUN_GDN_V6(W, VT, PF, CS, L2, MC) do { \
        dim3 grid(128 / ((W) * 4 * (VT)), bs * HV); \
        dim3 block((W) * 32); \
        gdn_verify_v6_sub8_cuda_kernel<W, VT, PF, CS, L2, MC><<<grid, block, 0, st>>>( \
            A_log, a_log_f32, a, a_f32, dt_bias, dt_f32, sp_beta, sp_thresh, \
            (const __nv_bfloat16*)q, (const __nv_bfloat16*)k, (const __nv_bfloat16*)v, \
            b, b_f32, (__nv_bfloat16*)o, \
            h0, h0_idx, h0_idx_i64, num_slots, stride_h0, cu, cu_i64, scale, \
            sqt, sqh, skt, skh, svt, svh, sbt, sat, \
            (__nv_bfloat16*)rv0, (__nv_bfloat16*)rk0, g0, bt0, srv, srk, sg, sbt_s, \
            (__nv_bfloat16*)rv1, (__nv_bfloat16*)rk1, g1, bt1, pend, par, MAX_C, H, HV, total_tokens); \
    } while(0)

    if (use_l2norm) {
        switch (cfg) {
            case 0: RUN_GDN_V4(8, 4, 4, false, true, false, 3); break; // V4 1C/hd
            case 1: RUN_GDN_V4(8, 4, 2, false, true, false, 3); break; // V4 2C/hd
            case 2: RUN_GDN_V4(4, 4, 4, false, true, false, 6); break; // V4 2C/hd W4
            case 3: RUN_GDN_V4(8, 4, 4, true,  true, false, 3); break; // V4 1C/hd CS
            case 4: RUN_GDN_V4(8, 2, 1, false, true, false, 4); break; // V4 8C/hd
            case 5: RUN_GDN_V4(8, 2, 2, false, true, true,  4); break; // V4 4C/hd dbuf
            case 6: RUN_GDN_V6(8, 4, 2, true, true,  3); break; // V6 sub8 80r L1 PF 1C/hd (bs=21..104)
            case 7: RUN_GDN_V6(8, 2, 2,  true, true,  4); break; // V6 sub8 64r L1 PF 2C/hd (bs=13..20)
            case 8: RUN_GDN_V6(8, 1, 0,  true, true,  4); break; // V6 sub8 64r 4C/hd (bs<=12)
            case 9: RUN_GDN_V6(8, 4, 1,  true, true,  4); break; // V6 sub8 64r L2 PF 1C/hd 4CTA/SM (bs>=105)
            default: RUN_GDN_V6(8, 4, 2, true, true, 3); break;
        }
    } else {
        switch (cfg) {
            case 0: RUN_GDN_V4(8, 4, 4, false, false, false, 3); break;
            case 1: RUN_GDN_V4(8, 4, 2, false, false, false, 3); break;
            case 2: RUN_GDN_V4(4, 4, 4, false, false, false, 6); break;
            case 3: RUN_GDN_V4(8, 4, 4, true,  false, false, 3); break;
            case 4: RUN_GDN_V4(8, 2, 1, false, false, false, 4); break;
            case 5: RUN_GDN_V4(8, 2, 2, false, false, true,  4); break;
            case 6: RUN_GDN_V6(8, 4, 2, true,  false, 3); break;
            case 7: RUN_GDN_V6(8, 2, 2,  true, false, 4); break;
            case 8: RUN_GDN_V6(8, 1, 0,  true, false, 4); break;
            case 9: RUN_GDN_V6(8, 4, 1,  true, false, 4); break;
            default: RUN_GDN_V6(8, 4, 2, true, false, 3); break;
        }
    }
    #undef RUN_GDN_V4
    #undef RUN_GDN_V6
    return (int)cudaGetLastError();
}

extern "C" int launch_gdn_verify_deferred_cuda_checked(
    int cfg, int use_l2norm,
    int bs, int H, int HV, int MAX_C, int max_seq_len, int64_t num_slots, int64_t total_tokens,
    const void* A_log, int a_log_f32,
    const void* a, int a_f32,
    const void* dt_bias, int dt_f32,
    float sp_beta, float sp_thresh,
    const void* q, const void* k, const void* v,
    const void* b, int b_f32,
    void* o,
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
    void* stream
) {
    return launch_gdn_verify_deferred_cuda_impl(
        cfg, use_l2norm, bs, H, HV, MAX_C, max_seq_len, num_slots, total_tokens,
        A_log, a_log_f32, a, a_f32, dt_bias, dt_f32, sp_beta, sp_thresh,
        q, k, v, b, b_f32, o, h0, h0_idx, h0_idx_i64, stride_h0,
        cu, cu_i64, scale, sqt, sqh, skt, skh, svt, svh, sbt, sat,
        rv0, rk0, g0, bt0, srv, srk, sg, sbt_s,
        rv1, rk1, g1, bt1, pend, par, stream
    );
}

// Legacy ABI for dense benchmark batches with at least bs physical slots.
// Serving uses the checked entry point with the physical pool capacity.
extern "C" int launch_gdn_verify_deferred_cuda(
    int cfg, int use_l2norm,
    int bs, int H, int HV, int MAX_C,
    const void* A_log, int a_log_f32,
    const void* a, int a_f32,
    const void* dt_bias, int dt_f32,
    float sp_beta, float sp_thresh,
    const void* q, const void* k, const void* v,
    const void* b, int b_f32,
    void* o,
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
    void* stream
) {
    const int max_s = (cfg < 0 || cfg >= 6) ? 4 : 8;
    return launch_gdn_verify_deferred_cuda_impl(
        cfg, use_l2norm, bs, H, HV, MAX_C, MAX_C, bs, (int64_t)bs * max_s,
        A_log, a_log_f32, a, a_f32, dt_bias, dt_f32, sp_beta, sp_thresh,
        q, k, v, b, b_f32, o, h0, h0_idx, h0_idx_i64, stride_h0,
        cu, cu_i64, scale, sqt, sqh, skt, skh, svt, svh, sbt, sat,
        rv0, rk0, g0, bt0, srv, srk, sg, sbt_s,
        rv1, rk1, g1, bt1, pend, par, stream
    );
}
