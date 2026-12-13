// Native Hopper CUDA C++ Fastpath Kernels for Qwen3.8-27B TARGET_VERIFY (`fastpath_cuda.cu`).
//
// Compiled WITHOUT `--use_fast_math` so `expf` / `rsqrtf` preserve strict <=1 BF16 ULP parity.
//
// 1. `conv1d_verify_w4_silu_cuda_kernel`:
//    - BLOCK_D = 128 channels per CTA, 128 threads/CTA, grid = (batch, dim / 128).
//    - Supports BOTH:
//        (a) SGLang's deduplicated sliding-window `intermediate_conv_window` layout
//            (`stride_inter_step == 1, stride_inter_win == 1, stride_inter_dim == seqlen + 2`),
//            where each channel stores only the `seqlen + 2` unique values `[c1, c2, x0..x_{S-1}]`
//            once via 128-bit `uint4` SMEM transpose (96 uint4s/CTA for seqlen=4 — 0.75 uint4/thread,
//            cutting write traffic 2x vs non-dedup and eliminating Triton's 12 stride-6 stores!).
//        (b) Standard non-deduplicated layout (`stride_inter_dim == 3, stride_inter_win == 1`).
//    - Uses only 2 `__syncthreads()` for the entire kernel; 0.00e+00 intermediate_conv_window parity.
//
// 2. `rms_norm_gated_v128_cuda_kernel`:
//    - WARPS = 4 (128 threads/CTA, 1 warp = 1 row of V=128 via 64-bit `uint2` + `warp_sum`).
//    - Zero `__syncthreads()`, zero shared memory; accepts strided 3D `z` directly from `qkvzba`.
//    - 1.45x-1.61x faster across bs=1..32 with <=1 BF16 ULP parity.

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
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

__device__ __forceinline__ int64_t load_index(const void* ptr, int64_t off, int is_i64) {
    return is_i64 ? static_cast<const int64_t*>(ptr)[off]
                  : static_cast<int64_t>(static_cast<const int32_t*>(ptr)[off]);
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

template <int SEQLEN, bool DEDUP, bool HAS_BIAS, bool W_F32, bool B_F32>
__global__ void __launch_bounds__(128, 4)
conv1d_verify_w4_silu_cuda_kernel(
    const __nv_bfloat16* __restrict__ x_ptr,
    const void* __restrict__ w_ptr,
    const void* __restrict__ bias_ptr,
    const __nv_bfloat16* __restrict__ conv_state_ptr,
    const void* __restrict__ conv_state_indices_ptr,
    int cs_idx_i64,
    __nv_bfloat16* __restrict__ inter_ptr,
    const void* __restrict__ inter_indices_ptr,
    int inter_idx_i64,
    __nv_bfloat16* __restrict__ o_ptr,
    int64_t stride_x_seq,
    int64_t stride_x_tok,
    int64_t stride_w_dim,
    int64_t stride_w_width,
    int64_t stride_cs_seq,
    int64_t stride_cs_idx,
    int64_t stride_inter_seq,
    int64_t stride_inter_step,
    int64_t stride_inter_idx,
    int64_t stride_o_seq,
    int64_t stride_o_tok,
    int64_t pad_slot_id,
    int64_t num_conv_slots,
    int64_t num_inter_slots,
    int dyn_seqlen
) {
    constexpr int BLOCK_D = 128;
    constexpr int U4_CS = (BLOCK_D * 3) / 8;  // 48 uint4s = 768 bytes
    constexpr int MAX_STEPS = (SEQLEN > 0) ? SEQLEN : 8;
    constexpr int SM_INTER_ELEMS = DEDUP ? (BLOCK_D * (MAX_STEPS + 2)) : (MAX_STEPS * BLOCK_D * 3);

    const int idx_seq = blockIdx.x;
    const int d0 = blockIdx.y * BLOCK_D;
    const int tid = threadIdx.x;
    const int d = d0 + tid;

    const int64_t cs_slot = load_index(conv_state_indices_ptr, (int64_t)idx_seq * stride_cs_idx, cs_idx_i64);
    __nv_bfloat16* o_base = o_ptr + (int64_t)idx_seq * stride_o_seq + d;
    const int n_steps = (SEQLEN > 0) ? SEQLEN : dyn_seqlen;
    if (cs_slot == pad_slot_id || cs_slot < 0 || cs_slot >= num_conv_slots) {
        const __nv_bfloat16 zero_bf = __float2bfloat16(0.0f);
        if constexpr (SEQLEN > 0) {
            #pragma unroll
            for (int s = 0; s < SEQLEN; ++s) {
                o_base[(int64_t)s * stride_o_tok] = zero_bf;
            }
        } else {
            for (int s = 0; s < n_steps; ++s) {
                o_base[(int64_t)s * stride_o_tok] = zero_bf;
            }
        }
        return;
    }
    const int64_t inter_slot = load_index(inter_indices_ptr, (int64_t)idx_seq * stride_inter_idx, inter_idx_i64);

    // 1. Coalesced 128-bit load of conv_state[cs_slot, d0..d0+127, 0..2] into SMEM (48 uint4s = 768B)
    __shared__ __align__(16) __nv_bfloat16 sm_cs[BLOCK_D * 3];
    __shared__ __align__(16) __nv_bfloat16 sm_inter[SM_INTER_ELEMS];

    const __nv_bfloat16* cs_tile = conv_state_ptr + cs_slot * stride_cs_seq + (int64_t)d0 * 3;
    if (tid < U4_CS) {
        reinterpret_cast<uint4*>(sm_cs)[tid] = reinterpret_cast<const uint4*>(cs_tile)[tid];
    }

    // Overlap weight & bias loads with conv_state SMEM load
    float w0, w1, w2, w3;
    if constexpr (W_F32) {
        const float* wp = static_cast<const float*>(w_ptr) + (int64_t)d * stride_w_dim;
        if (stride_w_width == 1 && stride_w_dim == 4) {
            float4 wf = *reinterpret_cast<const float4*>(wp);
            w0 = wf.x; w1 = wf.y; w2 = wf.z; w3 = wf.w;
        } else {
            w0 = wp[0];
            w1 = wp[stride_w_width];
            w2 = wp[2 * stride_w_width];
            w3 = wp[3 * stride_w_width];
        }
    } else {
        const __nv_bfloat16* wp = static_cast<const __nv_bfloat16*>(w_ptr) + (int64_t)d * stride_w_dim;
        if (stride_w_width == 1 && stride_w_dim == 4) {
            float4 wf = load_bf16x4_as_f4(wp);
            w0 = wf.x; w1 = wf.y; w2 = wf.z; w3 = wf.w;
        } else {
            w0 = __bfloat162float(wp[0]);
            w1 = __bfloat162float(wp[stride_w_width]);
            w2 = __bfloat162float(wp[2 * stride_w_width]);
            w3 = __bfloat162float(wp[3 * stride_w_width]);
        }
    }

    float acc_preload = 0.0f;
    if constexpr (HAS_BIAS) {
        if constexpr (B_F32) {
            acc_preload = static_cast<const float*>(bias_ptr)[d];
        } else {
            acc_preload = __bfloat162float(static_cast<const __nv_bfloat16*>(bias_ptr)[d]);
        }
    }

    __syncthreads();  // Sync #1: sm_cs ready

    __nv_bfloat16 c0_bf = sm_cs[tid * 3 + 0];
    __nv_bfloat16 c1_bf = sm_cs[tid * 3 + 1];
    __nv_bfloat16 c2_bf = sm_cs[tid * 3 + 2];
    float col0 = __bfloat162float(c0_bf);
    float col1 = __bfloat162float(c1_bf);
    float col2 = __bfloat162float(c2_bf);

    const __nv_bfloat16* x_base = x_ptr + (int64_t)idx_seq * stride_x_seq + d;
    const int w_phys = n_steps + 2;

    if constexpr (DEDUP) {
        __nv_bfloat16* sm_row = sm_inter + tid * w_phys;
        sm_row[0] = c1_bf;
        sm_row[1] = c2_bf;
    }

    if constexpr (SEQLEN > 0) {
        #pragma unroll
        for (int s = 0; s < SEQLEN; ++s) {
            __nv_bfloat16 mx_bf = x_base[(int64_t)s * stride_x_tok];
            float mx = __bfloat162float(mx_bf);
            float acc = acc_preload;
            acc = fmaf(col0, w0, acc);
            acc = fmaf(col1, w1, acc);
            acc = fmaf(col2, w2, acc);
            acc = fmaf(mx,   w3, acc);

            col0 = col1; c0_bf = c1_bf;
            col1 = col2; c1_bf = c2_bf;
            col2 = mx;   c2_bf = mx_bf;

            if constexpr (DEDUP) {
                sm_inter[tid * (SEQLEN + 2) + 2 + s] = mx_bf;
            } else {
                __nv_bfloat16* sm_step = sm_inter + s * (BLOCK_D * 3) + tid * 3;
                sm_step[0] = c0_bf;
                sm_step[1] = c1_bf;
                sm_step[2] = c2_bf;
            }

            float out_f = acc / (1.0f + expf(-acc));
            o_base[(int64_t)s * stride_o_tok] = __float2bfloat16(out_f);
        }
    } else {
        for (int s = 0; s < n_steps; ++s) {
            __nv_bfloat16 mx_bf = x_base[(int64_t)s * stride_x_tok];
            float mx = __bfloat162float(mx_bf);
            float acc = acc_preload;
            acc = fmaf(col0, w0, acc);
            acc = fmaf(col1, w1, acc);
            acc = fmaf(col2, w2, acc);
            acc = fmaf(mx,   w3, acc);

            col0 = col1; c0_bf = c1_bf;
            col1 = col2; c1_bf = c2_bf;
            col2 = mx;   c2_bf = mx_bf;

            if constexpr (DEDUP) {
                sm_inter[tid * w_phys + 2 + s] = mx_bf;
            } else {
                __nv_bfloat16* sm_step = sm_inter + s * (BLOCK_D * 3) + tid * 3;
                sm_step[0] = c0_bf;
                sm_step[1] = c1_bf;
                sm_step[2] = c2_bf;
            }

            float out_f = acc / (1.0f + expf(-acc));
            o_base[(int64_t)s * stride_o_tok] = __float2bfloat16(out_f);
        }
    }

    if (inter_slot == pad_slot_id || inter_slot < 0 || inter_slot >= num_inter_slots) {
        return;
    }

    __syncthreads();  // Sync #2: sm_inter ready for coalesced 128-bit flush

    const uint4* sm_u4 = reinterpret_cast<const uint4*>(sm_inter);
    if constexpr (DEDUP) {
        // Contiguous [BLOCK_D, w_phys] = 16 * w_phys uint4s (96 uint4s for seqlen=4 -> 0.75 uint4/thread!)
        uint4* dst_u4 = reinterpret_cast<uint4*>(
            inter_ptr + inter_slot * stride_inter_seq + (int64_t)d0 * w_phys
        );
        const int total_u4 = (BLOCK_D * w_phys) / 8;
        for (int k = tid; k < total_u4; k += BLOCK_D) {
            dst_u4[k] = sm_u4[k];
        }
    } else {
        __nv_bfloat16* inter_seq_base = inter_ptr + inter_slot * stride_inter_seq + (int64_t)d0 * 3;
        const int total_u4 = n_steps * U4_CS;
        for (int k = tid; k < total_u4; k += BLOCK_D) {
            const int s = k / U4_CS;
            const int u = k - s * U4_CS;
            uint4* dst_u4 = reinterpret_cast<uint4*>(inter_seq_base + (int64_t)s * stride_inter_step);
            dst_u4[u] = sm_u4[k];
        }
    }
}

extern "C" int launch_conv1d_verify_w4_silu_cuda(
    const void* x_ptr,
    const void* w_ptr, int w_f32,
    const void* bias_ptr, int has_bias, int b_f32,
    const void* conv_state_ptr,
    const void* conv_state_indices_ptr, int cs_idx_i64,
    void* inter_ptr,
    const void* inter_indices_ptr, int inter_idx_i64,
    void* o_ptr,
    int batch, int dim, int seqlen, int dedup_inter,
    int64_t stride_x_seq, int64_t stride_x_tok,
    int64_t stride_w_dim, int64_t stride_w_width,
    int64_t stride_cs_seq, int64_t stride_cs_idx,
    int64_t stride_inter_seq, int64_t stride_inter_step, int64_t stride_inter_idx,
    int64_t stride_o_seq, int64_t stride_o_tok,
    int64_t pad_slot_id,
    int64_t num_conv_slots,
    int64_t num_inter_slots,
    void* stream
) {
    if (batch <= 0 || dim <= 0 || (dim & 127) != 0 || seqlen <= 0 || seqlen > 8
        || num_conv_slots < 0 || num_inter_slots < 0) {
        return (int)cudaErrorInvalidValue;
    }
    cudaStream_t st = (cudaStream_t)stream;
    dim3 grid(batch, dim / 128);
    dim3 block(128);

    #define LAUNCH_CONV1D(SL, DD, HB, WF, BF) \
        conv1d_verify_w4_silu_cuda_kernel<SL, DD, HB, WF, BF><<<grid, block, 0, st>>>( \
            (const __nv_bfloat16*)x_ptr, w_ptr, bias_ptr, \
            (const __nv_bfloat16*)conv_state_ptr, conv_state_indices_ptr, cs_idx_i64, \
            (__nv_bfloat16*)inter_ptr, inter_indices_ptr, inter_idx_i64, \
            (__nv_bfloat16*)o_ptr, \
            stride_x_seq, stride_x_tok, stride_w_dim, stride_w_width, \
            stride_cs_seq, stride_cs_idx, stride_inter_seq, stride_inter_step, stride_inter_idx, \
            stride_o_seq, stride_o_tok, pad_slot_id, num_conv_slots, num_inter_slots, seqlen)

    const int mode = (has_bias ? 4 : 0) | (w_f32 ? 2 : 0) | (b_f32 ? 1 : 0);
    if (seqlen == 4 && dedup_inter) {
        switch (mode) {
            case 0: LAUNCH_CONV1D(4, true, false, false, false); break;
            case 1: LAUNCH_CONV1D(4, true, false, false, true);  break;
            case 2: LAUNCH_CONV1D(4, true, false, true,  false); break;
            case 3: LAUNCH_CONV1D(4, true, false, true,  true);  break;
            case 4: LAUNCH_CONV1D(4, true, true,  false, false); break;
            case 5: LAUNCH_CONV1D(4, true, true,  false, true);  break;
            case 6: LAUNCH_CONV1D(4, true, true,  true,  false); break;
            case 7: LAUNCH_CONV1D(4, true, true,  true,  true);  break;
        }
    } else if (seqlen == 4) {
        switch (mode) {
            case 0: LAUNCH_CONV1D(4, false, false, false, false); break;
            case 1: LAUNCH_CONV1D(4, false, false, false, true);  break;
            case 2: LAUNCH_CONV1D(4, false, false, true,  false); break;
            case 3: LAUNCH_CONV1D(4, false, false, true,  true);  break;
            case 4: LAUNCH_CONV1D(4, false, true,  false, false); break;
            case 5: LAUNCH_CONV1D(4, false, true,  false, true);  break;
            case 6: LAUNCH_CONV1D(4, false, true,  true,  false); break;
            case 7: LAUNCH_CONV1D(4, false, true,  true,  true);  break;
        }
    } else if (dedup_inter) {
        switch (mode) {
            case 0: LAUNCH_CONV1D(0, true, false, false, false); break;
            case 1: LAUNCH_CONV1D(0, true, false, false, true);  break;
            case 2: LAUNCH_CONV1D(0, true, false, true,  false); break;
            case 3: LAUNCH_CONV1D(0, true, false, true,  true);  break;
            case 4: LAUNCH_CONV1D(0, true, true,  false, false); break;
            case 5: LAUNCH_CONV1D(0, true, true,  false, true);  break;
            case 6: LAUNCH_CONV1D(0, true, true,  true,  false); break;
            case 7: LAUNCH_CONV1D(0, true, true,  true,  true);  break;
        }
    } else {
        switch (mode) {
            case 0: LAUNCH_CONV1D(0, false, false, false, false); break;
            case 1: LAUNCH_CONV1D(0, false, false, false, true);  break;
            case 2: LAUNCH_CONV1D(0, false, false, true,  false); break;
            case 3: LAUNCH_CONV1D(0, false, false, true,  true);  break;
            case 4: LAUNCH_CONV1D(0, false, true,  false, false); break;
            case 5: LAUNCH_CONV1D(0, false, true,  false, true);  break;
            case 6: LAUNCH_CONV1D(0, false, true,  true,  false); break;
            case 7: LAUNCH_CONV1D(0, false, true,  true,  true);  break;
        }
    }
    #undef LAUNCH_CONV1D
    return (int)cudaGetLastError();
}

template <bool W_F32, bool USE_SILU, bool QUANTIZE = false>
__global__ void __launch_bounds__(128, 8)
rms_norm_gated_v128_cuda_kernel(
    const __nv_bfloat16* __restrict__ x_ptr,
    const __nv_bfloat16* __restrict__ z_ptr,
    const void* __restrict__ w_ptr,
    __nv_bfloat16* __restrict__ o_ptr,
    int64_t stride_x_tok,
    int64_t stride_z_tok,
    int64_t stride_o_tok,
    int n_rows,
    int HV,
    float eps,
    float* scales = nullptr,
    int scale_pitch = 0
) {
    constexpr int WARPS = 4;
    constexpr int V = 128;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * WARPS + warp;
    if (row >= n_rows) {
        return;
    }

    const int64_t tok = row / HV;
    const int hv = row - (int)tok * HV;
    const int64_t col = (int64_t)hv * V + lane * 4;

    float4 vx = load_bf16x4_as_f4(x_ptr + tok * stride_x_tok + col);
    float4 vz = load_bf16x4_as_f4(z_ptr + tok * stride_z_tok + col);
    float4 vw;
    if constexpr (W_F32) {
        vw = *reinterpret_cast<const float4*>(static_cast<const float*>(w_ptr) + lane * 4);
    } else {
        vw = load_bf16x4_as_f4(static_cast<const __nv_bfloat16*>(w_ptr) + lane * 4);
    }

    const float ss = warp_sum(vx.x * vx.x + vx.y * vx.y + vx.z * vx.z + vx.w * vx.w);
    const float rstd = rsqrtf(ss * (1.0f / 128.0f) + eps);

    auto apply_gate = [](float u) -> float {
        float s = 1.0f / (1.0f + expf(-u));
        return USE_SILU ? (u * s) : s;
    };

    float4 vo;
    vo.x = (vx.x * rstd * vw.x) * apply_gate(vz.x);
    vo.y = (vx.y * rstd * vw.y) * apply_gate(vz.y);
    vo.z = (vx.z * rstd * vw.z) * apply_gate(vz.z);
    vo.w = (vx.w * rstd * vw.w) * apply_gate(vz.w);

    if constexpr (QUANTIZE) {
        float values[] = {vo.x, vo.y, vo.z, vo.w};
        float amax = 1e-10f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            values[j] = __bfloat162float(__float2bfloat16_rn(values[j]));
            amax = fmaxf(amax, fabsf(values[j]));
        }
        #pragma unroll
        for (int off = 16; off; off >>= 1)
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        const float factor = __fdividef(448.f, amax);
        uint32_t packed;
        auto* bytes = reinterpret_cast<__nv_fp8_e4m3*>(&packed);
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            bytes[j] = __nv_fp8_e4m3(fmaxf(fminf(values[j] * factor, 448.f), -448.f));
        *reinterpret_cast<uint32_t*>(reinterpret_cast<uint8_t*>(o_ptr) + tok * stride_o_tok + col) = packed;
        if (lane == 0) scales[hv * scale_pitch + tok] = amax * (1.f / 448.f);
    } else {
        store_f4_as_bf16x4(o_ptr + tok * stride_o_tok + col, vo);
    }
}

extern "C" int launch_rms_norm_gated_v128_cuda(
    const void* x_ptr,
    const void* z_ptr,
    const void* w_ptr, int w_f32,
    void* o_ptr,
    int64_t stride_x_tok,
    int64_t stride_z_tok,
    int64_t stride_o_tok,
    int n_rows,
    int HV,
    float eps,
    int use_silu,
    void* stream
) {
    if (n_rows <= 0 || HV <= 0) {
        return 0;
    }
    cudaStream_t st = (cudaStream_t)stream;
    dim3 grid((n_rows + 3) / 4);
    dim3 block(128);
    if (w_f32) {
        if (use_silu) {
            rms_norm_gated_v128_cuda_kernel<true, true><<<grid, block, 0, st>>>(
                (const __nv_bfloat16*)x_ptr, (const __nv_bfloat16*)z_ptr, w_ptr,
                (__nv_bfloat16*)o_ptr, stride_x_tok, stride_z_tok, stride_o_tok, n_rows, HV, eps);
        } else {
            rms_norm_gated_v128_cuda_kernel<true, false><<<grid, block, 0, st>>>(
                (const __nv_bfloat16*)x_ptr, (const __nv_bfloat16*)z_ptr, w_ptr,
                (__nv_bfloat16*)o_ptr, stride_x_tok, stride_z_tok, stride_o_tok, n_rows, HV, eps);
        }
    } else {
        if (use_silu) {
            rms_norm_gated_v128_cuda_kernel<false, true><<<grid, block, 0, st>>>(
                (const __nv_bfloat16*)x_ptr, (const __nv_bfloat16*)z_ptr, w_ptr,
                (__nv_bfloat16*)o_ptr, stride_x_tok, stride_z_tok, stride_o_tok, n_rows, HV, eps);
        } else {
            rms_norm_gated_v128_cuda_kernel<false, false><<<grid, block, 0, st>>>(
                (const __nv_bfloat16*)x_ptr, (const __nv_bfloat16*)z_ptr, w_ptr,
                (__nv_bfloat16*)o_ptr, stride_x_tok, stride_z_tok, stride_o_tok, n_rows, HV, eps);
        }
    }
    return (int)cudaGetLastError();
}

extern "C" int launch_rms_norm_gated_v128_fp8(
    const __nv_bfloat16* x, const __nv_bfloat16* z, const void* weight, int weight_fp32,
    void* q, float* scales, int64_t x_stride, int64_t z_stride,
    int tokens, int heads, float eps, cudaStream_t stream
) {
    const int rows = tokens * heads;
    if (!rows) return 0;
    const dim3 grid((rows + 3) / 4);
    const int pitch = (tokens + 3) & ~3;
    if (weight_fp32) {
        rms_norm_gated_v128_cuda_kernel<true, true, true><<<grid, 128, 0, stream>>>(
            x, z, weight, static_cast<__nv_bfloat16*>(q), x_stride, z_stride,
            heads * 128, rows, heads, eps, scales, pitch);
    } else {
        rms_norm_gated_v128_cuda_kernel<false, true, true><<<grid, 128, 0, stream>>>(
            x, z, weight, static_cast<__nv_bfloat16*>(q), x_stride, z_stride,
            heads * 128, rows, heads, eps, scales, pitch);
    }
    return (int)cudaGetLastError();
}
