// Native Hopper CUDA C++ Fused GemmaRMSNorm + Group-128 Block-FP8 Quantization (`fp8_norm_cuda.cu`).
//
// Matches FlashInfer/sgl_kernel `GemmaFusedAddRMSNorm` (H=5120 -> VEC_SIZE=8, 640 threads = 20 warps,
// exact 2-stage shfl_xor reduction + rsqrtf + FP32 residual accumulation) AND fuses group-128
// TMA-aligned DeepGEMM Block-FP8 quantization directly in registers via 4 half-warp shuffles
// (16 threads x 8 elements = 128 elements = 1 FP8 group, zero extra __syncthreads(), zero smem_x).

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <stdint.h>
#include <math.h>

__device__ __forceinline__ float _rsqrt_exact_match(float x) {
    // Matches FlashInfer `math::rsqrt` (PTX rsqrt.approx.ftz.f32) or CUDA `rsqrtf`.
    float y;
    asm volatile("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

template <bool HAS_RESIDUAL, bool WRITE_BF16, bool ADD_ONE, bool USE_APPROX_RSQRT, int VECTORS>
__global__ void fused_gemma_add_rmsnorm_group128_fp8_kernel(
    const __nv_bfloat16* __restrict__ x_ptr,
    __nv_bfloat16* __restrict__ res_ptr,
    const __nv_bfloat16* __restrict__ w_ptr,
    __nv_fp8_e4m3* __restrict__ q_out_ptr,
    float* __restrict__ s_col_ptr,
    __nv_bfloat16* __restrict__ bf16_out_ptr,
    int m,
    int m_pad,
    int h,
    float eps
) {
    const int row = blockIdx.x;
    const int lane = threadIdx.x;       // 0..31
    const int warp_id = threadIdx.y;    // 0..(num_warps - 1)
    const int num_warps = blockDim.y;
    const int tid = warp_id * 32 + lane;
    if (row >= m) {
        for (int col = tid * 8; col < h; col += 8 * 32 * num_warps) {
            *reinterpret_cast<uint2*>(q_out_ptr + (int64_t)row * h + col) = make_uint2(0, 0);
            if ((col % 128) == 0) s_col_ptr[(int64_t)(col / 128) * m_pad + row] = 1.f;
        }
        return;
    }
    __shared__ float smem[32];
    float x_reg[VECTORS][8];
    float sum_sq = 0.0f;
    #pragma unroll
    for (int t = 0; t < VECTORS; ++t) {
        const int col_base = (tid + t * 32 * num_warps) * 8;
        const int64_t off = (int64_t)row * h + col_base;
        uint4 ux = *reinterpret_cast<const uint4*>(x_ptr + off);
        const __nv_bfloat16* xb = reinterpret_cast<const __nv_bfloat16*>(&ux);

        if constexpr (HAS_RESIDUAL) {
            uint4 ur = *reinterpret_cast<const uint4*>(res_ptr + off);
            __nv_bfloat16* rb = reinterpret_cast<__nv_bfloat16*>(&ur);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                float v = __bfloat162float(xb[j]) + __bfloat162float(rb[j]);
                sum_sq += v * v;
                rb[j] = __float2bfloat16(v);
                x_reg[t][j] = v;
            }
            *reinterpret_cast<uint4*>(res_ptr + off) = ur;
        } else {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                float v = __bfloat162float(xb[j]);
                sum_sq += v * v;
                x_reg[t][j] = v;
            }
        }
    }

    // FlashInfer CuTe uses ascending XOR offsets, legacy CUDA descending.
#pragma unroll
    for (int stage = 0; stage < 5; ++stage) {
        const int offset = VECTORS > 1 ? (1 << stage) : (16 >> stage);
        sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, offset);
    }
    if (lane == 0) {
        smem[warp_id] = sum_sq;
    }
    __syncthreads();

    if (warp_id == 0) {
        float s = (lane < num_warps) ? smem[lane] : 0.0f;
#pragma unroll
        for (int stage = 0; stage < 5; ++stage) {
            const int offset = VECTORS > 1 ? (1 << stage) : (16 >> stage);
            s += __shfl_xor_sync(0xffffffffu, s, offset);
        }
        if (lane == 0) {
            smem[0] = s;
        }
    }
    __syncthreads();

    const float mean_sq = smem[0] / static_cast<float>(h) + eps;
    const float rms_rcp = USE_APPROX_RSQRT ? _rsqrt_exact_match(mean_sq) : rsqrtf(mean_sq);

    #pragma unroll
    for (int t = 0; t < VECTORS; ++t) {
        const int col_base = (tid + t * 32 * num_warps) * 8;
        const int group = col_base / 128;
        const int64_t off = (int64_t)row * h + col_base;
        uint4 uw = *reinterpret_cast<const uint4*>(w_ptr + col_base);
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

        if constexpr (WRITE_BF16) {
            *reinterpret_cast<uint4*>(bf16_out_ptr + off) = uy_bf16;
        }

        // Half-warp (16 threads x 8 = 128 elements) group amax reduction — zero __syncthreads()!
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
    }
}

extern "C" int launch_fused_gemma_add_rmsnorm_group128_fp8(
    const void* x_ptr,
    void* res_ptr,
    const void* w_ptr,
    void* q_out_ptr,
    void* s_col_ptr,
    void* bf16_out_ptr,
    int m,
    int m_pad,
    int h,
    float eps,
    int has_residual,
    int write_bf16,
    int add_one,
    int use_approx_rsqrt,
    int cute_5120,
    cudaStream_t stream
) {
    if ((h & 255) != 0 || h <= 0 || h > 8192) {
        return -1;
    }
    if ((reinterpret_cast<uintptr_t>(x_ptr) | reinterpret_cast<uintptr_t>(w_ptr)
         | (has_residual ? reinterpret_cast<uintptr_t>(res_ptr) : 0)
         | (write_bf16 ? reinterpret_cast<uintptr_t>(bf16_out_ptr) : 0)) & 15u) {
        return -1;
    }
    if (cute_5120 && h != 5120) return -1;
    const int num_warps = cute_5120 ? 2 : h / 256;
    dim3 grid(m_pad);
    dim3 block(32, num_warps);

    const auto* x = static_cast<const __nv_bfloat16*>(x_ptr);
    auto* r = static_cast<__nv_bfloat16*>(res_ptr);
    const auto* w = static_cast<const __nv_bfloat16*>(w_ptr);
    auto* q = static_cast<__nv_fp8_e4m3*>(q_out_ptr);
    auto* s = static_cast<float*>(s_col_ptr);
    auto* bo = static_cast<__nv_bfloat16*>(bf16_out_ptr);

#define DISPATCH_MODE(HR, WB, AO, AR) \
    if (cute_5120) { \
        fused_gemma_add_rmsnorm_group128_fp8_kernel<HR, WB, AO, AR, 10><<<grid, block, 0, stream>>>( \
            x, r, w, q, s, bo, m, m_pad, h, eps); \
    } else { \
        fused_gemma_add_rmsnorm_group128_fp8_kernel<HR, WB, AO, AR, 1><<<grid, block, 0, stream>>>( \
            x, r, w, q, s, bo, m, m_pad, h, eps); \
    } \
    return (cudaGetLastError() == cudaSuccess) ? 0 : -2;

    const int key = ((has_residual ? 1 : 0) << 3)
                  | ((write_bf16 ? 1 : 0) << 2)
                  | ((add_one ? 1 : 0) << 1)
                  | (use_approx_rsqrt ? 1 : 0);
    switch (key) {
        case 0:  DISPATCH_MODE(false, false, false, false)
        case 1:  DISPATCH_MODE(false, false, false, true)
        case 2:  DISPATCH_MODE(false, false, true,  false)
        case 3:  DISPATCH_MODE(false, false, true,  true)
        case 4:  DISPATCH_MODE(false, true,  false, false)
        case 5:  DISPATCH_MODE(false, true,  false, true)
        case 6:  DISPATCH_MODE(false, true,  true,  false)
        case 7:  DISPATCH_MODE(false, true,  true,  true)
        case 8:  DISPATCH_MODE(true,  false, false, false)
        case 9:  DISPATCH_MODE(true,  false, false, true)
        case 10: DISPATCH_MODE(true,  false, true,  false)
        case 11: DISPATCH_MODE(true,  false, true,  true)
        case 12: DISPATCH_MODE(true,  true,  false, false)
        case 13: DISPATCH_MODE(true,  true,  false, true)
        case 14: DISPATCH_MODE(true,  true,  true,  false)
        case 15: DISPATCH_MODE(true,  true,  true,  true)
        default: return -3;
    }
#undef DISPATCH_MODE
}
