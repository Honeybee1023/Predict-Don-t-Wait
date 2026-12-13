"""High-throughput Hopper SM90 CUDA D=32 page-size=64 FP8 & INT4 Indexer scorers.

Architecture (v3 — Native SM90 `HMMA.16816.F16` 2x Tensor Core + Zero-Spill + Dual C2F Output):
  Why v2 (`HMMA.16816.F32`) plateaued at `1.66 ms` for BOTH INT4 (`16 B/tok`) and FP8 (`32 B/tok`):
  - On Hopper SM90, `mma.sync.aligned.m16n8k16.f32.f16.f16.f32` runs at HALF the Tensor Core
    throughput of `mma.sync.aligned.m16n8k16.f16.f16.f16.f16` (494.7 vs 989.4 TFLOPs on H200)
    and consumes 4 accumulator registers per tile instead of 2, causing 24B spills in the
    heaviest 64-reg template specializations at `__launch_bounds__(256, 4)`.

  v3 upgrades BOTH throughput and register efficiency while preserving full compatibility:
  1. **Native `HMMA.16816.F16` Accumulate Path (`use_f16_acc=True` default, selectable)**:
     - Uses 2-slice `mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16` (`2` regs `d01, d23`
       instead of `4` floats -> 2x SM90 Tensor Core throughput & half the accumulator regs).
     - Interleaves `ri=0` and `ri=1` MMAs for `R_PAD=16` (`NR=2`) to eliminate back-to-back
       RAW latency stalls between slice-0 and slice-1 accumulation.
     - Packed `half2` ReLU + weighted FMA epilogue (`__hmax2` + `__hmul2`/`__hfma2`) with
       2-shuffle `__half2` reduction and 1-shuffle warp transpose (mirroring `d16_p64_cuda.py`).
     - Warp-0 per-request weight normalization (`w_scale = max|w|`, normalized `w_h in [-1, 1]`)
       eliminates FP16 subnormal underflow (`q_mul = 1e-7`) AND FP16 overflow (`w = 1e4`),
       with `w_scale = 1.0f` fallback for all-zero weights so `-INFINITY * w_scale` never NaNs.
     - Selectable `use_f16_acc=False` keeps the bit-exact `HMMA.16816.F32` path for head-to-head
       parity & throughput audits.
  2. **Zero-Spill CTA Metadata (`D32ReqMeta` in SMEM -> 0B Spills Across ALL Kernels)**:
     - Moves CTA-uniform per-request scalars and 64-bit row pointers (`rtt_row`, `sc_row`,
       `sm_row`, `chunk_row`, `tl`, `first_q_pos`, `local_thresh`, `w_scale`) into a 64-byte
       `__shared__ D32ReqMeta`, freeing ~16 live registers per thread across the inner loop ->
       guaranteed **0B local memory spills** across ALL specializations (both `F16` and `F32` acc)
       at 4 CTAs/SM (`__launch_bounds__(256, 4)`).
  3. **INT4 (`16 B/tok`) & FP8 (`32 B/tok`) Unpack**:
     - INT4: 2-stage software-pipelined `ld.global.cs.u32` + 22-inst Marlin `lop3.b32 (0xEA)`
       + `__hadd2` (`0x6400` / `-1032.0h`) bit-exact unpack into 2 x 16-dim FP16 K-slices.
     - FP8: 2-stage software-pipelined coalesced 256B `ld.global.cs.v2.u32` + 8 hardware
       `cvt.rn.f16x2.e4m3x2` once per warp-step.
  4. **Fused Subpage-16 / Page-64 AND Dual-Output `chunk_max_f32` for 2-Stage C2F Exact TopK**:
     - `subpage_g=0`, `chunk_max_out=None`: full-token `sc_bf16` + optional `sm_f32`.
     - `subpage_g=0`, `chunk_max_out!=None` (`chunk_max_g in {16, 64}`): ALSO writes
       `chunk_max_f32 [BS, CHUNK_STRIDE]` computed in registers from `__bfloat162float(bf)` via
       4 warp shuffles (`G=16`, zero SMEM, zero extra HBM reads) or 64B SMEM (`G=64`), giving
       a bit-exact upper bound `chunk_max_f32[b, c] == max_{t in c} float(sc_bf16[b, t])` for
       lossless 2-stage coarse-to-fine exact TopK (`c2f_topk_cuda.py`).
     - `subpage_g=16` or `64`: chunk-only `float32` scores compatible with
       `subpage_topk_cuda.launch_subpage_topk_gather`.
"""

from __future__ import annotations

import ctypes
import hashlib
import math
import os
import struct
import subprocess
from pathlib import Path
from typing import Any, Optional, Sequence, Tuple

from sparseattn.decode._cuda_jit import build_and_load_cuda_so, build_nvcc_cmd

try:
    import torch
    from torch import Tensor
except ImportError:  # pragma: no cover - CPU-only login environments without PyTorch
    torch = None  # type: ignore[assignment]
    Tensor = Any  # type: ignore[misc,assignment]

SUBPAGE_SENTINEL: float = 1.0e30

_CUDA_SRC = r"""
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <math.h>

#define D32_SUBPAGE_SENTINEL 1.0e30f

#ifndef D32_LSE_SFU_EXP2_COUNT
#define D32_LSE_SFU_EXP2_COUNT 2
#endif

#ifndef D32_LSE_F16X2
#define D32_LSE_F16X2 0
#endif

#ifndef D32_LSE_F16X2_ALU
#define D32_LSE_F16X2_ALU 0
#endif

// Zero-SFU, Zero-F2I fast exp2(x) for x <= 0 using IEEE-754 magic-bias rounding.
// Uses ONLY FP32 FMNMX/FADD/FFMA (128 ops/clk/SM) + INT32 SHL/IADD (64 ops/clk/SM):
// ZERO MUFU.EX2 and ZERO F2I (which shares Hopper SM90's 16/clk SFU/XU pipe).
// Accurate to <0.08% rel err (<8e-4 LSE abs err) for x in [-120, 0];
// clamps x < -120 to 2^-120 (~7.5e-37, strictly normal -> zero FTZ/subnormal issues
// and zero padded-head contamination in FP32).
__device__ __forceinline__ float fast_exp2_neg_alu(float x) {
    float xc = fmaxf(x, -120.0f);
    // CRITICAL: Inline PTX `add.rn.f32` with hex literals +/-12582912.0f
    // (`0f4b400000` / `0fcb400000`) guarantees `nvcc -O3 --use_fast_math` NEVER
    // algebraically folds `(xc + MAGIC) - MAGIC` back into `xc`, and encodes
    // MAGIC as an inline 32-bit immediate (0 extra registers).
    float t, nf;
    asm("add.rn.f32 %0, %1, 0f4b400000;" : "=f"(t)  : "f"(xc));
    asm("add.rn.f32 %0, %1, 0fcb400000;" : "=f"(nf) : "f"(t));
    float f = xc - nf; // exact fractional residual in [-0.5, +0.5]
    // Degree-3 Taylor polynomial of 2^f on [-0.5, 0.5]: exact 1.0 at f=0, max rel err < 8e-4
    float p = fmaf(0.05550411f, f, 0.24022651f);
    p = fmaf(p, f, 0.69314718f);
    p = fmaf(p, f, 1.0f);
    // 0x4b400000 has low 22 bits == 0, so (__float_as_uint(t) << 23) == ((uint32_t)n << 23) mod 2^32.
    uint32_t bits = __float_as_uint(p) + (__float_as_uint(t) << 23);
    return __uint_as_float(bits);
}

template<bool USE_SFU>
__device__ __forceinline__ float lse_exp2_neg(float x) {
    if constexpr (USE_SFU) {
        float y;
        asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
        return y;
    } else {
        return fast_exp2_neg_alu(x);
    }
}

// Hopper SM90 packed FP16x2 base-2 exponential via inline PTX `ex2.approx.f16x2`.
// PTX ISA 7.0+ syntax has no `.ftz` qualifier on `.f16x2` (subnormals are supported in
// hardware, max relative error <= 2^-9.9). Unlike `<cuda_fp16.h>` `h2exp2()` (which widens
// to FP32 + 2x MUFU.EX2 + 2x FFMA + F2FP), inline `ex2.approx.f16x2` avoids FP32 widening
// and pairs directly with packed `__hadd2` + `__shfl_xor_sync` in FP16x2.
__device__ __forceinline__ __half2 lse_ex2_approx_f16x2(__half2 x) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    uint32_t in = *reinterpret_cast<const uint32_t*>(&x);
    uint32_t out;
    asm("ex2.approx.f16x2 %0, %1;" : "=r"(out) : "r"(in));
    return *reinterpret_cast<const __half2*>(&out);
#else
    return h2exp2(x);
#endif
}

// Zero-SFU, Zero-F2I packed FP16x2 exp2(x) for x <= 0 on Hopper's 256/clk FP16x2 pipe.
// 10 instructions per 2 elements (8 FP16x2 + 2 INT32), verified exhaustively across all
// 32,768 non-positive FP16 inputs: max abs err 0.001106, mean rel err 0.017% on [-14, 0],
// exact +0.0h for x <= -14.5h / -INFINITY (zero padded-head leak), exact 1.0h at 0.0h.
__device__ __forceinline__ __half2 fast_exp2_neg_f16x2_alu(__half2 x) {
    const __half2 neg15 = __float2half2_rn(-15.0f);
    __half2 xc = __hmax2(x, neg15);
    uint32_t xc_u32 = *reinterpret_cast<const uint32_t*>(&xc);
    uint32_t t_u32, nf_u32;
    // Inline PTX add.rn.f16x2 with +/-1039.0h (0x640F / 0xE40F) prevents --use_fast_math
    // folding; xc in [-15, 0] -> t in [1024, 1039] (ULP==1.0 exact) -> low 5 bits == n + 15.
    asm("add.rn.f16x2 %0, %1, %2;" : "=r"(t_u32)  : "r"(xc_u32), "r"(0x640F640Fu));
    asm("add.rn.f16x2 %0, %1, %2;" : "=r"(nf_u32) : "r"(t_u32),  "r"(0xE40FE40Fu));
    __half2 nf = *reinterpret_cast<const __half2*>(&nf_u32);
    __half2 f = __hsub2(xc, nf);
    __half2 p = __hfma2(__float2half2_rn(0.05550411f), f, __float2half2_rn(0.24022651f));
    p = __hfma2(p, f, __float2half2_rn(0.69314718f));
    p = __hfma2(p, f, __float2half2_rn(1.0f));
    // (n + 15) << 10 is exact IEEE-754 FP16 2^n for n in [-14, 0], and exact +0.0h for n == -15.
    uint32_t scale_u32 = (t_u32 & 0x001F001Fu) << 10;
    __half2 scale = *reinterpret_cast<const __half2*>(&scale_u32);
    return __hmul2(p, scale);
}

__device__ __forceinline__ uint32_t cvt_fp8x2_to_fp16x2(uint16_t x) {
    uint32_t out;
    asm volatile("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(out) : "h"(x));
    return out;
}

__device__ __forceinline__ void ld_global_cs_u32(uint32_t &dst, const void* ptr) {
    asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(dst) : "l"(ptr));
}

__device__ __forceinline__ void ld_global_cs_v2_u32(uint32_t &x, uint32_t &y, const void* ptr) {
    asm volatile("ld.global.cs.v2.u32 {%0, %1}, [%2];" : "=r"(x), "=r"(y) : "l"(ptr));
}

// Marlin-style bit-exact unpack of 2 offset-binary INT4 nibbles at bits [3:0] & [19:16]:
//   u in [0..15] -> float16(u - 8) in [-8.0, +7.0]
// Uses 1 LOP3.LUT (0xEA: (A & B) | C) + 1 HADD2 = 2 instructions per 2 values!
// FP16 0x6400 = 1024.0h (ULP = 1.0), 0xe408 = -1032.0h -> (1024 + u) - 1032 = u - 8 exact.
__device__ __forceinline__ uint32_t unpack_int4x2_to_f16x2(uint32_t shifted_w) {
    uint32_t m;
    asm("lop3.b32 %0, %1, %2, %3, 0xEA;"
        : "=r"(m)
        : "r"(shifted_w), "r"(0x000f000fu), "r"(0x64006400u));
    constexpr uint32_t BIAS_U32 = 0xe408e408u; // {-1032.0h, -1032.0h}
    __half2 h = __hadd2(
        *reinterpret_cast<const __half2*>(&m),
        *reinterpret_cast<const __half2*>(&BIAS_U32)
    );
    return *reinterpret_cast<const uint32_t*>(&h);
}

// Unpack 8 offset-binary INT4 nibbles packed in `kr0` (row g) and `kr1` (row g+8):
//   bits [3:0]=c0, [7:4]=c2, [11:8]=c4, [15:12]=c6
//   bits [19:16]=c1, [23:20]=c3, [27:24]=c5, [31:28]=c7
// directly into two 16-dim FP16 MMA A-fragments (22 instructions total, 0 cvt/F2FP/prmt!):
//   Slice 0 (a0..a3): dims {4t+0, 4t+1, 16+4t+0, 16+4t+1}
//   Slice 1 (c0..c3): dims {4t+2, 4t+3, 16+4t+2, 16+4t+3}
__device__ __forceinline__ void unpack_int4_pair_to_f16_slices(
    uint32_t kr0, uint32_t kr1,
    uint32_t &a0, uint32_t &a1, uint32_t &a2, uint32_t &a3,
    uint32_t &c0, uint32_t &c1, uint32_t &c2, uint32_t &c3
) {
    a0 = unpack_int4x2_to_f16x2(kr0);
    a1 = unpack_int4x2_to_f16x2(kr1);
    a2 = unpack_int4x2_to_f16x2(kr0 >> 8);
    a3 = unpack_int4x2_to_f16x2(kr1 >> 8);
    c0 = unpack_int4x2_to_f16x2(kr0 >> 4);
    c1 = unpack_int4x2_to_f16x2(kr1 >> 4);
    c2 = unpack_int4x2_to_f16x2(kr0 >> 12);
    c3 = unpack_int4x2_to_f16x2(kr1 >> 12);
}

// Unpack 16 FP8 E4M3 bytes from 2 coalesced 64-bit loads (row g: {k0_lo, k0_hi}, row g+8: {k1_lo, k1_hi})
// into two 16-dim FP16 MMA A-fragments (only 8 hardware cvt.rn.f16x2.e4m3x2 ONCE per warp-step!):
//   Slice 0 (a0..a3): dims {8t+0, 8t+1, 8t+4, 8t+5}
//   Slice 1 (c0..c3): dims {8t+2, 8t+3, 8t+6, 8t+7}
__device__ __forceinline__ void unpack_fp8_pair_to_f16_slices(
    uint32_t k0_lo, uint32_t k0_hi, uint32_t k1_lo, uint32_t k1_hi,
    uint32_t &a0, uint32_t &a1, uint32_t &a2, uint32_t &a3,
    uint32_t &c0, uint32_t &c1, uint32_t &c2, uint32_t &c3
) {
    a0 = cvt_fp8x2_to_fp16x2((uint16_t)(k0_lo & 0xffffu));
    a1 = cvt_fp8x2_to_fp16x2((uint16_t)(k1_lo & 0xffffu));
    a2 = cvt_fp8x2_to_fp16x2((uint16_t)(k0_hi & 0xffffu));
    a3 = cvt_fp8x2_to_fp16x2((uint16_t)(k1_hi & 0xffffu));
    c0 = cvt_fp8x2_to_fp16x2((uint16_t)(k0_lo >> 16));
    c1 = cvt_fp8x2_to_fp16x2((uint16_t)(k1_lo >> 16));
    c2 = cvt_fp8x2_to_fp16x2((uint16_t)(k0_hi >> 16));
    c3 = cvt_fp8x2_to_fp16x2((uint16_t)(k1_hi >> 16));
}

// Native SM90 HMMA.16816.F16 (2x Tensor Core throughput + half the accumulator regs of F32!)
__device__ __forceinline__ void mma_m16n8k16_f16_f16_zero(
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

__device__ __forceinline__ void mma_m16n8k16_f16_f16_acc(
    uint32_t &d01, uint32_t &d23,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
        "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%0, %1};\n"
        : "+r"(d01), "+r"(d23)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1)
    );
}

// Native SM90 HMMA.16816.F32 (selectable reference / high-precision accumulate path)
__device__ __forceinline__ void mma_m16n8k16_f32_f16_zero(
    float &d0, float &d1, float &d2, float &d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    float z = 0.0f;
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(z), "f"(z), "f"(z), "f"(z)
    );
}

__device__ __forceinline__ void mma_m16n8k16_f32_f16_acc(
    float &d0, float &d1, float &d2, float &d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1)
    );
}

// CTA-uniform per-request metadata parked in SMEM (64B) to free ~16 live regs/thread -> 0B spills!
struct D32ReqMeta {
    int32_t b_p0;
    int32_t b_p1;
    int32_t tl;
    int32_t first_q_pos;
    int32_t local_thresh;
    float   w_scale;
    const int32_t* rtt_row;
    void*          sc_row;
    float*         sm_row;
    float*         chunk_row;
};

// Trivially default-constructible SMEM weight storage (packed uint32_t half2 for F16 acc, float2 for F32 acc)
template<bool USE_F16_ACC, int Q_PER_REQ, int NR>
struct SmemWStorage {
    float2 data[Q_PER_REQ][NR][4];
};

template<int Q_PER_REQ, int NR>
struct SmemWStorage<true, Q_PER_REQ, NR> {
    uint32_t data[Q_PER_REQ][NR][4];
};

// Prepare FP16 Q_H [N_TOK, R_PAD, 32] (sign-adjusted by sign(q_mul)) and
// full FP32 W_F32 [N_TOK, R_PAD] (IW * |q_mul|, zero-padded for r >= R_ACT).
// Keeps |q_mul| in FP32 W_F32 to avoid any FP16 subnormal underflow on tiny scales.
__global__ void prep_d32_qw_fp16_kernel(
    const __nv_bfloat16* __restrict__ IQ,   // [N_TOK, R_ACT, 32]
    const float* __restrict__ IW,           // [N_TOK, R_ACT]
    __half* __restrict__ Q_H,               // [N_TOK, R_PAD, 32]
    float* __restrict__ W_F32,              // [N_TOK, R_PAD]
    int N_TOK, int R_ACT, int R_PAD, float q_mul
) {
    int tok = blockIdx.x;
    if (tok >= N_TOK) return;
    int tid = threadIdx.x;
    float q_sign = (q_mul < 0.0f) ? -1.0f : 1.0f;
    float w_mul = fabsf(q_mul);
    int total_q = R_PAD * 32;
    for (int i = tid; i < total_q; i += blockDim.x) {
        int r = i >> 5;
        int d = i & 31;
        float v = 0.0f;
        if (r < R_ACT) {
            v = __bfloat162float(IQ[((size_t)tok * R_ACT + r) * 32 + d]) * q_sign;
        }
        Q_H[((size_t)tok * R_PAD + r) * 32 + d] = __float2half(v);
    }
    for (int r = tid; r < R_PAD; r += blockDim.x) {
        float w = (r < R_ACT) ? (IW[(size_t)tok * R_ACT + r] * w_mul) : 0.0f;
        W_F32[(size_t)tok * R_PAD + r] = w;
    }
}

// Pack K [N_TOK, 32] bf16 -> pre-interleaved INT4 [N_TOK, 16] uint8 (4 x uint32_t/tok)
// + per-token scale (optional). All 8 __shfl_sync calls are strictly warp-convergent!
__global__ void pack_d32_int4_k_kernel(
    const __nv_bfloat16* __restrict__ K_BF16, // [N_TOK, 32]
    uint32_t* __restrict__ K_INT4_OUT,        // [N_TOK, 4] (16 bytes/tok)
    float* __restrict__ K_SCALES_OUT,         // [N_TOK] (nullable)
    int N_TOK, float static_k_scale
) {
    int tok = blockIdx.x * blockDim.y + threadIdx.y;
    if (tok >= N_TOK) return; // warp-uniform (blockDim.x == 32)
    int d = threadIdx.x;      // 0..31
    float v = __bfloat162float(K_BF16[(size_t)tok * 32 + d]);
    float sc = static_k_scale;
    if (sc <= 0.0f) {
        float amax = fabsf(v);
        #pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        }
        sc = fmaxf(amax / 7.0f, 1e-8f);
    }
    int q = __float2int_rn(v / sc);
    q = max(-8, min(7, q)) + 8; // offset-binary 0..15

    // Hoist all 8 __shfl_sync unconditionally before guarding global stores (no warp divergence!)
    int t = d & 3;
    int c0 = __shfl_sync(0xffffffffu, q, t * 4 + 0);
    int c1 = __shfl_sync(0xffffffffu, q, t * 4 + 1);
    int c2 = __shfl_sync(0xffffffffu, q, t * 4 + 2);
    int c3 = __shfl_sync(0xffffffffu, q, t * 4 + 3);
    int c4 = __shfl_sync(0xffffffffu, q, 16 + t * 4 + 0);
    int c5 = __shfl_sync(0xffffffffu, q, 16 + t * 4 + 1);
    int c6 = __shfl_sync(0xffffffffu, q, 16 + t * 4 + 2);
    int c7 = __shfl_sync(0xffffffffu, q, 16 + t * 4 + 3);

    if (d < 4) {
        uint32_t packed =
            ((uint32_t)c0) | ((uint32_t)c2 << 4) | ((uint32_t)c4 << 8) | ((uint32_t)c6 << 12) |
            ((uint32_t)c1 << 16) | ((uint32_t)c3 << 20) | ((uint32_t)c5 << 24) | ((uint32_t)c7 << 28);
        K_INT4_OUT[(size_t)tok * 4 + t] = packed;
        if (t == 0 && K_SCALES_OUT != nullptr) {
            K_SCALES_OUT[tok] = sc;
        }
    }
}

__global__ void build_d32_page_prefix_kernel(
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

// Unified SM90 D=32 page-64 scorer supporting:
//   IS_INT4 = false     -> 32 B/tok FP8 E4M3 K-pool (coalesced 256B v2.u32 + 8x cvt)
//   IS_INT4 = true      -> 16 B/tok pre-interleaved INT4 K-pool (22-inst Marlin lop3+hadd2)
//   USE_F16_ACC = true  -> 2x throughput HMMA.16816.F16 + half2 ReLU/FMA (or FP32 LSE)
//   USE_F16_ACC = false -> bit-exact HMMA.16816.F32 + FP32 ReLU/FMA (or FP32 LSE)
//   ACT_LSE = false     -> ReLU(Q @ K^T) weighted sum across R heads
//   ACT_LSE = true      -> exact logsumexp_{r < R_ACT}((Q_r @ K^T) * w_r * k_sc)
//   SUBPAGE_G = 0       -> full-token bf16 scores (SC_OUT) + optional sm_f32 + optional dual chunk_max_f32 (G=16/64)
//   SUBPAGE_G = 16      -> in-register warp max-reduced fp32 subpage-16 scores (SC_OUT)
//   SUBPAGE_G = 64      -> 4-warp SMEM max-reduced fp32 page-64 scores (SC_OUT)
template<int R_PAD, int Q_PER_REQ, bool IS_INT4, bool USE_K_SCALE, int SUBPAGE_G, bool USE_F16_ACC, bool ACT_LSE = false>
__global__ void __launch_bounds__(256, 4)
d32_p64_score_ragged_kernel(
    const __half* __restrict__ Q_H,            // [BS, Q_PER_REQ, R_PAD, 32]
    const float* __restrict__ W_F32,           // [BS, Q_PER_REQ, R_PAD]
    const uint8_t* __restrict__ IK_POOL,       // [POOL_SLOTS, IS_INT4 ? 16 : 32]
    const float* __restrict__ IK_SCALES,       // [POOL_SLOTS] (only if USE_K_SCALE)
    const int32_t* __restrict__ REQ_POOL_IDX,  // [BS]
    const int32_t* __restrict__ TOTAL_LENS,    // [BS]
    const int32_t* __restrict__ PAGE_PREFIX,   // [BS + 1]
    const int32_t* __restrict__ REQ_TO_TOKEN,  // [MAX_REQS, RTT_STRIDE]
    void* __restrict__ SC_OUT,                 // [BS, SCORE_STRIDE] (bf16 if G=0, else f32)
    float* __restrict__ SM_F32,                // [BS, SAMPLE_STRIDE] (only if G=0, nullable)
    float* __restrict__ CHUNK_MAX_OUT,         // [BS, CHUNK_STRIDE] (only if G=0, nullable)
    int BS, int RTT_STRIDE, int SCORE_STRIDE, int SAMPLE_STRIDE,
    int CHUNK_STRIDE, int DUAL_CHUNK_G,
    int SINK_TOKENS, int LOCAL_WINDOW,
    int SLICE_ID, int NUM_SLICES,
    int R_ACT = R_PAD
) {
    static_assert(SUBPAGE_G == 0 || SUBPAGE_G == 16 || SUBPAGE_G == 64, "SUBPAGE_G must be 0, 16, or 64");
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

    // SMEM-pinned Q (<= 4 KB, conflict-free uint4 LDS.128), W (<= 256 B, broadcast LDS),
    // 64B double-buffered page-max scratch, and 64B CTA-uniform request metadata. Total < 4.5 KB!
    __shared__ uint4 smem_q[Q_PER_REQ][NR][32];
    __shared__ SmemWStorage<(USE_F16_ACC && !ACT_LSE), Q_PER_REQ, NR> smem_w;
    __shared__ float smem_pg_max[2][2][4];
    __shared__ D32ReqMeta smem_req;

    int ping = 0;
    bool req_loaded = false;

    auto load_req = [&](int b) {
        if (req_loaded) {
            // Ensure all 8 warps finished reading previous request's smem_q / smem_w / smem_req
            __syncthreads();
        }
        int tid = threadIdx.x;
        const uint32_t* q_req = reinterpret_cast<const uint32_t*>(Q_H + (size_t)b * (Q_PER_REQ * R_PAD * 32));
        const float2*   w_req = reinterpret_cast<const float2*>(W_F32 + (size_t)b * (Q_PER_REQ * R_PAD));

        constexpr int N_Q_ENTRIES = Q_PER_REQ * NR * 32;
        if (tid < N_Q_ENTRIES) {
            int q_lane = tid & 31;
            int qr_idx = tid >> 5;
            int qi = qr_idx / NR;
            int ri = qr_idx % NR;
            int qg = q_lane >> 2;
            int qt = q_lane & 3;
            int q_row = qi * R_PAD + ri * 8 + qg;
            uint4 qv;
            if constexpr (IS_INT4) {
                qv.x = q_req[q_row * 16 + 2 * qt];
                qv.y = q_req[q_row * 16 + 8 + 2 * qt];
                qv.z = q_req[q_row * 16 + 2 * qt + 1];
                qv.w = q_req[q_row * 16 + 8 + 2 * qt + 1];
            } else {
                qv.x = q_req[q_row * 16 + 4 * qt + 0];
                qv.y = q_req[q_row * 16 + 4 * qt + 2];
                qv.z = q_req[q_row * 16 + 4 * qt + 1];
                qv.w = q_req[q_row * 16 + 4 * qt + 3];
            }
            smem_q[qi][ri][q_lane] = qv;
        }

        constexpr int N_W_ENTRIES = Q_PER_REQ * NR * 4;
        static_assert(N_W_ENTRIES <= 32, "N_W_ENTRIES must fit in warp 0");
        if (tid < 32) {
            float2 wv = (tid < N_W_ENTRIES) ? w_req[tid] : make_float2(0.0f, 0.0f);
            float w_scale = 1.0f;
            if constexpr (USE_F16_ACC && !ACT_LSE) {
                float wm = fmaxf(fabsf(wv.x), fabsf(wv.y));
                #pragma unroll
                for (int off = 16; off >= 1; off >>= 1) {
                    wm = fmaxf(wm, __shfl_xor_sync(0xffffffffu, wm, off));
                }
                w_scale = (wm > 0.0f) ? wm : 1.0f;
                if (tid < N_W_ENTRIES) {
                    int wt = tid & 3;
                    int qr_idx = tid >> 2;
                    int qi = qr_idx / NR;
                    int ri = qr_idx % NR;
                    float2 wn = (wm > 0.0f)
                        ? make_float2(wv.x / wm, wv.y / wm)
                        : make_float2(0.0f, 0.0f);
                    __half2 wh = __float22half2_rn(wn);
                    smem_w.data[qi][ri][wt] = *reinterpret_cast<const uint32_t*>(&wh);
                }
            } else {
                if (tid < N_W_ENTRIES) {
                    int wt = tid & 3;
                    int qr_idx = tid >> 2;
                    int qi = qr_idx / NR;
                    int ri = qr_idx % NR;
                    if constexpr (ACT_LSE) {
                        constexpr float LOG2E = 1.4426950408889634f;
                        smem_w.data[qi][ri][wt] = make_float2(wv.x * LOG2E, wv.y * LOG2E);
                    } else {
                        smem_w.data[qi][ri][wt] = wv;
                    }
                }
            }
            if (tid == 0) {
                int32_t r_idx = REQ_POOL_IDX[b];
                int32_t tl_v  = TOTAL_LENS[b];
                int32_t fqp   = tl_v - Q_PER_REQ;
                smem_req.b_p0         = PAGE_PREFIX[b];
                smem_req.b_p1         = PAGE_PREFIX[b + 1];
                smem_req.tl           = tl_v;
                smem_req.first_q_pos  = fqp;
                smem_req.local_thresh = fqp - LOCAL_WINDOW;
                smem_req.w_scale      = w_scale;
                smem_req.rtt_row      = REQ_TO_TOKEN + (size_t)r_idx * RTT_STRIDE;
                smem_req.sc_row       = (SUBPAGE_G == 0)
                    ? (void*)(reinterpret_cast<__nv_bfloat16*>(SC_OUT) + (size_t)b * SCORE_STRIDE)
                    : (void*)(reinterpret_cast<float*>(SC_OUT) + (size_t)b * SCORE_STRIDE);
                smem_req.sm_row       = (SM_F32 != nullptr) ? (SM_F32 + (size_t)b * SAMPLE_STRIDE) : nullptr;
                smem_req.chunk_row    = (CHUNK_MAX_OUT != nullptr) ? (CHUNK_MAX_OUT + (size_t)b * CHUNK_STRIDE) : nullptr;
            }
        }
        req_loaded = true;
        __syncthreads();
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

    // Core 2-slice HMMA.16816 scorer returning per-lane token score in lanes 0..15.
    auto compute_token_scores = [&](
        uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
        uint32_t c0, uint32_t c1, uint32_t c2, uint32_t c3,
        int base_pos, bool causal_tail, float k_sc0, float k_sc1
    ) -> float {
        int lane = threadIdx.x & 31;
        int group_id = lane >> 2;
        int tid_in_grp = lane & 3;

        if constexpr (ACT_LSE) {
            constexpr float LN2 = 0.6931471805599453f;
            static_assert(
                D32_LSE_SFU_EXP2_COUNT >= 0 && D32_LSE_SFU_EXP2_COUNT <= 8,
                "D32_LSE_SFU_EXP2_COUNT must be in [0, 8]"
            );
            constexpr int SFU_EXP2_N = (NR == 2)
                ? D32_LSE_SFU_EXP2_COUNT
                : ((D32_LSE_SFU_EXP2_COUNT + 1) >> 1);
            float max_r0 = -INFINITY;
            float max_r1 = -INFINITY;
            int tok0 = 0, tok1 = 0, fqp = 0;
            if (causal_tail) {
                tok0 = base_pos + group_id;
                tok1 = tok0 + 8;
                fqp = smem_req.first_q_pos;
            }

            #pragma unroll
            for (int qi = 0; qi < Q_PER_REQ; ++qi) {
                float u0_0, u0_1, u1_0, u1_1;
                float u0_2 = -INFINITY, u0_3 = -INFINITY, u1_2 = -INFINITY, u1_3 = -INFINITY;
                if constexpr (USE_F16_ACC) {
                    if constexpr (NR == 2) {
                        uint4 q0 = smem_q[qi][0][lane];
                        uint32_t d01_0, d23_0;
                        mma_m16n8k16_f16_f16_zero(d01_0, d23_0, a0, a1, a2, a3, q0.x, q0.y);
                        uint4 q1 = smem_q[qi][1][lane];
                        uint32_t d01_1, d23_1;
                        mma_m16n8k16_f16_f16_zero(d01_1, d23_1, a0, a1, a2, a3, q1.x, q1.y);
                        mma_m16n8k16_f16_f16_acc(d01_0, d23_0, c0, c1, c2, c3, q0.z, q0.w);
                        mma_m16n8k16_f16_f16_acc(d01_1, d23_1, c0, c1, c2, c3, q1.z, q1.w);
                        {
                            float2 w0 = smem_w.data[qi][0][tid_in_grp];
                            float2 f01_0 = __half22float2(*reinterpret_cast<const __half2*>(&d01_0));
                            float2 f23_0 = __half22float2(*reinterpret_cast<const __half2*>(&d23_0));
                            if constexpr (USE_K_SCALE) {
                                u0_0 = (f01_0.x * w0.x) * k_sc0; u0_1 = (f01_0.y * w0.y) * k_sc0;
                                u1_0 = (f23_0.x * w0.x) * k_sc1; u1_1 = (f23_0.y * w0.y) * k_sc1;
                            } else {
                                u0_0 = f01_0.x * w0.x; u0_1 = f01_0.y * w0.y;
                                u1_0 = f23_0.x * w0.x; u1_1 = f23_0.y * w0.y;
                            }
                        }
                        {
                            float2 w1 = smem_w.data[qi][1][tid_in_grp];
                            float2 f01_1 = __half22float2(*reinterpret_cast<const __half2*>(&d01_1));
                            float2 f23_1 = __half22float2(*reinterpret_cast<const __half2*>(&d23_1));
                            if constexpr (USE_K_SCALE) {
                                u0_2 = (f01_1.x * w1.x) * k_sc0; u0_3 = (f01_1.y * w1.y) * k_sc0;
                                u1_2 = (f23_1.x * w1.x) * k_sc1; u1_3 = (f23_1.y * w1.y) * k_sc1;
                            } else {
                                u0_2 = f01_1.x * w1.x; u0_3 = f01_1.y * w1.y;
                                u1_2 = f23_1.x * w1.x; u1_3 = f23_1.y * w1.y;
                            }
                        }
                    } else {
                        uint4 q0 = smem_q[qi][0][lane];
                        uint32_t d01_0, d23_0;
                        mma_m16n8k16_f16_f16_zero(d01_0, d23_0, a0, a1, a2, a3, q0.x, q0.y);
                        mma_m16n8k16_f16_f16_acc(d01_0, d23_0, c0, c1, c2, c3, q0.z, q0.w);
                        float2 w0 = smem_w.data[qi][0][tid_in_grp];
                        float2 f01_0 = __half22float2(*reinterpret_cast<const __half2*>(&d01_0));
                        float2 f23_0 = __half22float2(*reinterpret_cast<const __half2*>(&d23_0));
                        if constexpr (USE_K_SCALE) {
                            u0_0 = (f01_0.x * w0.x) * k_sc0; u0_1 = (f01_0.y * w0.y) * k_sc0;
                            u1_0 = (f23_0.x * w0.x) * k_sc1; u1_1 = (f23_0.y * w0.y) * k_sc1;
                        } else {
                            u0_0 = f01_0.x * w0.x; u0_1 = f01_0.y * w0.y;
                            u1_0 = f23_0.x * w0.x; u1_1 = f23_0.y * w0.y;
                        }
                    }
                } else {
                    if constexpr (NR == 2) {
                        uint4 q0 = smem_q[qi][0][lane];
                        float d0_0, d1_0, d2_0, d3_0;
                        mma_m16n8k16_f32_f16_zero(d0_0, d1_0, d2_0, d3_0, a0, a1, a2, a3, q0.x, q0.y);
                        uint4 q1 = smem_q[qi][1][lane];
                        float d0_1, d1_1, d2_1, d3_1;
                        mma_m16n8k16_f32_f16_zero(d0_1, d1_1, d2_1, d3_1, a0, a1, a2, a3, q1.x, q1.y);
                        mma_m16n8k16_f32_f16_acc(d0_0, d1_0, d2_0, d3_0, c0, c1, c2, c3, q0.z, q0.w);
                        mma_m16n8k16_f32_f16_acc(d0_1, d1_1, d2_1, d3_1, c0, c1, c2, c3, q1.z, q1.w);
                        {
                            float2 w0 = smem_w.data[qi][0][tid_in_grp];
                            if constexpr (USE_K_SCALE) {
                                u0_0 = (d0_0 * w0.x) * k_sc0; u0_1 = (d1_0 * w0.y) * k_sc0;
                                u1_0 = (d2_0 * w0.x) * k_sc1; u1_1 = (d3_0 * w0.y) * k_sc1;
                            } else {
                                u0_0 = d0_0 * w0.x; u0_1 = d1_0 * w0.y;
                                u1_0 = d2_0 * w0.x; u1_1 = d3_0 * w0.y;
                            }
                        }
                        {
                            float2 w1 = smem_w.data[qi][1][tid_in_grp];
                            if constexpr (USE_K_SCALE) {
                                u0_2 = (d0_1 * w1.x) * k_sc0; u0_3 = (d1_1 * w1.y) * k_sc0;
                                u1_2 = (d2_1 * w1.x) * k_sc1; u1_3 = (d3_1 * w1.y) * k_sc1;
                            } else {
                                u0_2 = d0_1 * w1.x; u0_3 = d1_1 * w1.y;
                                u1_2 = d2_1 * w1.x; u1_3 = d3_1 * w1.y;
                            }
                        }
                    } else {
                        uint4 q0 = smem_q[qi][0][lane];
                        float d0_0, d1_0, d2_0, d3_0;
                        mma_m16n8k16_f32_f16_zero(d0_0, d1_0, d2_0, d3_0, a0, a1, a2, a3, q0.x, q0.y);
                        mma_m16n8k16_f32_f16_acc(d0_0, d1_0, d2_0, d3_0, c0, c1, c2, c3, q0.z, q0.w);
                        float2 w0 = smem_w.data[qi][0][tid_in_grp];
                        if constexpr (USE_K_SCALE) {
                            u0_0 = (d0_0 * w0.x) * k_sc0; u0_1 = (d1_0 * w0.y) * k_sc0;
                            u1_0 = (d2_0 * w0.x) * k_sc1; u1_1 = (d3_0 * w0.y) * k_sc1;
                        } else {
                            u0_0 = d0_0 * w0.x; u0_1 = d1_0 * w0.y;
                            u1_0 = d2_0 * w0.x; u1_1 = d3_0 * w0.y;
                        }
                    }
                }
                // Fast-path: warp-uniform guard skips all per-head masking when R_ACT == R_PAD (R=8, 16)
                if (R_ACT < R_PAD) {
                    int r0 = tid_in_grp * 2;
                    if (r0 >= R_ACT)     { u0_0 = -INFINITY; u1_0 = -INFINITY; }
                    if (r0 + 1 >= R_ACT) { u0_1 = -INFINITY; u1_1 = -INFINITY; }
                    if constexpr (NR == 2) {
                        if (8 + r0 >= R_ACT)     { u0_2 = -INFINITY; u1_2 = -INFINITY; }
                        if (8 + r0 + 1 >= R_ACT) { u0_3 = -INFINITY; u1_3 = -INFINITY; }
                    }
                }
                float m0 = (NR == 2) ? fmaxf(fmaxf(u0_0, u0_1), fmaxf(u0_2, u0_3)) : fmaxf(u0_0, u0_1);
                float m1 = (NR == 2) ? fmaxf(fmaxf(u1_0, u1_1), fmaxf(u1_2, u1_3)) : fmaxf(u1_0, u1_1);
                m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 1));
                m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 2));
                m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 1));
                m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 2));

                // Even/odd lane sharing halves MUFU.LG2 (2 -> 1 per qi):
                // tid_in_grp==0/2 evaluates log2(s0), tid_in_grp==1/3 evaluates log2(s1);
                // shfl_xor(..., 1) delivers log2(s1) to tid_in_grp==0 (the only lane read by final transpose).
                float s_mine;
#if D32_LSE_F16X2_ALU
                {
                    // Packed FP16x2 ALU / Hybrid SFU+FP16x2 LSE (`SPARSE_D32_LSE_F16X2_ALU=1` hybrid, `=2` pure):
                    // Offloads exp2 from Hopper's 16/clk SFU onto the 256/clk FP16x2 FMA pipe.
                    const __half2 neg32_h2 = __float2half2_rn(-32.0f);
                    const __half2 d0 = __float22half2_rn(make_float2(u0_0 - m0, u1_0 - m1));
                    const __half2 d1 = __float22half2_rn(make_float2(u0_1 - m0, u1_1 - m1));
                    __half2 e0 = (D32_LSE_F16X2_ALU == 1)
                        ? lse_ex2_approx_f16x2(__hmax2(d0, neg32_h2))
                        : fast_exp2_neg_f16x2_alu(d0);
                    __half2 e1 = (D32_LSE_F16X2_ALU == 1 && NR == 2)
                        ? lse_ex2_approx_f16x2(__hmax2(d1, neg32_h2))
                        : fast_exp2_neg_f16x2_alu(d1);
                    __half2 s01_h = __hadd2(e0, e1);
                    if constexpr (NR == 2) {
                        const __half2 d2 = __float22half2_rn(make_float2(u0_2 - m0, u1_2 - m1));
                        const __half2 d3 = __float22half2_rn(make_float2(u0_3 - m0, u1_3 - m1));
                        __half2 e2 = fast_exp2_neg_f16x2_alu(d2);
                        __half2 e3 = fast_exp2_neg_f16x2_alu(d3);
                        s01_h = __hadd2(s01_h, __hadd2(e2, e3));
                    }
                    s01_h = __hadd2(s01_h, __shfl_xor_sync(0xffffffffu, s01_h, 1));
                    s01_h = __hadd2(s01_h, __shfl_xor_sync(0xffffffffu, s01_h, 2));
                    s_mine = __half2float((tid_in_grp & 1) ? __high2half(s01_h) : __low2half(s01_h));
                }
#else
#if D32_LSE_F16X2
                {
                    // Packed FP16x2 LSE path (`SPARSE_D32_LSE_F16X2=1`):
                    // Cross-row pairing `(u0_k - m0, u1_k - m1)` lets `ex2.approx.f16x2` + `__hadd2`
                    // + 2x half2 `__shfl_xor_sync` accumulate `(sum_row0, sum_row1)` directly in 1 reg
                    // (sum in [1.0, R_ACT <= 16.0] << 65504, zero overflow) with a single FP16->FP32
                    // conversion before `__log2f`.
                    // Clamp to `-32.0h` (exact `0xD000`): 2^-32 == 2.33e-10 << 0.5 * 2^-24 (smallest
                    // FP16 subnormal is 2^-24 == 0x0001), so padded heads (`-INFINITY`), extreme
                    // outliers (`-1e30`), and degenerate NaNs all map to exact `+0.0h` with zero noise,
                    // while active heads in [-14, 0] stay 100% normal FP16 (<1e-3 rel err).
                    const __half2 neg32_h2 = __float2half2_rn(-32.0f);
                    __half2 e0 = lse_ex2_approx_f16x2(
                        __hmax2(__float22half2_rn(make_float2(u0_0 - m0, u1_0 - m1)), neg32_h2)
                    );
                    __half2 e1 = lse_ex2_approx_f16x2(
                        __hmax2(__float22half2_rn(make_float2(u0_1 - m0, u1_1 - m1)), neg32_h2)
                    );
                    __half2 s01_h = __hadd2(e0, e1);
                    if constexpr (NR == 2) {
                        __half2 e2 = lse_ex2_approx_f16x2(
                            __hmax2(__float22half2_rn(make_float2(u0_2 - m0, u1_2 - m1)), neg32_h2)
                        );
                        __half2 e3 = lse_ex2_approx_f16x2(
                            __hmax2(__float22half2_rn(make_float2(u0_3 - m0, u1_3 - m1)), neg32_h2)
                        );
                        s01_h = __hadd2(s01_h, __hadd2(e2, e3));
                    }
                    s01_h = __hadd2(s01_h, __shfl_xor_sync(0xffffffffu, s01_h, 1));
                    s01_h = __hadd2(s01_h, __shfl_xor_sync(0xffffffffu, s01_h, 2));
                    s_mine = __half2float((tid_in_grp & 1) ? __high2half(s01_h) : __low2half(s01_h));
                }
#else
                {
                    // Hybrid SFU + FP32/INT32 ALU exp2 (default: 2 SFU + 6 ALU for NR=2, 1 SFU + 3 ALU for NR=1).
                    // Issue e0/e1 first so SFU latency overlaps ALU chain; finish s0 before s1 to minimize live regs.
                    float e0 = lse_exp2_neg<(SFU_EXP2_N >= 1)>(u0_0 - m0);
                    float e1 = lse_exp2_neg<(SFU_EXP2_N >= 2)>(u1_0 - m1);
                    float s0 = lse_exp2_neg<(SFU_EXP2_N >= 3)>(u0_1 - m0);
                    if constexpr (NR == 2) {
                        s0 += lse_exp2_neg<(SFU_EXP2_N >= 5)>(u0_2 - m0);
                        s0 += lse_exp2_neg<(SFU_EXP2_N >= 7)>(u0_3 - m0);
                    }
                    s0 += e0;
                    float s1 = lse_exp2_neg<(SFU_EXP2_N >= 4)>(u1_1 - m1);
                    if constexpr (NR == 2) {
                        s1 += lse_exp2_neg<(SFU_EXP2_N >= 6)>(u1_2 - m1);
                        s1 += lse_exp2_neg<(SFU_EXP2_N >= 8)>(u1_3 - m1);
                    }
                    s1 += e1;

                    s0 += __shfl_xor_sync(0xffffffffu, s0, 1);
                    s0 += __shfl_xor_sync(0xffffffffu, s0, 2);
                    s1 += __shfl_xor_sync(0xffffffffu, s1, 1);
                    s1 += __shfl_xor_sync(0xffffffffu, s1, 2);
                    s_mine = (tid_in_grp & 1) ? s1 : s0;
                }
#endif
#endif
                float l_mine = __log2f(fmaxf(s_mine, 1e-30f));
                float l_other = __shfl_xor_sync(0xffffffffu, l_mine, 1);
                // Accumulate max_r0/max_r1 in log2 space and hoist single `* LN2` after the qi loop.
                // Note: if m0 == -INFINITY, m0 + finite_l == -INFINITY (no isfinite branch needed).
                float acc0 = m0 + l_mine;
                float acc1 = m1 + l_other;
                if (!causal_tail) {
                    max_r0 = (qi == 0) ? acc0 : fmaxf(max_r0, acc0);
                    max_r1 = (qi == 0) ? acc1 : fmaxf(max_r1, acc1);
                } else {
                    int q_pos = fqp + qi;
                    if (tok0 <= q_pos) max_r0 = fmaxf(max_r0, acc0);
                    if (tok1 <= q_pos) max_r1 = fmaxf(max_r1, acc1);
                }
            }

            float v0 = __shfl_sync(0xffffffffu, max_r0, (lane & 7) * 4);
            float v1 = __shfl_sync(0xffffffffu, max_r1, (lane & 7) * 4);
            // LN2 > 0 preserves -INFINITY * LN2 == -INFINITY for masked/out-of-range tokens.
            return ((lane < 8) ? v0 : v1) * LN2;
        } else if constexpr (USE_F16_ACC) {
            const __half2 zero2 = __float2half2_rn(0.0f);
            if (!causal_tail) {
                __half2 max01 = zero2;
                #pragma unroll
                for (int qi = 0; qi < Q_PER_REQ; ++qi) {
                    __half2 acc0, acc1;
                    if constexpr (NR == 2) {
                        uint4 q0 = smem_q[qi][0][lane];
                        uint32_t d01_0, d23_0;
                        mma_m16n8k16_f16_f16_zero(d01_0, d23_0, a0, a1, a2, a3, q0.x, q0.y);
                        uint4 q1 = smem_q[qi][1][lane];
                        uint32_t d01_1, d23_1;
                        mma_m16n8k16_f16_f16_zero(d01_1, d23_1, a0, a1, a2, a3, q1.x, q1.y);
                        mma_m16n8k16_f16_f16_acc(d01_0, d23_0, c0, c1, c2, c3, q0.z, q0.w);
                        mma_m16n8k16_f16_f16_acc(d01_1, d23_1, c0, c1, c2, c3, q1.z, q1.w);
                        uint32_t w0u = smem_w.data[qi][0][tid_in_grp];
                        uint32_t w1u = smem_w.data[qi][1][tid_in_grp];
                        __half2 w0 = *reinterpret_cast<const __half2*>(&w0u);
                        __half2 w1 = *reinterpret_cast<const __half2*>(&w1u);
                        acc0 = __hmul2(__hmax2(*reinterpret_cast<const __half2*>(&d01_0), zero2), w0);
                        acc1 = __hmul2(__hmax2(*reinterpret_cast<const __half2*>(&d23_0), zero2), w0);
                        acc0 = __hfma2(__hmax2(*reinterpret_cast<const __half2*>(&d01_1), zero2), w1, acc0);
                        acc1 = __hfma2(__hmax2(*reinterpret_cast<const __half2*>(&d23_1), zero2), w1, acc1);
                    } else {
                        uint4 q0 = smem_q[qi][0][lane];
                        uint32_t d01, d23;
                        mma_m16n8k16_f16_f16_zero(d01, d23, a0, a1, a2, a3, q0.x, q0.y);
                        mma_m16n8k16_f16_f16_acc(d01, d23, c0, c1, c2, c3, q0.z, q0.w);
                        uint32_t w0u = smem_w.data[qi][0][tid_in_grp];
                        __half2 w0 = *reinterpret_cast<const __half2*>(&w0u);
                        acc0 = __hmul2(__hmax2(*reinterpret_cast<const __half2*>(&d01), zero2), w0);
                        acc1 = __hmul2(__hmax2(*reinterpret_cast<const __half2*>(&d23), zero2), w0);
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
                float val = (lane < 8) ? __half2float(__low2half(v01)) : __half2float(__high2half(v01));
                return val * smem_req.w_scale;
            } else {
                float max_r0 = -INFINITY;
                float max_r1 = -INFINITY;
                int tok0 = base_pos + group_id;
                int tok1 = base_pos + group_id + 8;
                int fqp = smem_req.first_q_pos;
                #pragma unroll
                for (int qi = 0; qi < Q_PER_REQ; ++qi) {
                    __half2 acc0 = zero2;
                    __half2 acc1 = zero2;
                    #pragma unroll
                    for (int ri = 0; ri < NR; ++ri) {
                        uint4 qv = smem_q[qi][ri][lane];
                        uint32_t d01, d23;
                        mma_m16n8k16_f16_f16_zero(d01, d23, a0, a1, a2, a3, qv.x, qv.y);
                        mma_m16n8k16_f16_f16_acc(d01, d23, c0, c1, c2, c3, qv.z, qv.w);
                        uint32_t wu = smem_w.data[qi][ri][tid_in_grp];
                        __half2 w_h = *reinterpret_cast<const __half2*>(&wu);
                        acc0 = __hfma2(__hmax2(*reinterpret_cast<const __half2*>(&d01), zero2), w_h, acc0);
                        acc1 = __hfma2(__hmax2(*reinterpret_cast<const __half2*>(&d23), zero2), w_h, acc1);
                    }
                    __half2 s01 = __halves2half2(
                        __hadd(__low2half(acc0), __high2half(acc0)),
                        __hadd(__low2half(acc1), __high2half(acc1))
                    );
                    s01 = __hadd2(s01, __shfl_xor_sync(0xffffffffu, s01, 1));
                    s01 = __hadd2(s01, __shfl_xor_sync(0xffffffffu, s01, 2));
                    int q_pos = fqp + qi;
                    if (tok0 <= q_pos) max_r0 = fmaxf(max_r0, __half2float(__low2half(s01)));
                    if (tok1 <= q_pos) max_r1 = fmaxf(max_r1, __half2float(__high2half(s01)));
                }
                float v0 = __shfl_sync(0xffffffffu, max_r0, (lane & 7) * 4);
                float v1 = __shfl_sync(0xffffffffu, max_r1, (lane & 7) * 4);
                float val = (lane < 8) ? v0 : v1;
                return val * smem_req.w_scale;
            }
        } else {
            float max_r0 = -INFINITY;
            float max_r1 = -INFINITY;
            int tok0 = base_pos + group_id;
            int tok1 = base_pos + group_id + 8;
            int fqp = smem_req.first_q_pos;

            #pragma unroll
            for (int qi = 0; qi < Q_PER_REQ; ++qi) {
                float acc0 = 0.0f;
                float acc1 = 0.0f;
                #pragma unroll
                for (int ri = 0; ri < NR; ++ri) {
                    uint4 qv = smem_q[qi][ri][lane];
                    float d0, d1, d2, d3;
                    mma_m16n8k16_f32_f16_zero(d0, d1, d2, d3, a0, a1, a2, a3, qv.x, qv.y);
                    mma_m16n8k16_f32_f16_acc(d0, d1, d2, d3, c0, c1, c2, c3, qv.z, qv.w);
                    float2 w01 = smem_w.data[qi][ri][tid_in_grp];
                    acc0 = fmaf(fmaxf(d0, 0.0f), w01.x, acc0);
                    acc0 = fmaf(fmaxf(d1, 0.0f), w01.y, acc0);
                    acc1 = fmaf(fmaxf(d2, 0.0f), w01.x, acc1);
                    acc1 = fmaf(fmaxf(d3, 0.0f), w01.y, acc1);
                }
                acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1);
                acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
                acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1);
                acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);
                if (!causal_tail) {
                    max_r0 = (qi == 0) ? acc0 : fmaxf(max_r0, acc0);
                    max_r1 = (qi == 0) ? acc1 : fmaxf(max_r1, acc1);
                } else {
                    int q_pos = fqp + qi;
                    if (tok0 <= q_pos) max_r0 = fmaxf(max_r0, acc0);
                    if (tok1 <= q_pos) max_r1 = fmaxf(max_r1, acc1);
                }
            }

            float v0 = __shfl_sync(0xffffffffu, max_r0, (lane & 7) * 4);
            float v1 = __shfl_sync(0xffffffffu, max_r1, (lane & 7) * 4);
            return (lane < 8) ? v0 : v1;
        }
    };

    // Fast-path interior page epilogue (all 64 tokens strictly < tl and causally valid).
    auto score_and_store_fast = [&](
        uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
        uint32_t c0, uint32_t c1, uint32_t c2, uint32_t c3,
        int lp, int32_t slot0
    ) {
        int tid = threadIdx.x;
        int lane = tid & 31;
        int sub_pg = tid >> 7;
        int sub_w  = (tid >> 5) & 3;
        int base_pos = lp * 64 + sub_w * 16;
        float k_sc0 = 1.0f, k_sc1 = 1.0f;
        if constexpr (USE_K_SCALE && ACT_LSE) {
            int group_id = lane >> 2;
            k_sc0 = IK_SCALES[(int64_t)slot0 + sub_w * 16 + group_id];
            k_sc1 = IK_SCALES[(int64_t)slot0 + sub_w * 16 + group_id + 8];
        }
        float val_out = compute_token_scores(a0, a1, a2, a3, c0, c1, c2, c3, base_pos, false, k_sc0, k_sc1);

        if constexpr (SUBPAGE_G == 0) {
            float cmax16 = -INFINITY;
            if (lane < 16) {
                int pos = base_pos + lane;
                if constexpr (USE_K_SCALE && !ACT_LSE) {
                    val_out *= IK_SCALES[(int64_t)slot0 + sub_w * 16 + lane];
                }
                if (pos < SINK_TOKENS || pos > smem_req.local_thresh) {
                    val_out = D32_SUBPAGE_SENTINEL;
                }
                __nv_bfloat16 bf = __float2bfloat16(val_out);
                float bf_f32 = __bfloat162float(bf);
                cmax16 = bf_f32;
                uint16_t bf_u16 = *reinterpret_cast<uint16_t*>(&bf);
                uint16_t bf_hi = __shfl_down_sync(0x0000ffffu, bf_u16, 1);
                __nv_bfloat16* sc_row = reinterpret_cast<__nv_bfloat16*>(smem_req.sc_row);
                if (((lane & 1) == 0) && (pos + 1 < SCORE_STRIDE)) {
                    uint32_t packed = ((uint32_t)bf_hi << 16) | (uint32_t)bf_u16;
                    *reinterpret_cast<uint32_t*>(sc_row + pos) = packed;
                }
                if (((lp & 1) == 0) && sub_w == 0 && lane < 8 && pos < SCORE_STRIDE) {
                    int sm_idx = (lp >> 1) * 8 + lane;
                    float* sm_row = smem_req.sm_row;
                    if (sm_row != nullptr && sm_idx < SAMPLE_STRIDE) {
                        sm_row[sm_idx] = bf_f32;
                    }
                }
            }
            if (CHUNK_MAX_OUT != nullptr) {
                cmax16 = fmaxf(cmax16, __shfl_xor_sync(0xffffffffu, cmax16, 8));
                cmax16 = fmaxf(cmax16, __shfl_xor_sync(0xffffffffu, cmax16, 4));
                cmax16 = fmaxf(cmax16, __shfl_xor_sync(0xffffffffu, cmax16, 2));
                cmax16 = fmaxf(cmax16, __shfl_xor_sync(0xffffffffu, cmax16, 1));
                float* chunk_row = smem_req.chunk_row;
                if (DUAL_CHUNK_G == 16) {
                    if (lane == 0) {
                        int chunk_idx = lp * 4 + sub_w;
                        if (chunk_idx < CHUNK_STRIDE) {
                            chunk_row[chunk_idx] = cmax16;
                        }
                    }
                } else if (DUAL_CHUNK_G == 64) {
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
                        if (chunk_idx < CHUNK_STRIDE) {
                            chunk_row[chunk_idx] = pmax;
                        }
                    }
                    ping ^= 1;
                }
            }
        } else {
            if (lane < 16) {
                if constexpr (USE_K_SCALE && !ACT_LSE) {
                    val_out *= IK_SCALES[(int64_t)slot0 + sub_w * 16 + lane];
                }
            } else {
                val_out = -INFINITY;
            }
            float cmax16 = val_out;
            cmax16 = fmaxf(cmax16, __shfl_xor_sync(0xffffffffu, cmax16, 8));
            cmax16 = fmaxf(cmax16, __shfl_xor_sync(0xffffffffu, cmax16, 4));
            cmax16 = fmaxf(cmax16, __shfl_xor_sync(0xffffffffu, cmax16, 2));
            cmax16 = fmaxf(cmax16, __shfl_xor_sync(0xffffffffu, cmax16, 1));

            float* chunk_row = reinterpret_cast<float*>(smem_req.sc_row);
            if constexpr (SUBPAGE_G == 16) {
                if (lane == 0) {
                    int chunk_idx = lp * 4 + sub_w;
                    int chunk_start = chunk_idx * 16;
                    int chunk_last = chunk_start + 15;
                    if (chunk_start < SINK_TOKENS || chunk_last > smem_req.local_thresh) {
                        cmax16 = D32_SUBPAGE_SENTINEL;
                    }
                    if (chunk_idx < SCORE_STRIDE) {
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
                    if (chunk_start < SINK_TOKENS || chunk_last > smem_req.local_thresh) {
                        pmax = D32_SUBPAGE_SENTINEL;
                    }
                    if (chunk_idx < SCORE_STRIDE) {
                        chunk_row[chunk_idx] = pmax;
                    }
                }
                ping ^= 1;
            }
        }
    };

    int p = p_start;
    while (p < p_end) {
        if (!req_loaded || p >= smem_req.b_p1) {
            load_req(find_req(p));
        }
        int seg_end = min(p_end, smem_req.b_p1);
        int b_p0_v = smem_req.b_p0;
        int fqp_v  = smem_req.first_q_pos;

        // Pages strictly below `first_q_pos >> 6` have all 64 tokens < first_q_pos < tl (zero causal masking needed)
        int full_causal_pages = (fqp_v > 0) ? (fqp_v >> 6) : 0;
        int fast_end = min(seg_end, min(smem_req.b_p1 - 1, b_p0_v + full_causal_pages));

        // 2-stage register software-pipelined interior loop (2 pages = 128 tokens/step, 0B spills)
        if (p + 2 <= fast_end) {
            int tid = threadIdx.x;
            int lane = tid & 31;
            int group_id = lane >> 2;
            int tid_in_grp = lane & 3;
            int sub_pg = tid >> 7;
            int sub_w  = (tid >> 5) & 3;
            int lp_cur = (p - b_p0_v) + sub_pg;
            int32_t slot0_cur = smem_req.rtt_row[(size_t)lp_cur * 64];
            if constexpr (IS_INT4) {
                uint32_t kr0_cur, kr1_cur;
                const uint8_t* kb = IK_POOL + ((int64_t)slot0_cur + sub_w * 16 + group_id) * 16 + tid_in_grp * 4;
                ld_global_cs_u32(kr0_cur, kb);
                ld_global_cs_u32(kr1_cur, kb + 128);

                while (p + 4 <= fast_end) {
                    int lp_nxt = lp_cur + 2;
                    int32_t slot0_nxt = smem_req.rtt_row[(size_t)lp_nxt * 64];
                    uint32_t kr0_nxt, kr1_nxt;
                    const uint8_t* kbn = IK_POOL + ((int64_t)slot0_nxt + sub_w * 16 + group_id) * 16 + tid_in_grp * 4;
                    ld_global_cs_u32(kr0_nxt, kbn);
                    ld_global_cs_u32(kr1_nxt, kbn + 128);

                    uint32_t a0, a1, a2, a3, c0, c1, c2, c3;
                    unpack_int4_pair_to_f16_slices(kr0_cur, kr1_cur, a0, a1, a2, a3, c0, c1, c2, c3);
                    score_and_store_fast(a0, a1, a2, a3, c0, c1, c2, c3, lp_cur, slot0_cur);

                    kr0_cur = kr0_nxt; kr1_cur = kr1_nxt;
                    lp_cur = lp_nxt; slot0_cur = slot0_nxt;
                    p += 2;
                }
                uint32_t a0, a1, a2, a3, c0, c1, c2, c3;
                unpack_int4_pair_to_f16_slices(kr0_cur, kr1_cur, a0, a1, a2, a3, c0, c1, c2, c3);
                score_and_store_fast(a0, a1, a2, a3, c0, c1, c2, c3, lp_cur, slot0_cur);
                p += 2;
            } else {
                uint32_t k0_lo_c, k0_hi_c, k1_lo_c, k1_hi_c;
                const uint8_t* kb = IK_POOL + ((int64_t)slot0_cur + sub_w * 16 + group_id) * 32 + tid_in_grp * 8;
                ld_global_cs_v2_u32(k0_lo_c, k0_hi_c, kb);
                ld_global_cs_v2_u32(k1_lo_c, k1_hi_c, kb + 256);

                while (p + 4 <= fast_end) {
                    int lp_nxt = lp_cur + 2;
                    int32_t slot0_nxt = smem_req.rtt_row[(size_t)lp_nxt * 64];
                    uint32_t k0_lo_n, k0_hi_n, k1_lo_n, k1_hi_n;
                    const uint8_t* kbn = IK_POOL + ((int64_t)slot0_nxt + sub_w * 16 + group_id) * 32 + tid_in_grp * 8;
                    ld_global_cs_v2_u32(k0_lo_n, k0_hi_n, kbn);
                    ld_global_cs_v2_u32(k1_lo_n, k1_hi_n, kbn + 256);

                    uint32_t a0, a1, a2, a3, c0, c1, c2, c3;
                    unpack_fp8_pair_to_f16_slices(k0_lo_c, k0_hi_c, k1_lo_c, k1_hi_c, a0, a1, a2, a3, c0, c1, c2, c3);
                    score_and_store_fast(a0, a1, a2, a3, c0, c1, c2, c3, lp_cur, slot0_cur);

                    k0_lo_c = k0_lo_n; k0_hi_c = k0_hi_n; k1_lo_c = k1_lo_n; k1_hi_c = k1_hi_n;
                    lp_cur = lp_nxt; slot0_cur = slot0_nxt;
                    p += 2;
                }
                uint32_t a0, a1, a2, a3, c0, c1, c2, c3;
                unpack_fp8_pair_to_f16_slices(k0_lo_c, k0_hi_c, k1_lo_c, k1_hi_c, a0, a1, a2, a3, c0, c1, c2, c3);
                score_and_store_fast(a0, a1, a2, a3, c0, c1, c2, c3, lp_cur, slot0_cur);
                p += 2;
            }
        }

        // Tail loop (final causal/partial pages)
        while (p < seg_end) {
            int tid = threadIdx.x;
            int lane = tid & 31;
            int group_id = lane >> 2;
            int tid_in_grp = lane & 3;
            int sub_pg = tid >> 7;
            int sub_w  = (tid >> 5) & 3;
            int p_my = p + sub_pg;
            int lp = p_my - smem_req.b_p0;
            int tl_v = smem_req.tl;
            float cmax16 = -INFINITY;

            if (p_my < seg_end) {
                int32_t slot0 = smem_req.rtt_row[(size_t)lp * 64];
                int base_pos = lp * 64 + sub_w * 16;
                uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
                uint32_t c0 = 0u, c1 = 0u, c2 = 0u, c3 = 0u;
                float k_sc0 = 1.0f, k_sc1 = 1.0f;

                if (slot0 >= 0 && base_pos < tl_v) {
                    if constexpr (IS_INT4) {
                        uint32_t kr0, kr1;
                        const uint8_t* kb = IK_POOL + ((int64_t)slot0 + sub_w * 16 + group_id) * 16 + tid_in_grp * 4;
                        ld_global_cs_u32(kr0, kb);
                        ld_global_cs_u32(kr1, kb + 128);
                        unpack_int4_pair_to_f16_slices(kr0, kr1, a0, a1, a2, a3, c0, c1, c2, c3);
                    } else {
                        uint32_t k0_lo, k0_hi, k1_lo, k1_hi;
                        const uint8_t* kb = IK_POOL + ((int64_t)slot0 + sub_w * 16 + group_id) * 32 + tid_in_grp * 8;
                        ld_global_cs_v2_u32(k0_lo, k0_hi, kb);
                        ld_global_cs_v2_u32(k1_lo, k1_hi, kb + 256);
                        unpack_fp8_pair_to_f16_slices(k0_lo, k0_hi, k1_lo, k1_hi, a0, a1, a2, a3, c0, c1, c2, c3);
                    }
                    if constexpr (USE_K_SCALE && ACT_LSE) {
                        k_sc0 = IK_SCALES[(int64_t)slot0 + sub_w * 16 + group_id];
                        k_sc1 = IK_SCALES[(int64_t)slot0 + sub_w * 16 + group_id + 8];
                    }
                }

                float val_out = compute_token_scores(a0, a1, a2, a3, c0, c1, c2, c3, base_pos, true, k_sc0, k_sc1);

                if constexpr (SUBPAGE_G == 0) {
                    if (lane < 16) {
                        int pos = base_pos + lane;
                        if (pos >= tl_v) {
                            val_out = -INFINITY;
                        } else {
                            if constexpr (USE_K_SCALE && !ACT_LSE) {
                                if (slot0 >= 0) {
                                    val_out *= IK_SCALES[(int64_t)slot0 + sub_w * 16 + lane];
                                }
                            }
                            if (pos < SINK_TOKENS || pos > smem_req.local_thresh) {
                                val_out = D32_SUBPAGE_SENTINEL;
                            }
                        }
                        __nv_bfloat16 bf = __float2bfloat16(val_out);
                        float bf_f32 = __bfloat162float(bf);
                        cmax16 = bf_f32;
                        uint16_t bf_u16 = *reinterpret_cast<uint16_t*>(&bf);
                        uint16_t bf_hi = __shfl_down_sync(0x0000ffffu, bf_u16, 1);
                        __nv_bfloat16* sc_row = reinterpret_cast<__nv_bfloat16*>(smem_req.sc_row);
                        if (((lane & 1) == 0) && (pos + 1 < SCORE_STRIDE)) {
                            uint32_t packed = ((uint32_t)bf_hi << 16) | (uint32_t)bf_u16;
                            *reinterpret_cast<uint32_t*>(sc_row + pos) = packed;
                        }
                        if (((lp & 1) == 0) && sub_w == 0 && lane < 8 && pos < SCORE_STRIDE) {
                            int sm_idx = (lp >> 1) * 8 + lane;
                            float* sm_row = smem_req.sm_row;
                            if (sm_row != nullptr && sm_idx < SAMPLE_STRIDE) {
                                sm_row[sm_idx] = bf_f32;
                            }
                        }
                    }
                    if (CHUNK_MAX_OUT != nullptr) {
                        cmax16 = fmaxf(cmax16, __shfl_xor_sync(0xffffffffu, cmax16, 8));
                        cmax16 = fmaxf(cmax16, __shfl_xor_sync(0xffffffffu, cmax16, 4));
                        cmax16 = fmaxf(cmax16, __shfl_xor_sync(0xffffffffu, cmax16, 2));
                        cmax16 = fmaxf(cmax16, __shfl_xor_sync(0xffffffffu, cmax16, 1));
                        if (DUAL_CHUNK_G == 16 && lane == 0) {
                            int chunk_idx = lp * 4 + sub_w;
                            if (chunk_idx < CHUNK_STRIDE) {
                                smem_req.chunk_row[chunk_idx] = cmax16;
                            }
                        }
                    }
                } else {
                    if (lane < 16) {
                        int pos = base_pos + lane;
                        if (pos >= tl_v) {
                            val_out = -INFINITY;
                        } else if constexpr (USE_K_SCALE && !ACT_LSE) {
                            if (slot0 >= 0) {
                                val_out *= IK_SCALES[(int64_t)slot0 + sub_w * 16 + lane];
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

                    if constexpr (SUBPAGE_G == 16) {
                        if (lane == 0) {
                            float* chunk_row = reinterpret_cast<float*>(smem_req.sc_row);
                            int chunk_idx = lp * 4 + sub_w;
                            if (base_pos < tl_v) {
                                int chunk_last = min(base_pos + 16, tl_v) - 1;
                                if (base_pos < SINK_TOKENS || chunk_last > smem_req.local_thresh) {
                                    cmax16 = D32_SUBPAGE_SENTINEL;
                                }
                                if (chunk_idx < SCORE_STRIDE) {
                                    chunk_row[chunk_idx] = cmax16;
                                }
                            } else if (chunk_idx < SCORE_STRIDE) {
                                chunk_row[chunk_idx] = -INFINITY;
                            }
                        }
                    }
                }
            }

            if constexpr (SUBPAGE_G == 64) {
                if (lane == 0) {
                    smem_pg_max[ping][sub_pg][sub_w] = cmax16;
                }
                __syncthreads();
                if (p_my < seg_end && sub_w == 0 && lane == 0) {
                    float* chunk_row = reinterpret_cast<float*>(smem_req.sc_row);
                    int chunk_idx = lp;
                    int chunk_start = lp * 64;
                    if (chunk_start < tl_v) {
                        float pmax = fmaxf(
                            fmaxf(smem_pg_max[ping][sub_pg][0], smem_pg_max[ping][sub_pg][1]),
                            fmaxf(smem_pg_max[ping][sub_pg][2], smem_pg_max[ping][sub_pg][3])
                        );
                        int chunk_last = min(chunk_start + 64, tl_v) - 1;
                        if (chunk_start < SINK_TOKENS || chunk_last > smem_req.local_thresh) {
                            pmax = D32_SUBPAGE_SENTINEL;
                        }
                        if (chunk_idx < SCORE_STRIDE) {
                            chunk_row[chunk_idx] = pmax;
                        }
                    } else if (chunk_idx < SCORE_STRIDE) {
                        chunk_row[chunk_idx] = -INFINITY;
                    }
                }
                ping ^= 1;
            } else if constexpr (SUBPAGE_G == 0) {
                if (CHUNK_MAX_OUT != nullptr && DUAL_CHUNK_G == 64) {
                    if (lane == 0) {
                        smem_pg_max[ping][sub_pg][sub_w] = cmax16;
                    }
                    __syncthreads();
                    if (p_my < seg_end && sub_w == 0 && lane == 0) {
                        float pmax = fmaxf(
                            fmaxf(smem_pg_max[ping][sub_pg][0], smem_pg_max[ping][sub_pg][1]),
                            fmaxf(smem_pg_max[ping][sub_pg][2], smem_pg_max[ping][sub_pg][3])
                        );
                        int chunk_idx = lp;
                        if (chunk_idx < CHUNK_STRIDE) {
                            smem_req.chunk_row[chunk_idx] = pmax;
                        }
                    }
                    ping ^= 1;
                }
            }
            p = min(p + 2, seg_end);
        }
    }
}

extern "C" int d32_prep_qw_and_prefix(
    const void* iq_bf16, const void* iw_f32,
    void* q_h_out, void* w_f32_out,
    const void* raw_seq_lens, const void* total_lens,
    void* page_prefix_out,
    int bs, int q_per_req, int r_act, int r_pad, int k_eff,
    float q_mul, cudaStream_t stream
) {
    if (bs <= 0) return 0;
    if (r_act <= 0 || r_act > r_pad || (r_pad != 8 && r_pad != 16)) return -1;
    if (q_per_req != 1 && q_per_req != 4) return -1;
    int n_tok = bs * q_per_req;
    if (n_tok > 0) {
        prep_d32_qw_fp16_kernel<<<n_tok, 128, 0, stream>>>(
            (const __nv_bfloat16*)iq_bf16, (const float*)iw_f32,
            (__half*)q_h_out, (float*)w_f32_out,
            n_tok, r_act, r_pad, q_mul
        );
    }
    if (page_prefix_out != nullptr) {
        build_d32_page_prefix_kernel<<<1, 1, 0, stream>>>(
            (const int32_t*)raw_seq_lens, (const int32_t*)total_lens,
            (int32_t*)page_prefix_out, bs, k_eff
        );
    }
    return (int)cudaGetLastError();
}

extern "C" int d32_pack_int4_k(
    const void* k_bf16, void* k_int4_out, void* k_scales_out,
    int n_tok, float static_k_scale, cudaStream_t stream
) {
    if (n_tok <= 0) return 0;
    dim3 block(32, 4);
    int grid = (n_tok + 3) / 4;
    pack_d32_int4_k_kernel<<<grid, block, 0, stream>>>(
        (const __nv_bfloat16*)k_bf16, (uint32_t*)k_int4_out, (float*)k_scales_out,
        n_tok, static_k_scale
    );
    return (int)cudaGetLastError();
}

// Fused D=32 K-Norm (LayerNorm or RMSNorm) + Partial/Full RoPE + INT4 quant +
// Marlin nibble pack + cache scatter. Bit-exact with `_sgl_indexer_k_only_scatter_kernel`
// followed by `pack_d32_int4_k_kernel`. 4 tokens per 128-thread block (1 warp/token).
__global__ void d32_k_norm_rope_int4_scatter_kernel(
    const __nv_bfloat16* __restrict__ K_RAW,     // [N_TOK, ROW_STRIDE] bf16 (K at COL_OFFSET..+32)
    const float* __restrict__ K_NORM_W,          // [32] fp32
    const float* __restrict__ K_NORM_B,          // [32] fp32 (nullable when K_RMS_NORM=1)
    const void* __restrict__ POSITIONS,          // [N_TOK] int32 or int64 (nullable when ROPE_HALF=0)
    const float* __restrict__ ROPE_COS,          // [MAX_ROPE_POS, ROPE_HALF] fp32
    const float* __restrict__ ROPE_SIN,          // [MAX_ROPE_POS, ROPE_HALF] fp32
    const void* __restrict__ OUT_CACHE_LOC,      // [N_TOK] int32 or int64
    uint32_t* __restrict__ IK_POOL_U32,          // [POOL_SLOTS, 4] u32 (== [POOL_SLOTS, 16] u8)
    float* __restrict__ IK_SCALES_OUT,           // [POOL_SLOTS] fp32 (nullable)
    int n_tok,
    int row_stride,
    int col_offset,
    int max_rope_pos,
    int rope_half,
    int k_rms_norm,
    int loc_is_i64,
    int pos_is_i64,
    float static_k_scale
) {
    int tok = blockIdx.x * 4 + threadIdx.y;
    int lane = threadIdx.x;
    if (tok >= n_tok) return;

    int64_t slot = loc_is_i64
        ? reinterpret_cast<const int64_t*>(OUT_CACHE_LOC)[tok]
        : (int64_t)reinterpret_cast<const int32_t*>(OUT_CACHE_LOC)[tok];
    if (slot <= 0) return;

    float k_raw = __bfloat162float(K_RAW[(int64_t)tok * row_stride + col_offset + lane]);
    float kw = K_NORM_W[lane];
    float k_val;
    if (k_rms_norm) {
        float sq = k_raw * k_raw;
        sq += __shfl_xor_sync(0xffffffffu, sq, 16);
        sq += __shfl_xor_sync(0xffffffffu, sq, 8);
        sq += __shfl_xor_sync(0xffffffffu, sq, 4);
        sq += __shfl_xor_sync(0xffffffffu, sq, 2);
        sq += __shfl_xor_sync(0xffffffffu, sq, 1);
        float inv = rsqrtf(sq * (1.0f / 32.0f) + 1e-6f);
        k_val = __bfloat162float(__float2bfloat16(k_raw * inv * kw));
    } else {
        float sum = k_raw;
        sum += __shfl_xor_sync(0xffffffffu, sum, 16);
        sum += __shfl_xor_sync(0xffffffffu, sum, 8);
        sum += __shfl_xor_sync(0xffffffffu, sum, 4);
        sum += __shfl_xor_sync(0xffffffffu, sum, 2);
        sum += __shfl_xor_sync(0xffffffffu, sum, 1);
        float mean = sum * (1.0f / 32.0f);
        float diff = k_raw - mean;
        float sq = diff * diff;
        sq += __shfl_xor_sync(0xffffffffu, sq, 16);
        sq += __shfl_xor_sync(0xffffffffu, sq, 8);
        sq += __shfl_xor_sync(0xffffffffu, sq, 4);
        sq += __shfl_xor_sync(0xffffffffu, sq, 2);
        sq += __shfl_xor_sync(0xffffffffu, sq, 1);
        float inv = rsqrtf(sq * (1.0f / 32.0f) + 1e-6f);
        float kb = (K_NORM_B != nullptr) ? K_NORM_B[lane] : 0.0f;
        k_val = __bfloat162float(__float2bfloat16(diff * inv * kw + kb));
    }

    if (rope_half > 0) {
        int64_t pos_raw = pos_is_i64
            ? reinterpret_cast<const int64_t*>(POSITIONS)[tok]
            : (int64_t)reinterpret_cast<const int32_t*>(POSITIONS)[tok];
        int64_t pos_safe = (pos_raw < 0) ? 0 : ((pos_raw >= max_rope_pos) ? (int64_t)(max_rope_pos - 1) : pos_raw);
        int partner = (lane < rope_half)
            ? (lane + rope_half)
            : ((lane < 2 * rope_half) ? (lane - rope_half) : lane);
        float k_other = __shfl_sync(0xffffffffu, k_val, partner);
        if (lane < 2 * rope_half) {
            int rh_idx = (lane < rope_half) ? lane : (lane - rope_half);
            float c = ROPE_COS[pos_safe * rope_half + rh_idx];
            float s = ROPE_SIN[pos_safe * rope_half + rh_idx];
            float rot = (lane < rope_half)
                ? (k_val * c - k_other * s)
                : (k_val * c + k_other * s);
            k_val = __bfloat162float(__float2bfloat16(rot));
        }
    }

    float sc = static_k_scale;
    if (sc <= 0.0f) {
        float amax = fabsf(k_val);
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 16));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 8));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        sc = fmaxf(amax / 7.0f, 1e-8f);
    }

    int q = __float2int_rn(k_val / sc);
    q = max(-8, min(7, q)) + 8;

    int t = lane & 3;
    uint32_t c0 = (uint32_t)__shfl_sync(0xffffffffu, q, t * 4 + 0);
    uint32_t c1 = (uint32_t)__shfl_sync(0xffffffffu, q, t * 4 + 1);
    uint32_t c2 = (uint32_t)__shfl_sync(0xffffffffu, q, t * 4 + 2);
    uint32_t c3 = (uint32_t)__shfl_sync(0xffffffffu, q, t * 4 + 3);
    uint32_t c4 = (uint32_t)__shfl_sync(0xffffffffu, q, 16 + t * 4 + 0);
    uint32_t c5 = (uint32_t)__shfl_sync(0xffffffffu, q, 16 + t * 4 + 1);
    uint32_t c6 = (uint32_t)__shfl_sync(0xffffffffu, q, 16 + t * 4 + 2);
    uint32_t c7 = (uint32_t)__shfl_sync(0xffffffffu, q, 16 + t * 4 + 3);

    if (lane < 4) {
        uint32_t packed =
            (c0 << 0)  | (c2 << 4)  | (c4 << 8)  | (c6 << 12) |
            (c1 << 16) | (c3 << 20) | (c5 << 24) | (c7 << 28);
        IK_POOL_U32[slot * 4 + lane] = packed;
    }
    if (IK_SCALES_OUT != nullptr && lane == 0) {
        IK_SCALES_OUT[slot] = sc;
    }
}

extern "C" int d32_k_norm_rope_int4_scatter(
    const void* k_raw_bf16,
    const void* k_norm_w,
    const void* k_norm_b,
    const void* positions,
    const void* rope_cos,
    const void* rope_sin,
    const void* out_cache_loc,
    void* ik_pool_u8,
    void* ik_scales_out,
    int n_tok,
    int row_stride,
    int col_offset,
    int max_rope_pos,
    int rope_half,
    int k_rms_norm,
    int loc_is_i64,
    int pos_is_i64,
    float static_k_scale,
    cudaStream_t stream
) {
    if (n_tok <= 0) return 0;
    if (rope_half < 0 || rope_half > 16) return -1;
    if (rope_half > 0 && max_rope_pos <= 0) return -1;
    dim3 block(32, 4);
    int grid = (n_tok + 3) / 4;
    d32_k_norm_rope_int4_scatter_kernel<<<grid, block, 0, stream>>>(
        (const __nv_bfloat16*)k_raw_bf16,
        (const float*)k_norm_w,
        (const float*)k_norm_b,
        positions,
        (const float*)rope_cos,
        (const float*)rope_sin,
        out_cache_loc,
        (uint32_t*)ik_pool_u8,
        (float*)ik_scales_out,
        n_tok,
        row_stride,
        col_offset,
        max_rope_pos,
        rope_half,
        k_rms_norm,
        loc_is_i64,
        pos_is_i64,
        static_k_scale
    );
    return (int)cudaGetLastError();
}

template<int R_PAD, int Q_PER_REQ, bool IS_INT4, int SUBPAGE_G, bool USE_F16_ACC, bool ACT_LSE = false>
static void dispatch_d32_scale(
    bool use_k_scale, int grid, cudaStream_t stream,
    const __half* q_h, const float* w_f32, const uint8_t* ik_pool, const float* ik_scales,
    const int32_t* req_pool_idx, const int32_t* total_lens, const int32_t* page_prefix,
    const int32_t* req_to_token, void* sc_out, float* sm_f32, float* chunk_max_out,
    int bs, int rtt_stride, int score_stride, int sample_stride,
    int chunk_stride, int dual_chunk_g,
    int sink_tokens, int local_window, int slice_id, int num_slices,
    int r_act = R_PAD
) {
    if (use_k_scale) {
        d32_p64_score_ragged_kernel<R_PAD, Q_PER_REQ, IS_INT4, true, SUBPAGE_G, USE_F16_ACC, ACT_LSE><<<grid, 256, 0, stream>>>(
            q_h, w_f32, ik_pool, ik_scales, req_pool_idx, total_lens, page_prefix,
            req_to_token, sc_out, sm_f32, chunk_max_out,
            bs, rtt_stride, score_stride, sample_stride, chunk_stride, dual_chunk_g,
            sink_tokens, local_window, slice_id, num_slices, r_act
        );
    } else {
        d32_p64_score_ragged_kernel<R_PAD, Q_PER_REQ, IS_INT4, false, SUBPAGE_G, USE_F16_ACC, ACT_LSE><<<grid, 256, 0, stream>>>(
            q_h, w_f32, ik_pool, ik_scales, req_pool_idx, total_lens, page_prefix,
            req_to_token, sc_out, sm_f32, chunk_max_out,
            bs, rtt_stride, score_stride, sample_stride, chunk_stride, dual_chunk_g,
            sink_tokens, local_window, slice_id, num_slices, r_act
        );
    }
}

template<bool IS_INT4, int SUBPAGE_G, bool USE_F16_ACC, bool ACT_LSE = false>
static int dispatch_d32_rq(
    int r_pad, int q_per_req, bool use_k_scale, int grid, cudaStream_t stream,
    const __half* q_h, const float* w_f32, const uint8_t* ik_pool, const float* ik_scales,
    const int32_t* req_pool_idx, const int32_t* total_lens, const int32_t* page_prefix,
    const int32_t* req_to_token, void* sc_out, float* sm_f32, float* chunk_max_out,
    int bs, int rtt_stride, int score_stride, int sample_stride,
    int chunk_stride, int dual_chunk_g,
    int sink_tokens, int local_window, int slice_id, int num_slices,
    int r_act
) {
    if (r_pad == 16 && q_per_req == 4) {
        dispatch_d32_scale<16, 4, IS_INT4, SUBPAGE_G, USE_F16_ACC, ACT_LSE>(use_k_scale, grid, stream, q_h, w_f32, ik_pool, ik_scales, req_pool_idx, total_lens, page_prefix, req_to_token, sc_out, sm_f32, chunk_max_out, bs, rtt_stride, score_stride, sample_stride, chunk_stride, dual_chunk_g, sink_tokens, local_window, slice_id, num_slices, r_act);
    } else if (r_pad == 8 && q_per_req == 4) {
        dispatch_d32_scale<8, 4, IS_INT4, SUBPAGE_G, USE_F16_ACC, ACT_LSE>(use_k_scale, grid, stream, q_h, w_f32, ik_pool, ik_scales, req_pool_idx, total_lens, page_prefix, req_to_token, sc_out, sm_f32, chunk_max_out, bs, rtt_stride, score_stride, sample_stride, chunk_stride, dual_chunk_g, sink_tokens, local_window, slice_id, num_slices, r_act);
    } else if (r_pad == 16 && q_per_req == 1) {
        dispatch_d32_scale<16, 1, IS_INT4, SUBPAGE_G, USE_F16_ACC, ACT_LSE>(use_k_scale, grid, stream, q_h, w_f32, ik_pool, ik_scales, req_pool_idx, total_lens, page_prefix, req_to_token, sc_out, sm_f32, chunk_max_out, bs, rtt_stride, score_stride, sample_stride, chunk_stride, dual_chunk_g, sink_tokens, local_window, slice_id, num_slices, r_act);
    } else if (r_pad == 8 && q_per_req == 1) {
        dispatch_d32_scale<8, 1, IS_INT4, SUBPAGE_G, USE_F16_ACC, ACT_LSE>(use_k_scale, grid, stream, q_h, w_f32, ik_pool, ik_scales, req_pool_idx, total_lens, page_prefix, req_to_token, sc_out, sm_f32, chunk_max_out, bs, rtt_stride, score_stride, sample_stride, chunk_stride, dual_chunk_g, sink_tokens, local_window, slice_id, num_slices, r_act);
    } else {
        return -1;
    }
    return 0;
}

template<bool IS_INT4, bool USE_F16_ACC, bool ACT_LSE = false>
static int dispatch_d32_mode(
    int subpage_g, int r_pad, int q_per_req, bool use_k_scale, int grid, cudaStream_t stream,
    const __half* q_h, const float* w_f32, const uint8_t* ik_pool, const float* ik_scales,
    const int32_t* req_pool_idx, const int32_t* total_lens, const int32_t* page_prefix,
    const int32_t* req_to_token, void* sc_out, float* sm_f32, float* chunk_max_out,
    int bs, int rtt_stride, int score_stride, int sample_stride,
    int chunk_stride, int dual_chunk_g,
    int sink_tokens, int local_window, int slice_id, int num_slices,
    int r_act
) {
    if (subpage_g == 0) {
        return dispatch_d32_rq<IS_INT4, 0, USE_F16_ACC, ACT_LSE>(r_pad, q_per_req, use_k_scale, grid, stream, q_h, w_f32, ik_pool, ik_scales, req_pool_idx, total_lens, page_prefix, req_to_token, sc_out, sm_f32, chunk_max_out, bs, rtt_stride, score_stride, sample_stride, chunk_stride, dual_chunk_g, sink_tokens, local_window, slice_id, num_slices, r_act);
    } else if (subpage_g == 16) {
        return dispatch_d32_rq<IS_INT4, 16, USE_F16_ACC, ACT_LSE>(r_pad, q_per_req, use_k_scale, grid, stream, q_h, w_f32, ik_pool, ik_scales, req_pool_idx, total_lens, page_prefix, req_to_token, sc_out, sm_f32, chunk_max_out, bs, rtt_stride, score_stride, sample_stride, chunk_stride, dual_chunk_g, sink_tokens, local_window, slice_id, num_slices, r_act);
    } else if (subpage_g == 64) {
        return dispatch_d32_rq<IS_INT4, 64, USE_F16_ACC, ACT_LSE>(r_pad, q_per_req, use_k_scale, grid, stream, q_h, w_f32, ik_pool, ik_scales, req_pool_idx, total_lens, page_prefix, req_to_token, sc_out, sm_f32, chunk_max_out, bs, rtt_stride, score_stride, sample_stride, chunk_stride, dual_chunk_g, sink_tokens, local_window, slice_id, num_slices, r_act);
    }
    return -1;
}

template<bool IS_INT4, bool ACT_LSE = false>
static int dispatch_d32_acc(
    bool use_f16_acc, int subpage_g, int r_pad, int q_per_req, bool use_k_scale, int grid, cudaStream_t stream,
    const __half* q_h, const float* w_f32, const uint8_t* ik_pool, const float* ik_scales,
    const int32_t* req_pool_idx, const int32_t* total_lens, const int32_t* page_prefix,
    const int32_t* req_to_token, void* sc_out, float* sm_f32, float* chunk_max_out,
    int bs, int rtt_stride, int score_stride, int sample_stride,
    int chunk_stride, int dual_chunk_g,
    int sink_tokens, int local_window, int slice_id, int num_slices,
    int r_act
) {
    if (use_f16_acc) {
        return dispatch_d32_mode<IS_INT4, true, ACT_LSE>(subpage_g, r_pad, q_per_req, use_k_scale, grid, stream, q_h, w_f32, ik_pool, ik_scales, req_pool_idx, total_lens, page_prefix, req_to_token, sc_out, sm_f32, chunk_max_out, bs, rtt_stride, score_stride, sample_stride, chunk_stride, dual_chunk_g, sink_tokens, local_window, slice_id, num_slices, r_act);
    } else {
        return dispatch_d32_mode<IS_INT4, false, ACT_LSE>(subpage_g, r_pad, q_per_req, use_k_scale, grid, stream, q_h, w_f32, ik_pool, ik_scales, req_pool_idx, total_lens, page_prefix, req_to_token, sc_out, sm_f32, chunk_max_out, bs, rtt_stride, score_stride, sample_stride, chunk_stride, dual_chunk_g, sink_tokens, local_window, slice_id, num_slices, r_act);
    }
}

extern "C" int d32_p64_score_launch(
    const void* q_h, const void* w_f32, const void* ik_pool, const void* ik_scales,
    const void* req_pool_idx, const void* total_lens, const void* page_prefix,
    const void* req_to_token, void* sc_out, void* sm_f32, void* chunk_max_out,
    int bs, int rtt_stride, int score_stride, int sample_stride,
    int chunk_stride, int dual_chunk_g,
    int sink_tokens, int local_window, int slice_id, int num_slices,
    int r_pad, int q_per_req, int is_int4, int use_k_scale, int subpage_g,
    int use_f16_acc, int grid, cudaStream_t stream
) {
    if (bs <= 0 || grid <= 0) return 0;
    if (num_slices <= 0 || slice_id < 0 || slice_id >= num_slices) return -2;
    if (score_stride < 0 || sample_stride < 0 || chunk_stride < 0) return -2;
    if (subpage_g == 0 && (score_stride & 1) != 0) return -2;
    if (subpage_g == 0 && chunk_max_out != nullptr && dual_chunk_g != 16 && dual_chunk_g != 64) return -2;
    if (subpage_g != 0) {
        chunk_max_out = nullptr;
        chunk_stride = 0;
        dual_chunk_g = 0;
    }
    bool ks = (use_k_scale != 0);
    bool f16a = (use_f16_acc != 0);
    int rc = is_int4
        ? dispatch_d32_acc<true, false>(
            f16a, subpage_g, r_pad, q_per_req, ks, grid, stream,
            (const __half*)q_h, (const float*)w_f32, (const uint8_t*)ik_pool, (const float*)ik_scales,
            (const int32_t*)req_pool_idx, (const int32_t*)total_lens, (const int32_t*)page_prefix,
            (const int32_t*)req_to_token, sc_out, (float*)sm_f32, (float*)chunk_max_out,
            bs, rtt_stride, score_stride, sample_stride, chunk_stride, dual_chunk_g,
            sink_tokens, local_window, slice_id, num_slices, r_pad
        )
        : dispatch_d32_acc<false, false>(
            f16a, subpage_g, r_pad, q_per_req, ks, grid, stream,
            (const __half*)q_h, (const float*)w_f32, (const uint8_t*)ik_pool, (const float*)ik_scales,
            (const int32_t*)req_pool_idx, (const int32_t*)total_lens, (const int32_t*)page_prefix,
            (const int32_t*)req_to_token, sc_out, (float*)sm_f32, (float*)chunk_max_out,
            bs, rtt_stride, score_stride, sample_stride, chunk_stride, dual_chunk_g,
            sink_tokens, local_window, slice_id, num_slices, r_pad
        );
    if (rc != 0) return rc;
    return (int)cudaGetLastError();
}

extern "C" int d32_p64_score_lse_launch(
    const void* q_h, const void* w_f32, const void* ik_pool, const void* ik_scales,
    const void* req_pool_idx, const void* total_lens, const void* page_prefix,
    const void* req_to_token, void* sc_out, void* sm_f32, void* chunk_max_out,
    int bs, int rtt_stride, int score_stride, int sample_stride,
    int chunk_stride, int dual_chunk_g,
    int sink_tokens, int local_window, int slice_id, int num_slices,
    int r_pad, int r_act, int q_per_req, int is_int4, int use_k_scale, int subpage_g,
    int use_f16_acc, int grid, cudaStream_t stream
) {
    if (bs <= 0 || grid <= 0) return 0;
    if (r_act <= 0 || r_act > r_pad) return -2;
    if (num_slices <= 0 || slice_id < 0 || slice_id >= num_slices) return -2;
    if (score_stride < 0 || sample_stride < 0 || chunk_stride < 0) return -2;
    if (subpage_g == 0 && (score_stride & 1) != 0) return -2;
    if (subpage_g == 0 && chunk_max_out != nullptr && dual_chunk_g != 16 && dual_chunk_g != 64) return -2;
    if (subpage_g != 0) {
        chunk_max_out = nullptr;
        chunk_stride = 0;
        dual_chunk_g = 0;
    }
    bool ks = (use_k_scale != 0);
    bool f16a = (use_f16_acc != 0);
    int rc = is_int4
        ? dispatch_d32_acc<true, true>(
            f16a, subpage_g, r_pad, q_per_req, ks, grid, stream,
            (const __half*)q_h, (const float*)w_f32, (const uint8_t*)ik_pool, (const float*)ik_scales,
            (const int32_t*)req_pool_idx, (const int32_t*)total_lens, (const int32_t*)page_prefix,
            (const int32_t*)req_to_token, sc_out, (float*)sm_f32, (float*)chunk_max_out,
            bs, rtt_stride, score_stride, sample_stride, chunk_stride, dual_chunk_g,
            sink_tokens, local_window, slice_id, num_slices, r_act
        )
        : dispatch_d32_acc<false, true>(
            f16a, subpage_g, r_pad, q_per_req, ks, grid, stream,
            (const __half*)q_h, (const float*)w_f32, (const uint8_t*)ik_pool, (const float*)ik_scales,
            (const int32_t*)req_pool_idx, (const int32_t*)total_lens, (const int32_t*)page_prefix,
            (const int32_t*)req_to_token, sc_out, (float*)sm_f32, (float*)chunk_max_out,
            bs, rtt_stride, score_stride, sample_stride, chunk_stride, dual_chunk_g,
            sink_tokens, local_window, slice_id, num_slices, r_act
        );
    if (rc != 0) return rc;
    return (int)cudaGetLastError();
}
"""

D32_CUDA_SRC: str = _CUDA_SRC

_LIB: Optional[ctypes.CDLL] = None
_LIB_KEY: Optional[str] = None
_LAST_PTXAS_LOG: str = ""


def resolve_d32_r_pad(r_heads: int) -> int:
    """Resolve padded head count (`8` or `16`); explicitly rejects `r_heads > 16`."""
    if r_heads <= 0 or r_heads > 16:
        raise ValueError(
            f"Unsupported r_heads={r_heads} for CUDA D=32 scorer; expected 1 <= r_heads <= 16"
        )
    return 8 if r_heads <= 8 else 16


def compute_d32_chunk_stride(max_seq_len: int, subpage_g: int) -> int:
    """Compute chunk score stride `ceil(max_seq_len / subpage_g)` for `subpage_g in (16, 64)`."""
    if subpage_g not in (16, 64):
        raise ValueError(f"Unsupported subpage_g={subpage_g}; expected 16 or 64")
    if max_seq_len <= 0:
        return 0
    return (max_seq_len + subpage_g - 1) // subpage_g


def _resolve_lse_sfu_exp2_count() -> Optional[int]:
    raw = os.environ.get("SPARSE_D32_LSE_SFU_EXP2")
    if raw is None or raw.strip() == "":
        return None
    val = int(raw.strip())
    if val < 0 or val > 8:
        raise ValueError(f"SPARSE_D32_LSE_SFU_EXP2 must be in [0, 8], got {val}")
    return val


def _resolve_lse_f16x2() -> bool:
    raw = os.environ.get("SPARSE_D32_LSE_F16X2")
    if raw is None or raw.strip() == "":
        return False
    norm = raw.strip().lower()
    if norm in ("0", "false", "no", "off"):
        return False
    if norm in ("1", "true", "yes", "on"):
        return True
    raise ValueError(f"SPARSE_D32_LSE_F16X2 must be 0 or 1, got {raw!r}")


def _resolve_lse_f16x2_alu() -> int:
    raw = os.environ.get("SPARSE_D32_LSE_F16X2_ALU")
    if raw is None or raw.strip() == "":
        return 0
    val = int(raw.strip())
    if val not in (0, 1, 2):
        raise ValueError(f"SPARSE_D32_LSE_F16X2_ALU must be 0, 1, or 2, got {val}")
    return val


def _d32_build_cache_key() -> str:
    """Compute unique JIT cache key separating `f16x2_alu`, `f16x2`, and `sfu` LSE build variants."""
    sfu_exp2 = _resolve_lse_sfu_exp2_count()
    f16x2 = _resolve_lse_f16x2()
    f16x2_alu = _resolve_lse_f16x2_alu()
    parts = [_CUDA_SRC]
    if sfu_exp2 is not None:
        parts.append(f"//D32_LSE_SFU_EXP2_COUNT={sfu_exp2}")
    if f16x2:
        parts.append("//D32_LSE_F16X2=1")
    if f16x2_alu:
        parts.append(f"//D32_LSE_F16X2_ALU={f16x2_alu}")
    src_hash = hashlib.sha256("\n".join(parts).encode("utf-8")).hexdigest()[:12]
    if f16x2_alu:
        mode_tag = f"f16x2alu{f16x2_alu}"
    elif f16x2:
        mode_tag = "f16x2"
    elif sfu_exp2 is not None:
        mode_tag = f"sfu{sfu_exp2}"
    else:
        mode_tag = "sfu_default"
    return f"{mode_tag}_{src_hash}"


def _d32_extra_nvcc_flags() -> Tuple[str, ...]:
    flags = ["--use_fast_math", "--ptxas-options=-v"]
    sfu_exp2 = _resolve_lse_sfu_exp2_count()
    if sfu_exp2 is not None:
        flags.append(f"-DD32_LSE_SFU_EXP2_COUNT={sfu_exp2}")
    if _resolve_lse_f16x2():
        flags.append("-DD32_LSE_F16X2=1")
    f16x2_alu = _resolve_lse_f16x2_alu()
    if f16x2_alu:
        flags.append(f"-DD32_LSE_F16X2_ALU={f16x2_alu}")
    return tuple(flags)


def _nvcc_build_cmd(cu_path: Path, so_path: Path, nvcc_bin: Optional[str] = None) -> list[str]:
    return build_nvcc_cmd(
        cu_path,
        so_path,
        arch="sm_90a",
        extra_nvcc_flags=_d32_extra_nvcc_flags(),
        allow_fast_math=True,
        nvcc_bin=nvcc_bin,
    )


def get_last_ptxas_log() -> str:
    return _LAST_PTXAS_LOG


def _configure_lib_signatures(lib: ctypes.CDLL) -> ctypes.CDLL:
    lib.d32_prep_qw_and_prefix.argtypes = [
        ctypes.c_void_p,  # iq_bf16
        ctypes.c_void_p,  # iw_f32
        ctypes.c_void_p,  # q_h_out
        ctypes.c_void_p,  # w_f32_out
        ctypes.c_void_p,  # raw_seq_lens (nullable)
        ctypes.c_void_p,  # total_lens
        ctypes.c_void_p,  # page_prefix_out (nullable)
        ctypes.c_int,     # bs
        ctypes.c_int,     # q_per_req
        ctypes.c_int,     # r_act
        ctypes.c_int,     # r_pad
        ctypes.c_int,     # k_eff
        ctypes.c_float,   # q_mul
        ctypes.c_void_p,  # stream
    ]
    lib.d32_prep_qw_and_prefix.restype = ctypes.c_int
    lib.d32_pack_int4_k.argtypes = [
        ctypes.c_void_p,  # k_bf16
        ctypes.c_void_p,  # k_int4_out
        ctypes.c_void_p,  # k_scales_out (nullable)
        ctypes.c_int,     # n_tok
        ctypes.c_float,   # static_k_scale
        ctypes.c_void_p,  # stream
    ]
    lib.d32_pack_int4_k.restype = ctypes.c_int
    lib.d32_k_norm_rope_int4_scatter.argtypes = [
        ctypes.c_void_p,  # k_raw_bf16
        ctypes.c_void_p,  # k_norm_w
        ctypes.c_void_p,  # k_norm_b (nullable)
        ctypes.c_void_p,  # positions (nullable)
        ctypes.c_void_p,  # rope_cos (nullable)
        ctypes.c_void_p,  # rope_sin (nullable)
        ctypes.c_void_p,  # out_cache_loc
        ctypes.c_void_p,  # ik_pool_u8
        ctypes.c_void_p,  # ik_scales_out (nullable)
        ctypes.c_int,     # n_tok
        ctypes.c_int,     # row_stride
        ctypes.c_int,     # col_offset
        ctypes.c_int,     # max_rope_pos
        ctypes.c_int,     # rope_half
        ctypes.c_int,     # k_rms_norm
        ctypes.c_int,     # loc_is_i64
        ctypes.c_int,     # pos_is_i64
        ctypes.c_float,   # static_k_scale
        ctypes.c_void_p,  # stream
    ]
    lib.d32_k_norm_rope_int4_scatter.restype = ctypes.c_int
    lib.d32_p64_score_launch.argtypes = [
        ctypes.c_void_p,  # q_h
        ctypes.c_void_p,  # w_f32
        ctypes.c_void_p,  # ik_pool
        ctypes.c_void_p,  # ik_scales (nullable)
        ctypes.c_void_p,  # req_pool_idx
        ctypes.c_void_p,  # total_lens
        ctypes.c_void_p,  # page_prefix
        ctypes.c_void_p,  # req_to_token
        ctypes.c_void_p,  # sc_out (bf16 for subpage_g=0, f32 for subpage_g in {16, 64})
        ctypes.c_void_p,  # sm_f32 (nullable)
        ctypes.c_void_p,  # chunk_max_out (nullable, only for subpage_g=0 dual output)
        ctypes.c_int,     # bs
        ctypes.c_int,     # rtt_stride
        ctypes.c_int,     # score_stride (or chunk_stride for subpage_g in {16, 64})
        ctypes.c_int,     # sample_stride
        ctypes.c_int,     # chunk_stride (for dual chunk_max_out)
        ctypes.c_int,     # dual_chunk_g (0, 16, or 64)
        ctypes.c_int,     # sink_tokens
        ctypes.c_int,     # local_window
        ctypes.c_int,     # slice_id
        ctypes.c_int,     # num_slices
        ctypes.c_int,     # r_pad
        ctypes.c_int,     # q_per_req
        ctypes.c_int,     # is_int4
        ctypes.c_int,     # use_k_scale
        ctypes.c_int,     # subpage_g (0, 16, or 64)
        ctypes.c_int,     # use_f16_acc (1 = HMMA.16816.F16, 0 = HMMA.16816.F32)
        ctypes.c_int,     # grid
        ctypes.c_void_p,  # stream
    ]
    lib.d32_p64_score_launch.restype = ctypes.c_int
    lib.d32_p64_score_lse_launch.argtypes = [
        ctypes.c_void_p,  # q_h
        ctypes.c_void_p,  # w_f32
        ctypes.c_void_p,  # ik_pool
        ctypes.c_void_p,  # ik_scales (nullable)
        ctypes.c_void_p,  # req_pool_idx
        ctypes.c_void_p,  # total_lens
        ctypes.c_void_p,  # page_prefix
        ctypes.c_void_p,  # req_to_token
        ctypes.c_void_p,  # sc_out
        ctypes.c_void_p,  # sm_f32 (nullable)
        ctypes.c_void_p,  # chunk_max_out (nullable)
        ctypes.c_int,     # bs
        ctypes.c_int,     # rtt_stride
        ctypes.c_int,     # score_stride
        ctypes.c_int,     # sample_stride
        ctypes.c_int,     # chunk_stride
        ctypes.c_int,     # dual_chunk_g
        ctypes.c_int,     # sink_tokens
        ctypes.c_int,     # local_window
        ctypes.c_int,     # slice_id
        ctypes.c_int,     # num_slices
        ctypes.c_int,     # r_pad
        ctypes.c_int,     # r_act
        ctypes.c_int,     # q_per_req
        ctypes.c_int,     # is_int4
        ctypes.c_int,     # use_k_scale
        ctypes.c_int,     # subpage_g
        ctypes.c_int,     # use_f16_acc
        ctypes.c_int,     # grid
        ctypes.c_void_p,  # stream
    ]
    lib.d32_p64_score_lse_launch.restype = ctypes.c_int
    return lib


def get_d32_cuda_lib(force_rebuild: bool = False) -> ctypes.CDLL:
    global _LIB, _LIB_KEY, _LAST_PTXAS_LOG
    cache_key = _d32_build_cache_key()
    if _LIB is not None and _LIB_KEY == cache_key and not force_rebuild:
        return _LIB
    build_dir = Path(os.environ.get("SPARSE_BUILD_DIR", "/tmp/pdw/build"))
    lib, ptxas_log = build_and_load_cuda_so(
        "d32_p64_score",
        _CUDA_SRC,
        build_dir=build_dir,
        extra_nvcc_flags=_d32_extra_nvcc_flags(),
        arch="sm_90a",
        allow_fast_math=True,
        force_rebuild=force_rebuild,
        configure_fn=_configure_lib_signatures,
        cache_key=cache_key,
    )
    _LAST_PTXAS_LOG = ptxas_log
    _LIB = lib
    _LIB_KEY = cache_key
    return lib


build_d32_p64_cuda_lib = get_d32_cuda_lib


def prep_d32_cuda_inputs(
    iq: Tensor,
    iw: Tensor,
    raw_seq_lens: Optional[Tensor],
    total_lens: Tensor,
    bs: int,
    q_per_req: int,
    r_heads: int,
    k_eff: int,
    q_mul: float = 1.0,
) -> Tuple[Tensor, Tensor, Tensor, int]:
    """Prepare FP16 `q_h`, FP32 `w_f32`, and ragged page-64 prefix for D=32 CUDA scorer."""
    if torch is None:
        raise RuntimeError("PyTorch is required to call prep_d32_cuda_inputs")
    r_pad = resolve_d32_r_pad(int(r_heads))
    if int(q_per_req) not in (1, 4):
        raise ValueError(f"Unsupported q_per_req={q_per_req}; expected 1 or 4")
    if int(bs) < 0:
        raise ValueError(f"bs must be >= 0, got {bs}")
    if total_lens.dtype != torch.int32:
        raise TypeError(f"total_lens must be torch.int32, got {total_lens.dtype}")
    if raw_seq_lens is not None and raw_seq_lens.dtype != torch.int32:
        raise TypeError(f"raw_seq_lens must be torch.int32, got {raw_seq_lens.dtype}")
    dev = iq.device
    n_tok = int(bs) * int(q_per_req)
    q_h = torch.empty((n_tok, r_pad, 32), dtype=torch.float16, device=dev)
    w_f32 = torch.empty((n_tok, r_pad), dtype=torch.float32, device=dev)
    page_prefix = torch.zeros((int(bs) + 1,), dtype=torch.int32, device=dev)
    if int(bs) == 0:
        return q_h, w_f32, page_prefix, r_pad
    lib = get_d32_cuda_lib()
    stream = torch.cuda.current_stream(dev).cuda_stream
    rc = lib.d32_prep_qw_and_prefix(
        iq.contiguous().data_ptr(),
        iw.contiguous().data_ptr(),
        q_h.data_ptr(),
        w_f32.data_ptr(),
        raw_seq_lens.data_ptr() if raw_seq_lens is not None else 0,
        total_lens.data_ptr(),
        page_prefix.data_ptr(),
        int(bs),
        int(q_per_req),
        int(r_heads),
        int(r_pad),
        int(k_eff),
        float(q_mul),
        ctypes.c_void_p(stream),
    )
    if rc != 0:
        raise RuntimeError(f"d32_prep_qw_and_prefix failed with cudaError={rc}")
    return q_h, w_f32, page_prefix, r_pad


def pack_d32_int4_keys(
    k_bf16: Tensor,
    static_k_scale: float = 0.0,
) -> Tuple[Tensor, Tensor]:
    if torch is None:
        raise RuntimeError("PyTorch is required to call pack_d32_int4_keys")
    assert k_bf16.is_cuda and k_bf16.dtype == torch.bfloat16 and k_bf16.shape[-1] == 32
    n_tok = int(k_bf16.numel() // 32)
    dev = k_bf16.device
    k_int4 = torch.empty((n_tok, 16), dtype=torch.uint8, device=dev)
    k_scales = torch.empty((n_tok,), dtype=torch.float32, device=dev)
    if n_tok == 0:
        return k_int4, k_scales
    lib = get_d32_cuda_lib()
    stream = torch.cuda.current_stream(dev).cuda_stream
    rc = lib.d32_pack_int4_k(
        k_bf16.contiguous().data_ptr(),
        k_int4.data_ptr(),
        k_scales.data_ptr(),
        int(n_tok),
        float(static_k_scale),
        ctypes.c_void_p(stream),
    )
    if rc != 0:
        raise RuntimeError(f"d32_pack_int4_k failed with cudaError={rc}")
    return k_int4, k_scales


def launch_d32_k_norm_rope_int4_scatter(
    k_raw_bf16: Tensor,
    k_norm_w: Tensor,
    k_norm_b: Optional[Tensor],
    out_cache_loc: Tensor,
    ik_pool_u8: Tensor,
    *,
    col_offset: int = 0,
    k_rms_norm: bool = False,
    positions: Optional[Tensor] = None,
    rope_cos: Optional[Tensor] = None,
    rope_sin: Optional[Tensor] = None,
    rope_dim: int = 0,
    static_k_scale: float = 0.0,
    ik_scales_out: Optional[Tensor] = None,
) -> None:
    """Fused K-Norm + RoPE + INT4 quant + Marlin nibble pack + cache scatter into `(num_slots, 16)` uint8 pool."""
    if torch is None:
        raise RuntimeError("PyTorch is required to call launch_d32_k_norm_rope_int4_scatter")
    if k_raw_bf16.ndim != 2 or k_raw_bf16.dtype != torch.bfloat16 or k_raw_bf16.stride(1) != 1:
        raise ValueError(
            f"k_raw_bf16 must be 2D bfloat16 contiguous on dim 1, got shape={tuple(k_raw_bf16.shape)} "
            f"strides={k_raw_bf16.stride()} dtype={k_raw_bf16.dtype}"
        )
    n_tok = int(k_raw_bf16.shape[0])
    if n_tok <= 0:
        return
    row_stride = int(k_raw_bf16.stride(0))
    col_off = int(col_offset)
    if col_off < 0 or col_off + 32 > int(k_raw_bf16.shape[1]):
        raise ValueError(
            f"col_offset={col_off} out of range for k_raw_bf16.shape[1]={k_raw_bf16.shape[1]} (need 32 cols)"
        )
    if ik_pool_u8.ndim != 2 or int(ik_pool_u8.shape[1]) != 16 or ik_pool_u8.dtype != torch.uint8:
        raise ValueError(
            f"ik_pool_u8 must be (num_slots, 16) uint8, got shape={tuple(ik_pool_u8.shape)} dtype={ik_pool_u8.dtype}"
        )
    rope_half = int(rope_dim) // 2
    if rope_half < 0 or rope_half > 16:
        raise ValueError(f"Unsupported rope_dim={rope_dim}; expected even value in [0, 32]")
    if rope_half > 0:
        if positions is None or rope_cos is None or rope_sin is None:
            raise ValueError("positions, rope_cos, and rope_sin are required when rope_dim > 0")
        pos_1d = positions.reshape(-1)
        pos_is_i64 = 1 if pos_1d.dtype == torch.int64 else 0
        if pos_1d.dtype not in (torch.int32, torch.int64):
            raise TypeError(f"positions must be int32 or int64, got {pos_1d.dtype}")
        pos_ptr = pos_1d.contiguous().data_ptr()
        rcos_ptr = rope_cos.contiguous().data_ptr()
        rsin_ptr = rope_sin.contiguous().data_ptr()
        max_rope_pos = int(rope_cos.shape[0])
    else:
        pos_is_i64 = 0
        pos_ptr = 0
        rcos_ptr = 0
        rsin_ptr = 0
        max_rope_pos = 0

    loc_1d = out_cache_loc.reshape(-1)
    if loc_1d.dtype not in (torch.int32, torch.int64):
        raise TypeError(f"out_cache_loc must be int32 or int64, got {loc_1d.dtype}")
    loc_is_i64 = 1 if loc_1d.dtype == torch.int64 else 0

    lib = get_d32_cuda_lib()
    stream = torch.cuda.current_stream(k_raw_bf16.device).cuda_stream
    rc = lib.d32_k_norm_rope_int4_scatter(
        k_raw_bf16.data_ptr(),
        k_norm_w.contiguous().data_ptr(),
        k_norm_b.contiguous().data_ptr() if (not k_rms_norm and k_norm_b is not None) else 0,
        pos_ptr,
        rcos_ptr,
        rsin_ptr,
        loc_1d.contiguous().data_ptr(),
        ik_pool_u8.data_ptr(),
        ik_scales_out.data_ptr() if ik_scales_out is not None else 0,
        int(n_tok),
        int(row_stride),
        int(col_off),
        int(max_rope_pos),
        int(rope_half),
        1 if k_rms_norm else 0,
        int(loc_is_i64),
        int(pos_is_i64),
        float(static_k_scale),
        ctypes.c_void_p(stream),
    )
    if rc != 0:
        raise RuntimeError(f"d32_k_norm_rope_int4_scatter failed with cudaError={rc}")


def launch_d32_cuda_score(
    q_h: Tensor,
    w_f32: Tensor,
    ik_pool: Tensor,
    ik_scales: Optional[Tensor],
    req_pool_indices: Tensor,
    total_lens: Tensor,
    page_prefix: Tensor,
    req_to_token: Tensor,
    sc_bf16: Optional[Tensor],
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
    is_int4: bool = False,
    use_k_scale: bool = False,
    grid_ctas: int = 528,
    subpage_g: int = 0,
    chunk_scores: Optional[Tensor] = None,
    chunk_stride: Optional[int] = None,
    use_f16_acc: bool = True,
    chunk_max_out: Optional[Tensor] = None,
    chunk_max_stride: Optional[int] = None,
    chunk_max_g: int = 16,
    act_lse: bool = False,
    r_act: Optional[int] = None,
) -> None:
    """Launch SM90 D=32 page-64 scorer (`subpage_g=0` full-token w/ optional dual `chunk_max_out`, or `16`/`64` chunk-only)."""
    if torch is None:
        raise RuntimeError("PyTorch is required to call launch_d32_cuda_score")
    if int(subpage_g) not in (0, 16, 64):
        raise ValueError(f"Unsupported subpage_g={subpage_g}; expected 0, 16, or 64")
    if int(bs) <= 0:
        return
    if int(num_slices) <= 0 or int(slice_id) < 0 or int(slice_id) >= int(num_slices):
        raise ValueError(f"Invalid slice_id={slice_id} / num_slices={num_slices}")
    if int(r_pad) not in (8, 16):
        raise ValueError(f"Unsupported r_pad={r_pad}; expected 8 or 16")
    eff_r_act = int(r_act) if r_act is not None else int(r_pad)
    if eff_r_act <= 0 or eff_r_act > int(r_pad):
        raise ValueError(f"Unsupported r_act={eff_r_act} for r_pad={r_pad}; expected 1 <= r_act <= r_pad")
    if int(q_per_req) not in (1, 4):
        raise ValueError(f"Unsupported q_per_req={q_per_req}; expected 1 or 4")
    if q_h.dtype != torch.float16:
        raise TypeError(f"q_h must be torch.float16, got {q_h.dtype}")
    if w_f32.dtype != torch.float32:
        raise TypeError(f"w_f32 must be torch.float32, got {w_f32.dtype}")
    if (
        req_pool_indices.dtype != torch.int32
        or total_lens.dtype != torch.int32
        or page_prefix.dtype != torch.int32
        or req_to_token.dtype != torch.int32
    ):
        raise TypeError("req_pool_indices, total_lens, page_prefix, and req_to_token must be torch.int32")
    if use_k_scale and (ik_scales is None or ik_scales.dtype != torch.float32):
        raise TypeError("ik_scales must be a torch.float32 tensor when use_k_scale=True")

    cmax_ptr = 0
    eff_cmax_stride = 0
    eff_cmax_g = 0

    if int(subpage_g) == 0:
        if sc_bf16 is None:
            raise ValueError("sc_bf16 must be provided when subpage_g=0")
        if sc_bf16.ndim != 2 or sc_bf16.stride(1) != 1 or sc_bf16.dtype != torch.bfloat16:
            raise ValueError(
                f"sc_bf16 must be 2D bfloat16 contiguous on dim 1, got shape={tuple(sc_bf16.shape)} "
                f"strides={sc_bf16.stride()} dtype={sc_bf16.dtype}"
            )
        if int(score_stride) < 0 or (int(score_stride) % 2) != 0:
            raise ValueError(f"score_stride must be non-negative and even for bf16x2 stores, got {score_stride}")
        if int(score_stride) > int(sc_bf16.shape[1]):
            raise ValueError(f"score_stride={score_stride} exceeds sc_bf16.shape[1]={sc_bf16.shape[1]}")
        if int(sample_stride) < 0:
            raise ValueError(f"sample_stride must be >= 0, got {sample_stride}")
        if sm_f32 is not None:
            if sm_f32.ndim != 2 or sm_f32.stride(1) != 1 or sm_f32.dtype != torch.float32:
                raise ValueError(
                    f"sm_f32 must be 2D float32 contiguous on dim 1, got shape={tuple(sm_f32.shape)} "
                    f"strides={sm_f32.stride()} dtype={sm_f32.dtype}"
                )
            if int(sample_stride) > int(sm_f32.shape[1]):
                raise ValueError(f"sample_stride={sample_stride} exceeds sm_f32.shape[1]={sm_f32.shape[1]}")
        if chunk_max_out is not None:
            if int(chunk_max_g) not in (16, 64):
                raise ValueError(f"Unsupported chunk_max_g={chunk_max_g}; expected 16 or 64")
            if chunk_max_out.ndim != 2 or chunk_max_out.stride(1) != 1 or chunk_max_out.dtype != torch.float32:
                raise ValueError(
                    f"chunk_max_out must be 2D float32 contiguous on dim 1, got shape={tuple(chunk_max_out.shape)} "
                    f"strides={chunk_max_out.stride()} dtype={chunk_max_out.dtype}"
                )
            eff_cmax_stride = (
                int(chunk_max_stride) if chunk_max_stride is not None else int(chunk_max_out.shape[1])
            )
            if eff_cmax_stride < 0 or eff_cmax_stride > int(chunk_max_out.shape[1]):
                raise ValueError(
                    f"chunk_max_stride={eff_cmax_stride} out of bounds for chunk_max_out.shape[1]={chunk_max_out.shape[1]}"
                )
            cmax_ptr = chunk_max_out.data_ptr()
            eff_cmax_g = int(chunk_max_g)
        out_ptr = sc_bf16.data_ptr()
        out_stride = int(score_stride)
        sm_ptr = sm_f32.data_ptr() if sm_f32 is not None else 0
        eff_sample_stride = int(sample_stride) if sm_f32 is not None else 0
    else:
        if chunk_max_out is not None:
            raise ValueError("chunk_max_out dual-output is only supported when subpage_g=0")
        cs = chunk_scores if chunk_scores is not None else sc_bf16
        if cs is None:
            raise ValueError("chunk_scores must be provided when subpage_g in (16, 64)")
        if cs.ndim != 2 or cs.stride(1) != 1 or cs.dtype != torch.float32:
            raise ValueError(
                f"chunk_scores must be 2D float32 contiguous on dim 1, got shape={tuple(cs.shape)} "
                f"strides={cs.stride()} dtype={cs.dtype}"
            )
        eff_chunk_stride = int(chunk_stride) if chunk_stride is not None else int(cs.shape[1])
        if eff_chunk_stride < 0 or eff_chunk_stride > int(cs.shape[1]):
            raise ValueError(
                f"chunk_stride={eff_chunk_stride} out of bounds for chunk_scores.shape[1]={cs.shape[1]}"
            )
        out_ptr = cs.data_ptr()
        out_stride = eff_chunk_stride
        sm_ptr = 0
        eff_sample_stride = 0

    lib = get_d32_cuda_lib()
    stream = torch.cuda.current_stream(q_h.device).cuda_stream
    if act_lse:
        rc = lib.d32_p64_score_lse_launch(
            q_h.data_ptr(),
            w_f32.data_ptr(),
            ik_pool.data_ptr(),
            ik_scales.data_ptr() if (use_k_scale and ik_scales is not None) else 0,
            req_pool_indices.data_ptr(),
            total_lens.data_ptr(),
            page_prefix.data_ptr(),
            req_to_token.data_ptr(),
            out_ptr,
            sm_ptr,
            cmax_ptr,
            int(bs),
            int(req_to_token.stride(0)),
            out_stride,
            eff_sample_stride,
            eff_cmax_stride,
            eff_cmax_g,
            int(sink_tokens),
            int(local_window),
            int(slice_id),
            int(num_slices),
            int(r_pad),
            int(eff_r_act),
            int(q_per_req),
            1 if is_int4 else 0,
            1 if use_k_scale else 0,
            int(subpage_g),
            1 if use_f16_acc else 0,
            max(1, int(grid_ctas)),
            ctypes.c_void_p(stream),
        )
        if rc != 0:
            raise RuntimeError(f"d32_p64_score_lse_launch failed with cudaError={rc}")
    else:
        rc = lib.d32_p64_score_launch(
            q_h.data_ptr(),
            w_f32.data_ptr(),
            ik_pool.data_ptr(),
            ik_scales.data_ptr() if (use_k_scale and ik_scales is not None) else 0,
            req_pool_indices.data_ptr(),
            total_lens.data_ptr(),
            page_prefix.data_ptr(),
            req_to_token.data_ptr(),
            out_ptr,
            sm_ptr,
            cmax_ptr,
            int(bs),
            int(req_to_token.stride(0)),
            out_stride,
            eff_sample_stride,
            eff_cmax_stride,
            eff_cmax_g,
            int(sink_tokens),
            int(local_window),
            int(slice_id),
            int(num_slices),
            int(r_pad),
            int(q_per_req),
            1 if is_int4 else 0,
            1 if use_k_scale else 0,
            int(subpage_g),
            1 if use_f16_acc else 0,
            max(1, int(grid_ctas)),
            ctypes.c_void_p(stream),
        )
        if rc != 0:
            raise RuntimeError(f"d32_p64_score_launch failed with cudaError={rc}")


def launch_d32_subpage_score(
    q_h: Tensor,
    w_f32: Tensor,
    ik_pool: Tensor,
    ik_scales: Optional[Tensor],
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
    subpage_g: int = 16,
    is_int4: bool = True,
    use_k_scale: bool = False,
    slice_id: int = 0,
    num_slices: int = 1,
    grid_ctas: int = 528,
    use_f16_acc: bool = True,
    act_lse: bool = False,
    r_act: Optional[int] = None,
) -> None:
    """Convenience wrapper launching D=32 fused subpage-16 / page-64 scoring for `launch_subpage_topk_gather`."""
    if int(subpage_g) not in (16, 64):
        raise ValueError(f"Unsupported subpage_g={subpage_g}; expected 16 or 64")
    launch_d32_cuda_score(
        q_h=q_h,
        w_f32=w_f32,
        ik_pool=ik_pool,
        ik_scales=ik_scales,
        req_pool_indices=req_pool_indices,
        total_lens=total_lens,
        page_prefix=page_prefix,
        req_to_token=req_to_token,
        sc_bf16=None,
        sm_f32=None,
        bs=bs,
        score_stride=0,
        sample_stride=0,
        sink_tokens=sink_tokens,
        local_window=local_window,
        slice_id=slice_id,
        num_slices=num_slices,
        r_pad=r_pad,
        q_per_req=q_per_req,
        is_int4=is_int4,
        use_k_scale=use_k_scale,
        grid_ctas=grid_ctas,
        subpage_g=subpage_g,
        chunk_scores=chunk_scores,
        chunk_stride=chunk_stride,
        use_f16_acc=use_f16_acc,
        act_lse=act_lse,
        r_act=r_act,
    )


# ============================================================================
# Pure-Python Bit-Exact Reference Helpers (verifiable on CPU without torch/GPU)
# ============================================================================

def _u16_to_f16_py(u16: int) -> float:
    return float(struct.unpack("<e", struct.pack("<H", u16 & 0xFFFF))[0])


def _f32_to_f16_py(x: float) -> float:
    if math.isnan(x):
        return float("nan")
    if math.isinf(x):
        return x
    if x > 65504.0:
        return float("inf")
    if x < -65504.0:
        return float("-inf")
    return float(struct.unpack("<e", struct.pack("<e", float(x)))[0])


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


def _f16_add_py(a_u16: int, b_u16: int) -> float:
    s = _u16_to_f16_py(a_u16) + _u16_to_f16_py(b_u16)
    return float(struct.unpack("<e", struct.pack("<e", s))[0])


def marlin_unpack_int4x2_to_f16x2_py(shifted_w: int) -> Tuple[float, float]:
    """Bit-exact Python mirror of CUDA `unpack_int4x2_to_f16x2` (`lop3 0xEA` + FP16 `-1032.0h`)."""
    m = ((shifted_w & 0xFFFFFFFF) & 0x000F000F) | 0x64006400
    lo_u16 = m & 0xFFFF
    hi_u16 = (m >> 16) & 0xFFFF
    bias_u16 = 0xE408  # -1032.0h
    return _f16_add_py(lo_u16, bias_u16), _f16_add_py(hi_u16, bias_u16)


def fast_exp2_neg_alu_py(x: float) -> float:
    """Bit-accurate IEEE-754 FP32 Python mirror of CUDA `fast_exp2_neg_alu`."""
    def _f32(v: float) -> float:
        return float(struct.unpack("<f", struct.pack("<f", float(v)))[0])

    def _f2u(v: float) -> int:
        return int(struct.unpack("<I", struct.pack("<f", float(v)))[0])

    def _u2f(u: int) -> float:
        return float(struct.unpack("<f", struct.pack("<I", u & 0xFFFFFFFF))[0])

    xf = float("nan") if math.isnan(x) else _f32(x)
    # IEEE-754 / PTX max.f32 returns the non-NaN operand (-120.0f) when x is NaN
    xc = _f32(-120.0) if math.isnan(xf) else (xf if xf >= -120.0 else _f32(-120.0))
    t = _f32(xc + _f32(12582912.0))       # add.rn.f32 xc, 0f4b400000
    nf = _f32(t + _f32(-12582912.0))      # add.rn.f32 t,  0fcb400000
    f = _f32(xc - nf)
    # 24-bit x 24-bit product is exact in IEEE-754 binary64, so rounding once to binary32 mirrors fmaf
    p = _f32(_f32(0.05550411) * f + _f32(0.24022651))
    p = _f32(p * f + _f32(0.69314718))
    p = _f32(p * f + _f32(1.0))
    bits = (_f2u(p) + ((_f2u(t) << 23) & 0xFFFFFFFF)) & 0xFFFFFFFF
    return _u2f(bits)


def lse_ex2_f16_py(d_f32: float, approx_rel_err: float = 0.0) -> float:
    """IEEE-754 FP16 mirror of a single lane of `lse_ex2_approx_f16x2(__hmax2(__float22half2_rn(d), -32.0h))`.

    PTX `ex2.approx.f16x2` supports FP16 subnormals and guarantees relative error <= 2^-9.9;
    passing `approx_rel_err` (e.g., +/- 2**-9.9) stress-tests the worst-case hardware spec.
    """
    h = _f32_to_f16_py(d_f32)
    # PTX max.f16x2 follows IEEE-754 maxNum: max(NaN, -32.0h) == -32.0h, max(-Inf, -32.0h) == -32.0h.
    hc = -32.0 if (math.isnan(h) or h < -32.0) else h
    y = (2.0 ** hc) * (1.0 + float(approx_rel_err))
    return _f32_to_f16_py(y)


def pack_d32_int4_token_py(vals: Sequence[float], static_k_scale: float = 0.0) -> Tuple[list[int], float]:
    """Exact Python mirror of `pack_d32_int4_k_kernel` for a single 32-dim token."""
    if len(vals) != 32:
        raise ValueError(f"Expected 32 values, got {len(vals)}")
    sc = float(static_k_scale)
    if sc <= 0.0:
        amax = max(abs(float(v)) for v in vals)
        sc = max(amax / 7.0, 1e-8)
    # Round-to-nearest-even matches CUDA `__float2int_rn`
    q = [max(-8, min(7, int(round(float(v) / sc)))) + 8 for v in vals]
    words: list[int] = []
    for t in range(4):
        c0 = q[t * 4 + 0]
        c1 = q[t * 4 + 1]
        c2 = q[t * 4 + 2]
        c3 = q[t * 4 + 3]
        c4 = q[16 + t * 4 + 0]
        c5 = q[16 + t * 4 + 1]
        c6 = q[16 + t * 4 + 2]
        c7 = q[16 + t * 4 + 3]
        packed = (
            (c0 << 0)
            | (c2 << 4)
            | (c4 << 8)
            | (c6 << 12)
            | (c1 << 16)
            | (c3 << 20)
            | (c5 << 24)
            | (c7 << 28)
        )
        words.append(packed)
    return words, sc


def unpack_d32_int4_token_py(words4: Sequence[int]) -> list[float]:
    """Exact Python mirror of `unpack_int4_pair_to_f16_slices` mapping 4 packed words -> 32 floats."""
    if len(words4) != 4:
        raise ValueError(f"Expected 4 uint32 words, got {len(words4)}")
    out = [0.0] * 32
    for t in range(4):
        w = int(words4[t]) & 0xFFFFFFFF
        # Slice 0: {4t+0, 4t+1} and {16+4t+0, 16+4t+1}
        v0, v1 = marlin_unpack_int4x2_to_f16x2_py(w)
        v4, v5 = marlin_unpack_int4x2_to_f16x2_py(w >> 8)
        # Slice 1: {4t+2, 4t+3} and {16+4t+2, 16+4t+3}
        v2, v3 = marlin_unpack_int4x2_to_f16x2_py(w >> 4)
        v6, v7 = marlin_unpack_int4x2_to_f16x2_py(w >> 12)
        out[4 * t + 0] = v0
        out[4 * t + 1] = v1
        out[4 * t + 2] = v2
        out[4 * t + 3] = v3
        out[16 + 4 * t + 0] = v4
        out[16 + 4 * t + 1] = v5
        out[16 + 4 * t + 2] = v6
        out[16 + 4 * t + 3] = v7
    return out


def ref_d32_k_norm_rope_int4_scatter_py(
    k_raw: Sequence[float],
    k_norm_w: Sequence[float],
    k_norm_b: Optional[Sequence[float]],
    *,
    k_rms_norm: bool = False,
    pos: int = 0,
    rope_cos: Optional[Sequence[Sequence[float]]] = None,
    rope_sin: Optional[Sequence[Sequence[float]]] = None,
    rope_dim: int = 0,
    static_k_scale: float = 0.0,
) -> Tuple[list[int], float, list[float]]:
    """Pure-Python bit-exact mirror of `d32_k_norm_rope_int4_scatter_kernel` for one D=32 token.

    Returns `(words4_u32, scale, k_after_norm_rope_bf16_f32)`.
    """
    if len(k_raw) != 32 or len(k_norm_w) != 32:
        raise ValueError("Expected 32-dim k_raw and k_norm_w")
    raw = [_f32_to_bf16_f32_py(float(v)) for v in k_raw]
    kw = [float(v) for v in k_norm_w]
    if k_rms_norm:
        sq = sum(v * v for v in raw) / 32.0
        inv = 1.0 / math.sqrt(sq + 1e-6)
        k_val = [_f32_to_bf16_f32_py(raw[d] * inv * kw[d]) for d in range(32)]
    else:
        mean = sum(raw) / 32.0
        diff = [raw[d] - mean for d in range(32)]
        sq = sum(v * v for v in diff) / 32.0
        inv = 1.0 / math.sqrt(sq + 1e-6)
        kb = [float(k_norm_b[d]) for d in range(32)] if k_norm_b is not None else [0.0] * 32
        k_val = [_f32_to_bf16_f32_py(diff[d] * inv * kw[d] + kb[d]) for d in range(32)]

    rope_half = int(rope_dim) // 2
    if rope_half > 0:
        if rope_cos is None or rope_sin is None or len(rope_cos) == 0:
            raise ValueError("rope_cos and rope_sin required when rope_dim > 0")
        pos_safe = max(0, min(int(pos), len(rope_cos) - 1))
        cos_row = rope_cos[pos_safe]
        sin_row = rope_sin[pos_safe]
        k_rot = list(k_val)
        for j in range(rope_half):
            ka = k_val[j]
            kb_v = k_val[j + rope_half]
            c = float(cos_row[j])
            s = float(sin_row[j])
            k_rot[j] = _f32_to_bf16_f32_py(ka * c - kb_v * s)
            k_rot[j + rope_half] = _f32_to_bf16_f32_py(kb_v * c + ka * s)
        k_val = k_rot

    words, sc = pack_d32_int4_token_py(k_val, static_k_scale=static_k_scale)
    return words, sc, k_val


def ref_d32_score_py(
    iq: Sequence[Sequence[Sequence[Sequence[float]]]],  # [BS][Q][R][32]
    iw: Sequence[Sequence[Sequence[float]]],            # [BS][Q][R]
    k_seq: Sequence[Sequence[Sequence[float]]],         # [BS][S][32]
    total_lens: Sequence[int],
    sink_tokens: int,
    local_window: int,
    subpage_g: int = 0,
    q_mul: float = 1.0,
    use_f16_acc: bool = False,
    act_lse: bool = False,
) -> list[list[float]]:
    """Pure-Python reference for D=32 full-token (`subpage_g=0`) and chunk (`16`/`64`) scores.

    Supports both ReLU (`sum_r ReLU(dot_r) * w_r`, `act_lse=False`) and exact LSE
    (`logsumexp_{r=0..R-1}(dot_r * w_r)`, `act_lse=True`). When `use_f16_acc=True`,
    mirrors the `HMMA.16816.F16` 2-slice FP16 dot accumulation (and warp-0 `w_scale`
    normalization for ReLU; full FP32 `w * LOG2E` for LSE).
    """
    if subpage_g not in (0, 16, 64):
        raise ValueError(f"Unsupported subpage_g={subpage_g}; expected 0, 16, or 64")
    bs = len(iq)
    results: list[list[float]] = []
    q_sign = -1.0 if float(q_mul) < 0.0 else 1.0
    w_mul = abs(float(q_mul))

    for b in range(bs):
        q_per_req = len(iq[b])
        r_heads = len(iq[b][0])
        s = len(k_seq[b])
        tl = int(total_lens[b])
        first_q_pos = tl - q_per_req
        local_thresh = first_q_pos - local_window

        if use_f16_acc:
            w_eff = [[float(iw[b][qi][ri]) * w_mul for ri in range(r_heads)] for qi in range(q_per_req)]
            if act_lse:
                w_scale = 1.0
                w_h = w_eff
            else:
                wm = max((abs(w) for row in w_eff for w in row), default=0.0)
                w_scale = wm if wm > 0.0 else 1.0
                w_h = [
                    [_f32_to_f16_py(w / wm) if wm > 0.0 else 0.0 for w in row]
                    for row in w_eff
                ]
            q_h = [
                [[_f32_to_f16_py(float(iq[b][qi][ri][d]) * q_sign) for d in range(32)] for ri in range(r_heads)]
                for qi in range(q_per_req)
            ]
        else:
            w_scale = 1.0
            w_h = []
            q_h = []

        tok_scores = [float("-inf")] * s
        for pos in range(min(tl, s)):
            best = float("-inf")
            kv = k_seq[b][pos]
            for qi in range(q_per_req):
                if pos > first_q_pos + qi:
                    continue
                if act_lse:
                    scaled_vals: list[float] = []
                    for ri in range(r_heads):
                        if use_f16_acc:
                            qv = q_h[qi][ri]
                            s0 = _f32_to_f16_py(
                                sum(qv[d] * _f32_to_f16_py(float(kv[d])) for d in range(0, 32, 4))
                                + sum(qv[d + 1] * _f32_to_f16_py(float(kv[d + 1])) for d in range(0, 32, 4))
                            )
                            s1 = _f32_to_f16_py(
                                sum(qv[d + 2] * _f32_to_f16_py(float(kv[d + 2])) for d in range(0, 32, 4))
                                + sum(qv[d + 3] * _f32_to_f16_py(float(kv[d + 3])) for d in range(0, 32, 4))
                            )
                            dot = _f32_to_f16_py(s0 + s1)
                            scaled_vals.append(dot * w_h[qi][ri])
                        else:
                            qv = iq[b][qi][ri]
                            dot = sum(float(qv[d]) * float(kv[d]) for d in range(32)) * float(q_mul)
                            scaled_vals.append(dot * float(iw[b][qi][ri]))
                    m = max(scaled_vals)
                    acc = m + math.log(sum(math.exp(v - m) for v in scaled_vals)) if math.isfinite(m) else m
                else:
                    acc = 0.0
                    for ri in range(r_heads):
                        if use_f16_acc:
                            qv = q_h[qi][ri]
                            # 2-slice 16-dim HMMA.16816.F16 accumulate (slice 0 then slice 1)
                            s0 = _f32_to_f16_py(
                                sum(qv[d] * _f32_to_f16_py(float(kv[d])) for d in range(0, 32, 4))
                                + sum(qv[d + 1] * _f32_to_f16_py(float(kv[d + 1])) for d in range(0, 32, 4))
                            )
                            s1 = _f32_to_f16_py(
                                sum(qv[d + 2] * _f32_to_f16_py(float(kv[d + 2])) for d in range(0, 32, 4))
                                + sum(qv[d + 3] * _f32_to_f16_py(float(kv[d + 3])) for d in range(0, 32, 4))
                            )
                            dot = _f32_to_f16_py(s0 + s1)
                            relu_d = dot if dot > 0.0 else 0.0
                            acc = _f32_to_f16_py(acc + _f32_to_f16_py(relu_d * w_h[qi][ri]))
                        else:
                            qv = iq[b][qi][ri]
                            dot = sum(float(qv[d]) * float(kv[d]) for d in range(32)) * float(q_mul)
                            if dot > 0.0:
                                acc += dot * float(iw[b][qi][ri])
                if acc > best:
                    best = acc
            tok_scores[pos] = best * w_scale

        if subpage_g == 0:
            row = []
            for pos in range(s):
                if pos >= tl:
                    row.append(float("-inf"))
                elif pos < sink_tokens or pos > local_thresh:
                    row.append(SUBPAGE_SENTINEL)
                else:
                    row.append(tok_scores[pos])
            results.append(row)
        else:
            n_chunks = compute_d32_chunk_stride(s, subpage_g)
            row = []
            for c in range(n_chunks):
                c_start = c * subpage_g
                if c_start >= tl:
                    row.append(float("-inf"))
                    continue
                c_end = min(c_start + subpage_g, tl)
                c_last = c_end - 1
                if c_start < sink_tokens or c_last > local_thresh:
                    row.append(SUBPAGE_SENTINEL)
                else:
                    row.append(max(tok_scores[c_start:c_end]))
            results.append(row)
    return results


def ref_d32_dual_chunk_max_py(
    full_scores: Sequence[Sequence[float]],
    dual_chunk_g: int = 16,
) -> Tuple[list[list[float]], list[list[float]]]:
    """Pure-Python bit-exact mirror of dual-output `(sc_bf16_as_f32, chunk_max_f32)` in `subpage_g=0` mode."""
    if dual_chunk_g not in (16, 64):
        raise ValueError(f"Unsupported dual_chunk_g={dual_chunk_g}; expected 16 or 64")
    bf16_rows: list[list[float]] = []
    chunk_rows: list[list[float]] = []
    for row in full_scores:
        bf_row = [_f32_to_bf16_f32_py(v) for v in row]
        bf16_rows.append(bf_row)
        s = len(bf_row)
        n_chunks = compute_d32_chunk_stride(s, dual_chunk_g)
        c_row: list[float] = []
        for c in range(n_chunks):
            c_start = c * dual_chunk_g
            c_end = min(c_start + dual_chunk_g, s)
            c_row.append(max(bf_row[c_start:c_end]) if c_start < c_end else float("-inf"))
        chunk_rows.append(c_row)
    return bf16_rows, chunk_rows
