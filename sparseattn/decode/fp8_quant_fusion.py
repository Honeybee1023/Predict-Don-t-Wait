"""Fused Producer + Group-128 Block-FP8 Activation Quantization Kernels for Hopper DeepGEMM.

Eliminates standalone `per_token_group_quant_flat_kernel` launches (~240/256 calls/step,
~1.4-1.8ms/step in Qwen3.8-27B Block-FP8 decode) by fusing exact group-128 FP8 quantization
directly into the three producer epilogues:
  1. `fused_silu_mul_group128_fp8`:         MLP `SiluAndMul` -> `down_proj` (64 calls/step)
  2. `fused_rms_norm_gated_group128_fp8`:   GDN `RMSNormGated(dim=128)` -> `out_proj` (48 calls/step)
  3. `fused_add_rmsnorm_group128_fp8`:      `Add + GemmaRMSNorm` -> `qkv/gate_up/in_proj_qkvz` (128 calls/step)

All three kernels produce Hopper DeepGEMM TMA-aligned outputs:
  - `q_fp8`:   [M_pad, K] contiguous `torch.float8_e4m3fn` (`M_pad = ceil(M / 4) * 4`)
  - `x_scale`: [M_pad, K // 128] `torch.float32` column-major (`stride == (1, M_pad)`)
matching `sglang_per_token_group_quant_fp8(..., column_major_scales=True, scale_tma_aligned=True)`.
"""

from __future__ import annotations

import ctypes
import fcntl
import logging
import os
from functools import lru_cache
from pathlib import Path
from typing import Optional, Tuple, Union

import torch
import triton
import triton.language as tl

from sparseattn.decode._cuda_jit import build_and_load_cuda_file

logger = logging.getLogger(__name__)

_FP8_E4M3_MAX: float = 448.0
_FP8_NORM_CUDA_LIB: Optional[ctypes.CDLL] = None
_FP8_NORM_CUDA_TRIED = False


def _use_bf16_round() -> bool:
    return os.environ.get("SGLANG_FASTPATH_FP8_BF16_ROUND", "1").strip() == "1"


def _configure_fp8_norm_lib_signatures(lib: ctypes.CDLL) -> ctypes.CDLL:
    lib.launch_fused_gemma_add_rmsnorm_group128_fp8.argtypes = [
        ctypes.c_void_p,  # x_ptr
        ctypes.c_void_p,  # res_ptr
        ctypes.c_void_p,  # w_ptr
        ctypes.c_void_p,  # q_out_ptr
        ctypes.c_void_p,  # s_col_ptr
        ctypes.c_void_p,  # bf16_out_ptr
        ctypes.c_int,     # m
        ctypes.c_int,     # m_pad
        ctypes.c_int,     # h
        ctypes.c_float,   # eps
        ctypes.c_int,     # has_residual
        ctypes.c_int,     # write_bf16
        ctypes.c_int,     # add_one
        ctypes.c_int,     # use_approx_rsqrt
        ctypes.c_int,     # FlashInfer CuTe 5120 reduction
        ctypes.c_void_p,  # cudaStream_t
    ]
    lib.launch_fused_gemma_add_rmsnorm_group128_fp8.restype = ctypes.c_int
    return lib


def _get_fp8_norm_cuda_lib() -> Optional[ctypes.CDLL]:
    """Compile (once, file-locked, NO --use_fast_math) and load `fp8_norm_cuda.cu`.

    Delegates to `sparseattn.decode._cuda_jit.build_and_load_cuda_file`, which serializes
    compilation with `fcntl.flock(lf.fileno(), fcntl.LOCK_EX)`, builds into a PID-unique
    `.tmp.so`, and commits atomically via `os.replace(tmp_so, so_path)`.
    """
    global _FP8_NORM_CUDA_LIB, _FP8_NORM_CUDA_TRIED
    if _FP8_NORM_CUDA_TRIED:
        return _FP8_NORM_CUDA_LIB
    _FP8_NORM_CUDA_TRIED = True
    src = Path(__file__).with_name("fp8_norm_cuda.cu")
    if not src.exists():
        logger.warning("[fp8_quant_fusion] %s not found; using Triton norm fallback", src)
        return None
    try:
        cap = torch.cuda.get_device_capability() if torch.cuda.is_available() else (9, 0)
        arch = "sm_90a" if cap == (9, 0) else f"sm_{cap[0]}{cap[1]}"
        cache_dir = Path(os.environ.get("FP8_NORM_CUDA_CACHE_DIR", "/tmp/fp8_norm_cuda_cache"))
        lib, _ = build_and_load_cuda_file(
            f"fp8_norm_{arch}",
            src,
            build_dir=cache_dir,
            extra_nvcc_flags=(),
            arch=arch,
            allow_fast_math=False,
            configure_fn=_configure_fp8_norm_lib_signatures,
        )
        _FP8_NORM_CUDA_LIB = lib
        logger.info("[fp8_quant_fusion] loaded native CUDA kernel from %s", cache_dir)
    except Exception as exc:
        logger.warning("[fp8_quant_fusion] failed to build/load fp8_norm_cuda.cu (%s); using Triton", exc)
        _FP8_NORM_CUDA_LIB = None
    return _FP8_NORM_CUDA_LIB


@triton.jit
def _fused_silu_mul_group128_fp8_kernel(
    X_PTR,          # [M, 2 * I] bf16 contiguous (gate | up)
    Q_OUT_PTR,      # [M_PAD, I] fp8e4m3 contiguous
    S_OUT_PTR,      # [I // 128, M_PAD] fp32 contiguous (col-major for [M_PAD, I // 128])
    M,
    M_PAD,
    I_DIM,
    STRIDE_XM,
    NUM_GROUPS: tl.constexpr,
    BLOCK_G: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    BF16_ROUND: tl.constexpr,
):
    """One program per (row, BLOCK_G groups): cuts CTA count 8x for Hopper occupancy."""
    pid = tl.program_id(0)
    g_tiles = tl.cdiv(NUM_GROUPS, BLOCK_G)
    row = pid // g_tiles
    gt = pid % g_tiles

    offs_g = gt * BLOCK_G + tl.arange(0, BLOCK_G)
    offs_k = tl.arange(0, GROUP_SIZE)
    mask_g = offs_g < NUM_GROUPS
    col = offs_g[:, None] * GROUP_SIZE + offs_k[None, :]
    out_row = row.to(tl.int64) * I_DIM

    if row >= M:
        tl.store(
            Q_OUT_PTR + out_row + col,
            tl.zeros((BLOCK_G, GROUP_SIZE), dtype=tl.float8e4nv),
            mask=mask_g[:, None],
        )
        tl.store(
            S_OUT_PTR + offs_g.to(tl.int64) * M_PAD + row,
            tl.full((BLOCK_G,), 1.0, dtype=tl.float32),
            mask=mask_g,
        )
        return

    base = row.to(tl.int64) * STRIDE_XM + col
    gate = tl.load(X_PTR + base, mask=mask_g[:, None], other=0.0).to(tl.float32)
    up = tl.load(X_PTR + base + I_DIM, mask=mask_g[:, None], other=0.0).to(tl.float32)
    # Exact FP32 SiLU(gate) * up matching SGLang silu_and_mul -> sgl_per_token_group_quant_fp8 (0-bit diff!)
    y = (gate * tl.sigmoid(gate)) * up
    if BF16_ROUND:
        y = y.to(tl.bfloat16).to(tl.float32)

    amax = tl.maximum(tl.max(tl.abs(y), axis=1), 1.0e-10)
    scale = amax / 448.0
    inv_scale = 448.0 / amax
    q = tl.clamp(y * inv_scale[:, None], -448.0, 448.0).to(tl.float8e4nv)

    tl.store(Q_OUT_PTR + out_row + col, q, mask=mask_g[:, None])
    tl.store(S_OUT_PTR + offs_g.to(tl.int64) * M_PAD + row, scale, mask=mask_g)


@triton.jit
def _fused_sigmoid_mul_group128_fp8_kernel(
    X_PTR,          # [M, D] bf16 contiguous (attn_output)
    G_PTR,          # [M, D] or strided [M, H, HD] bf16 (gate)
    Q_OUT_PTR,      # [M_PAD, D] fp8e4m3 contiguous
    S_OUT_PTR,      # [D // 128, M_PAD] fp32 contiguous (col-major for [M_PAD, D // 128])
    M,
    M_PAD,
    D_DIM,
    STRIDE_XM,
    STRIDE_GM,
    STRIDE_GH,
    HEAD_DIM: tl.constexpr,
    NUM_GROUPS: tl.constexpr,
    BLOCK_G: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    BF16_ROUND: tl.constexpr,
):
    """Fused Full-Attn sigmoid(gate) * attn_output + group-128 TMA-aligned FP8 quant (16 calls/step)."""
    pid = tl.program_id(0)
    g_tiles = tl.cdiv(NUM_GROUPS, BLOCK_G)
    row = pid // g_tiles
    gt = pid % g_tiles

    offs_g = gt * BLOCK_G + tl.arange(0, BLOCK_G)
    offs_k = tl.arange(0, GROUP_SIZE)
    mask_g = offs_g < NUM_GROUPS
    col = offs_g[:, None] * GROUP_SIZE + offs_k[None, :]
    row64 = row.to(tl.int64)
    out_row = row64 * D_DIM

    if row >= M:
        tl.store(
            Q_OUT_PTR + out_row + col,
            tl.zeros((BLOCK_G, GROUP_SIZE), dtype=tl.float8e4nv),
            mask=mask_g[:, None],
        )
        tl.store(
            S_OUT_PTR + offs_g.to(tl.int64) * M_PAD + row,
            tl.full((BLOCK_G,), 1.0, dtype=tl.float32),
            mask=mask_g,
        )
        return

    x = tl.load(X_PTR + row64 * STRIDE_XM + col, mask=mask_g[:, None], other=0.0).to(tl.float32)
    h_idx = col // HEAD_DIM
    d_idx = col % HEAD_DIM
    g = tl.load(
        G_PTR + row64 * STRIDE_GM + h_idx.to(tl.int64) * STRIDE_GH + d_idx,
        mask=mask_g[:, None],
        other=0.0,
    ).to(tl.float32)
    y = x * tl.sigmoid(g)
    if BF16_ROUND:
        y = y.to(tl.bfloat16).to(tl.float32)

    amax = tl.maximum(tl.max(tl.abs(y), axis=1), 1.0e-10)
    scale = amax / 448.0
    inv_scale = 448.0 / amax
    q = tl.clamp(y * inv_scale[:, None], -448.0, 448.0).to(tl.float8e4nv)

    tl.store(Q_OUT_PTR + out_row + col, q, mask=mask_g[:, None])
    tl.store(S_OUT_PTR + offs_g.to(tl.int64) * M_PAD + row, scale, mask=mask_g)


@triton.jit
def _fused_rms_norm_gated_group128_fp8_kernel(
    X_PTR,          # [M, H_LOCAL, 128] bf16/fp32 (arbitrary outer strides)
    Z_PTR,          # [M, H_LOCAL, 128] bf16 (arbitrary outer strides, e.g. zero-copy qkvz slice!)
    W_PTR,          # [128] bf16/fp32 (RMSNormGated weight)
    Q_OUT_PTR,      # [M_PAD, H_LOCAL * 128] fp8e4m3 contiguous
    S_OUT_PTR,      # [H_LOCAL, M_PAD] fp32 contiguous (col-major for [M_PAD, H_LOCAL])
    M,
    M_PAD,
    STRIDE_XM,
    STRIDE_XH,
    STRIDE_ZM,
    STRIDE_ZH,
    EPS,
    H_LOCAL: tl.constexpr,
    BLOCK_H: tl.constexpr,
    GROUP_SIZE: tl.constexpr,   # 128 == head_v_dim
    BF16_ROUND: tl.constexpr,
):
    """One program per (row, BLOCK_H heads): GDN head_v_dim=128 == FP8 group_size=128! Zero extra pass or z copy."""
    pid = tl.program_id(0)
    h_tiles = tl.cdiv(H_LOCAL, BLOCK_H)
    row = pid // h_tiles
    ht = pid % h_tiles

    offs_h = ht * BLOCK_H + tl.arange(0, BLOCK_H)
    offs_k = tl.arange(0, GROUP_SIZE)
    mask_h = offs_h < H_LOCAL
    out_col = offs_h[:, None] * GROUP_SIZE + offs_k[None, :]
    row64 = row.to(tl.int64)

    if row >= M:
        tl.store(
            Q_OUT_PTR + row64 * (H_LOCAL * GROUP_SIZE) + out_col,
            tl.zeros((BLOCK_H, GROUP_SIZE), dtype=tl.float8e4nv),
            mask=mask_h[:, None],
        )
        tl.store(
            S_OUT_PTR + offs_h.to(tl.int64) * M_PAD + row,
            tl.full((BLOCK_H,), 1.0, dtype=tl.float32),
            mask=mask_h,
        )
        return

    x = tl.load(
        X_PTR + row64 * STRIDE_XM + offs_h[:, None].to(tl.int64) * STRIDE_XH + offs_k[None, :],
        mask=mask_h[:, None],
        other=0.0,
    ).to(tl.float32)
    z = tl.load(
        Z_PTR + row64 * STRIDE_ZM + offs_h[:, None].to(tl.int64) * STRIDE_ZH + offs_k[None, :],
        mask=mask_h[:, None],
        other=0.0,
    ).to(tl.float32)
    w = tl.load(W_PTR + offs_k).to(tl.float32)[None, :]

    var = tl.sum(x * x, axis=1) * (1.0 / GROUP_SIZE)
    rstd = tl.math.rsqrt(var + EPS)[:, None]
    # norm_before_gate=True: (x * rstd * w) * silu(z), 0-bit diff vs SGLang RMSNormGated + quant!
    y = (x * rstd * w) * (z * tl.sigmoid(z))
    if BF16_ROUND:
        y = y.to(tl.bfloat16).to(tl.float32)

    amax = tl.maximum(tl.max(tl.abs(y), axis=1), 1.0e-10)
    scale = amax / 448.0
    inv_scale = 448.0 / amax
    q = tl.clamp(y * inv_scale[:, None], -448.0, 448.0).to(tl.float8e4nv)

    tl.store(Q_OUT_PTR + row64 * (H_LOCAL * GROUP_SIZE) + out_col, q, mask=mask_h[:, None])
    tl.store(S_OUT_PTR + offs_h.to(tl.int64) * M_PAD + row, scale, mask=mask_h)


@triton.jit
def _fused_add_rmsnorm_group128_fp8_kernel(
    X_PTR,          # [M, H] bf16 contiguous (hidden_states after AllReduce)
    RES_PTR,        # [M, H] bf16 contiguous (residual, updated IN-PLACE!)
    W_PTR,          # [H] bf16/fp32 (raw GemmaRMSNorm.weight when ADD_ONE_TO_W=True)
    Q_OUT_PTR,      # [M_PAD, H] fp8e4m3 contiguous
    S_OUT_PTR,      # [H // 128, M_PAD] fp32 contiguous (col-major)
    BF16_OUT_PTR,   # [M, H] bf16 contiguous (written iff WRITE_BF16 == True)
    M,
    M_PAD,
    EPS,
    H: tl.constexpr,            # 5120 for Qwen3.8-27B
    NUM_GROUPS: tl.constexpr,   # 40 for H=5120
    G_PAD: tl.constexpr,        # 64 (next_power_of_2(NUM_GROUPS))
    GROUP_SIZE: tl.constexpr,   # 128
    WRITE_BF16: tl.constexpr,
    HAS_RESIDUAL: tl.constexpr,
    BF16_ROUND: tl.constexpr,
    ADD_ONE_TO_W: tl.constexpr,
):
    """Single-pass register-resident Add + GemmaRMSNorm + group-128 FP8 quant (zero 2nd HBM read).

    Matches `sgl_kernel.gemma_fused_add_rmsnorm` + `sglang_per_token_group_quant_fp8` to 0.9999985+ bit parity:
    keeps `hv = xv + rv` in FP32 for `sum_sq` and `(hv * rstd) * (wv + 1.0)`, adding `+ 1.0` in FP32.
    """
    row = tl.program_id(0)
    offs_g = tl.arange(0, G_PAD)
    offs_k = tl.arange(0, GROUP_SIZE)
    mask_g = offs_g < NUM_GROUPS
    col = offs_g[:, None] * GROUP_SIZE + offs_k[None, :]
    row_base = row.to(tl.int64) * H

    if row >= M:
        z_fp8 = tl.zeros((G_PAD, GROUP_SIZE), dtype=tl.float8e4nv)
        tl.store(Q_OUT_PTR + row_base + col, z_fp8, mask=mask_g[:, None])
        tl.store(S_OUT_PTR + offs_g.to(tl.int64) * M_PAD + row, tl.full((G_PAD,), 1.0, dtype=tl.float32), mask=mask_g)
        return

    xv = tl.load(X_PTR + row_base + col, mask=mask_g[:, None], other=0.0).to(tl.float32)
    if HAS_RESIDUAL:
        rv = tl.load(RES_PTR + row_base + col, mask=mask_g[:, None], other=0.0).to(tl.float32)
        hv = xv + rv
        tl.store(RES_PTR + row_base + col, hv.to(tl.bfloat16), mask=mask_g[:, None])
    else:
        hv = xv

    sum_sq = tl.sum(hv * hv)
    rstd = tl.math.rsqrt(sum_sq * (1.0 / H) + EPS)

    wv = tl.load(W_PTR + col, mask=mask_g[:, None], other=0.0).to(tl.float32)
    if ADD_ONE_TO_W:
        wv = wv + 1.0
    yv = (hv * rstd) * wv
    if WRITE_BF16:
        tl.store(BF16_OUT_PTR + row_base + col, yv.to(tl.bfloat16), mask=mask_g[:, None])
    if BF16_ROUND:
        yv = yv.to(tl.bfloat16).to(tl.float32)

    amax = tl.maximum(tl.max(tl.abs(yv), axis=1), 1.0e-10)
    scale = amax / 448.0
    inv_scale = 448.0 / amax
    q = tl.clamp(yv * inv_scale[:, None], -448.0, 448.0).to(tl.float8e4nv)

    tl.store(Q_OUT_PTR + row_base + col, q, mask=mask_g[:, None])
    tl.store(S_OUT_PTR + offs_g.to(tl.int64) * M_PAD + row, scale, mask=mask_g)


def fused_silu_mul_group128_fp8(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fused SiluAndMul + group-128 TMA-aligned FP8 quant for DeepGEMM."""
    assert x.ndim == 2 and x.shape[1] % 256 == 0, f"Expected [M, 2*I] with I%128==0, got {tuple(x.shape)}"
    if x.stride(-1) != 1:
        x = x.contiguous()
    m, two_i = x.shape
    i_dim = two_i // 2
    m_pad = ((m + 3) // 4) * 4
    num_groups = i_dim // 128
    block_g = 8 if num_groups >= 8 else triton.next_power_of_2(num_groups)
    g_tiles = (num_groups + block_g - 1) // block_g

    q_out = torch.empty((m_pad, i_dim), dtype=torch.float8_e4m3fn, device=x.device)
    s_col = torch.empty((num_groups, m_pad), dtype=torch.float32, device=x.device)
    _fused_silu_mul_group128_fp8_kernel[(m_pad * g_tiles,)](
        x,
        q_out,
        s_col,
        m,
        m_pad,
        i_dim,
        x.stride(0),
        NUM_GROUPS=num_groups,
        BLOCK_G=block_g,
        GROUP_SIZE=128,
        BF16_ROUND=_use_bf16_round(),
        num_warps=4,
    )
    return q_out[:m], s_col.t()[:m]


def fused_sigmoid_mul_group128_fp8(
    attn_output: torch.Tensor,
    gate: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fused Full-Attn sigmoid(gate) * attn_output + group-128 TMA-aligned FP8 quant for DeepGEMM."""
    assert attn_output.ndim == 2 and attn_output.shape[1] % 128 == 0
    if attn_output.stride(-1) != 1:
        attn_output = attn_output.contiguous()
    m, d_dim = attn_output.shape
    if gate.ndim == 3:
        assert gate.shape[0] == m and gate.shape[1] * gate.shape[2] == d_dim
        head_dim = gate.shape[2]
        stride_gm = gate.stride(0)
        stride_gh = gate.stride(1)
        assert gate.stride(2) == 1
    else:
        assert gate.shape == attn_output.shape and gate.stride(-1) == 1
        head_dim = d_dim
        stride_gm = gate.stride(0)
        stride_gh = d_dim

    m_pad = ((m + 3) // 4) * 4
    num_groups = d_dim // 128
    block_g = 8 if num_groups >= 8 else triton.next_power_of_2(num_groups)
    g_tiles = (num_groups + block_g - 1) // block_g

    q_out = torch.empty((m_pad, d_dim), dtype=torch.float8_e4m3fn, device=attn_output.device)
    s_col = torch.empty((num_groups, m_pad), dtype=torch.float32, device=attn_output.device)
    _fused_sigmoid_mul_group128_fp8_kernel[(m_pad * g_tiles,)](
        attn_output,
        gate,
        q_out,
        s_col,
        m,
        m_pad,
        d_dim,
        attn_output.stride(0),
        stride_gm,
        stride_gh,
        HEAD_DIM=head_dim,
        NUM_GROUPS=num_groups,
        BLOCK_G=block_g,
        GROUP_SIZE=128,
        BF16_ROUND=_use_bf16_round(),
        num_warps=4,
    )
    return q_out[:m], s_col.t()[:m]


def fused_rms_norm_gated_group128_fp8(
    x: torch.Tensor,
    z: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fused GDN RMSNormGated(dim=128) + group-128 TMA-aligned FP8 quant for DeepGEMM (zero-copy strided z)."""
    if x.ndim == 2:
        m = x.shape[0]
        h_local = x.shape[1] // 128
        x3 = x.view(m, h_local, 128)
        z3 = z.view(m, h_local, 128)
    else:
        m, h_local, d = x.shape
        assert d == 128
        x3 = x
        z3 = z
    if z3.shape != x3.shape or weight.numel() != 128 or x.device != z.device or x.device != weight.device:
        raise ValueError("GDN gated norm requires paired activations and 128 weights on the same device")
    assert x3.stride(2) == 1 and z3.stride(2) == 1, "Last dim (128) must be contiguous"
    m_pad = ((m + 3) // 4) * 4
    block_h = 4 if h_local >= 4 else triton.next_power_of_2(h_local)
    h_tiles = (h_local + block_h - 1) // block_h

    q_out = torch.empty((m_pad, h_local * 128), dtype=torch.float8_e4m3fn, device=x.device)
    s_col = torch.empty((h_local, m_pad), dtype=torch.float32, device=x.device)
    if (
        x.is_cuda and _use_bf16_round() and os.environ.get("SGLANG_FASTPATH_CUDA", "1").strip() == "1"
        and x3.dtype == z3.dtype == torch.bfloat16
        and weight.dtype in (torch.float32, torch.bfloat16) and weight.is_contiguous()
        and x3.stride(1) == z3.stride(1) == 128
        and all(t.stride(0) % 4 == 0 and t.data_ptr() % 8 == 0 for t in (x3, z3))
        and weight.data_ptr() % 16 == 0
    ):
        from .sglang_qwen38_fastpath import _get_fastpath_cuda_lib
        lib = _get_fastpath_cuda_lib()
        if lib is not None:
            rc = lib.launch_rms_norm_gated_v128_fp8(
                x3.data_ptr(), z3.data_ptr(), weight.data_ptr(), int(weight.dtype == torch.float32),
                q_out.data_ptr(), s_col.data_ptr(), x3.stride(0), z3.stride(0), m, h_local,
                eps, torch.cuda.current_stream(x.device).cuda_stream,
            )
            if rc == 0:
                return q_out[:m], s_col.t()[:m]
    _fused_rms_norm_gated_group128_fp8_kernel[(m_pad * h_tiles,)](
        x3,
        z3,
        weight,
        q_out,
        s_col,
        m,
        m_pad,
        x3.stride(0),
        x3.stride(1),
        z3.stride(0),
        z3.stride(1),
        eps,
        H_LOCAL=h_local,
        BLOCK_H=block_h,
        GROUP_SIZE=128,
        BF16_ROUND=_use_bf16_round(),
        num_warps=4,
    )
    return q_out[:m], s_col.t()[:m]


@lru_cache(maxsize=1)
def _probe_flashinfer_cute_gemma_norm() -> bool:
    try:
        from sgl_kernel import elementwise
        return bool(elementwise._has_flashinfer and not elementwise._flashinfer_norm._USE_CUDA_NORM)
    except (ImportError, AttributeError):
        return False


def _uses_cute_gemma_norm() -> bool:
    """Opt-in selector for the 2-warp CuTe H=5120 norm reduction (`SGLANG_FASTPATH_FP8_NORM_CUTE`).

    Default off ("0"): H200 48L CUDA-Graph benchmark measured 20-warp 161.6 us vs 2-warp 406.8 us @ M=64
    (1.77x-2.63x slower across M=4..512, +0.39 to +0.49 ms/step across 96 norm calls/step).
    """
    mode = os.environ.get("SGLANG_FASTPATH_FP8_NORM_CUTE", "0").strip().lower()
    if mode in ("", "0", "false", "no", "off"):
        return False
    if mode in ("1", "true", "yes", "on"):
        return True
    if mode == "auto":
        return _probe_flashinfer_cute_gemma_norm()
    return False


def supports_fused_norm_layout(x, residual, weight):
    if (not x.is_cuda or x.dtype != torch.bfloat16 or not x.is_contiguous()
            or weight.device != x.device or not weight.is_contiguous()
            or weight.numel() != x.shape[-1]):
        return False
    if residual is not None and (
        not isinstance(residual, torch.Tensor) or residual.device != x.device
        or residual.dtype != x.dtype or residual.shape != x.shape or not residual.is_contiguous()
    ):
        return False
    return all(t.data_ptr() % 16 == 0 for t in (x, weight, residual) if t is not None)


def fused_add_rmsnorm_group128_fp8(
    x: torch.Tensor,
    residual: Optional[torch.Tensor],
    weight: torch.Tensor,
    eps: float = 1e-6,
    return_bf16: bool = False,
    add_one_to_weight: bool = True,
) -> Union[
    Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]],
    Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]],
]:
    """Fused Residual-Add + GemmaRMSNorm + group-128 TMA-aligned FP8 quant for DeepGEMM."""
    assert x.ndim == 2 and x.shape[1] % 128 == 0
    if not supports_fused_norm_layout(x, residual, weight):
        raise ValueError("unsupported fused norm input or residual layout")
    m, h = x.shape
    m_pad = ((m + 3) // 4) * 4
    num_groups = h // 128

    x_c = x.contiguous()
    has_res = residual is not None
    res_c = residual if has_res else x_c
    q_out = torch.empty((m_pad, h), dtype=torch.float8_e4m3fn, device=x.device)
    s_col = torch.empty((num_groups, m_pad), dtype=torch.float32, device=x.device)
    bf16_out = torch.empty((m, h), dtype=torch.bfloat16, device=x.device) if return_bf16 else x_c

    use_cuda = (
        os.environ.get("SGLANG_FASTPATH_FP8_NORM_CUDA", "1").strip() == "1"
        and (h % 256 == 0)
        and (0 < h <= 8192)
        and x_c.dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
        and (not has_res or (res_c.dtype == torch.bfloat16 and res_c.is_contiguous()))
        and _use_bf16_round()
    )
    if use_cuda:
        lib = _get_fp8_norm_cuda_lib()
        if lib is not None:
            w_c = weight.contiguous()
            use_approx = 1 if os.environ.get("SGLANG_FASTPATH_FP8_NORM_APPROX_RSQRT", "1").strip() == "1" else 0
            stream = torch.cuda.current_stream(x_c.device).cuda_stream
            rc = lib.launch_fused_gemma_add_rmsnorm_group128_fp8(
                x_c.data_ptr(),
                res_c.data_ptr() if has_res else 0,
                w_c.data_ptr(),
                q_out.data_ptr(),
                s_col.data_ptr(),
                bf16_out.data_ptr() if return_bf16 else 0,
                m,
                m_pad,
                h,
                float(eps),
                1 if has_res else 0,
                1 if return_bf16 else 0,
                1 if add_one_to_weight else 0,
                use_approx,
                int(h == 5120 and _uses_cute_gemma_norm()),
                stream,
            )
            if rc == 0:
                if return_bf16:
                    return bf16_out, q_out[:m], s_col.t()[:m], (res_c if has_res else None)
                return q_out[:m], s_col.t()[:m], (res_c if has_res else None)
            logger.warning("[fp8_quant_fusion] CUDA norm kernel returned rc=%d; falling back to Triton", rc)

    g_pad = triton.next_power_of_2(num_groups)
    _fused_add_rmsnorm_group128_fp8_kernel[(m_pad,)](
        x_c,
        res_c,
        weight,
        q_out,
        s_col,
        bf16_out,
        m,
        m_pad,
        eps,
        H=h,
        NUM_GROUPS=num_groups,
        G_PAD=g_pad,
        GROUP_SIZE=128,
        WRITE_BF16=return_bf16,
        HAS_RESIDUAL=has_res,
        BF16_ROUND=_use_bf16_round(),
        ADD_ONE_TO_W=add_one_to_weight,
        num_warps=8,
    )
    if return_bf16:
        return bf16_out, q_out[:m], s_col.t()[:m], (res_c if has_res else None)
    return q_out[:m], s_col.t()[:m], (res_c if has_res else None)
