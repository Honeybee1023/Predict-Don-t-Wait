"""GDN Single-Pass Deferred Commit (Bitwise-Identical FP32 State Traffic Reduction).

Eliminates `gdn_replayssm_exact_fold_kernel` (381 us/step at c=16, ~1,140 us/step at c=48)
on 99%+ of speculative verify steps while remaining 100% compatible with:
  - lossless FP32 GDN SSM state
  - `--mamba-radix-cache-strategy extra_buffer` + overlap scheduler
  - full decode/verify CUDA graphs (zero CPU-GPU syncs!)

Mechanism:
  Upstream `--enable-linear-replayssm-spec` touches the full FP32 SSM state 3x per step:
    (1) `TARGET_VERIFY` reads `temporal[slot]` -> computes outputs -> writes tiny raw ring -> discards `b_h`
    (2) `commit_gdn_replayssm_fold_after_verify` re-reads `temporal[slot]` -> replays accepted prefix -> writes `temporal[slot]`

  With `SGLANG_GDN_DEFERRED_COMMIT=1`:
    - A tiny double-buffered second ring bank (`bank 0` = upstream ring, `bank 1` = twin allocation, ~20 MB total)
      plus per-slot `pending_accept_lens` & `pending_parity` (`[num_slots]` int32) are attached to `MambaPool`.
    - After `TARGET_VERIFY` step N:
        * For slots NOT crossing a radix track boundary (99%+): simply flip `pending_parity[slot] ^= 1` and
          record `pending_accept_lens[slot] = accept_lens[i]` (~2 us, ZERO SSM HBM reads/writes!).
        * For any slot crossing a radix track boundary (`mamba_track_indices >= 0`, <1%): fold immediately
          into `temporal[slot]` + `track_idx` on GPU (zero CPU sync!) and set `pending_accept_lens[slot] = 0`.
    - During `TARGET_VERIFY` step N+1 (inside CUDA graph):
        * Each GDN layer loads `temporal[slot]` ONCE into registers `b_h`.
        * If `pending_accept_lens[slot] > 0`, replays step N's accepted prefix from bank `pending_parity[slot]`
          in registers and stores committed `b_h` ONCE back to `temporal[slot]`.
        * Immediately verifies step N+1 drafts in registers from committed `b_h` and writes step N+1's raw ring
          to bank `1 - pending_parity[slot]` (strictly disjoint bank -> zero cross-V-head data race on shared `rawk`!).
    - Any non-verify reader (`MambaPool.copy_from`, `GDNBackend.forward_extend`, `GDNBackend.forward_decode`,
      `MambaPool.get_cpu_copy`) flushes pending slots on demand before reading `temporal`.

Total GDN SSM state HBM traffic drops from 3x -> 2x (-33.3%) with 0.0 bitwise FP32 difference!
"""

from __future__ import annotations

from contextlib import contextmanager
import ctypes
from dataclasses import dataclass
import fcntl
import hashlib
import inspect
import logging
import os
import shutil
import subprocess
from pathlib import Path
from typing import Optional

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

_INSTALLED = False
_GDN_CUDA_LIB: Optional[ctypes.CDLL] = None
_GDN_CUDA_TRIED = False
_LOGGED_FIRST_GDN_CUDA = False
_GDN_V7_LIB: Optional[ctypes.CDLL] = None
_GDN_V7_TRIED = False
_LOGGED_FIRST_GDN_V7 = False
_LOGGED_FIRST_GDN_V7_FUSED = False
_LOGGED_FIRST_TRACK_FOLD_V2 = False
_TRACK_FOLD_V2_OVERRIDE: Optional[bool] = None

# GDN Verify V7 fused RMSNormGated(128, SiLU) + Group-128 FP8 epilogue requires 1 CTA/head
# (CTA_V == 128, i.e. cfgs {0, 1, 2, 3, 6, 7}) and wins on H200 for bs * hv > 240.
_V7_FUSED_EPILOGUE_SUPPORTED_CFGS: frozenset[int] = frozenset({0, 1, 2, 3, 6, 7})
_V7_FUSED_EPILOGUE_MIN_HEADS: int = 240


@dataclass
class _V7FusedEpilogueContext:
    z: torch.Tensor
    norm_weight: torch.Tensor
    rms_eps: float = 1e-6
    o_fp8: Optional[torch.Tensor] = None
    o_scales: Optional[torch.Tensor] = None
    out_fp8_tuple: Optional[tuple[torch.Tensor, torch.Tensor]] = None


_ACTIVE_V7_FUSED_EPILOGUE_CTX: Optional[_V7FusedEpilogueContext] = None


def _is_gdn_v7_fused_epilogue_enabled() -> bool:
    """Return True iff `SGLANG_GDN_V7_FUSED_EPILOGUE=1` (default OFF)."""
    return os.environ.get("SGLANG_GDN_V7_FUSED_EPILOGUE", "0").strip() == "1"


@contextmanager
def gdn_v7_fused_epilogue_context(
    *,
    z: torch.Tensor,
    norm_weight: torch.Tensor,
    rms_eps: float = 1e-6,
    o_fp8: Optional[torch.Tensor] = None,
    o_scales: Optional[torch.Tensor] = None,
):
    """Stage `(z, norm_weight, rms_eps)` across `GDNAttnBackend` for V7 fused epilogue.

    When `SGLANG_GDN_V7_FUSED_EPILOGUE=1` and V7 fused epilogue fires inside
    `_patched_replayssm_fold_target_verify`, `ctx.out_fp8_tuple` is populated
    with `(q_fp8[:T], s_col.t()[:T])` ready for FP8 `out_proj((q_fp8, s_fp8))`.
    Otherwise `ctx.out_fp8_tuple` remains `None` and the caller uses unfused BF16.
    """
    global _ACTIVE_V7_FUSED_EPILOGUE_CTX
    prev = _ACTIVE_V7_FUSED_EPILOGUE_CTX
    ctx = _V7FusedEpilogueContext(
        z=z,
        norm_weight=norm_weight,
        rms_eps=float(rms_eps),
        o_fp8=o_fp8,
        o_scales=o_scales,
    )
    _ACTIVE_V7_FUSED_EPILOGUE_CTX = ctx
    try:
        yield ctx
    finally:
        _ACTIVE_V7_FUSED_EPILOGUE_CTX = prev


def _prepare_v7_fused_epilogue_inputs(
    *,
    N: int,
    T: int,
    HV: int,
    V: int,
    v7_cfg_id: int,
    q: torch.Tensor,
    z: Optional[torch.Tensor],
    norm_weight: Optional[torch.Tensor],
    o_fp8: Optional[torch.Tensor],
    o_scales: Optional[torch.Tensor],
    fused_epilogue: Optional[bool],
) -> Optional[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Validate and prepare `(z3, norm_weight, o_fp8_buf, o_scales_col)` for V7 fused epilogue.

    Returns `None` on any disabled flag, unsupported cfg/shape/dtype/stride/alignment,
    guaranteeing zero-risk fallback to unfused `fused_epilogue=False`.
    """
    if fused_epilogue is False:
        return None
    if fused_epilogue is None and not _is_gdn_v7_fused_epilogue_enabled():
        return None
    if (
        v7_cfg_id not in _V7_FUSED_EPILOGUE_SUPPORTED_CFGS
        or (N * HV) <= _V7_FUSED_EPILOGUE_MIN_HEADS
        or V != 128
        or T <= 0
        or z is None
        or norm_weight is None
    ):
        return None

    fp8_dtype = getattr(torch, "float8_e4m3fn", None)
    if fp8_dtype is None:
        return None

    if (
        getattr(z, "device", None) != q.device
        or z.dtype != torch.bfloat16
        or z.ndim < 2
        or z.stride(-1) != 1
    ):
        return None

    if z.ndim == 3 and tuple(z.shape) == (T, HV, 128):
        z3 = z
    elif z.ndim == 2 and tuple(z.shape) == (T, HV * 128):
        try:
            z3 = z.view(T, HV, 128)
        except RuntimeError:
            return None
    elif z.ndim == 4 and tuple(z.shape) == (1, T, HV, 128):
        z3 = z.squeeze(0)
        if tuple(z3.shape) != (T, HV, 128):
            return None
    else:
        return None

    if (
        z3.stride(-1) != 1
        or (z3.stride(0) & 3) != 0
        or (z3.stride(1) & 3) != 0
        or (int(z3.data_ptr()) & 7) != 0
    ):
        return None

    nw_contig = (
        norm_weight.is_contiguous()
        if hasattr(norm_weight, "is_contiguous")
        else (norm_weight.stride(-1) == 1)
    )
    if (
        getattr(norm_weight, "device", None) != q.device
        or norm_weight.dtype not in (torch.float32, torch.bfloat16)
        or int(norm_weight.numel()) != 128
        or not nw_contig
        or (int(norm_weight.data_ptr()) & 15) != 0
    ):
        return None

    m_pad = (T + 3) & ~3
    if o_fp8 is not None:
        if (
            getattr(o_fp8, "device", None) != q.device
            or o_fp8.dtype != fp8_dtype
            or o_fp8.ndim != 2
            or int(o_fp8.shape[0]) < m_pad
            or int(o_fp8.shape[1]) != HV * 128
            or o_fp8.stride(-1) != 1
            or (o_fp8.stride(0) & 3) != 0
            or (int(o_fp8.data_ptr()) & 3) != 0
        ):
            return None
        q_buf = o_fp8
    else:
        q_buf = torch.empty((m_pad, HV * 128), dtype=fp8_dtype, device=q.device)

    if o_scales is not None:
        sc_contig = (
            o_scales.is_contiguous()
            if hasattr(o_scales, "is_contiguous")
            else (o_scales.stride(-1) == 1 and o_scales.stride(0) == int(o_scales.shape[1]))
        )
        if (
            getattr(o_scales, "device", None) != q.device
            or o_scales.dtype != torch.float32
            or o_scales.ndim != 2
            or int(o_scales.shape[0]) != HV
            or int(o_scales.shape[1]) < m_pad
            or (int(o_scales.shape[1]) & 3) != 0
            or not sc_contig
            or (int(o_scales.data_ptr()) & 3) != 0
        ):
            return None
        s_col = o_scales
    else:
        s_col = torch.empty((HV, m_pad), dtype=torch.float32, device=q.device)

    return z3, norm_weight, q_buf, s_col


def set_track_fold_v2_enabled(enabled: Optional[bool]) -> None:
    """Explicitly enable/disable 132-CTA Track-Fold V2 (None defers to env var)."""
    global _TRACK_FOLD_V2_OVERRIDE
    _TRACK_FOLD_V2_OVERRIDE = enabled


def _is_track_fold_v2_enabled() -> bool:
    if _TRACK_FOLD_V2_OVERRIDE is not None:
        return _TRACK_FOLD_V2_OVERRIDE
    return os.environ.get("SGLANG_FASTPATH_TRACK_FOLD_V2", "0").strip() == "1"


def _get_gdn_verify_v7_lib() -> Optional[ctypes.CDLL]:
    """Lazily compile/load `gdn_verify_v7_proto`'s SM90a CUDA library (verify V7 + 132-CTA track-fold)."""
    global _GDN_V7_LIB, _GDN_V7_TRIED
    if _GDN_V7_TRIED:
        return _GDN_V7_LIB
    _GDN_V7_TRIED = True
    try:
        from sparseattn.decode.gdn_verify_v7_proto import load_gdn_v7_lib

        _GDN_V7_LIB = load_gdn_v7_lib()
        logger.warning("[gdn_deferred_commit] Loaded native CUDA GDN V7 library")
    except Exception as e:
        logger.warning(
            "[gdn_deferred_commit] Native CUDA GDN V7 build/load failed (%s); falling back",
            e,
        )
        _GDN_V7_LIB = None
    return _GDN_V7_LIB


def _select_gdn_verify_v7_cfg(bs: int, hv: int, variant: Optional[str] = None) -> int:
    """Select GDN Verify V7 config id for `(bs, hv, variant)` (default proven winner `d1`)."""
    raw = os.environ.get("SGLANG_GDN_VERIFY_V7_VARIANT", "d1") if variant is None else variant
    v = str(raw or "d1").strip().lower()
    if v.isdigit():
        cid = int(v)
        if 0 <= cid <= 7:
            return cid
    if v in ("d1_1cta", "v7_w8_vt4_d1_mc3"):
        return 0
    if v in ("d2_1cta", "v7_w8_vt4_d2_mc3"):
        return 1
    if v in ("d2_nocs", "v7_w8_vt4_d2_mc3_nocs"):
        return 2
    if v in ("d2_mc4", "v7_w8_vt4_d2_mc4"):
        return 3
    if v in ("w4_d2", "v7_w4_vt8_d2_mc6"):
        return 6
    if v in ("w4_d1", "v7_w4_vt8_d1_mc6"):
        return 7

    total_heads = int(bs) * int(hv)
    if total_heads <= 144:
        return 5  # v7_w8_vt1_d1_mc4 (4 CTAs/head, d1)
    if total_heads <= 240:
        return 4  # v7_w8_vt2_d1_mc4 (2 CTAs/head, d1)
    if v == "d2":
        return 1  # v7_w8_vt4_d2_mc3 (1 CTA/head, d2)
    if v not in ("d1", "auto"):
        logger.warning(
            "[gdn_deferred_commit] Unknown SGLANG_GDN_VERIFY_V7_VARIANT=%r; defaulting to 'd1'",
            variant,
        )
    return 0  # v7_w8_vt4_d1_mc3 (1 CTA/head, proven H200 winner d1)


def _try_run_track_fold_v2(
    *,
    h0: torch.Tensor,
    rawv_0: torch.Tensor,
    rawk_0: torch.Tensor,
    g_0: torch.Tensor,
    beta_0: torch.Tensor,
    rawv_1: torch.Tensor,
    rawk_1: torch.Tensor,
    g_1: torch.Tensor,
    beta_1: torch.Tensor,
    ssm_state_indices: torch.Tensor,
    accept_lens: torch.Tensor,
    mamba_track_indices: torch.Tensor,
    mamba_steps_to_track: torch.Tensor,
    pending_accept_lens: torch.Tensor,
    pending_parity: torch.Tensor,
    use_qk_l2norm_in_kernel: bool = True,
    null_block_id: int = -1,
    only_track: bool = True,
) -> bool:
    """Dispatch Mamba track-fold commit to the 132-CTA CUDA V7 kernel; return False to fall back."""
    global _LOGGED_FIRST_TRACK_FOLD_V2
    B = int(ssm_state_indices.shape[0])
    num_layers = int(h0.shape[0])
    HV = int(h0.shape[2])
    H = int(rawk_0.shape[2])
    K = int(rawk_0.shape[-1])
    V = int(rawv_0.shape[-1])
    max_cache_len = int(rawv_0.shape[-2])

    if not (
        B > 0
        and num_layers > 0
        and H > 0
        and HV > 0
        and (HV % H) == 0
        and K == 128
        and V == 128
        and max_cache_len <= 8
        and h0.dtype == torch.float32
        and rawv_0.dtype == torch.bfloat16
        and rawk_0.dtype == torch.bfloat16
        and rawv_1.dtype == torch.bfloat16
        and rawk_1.dtype == torch.bfloat16
        and g_0.dtype == torch.float32
        and beta_0.dtype == torch.float32
        and g_1.dtype == torch.float32
        and beta_1.dtype == torch.float32
        and ssm_state_indices.dtype in (torch.int32, torch.int64)
        and accept_lens.dtype in (torch.int32, torch.int64)
        and mamba_track_indices.dtype in (torch.int32, torch.int64)
        and mamba_steps_to_track.dtype in (torch.int32, torch.int64)
        and pending_accept_lens.dtype == torch.int32
        and pending_parity.dtype == torch.int32
        and h0.stride(-1) == 1
        and h0.stride(-2) == K
        and h0.stride(-3) == K * V
        and (h0.stride(1) & 3) == 0
        and (h0.stride(0) & 3) == 0
        and (int(h0.data_ptr()) & 15) == 0
        and rawv_0.stride(-1) == 1
        and rawk_0.stride(-1) == 1
        and g_0.stride(-1) == 1
        and beta_0.stride(-1) == 1
        and (rawv_0.stride(1) & 3) == 0
        and (rawk_0.stride(1) & 3) == 0
        and (rawv_0.stride(0) & 3) == 0
        and (rawk_0.stride(0) & 3) == 0
        and (rawv_1.stride(1) & 3) == 0
        and (rawk_1.stride(1) & 3) == 0
    ):
        return False

    lib = _get_gdn_verify_v7_lib()
    if lib is None:
        return False

    try:
        from sparseattn.decode.gdn_verify_v7_proto import (
            DEFAULT_TRACK_FOLD_CTAS,
            run_gdn_track_fold_v7,
        )

        num_ctas = int(
            os.environ.get("SGLANG_FASTPATH_TRACK_FOLD_V2_CTAS", str(DEFAULT_TRACK_FOLD_CTAS))
            or str(DEFAULT_TRACK_FOLD_CTAS)
        )
        run_gdn_track_fold_v7(
            h0=h0,
            rawv_0=rawv_0,
            rawk_0=rawk_0,
            g_0=g_0,
            beta_0=beta_0,
            rawv_1=rawv_1,
            rawk_1=rawk_1,
            g_1=g_1,
            beta_1=beta_1,
            ssm_state_indices=ssm_state_indices,
            accept_lens=accept_lens,
            mamba_track_indices=mamba_track_indices,
            mamba_steps_to_track=mamba_steps_to_track,
            pending_accept_lens=pending_accept_lens,
            pending_parity=pending_parity,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
            null_block_id=null_block_id,
            only_track=only_track,
            num_ctas=num_ctas,
            lib=lib,
        )
        if not _LOGGED_FIRST_TRACK_FOLD_V2:
            _LOGGED_FIRST_TRACK_FOLD_V2 = True
            logger.warning(
                "[gdn_deferred_commit] Native CUDA Track-Fold V2 ACTIVE (B=%d, L=%d, H=%d, HV=%d, ctas=%d)",
                B,
                num_layers,
                H,
                HV,
                num_ctas,
            )
        return True
    except Exception as e:
        logger.warning(
            "[gdn_deferred_commit] Native CUDA Track-Fold V2 failed (%s); falling back to Triton",
            e,
        )
        return False


def _get_gdn_verify_cuda_lib() -> Optional[ctypes.CDLL]:
    """Compile (once, file-locked) and load `gdn_verify_cuda.cu` for native Hopper CUDA verify."""
    global _GDN_CUDA_LIB, _GDN_CUDA_TRIED
    if _GDN_CUDA_TRIED:
        return _GDN_CUDA_LIB
    _GDN_CUDA_TRIED = True
    src = Path(__file__).with_name("gdn_verify_cuda.cu")
    if not src.exists():
        logger.warning("[gdn_deferred_commit] %s not found; falling back to Triton", src)
        return None
    nvcc = shutil.which("nvcc") or "/usr/local/cuda/bin/nvcc"
    if not os.path.exists(nvcc):
        logger.warning("[gdn_deferred_commit] nvcc not found; falling back to Triton")
        return None
    try:
        src_bytes = src.read_bytes()
        h = hashlib.sha256(src_bytes).hexdigest()[:12]
        cap = torch.cuda.get_device_capability() if torch.cuda.is_available() else (9, 0)
        arch = "sm_90a" if cap == (9, 0) else f"sm_{cap[0]}{cap[1]}"
        cache_dir = Path(os.environ.get("GDN_CUDA_CACHE_DIR", "/tmp/gdn_verify_cuda_cache"))
        cache_dir.mkdir(parents=True, exist_ok=True)
        so_path = cache_dir / f"libgdn_verify_{arch}_{h}.so"
        lock_path = cache_dir / f".build_{arch}_{h}.lock"
        with open(lock_path, "w") as lf:
            fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
            if not so_path.exists():
                tmp_so = cache_dir / f"libgdn_verify_{arch}_{h}.{os.getpid()}.tmp.so"
                cmd = [
                    nvcc,
                    "-shared",
                    "-Xcompiler",
                    "-fPIC",
                    "-O3",
                    f"-arch={arch}",
                    str(src),
                    "-o",
                    str(tmp_so),
                ]
                subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
                os.replace(tmp_so, so_path)
        lib = ctypes.CDLL(str(so_path))
        _base_argtypes = [
            ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_int,
            ctypes.c_float, ctypes.c_float,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int64,
            ctypes.c_void_p, ctypes.c_int, ctypes.c_float,
            ctypes.c_int64, ctypes.c_int64,
            ctypes.c_int64, ctypes.c_int64,
            ctypes.c_int64, ctypes.c_int64,
            ctypes.c_int64, ctypes.c_int64,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p,
        ]
        lib.launch_gdn_verify_deferred_cuda.argtypes = _base_argtypes
        lib.launch_gdn_verify_deferred_cuda.restype = ctypes.c_int
        lib.launch_gdn_verify_deferred_cuda_checked.argtypes = (
            _base_argtypes[:6] + [ctypes.c_int, ctypes.c_int64, ctypes.c_int64] + _base_argtypes[6:]
        )
        lib.launch_gdn_verify_deferred_cuda_checked.restype = ctypes.c_int
        _GDN_CUDA_LIB = lib
        logger.warning("[gdn_deferred_commit] Loaded native CUDA verify kernel (%s)", so_path.name)
    except Exception as e:
        logger.warning("[gdn_deferred_commit] Native CUDA verify build/load failed (%s); using Triton", e)
        _GDN_CUDA_LIB = None
    return _GDN_CUDA_LIB


@triton.jit
def _fused_gdn_verify_deferred_kernel(
    A_log,
    a,
    dt_bias,
    softplus_beta,
    softplus_threshold,
    q,
    k,
    v,
    b,
    o,
    h0_source,
    h0_indices,
    stride_h0_source: tl.constexpr,
    cu_seqlens,
    scale,
    T,
    stride_q: tl.constexpr,
    stride_k: tl.constexpr,
    stride_v: tl.constexpr,
    stride_b: tl.constexpr,
    stride_a: tl.constexpr,
    # Bank 0 (upstream per-layer ring)
    rawv_0,
    rawk_0,
    g_0,
    beta_0,
    stride_rawv_slot: tl.constexpr,
    stride_rawk_slot: tl.constexpr,
    stride_g_slot: tl.constexpr,
    stride_beta_slot: tl.constexpr,
    # Bank 1 (twin per-layer ring, identical strides)
    rawv_1,
    rawk_1,
    g_1,
    beta_1,
    # Per-slot deferred commit state
    pending_accept_lens,  # [num_slots] int32
    pending_parity,       # [num_slots] int32 (0 or 1 = bank holding pending step N drafts)
    NUM_SLOTS: tl.constexpr,
    MAX_CACHE_LEN: tl.constexpr,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    USE_QK_L2NORM_IN_KERNEL: tl.constexpr,
):
    """Single-pass deferred-commit + verify kernel (GDN, linear-chain, IS_VARLEN=True)."""
    i_k, i_v, i_nh = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    i_n, i_hv = i_nh // HV, i_nh % HV
    i_h = i_hv // (HV // H)

    bos = tl.load(cu_seqlens + i_n).to(tl.int64)
    eos = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
    all_t = T
    valid_span = (bos >= 0) & (eos >= bos) & (eos <= all_t)
    bos = tl.where(valid_span, bos, 0)
    seq_len = tl.where(valid_span, eos - bos, 0)

    o_k = i_k * BK + tl.arange(0, BK)
    o_v = i_v * BV + tl.arange(0, BV)
    mask_k = o_k < K
    mask_v = o_v < V
    mask_h = mask_k[:, None] & mask_v[None, :]

    slot = tl.load(h0_indices + i_n).to(tl.int64)
    idx = tl.where((slot >= 0) & (slot < NUM_SLOTS), slot, -1)
    b_h = tl.zeros([BK, BV], dtype=tl.float32)

    parity = 0
    if idx >= 0:
        p_h0 = (
            h0_source
            + idx * stride_h0_source
            + i_hv * K * V
            + o_v[None, :] * K
            + o_k[:, None]
        )
        b_h = tl.load(p_h0, mask=mask_h, other=0.0).to(tl.float32)

        n_pend_i64 = tl.load(pending_accept_lens + idx).to(tl.int64)
        n_pend = tl.minimum(tl.maximum(n_pend_i64, 0), MAX_CACHE_LEN).to(tl.int32)
        parity = tl.load(pending_parity + idx).to(tl.int32)

        # Prologue: fold step N's accepted prefix in registers & commit ONCE to p_h0
        if n_pend > 0:
            if parity == 0:
                rv_r = rawv_0 + idx * stride_rawv_slot
                rk_r = rawk_0 + idx * stride_rawk_slot
                rg_r = g_0 + idx * stride_g_slot
                rb_r = beta_0 + idx * stride_beta_slot
            else:
                rv_r = rawv_1 + idx * stride_rawv_slot
                rk_r = rawk_1 + idx * stride_rawk_slot
                rg_r = g_1 + idx * stride_g_slot
                rb_r = beta_1 + idx * stride_beta_slot

            for pt in range(0, n_pend):
                phys = pt.to(tl.int64)
                pk = tl.load(rk_r + (i_h * MAX_CACHE_LEN + phys) * K + o_k, mask=mask_k, other=0.0).to(tl.float32)
                pv = tl.load(rv_r + (i_hv * MAX_CACHE_LEN + phys) * V + o_v, mask=mask_v, other=0.0).to(tl.float32)
                pg = tl.load(rg_r + i_hv * MAX_CACHE_LEN + phys).to(tl.float32)
                pb = tl.load(rb_r + i_hv * MAX_CACHE_LEN + phys).to(tl.float32)

                if USE_QK_L2NORM_IN_KERNEL:
                    pk = pk / (tl.sqrt(tl.sum(pk * pk) + 1e-6))
                b_h *= tl.exp(pg)
                pv -= tl.sum(b_h * pk[:, None], 0)
                pv *= pb
                b_h += pk[:, None] * pv[None, :]

            b_h_store = b_h.to(p_h0.dtype.element_ty)
            tl.store(p_h0, b_h_store, mask=mask_h)
            b_h = b_h_store.to(tl.float32)

    # Verify step N+1 drafts in registers, writing raw inputs into disjoint bank (1 - parity)
    p_q = q + bos * stride_q + i_h * K + o_k
    p_k = k + bos * stride_k + i_h * K + o_k
    p_v = v + bos * stride_v + i_hv * V + o_v
    p_b = b + bos * stride_b + i_hv
    p_o = o + ((i_k * all_t + bos) * HV + i_hv) * V + o_v
    p_A_log = A_log + i_hv
    p_a = a + bos * stride_a + i_hv
    p_dt_bias = dt_bias + i_hv

    b_A_log = tl.load(p_A_log).to(tl.float32)
    b_dt_bias = tl.load(p_dt_bias).to(tl.float32)

    write_bank = 1 - parity
    if write_bank == 0:
        rv_w = rawv_0 + idx * stride_rawv_slot
        rk_w = rawk_0 + idx * stride_rawk_slot
        rg_w = g_0 + idx * stride_g_slot
        rb_w = beta_0 + idx * stride_beta_slot
    else:
        rv_w = rawv_1 + idx * stride_rawv_slot
        rk_w = rawk_1 + idx * stride_rawk_slot
        rg_w = g_1 + idx * stride_g_slot
        rb_w = beta_1 + idx * stride_beta_slot

    step_idx = 0
    for _ in range(0, seq_len):
        b_q = tl.load(p_q, mask=mask_k, other=0.0).to(tl.float32)
        b_k = tl.load(p_k, mask=mask_k, other=0.0).to(tl.float32)
        b_v = tl.load(p_v, mask=mask_v, other=0.0).to(tl.float32)
        b_b = tl.load(p_b).to(tl.float32)
        b_a = tl.load(p_a).to(tl.float32)

        x = b_a + b_dt_bias
        beta_x = softplus_beta * x
        softplus_x = tl.where(
            beta_x <= softplus_threshold,
            (1.0 / softplus_beta) * tl.log(1.0 + tl.exp(beta_x)),
            x,
        )
        b_g = -tl.exp(b_A_log) * softplus_x
        b_beta = 1.0 / (1.0 + tl.exp(-b_b))

        if idx >= 0 and step_idx < MAX_CACHE_LEN:
            tl.store(
                rv_w + (i_hv * MAX_CACHE_LEN + step_idx) * V + o_v,
                b_v.to(rawv_0.dtype.element_ty),
                mask=mask_v,
            )
            if i_v == 0:
                tl.store(
                    rk_w + (i_h * MAX_CACHE_LEN + step_idx) * K + o_k,
                    b_k.to(rawk_0.dtype.element_ty),
                    mask=mask_k,
                )
                tl.store(rg_w + i_hv * MAX_CACHE_LEN + step_idx, b_g)
                if i_k == 0:
                    tl.store(rb_w + i_hv * MAX_CACHE_LEN + step_idx, b_beta)

        if USE_QK_L2NORM_IN_KERNEL:
            b_q = b_q / (tl.sqrt(tl.sum(b_q * b_q) + 1e-6))
            b_k = b_k / (tl.sqrt(tl.sum(b_k * b_k) + 1e-6))

        b_q = b_q * scale
        b_h *= tl.exp(b_g)
        b_v -= tl.sum(b_h * b_k[:, None], 0)
        b_v *= b_beta
        b_h += b_k[:, None] * b_v[None, :]

        b_o = tl.sum(b_h * b_q[:, None], 0)
        tl.store(p_o, b_o.to(p_o.dtype.element_ty), mask=mask_v)

        step_idx += 1
        p_q += stride_q
        p_k += stride_k
        p_v += stride_v
        p_b += stride_b
        p_o += HV * V
        p_a += stride_a


@triton.jit
def _record_pending_commit_kernel(
    state_indices,        # [B] int
    accept_lens,          # [B] int
    mamba_track_indices,  # [B] int (unused if not HAS_TRACK)
    mamba_steps_to_track, # [B] int (-1 = no interval crossing; unused if not HAS_TRACK)
    pending_accept_lens,  # [num_slots] int32
    pending_parity,       # [num_slots] int32
    B,
    stride_idx: tl.constexpr,
    stride_acc: tl.constexpr,
    stride_trk: tl.constexpr,
    stride_stp: tl.constexpr,
    NUM_SLOTS: tl.constexpr,
    NULL_BLOCK_ID: tl.constexpr,
    HAS_TRACK: tl.constexpr,
    BLOCK_B: tl.constexpr,
    MAX_CACHE_LEN: tl.constexpr = 8,
):
    offs = tl.program_id(0) * BLOCK_B + tl.arange(0, BLOCK_B)
    m = offs < B
    idx = tl.load(state_indices + offs * stride_idx, mask=m, other=NULL_BLOCK_ID).to(tl.int64)
    valid = m & (idx >= 0) & (idx > NULL_BLOCK_ID) & (idx < NUM_SLOTS)
    safe_idx = tl.where(valid, idx, 0)
    acc_i64 = tl.load(accept_lens + offs * stride_acc, mask=valid, other=0).to(tl.int64)
    acc = tl.minimum(tl.maximum(acc_i64, 0), MAX_CACHE_LEN).to(tl.int32)
    old_p = tl.load(pending_parity + safe_idx, mask=valid, other=0).to(tl.int32)

    if HAS_TRACK:
        trk = tl.load(mamba_track_indices + offs * stride_trk, mask=valid, other=NULL_BLOCK_ID).to(tl.int64)
        stp_i64 = tl.load(mamba_steps_to_track + offs * stride_stp, mask=valid, other=-1).to(tl.int64)
        is_track = (
            valid
            & (trk >= 0)
            & (trk > NULL_BLOCK_ID)
            & (trk < NUM_SLOTS)
            & (stp_i64 >= 0)
            & (stp_i64 < MAX_CACHE_LEN)
        )
        # Non-crossing slots (511/512 steps!) defer commit -> flip parity to bank just written & record accept_len.
        # Crossing slots (stp >= 0) will be folded synchronously by _gdn_deferred_fold_kernel right after
        # (reading bank 1 - old_p) so we leave parity unchanged and zero pending_accept_lens.
        new_p = tl.where(is_track, old_p, 1 - old_p)
        new_acc = tl.where(is_track, 0, acc)
    else:
        new_p = 1 - old_p
        new_acc = acc

    tl.store(pending_parity + safe_idx, new_p, mask=valid)
    tl.store(pending_accept_lens + safe_idx, new_acc, mask=valid)
    if HAS_TRACK:
        safe_trk = tl.where(is_track, trk, 0)
        tl.store(pending_accept_lens + safe_trk, 0, mask=is_track)


@triton.jit
def _gdn_deferred_fold_all_layers_kernel(
    h0,                   # [L, num_slots, HV, K, V]
    rawv_0, rawk_0, g_0, beta_0,
    rawv_1, rawk_1, g_1, beta_1,
    ssm_state_indices,    # [B] int
    accept_lens,          # [B] int (used when ONLY_TRACK=True)
    mamba_track_indices,  # [B] int (used when ONLY_TRACK=True)
    mamba_steps_to_track, # [B] int (used when ONLY_TRACK=True)
    pending_accept_lens,  # [num_slots] int32 (used when ONLY_TRACK=False)
    pending_parity,       # [num_slots] int32
    stride_state_slot: tl.constexpr,
    stride_rawv_slot: tl.constexpr,
    stride_rawk_slot: tl.constexpr,
    stride_g_slot: tl.constexpr,
    stride_beta_slot: tl.constexpr,
    stride_state_layer: tl.constexpr,
    stride_rawv_layer: tl.constexpr,
    stride_rawk_layer: tl.constexpr,
    stride_g_layer: tl.constexpr,
    stride_beta_layer: tl.constexpr,
    stride_indices: tl.constexpr,
    stride_accept: tl.constexpr,
    stride_track: tl.constexpr,
    stride_steps: tl.constexpr,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    MAX_CACHE_LEN: tl.constexpr,
    USE_QK_L2NORM_IN_KERNEL: tl.constexpr,
    NUM_SLOTS: tl.constexpr,
    NULL_BLOCK_ID: tl.constexpr,
    ONLY_TRACK: tl.constexpr,
    NUM_LAYERS: tl.constexpr,
    LAYERS_PER_CTA: tl.constexpr,
):
    """Dual-mode all-layers fold kernel:
      - ONLY_TRACK=True: folds ONLY rows with `mamba_track_indices[i_n] > NULL_BLOCK_ID` AND
        `mamba_steps_to_track[i_n] >= 0`, reading bank `1 - pending_parity[slot]` (the bank
        just written by verify) and writing both `temporal[slot]` and `temporal[track_idx]`!
        Returns immediately for non-crossing rows (~511/512 steps) with LAYERS_PER_CTA-shrunk grid!
      - ONLY_TRACK=False (flush): folds ONLY rows with `pending_accept_lens[slot] > 0`,
        reading bank `pending_parity[slot]` and writing `temporal[slot]`.
    """
    i_v = tl.program_id(0)
    i_n = tl.program_id(1)
    i_hvg = tl.program_id(2)

    if ONLY_TRACK:
        track_step_i64 = tl.load(mamba_steps_to_track + i_n * stride_steps).to(tl.int64)
        if (track_step_i64 < 0) or (track_step_i64 >= MAX_CACHE_LEN):
            return
        track_step = track_step_i64.to(tl.int32)
        track_idx = tl.load(mamba_track_indices + i_n * stride_track).to(tl.int64)
        if (track_idx < 0) or (track_idx <= NULL_BLOCK_ID) or (track_idx >= NUM_SLOTS):
            return
        state_idx = tl.load(ssm_state_indices + i_n * stride_indices).to(tl.int64)
        if (state_idx < 0) or (state_idx <= NULL_BLOCK_ID) or (state_idx >= NUM_SLOTS):
            return
        n_commit_i64 = tl.load(accept_lens + i_n * stride_accept).to(tl.int64)
        if n_commit_i64 <= 0:
            return
        n_commit = tl.minimum(n_commit_i64, MAX_CACHE_LEN).to(tl.int32)
        if (i_v == 0) and (i_hvg == 0):
            tl.store(pending_accept_lens + track_idx, 0)
        bank = 1 - tl.load(pending_parity + state_idx).to(tl.int32)
    else:
        state_idx = tl.load(ssm_state_indices + i_n * stride_indices).to(tl.int64)
        if (state_idx < 0) or (state_idx <= NULL_BLOCK_ID) or (state_idx >= NUM_SLOTS):
            return
        n_commit_i64 = tl.load(pending_accept_lens + state_idx).to(tl.int64)
        if n_commit_i64 <= 0:
            return
        n_commit = tl.minimum(n_commit_i64, MAX_CACHE_LEN).to(tl.int32)
        track_idx = NULL_BLOCK_ID
        track_step = -1
        bank = tl.load(pending_parity + state_idx).to(tl.int32)

    i_lg = (i_hvg // HV).to(tl.int64)
    i_hv = i_hvg % HV
    i_h = i_hv // (HV // H)

    o_k = tl.arange(0, BK)
    o_v = i_v * BV + tl.arange(0, BV)
    mask_k = o_k < K
    mask_v = o_v < V
    mask_h = mask_k[:, None] & mask_v[None, :]

    layer_start = i_lg * LAYERS_PER_CTA
    for dl in range(0, LAYERS_PER_CTA):
        i_layer = layer_start + dl
        if i_layer < NUM_LAYERS:
            h0_l = h0 + i_layer * stride_state_layer
            if bank == 0:
                rawv_c = rawv_0 + i_layer * stride_rawv_layer + state_idx * stride_rawv_slot
                rawk_c = rawk_0 + i_layer * stride_rawk_layer + state_idx * stride_rawk_slot
                g_c = g_0 + i_layer * stride_g_layer + state_idx * stride_g_slot
                beta_c = beta_0 + i_layer * stride_beta_layer + state_idx * stride_beta_slot
            else:
                rawv_c = rawv_1 + i_layer * stride_rawv_layer + state_idx * stride_rawv_slot
                rawk_c = rawk_1 + i_layer * stride_rawk_layer + state_idx * stride_rawk_slot
                g_c = g_1 + i_layer * stride_g_layer + state_idx * stride_g_slot
                beta_c = beta_1 + i_layer * stride_beta_layer + state_idx * stride_beta_slot

            p_h0 = h0_l + state_idx * stride_state_slot + i_hv * K * V + o_v[None, :] * K + o_k[:, None]
            b_h = tl.load(p_h0, mask=mask_h, other=0.0).to(tl.float32)

            for t in range(0, n_commit):
                phys = t.to(tl.int64)
                b_k = tl.load(rawk_c + (i_h * MAX_CACHE_LEN + phys) * K + o_k, mask=mask_k, other=0.0).to(tl.float32)
                b_v = tl.load(rawv_c + (i_hv * MAX_CACHE_LEN + phys) * V + o_v, mask=mask_v, other=0.0).to(tl.float32)
                b_g = tl.load(g_c + i_hv * MAX_CACHE_LEN + phys).to(tl.float32)
                b_beta = tl.load(beta_c + i_hv * MAX_CACHE_LEN + phys).to(tl.float32)

                if USE_QK_L2NORM_IN_KERNEL:
                    b_k = b_k / (tl.sqrt(tl.sum(b_k * b_k) + 1e-6))
                b_h *= tl.exp(b_g)
                b_v -= tl.sum(b_h * b_k[:, None], 0)
                b_v *= b_beta
                b_h += b_k[:, None] * b_v[None, :]

                if ONLY_TRACK:
                    if (t == track_step) and (track_idx > NULL_BLOCK_ID):
                        tl.store(
                            h0_l + track_idx * stride_state_slot + i_hv * K * V + o_v[None, :] * K + o_k[:, None],
                            b_h.to(h0.dtype.element_ty),
                            mask=mask_h,
                        )

            tl.store(p_h0, b_h.to(p_h0.dtype.element_ty), mask=mask_h)


# Supply the physical capacity to direct Triton launchers as well as the serving wrappers.
if hasattr(triton, "heuristics"):
    _record_pending_commit_kernel = triton.heuristics({
        "NUM_SLOTS": lambda args: min(args["pending_accept_lens"].shape[0], args["pending_parity"].shape[0]),
    })(_record_pending_commit_kernel)
    _gdn_deferred_fold_all_layers_kernel = triton.heuristics({
        "NUM_SLOTS": lambda args: min(
            args["h0"].shape[1],
            args["rawv_0"].shape[1],
            args["rawk_0"].shape[1],
            args["g_0"].shape[1],
            args["beta_0"].shape[1],
            args["rawv_1"].shape[1],
            args["rawk_1"].shape[1],
            args["g_1"].shape[1],
            args["beta_1"].shape[1],
            args["pending_accept_lens"].shape[0],
            args["pending_parity"].shape[0],
        ),
    })(_gdn_deferred_fold_all_layers_kernel)


@triton.jit
def _zero_pending_slots_kernel(
    slots,
    pending_accept_lens,
    N,
    stride_s: tl.constexpr,
    NUM_SLOTS: tl.constexpr,
    NULL_BLOCK_ID: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < N
    idx = tl.load(slots + offs * stride_s, mask=m, other=NULL_BLOCK_ID).to(tl.int64)
    valid = m & (idx >= 0) & (idx > NULL_BLOCK_ID) & (idx < NUM_SLOTS)
    safe_idx = tl.where(valid, idx, 0)
    tl.store(pending_accept_lens + safe_idx, 0, mask=valid)


class _DeferredBankState:
    def __init__(self, spec_state):
        self.rawv_1 = torch.empty_like(spec_state.replayssm_rawv)
        self.rawk_1 = torch.empty_like(spec_state.replayssm_rawk)
        self.g_1 = torch.empty_like(spec_state.replayssm_g)
        self.beta_1 = torch.empty_like(spec_state.replayssm_beta)
        num_slots = int(spec_state.temporal.shape[1])
        dev = spec_state.temporal.device
        self.pending_accept_lens = torch.zeros((num_slots,), dtype=torch.int32, device=dev)
        self.pending_parity = torch.zeros((num_slots,), dtype=torch.int32, device=dev)
        self.spec_state = spec_state
        self.last_verify_used_fallback = False


_DEFERRED_BY_TEMPORAL_PTR: dict[int, _DeferredBankState] = {}
_DEFERRED_POOL_BY_TEMPORAL_PTR: dict[int, object] = {}
_LOGGED_FIRST_DEFERRED_COMMIT = False


def _get_or_init_deferred(mamba_pool, spec_state=None) -> Optional[_DeferredBankState]:
    st = getattr(mamba_pool, "_gdn_deferred_state", None)
    if st is not None:
        return st
    if not getattr(mamba_pool, "replayssm_spec_fold", False) or getattr(mamba_pool, "replayssm_is_kda", False):
        return None
    if spec_state is None:
        spec_state = mamba_pool.get_speculative_mamba2_params_all_layers()
    if getattr(spec_state, "replayssm_rawv", None) is None:
        return None
    st = _DeferredBankState(spec_state)
    mamba_pool._gdn_deferred_state = st
    ptr = int(spec_state.temporal.data_ptr())
    _DEFERRED_BY_TEMPORAL_PTR[ptr] = st
    _DEFERRED_POOL_BY_TEMPORAL_PTR[ptr] = mamba_pool
    return st


def _lookup_deferred_by_spec_state(spec_state) -> Optional[_DeferredBankState]:
    temporal = getattr(spec_state, "temporal", None)
    if temporal is None:
        return None
    return _DEFERRED_BY_TEMPORAL_PTR.get(int(temporal.data_ptr()))


@triton.jit
def _flush_owners(slots, owners, stride: tl.constexpr, null_slot: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    slot = tl.load(slots + row * stride)
    earlier = tl.arange(0, BLOCK)
    other = tl.load(slots + earlier * stride, mask=earlier < row, other=null_slot)
    repeated = tl.sum(((earlier < row) & (other == slot)).to(tl.int32), 0) > 0
    tl.store(owners + row, tl.where(repeated, null_slot, slot))


def _normalize_slot_indices(slots: Optional[torch.Tensor], dev) -> Optional[torch.Tensor]:
    if slots is None or slots.numel() == 0:
        return None
    if slots.ndim != 1:
        slots = slots.reshape(-1)
    if getattr(slots, "device", dev) != dev:
        slots = slots.to(dev)
    return slots


def _translate_mamba_slots(req_pool, slots: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
    if slots is None or req_pool is None:
        return slots
    translate = getattr(req_pool, "translate_mamba_indices", None)
    if callable(translate):
        return translate(slots)
    return slots


def _zero_all_pending_gdn_state(mamba_pool) -> None:
    if mamba_pool is None:
        return
    st = getattr(mamba_pool, "_gdn_deferred_state", None)
    if st is not None:
        st.pending_accept_lens.zero_()
        st.pending_parity.zero_()


def _bind_allocator_to_mamba_pool(req_pool) -> None:
    if req_pool is None:
        return
    alloc = getattr(req_pool, "mamba_allocator", None)
    mamba_pool = getattr(req_pool, "mamba_pool", None)
    if alloc is not None and mamba_pool is not None:
        if getattr(alloc, "_gdn_deferred_mamba_pool", None) is not mamba_pool:
            alloc._gdn_deferred_mamba_pool = mamba_pool
        if getattr(alloc, "_gdn_deferred_req_pool", None) is not req_pool:
            alloc._gdn_deferred_req_pool = req_pool


def flush_pending_gdn_slots(mamba_pool, slots: Optional[torch.Tensor], null_block_id: int = -1) -> None:
    """Flush any pending deferred GDN commits for `slots` into `temporal` (no-op if pending==0)."""
    if slots is None or slots.numel() == 0:
        return
    st = getattr(mamba_pool, "_gdn_deferred_state", None)
    if st is None:
        return
    slots = _normalize_slot_indices(slots, st.pending_accept_lens.device)
    if slots is None:
        return
    B = int(slots.shape[0])
    if B > 1:
        # Fixed-size ownership map also works on replay with different physical IDs.
        owners = torch.empty_like(slots, memory_format=torch.contiguous_format)
        _flush_owners[(B,)](slots, owners, slots.stride(0), null_block_id, triton.next_power_of_2(B))
        slots = owners
    spec = st.spec_state
    num_layers, _, HV = spec.temporal.shape[:3]
    K = int(spec.replayssm_rawk.shape[-1])
    V = int(spec.replayssm_rawv.shape[-1])
    num_k_heads = int(spec.replayssm_rawk.shape[2])
    max_cache_len = int(spec.replayssm_rawv.shape[-2])
    BK = triton.next_power_of_2(K)
    BV = min(triton.next_power_of_2(V), 32)
    grid = (triton.cdiv(V, BV), B, HV * num_layers)
    _gdn_deferred_fold_all_layers_kernel[grid](
        spec.temporal,
        spec.replayssm_rawv, spec.replayssm_rawk, spec.replayssm_g, spec.replayssm_beta,
        st.rawv_1, st.rawk_1, st.g_1, st.beta_1,
        slots,
        slots, slots, slots,  # unused in ONLY_TRACK=False
        st.pending_accept_lens,
        st.pending_parity,
        spec.temporal.stride(1),
        spec.replayssm_rawv.stride(1),
        spec.replayssm_rawk.stride(1),
        spec.replayssm_g.stride(1),
        spec.replayssm_beta.stride(1),
        spec.temporal.stride(0),
        spec.replayssm_rawv.stride(0),
        spec.replayssm_rawk.stride(0),
        spec.replayssm_g.stride(0),
        spec.replayssm_beta.stride(0),
        slots.stride(0),
        0, 0, 0,
        H=num_k_heads,
        HV=HV,
        K=K,
        V=V,
        BK=BK,
        BV=BV,
        MAX_CACHE_LEN=max_cache_len,
        USE_QK_L2NORM_IN_KERNEL=True,
        NULL_BLOCK_ID=null_block_id,
        ONLY_TRACK=False,
        NUM_LAYERS=num_layers,
        LAYERS_PER_CTA=1,
        num_warps=1,
        num_stages=3,
    )
    _zero_pending_slots_kernel[(triton.cdiv(B, 64),)](
        slots, st.pending_accept_lens, B, slots.stride(0),
        NUM_SLOTS=st.pending_accept_lens.shape[0], NULL_BLOCK_ID=null_block_id, BLOCK=64
    )


def flush_all_pending_gdn_slots(mamba_pool, null_block_id: int = -1) -> None:
    """Flush ALL slots with pending deferred GDN commits in `mamba_pool`.

    Safe fallback when a caller (such as an unknown `MambaCheckpointPool` method
    signature) does not cleanly expose exact slot indices.
    """
    st = getattr(mamba_pool, "_gdn_deferred_state", None)
    if st is None:
        return
    num_slots = int(st.pending_accept_lens.shape[0])
    if num_slots <= 0:
        return
    dev = st.pending_accept_lens.device
    is_capturing = bool(
        getattr(st.pending_accept_lens, "is_cuda", False)
        and torch.cuda.is_current_stream_capturing()
    )
    if (not is_capturing) and hasattr(torch, "nonzero"):
        try:
            nz = torch.nonzero(st.pending_accept_lens > 0, as_tuple=False).reshape(-1)
            if nz.numel() == 0:
                return
            nz = nz.to(dtype=torch.int64)
            for start in range(0, int(nz.shape[0]), 256):
                flush_pending_gdn_slots(
                    mamba_pool, nz[start : start + 256], null_block_id=null_block_id
                )
            return
        except Exception:
            pass
    if hasattr(torch, "arange"):
        all_slots = torch.arange(num_slots, dtype=torch.int64, device=dev)
    else:
        all_slots = torch.tensor(list(range(num_slots)), dtype=torch.int64, device=dev)
    for start in range(0, num_slots, 256):
        flush_pending_gdn_slots(
            mamba_pool, all_slots[start : start + 256], null_block_id=null_block_id
        )


def zero_pending_gdn_slots(mamba_pool, slots: Optional[torch.Tensor], null_block_id: int = -1) -> None:
    if slots is None or slots.numel() == 0:
        return
    st = getattr(mamba_pool, "_gdn_deferred_state", None)
    if st is None:
        return
    slots = _normalize_slot_indices(slots, st.pending_accept_lens.device)
    if slots is None:
        return
    B = int(slots.shape[0])
    _zero_pending_slots_kernel[(triton.cdiv(B, 64),)](
        slots, st.pending_accept_lens, B, slots.stride(0),
        NUM_SLOTS=st.pending_accept_lens.shape[0], NULL_BLOCK_ID=null_block_id, BLOCK=64
    )


def run_verify_deferred(
    *,
    A_log: torch.Tensor,
    a: torch.Tensor,
    dt_bias: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    b: torch.Tensor,
    ssm_states: torch.Tensor,
    cache_indices: torch.Tensor,
    cu_seqlens: torch.Tensor,
    rawv_0: torch.Tensor,
    rawk_0: torch.Tensor,
    g_0: torch.Tensor,
    beta_0: torch.Tensor,
    rawv_1: torch.Tensor,
    rawk_1: torch.Tensor,
    g_1: torch.Tensor,
    beta_1: torch.Tensor,
    pending_accept_lens: torch.Tensor,
    pending_parity: torch.Tensor,
    softplus_beta: float = 1.0,
    softplus_threshold: float = 20.0,
    use_qk_l2norm_in_kernel: bool = True,
    z: Optional[torch.Tensor] = None,
    norm_weight: Optional[torch.Tensor] = None,
    rms_eps: float = 1e-6,
    o_fp8: Optional[torch.Tensor] = None,
    o_scales: Optional[torch.Tensor] = None,
    fused_epilogue: Optional[bool] = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    num_slots = min(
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
    )
    B_dim, T, H, K, V = *k.shape, v.shape[-1]
    HV = v.shape[2]
    N = int(cu_seqlens.shape[0]) - 1
    scale = K ** -0.5
    stride_a = a.stride()[1] if a.ndim == 4 else a.stride()[-2]
    stride_b = b.stride()[-2]
    max_cache_len = int(rawv_0.shape[-2])

    if os.environ.get("SGLANG_GDN_VERIFY_V7", "0").strip() == "1":
        v7_max_s = 4
        v7_min_max_seq_len = ((T + N - 1) // N) if N > 0 else (v7_max_s + 1)
        v7_est_max_seq_len = max(max_cache_len, v7_min_max_seq_len)
        if (
            N > 0
            and v7_est_max_seq_len <= v7_max_s
            and B_dim == 1
            and K == 128
            and V == 128
            and H > 0
            and HV > 0
            and (HV % H) == 0
            and max_cache_len <= v7_max_s
            and q.dtype == torch.bfloat16
            and k.dtype == torch.bfloat16
            and v.dtype == torch.bfloat16
            and ssm_states.dtype == torch.float32
            and rawv_0.dtype == torch.bfloat16
            and rawk_0.dtype == torch.bfloat16
            and rawv_1.dtype == torch.bfloat16
            and rawk_1.dtype == torch.bfloat16
            and g_0.dtype == torch.float32
            and beta_0.dtype == torch.float32
            and g_1.dtype == torch.float32
            and beta_1.dtype == torch.float32
            and A_log.dtype in (torch.float32, torch.bfloat16)
            and a.dtype in (torch.float32, torch.bfloat16)
            and dt_bias.dtype in (torch.float32, torch.bfloat16)
            and b.dtype in (torch.float32, torch.bfloat16)
            and cache_indices.dtype in (torch.int32, torch.int64)
            and cu_seqlens.dtype in (torch.int32, torch.int64)
            and pending_accept_lens.dtype == torch.int32
            and pending_parity.dtype == torch.int32
            and q.stride(-1) == 1
            and k.stride(-1) == 1
            and v.stride(-1) == 1
            and a.stride(-1) == 1
            and b.stride(-1) == 1
            and A_log.stride(-1) == 1
            and dt_bias.stride(-1) == 1
            and (q.stride(1) & 3) == 0
            and (q.stride(2) & 3) == 0
            and (k.stride(1) & 3) == 0
            and (k.stride(2) & 3) == 0
            and (v.stride(1) & 3) == 0
            and (v.stride(2) & 3) == 0
            and ssm_states.stride(-1) == 1
            and ssm_states.stride(-2) == K
            and ssm_states.stride(-3) == K * V
            and (ssm_states.stride(0) & 3) == 0
            and (int(ssm_states.data_ptr()) & 15) == 0
            and rawv_0.stride(-1) == 1
            and rawk_0.stride(-1) == 1
            and g_0.stride(-1) == 1
            and beta_0.stride(-1) == 1
            and (rawv_0.stride(0) & 3) == 0
            and (rawk_0.stride(0) & 3) == 0
            and (rawv_1.stride(0) & 3) == 0
            and (rawk_1.stride(0) & 3) == 0
        ):
            v7_lib = _get_gdn_verify_v7_lib()
            if v7_lib is not None:
                global _LOGGED_FIRST_GDN_V7, _LOGGED_FIRST_GDN_V7_FUSED
                v7_variant = os.environ.get("SGLANG_GDN_VERIFY_V7_VARIANT", "d1").strip() or "d1"
                v7_cfg_id = _select_gdn_verify_v7_cfg(N, HV, v7_variant)
                fused_inputs = _prepare_v7_fused_epilogue_inputs(
                    N=N,
                    T=T,
                    HV=HV,
                    V=V,
                    v7_cfg_id=v7_cfg_id,
                    q=q,
                    z=z,
                    norm_weight=norm_weight,
                    o_fp8=o_fp8,
                    o_scales=o_scales,
                    fused_epilogue=fused_epilogue,
                )
                try:
                    from sparseattn.decode.gdn_verify_v7_proto import (
                        launch_gdn_verify_v7_direct,
                    )

                    if fused_inputs is not None:
                        z3, norm_w, q_buf, s_col = fused_inputs
                        launch_gdn_verify_v7_direct(
                            v7_lib,
                            cfg_id=v7_cfg_id,
                            use_l2norm=bool(use_qk_l2norm_in_kernel),
                            fused_epilogue=True,
                            A_log=A_log,
                            a=a,
                            dt_bias=dt_bias,
                            softplus_beta=float(softplus_beta),
                            softplus_threshold=float(softplus_threshold),
                            q=q,
                            k=k,
                            v=v,
                            b=b,
                            o_bf16=None,
                            ssm_states=ssm_states,
                            cache_indices=cache_indices,
                            cu_seqlens=cu_seqlens,
                            scale=float(scale),
                            rawv_0=rawv_0,
                            rawk_0=rawk_0,
                            g_0=g_0,
                            beta_0=beta_0,
                            rawv_1=rawv_1,
                            rawk_1=rawk_1,
                            g_1=g_1,
                            beta_1=beta_1,
                            pending_accept_lens=pending_accept_lens,
                            pending_parity=pending_parity,
                            z3=z3,
                            norm_weight=norm_w,
                            o_fp8=q_buf,
                            o_scales=s_col,
                            rms_eps=float(rms_eps),
                        )
                        if not _LOGGED_FIRST_GDN_V7_FUSED:
                            _LOGGED_FIRST_GDN_V7_FUSED = True
                            logger.warning(
                                "[gdn_deferred_commit] Native CUDA V7 verify FUSED EPILOGUE ACTIVE (N=%d, H=%d, HV=%d, cfg=%d, variant=%s)",
                                N,
                                H,
                                HV,
                                v7_cfg_id,
                                v7_variant,
                            )
                        return q_buf[:T], s_col.t()[:T]

                    o_v7 = q.new_empty(*v.shape)
                    launch_gdn_verify_v7_direct(
                        v7_lib,
                        cfg_id=v7_cfg_id,
                        use_l2norm=bool(use_qk_l2norm_in_kernel),
                        fused_epilogue=False,
                        A_log=A_log,
                        a=a,
                        dt_bias=dt_bias,
                        softplus_beta=float(softplus_beta),
                        softplus_threshold=float(softplus_threshold),
                        q=q,
                        k=k,
                        v=v,
                        b=b,
                        o_bf16=o_v7,
                        ssm_states=ssm_states,
                        cache_indices=cache_indices,
                        cu_seqlens=cu_seqlens,
                        scale=float(scale),
                        rawv_0=rawv_0,
                        rawk_0=rawk_0,
                        g_0=g_0,
                        beta_0=beta_0,
                        rawv_1=rawv_1,
                        rawk_1=rawk_1,
                        g_1=g_1,
                        beta_1=beta_1,
                        pending_accept_lens=pending_accept_lens,
                        pending_parity=pending_parity,
                    )
                    if not _LOGGED_FIRST_GDN_V7:
                        _LOGGED_FIRST_GDN_V7 = True
                        logger.warning(
                            "[gdn_deferred_commit] Native CUDA V7 verify kernel ACTIVE (N=%d, H=%d, HV=%d, cfg=%d, variant=%s)",
                            N,
                            H,
                            HV,
                            v7_cfg_id,
                            v7_variant,
                        )
                    return o_v7
                except Exception as e:
                    logger.warning(
                        "[gdn_deferred_commit] Native CUDA V7 verify failed (%s); falling back to V6/Triton",
                        e,
                    )

    if os.environ.get("SGLANG_GDN_VERIFY_CUDA", "0").strip() == "1":
        lib = _get_gdn_verify_cuda_lib()
        if (
            lib is not None
            and B_dim == 1
            and K == 128
            and V == 128
            and (HV % H) == 0
            and max_cache_len <= 8
            and q.dtype == torch.bfloat16
            and k.dtype == torch.bfloat16
            and v.dtype == torch.bfloat16
            and ssm_states.dtype == torch.float32
            and rawv_0.dtype == torch.bfloat16
            and rawk_0.dtype == torch.bfloat16
            and g_0.dtype == torch.float32
            and beta_0.dtype == torch.float32
            and A_log.dtype in (torch.float32, torch.bfloat16)
            and a.dtype in (torch.float32, torch.bfloat16)
            and dt_bias.dtype in (torch.float32, torch.bfloat16)
            and b.dtype in (torch.float32, torch.bfloat16)
            and cache_indices.dtype in (torch.int32, torch.int64)
            and cu_seqlens.dtype in (torch.int32, torch.int64)
            and q.stride(-1) == 1
            and k.stride(-1) == 1
            and v.stride(-1) == 1
            and a.stride(-1) == 1
            and b.stride(-1) == 1
            and A_log.stride(-1) == 1
            and dt_bias.stride(-1) == 1
            and (q.stride(1) & 3) == 0
            and (q.stride(2) & 3) == 0
            and (k.stride(1) & 3) == 0
            and (k.stride(2) & 3) == 0
            and (v.stride(1) & 3) == 0
            and (v.stride(2) & 3) == 0
            and ssm_states.stride(-1) == 1
            and ssm_states.stride(-2) == K
            and ssm_states.stride(-3) == K * V
            and rawv_0.stride(-1) == 1
            and rawk_0.stride(-1) == 1
            and g_0.stride(-1) == 1
            and beta_0.stride(-1) == 1
            and (rawv_0.stride(0) & 3) == 0
            and (rawk_0.stride(0) & 3) == 0
        ):
            global _LOGGED_FIRST_GDN_CUDA
            o_cuda = q.new_empty(*v.shape)
            cfg_env = os.environ.get("SGLANG_GDN_VERIFY_CUDA_CFG", "").strip()
            if cfg_env:
                cfg_id = int(cfg_env)
            else:
                use_v6 = (
                    os.environ.get("SGLANG_GDN_VERIFY_V6", "1").strip() != "0"
                    and max_cache_len <= 4
                )
                total_heads = N * HV
                if use_v6:
                    if total_heads <= 48:
                        cfg_id = 4  # V4 8C/hd (bs<=4 at HV=12: 4.5us@bs1, 96 CTAs across 132 SMs)
                    elif total_heads <= 144:
                        cfg_id = 8  # V6 sub8 64r 4C/hd (bs=5..12: 8.3us@bs8, -19.5%)
                    elif total_heads <= 240:
                        cfg_id = 7  # V6 sub8 64r L1 PF 2C/hd (bs=13..20: 13.1us@bs16)
                    elif total_heads <= 1248:
                        cfg_id = 6  # V6 sub8 80r L1 PF 1C/hd (bs=21..104: 20.4/37.6/55.0us@bs32/64/96)
                    else:
                        cfg_id = 9  # V6 sub8 64r L2 PF 1C/hd 4CTA/SM (bs>=105: 74.2us@bs128)
                else:
                    if total_heads <= 144:
                        cfg_id = 4  # V4 W8,R2,VT1,8C/hd
                    elif total_heads <= 240:
                        cfg_id = 1  # V4 W8,R4,VT2,2C/hd
                    elif total_heads <= 432:
                        cfg_id = 0  # V4 W8,R4,VT4,1C/hd
                    else:
                        cfg_id = 1  # V4 W8,R4,VT2,2C/hd
            stream = torch.cuda.current_stream(q.device).cuda_stream
            max_s = 4 if (cfg_id < 0 or cfg_id >= 6) else 8
            min_max_seq_len = ((T + N - 1) // N) if N > 0 else (max_s + 1)
            est_max_seq_len = max(max_cache_len, min_max_seq_len)
            if N > 0 and est_max_seq_len <= max_s:
                _common_tail = (
                    A_log.data_ptr(), 1 if A_log.dtype == torch.float32 else 0,
                    a.data_ptr(), 1 if a.dtype == torch.float32 else 0,
                    dt_bias.data_ptr(), 1 if dt_bias.dtype == torch.float32 else 0,
                    float(softplus_beta), float(softplus_threshold),
                    q.data_ptr(), k.data_ptr(), v.data_ptr(),
                    b.data_ptr(), 1 if b.dtype == torch.float32 else 0,
                    o_cuda.data_ptr(),
                    ssm_states.data_ptr(),
                    cache_indices.data_ptr(), 1 if cache_indices.dtype == torch.int64 else 0,
                    int(ssm_states.stride(0)),
                    cu_seqlens.data_ptr(), 1 if cu_seqlens.dtype == torch.int64 else 0,
                    float(scale),
                    int(q.stride(1)), int(q.stride(2)),
                    int(k.stride(1)), int(k.stride(2)),
                    int(v.stride(1)), int(v.stride(2)),
                    int(stride_b), int(stride_a),
                    rawv_0.data_ptr(), rawk_0.data_ptr(), g_0.data_ptr(), beta_0.data_ptr(),
                    int(rawv_0.stride(0)), int(rawk_0.stride(0)), int(g_0.stride(0)), int(beta_0.stride(0)),
                    rawv_1.data_ptr(), rawk_1.data_ptr(), g_1.data_ptr(), beta_1.data_ptr(),
                    pending_accept_lens.data_ptr(), pending_parity.data_ptr(),
                    ctypes.c_void_p(stream),
                )
                rc = lib.launch_gdn_verify_deferred_cuda_checked(
                    cfg_id, 1 if use_qk_l2norm_in_kernel else 0,
                    N, H, HV, max_cache_len, est_max_seq_len, num_slots, int(T),
                    *_common_tail,
                )
            else:
                rc = 1
            if rc == 0:
                if not _LOGGED_FIRST_GDN_CUDA:
                    _LOGGED_FIRST_GDN_CUDA = True
                    logger.warning(
                        "[gdn_deferred_commit] Native CUDA verify kernel ACTIVE (N=%d, H=%d, HV=%d, cfg=%d)",
                        N, H, HV, cfg_id,
                    )
                return o_cuda
            logger.warning("[gdn_deferred_commit] Native CUDA verify rc=%d; falling back to Triton", rc)

    _bv_cfg = int(os.environ.get("SGLANG_GDN_VERIFY_BV", "16") or "16")
    _warps_cfg = int(os.environ.get("SGLANG_GDN_VERIFY_WARPS", "1") or "1")
    BK, BV = triton.next_power_of_2(K), min(triton.next_power_of_2(V), _bv_cfg)
    NK, NV = triton.cdiv(K, BK), triton.cdiv(V, BV)
    assert NK == 1
    o = q.new_empty(NK, *v.shape)
    _fused_gdn_verify_deferred_kernel[(NK, NV, N * HV)](
        A_log=A_log,
        a=a,
        dt_bias=dt_bias,
        softplus_beta=softplus_beta,
        softplus_threshold=softplus_threshold,
        q=q,
        k=k,
        v=v,
        b=b,
        o=o,
        h0_source=ssm_states,
        h0_indices=cache_indices,
        stride_h0_source=ssm_states.stride(0),
        cu_seqlens=cu_seqlens,
        scale=scale,
        T=T,
        stride_q=q.stride()[1],
        stride_k=k.stride()[1],
        stride_v=v.stride()[1],
        stride_b=b.stride()[-2],
        stride_a=stride_a,
        rawv_0=rawv_0,
        rawk_0=rawk_0,
        g_0=g_0,
        beta_0=beta_0,
        stride_rawv_slot=rawv_0.stride(0),
        stride_rawk_slot=rawk_0.stride(0),
        stride_g_slot=g_0.stride(0),
        stride_beta_slot=beta_0.stride(0),
        rawv_1=rawv_1,
        rawk_1=rawk_1,
        g_1=g_1,
        beta_1=beta_1,
        pending_accept_lens=pending_accept_lens,
        pending_parity=pending_parity,
        NUM_SLOTS=num_slots,
        MAX_CACHE_LEN=max_cache_len,
        H=H,
        HV=HV,
        K=K,
        V=V,
        BK=BK,
        BV=BV,
        USE_QK_L2NORM_IN_KERNEL=use_qk_l2norm_in_kernel,
        num_warps=_warps_cfg,
        num_stages=3,
    )
    return o.squeeze(0)


def commit_deferred_after_verify(
    *,
    mamba_pool=None,
    spec_state,
    state_batch_indices: torch.Tensor,
    accept_lens: torch.Tensor,
    last_correct_step_indices: torch.Tensor,
    mamba_track_indices: Optional[torch.Tensor] = None,
    mamba_steps_to_track: Optional[torch.Tensor] = None,
    null_block_id: int = -1,
    deferred_state: Optional[_DeferredBankState] = None,
) -> None:
    global _LOGGED_FIRST_DEFERRED_COMMIT
    from sglang.kernels.ops.mamba.mamba_state_scatter_triton import (
        fused_conv_window_scatter_with_mask,
    )

    st = deferred_state
    if st is None and mamba_pool is not None:
        st = _get_or_init_deferred(mamba_pool, spec_state)
    if st is None:
        st = _lookup_deferred_by_spec_state(spec_state)
    assert st is not None, "gdn_deferred_commit: deferred state not initialized"

    if not _LOGGED_FIRST_DEFERRED_COMMIT:
        _LOGGED_FIRST_DEFERRED_COMMIT = True
        logger.warning(
            "[gdn_deferred_commit] First deferred commit fired (B=%d, has_track=%s)",
            int(state_batch_indices.shape[0]),
            mamba_track_indices is not None and mamba_steps_to_track is not None,
        )

    B = int(state_batch_indices.shape[0])
    has_track = mamba_track_indices is not None and mamba_steps_to_track is not None
    trk_t = mamba_track_indices if has_track else state_batch_indices
    stp_t = mamba_steps_to_track if has_track else accept_lens
    stride_trk = trk_t.stride(0) if has_track else 0
    stride_stp = stp_t.stride(0) if has_track else 0

    # 1) Record pending commit (flip parity + store accept_lens) for non-crossing slots (<2 us)
    max_cache_len = int(spec_state.replayssm_rawv.shape[-2])
    _record_pending_commit_kernel[(triton.cdiv(B, 64),)](
        state_batch_indices,
        accept_lens,
        trk_t,
        stp_t,
        st.pending_accept_lens,
        st.pending_parity,
        B,
        state_batch_indices.stride(0),
        accept_lens.stride(0),
        stride_trk,
        stride_stp,
        NULL_BLOCK_ID=null_block_id,
        HAS_TRACK=has_track,
        BLOCK_B=64,
        MAX_CACHE_LEN=max_cache_len,
    )

    # 2) If radix tracking is active, immediately fold ONLY slots crossing a track boundary (<4 us when none cross!)
    if has_track:
        _used_tf_v2 = False
        if _is_track_fold_v2_enabled():
            _used_tf_v2 = _try_run_track_fold_v2(
                h0=spec_state.temporal,
                rawv_0=spec_state.replayssm_rawv,
                rawk_0=spec_state.replayssm_rawk,
                g_0=spec_state.replayssm_g,
                beta_0=spec_state.replayssm_beta,
                rawv_1=st.rawv_1,
                rawk_1=st.rawk_1,
                g_1=st.g_1,
                beta_1=st.beta_1,
                ssm_state_indices=state_batch_indices,
                accept_lens=accept_lens,
                mamba_track_indices=trk_t,
                mamba_steps_to_track=stp_t,
                pending_accept_lens=st.pending_accept_lens,
                pending_parity=st.pending_parity,
                use_qk_l2norm_in_kernel=True,
                null_block_id=null_block_id,
                only_track=True,
            )
        if not _used_tf_v2:
            num_layers, _, HV = spec_state.temporal.shape[:3]
            K = int(spec_state.replayssm_rawk.shape[-1])
            V = int(spec_state.replayssm_rawv.shape[-1])
            num_k_heads = int(spec_state.replayssm_rawk.shape[2])
            max_cache_len = int(spec_state.replayssm_rawv.shape[-2])
            BK = triton.next_power_of_2(K)
            BV = min(triton.next_power_of_2(V), 32)
            _lpc_cfg = int(os.environ.get("SGLANG_GDN_TRACK_LAYERS_PER_CTA", "1") or "1")
            layers_per_cta = max(1, min(_lpc_cfg, int(num_layers)))
            n_lg = triton.cdiv(num_layers, layers_per_cta)
            grid = (triton.cdiv(V, BV), B, HV * n_lg)
            _gdn_deferred_fold_all_layers_kernel[grid](
                spec_state.temporal,
                spec_state.replayssm_rawv, spec_state.replayssm_rawk, spec_state.replayssm_g, spec_state.replayssm_beta,
                st.rawv_1, st.rawk_1, st.g_1, st.beta_1,
                state_batch_indices,
                accept_lens,
                trk_t,
                stp_t,
                st.pending_accept_lens,
                st.pending_parity,
                spec_state.temporal.stride(1),
                spec_state.replayssm_rawv.stride(1),
                spec_state.replayssm_rawk.stride(1),
                spec_state.replayssm_g.stride(1),
                spec_state.replayssm_beta.stride(1),
                spec_state.temporal.stride(0),
                spec_state.replayssm_rawv.stride(0),
                spec_state.replayssm_rawk.stride(0),
                spec_state.replayssm_g.stride(0),
                spec_state.replayssm_beta.stride(0),
                state_batch_indices.stride(0),
                accept_lens.stride(0),
                stride_trk,
                stride_stp,
                H=num_k_heads,
                HV=HV,
                K=K,
                V=V,
                BK=BK,
                BV=BV,
                MAX_CACHE_LEN=max_cache_len,
                USE_QK_L2NORM_IN_KERNEL=True,
                NULL_BLOCK_ID=null_block_id,
                ONLY_TRACK=True,
                NUM_LAYERS=num_layers,
                LAYERS_PER_CTA=layers_per_cta,
                num_warps=1,
                num_stages=3,
            )

    # 3) Always commit tiny conv1d window rollback immediately (same as upstream)
    for conv_states, interm_conv in zip(
        spec_state.conv, spec_state.intermediate_conv_window
    ):
        fused_conv_window_scatter_with_mask(
            conv_states,
            interm_conv,
            state_batch_indices,
            last_correct_step_indices,
        )
        if has_track:
            fused_conv_window_scatter_with_mask(
                conv_states,
                interm_conv,
                mamba_track_indices,
                mamba_steps_to_track,
            )


@triton.jit
def _zero_alloc_copy_slots_kernel(
    buf_ptr,
    src_ptr,
    dst_ptr,
    stride_l,
    stride_s,
    n_el,
    BLOCK: tl.constexpr,
):
    li = tl.program_id(0)
    si = tl.program_id(1)
    bi = tl.program_id(2)
    src_idx = tl.load(src_ptr + si).to(tl.int64)
    dst_idx = tl.load(dst_ptr + si).to(tl.int64)
    offs = bi * BLOCK + tl.arange(0, BLOCK)
    m = offs < n_el
    base_l = li.to(tl.int64) * stride_l
    val = tl.load(buf_ptr + base_l + src_idx * stride_s + offs, mask=m)
    tl.store(buf_ptr + base_l + dst_idx * stride_s + offs, val, mask=m)


def _launch_packed_slot_copy(
    buf: torch.Tensor, src_idx: torch.Tensor, dst_idx: torch.Tensor
) -> None:
    if buf.numel() == 0 or src_idx.numel() == 0:
        return
    n_layers = int(buf.shape[0])
    n_slots = int(src_idx.numel())
    n_el = int(buf[0, 0].numel())
    stride_l = int(buf.stride(0))
    stride_s = int(buf.stride(1))
    BLOCK = 1024
    grid = (n_layers, n_slots, triton.cdiv(n_el, BLOCK))
    _zero_alloc_copy_slots_kernel[grid](
        buf, src_idx, dst_idx, stride_l, stride_s, n_el, BLOCK=BLOCK, num_warps=4
    )


def _validate_cow_indices(src, dst):
    if src.ndim != 1 or src.shape != dst.shape:
        raise ValueError("COW requires paired 1-D slot indices")
    if any(idx.dtype not in (torch.int32, torch.int64) for idx in (src, dst)):
        raise ValueError("COW requires integer slot indices")


def _copy_state_slots(buffers, src, dst):
    _validate_cow_indices(src, dst)
    if not src.numel():
        return
    # Inspect physical IDs once per eager COW batch, independent of state size.
    # Capture cannot inspect future IDs. Snapshot all reads before ordered writes.
    capture = src.is_cuda and torch.cuda.is_current_stream_capturing()
    disjoint = False
    unique_dst = False
    max_slot = -1
    if not capture:
        sources, destinations = src.tolist(), dst.tolist()
        unique_dst = len(set(destinations)) == len(destinations)
        max_slot = max(max(sources), max(destinations))
        disjoint = (unique_dst and min(min(sources), min(destinations)) >= 0
                    and set(sources).isdisjoint(destinations))
    for buf in buffers:
        if not buf.numel():
            continue
        if (disjoint and buf.is_cuda and buf.device == src.device == dst.device
                and src.is_contiguous() and dst.is_contiguous() and buf.is_contiguous()
                and max_slot < buf.size(1)):
            _launch_packed_slot_copy(buf, src, dst)
        else:
            values = buf[:, src.to(device=buf.device, dtype=torch.long)]
            dest = dst.to(device=buf.device, dtype=torch.long)
            if unique_dst:
                buf[:, dest] = values
            else:
                # Last mapping wins for repeated destinations, including graph replay.
                for i in range(src.numel()):
                    buf[:, dest[i:i + 1]] = values[:, i:i + 1]


def _copy_tensor_slots_zero_alloc(buf, src_idx, dst_idx):
    _copy_state_slots((buf,), src_idx, dst_idx)


def install_gdn_deferred_commit() -> bool:
    """Install SGLang runtime patches for GDN Single-Pass Deferred Commit."""
    global _INSTALLED
    if _INSTALLED:
        return True
    if os.environ.get("SGLANG_GDN_DEFERRED_COMMIT", "0").strip() != "1":
        return False

    from sglang.kernels.ops.attention.fla import gdn_replayssm_spec_fold as gfold
    from sglang.srt.layers.attention.linear import gdn_backend as gb
    from sglang.srt.mem_cache import memory_pool as mp
    from sglang.srt.speculative import spec_utils as su

    # 1) Patch GDNAttnBackend._replayssm_fold_target_verify
    orig_verify = gb.GDNAttnBackend._replayssm_fold_target_verify

    _SUPPORTED_SSM_DTYPES = (torch.float32, torch.float16, torch.bfloat16)

    def _is_tree_verify_batch(batch) -> bool:
        if getattr(batch, "retrieve_parent_token", None) is not None:
            return True
        spec_info = getattr(batch, "spec_info", None)
        if spec_info is not None:
            if getattr(spec_info, "retrieve_parent_token", None) is not None:
                return True
            if getattr(spec_info, "topk", 1) > 1:
                return True
        return False

    def _patched_replayssm_fold_target_verify(
        self,
        *,
        layer,
        query,
        key,
        value,
        a,
        b,
        layer_cache,
        ssm_states,
        cache_indices,
        query_start_loc,
        retrieve_parent_token,
    ):
        if retrieve_parent_token is not None or ssm_states.dtype not in _SUPPORTED_SSM_DTYPES:
            mamba_pool = getattr(self.req_to_token_pool, "mamba_pool", None)
            if mamba_pool is not None:
                mamba_pool._gdn_deferred_verify_fallback = True
                st_fb = getattr(mamba_pool, "_gdn_deferred_state", None)
                if st_fb is not None:
                    st_fb.last_verify_used_fallback = True
                    flush_pending_gdn_slots(mamba_pool, cache_indices)
            return orig_verify(
                self,
                layer=layer,
                query=query,
                key=key,
                value=value,
                a=a,
                b=b,
                layer_cache=layer_cache,
                ssm_states=ssm_states,
                cache_indices=cache_indices,
                query_start_loc=query_start_loc,
                retrieve_parent_token=retrieve_parent_token,
            )
        mamba_pool = self.req_to_token_pool.mamba_pool
        st = _get_or_init_deferred(mamba_pool)
        if st is None:
            if mamba_pool is not None:
                mamba_pool._gdn_deferred_verify_fallback = True
            return orig_verify(
                self,
                layer=layer,
                query=query,
                key=key,
                value=value,
                a=a,
                b=b,
                layer_cache=layer_cache,
                ssm_states=ssm_states,
                cache_indices=cache_indices,
                query_start_loc=query_start_loc,
                retrieve_parent_token=retrieve_parent_token,
            )
        mamba_pool._gdn_deferred_verify_fallback = False
        st.last_verify_used_fallback = False
        if not getattr(mamba_pool, "_gdn_deferred_alloc_bound", False):
            _bind_allocator_to_mamba_pool(self.req_to_token_pool)
            mamba_pool._gdn_deferred_alloc_bound = True
        layer_idx = self.req_to_token_pool.mamba2_layer_index(layer.layer_id)
        fused_ctx = _ACTIVE_V7_FUSED_EPILOGUE_CTX
        fused_kwargs = {}
        if fused_ctx is not None and _is_gdn_v7_fused_epilogue_enabled():
            fused_kwargs = {
                "z": fused_ctx.z,
                "norm_weight": fused_ctx.norm_weight,
                "rms_eps": fused_ctx.rms_eps,
                "o_fp8": fused_ctx.o_fp8,
                "o_scales": fused_ctx.o_scales,
            }
        out = run_verify_deferred(
            A_log=layer.A_log,
            a=a,
            dt_bias=layer.dt_bias,
            q=query,
            k=key,
            v=value,
            b=b,
            ssm_states=ssm_states,
            cache_indices=cache_indices,
            cu_seqlens=query_start_loc,
            rawv_0=layer_cache.replayssm_rawv,
            rawk_0=layer_cache.replayssm_rawk,
            g_0=layer_cache.replayssm_g,
            beta_0=layer_cache.replayssm_beta,
            rawv_1=st.rawv_1[layer_idx],
            rawk_1=st.rawk_1[layer_idx],
            g_1=st.g_1[layer_idx],
            beta_1=st.beta_1[layer_idx],
            pending_accept_lens=st.pending_accept_lens,
            pending_parity=st.pending_parity,
            softplus_beta=1.0,
            softplus_threshold=20.0,
            use_qk_l2norm_in_kernel=True,
            **fused_kwargs,
        )
        if fused_ctx is not None and isinstance(out, tuple) and len(out) == 2:
            fused_ctx.out_fp8_tuple = out
            return out[0].view(*value.shape)
        return out

    gb.GDNAttnBackend._replayssm_fold_target_verify = _patched_replayssm_fold_target_verify

    # 2A) Patch gdn_replayssm_spec_fold.commit_gdn_replayssm_fold_after_verify directly
    # (spec_utils imports this lazily inside commit_mamba_states_after_verify, making this
    # airtight regardless of which worker module imported commit_mamba_states_after_verify!)
    orig_fold_commit = gfold.commit_gdn_replayssm_fold_after_verify

    def _patched_fold_commit(
        *,
        spec_state,
        state_batch_indices: torch.Tensor,
        accept_lens: torch.Tensor,
        last_correct_step_indices: torch.Tensor,
        mamba_track_indices: Optional[torch.Tensor] = None,
        mamba_steps_to_track: Optional[torch.Tensor] = None,
        null_block_id: int = -1,
    ) -> None:
        st = _lookup_deferred_by_spec_state(spec_state)
        if (
            st is not None
            and not st.last_verify_used_fallback
            and spec_state.temporal.dtype in _SUPPORTED_SSM_DTYPES
        ):
            commit_deferred_after_verify(
                spec_state=spec_state,
                state_batch_indices=state_batch_indices,
                accept_lens=accept_lens,
                last_correct_step_indices=last_correct_step_indices,
                mamba_track_indices=mamba_track_indices,
                mamba_steps_to_track=mamba_steps_to_track,
                null_block_id=null_block_id,
                deferred_state=st,
            )
            return
        try:
            return orig_fold_commit(
                spec_state=spec_state,
                state_batch_indices=state_batch_indices,
                accept_lens=accept_lens,
                last_correct_step_indices=last_correct_step_indices,
                mamba_track_indices=mamba_track_indices,
                mamba_steps_to_track=mamba_steps_to_track,
                null_block_id=null_block_id,
            )
        finally:
            if st is not None:
                st.last_verify_used_fallback = False

    gfold.commit_gdn_replayssm_fold_after_verify = _patched_fold_commit

    # 2B) Also patch commit_mamba_states_after_verify with the EXACT upstream signature
    # (target_worker, batch, accept_lens, accept_index, draft_token_num)
    orig_commit = su.commit_mamba_states_after_verify

    def _patched_commit_mamba_states_after_verify(
        target_worker,
        batch,
        accept_lens: torch.Tensor,
        accept_index: torch.Tensor,
        draft_token_num: int,
    ) -> None:
        model_runner = target_worker.model_runner
        req_pool = model_runner.req_to_token_pool
        mamba_pool = getattr(req_pool, "mamba_pool", None)
        if (
            mamba_pool is not None
            and getattr(mamba_pool, "replayssm_spec_fold", False)
            and not getattr(mamba_pool, "replayssm_is_kda", False)
        ):
            if batch.forward_mode.is_idle() or accept_index.numel() == 0:
                return
            st = getattr(mamba_pool, "_gdn_deferred_state", None)
            used_fallback = (
                bool(getattr(mamba_pool, "_gdn_deferred_verify_fallback", False))
                or (st is not None and bool(st.last_verify_used_fallback))
                or _is_tree_verify_batch(batch)
            )
            if used_fallback:
                if st is not None:
                    st.last_verify_used_fallback = True
                try:
                    return orig_commit(
                        target_worker, batch, accept_lens, accept_index, draft_token_num
                    )
                finally:
                    mamba_pool._gdn_deferred_verify_fallback = False
                    if st is not None:
                        st.last_verify_used_fallback = False
            spec_state = req_pool.get_speculative_mamba2_params_all_layers()
            if spec_state.temporal.dtype in _SUPPORTED_SSM_DTYPES:
                state_batch_indices = _translate_mamba_slots(
                    req_pool, req_pool.get_mamba_indices(batch.req_pool_indices)
                )
                track_indices = _translate_mamba_slots(
                    req_pool, batch.mamba_track_indices
                )
                last_correct_step_indices, mamba_steps_to_track = su._verify_commit_step_indices(
                    batch=batch,
                    accept_index=accept_index,
                    accept_lens=accept_lens,
                    draft_token_num=draft_token_num,
                )
                commit_deferred_after_verify(
                    mamba_pool=mamba_pool,
                    spec_state=spec_state,
                    state_batch_indices=state_batch_indices,
                    accept_lens=accept_lens,
                    last_correct_step_indices=last_correct_step_indices,
                    mamba_track_indices=track_indices,
                    mamba_steps_to_track=mamba_steps_to_track,
                    null_block_id=-1,
                )
                return
        return orig_commit(
            target_worker, batch, accept_lens, accept_index, draft_token_num
        )

    su.commit_mamba_states_after_verify = _patched_commit_mamba_states_after_verify
    for mod_name in (
        "sglang.srt.speculative.eagle_worker",
        "sglang.srt.speculative.eagle_worker_v2",
        "sglang.srt.speculative.eagle_worker_common",
    ):
        try:
            mod = __import__(mod_name, fromlist=["commit_mamba_states_after_verify"])
            if hasattr(mod, "commit_mamba_states_after_verify"):
                setattr(mod, "commit_mamba_states_after_verify", _patched_commit_mamba_states_after_verify)
        except Exception:
            pass

    def _zero_track_dests_for_non_verify(backend, forward_batch=None, bs_val=None) -> None:
        req_pool = getattr(backend, "req_to_token_pool", None)
        mamba_pool = getattr(req_pool, "mamba_pool", None)
        if mamba_pool is None or getattr(mamba_pool, "_gdn_deferred_state", None) is None:
            return
        meta = getattr(backend, "forward_metadata", None)
        track_idx = getattr(meta, "mamba_track_indices", None)
        if track_idx is None and forward_batch is not None:
            fb_track = getattr(forward_batch, "mamba_track_indices", None)
            if fb_track is not None:
                track_idx = _translate_mamba_slots(req_pool, fb_track)
        if track_idx is not None:
            if isinstance(bs_val, int) and getattr(track_idx, "ndim", 0) >= 1 and track_idx.shape[0] > bs_val:
                track_idx = track_idx[:bs_val]
            zero_pending_gdn_slots(mamba_pool, track_idx)
            return
        for dst_attr in ("track_ssm_h_dst", "track_ssm_final_dst"):
            dst = getattr(meta, dst_attr, None)
            if dst is not None and dst.numel() > 0:
                zero_pending_gdn_slots(mamba_pool, dst)

    # 3) Flush hooks once per batch on non-verify forward modes (init_forward_metadata) + pool copy/clear
    orig_init_meta = gb.GDNAttnBackend.init_forward_metadata

    def _patched_init_forward_metadata(self, forward_batch):
        if (not _GDN_CUDA_TRIED) and os.environ.get("SGLANG_GDN_VERIFY_CUDA", "0").strip() == "1":
            _get_gdn_verify_cuda_lib()
        if (not _GDN_V7_TRIED) and (
            os.environ.get("SGLANG_GDN_VERIFY_V7", "0").strip() == "1"
            or _is_track_fold_v2_enabled()
        ):
            _get_gdn_verify_v7_lib()
        res = orig_init_meta(self, forward_batch)
        fmode = forward_batch.forward_mode
        is_tree_verify = _is_tree_verify_batch(forward_batch)
        if (not fmode.is_idle()) and ((not fmode.is_target_verify()) or is_tree_verify):
            req_pool = getattr(self, "req_to_token_pool", None)
            _bind_allocator_to_mamba_pool(req_pool)
            mamba_pool = getattr(req_pool, "mamba_pool", None)
            if mamba_pool is not None and getattr(mamba_pool, "_gdn_deferred_state", None) is not None:
                meta = getattr(self, "forward_metadata", None)
                cache_idx = getattr(meta, "mamba_cache_indices", None)
                if cache_idx is not None:
                    flush_pending_gdn_slots(mamba_pool, cache_idx)
                _zero_track_dests_for_non_verify(self, forward_batch=forward_batch)
        return res

    gb.GDNAttnBackend.init_forward_metadata = _patched_init_forward_metadata

    if hasattr(gb.GDNAttnBackend, "init_forward_metadata_out_graph"):
        orig_init_out_graph = gb.GDNAttnBackend.init_forward_metadata_out_graph

        def _patched_init_forward_metadata_out_graph(self, forward_batch, in_capture: bool = False):
            res = orig_init_out_graph(self, forward_batch, in_capture=in_capture)
            if not in_capture:
                fmode = forward_batch.forward_mode
                is_tree_verify = _is_tree_verify_batch(forward_batch)
                if (not fmode.is_idle()) and ((not fmode.is_target_verify()) or is_tree_verify):
                    req_pool = getattr(self, "req_to_token_pool", None)
                    _bind_allocator_to_mamba_pool(req_pool)
                    mamba_pool = getattr(req_pool, "mamba_pool", None)
                    if mamba_pool is not None and getattr(mamba_pool, "_gdn_deferred_state", None) is not None:
                        meta = getattr(self, "forward_metadata", None)
                        cache_idx = getattr(meta, "mamba_cache_indices", None)
                        if cache_idx is not None:
                            flush_pending_gdn_slots(mamba_pool, cache_idx)
                        _zero_track_dests_for_non_verify(self, forward_batch=forward_batch)
            return res

        gb.GDNAttnBackend.init_forward_metadata_out_graph = _patched_init_forward_metadata_out_graph

    if hasattr(gb.GDNAttnBackend, "init_forward_metadata_replay_cuda_graph"):
        orig_init_replay_cg = gb.GDNAttnBackend.init_forward_metadata_replay_cuda_graph

        def _patched_init_forward_metadata_replay_cuda_graph(self, *args, **kwargs):
            res = orig_init_replay_cg(self, *args, **kwargs)
            fmode = kwargs.get("forward_mode")
            if fmode is None and len(args) >= 6:
                fmode = args[5]
            fb = kwargs.get("forward_batch")
            if fmode is None and fb is not None:
                fmode = getattr(fb, "forward_mode", None)
            spec_info = kwargs.get("spec_info", args[6] if len(args) >= 7 else None)
            is_tree_verify = bool(
                spec_info is not None
                and (
                    getattr(spec_info, "retrieve_parent_token", None) is not None
                    or getattr(spec_info, "topk", 1) > 1
                )
            )
            should_flush = (
                fmode is None
                or ((not fmode.is_idle()) and ((not fmode.is_target_verify()) or is_tree_verify))
            )
            if should_flush:
                req_pool = getattr(self, "req_to_token_pool", None)
                _bind_allocator_to_mamba_pool(req_pool)
                mamba_pool = getattr(req_pool, "mamba_pool", None)
                if mamba_pool is not None and getattr(mamba_pool, "_gdn_deferred_state", None) is not None:
                    bs_val = kwargs.get("bs", args[0] if len(args) >= 1 else None)
                    meta = getattr(self, "forward_metadata", None)
                    cache_idx = getattr(meta, "mamba_cache_indices", None)
                    if cache_idx is not None:
                        slots = (
                            cache_idx[:bs_val]
                            if (isinstance(bs_val, int) and cache_idx.shape[0] > bs_val)
                            else cache_idx
                        )
                        flush_pending_gdn_slots(mamba_pool, slots)
                    else:
                        req_idx = kwargs.get("req_pool_indices", args[1] if len(args) >= 2 else None)
                        if req_idx is not None and hasattr(req_pool, "get_mamba_indices"):
                            r_sub = (
                                req_idx[:bs_val]
                                if (isinstance(bs_val, int) and req_idx.shape[0] > bs_val)
                                else req_idx
                            )
                            flush_pending_gdn_slots(
                                mamba_pool,
                                _translate_mamba_slots(
                                    req_pool, req_pool.get_mamba_indices(r_sub)
                                ),
                            )
                    _zero_track_dests_for_non_verify(self, forward_batch=fb, bs_val=bs_val)
            return res

        gb.GDNAttnBackend.init_forward_metadata_replay_cuda_graph = (
            _patched_init_forward_metadata_replay_cuda_graph
        )

    orig_copy_from = mp.MambaPool.copy_from

    def _patched_copy_from(self, src_indices: torch.Tensor, dst_indices: torch.Tensor):
        _validate_cow_indices(src_indices, dst_indices)
        debug = getattr(self, "debug_memory_pool", False)
        if debug and getattr(self, "replayssm_write_pos", None) is not None:
            assert bool((self.replayssm_write_pos[src_indices] == 0).all()), "unflushed COW source"
        if debug and self._should_fuse_slot_ops():
            assert set(src_indices.tolist()).isdisjoint(dst_indices.tolist()), "overlapping COW slots"
        if getattr(self, "_gdn_deferred_state", None) is not None:
            dev = self._gdn_deferred_state.pending_accept_lens.device
            flush_pending_gdn_slots(self, src_indices.to(dev))
            zero_pending_gdn_slots(self, dst_indices.to(dev))
        cache = getattr(self, "mamba_cache", None)
        if cache is None or not cache.temporal.is_cuda:
            return orig_copy_from(self, src_indices, dst_indices)
        if src_indices.numel() == 1 and src_indices.is_contiguous() and dst_indices.is_contiguous():
            # A singleton has no cross-row read-after-write hazard.
            if all(buf.is_contiguous() for buf in cache.conv) and src_indices.device == dst_indices.device == cache.temporal.device:
                return orig_copy_from(self, src_indices, dst_indices)
        _copy_state_slots((*cache.conv, cache.temporal), src_indices, dst_indices)
        for cursor in ("replayssm_write_pos", "replayssm_cache_base", "replayssm_is_flush"):
            buf = getattr(self, cursor, None)
            if buf is not None:
                buf[dst_indices] = 0

    mp.MambaPool.copy_from = _patched_copy_from

    orig_clear_slots = mp.MambaPool.clear_slots

    def _patched_clear_slots(self, indices: torch.Tensor):
        if getattr(self, "_gdn_deferred_state", None) is not None:
            zero_pending_gdn_slots(self, indices)
        return orig_clear_slots(self, indices)

    mp.MambaPool.clear_slots = _patched_clear_slots

    if hasattr(mp.MambaPool, "clear"):
        orig_clear = mp.MambaPool.clear

        def _patched_clear(self):
            _zero_all_pending_gdn_state(self)
            return orig_clear(self)

        mp.MambaPool.clear = _patched_clear

    orig_get_cpu = mp.MambaPool.get_cpu_copy

    def _patched_get_cpu_copy(self, indices):
        if getattr(self, "_gdn_deferred_state", None) is not None:
            idx_t = (
                indices
                if isinstance(indices, torch.Tensor)
                else torch.tensor(indices, dtype=torch.int64, device=self._gdn_deferred_state.pending_accept_lens.device)
            )
            flush_pending_gdn_slots(self, idx_t)
        return orig_get_cpu(self, indices)

    mp.MambaPool.get_cpu_copy = _patched_get_cpu_copy

    if hasattr(mp.MambaPool, "load_cpu_copy"):
        orig_load_cpu = mp.MambaPool.load_cpu_copy

        def _patched_load_cpu_copy(self, mamba_cache_cpu, indices):
            if getattr(self, "_gdn_deferred_state", None) is not None:
                idx_t = (
                    indices
                    if isinstance(indices, torch.Tensor)
                    else torch.tensor(indices, dtype=torch.int64, device=self._gdn_deferred_state.pending_accept_lens.device)
                )
                zero_pending_gdn_slots(self, idx_t)
            return orig_load_cpu(self, mamba_cache_cpu, indices)

        mp.MambaPool.load_cpu_copy = _patched_load_cpu_copy

    _install_hybrid_req_pool_hooks(mp)
    _install_mamba_allocator_hooks()
    _install_mamba_checkpoint_pool_hooks(mp)

    _cuda_want = os.environ.get("SGLANG_GDN_VERIFY_CUDA", "0").strip() == "1"
    _INSTALLED = True
    logger.warning(
        "[gdn_deferred_commit] Installed GDN Single-Pass Deferred Commit (3x -> 2x FP32 SSM traffic, cuda_verify_enabled=%s, lazy_load=True)",
        _cuda_want,
    )
    return True


_CKPT_COMMIT_SRC_PARAM_NAMES = (
    "src_indices",
    "pool_indices",
    "active_indices",
    "active_slots",
    "src_slots",
    "mamba_indices",
    "src_slot",
    "active_slot",
    "src_idx",
    "pool_idx",
    "indices",
)

_CKPT_RESTORE_DST_PARAM_NAMES = (
    "dst_indices",
    "pool_indices",
    "active_indices",
    "active_slots",
    "dst_slots",
    "target_indices",
    "mamba_indices",
    "dst_slot",
    "active_slot",
    "dst_idx",
    "pool_idx",
    "indices",
)

_CKPT_POOL_ARG_NAMES = ("mamba_pool", "active_pool", "pool", "src_pool", "dst_pool")
_CKPT_POOL_ATTR_NAMES = (
    "mamba_pool",
    "_mamba_pool",
    "active_pool",
    "_active_pool",
    "pool",
    "_pool",
    "src_pool",
    "dst_pool",
)


def _discover_mamba_checkpoint_pool_classes(mp_mod) -> list[type]:
    """Import-guarded discovery of SGLang MambaCheckpointPool classes (no-op on older SGLang)."""
    classes: list[type] = []
    seen: set[type] = set()

    def _add(cls) -> None:
        if isinstance(cls, type) and cls not in seen:
            seen.add(cls)
            classes.append(cls)

    for attr_name in ("MambaCheckpointPool", "MambaInt8CheckpointPool"):
        _add(getattr(mp_mod, attr_name, None))

    for mod_name in (
        "sglang.srt.mem_cache.mamba_checkpoint_pool",
        "sglang.srt.mem_cache.mamba_int8_checkpoint_pool",
        "sglang.srt.mem_cache.mamba_pool",
    ):
        try:
            cmod = __import__(mod_name, fromlist=["MambaCheckpointPool", "MambaInt8CheckpointPool"])
        except ImportError:
            continue
        for attr_name in ("MambaCheckpointPool", "MambaInt8CheckpointPool"):
            _add(getattr(cmod, attr_name, None))

    return classes


def _resolve_mamba_pools_for_ckpt(ckpt_pool, args: tuple, kwargs: dict) -> list[object]:
    """Resolve the active MambaPool(s) with deferred GDN state associated with a checkpoint op."""
    found: list[object] = []
    seen_ids: set[int] = set()

    def _maybe_add(obj) -> None:
        if obj is not None and getattr(obj, "_gdn_deferred_state", None) is not None:
            oid = id(obj)
            if oid not in seen_ids:
                seen_ids.add(oid)
                found.append(obj)

    for k in _CKPT_POOL_ARG_NAMES:
        if k in kwargs:
            _maybe_add(kwargs[k])
    for arg in args:
        _maybe_add(arg)
    if found:
        return found

    for attr in _CKPT_POOL_ATTR_NAMES:
        _maybe_add(getattr(ckpt_pool, attr, None))
    if found:
        return found

    cache = getattr(ckpt_pool, "mamba_cache", None)
    temporal = getattr(cache, "temporal", None) if cache is not None else getattr(ckpt_pool, "temporal", None)
    if temporal is not None and hasattr(temporal, "data_ptr"):
        _maybe_add(_DEFERRED_POOL_BY_TEMPORAL_PTR.get(int(temporal.data_ptr())))
    if found:
        return found

    for pool in list(_DEFERRED_POOL_BY_TEMPORAL_PTR.values()):
        _maybe_add(pool)
    return found


def _extract_ckpt_slot_indices(
    orig_fn,
    ckpt_pool,
    args: tuple,
    kwargs: dict,
    param_names: tuple[str, ...],
):
    """Extract slot indices from kwargs or signature-bound positional args; return None if ambiguous."""
    for name in param_names:
        if name in kwargs and kwargs[name] is not None:
            return kwargs[name]
    try:
        sig = inspect.signature(orig_fn)
        bound = sig.bind_partial(ckpt_pool, *args, **kwargs)
        for name in param_names:
            val = bound.arguments.get(name)
            if val is not None:
                return val
    except (ValueError, TypeError):
        pass
    return None


def _coerce_slot_indices(raw, device) -> Optional[torch.Tensor]:
    """Convert an identified slot index argument into a 1-D tensor on `device`, or None if invalid."""
    if raw is None:
        return None
    if isinstance(raw, torch.Tensor):
        t = raw.to(device)
        if getattr(t, "ndim", 1) == 0:
            if hasattr(t, "reshape"):
                t = t.reshape(1)
            elif hasattr(t, "unsqueeze"):
                t = t.unsqueeze(0)
        return t
    if isinstance(raw, int) and not isinstance(raw, bool):
        return torch.tensor([raw], dtype=torch.int64, device=device)
    if isinstance(raw, (list, tuple)):
        if all(isinstance(x, int) and not isinstance(x, bool) for x in raw):
            return torch.tensor(list(raw), dtype=torch.int64, device=device)
    return None


def _install_mamba_checkpoint_pool_hooks(mp_mod) -> int:
    """Install flush-before-commit and zero-after-restore hooks on SGLang MambaCheckpointPool."""
    ckpt_classes = _discover_mamba_checkpoint_pool_classes(mp_mod)
    total_hooked = 0

    for ckpt_cls in ckpt_classes:
        hooked_methods: list[str] = []

        for commit_name in ("commit_from_pool", "store_from_active"):
            orig_commit_fn = getattr(ckpt_cls, commit_name, None)
            if not callable(orig_commit_fn) or getattr(orig_commit_fn, "_gdn_deferred_patched", False):
                continue

            def _make_commit_wrapper(orig_fn):
                def _wrapped_commit(self, *args, **kwargs):
                    pools = _resolve_mamba_pools_for_ckpt(self, args, kwargs)
                    if pools:
                        raw_idx = _extract_ckpt_slot_indices(
                            orig_fn, self, args, kwargs, _CKPT_COMMIT_SRC_PARAM_NAMES
                        )
                        for mamba_pool in pools:
                            dev = mamba_pool._gdn_deferred_state.pending_accept_lens.device
                            idx_t = _coerce_slot_indices(raw_idx, dev)
                            if idx_t is not None:
                                flush_pending_gdn_slots(mamba_pool, idx_t)
                            else:
                                flush_all_pending_gdn_slots(mamba_pool)
                    return orig_fn(self, *args, **kwargs)

                _wrapped_commit._gdn_deferred_patched = True
                return _wrapped_commit

            setattr(ckpt_cls, commit_name, _make_commit_wrapper(orig_commit_fn))
            hooked_methods.append(commit_name)

        for restore_name in ("copy_to_pool", "restore_to_active", "load_to_active"):
            orig_restore_fn = getattr(ckpt_cls, restore_name, None)
            if not callable(orig_restore_fn) or getattr(orig_restore_fn, "_gdn_deferred_patched", False):
                continue

            def _make_restore_wrapper(orig_fn):
                def _wrapped_restore(self, *args, **kwargs):
                    pools = _resolve_mamba_pools_for_ckpt(self, args, kwargs)
                    if not pools:
                        return orig_fn(self, *args, **kwargs)
                    raw_idx = _extract_ckpt_slot_indices(
                        orig_fn, self, args, kwargs, _CKPT_RESTORE_DST_PARAM_NAMES
                    )
                    resolved_pairs: list[tuple[object, torch.Tensor]] = []
                    ambiguous = False
                    for mamba_pool in pools:
                        dev = mamba_pool._gdn_deferred_state.pending_accept_lens.device
                        idx_t = _coerce_slot_indices(raw_idx, dev)
                        if idx_t is None:
                            ambiguous = True
                            break
                        resolved_pairs.append((mamba_pool, idx_t))
                    if ambiguous:
                        # Flush all live pending commits BEFORE restore so no other slot
                        # loses uncommitted steps AND no stale pending marker remains on
                        # whichever destination slot(s) orig_fn overwrites.
                        for mamba_pool in pools:
                            flush_all_pending_gdn_slots(mamba_pool)
                        return orig_fn(self, *args, **kwargs)
                    res = orig_fn(self, *args, **kwargs)
                    for mamba_pool, idx_t in resolved_pairs:
                        zero_pending_gdn_slots(mamba_pool, idx_t)
                    return res

                _wrapped_restore._gdn_deferred_patched = True
                return _wrapped_restore

            setattr(ckpt_cls, restore_name, _make_restore_wrapper(orig_restore_fn))
            hooked_methods.append(restore_name)

        if hooked_methods:
            total_hooked += len(hooked_methods)
            logger.warning(
                "[gdn_deferred_commit] Installed MambaCheckpointPool hooks on %s (%s)",
                ckpt_cls.__name__,
                ", ".join(hooked_methods),
            )

    return total_hooked


def _zero_slot_arg(req_pool, mamba_pool, raw_slots) -> None:
    """Zero pending_accept_lens for `raw_slots` (Tensor, int, or int seq), translating virtual indices if needed."""
    if raw_slots is None or mamba_pool is None:
        return
    st = getattr(mamba_pool, "_gdn_deferred_state", None)
    if st is None:
        return
    if isinstance(raw_slots, torch.Tensor):
        if raw_slots.numel() == 0:
            return
        idx_t = raw_slots
    else:
        idx_t = _coerce_slot_indices(raw_slots, st.pending_accept_lens.device)
        if idx_t is None or idx_t.numel() == 0:
            return
    phys = _translate_mamba_slots(req_pool, idx_t)
    zero_pending_gdn_slots(mamba_pool, phys)


def _install_hybrid_req_pool_hooks(mp_mod) -> int:
    """Install lifecycle hooks on SGLang HybridReqToTokenPool (clear, free_mamba_cache, _alloc_ping_pong_buffer, _init_mamba_pool).

    Prevents zombie `pending_accept_lens[slot] > 0` from surviving `/flush_cache`
    (where SGLang 0.5.23 `MambaPool` has no `.clear()`, only `HybridReqToTokenPool.clear()`),
    request completion (`free_mamba_cache`), or ping-pong track slot allocation.
    Zero CPU-GPU syncs and CUDA-Graph safe.
    """
    hybrid_cls = getattr(mp_mod, "HybridReqToTokenPool", None)
    if not isinstance(hybrid_cls, type):
        return 0

    hooked_methods: list[str] = []

    orig_init_mamba = getattr(hybrid_cls, "_init_mamba_pool", None)
    if callable(orig_init_mamba) and not getattr(orig_init_mamba, "_gdn_deferred_patched", False):
        def _patched_init_mamba_pool(self, *args, **kwargs):
            res = orig_init_mamba(self, *args, **kwargs)
            _bind_allocator_to_mamba_pool(self)
            return res

        _patched_init_mamba_pool._gdn_deferred_patched = True
        hybrid_cls._init_mamba_pool = _patched_init_mamba_pool
        hooked_methods.append("_init_mamba_pool")

    orig_clear = getattr(hybrid_cls, "clear", None)
    if callable(orig_clear) and not getattr(orig_clear, "_gdn_deferred_patched", False):
        def _patched_hybrid_clear(self, *args, **kwargs):
            _bind_allocator_to_mamba_pool(self)
            _zero_all_pending_gdn_state(getattr(self, "mamba_pool", None))
            return orig_clear(self, *args, **kwargs)

        _patched_hybrid_clear._gdn_deferred_patched = True
        hybrid_cls.clear = _patched_hybrid_clear
        hooked_methods.append("clear")

    orig_free_mamba = getattr(hybrid_cls, "free_mamba_cache", None)
    if callable(orig_free_mamba) and not getattr(orig_free_mamba, "_gdn_deferred_patched", False):
        def _patched_free_mamba_cache(self, req, *args, **kwargs):
            _bind_allocator_to_mamba_pool(self)
            mamba_pool = getattr(self, "mamba_pool", None)
            if mamba_pool is not None and getattr(mamba_pool, "_gdn_deferred_state", None) is not None:
                alloc = getattr(self, "mamba_allocator", None)
                alloc_free_fn = getattr(type(alloc), "free", None) if alloc is not None else None
                alloc_handles_free = bool(
                    alloc is not None
                    and getattr(alloc_free_fn, "_gdn_deferred_patched", False)
                    and getattr(alloc, "_gdn_deferred_mamba_pool", None) is mamba_pool
                )
                if not alloc_handles_free:
                    # Fallback when mamba_allocator is custom/mocked or lacks a patched free():
                    # zero active slot and any unkept ping-pong track slots before orig_free_mamba.
                    req_pool_idx = getattr(req, "req_pool_idx", None)
                    active_slot = getattr(req, "mamba_pool_idx", None)
                    if active_slot is None and req_pool_idx is not None:
                        idx_map = getattr(self, "req_index_to_mamba_index_mapping", None)
                        if idx_map is not None:
                            active_slot = idx_map[req_pool_idx]
                    _zero_slot_arg(self, mamba_pool, active_slot)

                    pp = getattr(req, "mamba_ping_pong_track_buffer", None)
                    if pp is None and req_pool_idx is not None:
                        pp_map = getattr(self, "req_index_to_mamba_ping_pong_track_buffer_mapping", None)
                        if pp_map is not None:
                            pp = pp_map[req_pool_idx]
                    keep = kwargs.get(
                        "mamba_ping_pong_track_buffer_to_keep",
                        args[0] if len(args) >= 1 else None,
                    )
                    if pp is not None:
                        if keep is None:
                            _zero_slot_arg(self, mamba_pool, pp)
                        elif isinstance(keep, int) and not isinstance(keep, bool) and keep in (0, 1):
                            if isinstance(pp, torch.Tensor):
                                if pp.numel() == 2:
                                    flat_pp = pp.reshape(-1)
                                    idx_to_free = 1 - keep
                                    _zero_slot_arg(self, mamba_pool, flat_pp[idx_to_free : idx_to_free + 1])
                            elif isinstance(pp, (list, tuple)) and len(pp) == 2:
                                _zero_slot_arg(self, mamba_pool, [pp[1 - keep]])
            return orig_free_mamba(self, req, *args, **kwargs)

        _patched_free_mamba_cache._gdn_deferred_patched = True
        hybrid_cls.free_mamba_cache = _patched_free_mamba_cache
        hooked_methods.append("free_mamba_cache")

    orig_alloc_pp = getattr(hybrid_cls, "_alloc_ping_pong_buffer", None)
    if callable(orig_alloc_pp) and not getattr(orig_alloc_pp, "_gdn_deferred_patched", False):
        def _patched_alloc_ping_pong_buffer(self, req, *args, **kwargs):
            res = orig_alloc_pp(self, req, *args, **kwargs)
            _bind_allocator_to_mamba_pool(self)
            mamba_pool = getattr(self, "mamba_pool", None)
            if mamba_pool is not None and getattr(mamba_pool, "_gdn_deferred_state", None) is not None:
                pp = getattr(req, "mamba_ping_pong_track_buffer", None)
                if pp is None:
                    req_pool_idx = getattr(req, "req_pool_idx", None)
                    pp_map = getattr(self, "req_index_to_mamba_ping_pong_track_buffer_mapping", None)
                    if req_pool_idx is not None and pp_map is not None:
                        pp = pp_map[req_pool_idx]
                _zero_slot_arg(self, mamba_pool, pp)
            return res

        _patched_alloc_ping_pong_buffer._gdn_deferred_patched = True
        hybrid_cls._alloc_ping_pong_buffer = _patched_alloc_ping_pong_buffer
        hooked_methods.append("_alloc_ping_pong_buffer")

    orig_alloc = getattr(hybrid_cls, "alloc", None)
    if callable(orig_alloc) and not getattr(orig_alloc, "_gdn_deferred_patched", False):
        def _patched_hybrid_alloc(self, *args, **kwargs):
            reqs_arg = kwargs.get("reqs", args[0] if len(args) >= 1 else None)
            fresh_reqs = (
                [r for r in reqs_arg if getattr(r, "mamba_pool_idx", None) is None]
                if isinstance(reqs_arg, (list, tuple))
                else []
            )
            res = orig_alloc(self, *args, **kwargs)
            _bind_allocator_to_mamba_pool(self)
            if res is not None and fresh_reqs:
                mamba_pool = getattr(self, "mamba_pool", None)
                if mamba_pool is not None and getattr(mamba_pool, "_gdn_deferred_state", None) is not None:
                    fresh_slots = [
                        r.mamba_pool_idx
                        for r in fresh_reqs
                        if getattr(r, "mamba_pool_idx", None) is not None
                    ]
                    if len(fresh_slots) == 1:
                        _zero_slot_arg(self, mamba_pool, fresh_slots[0])
                    elif fresh_slots:
                        if all(isinstance(s, torch.Tensor) for s in fresh_slots) and hasattr(torch, "stack"):
                            try:
                                stacked = torch.stack([s.reshape(()) for s in fresh_slots])
                            except Exception:
                                stacked = None
                        else:
                            stacked = None
                        if stacked is not None:
                            _zero_slot_arg(self, mamba_pool, stacked)
                        else:
                            for s in fresh_slots:
                                _zero_slot_arg(self, mamba_pool, s)
            return res

        _patched_hybrid_alloc._gdn_deferred_patched = True
        hybrid_cls.alloc = _patched_hybrid_alloc
        hooked_methods.append("alloc")

    orig_set_pp = getattr(hybrid_cls, "set_mamba_ping_pong_slot", None)
    if callable(orig_set_pp) and not getattr(orig_set_pp, "_gdn_deferred_patched", False):
        def _patched_set_mamba_ping_pong_slot(self, req, idx, value, *args, **kwargs):
            res = orig_set_pp(self, req, idx, value, *args, **kwargs)
            _bind_allocator_to_mamba_pool(self)
            mamba_pool = getattr(self, "mamba_pool", None)
            if (
                mamba_pool is not None
                and getattr(mamba_pool, "_gdn_deferred_state", None) is not None
                and value is not None
            ):
                _zero_slot_arg(self, mamba_pool, value)
            return res

        _patched_set_mamba_ping_pong_slot._gdn_deferred_patched = True
        hybrid_cls.set_mamba_ping_pong_slot = _patched_set_mamba_ping_pong_slot
        hooked_methods.append("set_mamba_ping_pong_slot")

    if hooked_methods:
        logger.warning(
            "[gdn_deferred_commit] Installed HybridReqToTokenPool hooks (%s)",
            ", ".join(hooked_methods),
        )
    return len(hooked_methods)


def _discover_mamba_allocator_classes() -> list[type]:
    """Import-guarded discovery of SGLang MambaSlotAllocator / UnifiedMambaSlotAllocator classes."""
    classes: list[type] = []
    seen: set[type] = set()

    def _add(cls) -> None:
        if isinstance(cls, type) and cls not in seen:
            seen.add(cls)
            classes.append(cls)

    candidates = (
        ("sglang.srt.mem_cache.allocator.mamba", ("MambaSlotAllocator",)),
        ("sglang.srt.mem_cache.allocator", ("MambaSlotAllocator",)),
        ("sglang.srt.mem_cache.unified_memory_pool", ("UnifiedMambaSlotAllocator",)),
    )
    for mod_name, attr_names in candidates:
        try:
            mod = __import__(mod_name, fromlist=list(attr_names))
        except ImportError:
            continue
        for attr_name in attr_names:
            _add(getattr(mod, attr_name, None))

    return classes


def _install_mamba_allocator_hooks() -> int:
    """Install `free` and `clear` hooks on MambaSlotAllocator / UnifiedMambaSlotAllocator.

    Zeroes `pending_accept_lens[slot]` BEFORE `orig_free` (critical for
    `UnifiedMambaSlotAllocator` so virtual->physical slot translation is still valid)
    and wipes all deferred state on `clear()`. Covers both request completion and
    `MambaRadixCache` eviction with zero CPU-GPU syncs.
    """
    alloc_classes = _discover_mamba_allocator_classes()
    total_hooked = 0

    for alloc_cls in alloc_classes:
        hooked_methods: list[str] = []

        orig_free = getattr(alloc_cls, "free", None)
        if callable(orig_free) and not getattr(orig_free, "_gdn_deferred_patched", False):
            def _make_free_wrapper(orig_fn):
                def _patched_alloc_free(self, free_index, *args, **kwargs):
                    mamba_pool = getattr(self, "_gdn_deferred_mamba_pool", None)
                    if mamba_pool is not None and free_index is not None:
                        req_pool = getattr(self, "_gdn_deferred_req_pool", None)
                        _zero_slot_arg(req_pool, mamba_pool, free_index)
                    return orig_fn(self, free_index, *args, **kwargs)

                _patched_alloc_free._gdn_deferred_patched = True
                return _patched_alloc_free

            alloc_cls.free = _make_free_wrapper(orig_free)
            hooked_methods.append("free")

        orig_clear = getattr(alloc_cls, "clear", None)
        if callable(orig_clear) and not getattr(orig_clear, "_gdn_deferred_patched", False):
            def _make_clear_wrapper(orig_fn):
                def _patched_alloc_clear(self, *args, **kwargs):
                    _zero_all_pending_gdn_state(getattr(self, "_gdn_deferred_mamba_pool", None))
                    return orig_fn(self, *args, **kwargs)

                _patched_alloc_clear._gdn_deferred_patched = True
                return _patched_alloc_clear

            alloc_cls.clear = _make_clear_wrapper(orig_clear)
            hooked_methods.append("clear")

        if hooked_methods:
            total_hooked += len(hooked_methods)
            logger.warning(
                "[gdn_deferred_commit] Installed MambaSlotAllocator hooks on %s (%s)",
                alloc_cls.__name__,
                ", ".join(hooked_methods),
            )

    return total_hooked

