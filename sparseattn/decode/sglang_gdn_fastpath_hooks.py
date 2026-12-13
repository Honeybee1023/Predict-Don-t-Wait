"""General Qwen3.5 / Qwen3.8 GatedDeltaNet (GDN) Fastpath Hooks.

Self-contained, sparse-indexer-free extraction (Upstream SGLang PR #4 prep) of:
1. Native CUDA fastpath library loader (`_get_fastpath_cuda_lib`) for
   `fastpath_cuda.cu` (`conv1d_verify_w4_silu` & `rms_norm_gated_v128`).
2. 48-layer GDN single-GEMM input projection fusion (`_fuse_gdn_modules_in_tree`,
   `_fused_single_qkvzba_split_kernel`, `fused_single_qkvzba_split`) plus
   optional post-input-proj / post-core hooks (`set_post_gdn_input_proj_hook`,
   `set_post_gdn_core_hook`).
3. Zero-copy GDN TARGET_VERIFY hooks (`_install_zerocopy_gdn_verify_hooks`,
   `fast_causal_conv1d_verify_w4_silu`, `rms_norm_gated_strided_z`).
4. GDN 4-warp coalesced ReplaySSM fold launch patch (`_patch_gdn_replayssm_fold`).
5. Standalone BF16 GDN `in_proj_ba` FastBA dispatch patch (`_patch_gdn_fast_ba_in_tree`).
6. 132-CTA GDN Track-Fold V2 enablement and dispatch (`_patch_gdn_track_fold_v2`,
   `dispatch_gdn_track_fold_v2`).

Zero imports from `sglang_qwen38_sparse.py` or any sparse-attention indexer module.
"""

from __future__ import annotations

import ctypes
import logging
import os
from pathlib import Path
from typing import Optional

import torch
from torch import Tensor, nn
import torch.nn.functional as F
import triton
import triton.language as tl

from sparseattn.decode._cuda_jit import build_and_load_cuda_file

logger = logging.getLogger(__name__)

__all__ = [
    "_FASTPATH_CUDA_LIB",
    "_FASTPATH_CUDA_TRIED",
    "_LOGGED_FIRST_CONV1D_CUDA",
    "_LOGGED_FIRST_RMSNORM_CUDA",
    "_get_fastpath_cuda_lib",
    "_fused_single_qkvzba_split_kernel",
    "fused_single_qkvzba_split",
    "_POST_GDN_INPUT_PROJ_HOOK",
    "_POST_GDN_CORE_HOOK",
    "set_post_gdn_input_proj_hook",
    "set_post_gdn_core_hook",
    "_fuse_gdn_modules_in_tree",
    "_ZEROCOPY_GDN_VERIFY_ACTIVE",
    "_ZEROCOPY_GDN_HOOKS_INSTALLED",
    "_rms_norm_gated_strided_z_kernel",
    "rms_norm_gated_strided_z",
    "_fast_causal_conv1d_verify_w4_silu_kernel",
    "fast_causal_conv1d_verify_w4_silu",
    "_install_zerocopy_gdn_verify_hooks",
    "_patch_gdn_replayssm_fold",
    "_FAST_BA_TUPLE_LINEAR_CLASSES",
    "_patch_gdn_fast_ba_in_tree",
    "_patch_gdn_track_fold_v2",
    "dispatch_gdn_track_fold_v2",
]

_FASTPATH_CUDA_LIB: Optional[ctypes.CDLL] = None
_FASTPATH_CUDA_TRIED = False
_LOGGED_FIRST_CONV1D_CUDA = False
_LOGGED_FIRST_RMSNORM_CUDA = False


def _configure_fastpath_cuda_lib(lib: ctypes.CDLL) -> ctypes.CDLL:
    lib.launch_conv1d_verify_w4_silu_cuda.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int64, ctypes.c_int64,
        ctypes.c_int64, ctypes.c_int64,
        ctypes.c_int64, ctypes.c_int64,
        ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
        ctypes.c_int64, ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64, ctypes.c_int64,
        ctypes.c_void_p,
    ]
    lib.launch_conv1d_verify_w4_silu_cuda.restype = ctypes.c_int
    lib.launch_rms_norm_gated_v128_cuda.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
        ctypes.c_int, ctypes.c_int,
        ctypes.c_float, ctypes.c_int,
        ctypes.c_void_p,
    ]
    lib.launch_rms_norm_gated_v128_cuda.restype = ctypes.c_int
    lib.launch_rms_norm_gated_v128_fp8.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64,
        ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_void_p,
    ]
    lib.launch_rms_norm_gated_v128_fp8.restype = ctypes.c_int
    return lib


def _get_fastpath_cuda_lib() -> Optional[ctypes.CDLL]:
    """Compile (once, file-locked) and load `fastpath_cuda.cu` without --use_fast_math."""
    global _FASTPATH_CUDA_LIB, _FASTPATH_CUDA_TRIED
    if _FASTPATH_CUDA_TRIED:
        return _FASTPATH_CUDA_LIB
    _FASTPATH_CUDA_TRIED = True
    src = Path(__file__).with_name("fastpath_cuda.cu")
    if not src.exists():
        logger.warning("[fastpath] %s not found; falling back to Triton", src)
        return None
    try:
        cap = torch.cuda.get_device_capability() if torch.cuda.is_available() else (9, 0)
        arch = "sm_90a" if cap == (9, 0) else f"sm_{cap[0]}{cap[1]}"
        cache_dir = Path(os.environ.get("FASTPATH_CUDA_CACHE_DIR", "/tmp/fastpath_cuda_cache"))
        lib, _ = build_and_load_cuda_file(
            f"fastpath_{arch}",
            src,
            build_dir=cache_dir,
            extra_nvcc_flags=(),
            arch=arch,
            allow_fast_math=False,
            configure_fn=_configure_fastpath_cuda_lib,
        )
        _FASTPATH_CUDA_LIB = lib
        logger.warning("[fastpath] Loaded native CUDA conv1d+rmsnorm_gated library from %s", cache_dir)
    except Exception as e:
        logger.warning("[fastpath] Native CUDA build/load failed (%s); using Triton", e)
        _FASTPATH_CUDA_LIB = None
    return _FASTPATH_CUDA_LIB


@triton.jit
def _fused_single_qkvzba_split_kernel(
    MIXED_QKV,
    Z_OUT,
    B_OUT,
    A_OUT,
    QKVZBA_IN,
    NUM_HEADS_QK: tl.constexpr,
    NUM_HEADS_V: tl.constexpr,
    HEAD_QK: tl.constexpr,
    HEAD_V: tl.constexpr,
):
    i_bs = tl.program_id(0).to(tl.int64)
    i_qk = tl.program_id(1)

    V_PER_GROUP: tl.constexpr = NUM_HEADS_V // NUM_HEADS_QK
    TOTAL_Q: tl.constexpr = NUM_HEADS_QK * HEAD_QK
    TOTAL_K: tl.constexpr = NUM_HEADS_QK * HEAD_QK
    TOTAL_V: tl.constexpr = NUM_HEADS_V * HEAD_V
    TOTAL_QKVZ: tl.constexpr = TOTAL_Q + TOTAL_K + TOTAL_V + TOTAL_V
    TOTAL_BA: tl.constexpr = NUM_HEADS_V * 2
    ROW_STRIDE: tl.constexpr = TOTAL_QKVZ + TOTAL_BA
    QKV_DIM_T: tl.constexpr = TOTAL_Q + TOTAL_K + TOTAL_V

    in_row = QKVZBA_IN + i_bs * ROW_STRIDE
    out_qkv_row = MIXED_QKV + i_bs * QKV_DIM_T
    offs_hk = tl.arange(0, HEAD_QK)
    tl.store(out_qkv_row + i_qk * HEAD_QK + offs_hk, tl.load(in_row + i_qk * HEAD_QK + offs_hk))
    tl.store(
        out_qkv_row + TOTAL_Q + i_qk * HEAD_QK + offs_hk,
        tl.load(in_row + TOTAL_Q + i_qk * HEAD_QK + offs_hk),
    )

    offs_hv = tl.arange(0, HEAD_V)
    for i in tl.static_range(V_PER_GROUP):
        v_head_idx = i_qk * V_PER_GROUP + i
        v_col_off = v_head_idx * HEAD_V + offs_hv
        tl.store(
            out_qkv_row + TOTAL_Q + TOTAL_K + v_col_off,
            tl.load(in_row + TOTAL_Q + TOTAL_K + v_col_off),
        )
        tl.store(
            Z_OUT + i_bs * TOTAL_V + v_col_off,
            tl.load(in_row + TOTAL_Q + TOTAL_K + TOTAL_V + v_col_off),
        )

    ba_base = in_row + TOTAL_QKVZ
    for i in tl.static_range(V_PER_GROUP):
        off = i_qk * V_PER_GROUP + i
        tl.store(B_OUT + i_bs * NUM_HEADS_V + off, tl.load(ba_base + off))
        tl.store(A_OUT + i_bs * NUM_HEADS_V + off, tl.load(ba_base + NUM_HEADS_V + off))


def fused_single_qkvzba_split(
    qkvzba: Tensor,
    num_heads_qk: int,
    num_heads_v: int,
    head_qk: int,
    head_v: int,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    n_tok = qkvzba.shape[0]
    qkv_dim_t = num_heads_qk * head_qk * 2 + num_heads_v * head_v
    mixed_qkv = torch.empty((n_tok, qkv_dim_t), dtype=qkvzba.dtype, device=qkvzba.device)
    z = torch.empty((n_tok, num_heads_v, head_v), dtype=qkvzba.dtype, device=qkvzba.device)
    b = torch.empty((n_tok, num_heads_v), dtype=qkvzba.dtype, device=qkvzba.device)
    a = torch.empty((n_tok, num_heads_v), dtype=qkvzba.dtype, device=qkvzba.device)
    if n_tok > 0:
        _fused_single_qkvzba_split_kernel[(n_tok, num_heads_qk)](
            mixed_qkv,
            z,
            b,
            a,
            qkvzba,
            NUM_HEADS_QK=num_heads_qk,
            NUM_HEADS_V=num_heads_v,
            HEAD_QK=head_qk,
            HEAD_V=head_v,
            num_warps=1,
            num_stages=2,
        )
    return mixed_qkv, z, b, a


_POST_GDN_INPUT_PROJ_HOOK = None
_POST_GDN_CORE_HOOK = None


def set_post_gdn_input_proj_hook(fn) -> None:
    global _POST_GDN_INPUT_PROJ_HOOK
    _POST_GDN_INPUT_PROJ_HOOK = fn


def set_post_gdn_core_hook(fn) -> None:
    global _POST_GDN_CORE_HOOK
    _POST_GDN_CORE_HOOK = fn


def _is_gdn_v7_fused_epilogue_enabled() -> bool:
    """Return True iff `SGLANG_GDN_V7_FUSED_EPILOGUE=1` (default OFF)."""
    return os.environ.get("SGLANG_GDN_V7_FUSED_EPILOGUE", "0").strip() == "1"


def _is_gdn_extend_fp8_norm_enabled() -> bool:
    """Return True iff `SGLANG_FASTPATH_GDN_EXTEND_FP8_NORM=1` (default OFF)."""
    return os.environ.get("SGLANG_FASTPATH_GDN_EXTEND_FP8_NORM", "0").strip() == "1"


_GDN_FAST_BA_STREAM: dict[object, object] = {}
_GDN_FAST_BA_EVENTS: dict[object, tuple[object, object]] = {}
_PENDING_FAST_BA_JOIN: Optional[tuple[object, object]] = None


def _is_gdn_fast_ba_overlap_enabled() -> bool:
    """Return True iff `SGLANG_FASTPATH_GDN_FAST_BA_OVERLAP=1` (default OFF)."""
    return os.environ.get("SGLANG_FASTPATH_GDN_FAST_BA_OVERLAP", "0").strip() == "1"


def _fast_ba_device_key(device: object) -> object:
    idx = getattr(device, "index", None)
    return idx if idx is not None else str(device)


def _get_gdn_fast_ba_overlap_resources(device: object) -> Optional[tuple[object, object, object]]:
    """Return lazy per-device `(ba_stream, ev_fork, ev_join)` without allocating inside CG capture."""
    cuda_mod = getattr(torch, "cuda", None)
    if cuda_mod is None:
        return None
    stream_cls = getattr(cuda_mod, "Stream", None)
    event_cls = getattr(cuda_mod, "Event", None)
    stream_ctx = getattr(cuda_mod, "stream", None)
    cur_stream_fn = getattr(cuda_mod, "current_stream", None)
    if stream_cls is None or event_cls is None or stream_ctx is None or cur_stream_fn is None:
        return None
    dev_key = _fast_ba_device_key(device)
    ba_stream = _GDN_FAST_BA_STREAM.get(dev_key)
    events = _GDN_FAST_BA_EVENTS.get(dev_key)
    if ba_stream is not None and events is not None:
        return ba_stream, events[0], events[1]
    is_capturing_fn = getattr(cuda_mod, "is_current_stream_capturing", None)
    if callable(is_capturing_fn) and bool(is_capturing_fn()):
        return None
    ba_stream = stream_cls(device=device)
    ev_fork = event_cls()
    ev_join = event_cls()
    _GDN_FAST_BA_STREAM[dev_key] = ba_stream
    _GDN_FAST_BA_EVENTS[dev_key] = (ev_fork, ev_join)
    return ba_stream, ev_fork, ev_join


def _flush_pending_fast_ba_join() -> bool:
    """Join any pending `FastBA` aux-stream event onto `main_stream` before `a, b` are read."""
    global _PENDING_FAST_BA_JOIN
    pending = _PENDING_FAST_BA_JOIN
    if pending is None:
        return False
    _PENDING_FAST_BA_JOIN = None
    main_stream, ev_join = pending
    main_stream.wait_event(ev_join)
    return True


def _can_overlap_gdn_fast_ba(
    hs_2d: Tensor,
    hs_fp8_tuple: Optional[tuple[Tensor, Tensor]],
    in_proj_qkvz,
    in_proj_ba,
) -> bool:
    """Buffer non-aliasing & CUDA safety check for dual-stream `FastBA` overlap."""
    if not bool(getattr(hs_2d, "is_cuda", False)):
        return False
    if hs_2d.ndim < 2 or int(hs_2d.shape[0]) <= 0:
        return False
    if bool(getattr(in_proj_ba, "reduce_results", False)) or bool(
        getattr(in_proj_qkvz, "reduce_results", False)
    ):
        return False
    hs_ptr = int(hs_2d.data_ptr())
    if hs_fp8_tuple is not None:
        hs_fp8, hs_sc = hs_fp8_tuple
        if int(hs_fp8.data_ptr()) == hs_ptr or int(hs_sc.data_ptr()) == hs_ptr:
            return False
    return True


def _is_norm_fp8_gated_compat(norm_mod, hv: int) -> bool:
    """Return True iff `norm_mod` matches `RMSNormGated(dim=128, SiLU, norm_before_gate=True)`."""
    if hv != 128 or norm_mod is None:
        return False
    w = getattr(norm_mod, "weight", None)
    if w is None or int(w.numel()) != 128:
        return False
    return (
        bool(getattr(norm_mod, "norm_before_gate", True))
        and getattr(norm_mod, "bias", None) is None
        and getattr(norm_mod, "group_size", None) is None
        and str(getattr(norm_mod, "activation", "swish")) in ("swish", "silu")
    )


def _try_view_3d(t: Tensor, n_tok: int, nv_tp: int, hv: int) -> Optional[Tensor]:
    """Return a zero-copy `(n_tok, nv_tp, hv)` view of `t`, or `None` if incompatible."""
    if t.ndim == 3 and tuple(t.shape) == (n_tok, nv_tp, hv):
        return t
    if t.ndim == 4 and t.shape[0] == 1 and tuple(t.shape[1:]) == (n_tok, nv_tp, hv):
        return t.squeeze(0)
    if int(t.numel()) != n_tok * nv_tp * hv:
        return None
    try:
        return t.view(n_tok, nv_tp, hv)
    except RuntimeError:
        return None


def _can_use_extend_fused_ng_fp8(
    x_3d: Optional[Tensor],
    z_3d: Optional[Tensor],
    norm_mod,
    n_tok: int,
    nv_tp: int,
    hv: int,
) -> bool:
    """Strict shape/dtype/stride/16B-alignment guard for EXTEND `fused_rms_norm_gated_group128_fp8`."""
    if x_3d is None or z_3d is None or n_tok < 4 or not _is_norm_fp8_gated_compat(norm_mod, hv):
        return False
    w = norm_mod.weight
    if (
        tuple(x_3d.shape) != (n_tok, nv_tp, 128)
        or tuple(z_3d.shape) != (n_tok, nv_tp, 128)
        or x_3d.dtype != torch.bfloat16
        or z_3d.dtype != torch.bfloat16
        or w.dtype not in (torch.float32, torch.bfloat16)
        or getattr(x_3d, "device", None) != getattr(z_3d, "device", None)
        or getattr(x_3d, "device", None) != getattr(w, "device", None)
    ):
        return False
    w_contig = w.is_contiguous() if hasattr(w, "is_contiguous") else (w.stride(-1) == 1)
    if not w_contig:
        return False
    if (
        x_3d.stride(2) != 1
        or x_3d.stride(1) != 128
        or (x_3d.stride(0) & 7) != 0
        or z_3d.stride(2) != 1
        or z_3d.stride(1) != 128
        or (z_3d.stride(0) & 7) != 0
    ):
        return False
    return (
        (int(x_3d.data_ptr()) & 15) == 0
        and (int(z_3d.data_ptr()) & 15) == 0
        and (int(w.data_ptr()) & 15) == 0
    )


def _fuse_gdn_modules_in_tree(root: nn.Module) -> int:
    from sglang.srt.models.qwen3_5 import Qwen3_5GatedDeltaNet

    fused_cnt = 0
    mode_counts = {"bf16_fused": 0, "fp8_online": 0, "fp8_ckpt": 0, "quant_sep": 0}
    _quant_sep_cuda_dev = None
    for mod in root.modules():
        if not isinstance(mod, Qwen3_5GatedDeltaNet):
            continue
        if getattr(mod, "_fastpath_qkvzba_fused", False):
            continue
        qkvz = getattr(mod, "in_proj_qkvz", None)
        ba = getattr(mod, "in_proj_ba", None)
        if qkvz is None or ba is None:
            continue
        wq = getattr(qkvz, "weight", None)
        wb = getattr(ba, "weight", None)
        if wq is None or wb is None:
            continue
        qm_q = getattr(qkvz, "quant_method", None)
        qm_b = getattr(ba, "quant_method", None)
        is_bf16_fusable = (
            wq.dtype == torch.bfloat16
            and wb.dtype == torch.bfloat16
            and getattr(qkvz, "quant_config", None) is None
            and (qm_q is None or type(qm_q).__name__ == "UnquantizedLinearMethod")
            and not hasattr(wq, "weight_scale")
            and not hasattr(wq, "weight_scale_inv")
        )
        # Online --quantization fp8: load_weights runs BEFORE process_weights_after_loading,
        # so weights are still BF16 [N, K] with Fp8LinearMethod (not serialized, not block_quant).
        # Fusing [wq; wb; zero_pad] to 16-aligned [N_q+N_b+pad, K] lets process_weights_after_loading
        # quantize it per-channel identically (exact bitwise equivalence on valid rows!) into ONE
        # fast 16-aligned CUTLASS FP8 GEMM, eliminating 48 grid=(2,1,1) scaled_mm fallbacks (~0.95ms/step).
        is_fp8_online_fusable = (
            (not is_bf16_fusable)
            and wq.dtype == torch.bfloat16
            and wb.dtype == torch.bfloat16
            and qm_q is not None
            and qm_b is not None
            and type(qm_q).__name__ == "Fp8LinearMethod"
            and type(qm_b).__name__ == "Fp8LinearMethod"
            and not getattr(qm_q, "is_checkpoint_fp8_serialized", True)
            and not getattr(qm_q, "block_quant", True)
            and not getattr(qm_q, "use_marlin", False)
            and not getattr(qm_q, "use_mxfp8", False)
            and getattr(qm_q, "cutlass_fp8_supported", False)
            and getattr(qkvz, "bias", None) is None
            and getattr(ba, "bias", None) is None
            and wq.ndim == 2
            and wb.ndim == 2
            and wq.shape[1] == wb.shape[1]
        )
        sq = getattr(qkvz, "weight_scale", None)
        sb = getattr(ba, "weight_scale", None)
        is_fp8_perch_fusable = (
            (not is_bf16_fusable)
            and (not is_fp8_online_fusable)
            and wq.dtype == torch.float8_e4m3fn
            and wb.dtype == torch.float8_e4m3fn
            and sq is not None
            and sb is not None
            and getattr(qkvz, "input_scale", None) is None
            and getattr(ba, "input_scale", None) is None
            and getattr(qkvz, "bias", None) is None
            and getattr(ba, "bias", None) is None
            and wq.ndim == 2
            and wb.ndim == 2
            and wq.shape[0] == wb.shape[0]
            and sq.ndim == 2
            and sb.ndim == 2
            and sq.shape == (1, wq.shape[1])
            and sb.shape == (1, wb.shape[1])
        )
        if (
            (mod.num_v_heads % mod.num_k_heads) != 0
            or (mod.head_k_dim & (mod.head_k_dim - 1)) != 0
            or (mod.head_v_dim & (mod.head_v_dim - 1)) != 0
        ):
            continue

        if is_bf16_fusable:
            w_cat = torch.cat([wq.data, wb.data], dim=0).contiguous()
            del mod.in_proj_qkvz
            del mod.in_proj_ba
            mod._fused_w_qkvzba = nn.Parameter(w_cat, requires_grad=False)
            mod._fastpath_quant_mode = "bf16_fused"
            mode_counts["bf16_fused"] += 1
        elif is_fp8_online_fusable:
            n_q = int(wq.shape[0])
            n_b = int(wb.shape[0])
            k_dim = int(wq.shape[1])
            n_raw = n_q + n_b
            n_pad = (16 - (n_raw % 16)) % 16
            w_parts = [wq.data, wb.data]
            if n_pad > 0:
                w_parts.append(torch.zeros((n_pad, k_dim), dtype=wq.dtype, device=wq.device))
            w_cat = torch.cat(w_parts, dim=0).contiguous()
            qkvz.weight = nn.Parameter(w_cat, requires_grad=False)
            del mod.in_proj_ba
            mod._fused_fp8_n_raw = n_raw
            mod._fastpath_quant_mode = "fp8_fused"
            mode_counts["fp8_online"] += 1
        elif is_fp8_perch_fusable:
            # Fuse pre-quantized per-channel FP8 in_proj_qkvz [K, Nq] + in_proj_ba [K, Nb].
            k_dim = int(wq.shape[0])
            n_q = int(wq.shape[1])
            n_b = int(wb.shape[1])
            n_raw = n_q + n_b
            n_pad = (16 - (n_raw % 16)) % 16
            w_parts = [wq.data.t().contiguous(), wb.data.t().contiguous()]
            s_parts = [sq.data.contiguous(), sb.data.contiguous()]
            if n_pad > 0:
                w_parts.append(torch.zeros((n_pad, k_dim), dtype=wq.dtype, device=wq.device))
                s_parts.append(torch.ones((1, n_pad), dtype=sq.dtype, device=sq.device))
            w_fused = torch.cat(w_parts, dim=0).contiguous().t()  # col-major [K, n_raw + n_pad]
            s_fused = torch.cat(s_parts, dim=1).contiguous()      # [1, n_raw + n_pad]
            qkvz.weight = nn.Parameter(w_fused, requires_grad=False)
            qkvz.weight_scale = nn.Parameter(s_fused, requires_grad=False)
            del mod.in_proj_ba
            mod._fused_fp8_n_raw = n_raw
            mod._fastpath_quant_mode = "fp8_fused"
            mode_counts["fp8_ckpt"] += 1
        else:
            # Other quantized weights: keep SGLang's quantized in_proj_qkvz / in_proj_ba GEMMs,
            # while still enabling zero-copy verify + native CUDA conv1d/rms_norm_gated + P4 hooks.
            mod._fastpath_quant_mode = "quant_sep"
            mode_counts["quant_sep"] += 1
            if _quant_sep_cuda_dev is None and bool(getattr(wb, "is_cuda", False)):
                _quant_sep_cuda_dev = wb.device
        mod._num_k_heads_tp = triton.cdiv(mod.num_k_heads, mod.attn_tp_size)
        mod._num_v_heads_tp = triton.cdiv(mod.num_v_heads, mod.attn_tp_size)
        mod._fastpath_qkvzba_fused = True
        root._fastpath_gdn_mode_counts = mode_counts

        def _make_forward(m: Qwen3_5GatedDeltaNet):
            nk_tp = m._num_k_heads_tp
            nv_tp = m._num_v_heads_tp
            hk = m.head_k_dim
            hv = m.head_v_dim
            qkv_dim = nk_tp * hk * 2 + nv_tp * hv
            v_dim = nv_tp * hv
            b_off = qkv_dim + v_dim
            a_off = b_off + nv_tp
            n_raw_fp8 = int(getattr(m, "_fused_fp8_n_raw", a_off + nv_tp))
            q_mode = str(getattr(m, "_fastpath_quant_mode", "bf16_fused"))
            use_zc_verify = (
                os.environ.get("SGLANG_FASTPATH_ZEROCOPY_GDN_VERIFY", "0").strip() == "1"
                and os.environ.get("SGLANG_GDN_DEFERRED_COMMIT", "0").strip() == "1"
            )

            _out_proj_block_fp8 = bool(
                getattr(getattr(getattr(m, "out_proj", None), "quant_method", None), "block_quant", False)
            )
            use_fp8_qfusion = (
                os.environ.get("SGLANG_FASTPATH_FP8_QUANT_FUSION", "0").strip() == "1"
                and os.environ.get("SGLANG_FASTPATH_FP8_GDN_OUT_FUSION", "1") == "1"
                and _out_proj_block_fp8
            )
            m._fastpath_fp8_gdn_out = use_fp8_qfusion
            _qkvz_accepts_fp8 = getattr(
                getattr(getattr(m, "in_proj_qkvz", None), "quant_method", None), "block_quant", False
            )
            _fused_ng_fp8 = None
            if use_fp8_qfusion:
                from sparseattn.decode.fp8_quant_fusion import fused_rms_norm_gated_group128_fp8 as _fused_ng_fp8

            def _fast_forward(hidden_states: Tensor, forward_batch):
                global _PENDING_FAST_BA_JOIN
                hs_fp8_tuple = None
                if isinstance(hidden_states, tuple):
                    if len(hidden_states) == 3 and _qkvz_accepts_fp8:
                        hs_bf16, hs_fp8, hs_sc = hidden_states
                        hidden_states = hs_bf16
                        hs_fp8_tuple = (hs_fp8, hs_sc)
                    else:
                        hidden_states = hidden_states[0]
                orig_prefix = hidden_states.shape[:-1]
                hs_2d = hidden_states.reshape(-1, hidden_states.shape[-1])
                _fmode = getattr(forward_batch, "forward_mode", None)
                _is_target_verify = bool(_fmode is not None and _fmode.is_target_verify())
                _is_decode = bool(_fmode is not None and getattr(_fmode, "is_decode", lambda: False)())
                _is_idle = bool(_fmode is not None and getattr(_fmode, "is_idle", lambda: False)())
                _overlap_ba = False
                if (
                    q_mode == "quant_sep"
                    and (_is_target_verify or _is_decode)
                    and (not _is_idle)
                    and _is_gdn_fast_ba_overlap_enabled()
                    and _can_overlap_gdn_fast_ba(hs_2d, hs_fp8_tuple, m.in_proj_qkvz, m.in_proj_ba)
                ):
                    _ov_res = _get_gdn_fast_ba_overlap_resources(hs_2d.device)
                    if _ov_res is not None:
                        _ba_stream, _ev_fork, _ev_join = _ov_res
                        _main_stream = torch.cuda.current_stream(hs_2d.device)
                        if _ba_stream is not _main_stream:
                            _overlap_ba = True
                if _overlap_ba:
                    if _PENDING_FAST_BA_JOIN is not None:
                        _flush_pending_fast_ba_join()
                    _ev_fork.record(_main_stream)
                    _ba_stream.wait_event(_ev_fork)
                    if hasattr(hs_2d, "record_stream"):
                        hs_2d.record_stream(_ba_stream)
                    with torch.cuda.stream(_ba_stream):
                        ba, _ = m.in_proj_ba(hs_2d)
                    _ev_join.record(_ba_stream)
                    if hasattr(ba, "record_stream"):
                        ba.record_stream(_main_stream)
                    _PENDING_FAST_BA_JOIN = (_main_stream, _ev_join)
                try:
                    if q_mode == "quant_sep":
                        if hs_fp8_tuple is not None:
                            qkvz, _ = m.in_proj_qkvz(hs_fp8_tuple)
                            if qkvz.shape[0] != hs_2d.shape[0]:
                                qkvz = qkvz[: hs_2d.shape[0]]
                        else:
                            qkvz, _ = m.in_proj_qkvz(hs_2d)
                        if not _overlap_ba:
                            ba, _ = m.in_proj_ba(hs_2d)
                        qkvzba = None
                    elif q_mode == "fp8_fused":
                        qkvzba, _ = m.in_proj_qkvz(hs_2d)
                        qkvz = None
                        ba = None
                    else:
                        qkvzba = F.linear(hs_2d, m._fused_w_qkvzba)
                        qkvz = None
                        ba = None
                    _post_ip_hook = _POST_GDN_INPUT_PROJ_HOOK
                    if _post_ip_hook is not None:
                        _post_ip_hook()
                    _use_v7_epilogue = (
                        _out_proj_block_fp8
                        and _is_gdn_v7_fused_epilogue_enabled()
                        and _is_norm_fp8_gated_compat(getattr(m, "norm", None), hv)
                    )
                    if (
                        use_zc_verify
                        and _is_target_verify
                        and (
                            (qkvz.is_contiguous() and ba.is_contiguous() and qkvz.shape[0] > 0)
                            if q_mode == "quant_sep"
                            else (qkvzba.is_contiguous() and qkvzba.shape[0] > 0)
                        )
                        and getattr(getattr(forward_batch, "spec_info", None), "retrive_next_token", None) is None
                    ):
                        if q_mode == "quant_sep":
                            n_tok = qkvz.shape[0]
                            mixed_qkv = qkvz[:, :qkv_dim]
                            z_3d = qkvz[:, qkv_dim:b_off].view(n_tok, nv_tp, hv)
                            b = ba[:, :nv_tp]
                            a = ba[:, nv_tp:]
                        else:
                            n_tok = qkvzba.shape[0]
                            mixed_qkv = qkvzba[:, :qkv_dim]
                            z_3d = qkvzba[:, qkv_dim:b_off].view(n_tok, nv_tp, hv)
                            b = qkvzba[:, b_off:a_off]
                            a = qkvzba[:, a_off:n_raw_fp8]
                        if _overlap_ba and not _ZEROCOPY_GDN_HOOKS_INSTALLED:
                            _flush_pending_fast_ba_join()
                        v7_fp8_tuple = None
                        global _ZEROCOPY_GDN_VERIFY_ACTIVE
                        _ZEROCOPY_GDN_VERIFY_ACTIVE = True
                        try:
                            if _use_v7_epilogue:
                                from sparseattn.decode.gdn_deferred_commit import (
                                    gdn_v7_fused_epilogue_context as _v7_epilogue_ctx,
                                )

                                with _v7_epilogue_ctx(
                                    z=z_3d,
                                    norm_weight=m.norm.weight,
                                    rms_eps=float(getattr(m.norm, "eps", 1e-6)),
                                ) as _v7_ctx:
                                    core_attn_out = m.attn(
                                        forward_batch,
                                        mixed_qkv=mixed_qkv,
                                        a=a,
                                        b=b,
                                    )
                                    v7_fp8_tuple = _v7_ctx.out_fp8_tuple
                            else:
                                core_attn_out = m.attn(
                                    forward_batch,
                                    mixed_qkv=mixed_qkv,
                                    a=a,
                                    b=b,
                                )
                        finally:
                            _ZEROCOPY_GDN_VERIFY_ACTIVE = False
                            if _overlap_ba:
                                _flush_pending_fast_ba_join()
                        _post_core_hook = _POST_GDN_CORE_HOOK
                        if _post_core_hook is not None:
                            _post_core_hook()
                        if v7_fp8_tuple is not None:
                            output, _ = m.out_proj(v7_fp8_tuple)
                            if output.shape[0] != n_tok:
                                output = output[:n_tok]
                            return output.reshape(*orig_prefix, -1)
                        if (
                            core_attn_out.numel() == n_tok * nv_tp * hv
                            and getattr(m.norm, "norm_before_gate", True)
                            and getattr(m.norm, "bias", None) is None
                            and getattr(m.norm, "group_size", None) is None
                            and getattr(m.norm, "activation", "swish") in ("swish", "silu", "sigmoid")
                        ):
                            if (
                                _fused_ng_fp8 is not None
                                and hv == 128
                                and n_tok >= 4
                                and str(getattr(m.norm, "activation", "swish")) in ("swish", "silu")
                            ):
                                q_out, s_out = _fused_ng_fp8(
                                    core_attn_out.reshape(n_tok, nv_tp, hv),
                                    z_3d,
                                    m.norm.weight,
                                    float(getattr(m.norm, "eps", 1e-6)),
                                )
                                output, _ = m.out_proj((q_out, s_out))
                                if output.shape[0] != n_tok:
                                    output = output[:n_tok]
                                return output.reshape(*orig_prefix, -1)
                            core_attn_out = rms_norm_gated_strided_z(
                                core_attn_out.reshape(n_tok, nv_tp, hv),
                                z_3d,
                                m.norm.weight,
                                float(getattr(m.norm, "eps", 1e-6)),
                                activation=str(getattr(m.norm, "activation", "swish")),
                            ).reshape(*orig_prefix, -1)
                        else:
                            core_attn_out = core_attn_out.reshape(-1, hv)
                            z_2d = z_3d.contiguous().reshape(-1, hv)
                            if core_attn_out.shape != z_2d.shape:
                                core_attn_out_pad = torch.zeros_like(z_2d)
                                core_attn_out_pad[: core_attn_out.shape[0], :] = core_attn_out
                                core_attn_out = core_attn_out_pad
                            core_attn_out = m.norm(core_attn_out, z_2d)
                            core_attn_out = core_attn_out.reshape(n_tok, nv_tp, hv).reshape(*orig_prefix, -1)
                        output, _ = m.out_proj(core_attn_out)
                        return output

                    if _overlap_ba:
                        _flush_pending_fast_ba_join()
                    n_tok = hs_2d.shape[0]
                    _is_extend = (
                        bool(_fmode is not None and getattr(_fmode, "is_extend", lambda: False)())
                        and (not _is_target_verify)
                        and (not _is_idle)
                    )
                    _use_extend_fp8_norm = (
                        _out_proj_block_fp8
                        and _is_extend
                        and _is_gdn_extend_fp8_norm_enabled()
                        and os.environ.get("SGLANG_FASTPATH_FP8_GDN_OUT_FUSION", "1") == "1"
                    )
                    if (
                        _use_extend_fp8_norm
                        and q_mode == "quant_sep"
                        and n_tok > 0
                        and qkvz.is_contiguous()
                        and ba.is_contiguous()
                        and qkvz.shape[1] == b_off
                        and ba.shape[1] == 2 * nv_tp
                    ):
                        mixed_qkv = qkvz[:, :qkv_dim].contiguous()
                        z = qkvz[:, qkv_dim:b_off].view(n_tok, nv_tp, hv)
                        b = ba[:, :nv_tp].contiguous()
                        a = ba[:, nv_tp:].contiguous()
                    elif (
                        _use_extend_fp8_norm
                        and q_mode == "fp8_fused"
                        and n_tok > 0
                        and qkvzba.is_contiguous()
                        and qkvzba.shape[1] >= n_raw_fp8
                        and n_raw_fp8 == a_off + nv_tp
                    ):
                        mixed_qkv = qkvzba[:, :qkv_dim].contiguous()
                        z = qkvzba[:, qkv_dim:b_off].view(n_tok, nv_tp, hv)
                        b = qkvzba[:, b_off:a_off].contiguous()
                        a = qkvzba[:, a_off:n_raw_fp8].contiguous()
                    elif q_mode == "quant_sep":
                        query, key, value, z, b, a = m.fix_query_key_value_ordering(qkvz, ba)
                        b = b.contiguous()
                        a = a.contiguous()
                        query, key, value = map(lambda x: x.reshape(x.shape[0], -1), (query, key, value))
                        mixed_qkv = torch.cat((query, key, value), dim=-1)
                    elif q_mode == "fp8_fused":
                        query, key, value, z, b, a = m.fix_query_key_value_ordering(
                            qkvzba[:, :b_off], qkvzba[:, b_off:n_raw_fp8]
                        )
                        b = b.contiguous()
                        a = a.contiguous()
                        query, key, value = map(lambda x: x.reshape(x.shape[0], -1), (query, key, value))
                        mixed_qkv = torch.cat((query, key, value), dim=-1)
                    else:
                        mixed_qkv, z, b, a = fused_single_qkvzba_split(
                            qkvzba, nk_tp, nv_tp, hk, hv
                        )
                    v7_fp8_tuple = None
                    if (_is_target_verify or _is_decode) and _use_v7_epilogue:
                        from sparseattn.decode.gdn_deferred_commit import (
                            gdn_v7_fused_epilogue_context as _v7_epilogue_ctx,
                        )

                        with _v7_epilogue_ctx(
                            z=z,
                            norm_weight=m.norm.weight,
                            rms_eps=float(getattr(m.norm, "eps", 1e-6)),
                        ) as _v7_ctx:
                            core_attn_out = m.attn(
                                forward_batch,
                                mixed_qkv=mixed_qkv,
                                a=a,
                                b=b,
                            )
                            v7_fp8_tuple = _v7_ctx.out_fp8_tuple
                    else:
                        core_attn_out = m.attn(
                            forward_batch,
                            mixed_qkv=mixed_qkv,
                            a=a,
                            b=b,
                        )
                    _post_core_hook = _POST_GDN_CORE_HOOK
                    if _post_core_hook is not None:
                        _post_core_hook()
                    if v7_fp8_tuple is not None:
                        output, _ = m.out_proj(v7_fp8_tuple)
                        if output.shape[0] != n_tok:
                            output = output[:n_tok]
                        return output.reshape(*orig_prefix, -1)
                    if _use_extend_fp8_norm:
                        x_3d = _try_view_3d(core_attn_out, n_tok, nv_tp, hv)
                        z_3d = _try_view_3d(z, n_tok, nv_tp, hv)
                        if _can_use_extend_fused_ng_fp8(
                            x_3d, z_3d, getattr(m, "norm", None), n_tok, nv_tp, hv
                        ):
                            _ext_fused_ng = _fused_ng_fp8
                            if _ext_fused_ng is None:
                                from sparseattn.decode.fp8_quant_fusion import (
                                    fused_rms_norm_gated_group128_fp8 as _ext_fused_ng,
                                )

                            q_out, s_out = _ext_fused_ng(
                                x_3d,
                                z_3d,
                                m.norm.weight,
                                float(getattr(m.norm, "eps", 1e-6)),
                            )
                            output, _ = m.out_proj((q_out, s_out))
                            if output.shape[0] != n_tok:
                                output = output[:n_tok]
                            return output.reshape(*orig_prefix, -1)
                    z_shape_og = z.shape
                    core_attn_out = core_attn_out.reshape(-1, core_attn_out.shape[-1])
                    z_2d = z.reshape(-1, z.shape[-1])
                    if core_attn_out.shape != z_2d.shape:
                        core_attn_out_pad = torch.zeros_like(z_2d)
                        core_attn_out_pad[: core_attn_out.shape[0], :] = core_attn_out
                        core_attn_out = core_attn_out_pad
                    core_attn_out = m.norm(core_attn_out, z_2d)
                    core_attn_out = core_attn_out.reshape(z_shape_og)
                    core_attn_out = core_attn_out.reshape(*orig_prefix, -1)
                    output, _ = m.out_proj(core_attn_out)
                    return output
                finally:
                    if _overlap_ba:
                        _flush_pending_fast_ba_join()

            return _fast_forward

        mod.forward = _make_forward(mod)
        fused_cnt += 1
    if _quant_sep_cuda_dev is not None and _is_gdn_fast_ba_overlap_enabled():
        try:
            _get_gdn_fast_ba_overlap_resources(_quant_sep_cuda_dev)
        except Exception:
            pass
    if (
        fused_cnt > 0
        and os.environ.get("SGLANG_FASTPATH_ZEROCOPY_GDN_VERIFY", "0").strip() == "1"
        and os.environ.get("SGLANG_GDN_DEFERRED_COMMIT", "0").strip() == "1"
    ):
        _install_zerocopy_gdn_verify_hooks()
    return fused_cnt


_ZEROCOPY_GDN_VERIFY_ACTIVE = False
_ZEROCOPY_GDN_HOOKS_INSTALLED = False


@triton.jit
def _rms_norm_gated_strided_z_kernel(
    X,
    Z,
    W,
    OUT,
    STRIDE_X_TOK: tl.constexpr,
    STRIDE_Z_TOK: tl.constexpr,
    STRIDE_O_TOK: tl.constexpr,
    N_ROWS,
    EPS,
    HV: tl.constexpr,
    V: tl.constexpr,
    BLOCK_N: tl.constexpr,
    ROWS_PER_BLOCK: tl.constexpr,
    USE_SILU: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < V
    w = tl.load(W + offs, mask=mask, other=0.0).to(tl.float32)

    base_row = pid * ROWS_PER_BLOCK
    for r in tl.static_range(ROWS_PER_BLOCK):
        row = base_row + r
        if row < N_ROWS:
            tok = (row // HV).to(tl.int64)
            hv = row % HV
            x_ptr = X + tok * STRIDE_X_TOK + hv * V + offs
            z_ptr = Z + tok * STRIDE_Z_TOK + hv * V + offs
            o_ptr = OUT + tok * STRIDE_O_TOK + hv * V + offs

            vx = tl.load(x_ptr, mask=mask, other=0.0).to(tl.float32)
            vz = tl.load(z_ptr, mask=mask, other=0.0).to(tl.float32)
            rstd = tl.math.rsqrt(tl.sum(vx * vx, axis=0) / V + EPS)
            y = vx * rstd * w
            sig = tl.sigmoid(vz)
            gate = vz * sig if USE_SILU else sig
            tl.store(o_ptr, (y * gate).to(OUT.dtype.element_ty), mask=mask)


def rms_norm_gated_strided_z(
    x: Tensor,
    z_3d: Tensor,
    weight: Tensor,
    eps: float = 1e-6,
    activation: str = "swish",
) -> Tensor:
    """Zero-copy RMSNormGated accepting strided 3D z [n_tok, HV, V] (stride=(4120, V, 1))."""
    n_tok, hv, v = x.shape
    out = torch.empty((n_tok, hv * v), dtype=x.dtype, device=x.device)
    if n_tok == 0:
        return out
    n_rows = n_tok * hv
    if os.environ.get("SGLANG_FASTPATH_CUDA", "1").strip() == "1":
        lib = _get_fastpath_cuda_lib()
        if (
            lib is not None
            and v == 128
            and x.dtype == torch.bfloat16
            and z_3d.dtype == torch.bfloat16
            and weight.dtype in (torch.float32, torch.bfloat16)
            and x.stride(-1) == 1
            and x.stride(1) == 128
            and z_3d.stride(-1) == 1
            and z_3d.stride(1) == 128
            and weight.stride(-1) == 1
            and (x.stride(0) & 3) == 0
            and (z_3d.stride(0) & 3) == 0
            and (out.stride(0) & 3) == 0
            and (x.data_ptr() & 7) == 0
            and (z_3d.data_ptr() & 7) == 0
            and (out.data_ptr() & 7) == 0
            and (weight.data_ptr() & 15) == 0
        ):
            global _LOGGED_FIRST_RMSNORM_CUDA
            stream = torch.cuda.current_stream(x.device).cuda_stream
            rc = lib.launch_rms_norm_gated_v128_cuda(
                x.data_ptr(),
                z_3d.data_ptr(),
                weight.data_ptr(),
                1 if weight.dtype == torch.float32 else 0,
                out.data_ptr(),
                int(x.stride(0)),
                int(z_3d.stride(0)),
                int(out.stride(0)),
                int(n_rows),
                int(hv),
                float(eps),
                1 if activation in ("swish", "silu") else 0,
                ctypes.c_void_p(stream),
            )
            if rc == 0:
                if not _LOGGED_FIRST_RMSNORM_CUDA:
                    _LOGGED_FIRST_RMSNORM_CUDA = True
                    logger.warning(
                        "[fastpath] Native CUDA rms_norm_gated_v128 ACTIVE (n_tok=%d, hv=%d, v=%d)",
                        n_tok, hv, v,
                    )
                return out
            logger.warning("[fastpath] Native CUDA rms_norm_gated rc=%d; falling back to Triton", rc)
    block_n = triton.next_power_of_2(v)
    rows_per_block = 4
    grid = (triton.cdiv(n_rows, rows_per_block),)
    _rms_norm_gated_strided_z_kernel[grid](
        x,
        z_3d,
        weight,
        out,
        STRIDE_X_TOK=x.stride(0),
        STRIDE_Z_TOK=z_3d.stride(0),
        STRIDE_O_TOK=out.stride(0),
        N_ROWS=n_rows,
        EPS=eps,
        HV=hv,
        V=v,
        BLOCK_N=block_n,
        ROWS_PER_BLOCK=rows_per_block,
        USE_SILU=(activation in ("swish", "silu")),
        num_warps=2,
        num_stages=2,
    )
    return out


@triton.jit
def _fast_causal_conv1d_verify_w4_silu_kernel(
    x_ptr,
    w_ptr,
    bias_ptr,
    conv_state_ptr,
    conv_state_indices_ptr,
    intermediate_conv_window_ptr,
    intermediate_state_indices_ptr,
    o_ptr,
    batch,
    dim: tl.constexpr,
    seqlen: tl.constexpr,
    stride_x_seq: tl.constexpr,
    stride_x_token: tl.constexpr,
    stride_w_dim: tl.constexpr,
    stride_w_width: tl.constexpr,
    stride_cs_seq: tl.constexpr,
    stride_cs_dim: tl.constexpr,
    stride_cs_tok: tl.constexpr,
    stride_cs_idx: tl.constexpr,
    stride_inter_seq: tl.constexpr,
    stride_inter_step: tl.constexpr,
    stride_inter_dim: tl.constexpr,
    stride_inter_win: tl.constexpr,
    stride_inter_idx: tl.constexpr,
    stride_o_seq: tl.constexpr,
    stride_o_token: tl.constexpr,
    pad_slot_id: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    BLOCK_N: tl.constexpr,
    num_conv_slots=0,
    num_inter_slots=0,
):
    """Lean TARGET_VERIFY width=4 SiLU conv1d kernel (skips dead Step-2 conv_state write)."""
    idx_seq = tl.program_id(0)
    if idx_seq >= batch:
        return
    idx_feats = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_w = idx_feats < dim
    o_base = o_ptr + idx_seq.to(tl.int64) * stride_o_seq + idx_feats

    cs_slot = tl.load(conv_state_indices_ptr + idx_seq * stride_cs_idx).to(tl.int64)
    if (cs_slot == pad_slot_id) or (cs_slot < 0) or (cs_slot >= num_conv_slots):
        zeros = tl.zeros((BLOCK_N,), dtype=tl.float32)
        for idx_token in tl.static_range(seqlen):
            tl.store(o_base + idx_token * stride_o_token, zeros, mask=mask_w)
        return
    inter_slot = tl.load(
        intermediate_state_indices_ptr + idx_seq * stride_inter_idx
    ).to(tl.int64)

    cs_base = conv_state_ptr + cs_slot * stride_cs_seq + idx_feats * stride_cs_dim
    col0 = tl.load(cs_base, mask_w, other=0.0)
    col1 = tl.load(cs_base + stride_cs_tok, mask_w, other=0.0)
    col2 = tl.load(cs_base + 2 * stride_cs_tok, mask_w, other=0.0)

    if HAS_BIAS:
        acc_preload = tl.load(bias_ptr + idx_feats, mask=mask_w, other=0.0).to(tl.float32)
    else:
        acc_preload = tl.zeros((BLOCK_N,), dtype=tl.float32)

    w_base = w_ptr + idx_feats * stride_w_dim
    w0 = tl.load(w_base, mask_w, other=0.0)
    w1 = tl.load(w_base + stride_w_width, mask_w, other=0.0)
    w2 = tl.load(w_base + 2 * stride_w_width, mask_w, other=0.0)
    w3 = tl.load(w_base + 3 * stride_w_width, mask_w, other=0.0)

    x_base = x_ptr + idx_seq.to(tl.int64) * stride_x_seq + idx_feats
    inter_ok = (inter_slot >= 0) & (inter_slot != pad_slot_id) & (inter_slot < num_inter_slots)
    write_inter = mask_w & inter_ok
    safe_inter_slot = tl.where(inter_ok, inter_slot, 0)
    inter_base = (
        intermediate_conv_window_ptr
        + safe_inter_slot * stride_inter_seq
        + idx_feats * stride_inter_dim
    )

    for idx_token in tl.static_range(seqlen):
        mx = tl.load(x_base + idx_token * stride_x_token, mask=mask_w, other=0.0)
        acc = acc_preload
        acc += col0 * w0
        acc += col1 * w1
        acc += col2 * w2
        acc += mx * w3

        col0 = col1
        col1 = col2
        col2 = mx

        ip = inter_base + idx_token * stride_inter_step
        tl.store(ip, col0, mask=write_inter)
        tl.store(ip + stride_inter_win, col1, mask=write_inter)
        tl.store(ip + 2 * stride_inter_win, col2, mask=write_inter)

        acc = acc / (1.0 + tl.exp(-acc))
        tl.store(o_base + idx_token * stride_o_token, acc, mask=mask_w)


def fast_causal_conv1d_verify_w4_silu(
    x: Tensor,
    conv_state: Tensor,
    weight: Tensor,
    bias: Optional[Tensor],
    conv_state_indices: Tensor,
    intermediate_conv_window: Tensor,
    intermediate_state_indices: Tensor,
    pad_slot_id: int = -1,
) -> Tensor:
    batch, dim, seqlen = x.shape
    num_conv_slots = int(conv_state.shape[0])
    num_inter_slots = int(intermediate_conv_window.shape[0])
    # Output allocated [batch, seqlen, dim] contiguous so .transpose(1, 2).view(batch*seqlen, dim) is zero-copy!
    out_bt = torch.empty((batch, seqlen, dim), dtype=x.dtype, device=x.device)
    out = out_bt.transpose(1, 2)  # (batch, dim, seqlen), stride=(seqlen*dim, 1, dim)
    if batch == 0 or seqlen == 0:
        return out
    if os.environ.get("SGLANG_FASTPATH_CUDA", "1").strip() == "1":
        lib = _get_fastpath_cuda_lib()
        is_dedup_inter = (
            intermediate_conv_window.stride(1) == 1
            and intermediate_conv_window.stride(2) == seqlen + 2
            and intermediate_conv_window.stride(3) == 1
            and (intermediate_conv_window.stride(0) & 7) == 0
        )
        is_std_inter = (
            intermediate_conv_window.stride(2) == 3
            and intermediate_conv_window.stride(3) == 1
            and (intermediate_conv_window.stride(0) & 7) == 0
            and (intermediate_conv_window.stride(1) & 7) == 0
        )
        if (
            lib is not None
            and (dim & 127) == 0
            and 1 <= seqlen <= 8
            and x.dtype == torch.bfloat16
            and conv_state.dtype == torch.bfloat16
            and intermediate_conv_window.dtype == torch.bfloat16
            and weight.dtype in (torch.float32, torch.bfloat16)
            and (bias is None or (bias.dtype in (torch.float32, torch.bfloat16) and bias.stride(0) == 1))
            and x.stride(1) == 1
            and out.stride(1) == 1
            and conv_state.stride(1) == 3
            and conv_state.stride(2) == 1
            and (is_dedup_inter or is_std_inter)
            and (conv_state.stride(0) & 7) == 0
            and (conv_state.data_ptr() & 15) == 0
            and (intermediate_conv_window.data_ptr() & 15) == 0
            and conv_state_indices.dtype in (torch.int32, torch.int64)
            and intermediate_state_indices.dtype in (torch.int32, torch.int64)
        ):
            global _LOGGED_FIRST_CONV1D_CUDA
            stream = torch.cuda.current_stream(x.device).cuda_stream
            rc = lib.launch_conv1d_verify_w4_silu_cuda(
                x.data_ptr(),
                weight.data_ptr(),
                1 if weight.dtype == torch.float32 else 0,
                bias.data_ptr() if bias is not None else 0,
                1 if bias is not None else 0,
                1 if (bias is not None and bias.dtype == torch.float32) else 0,
                conv_state.data_ptr(),
                conv_state_indices.data_ptr(),
                1 if conv_state_indices.dtype == torch.int64 else 0,
                intermediate_conv_window.data_ptr(),
                intermediate_state_indices.data_ptr(),
                1 if intermediate_state_indices.dtype == torch.int64 else 0,
                out.data_ptr(),
                int(batch),
                int(dim),
                int(seqlen),
                1 if is_dedup_inter else 0,
                int(x.stride(0)),
                int(x.stride(2)),
                int(weight.stride(0)),
                int(weight.stride(1)),
                int(conv_state.stride(0)),
                int(conv_state_indices.stride(0)),
                int(intermediate_conv_window.stride(0)),
                int(intermediate_conv_window.stride(1)),
                int(intermediate_state_indices.stride(0)),
                int(out.stride(0)),
                int(out.stride(2)),
                int(pad_slot_id),
                num_conv_slots,
                num_inter_slots,
                ctypes.c_void_p(stream),
            )
            if rc == 0:
                if not _LOGGED_FIRST_CONV1D_CUDA:
                    _LOGGED_FIRST_CONV1D_CUDA = True
                    logger.warning(
                        "[fastpath] Native CUDA conv1d_verify_w4_silu ACTIVE (batch=%d, dim=%d, seqlen=%d, dedup=%s)",
                        batch, dim, seqlen, is_dedup_inter,
                    )
                return out
            logger.warning("[fastpath] Native CUDA conv1d rc=%d; falling back to Triton", rc)
    block_n = int(os.environ.get("SGLANG_FASTPATH_CONV1D_BLOCK_N", "256") or "256")
    warps = int(os.environ.get("SGLANG_FASTPATH_CONV1D_WARPS", "4") or "4")
    grid = (batch, triton.cdiv(dim, block_n))
    _fast_causal_conv1d_verify_w4_silu_kernel[grid](
        x,
        weight,
        bias if bias is not None else x,
        conv_state,
        conv_state_indices,
        intermediate_conv_window,
        intermediate_state_indices,
        out,
        batch,
        dim=dim,
        seqlen=seqlen,
        stride_x_seq=x.stride(0),
        stride_x_token=x.stride(2),
        stride_w_dim=weight.stride(0),
        stride_w_width=weight.stride(1),
        stride_cs_seq=conv_state.stride(0),
        stride_cs_dim=conv_state.stride(1),
        stride_cs_tok=conv_state.stride(2),
        stride_cs_idx=conv_state_indices.stride(0),
        stride_inter_seq=intermediate_conv_window.stride(0),
        stride_inter_step=intermediate_conv_window.stride(1),
        stride_inter_dim=intermediate_conv_window.stride(2),
        stride_inter_win=intermediate_conv_window.stride(3),
        stride_inter_idx=intermediate_state_indices.stride(0),
        stride_o_seq=out.stride(0),
        stride_o_token=out.stride(2),
        pad_slot_id=pad_slot_id,
        HAS_BIAS=bias is not None,
        BLOCK_N=block_n,
        num_conv_slots=num_conv_slots,
        num_inter_slots=num_inter_slots,
        num_warps=warps,
        num_stages=2,
    )
    return out


def _install_zerocopy_gdn_verify_hooks() -> None:
    global _ZEROCOPY_GDN_HOOKS_INSTALLED
    if _ZEROCOPY_GDN_HOOKS_INSTALLED:
        return
    try:
        from sglang.srt.layers.attention.linear import gdn_backend as gb
    except Exception:
        return

    orig_qkv_split = gb.fused_qkv_split_gdn_prefill
    orig_conv_update = gb.causal_conv1d_update

    def _patched_qkv_split(
        mixed_qkv,
        num_q_heads,
        num_k_heads,
        num_v_heads,
        head_q_dim,
        head_k_dim,
        head_v_dim,
    ):
        if _ZEROCOPY_GDN_VERIFY_ACTIVE:
            q_dim = num_q_heads * head_q_dim
            k_dim = num_k_heads * head_k_dim
            v_dim = num_v_heads * head_v_dim
            q, k, v = torch.split(mixed_qkv, [q_dim, k_dim, v_dim], dim=-1)
            t = mixed_qkv.shape[0]
            return (
                q.view(1, t, num_q_heads, head_q_dim),
                k.view(1, t, num_k_heads, head_k_dim),
                v.view(1, t, num_v_heads, head_v_dim),
            )
        return orig_qkv_split(
            mixed_qkv,
            num_q_heads,
            num_k_heads,
            num_v_heads,
            head_q_dim,
            head_k_dim,
            head_v_dim,
        )

    def _patched_conv_update(
        x,
        conv_state,
        weight,
        bias=None,
        activation=None,
        cache_seqlens=None,
        conv_state_indices=None,
        num_accept_tokens=None,
        intermediate_conv_window=None,
        intermediate_state_indices=None,
        retrieve_next_token=None,
        retrieve_next_sibling=None,
        retrieve_parent_token=None,
        pad_slot_id=-1,
        **kwargs,
    ):
        try:
            if (
                _ZEROCOPY_GDN_VERIFY_ACTIVE
                and x.dim() == 3
                and x.stride(1) == 1
                and weight.shape[1] == 4
                and activation in ("silu", "swish", True)
                and cache_seqlens is None
                and num_accept_tokens is None
                and conv_state_indices is not None
                and intermediate_conv_window is not None
                and intermediate_state_indices is not None
                and retrieve_next_token is None
                and retrieve_next_sibling is None
                and retrieve_parent_token is None
            ):
                return fast_causal_conv1d_verify_w4_silu(
                    x=x,
                    conv_state=conv_state,
                    weight=weight,
                    bias=bias,
                    conv_state_indices=conv_state_indices,
                    intermediate_conv_window=intermediate_conv_window,
                    intermediate_state_indices=intermediate_state_indices,
                    pad_slot_id=pad_slot_id,
                )
            return orig_conv_update(
                x,
                conv_state,
                weight,
                bias=bias,
                activation=activation,
                cache_seqlens=cache_seqlens,
                conv_state_indices=conv_state_indices,
                num_accept_tokens=num_accept_tokens,
                intermediate_conv_window=intermediate_conv_window,
                intermediate_state_indices=intermediate_state_indices,
                retrieve_next_token=retrieve_next_token,
                retrieve_next_sibling=retrieve_next_sibling,
                retrieve_parent_token=retrieve_parent_token,
                pad_slot_id=pad_slot_id,
                **kwargs,
            )
        finally:
            if _PENDING_FAST_BA_JOIN is not None:
                _flush_pending_fast_ba_join()

    gb.fused_qkv_split_gdn_prefill = _patched_qkv_split
    gb.causal_conv1d_update = _patched_conv_update
    _ZEROCOPY_GDN_HOOKS_INSTALLED = True


def _patch_gdn_replayssm_fold() -> None:
    import sglang.kernels.ops.attention.fla.gdn_replayssm_spec_fold as gfold

    if getattr(gfold, "_fastpath_4warp_fold_patched", False):
        return

    exact_fold_kernel = gfold.gdn_replayssm_exact_fold_kernel

    def _fast_commit_gdn_replayssm_fold_all_layers(
        checkpoint_state: torch.Tensor,
        rawv_cache: torch.Tensor,
        rawk_cache: torch.Tensor,
        g_cache: torch.Tensor,
        beta_cache: torch.Tensor,
        ssm_state_indices: torch.Tensor,
        accept_lens: torch.Tensor,
        max_cache_len: int,
        num_k_heads: int,
        mamba_track_indices: torch.Tensor | None = None,
        mamba_steps_to_track: torch.Tensor | None = None,
        use_qk_l2norm_in_kernel: bool = True,
        null_block_id: int = -1,
    ) -> None:
        num_layers, _num_slots, hv = checkpoint_state.shape[:3]
        k_dim = rawk_cache.shape[-1]
        v_dim = rawv_cache.shape[-1]
        bs_g = ssm_state_indices.shape[0]
        bk = triton.next_power_of_2(k_dim)
        bv = min(triton.next_power_of_2(v_dim), 32)
        grid = (triton.cdiv(v_dim, bv), bs_g, hv * num_layers)
        has_track = mamba_track_indices is not None and mamba_steps_to_track is not None
        if has_track:
            track_idx_t = mamba_track_indices
            steps_t = mamba_steps_to_track
            stride_track = track_idx_t.stride(0)
            stride_steps = steps_t.stride(0)
        else:
            track_idx_t = ssm_state_indices
            steps_t = accept_lens
            stride_track = 0
            stride_steps = 0
        exact_fold_kernel[grid](
            checkpoint_state,
            rawv_cache,
            rawk_cache,
            g_cache,
            beta_cache,
            ssm_state_indices,
            accept_lens,
            track_idx_t,
            steps_t,
            checkpoint_state.stride(1),
            rawv_cache.stride(1),
            rawk_cache.stride(1),
            g_cache.stride(1),
            beta_cache.stride(1),
            checkpoint_state.stride(0),
            rawv_cache.stride(0),
            rawk_cache.stride(0),
            g_cache.stride(0),
            beta_cache.stride(0),
            ssm_state_indices.stride(0),
            accept_lens.stride(0),
            stride_track,
            stride_steps,
            H=num_k_heads,
            HV=hv,
            K=k_dim,
            V=v_dim,
            BK=bk,
            BV=bv,
            MAX_CACHE_LEN=max_cache_len,
            USE_QK_L2NORM_IN_KERNEL=use_qk_l2norm_in_kernel,
            NULL_BLOCK_ID=null_block_id,
            HAS_TRACK=has_track,
            num_warps=4,
            num_stages=2,
        )

    gfold.commit_gdn_replayssm_fold_all_layers = _fast_commit_gdn_replayssm_fold_all_layers
    gfold._fastpath_4warp_fold_patched = True
    print(
        f"[sglang_qwen38_fastpath] Patched gdn_replayssm_exact_fold_kernel with 4-warp coalesced launch (pid={os.getpid()})",
        flush=True,
    )


_FAST_BA_TUPLE_LINEAR_CLASSES = frozenset(
    {
        "ColumnParallelLinear",
        "MergedColumnParallelLinear",
        "QKVParallelLinear",
        "RowParallelLinear",
        "ReplicatedLinear",
    }
)


def _patch_gdn_fast_ba_in_tree(
    root: nn.Module,
    *,
    max_m: Optional[int] = None,
    variant: Optional[str] = None,
) -> int:
    """Wrap standalone BF16 GDN `in_proj_ba` projections to dispatch to `FastBA` for `1 <= M <= max_m`."""
    from sparseattn.decode.gdn_in_proj_ba_cuda import launch_fast_in_proj_ba_bf16

    eff_max_m = (
        int(os.environ.get("SGLANG_FASTPATH_GDN_FAST_BA_MAX_M", "512") or "512")
        if max_m is None
        else int(max_m)
    )
    eff_variant = (
        (os.environ.get("SGLANG_FASTPATH_GDN_FAST_BA_VARIANT", "auto").strip() or "auto")
        if variant is None
        else str(variant).strip() or "auto"
    )

    gdn_cls = None
    try:
        from sglang.srt.models.qwen3_5 import Qwen3_5GatedDeltaNet

        gdn_cls = Qwen3_5GatedDeltaNet
    except Exception:
        gdn_cls = None

    modules = root.modules() if hasattr(root, "modules") else (root,)
    patched = 0
    for mod in modules:
        is_gdn = (
            (gdn_cls is not None and isinstance(mod, gdn_cls))
            or (
                hasattr(mod, "in_proj_ba")
                and (
                    hasattr(mod, "in_proj_qkvz")
                    or type(mod).__name__.endswith("GatedDeltaNet")
                )
            )
        )
        if not is_gdn:
            continue
        ba_mod = getattr(mod, "in_proj_ba", None)
        if ba_mod is None or getattr(ba_mod, "_fastpath_fast_ba_patched", False):
            continue
        w = getattr(ba_mod, "weight", None)
        if w is None or getattr(w, "ndim", 0) != 2 or w.dtype != torch.bfloat16:
            continue
        n_ba, k_w = int(w.shape[0]), int(w.shape[1])
        if n_ba <= 0 or k_w <= 0 or (k_w & 31) != 0:
            continue
        if getattr(ba_mod, "bias", None) is not None or bool(getattr(ba_mod, "reduce_results", False)):
            continue
        qm = getattr(ba_mod, "quant_method", None)
        if qm is not None and type(qm).__name__ != "UnquantizedLinearMethod":
            continue
        if hasattr(w, "weight_scale") or hasattr(w, "weight_scale_inv"):
            continue

        orig_forward = ba_mod.forward
        cls_name = type(ba_mod).__name__
        explicit_ret = getattr(ba_mod, "_fastpath_returns_tuple", None)
        if explicit_ret is not None:
            returns_tuple = bool(explicit_ret)
        else:
            returns_tuple = (
                cls_name in _FAST_BA_TUPLE_LINEAR_CLASSES
                or hasattr(ba_mod, "skip_bias_add")
                or hasattr(ba_mod, "reduce_results")
                or hasattr(ba_mod, "quant_method")
            )

        def _make_fast_ba_forward(ba_layer, orig_fn, ret_tuple: bool, exp_n: int, exp_k: int):
            def _fast_ba_forward(x, *args, **kwargs):
                if (
                    not args
                    and not kwargs
                    and isinstance(x, torch.Tensor)
                    and x.is_cuda
                    and x.dtype == torch.bfloat16
                    and x.ndim >= 2
                    and x.is_contiguous()
                    and int(x.shape[-1]) == exp_k
                ):
                    m = int(x.numel()) // exp_k
                    if 1 <= m <= eff_max_m:
                        w_cur = ba_layer.weight
                        if (
                            w_cur.is_cuda
                            and w_cur.device == x.device
                            and w_cur.dtype == torch.bfloat16
                            and w_cur.is_contiguous()
                            and int(w_cur.shape[0]) == exp_n
                            and int(w_cur.shape[1]) == exp_k
                            and ((int(x.data_ptr()) | int(w_cur.data_ptr())) & 15) == 0
                        ):
                            orig_prefix = x.shape[:-1]
                            x_2d = x if x.ndim == 2 else x.reshape(m, exp_k)
                            out = launch_fast_in_proj_ba_bf16(
                                x_2d,
                                w_cur,
                                variant=eff_variant,
                            )
                            if len(orig_prefix) != 1:
                                out = out.reshape(*orig_prefix, exp_n)
                            return (out, None) if ret_tuple else out
                return orig_fn(x, *args, **kwargs)

            return _fast_ba_forward

        ba_mod.forward = _make_fast_ba_forward(ba_mod, orig_forward, returns_tuple, n_ba, k_w)
        ba_mod._fastpath_fast_ba_patched = True
        patched += 1
    return patched


def _patch_gdn_track_fold_v2() -> bool:
    """Enable 132-CTA fused GDN Track-Fold V2 in `gdn_deferred_commit`."""
    from sparseattn.decode import gdn_deferred_commit as gdc

    gdc.set_track_fold_v2_enabled(True)
    print(
        f"[sglang_qwen38_fastpath] Enabled 132-CTA GDN Track-Fold V2 (SGLANG_FASTPATH_TRACK_FOLD_V2=1, pid={os.getpid()})",
        flush=True,
    )
    return True


def dispatch_gdn_track_fold_v2(**kwargs) -> bool:
    """Dispatch Mamba track-fold commit to the 132-CTA V2 kernel when enabled and supported."""
    from sparseattn.decode import gdn_deferred_commit as gdc

    if not gdc._is_track_fold_v2_enabled():
        return False
    return gdc._try_run_track_fold_v2(**kwargs)
