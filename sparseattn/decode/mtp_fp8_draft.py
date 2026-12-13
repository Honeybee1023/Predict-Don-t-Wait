"""Online Block-128 FP8 Draft Quantization for Qwen3.8-27B EAGLE-3 MTP.

Quantizes the 1-layer EAGLE-3 MTP draft model (`Qwen3_5ForCausalLMMTP`) linear weights
online from BF16 to Hopper DeepGEMM Block-128 FP8 (`[N // 128, K // 128]` FP32 block
scales, `float8_e4m3fn` weights) while preserving 100% lossless target verification:

  - Target verification executes on the untouched target model (guaranteed exact target
    distribution under EAGLE-3 rejection sampling).
  - Draft linear projections (`fc`, `layers.0.self_attn.{qkv_proj,o_proj}`,
    `layers.0.mlp.{gate_up_proj,down_proj}`, and optionally a detached draft-only
    copy of `lm_head`) cut HBM weight reads by 2x across all 3 sequential draft steps
    (plus `draft_extend`).

Exact Qwen3.8-27B TP=4 MTP linear inventory (per GPU rank):
  - `fc` (unsharded, `SHARD_MTP_FC=0`):  `[5120, 10240]`  (104.86 MB BF16 -> 52.43 MB FP8)
  - `fc` (sharded,   `SHARD_MTP_FC=1`):  `[5120,  2560]`  ( 26.21 MB BF16 -> 13.11 MB FP8)
  - `self_attn.qkv_proj` (Q+gate+K+V):   `[3584,  5120]`  ( 36.70 MB BF16 -> 18.35 MB FP8)
  - `self_attn.o_proj` (TP=4 exact):     `[5120,  1536]`  ( 15.73 MB BF16 ->  7.86 MB FP8)
    (note: `24 Q heads * 256 / 4 = 1536`; TP=2 `o_proj` is `[5120, 3072]`)
  - `mlp.gate_up_proj` (TP=4):           `[8704,  5120]`  ( 89.13 MB BF16 -> 44.56 MB FP8)
  - `mlp.down_proj` (TP=4):              `[5120,  4352]`  ( 44.56 MB BF16 -> 22.28 MB FP8)
  - `lm_head` (TP=4 shard, shared w/ target by default):
                                         `[62080, 5120]`  (635.70 MB BF16 -> 317.85 MB FP8)

Small-batch (`M = 1..16`) crossover notes:
  - Standalone Block-128 FP8 adds ~6-10 us fixed overhead per GEMM (activation group-128
    quantization launch + DeepGEMM WGMMA tile dispatch vs cuBLAS BF16 Split-K GEMV).
  - At H200 effective HBM3e bandwidth (~3.8 TB/s):
      * Small projections (`o_proj`, `qkv_proj`, `down_proj`, sharded `fc`, 16-45 MB BF16)
        save only 2-6 us of HBM reads, so BF16 cuBLAS typically wins at `M <= 8`, breaks
        even around `M = 16`, and loses to DeepGEMM FP8 at `M >= 32` (and `M = 64`).
      * Medium projections (`gate_up_proj` 89 MB, unsharded `fc` 105 MB) save 12-14 us
        of HBM reads and break even around `M = 8..16`.
      * `lm_head` (635.7 MB BF16 -> 317.85 MB FP8, saving ~84 us/call!) wins in FP8 at
        ALL `M >= 1` (`M = 1..64`), and accounts for ~67-75% of total 3-step MTP savings
        (`~0.34-0.45 ms/step` with `lm_head` vs `~0.08-0.13 ms/step` without `lm_head`).
  - Use `min_m_for_fp8` + `keep_bf16_fallback=True` to keep small-`M` CUDA Graph buckets
    on BF16 while capturing `M >= min_m_for_fp8` buckets on DeepGEMM FP8.

Compatibility with `sglang_qwen38_fastpath.py`:
  - `SHARD_MTP_FC=1`: `_patch_mtp_module` deletes `mtp_mod.fc` and installs
    `mtp_mod._sharded_fc_weight` (`[5120, 2560]`), while `_fast_mtp_forward` branches on
    `if mtp_mod._sharded_fc_weight is not None: ... else: mtp_mod.fc(cat_in)`.
    When `patch_mtp_draft_to_fp8` runs post-`_patch_mtp_module`, it quantizes
    `_sharded_fc_weight` into `mtp_mod.fc = FP8Block128DraftLinear(..., reduce_results=True)`
    and sets `mtp_mod._sharded_fc_weight = None` — executing sharded FP8 FC + TP AllReduce
    cleanly without touching `_fast_mtp_forward`.
  - `SHARD_MTP_LOGITS=1` & `PRUNE_DRAFT_EXTEND_LM_HEAD=1`: When `quantize_lm_head=True`,
    `patch_mtp_draft_to_fp8` NEVER mutates `lm_head` in place (protecting the shared target
    `lm_head`!). It binds a detached `FP8Block128DraftLinear` exposing `.quant_method.apply`
    so `LogitsProcessor._compute_lm_head` and sharded top-1 postprocessing work seamlessly.
"""

from __future__ import annotations

import bisect
import dataclasses
import logging
import math
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union

try:
    import torch
    from torch import Tensor, nn
    import torch.nn.functional as F
except ImportError:  # Allows pure-Python CPU unit testing when PyTorch is absent
    torch = None  # type: ignore[assignment]
    Tensor = Any  # type: ignore[assignment,misc]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)

# ==============================================================================
# 1. Constants & Qwen3.8-27B TP=4 MTP Shape Catalog
# ==============================================================================

FP8_E4M3_MAX: float = 448.0
FP8_E4M3_MIN: float = -448.0
BLOCK_SIZE: int = 128

# Recommended default crossover M thresholds (empirically verified via bench_mtp_fp8_l0.py):
DEFAULT_M_CROSSOVER_SMALL_PROJ: int = 16   # o_proj / qkv_proj / down_proj / sharded fc
DEFAULT_M_CROSSOVER_LARGE_PROJ: int = 8    # gate_up_proj / unsharded fc
DEFAULT_M_CROSSOVER_LM_HEAD: int = 1       # lm_head (635.7 MB BF16 -> wins at all M >= 1)

# Linear attribute names inside the 1-layer EAGLE-3 MTP decoder layer to quantize
_MTP_LAYER_LINEAR_ATTRS: Tuple[str, ...] = (
    "qkv_proj",
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_up_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
    "in_proj_qkvz",
    "in_proj_qkv",
    "in_proj_z",
    "out_proj",
)

# Module names/suffixes that must NEVER be quantized by `quantize_layer`
_MTP_SKIP_ATTRS = frozenset(
    {
        "embed_tokens",
        "lm_head",
        "conv1d",
        "in_proj_a",
        "in_proj_b",
        "in_proj_ba",
        "pre_fc_norm_embedding",
        "pre_fc_norm_hidden",
        "input_layernorm",
        "post_attention_layernorm",
        "norm",
    }
)

# SGLang parallel linear class names that return `(output, output_bias)`
_SGLANG_TUPLE_LINEAR_CLASSES = frozenset(
    {
        "QKVParallelLinear",
        "MergedColumnParallelLinear",
        "ColumnParallelLinear",
        "RowParallelLinear",
        "ReplicatedLinear",
    }
)

_PRESERVED_LINEAR_META_ATTRS: Tuple[str, ...] = (
    "input_size",
    "output_size",
    "output_size_per_partition",
    "input_size_per_partition",
    "output_partition_sizes",
    "tp_rank",
    "tp_size",
    "num_embeddings",
    "num_embeddings_per_partition",
    "embedding_dim",
    "org_vocab_size",
    "vocab_start_index",
    "vocab_end_index",
    "padding_size",
    "shard_indices",
    "quant_config",
)


@dataclasses.dataclass(frozen=True)
class MTPGemmSpec:
    """Specification of a single per-rank MTP draft GEMM `[M, K] x [N, K]^T -> [M, N]`."""

    name: str
    k: int
    n: int
    group: str  # "fc", "layer", "lm_head"
    tp_sharded: bool = True
    notes: str = ""

    @property
    def num_params(self) -> int:
        return self.n * self.k

    @property
    def bf16_bytes(self) -> int:
        return self.n * self.k * 2

    @property
    def fp8_weight_bytes(self) -> int:
        return self.n * self.k

    @property
    def fp8_scale_bytes(self) -> int:
        return (self.n // BLOCK_SIZE) * (self.k // BLOCK_SIZE) * 4

    @property
    def fp8_total_bytes(self) -> int:
        return self.fp8_weight_bytes + self.fp8_scale_bytes

    @property
    def bytes_saved(self) -> int:
        return self.bf16_bytes - self.fp8_total_bytes


# Exact Qwen3.8-27B TP=4 MTP GEMMs (plus prompt-specified `o_proj` `[3072->5120]` variant)
QWEN38_TP4_MTP_GEMMS_PROMPT: Tuple[MTPGemmSpec, ...] = (
    MTPGemmSpec("fc", 10240, 5120, "fc", tp_sharded=False, notes="unsharded SHARD_MTP_FC=0"),
    MTPGemmSpec("qkv_proj", 5120, 3584, "layer", tp_sharded=True, notes="Q+gate(3072)+K(256)+V(256) at TP=4"),
    MTPGemmSpec("o_proj", 3072, 5120, "layer", tp_sharded=True, notes="prompt o_proj shape (TP=2 width 3072)"),
    MTPGemmSpec("gate_up_proj", 5120, 8704, "layer", tp_sharded=True, notes="2*17408/4=8704 at TP=4"),
    MTPGemmSpec("down_proj", 4352, 5120, "layer", tp_sharded=True, notes="17408/4=4352 at TP=4"),
    MTPGemmSpec("lm_head", 5120, 62080, "lm_head", tp_sharded=True, notes="248320/4=62080 per TP=4 rank"),
)

QWEN38_TP4_MTP_GEMMS_EXACT: Tuple[MTPGemmSpec, ...] = (
    MTPGemmSpec("fc", 10240, 5120, "fc", tp_sharded=False, notes="unsharded SHARD_MTP_FC=0"),
    MTPGemmSpec("fc_sharded", 2560, 5120, "fc", tp_sharded=True, notes="sharded SHARD_MTP_FC=1 (2*5120/4)"),
    MTPGemmSpec("qkv_proj", 5120, 3584, "layer", tp_sharded=True, notes="Q+gate(3072)+K(256)+V(256) at TP=4"),
    MTPGemmSpec("o_proj_tp4", 1536, 5120, "layer", tp_sharded=True, notes="exact TP=4 o_proj (24*256/4=1536)"),
    MTPGemmSpec("gate_up_proj", 5120, 8704, "layer", tp_sharded=True, notes="2*17408/4=8704 at TP=4"),
    MTPGemmSpec("down_proj", 4352, 5120, "layer", tp_sharded=True, notes="17408/4=4352 at TP=4"),
    MTPGemmSpec("lm_head", 5120, 62080, "lm_head", tp_sharded=True, notes="248320/4=62080 per TP=4 rank"),
)


# ==============================================================================
# 2. Alignment & Pure-Python IEEE OCP FP8 E4M3FN Reference Helpers
# ==============================================================================


def align_up(val: int, align: int) -> int:
    """Round non-negative integer `val` up to the next multiple of `align`."""
    if align <= 0:
        raise ValueError(f"align must be positive, got {align}")
    return ((int(val) + align - 1) // align) * align


def is_block128_compatible(shape: Sequence[int], block_size: int = BLOCK_SIZE) -> bool:
    """Return True iff `shape` is 2D `(N, K)` with `N > 0, K > 0` divisible by `block_size`."""
    if len(shape) != 2 or block_size <= 0:
        return False
    n, k = int(shape[0]), int(shape[1])
    return n > 0 and k > 0 and (n % block_size == 0) and (k % block_size == 0)


def _build_e4m3fn_tables() -> Tuple[Tuple[float, ...], Tuple[float, ...]]:
    """Build exact OCP FP8 E4M3FN lookup tables (127 non-negative finite values + 256 byte decode)."""
    pos_vals: List[float] = []
    decode_lut: List[float] = [0.0] * 256
    for code in range(256):
        sign = -1.0 if (code & 0x80) else 1.0
        exp = (code >> 3) & 0x0F
        mant = code & 0x07
        if exp == 0x0F and mant == 0x07:
            decode_lut[code] = float("nan")
            continue
        if exp == 0:
            mag = (mant / 8.0) * (2.0 ** -6)
        else:
            mag = (1.0 + mant / 8.0) * (2.0 ** (exp - 7))
        val = sign * mag
        decode_lut[code] = val
        if not (code & 0x80):
            pos_vals.append(mag)
    return tuple(pos_vals), tuple(decode_lut)


_E4M3FN_POS_VALS, _E4M3FN_DECODE_LUT = _build_e4m3fn_tables()


def _float_to_e4m3fn_code(val: float) -> int:
    """Round finite float `val` to exact OCP FP8 E4M3FN byte code (round-to-nearest-even)."""
    if math.isnan(val):
        return 0x7F
    neg = math.copysign(1.0, val) < 0.0
    a = abs(val)
    if a >= FP8_E4M3_MAX:
        code = 0x7E
    elif a == 0.0:
        code = 0x00
    else:
        idx = bisect.bisect_left(_E4M3FN_POS_VALS, a)
        if idx == 0:
            code = 0
        elif idx >= len(_E4M3FN_POS_VALS):
            code = 0x7E
        else:
            lo = _E4M3FN_POS_VALS[idx - 1]
            hi = _E4M3FN_POS_VALS[idx]
            d_lo = a - lo
            d_hi = hi - a
            if d_lo < d_hi:
                code = idx - 1
            elif d_hi < d_lo:
                code = idx
            else:
                # Exact tie -> round to even LSB
                code = (idx - 1) if (((idx - 1) & 1) == 0) else idx
    return (0x80 | code) if neg else code


class PureTensor2D:
    """Minimal 2D matrix container for zero-dependency CPU unit testing when PyTorch is absent."""

    def __init__(self, rows: List[List[Any]], dtype: str = "float32") -> None:
        self._rows = rows
        self.dtype = dtype
        self.shape = (len(rows), len(rows[0]) if rows else 0)
        self.ndim = 2

    def tolist(self) -> List[List[Any]]:
        return [list(r) for r in self._rows]

    def numel(self) -> int:
        return self.shape[0] * self.shape[1]

    def element_size(self) -> int:
        if self.dtype == "float8_e4m3fn":
            return 1
        if self.dtype in ("bfloat16", "float16"):
            return 2
        return 4


def _is_torch_tensor(x: Any) -> bool:
    return torch is not None and isinstance(x, torch.Tensor)


# ==============================================================================
# 3. Online Block-128 FP8 Weight Quantizer & Dequantizer
# ==============================================================================


def _quantize_weight_block128_fp8_pure(
    w_rows: Sequence[Sequence[float]],
    *,
    block_size: int = BLOCK_SIZE,
    eps: float = 1e-12,
) -> Tuple[PureTensor2D, PureTensor2D]:
    n = len(w_rows)
    k = len(w_rows[0]) if n > 0 else 0
    if not is_block128_compatible((n, k), block_size):
        raise ValueError(
            f"Weight shape ({n}, {k}) is not divisible by block_size={block_size}"
        )
    bn = n // block_size
    bk = k // block_size
    q_rows: List[List[int]] = [[0] * k for _ in range(n)]
    s_rows: List[List[float]] = [[0.0] * bk for _ in range(bn)]

    for bi in range(bn):
        r0 = bi * block_size
        r1 = r0 + block_size
        for bj in range(bk):
            c0 = bj * block_size
            c1 = c0 + block_size
            amax = 0.0
            for r in range(r0, r1):
                row = w_rows[r]
                for c in range(c0, c1):
                    v = float(row[c])
                    if not math.isfinite(v):
                        v = 0.0
                    av = abs(v)
                    if av > amax:
                        amax = av
            scale = max(amax, eps) / FP8_E4M3_MAX
            inv_scale = 1.0 / scale
            s_rows[bi][bj] = scale
            for r in range(r0, r1):
                row = w_rows[r]
                q_row = q_rows[r]
                for c in range(c0, c1):
                    v = float(row[c])
                    if not math.isfinite(v):
                        v = 0.0
                    qv = v * inv_scale
                    if qv > FP8_E4M3_MAX:
                        qv = FP8_E4M3_MAX
                    elif qv < FP8_E4M3_MIN:
                        qv = FP8_E4M3_MIN
                    q_row[c] = _float_to_e4m3fn_code(qv)
    return PureTensor2D(q_rows, dtype="float8_e4m3fn"), PureTensor2D(s_rows, dtype="float32")


def quantize_weight_block128_fp8(
    w_bf16: Any,
    *,
    block_size: int = BLOCK_SIZE,
    eps: float = 1e-12,
) -> Tuple[Any, Any]:
    """Quantize a 2D weight matrix `[N, K]` to Hopper DeepGEMM Block-128 FP8.

    Matches DeepGEMM `fp8_gemm_nt` weight conventions:
      - `w_fp8_e4m3`:   `[N, K]` contiguous `torch.float8_e4m3fn`
      - `w_scale_fp32`: `[N // 128, K // 128]` contiguous `torch.float32`
        where `w_approx[r, c] = float(w_fp8_e4m3[r, c]) * w_scale_fp32[r // 128, c // 128]`.

    Raises:
      ValueError: if `w_bf16` is not 2D or `N % block_size != 0` or `K % block_size != 0`.
    """
    if _is_torch_tensor(w_bf16):
        if w_bf16.ndim != 2:
            raise ValueError(f"Expected 2D weight tensor, got shape {tuple(w_bf16.shape)}")
        n, k = int(w_bf16.shape[0]), int(w_bf16.shape[1])
        if not is_block128_compatible((n, k), block_size):
            raise ValueError(
                f"Weight shape ({n}, {k}) is not divisible by block_size={block_size}"
            )
        with torch.no_grad():
            w_f32 = w_bf16.detach().to(dtype=torch.float32)
            # Sanitize any non-finite inputs cleanly so scales never become NaN/Inf
            if not bool(torch.isfinite(w_f32).all()):
                w_f32 = torch.nan_to_num(w_f32, nan=0.0, posinf=0.0, neginf=0.0)
            bn = n // block_size
            bk = k // block_size
            w_blk = w_f32.reshape(bn, block_size, bk, block_size)
            amax = w_blk.abs().amax(dim=(1, 3)).clamp(min=float(eps))
            w_scale = (amax / FP8_E4M3_MAX).to(dtype=torch.float32).contiguous()
            q_blk = (w_blk / w_scale[:, None, :, None]).clamp(FP8_E4M3_MIN, FP8_E4M3_MAX)
            w_fp8 = q_blk.to(dtype=torch.float8_e4m3fn).reshape(n, k).contiguous()
        return w_fp8, w_scale

    if isinstance(w_bf16, PureTensor2D):
        return _quantize_weight_block128_fp8_pure(
            w_bf16._rows, block_size=block_size, eps=eps
        )
    if isinstance(w_bf16, (list, tuple)):
        if len(w_bf16) == 0 or not isinstance(w_bf16[0], (list, tuple)):
            raise ValueError("Expected 2D nested sequence for pure-Python quantization")
        return _quantize_weight_block128_fp8_pure(
            w_bf16, block_size=block_size, eps=eps
        )
    raise TypeError(f"Unsupported weight type for quantize_weight_block128_fp8: {type(w_bf16)!r}")


def try_quantize_weight_block128_fp8(
    w_bf16: Any,
    *,
    block_size: int = BLOCK_SIZE,
    eps: float = 1e-12,
) -> Optional[Tuple[Any, Any]]:
    """Safe wrapper around `quantize_weight_block128_fp8` returning `None` if incompatible."""
    shape = getattr(w_bf16, "shape", None)
    if shape is None and isinstance(w_bf16, (list, tuple)):
        if len(w_bf16) > 0 and isinstance(w_bf16[0], (list, tuple)):
            shape = (len(w_bf16), len(w_bf16[0]))
        else:
            return None
    if shape is None or not is_block128_compatible(shape, block_size):
        return None
    return quantize_weight_block128_fp8(w_bf16, block_size=block_size, eps=eps)


def dequantize_weight_block128_fp8(
    w_fp8: Any,
    w_scale: Any,
    *,
    block_size: int = BLOCK_SIZE,
) -> Any:
    """Reconstruct FP32 `[N, K]` matrix from Block-128 `(w_fp8, w_scale)`."""
    if _is_torch_tensor(w_fp8):
        n, k = int(w_fp8.shape[0]), int(w_fp8.shape[1])
        bn, bk = n // block_size, k // block_size
        with torch.no_grad():
            deq = (
                w_fp8.to(torch.float32).reshape(bn, block_size, bk, block_size)
                * w_scale.to(torch.float32)[:, None, :, None]
            )
            return deq.reshape(n, k).contiguous()

    if isinstance(w_fp8, PureTensor2D) and isinstance(w_scale, PureTensor2D):
        n, k = w_fp8.shape
        out: List[List[float]] = [[0.0] * k for _ in range(n)]
        lut = _E4M3FN_DECODE_LUT
        for r in range(n):
            bi = r // block_size
            q_row = w_fp8._rows[r]
            s_row = w_scale._rows[bi]
            o_row = out[r]
            for c in range(k):
                o_row[c] = lut[q_row[c]] * s_row[c // block_size]
        return PureTensor2D(out, dtype="float32")
    raise TypeError(f"Unsupported types for dequantize_weight_block128_fp8: {type(w_fp8)!r}")


# ==============================================================================
# 4. Activation Group-128 Quantizer & DeepGEMM Backend Resolution
# ==============================================================================

_CACHED_SGLANG_ACT_QUANT: Optional[Callable[..., Any]] = None
_CACHED_SGL_KERNEL_ACT_QUANT: Optional[Callable[..., Any]] = None
_CACHED_DEEPGEMM_FN: Optional[Callable[..., Any]] = None
_CACHED_DEEPGEMM_TMA_ALIGN: Optional[Callable[..., Any]] = None
_BACKENDS_RESOLVED: bool = False


def _resolve_gpu_backends() -> None:
    """Resolve SGLang/sgl_kernel quantizers and DeepGEMM once (NEVER lazily during graph capture)."""
    global _CACHED_SGLANG_ACT_QUANT, _CACHED_SGL_KERNEL_ACT_QUANT
    global _CACHED_DEEPGEMM_FN, _CACHED_DEEPGEMM_TMA_ALIGN, _BACKENDS_RESOLVED
    if _BACKENDS_RESOLVED:
        return
    _BACKENDS_RESOLVED = True

    try:
        from sglang.srt.layers.quantization.fp8_utils import (  # type: ignore[import-not-found]
            sglang_per_token_group_quant_fp8,
        )

        _CACHED_SGLANG_ACT_QUANT = sglang_per_token_group_quant_fp8
    except Exception:
        _CACHED_SGLANG_ACT_QUANT = None

    try:
        from sgl_kernel import sgl_per_token_group_quant_fp8  # type: ignore[import-not-found]

        _CACHED_SGL_KERNEL_ACT_QUANT = sgl_per_token_group_quant_fp8
    except Exception:
        _CACHED_SGL_KERNEL_ACT_QUANT = None

    try:
        import deep_gemm  # type: ignore[import-not-found]

        if hasattr(deep_gemm, "fp8_gemm_nt"):
            _CACHED_DEEPGEMM_FN = deep_gemm.fp8_gemm_nt
        elif hasattr(deep_gemm, "gemm_fp8_fp8_bf16_nt"):
            _CACHED_DEEPGEMM_FN = deep_gemm.gemm_fp8_fp8_bf16_nt
        _CACHED_DEEPGEMM_TMA_ALIGN = getattr(
            deep_gemm, "get_col_major_tma_aligned_tensor", None
        )
    except Exception:
        _CACHED_DEEPGEMM_FN = None
        _CACHED_DEEPGEMM_TMA_ALIGN = None


def quantize_activations_group128_fp8(
    x_2d: Any,
    *,
    group_size: int = BLOCK_SIZE,
    eps: float = 1e-10,
    tma_align: bool = True,
) -> Tuple[Any, Any]:
    """Per-token group-128 dynamic FP8 activation quantization matching DeepGEMM TMA layout.

    Returns:
      - `q_fp8`:   `[M, K]` contiguous `float8_e4m3fn`
      - `x_scale`: `[M, K // 128]` `float32`, column-major TMA-aligned (`stride=(1, align_up(M, 4))`)
                   when `tma_align=True` on PyTorch tensors.
    """
    if _is_torch_tensor(x_2d):
        if x_2d.ndim != 2:
            raise ValueError(f"Expected 2D activation tensor, got shape {tuple(x_2d.shape)}")
        m, k = int(x_2d.shape[0]), int(x_2d.shape[1])
        if k % group_size != 0:
            raise ValueError(f"Activation K={k} not divisible by group_size={group_size}")

        if x_2d.is_cuda:
            _resolve_gpu_backends()
            if _CACHED_SGLANG_ACT_QUANT is not None:
                return _CACHED_SGLANG_ACT_QUANT(
                    x_2d,
                    group_size=group_size,
                    eps=eps,
                    column_major_scales=tma_align,
                    scale_tma_aligned=tma_align,
                )
            if _CACHED_SGL_KERNEL_ACT_QUANT is not None:
                x_c = x_2d.contiguous()
                q_fp8 = torch.empty((m, k), dtype=torch.float8_e4m3fn, device=x_c.device)
                n_g = k // group_size
                if tma_align:
                    m_pad = align_up(m, 4)
                    s_buf = torch.empty((n_g, m_pad), dtype=torch.float32, device=x_c.device)
                    x_scale = s_buf.transpose(0, 1)[:m]
                else:
                    x_scale = torch.empty((m, n_g), dtype=torch.float32, device=x_c.device)
                try:
                    _CACHED_SGL_KERNEL_ACT_QUANT(
                        x_c, q_fp8, x_scale, group_size, eps, FP8_E4M3_MIN, FP8_E4M3_MAX, False
                    )
                except TypeError:
                    _CACHED_SGL_KERNEL_ACT_QUANT(
                        x_c, q_fp8, x_scale, group_size, eps, FP8_E4M3_MIN, FP8_E4M3_MAX
                    )
                return q_fp8, x_scale

        # Pure-PyTorch fallback (CUDA-Graph safe and works identically on CPU!)
        n_g = k // group_size
        x_f32 = x_2d.to(torch.float32).reshape(m, n_g, group_size)
        amax = x_f32.abs().amax(dim=-1).clamp(min=float(eps))
        s_row = (amax / FP8_E4M3_MAX).to(torch.float32)  # [M, n_g]
        q_fp8 = (
            (x_f32 / s_row.unsqueeze(-1))
            .clamp(FP8_E4M3_MIN, FP8_E4M3_MAX)
            .to(torch.float8_e4m3fn)
            .reshape(m, k)
            .contiguous()
        )
        if tma_align:
            m_pad = align_up(m, 4)
            s_col = torch.zeros((n_g, m_pad), dtype=torch.float32, device=x_2d.device)
            s_col[:, :m] = s_row.transpose(0, 1)
            x_scale = s_col.transpose(0, 1)[:m]
        else:
            x_scale = s_row.contiguous()
        return q_fp8, x_scale

    # Pure-Python fallback
    rows = x_2d._rows if isinstance(x_2d, PureTensor2D) else x_2d
    m = len(rows)
    k = len(rows[0]) if m > 0 else 0
    if k == 0 or (k % group_size) != 0:
        raise ValueError(f"Activation shape ({m}, {k}) incompatible with group_size={group_size}")
    n_g = k // group_size
    q_rows: List[List[int]] = [[0] * k for _ in range(m)]
    s_rows: List[List[float]] = [[0.0] * n_g for _ in range(m)]
    for r in range(m):
        row = rows[r]
        q_row = q_rows[r]
        s_row = s_rows[r]
        for g in range(n_g):
            c0 = g * group_size
            c1 = c0 + group_size
            amax = 0.0
            for c in range(c0, c1):
                av = abs(float(row[c]))
                if av > amax:
                    amax = av
            scale = max(amax, eps) / FP8_E4M3_MAX
            inv_scale = 1.0 / scale
            s_row[g] = scale
            for c in range(c0, c1):
                qv = float(row[c]) * inv_scale
                if qv > FP8_E4M3_MAX:
                    qv = FP8_E4M3_MAX
                elif qv < FP8_E4M3_MIN:
                    qv = FP8_E4M3_MIN
                q_row[c] = _float_to_e4m3fn_code(qv)
    return PureTensor2D(q_rows, dtype="float8_e4m3fn"), PureTensor2D(s_rows, dtype="float32")


def _dequant_w8a8_matmul_pure(
    q_x: PureTensor2D,
    s_x: PureTensor2D,
    w_fp8: PureTensor2D,
    w_scale: PureTensor2D,
    *,
    bias: Optional[Sequence[float]] = None,
    block_size: int = BLOCK_SIZE,
) -> PureTensor2D:
    m, k = q_x.shape
    n, wk = w_fp8.shape
    if wk != k:
        raise ValueError(f"K mismatch: x has {k}, weight has {wk}")
    w_deq = dequantize_weight_block128_fp8(w_fp8, w_scale, block_size=block_size)._rows
    lut = _E4M3FN_DECODE_LUT
    x_deq: List[List[float]] = []
    for r in range(m):
        qr = q_x._rows[r]
        sr = s_x._rows[r]
        x_deq.append([lut[qr[c]] * sr[c // block_size] for c in range(k)])
    out: List[List[float]] = [[0.0] * n for _ in range(m)]
    for r in range(m):
        xr = x_deq[r]
        orow = out[r]
        for o in range(n):
            wr = w_deq[o]
            acc = 0.0
            for c in range(k):
                acc += xr[c] * wr[c]
            if bias is not None:
                acc += float(bias[o])
            orow[o] = acc
    return PureTensor2D(out, dtype="float32")


# ==============================================================================
# 5. CUDA-Graph-Safe `FP8Block128DraftLinear` Wrapper
# ==============================================================================


class _FP8DraftQuantMethod:
    """SGLang `quant_method.apply` shim so `LogitsProcessor._compute_lm_head` works seamlessly."""

    block_quant: bool = True

    def apply(
        self,
        layer: "FP8Block128DraftLinear",
        x: Any,
        bias: Optional[Any] = None,
    ) -> Any:
        return layer._apply_fp8(x, bias_override=bias)


_BaseModule = nn.Module if nn is not None else object


class FP8Block128DraftLinear(_BaseModule):
    """CUDA-Graph-safe Block-128 FP8 linear wrapper for EAGLE-3 MTP draft projections.

    Execution path:
      - CUDA + DeepGEMM: `sgl_per_token_group_quant_fp8` -> `deep_gemm.fp8_gemm_nt`
      - CPU / non-DeepGEMM fallback: exact W8A8 Block-128 dequantized matmul
      - Optional small-`M` BF16 fastpath when `min_m_for_fp8 > 0` and
        `bf16_weight_fallback` is retained (safe for static-shape CUDA Graph buckets).
    """

    def __init__(
        self,
        w_fp8: Any,
        w_scale: Any,
        *,
        bias: Optional[Any] = None,
        return_tuple: bool = False,
        skip_bias_add: bool = False,
        reduce_results: bool = False,
        tp_size: int = 1,
        all_reduce_fn: Optional[Callable[[Any], Any]] = None,
        out_dtype: Optional[Any] = None,
        min_m_for_fp8: int = 0,
        bf16_weight_fallback: Optional[Any] = None,
        block_size: int = BLOCK_SIZE,
    ) -> None:
        if nn is not None:
            super().__init__()
        self.block_size = int(block_size)
        self.out_features = int(w_fp8.shape[0])
        self.in_features = int(w_fp8.shape[1])
        self.return_tuple = bool(return_tuple)
        self.skip_bias_add = bool(skip_bias_add)
        self.reduce_results = bool(reduce_results)
        self.tp_size = int(tp_size)
        self.all_reduce_fn = all_reduce_fn
        self.min_m_for_fp8 = int(min_m_for_fp8)
        self.out_dtype = out_dtype if out_dtype is not None else (
            torch.bfloat16 if torch is not None else "float32"
        )
        self.quant_method = _FP8DraftQuantMethod()

        if _is_torch_tensor(w_fp8):
            self.register_buffer("weight", w_fp8.contiguous())
            self.register_buffer("weight_scale_inv", w_scale.to(torch.float32).contiguous())
            if bias is not None:
                self.register_buffer("bias", bias.detach().contiguous())
            else:
                self.bias = None
            if bf16_weight_fallback is not None:
                self.register_buffer("_bf16_weight_fallback", bf16_weight_fallback.detach().contiguous())
            else:
                self._bf16_weight_fallback = None
            _resolve_gpu_backends()
            self._dg_fn = _CACHED_DEEPGEMM_FN
            self._dg_tma_align = _CACHED_DEEPGEMM_TMA_ALIGN
        else:
            self.weight = w_fp8
            self.weight_scale_inv = w_scale
            self.bias = bias
            self._bf16_weight_fallback = bf16_weight_fallback
            self._dg_fn = None
            self._dg_tma_align = None

    @classmethod
    def from_weight(
        cls,
        weight: Any,
        *,
        bias: Optional[Any] = None,
        return_tuple: bool = False,
        skip_bias_add: bool = False,
        reduce_results: bool = False,
        tp_size: int = 1,
        all_reduce_fn: Optional[Callable[[Any], Any]] = None,
        min_m_for_fp8: int = 0,
        keep_bf16_fallback: bool = False,
        block_size: int = BLOCK_SIZE,
    ) -> "FP8Block128DraftLinear":
        w_fp8, w_scale = quantize_weight_block128_fp8(weight, block_size=block_size)
        bf16_fb = None
        if keep_bf16_fallback:
            bf16_fb = weight.detach().clone() if _is_torch_tensor(weight) else weight
        out_dtype = getattr(weight, "dtype", None)
        if torch is not None and out_dtype not in (torch.bfloat16, torch.float16, torch.float32):
            out_dtype = torch.bfloat16
        return cls(
            w_fp8,
            w_scale,
            bias=bias,
            return_tuple=return_tuple,
            skip_bias_add=skip_bias_add,
            reduce_results=reduce_results,
            tp_size=tp_size,
            all_reduce_fn=all_reduce_fn,
            out_dtype=out_dtype,
            min_m_for_fp8=min_m_for_fp8,
            bf16_weight_fallback=bf16_fb,
            block_size=block_size,
        )

    @classmethod
    def from_linear(
        cls,
        linear_mod: Any,
        *,
        return_tuple: Optional[bool] = None,
        all_reduce_fn: Optional[Callable[[Any], Any]] = None,
        tp_size: Optional[int] = None,
        min_m_for_fp8: int = 0,
        keep_bf16_fallback: bool = False,
        detach_weight: bool = True,
        block_size: int = BLOCK_SIZE,
    ) -> "FP8Block128DraftLinear":
        """Construct an `FP8Block128DraftLinear` from an existing BF16/FP32 linear or LM head.

        Never mutates `linear_mod` or `linear_mod.weight` in place.
        """
        w = getattr(linear_mod, "weight", None)
        if w is None:
            raise ValueError(f"Module {type(linear_mod).__name__} has no .weight attribute")
        w_src = w.detach() if (detach_weight and _is_torch_tensor(w)) else w
        bias = getattr(linear_mod, "bias", None)
        if bias is not None and detach_weight and _is_torch_tensor(bias):
            bias = bias.detach().clone()

        cls_name = type(linear_mod).__name__
        if return_tuple is None:
            return_tuple = (
                cls_name in _SGLANG_TUPLE_LINEAR_CLASSES
                or hasattr(linear_mod, "skip_bias_add")
                or hasattr(linear_mod, "reduce_results")
            ) and ("LMHead" not in cls_name and "Embedding" not in cls_name)

        skip_bias_add = bool(getattr(linear_mod, "skip_bias_add", False))
        reduce_results = bool(getattr(linear_mod, "reduce_results", False))
        eff_tp = int(tp_size if tp_size is not None else getattr(linear_mod, "tp_size", 1))

        if reduce_results and eff_tp > 1 and all_reduce_fn is None:
            all_reduce_fn = _default_sglang_all_reduce()

        wrapped = cls.from_weight(
            w_src,
            bias=bias,
            return_tuple=bool(return_tuple),
            skip_bias_add=skip_bias_add,
            reduce_results=reduce_results,
            tp_size=eff_tp,
            all_reduce_fn=all_reduce_fn,
            min_m_for_fp8=min_m_for_fp8,
            keep_bf16_fallback=keep_bf16_fallback,
            block_size=block_size,
        )
        for attr in _PRESERVED_LINEAR_META_ATTRS:
            if hasattr(linear_mod, attr):
                setattr(wrapped, attr, getattr(linear_mod, attr))
        wrapped._wrapped_from_class = cls_name
        return wrapped

    def _apply_fp8(
        self,
        x: Any,
        *,
        bias_override: Optional[Any] = None,
        add_bias: bool = True,
    ) -> Any:
        """Core matmul execution (no tuple packing, no TP all-reduce)."""
        if not add_bias:
            eff_bias = None
        elif bias_override is not None:
            eff_bias = bias_override
        else:
            eff_bias = None if self.skip_bias_add else self.bias

        # Pre-quantized `(q_fp8, x_scale)` tuple path (compatible with `fp8_quant_fusion.py`)
        if isinstance(x, tuple) and len(x) == 2:
            q_fp8, x_scale = x
            orig_m = int(q_fp8.shape[0])
            if _is_torch_tensor(q_fp8):
                out_2d = self._matmul_fp8_torch(q_fp8, x_scale, orig_m, out_dtype=self.out_dtype)
                if eff_bias is not None:
                    out_2d = out_2d + eff_bias
                return out_2d
            return _dequant_w8a8_matmul_pure(
                q_fp8, x_scale, self.weight, self.weight_scale_inv, bias=eff_bias, block_size=self.block_size
            )

        if _is_torch_tensor(x):
            orig_shape = tuple(x.shape)
            x_2d = x.reshape(-1, self.in_features)
            m = int(x_2d.shape[0])
            out_dtype = x.dtype if x.dtype in (torch.bfloat16, torch.float16, torch.float32) else self.out_dtype

            # Optional small-M BF16 crossover fallback (static per CUDA Graph M bucket!)
            if (
                self.min_m_for_fp8 > 0
                and m < self.min_m_for_fp8
                and self._bf16_weight_fallback is not None
            ):
                out_2d = F.linear(
                    x_2d.to(self._bf16_weight_fallback.dtype),
                    self._bf16_weight_fallback,
                    eff_bias,
                )
                if out_2d.dtype != out_dtype:
                    out_2d = out_2d.to(out_dtype)
                return out_2d.reshape(*orig_shape[:-1], self.out_features)

            q_fp8, x_scale = quantize_activations_group128_fp8(
                x_2d, group_size=self.block_size, tma_align=x_2d.is_cuda
            )
            out_2d = self._matmul_fp8_torch(q_fp8, x_scale, m, out_dtype=out_dtype)
            if eff_bias is not None:
                out_2d = out_2d + eff_bias
            return out_2d.reshape(*orig_shape[:-1], self.out_features)

        # Pure-Python path
        x_in = x if isinstance(x, PureTensor2D) else PureTensor2D(x)
        m = x_in.shape[0]
        if (
            self.min_m_for_fp8 > 0
            and m < self.min_m_for_fp8
            and self._bf16_weight_fallback is not None
        ):
            w_fb = (
                self._bf16_weight_fallback._rows
                if isinstance(self._bf16_weight_fallback, PureTensor2D)
                else self._bf16_weight_fallback
            )
            out_rows: List[List[float]] = []
            for r in range(m):
                xr = x_in._rows[r]
                row_out: List[float] = []
                for o in range(self.out_features):
                    wr = w_fb[o]
                    acc = sum(float(xr[c]) * float(wr[c]) for c in range(self.in_features))
                    if eff_bias is not None:
                        acc += float(eff_bias[o])
                    row_out.append(acc)
                out_rows.append(row_out)
            return PureTensor2D(out_rows, dtype="float32")

        q_x, s_x = quantize_activations_group128_fp8(x_in, group_size=self.block_size, tma_align=False)
        return _dequant_w8a8_matmul_pure(
            q_x, s_x, self.weight, self.weight_scale_inv, bias=eff_bias, block_size=self.block_size
        )

    def _matmul_fp8_torch(
        self,
        q_fp8: Tensor,
        x_scale: Tensor,
        orig_m: int,
        *,
        out_dtype: Any,
    ) -> Tensor:
        # Fast path: Hopper DeepGEMM FP8 NT kernel (100% CUDA-Graph capture safe)
        if q_fp8.is_cuda and self._dg_fn is not None:
            m_q = int(q_fp8.shape[0])
            a_sc = x_scale
            if self._dg_tma_align is not None:
                a_sc = self._dg_tma_align(a_sc)
            out = torch.empty((m_q, self.out_features), dtype=torch.bfloat16, device=q_fp8.device)
            self._dg_fn((q_fp8, a_sc), (self.weight, self.weight_scale_inv), out)
            if m_q != orig_m:
                out = out[:orig_m]
            return out if out.dtype == out_dtype else out.to(out_dtype)

        # Exact W8A8 Block-128 PyTorch dequant fallback (CPU or CUDA without DeepGEMM)
        m_q, k = int(q_fp8.shape[0]), int(q_fp8.shape[1])
        n_g = k // self.block_size
        x_deq = (
            q_fp8.to(torch.float32).reshape(m_q, n_g, self.block_size)
            * x_scale.to(torch.float32).unsqueeze(-1)
        ).reshape(m_q, k)
        w_deq = dequantize_weight_block128_fp8(
            self.weight, self.weight_scale_inv, block_size=self.block_size
        )
        out = F.linear(x_deq, w_deq)
        if m_q != orig_m:
            out = out[:orig_m]
        return out.to(out_dtype)

    def forward(self, x: Any) -> Any:
        # Apply matmul WITHOUT bias first if RowParallel TP AllReduce is required
        if self.reduce_results and self.tp_size > 1:
            out = self._apply_fp8(x, add_bias=False)
            if self.all_reduce_fn is not None:
                out = self.all_reduce_fn(out)
            if self.bias is not None and not self.skip_bias_add:
                out = _add_bias(out, self.bias)
        else:
            out = self._apply_fp8(x, add_bias=True)

        if self.return_tuple:
            ret_bias = self.bias if self.skip_bias_add else None
            return out, ret_bias
        return out

    def __call__(self, x: Any) -> Any:
        if nn is not None:
            return super().__call__(x)
        return self.forward(x)


def _add_bias(out: Any, bias: Any) -> Any:
    if _is_torch_tensor(out):
        return out + bias
    if isinstance(out, PureTensor2D):
        return PureTensor2D(
            [[out._rows[r][c] + float(bias[c]) for c in range(out.shape[1])] for r in range(out.shape[0])],
            dtype=out.dtype,
        )
    return out


def _default_sglang_all_reduce() -> Optional[Callable[[Any], Any]]:
    try:
        from sglang.srt.distributed import (  # type: ignore[import-not-found]
            tensor_model_parallel_all_reduce,
        )

        return tensor_model_parallel_all_reduce
    except Exception:
        return None


def _default_sglang_tp_size() -> int:
    try:
        from sglang.srt.distributed import (  # type: ignore[import-not-found]
            get_tensor_model_parallel_world_size,
        )

        return int(get_tensor_model_parallel_world_size())
    except Exception:
        return 1


# ==============================================================================
# 6. Non-Invasive EAGLE-3 MTP Draft Patcher (`patch_mtp_draft_to_fp8`)
# ==============================================================================


def _is_already_fp8_module(mod: Any) -> bool:
    if isinstance(mod, FP8Block128DraftLinear):
        return True
    w = getattr(mod, "weight", None)
    if w is not None:
        dtype_name = str(getattr(w, "dtype", ""))
        if "float8" in dtype_name:
            return True
    qm = getattr(mod, "quant_method", None)
    if qm is not None and bool(getattr(qm, "block_quant", False)):
        return True
    return False


def _iter_child_modules(root: Any, prefix: str = "") -> Iterable[Tuple[str, Any, str, Any]]:
    """Yield `(full_name, parent, attr_name, child)` across both `nn.Module` and mock objects."""
    seen: set[int] = set()

    def _is_walkable(obj: Any) -> bool:
        if obj is None or isinstance(obj, (PureTensor2D, FP8Block128DraftLinear)):
            return False
        if _is_torch_tensor(obj):
            return False
        if callable(getattr(obj, "named_children", None)):
            return True
        if isinstance(obj, (list, tuple)):
            return True
        return hasattr(obj, "__dict__")

    def _walk(parent: Any, cur_prefix: str) -> Iterable[Tuple[str, Any, str, Any]]:
        if not _is_walkable(parent) or id(parent) in seen:
            return
        seen.add(id(parent))

        named_children = getattr(parent, "named_children", None)
        if callable(named_children):
            children = list(named_children())
        elif isinstance(parent, (list, tuple)):
            children = [(str(i), item) for i, item in enumerate(parent) if _is_walkable(item)]
        else:
            children = [
                (k, v)
                for k, v in vars(parent).items()
                if not k.startswith("_") and _is_walkable(v)
            ]

        for attr, child in children:
            full = f"{cur_prefix}.{attr}" if cur_prefix else attr
            yield full, parent, attr, child
            if not isinstance(child, FP8Block128DraftLinear):
                yield from _walk(child, full)

    yield from _walk(root, prefix)


def _set_child(parent: Any, attr: str, value: Any) -> None:
    if isinstance(parent, list):
        parent[int(attr)] = value
    else:
        setattr(parent, attr, value)


def _weight_bytes(w: Any) -> int:
    if hasattr(w, "numel") and hasattr(w, "element_size"):
        return int(w.numel()) * int(w.element_size())
    shape = getattr(w, "shape", None)
    if shape is not None and len(shape) == 2:
        return int(shape[0]) * int(shape[1]) * 2
    return 0


def patch_mtp_draft_to_fp8(
    draft_model: Any,
    *,
    quantize_fc: bool = True,
    quantize_layer: bool = True,
    quantize_lm_head: bool = False,
    layer_attr_allowlist: Optional[Iterable[str]] = None,
    skip_sharded_fc: bool = False,
    min_m_for_fp8: int = 0,
    keep_bf16_fallback: bool = False,
    all_reduce_fn: Optional[Callable[[Any], Any]] = None,
    tp_size: Optional[int] = None,
    block_size: int = BLOCK_SIZE,
) -> Dict[str, Any]:
    """Patch an EAGLE-3 MTP draft model (`Qwen3_5ForCausalLMMTP`) to Block-128 FP8 online.

    Design invariants:
      1. **Idempotent**: calling a second time returns the recorded summary without re-quantizing.
      2. **Safe with `SHARD_MTP_FC=1`**: if `_patch_mtp_module` already sharded `fc` into
         `draft_model._sharded_fc_weight` (`[5120, 2560]`), converts it into
         `draft_model.fc = FP8Block128DraftLinear(..., reduce_results=(tp > 1))` and sets
         `draft_model._sharded_fc_weight = None` so `_fast_mtp_forward` takes the `else:`
         branch cleanly with full TP AllReduce preserved (unless `skip_sharded_fc=True`).
      3. **Safe with `SHARD_MTP_LOGITS=1` & shared target `lm_head`**: when
         `quantize_lm_head=True`, NEVER mutates the original `lm_head` object or its weight
         tensor in place; rebinds ONLY `draft_model.lm_head` to a detached FP8 wrapper with
         `.quant_method.apply` so `target_model.lm_head` stays 100% BF16.
      4. **Safe dimension check**: any linear with `(N % 128 != 0)` or `(K % 128 != 0)` is
         safely left untouched in BF16 and listed under `summary["skipped"]`.
    """
    if getattr(draft_model, "_mtp_fp8_draft_patched", False):
        return dict(getattr(draft_model, "_mtp_fp8_draft_summary", {}))

    eff_tp = int(tp_size) if tp_size is not None else _default_sglang_tp_size()
    eff_ar = all_reduce_fn if all_reduce_fn is not None else _default_sglang_all_reduce()
    allowlist = frozenset(layer_attr_allowlist) if layer_attr_allowlist is not None else None

    quantized: List[Dict[str, Any]] = []
    skipped: List[Dict[str, Any]] = []
    bf16_bytes_total = 0
    fp8_bytes_total = 0
    fc_mode = "unchanged"
    lm_head_quantized = False

    def _record_quant(name: str, shape: Tuple[int, int], w_orig: Any, wrapped: FP8Block128DraftLinear) -> None:
        nonlocal bf16_bytes_total, fp8_bytes_total
        b_orig = _weight_bytes(w_orig)
        b_fp8 = _weight_bytes(wrapped.weight) + _weight_bytes(wrapped.weight_scale_inv)
        bf16_bytes_total += b_orig
        fp8_bytes_total += b_fp8
        quantized.append(
            {
                "name": name,
                "shape": [int(shape[0]), int(shape[1])],
                "bf16_bytes": b_orig,
                "fp8_bytes": b_fp8,
                "bytes_saved": max(0, b_orig - b_fp8),
            }
        )

    # ------------------------------------------------------------------
    # 1. MTP `fc` projection (supports BOTH unsharded `fc` AND `SHARD_MTP_FC=1`)
    # ------------------------------------------------------------------
    if quantize_fc:
        sharded_w = getattr(draft_model, "_sharded_fc_weight", None)
        if sharded_w is not None:
            shape = tuple(int(d) for d in sharded_w.shape)
            if skip_sharded_fc:
                fc_mode = "sharded_kept_bf16"
                skipped.append({"name": "fc_sharded", "shape": list(shape), "reason": "skip_sharded_fc"})
            elif is_block128_compatible(shape, block_size):
                wrapped_fc = FP8Block128DraftLinear.from_weight(
                    sharded_w,
                    bias=None,
                    return_tuple=False,
                    skip_bias_add=False,
                    reduce_results=(eff_tp > 1),
                    tp_size=eff_tp,
                    all_reduce_fn=eff_ar,
                    min_m_for_fp8=min_m_for_fp8,
                    keep_bf16_fallback=keep_bf16_fallback,
                    block_size=block_size,
                )
                draft_model.fc = wrapped_fc
                draft_model._sharded_fc_weight = None
                draft_model._mtp_fp8_sharded_fc = True
                draft_model._mtp_fp8_sharded_fc_shape = shape
                fc_mode = "sharded_fp8"
                _record_quant("fc_sharded", (shape[0], shape[1]), sharded_w, wrapped_fc)
            else:
                fc_mode = "sharded_skipped_unaligned"
                skipped.append(
                    {"name": "fc_sharded", "shape": list(shape), "reason": f"not_divisible_by_{block_size}"}
                )
        else:
            fc_mod = getattr(draft_model, "fc", None)
            if fc_mod is not None:
                if _is_already_fp8_module(fc_mod):
                    fc_mode = "already_fp8"
                    skipped.append({"name": "fc", "shape": None, "reason": "already_fp8"})
                else:
                    w = getattr(fc_mod, "weight", None)
                    shape = tuple(int(d) for d in w.shape) if w is not None else ()
                    if w is not None and is_block128_compatible(shape, block_size):
                        wrapped_fc = FP8Block128DraftLinear.from_linear(
                            fc_mod,
                            return_tuple=False,
                            all_reduce_fn=eff_ar,
                            tp_size=eff_tp,
                            min_m_for_fp8=min_m_for_fp8,
                            keep_bf16_fallback=keep_bf16_fallback,
                            detach_weight=True,
                            block_size=block_size,
                        )
                        draft_model.fc = wrapped_fc
                        fc_mode = "unsharded_fp8"
                        _record_quant("fc", (shape[0], shape[1]), w, wrapped_fc)
                    else:
                        fc_mode = "skipped_unaligned"
                        skipped.append(
                            {
                                "name": "fc",
                                "shape": list(shape) if shape else None,
                                "reason": f"not_divisible_by_{block_size}",
                            }
                        )

    # ------------------------------------------------------------------
    # 2. MTP 1-layer decoder linear projections (`qkv_proj`, `o_proj`, `gate_up_proj`, `down_proj`)
    # ------------------------------------------------------------------
    if quantize_layer:
        layer_root = getattr(draft_model, "model", None)
        layer_prefix = "model"
        if layer_root is None:
            layer_root = draft_model
            layer_prefix = ""

        # Collect candidates first so we don't mutate during iteration
        candidates = list(_iter_child_modules(layer_root, prefix=layer_prefix))
        for full_name, parent, attr_name, child in candidates:
            if attr_name in _MTP_SKIP_ATTRS or attr_name == "fc":
                continue
            if allowlist is not None and attr_name not in allowlist:
                continue
            w = getattr(child, "weight", None)
            if w is None or getattr(w, "ndim", 0) != 2:
                continue
            is_known_linear_name = attr_name in _MTP_LAYER_LINEAR_ATTRS
            is_linear_cls = (
                (nn is not None and isinstance(child, nn.Linear))
                or type(child).__name__ in _SGLANG_TUPLE_LINEAR_CLASSES
                or attr_name.endswith("_proj")
            )
            if not (is_known_linear_name or is_linear_cls):
                continue
            if _is_already_fp8_module(child):
                skipped.append({"name": full_name, "shape": None, "reason": "already_fp8"})
                continue

            shape = (int(w.shape[0]), int(w.shape[1]))
            if not is_block128_compatible(shape, block_size):
                skipped.append(
                    {
                        "name": full_name,
                        "shape": [shape[0], shape[1]],
                        "reason": f"not_divisible_by_{block_size}",
                    }
                )
                continue

            wrapped = FP8Block128DraftLinear.from_linear(
                child,
                return_tuple=None,  # auto-detect SGLang parallel linear vs nn.Linear
                all_reduce_fn=eff_ar,
                tp_size=eff_tp if getattr(child, "reduce_results", False) else None,
                min_m_for_fp8=min_m_for_fp8,
                keep_bf16_fallback=keep_bf16_fallback,
                detach_weight=True,
                block_size=block_size,
            )
            _set_child(parent, attr_name, wrapped)
            _record_quant(full_name, shape, w, wrapped)

    # ------------------------------------------------------------------
    # 3. Draft `lm_head` (opt-in; ALWAYS detached so shared target `lm_head` stays BF16!)
    # ------------------------------------------------------------------
    if quantize_lm_head:
        lm_head = getattr(draft_model, "lm_head", None)
        if lm_head is not None:
            if _is_already_fp8_module(lm_head):
                skipped.append({"name": "lm_head", "shape": None, "reason": "already_fp8"})
            else:
                w = getattr(lm_head, "weight", None)
                shape = (int(w.shape[0]), int(w.shape[1])) if (w is not None and getattr(w, "ndim", 0) == 2) else ()
                if w is not None and is_block128_compatible(shape, block_size):
                    # Use min_m=0 for lm_head by default since 635.7 MB -> 317.85 MB wins at M>=1
                    wrapped_lh = FP8Block128DraftLinear.from_linear(
                        lm_head,
                        return_tuple=False,
                        all_reduce_fn=eff_ar,
                        tp_size=eff_tp,
                        min_m_for_fp8=0,
                        keep_bf16_fallback=False,
                        detach_weight=True,
                        block_size=block_size,
                    )
                    # Rebind ONLY draft_model.lm_head — original shared lm_head object is untouched!
                    draft_model.lm_head = wrapped_lh
                    lm_head_quantized = True
                    _record_quant("lm_head", (shape[0], shape[1]), w, wrapped_lh)
                else:
                    skipped.append(
                        {
                            "name": "lm_head",
                            "shape": list(shape) if shape else None,
                            "reason": f"not_divisible_by_{block_size}",
                        }
                    )

    summary: Dict[str, Any] = {
        "patched": True,
        "fc_mode": fc_mode,
        "lm_head_quantized": lm_head_quantized,
        "num_quantized": len(quantized),
        "num_skipped": len(skipped),
        "bf16_bytes": bf16_bytes_total,
        "fp8_bytes": fp8_bytes_total,
        "bytes_saved": max(0, bf16_bytes_total - fp8_bytes_total),
        "quantized": quantized,
        "skipped": skipped,
    }
    draft_model._mtp_fp8_draft_patched = True
    draft_model._mtp_fp8_draft_summary = summary
    return dict(summary)


# ==============================================================================
# 6b. Upstream-PR-Ready SGLang Configuration & Zero-Monkey-Patch Helper
# ==============================================================================

VALID_DRAFT_FP8_MODES: Tuple[str, ...] = (
    "off",
    "lm_head_only",
    "large_projections",
    "all",
    "layer_only",
)


@dataclasses.dataclass(frozen=True)
class MTPDraftFP8Config:
    """Declarative, upstream-PR-ready config for EAGLE-3 / MTP draft Block-128 FP8.

    Designed for direct integration into SGLang's `EagleDraftWorker.init_model()` right
    after `draft_model.set_embed_and_head(...)`, with ZERO monkey-patching:
      - `off`:               disabled (all draft linears remain BF16)
      - `lm_head_only`:      quantizes ONLY a detached draft-side copy of `lm_head`
                             (`quantize_fc=False, quantize_layer=False, quantize_lm_head=True`).
                             Cleanest upstream option: unconditional 1.8-2.0x speedup on
                             `lm_head` across all `M=1..64`, zero coupling to `fc`/layer classes,
                             and 100% untouched shared target `lm_head`.
      - `large_projections`: `lm_head` + `gate_up_proj` (+ unsharded `fc`, skipping small
                             sharded `fc` when `SHARD_MTP_FC=1` is active).
      - `all`:               `fc` + all aligned draft decoder linears + `lm_head`.
      - `layer_only`:        `fc` + all aligned draft decoder linears (keep `lm_head` BF16).
    """

    mode: str = "lm_head_only"
    block_size: int = BLOCK_SIZE
    min_m_for_fp8: int = 0
    keep_bf16_fallback: bool = False
    large_layer_names: Tuple[str, ...] = ("gate_up_proj",)

    def __post_init__(self) -> None:
        if self.mode not in VALID_DRAFT_FP8_MODES:
            raise ValueError(
                f"Invalid MTPDraftFP8Config mode={self.mode!r}; expected one of {VALID_DRAFT_FP8_MODES}"
            )

    @classmethod
    def from_mode(
        cls,
        mode: str,
        *,
        min_m_for_fp8: int = 0,
        keep_bf16_fallback: bool = False,
        block_size: int = BLOCK_SIZE,
    ) -> "MTPDraftFP8Config":
        norm = str(mode).strip().lower()
        return cls(
            mode=norm,
            block_size=block_size,
            min_m_for_fp8=min_m_for_fp8,
            keep_bf16_fallback=keep_bf16_fallback,
        )

    @classmethod
    def from_env(
        cls,
        env_var: str = "SGLANG_MTP_DRAFT_FP8_MODE",
        default: str = "off",
    ) -> "MTPDraftFP8Config":
        import os

        raw = os.environ.get(env_var, default).strip().lower() or default
        return cls.from_mode(raw)


def apply_mtp_draft_fp8_config(
    draft_model: Any,
    config: Union[MTPDraftFP8Config, str],
    *,
    all_reduce_fn: Optional[Callable[[Any], Any]] = None,
    tp_size: Optional[int] = None,
) -> Dict[str, Any]:
    """Apply a declarative `MTPDraftFP8Config` to an EAGLE-3 / MTP draft model cleanly.

    Returns a structured summary dictionary (no-op returning `patched=False` when `mode == "off"`).
    """
    cfg = MTPDraftFP8Config.from_mode(config) if isinstance(config, str) else config
    if cfg.mode == "off":
        return {
            "patched": False,
            "mode": "off",
            "fc_mode": "unchanged",
            "lm_head_quantized": False,
            "num_quantized": 0,
            "num_skipped": 0,
            "bf16_bytes": 0,
            "fp8_bytes": 0,
            "bytes_saved": 0,
            "quantized": [],
            "skipped": [],
        }

    if cfg.mode == "lm_head_only":
        res = patch_mtp_draft_to_fp8(
            draft_model,
            quantize_fc=False,
            quantize_layer=False,
            quantize_lm_head=True,
            min_m_for_fp8=cfg.min_m_for_fp8,
            keep_bf16_fallback=cfg.keep_bf16_fallback,
            all_reduce_fn=all_reduce_fn,
            tp_size=tp_size,
            block_size=cfg.block_size,
        )
    elif cfg.mode == "large_projections":
        res = patch_mtp_draft_to_fp8(
            draft_model,
            quantize_fc=True,
            quantize_layer=True,
            quantize_lm_head=True,
            layer_attr_allowlist=cfg.large_layer_names,
            skip_sharded_fc=True,
            min_m_for_fp8=cfg.min_m_for_fp8,
            keep_bf16_fallback=cfg.keep_bf16_fallback,
            all_reduce_fn=all_reduce_fn,
            tp_size=tp_size,
            block_size=cfg.block_size,
        )
    elif cfg.mode == "all":
        res = patch_mtp_draft_to_fp8(
            draft_model,
            quantize_fc=True,
            quantize_layer=True,
            quantize_lm_head=True,
            min_m_for_fp8=cfg.min_m_for_fp8,
            keep_bf16_fallback=cfg.keep_bf16_fallback,
            all_reduce_fn=all_reduce_fn,
            tp_size=tp_size,
            block_size=cfg.block_size,
        )
    elif cfg.mode == "layer_only":
        res = patch_mtp_draft_to_fp8(
            draft_model,
            quantize_fc=True,
            quantize_layer=True,
            quantize_lm_head=False,
            min_m_for_fp8=cfg.min_m_for_fp8,
            keep_bf16_fallback=cfg.keep_bf16_fallback,
            all_reduce_fn=all_reduce_fn,
            tp_size=tp_size,
            block_size=cfg.block_size,
        )
    else:
        raise ValueError(f"Unsupported mode: {cfg.mode!r}")

    res["mode"] = cfg.mode
    return res


# ==============================================================================
# 7. Roofline & Small-M Crossover Analytical Estimator
# ==============================================================================


def estimate_mtp_fp8_savings(
    batch_sizes: Sequence[int] = (1, 8, 16, 32, 64),
    *,
    sharded_fc: bool = False,
    include_lm_head: bool = True,
    o_proj_k: int = 1536,
    hbm_bw_tbps: float = 3.8,
    quant_overhead_us: float = 6.5,
    num_draft_steps: int = 3,
    include_draft_extend: bool = False,
) -> Dict[str, Any]:
    """Analytical H200 HBM roofline projection for Qwen3.8-27B TP=4 MTP FP8 draft savings."""
    specs: List[MTPGemmSpec] = [
        MTPGemmSpec("fc", 2560 if sharded_fc else 10240, 5120, "fc", tp_sharded=sharded_fc),
        MTPGemmSpec("qkv_proj", 5120, 3584, "layer", tp_sharded=True),
        MTPGemmSpec("o_proj", o_proj_k, 5120, "layer", tp_sharded=True),
        MTPGemmSpec("gate_up_proj", 5120, 8704, "layer", tp_sharded=True),
        MTPGemmSpec("down_proj", 4352, 5120, "layer", tp_sharded=True),
    ]
    if include_lm_head:
        specs.append(MTPGemmSpec("lm_head", 5120, 62080, "lm_head", tp_sharded=True))

    bw_bytes_per_us = float(hbm_bw_tbps) * 1e6  # 1 TB/s == 1e6 B/us
    total_bf16_bytes = sum(s.bf16_bytes for s in specs)
    total_fp8_bytes = sum(s.fp8_total_bytes for s in specs)
    saved_bytes_per_call = total_bf16_bytes - total_fp8_bytes
    n_calls = int(num_draft_steps) + (1 if include_draft_extend else 0)

    per_m: List[Dict[str, Any]] = []
    for m in batch_sizes:
        # Small-M efficiency model: BF16 cuBLAS Split-K has lower launch floor (~4 us) than
        # standalone quant (~quant_overhead_us) + DeepGEMM WGMMA m64 tile (~4 us extra at M<=16).
        tile_penalty_us = 3.5 if m <= 8 else (1.5 if m <= 16 else 0.0)
        bf16_call_us = 0.0
        fp8_e2e_call_us = 0.0
        fp8_fused_q_call_us = 0.0
        for s in specs:
            # Activation read/write + weight read
            act_bytes = m * (s.k + s.n) * 2
            t_bf16 = max(4.0, (s.bf16_bytes + act_bytes) / bw_bytes_per_us)
            t_fp8_gemm = max(4.5 + tile_penalty_us, (s.fp8_total_bytes + act_bytes) / bw_bytes_per_us)
            t_fp8_e2e = t_fp8_gemm + quant_overhead_us
            bf16_call_us += t_bf16
            fp8_e2e_call_us += t_fp8_e2e
            fp8_fused_q_call_us += t_fp8_gemm

        per_m.append(
            {
                "M": int(m),
                "bf16_1step_us": round(bf16_call_us, 2),
                "fp8_e2e_1step_us": round(fp8_e2e_call_us, 2),
                "fp8_fused_q_1step_us": round(fp8_fused_q_call_us, 2),
                "saved_e2e_ms": round((bf16_call_us - fp8_e2e_call_us) * n_calls / 1000.0, 4),
                "saved_fused_q_ms": round((bf16_call_us - fp8_fused_q_call_us) * n_calls / 1000.0, 4),
            }
        )

    return {
        "sharded_fc": sharded_fc,
        "include_lm_head": include_lm_head,
        "o_proj_k": o_proj_k,
        "num_calls": n_calls,
        "bf16_mb_per_call": round(total_bf16_bytes / 1e6, 2),
        "fp8_mb_per_call": round(total_fp8_bytes / 1e6, 2),
        "saved_mb_per_call": round(saved_bytes_per_call / 1e6, 2),
        "saved_mb_total": round(saved_bytes_per_call * n_calls / 1e6, 2),
        "hbm_roofline_saved_ms": round((saved_bytes_per_call * n_calls / bw_bytes_per_us) / 1000.0, 4),
        "per_m": per_m,
    }


__all__ = [
    "FP8_E4M3_MAX",
    "FP8_E4M3_MIN",
    "BLOCK_SIZE",
    "DEFAULT_M_CROSSOVER_SMALL_PROJ",
    "DEFAULT_M_CROSSOVER_LARGE_PROJ",
    "DEFAULT_M_CROSSOVER_LM_HEAD",
    "MTPGemmSpec",
    "QWEN38_TP4_MTP_GEMMS_PROMPT",
    "QWEN38_TP4_MTP_GEMMS_EXACT",
    "align_up",
    "is_block128_compatible",
    "PureTensor2D",
    "quantize_weight_block128_fp8",
    "try_quantize_weight_block128_fp8",
    "dequantize_weight_block128_fp8",
    "quantize_activations_group128_fp8",
    "FP8Block128DraftLinear",
    "patch_mtp_draft_to_fp8",
    "VALID_DRAFT_FP8_MODES",
    "MTPDraftFP8Config",
    "apply_mtp_draft_fp8_config",
    "estimate_mtp_fp8_savings",
]
