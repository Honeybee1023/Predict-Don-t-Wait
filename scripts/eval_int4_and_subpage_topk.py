#!/usr/bin/env python3
"""Offline Indexer Quality, INT4 Quantization, Subpage/Page TopK & Temporal tau_prev Evaluator.

Evaluates one or more trained Track-1A / Small-D / Recipe-Lab Indexer checkpoints
(matching `scripts/train_track1a_v2_balancing.py` and `sparseattn/research/indexer_v2.py`:
`D=16/32/64/128`, `lin`, `hf4/hf8`, `pose_full`, `qswiglu256`, `shswiglu256`,
`sep512/sep1024/sep2048`, `relu`/`lse`/`mix_lse`/`max`, `input_shift=0/1/4`) on
16K/64K/128K eval caches (or deterministic synthetic `--smoke` caches) across 3 core
research questions:

  (a) D=32 INT4 PTQ (16 B/tok!) vs FP8 E4M3 (32 B/tok) vs BF16 (64 B/tok):
      - Exact symmetric signed INT4 (`[-8, +7]`) key quantization matching
        `sparseattn/decode/d32_p64_cuda.py`:
        1. Per-token absmax scale (`scale = max(|K_t|) / 7.0`, `USE_K_SCALE=true`).
        2. Global/static scale (`p99.5` / `p99.9` / `absmax/7`, `USE_K_SCALE=false`,
           0 extra bytes/token -> exact 16 B/tok at D=32).
        3. Hadamard-rotated INT4 (`K' = K @ H_D`, `Q' = Q @ H_D`):
           mathematically orthogonal (`dot(Q@H_D, K@H_D) == dot(Q, K)`), crushing
           channel outliers before 4-bit quantization. For NoPE/isotropic-norm linear
           heads, `H_D` fuses offline into projection weights (`W_q' = (I x H_D) W_q`,
           `W_k' = (I x H_D) W_k`) for ZERO runtime overhead; for partial-RoPE heads,
           post-RoPE FWHT takes only `log2(D)=5` register warp-shuffles at D=32.
      - Reports exact non-local `KL`, `mass@K`, `recall@K`, and deltas vs BF16 & FP8.

  (b) Zero-Retrain Subpage-8/16/32 & Page-64 Max-Reduce TopK vs Exact Token TopK:
      - Given exact token scores `s[0..S-1]` (with `sink=4`, `local=124` forced top),
        compares:
          1. Exact token-level `top-2048`
          2. Subpage-8 max-reduce (`top-256 chunks x 8 = 2048`)
          3. Subpage-16 max-reduce (`top-128 chunks x 16 = 2048`)
          4. Subpage-32 max-reduce (`top-64 chunks x 32 = 2048`)
          5. Page-64 max-reduce (`top-32 pages x 64 = 2048`)
          6. Subpage-16 mean-reduce
          7. Page-64 top-2-mean-reduce
      - Always returns exact `k_eff = min(budget, valid_len)` unique valid causal
        indices with 100% of `sink + local` tokens preserved, reporting exact
        `mass@2048` and `mass_drop_vs_exact`.

  (c) Temporal Threshold `tau_prev` Exact TopK Survivor Analysis:
      - On consecutive query positions (`q_{t-1} -> q_t` with `pos[t] == pos[t-1] + 1`),
        computes `tau_{t-1}` = the `k`-th highest causal score for `q_{t-1}`, and counts
        survivors of `q_t` with `score_t >= tau_{t-1} - margin` for margins
        `0.0, 0.25, 0.5, 1.0`, plus exact pass rate (`survivors >= k`, meaning bit-exact
        `top-k` with zero fallback).

Usage:
    # Fast end-to-end synthetic smoke test (CPU or GPU, even without PyTorch):
    python3 scripts/eval_int4_and_subpage_topk.py --smoke \
        --out-json /tmp/eval_smoke.json --out-md /tmp/eval_smoke.md

    # Real offline evaluation on 16K/64K/128K eval caches (GPU or CPU with PyTorch):
    python3 scripts/eval_int4_and_subpage_topk.py \
        --ckpt d32_lin=/path/to/small_d_ladder/s0_d32_r16_relu_lin_pose/weights-final.pt \
        --ckpt d64_lin=/path/to/small_d_ladder/s0_d64_r16_relu_lin_pose/weights-final.pt \
        --eval-cache 16k=/path/to/eval_cache_16k.pt \
        --eval-cache 64k=/path/to/eval_cache_64k.pt \
        --eval-cache 128k=/path/to/eval_cache_128k.pt \
        --out-json results/eval_int4_subpage.json \
        --out-md results/eval_int4_subpage.md
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, fields as dc_fields
import json
import math
from pathlib import Path
import random
import statistics
import sys
import time
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

try:
    import torch
    from torch import Tensor, nn
    import torch.nn.functional as F

    HAS_TORCH = True
except ImportError:  # Allows pure-Python CPU unit tests & --smoke without PyTorch installed
    torch = None  # type: ignore[assignment]
    Tensor = Any  # type: ignore[misc,assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    HAS_TORCH = False

SCHEMA_VERSION = "1.0"
FLOOR_SCORE = 1.0e30
DEFAULT_BUDGET = 2048
DEFAULT_SINK = 4
DEFAULT_LOCAL = 124
DEFAULT_TAU_MARGINS: Tuple[float, ...] = (0.0, 0.25, 0.5, 1.0)

QUANT_MODES: Tuple[str, ...] = (
    "bf16",
    "fp8_k",
    "fp8_qk",
    "int4_pertok",
    "int4_static_p995",
    "int4_static_p999",
    "int4_static_absmax",
    "int4_had_pertok",
    "int4_had_static_p995",
    "int4_had_static_p999",
    "int4_had_static_absmax",
)

# (name, chunk_size, reduce_mode)
SELECTION_SPECS: Tuple[Tuple[str, int, str], ...] = (
    ("exact_tok", 1, "exact"),
    ("subpage8_max", 8, "max"),
    ("subpage16_max", 16, "max"),
    ("subpage32_max", 32, "max"),
    ("page64_max", 64, "max"),
    ("subpage16_mean", 16, "mean"),
    ("page64_top2mean", 64, "top2_mean"),
)


# ==============================================================================
# 1. Hadamard Orthogonal Transform & Zero-Overhead Weight Fusion
# ==============================================================================


def is_power_of_two(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def build_hadamard_matrix_py(d: int) -> List[List[float]]:
    """Construct normalized Sylvester Walsh-Hadamard matrix H_d (H^T H = I, H = H^T).

    For power-of-2 dimensions (16, 32, 64, 128), returns full `H_d / sqrt(d)`.
    For non-power-of-2 even dimensions, returns a block-diagonal orthogonal Hadamard
    matrix built from maximal power-of-2 blocks so `H^T H = I` still holds strictly.
    """
    if d <= 0:
        raise ValueError(f"Dimension d must be positive, got {d}")
    if is_power_of_two(d):
        mat = [[1.0]]
        size = 1
        while size < d:
            nxt: List[List[float]] = []
            for row in mat:
                nxt.append(row + row)
            for row in mat:
                nxt.append(row + [-v for v in row])
            mat = nxt
            size *= 2
        inv_sqrt = 1.0 / math.sqrt(float(d))
        return [[v * inv_sqrt for v in row] for row in mat]

    # Block-diagonal fallback for arbitrary positive integers
    out = [[0.0] * d for _ in range(d)]
    off = 0
    rem = d
    while rem > 0:
        blk = 1 << (rem.bit_length() - 1)
        sub = build_hadamard_matrix_py(blk)
        for i in range(blk):
            for j in range(blk):
                out[off + i][off + j] = sub[i][j]
        off += blk
        rem -= blk
    return out


def apply_hadamard_py(vec: Sequence[float], h_mat: Optional[Sequence[Sequence[float]]] = None) -> List[float]:
    """Compute `vec @ H_d` in pure Python (for a 1D vector of length `d`)."""
    d = len(vec)
    h = h_mat if h_mat is not None else build_hadamard_matrix_py(d)
    # H is symmetric, so (vec @ H)[j] = sum_i vec[i] * H[i][j] = sum_i vec[i] * H[j][i]
    return [sum(vec[i] * row[i] for i in range(d)) for row in h]


def build_hadamard_matrix_torch(
    d: int,
    device: Any = None,
    dtype: Any = None,
) -> Tensor:
    """Construct normalized orthogonal Walsh-Hadamard matrix `H_d` as a PyTorch Tensor."""
    if not HAS_TORCH:
        raise RuntimeError("PyTorch is required for build_hadamard_matrix_torch")
    dt = dtype if dtype is not None else torch.float32
    if is_power_of_two(d):
        h = torch.ones((1, 1), dtype=torch.float32, device=device)
        size = 1
        while size < d:
            top = torch.cat([h, h], dim=1)
            bot = torch.cat([h, -h], dim=1)
            h = torch.cat([top, bot], dim=0)
            size *= 2
        h = h * (1.0 / math.sqrt(float(d)))
        return h.to(dtype=dt)
    py_h = build_hadamard_matrix_py(d)
    return torch.tensor(py_h, dtype=dt, device=device)


def apply_hadamard_torch(x: Tensor, h_mat: Optional[Tensor] = None) -> Tensor:
    """Apply normalized orthogonal Hadamard rotation along the last dimension (`x @ H_d`)."""
    if not HAS_TORCH:
        raise RuntimeError("PyTorch is required for apply_hadamard_torch")
    d = int(x.shape[-1])
    h = h_mat if h_mat is not None else build_hadamard_matrix_torch(d, device=x.device, dtype=torch.float32)
    h_f = h.to(device=x.device, dtype=torch.float32)
    return torch.matmul(x.float(), h_f).to(x.dtype)


def fuse_hadamard_into_linear_weight(weight: Any, head_dim: int) -> Any:
    """Fuse orthogonal `H_D` offline into an `nn.Linear` projection weight `[num_heads*D, H]`.

    Since `F.linear(x, W) = x @ W^T` produces `[..., D]` per head, applying `H_D` to the
    output yields `(x @ W^T) @ H_D = x @ (H_D^T @ W)^T = x @ (H_D @ W)^T` (as `H_D` is
    symmetric). Thus replacing `W` with `(I x H_D) @ W` offline yields bit-equivalent dot
    products `dot(x_q W_q'^T, x_k W_k'^T) == dot(x_q W_q^T, x_k W_k^T)` at ZERO runtime
    overhead (exact for NoPE + isotropic-norm heads; for partial-RoPE heads, `H_{D-d_rope}`
    fuses offline into the NoPE slice or full `H_D` runs in `log2(D)` warp-shuffles).
    """
    if HAS_TORCH and isinstance(weight, torch.Tensor):
        if weight.ndim != 2 or weight.shape[0] % head_dim != 0:
            raise ValueError(f"Expected 2D weight with rows divisible by head_dim={head_dim}, got {tuple(weight.shape)}")
        n_heads = weight.shape[0] // head_dim
        in_dim = weight.shape[1]
        h = build_hadamard_matrix_torch(head_dim, device=weight.device, dtype=torch.float32)
        w_3d = weight.float().view(n_heads, head_dim, in_dim)
        # Left-multiply each [D, in_dim] block by H_D
        fused = torch.matmul(h.unsqueeze(0), w_3d).view(n_heads * head_dim, in_dim)
        return fused.to(weight.dtype)

    # Pure-Python list-of-lists [out_features, in_features]
    rows = len(weight)
    if rows == 0 or rows % head_dim != 0:
        raise ValueError(f"Expected row count divisible by head_dim={head_dim}, got {rows}")
    in_dim = len(weight[0])
    n_heads = rows // head_dim
    h_py = build_hadamard_matrix_py(head_dim)
    out: List[List[float]] = []
    for hi in range(n_heads):
        blk = weight[hi * head_dim : (hi + 1) * head_dim]
        for r in range(head_dim):
            h_row = h_py[r]
            out.append([sum(h_row[k] * blk[k][c] for k in range(head_dim)) for c in range(in_dim)])
    return out


def compute_crest_factor_py(keys_2d: Sequence[Sequence[float]]) -> float:
    """Mean per-token peak-to-RMS ratio `max(|k_t|) / rms(k_t)` (measures outlier spikiness)."""
    vals: List[float] = []
    for k in keys_2d:
        if not k:
            continue
        rms = math.sqrt(sum(v * v for v in k) / float(len(k)))
        if rms > 1e-12:
            vals.append(max(abs(v) for v in k) / rms)
    return float(sum(vals) / max(1, len(vals)))


def compute_crest_factor_torch(k: Tensor) -> float:
    """Mean per-token peak-to-RMS ratio `max(|k_t|) / rms(k_t)` across all tokens/groups."""
    kf = k.float()
    rms = kf.square().mean(dim=-1).sqrt().clamp_min(1e-12)
    amax = kf.abs().amax(dim=-1)
    return float((amax / rms).mean().item())


# ==============================================================================
# 2. Exact Quantization Primitives (BF16, FP8 E4M3FN, INT4 Per-Token & Static)
# ==============================================================================


def bytes_per_token(key_dim: int, quant_mode: str) -> float:
    """Effective indexer K-cache footprint in bytes per token per KV group."""
    if quant_mode == "bf16":
        return float(2 * key_dim)
    if quant_mode in ("fp8_k", "fp8_qk"):
        return float(key_dim)
    if quant_mode in ("int4_pertok", "int4_had_pertok"):
        # D/2 bytes for packed INT4 nibbles + 2 bytes for FP16 per-token scale (or 4B FP32 in kernel)
        return float(key_dim) * 0.5 + 2.0
    if quant_mode in (
        "int4_static_p995",
        "int4_static_p999",
        "int4_static_absmax",
        "int4_had_static_p995",
        "int4_had_static_p999",
        "int4_had_static_absmax",
    ):
        # 0 extra bytes/token -> exact 16.0 B/tok at D=32!
        return float(key_dim) * 0.5
    raise ValueError(f"Unknown quant_mode: {quant_mode!r}")


def _round_bf16_scalar_py(v: float) -> float:
    """Round a finite Python float to IEEE BF16 precision (7 mantissa bits)."""
    if v == 0.0 or not math.isfinite(v):
        return v
    m, e = math.frexp(abs(v))
    # m in [0.5, 1.0); 7 explicit mantissa bits + implicit 1 -> step = 2^-8 on [0.5, 1.0)
    q = round(m * 256.0) / 256.0
    out = math.ldexp(q, e)
    return -out if v < 0.0 else out


def _round_fp8_e4m3fn_scalar_py(v: float) -> float:
    """Emulate IEEE/OCP FP8 E4M3FN (max=448.0, bias=7, 3-bit mantissa, subnormals 2^-9)."""
    if v == 0.0:
        return 0.0
    sign = -1.0 if v < 0.0 else 1.0
    av = min(abs(v), 448.0)
    # Normal range starts at 2^-6 = 0.015625; subnormal step is 2^-9
    if av < (1.0 / 64.0):
        step = 1.0 / 512.0
        return sign * (round(av / step) * step)
    m, e = math.frexp(av)  # av = m * 2^e, m in [0.5, 1.0)
    # 3 explicit mantissa bits -> 16 steps on [0.5, 1.0) (unit = 2^-4)
    q = round(m * 16.0) / 16.0
    val = min(math.ldexp(q, e), 448.0)
    return sign * val


def quantize_bf16_py(vec: Sequence[float]) -> List[float]:
    return [_round_bf16_scalar_py(float(v)) for v in vec]


def quantize_fp8_e4m3_py(vec: Sequence[float]) -> List[float]:
    """Per-vector symmetric dynamic FP8 E4M3FN fake quantization (matches `eval_multi_ckpt.py`)."""
    amax = max((abs(float(v)) for v in vec), default=0.0)
    scale = max(amax, 1e-12) / 448.0
    inv_s = 1.0 / scale
    return [_round_fp8_e4m3fn_scalar_py(max(-448.0, min(448.0, float(v) * inv_s))) * scale for v in vec]


def quantize_int4_pertok_py(vec: Sequence[float]) -> Tuple[List[float], List[int], float]:
    """Exact symmetric signed INT4 (`[-8, +7]`) with per-token absmax scale (`max(|K_t|)/7.0`).

    Matches `sparseattn/decode/d32_p64_cuda.py` `pack_d32_int4_k_kernel` (`USE_K_SCALE=true`).
    Returns `(dequantized_floats, signed_int4_codes, scale)`.
    """
    amax = max((abs(float(v)) for v in vec), default=0.0)
    scale = max(amax / 7.0, 1e-8)
    inv_s = 1.0 / scale
    codes = [max(-8, min(7, int(round(float(v) * inv_s)))) for v in vec]
    deq = [float(q) * scale for q in codes]
    return deq, codes, scale


def calibrate_static_int4_scale_py(
    keys_flat: Sequence[float],
    quantile_spec: str = "p999",
) -> float:
    """Calibrate static INT4 scale `quantile(|K|, q) / 7.0` (`USE_K_SCALE=false`, 0 B/tok scale)."""
    if not keys_flat:
        return 1e-8
    abs_vals = sorted(abs(float(v)) for v in keys_flat)
    n = len(abs_vals)
    if quantile_spec == "absmax":
        val = abs_vals[-1]
    elif quantile_spec == "p999":
        idx = min(n - 1, max(0, int(round(0.999 * (n - 1)))))
        val = abs_vals[idx]
    elif quantile_spec == "p995":
        idx = min(n - 1, max(0, int(round(0.995 * (n - 1)))))
        val = abs_vals[idx]
    else:
        q_prob = float(quantile_spec)
        if not (0.0 < q_prob <= 1.0):
            raise ValueError(f"Invalid quantile_spec: {quantile_spec!r}")
        idx = min(n - 1, max(0, int(round(q_prob * (n - 1)))))
        val = abs_vals[idx]
    return max(val / 7.0, 1e-8)


def quantize_int4_static_py(vec: Sequence[float], static_scale: float) -> Tuple[List[float], List[int]]:
    """Exact symmetric signed INT4 (`[-8, +7]`) with static scale (`USE_K_SCALE=false`)."""
    sc = max(float(static_scale), 1e-8)
    inv_s = 1.0 / sc
    codes = [max(-8, min(7, int(round(float(v) * inv_s)))) for v in vec]
    deq = [float(q) * sc for q in codes]
    return deq, codes


def quantize_bf16_torch(x: Tensor) -> Tensor:
    return x.to(torch.bfloat16).float()


def quantize_fp8_e4m3_torch(x: Tensor) -> Tensor:
    """Per-vector symmetric dynamic FP8 E4M3FN fake quantization (matches `eval_multi_ckpt.py`)."""
    xf = x.float()
    amax = xf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
    scale = amax / 448.0
    scaled = (xf / scale).clamp(-448.0, 448.0)
    if hasattr(torch, "float8_e4m3fn"):
        q = scaled.to(torch.float8_e4m3fn).float()
    else:
        # Rare fallback for old PyTorch builds without float8_e4m3fn
        q = torch.tensor(
            [_round_fp8_e4m3fn_scalar_py(float(v)) for v in scaled.reshape(-1).tolist()],
            dtype=torch.float32,
            device=x.device,
        ).view_as(scaled)
    return q * scale


def quantize_int4_pertok_torch(k: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
    """Exact symmetric signed INT4 (`[-8, +7]`) per-token absmax scale (`max(|K_t|)/7.0`).

    Matches `pack_d32_int4_k_kernel` (`USE_K_SCALE=true`): `round` uses IEEE round-to-nearest-even
    (`__float2int_rn`). Returns `(k_deq_fp32, q_int8_in_m8_p7, scale_fp32)`.
    """
    kf = k.float()
    amax = kf.abs().amax(dim=-1, keepdim=True)
    scale = (amax / 7.0).clamp(min=1e-8)
    q = torch.round(kf / scale).clamp(-8.0, 7.0)
    return q * scale, q.to(torch.int8), scale.squeeze(-1)


def calibrate_static_int4_scale_torch(k: Tensor, quantile_spec: str = "p999") -> float:
    """Calibrate scalar `static_k_scale = quantile(|K|, q) / 7.0` (`USE_K_SCALE=false`).

    Subsamples deterministically when `k.numel() > 2_000_000` so 128K calibration stays
    fast (<2 ms) and avoids `torch.quantile`'s 2^24 element limit.
    """
    kf = k.detach().float().abs().reshape(-1)
    if kf.numel() == 0:
        return 1e-8
    if quantile_spec == "absmax":
        val = float(kf.max().item())
        return max(val / 7.0, 1e-8)
    q_map = {"p995": 0.995, "p999": 0.999}
    q_prob = q_map[quantile_spec] if quantile_spec in q_map else float(quantile_spec)
    if not (0.0 < q_prob <= 1.0):
        raise ValueError(f"Invalid quantile_spec: {quantile_spec!r}")
    if kf.numel() > 2_000_000:
        stride = max(1, kf.numel() // 1_000_000)
        kf = kf[::stride]
    val = float(torch.quantile(kf, q_prob).item())
    return max(val / 7.0, 1e-8)


def quantize_int4_static_torch(k: Tensor, static_scale: float) -> Tuple[Tensor, Tensor]:
    """Exact symmetric signed INT4 (`[-8, +7]`) with scalar `static_k_scale` (`USE_K_SCALE=false`)."""
    sc = max(float(static_scale), 1e-8)
    kf = k.float()
    q = torch.round(kf / sc).clamp(-8.0, 7.0)
    return q * sc, q.to(torch.int8)


def prepare_qk_for_quant_mode_torch(
    q: Tensor,  # [Q, G, R, D]
    k: Tensor,  # [S, G, D] or [S, D]
    quant_mode: str,
    *,
    h_mat: Optional[Tensor] = None,
    static_scale_override: Optional[float] = None,
) -> Tuple[Tensor, Tensor, Dict[str, float]]:
    """Transform `(q, k)` according to `quant_mode` and return `(q_eval_f32, k_eval_f32, meta)`."""
    meta: Dict[str, float] = {}
    d = int(q.shape[-1])
    use_had = quant_mode.startswith("int4_had_")

    if use_had:
        h = h_mat if h_mat is not None else build_hadamard_matrix_torch(d, device=q.device, dtype=torch.float32)
        q_work = apply_hadamard_torch(q.float(), h)
        k_work = apply_hadamard_torch(k.float(), h)
    else:
        q_work = q.float()
        k_work = k.float()

    meta["k_crest_factor"] = compute_crest_factor_torch(k_work)

    if quant_mode == "bf16":
        return quantize_bf16_torch(q_work), quantize_bf16_torch(k_work), meta
    if quant_mode == "fp8_k":
        return quantize_bf16_torch(q_work), quantize_fp8_e4m3_torch(k_work), meta
    if quant_mode == "fp8_qk":
        return quantize_fp8_e4m3_torch(q_work), quantize_fp8_e4m3_torch(k_work), meta
    if quant_mode in ("int4_pertok", "int4_had_pertok"):
        k_deq, _, sc_t = quantize_int4_pertok_torch(k_work)
        meta["mean_k_scale"] = float(sc_t.mean().item())
        return quantize_bf16_torch(q_work), k_deq, meta
    if quant_mode in (
        "int4_static_p995",
        "int4_static_p999",
        "int4_static_absmax",
        "int4_had_static_p995",
        "int4_had_static_p999",
        "int4_had_static_absmax",
    ):
        qspec = quant_mode.rsplit("_", 1)[-1]
        sc = (
            float(static_scale_override)
            if static_scale_override is not None
            else calibrate_static_int4_scale_torch(k_work, qspec)
        )
        k_deq, _ = quantize_int4_static_torch(k_work, sc)
        meta["static_k_scale"] = sc
        return quantize_bf16_torch(q_work), k_deq, meta
    raise ValueError(f"Unsupported quant_mode: {quant_mode!r}")


# ==============================================================================
# 3. Exact Score Computation, Causal/Floor Masking, KL, Mass@K, Recall@K
# ==============================================================================


def combine_indexer_scores_torch(
    dots: Tensor,  # [G, R, Q, S]
    w: Tensor,  # [Q, G, R]
    activation: str,
    key_dim: int,
    negative_slope: float = 0.02,
) -> Tensor:
    """Combine `dots [G, R, Q, S]` and `w [Q, G, R]` into `[G, Q, S]` FP32 scores.

    Matches `CleanGroupIndexer._combine_scores` and `Track1Av2Engine._attention` exactly.
    """
    dots_f = dots.float()
    w_f = w.float().permute(1, 2, 0).unsqueeze(-1)  # [G, R, Q, 1]
    if activation == "relu":
        return (F.relu(dots_f) * w_f).sum(dim=1)
    if activation == "lse":
        return torch.logsumexp(dots_f * w_f, dim=1)
    if activation == "mix_lse":
        sr = dots_f * w_f
        return 0.5 * sr.mean(dim=1) + 0.5 * torch.logsumexp(sr, dim=1)
    if activation == "max":
        return (dots_f * w_f).max(dim=1).values
    if activation == "leaky_relu":
        return (F.leaky_relu(dots_f, negative_slope=negative_slope) * w_f).sum(dim=1)
    if activation == "softplus":
        return (F.softplus(dots_f) * w_f).sum(dim=1)
    if activation == "silu":
        return (F.silu(dots_f) * w_f).sum(dim=1)
    if activation == "identity":
        return (dots_f * w_f).sum(dim=1)
    if activation in ("scaled_silu", "scaled_gelu", "scaled_lsoftplus", "scaled_posw_silu"):
        sqrt_d = float(key_dim) ** 0.5
        z = dots_f * (1.0 / sqrt_d)
        w_eff = w_f * sqrt_d
        if activation == "scaled_silu":
            act = F.silu(z)
        elif activation == "scaled_gelu":
            act = z * torch.sigmoid(1.702 * z)
        elif activation == "scaled_lsoftplus":
            act = 0.25 * z + 0.75 * F.softplus(z)
        else:
            act = F.silu(z)
            w_eff = F.softplus(w_eff)
        return (act * w_eff).sum(dim=1)
    raise ValueError(f"Unsupported activation: {activation!r}")


def score_qk_torch(
    q: Tensor,  # [Q, G, R, D]
    k: Tensor,  # [S, G, D] or [S, D]
    w: Tensor,  # [Q, G, R]
    activation: str,
    *,
    negative_slope: float = 0.02,
    additive_bias: Optional[Tensor] = None,
) -> Tensor:
    """Compute raw FP32 group scores `[G, Q, S]` matching `train_track1a_v2_balancing.py`."""
    q_len, g, r, d = q.shape
    s_len = int(k.shape[0])
    if k.ndim == 3:
        # [G, R*Q, D] @ [G, D, S] -> [G, R, Q, S]
        q_3d = q.float().permute(1, 2, 0, 3).reshape(g, r * q_len, d)
        k_3d = k.float().permute(1, 2, 0)
        dots = torch.bmm(q_3d, k_3d).view(g, r, q_len, s_len)
    else:
        q_2d = q.float().permute(1, 2, 0, 3).reshape(g * r * q_len, d)
        dots = torch.matmul(q_2d, k.float().t()).view(g, r, q_len, s_len)
    scores = combine_indexer_scores_torch(dots, w, activation, key_dim=d, negative_slope=negative_slope)
    if additive_bias is not None:
        scores = scores + additive_bias.float()
    return scores


def combine_indexer_scores_py(
    dots_rs: Sequence[Sequence[float]],  # [R][S] for one (g, q)
    w_r: Sequence[float],  # [R]
    activation: str,
    negative_slope: float = 0.02,
) -> List[float]:
    """Pure-Python equivalent of `combine_indexer_scores_torch` for a single `(g, q)` row."""
    r_cnt = len(dots_rs)
    s_len = len(dots_rs[0]) if r_cnt > 0 else 0
    out = [0.0] * s_len
    if activation == "relu":
        for r in range(r_cnt):
            wr = float(w_r[r])
            row = dots_rs[r]
            for s in range(s_len):
                v = row[s]
                if v > 0.0:
                    out[s] += v * wr
        return out
    if activation == "leaky_relu":
        for r in range(r_cnt):
            wr = float(w_r[r])
            row = dots_rs[r]
            for s in range(s_len):
                v = row[s]
                out[s] += (v if v > 0.0 else v * negative_slope) * wr
        return out
    if activation == "identity":
        for r in range(r_cnt):
            wr = float(w_r[r])
            row = dots_rs[r]
            for s in range(s_len):
                out[s] += row[s] * wr
        return out
    if activation in ("lse", "mix_lse", "max"):
        for s in range(s_len):
            sr = [dots_rs[r][s] * float(w_r[r]) for r in range(r_cnt)]
            mx = max(sr)
            if activation == "max":
                out[s] = mx
            else:
                lse = mx + math.log(sum(math.exp(v - mx) for v in sr))
                if activation == "lse":
                    out[s] = lse
                else:
                    mean_v = sum(sr) / float(r_cnt)
                    out[s] = 0.5 * mean_v + 0.5 * lse
        return out
    raise ValueError(f"Unsupported pure-Python activation: {activation!r}")


def apply_causal_and_floor_mask_torch(
    raw_scores: Tensor,  # [G, Q, S]
    query_positions: Tensor,  # [Q]
    key_positions: Tensor,  # [S]
    *,
    sink: int = DEFAULT_SINK,
    local: int = DEFAULT_LOCAL,
) -> Tuple[Tensor, Tensor, Tensor]:
    """Return `(masked_scores [G, Q, S], causal [Q, S], floor [Q, S])`."""
    pk = key_positions[None, :]
    pq = query_positions[:, None]
    causal = pk <= pq
    floor = torch.zeros_like(causal)
    if sink > 0:
        floor |= causal & (pk < sink)
    if local > 0:
        floor |= causal & (pk > (pq - local))
    masked = raw_scores.float().masked_fill(~causal[None, :, :], float("-inf"))
    masked = masked.masked_fill(floor[None, :, :], FLOOR_SCORE)
    return masked, causal, floor


def apply_causal_and_floor_mask_py(
    raw_scores_1d: Sequence[float],
    q_pos: int,
    key_positions: Sequence[int],
    *,
    sink: int = DEFAULT_SINK,
    local: int = DEFAULT_LOCAL,
) -> Tuple[List[float], List[bool], List[bool]]:
    """Pure-Python causal + deterministic floor masking (`sink=4`, `local=124`)."""
    masked: List[float] = []
    causal: List[bool] = []
    floor: List[bool] = []
    local_lo = q_pos - local
    for sc, kp in zip(raw_scores_1d, key_positions):
        is_c = kp <= q_pos
        is_f = is_c and ((sink > 0 and kp < sink) or (local > 0 and kp > local_lo))
        causal.append(is_c)
        floor.append(is_f)
        if not is_c:
            masked.append(float("-inf"))
        elif is_f:
            masked.append(FLOOR_SCORE)
        else:
            masked.append(float(sc))
    return masked, causal, floor


def compute_nonlocal_kl_torch(
    raw_scores: Tensor,  # [G, Q, S]
    teacher_probs: Tensor,  # [G, Q, S]
    query_positions: Tensor,  # [Q]
    key_positions: Tensor,  # [S]
    *,
    sink: int = DEFAULT_SINK,
    local: int = DEFAULT_LOCAL,
) -> Tuple[float, int]:
    """Exact non-local KL matching `train_track1a_v2_balancing.py` & `fused_rhead_kl.py`.

    Returns `(mean_kl, num_valid_rows)`.
    """
    pk = key_positions[None, :]
    pq = query_positions[:, None]
    nl_mask = (pk <= pq) & (pk >= sink) & (pk <= pq - local)  # [Q, S]
    p_nl = torch.where(nl_mask[None, :, :], teacher_probs.float(), torch.zeros_like(teacher_probs, dtype=torch.float32))
    mass = p_nl.sum(dim=-1, keepdim=True)  # [G, Q, 1]
    valid = (mass.squeeze(-1) > 1e-6) & (nl_mask.any(dim=-1)[None, :])  # [G, Q]
    vcnt = int(valid.sum().item())
    if vcnt == 0:
        return 0.0, 0
    p_norm = torch.where(valid[:, :, None], p_nl / mass.clamp_min(1e-12), torch.zeros_like(p_nl))
    s_nl = raw_scores.float().masked_fill(~nl_mask[None, :, :], float("-inf"))
    # Avoid NaN on completely-masked invalid rows before masking them out
    s_safe = torch.where(valid[:, :, None], s_nl, torch.zeros_like(s_nl))
    log_q = torch.log_softmax(s_safe, dim=-1)
    log_p = torch.log(p_norm.clamp_min(1e-12))
    kl_row = torch.where(nl_mask[None, :, :], p_norm * (log_p - log_q), torch.zeros_like(p_norm)).sum(dim=-1)
    kl_sum = float(torch.where(valid, kl_row, torch.zeros_like(kl_row)).double().sum().item())
    return kl_sum / float(vcnt), vcnt


def compute_nonlocal_kl_py(
    raw_scores_1d: Sequence[float],
    teacher_probs_1d: Sequence[float],
    q_pos: int,
    key_positions: Sequence[int],
    *,
    sink: int = DEFAULT_SINK,
    local: int = DEFAULT_LOCAL,
) -> Optional[float]:
    """Exact non-local KL for a single `(g, q)` row in pure Python; returns None if invalid."""
    nl_idx = [i for i, kp in enumerate(key_positions) if sink <= kp <= q_pos - local and kp <= q_pos]
    if not nl_idx:
        return None
    p_vals = [float(teacher_probs_1d[i]) for i in nl_idx]
    mass = sum(p_vals)
    if mass <= 1e-6:
        return None
    p_norm = [p / mass for p in p_vals]
    s_vals = [float(raw_scores_1d[i]) for i in nl_idx]
    mx = max(s_vals)
    lse = mx + math.log(sum(math.exp(s - mx) for s in s_vals))
    kl = 0.0
    for p, s in zip(p_norm, s_vals):
        if p > 0.0:
            kl += p * (math.log(max(p, 1e-12)) - (s - lse))
    return kl


# ==============================================================================
# 4. Exact TopK & Zero-Retrain Subpage-8/16/32 / Page-64 Max/Mean/Top2Mean TopK
# ==============================================================================


def select_exact_topk_torch(masked_scores: Tensor, k: int) -> Tensor:
    """Deterministic exact top-k over `[G, Q, S]` breaking ties by oldest key index."""
    s = int(masked_scores.shape[-1])
    k_eff = min(int(k), s)
    if k_eff <= 0:
        raise ValueError(f"k must be >= 1, got {k}")
    if s < 2**19:
        bits = (masked_scores.float().contiguous() + 0.0).view(torch.int32).long()
        ordered = torch.where(bits < 0, ~bits, bits ^ 0x80000000) & 0xFFFFFFFF
        key_idx = torch.arange(s, device=masked_scores.device, dtype=torch.long)
        packed = (ordered << 19) + ((2**19 - 1) - key_idx[None, None, :])
        return packed.topk(k_eff, dim=-1, sorted=True).indices
    return masked_scores.float().topk(k_eff, dim=-1, sorted=True).indices


def select_exact_topk_py(masked_scores_1d: Sequence[float], k: int) -> List[int]:
    """Deterministic exact top-k breaking ties by smallest key index."""
    s = len(masked_scores_1d)
    k_eff = min(int(k), s)
    if k_eff <= 0:
        raise ValueError(f"k must be >= 1, got {k}")
    order = sorted(range(s), key=lambda i: (-masked_scores_1d[i], i))
    return order[:k_eff]


def select_chunked_topk_torch(
    raw_scores: Tensor,  # [G, Q, S]
    query_positions: Tensor,  # [Q]
    key_positions: Tensor,  # [S]
    k: int,
    chunk_size: int,
    reduce_mode: str = "max",
    *,
    sink: int = DEFAULT_SINK,
    local: int = DEFAULT_LOCAL,
) -> Tensor:
    """Zero-retrain subpage/page chunked TopK selector over `[G, Q, S]`.

    Supports `reduce_mode in ("max", "mean", "top2_mean")` and any `chunk_size >= 1`
    (e.g., 8, 16, 32, 64).
    Guarantees:
      - Always returns exact `k_eff = min(k, S)` unique indices per `(g, q)`.
      - Every selected index is valid causal (`key_pos <= q_pos`) whenever `valid_cnt >= k_eff`.
      - 100% of deterministic floor tokens (`sink + local`) are preserved.
      - When `valid_len % chunk_size == 0` and `k % chunk_size == 0`, identically matches
        exact `top-(k // chunk_size) chunks x chunk_size` selection!
      - When `q_pos` falls mid-chunk (partial tail chunk), selects full highest-scoring chunks
        first (floor chunks first) and takes the top remaining valid tokens from the single
        boundary chunk to reach exact `k_eff`.
    """
    if reduce_mode == "exact" or chunk_size <= 1:
        masked, _, _ = apply_causal_and_floor_mask_torch(
            raw_scores, query_positions, key_positions, sink=sink, local=local
        )
        return select_exact_topk_torch(masked, k)

    g, q_len, s = raw_scores.shape
    device = raw_scores.device
    c = int(chunk_size)
    k_eff = min(int(k), s)
    if k_eff <= 0:
        raise ValueError(f"k must be >= 1, got {k}")
    if k_eff >= s:
        masked, _, _ = apply_causal_and_floor_mask_torch(
            raw_scores, query_positions, key_positions, sink=sink, local=local
        )
        return select_exact_topk_torch(masked, k_eff)

    masked_scores, causal, floor = apply_causal_and_floor_mask_torch(
        raw_scores, query_positions, key_positions, sink=sink, local=local
    )
    num_chunks = (s + c - 1) // c
    s_pad = num_chunks * c
    pad_n = s_pad - s

    raw_f = raw_scores.float()
    if pad_n > 0:
        raw_pad = F.pad(raw_f, (0, pad_n), value=float("-inf"))
        causal_pad = F.pad(causal, (0, pad_n), value=False)
        floor_pad = F.pad(floor, (0, pad_n), value=False)
    else:
        raw_pad = raw_f
        causal_pad = causal
        floor_pad = floor

    raw_c = raw_pad.view(g, q_len, num_chunks, c)
    causal_c = causal_pad.view(1, q_len, num_chunks, c)
    floor_c = floor_pad.view(1, q_len, num_chunks, c)

    # Interior valid (causal & non-floor) vs any valid causal token in each chunk
    chunk_has_valid = causal_c.any(dim=-1)  # [1, Q, C_num]
    chunk_has_floor = floor_c.any(dim=-1)  # [1, Q, C_num]
    valid_scores = raw_c.masked_fill(~causal_c, float("-inf"))

    if reduce_mode == "max":
        reduced = valid_scores.amax(dim=-1)
    elif reduce_mode == "mean":
        cnt = causal_c.float().sum(dim=-1).clamp_min(1.0)
        v_sum = torch.where(causal_c, raw_c, torch.zeros_like(raw_c)).sum(dim=-1)
        reduced = v_sum / cnt
    elif reduce_mode == "top2_mean":
        top_n = min(2, c)
        t2 = valid_scores.topk(k=top_n, dim=-1).values  # [G, Q, C_num, top_n]
        finite = torch.isfinite(t2)
        t2_cnt = finite.float().sum(dim=-1).clamp_min(1.0)
        reduced = torch.where(finite, t2, torch.zeros_like(t2)).sum(dim=-1) / t2_cnt
    else:
        raise ValueError(f"Unsupported reduce_mode: {reduce_mode!r}")

    chunk_scores = torch.where(
        chunk_has_floor,
        torch.full_like(reduced, FLOOR_SCORE),
        torch.where(chunk_has_valid, reduced, torch.full_like(reduced, float("-inf"))),
    )  # [G, Q, num_chunks]

    # Select enough top chunks to strictly cover >= k_eff valid tokens even with one partial tail chunk.
    # Deterministic tie-break by smallest chunk index (matching indexer_v2.py).
    m_chunks = min(num_chunks, (k_eff + c - 1) // c + 1)
    if num_chunks < 2**19:
        bits = (chunk_scores.contiguous() + 0.0).view(torch.int32).long()
        ordered = torch.where(bits < 0, ~bits, bits ^ 0x80000000) & 0xFFFFFFFF
        c_idx = torch.arange(num_chunks, device=device, dtype=torch.long)
        packed_c = (ordered << 19) + ((2**19 - 1) - c_idx[None, None, :])
        top_chunks = packed_c.topk(m_chunks, dim=-1, sorted=True).indices  # [G, Q, m_chunks]
    else:
        top_chunks = chunk_scores.topk(m_chunks, dim=-1, sorted=True).indices

    # Expand selected chunks to candidate token indices [G, Q, m_chunks, C]
    offsets = torch.arange(c, device=device, dtype=torch.long)
    cand_4d = top_chunks.unsqueeze(-1) * c + offsets[None, None, None, :]  # [G, Q, m_chunks, C]
    in_bounds_4d = cand_4d < s
    cand_safe_4d = cand_4d.clamp(max=s - 1)
    cand_flat_safe = cand_safe_4d.reshape(g, q_len, m_chunks * c)
    cand_causal_4d = (
        causal.unsqueeze(0).expand(g, -1, -1).gather(-1, cand_flat_safe).view(g, q_len, m_chunks, c) & in_bounds_4d
    )
    cand_floor_4d = (
        floor.unsqueeze(0).expand(g, -1, -1).gather(-1, cand_flat_safe).view(g, q_len, m_chunks, c) & in_bounds_4d
    )
    cand_tok_sc_4d = masked_scores.gather(-1, cand_flat_safe).view(g, q_len, m_chunks, c)
    cand_tok_sc_4d = cand_tok_sc_4d.masked_fill(~cand_causal_4d, float("-inf"))

    # Exact scale-free within-chunk rank (descending by score, ascending by offset) in (0, 0.5)
    # so arbitrary score magnitudes never saturate and never cross integer chunk priorities.
    within_order = torch.argsort(cand_tok_sc_4d, dim=-1, descending=True, stable=True)
    rank_vals = torch.arange(c, 0, -1, device=device, dtype=torch.float32) * (0.5 / float(c + 1))
    tok_tie_4d = torch.empty_like(cand_tok_sc_4d)
    tok_tie_4d.scatter_(-1, within_order, rank_vals.view(1, 1, 1, c).expand_as(within_order))

    chunk_rank = torch.arange(m_chunks, device=device, dtype=torch.float32).view(1, 1, m_chunks, 1)
    chunk_prio = float(m_chunks) - chunk_rank  # [1, 1, m_chunks, 1] in [1..m_chunks]
    composite = torch.where(
        cand_causal_4d,
        torch.where(cand_floor_4d, float(m_chunks + 2) + tok_tie_4d, chunk_prio + tok_tie_4d),
        torch.where(in_bounds_4d, torch.full_like(cand_tok_sc_4d, -1.0e10), torch.full_like(cand_tok_sc_4d, float("-inf"))),
    ).reshape(g, q_len, m_chunks * c)

    pos_in_cand = select_exact_topk_torch(composite, k_eff)
    chosen = cand_flat_safe.gather(-1, pos_in_cand)
    return chosen


def select_chunked_topk_py(
    raw_scores_1d: Sequence[float],
    q_pos: int,
    key_positions: Sequence[int],
    k: int,
    chunk_size: int,
    reduce_mode: str = "max",
    *,
    sink: int = DEFAULT_SINK,
    local: int = DEFAULT_LOCAL,
) -> List[int]:
    """Pure-Python exact equivalent of `select_chunked_topk_torch` for a single `(g, q)` row."""
    masked, causal, floor = apply_causal_and_floor_mask_py(
        raw_scores_1d, q_pos, key_positions, sink=sink, local=local
    )
    s = len(raw_scores_1d)
    k_eff = min(int(k), s)
    if reduce_mode == "exact" or chunk_size <= 1:
        return select_exact_topk_py(masked, k_eff)

    c = int(chunk_size)
    num_chunks = (s + c - 1) // c
    chunk_entries: List[Tuple[float, int, List[int]]] = []
    for ci in range(num_chunks):
        a = ci * c
        b = min(s, a + c)
        valid_ids = [i for i in range(a, b) if causal[i]]
        if not valid_ids:
            chunk_entries.append((float("-inf"), ci, []))
            continue
        has_fl = any(floor[i] for i in valid_ids)
        if has_fl:
            sc = FLOOR_SCORE
        else:
            vals = [float(raw_scores_1d[i]) for i in valid_ids]
            if reduce_mode == "max":
                sc = max(vals)
            elif reduce_mode == "mean":
                sc = sum(vals) / float(len(vals))
            elif reduce_mode == "top2_mean":
                svals = sorted(vals, reverse=True)
                top2 = svals[: min(2, len(svals))]
                sc = sum(top2) / float(len(top2))
            else:
                raise ValueError(f"Unsupported reduce_mode: {reduce_mode!r}")
        chunk_entries.append((sc, ci, valid_ids))

    # Sort descending by chunk score, ascending by chunk index
    chunk_entries.sort(key=lambda t: (-t[0], t[1]))

    selected: List[int] = []
    # Gather floor chunks first (guaranteed first by FLOOR_SCORE), then highest-scoring chunks
    for _, _, valid_ids in chunk_entries:
        if not valid_ids:
            continue
        need = k_eff - len(selected)
        if need <= 0:
            break
        if len(valid_ids) <= need:
            selected.extend(valid_ids)
        else:
            # Boundary chunk: take top-`need` tokens by masked score (floor first, then raw score, oldest tie)
            ranked = sorted(valid_ids, key=lambda i: (-masked[i], i))
            selected.extend(ranked[:need])
            break

    # If total valid causal tokens < k_eff (edge case when q_pos + 1 < k), pad deterministically
    if len(selected) < k_eff:
        used = set(selected)
        for i in range(s):
            if i not in used:
                selected.append(i)
                if len(selected) == k_eff:
                    break
    return selected


def compute_mass_and_recall_torch(
    chosen_idx: Tensor,  # [G, Q, K_eff]
    teacher_probs: Tensor,  # [G, Q, S]
    query_positions: Tensor,  # [Q]
    key_positions: Tensor,  # [S]
    k: int,
    *,
    exact_idx: Optional[Tensor] = None,
) -> Dict[str, float]:
    """Compute exact `mass@k`, `oracle_mass@k`, `recall@k` (set overlap vs teacher top-k),
    and optional `overlap_vs_exact@k`.
    """
    g, q_len, s = teacher_probs.shape
    k_eff = min(int(k), s, int(chosen_idx.shape[-1]))
    chosen_g = chosen_idx[..., :k_eff]
    if chosen_g.shape[0] == 1 and g > 1:
        chosen_g = chosen_g.expand(g, -1, -1)
    p_f = teacher_probs.float()
    causal = key_positions[None, :] <= query_positions[:, None]  # [Q, S]
    p_causal = p_f.masked_fill(~causal[None, :, :], float("-inf"))

    # Captured teacher mass
    mass = float(p_f.gather(-1, chosen_g).sum(dim=-1).mean().item())

    # Oracle teacher top-k indices & mass
    oracle_top = select_exact_topk_torch(p_causal, k_eff)  # [G, Q, k_eff]
    oracle_mass = float(p_f.gather(-1, oracle_top).sum(dim=-1).mean().item())

    # Exact set-overlap recall@k via scatter-mark (100% vectorized on GPU/CPU!)
    oracle_mark = torch.zeros((g, q_len, s), dtype=torch.float32, device=p_f.device)
    oracle_mark.scatter_(-1, oracle_top, 1.0)
    recall = float(oracle_mark.gather(-1, chosen_g).sum(dim=-1).mean().item() / float(k_eff))

    miss = max(0.0, 1.0 - mass)
    oracle_miss = max(0.0, 1.0 - oracle_mass)
    excess_miss = max(0.0, oracle_mass - mass)
    out = {
        "mass": mass,
        "miss": miss,
        "oracle_mass": oracle_mass,
        "oracle_miss": oracle_miss,
        "excess_miss": excess_miss,
        "mass_ratio": mass / max(oracle_mass, 1e-12),
        "miss_ratio": miss / max(oracle_miss, 1e-12),
        "recall": recall,
    }
    if exact_idx is not None:
        exact_g = exact_idx[..., :k_eff]
        if exact_g.shape[0] == 1 and g > 1:
            exact_g = exact_g.expand(g, -1, -1)
        ex_mark = torch.zeros((g, q_len, s), dtype=torch.float32, device=p_f.device)
        ex_mark.scatter_(-1, exact_g, 1.0)
        out["overlap_vs_exact"] = float(
            ex_mark.gather(-1, chosen_g).sum(dim=-1).mean().item() / float(k_eff)
        )
    return out


def compute_mass_and_recall_py(
    chosen_idx_1d: Sequence[int],
    teacher_probs_1d: Sequence[float],
    q_pos: int,
    key_positions: Sequence[int],
    k: int,
    *,
    exact_idx_1d: Optional[Sequence[int]] = None,
) -> Dict[str, float]:
    """Pure-Python equivalent of `compute_mass_and_recall_torch` for a single `(g, q)` row."""
    s = len(teacher_probs_1d)
    k_eff = min(int(k), s, len(chosen_idx_1d))
    chosen = list(chosen_idx_1d[:k_eff])
    mass = sum(float(teacher_probs_1d[i]) for i in chosen)

    p_causal = [float(p) if kp <= q_pos else float("-inf") for p, kp in zip(teacher_probs_1d, key_positions)]
    oracle_top = select_exact_topk_py(p_causal, k_eff)
    oracle_mass = sum(float(teacher_probs_1d[i]) for i in oracle_top)
    recall = len(set(chosen) & set(oracle_top)) / float(k_eff)

    miss = max(0.0, 1.0 - mass)
    oracle_miss = max(0.0, 1.0 - oracle_mass)
    excess_miss = max(0.0, oracle_mass - mass)
    out = {
        "mass": mass,
        "miss": miss,
        "oracle_mass": oracle_mass,
        "oracle_miss": oracle_miss,
        "excess_miss": excess_miss,
        "mass_ratio": mass / max(oracle_mass, 1e-12),
        "miss_ratio": miss / max(oracle_miss, 1e-12),
        "recall": recall,
    }
    if exact_idx_1d is not None:
        out["overlap_vs_exact"] = len(set(chosen) & set(exact_idx_1d[:k_eff])) / float(k_eff)
    return out


# ==============================================================================
# 5. Temporal Threshold `tau_prev` Exact TopK Survivor Analysis
# ==============================================================================


def _summarize_survivor_counts(
    counts: Sequence[int],
    k: int,
    seq_len: int,
) -> Dict[str, float]:
    if not counts:
        return {
            "num_transitions": 0,
            "pass_rate": 0.0,
            "mean_survivors": 0.0,
            "median_survivors": 0.0,
            "p95_survivors": 0.0,
            "p99_survivors": 0.0,
            "max_survivors": 0.0,
            "survivor_ratio_vs_seq": 0.0,
        }
    n = len(counts)
    sc = sorted(counts)
    passes = sum(1 for c in counts if c >= k)
    mean_c = sum(counts) / float(n)
    med_c = float(statistics.median(sc))
    p95_c = float(sc[min(n - 1, int(math.floor(0.95 * (n - 1))))])
    p99_c = float(sc[min(n - 1, int(math.floor(0.99 * (n - 1))))])
    max_c = float(sc[-1])
    return {
        "num_transitions": n,
        "pass_rate": passes / float(n),
        "mean_survivors": mean_c,
        "median_survivors": med_c,
        "p95_survivors": p95_c,
        "p99_survivors": p99_c,
        "max_survivors": max_c,
        "survivor_ratio_vs_seq": mean_c / float(max(1, seq_len)),
    }


def analyze_tau_prev_survivors_torch(
    masked_scores: Tensor,  # [G, Q, S]
    query_positions: Tensor,  # [Q]
    *,
    k: int = DEFAULT_BUDGET,
    margins: Sequence[float] = DEFAULT_TAU_MARGINS,
) -> Dict[str, Dict[str, float]]:
    """Measure temporal threshold `tau_{t-1}` survivor counts and bit-exact pass rate.

    For every consecutive query pair `(t-1, t)` with `query_positions[t] == query_positions[t-1] + 1`
    and at least `k` causal tokens at `t-1`:
      - `tau_{t-1}` = the `k`-th highest score of `masked_scores[:, t-1, :]`.
      - For each `margin`, count tokens of `q_t` with `masked_scores[:, t, :] >= tau_{t-1} - margin`.
      - `pass_exact` iff `survivors >= k` (guarantees bit-exact `top-k` over survivors with zero fallback).
    """
    g, q_len, s = masked_scores.shape
    qpos_list = [int(v) for v in query_positions.detach().cpu().tolist()]
    pair_indices = [t for t in range(1, q_len) if qpos_list[t] == qpos_list[t - 1] + 1 and (qpos_list[t - 1] + 1) >= k]
    k_eff = min(int(k), s)
    per_margin_counts: Dict[str, List[int]] = {f"{float(m):g}": [] for m in margins}

    if pair_indices and s >= k_eff:
        prev_idx = torch.tensor([t - 1 for t in pair_indices], dtype=torch.long, device=masked_scores.device)
        cur_idx = torch.tensor(pair_indices, dtype=torch.long, device=masked_scores.device)
        sc_prev = masked_scores[:, prev_idx, :].float()  # [G, P, S]
        sc_cur = masked_scores[:, cur_idx, :].float()  # [G, P, S]
        # k-th highest score of q_{t-1}
        tau_prev = sc_prev.topk(k_eff, dim=-1, sorted=True).values[..., -1:]  # [G, P, 1]
        for m in margins:
            thresh = tau_prev - float(m)
            surv = (sc_cur >= thresh).sum(dim=-1).reshape(-1).detach().cpu().tolist()
            per_margin_counts[f"{float(m):g}"].extend(int(c) for c in surv)

    return {mk: _summarize_survivor_counts(cnts, k_eff, s) for mk, cnts in per_margin_counts.items()}


def analyze_tau_prev_survivors_py(
    masked_scores_qs: Sequence[Sequence[float]],  # [Q][S] for one group
    query_positions: Sequence[int],
    *,
    k: int = DEFAULT_BUDGET,
    margins: Sequence[float] = DEFAULT_TAU_MARGINS,
) -> Dict[str, Dict[str, float]]:
    """Pure-Python equivalent of `analyze_tau_prev_survivors_torch` for `[Q][S]`."""
    q_len = len(masked_scores_qs)
    s = len(masked_scores_qs[0]) if q_len > 0 else 0
    k_eff = min(int(k), s)
    per_margin_counts: Dict[str, List[int]] = {f"{float(m):g}": [] for m in margins}

    for t in range(1, q_len):
        if query_positions[t] != query_positions[t - 1] + 1:
            continue
        if query_positions[t - 1] + 1 < k_eff:
            continue
        prev_sorted = sorted(masked_scores_qs[t - 1], reverse=True)
        tau_prev = prev_sorted[k_eff - 1]
        cur_scores = masked_scores_qs[t]
        for m in margins:
            thresh = tau_prev - float(m)
            cnt = sum(1 for v in cur_scores if v >= thresh)
            per_margin_counts[f"{float(m):g}"].append(cnt)

    return {mk: _summarize_survivor_counts(cnts, k_eff, s) for mk, cnts in per_margin_counts.items()}


# ==============================================================================
# 6. Checkpoint Loader (Exact Match to `train_track1a_v2_balancing.py`)
# ==============================================================================

if HAS_TORCH:

    class ResidualMLPAdapter(nn.Module):
        """Matches `train_track1a_v2_balancing.py`'s `ResidualMLPAdapter` byte-for-byte."""

        def __init__(self, hidden_size: int, bottleneck: int = 512) -> None:
            super().__init__()
            self.up = nn.Linear(hidden_size, bottleneck, bias=False)
            self.down = nn.Linear(bottleneck, hidden_size, bias=False)

        def forward(self, x: Tensor) -> Tensor:
            x_f = x.to(self.up.weight.dtype)
            return x + self.down(F.silu(self.up(x_f))).to(x.dtype)

    class PreNormSwiGLUAdapter(nn.Module):
        """Matches `train_track1a_v2_balancing.py`'s `PreNormSwiGLUAdapter` byte-for-byte."""

        def __init__(self, hidden_size: int, bottleneck: int = 256) -> None:
            super().__init__()
            self.norm_w = nn.Parameter(torch.ones(hidden_size, dtype=torch.float32))
            self.gate_up = nn.Linear(hidden_size, 2 * bottleneck, bias=False)
            self.down = nn.Linear(bottleneck, hidden_size, bias=False)

        def forward(self, x: Tensor) -> Tensor:
            xf = x.float()
            xn = (xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + 1e-6) * self.norm_w).to(
                self.gate_up.weight.dtype
            )
            gate, up = self.gate_up(xn).chunk(2, dim=-1)
            return x + self.down(F.silu(gate) * up).to(x.dtype)

    def _infer_adapter_cls(adapter_sd: Dict[str, Tensor], declared_type: str) -> type:
        """Infer exact adapter module class from state_dict keys.

        Note: `build_small_d_ladder_specs` tagged `adapter_type='prenorm_swiglu'` while
        `BalancingStudentWrapper` checked `adapter_type == 'swiglu'`. Inspecting state_dict
        keys (`gate_up.weight` / `norm_w` vs `up.weight`) guarantees 100% exact loading for
        every checkpoint regardless of string alias!
        """
        keys = list(adapter_sd.keys())
        if any(("gate_up.weight" in k or "norm_w" in k) for k in keys):
            return PreNormSwiGLUAdapter
        if any("up.weight" in k for k in keys):
            return ResidualMLPAdapter
        return PreNormSwiGLUAdapter if declared_type in ("swiglu", "prenorm_swiglu") else ResidualMLPAdapter

    def _infer_bottleneck_from_sd(adapter_sd: Dict[str, Tensor], declared: int) -> int:
        if declared > 0:
            return int(declared)
        for k, v in adapter_sd.items():
            if k.endswith("down.weight") and v.ndim == 2:
                return int(v.shape[1])
            if k.endswith("up.weight") and v.ndim == 2:
                return int(v.shape[0])
        return 0

    class LoadedIndexerModel(nn.Module):
        """Standalone checkpoint wrapper matching `BalancingStudentWrapper.project_layer`."""

        def __init__(
            self,
            name: str,
            cfg: Any,
            num_layers: int,
            *,
            input_shift: int = 0,
            mlp_bottleneck: int = 0,
            separate_qk_mlp: bool = False,
            q_only_mlp: bool = False,
            adapter_cls: Optional[type] = None,
            attention_layers: Optional[List[int]] = None,
            source_path: Optional[str] = None,
        ) -> None:
            super().__init__()
            from sparseattn.research.indexer_v2 import LayerSharedIndexerStack

            self.name = name
            self.cfg = cfg
            self.num_layers = int(num_layers)
            self.input_shift = int(input_shift)
            self.mlp_bottleneck = int(mlp_bottleneck)
            self.separate_qk_mlp = bool(separate_qk_mlp)
            self.q_only_mlp = bool(q_only_mlp)
            self.attention_layers = attention_layers or list(range(self.num_layers))
            self.source_path = source_path
            self.stack = LayerSharedIndexerStack(self.num_layers, cfg)

            ad_cls = adapter_cls or ResidualMLPAdapter
            if self.mlp_bottleneck > 0:
                self.adapters = nn.ModuleList(
                    [ad_cls(cfg.hidden_size, self.mlp_bottleneck) for _ in range(self.num_layers)]
                )
                if self.separate_qk_mlp and not self.q_only_mlp:
                    self.k_adapters = nn.ModuleList(
                        [ad_cls(cfg.hidden_size, self.mlp_bottleneck) for _ in range(self.num_layers)]
                    )
                else:
                    self.k_adapters = nn.ModuleList()
            else:
                self.adapters = nn.ModuleList()
                self.k_adapters = nn.ModuleList()

        def summary_dict(self) -> Dict[str, Any]:
            return {
                "name": self.name,
                "source_path": self.source_path,
                "num_layers": self.num_layers,
                "input_shift": self.input_shift,
                "key_dim": int(self.cfg.key_dim),
                "heads_per_group": int(self.cfg.heads_per_group),
                "num_groups": int(self.cfg.num_groups),
                "rope_mode": str(self.cfg.rope_mode),
                "rope_dim": int(self.cfg.rope_dim),
                "activation": str(self.cfg.activation),
                "per_group_k": bool(self.cfg.per_group_k),
                "k_rms_norm": bool(self.cfg.k_rms_norm),
                "mlp_bottleneck": self.mlp_bottleneck,
                "separate_qk_mlp": self.separate_qk_mlp,
                "q_only_mlp": self.q_only_mlp,
                "adapter_class": type(self.adapters[0]).__name__ if len(self.adapters) > 0 else "none",
            }

        @torch.no_grad()
        def project_layer(
            self,
            layer_idx: int,
            x_q: Tensor,
            x_k: Tensor,
            positions: Tensor,
            query_indices: Optional[Tensor] = None,
        ) -> Tuple[Tensor, Tensor, Tensor, Optional[Tensor]]:
            """Project layer `layer_idx` -> `(q [Q, G, R, D], k [S, (G,) D], w [Q, G, R], r)`.

            If `query_indices` is given, only computes `Q` / `W` / `R` on `query_indices`
            while computing `K` across all `S` positions — huge speedup on 64K/128K eval!
            """
            mod = self.stack.for_layer(layer_idx)
            same_x = x_q.data_ptr() == x_k.data_ptr() and x_q.shape == x_k.shape

            if query_indices is not None:
                xq_sub = x_q if int(x_q.shape[0]) == int(query_indices.numel()) else x_q[query_indices]
                q_pos = positions[query_indices]
                if self.mlp_bottleneck > 0:
                    ad_q = self.adapters[layer_idx]
                    hq = ad_q(xq_sub)
                    if self.q_only_mlp:
                        hk = x_k
                    elif self.separate_qk_mlp and len(self.k_adapters) > 0:
                        hk = self.k_adapters[layer_idx](x_k)
                    else:
                        hk = ad_q(x_k)
                else:
                    hq = xq_sub
                    hk = x_k
                q, _, w = mod.project_tokens(hq, q_pos, detach_input=True)
                # Chunk K projection for long sequences (e.g. 64K/128K) so discarded Q/W never OOMs
                s_len = int(hk.shape[0])
                if s_len > 8192:
                    k_chunks = []
                    for c0 in range(0, s_len, 8192):
                        c1 = min(s_len, c0 + 8192)
                        _, kc, _ = mod.project_tokens(hk[c0:c1], positions[c0:c1], detach_input=True)
                        k_chunks.append(kc)
                    k = torch.cat(k_chunks, dim=0)
                else:
                    _, k, _ = mod.project_tokens(hk, positions, detach_input=True)
                r_coeffs = mod.project_bias_coeffs(hq)
                return q, k, w, r_coeffs

            if self.mlp_bottleneck > 0:
                ad_q = self.adapters[layer_idx]
                if self.q_only_mlp:
                    hq, hk = ad_q(x_q), x_k
                elif self.separate_qk_mlp and len(self.k_adapters) > 0:
                    hq, hk = ad_q(x_q), self.k_adapters[layer_idx](x_k)
                elif same_x:
                    xe = ad_q(x_q)
                    q, k, w = mod.project_tokens(xe, positions, detach_input=True)
                    r_coeffs = mod.project_bias_coeffs(xe)
                    return q, k, w, r_coeffs
                else:
                    hq, hk = ad_q(x_q), ad_q(x_k)
                q, _, w = mod.project_tokens(hq, positions, detach_input=True)
                _, k, _ = mod.project_tokens(hk, positions, detach_input=True)
                r_coeffs = mod.project_bias_coeffs(hq)
                return q, k, w, r_coeffs

            if same_x:
                q, k, w = mod.project_tokens(x_q, positions, detach_input=True)
                r_coeffs = mod.project_bias_coeffs(x_q)
                return q, k, w, r_coeffs
            q, _, w = mod.project_tokens(x_q, positions, detach_input=True)
            _, k, _ = mod.project_tokens(x_k, positions, detach_input=True)
            r_coeffs = mod.project_bias_coeffs(x_q)
            return q, k, w, r_coeffs

    def load_indexer_checkpoint(
        path: Union[str, Path],
        *,
        name: Optional[str] = None,
        device: Union[str, torch.device] = "cpu",
    ) -> LoadedIndexerModel:
        """Load any Track-1A-v2 / Small-D / Recipe-Lab / IndexerV2 checkpoint."""
        from sparseattn.research.indexer_v2 import IndexerV2Config

        p = Path(path)
        ckpt = torch.load(p, map_location="cpu", weights_only=False)
        raw_cfg = dict(ckpt["indexer_cfg"])
        valid_fields = {f.name for f in dc_fields(IndexerV2Config)}
        filtered_cfg = {k: v for k, v in raw_cfg.items() if k in valid_fields}
        if "input_shift_keep" in filtered_cfg and isinstance(filtered_cfg["input_shift_keep"], list):
            filtered_cfg["input_shift_keep"] = tuple(filtered_cfg["input_shift_keep"])
        # Track1A-v2 saves `input_shift` at top level (e.g. 4) while IndexerV2Config validates (0, 1)
        top_shift = int(ckpt.get("input_shift", raw_cfg.get("input_shift", 0)))
        if filtered_cfg.get("input_shift", 0) not in (0, 1):
            filtered_cfg["input_shift"] = 0
        cfg = IndexerV2Config(**filtered_cfg)

        stack_sd = ckpt["stack"] if "stack" in ckpt else ckpt["state_dict"]
        num_layers = int(ckpt.get("num_layers", 0))
        if num_layers <= 0:
            att_layers = ckpt.get("attention_layers")
            if att_layers:
                num_layers = len(att_layers)
            else:
                mod_ids = {
                    int(k.split(".")[1])
                    for k in stack_sd.keys()
                    if k.startswith("modules_unique.") and len(k.split(".")) > 2
                }
                num_layers = (max(mod_ids) + 1) * int(cfg.layer_share_stride) if mod_ids else 1

        adapters_sd = ckpt.get("adapters") or {}
        k_adapters_sd = ckpt.get("k_adapters") or {}
        mlp_bn = _infer_bottleneck_from_sd(adapters_sd, int(ckpt.get("mlp_bottleneck", 0)))
        sep_qk = bool(ckpt.get("separate_qk_mlp", len(k_adapters_sd) > 0))
        q_only = bool(ckpt.get("q_only_mlp", False))
        ad_cls = _infer_adapter_cls(adapters_sd, str(ckpt.get("adapter_type", "silu"))) if mlp_bn > 0 else None

        ckpt_name = name or (p.parent.name if p.name == "weights-final.pt" else p.stem)
        model = LoadedIndexerModel(
            name=ckpt_name,
            cfg=cfg,
            num_layers=num_layers,
            input_shift=top_shift,
            mlp_bottleneck=mlp_bn,
            separate_qk_mlp=sep_qk,
            q_only_mlp=q_only,
            adapter_cls=ad_cls,
            attention_layers=ckpt.get("attention_layers"),
            source_path=str(p),
        )
        model.stack.load_state_dict(stack_sd, strict=True)
        if mlp_bn > 0 and adapters_sd:
            model.adapters.load_state_dict(adapters_sd, strict=True)
        if mlp_bn > 0 and sep_qk and not q_only and k_adapters_sd:
            model.k_adapters.load_state_dict(k_adapters_sd, strict=True)
        return model.to(device=device).eval()


# ==============================================================================
# 7. Eval Cache Loader & Deterministic Synthetic `--smoke` Suite
# ==============================================================================


@dataclass
class EvalLayerSample:
    length_label: str
    sample_id: str
    layer_idx: int
    seq_len: int
    x_k: Any  # Tensor [S, H] or None in pure-Python smoke
    x_q_by_shift: Dict[int, Any]
    positions: Any  # Tensor [S] or List[int]
    query_indices: Any  # Tensor [Q] or List[int]
    teacher_probs: Any  # Tensor [G, Q, S] or List[List[List[float]]]
    # Optional pre-projected (q, k, w) for pure-Python smoke path without torch
    preprojected_qkw: Optional[Dict[str, Any]] = None


def infer_length_label(seq_len: int, hint: Optional[str] = None) -> str:
    if hint:
        return hint
    if seq_len >= 1024 and seq_len % 1024 == 0:
        return f"{seq_len // 1024}k"
    return str(seq_len)


def _normalize_loaded_cache_entries(obj: Any, default_label: Optional[str] = None) -> List[EvalLayerSample]:
    """Normalize diverse `.pt` eval-cache layouts into `List[EvalLayerSample]`."""
    if not HAS_TORCH:
        raise RuntimeError("PyTorch is required to load .pt eval caches")

    samples: List[EvalLayerSample] = []

    def _from_single_entry(entry: Dict[str, Any], label_hint: Optional[str], idx_hint: int) -> None:
        x_k = entry.get("x_k", entry.get("hidden", entry.get("attn_input", entry.get("hidden_states"))))
        if x_k is None:
            raise ValueError(f"Eval cache entry missing hidden states ('x_k'/'hidden'/'attn_input'): keys={list(entry)}")

        # Multi-layer packed format: x_k [L, S, H]
        if x_k.ndim == 3:
            num_l = int(x_k.shape[0])
            t_all = entry.get("teacher_probs", entry.get("p_teacher", entry.get("p_tail")))
            pos = entry.get("positions", entry.get("key_positions"))
            q_idx = entry.get("query_indices", entry.get("q_indices", entry.get("q_tail_idx")))
            shifts_all = entry.get("x_q_by_shift", {})
            for li in range(num_l):
                sub_shifts = {
                    int(sh): (v[li] if isinstance(v, torch.Tensor) and v.ndim == 3 else v)
                    for sh, v in shifts_all.items()
                }
                sub = {
                    "layer_idx": li,
                    "sample_id": f"{entry.get('sample_id', f's{idx_hint}')}_L{li}",
                    "x_k": x_k[li],
                    "x_q_by_shift": sub_shifts,
                    "positions": pos,
                    "query_indices": q_idx,
                    "teacher_probs": t_all[li] if isinstance(t_all, torch.Tensor) and t_all.ndim == 4 else t_all,
                }
                _from_single_entry(sub, label_hint, idx_hint)
            return

        s_len = int(x_k.shape[0])
        pos = entry.get("positions", entry.get("key_positions"))
        if pos is None:
            pos = torch.arange(s_len, dtype=torch.long)
        else:
            pos = torch.as_tensor(pos, dtype=torch.long)

        q_idx = entry.get("query_indices", entry.get("q_indices", entry.get("q_tail_idx")))
        if q_idx is None:
            q_tail = min(64, s_len)
            q_idx = torch.arange(s_len - q_tail, s_len, dtype=torch.long)
        else:
            q_idx = torch.as_tensor(q_idx, dtype=torch.long)

        p_t = entry.get("teacher_probs", entry.get("p_teacher", entry.get("p_tail")))
        if p_t is None and "q_t" in entry and "k_t" in entry:
            # Exact causal teacher probs from saved backbone Q/K
            q_t = entry["q_t"].float()
            k_t = entry["k_t"].float()
            scaling = float(entry.get("scaling", float(q_t.shape[-1]) ** -0.5))
            hq, _, td = q_t.shape
            g = int(k_t.shape[0])
            hg = hq // g
            q_sel = q_t[:, q_idx, :].view(g, hg, -1, td)
            logits = torch.einsum("ghqd,gsd->ghqs", q_sel, k_t) * scaling
            causal = pos[None, :] <= pos[q_idx][:, None]
            logits = logits.masked_fill(~causal[None, None, :, :], float("-inf"))
            p_t = logits.softmax(dim=-1).mean(dim=1)
        if p_t is None:
            raise ValueError(f"Eval cache entry missing 'teacher_probs'/'p_teacher'/'p_tail' (or q_t/k_t)")

        xq_map: Dict[int, Tensor] = {0: x_k}
        if "x_q" in entry and entry["x_q"] is not None:
            xq_map[int(entry.get("input_shift", 1))] = entry["x_q"]
        for sh, xq_v in (entry.get("x_q_by_shift") or {}).items():
            if xq_v is not None:
                xq_map[int(sh)] = xq_v

        lbl = infer_length_label(s_len, label_hint or entry.get("length_label"))
        samples.append(
            EvalLayerSample(
                length_label=lbl,
                sample_id=str(entry.get("sample_id", f"{lbl}_{idx_hint}")),
                layer_idx=int(entry.get("layer_idx", 0)),
                seq_len=s_len,
                x_k=x_k,
                x_q_by_shift=xq_map,
                positions=pos,
                query_indices=q_idx,
                teacher_probs=p_t.float(),
            )
        )

    if isinstance(obj, list):
        for i, item in enumerate(obj):
            _from_single_entry(item, default_label, i)
    elif isinstance(obj, dict):
        if "samples" in obj and isinstance(obj["samples"], list):
            for i, item in enumerate(obj["samples"]):
                _from_single_entry(item, default_label or obj.get("length_label"), i)
        elif "layers" in obj and isinstance(obj["layers"], (list, dict)):
            layer_items = obj["layers"].items() if isinstance(obj["layers"], dict) else enumerate(obj["layers"])
            for li, item in layer_items:
                merged = dict(item)
                merged.setdefault("layer_idx", int(li))
                for shared_k in ("positions", "key_positions", "query_indices", "q_indices", "q_tail_idx"):
                    if shared_k not in merged and shared_k in obj:
                        merged[shared_k] = obj[shared_k]
                _from_single_entry(merged, default_label or obj.get("length_label"), int(li))
        elif any(k in obj for k in ("x_k", "hidden", "attn_input", "hidden_states")):
            _from_single_entry(obj, default_label, 0)
        else:
            # Length-keyed dict, e.g. {"16k": ..., "64k": ..., "128k": ...}
            for k_lbl, val in obj.items():
                samples.extend(_normalize_loaded_cache_entries(val, default_label=str(k_lbl)))
    else:
        raise ValueError(f"Unsupported eval cache top-level type: {type(obj).__name__}")
    return samples


def load_eval_caches(cache_specs: Sequence[str]) -> List[EvalLayerSample]:
    """Load one or more `.pt` eval caches from `LABEL=PATH`, file paths, or directories."""
    out: List[EvalLayerSample] = []
    for spec in cache_specs:
        if "=" in spec:
            lbl, path_s = spec.split("=", 1)
            p = Path(path_s)
            obj = torch.load(p, map_location="cpu", weights_only=False)
            out.extend(_normalize_loaded_cache_entries(obj, default_label=lbl.strip()))
        else:
            p = Path(spec)
            if p.is_dir():
                for pt_file in sorted(p.glob("*.pt")):
                    obj = torch.load(pt_file, map_location="cpu", weights_only=False)
                    out.extend(_normalize_loaded_cache_entries(obj, default_label=None))
            else:
                obj = torch.load(p, map_location="cpu", weights_only=False)
                out.extend(_normalize_loaded_cache_entries(obj, default_label=None))
    return out


def _build_synthetic_teacher_probs_torch(
    q: Tensor,  # [Q, G, R, D]
    k: Tensor,  # [S, G, D]
    w: Tensor,  # [Q, G, R]
    query_positions: Tensor,
    key_positions: Tensor,
    *,
    sink: int,
    local: int,
    activation: str = "relu",
) -> Tensor:
    """Create a sharp realistic teacher probability distribution correlated with `(q, k, w)`."""
    raw = score_qk_torch(q, k, w, activation=activation)  # [G, Q, S]
    pk = key_positions[None, :]
    pq = query_positions[:, None]
    causal = pk <= pq
    floor = causal & ((pk < sink) | (pk > pq - local))
    # Realistic attention: heavy sink + local + sharp non-local peaks
    logits = raw * 2.5
    logits = torch.where(floor[None, :, :], logits + 2.5, logits)
    logits = logits.masked_fill(~causal[None, :, :], float("-inf"))
    return torch.softmax(logits, dim=-1)


def build_smoke_suite_torch(
    seq_lens: Sequence[int] = (2560, 4096),
    *,
    hidden_size: int = 64,
    num_groups: int = 2,
    num_layers: int = 1,
    q_window: int = 8,
    sink: int = DEFAULT_SINK,
    local: int = DEFAULT_LOCAL,
    seed: int = 42,
    device: str = "cpu",
) -> Tuple[List[Any], List[EvalLayerSample]]:
    """Build deterministic synthetic checkpoints (`D=16`, `D=32`, `D=64`, `qswiglu256`, `lse`) + caches."""
    from sparseattn.research.indexer_v2 import IndexerV2Config

    gen = torch.Generator(device="cpu").manual_seed(seed)
    models: List[LoadedIndexerModel] = []
    specs = [
        ("smoke_d16_r8_relu_lin_pose", 16, 8, "pose_full", 8, "relu", 0, False, False, None),
        ("smoke_d32_r8_relu_lin_pose", 32, 8, "pose_full", 16, "relu", 0, False, False, None),
        ("smoke_d32_r8_relu_lin_hf4", 32, 8, "high_freq", 4, "relu", 0, False, False, None),
        ("smoke_d64_r8_relu_qswiglu", 64, 8, "pose_full", 16, "relu", 32, False, True, PreNormSwiGLUAdapter),
        ("smoke_d32_r8_lse_sep", 32, 8, "pose_full", 16, "lse", 32, True, False, ResidualMLPAdapter),
    ]
    for name, kd, r_h, rmode, rdim, act, bn, sep, qonly, ad_cls in specs:
        icfg = IndexerV2Config(
            hidden_size=hidden_size,
            num_groups=num_groups,
            heads_per_group=r_h,
            key_dim=kd,
            rope_mode=rmode,
            rope_dim=rdim,
            rope_theta=10_000_000.0,
            rope_max_wavelength=2048.0,
            pose_target_len=131072,
            pose_prob=0.5,
            activation=act,
            q_rms_norm=True,
            k_rms_norm=True,
            per_group_k=True,
            sink_tokens=sink,
            local_window=local,
            w_bias_init=(kd ** -0.5) if act == "relu" else (0.01 * (kd ** -0.5)),
        )
        mdl = LoadedIndexerModel(
            name=name,
            cfg=icfg,
            num_layers=num_layers,
            mlp_bottleneck=bn,
            separate_qk_mlp=sep,
            q_only_mlp=qonly,
            adapter_cls=ad_cls,
            source_path="<synthetic-smoke>",
        ).to(device).eval()
        # Inject structured channel scale on k_norm so realistic key outliers exist for INT4/Hadamard!
        with torch.no_grad():
            for li in range(num_layers):
                mod = mdl.stack.for_layer(li)
                mod.k_norm.weight[0] = 6.0
                mod.k_norm.weight[1] = 4.0
        models.append(mdl)

    # Use the D=32 linear student as a realistic synthetic teacher reference
    ref_model = models[1]
    samples: List[EvalLayerSample] = []
    for s_len in seq_lens:
        lbl = f"smoke_{s_len}"
        for li in range(num_layers):
            # Smooth temporal correlation in tail queries so consecutive q_{t-1} -> q_t behave realistically
            x = torch.randn((s_len, hidden_size), generator=gen, dtype=torch.float32) * 0.7
            # Inject 24 sparse high-salience "needle" tokens across the document
            needle_pos = torch.linspace(sink + 16, max(sink + 32, s_len - local - 32), steps=24).long()
            needle_dir = torch.randn((hidden_size,), generator=gen, dtype=torch.float32)
            needle_dir = needle_dir / needle_dir.norm().clamp_min(1e-6)
            x[needle_pos] = x[needle_pos] + 2.5 * needle_dir[None, :]
            # Make tail consecutive queries share strong common semantic topic + small per-step drift
            q_start = max(0, s_len - q_window)
            q_base = torch.randn((hidden_size,), generator=gen, dtype=torch.float32) * 0.8 + 1.5 * needle_dir
            for qi in range(q_start, s_len):
                x[qi] = q_base + torch.randn((hidden_size,), generator=gen, dtype=torch.float32) * 0.08

            pos = torch.arange(s_len, dtype=torch.long)
            q_idx = torch.arange(q_start, s_len, dtype=torch.long)
            with torch.no_grad():
                x_dev = x.to(device)
                pos_dev = pos.to(device)
                q_idx_dev = q_idx.to(device)
                q_ref, k_ref, w_ref, _ = ref_model.project_layer(li, x_dev, x_dev, pos_dev, query_indices=q_idx_dev)
                p_t = _build_synthetic_teacher_probs_torch(
                    q_ref, k_ref, w_ref, pos_dev[q_idx_dev], pos_dev, sink=sink, local=local, activation="relu"
                ).cpu()
            samples.append(
                EvalLayerSample(
                    length_label=lbl,
                    sample_id=f"{lbl}_L{li}",
                    layer_idx=li,
                    seq_len=s_len,
                    x_k=x,
                    x_q_by_shift={0: x},
                    positions=pos,
                    query_indices=q_idx,
                    teacher_probs=p_t,
                )
            )
    return models, samples


def build_smoke_suite_py(
    seq_lens: Sequence[int] = (2560,),
    *,
    key_dim: int = 32,
    heads_per_group: int = 4,
    q_window: int = 4,
    sink: int = DEFAULT_SINK,
    local: int = DEFAULT_LOCAL,
    seed: int = 42,
) -> Tuple[List[Dict[str, Any]], List[EvalLayerSample]]:
    """Pure-Python synthetic smoke suite (used when PyTorch is unavailable)."""
    rng = random.Random(seed)
    models = [
        {
            "name": f"smoke_py_d{key_dim}_r{heads_per_group}_relu",
            "key_dim": key_dim,
            "heads_per_group": heads_per_group,
            "num_groups": 1,
            "activation": "relu",
            "rope_mode": "pose_full",
            "rope_dim": key_dim // 2,
            "adapter_class": "none",
            "source_path": "<synthetic-smoke-py>",
        }
    ]
    samples: List[EvalLayerSample] = []
    for s_len in seq_lens:
        lbl = f"smoke_{s_len}"
        pos = list(range(s_len))
        q_start = max(0, s_len - q_window)
        q_idx = list(range(q_start, s_len))
        # Generate keys [S][D] with channel-0 outlier (6x) to exercise INT4 & Hadamard
        k_mat: List[List[float]] = []
        topic = [rng.gauss(0.0, 0.5) for _ in range(key_dim)]
        needles = set(range(sink + 32, max(sink + 33, s_len - local - 32), max(1, (s_len - local) // 20)))
        for s in range(s_len):
            row = [rng.gauss(0.0, 0.45) for _ in range(key_dim)]
            row[0] *= 5.5  # strong channel outlier
            if s in needles:
                row = [row[d] + 1.8 * topic[d] for d in range(key_dim)]
            k_mat.append(row)
        # Generate consecutive queries [Q][R][D] with smooth temporal drift
        q_base = [[topic[d] + rng.gauss(0.0, 0.4) for d in range(key_dim)] for _ in range(heads_per_group)]
        q_mat: List[List[List[float]]] = []
        w_mat: List[List[float]] = []
        for _ in range(len(q_idx)):
            q_r = [[q_base[r][d] + rng.gauss(0.0, 0.05) for d in range(key_dim)] for r in range(heads_per_group)]
            q_mat.append(q_r)
            w_mat.append([1.0 / math.sqrt(float(key_dim)) for _ in range(heads_per_group)])

        # Teacher probs [1][Q][S] from exact scores
        p_q_list: List[List[float]] = []
        for qi, qpos in enumerate(q_idx):
            dots_rs = [
                [sum(q_mat[qi][r][d] * k_mat[s][d] for d in range(key_dim)) for s in range(s_len)]
                for r in range(heads_per_group)
            ]
            raw_s = combine_indexer_scores_py(dots_rs, w_mat[qi], "relu")
            logits = []
            for s, sc in enumerate(raw_s):
                if s > qpos:
                    logits.append(float("-inf"))
                elif s < sink or s > qpos - local:
                    logits.append(sc * 2.5 + 2.5)
                else:
                    logits.append(sc * 2.5)
            mx = max(v for v in logits if math.isfinite(v))
            exps = [math.exp(v - mx) if math.isfinite(v) else 0.0 for v in logits]
            z = sum(exps)
            p_q_list.append([e / z for e in exps])

        samples.append(
            EvalLayerSample(
                length_label=lbl,
                sample_id=f"{lbl}_L0",
                layer_idx=0,
                seq_len=s_len,
                x_k=None,
                x_q_by_shift={},
                positions=pos,
                query_indices=q_idx,
                teacher_probs=[p_q_list],
                preprojected_qkw={"q": q_mat, "k": k_mat, "w": w_mat},
            )
        )
    return models, samples


# ==============================================================================
# 8. Unified Evaluation Runner (PyTorch GPU/CPU + Pure-Python Fallback)
# ==============================================================================


def _evaluate_one_model_length_torch(
    model: Any,
    samples: Sequence[EvalLayerSample],
    *,
    budget: int,
    sink: int,
    local: int,
    quant_modes: Sequence[str],
    tau_margins: Sequence[float],
    device: str,
) -> Dict[str, Any]:
    """Evaluate one `LoadedIndexerModel` over all samples belonging to one context length."""
    d = int(model.cfg.key_dim)
    h_mat = build_hadamard_matrix_torch(d, device=device, dtype=torch.float32)

    q_acc: Dict[str, Dict[str, List[float]]] = {
        qm: {"kl": [], "kl_w": [], "mass": [], "oracle_mass": [], "recall": [], "crest": [], "static_scale": []}
        for qm in quant_modes
    }
    sel_acc: Dict[str, Dict[str, List[float]]] = {
        sname: {"mass": [], "oracle_mass": [], "recall": [], "overlap_vs_exact": []}
        for sname, _, _ in SELECTION_SPECS
    }
    tau_counts: Dict[str, List[int]] = {f"{float(m):g}": [] for m in tau_margins}
    seq_lens_seen: List[int] = []

    for smp in samples:
        seq_lens_seen.append(smp.seq_len)
        if 0 <= smp.layer_idx < model.num_layers:
            li = smp.layer_idx
        elif model.attention_layers and smp.layer_idx in model.attention_layers:
            li = model.attention_layers.index(smp.layer_idx)
        else:
            raise ValueError(
                f"Sample layer_idx={smp.layer_idx} not in [0, {model.num_layers}) "
                f"or attention_layers={model.attention_layers}"
            )
        x_k = smp.x_k.to(device)
        if model.input_shift > 0:
            if model.input_shift not in smp.x_q_by_shift:
                raise ValueError(
                    f"model={model.name} requires input_shift={model.input_shift}, "
                    f"missing in sample {smp.sample_id} (available={sorted(smp.x_q_by_shift.keys())})"
                )
            x_q = smp.x_q_by_shift[model.input_shift].to(device)
        else:
            x_q = x_k
        pos = smp.positions.to(device)
        q_idx = smp.query_indices.to(device)
        q_pos = pos[q_idx]
        p_t = smp.teacher_probs.to(device)

        q_proj, k_proj, w_proj, r_coeffs = model.project_layer(li, x_q, x_k, pos, query_indices=q_idx)
        mod = model.stack.for_layer(li)
        add_bias = mod.pos_enc.additive_bias(q_pos, pos, r=r_coeffs)
        act = str(model.cfg.activation)
        neg_slope = float(model.cfg.negative_slope)

        # (a) Quantization sweep: BF16, FP8, INT4 (per-tok, static p99.5/p99.9/absmax), Hadamard INT4
        bf16_raw_scores: Optional[Tensor] = None
        for qm in quant_modes:
            q_ev, k_ev, qmeta = prepare_qk_for_quant_mode_torch(q_proj, k_proj, qm, h_mat=h_mat)
            raw_sc = score_qk_torch(q_ev, k_ev, w_proj, act, negative_slope=neg_slope, additive_bias=add_bias)
            if qm == "bf16":
                bf16_raw_scores = raw_sc
            kl_val, kl_cnt = compute_nonlocal_kl_torch(raw_sc, p_t, q_pos, pos, sink=sink, local=local)
            masked_sc, _, _ = apply_causal_and_floor_mask_torch(raw_sc, q_pos, pos, sink=sink, local=local)
            chosen = select_exact_topk_torch(masked_sc, budget)
            mr = compute_mass_and_recall_torch(chosen, p_t, q_pos, pos, budget)
            q_acc[qm]["kl"].append(kl_val * float(kl_cnt))
            q_acc[qm]["kl_w"].append(float(kl_cnt))
            q_acc[qm]["mass"].append(mr["mass"])
            q_acc[qm]["oracle_mass"].append(mr["oracle_mass"])
            q_acc[qm]["recall"].append(mr["recall"])
            q_acc[qm]["crest"].append(qmeta["k_crest_factor"])
            if "static_k_scale" in qmeta:
                q_acc[qm]["static_scale"].append(qmeta["static_k_scale"])

        # Reference exact scores (BF16 if evaluated, else full FP32) for (b) Subpage TopK & (c) tau_prev
        if bf16_raw_scores is None:
            bf16_raw_scores = score_qk_torch(
                quantize_bf16_torch(q_proj),
                quantize_bf16_torch(k_proj),
                w_proj,
                act,
                negative_slope=neg_slope,
                additive_bias=add_bias,
            )

        masked_ref, _, _ = apply_causal_and_floor_mask_torch(bf16_raw_scores, q_pos, pos, sink=sink, local=local)
        exact_chosen = select_exact_topk_torch(masked_ref, budget)

        # (b) Subpage-8/16/32 & Page-64 TopK granularity comparison
        for sname, csize, rmode in SELECTION_SPECS:
            if rmode == "exact":
                ch = exact_chosen
            else:
                ch = select_chunked_topk_torch(
                    bf16_raw_scores, q_pos, pos, budget, csize, rmode, sink=sink, local=local
                )
            mr = compute_mass_and_recall_torch(ch, p_t, q_pos, pos, budget, exact_idx=exact_chosen)
            sel_acc[sname]["mass"].append(mr["mass"])
            sel_acc[sname]["oracle_mass"].append(mr["oracle_mass"])
            sel_acc[sname]["recall"].append(mr["recall"])
            sel_acc[sname]["overlap_vs_exact"].append(mr["overlap_vs_exact"])

        # (c) Temporal threshold tau_prev survivor analysis
        # Collect raw per-transition survivor counts across samples
        qpos_list = [int(v) for v in q_pos.detach().cpu().tolist()]
        k_eff = min(int(budget), int(masked_ref.shape[-1]))
        pair_idx = [t for t in range(1, len(qpos_list)) if qpos_list[t] == qpos_list[t - 1] + 1 and qpos_list[t - 1] + 1 >= k_eff]
        if pair_idx:
            prev_t = torch.tensor([t - 1 for t in pair_idx], dtype=torch.long, device=device)
            cur_t = torch.tensor(pair_idx, dtype=torch.long, device=device)
            tau_prev = masked_ref[:, prev_t, :].float().topk(k_eff, dim=-1, sorted=True).values[..., -1:]
            sc_cur = masked_ref[:, cur_t, :].float()
            for m in tau_margins:
                surv = (sc_cur >= (tau_prev - float(m))).sum(dim=-1).reshape(-1).detach().cpu().tolist()
                tau_counts[f"{float(m):g}"].extend(int(c) for c in surv)

    return _finalize_length_report(
        key_dim=d,
        budget=budget,
        seq_len=int(round(sum(seq_lens_seen) / max(1, len(seq_lens_seen)))),
        quant_modes=quant_modes,
        q_acc=q_acc,
        sel_acc=sel_acc,
        tau_counts=tau_counts,
    )


def _evaluate_one_model_length_py(
    model_meta: Dict[str, Any],
    samples: Sequence[EvalLayerSample],
    *,
    budget: int,
    sink: int,
    local: int,
    quant_modes: Sequence[str],
    tau_margins: Sequence[float],
) -> Dict[str, Any]:
    """Pure-Python evaluator for `--smoke` when PyTorch is unavailable."""
    d = int(model_meta["key_dim"])
    act = str(model_meta["activation"])
    h_py = build_hadamard_matrix_py(d)

    q_acc: Dict[str, Dict[str, List[float]]] = {
        qm: {"kl": [], "kl_w": [], "mass": [], "oracle_mass": [], "recall": [], "crest": [], "static_scale": []}
        for qm in quant_modes
    }
    sel_acc: Dict[str, Dict[str, List[float]]] = {
        sname: {"mass": [], "oracle_mass": [], "recall": [], "overlap_vs_exact": []}
        for sname, _, _ in SELECTION_SPECS
    }
    tau_counts: Dict[str, List[int]] = {f"{float(m):g}": [] for m in tau_margins}
    seq_lens_seen: List[int] = []

    for smp in samples:
        assert smp.preprojected_qkw is not None
        seq_lens_seen.append(smp.seq_len)
        q_mat = smp.preprojected_qkw["q"]  # [Q][R][D]
        k_mat = smp.preprojected_qkw["k"]  # [S][D]
        w_mat = smp.preprojected_qkw["w"]  # [Q][R]
        pos = smp.positions
        q_idx = smp.query_indices
        p_t_q = smp.teacher_probs[0]  # [Q][S]
        r_cnt = len(q_mat[0])

        k_rot = [apply_hadamard_py(kv, h_py) for kv in k_mat]
        q_rot = [[apply_hadamard_py(qv, h_py) for qv in q_r] for q_r in q_mat]
        k_flat = [v for row in k_mat for v in row]
        k_rot_flat = [v for row in k_rot for v in row]

        bf16_raw_qs: Optional[List[List[float]]] = None

        for qm in quant_modes:
            use_had = qm.startswith("int4_had_")
            q_src = q_rot if use_had else q_mat
            k_src = k_rot if use_had else k_mat
            flat_src = k_rot_flat if use_had else k_flat

            crest = compute_crest_factor_py(k_src)
            st_scale: Optional[float] = None
            if qm == "bf16":
                q_ev = [[quantize_bf16_py(v) for v in qr] for qr in q_src]
                k_ev = [quantize_bf16_py(v) for v in k_src]
            elif qm == "fp8_k":
                q_ev = [[quantize_bf16_py(v) for v in qr] for qr in q_src]
                k_ev = [quantize_fp8_e4m3_py(v) for v in k_src]
            elif qm == "fp8_qk":
                q_ev = [[quantize_fp8_e4m3_py(v) for v in qr] for qr in q_src]
                k_ev = [quantize_fp8_e4m3_py(v) for v in k_src]
            elif qm in ("int4_pertok", "int4_had_pertok"):
                q_ev = [[quantize_bf16_py(v) for v in qr] for qr in q_src]
                k_ev = [quantize_int4_pertok_py(v)[0] for v in k_src]
            else:
                qspec = qm.rsplit("_", 1)[-1]
                st_scale = calibrate_static_int4_scale_py(flat_src, qspec)
                q_ev = [[quantize_bf16_py(v) for v in qr] for qr in q_src]
                k_ev = [quantize_int4_static_py(v, st_scale)[0] for v in k_src]

            raw_qs: List[List[float]] = []
            for qi, qpos in enumerate(q_idx):
                dots_rs = [
                    [sum(q_ev[qi][r][di] * k_ev[si][di] for di in range(d)) for si in range(smp.seq_len)]
                    for r in range(r_cnt)
                ]
                raw_s = combine_indexer_scores_py(dots_rs, w_mat[qi], act)
                raw_qs.append(raw_s)
                kl_v = compute_nonlocal_kl_py(raw_s, p_t_q[qi], qpos, pos, sink=sink, local=local)
                if kl_v is not None:
                    q_acc[qm]["kl"].append(kl_v)
                    q_acc[qm]["kl_w"].append(1.0)
                masked_s, _, _ = apply_causal_and_floor_mask_py(raw_s, qpos, pos, sink=sink, local=local)
                chosen = select_exact_topk_py(masked_s, budget)
                mr = compute_mass_and_recall_py(chosen, p_t_q[qi], qpos, pos, budget)
                q_acc[qm]["mass"].append(mr["mass"])
                q_acc[qm]["oracle_mass"].append(mr["oracle_mass"])
                q_acc[qm]["recall"].append(mr["recall"])
            q_acc[qm]["crest"].append(crest)
            if st_scale is not None:
                q_acc[qm]["static_scale"].append(st_scale)
            if qm == "bf16":
                bf16_raw_qs = raw_qs

        assert bf16_raw_qs is not None
        masked_qs: List[List[float]] = []
        for qi, qpos in enumerate(q_idx):
            ms, _, _ = apply_causal_and_floor_mask_py(bf16_raw_qs[qi], qpos, pos, sink=sink, local=local)
            masked_qs.append(ms)
            ex_idx = select_exact_topk_py(ms, budget)
            for sname, csize, rmode in SELECTION_SPECS:
                ch = ex_idx if rmode == "exact" else select_chunked_topk_py(
                    bf16_raw_qs[qi], qpos, pos, budget, csize, rmode, sink=sink, local=local
                )
                mr = compute_mass_and_recall_py(ch, p_t_q[qi], qpos, pos, budget, exact_idx_1d=ex_idx)
                sel_acc[sname]["mass"].append(mr["mass"])
                sel_acc[sname]["oracle_mass"].append(mr["oracle_mass"])
                sel_acc[sname]["recall"].append(mr["recall"])
                sel_acc[sname]["overlap_vs_exact"].append(mr["overlap_vs_exact"])

        k_eff = min(int(budget), smp.seq_len)
        for t in range(1, len(q_idx)):
            if q_idx[t] == q_idx[t - 1] + 1 and q_idx[t - 1] + 1 >= k_eff:
                tau_prev = sorted(masked_qs[t - 1], reverse=True)[k_eff - 1]
                for m in tau_margins:
                    thresh = tau_prev - float(m)
                    tau_counts[f"{float(m):g}"].append(sum(1 for v in masked_qs[t] if v >= thresh))

    return _finalize_length_report(
        key_dim=d,
        budget=budget,
        seq_len=int(round(sum(seq_lens_seen) / max(1, len(seq_lens_seen)))),
        quant_modes=quant_modes,
        q_acc=q_acc,
        sel_acc=sel_acc,
        tau_counts=tau_counts,
    )


def _finalize_length_report(
    *,
    key_dim: int,
    budget: int,
    seq_len: int,
    quant_modes: Sequence[str],
    q_acc: Dict[str, Dict[str, List[float]]],
    sel_acc: Dict[str, Dict[str, List[float]]],
    tau_counts: Dict[str, List[int]],
) -> Dict[str, Any]:
    quant_rows: Dict[str, Dict[str, Any]] = {}
    for qm in quant_modes:
        a = q_acc[qm]
        kl_w = sum(a["kl_w"])
        kl_v = sum(a["kl"]) / max(kl_w, 1.0)
        mass_v = sum(a["mass"]) / max(1, len(a["mass"]))
        om_v = sum(a["oracle_mass"]) / max(1, len(a["oracle_mass"]))
        rec_v = sum(a["recall"]) / max(1, len(a["recall"]))
        crest_v = sum(a["crest"]) / max(1, len(a["crest"]))
        miss_v = max(0.0, 1.0 - mass_v)
        omiss_v = max(0.0, 1.0 - om_v)
        exmiss_v = max(0.0, om_v - mass_v)
        row: Dict[str, Any] = {
            "bytes_per_tok": bytes_per_token(key_dim, qm),
            "kl": round(kl_v, 6),
            f"miss@{budget}": round(miss_v, 6),
            f"oracle_miss@{budget}": round(omiss_v, 6),
            f"excess_miss@{budget}": round(exmiss_v, 6),
            f"miss_ratio@{budget}": round(miss_v / max(omiss_v, 1e-12), 4),
            f"mass@{budget}": round(mass_v, 6),
            f"oracle_mass@{budget}": round(om_v, 6),
            f"recall@{budget}": round(rec_v, 6),
            "k_crest_factor": round(crest_v, 4),
        }
        if a["static_scale"]:
            row["static_k_scale"] = round(sum(a["static_scale"]) / len(a["static_scale"]), 6)
        quant_rows[qm] = row

    bf16_ref = quant_rows.get("bf16")
    fp8_ref = quant_rows.get("fp8_k") or quant_rows.get("fp8_qk")
    mass_key = f"mass@{budget}"
    miss_key = f"miss@{budget}"
    rec_key = f"recall@{budget}"
    for qm, row in quant_rows.items():
        if bf16_ref is not None:
            row["dkl_vs_bf16"] = round(row["kl"] - bf16_ref["kl"], 6)
            row[f"dmiss@{budget}_vs_bf16"] = round(row[miss_key] - bf16_ref[miss_key], 6)
            row[f"miss_rel@{budget}_vs_bf16"] = round(
                row[miss_key] / max(bf16_ref[miss_key], 1e-12), 4
            )
            row[f"dmass@{budget}_vs_bf16"] = round(row[mass_key] - bf16_ref[mass_key], 6)
            row[f"drecall@{budget}_vs_bf16"] = round(row[rec_key] - bf16_ref[rec_key], 6)
        if fp8_ref is not None:
            row["dkl_vs_fp8"] = round(row["kl"] - fp8_ref["kl"], 6)
            row[f"dmiss@{budget}_vs_fp8"] = round(row[miss_key] - fp8_ref[miss_key], 6)
            row[f"dmass@{budget}_vs_fp8"] = round(row[mass_key] - fp8_ref[mass_key], 6)
            row[f"drecall@{budget}_vs_fp8"] = round(row[rec_key] - fp8_ref[rec_key], 6)

    sel_rows: Dict[str, Dict[str, Any]] = {}
    exact_mass = sum(sel_acc["exact_tok"]["mass"]) / max(1, len(sel_acc["exact_tok"]["mass"]))
    exact_miss = max(0.0, 1.0 - exact_mass)
    for sname, csize, rmode in SELECTION_SPECS:
        a = sel_acc[sname]
        m_v = sum(a["mass"]) / max(1, len(a["mass"]))
        om_v = sum(a["oracle_mass"]) / max(1, len(a["oracle_mass"]))
        miss_v = max(0.0, 1.0 - m_v)
        omiss_v = max(0.0, 1.0 - om_v)
        exmiss_v = max(0.0, om_v - m_v)
        r_v = sum(a["recall"]) / max(1, len(a["recall"]))
        ov_v = sum(a["overlap_vs_exact"]) / max(1, len(a["overlap_vs_exact"]))
        sel_rows[sname] = {
            "chunk_size": csize,
            "reduce_mode": rmode,
            f"miss@{budget}": round(miss_v, 6),
            f"miss_ratio_vs_exact@{budget}": round(miss_v / max(exact_miss, 1e-12), 4),
            f"oracle_miss@{budget}": round(omiss_v, 6),
            f"excess_miss@{budget}": round(exmiss_v, 6),
            f"mass@{budget}": round(m_v, 6),
            "mass_drop_vs_exact": round(exact_mass - m_v, 6),
            f"oracle_mass@{budget}": round(om_v, 6),
            f"recall@{budget}": round(r_v, 6),
            f"overlap_vs_exact@{budget}": round(ov_v, 6),
        }

    k_eff = min(int(budget), seq_len)
    tau_rows = {mk: _summarize_survivor_counts(cnts, k_eff, seq_len) for mk, cnts in tau_counts.items()}

    return {
        "seq_len": seq_len,
        "budget": budget,
        "quantization": quant_rows,
        "subpage_topk": sel_rows,
        "tau_prev": tau_rows,
    }


# ==============================================================================
# 9. Markdown Report Formatter
# ==============================================================================


def render_markdown_report(report: Dict[str, Any]) -> str:
    """Render clean Markdown tables covering all 3 research questions."""
    budget = int(report["config"]["budget"])
    mass_key = f"mass@{budget}"
    miss_key = f"miss@{budget}"
    exmiss_key = f"excess_miss@{budget}"
    rec_key = f"recall@{budget}"
    dmiss_bf16 = f"dmiss@{budget}_vs_bf16"
    dmiss_fp8 = f"dmiss@{budget}_vs_fp8"
    miss_rel_exact = f"miss_ratio_vs_exact@{budget}"
    ov_key = f"overlap_vs_exact@{budget}"

    lines: List[str] = [
        "# Indexer INT4 Quantization, Subpage/Page TopK & Temporal `tau_prev` Evaluation",
        "",
        f"- **Schema**: `{report['schema_version']}` | **Backend**: `{report['backend']}` | "
        f"**Budget**: `k={budget}` (`sink={report['config']['sink']}`, `local={report['config']['local']}`)",
        "- **Sign convention**: `miss@k = 1 - mass@k` (missed attention mass, lower is better); "
        "`excess_miss@k = oracle_mass@k - mass@k`; `dKL = KL(mode) - KL(ref)` (negative is better); "
        "`dMiss = miss(mode) - miss(ref)` (positive means worse missed mass).",
        "- **Hadamard INT4 zero-overhead note**: `H_D` is symmetric orthogonal (`H_D^T H_D = I`), "
        "preserving dot products `dot(Q @ H_D, K @ H_D) == dot(Q, K)` while crushing key channel "
        "outliers before 4-bit quantization (16 B/tok at D=32 with `USE_K_SCALE=false`).",
        "",
    ]

    for m_name, m_data in report["models"].items():
        meta = m_data["meta"]
        lines.append(
            f"## Model: `{m_name}` (`D={meta['key_dim']}`, `R={meta['heads_per_group']}`, "
            f"`act={meta['activation']}`, `rope={meta['rope_mode']}:{meta['rope_dim']}`, "
            f"`adapter={meta['adapter_class']}`)"
        )
        lines.append("")
        for lbl, ldata in m_data["by_length"].items():
            lines.append(f"### Context `{lbl}` (`S={ldata['seq_len']}`)")
            lines.append("")
            # (a) Quantization table
            lines.append("#### (a) Key Quantization: INT4 PTQ vs FP8 vs BF16")
            lines.append("")
            lines.append(
                f"| Mode | B/tok | KL | dKL vs BF16 | dKL vs FP8 | {miss_key} | {exmiss_key} | "
                f"dMiss vs BF16 | dMiss vs FP8 | {rec_key} | K Crest |"
            )
            lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
            for qm, r in ldata["quantization"].items():
                miss_val = r.get(miss_key, max(0.0, 1.0 - r[mass_key]))
                exmiss_val = r.get(exmiss_key, max(0.0, r.get(f"oracle_mass@{budget}", 1.0) - r[mass_key]))
                d_bf16 = r.get(dmiss_bf16, -r.get(f"dmass@{budget}_vs_bf16", 0.0))
                d_fp8 = r.get(dmiss_fp8, -r.get(f"dmass@{budget}_vs_fp8", 0.0))
                lines.append(
                    f"| `{qm}` | {r['bytes_per_tok']:.1f} | {r['kl']:.4f} | "
                    f"{r.get('dkl_vs_bf16', 0.0):+.4f} | {r.get('dkl_vs_fp8', 0.0):+.4f} | "
                    f"{miss_val*100:.2f}% | {exmiss_val*100:.2f}% | {d_bf16*100:+.2f}pp | "
                    f"{d_fp8*100:+.2f}pp | {r[rec_key]*100:.2f}% | {r['k_crest_factor']:.2f} |"
                )
            lines.append("")

            # (b) Subpage / Page TopK table
            lines.append("#### (b) Zero-Retrain Subpage / Page Max-Reduce TopK vs Exact Token TopK")
            lines.append("")
            lines.append(
                f"| Method | Chunk | Reduce | {miss_key} | Miss Ratio vs Exact | {exmiss_key} | "
                f"{rec_key} | Overlap vs Exact |"
            )
            lines.append("|---|---:|---|---:|---:|---:|---:|---:|")
            for sname, r in ldata["subpage_topk"].items():
                miss_val = r.get(miss_key, max(0.0, 1.0 - r[mass_key]))
                exmiss_val = r.get(exmiss_key, max(0.0, r.get(f"oracle_mass@{budget}", 1.0) - r[mass_key]))
                lines.append(
                    f"| `{sname}` | {r['chunk_size']} | `{r['reduce_mode']}` | "
                    f"{miss_val*100:.2f}% | {r.get(miss_rel_exact, 1.0):.2f}x | {exmiss_val*100:.2f}% | "
                    f"{r[rec_key]*100:.2f}% | {r[ov_key]*100:.2f}% |"
                )
            lines.append("")

            # (c) Temporal tau_prev table
            lines.append(f"#### (c) Temporal Threshold `tau_prev` Exact Top-{budget} Survivor Analysis")
            lines.append("")
            lines.append(
                "| Margin | Transitions | Exact Pass Rate (`surv >= K`) | Mean Surv | Median | P95 | P99 | Max | Surv / S |"
            )
            lines.append("|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
            for mk, r in ldata["tau_prev"].items():
                lines.append(
                    f"| `{mk}` | {int(r['num_transitions'])} | {r['pass_rate']*100:.2f}% | "
                    f"{r['mean_survivors']:.1f} | {r['median_survivors']:.1f} | "
                    f"{r['p95_survivors']:.1f} | {r['p99_survivors']:.1f} | "
                    f"{r['max_survivors']:.0f} | {r['survivor_ratio_vs_seq']*100:.2f}% |"
                )
            lines.append("")

    return "\n".join(lines).rstrip() + "\n"


# ==============================================================================
# 10. CLI Entrypoint
# ==============================================================================


def discover_checkpoints(ckpt_args: Sequence[str], ckpt_dirs: Sequence[str]) -> List[Tuple[str, Path]]:
    found: List[Tuple[str, Path]] = []
    for spec in ckpt_args:
        if "=" in spec:
            name, path_s = spec.split("=", 1)
            found.append((name.strip(), Path(path_s)))
        else:
            p = Path(spec)
            name = p.parent.name if p.name == "weights-final.pt" else p.stem
            found.append((name, p))
    for d_s in ckpt_dirs:
        d = Path(d_s)
        if (d / "weights-final.pt").is_file():
            found.append((d.name, d / "weights-final.pt"))
        else:
            for wf in sorted(d.glob("*/weights-final.pt")):
                found.append((wf.parent.name, wf))
    return found


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Offline evaluator for Indexer INT4/FP8/BF16 PTQ (+Hadamard), Subpage/Page TopK, and tau_prev."
    )
    ap.add_argument("--ckpt", action="append", default=[], help="Checkpoint spec: NAME=PATH or PATH (repeatable)")
    ap.add_argument("--ckpt-dir", action="append", default=[], help="Directory containing */weights-final.pt")
    ap.add_argument(
        "--eval-cache",
        action="append",
        default=[],
        help="Offline eval cache: LABEL=PATH, file.pt, or directory of *.pt (repeatable)",
    )
    ap.add_argument("--smoke", action="store_true", help="Run deterministic synthetic end-to-end smoke evaluation")
    ap.add_argument("--smoke-seq-lens", default="2560,4096", help="Comma-separated sequence lengths for --smoke")
    ap.add_argument("--smoke-q-window", type=int, default=8, help="Consecutive tail queries per length in --smoke")
    ap.add_argument("--budget", type=int, default=DEFAULT_BUDGET, help="TopK token budget (default: 2048)")
    ap.add_argument("--sink", type=int, default=DEFAULT_SINK, help="Sink tokens forced top (default: 4)")
    ap.add_argument("--local", type=int, default=DEFAULT_LOCAL, help="Local window forced top (default: 124)")
    ap.add_argument(
        "--quant-modes",
        default=",".join(QUANT_MODES),
        help="Comma-separated quantization modes to evaluate",
    )
    ap.add_argument(
        "--tau-margins",
        default=",".join(f"{m:g}" for m in DEFAULT_TAU_MARGINS),
        help="Comma-separated margins for temporal tau_prev survivor analysis",
    )
    ap.add_argument("--device", default="auto", help="Device: 'auto', 'cpu', 'cuda', 'cuda:0'")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-json", type=Path, default=None, help="Path to write structured JSON report")
    ap.add_argument("--out-md", type=Path, default=None, help="Path to write Markdown summary tables")
    return ap.parse_args(argv)


def run_evaluation(args: argparse.Namespace) -> Dict[str, Any]:
    t0 = time.perf_counter()
    quant_modes = [x.strip() for x in args.quant_modes.split(",") if x.strip()]
    tau_margins = [float(x.strip()) for x in args.tau_margins.split(",") if x.strip()]

    if args.device == "auto":
        dev = "cuda:0" if (HAS_TORCH and torch.cuda.is_available()) else "cpu"
    else:
        dev = str(args.device)

    report: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "backend": f"torch-{torch.__version__}({dev})" if HAS_TORCH else "pure-python-fallback",
        "config": {
            "smoke": bool(args.smoke),
            "budget": int(args.budget),
            "sink": int(args.sink),
            "local": int(args.local),
            "quant_modes": quant_modes,
            "tau_margins": tau_margins,
        },
        "models": {},
    }

    if args.smoke:
        seq_lens = [int(x.strip()) for x in args.smoke_seq_lens.split(",") if x.strip()]
        if HAS_TORCH:
            models, samples = build_smoke_suite_torch(
                seq_lens=seq_lens,
                q_window=int(args.smoke_q_window),
                sink=int(args.sink),
                local=int(args.local),
                seed=int(args.seed),
                device=dev,
            )
        else:
            models, samples = build_smoke_suite_py(
                seq_lens=seq_lens,
                q_window=min(4, int(args.smoke_q_window)),
                sink=int(args.sink),
                local=int(args.local),
                seed=int(args.seed),
            )
    else:
        if not HAS_TORCH:
            raise RuntimeError("PyTorch is required to load real checkpoints and .pt eval caches (or pass --smoke).")
        ckpt_specs = discover_checkpoints(args.ckpt, args.ckpt_dir)
        if not ckpt_specs:
            raise ValueError("Provide at least one --ckpt / --ckpt-dir or pass --smoke.")
        if not args.eval_cache:
            raise ValueError("Provide at least one --eval-cache or pass --smoke.")
        models = [load_indexer_checkpoint(p, name=n, device=dev) for n, p in ckpt_specs]
        samples = load_eval_caches(args.eval_cache)

    # Group samples by length_label preserving discovery order
    by_len: Dict[str, List[EvalLayerSample]] = {}
    for smp in samples:
        by_len.setdefault(smp.length_label, []).append(smp)

    for mdl in models:
        if HAS_TORCH and not isinstance(mdl, dict):
            m_name = mdl.name
            m_meta = mdl.summary_dict()
            res_by_len = {
                lbl: _evaluate_one_model_length_torch(
                    mdl,
                    lsamples,
                    budget=int(args.budget),
                    sink=int(args.sink),
                    local=int(args.local),
                    quant_modes=quant_modes,
                    tau_margins=tau_margins,
                    device=dev,
                )
                for lbl, lsamples in by_len.items()
            }
        else:
            assert isinstance(mdl, dict)
            m_name = str(mdl["name"])
            m_meta = dict(mdl)
            res_by_len = {
                lbl: _evaluate_one_model_length_py(
                    mdl,
                    lsamples,
                    budget=int(args.budget),
                    sink=int(args.sink),
                    local=int(args.local),
                    quant_modes=quant_modes,
                    tau_margins=tau_margins,
                )
                for lbl, lsamples in by_len.items()
            }
        report["models"][m_name] = {"meta": m_meta, "by_length": res_by_len}

    report["elapsed_sec"] = round(time.perf_counter() - t0, 3)
    return report


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    report = run_evaluation(args)
    md = render_markdown_report(report)

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, indent=2) + "\n")
    if args.out_md is not None:
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.write_text(md)

    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
