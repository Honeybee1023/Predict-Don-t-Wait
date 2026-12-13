"""Systematic position / RoPE encodings and diagnostics for Sparse Attention Indexers.

Why this module exists:
In the legacy 4Q/16Q Indexer (`rope_dim=16, theta=5_000_000`), half of the RoPE
channels (`m = 4, 5, 6, 7`) have wavelengths `[14.0K, 96.6K, 664K, 4.57M]` tokens.
When trained at `<= 16K` (median visible history ~1.8K), `cos(w_m * delta) ~ +1`
everywhere, so the student treats those channels as static semantic dimensions.
At `128K` (`delta ~ 48K..128K`), `cos(w_4 * delta)` and `cos(w_5 * delta)` invert
negative (`cos(pi) = -1` at `48.3K`), driving `ReLU(q . k)` into its dead zone
(`8.76%` teacher mass vs `87.89%` when positions are scaled by `1/8`).

This module provides five clean, controlled RoPE / position designs:
- `none` (`NoPE`): Pure position-invariant content dot product (`rope_dim = 0`).
- `high_freq`: Partial RoPE whose maximum wavelength is bounded (`<= max_wavelength`,
  default `2048` tokens = `>= 8` full revolutions inside 16K training), so zero
  channels can masquerade as static semantic dims during training.
- `pose_full`: Standard `theta=5e6` Partial RoPE trained with PoSE monotonic
  within-document position skips spanning `[0, 131072]`.
- `log_distance`: `NoPE` on `Q, K` (`ReLU(q . k)` never suffers phase inversion),
  paired with a learnable monotone per-group bias `-softplus(alpha_g) * log(1 + delta / tau_g)`.
- `legacy`: Exact control (`rope_dim=16, theta=5_000_000.0`) with optional inference
  `position_scale`.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional

import torch
from torch import nn
import torch.nn.functional as F

ROPE_MODES = ("none", "high_freq", "pose_full", "log_distance", "legacy", "inkling")


def build_inv_freq(
    mode: str,
    rope_dim: int,
    theta: float = 5_000_000.0,
    max_wavelength: float = 2048.0,
    min_wavelength: float = 2.0 * math.pi,
) -> torch.Tensor:
    """Return inverse frequencies `[rope_dim // 2]` in FP32 for rotary modes."""
    if mode in ("none", "log_distance", "inkling") or rope_dim == 0:
        return torch.empty(0, dtype=torch.float32)
    if rope_dim < 0 or rope_dim % 2 != 0:
        raise ValueError(f"rope_dim must be a nonnegative even integer, got {rope_dim}")
    pairs = rope_dim // 2
    if mode in ("legacy", "pose_full"):
        return theta ** (-torch.arange(0, rope_dim, 2, dtype=torch.float32) / float(rope_dim))
    if mode == "high_freq":
        if max_wavelength <= min_wavelength:
            raise ValueError(f"max_wavelength ({max_wavelength}) must exceed min_wavelength ({min_wavelength})")
        if pairs == 1:
            return torch.tensor([2.0 * math.pi / max_wavelength], dtype=torch.float32)
        idx = torch.arange(pairs, dtype=torch.float32) / float(pairs - 1)
        wavelengths = min_wavelength * ((max_wavelength / min_wavelength) ** idx)
        return (2.0 * math.pi) / wavelengths
    raise ValueError(f"Unknown RoPE mode: {mode!r}")


def analyze_rope_spectrum(
    mode: str,
    rope_dim: int = 16,
    theta: float = 5_000_000.0,
    max_wavelength: float = 2048.0,
    train_len: int = 16384,
    eval_len: int = 131072,
) -> Dict[str, object]:
    """Compute exact per-pair wavelengths, training revolutions, and 128K phase inversions."""
    inv_freq = build_inv_freq(mode, rope_dim=rope_dim, theta=theta, max_wavelength=max_wavelength)
    if inv_freq.numel() == 0:
        return {
            "mode": mode,
            "rope_dim": 0,
            "pairs": [],
            "unwrapped_in_train_count": 0,
            "inverted_at_eval_count": 0,
        }
    deltas_eval = torch.linspace(float(train_len), float(eval_len), steps=2048, dtype=torch.float64)
    rows: List[Dict[str, float]] = []
    unwrapped = 0
    inverted = 0
    for idx, omega in enumerate(inv_freq.tolist()):
        wavelength = (2.0 * math.pi) / omega
        train_cycles = float(train_len) / wavelength
        cos_train_end = math.cos(omega * train_len)
        neg_frac_eval = float((torch.cos(omega * deltas_eval) < 0.0).float().mean().item())
        if train_cycles < 1.0:
            unwrapped += 1
        if train_cycles < 1.0 and neg_frac_eval > 0.1:
            inverted += 1
        rows.append(
            {
                "pair": idx,
                "inv_freq": omega,
                "wavelength_tokens": wavelength,
                "train_revolutions": train_cycles,
                "cos_at_train_limit": cos_train_end,
                "ood_negative_cos_fraction": neg_frac_eval,
            }
        )
    return {
        "mode": mode,
        "rope_dim": rope_dim,
        "pairs": rows,
        "unwrapped_in_train_count": unwrapped,
        "inverted_at_eval_count": inverted,
    }


def sample_pose_positions(
    positions: torch.Tensor,
    cu_seqlens: Optional[torch.Tensor] = None,
    target_max_len: int = 131072,
    pose_prob: float = 0.75,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """Apply PoSE monotonic position skips inside each packed document segment.

    Preserves strict causality (`pos[t1] < pos[t2]` for `t1 < t2` within a segment)
    and exact local neighbor spacing on both sides of the split while exposing
    cross-chunk relative distances up to `target_max_len`.
    """
    out = positions.float().clone()
    total = out.numel()
    if total < 4 or pose_prob <= 0.0:
        return out

    if cu_seqlens is None:
        # Infer segment resets from `positions == 0` boundaries if cu_seqlens omitted.
        zeros = torch.nonzero(positions == 0, as_tuple=False).flatten().tolist()
        if not zeros or zeros[0] != 0:
            zeros = [0] + zeros
        bounds = zeros + [total]
    else:
        bounds = [int(x) for x in cu_seqlens.detach().cpu().tolist()]

    for seg_idx in range(len(bounds) - 1):
        start, end = bounds[seg_idx], bounds[seg_idx + 1]
        seg_len = end - start
        if seg_len < 4:
            continue
        max_jump = max(0, int(target_max_len) - seg_len)
        if max_jump <= 0:
            continue
        draw = torch.rand(3, generator=generator, device="cpu").tolist()
        if draw[0] >= pose_prob:
            continue
        split = 1 + int(draw[1] * (seg_len - 2))
        jump = int(draw[2] * (max_jump + 1))
        if jump > 0:
            out[start + split : end] += float(jump)
    return out


class IndexerPositionEncoding(nn.Module):
    """Unified rotary / relative-distance encoding for `CleanGroupIndexer`."""

    def __init__(
        self,
        mode: str = "high_freq",
        key_dim: int = 64,
        rope_dim: int = 16,
        num_groups: int = 8,
        theta: float = 5_000_000.0,
        max_wavelength: float = 2048.0,
        position_scale: float = 1.0,
        pose_target_len: int = 131072,
        pose_prob: float = 0.75,
        init_slope: float = 0.10,
        init_tau: float = 64.0,
        rel_bias_extent: int = 0,
        rel_bias_rank: int = 16,
    ) -> None:
        super().__init__()
        if mode not in ROPE_MODES:
            raise ValueError(f"Unsupported mode {mode!r}; expected one of {ROPE_MODES}")
        self.mode = mode
        self.key_dim = int(key_dim)
        self.effective_rope_dim = 0 if mode in ("none", "log_distance", "inkling") else int(rope_dim)
        if self.effective_rope_dim > self.key_dim:
            raise ValueError(f"rope_dim ({self.effective_rope_dim}) exceeds key_dim ({self.key_dim})")
        self.num_groups = int(num_groups)
        self.theta = float(theta)
        self.max_wavelength = float(max_wavelength)
        self.position_scale = float(position_scale)
        self.pose_target_len = int(pose_target_len)
        self.pose_prob = float(pose_prob)

        inv_freq = build_inv_freq(
            mode=mode,
            rope_dim=self.effective_rope_dim,
            theta=self.theta,
            max_wavelength=self.max_wavelength,
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)

        if mode == "log_distance":
            # Inverse softplus so initial slope == init_slope > 0.
            inv_sp = math.log(math.expm1(max(init_slope, 1e-4)))
            self.raw_slope = nn.Parameter(torch.full((self.num_groups,), inv_sp, dtype=torch.float32))
            self.raw_log_tau = nn.Parameter(
                torch.full((self.num_groups,), math.log(max(init_tau, 1.0)), dtype=torch.float32)
            )
        else:
            self.register_parameter("raw_slope", None)
            self.register_parameter("raw_log_tau", None)

        # `inkling`: NoPE on Q, K plus a query-dependent relative bias b_g(t, d) = r_{t,g} . P_g[:, d] for distance
        # d = t - s < E (0 beyond), as in Thinking Machines' Inkling (r_t is projected from the query token's hidden
        # state by `CleanGroupIndexer.wr`). Here it is added to each group's combined score, like `log_distance`.
        self.rel_bias_extent = int(rel_bias_extent) if mode == "inkling" else 0
        self.rel_bias_rank = int(rel_bias_rank) if mode == "inkling" else 0
        if mode == "inkling":
            if self.rel_bias_extent < 1 or self.rel_bias_rank < 1:
                raise ValueError("inkling mode needs rel_bias_extent >= 1 and rel_bias_rank >= 1")
            # Zero init: the indexer starts as NoPE and learns the distance profile.
            self.rel_table = nn.Parameter(torch.zeros(self.num_groups, self.rel_bias_rank, self.rel_bias_extent))
        else:
            self.register_parameter("rel_table", None)

    def apply_qk(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        positions: torch.Tensor,
        *,
        cu_seqlens: Optional[torch.Tensor] = None,
        training: bool = False,
        pose_generator: Optional[torch.Generator] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply rotary encoding to `q [T, H, D]` and `k [T, D]` (no-op for NoPE/log_distance)."""
        if self.effective_rope_dim == 0:
            return q, k
        pos = positions.float()
        if training and self.mode == "pose_full":
            pos = sample_pose_positions(
                positions,
                cu_seqlens=cu_seqlens,
                target_max_len=self.pose_target_len,
                pose_prob=self.pose_prob,
                generator=pose_generator,
            )
        if self.position_scale != 1.0:
            pos = pos * self.position_scale

        freqs = pos[:, None] * self.inv_freq[None, :]
        cos = torch.cat((freqs, freqs), dim=-1).cos()
        sin = torch.cat((freqs, freqs), dim=-1).sin()
        k_cos = cos[:, None, :] if k.ndim == 3 else cos
        k_sin = sin[:, None, :] if k.ndim == 3 else sin
        return self._rotate(q, cos[:, None, :], sin[:, None, :]), self._rotate(k, k_cos, k_sin)

    def _rotate(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        rd = self.effective_rope_dim
        r = x[..., :rd].float()
        a, b = r.chunk(2, dim=-1)
        rotated = r * cos + torch.cat((-b, a), dim=-1) * sin
        return torch.cat((rotated.to(x.dtype), x[..., rd:]), dim=-1)

    def has_additive_bias(self) -> bool:
        return self.mode in ("log_distance", "inkling")

    def needs_query_coeffs(self) -> bool:
        """True when `additive_bias` needs the per-query coefficients `r` from `CleanGroupIndexer.project_bias_coeffs`."""
        return self.mode == "inkling"

    def rel_bias_rows(self, r: Optional[torch.Tensor]) -> torch.Tensor:
        """`inkling`: FP32 `[G, Q, E]` table, entry `[g, q, d]` = bias of query q on the key d positions back."""
        if r is None:
            raise ValueError("inkling bias needs the query coefficients r [Q, G, rank]")
        return torch.einsum("qgc,gce->gqe", r.float(), self.rel_table.float())

    def additive_bias(
        self,
        query_positions: torch.Tensor,
        key_positions: torch.Tensor,
        r: Optional[torch.Tensor] = None,
    ) -> Optional[torch.Tensor]:
        """Return the `[G, Q, S]` score bias (`log_distance`: monotone in distance; `inkling`: r_q . P[:, d] for
        0 <= d = q_pos - k_pos < E, needs `r [Q, G, rank]`), else `None`."""
        if self.mode == "inkling":
            g, e = self.num_groups, self.rel_bias_extent
            delta = query_positions.long()[:, None] - key_positions.long()[None, :]  # [Q, S]
            inside = (delta >= 0) & (delta < e)
            per_dist = self.rel_bias_rows(r)  # [G, Q, E]
            idx = delta.clamp(0, e - 1)[None].expand(g, -1, -1)
            return torch.gather(per_dist, 2, idx) * inside[None].to(per_dist.dtype)
        if self.mode != "log_distance":
            return None
        delta = (query_positions.float()[:, None] - key_positions.float()[None, :]).clamp_min(0.0)
        slope = F.softplus(self.raw_slope)[:, None, None]
        tau = self.raw_log_tau.exp().clamp(min=1.0, max=1_000_000.0)[:, None, None]
        return -slope * torch.log1p(delta[None, :, :] / tau)
