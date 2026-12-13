"""Clean Scratch GQA / Block-Page Learned Indexer (`sparseattn.research.indexer_v2`).

Replaces the warm-start patchwork (`HierarchyStudent` + `IndependentFineKey` with
split 32D+32D LayerNorms, unnormalized zero-init extension_q, and static `mix[8,16]`)
with a clean, single-cache, packable architecture:

1. Single unified `RMSNorm(key_dim)` on queries and `LayerNorm(key_dim)` on shared keys.
2. Direct GQA-aligned dynamic head weighting `w_t = Linear(hidden, G * H_sub)` so
   sub-head weights adapt to each token `x_t` (like DeepSeek DSA, generalized to GQA).
3. Pluggable RoPE / position modes (`none`, `high_freq`, `pose_full`, `log_distance`, `legacy`).
4. First-class deterministic floor `(sink_tokens, local_window)` unified across training
   and inference.
5. Optional Sub-Page / Block compression (`page_size = 16`): pools token keys within
   16-token document-isolated pages into 1 shared page key (`16x` smaller Indexer cache
   and `16x` faster scoring + Top-K selection at 128K decode).
6. Optional Cross-Layer Sharing (`layer_share_stride = 2`): adjacent layers share one
   Indexer module (`2x` fewer Indexer parameters, projections, caches, and Top-K calls).
7. Direct linear weight export (`export_packed_linear_rows()`) for zero-launch folding
   into Qwen's `[q_proj, k_proj, v_proj]` GEMM (`JointQKVIndexerPack`).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Callable, Dict, List, Optional, Tuple

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from .objectives import build_segment_pages
from .rope import IndexerPositionEncoding, ROPE_MODES
from .triton_sparse_infer import can_use_triton_score_masked, triton_score_tokens_masked


@dataclass(frozen=True)
class IndexerV2Config:
    hidden_size: int = 2560
    num_groups: int = 8  # 8 matches Qwen3-4B GQA KV groups; 1 for global shared
    heads_per_group: int = 2  # G * heads_per_group = 16 total query heads
    key_dim: int = 64
    rope_mode: str = "high_freq"  # one of ROPE_MODES
    rope_dim: int = 16
    rope_theta: float = 5_000_000.0
    rope_max_wavelength: float = 2048.0
    position_scale: float = 1.0
    pose_target_len: int = 131072
    pose_prob: float = 0.75
    activation: str = "relu"  # 'relu' | 'leaky_relu' | 'softplus' | 'identity'
    negative_slope: float = 0.02
    q_rms_norm: bool = True
    sink_tokens: int = 4
    local_window: int = 124
    page_size: int = 1  # 1 = token-level; 16 = 16-token sub-page block Indexer
    page_pool: str = "mean_max"  # 'mean' | 'mean_max' for page_size > 1
    layer_share_stride: int = 1  # 1 = per-layer; 2 = pair-shared across (2i, 2i+1)
    init_std: float = 0.02
    rel_bias_extent: int = 0  # rope_mode='inkling': distances d < E get the query-dependent bias (E)
    rel_bias_rank: int = 16  # rope_mode='inkling': size of r_t and of each table column
    # QK-Norm: RMSNorm on the shared key as on the queries (DeepSeek-V4.1's indexer key norm), instead of
    # LayerNorm. k_norm.bias then stays zero and unused.
    k_rms_norm: bool = False
    # Per-KV-group independent keys `k [T, G, D]` (zero extra VRAM/latency under TP=G).
    per_group_k: bool = False
    # Indexer input (early-indexer overlap): 0 = this layer's attention input; 1 = this layer's input RMSNorm
    # applied to the residual stream entering the previous layer, so the indexer can run while the previous layer does.
    # Leader layers listed in input_shift_keep (and layer 0) keep their own input.
    input_shift: int = 0
    input_shift_keep: Tuple[int, ...] = ()
    # Optional additive bias on dynamic sub-head weights `w` (default 0.0 = disabled/legacy; nonzero enables teacher warm-start at w=1/sqrt(D)).
    w_bias_init: float = 0.0

    def validate(self) -> None:
        if self.num_groups < 1 or self.heads_per_group < 1:
            raise ValueError("num_groups and heads_per_group must be >= 1")
        if self.key_dim < 8 or self.key_dim % 2 != 0:
            raise ValueError("key_dim must be an even integer >= 8")
        if self.rope_mode not in ROPE_MODES:
            raise ValueError(f"Unsupported rope_mode {self.rope_mode!r}")
        if self.activation not in (
            "relu", "leaky_relu", "softplus", "identity", "silu", "lse", "max", "mix_lse",
            "scaled_silu", "scaled_gelu", "scaled_lsoftplus", "scaled_posw_silu",
            "reglu", "leaky_reglu", "sqrelu",
        ):
            raise ValueError(f"Unsupported activation {self.activation!r}")
        if self.page_size < 1:
            raise ValueError("page_size must be >= 1")
        if self.page_size > 1 and self.page_pool not in ("mean", "mean_max"):
            raise ValueError(f"Unsupported page_pool {self.page_pool!r}")
        if self.layer_share_stride < 1:
            raise ValueError("layer_share_stride must be >= 1")
        if self.input_shift not in (0, 1):
            raise ValueError(f"input_shift must be 0 or 1, got {self.input_shift}")
        if self.rope_mode == "inkling":
            if self.rel_bias_extent < 1 or self.rel_bias_rank < 1:
                raise ValueError("rope_mode='inkling' needs rel_bias_extent >= 1 and rel_bias_rank >= 1")
            if self.page_size != 1:  # layer_share_stride > 1 (11-14): the follower reuses the leader's r_t and table
                raise ValueError("rope_mode='inkling' is implemented for page_size=1 only")

    @property
    def total_query_heads(self) -> int:
        return self.num_groups * self.heads_per_group

    @property
    def packed_out_features(self) -> int:
        """Total output rows when `[wq, wk, weights_proj]` are packed with QKV."""
        k_mult = self.num_groups if self.per_group_k else 1
        return (self.total_query_heads + k_mult) * self.key_dim + self.total_query_heads

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


class CleanGroupIndexer(nn.Module):
    """Single-layer (or shared layer-group) learned Sparse Attention Indexer."""

    # Evaluation only (11-17): round select_positions' scores to this dtype before the top-k (bf16 score buffers, as
    # DeepSeek V4.1's indexer writes); None = fp32 as the decode engine does today. Ties then break to the oldest key.
    score_round: Optional[torch.dtype] = None
    # Eval-only: called on the final [G, Q, S] selection scores (after floors, masks and score_round), returns the
    # scores to select from (scripts/candidate_pool_kl.py reads a Full unit's scores and masks a pooled unit's).
    score_hook: Optional[Callable[[Tensor], Tensor]] = None

    def __init__(self, cfg: IndexerV2Config, seed: Optional[int] = None) -> None:
        super().__init__()
        cfg.validate()
        self.cfg = cfg
        h_total = cfg.total_query_heads
        d = cfg.key_dim

        self.wq = nn.Linear(cfg.hidden_size, h_total * d, bias=False)
        wk_out = (cfg.num_groups * d) if cfg.per_group_k else d
        self.wk = nn.Linear(cfg.hidden_size, wk_out, bias=False)
        self.weights_proj = nn.Linear(cfg.hidden_size, h_total, bias=False)
        if cfg.w_bias_init != 0.0:
            self.weights_bias = nn.Parameter(torch.full((h_total,), float(cfg.w_bias_init), dtype=torch.float32))
        else:
            self.register_parameter("weights_bias", None)

        if cfg.q_rms_norm:
            self.q_norm_weight = nn.Parameter(torch.ones(d, dtype=torch.float32))
        else:
            self.register_parameter("q_norm_weight", None)
        self.k_norm = nn.LayerNorm(d, eps=1e-6)

        if cfg.page_size > 1 and cfg.page_pool == "mean_max":
            # Learnable blend between mean-pooled and max-pooled token keys per page.
            self.page_mix_logit = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))
        else:
            self.register_parameter("page_mix_logit", None)

        self.pos_enc = IndexerPositionEncoding(
            mode=cfg.rope_mode,
            key_dim=d,
            rope_dim=cfg.rope_dim,
            num_groups=cfg.num_groups,
            theta=cfg.rope_theta,
            max_wavelength=cfg.rope_max_wavelength,
            position_scale=cfg.position_scale,
            pose_target_len=cfg.pose_target_len,
            pose_prob=cfg.pose_prob,
            rel_bias_extent=cfg.rel_bias_extent,
            rel_bias_rank=cfg.rel_bias_rank,
        )
        if self.pos_enc.needs_query_coeffs():
            self.wr = nn.Linear(cfg.hidden_size, cfg.num_groups * cfg.rel_bias_rank, bias=False)
        else:
            self.register_module("wr", None)

        self.reset_parameters(seed=seed)

    def reset_parameters(self, seed: Optional[int] = None) -> None:
        gen = None
        if seed is not None:
            gen = torch.Generator(device="cpu").manual_seed(int(seed))
        for linear in (self.wq, self.wk, self.weights_proj):
            nn.init.normal_(linear.weight, mean=0.0, std=self.cfg.init_std, generator=gen)
        if self.weights_bias is not None:
            nn.init.constant_(self.weights_bias, float(self.cfg.w_bias_init))
        if self.wr is not None:  # drawn after the others so wq/wk/weights_proj init matches the other modes
            nn.init.normal_(self.wr.weight, mean=0.0, std=self.cfg.init_std, generator=gen)
        if self.q_norm_weight is not None:
            nn.init.ones_(self.q_norm_weight)
        nn.init.ones_(self.k_norm.weight)
        nn.init.zeros_(self.k_norm.bias)

    def export_packed_linear_rows(self, dtype: torch.dtype = torch.bfloat16) -> Tensor:
        """Concatenate `[wq; wk; weights_proj]` (`[packed_out_features, hidden_size]`) for QKV fusion."""
        return torch.cat(
            [
                self.wq.weight.detach().to(dtype=dtype),
                self.wk.weight.detach().to(dtype=dtype),
                self.weights_proj.weight.detach().to(dtype=dtype),
            ],
            dim=0,
        ).contiguous()

    def _activate(self, dots: Tensor) -> Tensor:
        if self.cfg.activation == "relu":
            return F.relu(dots)
        if self.cfg.activation == "leaky_relu":
            return F.leaky_relu(dots, negative_slope=self.cfg.negative_slope)
        if self.cfg.activation == "identity":
            return dots
        if self.cfg.activation == "silu":
            return F.silu(dots)
        return F.softplus(dots)

    def _combine_scores(self, dots: Tensor, w: Tensor) -> Tensor:
        """Combine `dots [G, H_sub, Q, S]` and `w [Q, G, H_sub]` into `[G, Q, S]`."""
        act_name = self.cfg.activation
        if act_name in ("lse", "max", "mix_lse"):
            w_f = w.float().permute(1, 2, 0).unsqueeze(-1)  # [G, H_sub, Q, 1]
            scaled = dots * w_f
            if act_name == "lse":
                return torch.logsumexp(scaled, dim=1)
            if act_name == "max":
                return scaled.max(dim=1).values
            # mix_lse: shift-invariant smooth OR keeping >= 0.5/R gradient on losing subheads
            return 0.5 * scaled.mean(dim=1) + 0.5 * torch.logsumexp(scaled, dim=1)
        if act_name in ("scaled_silu", "scaled_gelu", "scaled_lsoftplus", "scaled_posw_silu"):
            sqrt_d = float(self.cfg.key_dim) ** 0.5
            z = dots * (1.0 / sqrt_d)
            w_eff = w.float().permute(1, 2, 0) * sqrt_d  # [G, H_sub, Q]
            if act_name == "scaled_silu":
                act = F.silu(z)
            elif act_name == "scaled_gelu":
                act = z * torch.sigmoid(1.702 * z)
            elif act_name == "scaled_lsoftplus":
                act = 0.25 * z + 0.75 * F.softplus(z)
            else:  # scaled_posw_silu
                act = F.silu(z)
                w_eff = F.softplus(w_eff)
            return (act * w_eff.unsqueeze(-1)).sum(dim=1)
        act = self._activate(dots)
        w_f = w.float().permute(1, 2, 0)  # [G, H_sub, Q]
        hs = dots.shape[1]
        if hs == 2:
            return torch.addcmul(act[:, 0] * w_f[:, 0, :, None], act[:, 1], w_f[:, 1, :, None])
        if hs == 1:
            return act[:, 0] * w_f[:, 0, :, None]
        return (act * w_f.unsqueeze(-1)).sum(dim=1)

    def project_tokens(
        self,
        hidden: Tensor,
        positions: Tensor,
        *,
        cu_seqlens: Optional[Tensor] = None,
        pose_generator: Optional[torch.Generator] = None,
        detach_input: bool = True,
        q_delta: Optional[Tensor] = None,
        k_delta: Optional[Tensor] = None,
        w_delta: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor, Tensor]:
        """Project `hidden [T, hidden_size]` -> `(q [T, G, H_sub, D], k [T, D] or [T, G, D], w [T, G, H_sub])`."""
        x = hidden.detach() if detach_input else hidden
        g = self.cfg.num_groups
        h_sub = self.cfg.heads_per_group
        h_total = self.cfg.total_query_heads
        d = self.cfg.key_dim

        use_bf16 = x.is_cuda and x.dtype == torch.bfloat16
        with torch.autocast(device_type="cuda" if x.is_cuda else "cpu", dtype=torch.bfloat16, enabled=use_bf16):
            q_lin = self.wq(x)
            if q_delta is not None:
                q_lin = q_lin + q_delta.to(q_lin.dtype)
            q = q_lin.view(-1, h_total, d)
            k_lin = self.wk(x)
            if k_delta is not None:
                k_lin = k_lin + k_delta.to(k_lin.dtype)
            k = k_lin.view(-1, g, d) if self.cfg.per_group_k else k_lin

        if self.q_norm_weight is not None:
            qf = q.float()
            rms = torch.rsqrt(qf.square().mean(dim=-1, keepdim=True) + 1e-6)
            q = (qf * rms * self.q_norm_weight[None, None, :]).to(q.dtype)

        if self.cfg.k_rms_norm:
            kf = k.float()
            k = (kf * torch.rsqrt(kf.square().mean(dim=-1, keepdim=True) + 1e-6) * self.k_norm.weight).to(q.dtype)
        else:
            k = F.layer_norm(k.float(), (d,), self.k_norm.weight, self.k_norm.bias, 1e-6).to(q.dtype)
        q, k = self.pos_enc.apply_qk(
            q,
            k,
            positions,
            cu_seqlens=cu_seqlens,
            training=self.training,
            pose_generator=pose_generator,
        )

        scale = (h_sub * d) ** -0.5
        w = F.linear(x.float(), self.weights_proj.weight.float()) * scale
        if w_delta is not None:
            w = w + w_delta.float() * scale
        if self.weights_bias is not None:
            w = w + self.weights_bias
        return q.view(-1, g, h_sub, d), k, w.view(-1, g, h_sub)

    def project_bias_coeffs(self, hidden: Tensor) -> Optional[Tensor]:
        """`rope_mode='inkling'`: per-query bias coefficients `r [T, G, rank]` (FP32) from detached hidden; else None."""
        if self.wr is None:
            return None
        x = hidden.detach()
        return F.linear(x.float(), self.wr.weight.float()).view(-1, self.cfg.num_groups, self.cfg.rel_bias_rank)

    def pool_keys_to_pages(
        self,
        k: Tensor,
        token_page_id: Tensor,
        num_pages: int,
    ) -> Tensor:
        """Pool token keys `[S, D]` into `num_pages` page keys `[P, D]`."""
        d = k.shape[-1]
        kf = k.float()
        sums = torch.zeros((num_pages, d), dtype=torch.float32, device=k.device)
        counts = torch.zeros((num_pages, 1), dtype=torch.float32, device=k.device)
        idx = token_page_id[:, None].expand(-1, d)
        sums.scatter_add_(0, idx, kf)
        counts.scatter_add_(0, token_page_id[:, None], torch.ones((k.shape[0], 1), dtype=torch.float32, device=k.device))
        mean_k = sums / counts.clamp_min(1.0)
        if self.cfg.page_pool == "mean" or self.page_mix_logit is None:
            return mean_k.to(k.dtype)

        max_k = torch.full((num_pages, d), -torch.inf, dtype=torch.float32, device=k.device)
        max_k.scatter_reduce_(0, idx, kf, reduce="amax", include_self=True)
        max_k = torch.where(torch.isfinite(max_k), max_k, mean_k)
        alpha = torch.sigmoid(self.page_mix_logit)
        blended = (1.0 - alpha) * mean_k + alpha * max_k
        return blended.to(k.dtype)

    def score_tokens(
        self,
        q: Tensor,
        k: Tensor,
        w: Tensor,
        query_positions: Tensor,
        key_positions: Tensor,
        *,
        bmm_precision: str = "fp32",
        r: Optional[Tensor] = None,
    ) -> Tensor:
        """Compute group scores `[G, Q, S]` in FP32 from `q [Q, G, H_sub, D]`, `k [S, D]` or `[S, G, D]`, `w [Q, G, H_sub]`
        (and `r [Q, G, rank]` from `project_bias_coeffs` for `rope_mode='inkling'`)."""
        per_group_k = k.ndim == 3
        if bmm_precision == "fp32":
            # Exact legacy FP32 einsum path for bitwise baseline reproducibility.
            if per_group_k:
                dots = torch.einsum("qgrd,sgd->grqs", q.float(), k.float())
            else:
                dots = torch.einsum("qgrd,sd->grqs", q.float(), k.float())
            if self.cfg.activation in (
                "lse", "max", "mix_lse", "scaled_silu", "scaled_gelu", "scaled_lsoftplus", "scaled_posw_silu",
            ):
                scores = self._combine_scores(dots, w)
            else:
                act = self._activate(dots)
                scores = torch.einsum("qgr,grqs->gqs", w.float(), act)
        elif bmm_precision in ("fp32_fast_combine", "tf32", "bf16"):
            q_len, g, hs, d = q.shape
            s_len = k.shape[0]
            if per_group_k:
                mat_dt = torch.bfloat16 if bmm_precision == "bf16" else torch.float32
                q_3d = q.permute(1, 2, 0, 3).reshape(g, hs * q_len, d).to(mat_dt)
                k_3d = k.permute(1, 2, 0).to(mat_dt)  # [G, D, S]
                dots = torch.bmm(q_3d, k_3d).view(g, hs, q_len, s_len).float()
            elif bmm_precision == "bf16":
                mat_dt = torch.bfloat16
                q_2d = q.permute(1, 2, 0, 3).reshape(g * hs * q_len, d).to(mat_dt)
                k_2d = k.to(mat_dt)
                dots = torch.matmul(q_2d, k_2d.t()).view(g, hs, q_len, s_len).float()
            else:
                q_2d = q.permute(1, 2, 0, 3).reshape(g * hs * q_len, d).float()
                k_2d = k.float()
                dots = torch.matmul(q_2d, k_2d.t()).view(g, hs, q_len, s_len)
            scores = self._combine_scores(dots, w)
        else:
            raise ValueError(f"Unsupported bmm_precision={bmm_precision!r}")
        bias = self.pos_enc.additive_bias(query_positions, key_positions, r=r)
        if bias is not None:
            scores = scores + bias
        return scores

    def select_positions(
        self,
        q: Tensor,
        k: Tensor,
        w: Tensor,
        query_positions: Tensor,
        key_positions: Tensor,
        budget: int,
        *,
        kv_heads: int = 8,
        r: Optional[Tensor] = None,
    ) -> Tensor:
        """Select exact causal token indices `[kv_heads, Q, K_sel]` honoring `(sink_tokens, local_window)` and `page_size`
        (`r` = `project_bias_coeffs` output, required for `rope_mode='inkling'`)."""
        s = k.shape[0]
        q_len = q.shape[0]
        k_eff = min(int(budget), s)
        if k_eff <= 0:
            raise ValueError(f"budget must be >= 1, got {budget}")

        if (
            self.cfg.page_size == 1
            and not self.cfg.per_group_k
            and self.cfg.activation in ("relu", "leaky_relu", "softplus")
            and not self.pos_enc.needs_query_coeffs()
            and can_use_triton_score_masked(q, k)
        ):
            ld_slope = F.softplus(self.pos_enc.raw_slope) if self.pos_enc.mode == "log_distance" else None
            ld_tau = (
                self.pos_enc.raw_log_tau.exp().clamp(min=1.0, max=1_000_000.0)
                if self.pos_enc.mode == "log_distance"
                else None
            )
            scores = triton_score_tokens_masked(
                q,
                k,
                w,
                query_positions,
                key_positions,
                activation=self.cfg.activation,
                negative_slope=self.cfg.negative_slope,
                sink_tokens=self.cfg.sink_tokens,
                local_window=self.cfg.local_window,
                log_dist_slope=ld_slope,
                log_dist_tau=ld_tau,
            )
        else:
            visible = key_positions[None, :] <= query_positions[:, None]  # [Q, S]
            floor_mask = torch.zeros_like(visible)
            if self.cfg.sink_tokens > 0:
                floor_mask |= visible & (key_positions[None, :] < self.cfg.sink_tokens)
            if self.cfg.local_window > 0:
                floor_mask |= visible & (key_positions[None, :] > (query_positions[:, None] - self.cfg.local_window))

            if self.cfg.page_size == 1:
                scores = self.score_tokens(q, k, w, query_positions, key_positions, r=r)  # [G, Q, S]
            else:
                p_size = self.cfg.page_size
                token_page_id, _, page_end_pos = build_segment_pages(key_positions, None, p_size)
                num_pages = int(page_end_pos.numel())
                page_k = self.pool_keys_to_pages(k, token_page_id, num_pages)
                page_centers = torch.clamp(page_end_pos.float() - 0.5 * (p_size - 1), min=0.0)
                # Strict causality for page summaries: only score pages whose ENTIRE span `<= query_pos`!
                # The current incomplete page is always covered by `local_window >= page_size` (or masked below).
                page_scores = self.score_tokens(q, page_k, w, query_positions, page_centers)  # [G, Q, P]
                completed_page = page_end_pos[None, :] <= query_positions[:, None]  # [Q, P]
                page_scores = page_scores.masked_fill(~completed_page[None, :, :], -torch.inf)
                scores = page_scores.gather(-1, token_page_id[None, None, :].expand(page_scores.shape[0], q_len, -1))

            # Lift deterministic floor to +inf, mask future keys to -inf, break ties by oldest key position.
            scores = scores.masked_fill(floor_mask[None, :, :], 1e30)
            scores = scores.masked_fill(~visible[None, :, :], -torch.inf)

        if self.score_round is not None:
            scores = scores.to(self.score_round).float()
        if self.score_hook is not None:  # eval-only (scripts/candidate_pool_kl.py): read or mask the final scores
            scores = self.score_hook(scores)
        if s >= 2**19:
            raise ValueError(f"Sequence length {s} exceeds 19-bit tie-pack limit")
        if q_len > 1 and s >= 8192 and k_eff < s:
            p_f = scores.float()
            cutoff = p_f.topk(k_eff, dim=-1, sorted=False).values.amin(dim=-1, keepdim=True)
            pos_f = torch.arange(s, device=scores.device, dtype=torch.float32)
            order = torch.where(
                p_f > cutoff,
                2.0 * s - pos_f,
                torch.where(p_f == cutoff, float(s) - pos_f, -torch.inf),
            )
            ids = order.topk(k_eff, dim=-1, sorted=False).indices
            chosen_vals = p_f.gather(-1, ids)
            bits = (chosen_vals.contiguous() + 0.0).view(torch.int32).long()
            ordered = torch.where(bits < 0, ~bits, bits ^ 0x80000000) & 0xFFFFFFFF
            packed = (ordered << 19) + ((2**19 - 1) - ids)
            chosen = ids.gather(-1, packed.argsort(dim=-1, descending=True))
        else:
            bits = (scores.float().contiguous() + 0.0).view(torch.int32).long()
            ordered = torch.where(bits < 0, ~bits, bits ^ 0x80000000) & 0xFFFFFFFF
            key_idx = torch.arange(s, device=scores.device, dtype=torch.long)
            packed = (ordered << 19) + ((2**19 - 1) - key_idx[None, None, :])
            chosen = packed.topk(k_eff, dim=-1, sorted=True).indices  # [G, Q, k_eff]

        if chosen.shape[0] == kv_heads:
            return chosen
        if chosen.shape[0] == 1:
            return chosen.expand(kv_heads, -1, -1).contiguous()
        raise ValueError(f"Indexer groups ({chosen.shape[0]}) must be 1 or match kv_heads ({kv_heads})")


class LayerSharedIndexerStack(nn.Module):
    """Manages 36 transformer layers with optional `layer_share_stride` (e.g. `1` or `2`)."""

    def __init__(self, num_layers: int, cfg: IndexerV2Config, base_seed: int = 41) -> None:
        super().__init__()
        cfg.validate()
        self.num_layers = int(num_layers)
        self.cfg = cfg
        stride = cfg.layer_share_stride
        num_unique = math.ceil(self.num_layers / stride)
        self.modules_unique = nn.ModuleList(
            [CleanGroupIndexer(cfg, seed=base_seed + idx * 101) for idx in range(num_unique)]
        )

    def for_layer(self, layer_idx: int) -> CleanGroupIndexer:
        if not 0 <= layer_idx < self.num_layers:
            raise IndexError(f"layer_idx {layer_idx} out of range [0, {self.num_layers})")
        return self.modules_unique[layer_idx // self.cfg.layer_share_stride]

    def is_leader_layer(self, layer_idx: int) -> bool:
        return (layer_idx % self.cfg.layer_share_stride) == 0

    def leader_of(self, layer_idx: int) -> int:
        return (layer_idx // self.cfg.layer_share_stride) * self.cfg.layer_share_stride

    def reads_early(self, layer_idx: int) -> bool:
        """True iff the indexer serving leader layer `layer_idx` reads the residual entering layer `layer_idx - 1`
        (normalized with this layer's input RMSNorm) instead of this layer's own attention input (cfg.input_shift)."""
        return (
            self.cfg.input_shift == 1
            and self.is_leader_layer(layer_idx)
            and layer_idx >= 1
            and layer_idx not in set(int(x) for x in self.cfg.input_shift_keep)
        )
