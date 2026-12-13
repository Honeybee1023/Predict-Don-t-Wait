#!/usr/bin/env python3
"""Track 1A-v2 Shared-Teacher 4xH200 DDP Trainer:
  - Can memory-bound R=8/16 with D=64 (2x smaller K-cache) match R=2 D=128?
  - Expert-Balancing & Training-Dynamics Shootout beyond naive R-head dropout:
      1. DeepSeek-V3 Loss-Free Dynamic Bias Balancing (`lfb_gamma`, annealed to 0 -> zero inference overhead)
      2. Query-Head Orthogonality Regularizer (`ortho_weight * ||Q_hat Q_hat^T - I||_F^2`)
      3. LSE Temperature Curriculum (`tau: 4.0 -> 1.0`)
      4. Cosine-Annealed R-Head Dropout (`0.20 -> 0.0`, eliminating train-test mismatch)
      5. D=64 Expressivity Levers (R=16 memory-bound, rope_dim=16 -> 48 content dims,
         lightweight residual SiLU q/k MLP bottleneck at zero extra K-cache bytes)
      6. R=8/16 D=128 Upper-Bound Ceiling + L-4.0 + R=8 Pure LSE Fusion

Shares ONE frozen Qwen3.8-27B backbone forward per step across all 12 students using
the Triton-fused lower-triangle `fused_rhead_stripe_kl` kernel with zero-overhead `share_out`.
"""

from __future__ import annotations

import argparse
from collections import deque
import contextlib
from dataclasses import dataclass, field
import json
import math
import os
from pathlib import Path
import random
import sys
import time
from typing import Deque, Dict, List, Optional, Sequence, Tuple, Union

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

if "LOCAL_RANK" in os.environ:
    os.environ.setdefault("TRITON_CACHE_DIR", f"/tmp/pdw/cache/triton_t1av2_gpu{os.environ['LOCAL_RANK']}")

import numpy as np
import torch
import torch.distributed as dist
from torch import Tensor, nn
import torch.nn.functional as F
from transformers import AutoConfig, AutoModelForCausalLM
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from sparseattn.dsa.backbone import install_fla_conv
from sparseattn.research.ablation_trainer import TokenEMA, atomic_torch_save
from sparseattn.research.eval_multi_ckpt import _exact_teacher_probs_for_queries
from sparseattn.research.fused_rhead_kl import fused_rhead_stripe_kl
from sparseattn.research.indexer_v2 import IndexerV2Config, LayerSharedIndexerStack
from sparseattn.research.muon_opt import HybridMuonAdamW
from sparseattn.research.shared_p_stripe_kl import StudentKLInput, shared_p_stripe_multi_student_kl
from sparseattn.training_data.batches import PackedDataset

SUPPORTED_K_QUANT_MODES: Tuple[str, ...] = ("none", "int4_static_p995")


def compute_int4_static_scale(
    k: Tensor,
    *,
    q: float = 0.995,
    max_samples: int = 1_000_000,
    min_scale: float = 1e-6,
) -> Tensor:
    """Compute scalar `[1]` fp32 static INT4 scale `quantile(|k|, q) / 7.0` without host sync.

    Deterministically strides tensors larger than `max_samples` so `torch.quantile` stays
    <0.1 ms on H200 and never hits PyTorch's 2^24 (~16.7M) element limit.
    """
    kf = k.detach().abs().float().reshape(-1)
    numel = int(kf.numel())
    if numel == 0:
        return torch.full((1,), float(min_scale), device=k.device, dtype=torch.float32)
    if numel > int(max_samples):
        stride = (numel + int(max_samples) - 1) // int(max_samples)
        kf = kf[::stride]
    q_val = torch.quantile(kf, float(q))
    return (q_val / 7.0).clamp_min(float(min_scale)).reshape(1)


def fake_quant_int4_static(k: Tensor, scale: Union[Tensor, float]) -> Tensor:
    """Symmetric signed INT4 (`q in [-7, 7]`) fake-quantization with Straight-Through Estimator (STE)."""
    if isinstance(scale, Tensor):
        s_f = scale.to(device=k.device, dtype=torch.float32).clamp_min(1e-6)
    else:
        s_f = torch.tensor(max(float(scale), 1e-6), device=k.device, dtype=torch.float32)
    k_f = k.float()
    k_int = torch.clamp(torch.round(k_f / s_f), -7.0, 7.0)
    k_q = k_int * s_f
    return (k_f + (k_q - k_f).detach()).to(k.dtype)


class StaticInt4KeyQuantizer(nn.Module):
    """Per-layer symmetric signed INT4 (`[-7, 7]`) static-scale STE quantizer for indexer keys."""

    def __init__(
        self,
        *,
        quantile: float = 0.995,
        ema_decay: float = 0.99,
        max_samples: int = 1_000_000,
        min_scale: float = 1e-6,
    ) -> None:
        super().__init__()
        self.quantile = float(quantile)
        self.ema_decay = float(ema_decay)
        self.max_samples = int(max_samples)
        self.min_scale = float(min_scale)
        # Registered buffer `[1]` fp32; 0.0 means uninitialized (direct assign on step 0).
        self.register_buffer("k_int4_scale", torch.zeros((1,), dtype=torch.float32))

    def forward(self, k: Tensor) -> Tensor:
        if self.training:
            with torch.no_grad():
                cur = compute_int4_static_scale(
                    k,
                    q=self.quantile,
                    max_samples=self.max_samples,
                    min_scale=self.min_scale,
                )
                old = self.k_int4_scale
                updated = torch.where(
                    old > 0.0,
                    self.ema_decay * old + (1.0 - self.ema_decay) * cur,
                    cur,
                )
                self.k_int4_scale.copy_(updated)
            scale = self.k_int4_scale
        else:
            if float(self.k_int4_scale.item()) > 0.0:
                scale = self.k_int4_scale
            else:
                scale = compute_int4_static_scale(
                    k,
                    q=self.quantile,
                    max_samples=self.max_samples,
                    min_scale=self.min_scale,
                )
        return fake_quant_int4_static(k, scale)


class ResidualMLPAdapter(nn.Module):
    """Lightweight zero-init residual SiLU bottleneck (adds nonlinear geometry at zero extra K-cache bytes)."""

    def __init__(self, hidden_size: int, bottleneck: int = 512, seed: int = 41) -> None:
        super().__init__()
        self.up = nn.Linear(hidden_size, bottleneck, bias=False)
        self.down = nn.Linear(bottleneck, hidden_size, bias=False)
        g = torch.Generator(device="cpu").manual_seed(seed)
        nn.init.normal_(self.up.weight, mean=0.0, std=0.02, generator=g)
        nn.init.zeros_(self.down.weight)

    def forward(self, x: Tensor) -> Tensor:
        x_f = x.to(self.up.weight.dtype)
        return x + self.down(F.silu(self.up(x_f))).to(x.dtype)


class PreNormSwiGLUAdapter(nn.Module):
    """Low-overhead Pre-RMSNorm zero-init SwiGLU bottleneck (foldable into Wq/Wk at serving)."""

    def __init__(self, hidden_size: int, bottleneck: int = 256, seed: int = 41) -> None:
        super().__init__()
        self.norm_w = nn.Parameter(torch.ones(hidden_size, dtype=torch.float32))
        self.gate_up = nn.Linear(hidden_size, 2 * bottleneck, bias=False)
        self.down = nn.Linear(bottleneck, hidden_size, bias=False)
        g = torch.Generator(device="cpu").manual_seed(seed)
        nn.init.normal_(self.gate_up.weight, mean=0.0, std=0.02, generator=g)
        nn.init.zeros_(self.down.weight)

    def forward(self, x: Tensor) -> Tensor:
        xf = x.float()
        xn = (xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + 1e-6) * self.norm_w).to(
            self.gate_up.weight.dtype
        )
        gate, up = self.gate_up(xn).chunk(2, dim=-1)
        return x + self.down(F.silu(gate) * up).to(x.dtype)


class DirectSwiGLUAdapter(nn.Module):
    """Direct-Out Pre-RMSNorm zero-init SwiGLU (`H -> B -> out_dim`, no `-> H` projection).

    Eliminates the `[B, 5120]` down-projection and `[N, 5120]` intermediate entirely, outputting
    direct residual deltas for `[q_raw, w_raw]` (`out_dim = G*R*D + G*R`) or `k_raw` (`out_dim = G_k*D`).
    Compatible with single-GEMM `norm_w`-folded serving (`wall_cat` / `wk_cat`) with zero folding loss.
    """

    def __init__(self, hidden_size: int, bottleneck: int, out_dim: int, seed: int = 41) -> None:
        super().__init__()
        self.out_dim = int(out_dim)
        self.norm_w = nn.Parameter(torch.ones(hidden_size, dtype=torch.float32))
        self.gate_up = nn.Linear(hidden_size, 2 * bottleneck, bias=False)
        self.down = nn.Linear(bottleneck, int(out_dim), bias=False)
        g = torch.Generator(device="cpu").manual_seed(seed)
        nn.init.normal_(self.gate_up.weight, mean=0.0, std=0.02, generator=g)
        nn.init.zeros_(self.down.weight)

    def forward(self, x: Tensor) -> Tensor:
        xf = x.float()
        xn = (xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + 1e-6) * self.norm_w).to(
            self.gate_up.weight.dtype
        )
        gate, up = self.gate_up(xn).chunk(2, dim=-1)
        return self.down(F.silu(gate) * up).to(x.dtype)


class BalancingStudentWrapper(nn.Module):
    def __init__(
        self,
        num_layers: int,
        cfg: IndexerV2Config,
        *,
        w_proj_init_std: Optional[float] = None,
        mlp_bottleneck: int = 0,
        k_mlp_bottleneck: int = 0,
        separate_qk_mlp: bool = False,
        q_only_mlp: bool = False,
        adapter_type: str = "silu",
        k_quant_mode: str = "none",
        seed: int = 41,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.num_layers = num_layers
        self.mlp_bottleneck = int(mlp_bottleneck)
        self.k_mlp_bottleneck = int(k_mlp_bottleneck) if int(k_mlp_bottleneck) > 0 else int(mlp_bottleneck)
        self.separate_qk_mlp = bool(separate_qk_mlp)
        self.q_only_mlp = bool(q_only_mlp)
        self.adapter_type = str(adapter_type)
        self.k_quant_mode = str(k_quant_mode)
        if self.k_quant_mode not in SUPPORTED_K_QUANT_MODES:
            raise ValueError(
                f"Unsupported k_quant_mode={self.k_quant_mode!r}; expected one of {SUPPORTED_K_QUANT_MODES}"
            )
        self.stack = LayerSharedIndexerStack(num_layers, cfg, base_seed=seed)

        if w_proj_init_std is not None:
            for i in range(num_layers):
                mod = self.stack.for_layer(i)
                g = torch.Generator(device="cpu").manual_seed(seed + 1009 * i + 77)
                nn.init.normal_(mod.weights_proj.weight, mean=0.0, std=float(w_proj_init_std), generator=g)

        if self.adapter_type == "direct_swiglu" and self.mlp_bottleneck > 0:
            q_out_dim = int(cfg.total_query_heads * cfg.key_dim + cfg.total_query_heads)
            k_out_dim = int((cfg.num_groups if cfg.per_group_k else 1) * cfg.key_dim)
            self.adapters = nn.ModuleList(
                [
                    DirectSwiGLUAdapter(cfg.hidden_size, self.mlp_bottleneck, q_out_dim, seed=seed + 313 * i)
                    for i in range(num_layers)
                ]
            )
            if self.separate_qk_mlp and not self.q_only_mlp:
                self.k_adapters = nn.ModuleList(
                    [
                        DirectSwiGLUAdapter(
                            cfg.hidden_size, self.k_mlp_bottleneck, k_out_dim, seed=seed + 719 * i + 17
                        )
                        for i in range(num_layers)
                    ]
                )
            else:
                self.k_adapters = nn.ModuleList()
        elif self.mlp_bottleneck > 0:
            ad_cls = PreNormSwiGLUAdapter if self.adapter_type in ("swiglu", "prenorm_swiglu") else ResidualMLPAdapter
            self.adapters = nn.ModuleList(
                [ad_cls(cfg.hidden_size, self.mlp_bottleneck, seed=seed + 313 * i) for i in range(num_layers)]
            )
            if self.separate_qk_mlp and not self.q_only_mlp:
                self.k_adapters = nn.ModuleList(
                    [ad_cls(cfg.hidden_size, self.k_mlp_bottleneck, seed=seed + 719 * i + 17) for i in range(num_layers)]
                )
            else:
                self.k_adapters = nn.ModuleList()
        else:
            self.adapters = nn.ModuleList()
            self.k_adapters = nn.ModuleList()

        if self.k_quant_mode == "int4_static_p995":
            self.k_quantizers = nn.ModuleList(
                [StaticInt4KeyQuantizer(quantile=0.995, ema_decay=0.99) for _ in range(num_layers)]
            )
        else:
            self.k_quantizers = nn.ModuleList()

    def project_layer(
        self,
        layer_idx: int,
        x_q: Tensor,
        x_k: Tensor,
        positions: Tensor,
        cu_seqlens: Optional[Tensor] = None,
        pose_generator: Optional[torch.Generator] = None,
    ) -> Tuple[Tensor, Tensor, Tensor]:
        mod = self.stack.for_layer(layer_idx)
        same_x = x_q.data_ptr() == x_k.data_ptr()

        def _sync_pair(
            hq: Tensor,
            hk: Tensor,
            dq: bool,
            dk: bool,
            q_delta: Optional[Tensor] = None,
            w_delta: Optional[Tensor] = None,
            k_delta: Optional[Tensor] = None,
        ) -> Tuple[Tensor, Tensor, Tensor]:
            # Keep PoSE skip draws 100% identical between Q and K whenever projected separately!
            g_state = pose_generator.get_state() if pose_generator is not None else None
            q, _, w = mod.project_tokens(
                hq,
                positions,
                cu_seqlens=cu_seqlens,
                pose_generator=pose_generator,
                detach_input=dq,
                q_delta=q_delta,
                w_delta=w_delta,
            )
            if g_state is not None and pose_generator is not None:
                pose_generator.set_state(g_state)
            _, k, _ = mod.project_tokens(
                hk,
                positions,
                cu_seqlens=cu_seqlens,
                pose_generator=pose_generator,
                detach_input=dk,
                k_delta=k_delta,
            )
            return q, k, w

        if self.mlp_bottleneck > 0 and self.adapter_type == "direct_swiglu":
            ad_q = self.adapters[layer_idx]
            qw_out = ad_q(x_q.detach())
            q_dim = int(self.cfg.total_query_heads * self.cfg.key_dim)
            q_delta = qw_out[:, :q_dim]
            w_delta = qw_out[:, q_dim:]
            k_delta = None
            if self.separate_qk_mlp and (not self.q_only_mlp) and len(self.k_adapters) > 0:
                k_delta = self.k_adapters[layer_idx](x_k.detach())
            if same_x:
                q, k, w = mod.project_tokens(
                    x_q,
                    positions,
                    cu_seqlens=cu_seqlens,
                    pose_generator=pose_generator,
                    detach_input=True,
                    q_delta=q_delta,
                    k_delta=k_delta,
                    w_delta=w_delta,
                )
            else:
                q, k, w = _sync_pair(x_q, x_k, True, True, q_delta=q_delta, w_delta=w_delta, k_delta=k_delta)
        elif self.mlp_bottleneck > 0:
            ad_q = self.adapters[layer_idx]
            if self.q_only_mlp:
                q, k, w = _sync_pair(ad_q(x_q), x_k, False, True)
            elif self.separate_qk_mlp:
                ad_k = self.k_adapters[layer_idx]
                q, k, w = _sync_pair(ad_q(x_q), ad_k(x_k), False, False)
            elif same_x:
                x_e = ad_q(x_q)
                q, k, w = mod.project_tokens(
                    x_e, positions, cu_seqlens=cu_seqlens, pose_generator=pose_generator, detach_input=False
                )
            else:
                q, k, w = _sync_pair(ad_q(x_q), ad_q(x_k), False, False)
        else:
            if same_x:
                q, k, w = mod.project_tokens(
                    x_q, positions, cu_seqlens=cu_seqlens, pose_generator=pose_generator
                )
            else:
                q, k, w = _sync_pair(x_q, x_k, True, True)
        if self.k_quant_mode != "none":
            k = self.k_quantizers[layer_idx](k)
        return q, k, w


@dataclass
class V2StudentSlot:
    name: str
    spec: Dict[str, object]
    wrapper: BalancingStudentWrapper
    optimizer: torch.optim.Optimizer
    base_lr: float
    warmup_steps: int
    input_shift: int
    r_head_dropout_start: float
    r_head_dropout_anneal: bool
    lse_tau_start: float
    lse_tau_anneal_frac: float
    lfb_gamma: float
    lfb_anneal_start_frac: float
    ortho_weight: float
    out_dir: Path
    gumbel_sigma_start: float = 0.0
    w_balance_weight: float = 0.0
    teacher_pow: float = 1.0
    relu_neg_slope_start: float = 0.0
    relu_anneal_frac: float = 0.4
    ortho_anneal_frac: float = 0.0
    # Principled opt-in anti-collapse recipe fields (all 0.0 / 0 by default -> zero change for existing suites)
    w_balance_reg: float = 0.0
    head_decorr_reg: float = 0.0
    head_decorr_anneal_frac: float = 0.0
    relu_dead_reg: float = 0.0
    contrib_balance_reg: float = 0.0
    contrib_balance_mode: str = "kl"
    head_dropout: float = 0.0
    head_dropout_anneal_frac: float = 0.70
    relu_leaky_steps: int = 0
    relu_leaky_slope: float = 0.05
    pose_generator: Optional[torch.Generator] = None
    current_lse_tau: float = 1.0
    current_rdrop: float = 0.0
    current_lfb_scale: float = 1.0
    current_gumbel_sigma: float = 0.0
    current_relu_neg_slope: float = 0.0
    current_ortho_weight: float = 0.0
    current_head_decorr_reg: float = 0.0
    lfb_bias: Optional[Tensor] = None       # [num_layers, G, R] fp32 (non-learned!)
    share_sum_gpu: Optional[Tensor] = None  # [num_layers, G, R] fp64
    share_cnt_gpu: Optional[Tensor] = None  # [num_layers] fp64
    batch_loss_gpu: Optional[Tensor] = None
    ortho_loss_gpu: Optional[Tensor] = None
    w_balance_loss_gpu: Optional[Tensor] = None
    decorr_loss_gpu: Optional[Tensor] = None
    last_head_health: Optional[Dict[str, object]] = None
    kl_weighting: str = "unweighted"
    ema: Optional[TokenEMA] = None
    train_kl_hist: Deque[float] = field(default_factory=lambda: deque(maxlen=20))
    last_grad_norm: float = 0.0


def compute_w_balance_kl_loss(
    wp: Tensor,
    *,
    activation: str = "lse",
    eps: float = 1e-6,
    relu_smooth_delta: float = 1e-3,
) -> Tensor:
    """Smooth KL(uniform || p) head-weight balance regularizer (zero inference overhead).

    Computes normalized head importance `p_r = mean_tokens(imp_r) / (sum_j mean_tokens(imp_j) + 1e-8)`
    and returns `KL(uniform || p) = -mean_r(log(p_r * R)) >= 0`:
      - For `activation == 'relu'`, uses smooth positive magnitude `0.5 * (w + sqrt(w^2 + delta^2))`
        so negative or near-zero ReLU head weights get a strong, finite restoring gradient back > 0.
      - For `lse` / `mix_lse` / `max`, uses smooth `|w| = sqrt(w^2 + eps^2)` so no single head
        dominates the logit scale.
    Accepts `wp` with head dimension last (`[N, G, R]`, `[G, R]`, or `[R]`).
    """
    r_dim = int(wp.shape[-1])
    w_f = wp.float()
    if r_dim <= 1:
        return w_f.sum() * 0.0
    act_l = str(activation).lower()
    if act_l in ("reglu", "leaky_reglu"):
        w_f = w_f[..., 0::2]
        r_dim = int(w_f.shape[-1])
        if r_dim <= 1:
            return w_f.sum() * 0.0
    if act_l in ("relu", "sqrelu"):
        delta = float(relu_smooth_delta)
        w_imp = 0.5 * (w_f + torch.sqrt(w_f * w_f + delta * delta))
    else:
        e = float(eps)
        w_imp = torch.sqrt(w_f * w_f + e * e)
    if w_imp.ndim >= 3:
        reduce_dims = tuple(range(w_imp.ndim - 2))
        w_mean = w_imp.mean(dim=reduce_dims)
    else:
        w_mean = w_imp
    p = w_mean / (w_mean.sum(dim=-1, keepdim=True) + 1e-8)
    kl = -torch.log((p * float(r_dim)).clamp_min(1e-8)).mean()
    return kl


def compute_head_decorr_loss(
    qp: Tensor,
    *,
    max_tokens: int = 512,
    eps: float = 1e-6,
) -> Tensor:
    """Cosine-similarity decorrelation penalty `mean_{r != s} cos(q_r, q_s)^2` across R query heads.

    Accepts `qp` of shape `[N, G, R, D]`, `[G, R, D]`, or `[R, D]` (zero inference overhead).
    """
    r_dim = int(qp.shape[-2])
    if r_dim <= 1:
        return qp.float().sum() * 0.0
    if qp.ndim == 4 and int(qp.shape[0]) > int(max_tokens):
        stride = max(1, int(qp.shape[0]) // int(max_tokens))
        q_sub = qp[::stride].float()
    else:
        q_sub = qp.float()
    q_hat = F.normalize(q_sub, dim=-1, eps=float(eps))
    gram = torch.matmul(q_hat, q_hat.transpose(-1, -2))
    eye = torch.eye(r_dim, device=qp.device, dtype=torch.float32)
    off = gram * (1.0 - eye)
    return (off * off).sum(dim=(-1, -2)).mean() / float(r_dim * (r_dim - 1))


def compute_relu_dead_reg_loss(
    qp: Tensor,
    kp: Tensor,
    *,
    target_pos_rate: float = 0.15,
    max_tokens: int = 128,
) -> Tensor:
    """Anti-dead-ReLU hinge regularizer on strided `q · k` pre-activations (zero inference overhead).

    Penalizes any `(g, r)` ReLU head whose smooth positive-activation rate `mean(sigmoid(q_r · k))`
    falls below `target_pos_rate`, while contributing exact zero once healthy (`>= target_pos_rate`).
    """
    n_tok = int(qp.shape[0])
    if n_tok <= 0:
        return qp.float().sum() * 0.0
    stride = max(1, n_tok // int(max_tokens))
    q_sub = qp[::stride].float()  # [M, G, R, D]
    k_sub = kp[::stride].float()  # [M, G, D] or [M, D]
    q_gr = q_sub.permute(1, 2, 0, 3)  # [G, R, M, D]
    if k_sub.ndim == 3:
        k_g = k_sub.permute(1, 0, 2).unsqueeze(1)  # [G, 1, M, D]
    else:
        k_g = k_sub.unsqueeze(0).unsqueeze(1)  # [1, 1, M, D]
    dots = torch.matmul(q_gr, k_g.transpose(-1, -2))  # [G, R, M, M]
    pos_rate = torch.sigmoid(dots).mean(dim=(-1, -2))  # [G, R]
    return F.relu(float(target_pos_rate) - pos_rate).square().mean()


def compute_head_contrib_balance_loss(
    qp: Tensor,
    kp: Tensor,
    wp: Tensor,
    *,
    mode: str = "kl",
    max_tokens: int = 128,
    softplus_beta: float = 2.0,
    eps: float = 1e-6,
) -> Tensor:
    """Single-term contribution-sum head balance regularizer (zero inference overhead).

    Measures each head's smooth expected positive score contribution across strided `(q, k)` pairs:
        c_{g,r} = mean_{q,k}[ w_pos_{q,g,r} * softplus(beta * (q_{q,g,r} · k_{k,g})) / beta ]
    Forward attention stays 100% hard ReLU; `softplus` gives dead heads (`q · k < 0`) a smooth
    restoring gradient without distorting active heads.

    Normalizes `p_{g,r} = (c_{g,r} + eps) / sum_j (c_{g,j} + eps)` and penalizes non-uniformity:
      - `mode == "kl"`: `KL(Uniform || p) = -mean(log(p * R)) >= 0`
      - `mode == "l2"`: `mean_g(R * sum_r p_{g,r}^2 - 1) = CV^2 >= 0` (gentle MoE-style)
    """
    n_tok = int(qp.shape[0])
    r_dim = int(qp.shape[2])
    if n_tok <= 0 or r_dim <= 1:
        return qp.float().sum() * 0.0
    stride = max(1, n_tok // int(max_tokens))
    q_sub = qp[::stride].float()  # [M, G, R, D]
    k_sub = kp[::stride].float()  # [M, G, D] or [M, D]
    w_sub = wp[::stride].float()  # [M, G, R]
    q_gr = q_sub.permute(1, 2, 0, 3)  # [G, R, M, D]
    if k_sub.ndim == 3:
        k_g = k_sub.permute(1, 0, 2).unsqueeze(1)  # [G, 1, M, D]
    else:
        k_g = k_sub.unsqueeze(0).unsqueeze(1)  # [1, 1, M, D]
    dots = torch.matmul(q_gr, k_g.transpose(-1, -2))  # [G, R, M, M]
    act = F.softplus(dots, beta=float(softplus_beta))  # smooth >= 0, ~= ReLU(dots) for dots > 0
    w_pos = 0.5 * (w_sub + torch.sqrt(w_sub * w_sub + 1e-6))  # [M, G, R] > 0
    w_gr = w_pos.permute(1, 2, 0).unsqueeze(-1)  # [G, R, M, 1]
    contrib = (w_gr * act).mean(dim=(-1, -2))  # [G, R]
    c_safe = contrib + float(eps)
    p = c_safe / c_safe.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    m_l = str(mode).strip().lower()
    if m_l == "l2":
        return (float(r_dim) * (p * p).sum(dim=-1) - 1.0).mean()
    if m_l == "kl":
        return -torch.log((p * float(r_dim)).clamp_min(1e-8)).mean()
    raise ValueError(f"Unsupported contrib_balance_mode={mode!r}; expected 'kl' or 'l2'")


def compute_relu_leaky_slope(
    step: int,
    total_steps: int,
    *,
    relu_leaky_steps: int = 0,
    relu_leaky_slope: float = 0.05,
    relu_neg_slope_start: float = 0.0,
    relu_anneal_frac: float = 0.4,
    training: bool = True,
) -> float:
    """Compute ReLU leaky-warmup negative slope.

    Returns exact `0.0` (standard ReLU) during eval (`training=False`) and for all
    `step >= relu_leaky_steps` when `relu_leaky_steps > 0`. Falls back to legacy
    `relu_neg_slope_start` / `relu_anneal_frac` when `relu_leaky_steps == 0`.
    """
    if not training:
        return 0.0
    if int(relu_leaky_steps) > 0:
        if int(step) >= int(relu_leaky_steps):
            return 0.0
        prog = float(max(int(step), 0)) / float(int(relu_leaky_steps))
        return float(relu_leaky_slope) * 0.5 * (1.0 + math.cos(math.pi * prog))
    if float(relu_neg_slope_start) > 0.0:
        frac = float(max(int(step) - 1, 0)) / float(max(1, int(total_steps) - 1))
        if frac < float(relu_anneal_frac):
            p_r = frac / max(float(relu_anneal_frac), 1e-6)
            return float(relu_neg_slope_start) * 0.5 * (1.0 + math.cos(math.pi * p_r))
    return 0.0


def apply_relu_activation(dots: Tensor, slope: float) -> Tensor:
    """Apply standard ReLU when `slope <= 0.0`, or LeakyReLU(`slope`) during warmup."""
    if float(slope) > 0.0:
        return F.leaky_relu(dots, negative_slope=float(slope))
    return F.relu(dots)


def compute_head_dropout_prob(
    step: int,
    total_steps: int,
    *,
    head_dropout: float = 0.0,
    head_dropout_anneal_frac: float = 0.70,
    r_head_dropout: float = 0.0,
    r_head_dropout_anneal: bool = False,
    training: bool = True,
) -> float:
    """Compute effective per-step head-dropout probability (exact 0.0 during eval)."""
    if not training:
        return 0.0
    frac = float(max(int(step) - 1, 0)) / float(max(1, int(total_steps) - 1))
    if float(head_dropout) > 0.0:
        if float(head_dropout_anneal_frac) > 0.0:
            if frac >= float(head_dropout_anneal_frac):
                return 0.0
            p = frac / max(float(head_dropout_anneal_frac), 1e-6)
            return float(head_dropout) * 0.5 * (1.0 + math.cos(math.pi * p))
        return float(head_dropout)
    if float(r_head_dropout) > 0.0:
        if r_head_dropout_anneal and frac > 0.70:
            p_d = (frac - 0.70) / 0.30
            return float(r_head_dropout) * 0.5 * (1.0 + math.cos(math.pi * p_d))
        return float(r_head_dropout)
    return 0.0


def apply_head_dropout(
    w: Tensor,
    drop_prob: float,
    *,
    training: bool,
    activation: str = "lse",
    r_dim: int = 1,
    generator: Optional[torch.Generator] = None,
) -> Tuple[Tensor, Optional[Tensor]]:
    """Training-only R-head dropout with exact eval identity and unbiased ReLU/ReGLU rescaling.

    - In eval mode (`training=False`) or `drop_prob <= 0.0` or `R <= 1`: returns `(w, None)` unchanged.
    - In train mode: guarantees >= 1 head (or bilinear pair for `reglu`) kept per slice along `r_dim`.
      * For `relu` / `leaky_relu` / `sqrelu` (additive sum over heads): masks dropped weights to 0 and
        rescales kept weights by `R / keep_cnt` so expected score magnitude stays unbiased.
      * For `reglu` / `leaky_reglu`: drops `(2p, 2p+1)` pairs together with unbiased `P / keep_pairs` scale.
      * For `lse` / `mix_lse` / `max`: returns `(w, keep_u8)` without rescaling `w` (temperature
        multiplier inside `logsumexp`), letting `keep_u8` mask dropped heads to `-1e9`.
    """
    ndim = w.ndim
    dim = r_dim if r_dim >= 0 else ndim + r_dim
    r_size = int(w.shape[dim])
    if (not training) or float(drop_prob) <= 0.0 or r_size <= 1:
        return w, None
    act_l = str(activation).lower()
    if act_l in ("reglu", "leaky_reglu") and r_size >= 2 and (r_size % 2 == 0):
        p_shape = list(w.shape)
        p_shape[dim] = r_size // 2
        if p_shape[dim] <= 1:
            return w, None
        rnd_p = torch.rand(p_shape, device=w.device, generator=generator)
        keep_p = rnd_p >= float(drop_prob)
        force_p = rnd_p.argmax(dim=dim, keepdim=True)
        keep_p = keep_p.scatter(dim, force_p, True)
        keep = keep_p.repeat_interleave(2, dim=dim)
        keep_u8 = keep.to(torch.uint8).contiguous()
        keep_f = keep.to(w.dtype)
        keep_cnt = keep_f.sum(dim=dim, keepdim=True).clamp_min(2.0)
        w_out = (w * keep_f * (float(r_size) / keep_cnt)).contiguous()
        return w_out, keep_u8
    rnd = torch.rand(w.shape, device=w.device, generator=generator)
    keep = rnd >= float(drop_prob)
    force_idx = rnd.argmax(dim=dim, keepdim=True)
    keep = keep.scatter(dim, force_idx, True)
    keep_u8 = keep.to(torch.uint8).contiguous()
    if act_l in ("relu", "leaky_relu", "sqrelu"):
        keep_f = keep.to(w.dtype)
        keep_cnt = keep_f.sum(dim=dim, keepdim=True).clamp_min(1.0)
        w_out = (w * keep_f * (float(r_size) / keep_cnt)).contiguous()
        return w_out, keep_u8
    return w, keep_u8


def evaluate_head_health(
    share_lgr: Tensor,
    *,
    student_name: str = "",
    step: int = 0,
    is_eval: bool = False,
    min_step: int = 40,
    eff_h_ratio_threshold: float = 0.60,
    dead_share_factor: float = 0.25,
) -> Dict[str, object]:
    """Compute `effH`, `deadH`, min/max share, and `[RECIPE_GUARD_WARN]` status.

    Triggers `recipe_guard_warn=True` whenever `(is_eval or step >= min_step)` and `R >= 2`
    and `effH < eff_h_ratio_threshold * R` (default `0.60 * R`).
    `deadH` counts heads whose share falls below `dead_share_factor / R` (default `0.25 / R`).
    """
    sh = share_lgr.detach().float()
    r_heads = int(sh.shape[-1])
    row_sums = sh.sum(dim=-1, keepdim=True)
    if float(row_sums.max().item()) <= 0.0:
        uniform_val = 1.0 / float(max(r_heads, 1))
        return {
            "eff_h": float(r_heads),
            "dead_h": 0,
            "dead_h_mean": 0.0,
            "min_share": round(uniform_val, 5),
            "max_share": round(uniform_val, 5),
            "r_heads": r_heads,
            "eff_h_threshold": round(float(eff_h_ratio_threshold) * float(r_heads), 4),
            "recipe_guard_warn": False,
            "warn_msg": "",
        }
    p = sh / row_sums.clamp_min(1e-12)
    ent = -(p.clamp_min(1e-12) * torch.log(p.clamp_min(1e-12))).sum(dim=-1)
    eff_h = float(torch.exp(ent).mean().item())
    dead_thresh = float(dead_share_factor) / float(max(r_heads, 1))
    dead_h_mean = float((p < dead_thresh).float().sum(dim=-1).mean().item())
    dead_h = int(round(dead_h_mean))
    if p.ndim > 1:
        mean_share = p.mean(dim=tuple(range(p.ndim - 1)))
    else:
        mean_share = p
    min_share = float(mean_share.min().item())
    max_share = float(mean_share.max().item())
    threshold = float(eff_h_ratio_threshold) * float(r_heads)
    guard_active = (r_heads >= 2) and (bool(is_eval) or int(step) >= int(min_step))
    recipe_guard_warn = bool(guard_active and (eff_h < threshold))
    warn_msg = ""
    if recipe_guard_warn:
        phase = "eval " if is_eval else ""
        pct = int(round(float(eff_h_ratio_threshold) * 100.0))
        warn_msg = (
            f"[RECIPE_GUARD_WARN] {student_name}: {phase}step={step} "
            f"effH={eff_h:.2f}/{r_heads} (< {threshold:.2f}, {pct}% of R), "
            f"deadH={dead_h}/{r_heads} (share<{dead_thresh:.4f}), "
            f"min/max={min_share:.3f}/{max_share:.3f}"
        )
    return {
        "eff_h": round(eff_h, 4),
        "dead_h": dead_h,
        "dead_h_mean": round(dead_h_mean, 4),
        "min_share": round(min_share, 5),
        "max_share": round(max_share, 5),
        "r_heads": r_heads,
        "eff_h_threshold": round(threshold, 4),
        "recipe_guard_warn": recipe_guard_warn,
        "warn_msg": warn_msg,
    }


def compute_teacher_p_stripe(
    q_t: Tensor,
    k_t: Tensor,
    teacher_lse: Tensor,
    qs: int,
    qe: int,
    scale: float,
    klen: int,
) -> Tensor:
    h, n, td = q_t.shape
    g = k_t.shape[0]
    hg = h // g
    kl = min(n, int(klen))
    q_s = q_t[:, qs:qe, :].view(g, hg, qe - qs, td)
    k_s = k_t[:, :kl, :]
    logits = torch.bmm(
        q_s.reshape(g, hg * (qe - qs), td).to(torch.bfloat16),
        k_s.transpose(1, 2).to(torch.bfloat16),
    ).float().view(g, hg, qe - qs, kl) * float(scale)
    lse_s = teacher_lse[:, qs:qe].view(g, hg, qe - qs, 1)
    return torch.exp(logits - lse_s).mean(dim=1)


def build_v2_specs() -> List[Dict[str, object]]:
    return [
        # 1. Anchor control: R=2 D=128 mix_lse
        {
            "name": "ctrl_r2_d128_mixlse",
            "key_dim": 128, "rope_dim": 64, "heads_per_group": 2,
            "activation": "mix_lse", "w_bias_init": 128 ** -0.5,
            "lr": 3e-3,
        },
        # 2. R=8 D=128 combining v7's two strongest single ingredients (smallinit + tau4)
        {
            "name": "r8_d128_lse_tau4_smallinit",
            "key_dim": 128, "rope_dim": 64, "heads_per_group": 8,
            "activation": "lse", "w_bias_init": 0.01 * (128 ** -0.5), "w_proj_init_std": 1e-3,
            "lr": 3e-3, "lse_tau_start": 4.0, "lse_tau_anneal_frac": 0.4,
        },
        # 3. R=8 D=128 ceiling with DeepSeek-V3 Loss-Free Balancing + tau4 + Head-Ortho
        {
            "name": "r8_d128_lse_lfb_tau4_ortho",
            "key_dim": 128, "rope_dim": 64, "heads_per_group": 8,
            "activation": "lse", "w_bias_init": 0.01 * (128 ** -0.5), "w_proj_init_std": 1e-3,
            "lr": 3e-3, "lse_tau_start": 4.0, "lse_tau_anneal_frac": 0.4,
            "lfb_gamma": 0.06, "ortho_weight": 0.02,
        },
        # 4. R=16 D=128 ceiling (memory-bound max R at D=128!)
        {
            "name": "r16_d128_lse_lfb_tau4_ortho",
            "key_dim": 128, "rope_dim": 64, "heads_per_group": 16,
            "activation": "lse", "w_bias_init": 0.01 * (128 ** -0.5), "w_proj_init_std": 1e-3,
            "lr": 3e-3, "lse_tau_start": 4.0, "lse_tau_anneal_frac": 0.4,
            "lfb_gamma": 0.06, "ortho_weight": 0.02,
        },
        # 5. R=8 D=64 clean baseline (no br, smallinit only)
        {
            "name": "r8_d64_lse_baseline",
            "key_dim": 64, "rope_dim": 32, "heads_per_group": 8,
            "activation": "lse", "w_bias_init": 0.01 * (64 ** -0.5), "w_proj_init_std": 1e-3,
            "lr": 3e-3,
        },
        # 6. R=8 D=64 with cosine-annealed R-head dropout (0.20 -> 0)
        {
            "name": "r8_d64_lse_rdrop_anneal",
            "key_dim": 64, "rope_dim": 32, "heads_per_group": 8,
            "activation": "lse", "w_bias_init": 0.01 * (64 ** -0.5), "w_proj_init_std": 1e-3,
            "lr": 3e-3, "r_head_dropout": 0.20, "r_head_dropout_anneal": True,
        },
        # 7. R=8 D=64 with DeepSeek-V3 Loss-Free Dynamic Bias Balancing + tau4
        {
            "name": "r8_d64_lse_lfb_tau4",
            "key_dim": 64, "rope_dim": 32, "heads_per_group": 8,
            "activation": "lse", "w_bias_init": 0.01 * (64 ** -0.5), "w_proj_init_std": 1e-3,
            "lr": 3e-3, "lse_tau_start": 4.0, "lse_tau_anneal_frac": 0.4,
            "lfb_gamma": 0.06,
        },
        # 8. R=8 D=64 with Loss-Free Balancing + tau4 + Head-Orthogonality
        {
            "name": "r8_d64_lse_lfb_tau4_ortho",
            "key_dim": 64, "rope_dim": 32, "heads_per_group": 8,
            "activation": "lse", "w_bias_init": 0.01 * (64 ** -0.5), "w_proj_init_std": 1e-3,
            "lr": 3e-3, "lse_tau_start": 4.0, "lse_tau_anneal_frac": 0.4,
            "lfb_gamma": 0.06, "ortho_weight": 0.02,
        },
        # 9. R=16 D=64 rope=32 (2x smaller K-cache, still FP8 TC memory-bound!)
        {
            "name": "r16_d64_lse_lfb_tau4_ortho",
            "key_dim": 64, "rope_dim": 32, "heads_per_group": 16,
            "activation": "lse", "w_bias_init": 0.01 * (64 ** -0.5), "w_proj_init_std": 1e-3,
            "lr": 3e-3, "lse_tau_start": 4.0, "lse_tau_anneal_frac": 0.4,
            "lfb_gamma": 0.06, "ortho_weight": 0.02,
        },
        # 10. R=16 D=64 rope=16 (48 pure semantic content dims!)
        {
            "name": "r16_d64_rope16_lfb_tau4_ortho",
            "key_dim": 64, "rope_dim": 16, "heads_per_group": 16,
            "activation": "lse", "w_bias_init": 0.01 * (64 ** -0.5), "w_proj_init_std": 1e-3,
            "lr": 3e-3, "lse_tau_start": 4.0, "lse_tau_anneal_frac": 0.4,
            "lfb_gamma": 0.06, "ortho_weight": 0.02,
        },
        # 11. R=16 D=64 rope=16 + Lightweight nonlinear residual SiLU q/k MLP (zero extra K-cache bytes!)
        {
            "name": "r16_d64_mlpk_lfb_tau4_ortho",
            "key_dim": 64, "rope_dim": 16, "heads_per_group": 16,
            "activation": "lse", "w_bias_init": 0.01 * (64 ** -0.5), "w_proj_init_std": 1e-3,
            "lr": 3e-3, "lse_tau_start": 4.0, "lse_tau_anneal_frac": 0.4,
            "lfb_gamma": 0.06, "ortho_weight": 0.02, "mlp_bottleneck": 512,
        },
        # 12. L-4.0 + R=8 pure LSE + LFB + tau4 + Ortho (P4_5 + Track 1A fusion!)
        {
            "name": "l4_r8_d128_lse_lfb_tau4_ortho",
            "key_dim": 128, "rope_dim": 64, "heads_per_group": 8,
            "activation": "lse", "w_bias_init": 0.01 * (128 ** -0.5), "w_proj_init_std": 1e-3,
            "input_shift": 4,
            "lr": 3e-3, "lse_tau_start": 4.0, "lse_tau_anneal_frac": 0.4,
            "lfb_gamma": 0.06, "ortho_weight": 0.02,
        },
    ]


def build_d64_frontier_specs() -> List[Dict[str, object]]:
    """Track 1D: Can D=64 (2x smaller K-cache) match or beat R=2 D=128 via R=16/32,
    fixed nonlinear Q/K MLPs, and richer expert-balancing / training dynamics?"""
    return [
        # 1. Target to beat: R=2 D=128 mix_lse
        {
            "name": "ctrl_r2_d128_mixlse",
            "key_dim": 128, "rope_dim": 64, "heads_per_group": 2,
            "activation": "mix_lse", "w_bias_init": 128 ** -0.5,
            "lr": 3e-3,
        },
        # 2. Track 1A-v2 D=64 champion baseline
        {
            "name": "d64_r16_lfb_t4_ortho",
            "key_dim": 64, "rope_dim": 32, "heads_per_group": 16,
            "activation": "lse", "w_bias_init": 0.01 * (64 ** -0.5), "w_proj_init_std": 1e-3,
            "lr": 3e-3, "lse_tau_start": 4.0, "lse_tau_anneal_frac": 0.4,
            "lfb_gamma": 0.06, "ortho_weight": 0.02,
        },
        # 3. Scaling R=32 at D=64 (identical 2x smaller K-cache, 2x more Q subheads!)
        {
            "name": "d64_r32_lfb_t4_ortho",
            "key_dim": 64, "rope_dim": 32, "heads_per_group": 32,
            "activation": "lse", "w_bias_init": 0.01 * (64 ** -0.5), "w_proj_init_std": 1e-3,
            "lr": 3e-3, "lse_tau_start": 4.0, "lse_tau_anneal_frac": 0.4,
            "lfb_gamma": 0.06, "ortho_weight": 0.02,
        },
        # 4. Longer, hotter LSE temperature curriculum (tau: 8.0 -> 1.0 over 60%)
        {
            "name": "d64_r16_tau8_lfb_ortho",
            "key_dim": 64, "rope_dim": 32, "heads_per_group": 16,
            "activation": "lse", "w_bias_init": 0.01 * (64 ** -0.5), "w_proj_init_std": 1e-3,
            "lr": 3e-3, "lse_tau_start": 8.0, "lse_tau_anneal_frac": 0.6,
            "lfb_gamma": 0.06, "ortho_weight": 0.02,
        },
        # 5. Shazeer Noisy-MoE annealed Gumbel subhead exploration (sigma: 0.75 -> 0.0)
        {
            "name": "d64_r16_gumbel_lfb_ortho",
            "key_dim": 64, "rope_dim": 32, "heads_per_group": 16,
            "activation": "lse", "w_bias_init": 0.01 * (64 ** -0.5), "w_proj_init_std": 1e-3,
            "lr": 3e-3, "lse_tau_start": 4.0, "lse_tau_anneal_frac": 0.4,
            "lfb_gamma": 0.06, "ortho_weight": 0.02, "gumbel_sigma": 0.75,
        },
        # 6. Stronger LFB (0.12) + subhead gate balance penalty (w_bal=0.05) + ortho=0.04
        {
            "name": "d64_r16_lfb_strong_wbal",
            "key_dim": 64, "rope_dim": 32, "heads_per_group": 16,
            "activation": "lse", "w_bias_init": 0.01 * (64 ** -0.5), "w_proj_init_std": 1e-3,
            "lr": 3e-3, "lse_tau_start": 4.0, "lse_tau_anneal_frac": 0.4,
            "lfb_gamma": 0.12, "ortho_weight": 0.04, "w_balance_weight": 0.05,
        },
        # 7. FIXED shared nonlinear SiLU ResidualMLPAdapter (bottleneck=512, detach_input=False!)
        {
            "name": "d64_r16_mlp512_qk_lfb",
            "key_dim": 64, "rope_dim": 32, "heads_per_group": 16,
            "activation": "lse", "w_bias_init": 0.01 * (64 ** -0.5), "w_proj_init_std": 1e-3,
            "lr": 3e-3, "lse_tau_start": 4.0, "lse_tau_anneal_frac": 0.4,
            "lfb_gamma": 0.06, "ortho_weight": 0.02, "mlp_bottleneck": 512,
        },
        # 8. Separate nonlinear Q & K SiLU adapters (bottleneck=1024 each, zero extra K-cache!)
        {
            "name": "d64_r16_sep_mlp1024_lfb",
            "key_dim": 64, "rope_dim": 32, "heads_per_group": 16,
            "activation": "lse", "w_bias_init": 0.01 * (64 ** -0.5), "w_proj_init_std": 1e-3,
            "lr": 3e-3, "lse_tau_start": 4.0, "lse_tau_anneal_frac": 0.4,
            "lfb_gamma": 0.06, "ortho_weight": 0.02, "mlp_bottleneck": 1024, "separate_qk_mlp": True,
        },
        # 9. ALL-IN D=64 Super-Challenger: R=32 + Sep-1024 Q/K MLPs + tau8 + Gumbel + LFB + Ortho
        {
            "name": "d64_r32_sep1024_tau8_gumbel",
            "key_dim": 64, "rope_dim": 32, "heads_per_group": 32,
            "activation": "lse", "w_bias_init": 0.01 * (64 ** -0.5), "w_proj_init_std": 1e-3,
            "lr": 3e-3, "lse_tau_start": 8.0, "lse_tau_anneal_frac": 0.6,
            "lfb_gamma": 0.08, "ortho_weight": 0.02, "gumbel_sigma": 0.50,
            "mlp_bottleneck": 1024, "separate_qk_mlp": True,
        },
        # 10. Top-K Focused sharpened teacher (p^1.25 / Z in training; exact unsharpened eval!)
        {
            "name": "d64_r16_top_sharp125_lfb",
            "key_dim": 64, "rope_dim": 32, "heads_per_group": 16,
            "activation": "lse", "w_bias_init": 0.01 * (64 ** -0.5), "w_proj_init_std": 1e-3,
            "lr": 3e-3, "lse_tau_start": 4.0, "lse_tau_anneal_frac": 0.4,
            "lfb_gamma": 0.06, "ortho_weight": 0.02, "teacher_pow": 1.25,
        },
    ]


def build_d64_mlp_gold_specs() -> List[Dict[str, object]]:
    """Track 1D-v2 (7 students, <105 GB VRAM incl. 64K eval):
    Verifies held-out 16K/64K generalization of nonlinear Q/K MLPs at D=64 (R=2/16/32)
    vs R=2 D=128, PLUS tests <15us nonlinear query-only MLP on production P4_5 L-4.0!"""
    return [
        # 1. Target to beat: linear R=2 D=128 mix_lse
        {
            "name": "ctrl_r2_d128_mixlse",
            "key_dim": 128, "rope_dim": 64, "heads_per_group": 2,
            "activation": "mix_lse", "w_bias_init": 128 ** -0.5,
            "lr": 3e-3,
        },
        # 2. Best linear D=64 baseline (R=16, tau 8->1, LFB, ortho)
        {
            "name": "d64_r16_tau8_lfb_ortho",
            "key_dim": 64, "rope_dim": 32, "heads_per_group": 16,
            "activation": "lse", "w_bias_init": 0.01 * (64 ** -0.5), "w_proj_init_std": 1e-3,
            "lr": 3e-3, "lse_tau_start": 8.0, "lse_tau_anneal_frac": 0.6,
            "lfb_gamma": 0.06, "ortho_weight": 0.02,
        },
        # 3. Serving-fast R=2 D=64 + separate 512 nonlinear Q/K MLPs (2x smaller K-cache, 0 R-head overhead!)
        {
            "name": "d64_r2_sep_mlp512_mixlse",
            "key_dim": 64, "rope_dim": 32, "heads_per_group": 2,
            "activation": "mix_lse", "w_bias_init": 64 ** -0.5,
            "lr": 3e-3, "mlp_bottleneck": 512, "separate_qk_mlp": True,
        },
        # 4. Shared 512 nonlinear Q/K MLP + R=16 D=64 + tau 8->1 + LFB + ortho
        {
            "name": "d64_r16_mlp512_tau8_lfb",
            "key_dim": 64, "rope_dim": 32, "heads_per_group": 16,
            "activation": "lse", "w_bias_init": 0.01 * (64 ** -0.5), "w_proj_init_std": 1e-3,
            "lr": 3e-3, "lse_tau_start": 8.0, "lse_tau_anneal_frac": 0.6,
            "lfb_gamma": 0.06, "ortho_weight": 0.02, "mlp_bottleneck": 512,
        },
        # 5. Separate 512 nonlinear Q & K MLPs + R=16 D=64 + tau 8->1 + LFB + ortho
        {
            "name": "d64_r16_sep_mlp512_tau8_lfb",
            "key_dim": 64, "rope_dim": 32, "heads_per_group": 16,
            "activation": "lse", "w_bias_init": 0.01 * (64 ** -0.5), "w_proj_init_std": 1e-3,
            "lr": 3e-3, "lse_tau_start": 8.0, "lse_tau_anneal_frac": 0.6,
            "lfb_gamma": 0.06, "ortho_weight": 0.02, "mlp_bottleneck": 512, "separate_qk_mlp": True,
        },
        # 6. Super-challenger R=32 D=64 + Separate 512 Q/K MLPs + tau 8->1 + LFB + ortho
        {
            "name": "d64_r32_sep_mlp512_tau8_lfb",
            "key_dim": 64, "rope_dim": 32, "heads_per_group": 32,
            "activation": "lse", "w_bias_init": 0.01 * (64 ** -0.5), "w_proj_init_std": 1e-3,
            "lr": 3e-3, "lse_tau_start": 8.0, "lse_tau_anneal_frac": 0.6,
            "lfb_gamma": 0.06, "ortho_weight": 0.02, "mlp_bottleneck": 512, "separate_qk_mlp": True,
        },
        # 7. Production P4_5 L-4.0 game-changer: R=2 D=128 + <15us nonlinear query-only MLP (1024)
        {
            "name": "l4_r2_d128_qmlp1024_mixlse",
            "key_dim": 128, "rope_dim": 64, "heads_per_group": 2,
            "activation": "mix_lse", "w_bias_init": 128 ** -0.5,
            "input_shift": 4, "lr": 3e-3, "mlp_bottleneck": 1024, "q_only_mlp": True,
        },
    ]


def build_d64_breakthrough_l4_specs() -> List[Dict[str, object]]:
    """Track 1E (5 students, <98 GB VRAM incl. 64K eval, ~60m):
    (A) Push D=64 (2x smaller K-cache) to strictly BEAT linear R=2 D=128 (0.1938 / 0.2194)
        by dropping late-stage ortho drag + scaling sep Q/K MLP (1024/1536) at R=16/32;
    (B) Fuse L-4.0 (P4_5 production) + <15us query-only MLP (1024/2048) + R=16 LFB!"""
    return [
        # 1. D=64 R=32 + Separate 1024 Q/K MLPs + tau 8->1 + LFB (no ortho drag!)
        {
            "name": "d64_r32_sep1024_tau8_lfb",
            "key_dim": 64, "rope_dim": 32, "heads_per_group": 32,
            "activation": "lse", "w_bias_init": 0.01 * (64 ** -0.5), "w_proj_init_std": 1e-3,
            "lr": 3e-3, "lse_tau_start": 8.0, "lse_tau_anneal_frac": 0.6,
            "lfb_gamma": 0.06, "ortho_weight": 0.0, "mlp_bottleneck": 1024, "separate_qk_mlp": True,
        },
        # 2. D=64 R=32 + Separate 1536 Q/K MLPs + tau 8->1 + LFB (MLP width scaling test!)
        {
            "name": "d64_r32_sep1536_tau8_lfb",
            "key_dim": 64, "rope_dim": 32, "heads_per_group": 32,
            "activation": "lse", "w_bias_init": 0.01 * (64 ** -0.5), "w_proj_init_std": 1e-3,
            "lr": 3e-3, "lse_tau_start": 8.0, "lse_tau_anneal_frac": 0.6,
            "lfb_gamma": 0.06, "ortho_weight": 0.0, "mlp_bottleneck": 1536, "separate_qk_mlp": True,
        },
        # 3. D=64 R=16 + Separate 1024 Q/K MLPs + tau 8->1 + LFB (R=16 vs R=32 ablation at 1024!)
        {
            "name": "d64_r16_sep1024_tau8_lfb",
            "key_dim": 64, "rope_dim": 32, "heads_per_group": 16,
            "activation": "lse", "w_bias_init": 0.01 * (64 ** -0.5), "w_proj_init_std": 1e-3,
            "lr": 3e-3, "lse_tau_start": 8.0, "lse_tau_anneal_frac": 0.6,
            "lfb_gamma": 0.06, "ortho_weight": 0.0, "mlp_bottleneck": 1024, "separate_qk_mlp": True,
        },
        # 4. Production P4_5 L-4.0 Fusion: R=16 D=128 + query-only MLP (1024) + tau 8->1 + LFB
        {
            "name": "l4_r16_d128_qmlp1024_tau8_lfb",
            "key_dim": 128, "rope_dim": 64, "heads_per_group": 16,
            "activation": "lse", "w_bias_init": 0.01 * (128 ** -0.5), "w_proj_init_std": 1e-3,
            "input_shift": 4, "lr": 3e-3, "lse_tau_start": 8.0, "lse_tau_anneal_frac": 0.6,
            "lfb_gamma": 0.06, "ortho_weight": 0.0, "mlp_bottleneck": 1024, "q_only_mlp": True,
        },
        # 5. Drop-in serving-fast P4_5 L-4.0: R=2 D=128 + query-only MLP (2048) + mix_lse
        {
            "name": "l4_r2_d128_qmlp2048_mixlse",
            "key_dim": 128, "rope_dim": 64, "heads_per_group": 2,
            "activation": "mix_lse", "w_bias_init": 128 ** -0.5,
            "input_shift": 4, "lr": 3e-3, "mlp_bottleneck": 2048, "q_only_mlp": True,
        },
    ]


def build_d64_fast_deploy_specs() -> List[Dict[str, object]]:
    """Track 1F (5 students, ~60m on 4xH200): SFU-free D=64 relu/max + P4_5 L-4.0 D=64 q_only_mlp!
    Eliminates LSE exp/log SFU tax (~0.9ms/step) AND fuses 2x smaller D=64 K-cache with P4_5 overlap."""
    return [
        # 1. SFU-free D=64 R=16 ReLU + sep 1024 Q/K MLPs (1.67ms in W7 qloop!)
        {
            "name": "d64_r16_relu_sep1024",
            "key_dim": 64, "rope_dim": 32, "heads_per_group": 16,
            "activation": "relu", "w_bias_init": 64 ** -0.5,
            "lr": 3e-3, "mlp_bottleneck": 1024, "separate_qk_mlp": True,
        },
        # 2. SFU-free D=64 R=32 ReLU + sep 1024 Q/K MLPs (~2.17ms in W7 qloop, faster than R=8 lse!)
        {
            "name": "d64_r32_relu_sep1024",
            "key_dim": 64, "rope_dim": 32, "heads_per_group": 32,
            "activation": "relu", "w_bias_init": 64 ** -0.5,
            "lr": 3e-3, "mlp_bottleneck": 1024, "separate_qk_mlp": True,
        },
        # 3. SFU-free D=64 R=16 hard-max + sep 1024 Q/K MLPs + LFB (1.67ms in W7 qloop!)
        {
            "name": "d64_r16_max_sep1024_lfb",
            "key_dim": 64, "rope_dim": 32, "heads_per_group": 16,
            "activation": "max", "w_bias_init": 0.01 * (64 ** -0.5), "w_proj_init_std": 1e-3,
            "lr": 3e-3, "lfb_gamma": 0.06, "mlp_bottleneck": 1024, "separate_qk_mlp": True,
        },
        # 4. Holy Grail P4_5 L-4.0: D=64 R=16 ReLU + q_only_mlp 1024 (ZERO K-MLP, ZERO SFU, 2x K-cache!)
        {
            "name": "l4_d64_r16_relu_qmlp1024",
            "key_dim": 64, "rope_dim": 32, "heads_per_group": 16,
            "activation": "relu", "w_bias_init": 64 ** -0.5,
            "input_shift": 4, "lr": 3e-3, "mlp_bottleneck": 1024, "q_only_mlp": True,
        },
        # 5. Direct P4_5 L-4.0 D=64 R=16 LSE control + q_only_mlp 1024 + tau8 + LFB
        {
            "name": "l4_d64_r16_lse_qmlp1024_tau8_lfb",
            "key_dim": 64, "rope_dim": 32, "heads_per_group": 16,
            "activation": "lse", "w_bias_init": 0.01 * (64 ** -0.5), "w_proj_init_std": 1e-3,
            "input_shift": 4, "lr": 3e-3, "lse_tau_start": 8.0, "lse_tau_anneal_frac": 0.6,
            "lfb_gamma": 0.06, "mlp_bottleneck": 1024, "q_only_mlp": True,
        },
    ]


def build_d64_narrow_r_l4_specs() -> List[Dict[str, object]]:
    """Track 1G (5 students, ~45m on 4xH200): Narrow-R (R=2/4) L-4.0 D=64 Indexer Sweep!
    Fits Q=4 * R<=4 <= 16 inside ONE W7 balanced FP8 WGMMA tile (no Q-loop!), cuts K-cache HBM
    traffic by 2x (64B/tok vs 128B/tok), and tests SFU-free ReLU vs LSE with q_only_mlp/sep_mlp."""
    return [
        # 1. Fastest possible W7 kernel: L-4.0 D=64 R=2 ReLU + q_only_mlp 1024 (zero SFU, 0.5x K bytes)
        {
            "name": "l4_d64_r2_relu_qmlp1024",
            "key_dim": 64, "rope_dim": 32, "heads_per_group": 2,
            "activation": "relu", "w_bias_init": 64 ** -0.5,
            "input_shift": 4, "lr": 3e-3, "mlp_bottleneck": 1024, "q_only_mlp": True,
        },
        # 2. Sweet-spot single-tile W7: L-4.0 D=64 R=4 ReLU + q_only_mlp 1024 (4*64=256 Q dims, Q*R=16!)
        {
            "name": "l4_d64_r4_relu_qmlp1024",
            "key_dim": 64, "rope_dim": 32, "heads_per_group": 4,
            "activation": "relu", "w_bias_init": 64 ** -0.5,
            "input_shift": 4, "lr": 3e-3, "mlp_bottleneck": 1024, "q_only_mlp": True,
        },
        # 3. Expressivity boost: L-4.0 D=64 R=4 ReLU + separate Q & K 1024 MLPs (same 0.5x K-cache!)
        {
            "name": "l4_d64_r4_relu_sep1024",
            "key_dim": 64, "rope_dim": 32, "heads_per_group": 4,
            "activation": "relu", "w_bias_init": 64 ** -0.5,
            "input_shift": 4, "lr": 3e-3, "mlp_bottleneck": 1024, "separate_qk_mlp": True,
        },
        # 4. Drop-in narrow-R mix_lse: L-4.0 D=64 R=2 mix_lse + q_only_mlp 1024 (1.999ms @ c32 128K!)
        {
            "name": "l4_d64_r2_mixlse_qmlp1024",
            "key_dim": 64, "rope_dim": 32, "heads_per_group": 2,
            "activation": "mix_lse", "w_bias_init": 64 ** -0.5,
            "input_shift": 4, "lr": 3e-3, "mlp_bottleneck": 1024, "q_only_mlp": True,
        },
        # 5. LSE quality ceiling at R=4: L-4.0 D=64 R=4 LSE + q_only_mlp 1024 + tau 8->1 + LFB
        {
            "name": "l4_d64_r4_lse_qmlp1024_tau8_lfb",
            "key_dim": 64, "rope_dim": 32, "heads_per_group": 4,
            "activation": "lse", "w_bias_init": 0.01 * (64 ** -0.5), "w_proj_init_std": 1e-3,
            "input_shift": 4, "lr": 3e-3, "lse_tau_start": 8.0, "lse_tau_anneal_frac": 0.6,
            "lfb_gamma": 0.06, "mlp_bottleneck": 1024, "q_only_mlp": True,
        },
    ]


def build_wave6_recipe_lowcost_128k_specs() -> List[Dict[str, object]]:
    """Wave 6 Recipe Lab #2 (6 matched D=64 R=16 ReLU students, <=0.08ms projection budget!):
    Directly attacks the 3 gaps found in earlier sweeps:
      1. Zero-adapter pure linear baseline vs sep1024 (+0.50..+0.66ms BF16 tax);
      2. 128K extrapolation cliff (64K 0.283 -> 128K 0.616) via PoSE(128K) + rope_dim=16;
      3. ReLU head under-utilization (effH 6/16) via soft-to-hard LeakyReLU(0.15->0) + early ortho;
      4. Ultra-light foldable PreNorm-SwiGLU 256 (~87MB BF16, 6x smaller than sep1024);
      5. best hiding setting shift=1 (L-1.0, saturates hiding & beats shift=4 ar7) linear + qswiglu256."""
    return [
        # 1. Pure linear shift=0 control (0 MB extra, 0.00 ms extra, rope_dim=32)
        {
            "name": "s0_d64_r16_relu_linear",
            "key_dim": 64, "rope_dim": 32, "heads_per_group": 16,
            "activation": "relu", "w_bias_init": 64 ** -0.5,
            "lr": 3e-3,
        },
        # 2. Pure linear shift=0 + PoSE(128K) + rope_dim=16 (0.00 ms extra!)
        {
            "name": "s0_d64_r16_relu_lin_pose128k_r16",
            "key_dim": 64, "rope_dim": 16, "heads_per_group": 16,
            "activation": "relu", "w_bias_init": 64 ** -0.5,
            "lr": 3e-3, "pose_target_len": 131072, "pose_prob": 0.5,
        },
        # 3. Pure linear shift=0 + PoSE(128K) + rope_dim=16 + Soft-to-Hard ReLU (0.15->0) + early ortho
        {
            "name": "s0_d64_r16_relu_lin_lrelu_pose128k",
            "key_dim": 64, "rope_dim": 16, "heads_per_group": 16,
            "activation": "relu", "w_bias_init": 64 ** -0.5,
            "lr": 3e-3, "pose_target_len": 131072, "pose_prob": 0.5,
            "relu_neg_slope_start": 0.15, "relu_anneal_frac": 0.40,
            "ortho_weight": 0.02, "ortho_anneal_frac": 0.50,
        },
        # 4. Ultra-light Shared PreNorm-SwiGLU 256 (~87MB BF16, 6x lighter than sep1024) + PoSE(128K) + r16
        {
            "name": "s0_d64_r16_relu_shswiglu256_pose",
            "key_dim": 64, "rope_dim": 16, "heads_per_group": 16,
            "activation": "relu", "w_bias_init": 64 ** -0.5,
            "lr": 3e-3, "pose_target_len": 131072, "pose_prob": 0.5,
            "mlp_bottleneck": 256, "adapter_type": "swiglu",
        },
        # 5. Deployment shift=1 (L-1.0) Pure Linear + PoSE(128K) + rope_dim=16
        {
            "name": "s1_d64_r16_relu_lin_pose128k_r16",
            "key_dim": 64, "rope_dim": 16, "heads_per_group": 16,
            "activation": "relu", "w_bias_init": 64 ** -0.5,
            "input_shift": 1, "lr": 3e-3, "pose_target_len": 131072, "pose_prob": 0.5,
        },
        # 6. Deployment shift=1 + Q-only PreNorm-SwiGLU 256 (<0.06ms decode, 0ms prefill K) + lrelu + PoSE(128K)
        {
            "name": "s1_d64_r16_relu_qswiglu256_pose",
            "key_dim": 64, "rope_dim": 16, "heads_per_group": 16,
            "activation": "relu", "w_bias_init": 64 ** -0.5,
            "input_shift": 1, "lr": 3e-3, "pose_target_len": 131072, "pose_prob": 0.5,
            "mlp_bottleneck": 256, "q_only_mlp": True, "adapter_type": "swiglu",
            "relu_neg_slope_start": 0.15, "relu_anneal_frac": 0.40,
            "ortho_weight": 0.02, "ortho_anneal_frac": 0.50,
        },
    ]


def build_small_d_ladder_specs() -> List[Dict[str, object]]:
    """Small-D Scaling Ladder (6 students, 128K-aware RoPE):
    Calibrates the exact quality frontier D=16 -> D=32 -> D=64 on 16K/64K/128K."""
    return [
        # 1. D=16 R=16 ReLU pure linear + true PoSE 128K (16 B/tok = 1.07 GB @ 64x64K!)
        {
            "name": "s0_d16_r16_relu_lin_pose",
            "key_dim": 16, "rope_mode": "pose_full", "rope_dim": 8, "heads_per_group": 16,
            "activation": "relu", "w_bias_init": 16 ** -0.5,
            "lr": 3e-3, "pose_target_len": 131072, "pose_prob": 0.5,
        },
        # 2. D=16 R=16 ReLU pure linear + High-Freq RoPE (12 pure NoPE semantic + 4 HF rotary, zero 128K phase flip!)
        {
            "name": "s0_d16_r16_relu_lin_hf4",
            "key_dim": 16, "rope_mode": "high_freq", "rope_dim": 4, "rope_max_wavelength": 2048.0,
            "heads_per_group": 16, "activation": "relu", "w_bias_init": 16 ** -0.5,
            "lr": 3e-3,
        },
        # 3. D=16 R=32 ReLU pure linear + PoSE 128K (same 16 B/tok K-cache, 2x query heads!)
        {
            "name": "s0_d16_r32_relu_lin_pose",
            "key_dim": 16, "rope_mode": "pose_full", "rope_dim": 8, "heads_per_group": 32,
            "activation": "relu", "w_bias_init": 16 ** -0.5,
            "lr": 3e-3, "pose_target_len": 131072, "pose_prob": 0.5,
        },
        # 4. D=16 R=16 ReLU + Q-only PreNorm-SwiGLU 256 (0 extra K BW, <=0.08ms Q compute!) + PoSE 128K
        {
            "name": "s0_d16_r16_relu_qswiglu256_pose",
            "key_dim": 16, "rope_mode": "pose_full", "rope_dim": 8, "heads_per_group": 16,
            "activation": "relu", "w_bias_init": 16 ** -0.5,
            "mlp_bottleneck": 256, "q_only_mlp": True, "adapter_type": "prenorm_swiglu",
            "lr": 3e-3, "pose_target_len": 131072, "pose_prob": 0.5,
        },
        # 5. D=32 R=16 ReLU pure linear + PoSE 128K (32 B/tok = 2.15 GB @ 64x64K, native Hopper FP8 K=32!)
        {
            "name": "s0_d32_r16_relu_lin_pose",
            "key_dim": 32, "rope_mode": "pose_full", "rope_dim": 16, "heads_per_group": 16,
            "activation": "relu", "w_bias_init": 32 ** -0.5,
            "lr": 3e-3, "pose_target_len": 131072, "pose_prob": 0.5,
        },
        # 6. D=64 R=16 ReLU pure linear + PoSE 128K anchor (64 B/tok = 4.29 GB @ 64x64K)
        {
            "name": "s0_d64_r16_relu_lin_pose",
            "key_dim": 64, "rope_mode": "pose_full", "rope_dim": 16, "heads_per_group": 16,
            "activation": "relu", "w_bias_init": 64 ** -0.5,
            "lr": 3e-3, "pose_target_len": 131072, "pose_prob": 0.5,
        },
    ]


def build_small_d_ladder_v2_specs() -> List[Dict[str, object]]:
    """Small-D Scaling Ladder v2 (6 students, combining Wave 6 winners):
    high_freq RoPE (zero 128K phase flip) + true PreNorm-SwiGLU qswiglu256 + LSE + shift=1."""
    return [
        # 1. D=16 R=16 ReLU + hf4 + Q-only PreNorm-SwiGLU 256 + shift=1 (16 B/tok!)
        {
            "name": "s1_d16_r16_relu_hf4_qswiglu256_s1",
            "key_dim": 16, "rope_mode": "high_freq", "rope_dim": 4, "rope_max_wavelength": 2048.0,
            "heads_per_group": 16, "activation": "relu", "w_bias_init": 16 ** -0.5,
            "mlp_bottleneck": 256, "q_only_mlp": True, "adapter_type": "swiglu",
            "input_shift": 1, "lr": 3e-3,
        },
        # 2. D=32 R=16 ReLU pure linear + hf8 + shift=0 control (16 B/tok w/ INT4, 32 B/tok w/ FP8!)
        {
            "name": "s1_d32_r16_relu_hf8_lin_s0",
            "key_dim": 32, "rope_mode": "high_freq", "rope_dim": 8, "rope_max_wavelength": 2048.0,
            "heads_per_group": 16, "activation": "relu", "w_bias_init": 32 ** -0.5,
            "input_shift": 0, "lr": 3e-3,
        },
        # 3. D=32 R=16 ReLU pure linear + hf8 + shift=1 (16 B/tok w/ INT4, exact s1 vs s0 control!)
        {
            "name": "s1_d32_r16_relu_hf8_lin_s1",
            "key_dim": 32, "rope_mode": "high_freq", "rope_dim": 8, "rope_max_wavelength": 2048.0,
            "heads_per_group": 16, "activation": "relu", "w_bias_init": 32 ** -0.5,
            "input_shift": 1, "lr": 3e-3,
        },
        # 4. D=32 R=16 ReLU + hf8 + Q-only PreNorm-SwiGLU 256 + shift=1 (16 B/tok w/ INT4!)
        {
            "name": "s1_d32_r16_relu_hf8_qswiglu256_s1",
            "key_dim": 32, "rope_mode": "high_freq", "rope_dim": 8, "rope_max_wavelength": 2048.0,
            "heads_per_group": 16, "activation": "relu", "w_bias_init": 32 ** -0.5,
            "mlp_bottleneck": 256, "q_only_mlp": True, "adapter_type": "swiglu",
            "input_shift": 1, "lr": 3e-3,
        },
        # 5. D=32 R=16 LSE + hf8 + Q-only PreNorm-SwiGLU 256 + shift=1
        {
            "name": "s1_d32_r16_lse_hf8_qswiglu256_s1",
            "key_dim": 32, "rope_mode": "high_freq", "rope_dim": 8, "rope_max_wavelength": 2048.0,
            "heads_per_group": 16, "activation": "lse", "w_bias_init": 32 ** -0.5,
            "mlp_bottleneck": 256, "q_only_mlp": True, "adapter_type": "swiglu",
            "input_shift": 1, "lr": 3e-3,
        },
        # 6. D=64 R=16 LSE + hf8 + Q-only PreNorm-SwiGLU 256 + shift=1 (upper-bound D=64 anchor)
        {
            "name": "s1_d64_r16_lse_hf8_qswiglu256_s1",
            "key_dim": 64, "rope_mode": "high_freq", "rope_dim": 8, "rope_max_wavelength": 2048.0,
            "heads_per_group": 16, "activation": "lse", "w_bias_init": 64 ** -0.5,
            "mlp_bottleneck": 256, "q_only_mlp": True, "adapter_type": "swiglu",
            "input_shift": 1, "lr": 3e-3,
        },
    ]


def build_wave6_int4_qat_polish_specs() -> List[Dict[str, object]]:
    """Wave 6 INT4 STE QAT Polish (4 students, all shift=1, R=16, qswiglu256):
    Matches `small_d_ladder_v2` architecture for seamless warmstart, closing the static INT4
    key quantization gap on D=32 / D=64 LSE vs FP8 controls."""
    return [
        # 1. D=32 LSE + hf8 + qswiglu256 + shift=1 + Static INT4 STE QAT (16 B/tok!)
        {
            "name": "w6_d32_lse_qswiglu256_s1_int4qat",
            "warmstart_from": "s1_d32_r16_lse_hf8_qswiglu256_s1",
            "key_dim": 32, "rope_mode": "high_freq", "rope_dim": 8, "rope_max_wavelength": 2048.0,
            "heads_per_group": 16, "activation": "lse", "w_bias_init": 32 ** -0.5,
            "mlp_bottleneck": 256, "q_only_mlp": True, "adapter_type": "swiglu",
            "input_shift": 1, "k_quant_mode": "int4_static_p995", "lr": 3e-3,
        },
        # 2. D=32 LSE + hf8 + qswiglu256 + shift=1 + FP8/unquantized control (32 B/tok)
        {
            "name": "w6_d32_lse_qswiglu256_s1_fp8",
            "warmstart_from": "s1_d32_r16_lse_hf8_qswiglu256_s1",
            "key_dim": 32, "rope_mode": "high_freq", "rope_dim": 8, "rope_max_wavelength": 2048.0,
            "heads_per_group": 16, "activation": "lse", "w_bias_init": 32 ** -0.5,
            "mlp_bottleneck": 256, "q_only_mlp": True, "adapter_type": "swiglu",
            "input_shift": 1, "k_quant_mode": "none", "lr": 3e-3,
        },
        # 3. D=64 LSE + hf8 + qswiglu256 + shift=1 + Static INT4 STE QAT (32 B/tok!)
        {
            "name": "w6_d64_lse_qswiglu256_s1_int4qat",
            "warmstart_from": "s1_d64_r16_lse_hf8_qswiglu256_s1",
            "key_dim": 64, "rope_mode": "high_freq", "rope_dim": 8, "rope_max_wavelength": 2048.0,
            "heads_per_group": 16, "activation": "lse", "w_bias_init": 64 ** -0.5,
            "mlp_bottleneck": 256, "q_only_mlp": True, "adapter_type": "swiglu",
            "input_shift": 1, "k_quant_mode": "int4_static_p995", "lr": 3e-3,
        },
        # 4. D=16 ReLU + hf4 + qswiglu256 + shift=1 + FP8/unquantized anchor (16 B/tok)
        {
            "name": "w6_d16_relu_hf4_qswiglu256_s1_fp8",
            "warmstart_from": "s1_d16_r16_relu_hf4_qswiglu256_s1",
            "key_dim": 16, "rope_mode": "high_freq", "rope_dim": 4, "rope_max_wavelength": 2048.0,
            "heads_per_group": 16, "activation": "relu", "w_bias_init": 16 ** -0.5,
            "mlp_bottleneck": 256, "q_only_mlp": True, "adapter_type": "swiglu",
            "input_shift": 1, "k_quant_mode": "none", "lr": 3e-3,
        },
    ]


def validate_recipe_specs(specs: List[Dict[str, object]]) -> List[str]:
    """Check student specs for known training-recipe hazards (raw LSE or ReLU head collapse).

    Returns a list of human-readable warning strings. Any `activation == 'lse'` or
    `activation == 'relu'` spec with `heads_per_group >= 4` that omits all anti-collapse
    mechanisms and is not explicitly opted out (`allow_raw_lse=True` / `allow_raw_relu=True`)
    triggers a warning so head-collapse regressions cannot slip silently.
    """
    warnings: List[str] = []
    for spec in specs:
        name = str(spec.get("name", "<unnamed>"))
        act = str(spec.get("activation", "relu")).lower()
        r_h = int(spec.get("heads_per_group", 1))
        if act == "lse" and r_h >= 4 and not bool(spec.get("allow_raw_lse", False)):
            tau = float(spec.get("lse_tau_start", spec.get("lse_temp_warmup", 1.0)))
            lfb = float(spec.get("lfb_gamma", 0.0))
            ortho = float(spec.get("ortho_weight", 0.0))
            w_reg = float(spec.get("w_balance_reg", 0.0))
            decorr = float(spec.get("head_decorr_reg", 0.0))
            hdrop = float(spec.get("head_dropout", 0.0))
            if (
                tau <= 1.0
                and lfb <= 0.0
                and ortho <= 0.0
                and w_reg <= 0.0
                and decorr <= 0.0
                and hdrop <= 0.0
            ):
                warnings.append(
                    f"[RECIPE_GUARD] {name}: LSE (R={r_h}) has no anti-collapse flags "
                    f"(lse_tau_start={tau}, lfb_gamma={lfb}, ortho_weight={ortho}, "
                    f"w_balance_reg={w_reg}, head_decorr_reg={decorr}, head_dropout={hdrop}); "
                    f"expect head collapse (effH << R) unless intended (set allow_raw_lse=True)."
                )
        elif act == "relu" and r_h >= 4 and not bool(spec.get("allow_raw_relu", False)):
            neg_slope = float(spec.get("relu_neg_slope_start", 0.0))
            ortho = float(spec.get("ortho_weight", 0.0))
            w_bal = float(spec.get("w_balance_weight", 0.0))
            w_reg = float(spec.get("w_balance_reg", 0.0))
            decorr = float(spec.get("head_decorr_reg", 0.0))
            leaky_steps = int(spec.get("relu_leaky_steps", 0))
            dead_reg = float(spec.get("relu_dead_reg", 0.0))
            contrib_reg = float(spec.get("contrib_balance_reg", 0.0))
            contrib_mode = str(spec.get("contrib_balance_mode", "kl")).strip().lower()
            if contrib_mode not in ("kl", "l2"):
                raise ValueError(
                    f"[RECIPE_GUARD] {name}: invalid contrib_balance_mode={contrib_mode!r}; expected 'kl' or 'l2'."
                )
            hdrop = float(spec.get("head_dropout", 0.0))
            if (
                neg_slope <= 0.0
                and ortho <= 0.0
                and w_bal <= 0.0
                and w_reg <= 0.0
                and decorr <= 0.0
                and leaky_steps <= 0
                and dead_reg <= 0.0
                and contrib_reg <= 0.0
                and hdrop <= 0.0
            ):
                warnings.append(
                    f"[RECIPE_GUARD] {name}: ReLU (R={r_h}) has no anti-collapse flags "
                    f"(relu_neg_slope_start={neg_slope}, ortho_weight={ortho}, w_balance_weight={w_bal}, "
                    f"w_balance_reg={w_reg}, head_decorr_reg={decorr}, relu_leaky_steps={leaky_steps}, "
                    f"relu_dead_reg={dead_reg}, contrib_balance_reg={contrib_reg}, head_dropout={hdrop}); "
                    f"expect dead/under-utilized heads (effH ~ 6-8/{r_h}) unless intended (set allow_raw_relu=True)."
                )
        elif act == "reglu":
            leaky_steps = int(spec.get("relu_leaky_steps", 0))
            leaky_slope = float(spec.get("relu_leaky_slope", spec.get("relu_neg_slope_start", 0.0)))
            if (leaky_steps > 0 and leaky_slope > 0.0) and not bool(spec.get("allow_leaky_reglu", False)):
                warnings.append(
                    f"[RECIPE_GUARD] {name}: ReGLU has leaky warmup enabled (relu_leaky_steps={leaky_steps}, "
                    f"relu_leaky_slope={leaky_slope}); bilinear (-u)*(-v) > 0 exploits the negative leaky branch "
                    f"during train and collapses to zero at hard-ReGLU eval! Set relu_leaky_steps=0, relu_leaky_slope=0.0 "
                    f"and use relu_dead_reg >= 0.05 instead (or set allow_leaky_reglu=True to override)."
                )
            d_k = max(1, int(spec.get("key_dim", 32)))
            w_init = float(spec.get("w_bias_init", d_k ** -0.5))
            if w_init > (2.0 / float(d_k)) and not bool(spec.get("allow_large_reglu_init", False)):
                warnings.append(
                    f"[RECIPE_GUARD] {name}: ReGLU has large w_bias_init={w_init:.4f} > 2/D={2.0/d_k:.4f}; "
                    f"bilinear (q·k)^2 scales as O(D), causing step-0 KL explosion (>40) that crushes q/k/w into "
                    f"a zero-gradient saddle! Set w_bias_init <= 1/D (e.g. {1.0/d_k:.4f}) or allow_large_reglu_init=True."
                )
        kq = str(spec.get("k_quant_mode", "none"))
        if kq not in SUPPORTED_K_QUANT_MODES:
            raise ValueError(
                f"[RECIPE_GUARD] {name}: Unsupported k_quant_mode={kq!r}; expected one of {SUPPORTED_K_QUANT_MODES}"
            )
        if act not in ("relu", "lse", "mix_lse", "reglu", "sqrelu", "max"):
            raise ValueError(
                f"[RECIPE_GUARD] {name}: Unsupported activation={act!r}; expected one of ('relu', 'lse', 'mix_lse', 'reglu', 'sqrelu', 'max')"
            )
        ad = str(spec.get("adapter_type", "silu"))
        if ad not in ("silu", "swiglu", "direct_swiglu"):
            raise ValueError(
                f"[RECIPE_GUARD] {name}: Unsupported adapter_type={ad!r}; expected one of ('silu', 'swiglu', 'direct_swiglu')"
            )
    return warnings


def build_wave6_recipe_anticollapse_lab_specs() -> List[Dict[str, object]]:
    """Wave 6 Anti-Collapse Recipe x R x ReLU/LSE x Shift x 8B/tok Lab (6 matched INT4 QAT students).

    Directly fixes BOTH LSE head collapse (effH=2.4-4.5/16) and ReLU dead-head collapse (effH=7.8/16):
      - LSE: smallinit (w_bias_init=0.01*D^-0.5, w_proj_init_std=1e-3) + lse_tau(4->1) + LFB(0.06) + ortho(0.02)
      - ReLU: soft-to-hard LeakyReLU(0.15->0) + early ortho(0.02) + w_balance(0.01)
    and isolates E2E-relevant axes (R=16 vs R=8, qswiglu256 vs linear, LSE vs ReLU, shift=1 vs shift=3, 8 B/tok D=16).
    """
    return [
        # 1. D=32 R=16 LSE anti-collapse + qswiglu256 + shift=1 + Static INT4 QAT (16 B/tok)
        {
            "name": "rc_d32_r16_lse_ac_qsw256_s1_int4",
            "key_dim": 32, "rope_mode": "high_freq", "rope_dim": 8, "rope_max_wavelength": 2048.0,
            "heads_per_group": 16, "activation": "lse",
            "w_bias_init": 0.01 * (32 ** -0.5), "w_proj_init_std": 1e-3,
            "lse_tau_start": 4.0, "lse_tau_anneal_frac": 0.4, "lfb_gamma": 0.06, "ortho_weight": 0.02,
            "mlp_bottleneck": 256, "q_only_mlp": True, "adapter_type": "swiglu",
            "input_shift": 1, "k_quant_mode": "int4_static_p995", "lr": 3e-3,
        },
        # 2. D=32 R=8 LSE anti-collapse + qswiglu256 + shift=1 + Static INT4 QAT (16 B/tok, 2x smaller Q/scorer)
        {
            "name": "rc_d32_r8_lse_ac_qsw256_s1_int4",
            "key_dim": 32, "rope_mode": "high_freq", "rope_dim": 8, "rope_max_wavelength": 2048.0,
            "heads_per_group": 8, "activation": "lse",
            "w_bias_init": 0.01 * (32 ** -0.5), "w_proj_init_std": 1e-3,
            "lse_tau_start": 4.0, "lse_tau_anneal_frac": 0.4, "lfb_gamma": 0.06, "ortho_weight": 0.02,
            "mlp_bottleneck": 256, "q_only_mlp": True, "adapter_type": "swiglu",
            "input_shift": 1, "k_quant_mode": "int4_static_p995", "lr": 3e-3,
        },
        # 3. D=32 R=8 LSE anti-collapse + PURE LINEAR + shift=1 + Static INT4 QAT (16 B/tok, 0 adapter E2E cost)
        {
            "name": "rc_d32_r8_lse_ac_lin_s1_int4",
            "key_dim": 32, "rope_mode": "high_freq", "rope_dim": 8, "rope_max_wavelength": 2048.0,
            "heads_per_group": 8, "activation": "lse",
            "w_bias_init": 0.01 * (32 ** -0.5), "w_proj_init_std": 1e-3,
            "lse_tau_start": 4.0, "lse_tau_anneal_frac": 0.4, "lfb_gamma": 0.06, "ortho_weight": 0.02,
            "input_shift": 1, "k_quant_mode": "int4_static_p995", "lr": 3e-3,
        },
        # 4. D=32 R=8 ReLU + soft-to-hard LeakyReLU(0.15->0) + ortho + w_balance + qswiglu256 + shift=1 + Static INT4 QAT
        {
            "name": "rc_d32_r8_relu_ac_qsw256_s1_int4",
            "key_dim": 32, "rope_mode": "high_freq", "rope_dim": 8, "rope_max_wavelength": 2048.0,
            "heads_per_group": 8, "activation": "relu", "w_bias_init": 32 ** -0.5,
            "relu_neg_slope_start": 0.15, "relu_anneal_frac": 0.40,
            "ortho_weight": 0.02, "ortho_anneal_frac": 0.50, "w_balance_weight": 0.01,
            "mlp_bottleneck": 256, "q_only_mlp": True, "adapter_type": "swiglu",
            "input_shift": 1, "k_quant_mode": "int4_static_p995", "lr": 3e-3,
        },
        # 5. D=32 R=8 LSE anti-collapse + qswiglu256 + shift=3 (s3_ar 6-AR window!) + Static INT4 QAT
        {
            "name": "rc_d32_r8_lse_ac_qsw256_s3_int4",
            "key_dim": 32, "rope_mode": "high_freq", "rope_dim": 8, "rope_max_wavelength": 2048.0,
            "heads_per_group": 8, "activation": "lse",
            "w_bias_init": 0.01 * (32 ** -0.5), "w_proj_init_std": 1e-3,
            "lse_tau_start": 4.0, "lse_tau_anneal_frac": 0.4, "lfb_gamma": 0.06, "ortho_weight": 0.02,
            "mlp_bottleneck": 256, "q_only_mlp": True, "adapter_type": "swiglu",
            "input_shift": 3, "k_quant_mode": "int4_static_p995", "lr": 3e-3,
        },
        # 6. D=16 R=8 LSE anti-collapse + qswiglu256 + shift=1 + Static INT4 QAT (8 B/tok!! Half HBM BW!)
        {
            "name": "rc_d16_r8_lse_ac_qsw256_s1_int4",
            "key_dim": 16, "rope_mode": "high_freq", "rope_dim": 4, "rope_max_wavelength": 2048.0,
            "heads_per_group": 8, "activation": "lse",
            "w_bias_init": 0.01 * (16 ** -0.5), "w_proj_init_std": 1e-3,
            "lse_tau_start": 4.0, "lse_tau_anneal_frac": 0.4, "lfb_gamma": 0.06, "ortho_weight": 0.02,
            "mlp_bottleneck": 256, "q_only_mlp": True, "adapter_type": "swiglu",
            "input_shift": 1, "k_quant_mode": "int4_static_p995", "lr": 3e-3,
        },
    ]


def build_wave6_anticollapse_lab_specs() -> List[Dict[str, object]]:
    """Wave 6 Principled Anti-Collapse Lab (6 matched INT4-QAT students, zero inference overhead).

    Covers all controlled comparison axes (R=16 vs R=8, LSE vs ReLU, qswiglu256 vs linear,
    shift=1 vs shift=3, 16 B/tok vs 8 B/tok) with principled anti-collapse regularizers:
      - LSE: KL(u||p) `w_balance_reg` + cosine `head_decorr_reg` + annealed `head_dropout` +
        `lse_tau_start` warmup + `lfb_gamma` + small `w_proj` init.
      - ReLU: smooth-positive KL(u||p) `w_balance_reg` + cosine `head_decorr_reg` +
        `relu_leaky_steps` (0.05 -> 0.0 exact ReLU) + `relu_dead_reg` + rescaled `head_dropout`.
    """
    return [
        # 1. D=32 R=16 LSE + qswiglu256 + shift=1 + INT4-QAT (16 B/tok anchor)
        {
            "name": "ac_d32_r16_lse_qsw256_s1_int4",
            "key_dim": 32, "rope_mode": "high_freq", "rope_dim": 8, "rope_max_wavelength": 2048.0,
            "heads_per_group": 16, "activation": "lse",
            "w_bias_init": 0.01 * (32 ** -0.5), "w_proj_init_std": 1e-3,
            "lse_tau_start": 4.0, "lse_tau_anneal_frac": 0.40,
            "lfb_gamma": 0.06, "lfb_anneal_start_frac": 0.70,
            "w_balance_reg": 0.02,
            "head_decorr_reg": 0.015, "head_decorr_anneal_frac": 0.60,
            "head_dropout": 0.12, "head_dropout_anneal_frac": 0.70,
            "mlp_bottleneck": 256, "q_only_mlp": True, "adapter_type": "swiglu",
            "input_shift": 1, "k_quant_mode": "int4_static_p995", "lr": 3e-3,
        },
        # 2. D=32 R=8 LSE + qswiglu256 + shift=1 + INT4-QAT (16 B/tok, 2x faster Fast-LSE!)
        {
            "name": "ac_d32_r8_lse_qsw256_s1_int4",
            "key_dim": 32, "rope_mode": "high_freq", "rope_dim": 8, "rope_max_wavelength": 2048.0,
            "heads_per_group": 8, "activation": "lse",
            "w_bias_init": 0.01 * (32 ** -0.5), "w_proj_init_std": 1e-3,
            "lse_tau_start": 4.0, "lse_tau_anneal_frac": 0.40,
            "lfb_gamma": 0.06, "lfb_anneal_start_frac": 0.70,
            "w_balance_reg": 0.02,
            "head_decorr_reg": 0.015, "head_decorr_anneal_frac": 0.60,
            "head_dropout": 0.12, "head_dropout_anneal_frac": 0.70,
            "mlp_bottleneck": 256, "q_only_mlp": True, "adapter_type": "swiglu",
            "input_shift": 1, "k_quant_mode": "int4_static_p995", "lr": 3e-3,
        },
        # 3. D=32 R=16 LSE + pure linear + shift=1 + INT4-QAT (16 B/tok, zero qswiglu256 adapter cost!)
        {
            "name": "ac_d32_r16_lse_lin_s1_int4",
            "key_dim": 32, "rope_mode": "high_freq", "rope_dim": 8, "rope_max_wavelength": 2048.0,
            "heads_per_group": 16, "activation": "lse",
            "w_bias_init": 0.01 * (32 ** -0.5), "w_proj_init_std": 1e-3,
            "lse_tau_start": 4.0, "lse_tau_anneal_frac": 0.40,
            "lfb_gamma": 0.06, "lfb_anneal_start_frac": 0.70,
            "w_balance_reg": 0.02,
            "head_decorr_reg": 0.015, "head_decorr_anneal_frac": 0.60,
            "head_dropout": 0.12, "head_dropout_anneal_frac": 0.70,
            "input_shift": 1, "k_quant_mode": "int4_static_p995", "lr": 3e-3,
        },
        # 4. D=32 R=16 ReLU + qswiglu256 + shift=1 + INT4-QAT (16 B/tok, full ReLU anti-collapse!)
        {
            "name": "ac_d32_r16_relu_qsw256_s1_int4",
            "key_dim": 32, "rope_mode": "high_freq", "rope_dim": 8, "rope_max_wavelength": 2048.0,
            "heads_per_group": 16, "activation": "relu",
            "w_bias_init": 32 ** -0.5,
            "w_balance_reg": 0.02,
            "head_decorr_reg": 0.015, "head_decorr_anneal_frac": 0.60,
            "relu_leaky_steps": 80, "relu_leaky_slope": 0.05,
            "relu_dead_reg": 0.02,
            "head_dropout": 0.10, "head_dropout_anneal_frac": 0.70,
            "mlp_bottleneck": 256, "q_only_mlp": True, "adapter_type": "swiglu",
            "input_shift": 1, "k_quant_mode": "int4_static_p995", "lr": 3e-3,
        },
        # 5. D=32 R=16 LSE + qswiglu256 + shift=3 + INT4-QAT (16 B/tok, controlled shift=1 vs shift=3!)
        {
            "name": "ac_d32_r16_lse_qsw256_s3_int4",
            "key_dim": 32, "rope_mode": "high_freq", "rope_dim": 8, "rope_max_wavelength": 2048.0,
            "heads_per_group": 16, "activation": "lse",
            "w_bias_init": 0.01 * (32 ** -0.5), "w_proj_init_std": 1e-3,
            "lse_tau_start": 4.0, "lse_tau_anneal_frac": 0.40,
            "lfb_gamma": 0.06, "lfb_anneal_start_frac": 0.70,
            "w_balance_reg": 0.02,
            "head_decorr_reg": 0.015, "head_decorr_anneal_frac": 0.60,
            "head_dropout": 0.12, "head_dropout_anneal_frac": 0.70,
            "mlp_bottleneck": 256, "q_only_mlp": True, "adapter_type": "swiglu",
            "input_shift": 3, "k_quant_mode": "int4_static_p995", "lr": 3e-3,
        },
        # 6. D=16 R=16 LSE + qswiglu256 + shift=1 + INT4-QAT (8 B/tok!! Half K-cache HBM!)
        {
            "name": "ac_d16_r16_lse_qsw256_s1_int4",
            "key_dim": 16, "rope_mode": "high_freq", "rope_dim": 4, "rope_max_wavelength": 2048.0,
            "heads_per_group": 16, "activation": "lse",
            "w_bias_init": 0.01 * (16 ** -0.5), "w_proj_init_std": 1e-3,
            "lse_tau_start": 4.0, "lse_tau_anneal_frac": 0.40,
            "lfb_gamma": 0.06, "lfb_anneal_start_frac": 0.70,
            "w_balance_reg": 0.02,
            "head_decorr_reg": 0.015, "head_decorr_anneal_frac": 0.60,
            "head_dropout": 0.12, "head_dropout_anneal_frac": 0.70,
            "mlp_bottleneck": 256, "q_only_mlp": True, "adapter_type": "swiglu",
            "input_shift": 1, "k_quant_mode": "int4_static_p995", "lr": 3e-3,
        },
    ]


def build_wave6_anticollapse_polish_specs() -> List[Dict[str, object]]:
    """Matching 64K polish suite for `wave6_anticollapse_lab` (seamless `--init-from-dir` warmstart).

    Exact same 6 student names and architectures as `wave6_anticollapse_lab`, with:
      - `relu_leaky_steps=0` (exact standard ReLU),
      - `head_dropout=0.0` (zero train-eval gap),
      - mild `w_balance_reg=0.005` + mild annealed `head_decorr_reg=0.005` to preserve head health.
    """
    polish: List[Dict[str, object]] = []
    for base in build_wave6_anticollapse_lab_specs():
        sp = dict(base)
        sp.pop("w_proj_init_std", None)
        sp["lse_tau_start"] = 1.0
        sp["lfb_gamma"] = 0.0
        sp["head_dropout"] = 0.0
        sp["relu_leaky_steps"] = 0
        sp["relu_leaky_slope"] = 0.0
        sp["w_balance_reg"] = 0.005
        sp["head_decorr_reg"] = 0.005
        sp["head_decorr_anneal_frac"] = 0.50
        if str(sp.get("activation", "")).lower() == "relu":
            sp["relu_dead_reg"] = 0.005
        sp["lr"] = 1e-3
        polish.append(sp)
    return polish


def build_wave7_wgmma_v3_relu_s3_lab_specs() -> List[Dict[str, object]]:
    """Wave 7 WGMMA-v3 shift=3 ReLU Hero Lab (6 matched students, FP8 32 B/tok vs INT4 16 B/tok).

    Directly covers the fastest WGMMA-v3 + C2F serving configurations at shift=3:
      - D=32 FP8 (32 B/tok): R=8/16 x linear/qswiglu256 (4-way controlled 2x2)
      - D=32 INT4 (16 B/tok): R=8 linear (speed champ) + R=16 qswiglu256 (quality ceiling)
    All use principled ReLU anti-collapse (w_balance_reg, head_decorr_reg, leaky warmup,
    relu_dead_reg, annealed head_dropout) with zero inference overhead.
    """
    base_relu = {
        "key_dim": 32,
        "rope_mode": "high_freq",
        "rope_dim": 8,
        "rope_max_wavelength": 2048.0,
        "activation": "relu",
        "w_bias_init": 32 ** -0.5,
        "w_balance_reg": 0.02,
        "head_decorr_reg": 0.015,
        "head_decorr_anneal_frac": 0.60,
        "relu_leaky_steps": 80,
        "relu_leaky_slope": 0.05,
        "relu_dead_reg": 0.02,
        "head_dropout": 0.10,
        "head_dropout_anneal_frac": 0.70,
        "input_shift": 3,
        "lr": 3e-3,
    }
    return [
        # 1. D=32 FP8 (32 B/tok) R=8 ReLU pure-linear shift=3 (WGMMA-v3 speed champion)
        {**base_relu, "name": "w7_d32_fp8_r8_relu_lin_s3", "heads_per_group": 8, "k_quant_mode": "none"},
        # 2. D=32 FP8 (32 B/tok) R=16 ReLU pure-linear shift=3
        {**base_relu, "name": "w7_d32_fp8_r16_relu_lin_s3", "heads_per_group": 16, "k_quant_mode": "none"},
        # 3. D=32 FP8 (32 B/tok) R=8 ReLU qswiglu256 shift=3
        {
            **base_relu,
            "name": "w7_d32_fp8_r8_relu_qsw256_s3",
            "heads_per_group": 8,
            "mlp_bottleneck": 256,
            "q_only_mlp": True,
            "adapter_type": "swiglu",
            "k_quant_mode": "none",
        },
        # 4. D=32 FP8 (32 B/tok) R=16 ReLU qswiglu256 shift=3 (max-quality 32 B/tok ReLU hero)
        {
            **base_relu,
            "name": "w7_d32_fp8_r16_relu_qsw256_s3",
            "heads_per_group": 16,
            "mlp_bottleneck": 256,
            "q_only_mlp": True,
            "adapter_type": "swiglu",
            "k_quant_mode": "none",
        },
        # 5. D=32 INT4 (16 B/tok) R=8 ReLU pure-linear shift=3 (16 B/tok speed champion)
        {**base_relu, "name": "w7_d32_i4_r8_relu_lin_s3", "heads_per_group": 8, "k_quant_mode": "int4_static_p995"},
        # 6. D=32 INT4 (16 B/tok) R=16 ReLU qswiglu256 shift=3 (16 B/tok quality ceiling)
        {
            **base_relu,
            "name": "w7_d32_i4_r16_relu_qsw256_s3",
            "heads_per_group": 16,
            "mlp_bottleneck": 256,
            "q_only_mlp": True,
            "adapter_type": "swiglu",
            "k_quant_mode": "int4_static_p995",
        },
    ]


def build_wave7_wgmma_v3_relu_s3_polish_specs() -> List[Dict[str, object]]:
    """Matching 64K polish suite for `wave7_wgmma_v3_relu_s3_lab` (`--init-from-dir` warmstart)."""
    polish: List[Dict[str, object]] = []
    for base in build_wave7_wgmma_v3_relu_s3_lab_specs():
        sp = dict(base)
        sp["head_dropout"] = 0.0
        sp["relu_leaky_steps"] = 0
        sp["relu_leaky_slope"] = 0.0
        sp["w_balance_reg"] = 0.005
        sp["head_decorr_reg"] = 0.005
        sp["head_decorr_anneal_frac"] = 0.50
        sp["relu_dead_reg"] = 0.005
        sp["lr"] = 1e-3
        polish.append(sp)
    return polish


def build_wave8_reglu_direct_qk_s3_lab_specs() -> List[Dict[str, object]]:
    """Wave 8 ReGLU Bilinear Gating + Direct-Out Q+K SwiGLU Lab (6 matched shift=3 D=32 FP8 students).

    Controlled head-to-head ablations against Wave 7 (`wave7_wgmma_v3_relu_s3_lab`):
      1. `w8_d32_fp8_r8_reglu_qsw256_s3`: R=8 (4 bilinear pairs) ReGLU vs Wave-7 R=8 ReLU qsw256
      2. `w8_d32_fp8_r16_reglu_qsw256_s3`: R=16 (8 bilinear pairs) ReGLU vs Wave-7 R=16 ReLU qsw256
      3. `w8_d32_fp8_r16_sqrelu_qsw256_s3`: R=16 SqReLU control (quadratic sharpness vs signed ReGLU)
      4. `w8_d32_fp8_r8_relu_dirq256_s3`: Direct-Out Q SwiGLU (5120->256->R*D+R) vs PreNormSwiGLUAdapter
      5. `w8_d32_fp8_r8_relu_dirqk256_128_s3`: Direct-Out Q(256) + Direct-Out K(128->32) SwiGLU
      6. `w8_d32_fp8_r16_reglu_dirqk256_128_s3`: Hero combo (R=16 ReGLU + Direct-Out Q256 + K128)
    """
    base_common = {
        "key_dim": 32,
        "rope_mode": "high_freq",
        "rope_dim": 8,
        "rope_max_wavelength": 2048.0,
        "w_balance_reg": 0.02,
        "head_decorr_reg": 0.015,
        "head_decorr_anneal_frac": 0.60,
        "relu_leaky_steps": 80,
        "relu_leaky_slope": 0.05,
        "relu_dead_reg": 0.02,
        "head_dropout": 0.10,
        "head_dropout_anneal_frac": 0.70,
        "input_shift": 3,
        "k_quant_mode": "none",
        "lr": 3e-3,
    }
    return [
        # 1. R=8 (4 pairs) ReGLU + qsw256 (apples-to-apples vs w7_d32_fp8_r8_relu_qsw256_s3)
        {
            **base_common,
            "name": "w8_d32_fp8_r8_reglu_qsw256_s3",
            "heads_per_group": 8,
            "activation": "reglu",
            "w_bias_init": 0.125,
            "mlp_bottleneck": 256,
            "q_only_mlp": True,
            "adapter_type": "swiglu",
        },
        # 2. R=16 (8 pairs) ReGLU + qsw256 (apples-to-apples vs w7_d32_fp8_r16_relu_qsw256_s3)
        {
            **base_common,
            "name": "w8_d32_fp8_r16_reglu_qsw256_s3",
            "heads_per_group": 16,
            "activation": "reglu",
            "w_bias_init": 0.125,
            "mlp_bottleneck": 256,
            "q_only_mlp": True,
            "adapter_type": "swiglu",
        },
        # 3. R=16 SqReLU + qsw256 (isolates quadratic sharpness vs signed bilinear gating)
        {
            **base_common,
            "name": "w8_d32_fp8_r16_sqrelu_qsw256_s3",
            "heads_per_group": 16,
            "activation": "sqrelu",
            "w_bias_init": 0.125,
            "relu_leaky_steps": 0,
            "relu_leaky_slope": 0.0,
            "mlp_bottleneck": 256,
            "q_only_mlp": True,
            "adapter_type": "swiglu",
        },
        # 4. R=8 ReLU + Direct-Out Q SwiGLU (5120 -> 256 -> R*D+R, no 5120 down-proj)
        {
            **base_common,
            "name": "w8_d32_fp8_r8_relu_dirq256_s3",
            "heads_per_group": 8,
            "activation": "relu",
            "w_bias_init": 32 ** -0.5,
            "mlp_bottleneck": 256,
            "q_only_mlp": True,
            "adapter_type": "direct_swiglu",
        },
        # 5. R=8 ReLU + Direct-Out Q(256) + Direct-Out K(128 -> 32) SwiGLU
        {
            **base_common,
            "name": "w8_d32_fp8_r8_relu_dirqk256_128_s3",
            "heads_per_group": 8,
            "activation": "relu",
            "w_bias_init": 32 ** -0.5,
            "mlp_bottleneck": 256,
            "k_mlp_bottleneck": 128,
            "separate_qk_mlp": True,
            "q_only_mlp": False,
            "adapter_type": "direct_swiglu",
        },
        # 6. Hero combo: R=16 ReGLU + Direct-Out Q(256) + Direct-Out K(128 -> 32) SwiGLU
        {
            **base_common,
            "name": "w8_d32_fp8_r16_reglu_dirqk256_128_s3",
            "heads_per_group": 16,
            "activation": "reglu",
            "w_bias_init": 0.125,
            "mlp_bottleneck": 256,
            "k_mlp_bottleneck": 128,
            "separate_qk_mlp": True,
            "q_only_mlp": False,
            "adapter_type": "direct_swiglu",
        },
    ]


def build_wave8_reglu_direct_qk_s3_polish_specs() -> List[Dict[str, object]]:
    """Matching 64K polish suite for `wave8_reglu_direct_qk_s3_lab` (`--init-from-dir` warmstart)."""
    polish: List[Dict[str, object]] = []
    for base in build_wave8_reglu_direct_qk_s3_lab_specs():
        sp = dict(base)
        sp["head_dropout"] = 0.0
        sp["relu_leaky_steps"] = 0
        sp["relu_leaky_slope"] = 0.0
        sp["w_balance_reg"] = 0.005
        sp["head_decorr_reg"] = 0.005
        sp["head_decorr_anneal_frac"] = 0.50
        sp["relu_dead_reg"] = 0.005
        sp["lr"] = 1e-3
        polish.append(sp)
    return polish


def build_wave8b_direct_qk_reglu_s3_lab_specs() -> List[Dict[str, object]]:
    """Wave 8B: All-Contender Direct-Out SwiGLU Q+K + Fixed ReGLU (zero leaky exploit) Lab.

    Directly builds on Wave-8 step-60 breakthrough (`R=8 dirqk256_128` beat Wave-7 `R=16 qsw256`
    by -0.069 KL @ 128K!) and fixes the `leaky_reglu` negative-branch exploit (`relu_leaky_steps=0`,
    `w_bias_init=0.25`, `relu_dead_reg=0.05`).
    """
    base_common: Dict[str, object] = {
        "key_dim": 32,
        "rope_mode": "high_freq",
        "rope_dim": 8,
        "rope_max_wavelength": 2048.0,
        "w_balance_reg": 0.02,
        "head_decorr_reg": 0.015,
        "head_decorr_anneal_frac": 0.60,
        "relu_leaky_steps": 80,
        "relu_leaky_slope": 0.05,
        "relu_dead_reg": 0.02,
        "head_dropout": 0.10,
        "head_dropout_anneal_frac": 0.70,
        "input_shift": 3,
        "k_quant_mode": "none",
        "lr": 3e-3,
        "mlp_bottleneck": 256,
        "k_mlp_bottleneck": 128,
        "separate_qk_mlp": True,
        "q_only_mlp": False,
        "adapter_type": "direct_swiglu",
    }
    return [
        # 1. Proven step-60 champion: R=8 ReLU + DirectSwiGLU Q(256)+K(128) (32 B/tok)
        {
            **base_common,
            "name": "w8b_d32_fp8_r8_relu_dirqk256_128_s3",
            "heads_per_group": 8,
            "activation": "relu",
            "w_bias_init": 32 ** -0.5,
        },
        # 2. Hero quality contender: R=16 ReLU + DirectSwiGLU Q(256)+K(128) (32 B/tok)
        {
            **base_common,
            "name": "w8b_d32_fp8_r16_relu_dirqk256_128_s3",
            "heads_per_group": 16,
            "activation": "relu",
            "w_bias_init": 32 ** -0.5,
        },
        # 3. Hero 16 B/tok contender: D=32 INT4 QAT R=16 ReLU + DirectSwiGLU Q(256)+K(128)
        {
            **base_common,
            "name": "w8b_d32_i4_r16_relu_dirqk256_128_s3",
            "heads_per_group": 16,
            "activation": "relu",
            "w_bias_init": 32 ** -0.5,
            "k_quant_mode": "int4_static_p995",
        },
        # 4. K-side capacity scaling: R=8 ReLU + DirectSwiGLU Q(256)+K(256)
        {
            **base_common,
            "name": "w8b_d32_fp8_r8_relu_dirqk256_256_s3",
            "heads_per_group": 8,
            "activation": "relu",
            "w_bias_init": 32 ** -0.5,
            "k_mlp_bottleneck": 256,
        },
        # 5. Fixed ReGLU R=8 (4 pairs) + DirectSwiGLU Q(256)+K(128): NO leaky exploit
        {
            **base_common,
            "name": "w8b_d32_fp8_r8_reglu_dirqk256_128_s3",
            "heads_per_group": 8,
            "activation": "reglu",
            "w_bias_init": 0.25,
            "relu_leaky_steps": 0,
            "relu_leaky_slope": 0.0,
            "relu_dead_reg": 0.05,
        },
        # 6. Fixed ReGLU R=16 (8 pairs) + DirectSwiGLU Q(256)+K(128): NO leaky exploit
        {
            **base_common,
            "name": "w8b_d32_fp8_r16_reglu_dirqk256_128_s3",
            "heads_per_group": 16,
            "activation": "reglu",
            "w_bias_init": 0.25,
            "relu_leaky_steps": 0,
            "relu_leaky_slope": 0.0,
            "relu_dead_reg": 0.05,
        },
    ]


def build_wave8b_direct_qk_reglu_s3_polish_specs() -> List[Dict[str, object]]:
    """Matching 64K polish suite for `wave8b_direct_qk_reglu_s3_lab`."""
    polish: List[Dict[str, object]] = []
    for base in build_wave8b_direct_qk_reglu_s3_lab_specs():
        sp = dict(base)
        sp["head_dropout"] = 0.0
        sp["relu_leaky_steps"] = 0
        sp["relu_leaky_slope"] = 0.0
        sp["w_balance_reg"] = 0.005
        sp["head_decorr_reg"] = 0.005
        sp["head_decorr_anneal_frac"] = 0.50
        sp["relu_dead_reg"] = 0.005
        sp["lr"] = 1e-3
        polish.append(sp)
    return polish


def build_wave8c_reglu_fair_and_dirqk_scale_s3_lab_specs() -> List[Dict[str, object]]:
    """Wave 8C: Fair-Init ReGLU (w_bias_init=1/D & 0.015, no step-0 KL explosion) + DirectSwiGLU Q/K Scaling.

    Tests two clean hypotheses:
      1. Does bilinear ReGLU beat ReLU once initial logits start at O(1) (step-0 KL ~4 instead of 45-53)?
      2. How far does DirectSwiGLU Q+K scale at R=16 (B_k=256, B_q=512, and 16 B/tok INT4 B_k=256)?
    """
    base_common: Dict[str, object] = {
        "key_dim": 32,
        "rope_mode": "high_freq",
        "rope_dim": 8,
        "rope_max_wavelength": 2048.0,
        "w_balance_reg": 0.02,
        "head_decorr_reg": 0.015,
        "head_decorr_anneal_frac": 0.60,
        "relu_leaky_steps": 80,
        "relu_leaky_slope": 0.05,
        "relu_dead_reg": 0.02,
        "head_dropout": 0.10,
        "head_dropout_anneal_frac": 0.70,
        "input_shift": 3,
        "k_quant_mode": "none",
        "lr": 3e-3,
        "mlp_bottleneck": 256,
        "k_mlp_bottleneck": 128,
        "separate_qk_mlp": True,
        "q_only_mlp": False,
        "adapter_type": "direct_swiglu",
    }
    return [
        # 1. Fair-init ReGLU R=8 (4 pairs, w_bias_init=1/32): direct A/B vs w8b R=8 ReLU
        {
            **base_common,
            "name": "w8c_d32_fp8_r8_reglu_w003_dirqk256_128_s3",
            "heads_per_group": 8,
            "activation": "reglu",
            "w_bias_init": 1.0 / 32.0,
            "relu_leaky_steps": 0,
            "relu_leaky_slope": 0.0,
            "relu_dead_reg": 0.05,
        },
        # 2. Fair-init ReGLU R=16 (8 pairs, w_bias_init=1/32): direct A/B vs w8b R=16 ReLU
        {
            **base_common,
            "name": "w8c_d32_fp8_r16_reglu_w003_dirqk256_128_s3",
            "heads_per_group": 16,
            "activation": "reglu",
            "w_bias_init": 1.0 / 32.0,
            "relu_leaky_steps": 0,
            "relu_leaky_slope": 0.0,
            "relu_dead_reg": 0.05,
        },
        # 3. Conservative fair-init ReGLU R=16 (w_bias_init=0.015, small w_proj): guarantees zero overshoot
        {
            **base_common,
            "name": "w8c_d32_fp8_r16_reglu_w0015_dirqk256_128_s3",
            "heads_per_group": 16,
            "activation": "reglu",
            "w_bias_init": 0.015,
            "w_proj_init_std": 1e-3,
            "relu_leaky_steps": 0,
            "relu_leaky_slope": 0.0,
            "relu_dead_reg": 0.05,
        },
        # 4. SOTA K-scaling: R=16 ReLU + DirectSwiGLU Q(256)+K(256) (32 B/tok)
        {
            **base_common,
            "name": "w8c_d32_fp8_r16_relu_dirqk256_256_s3",
            "heads_per_group": 16,
            "activation": "relu",
            "w_bias_init": 32 ** -0.5,
            "k_mlp_bottleneck": 256,
        },
        # 5. Upper Q+K capacity ceiling: R=16 ReLU + DirectSwiGLU Q(512)+K(256) (32 B/tok)
        {
            **base_common,
            "name": "w8c_d32_fp8_r16_relu_dirqk512_256_s3",
            "heads_per_group": 16,
            "activation": "relu",
            "w_bias_init": 32 ** -0.5,
            "mlp_bottleneck": 512,
            "k_mlp_bottleneck": 256,
        },
        # 6. 16 B/tok Hero scaling: D=32 INT4 R=16 ReLU + DirectSwiGLU Q(256)+K(256)
        {
            **base_common,
            "name": "w8c_d32_i4_r16_relu_dirqk256_256_s3",
            "heads_per_group": 16,
            "activation": "relu",
            "w_bias_init": 32 ** -0.5,
            "k_mlp_bottleneck": 256,
            "k_quant_mode": "int4_static_p995",
        },
    ]


def build_wave8c_reglu_fair_and_dirqk_scale_s3_polish_specs() -> List[Dict[str, object]]:
    """Matching 64K polish suite for `wave8c_reglu_fair_and_dirqk_scale_s3_lab`."""
    polish: List[Dict[str, object]] = []
    for base in build_wave8c_reglu_fair_and_dirqk_scale_s3_lab_specs():
        sp = dict(base)
        sp["head_dropout"] = 0.0
        sp["relu_leaky_steps"] = 0
        sp["relu_leaky_slope"] = 0.0
        sp["w_balance_reg"] = 0.005
        sp["head_decorr_reg"] = 0.005
        sp["head_decorr_anneal_frac"] = 0.50
        sp["relu_dead_reg"] = 0.005
        sp["lr"] = 1e-3
        polish.append(sp)
    return polish


def build_wave9_balancing_ablation_s3_lab_specs() -> List[Dict[str, object]]:
    """Wave 9: Clean 8-arm balancing ablation on D=32 FP8 R=8 ReLU DirectSwiGLU Q(256)+K(256) shift=3.

    Identical architecture, seed, LR, and batches across all 8 students:
      Group A — Minimalist / Single-Term Alternatives:
        1. `w9_ab0_bare_0tricks`:    0 tricks (pure naked ReLU; allow_raw_relu=True).
        2. `w9_ab1_leaky_only`:      LeakyReLU warmup only (60 steps, 0.05->0; zero aux losses).
        3. `w9_ab2_contrib_kl_only`: Single-term contribution-sum KL balance only (0.02, softplus).
        4. `w9_ab3_contrib_l2_only`: Single-term contribution-sum L2/CV^2 balance only (0.05, softplus).
      Group B — Old 5-Trick Bundle Leave-One-Out:
        5. `w9_ab4_old_full5`:       Current Wave-8B 5-trick bundle (control).
        6. `w9_ab5_old_no_wbal`:     Old 5 minus `w_balance_reg`.
        7. `w9_ab6_old_no_decorr`:   Old 5 minus `head_decorr_reg`.
        8. `w9_ab7_old_no_hdrop`:    Old 5 minus `head_dropout`.
    """
    base_bare: Dict[str, object] = {
        "key_dim": 32,
        "heads_per_group": 8,
        "activation": "relu",
        "w_bias_init": 32 ** -0.5,
        "rope_mode": "high_freq",
        "rope_dim": 8,
        "rope_max_wavelength": 2048.0,
        "w_balance_reg": 0.0,
        "head_decorr_reg": 0.0,
        "head_decorr_anneal_frac": 0.0,
        "relu_leaky_steps": 0,
        "relu_leaky_slope": 0.0,
        "relu_dead_reg": 0.0,
        "contrib_balance_reg": 0.0,
        "contrib_balance_mode": "kl",
        "head_dropout": 0.0,
        "head_dropout_anneal_frac": 0.0,
        "input_shift": 3,
        "k_quant_mode": "none",
        "lr": 3e-3,
        "mlp_bottleneck": 256,
        "k_mlp_bottleneck": 256,
        "separate_qk_mlp": True,
        "q_only_mlp": False,
        "adapter_type": "direct_swiglu",
    }
    base_full5: Dict[str, object] = {
        **base_bare,
        "w_balance_reg": 0.02,
        "head_decorr_reg": 0.015,
        "head_decorr_anneal_frac": 0.60,
        "relu_leaky_steps": 80,
        "relu_leaky_slope": 0.05,
        "relu_dead_reg": 0.02,
        "head_dropout": 0.10,
        "head_dropout_anneal_frac": 0.70,
    }
    return [
        {**base_bare, "name": "w9_ab0_bare_0tricks", "allow_raw_relu": True},
        {
            **base_bare,
            "name": "w9_ab1_leaky_only",
            "relu_leaky_steps": 60,
            "relu_leaky_slope": 0.05,
        },
        {
            **base_bare,
            "name": "w9_ab2_contrib_kl_only",
            "contrib_balance_reg": 0.02,
            "contrib_balance_mode": "kl",
        },
        {
            **base_bare,
            "name": "w9_ab3_contrib_l2_only",
            "contrib_balance_reg": 0.05,
            "contrib_balance_mode": "l2",
        },
        {**base_full5, "name": "w9_ab4_old_full5"},
        {**base_full5, "name": "w9_ab5_old_no_wbal", "w_balance_reg": 0.0},
        {**base_full5, "name": "w9_ab6_old_no_decorr", "head_decorr_reg": 0.0},
        {**base_full5, "name": "w9_ab7_old_no_hdrop", "head_dropout": 0.0},
    ]


def build_poster_clean_r_shift_ablation_specs() -> List[Dict[str, object]]:
    """Suite A: Zero-confounder R scaling (incl. R=1) + predictive shift ablation on D=128.

    Every LSE arm shares identical architecture, init, data order, optimizer, and anti-collapse recipe
    (all multi-head regularizers auto-no-op at R=1), isolating:
      - Axis 1 (R scaling @ shift=4, D=128, LSE):  R in {1, 2, 4, 8, 16}
      - Axis 2 (shift ablation @ R=2, D=128, LSE): shift in {0, 1, 2, 3, 4} (shares shift=4 with Axis 1)
      - Cross-checks (0 extra Teacher cost):       shift=0 @ R=1 and R=16, plus ReLU @ D=128 R=16 shift=4
    """
    base_lse: Dict[str, object] = {
        "key_dim": 128,
        "heads_per_group": 2,
        "activation": "lse",
        "w_bias_init": 0.01 * (128 ** -0.5),
        "w_proj_init_std": 1e-3,
        "rope_mode": "legacy",
        "rope_dim": 64,
        "rope_theta": 10_000_000.0,
        "lse_tau_start": 4.0,
        "lse_tau_anneal_frac": 0.40,
        "lfb_gamma": 0.06,
        "w_balance_reg": 0.02,
        "head_decorr_reg": 0.015,
        "head_decorr_anneal_frac": 0.60,
        "head_dropout": 0.10,
        "head_dropout_anneal_frac": 0.70,
        "input_shift": 4,
        "k_quant_mode": "none",
        "lr": 3e-3,
        "mlp_bottleneck": 0,
    }
    base_relu: Dict[str, object] = {
        "key_dim": 128,
        "heads_per_group": 16,
        "activation": "relu",
        "w_bias_init": 128 ** -0.5,
        "rope_mode": "legacy",
        "rope_dim": 64,
        "rope_theta": 10_000_000.0,
        "w_balance_reg": 0.02,
        "head_decorr_reg": 0.015,
        "head_decorr_anneal_frac": 0.60,
        "relu_leaky_steps": 80,
        "relu_leaky_slope": 0.05,
        "relu_dead_reg": 0.02,
        "head_dropout": 0.10,
        "head_dropout_anneal_frac": 0.70,
        "input_shift": 4,
        "k_quant_mode": "none",
        "lr": 3e-3,
        "mlp_bottleneck": 0,
    }
    return [
        # Axis 1: Clean R scaling at production shift=4 (R in {1, 2, 4, 8, 16})
        {**base_lse, "name": "rs_d128_s4_r1", "heads_per_group": 1, "input_shift": 4},
        {**base_lse, "name": "rs_d128_s4_r2", "heads_per_group": 2, "input_shift": 4},
        {**base_lse, "name": "rs_d128_s4_r4", "heads_per_group": 4, "input_shift": 4},
        {**base_lse, "name": "rs_d128_s4_r8", "heads_per_group": 8, "input_shift": 4},
        {**base_lse, "name": "rs_d128_s4_r16", "heads_per_group": 16, "input_shift": 4},
        # Axis 2: Clean predictive shift ablation at production R=2 (shift in {0, 1, 2, 3}; shares shift=4 above)
        {**base_lse, "name": "rs_d128_s0_r2", "heads_per_group": 2, "input_shift": 0},
        {**base_lse, "name": "rs_d128_s1_r2", "heads_per_group": 2, "input_shift": 1},
        {**base_lse, "name": "rs_d128_s2_r2", "heads_per_group": 2, "input_shift": 2},
        {**base_lse, "name": "rs_d128_s3_r2", "heads_per_group": 2, "input_shift": 3},
        # Cross-checks: shift=0 R={1, 8, 16} + R=1 ReLU vs pure dot + ReLU vs LSE at D=128 R=16 shift=4
        {**base_lse, "name": "rs_d128_s0_r1", "heads_per_group": 1, "input_shift": 0},
        {**base_lse, "name": "rs_d128_s0_r8", "heads_per_group": 8, "input_shift": 0},
        {**base_lse, "name": "rs_d128_s0_r16", "heads_per_group": 16, "input_shift": 0},
        {**base_relu, "name": "rs_d128_s4_r1_relu", "heads_per_group": 1, "input_shift": 4},
        {**base_relu, "name": "rs_d128_s4_r16_relu", "heads_per_group": 16, "input_shift": 4},
    ]


def build_deployed_l4_d128_mixlse_specs() -> List[Dict[str, object]]:
    """Single-student spec matching production `l4_d128_polished_45M_64k.pt` for exact per-layer eval."""
    return [
        {
            "name": "deployed_l4_d128_s4_r2_mixlse",
            "key_dim": 128,
            "heads_per_group": 2,
            "activation": "mix_lse",
            "w_bias_init": 128 ** -0.5,
            "rope_mode": "legacy",
            "rope_dim": 64,
            "rope_theta": 10_000_000.0,
            "input_shift": 4,
            "k_quant_mode": "none",
            "lr": 3e-3,
            "mlp_bottleneck": 0,
        }
    ]


def build_conv_cal_r2_d128_specs() -> List[Dict[str, object]]:
    """8-arm R=2 D=128 convergence & recipe calibration suite designed for 2 x (4xH200) DDP.

    Slot A (GPUs 0-3, 4xDDP): LR {3e-3, 1.5e-3} + mass_weighted KL + s0 oracle ceiling
      - cal_s4_r2_lr3e3_unw
      - cal_s4_r2_lr15e4_unw
      - cal_s4_r2_lr3e3_mw
      - cal_s0_r2_lr15e4_unw
    Slot B (GPUs 4-7, 4xDDP): s3 predictive overlap + LR 7.5e-4 + mix_lse mass-weighted
      - cal_s3_r2_lr15e4_unw
      - cal_s3_r2_lr3e3_mw
      - cal_s4_r2_lr75e5_unw
      - cal_s4_r2_mixlse_mw
    """
    base: Dict[str, object] = {
        "key_dim": 128,
        "heads_per_group": 2,
        "activation": "lse",
        "w_bias_init": 128 ** -0.5,
        "rope_mode": "legacy",
        "rope_dim": 64,
        "rope_theta": 10_000_000.0,
        "k_quant_mode": "none",
        "mlp_bottleneck": 0,
    }
    return [
        # --- Slot A (GPUs 0-3) ---
        {**base, "name": "cal_s4_r2_lr3e3_unw", "input_shift": 4, "lr": 3e-3, "kl_weighting": "unweighted"},
        {**base, "name": "cal_s4_r2_lr15e4_unw", "input_shift": 4, "lr": 1.5e-3, "kl_weighting": "unweighted"},
        {**base, "name": "cal_s4_r2_lr3e3_mw", "input_shift": 4, "lr": 3e-3, "kl_weighting": "mass_weighted"},
        {**base, "name": "cal_s0_r2_lr15e4_unw", "input_shift": 0, "lr": 1.5e-3, "kl_weighting": "unweighted"},
        # --- Slot B (GPUs 4-7) ---
        {**base, "name": "cal_s3_r2_lr15e4_unw", "input_shift": 3, "lr": 1.5e-3, "kl_weighting": "unweighted"},
        {**base, "name": "cal_s3_r2_lr3e3_mw", "input_shift": 3, "lr": 3e-3, "kl_weighting": "mass_weighted"},
        {**base, "name": "cal_s4_r2_lr75e5_unw", "input_shift": 4, "lr": 7.5e-4, "kl_weighting": "unweighted"},
        {**base, "name": "cal_s4_r2_mixlse_mw", "input_shift": 4, "activation": "mix_lse", "lr": 3e-3, "kl_weighting": "mass_weighted"},
    ]


def build_poster_clean_d_scaling_ablation_specs() -> List[Dict[str, object]]:
    """Zero-confounder key-dimension (D) scaling ablation across oracle (shift=0) & predictive (shift=4).

    10 arms sharing ONE frozen Teacher forward (`D in {16, 32, 64, 128, 256} x shift in {0, 4}`):
      - Fixed production `R=2`, `activation='mix_lse'` (naturally balanced, zero dead heads, zero aux regularizers)
      - Variance-invariant init `w_bias_init = D ** -0.5` and 50/50 RoPE split `rope_dim = D // 2`
      - Production `mass_weighted` KL + `lr=3e-3` + `muon_min_dim=32` (so `D=16` `wk [64, 5120]` stays in Muon)
      - All 10 arms hit `shared_p_stripe_multi_student_kl` fast-kl path and save BF16/EMA checkpoints for
        post-training iso-bandwidth (`BF16 / FP8 / Hadamard-INT4`) quantization evaluation.
    """
    specs: List[Dict[str, object]] = []
    for input_shift in (0, 4):
        for key_dim in (16, 32, 64, 128, 256):
            specs.append(
                {
                    "name": f"ds_d{key_dim}_s{input_shift}_r2",
                    "key_dim": key_dim,
                    "rope_dim": key_dim // 2,
                    "heads_per_group": 2,
                    "activation": "mix_lse",
                    "w_bias_init": key_dim ** -0.5,
                    "rope_mode": "legacy",
                    "rope_theta": 10_000_000.0,
                    "input_shift": input_shift,
                    "kl_weighting": "mass_weighted",
                    "k_quant_mode": "none",
                    "lr": 3e-3,
                    "mlp_bottleneck": 0,
                    "muon_min_dim": 32,
                }
            )
    return specs


def build_suite_e_arch_and_recipe_specs() -> List[Dict[str, object]]:
    """First-principles component ablation suite (12 arms, all s4 anchored on D=128 R=2 mix_lse).

    Tests every individual architectural & training choice ('why do we carry X?'):
      - Activation: mix_lse vs lse vs relu vs max
      - Loss weighting: mass_weighted vs unweighted KL
      - RoPE: rope_dim=64 vs NoPE (0) vs full RoPE (128), plus D=64 rope=64 (L3 OOD hypothesis test)
      - Systems cache compression: per_group_k=False (4x smaller K-cache) & layer_share_stride=2 (2x)
      - Normalization & Optimizer: k_rms_norm=False (LayerNorm) & pure AdamW (muon_min_dim=100000)
    """
    base: Dict[str, object] = {
        "key_dim": 128,
        "rope_dim": 64,
        "heads_per_group": 2,
        "activation": "mix_lse",
        "w_bias_init": 128 ** -0.5,
        "rope_mode": "legacy",
        "rope_theta": 10_000_000.0,
        "input_shift": 4,
        "kl_weighting": "mass_weighted",
        "k_quant_mode": "none",
        "lr": 3e-3,
        "mlp_bottleneck": 0,
        "muon_min_dim": 32,
        "per_group_k": True,
        "layer_share_stride": 1,
        "k_rms_norm": True,
        "q_rms_norm": True,
    }
    return [
        {**base, "name": "ab_anchor_d128_mixlse"},
        {**base, "name": "ab_act_lse", "activation": "lse"},
        {**base, "name": "ab_act_relu", "activation": "relu"},
        {**base, "name": "ab_act_max", "activation": "max"},
        {**base, "name": "ab_kl_unweighted", "kl_weighting": "unweighted"},
        {**base, "name": "ab_d128_rope0", "rope_mode": "none", "rope_dim": 0},
        {**base, "name": "ab_d128_rope128", "rope_dim": 128},
        {**base, "name": "ab_d64_rope64", "key_dim": 64, "rope_dim": 64, "w_bias_init": 64 ** -0.5},
        {**base, "name": "ab_shared_k_g1", "per_group_k": False},
        {**base, "name": "ab_layer_share2", "layer_share_stride": 2},
        {**base, "name": "ab_k_layernorm", "k_rms_norm": False},
        {**base, "name": "ab_adamw_only", "muon_min_dim": 100_000},
    ]


def build_suite_f_longctx_pose_and_qat_specs() -> List[Dict[str, object]]:
    """Long-context PoSE extrapolation, INT4 static QAT, and nonlinear shift=4 query adapter (8 arms)."""
    base: Dict[str, object] = {
        "key_dim": 128,
        "rope_dim": 64,
        "heads_per_group": 2,
        "activation": "mix_lse",
        "w_bias_init": 128 ** -0.5,
        "rope_mode": "legacy",
        "rope_theta": 10_000_000.0,
        "input_shift": 4,
        "kl_weighting": "mass_weighted",
        "k_quant_mode": "none",
        "lr": 3e-3,
        "mlp_bottleneck": 0,
        "muon_min_dim": 32,
    }
    pose = {"rope_mode": "pose_full", "pose_target_len": 131072, "pose_prob": 0.75}
    return [
        # 1-4: PoSE 131K controlled A/B across D={64, 128, 256} (s4) and D=128 (s0)
        {**base, **pose, "name": "pf_d64_s4_pose", "key_dim": 64, "rope_dim": 32, "w_bias_init": 64 ** -0.5},
        {**base, **pose, "name": "pf_d128_s4_pose"},
        {**base, **pose, "name": "pf_d256_s4_pose", "key_dim": 256, "rope_dim": 128, "w_bias_init": 256 ** -0.5},
        {**base, **pose, "name": "pf_d128_s0_pose", "input_shift": 0},
        # 5-6: Pure static INT4 QAT (no Hadamard needed at serving) vs PTQ
        {**base, "name": "pf_d128_s4_qat_int4", "k_quant_mode": "int4_static_p995"},
        {**base, "name": "pf_d256_s4_qat_int4", "key_dim": 256, "rope_dim": 128, "w_bias_init": 256 ** -0.5, "k_quant_mode": "int4_static_p995"},
        # 7-8: Nonlinear DirectSwiGLU query predictor (zero extra K-cache bytes) testing shift=4 floor
        {**base, "name": "pf_d128_s4_dirswiglu512", "adapter_type": "direct_swiglu", "mlp_bottleneck": 512, "q_only_mlp": True},
        {**base, **pose, "name": "pf_d128_s4_pose_dirswiglu512", "adapter_type": "direct_swiglu", "mlp_bottleneck": 512, "q_only_mlp": True},
    ]


def build_suite_g_64k_polish_specs() -> List[Dict[str, object]]:
    """40-step 64K polish completing the 2x2 extrapolation matrix (bare/PoSE x 16K/64K polish)."""
    base: Dict[str, object] = {
        "heads_per_group": 2,
        "activation": "mix_lse",
        "rope_mode": "legacy",
        "rope_theta": 10_000_000.0,
        "input_shift": 4,
        "kl_weighting": "mass_weighted",
        "k_quant_mode": "none",
        "lr": 1e-3,
        "mlp_bottleneck": 0,
        "muon_min_dim": 32,
    }
    pose = {"rope_mode": "pose_full", "pose_target_len": 131072, "pose_prob": 0.5}
    return [
        {**base, "name": "pol_d64_s4_bare", "warmstart_from": "suite_d_scaling/ds_d64_s4_r2", "key_dim": 64, "rope_dim": 32, "w_bias_init": 64 ** -0.5},
        {**base, "name": "pol_d128_s4_bare", "warmstart_from": "suite_d_scaling/ds_d128_s4_r2", "key_dim": 128, "rope_dim": 64, "w_bias_init": 128 ** -0.5},
        {**base, "name": "pol_d256_s4_bare", "warmstart_from": "suite_d_scaling/ds_d256_s4_r2", "key_dim": 256, "rope_dim": 128, "w_bias_init": 256 ** -0.5},
        {**base, **pose, "name": "pol_d128_s4_pose", "warmstart_from": "suite_f_longctx_pose_and_qat/pf_d128_s4_pose", "key_dim": 128, "rope_dim": 64, "w_bias_init": 128 ** -0.5},
        {**base, **pose, "name": "pol_d256_s4_pose", "warmstart_from": "suite_f_longctx_pose_and_qat/pf_d256_s4_pose", "key_dim": 256, "rope_dim": 128, "w_bias_init": 256 ** -0.5},
        {**base, **pose, "name": "pol_d128_s0_pose", "warmstart_from": "suite_f_longctx_pose_and_qat/pf_d128_s0_pose", "key_dim": 128, "rope_dim": 64, "w_bias_init": 128 ** -0.5, "input_shift": 0},
    ]



class Track1Av2Engine:
    def __init__(
        self,
        model,
        att_layers: Sequence[int],
        students: Sequence[V2StudentSlot],
        stripe_q: int = 256,
        fast_kl: str = "auto",
    ) -> None:
        self.model = model
        self.text = getattr(model.model, "language_model", model.model)
        self.text_config = self.text.config
        self.att_layers = list(att_layers)
        self.att_index = {native: j for j, native in enumerate(self.att_layers)}
        self.num_layers = len(self.att_layers)
        self.students = list(students)
        self.stripe_q = int(stripe_q)
        self.fast_kl = str(fast_kl)
        self.key = f"track1a_v2_{id(self)}"
        ALL_ATTENTION_FUNCTIONS.register(self.key, self._attention)

        self.attn_inputs: Dict[int, Tensor] = {}
        self.layer_residuals: Dict[int, Tensor] = {}
        self.native_residuals: Dict[int, Tensor] = {}
        self.needed_shifts = sorted({int(st.input_shift) for st in self.students if int(st.input_shift) > 0})
        self.hooks = []
        hooked_native_res: set[int] = set()
        for j, native in enumerate(self.att_layers):
            self.hooks.append(self.text.layers[native].register_forward_pre_hook(self._make_res_hook(j), with_kwargs=True))
            self.hooks.append(self.text.layers[native].self_attn.register_forward_pre_hook(self._make_attn_hook(j), with_kwargs=True))
            for sh in self.needed_shifts:
                if sh != 4 and native >= sh:
                    src_l = native - sh
                    if src_l not in hooked_native_res:
                        hooked_native_res.add(src_l)
                        self.hooks.append(
                            self.text.layers[src_l].register_forward_pre_hook(
                                self._make_native_res_hook(src_l), with_kwargs=True
                            )
                        )

        self.cu: Optional[Tensor] = None
        self.positions: Optional[Tensor] = None
        self.pos_i32: Optional[Tensor] = None
        self.starts: Optional[Tensor] = None
        self.starts_i32: Optional[Tensor] = None
        self.starts_cpu: Optional[np.ndarray] = None
        self.seg_ids: Optional[Tensor] = None
        self.backward = True
        self.eval_budgets: Tuple[int, ...] = ()
        self.val_losses: Dict[str, List[float]] = {}
        self.val_masses: Dict[str, Dict[int, List[float]]] = {}
        self.val_layer_losses: Dict[str, Dict[int, float]] = {}
        self.val_layer_masses: Dict[str, Dict[int, Dict[int, float]]] = {}

    def _make_res_hook(self, j: int):
        def _h(mod, a_args, a_kw):
            h = a_kw.get("hidden_states", a_args[0] if a_args else None)
            self.layer_residuals[j] = h[0].detach()
        return _h

    def _make_native_res_hook(self, native_l: int):
        def _h(mod, a_args, a_kw):
            h = a_kw.get("hidden_states", a_args[0] if a_args else None)
            self.native_residuals[native_l] = h[0].detach()
        return _h

    def _make_attn_hook(self, j: int):
        def _h(mod, a_args, a_kw):
            h = a_kw.get("hidden_states", a_args[0] if a_args else None)
            self.attn_inputs[j] = h[0].detach()
        return _h

    def _dense_attn(self, q: Tensor, k: Tensor, v: Tensor, scale: float) -> Tuple[Tensor, Tensor]:
        from torch.nn.attention.varlen import AuxRequest, varlen_attn

        n = q.shape[1]
        assert self.cu is not None
        out, lse = varlen_attn(
            q.transpose(0, 1).contiguous(),
            k.transpose(0, 1).contiguous(),
            v.transpose(0, 1).contiguous(),
            self.cu,
            self.cu,
            self.max_seg,
            self.max_seg,
            window_size=(-1, 0),
            scale=scale,
            return_aux=AuxRequest(lse=True),
        )
        if lse.shape[0] == n and lse.shape[1] == q.shape[0]:
            lse = lse.transpose(0, 1).contiguous()
        return out, lse.float()

    def _can_use_fast_shared_stripe(self, st: V2StudentSlot, r_s: int, b_lfb_gr: Optional[Tensor]) -> bool:
        if not self.backward or self.fast_kl == "off":
            return False
        if r_s != 2:
            return False
        if st.wrapper.cfg.activation not in ("lse", "mix_lse", "relu", "max"):
            return False
        if b_lfb_gr is not None or st.lfb_bias is not None:
            return False
        if st.current_gumbel_sigma > 0.0 or st.current_rdrop > 0.0:
            return False
        if st.teacher_pow != 1.0 or st.current_lse_tau != 1.0:
            return False
        return True

    def _attention(
        self,
        module,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        attention_mask: Optional[Tensor],
        scaling: float,
        **kwargs,
    ) -> Tuple[Tensor, None]:
        j = self.att_index[module.layer_idx]
        q_t = query[0]
        k_t = key[0]
        v_t = value[0]
        attn_out, lse = self._dense_attn(q_t, k_t, v_t, scaling)

        n = q_t.shape[1]
        device = q_t.device
        x_k = self.attn_inputs.pop(j)
        native_l = self.att_layers[j]
        x_q_by_shift: Dict[int, Tensor] = {0: x_k}
        for sh in self.needed_shifts:
            if sh == 4:
                if j > 0:
                    prev_res = self.layer_residuals.pop(j - 1, None)
                    x_q_by_shift[4] = (
                        self.text.layers[native_l].input_layernorm(prev_res).detach()
                        if prev_res is not None
                        else x_k
                    )
                else:
                    x_q_by_shift[4] = x_k
            elif native_l >= sh and (native_l - sh) in self.native_residuals:
                # Exact match to sglang_qwen38_sparse.py _maybe_launch_predictive_idx:
                # target_attn.input_layernorm(residual entering layer native_l - sh)
                src_res = self.native_residuals.pop(native_l - sh)
                x_q_by_shift[sh] = self.text.layers[native_l].input_layernorm(src_res).detach()
                del src_res
            else:
                x_q_by_shift[sh] = x_k
        if 4 not in self.needed_shifts:
            self.layer_residuals.pop(j, None)

        assert self.positions is not None and self.starts is not None and self.seg_ids is not None
        assert self.pos_i32 is not None and self.starts_i32 is not None
        pos = self.positions
        starts = self.starts
        sink = 4
        local = 124
        layer_weight = 1.0 / float(self.num_layers)

        # Eval tail mass setup
        p_tail = None
        q_tail_idx = None
        a, b = 0, 0
        if not self.backward and self.eval_budgets:
            cu_list = self.cu.tolist()
            lens = [cu_list[i + 1] - cu_list[i] for i in range(len(cu_list) - 1)]
            best_seg = int(max(range(len(lens)), key=lambda idx: lens[idx]))
            a, b = cu_list[best_seg], cu_list[best_seg + 1]
            seg_len = b - a
            if seg_len > sink + local + 64:
                n_q_eval = min(64, seg_len - (sink + local))
                lo = a + int(seg_len * 0.5)
                hi = b - 1
                q_tail_idx = torch.linspace(lo, hi, steps=n_q_eval, device=device).long().unique()
                p_tail = _exact_teacher_probs_for_queries(
                    q_t,
                    k_t,
                    q_tail_idx,
                    a,
                    b,
                    scaling,
                )

        # Project all students for layer j
        st_states = []
        fast_sds = []
        slow_sds = []
        for st in self.students:
            xq_in = x_q_by_shift.get(st.input_shift, x_k)
            with torch.set_grad_enabled(self.backward):
                qp, kp, wp = st.wrapper.project_layer(
                    j,
                    xq_in,
                    x_k,
                    pos,
                    cu_seqlens=self.cu,
                    pose_generator=st.pose_generator if self.backward else None,
                )
            n_s, g_s, r_s, d_s = qp.shape
            # Optional non-learned LFB bias [G, R] fp32
            b_lfb_gr: Optional[Tensor] = None
            if self.backward and st.lfb_bias is not None and st.current_lfb_scale > 0.0:
                b_lfb_gr = (st.lfb_bias[j] * float(st.current_lfb_scale)).contiguous()
            is_fast = self._can_use_fast_shared_stripe(st, r_s, b_lfb_gr)
            sd: Dict[str, object] = {
                "st": st,
                "qp": qp,
                "kp": kp,
                "wp": wp,
                "g": g_s,
                "r": r_s,
                "d": d_s,
                "b_lfb_gr": b_lfb_gr,
                "is_fast": is_fast,
            }
            if not is_fast:
                sd["qf_bf16"] = qp.detach().permute(1, 2, 0, 3).to(torch.bfloat16).contiguous()
                sd["kf_bf16"] = (
                    kp.detach().permute(1, 0, 2)
                    if kp.ndim == 3
                    else kp.detach().unsqueeze(0).expand(g_s, -1, -1)
                ).to(torch.bfloat16).contiguous()
                sd["wf"] = wp.detach().permute(1, 2, 0).float().contiguous()
                sd["gq"] = torch.zeros((g_s, r_s, n_s, d_s), device=device, dtype=torch.float32) if self.backward else None
                sd["gk"] = torch.zeros((g_s, n_s, d_s), device=device, dtype=torch.float32) if self.backward else None
                sd["gw"] = torch.zeros((g_s, r_s, n_s), device=device, dtype=torch.float32) if self.backward else None
                sd["total_kl"] = torch.zeros((), device=device, dtype=torch.float64)
                slow_sds.append(sd)
            else:
                fast_sds.append(sd)
            st_states.append(sd)

        # Fast path: shared-teacher cuBLAS FP32-out + zero-spill Triton kernel for R=2 students
        if fast_sds:
            kl_inputs: List[StudentKLInput] = []
            for sd in fast_sds:
                st = sd["st"]  # type: ignore[assignment]
                g_s = int(sd["g"])  # type: ignore[arg-type]
                is_unw = st.kl_weighting == "unweighted"
                g_scale = layer_weight if is_unw else (layer_weight / float(g_s * n))
                act_name = st.wrapper.cfg.activation
                neg_slope = float(st.current_relu_neg_slope) if act_name == "relu" else 0.0
                sc_mode_name = "linear" if act_name == "relu" else act_name
                kl_inputs.append(
                    StudentKLInput(
                        q=sd["qp"].detach().to(torch.bfloat16),
                        k=sd["kp"].detach().to(torch.bfloat16),
                        w=sd["wp"].detach().float(),
                        grad_scale=g_scale,
                        rel_bias=None,
                        negative_slope=neg_slope,
                        score_mode=sc_mode_name,
                        unweighted_kl=is_unw,
                    )
                )
            fast_res = shared_p_stripe_multi_student_kl(
                q_t,
                k_t,
                lse,
                self.starts_i32,
                self.pos_i32,
                kl_inputs,
                sink=sink,
                local=local,
                starts_cpu=self.starts_cpu,
                stripe_q=max(1024, self.stripe_q),
            )
            for sd, (loss_f64, dq_f32, dk_f32, dw_f32, _drb) in zip(fast_sds, fast_res):
                sd["fast_kl_val"] = loss_f64
                sd["fast_dq"] = dq_f32
                sd["fast_dk"] = dk_f32
                sd["fast_dw"] = dw_f32

        # Fallback / eval path: arbitrary R, dynamic balancing hooks, or eval with exact Mass@K & head-share
        total_valid_gpu = torch.zeros((), device=device, dtype=torch.float64)
        if slow_sds:
            for qs in range(0, n, self.stripe_q):
                qe = min(n, qs + self.stripe_q)
                klen = qe
                p_s = compute_teacher_p_stripe(q_t, k_t, lse, qs, qe, scaling, klen=klen)
                q_idx = torch.arange(qs, qe, device=device)[:, None]
                k_idx = torch.arange(0, klen, device=device)[None, :]
                q_start = starts[qs:qe][:, None]
                q_pos = pos[qs:qe][:, None]
                k_pos = pos[:klen][None, :]
                nl_mask = (k_idx >= q_start) & (k_idx <= q_idx) & (k_pos >= sink) & (k_pos <= q_pos - local)
                p_nl = torch.where(nl_mask[None, :, :], p_s, torch.zeros_like(p_s))
                mass = p_nl.sum(dim=-1, keepdim=True)
                valid_q_b = mass > 1e-6
                del p_s
                total_valid_gpu = total_valid_gpu + valid_q_b.double().sum()
                p_nl_norm = torch.where(valid_q_b, p_nl / mass.clamp_min(1e-12), torch.zeros_like(p_nl)).contiguous()
                del p_nl, mass
                valid_q = valid_q_b.squeeze(-1).float().contiguous()
                h_p = (p_nl_norm * torch.log(p_nl_norm.clamp_min(1e-12))).sum(dim=-1).contiguous()
                del valid_q_b
                qlen = qe - qs

                for sd in slow_sds:
                    st: V2StudentSlot = sd["st"]  # type: ignore[assignment]
                    g_s, r_s, d_s = int(sd["g"]), int(sd["r"]), int(sd["d"])  # type: ignore[arg-type]
                    q_s_bf16 = sd["qf_bf16"][:, :, qs:qe, :].contiguous()
                    k_s_bf16 = sd["kf_bf16"][:, :klen, :]
                    w_s = sd["wf"][:, :, qs:qe].contiguous()

                    b_s: Optional[Tensor] = None
                    if sd["b_lfb_gr"] is not None:
                        b_s = sd["b_lfb_gr"][:, :, None].expand(g_s, r_s, qlen).contiguous()
                    if self.backward and st.current_gumbel_sigma > 0.0 and r_s > 1:
                        u_rnd = torch.rand((g_s, r_s, qlen), device=device, dtype=torch.float32).clamp_(1e-6, 1.0 - 1e-6)
                        gumbel = -torch.log(-torch.log(u_rnd)) * float(st.current_gumbel_sigma)
                        # Zero-mean per query across R so total LSE magnitude doesn't shift
                        gumbel = gumbel - gumbel.mean(dim=1, keepdim=True)
                        b_s = gumbel.contiguous() if b_s is None else (b_s + gumbel).contiguous()

                    dots_bf16 = torch.bmm(
                        q_s_bf16.view(g_s, r_s * qlen, d_s),
                        k_s_bf16.transpose(1, 2),
                    ).view(g_s, r_s, qlen, klen).contiguous()

                    use_act = st.wrapper.cfg.activation
                    tau = float(st.current_lse_tau) if self.backward else 1.0
                    if self.backward and use_act == "relu" and st.current_relu_neg_slope > 0.0:
                        use_act = "leaky_relu"
                        tau = float(st.current_relu_neg_slope)
                    elif self.backward and use_act == "reglu" and st.current_relu_neg_slope > 0.0:
                        use_act = "leaky_reglu"
                        tau = float(st.current_relu_neg_slope)

                    w_s_eff, keep_u8 = apply_head_dropout(
                        w_s,
                        st.current_rdrop,
                        training=self.backward,
                        activation=use_act,
                        r_dim=1,
                    )

                    share_out: Optional[Tensor] = None
                    if st.share_sum_gpu is not None:
                        share_out = torch.empty((g_s, r_s, qlen), device=device, dtype=torch.float32)

                    if self.backward and st.teacher_pow != 1.0:
                        p_pow = torch.where(nl_mask[None, :, :], p_nl_norm.clamp_min(1e-12).pow(float(st.teacher_pow)), torch.zeros_like(p_nl_norm))
                        p_denom = p_pow.sum(dim=-1, keepdim=True).clamp_min(1e-12)
                        p_use = (p_pow / p_denom).contiguous()
                        h_use = (p_use * torch.log(p_use.clamp_min(1e-12))).sum(dim=-1).contiguous()
                    else:
                        p_use = p_nl_norm
                        h_use = h_p
                    row_kl, d_dots, dw_s, _ = fused_rhead_stripe_kl(
                        dots_bf16,
                        p_use,
                        valid_q,
                        h_use,
                        w_s_eff,
                        b_s,
                        keep_u8,
                        self.starts_i32,
                        self.pos_i32,
                        qs=qs,
                        sink=sink,
                        local=local,
                        activation=use_act,
                        lse_tau=tau,
                        z_cal_weight=0.0,
                        backward=self.backward,
                        share_out=share_out,
                    )
                    sd["total_kl"] = sd["total_kl"] + row_kl.double().sum()

                    if share_out is not None and st.share_sum_gpu is not None and st.share_cnt_gpu is not None:
                        # Mask by valid_q [G, QS]
                        st.share_sum_gpu[j] += (share_out * valid_q[:, None, :]).double().sum(dim=-1)
                        st.share_cnt_gpu[j] += valid_q.double().sum() / float(g_s)

                    if self.backward:
                        assert d_dots is not None and dw_s is not None
                        if keep_u8 is not None and use_act in ("relu", "leaky_relu", "reglu", "leaky_reglu", "sqrelu"):
                            keep_f = keep_u8.float()
                            min_k = 2.0 if use_act in ("reglu", "leaky_reglu") else 1.0
                            w_scale = keep_f * (float(r_s) / keep_f.sum(dim=1, keepdim=True).clamp_min(min_k))
                            sd["gw"][:, :, qs:qe] = dw_s * w_scale
                        else:
                            sd["gw"][:, :, qs:qe] = dw_s
                        dd_2d = d_dots.view(g_s, r_s * qlen, klen)
                        sd["gq"][:, :, qs:qe, :] = torch.bmm(dd_2d, k_s_bf16).float().view(g_s, r_s, qlen, d_s)
                        sd["gk"][:, :klen, :].add_(
                            torch.bmm(dd_2d.transpose(1, 2), q_s_bf16.view(g_s, r_s * qlen, d_s)).float()
                        )
                    del dots_bf16, d_dots, share_out
                del p_nl_norm, valid_q, h_p, nl_mask

        inv_valid_f64 = 1.0 / total_valid_gpu.clamp_min(1.0)
        grad_mult_f32 = (layer_weight * inv_valid_f64).to(torch.float32)
        for sd in st_states:
            st = sd["st"]
            if sd["is_fast"]:
                kl_val = sd["fast_kl_val"].to(torch.float32)
            else:
                kl_val = (sd["total_kl"] * inv_valid_f64).to(torch.float32)
            if self.backward:
                tensors: List[Tensor] = [sd["qp"], sd["kp"], sd["wp"]]
                if sd["is_fast"]:
                    grads: List[Tensor] = [
                        sd["fast_dq"].to(sd["qp"].dtype),
                        sd["fast_dk"].to(sd["kp"].dtype),
                        sd["fast_dw"].to(sd["wp"].dtype),
                    ]
                else:
                    gq_out = (sd["gq"] * grad_mult_f32).permute(2, 0, 1, 3).to(sd["qp"].dtype)
                    gk_raw = sd["gk"] * grad_mult_f32
                    gk_out = (
                        gk_raw.permute(1, 0, 2) if sd["kp"].ndim == 3 else gk_raw.sum(dim=0)
                    ).to(sd["kp"].dtype)
                    grads = [
                        gq_out,
                        gk_out,
                        (sd["gw"] * grad_mult_f32).permute(2, 0, 1).to(sd["wp"].dtype),
                    ]
                # Optional Query-Head Orthogonality Regularizer on strided tokens
                if st.current_ortho_weight > 0.0 and sd["r"] > 1:
                    with torch.enable_grad():
                        stride_o = max(1, n // 512)
                        q_sub = sd["qp"][::stride_o].float()  # [M, G, R, D]
                        q_hat = F.normalize(q_sub, dim=-1, eps=1e-6)
                        gram = torch.einsum("mgrd,mgsd->mgrs", q_hat, q_hat)
                        r_dim = sd["r"]
                        eye = torch.eye(r_dim, device=device, dtype=torch.float32)[None, None, :, :]
                        off = gram - eye
                        ortho_l = (off * off).sum(dim=(-1, -2)).mean() / float(r_dim * (r_dim - 1))
                    st.ortho_loss_gpu = st.ortho_loss_gpu + ortho_l.detach().double() * layer_weight
                    tensors.append(ortho_l)
                    grads.append(torch.tensor(float(st.current_ortho_weight) * layer_weight, device=device, dtype=torch.float32))
                # Optional subhead weight-gate balance penalty (prevents single subhead dominating w_r)
                if st.w_balance_weight > 0.0 and sd["r"] > 1:
                    with torch.enable_grad():
                        w_abs = sd["wp"].float().abs().mean(dim=0)  # [G, R]
                        w_norm = w_abs / w_abs.mean(dim=-1, keepdim=True).clamp_min(1e-4)
                        w_bal_l = (w_norm - 1.0).square().mean()
                    tensors.append(w_bal_l)
                    grads.append(torch.tensor(float(st.w_balance_weight) * layer_weight, device=device, dtype=torch.float32))
                # Principled Fix 1: Smooth KL(uniform || p) head-weight balance regularizer
                if st.w_balance_reg > 0.0 and sd["r"] > 1:
                    with torch.enable_grad():
                        w_kl_l = compute_w_balance_kl_loss(sd["wp"], activation=st.wrapper.cfg.activation)
                    if st.w_balance_loss_gpu is not None:
                        st.w_balance_loss_gpu = st.w_balance_loss_gpu + w_kl_l.detach().double() * layer_weight
                    tensors.append(w_kl_l)
                    grads.append(torch.tensor(float(st.w_balance_reg) * layer_weight, device=device, dtype=torch.float32))
                # Principled Fix 2a: Cosine-similarity query-head decorrelation regularizer
                if st.current_head_decorr_reg > 0.0 and sd["r"] > 1:
                    with torch.enable_grad():
                        decorr_l = compute_head_decorr_loss(sd["qp"], max_tokens=512)
                    if st.decorr_loss_gpu is not None:
                        st.decorr_loss_gpu = st.decorr_loss_gpu + decorr_l.detach().double() * layer_weight
                    tensors.append(decorr_l)
                    grads.append(torch.tensor(float(st.current_head_decorr_reg) * layer_weight, device=device, dtype=torch.float32))
                # Principled Fix 2b: Anti-dead-ReLU pre-activation regularizer
                if st.relu_dead_reg > 0.0 and st.wrapper.cfg.activation in ("relu", "reglu", "sqrelu"):
                    with torch.enable_grad():
                        qp_dead = sd["qp"][:, :, 0::2, :] if st.wrapper.cfg.activation == "reglu" else sd["qp"]
                        dead_l = compute_relu_dead_reg_loss(qp_dead, sd["kp"], max_tokens=128)
                    tensors.append(dead_l)
                    grads.append(torch.tensor(float(st.relu_dead_reg) * layer_weight, device=device, dtype=torch.float32))
                # Principled Fix 2c: Single-term contribution-sum head balance regularizer
                if st.contrib_balance_reg > 0.0 and sd["r"] > 1:
                    with torch.enable_grad():
                        contrib_l = compute_head_contrib_balance_loss(
                            sd["qp"], sd["kp"], sd["wp"], mode=st.contrib_balance_mode, max_tokens=128
                        )
                    tensors.append(contrib_l)
                    grads.append(torch.tensor(float(st.contrib_balance_reg) * layer_weight, device=device, dtype=torch.float32))
                torch.autograd.backward(tensors, grads)
                assert st.batch_loss_gpu is not None
                st.batch_loss_gpu = st.batch_loss_gpu + kl_val.double() * layer_weight
            else:
                kl_item = float(kl_val.item())
                self.val_losses.setdefault(st.name, []).append(kl_item)
                self.val_layer_losses.setdefault(st.name, {})[j] = kl_item
                if p_tail is not None and q_tail_idx is not None:
                    with torch.no_grad():
                        key_pos = pos[a:b]
                        qp_s = sd["qp"][q_tail_idx]
                        kp_s = sd["kp"][a:b]
                        wp_s = sd["wp"][q_tail_idx]
                        if kp_s.ndim == 3:
                            dots = torch.einsum("qgrd,kgd->grqk", qp_s.float(), kp_s.float())
                        else:
                            dots = torch.einsum("qgrd,kd->grqk", qp_s.float(), kp_s.float())
                        w_e = wp_s.permute(1, 2, 0).unsqueeze(-1).float()
                        act_s = st.wrapper.cfg.activation
                        if act_s == "lse":
                            sc = torch.logsumexp(dots * w_e, dim=1)
                        elif act_s == "relu":
                            sc = (F.relu(dots) * w_e).sum(dim=1)
                        elif act_s == "reglu":
                            sc = (F.relu(dots[:, 0::2]) * dots[:, 1::2] * w_e[:, 0::2]).sum(dim=1)
                        elif act_s == "sqrelu":
                            sc = (F.relu(dots).square() * w_e).sum(dim=1)
                        elif act_s == "max":
                            sc = (dots * w_e).max(dim=1).values
                        else:
                            sr = dots * w_e
                            sc = 0.5 * sr.mean(dim=1) + 0.5 * torch.logsumexp(sr, dim=1)
                        pk = key_pos[None, :]
                        pq = pos[q_tail_idx][:, None]
                        causal = pk <= pq
                        floor = (pk < sink) | ((pk > pq - local) & causal)
                        sc = sc.masked_fill(~causal[None], float("-inf")).masked_fill(floor[None], 1e4)
                        for kb in self.eval_budgets:
                            k_eff = min(kb, sc.shape[-1])
                            chosen = torch.topk(sc, k=k_eff, dim=-1).indices
                            mass = float(p_tail.gather(-1, chosen).sum(dim=-1).mean().item())
                            self.val_masses.setdefault(st.name, {}).setdefault(kb, []).append(mass)
                            self.val_layer_masses.setdefault(st.name, {}).setdefault(kb, {})[j] = mass

        return attn_out[None], None

    def run_batch(
        self,
        batch: Dict[str, object],
        *,
        backward: bool,
        eval_budgets: Tuple[int, ...] = (),
    ) -> Dict[str, float]:
        device = next(self.model.parameters()).device
        input_ids = torch.as_tensor(batch["input_ids"], device=device, dtype=torch.long)
        cu_np = np.asarray(batch["cu_seqlens"], dtype=np.int64)
        pos_np = np.asarray(batch["position_ids"], dtype=np.int64)
        seg_lens = np.diff(cu_np)

        self.cu = torch.as_tensor(cu_np, device=device, dtype=torch.int32)
        self.max_seg = int(seg_lens.max())
        self.positions = torch.as_tensor(pos_np, device=device, dtype=torch.long)
        self.pos_i32 = self.positions.to(torch.int32).contiguous()
        starts_cpu = np.repeat(cu_np[:-1], seg_lens)
        seg_ids_np = np.repeat(np.arange(len(seg_lens), dtype=np.int64), seg_lens)
        self.starts_cpu = starts_cpu
        self.starts = torch.as_tensor(starts_cpu, device=device, dtype=torch.long)
        self.starts_i32 = self.starts.to(torch.int32).contiguous()
        self.seg_ids = torch.as_tensor(seg_ids_np, device=device, dtype=torch.long)
        self.backward = backward
        self.eval_budgets = eval_budgets
        self.val_losses = {}
        self.val_masses = {}
        self.val_layer_losses = {}
        self.val_layer_masses = {}

        for st in self.students:
            st.wrapper.train(backward)
            if backward:
                st.batch_loss_gpu = torch.zeros((), device=device, dtype=torch.float64)
                st.ortho_loss_gpu = torch.zeros((), device=device, dtype=torch.float64)
                st.w_balance_loss_gpu = torch.zeros((), device=device, dtype=torch.float64)
                st.decorr_loss_gpu = torch.zeros((), device=device, dtype=torch.float64)
                if st.share_sum_gpu is not None:
                    st.share_sum_gpu.zero_()
                if st.share_cnt_gpu is not None:
                    st.share_cnt_gpu.zero_()

        seq_idx = torch.as_tensor(seg_ids_np, device=device, dtype=torch.int32)[None]
        prev_impl = self.text_config._attn_implementation
        self.text_config._attn_implementation = self.key
        try:
            with torch.no_grad():
                self.text(
                    input_ids=input_ids[None],
                    position_ids=self.positions[None],
                    use_cache=False,
                    seq_idx=seq_idx,
                    cu_seq_lens_q=self.cu,
                    cu_seq_lens_k=self.cu,
                )
        finally:
            self.text_config._attn_implementation = prev_impl
            self.attn_inputs.clear()
            self.layer_residuals.clear()
            self.native_residuals.clear()

        if backward:
            return {st.name: float(st.batch_loss_gpu.item()) for st in self.students}
        return {k: sum(v) / max(1, len(v)) for k, v in self.val_losses.items()}


def sync_grads(wrapper: nn.Module, world_size: int) -> None:
    if world_size <= 1:
        return
    grads = [p.grad for p in wrapper.parameters() if p.grad is not None]
    if not grads:
        return
    flat = torch.cat([g.reshape(-1) for g in grads])
    dist.all_reduce(flat, op=dist.ReduceOp.AVG)
    off = 0
    for g in grads:
        n = g.numel()
        g.copy_(flat[off : off + n].view_as(g))
        off += n


def sync_k_quant_scales(wrapper: BalancingStudentWrapper, world_size: int) -> None:
    """Synchronize per-layer `k_int4_scale` EMA buffers across DDP ranks."""
    if world_size <= 1 or wrapper.k_quant_mode == "none" or len(wrapper.k_quantizers) == 0:
        return
    scales = torch.cat([qmod.k_int4_scale for qmod in wrapper.k_quantizers], dim=0)
    dist.all_reduce(scales, op=dist.ReduceOp.AVG)
    for idx, qmod in enumerate(wrapper.k_quantizers):
        qmod.k_int4_scale.copy_(scales[idx : idx + 1])


def resolve_warmstart_ckpt_path(init_dir: Path, spec: Dict[str, object]) -> Path:
    """Resolve `<init_dir>/<spec_name or warmstart_from>/weights-final.pt`.

    Checks exact `spec["name"]` first (e.g. Stage 2 continuing Stage 1 of the same suite),
    then falls back to `spec["warmstart_from"]` (e.g. Stage 1 warmstarting from `small_d_ladder_v2`).
    """
    spec_name = str(spec["name"])
    warmstart_from = spec.get("warmstart_from")
    candidates: List[Path] = [init_dir / spec_name / "weights-final.pt"]
    if warmstart_from is not None and str(warmstart_from) != spec_name:
        candidates.append(init_dir / str(warmstart_from) / "weights-final.pt")
    for cand in candidates:
        if cand.is_file():
            return cand
    checked = ", ".join(str(c) for c in candidates)
    raise FileNotFoundError(f"Warmstart checkpoint not found for student {spec_name!r}; checked: {checked}")


def load_student_warmstart(wrapper: BalancingStudentWrapper, ckpt_path: Path) -> Dict[str, object]:
    """Load matching per-layer weights from `weights-final.pt` with `strict=False`.

    Returns exact loaded/missing/unexpected key counts so new buffers (e.g. `k_int4_scale`)
    initialize cleanly on Stage 1 while preserving learned scales on Stage 2.
    """
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    missing: List[str] = []
    unexpected: List[str] = []
    total_expected = 0

    def _load_sub(prefix: str, mod: nn.Module, sd: Optional[Dict[str, Tensor]]) -> None:
        nonlocal total_expected
        exp_keys = list(mod.state_dict().keys())
        total_expected += len(exp_keys)
        if not sd:
            missing.extend(f"{prefix}.{k}" for k in exp_keys)
            return
        incompat = mod.load_state_dict(sd, strict=False)
        missing.extend(f"{prefix}.{k}" for k in incompat.missing_keys)
        unexpected.extend(f"{prefix}.{k}" for k in incompat.unexpected_keys)

    stack_sd = ckpt.get("stack") if "stack" in ckpt else ckpt.get("state_dict")
    _load_sub("stack", wrapper.stack, stack_sd)
    if wrapper.mlp_bottleneck > 0:
        _load_sub("adapters", wrapper.adapters, ckpt.get("adapters"))
        if len(wrapper.k_adapters) > 0:
            _load_sub("k_adapters", wrapper.k_adapters, ckpt.get("k_adapters"))
    if wrapper.k_quant_mode != "none" and len(wrapper.k_quantizers) > 0:
        if ckpt.get("k_quantizers"):
            _load_sub("k_quantizers", wrapper.k_quantizers, ckpt.get("k_quantizers"))
        elif ckpt.get("k_int4_scale") is not None:
            scales = ckpt["k_int4_scale"].float().reshape(-1)
            n_q = len(wrapper.k_quantizers)
            total_expected += n_q
            n_copy = min(n_q, int(scales.numel()))
            with torch.no_grad():
                for i in range(n_copy):
                    wrapper.k_quantizers[i].k_int4_scale.copy_(
                        scales[i : i + 1].to(
                            device=wrapper.k_quantizers[i].k_int4_scale.device,
                            dtype=torch.float32,
                        )
                    )
            for i in range(n_copy, n_q):
                missing.append(f"k_quantizers.{i}.k_int4_scale")
        else:
            _load_sub("k_quantizers", wrapper.k_quantizers, None)

    loaded_count = total_expected - len(missing)
    if loaded_count <= 0:
        raise RuntimeError(f"Warmstart checkpoint {ckpt_path} loaded 0/{total_expected} keys!")
    return {
        "ckpt_path": str(ckpt_path),
        "loaded_count": loaded_count,
        "total_expected": total_expected,
        "missing_keys": missing,
        "unexpected_keys": unexpected,
    }


def _cast_state_dict_for_save(
    state_dict: Dict[str, Tensor],
    save_dtype: str = "bf16",
) -> Dict[str, Tensor]:
    """Move state_dict to CPU; in `bf16` mode cast >=2D float weight matrices to BF16 while keeping 1D norms/scales in FP32."""
    if save_dtype not in ("bf16", "fp32"):
        raise ValueError(f"Unsupported save_dtype={save_dtype!r}; expected 'bf16' or 'fp32'")
    out: Dict[str, Tensor] = {}
    for k, v in state_dict.items():
        t = v.detach().cpu()
        is_float = t.is_floating_point() if hasattr(t, "is_floating_point") else (
            t.dtype in (torch.float32, torch.bfloat16, getattr(torch, "float16", None))
        )
        if save_dtype == "bf16" and is_float and t.ndim >= 2:
            t = t.to(torch.bfloat16)
        out[k] = t
    return out


def build_checkpoint_payload(
    wrapper: BalancingStudentWrapper,
    *,
    att_layers: Sequence[int],
    num_attn: int,
    input_shift: int,
    step: int,
    tokens: int,
    save_dtype: str = "bf16",
) -> Dict[str, object]:
    """Build backward-compatible `weights-final.pt` payload with `k_quant_mode` and `k_int4_scale`."""
    ckpt_payload: Dict[str, object] = {
        "indexer_cfg": wrapper.cfg.to_dict(),
        "attention_layers": list(att_layers),
        "num_layers": int(num_attn),
        "input_shift": int(input_shift),
        "k_quant_mode": wrapper.k_quant_mode,
        "stack": _cast_state_dict_for_save(wrapper.stack.state_dict(), save_dtype=save_dtype),
        "step": int(step),
        "tokens": int(tokens),
    }
    if wrapper.k_quant_mode != "none" and len(wrapper.k_quantizers) > 0:
        ckpt_payload["k_quantizers"] = {
            k: v.detach().cpu() for k, v in wrapper.k_quantizers.state_dict().items()
        }
        ckpt_payload["k_int4_scale"] = torch.cat(
            [qmod.k_int4_scale.detach().cpu().float() for qmod in wrapper.k_quantizers],
            dim=0,
        )
    if wrapper.mlp_bottleneck > 0:
        ckpt_payload["adapters"] = _cast_state_dict_for_save(
            wrapper.adapters.state_dict(), save_dtype=save_dtype
        )
        ckpt_payload["mlp_bottleneck"] = wrapper.mlp_bottleneck
        ckpt_payload["k_mlp_bottleneck"] = wrapper.k_mlp_bottleneck
        ckpt_payload["separate_qk_mlp"] = wrapper.separate_qk_mlp
        ckpt_payload["q_only_mlp"] = wrapper.q_only_mlp
        ckpt_payload["adapter_type"] = wrapper.adapter_type
        if len(wrapper.k_adapters) > 0:
            ckpt_payload["k_adapters"] = _cast_state_dict_for_save(
                wrapper.k_adapters.state_dict(), save_dtype=save_dtype
            )
    return ckpt_payload


def compute_lr_multiplier(
    step: int,
    total_steps: int,
    warmup_steps: int,
    min_lr_ratio: float = 0.1,
) -> float:
    """Linear warmup followed by cosine decay down to `min_lr_ratio`."""
    if warmup_steps > 0 and step <= warmup_steps:
        return float(step) / float(warmup_steps)
    if warmup_steps <= 0:
        prog = float(step - 1) / float(max(1, total_steps - 1))
    else:
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    prog = min(max(prog, 0.0), 1.0)
    return float(min_lr_ratio) + (1.0 - float(min_lr_ratio)) * 0.5 * (1.0 + math.cos(math.pi * prog))


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, default=Path("/tmp/pdw/models/qwen3.8-27b"))
    ap.add_argument("--corpus-dir", type=Path, default=Path("/tmp/pdw/corpus_coding_long_v1"))
    ap.add_argument("--train-plan", default="plan-16384")
    ap.add_argument("--val-plans", default="val-swesmith-16384,val-swesmith-65536")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--init-from-dir", type=Path, default=None)
    ap.add_argument("--steps", type=int, default=320)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--warmup-steps", type=int, default=None)
    ap.add_argument("--min-lr-ratio", type=float, default=0.1)
    ap.add_argument("--eval-every", type=int, default=80)
    ap.add_argument("--val-batches", type=int, default=4)
    ap.add_argument("--stripe-q", type=int, default=256)
    ap.add_argument("--seed", type=int, default=41)
    ap.add_argument(
        "--suite",
        default="v2",
        choices=[
            "v2",
            "d64_frontier",
            "d64_mlp_gold",
            "d64_breakthrough_l4",
            "d64_fast_deploy",
            "d64_narrow_r_l4",
            "wave6_recipe_lowcost_128k",
            "small_d_ladder",
            "small_d_ladder_v2",
            "wave6_int4_qat_polish",
            "wave6_recipe_anticollapse_lab",
            "wave6_anticollapse_lab",
            "wave6_anticollapse_polish",
            "wave7_wgmma_v3_relu_s3_lab",
            "wave7_wgmma_v3_relu_s3_polish",
            "wave8_reglu_direct_qk_s3_lab",
            "wave8_reglu_direct_qk_s3_polish",
            "wave8b_direct_qk_reglu_s3_lab",
            "wave8b_direct_qk_reglu_s3_polish",
            "wave8c_reglu_fair_and_dirqk_scale_s3_lab",
            "wave8c_reglu_fair_and_dirqk_scale_s3_polish",
            "wave9_balancing_ablation_s3_lab",
            "poster_clean_r_shift_ablation",
            "poster_clean_d_scaling_ablation",
            "suite_e_arch_and_recipe",
            "suite_f_longctx_pose_and_qat",
            "suite_g_64k_polish",
            "deployed_l4_d128_mixlse",
            "conv_cal_r2_d128",
        ],
    )
    ap.add_argument("--only", default="")
    ap.add_argument("--save-dtype", default="bf16", choices=["bf16", "fp32"])
    ap.add_argument("--dump-per-layer-eval", action="store_true")
    ap.add_argument("--fast-kl", default="auto", choices=["auto", "off"])
    ap.add_argument("--kl-weighting", default="spec", choices=["spec", "unweighted", "mass_weighted"])
    ap.add_argument("--ema-half-life-tokens", type=float, default=0.0)
    return ap


def main() -> None:
    ap = build_arg_parser()
    args = ap.parse_args()
    if not (0.0 <= float(args.min_lr_ratio) <= 1.0):
        raise ValueError(f"--min-lr-ratio must be in [0, 1], got {args.min_lr_ratio}")
    if args.warmup_steps is not None and int(args.warmup_steps) < 0:
        raise ValueError(f"--warmup-steps must be >= 0, got {args.warmup_steps}")

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size > 1:
        dist.init_process_group(backend="nccl")
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")
    torch.backends.cuda.matmul.allow_tf32 = False
    random.seed(args.seed + rank)
    np.random.seed(args.seed + rank)
    torch.manual_seed(args.seed + rank)

    if rank == 0:
        args.out_dir.mkdir(parents=True, exist_ok=True)

    cfg_hf = AutoConfig.from_pretrained(args.model, local_files_only=True)
    if cfg_hf.model_type == "qwen3_5":
        from transformers import Qwen3_5ForConditionalGeneration

        model = Qwen3_5ForConditionalGeneration.from_pretrained(
            args.model, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa"
        ).to(device)
        install_fla_conv(model)
    else:
        model = AutoModelForCausalLM.from_pretrained(
            args.model, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa"
        ).to(device)
    model.eval().requires_grad_(False)

    text = getattr(model.model, "language_model", model.model)
    att_layers = [i for i, layer in enumerate(text.layers) if hasattr(layer, "self_attn")]
    num_attn = len(att_layers)
    num_groups = int(text.config.num_key_value_heads)

    if args.suite == "d64_frontier":
        specs = build_d64_frontier_specs()
    elif args.suite == "d64_mlp_gold":
        specs = build_d64_mlp_gold_specs()
    elif args.suite == "d64_breakthrough_l4":
        specs = build_d64_breakthrough_l4_specs()
    elif args.suite == "d64_fast_deploy":
        specs = build_d64_fast_deploy_specs()
    elif args.suite == "d64_narrow_r_l4":
        specs = build_d64_narrow_r_l4_specs()
    elif args.suite == "wave6_recipe_lowcost_128k":
        specs = build_wave6_recipe_lowcost_128k_specs()
    elif args.suite == "small_d_ladder":
        specs = build_small_d_ladder_specs()
    elif args.suite == "small_d_ladder_v2":
        specs = build_small_d_ladder_v2_specs()
    elif args.suite == "wave6_int4_qat_polish":
        specs = build_wave6_int4_qat_polish_specs()
    elif args.suite == "wave6_recipe_anticollapse_lab":
        specs = build_wave6_recipe_anticollapse_lab_specs()
    elif args.suite == "wave6_anticollapse_lab":
        specs = build_wave6_anticollapse_lab_specs()
    elif args.suite == "wave6_anticollapse_polish":
        specs = build_wave6_anticollapse_polish_specs()
    elif args.suite == "wave7_wgmma_v3_relu_s3_lab":
        specs = build_wave7_wgmma_v3_relu_s3_lab_specs()
    elif args.suite == "wave7_wgmma_v3_relu_s3_polish":
        specs = build_wave7_wgmma_v3_relu_s3_polish_specs()
    elif args.suite == "wave8_reglu_direct_qk_s3_lab":
        specs = build_wave8_reglu_direct_qk_s3_lab_specs()
    elif args.suite == "wave8_reglu_direct_qk_s3_polish":
        specs = build_wave8_reglu_direct_qk_s3_polish_specs()
    elif args.suite == "wave8b_direct_qk_reglu_s3_lab":
        specs = build_wave8b_direct_qk_reglu_s3_lab_specs()
    elif args.suite == "wave8b_direct_qk_reglu_s3_polish":
        specs = build_wave8b_direct_qk_reglu_s3_polish_specs()
    elif args.suite == "wave8c_reglu_fair_and_dirqk_scale_s3_lab":
        specs = build_wave8c_reglu_fair_and_dirqk_scale_s3_lab_specs()
    elif args.suite == "wave8c_reglu_fair_and_dirqk_scale_s3_polish":
        specs = build_wave8c_reglu_fair_and_dirqk_scale_s3_polish_specs()
    elif args.suite == "wave9_balancing_ablation_s3_lab":
        specs = build_wave9_balancing_ablation_s3_lab_specs()
    elif args.suite == "poster_clean_r_shift_ablation":
        specs = build_poster_clean_r_shift_ablation_specs()
    elif args.suite == "poster_clean_d_scaling_ablation":
        specs = build_poster_clean_d_scaling_ablation_specs()
    elif args.suite == "suite_e_arch_and_recipe":
        specs = build_suite_e_arch_and_recipe_specs()
    elif args.suite == "suite_f_longctx_pose_and_qat":
        specs = build_suite_f_longctx_pose_and_qat_specs()
    elif args.suite == "suite_g_64k_polish":
        specs = build_suite_g_64k_polish_specs()
    elif args.suite == "deployed_l4_d128_mixlse":
        specs = build_deployed_l4_d128_mixlse_specs()
    elif args.suite == "conv_cal_r2_d128":
        specs = build_conv_cal_r2_d128_specs()
    else:
        specs = build_v2_specs()
    if args.only.strip():
        want = {x.strip() for x in args.only.split(",") if x.strip()}
        specs = [s for s in specs if s["name"] in want]
    if rank == 0:
        for warn_msg in validate_recipe_specs(specs):
            print(warn_msg, flush=True)

    students: List[V2StudentSlot] = []
    for st_idx, spec in enumerate(specs):
        name = str(spec["name"])
        r_heads = int(spec["heads_per_group"])
        pose_tlen = int(spec.get("pose_target_len", 0))
        pose_p = float(spec.get("pose_prob", 0.0))
        default_rope_mode = "pose_full" if (pose_tlen > 0 and pose_p > 0.0) else "legacy"
        rope_mode = str(spec.get("rope_mode", default_rope_mode))
        k_quant_mode = str(spec.get("k_quant_mode", "none"))
        icfg = IndexerV2Config(
            hidden_size=int(text.config.hidden_size),
            num_groups=num_groups,
            heads_per_group=r_heads,
            key_dim=int(spec["key_dim"]),
            rope_mode=rope_mode,
            rope_dim=int(spec["rope_dim"]),
            rope_theta=float(spec.get("rope_theta", 10_000_000.0)),
            rope_max_wavelength=float(spec.get("rope_max_wavelength", 2048.0)),
            pose_target_len=pose_tlen,
            pose_prob=pose_p,
            activation=str(spec["activation"]),
            q_rms_norm=bool(spec.get("q_rms_norm", True)),
            k_rms_norm=bool(spec.get("k_rms_norm", True)),
            per_group_k=bool(spec.get("per_group_k", True)),
            sink_tokens=4,
            local_window=124,
            page_size=1,
            layer_share_stride=int(spec.get("layer_share_stride", 1)),
            w_bias_init=float(spec.get("w_bias_init", 0.0)),
        )
        icfg.validate()
        wrapper = BalancingStudentWrapper(
            num_attn,
            icfg,
            w_proj_init_std=spec.get("w_proj_init_std"),
            mlp_bottleneck=int(spec.get("mlp_bottleneck", 0)),
            k_mlp_bottleneck=int(spec.get("k_mlp_bottleneck", 0)),
            separate_qk_mlp=bool(spec.get("separate_qk_mlp", False)),
            q_only_mlp=bool(spec.get("q_only_mlp", False)),
            adapter_type=str(spec.get("adapter_type", "silu")),
            k_quant_mode=k_quant_mode,
            seed=args.seed,
        )
        if args.init_from_dir is not None:
            ws_ckpt = resolve_warmstart_ckpt_path(args.init_from_dir, spec)
            ws_info = load_student_warmstart(wrapper, ws_ckpt)
            if rank == 0:
                miss = ws_info["missing_keys"]
                unexp = ws_info["unexpected_keys"]
                miss_preview = f" missing_sample={miss[:4]}" if miss else ""
                unexp_preview = f" unexpected_sample={unexp[:4]}" if unexp else ""
                print(
                    f"[warmstart] {name} <- {ws_ckpt}: "
                    f"loaded={ws_info['loaded_count']}/{ws_info['total_expected']} "
                    f"missing={len(miss)} unexpected={len(unexp)}{miss_preview}{unexp_preview}",
                    flush=True,
                )
        wrapper = wrapper.to(device)
        if world_size > 1:
            for p in wrapper.parameters():
                dist.broadcast(p.data, src=0)
            for b in wrapper.buffers():
                dist.broadcast(b.data, src=0)

        base_lr = float(args.lr) if args.lr is not None else float(spec.get("lr", 3e-3))
        warmup_steps = (
            int(args.warmup_steps)
            if args.warmup_steps is not None
            else min(20, max(5, args.steps // 12))
        )
        opt = HybridMuonAdamW(
            wrapper.named_parameters(),
            muon_lr=base_lr,
            adamw_lr=min(base_lr, 3e-3),
            muon_momentum=0.95,
            betas=(0.9, 0.95),
            weight_decay=0.0,
            muon_min_dim=int(spec.get("muon_min_dim", 32)),
        )
        kl_w = str(spec.get("kl_weighting", "unweighted")) if args.kl_weighting == "spec" else str(args.kl_weighting)
        ema_hl = float(args.ema_half_life_tokens) if float(args.ema_half_life_tokens) > 0.0 else float(spec.get("ema_half_life_tokens", 0.0))
        st_ema = TokenEMA(wrapper, ema_hl) if ema_hl > 0.0 else None
        if rank == 0:
            n_muon = sum(len(g["params"]) for g in opt.param_groups if g.get("use_muon"))
            n_adam = sum(len(g["params"]) for g in opt.param_groups if not g.get("use_muon"))
            ema_str = f" ema={st_ema.label}" if st_ema is not None else ""
            print(
                f"[student-init] {name}: D={icfg.key_dim} R={icfg.heads_per_group} "
                f"rope={icfg.rope_mode}:{icfg.rope_dim}(max_wl={icfg.rope_max_wavelength:g},pose={pose_tlen}@{pose_p}) "
                f"k_quant={k_quant_mode} kl_w={kl_w}{ema_str} lr={base_lr:g} warmup={warmup_steps} "
                f"min_lr_ratio={args.min_lr_ratio:g} opt_tensors(muon={n_muon},adamw={n_adam})",
                flush=True,
            )
        lfb_gamma = float(spec.get("lfb_gamma", 0.0))
        lfb_bias = (
            torch.zeros((num_attn, num_groups, r_heads), device=device, dtype=torch.float32)
            if (lfb_gamma > 0.0 and r_heads > 1)
            else None
        )
        share_sum = torch.zeros((num_attn, num_groups, r_heads), device=device, dtype=torch.float64)
        share_cnt = torch.zeros((num_attn,), device=device, dtype=torch.float64)
        pose_gen = None
        if pose_tlen > 0 and pose_p > 0.0:
            pose_gen = torch.Generator(device="cpu").manual_seed(args.seed + 9973 * rank + 37 * st_idx)
        students.append(
            V2StudentSlot(
                name=name,
                spec=spec,
                wrapper=wrapper,
                optimizer=opt,
                base_lr=base_lr,
                warmup_steps=warmup_steps,
                input_shift=int(spec.get("input_shift", 0)),
                r_head_dropout_start=float(spec.get("r_head_dropout", 0.0)),
                r_head_dropout_anneal=bool(spec.get("r_head_dropout_anneal", False)),
                lse_tau_start=float(spec.get("lse_tau_start", spec.get("lse_temp_warmup", 1.0))),
                lse_tau_anneal_frac=float(spec.get("lse_tau_anneal_frac", 0.4)),
                lfb_gamma=lfb_gamma,
                lfb_anneal_start_frac=float(spec.get("lfb_anneal_start_frac", 0.70)),
                ortho_weight=float(spec.get("ortho_weight", 0.0)),
                out_dir=args.out_dir / name,
                gumbel_sigma_start=float(spec.get("gumbel_sigma", 0.0)),
                w_balance_weight=float(spec.get("w_balance_weight", 0.0)),
                teacher_pow=float(spec.get("teacher_pow", 1.0)),
                relu_neg_slope_start=float(spec.get("relu_neg_slope_start", 0.0)),
                relu_anneal_frac=float(spec.get("relu_anneal_frac", 0.4)),
                ortho_anneal_frac=float(spec.get("ortho_anneal_frac", 0.0)),
                w_balance_reg=float(spec.get("w_balance_reg", 0.0)),
                head_decorr_reg=float(spec.get("head_decorr_reg", 0.0)),
                head_decorr_anneal_frac=float(spec.get("head_decorr_anneal_frac", 0.0)),
                relu_dead_reg=float(spec.get("relu_dead_reg", 0.0)),
                contrib_balance_reg=float(spec.get("contrib_balance_reg", 0.0)),
                contrib_balance_mode=str(spec.get("contrib_balance_mode", "kl")),
                head_dropout=float(spec.get("head_dropout", 0.0)),
                head_dropout_anneal_frac=float(spec.get("head_dropout_anneal_frac", 0.70)),
                relu_leaky_steps=int(spec.get("relu_leaky_steps", 0)),
                relu_leaky_slope=float(spec.get("relu_leaky_slope", 0.05)),
                pose_generator=pose_gen,
                lfb_bias=lfb_bias,
                share_sum_gpu=share_sum,
                share_cnt_gpu=share_cnt,
                kl_weighting=kl_w,
                ema=st_ema,
            )
        )

    train_ds = PackedDataset(args.corpus_dir, args.corpus_dir / args.train_plan, include_metadata=False)
    val_sets = {
        vp.strip(): PackedDataset(args.corpus_dir, args.corpus_dir / vp.strip(), include_metadata=False)
        for vp in args.val_plans.split(",")
        if vp.strip() and (args.corpus_dir / vp.strip() / "manifest.json").exists()
    }
    engine = Track1Av2Engine(model, att_layers, students, stripe_q=args.stripe_q, fast_kl=args.fast_kl)
    curve_path = args.out_dir / "curve.jsonl"

    def run_eval(step_num: int, cum_toks: int, *, tag: str = "live") -> Dict[str, object]:
        for st in students:
            st.optimizer.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()
        row: Dict[str, object] = {"step": step_num, "tokens": cum_toks, "tag": tag, "val": {}}
        eval_guard_warns: List[str] = []
        per_layer_out: Dict[str, Dict[str, List[Dict[str, float]]]] = {}
        n_att_layers = len(att_layers)
        for vp_name, vds in val_sets.items():
            kl_acc: Dict[str, List[float]] = {st.name: [] for st in students}
            m_acc: Dict[str, Dict[int, List[float]]] = {
                st.name: {1024: [], 2048: [], 3072: []} for st in students
            }
            pl_kl_sum: Dict[str, List[float]] = {st.name: [0.0] * n_att_layers for st in students}
            pl_kl_cnt: Dict[str, List[float]] = {st.name: [0.0] * n_att_layers for st in students}
            pl_m_sum: Dict[str, Dict[int, List[float]]] = {
                st.name: {kb: [0.0] * n_att_layers for kb in (1024, 2048, 3072)} for st in students
            }
            pl_m_cnt: Dict[str, Dict[int, List[float]]] = {
                st.name: {kb: [0.0] * n_att_layers for kb in (1024, 2048, 3072)} for st in students
            }
            for st in students:
                if st.share_sum_gpu is not None:
                    st.share_sum_gpu.zero_()
                if st.share_cnt_gpu is not None:
                    st.share_cnt_gpu.zero_()
            nb = min(args.val_batches, len(vds))
            for bi in range(rank, nb, world_size):
                kls = engine.run_batch(vds[bi], backward=False, eval_budgets=(1024, 2048, 3072))
                for st in students:
                    kl_acc[st.name].append(kls[st.name])
                    if args.dump_per_layer_eval:
                        for j_idx, val_kl in engine.val_layer_losses.get(st.name, {}).items():
                            pl_kl_sum[st.name][j_idx] += float(val_kl)
                            pl_kl_cnt[st.name][j_idx] += 1.0
                    for kb in (1024, 2048, 3072):
                        ms = engine.val_masses.get(st.name, {}).get(kb) or []
                        if ms:
                            m_acc[st.name][kb].append(sum(ms) / len(ms))
                        if args.dump_per_layer_eval:
                            for j_idx, val_m in engine.val_layer_masses.get(st.name, {}).get(kb, {}).items():
                                pl_m_sum[st.name][kb][j_idx] += float(val_m)
                                pl_m_cnt[st.name][kb][j_idx] += 1.0
                torch.cuda.empty_cache()
            vp_res: Dict[str, Dict[str, object]] = {}
            vp_pl: Dict[str, List[Dict[str, float]]] = {}
            for st in students:
                vec = torch.tensor(
                    [
                        sum(kl_acc[st.name]), float(len(kl_acc[st.name])),
                        sum(m_acc[st.name][1024]), float(len(m_acc[st.name][1024])),
                        sum(m_acc[st.name][2048]), float(len(m_acc[st.name][2048])),
                        sum(m_acc[st.name][3072]), float(len(m_acc[st.name][3072])),
                    ],
                    device=device,
                    dtype=torch.float64,
                )
                if world_size > 1:
                    dist.all_reduce(vec, op=dist.ReduceOp.SUM)
                if args.dump_per_layer_eval:
                    pl_mat = torch.zeros((n_att_layers, 8), device=device, dtype=torch.float64)
                    for j_idx in range(n_att_layers):
                        pl_mat[j_idx, 0] = pl_kl_sum[st.name][j_idx]
                        pl_mat[j_idx, 1] = pl_kl_cnt[st.name][j_idx]
                        pl_mat[j_idx, 2] = pl_m_sum[st.name][1024][j_idx]
                        pl_mat[j_idx, 3] = pl_m_cnt[st.name][1024][j_idx]
                        pl_mat[j_idx, 4] = pl_m_sum[st.name][2048][j_idx]
                        pl_mat[j_idx, 5] = pl_m_cnt[st.name][2048][j_idx]
                        pl_mat[j_idx, 6] = pl_m_sum[st.name][3072][j_idx]
                        pl_mat[j_idx, 7] = pl_m_cnt[st.name][3072][j_idx]
                    if world_size > 1:
                        dist.all_reduce(pl_mat, op=dist.ReduceOp.SUM)
                    pl_cpu = pl_mat.cpu().tolist()
                    vp_pl[st.name] = [
                        {
                            "full_attn_ord": j_idx,
                            "layer_id": int(att_layers[j_idx]),
                            "kl": round(pl_cpu[j_idx][0] / max(pl_cpu[j_idx][1], 1.0), 5),
                            "m1024": round(pl_cpu[j_idx][2] / max(pl_cpu[j_idx][3], 1.0), 5),
                            "m2048": round(pl_cpu[j_idx][4] / max(pl_cpu[j_idx][5], 1.0), 5),
                            "m3072": round(pl_cpu[j_idx][6] / max(pl_cpu[j_idx][7], 1.0), 5),
                        }
                        for j_idx in range(n_att_layers)
                    ]
                health: Dict[str, object]
                if st.share_sum_gpu is not None and st.share_cnt_gpu is not None:
                    if world_size > 1:
                        dist.all_reduce(st.share_sum_gpu, op=dist.ReduceOp.SUM)
                        dist.all_reduce(st.share_cnt_gpu, op=dist.ReduceOp.SUM)
                    denom = st.share_cnt_gpu[:, None, None].clamp_min(1.0)
                    share_lgr = (st.share_sum_gpu / denom).float()
                    health = evaluate_head_health(
                        share_lgr,
                        student_name=f"{st.name}@{vp_name}",
                        step=step_num,
                        is_eval=True,
                    )
                else:
                    r_h = st.wrapper.cfg.heads_per_group
                    health = {
                        "eff_h": float(r_h),
                        "dead_h": 0,
                        "min_share": round(1.0 / float(max(r_h, 1)), 5),
                        "max_share": round(1.0 / float(max(r_h, 1)), 5),
                        "recipe_guard_warn": False,
                        "warn_msg": "",
                    }
                st.last_head_health = health
                if bool(health["recipe_guard_warn"]) and health.get("warn_msg"):
                    eval_guard_warns.append(str(health["warn_msg"]))
                vp_res[st.name] = {
                    "kl": round(float(vec[0] / max(vec[1], 1.0)), 5),
                    "m1024": round(float(vec[2] / max(vec[3], 1.0)), 5),
                    "m2048": round(float(vec[4] / max(vec[5], 1.0)), 5),
                    "m3072": round(float(vec[6] / max(vec[7], 1.0)), 5),
                    "effH": health["eff_h"],
                    "deadH": health["dead_h"],
                    "min_share": health["min_share"],
                    "max_share": health["max_share"],
                    "recipe_guard_warn": bool(health["recipe_guard_warn"]),
                }
            row["val"][vp_name] = vp_res
            if args.dump_per_layer_eval:
                per_layer_out[vp_name] = vp_pl
        row["recipe_guard_warn"] = any(
            bool(vp_res[st.name].get("recipe_guard_warn", False))
            for vp_res in row["val"].values()
            for st in students
        )
        if rank == 0:
            if args.dump_per_layer_eval:
                pl_fname = "per_layer_eval.json" if tag == "live" else f"per_layer_eval_{tag}.json"
                (args.out_dir / pl_fname).write_text(
                    json.dumps(
                        {
                            "suite": args.suite,
                            "step": step_num,
                            "tag": tag,
                            "att_layers": [int(x) for x in att_layers],
                            "val": per_layer_out,
                        },
                        indent=2,
                    )
                )
            tag_hdr = "" if tag == "live" else f" [{tag.upper()}]"
            print(f"\n=== TRACK 1A-V2 EVAL ({args.suite}){tag_hdr} step={step_num} tokens={cum_toks/1e6:.2f}M ===", flush=True)
            for st in students:
                r_h = st.wrapper.cfg.heads_per_group
                parts = []
                for vp_name, vp_res in row["val"].items():
                    rv = vp_res[st.name]
                    short_vp = vp_name.replace("val-swesmith-", "")
                    parts.append(
                        f"{short_vp}: KL={rv['kl']:.4f} m1k={rv['m1024']*100:.2f}% "
                        f"m2k={rv['m2048']*100:.2f}% m3k={rv['m3072']*100:.2f}% "
                        f"effH={rv['effH']:.2f}/{r_h} deadH={rv['deadH']}/{r_h}"
                    )
                print(f"  {st.name:34s} | " + " | ".join(parts), flush=True)
            for wmsg in eval_guard_warns:
                print(f"  {wmsg}", flush=True)
            with curve_path.open("a") as f:
                f.write(json.dumps(row) + "\n")
        return row

    def run_eval_with_ema(step_num: int, cum_toks: int) -> Tuple[Dict[str, object], Optional[Dict[str, object]]]:
        live_row = run_eval(step_num, cum_toks, tag="live")
        ema_row: Optional[Dict[str, object]] = None
        if step_num > 0 and any(st.ema is not None and st.ema.weight > 0.0 for st in students):
            with contextlib.ExitStack() as stack:
                for st in students:
                    if st.ema is not None and st.ema.weight > 0.0:
                        stack.enter_context(st.ema.swapped_in(st.wrapper))
                ema_row = run_eval(step_num, cum_toks, tag="ema")
        return live_row, ema_row

    if rank == 0:
        print(
            f"[track1a_v2] Training {len(students)} students (suite={args.suite}, fast_kl={args.fast_kl}) "
            f"on {world_size}xH200 for {args.steps} steps",
            flush=True,
        )
    last_eval_row, last_ema_eval_row = run_eval_with_ema(0, 0)

    cum_tokens = 0
    t_start = time.time()
    n_train = len(train_ds)
    for step in range(1, args.steps + 1):
        t0 = time.time()
        idx = ((step - 1) * world_size + rank) % n_train
        batch = train_ds[idx]
        step_toks = torch.tensor(int(len(batch["input_ids"])), device=device, dtype=torch.int64)
        if world_size > 1:
            dist.all_reduce(step_toks, op=dist.ReduceOp.SUM)
        step_toks_int = int(step_toks.item())
        cum_tokens += step_toks_int
        frac = float(step - 1) / float(max(1, args.steps - 1))

        for st in students:
            st.optimizer.zero_grad(set_to_none=True)
            # 1. Temperature curriculum tau -> 1.0
            if st.lse_tau_start > 1.0:
                p_tau = min(1.0, frac / max(st.lse_tau_anneal_frac, 1e-6))
                st.current_lse_tau = 1.0 + (st.lse_tau_start - 1.0) * 0.5 * (1.0 + math.cos(math.pi * p_tau))
            else:
                st.current_lse_tau = 1.0
            # 2. Optional head dropout (supports both new `head_dropout` and legacy `r_head_dropout`)
            st.current_rdrop = compute_head_dropout_prob(
                step,
                args.steps,
                head_dropout=st.head_dropout,
                head_dropout_anneal_frac=st.head_dropout_anneal_frac,
                r_head_dropout=st.r_head_dropout_start,
                r_head_dropout_anneal=st.r_head_dropout_anneal,
                training=True,
            )
            # 3. Loss-Free Dynamic Bias scale (1.0 -> 0.0 cosine decay over final 30% so inference bias = 0!)
            if st.lfb_bias is not None:
                if frac > st.lfb_anneal_start_frac:
                    p_l = (frac - st.lfb_anneal_start_frac) / max(1.0 - st.lfb_anneal_start_frac, 1e-6)
                    st.current_lfb_scale = 0.5 * (1.0 + math.cos(math.pi * p_l))
                else:
                    st.current_lfb_scale = 1.0
            else:
                st.current_lfb_scale = 0.0
            # 4. Annealed Gumbel-noise subhead exploration (sigma -> 0.0 over first 70% of steps)
            if st.gumbel_sigma_start > 0.0 and frac < 0.70:
                p_g = frac / 0.70
                st.current_gumbel_sigma = st.gumbel_sigma_start * 0.5 * (1.0 + math.cos(math.pi * p_g))
            else:
                st.current_gumbel_sigma = 0.0
            # 5. Soft-to-hard ReLU curriculum (supports both step-based `relu_leaky_steps` and legacy `relu_neg_slope_start`)
            st.current_relu_neg_slope = compute_relu_leaky_slope(
                step,
                args.steps,
                relu_leaky_steps=st.relu_leaky_steps,
                relu_leaky_slope=st.relu_leaky_slope,
                relu_neg_slope_start=st.relu_neg_slope_start,
                relu_anneal_frac=st.relu_anneal_frac,
                training=True,
            )
            # 6. Optional cosine-annealed head orthogonality (drops to 0.0 to avoid late-stage drag)
            if st.ortho_weight > 0.0:
                if st.ortho_anneal_frac > 0.0:
                    if frac < st.ortho_anneal_frac:
                        p_o = frac / max(st.ortho_anneal_frac, 1e-6)
                        st.current_ortho_weight = st.ortho_weight * 0.5 * (1.0 + math.cos(math.pi * p_o))
                    else:
                        st.current_ortho_weight = 0.0
                else:
                    st.current_ortho_weight = st.ortho_weight
            else:
                st.current_ortho_weight = 0.0
            # 7. Optional cosine-annealed query-head cosine decorrelation penalty (`head_decorr_reg`)
            if st.head_decorr_reg > 0.0:
                if st.head_decorr_anneal_frac > 0.0:
                    if frac < st.head_decorr_anneal_frac:
                        p_dc = frac / max(st.head_decorr_anneal_frac, 1e-6)
                        st.current_head_decorr_reg = st.head_decorr_reg * 0.5 * (1.0 + math.cos(math.pi * p_dc))
                    else:
                        st.current_head_decorr_reg = 0.0
                else:
                    st.current_head_decorr_reg = st.head_decorr_reg
            else:
                st.current_head_decorr_reg = 0.0

        losses = engine.run_batch(batch, backward=True)

        # Optimizer step + EMA update + DeepSeek-V3 Loss-Free Dynamic Bias update + head-health guard
        share_stats: Dict[str, Tuple[Optional[Dict[str, object]], float, float]] = {}
        for st in students:
            sync_grads(st.wrapper, world_size)
            sync_k_quant_scales(st.wrapper, world_size)
            gnorm = float(torch.nn.utils.clip_grad_norm_(st.wrapper.parameters(), 1.0).item())
            st.last_grad_norm = gnorm
            st.train_kl_hist.append(float(losses[st.name]))
            lr_mult = compute_lr_multiplier(step, args.steps, st.warmup_steps, float(args.min_lr_ratio))
            cur_lr = st.base_lr * lr_mult
            for pg in st.optimizer.param_groups:
                if "init_lr" not in pg:
                    pg["init_lr"] = pg["lr"]
                pg["lr"] = pg["init_lr"] * lr_mult
            st.optimizer.step()
            if st.ema is not None:
                st.ema.update(st.wrapper, step_toks_int)

            # Compute synchronized per-layer per-group head share [L, G, R] when populated (slow/eval path)
            assert st.share_sum_gpu is not None and st.share_cnt_gpu is not None
            if world_size > 1:
                dist.all_reduce(st.share_sum_gpu, op=dist.ReduceOp.SUM)
                dist.all_reduce(st.share_cnt_gpu, op=dist.ReduceOp.SUM)
            has_share = float(st.share_cnt_gpu.sum().item()) > 0.0
            if has_share:
                denom = st.share_cnt_gpu[:, None, None].clamp_min(1.0)
                share_lgr = (st.share_sum_gpu / denom).float()  # [L, G, R]
                share_lgr = share_lgr / share_lgr.sum(dim=-1, keepdim=True).clamp_min(1e-12)
                r_heads = share_lgr.shape[-1]

                if st.lfb_bias is not None and frac <= st.lfb_anneal_start_frac:
                    target = 1.0 / float(r_heads)
                    # Smoothly decay gamma with progress
                    gamma_eff = st.lfb_gamma * (1.0 - 0.5 * (frac / max(st.lfb_anneal_start_frac, 1e-6)))
                    st.lfb_bias.add_(torch.sign(target - share_lgr) * gamma_eff)
                    st.lfb_bias.clamp_(-2.5, 2.5)
                    # Keep zero-mean across R so LSE baseline doesn't drift
                    st.lfb_bias.sub_(st.lfb_bias.mean(dim=-1, keepdim=True))

                health: Optional[Dict[str, object]] = evaluate_head_health(
                    share_lgr,
                    student_name=st.name,
                    step=step,
                    is_eval=False,
                    min_step=40,
                )
                st.last_head_health = health
            else:
                health = None
            b_max = float(st.lfb_bias.abs().max().item()) * st.current_lfb_scale if st.lfb_bias is not None else 0.0
            share_stats[st.name] = (health, b_max, cur_lr)

        dt = time.time() - t0
        if rank == 0 and (step in (1, 10, 30) or step % 20 == 0 or step == args.steps):
            print(f"[step {step:3d}/{args.steps}] {dt:.2f}s cum={cum_tokens/1e6:.2f}M", flush=True)
            for st in students:
                health, b_max, cur_lr = share_stats[st.name]
                r_h = st.wrapper.cfg.heads_per_group
                ma20 = sum(st.train_kl_hist) / max(1, len(st.train_kl_hist))
                o_val = float(st.ortho_loss_gpu.item()) if st.ortho_loss_gpu is not None else 0.0
                if health is not None:
                    eff_h = float(health["eff_h"])
                    dead_h = int(health["dead_h"])
                    min_sh = float(health["min_share"])
                    max_sh = float(health["max_share"])
                    extra = f" | effH={eff_h:.2f}/{r_h} deadH={dead_h}/{r_h} min/max={min_sh:.3f}/{max_sh:.3f}"
                else:
                    extra = " | fast-kl"
                if st.lfb_bias is not None:
                    extra += f" |b|={b_max:.2f}"
                if st.ortho_weight > 0.0:
                    extra += f" ortho={o_val:.4f}"
                if st.w_balance_reg > 0.0 and st.w_balance_loss_gpu is not None:
                    extra += f" wkl={float(st.w_balance_loss_gpu.item()):.4f}"
                if st.head_decorr_reg > 0.0 and st.decorr_loss_gpu is not None:
                    extra += f" decorr={float(st.decorr_loss_gpu.item()):.4f}"
                if st.wrapper.k_quant_mode != "none" and len(st.wrapper.k_quantizers) > 0:
                    s_mean = sum(float(qm.k_int4_scale.item()) for qm in st.wrapper.k_quantizers) / float(
                        len(st.wrapper.k_quantizers)
                    )
                    extra += f" k_s4={s_mean:.4f}"
                print(
                    f"    {st.name:34s} train_kl={losses[st.name]:.4f} ma20={ma20:.4f} "
                    f"gnorm={st.last_grad_norm:.3f} lr={cur_lr:.2e}{extra}",
                    flush=True,
                )
                if health is not None and bool(health["recipe_guard_warn"]) and health.get("warn_msg"):
                    print(f"    {health['warn_msg']}", flush=True)

        if step % args.eval_every == 0 or step == args.steps:
            last_eval_row, last_ema_eval_row = run_eval_with_ema(step, cum_tokens)

    if rank == 0:
        summary_students: Dict[str, Dict[str, object]] = {}
        for st in students:
            st.out_dir.mkdir(parents=True, exist_ok=True)
            ckpt_payload = build_checkpoint_payload(
                st.wrapper,
                att_layers=att_layers,
                num_attn=num_attn,
                input_shift=st.input_shift,
                step=args.steps,
                tokens=cum_tokens,
                save_dtype=str(args.save_dtype),
            )
            atomic_torch_save(ckpt_payload, st.out_dir / "weights-final.pt")
            if st.ema is not None and st.ema.weight > 0.0:
                with st.ema.swapped_in(st.wrapper):
                    ema_payload = build_checkpoint_payload(
                        st.wrapper,
                        att_layers=att_layers,
                        num_attn=num_attn,
                        input_shift=st.input_shift,
                        step=args.steps,
                        tokens=cum_tokens,
                        save_dtype=str(args.save_dtype),
                    )
                    ema_payload["ema_half_life_tokens"] = st.ema.half_life_tokens
                    atomic_torch_save(ema_payload, st.out_dir / "weights-ema-final.pt")
            st_val = {
                vp_name: vp_res[st.name]
                for vp_name, vp_res in last_eval_row.get("val", {}).items()
                if st.name in vp_res
            }
            st_val_ema = (
                {
                    vp_name: vp_res[st.name]
                    for vp_name, vp_res in last_ema_eval_row.get("val", {}).items()
                    if st.name in vp_res
                }
                if last_ema_eval_row is not None
                else None
            )
            hh = st.last_head_health or {}
            st_guard = bool(hh.get("recipe_guard_warn", False)) or any(
                bool(rv.get("recipe_guard_warn", False)) for rv in st_val.values()
            )
            st_entry: Dict[str, object] = {
                "effH": hh.get("eff_h"),
                "deadH": hh.get("dead_h"),
                "min_share": hh.get("min_share"),
                "max_share": hh.get("max_share"),
                "recipe_guard_warn": st_guard,
                "val": st_val,
            }
            if st_val_ema is not None:
                st_entry["val_ema"] = st_val_ema
            summary_students[st.name] = st_entry
        metrics_summary = {
            "suite": args.suite,
            "steps": int(args.steps),
            "tokens": int(cum_tokens),
            "recipe_guard_warn": any(bool(v["recipe_guard_warn"]) for v in summary_students.values()),
            "students": summary_students,
        }
        (args.out_dir / "metrics_summary.json").write_text(json.dumps(metrics_summary, indent=2) + "\n")
        print(f"\n[track1a_v2] ALL DONE in {(time.time() - t_start)/60:.1f} min -> {args.out_dir}", flush=True)

    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
