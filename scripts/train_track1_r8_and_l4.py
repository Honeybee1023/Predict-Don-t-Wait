#!/usr/bin/env python3
"""Track 1A + 1B Shared-Teacher 8xH200 DDP Trainer:
  - Track 1A: End-to-End R=8 Pure `lse` Optimization Battle (default init vs small score init
    vs per-head bias b_r(q) vs R-Head Dropout vs D=64, with Step-0 & live X-ray head-survival stats!)
  - Track 1B: Production P4_5 `L-4.0` Predictive Shift D=128 Distillation (warm-started from
    s2_ti_rope64_d128_muon_1e3_tok64M.pt, standard + Z_q-calibrated for free single-pass W7 lse_q!)

Uses ONE frozen Qwen3.8-27B backbone forward per microbatch shared across ALL students, with
exact analytic striped KL backward supporting arbitrary `heads_per_group` (R=1..16), per-head
bias `b_r(q)`, R-Head Dropout, `L-4.0` query shift, and `Z_q` calibration.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import random
import time
from typing import Dict, List, Optional, Sequence, Tuple

if "LOCAL_RANK" in os.environ:
    os.environ["TRITON_CACHE_DIR"] = f"/tmp/pdw/cache/triton_t1_gpu{os.environ['LOCAL_RANK']}"

import numpy as np
import torch
import torch.distributed as dist
from torch import Tensor, nn
import torch.nn.functional as F
from transformers import AutoConfig, AutoModelForCausalLM
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from sparseattn.dsa.backbone import install_fla_conv
from sparseattn.research.ablation_trainer import atomic_json, atomic_torch_save
from sparseattn.research.eval_multi_ckpt import _exact_teacher_probs_for_queries
from sparseattn.research.indexer_v2 import IndexerV2Config, LayerSharedIndexerStack
from sparseattn.research.muon_opt import HybridMuonAdamW
from sparseattn.training_data.batches import PackedDataset


class StudentWrapper(nn.Module):
    """Wraps a LayerSharedIndexerStack with optional per-head query bias b_r(q) [G, R]."""

    def __init__(
        self,
        num_layers: int,
        cfg: IndexerV2Config,
        *,
        use_head_bias: bool = False,
        w_proj_init_std: Optional[float] = None,
        seed: int = 41,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.num_layers = num_layers
        self.use_head_bias = bool(use_head_bias)
        self.stack = LayerSharedIndexerStack(num_layers, cfg, base_seed=seed)

        if w_proj_init_std is not None:
            for i in range(num_layers):
                mod = self.stack.for_layer(i)
                g = torch.Generator(device="cpu").manual_seed(seed + 1009 * i + 77)
                nn.init.normal_(mod.weights_proj.weight, mean=0.0, std=float(w_proj_init_std), generator=g)

        if self.use_head_bias:
            h_tot = cfg.total_query_heads
            self.bias_projs = nn.ModuleList(
                [nn.Linear(cfg.hidden_size, h_tot, bias=True) for _ in range(num_layers)]
            )
            for bp in self.bias_projs:
                nn.init.zeros_(bp.weight)
                nn.init.zeros_(bp.bias)
        else:
            self.bias_projs = nn.ModuleList()

    def project_layer(
        self,
        layer_idx: int,
        x_q: Tensor,
        x_k: Tensor,
        positions: Tensor,
        cu_seqlens: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor, Tensor, Optional[Tensor]]:
        """Returns (q [N, G, R, D], k [N, G, D], w [N, G, R], b [N, G, R] or None)."""
        mod = self.stack.for_layer(layer_idx)
        if x_q.data_ptr() == x_k.data_ptr():
            q, k, w = mod.project_tokens(x_q, positions, cu_seqlens=cu_seqlens)
        else:
            q, _, w = mod.project_tokens(x_q, positions, cu_seqlens=cu_seqlens)
            _, k, _ = mod.project_tokens(x_k, positions, cu_seqlens=cu_seqlens)
        b: Optional[Tensor] = None
        if self.use_head_bias:
            bp = self.bias_projs[layer_idx]
            b = F.linear(x_q.detach().float(), bp.weight.float(), bp.bias.float()).view(
                -1, self.cfg.num_groups, self.cfg.heads_per_group
            )
        return q, k, w, b


@dataclass
class StudentSlot:
    name: str
    spec: Dict[str, object]
    wrapper: StudentWrapper
    optimizer: torch.optim.Optimizer
    base_lr: float
    warmup_steps: int
    input_shift: int  # 0 or 4
    r_head_dropout: float
    z_cal_weight: float
    out_dir: Path
    lse_tau_start: float = 1.0
    lse_tau_anneal_frac: float = 0.4
    current_lse_tau: float = 1.0
    batch_loss_gpu: Optional[Tensor] = None
    xray_accum: Optional[Dict[str, List[float]]] = None


from sparseattn.research.fused_rhead_kl import fused_rhead_stripe_kl


def compute_teacher_p_stripe(
    q_t: Tensor,           # [H, N, TD] bf16
    k_t: Tensor,           # [G, N, TD] bf16
    teacher_lse: Tensor,   # [H, N] float32
    qs: int,
    qe: int,
    scale: float,
    klen: Optional[int] = None,
) -> Tensor:
    """Return group-averaged teacher probabilities P_stripe [G, Qs, KL] float32."""
    h, n, td = q_t.shape
    g = k_t.shape[0]
    hg = h // g
    kl = n if klen is None else min(n, int(klen))
    q_s = q_t[:, qs:qe, :].view(g, hg, qe - qs, td)
    k_s = k_t[:, :kl, :]
    # Batched GEMM per group: [G, HG*(qe-qs), TD] @ [G, TD, KL] -> [G, HG, Qs, KL]
    logits = torch.bmm(
        q_s.reshape(g, hg * (qe - qs), td).to(torch.bfloat16),
        k_s.transpose(1, 2).to(torch.bfloat16),
    ).float().view(g, hg, qe - qs, kl) * float(scale)
    lse_s = teacher_lse[:, qs:qe].view(g, hg, qe - qs, 1)
    p_g = torch.exp(logits - lse_s).mean(dim=1)  # [G, Qs, KL]
    return p_g


def student_stripe_kl_backward(
    q_proj: Tensor,       # [N, G, R, D]
    k_proj: Tensor,       # [N, G, D]
    w_proj: Tensor,       # [N, G, R]
    b_proj: Optional[Tensor],  # [N, G, R] or None
    p_stripes: List[Tuple[int, int, Tensor, Tensor, Tensor]],
    *,
    activation: str,
    r_head_dropout: float,
    z_cal_weight: float,
    lse_tau: float = 1.0,
    backward: bool,
    grad_scale: float,
    collect_xray: bool = False,
) -> Tuple[Tensor, Optional[Dict[str, float]]]:
    """Exact analytic striped non-local KL + backward over all stripes of a layer."""
    n, g, r, d = q_proj.shape
    device = q_proj.device
    qf = q_proj.detach().permute(1, 2, 0, 3).contiguous()  # [G, R, N, D]
    kf = k_proj.detach().permute(1, 0, 2).contiguous()     # [G, N, D]
    wf = w_proj.detach().permute(1, 2, 0).contiguous().float()  # [G, R, N]
    bf = None if b_proj is None else b_proj.detach().permute(1, 2, 0).contiguous().float()

    gq = torch.zeros_like(qf, dtype=torch.float32) if backward else None
    gk = torch.zeros_like(kf, dtype=torch.float32) if backward else None
    gw = torch.zeros_like(wf, dtype=torch.float32) if backward else None
    gb = torch.zeros_like(bf, dtype=torch.float32) if (backward and bf is not None) else None

    total_kl = torch.zeros((), device=device, dtype=torch.float64)
    total_valid = 0.0
    for _, _, _, _, vcnt in p_stripes:
        total_valid += float(vcnt.item())
    inv_valid = 1.0 / max(total_valid, 1.0)

    xray_std: List[float] = []
    xray_p99: List[float] = []
    xray_share = torch.zeros((r,), device=device, dtype=torch.float64)
    xray_cnt = 0

    kf_bf16_t = kf.to(torch.bfloat16).transpose(1, 2)  # [G, D, N]
    kf_f32 = kf.float()

    for s_idx, (qs, qe, p_nl_norm, nl_mask, _vcnt) in enumerate(p_stripes):
        qlen = qe - qs
        q_s = qf[:, :, qs:qe, :]  # [G, R, Qs, D]
        w_s = wf[:, :, qs:qe].unsqueeze(-1)  # [G, R, Qs, 1]
        b_s = None if bf is None else bf[:, :, qs:qe].unsqueeze(-1)

        # Compute dots [G, R, Qs, N] via cuBLAS bmm (BF16 inputs, FP32 accumulation)
        dots = torch.bmm(
            q_s.reshape(g, r * qlen, d).to(torch.bfloat16),
            kf_bf16_t,
        ).float().view(g, r, qlen, n)
        sr = dots * w_s
        if b_s is not None:
            sr = sr + b_s

        # Optional R-Head Dropout during training (guarantees >= 1 head kept per (g, q)!)
        keep_mask: Optional[Tensor] = None
        if backward and r_head_dropout > 0.0 and r > 1:
            rnd = torch.rand((g, r, qlen, 1), device=device)
            keep_mask = rnd >= float(r_head_dropout)
            # Ensure at least one head survives per (g, q)
            force_idx = rnd.argmax(dim=1, keepdim=True)
            keep_mask.scatter_(1, force_idx, True)
            sr_eff = sr.masked_fill(~keep_mask, -1e9)
        else:
            sr_eff = sr

        if activation == "lse":
            tau = float(lse_tau) if backward else 1.0
            if abs(tau - 1.0) > 1e-6:
                sr_t = (sr / tau)
                if keep_mask is not None:
                    sr_t = sr_t.masked_fill(~keep_mask, -1e9)
                score = tau * torch.logsumexp(sr_t, dim=1)  # [G, Qs, N]
                alpha_r = torch.softmax(sr_t, dim=1)        # exact d(score)/d(sr)!
            else:
                score = torch.logsumexp(sr_eff, dim=1)      # [G, Qs, N]
                alpha_r = torch.softmax(sr_eff, dim=1)      # [G, R, Qs, N]
        elif activation == "mix_lse":
            lse_v = torch.logsumexp(sr_eff, dim=1)
            if keep_mask is not None:
                cnt = keep_mask.float().sum(dim=1).clamp_min(1.0)
                mean_v = torch.where(keep_mask, sr, torch.zeros_like(sr)).sum(dim=1) / cnt
                alpha_r = 0.5 * (keep_mask.float() / cnt[:, None]) + 0.5 * torch.softmax(sr_eff, dim=1)
            else:
                mean_v = sr.mean(dim=1)
                alpha_r = (0.5 / float(r)) + 0.5 * torch.softmax(sr_eff, dim=1)
            score = 0.5 * mean_v + 0.5 * lse_v
        else:
            raise ValueError(f"Unsupported activation {activation!r}")

        if collect_xray and (s_idx == len(p_stripes) // 2 or s_idx == len(p_stripes) - 1):
            nl_f = nl_mask[None, None, :, :].expand(g, r, qlen, n)
            vals = sr[nl_f]
            if vals.numel() > 0:
                xray_std.append(float(vals.std().item()))
                # Fast approximate p99 on a random subset to stay cheap
                sub = vals[:: max(1, vals.numel() // 16384)].abs()
                xray_p99.append(float(torch.quantile(sub, 0.99).item()))
            # Teacher-mass-weighted head responsibility!
            sh = (p_nl_norm[:, None, :, :] * alpha_r).sum(dim=-1).mean(dim=(0, 2))  # [R]
            xray_share += sh.double()
            xray_cnt += 1

        # Exact non-local KL(p_nl_norm || softmax_nl(score))
        score_nl = score.masked_fill(~nl_mask[None, :, :], -1e9)
        lse_k = torch.logsumexp(score_nl, dim=-1, keepdim=True)  # [G, Qs, 1]
        log_q = score_nl - lse_k
        q_prob = torch.exp(log_q) * nl_mask[None, :, :]
        valid_q = (p_nl_norm.sum(dim=-1, keepdim=True) > 1e-6).float()  # [G, Qs, 1]

        # KL = sum_k p * (log p - log q)
        p_safe = p_nl_norm.clamp_min(1e-12)
        kl_q = (p_nl_norm * (torch.log(p_safe) - log_q)).sum(dim=-1) * valid_q.squeeze(-1)
        total_kl = total_kl + kl_q.double().sum()

        if backward:
            assert gq is not None and gk is not None and gw is not None
            scale_q = valid_q * (float(grad_scale) * inv_valid)
            d_score = (q_prob - p_nl_norm) * scale_q  # [G, Qs, N]
            if z_cal_weight > 0.0:
                # Calibrate lse_k -> 0 so single-pass verify lse_q matches Bayes-optimal norm_lse_q!
                d_score = d_score + (2.0 * float(z_cal_weight) * lse_k * scale_q) * q_prob
            d_score = d_score * nl_mask[None, :, :]

            d_sr = d_score[:, None, :, :] * alpha_r  # [G, R, Qs, N]
            if keep_mask is not None:
                d_sr = d_sr.masked_fill(~keep_mask, 0.0)

            if gb is not None:
                gb[:, :, qs:qe] = d_sr.sum(dim=-1)
            gw[:, :, qs:qe] = (d_sr * dots).sum(dim=-1)
            d_dots = (d_sr * w_s).to(torch.bfloat16)  # [G, R, Qs, N]

            gq_s = torch.bmm(d_dots.reshape(g, r * qlen, n), kf.to(torch.bfloat16)).float().view(g, r, qlen, d)
            gq[:, :, qs:qe, :] = gq_s
            gk.add_(
                torch.bmm(
                    d_dots.reshape(g, r * qlen, n).transpose(1, 2),
                    q_s.reshape(g, r * qlen, d).to(torch.bfloat16),
                ).float()
            )

    if backward:
        assert gq is not None and gk is not None and gw is not None
        tensors = [q_proj, k_proj, w_proj]
        grads = [
            gq.permute(2, 0, 1, 3).to(q_proj.dtype),
            gk.permute(1, 0, 2).to(k_proj.dtype),
            gw.permute(2, 0, 1).to(w_proj.dtype),
        ]
        if b_proj is not None and gb is not None:
            tensors.append(b_proj)
            grads.append(gb.permute(2, 0, 1).to(b_proj.dtype))
        torch.autograd.backward(tensors, grads)

    xray_out = None
    if collect_xray and xray_cnt > 0:
        sh = (xray_share / float(xray_cnt)).clamp_min(1e-12)
        sh = sh / sh.sum()
        ent = float(-(sh * torch.log(sh)).sum().item())
        xray_out = {
            "sr_std": sum(xray_std) / max(1, len(xray_std)),
            "sr_p99": sum(xray_p99) / max(1, len(xray_p99)),
            "eff_heads": math.exp(ent),
            "min_share": float(sh.min().item()),
            "max_share": float(sh.max().item()),
        }
    return (total_kl * inv_valid).to(torch.float32), xray_out


def build_default_specs(warm_ckpt: str) -> List[Dict[str, object]]:
    return [
        # --- Track 1A: End-to-End R=8 Pure LSE Optimization Battle (all scratch + Muon!) ---
        {
            "name": "ctrl_r2_d128_mixlse",
            "key_dim": 128, "rope_dim": 64, "heads_per_group": 2,
            "activation": "mix_lse", "w_bias_init": 128 ** -0.5,
            "lr": 3e-3, "use_head_bias": False, "r_head_dropout": 0.0,
        },
        {
            "name": "r8_d128_lse_default",
            "key_dim": 128, "rope_dim": 64, "heads_per_group": 8,
            "activation": "lse", "w_bias_init": 128 ** -0.5,
            "lr": 3e-3, "use_head_bias": False, "r_head_dropout": 0.0,
        },
        {
            "name": "r8_d128_lse_smallinit",
            "key_dim": 128, "rope_dim": 64, "heads_per_group": 8,
            "activation": "lse", "w_bias_init": 0.01 * (128 ** -0.5),
            "w_proj_init_std": 1e-3,
            "lr": 3e-3, "use_head_bias": False, "r_head_dropout": 0.0,
        },
        {
            "name": "r8_d128_lse_smallinit_br",
            "key_dim": 128, "rope_dim": 64, "heads_per_group": 8,
            "activation": "lse", "w_bias_init": 0.01 * (128 ** -0.5),
            "w_proj_init_std": 1e-3,
            "lr": 3e-3, "use_head_bias": True, "r_head_dropout": 0.0,
        },
        {
            "name": "r8_d128_lse_smallinit_rdrop015",
            "key_dim": 128, "rope_dim": 64, "heads_per_group": 8,
            "activation": "lse", "w_bias_init": 0.01 * (128 ** -0.5),
            "w_proj_init_std": 1e-3,
            "lr": 3e-3, "use_head_bias": False, "r_head_dropout": 0.15,
        },
        {
            "name": "r8_d128_lse_smallinit_br_rdrop015",
            "key_dim": 128, "rope_dim": 64, "heads_per_group": 8,
            "activation": "lse", "w_bias_init": 0.01 * (128 ** -0.5),
            "w_proj_init_std": 1e-3,
            "lr": 3e-3, "use_head_bias": True, "r_head_dropout": 0.15,
        },
        {
            "name": "r8_d128_lse_tau4",
            "key_dim": 128, "rope_dim": 64, "heads_per_group": 8,
            "activation": "lse", "w_bias_init": 128 ** -0.5,
            "lr": 3e-3, "use_head_bias": False, "r_head_dropout": 0.0,
            "lse_tau_start": 4.0, "lse_tau_anneal_frac": 0.4,
        },
        {
            "name": "r8_d128_lse_smallinit_tau3_br",
            "key_dim": 128, "rope_dim": 64, "heads_per_group": 8,
            "activation": "lse", "w_bias_init": 0.01 * (128 ** -0.5),
            "w_proj_init_std": 1e-3,
            "lr": 3e-3, "use_head_bias": True, "r_head_dropout": 0.0,
            "lse_tau_start": 3.0, "lse_tau_anneal_frac": 0.4,
        },
        {
            "name": "r8_d64_lse_smallinit_br",
            "key_dim": 64, "rope_dim": 32, "heads_per_group": 8,
            "activation": "lse", "w_bias_init": 0.01 * (64 ** -0.5),
            "w_proj_init_std": 1e-3,
            "lr": 3e-3, "use_head_bias": True, "r_head_dropout": 0.0,
        },
        # --- Track 1B: Production P4_5 L-4.0 Predictive-Shift D=128 Distillation ---
        {
            "name": "l4_d128_s2_warm_muon",
            "init_ckpt": warm_ckpt,
            "input_shift": 4,
            "lr": 1.5e-3, "use_head_bias": False, "r_head_dropout": 0.0, "z_cal_weight": 0.0,
        },
        {
            "name": "l4_d128_s2_warm_muon_zcal",
            "init_ckpt": warm_ckpt,
            "input_shift": 4,
            "lr": 1.5e-3, "use_head_bias": False, "r_head_dropout": 0.0, "z_cal_weight": 2e-3,
        },
    ]


class Track1SharedTeacherEngine:
    def __init__(
        self,
        model,
        att_layers: Sequence[int],
        students: Sequence[StudentSlot],
        stripe_q: int = 256,
    ) -> None:
        self.model = model
        self.text = getattr(model.model, "language_model", model.model)
        self.text_config = self.text.config
        self.att_layers = list(att_layers)
        self.att_index = {native: j for j, native in enumerate(self.att_layers)}
        self.num_layers = len(self.att_layers)
        self.students = list(students)
        self.stripe_q = int(stripe_q)
        self.key = f"track1_r8_l4_{id(self)}"
        ALL_ATTENTION_FUNCTIONS.register(self.key, self._attention)

        self.attn_inputs: Dict[int, Tensor] = {}
        self.layer_residuals: Dict[int, Tensor] = {}
        self.hooks = []
        for j, native in enumerate(self.att_layers):
            self.hooks.append(self.text.layers[native].register_forward_pre_hook(self._make_res_hook(j), with_kwargs=True))
            self.hooks.append(self.text.layers[native].self_attn.register_forward_pre_hook(self._make_attn_hook(j), with_kwargs=True))

        self.cu: Optional[Tensor] = None
        self.positions: Optional[Tensor] = None
        self.pos_i32: Optional[Tensor] = None
        self.starts: Optional[Tensor] = None
        self.starts_i32: Optional[Tensor] = None
        self.seg_ids: Optional[Tensor] = None
        self.pair_cache: Optional[Dict[str, object]] = None
        self.backward = True
        self.collect_xray = False
        self.eval_budgets: Tuple[int, ...] = ()
        self.val_losses: Dict[str, List[float]] = {}
        self.val_masses: Dict[str, Dict[int, List[float]]] = {}

    def _make_res_hook(self, j: int):
        def _h(mod, a_args, a_kw):
            h = a_kw.get("hidden_states", a_args[0] if a_args else None)
            self.layer_residuals[j] = h[0].detach()
        return _h

    def _make_attn_hook(self, j: int):
        def _h(mod, a_args, a_kw):
            h = a_kw.get("hidden_states", a_args[0] if a_args else None)
            self.attn_inputs[j] = h[0].detach()
        return _h

    def close(self) -> None:
        for h in self.hooks:
            h.remove()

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
        # lse shape from varlen_attn is [H, N] or [N, H] -> normalize to [H, N]
        if lse.shape[0] == n and lse.shape[1] == q.shape[0]:
            lse = lse.transpose(0, 1).contiguous()
        return out, lse.float()

    def _attention(self, module, query: Tensor, key: Tensor, value: Tensor, attention_mask, **kwargs):
        assert self.cu is not None and self.positions is not None and self.starts is not None and self.seg_ids is not None
        assert self.pos_i32 is not None and self.starts_i32 is not None
        q, k, v = query[0], key[0], value[0]
        j = self.att_index[module.layer_idx]
        attn_out, teacher_lse = self._dense_attn(q, k, v, module.scaling)

        x_cur = self.attn_inputs.pop(j)
        x_shift: Optional[Tensor] = None
        if any(st.input_shift == 4 for st in self.students):
            if j > 0:
                res_prev = self.layer_residuals[j - 1]
                x_shift = self.text.layers[self.att_layers[j]].input_layernorm(res_prev).detach()
            else:
                x_shift = x_cur
        if j - 1 in self.layer_residuals:
            del self.layer_residuals[j - 1]

        # Production stride-2 pair sharing: leader (even j) projects once and serves both
        # leader (even j) and follower (odd j). Cache leader teacher & inputs on even j,
        # then run all students ONCE per pair on odd j against 0.5*(P_even + P_odd)!
        if j % 2 == 0 and (j + 1) < self.num_layers:
            self.pair_cache = {
                "j0": j,
                "q0": q.detach(),
                "k0": k.detach(),
                "lse0": teacher_lse.detach(),
                "scale0": float(module.scaling),
                "x_cur0": x_cur,
                "x_shift0": x_shift,
            }
            return attn_out[None], None

        pc = self.pair_cache
        self.pair_cache = None
        assert pc is not None
        j0 = int(pc["j0"])
        q0: Tensor = pc["q0"]          # type: ignore[assignment]
        k0: Tensor = pc["k0"]          # type: ignore[assignment]
        lse0: Tensor = pc["lse0"]      # type: ignore[assignment]
        scale0: float = float(pc["scale0"])
        x_cur0: Tensor = pc["x_cur0"]  # type: ignore[assignment]
        x_shift0: Optional[Tensor] = pc["x_shift0"]  # type: ignore[assignment]

        n = int(self.positions.numel())
        pos = self.positions
        seg = self.seg_ids
        sink = 4
        local = 124

        # Optional tail exact teacher probs for Top-K mass evaluation (averaged over leader & follower!)
        p_tail = None
        q_tail_idx = None
        a = b = 0
        if (not self.backward) and self.eval_budgets:
            bounds = self.cu.detach().cpu().tolist()
            seg_idx = max(range(len(bounds) - 1), key=lambda i: bounds[i + 1] - bounds[i])
            a, b = bounds[seg_idx], bounds[seg_idx + 1]
            if b - a >= 4:
                q_tail_start = max(a, b - min(64, b - a))
                q_tail_idx = torch.arange(q_tail_start, b, device=q.device, dtype=torch.long)
                p_tail_0 = _exact_teacher_probs_for_queries(q0, k0, q_tail_idx, a, b, scale0)
                p_tail_1 = _exact_teacher_probs_for_queries(q, k, q_tail_idx, a, b, module.scaling)
                p_tail = 0.5 * (p_tail_0 + p_tail_1)

        # Project all students ONCE for this pair using leader's hidden state (matches SGLang s2 & P4_5!)
        pair_weight = 2.0 / float(self.num_layers)
        device = q.device
        st_states = []
        for st in self.students:
            xq_in = x_shift0 if (st.input_shift == 4 and x_shift0 is not None) else x_cur0
            with torch.enable_grad() if self.backward else torch.no_grad():
                qp, kp, wp, bp = st.wrapper.project_layer(j0, xq_in, x_cur0, pos, cu_seqlens=self.cu)
            _, g_s, r_s, d_s = qp.shape
            qf = qp.detach().permute(1, 2, 0, 3).contiguous()         # [G, R, N, D]
            kf = kp.detach().permute(1, 0, 2).contiguous()            # [G, N, D]
            wf = wp.detach().permute(1, 2, 0).contiguous().float()    # [G, R, N]
            bf = None if bp is None else bp.detach().permute(1, 2, 0).contiguous().float()
            kf_bf16 = kf.to(torch.bfloat16)
            st_states.append({
                "st": st,
                "qp": qp, "kp": kp, "wp": wp, "bp": bp,
                "qf": qf, "qf_bf16": qf.to(torch.bfloat16),
                "kf": kf, "kf_bf16": kf_bf16,
                "wf": wf, "bf": bf,
                "g": g_s, "r": r_s, "d": d_s,
                "gq": torch.zeros_like(qf, dtype=torch.float32) if self.backward else None,
                "gk": torch.zeros_like(kf, dtype=torch.float32) if self.backward else None,
                "gw": torch.zeros_like(wf, dtype=torch.float32) if self.backward else None,
                "gb": torch.zeros_like(bf, dtype=torch.float32) if (self.backward and bf is not None) else None,
                "total_kl": torch.zeros((), device=device, dtype=torch.float64),
                "xray_std": [], "xray_p99": [],
                "xray_share": torch.zeros((r_s,), device=device, dtype=torch.float64),
                "xray_cnt": 0,
            })

        eff_stripe_q = min(self.stripe_q, 128) if n >= 32768 else self.stripe_q
        all_qs = list(range(0, n, eff_stripe_q))
        if (not self.backward) and n > 16384 and len(all_qs) > 16:
            idxs = np.linspace(0, len(all_qs) - 1, 16, dtype=np.int64)
            all_qs = [all_qs[int(i)] for i in sorted(set(idxs.tolist()))]
        n_stripes_est = len(all_qs)
        mid_stripe = n_stripes_est // 2
        last_stripe = max(0, n_stripes_est - 1)
        total_valid = 0.0

        for s_idx, qs in enumerate(all_qs):
            qe = min(n, qs + eff_stripe_q)
            klen = min(n, max(0, qe - local + 1))
            if klen <= sink:
                continue
            nl_mask = (
                (seg[None, :klen] == seg[qs:qe, None])
                & (pos[None, :klen] >= sink)
                & (pos[None, :klen] <= pos[qs:qe, None] - local)
            )
            if not bool(nl_mask.any().item()):
                continue
            p_g0 = compute_teacher_p_stripe(q0, k0, lse0, qs, qe, scale0, klen=klen)
            p_g1 = compute_teacher_p_stripe(q, k, teacher_lse, qs, qe, module.scaling, klen=klen)
            p_nl0 = p_g0 * nl_mask[None, :, :]
            p_nl1 = p_g1 * nl_mask[None, :, :]
            del p_g0, p_g1
            m0 = p_nl0.sum(dim=-1, keepdim=True)
            m1 = p_nl1.sum(dim=-1, keepdim=True)
            v0 = m0 > 1e-6
            v1 = m1 > 1e-6
            pn0 = torch.where(v0, p_nl0 / m0.clamp_min(1e-12), torch.zeros_like(p_nl0))
            pn1 = torch.where(v1, p_nl1 / m1.clamp_min(1e-12), torch.zeros_like(p_nl1))
            del p_nl0, p_nl1, m0, m1
            vcnt_mask = v0.float() + v1.float()  # [G, Qs, 1] in {0, 1, 2}
            valid_q_b = vcnt_mask > 0.5
            vcnt = float(valid_q_b.float().sum().item())
            if vcnt <= 0.0:
                del pn0, pn1, v0, v1, vcnt_mask, valid_q_b, nl_mask
                continue
            p_nl_norm = ((pn0 + pn1) / vcnt_mask.clamp_min(1.0)).contiguous()
            del pn0, pn1, v0, v1, vcnt_mask
            valid_q = valid_q_b.squeeze(-1).float().contiguous()  # [G, Qs]
            h_p = (p_nl_norm * torch.log(p_nl_norm.clamp_min(1e-12))).sum(dim=-1).contiguous()  # [G, Qs]
            del valid_q_b
            total_valid += vcnt
            qlen = qe - qs
            do_x = self.collect_xray and (s_idx == mid_stripe or s_idx == last_stripe)

            for sd in st_states:
                st = sd["st"]
                g_s, r_s, d_s = sd["g"], sd["r"], sd["d"]
                q_s_bf16 = sd["qf_bf16"][:, :, qs:qe, :].contiguous()          # [G, R, Qs, D]
                k_s_bf16 = sd["kf_bf16"][:, :klen, :]                          # [G, KL, D]
                w_s = sd["wf"][:, :, qs:qe].contiguous()                       # [G, R, Qs]
                b_s = None if sd["bf"] is None else sd["bf"][:, :, qs:qe].contiguous()

                dots_bf16 = torch.bmm(
                    q_s_bf16.view(g_s, r_s * qlen, d_s),
                    k_s_bf16.transpose(1, 2),
                ).view(g_s, r_s, qlen, klen).contiguous()

                keep_u8: Optional[Tensor] = None
                if self.backward and st.r_head_dropout > 0.0 and r_s > 1:
                    rnd = torch.rand((g_s, r_s, qlen), device=device)
                    km = rnd >= float(st.r_head_dropout)
                    force_idx = rnd.argmax(dim=1, keepdim=True)
                    km.scatter_(1, force_idx, True)
                    keep_u8 = km.to(torch.uint8).contiguous()

                tau = float(st.current_lse_tau) if self.backward else 1.0
                row_kl, d_dots, dw_s, db_s = fused_rhead_stripe_kl(
                    dots_bf16,
                    p_nl_norm,
                    valid_q,
                    h_p,
                    w_s,
                    b_s,
                    keep_u8,
                    self.starts_i32,
                    self.pos_i32,
                    qs=qs,
                    sink=sink,
                    local=local,
                    activation=st.wrapper.cfg.activation,
                    lse_tau=tau,
                    z_cal_weight=float(st.z_cal_weight) if self.backward else 0.0,
                    backward=self.backward,
                )
                sd["total_kl"] = sd["total_kl"] + row_kl.double().sum()

                if do_x:
                    with torch.no_grad():
                        sr = dots_bf16.float() * w_s.unsqueeze(-1)
                        if b_s is not None:
                            sr = sr + b_s.unsqueeze(-1)
                        nl_f = nl_mask[None, None, :, :].expand(g_s, r_s, qlen, klen)
                        vals = sr[nl_f]
                        if vals.numel() > 0:
                            sd["xray_std"].append(float(vals.std().item()))
                            sub = vals[:: max(1, vals.numel() // 16384)].abs()
                            sd["xray_p99"].append(float(torch.quantile(sub, 0.99).item()))
                        sr_x = sr / tau if (st.wrapper.cfg.activation == "lse" and abs(tau - 1.0) > 1e-6) else sr
                        if keep_u8 is not None:
                            sr_x = sr_x.masked_fill(keep_u8.unsqueeze(-1) == 0, -1e9)
                        sm = torch.softmax(sr_x, dim=1)
                        if st.wrapper.cfg.activation == "mix_lse":
                            alpha_r = (0.5 / float(r_s)) + 0.5 * sm
                        else:
                            alpha_r = sm
                        sh = (p_nl_norm[:, None, :, :] * alpha_r).sum(dim=-1).mean(dim=(0, 2))
                        sd["xray_share"] += sh.double()
                        sd["xray_cnt"] += 1
                        del sr, sr_x, sm, alpha_r

                if self.backward:
                    assert d_dots is not None and dw_s is not None
                    sd["gw"][:, :, qs:qe] = dw_s
                    if sd["gb"] is not None and db_s is not None:
                        sd["gb"][:, :, qs:qe] = db_s
                    dd_2d = d_dots.view(g_s, r_s * qlen, klen)
                    sd["gq"][:, :, qs:qe, :] = torch.bmm(dd_2d, k_s_bf16).float().view(g_s, r_s, qlen, d_s)
                    sd["gk"][:, :klen, :].add_(
                        torch.bmm(dd_2d.transpose(1, 2), q_s_bf16.view(g_s, r_s * qlen, d_s)).float()
                    )
                del dots_bf16, d_dots
            del p_nl_norm, valid_q, h_p, nl_mask

        inv_valid = 1.0 / max(total_valid, 1.0)
        grad_mult = pair_weight * inv_valid
        for sd in st_states:
            st = sd["st"]
            kl_val = (sd["total_kl"] * inv_valid).to(torch.float32)
            if self.backward:
                tensors = [sd["qp"], sd["kp"], sd["wp"]]
                grads = [
                    (sd["gq"] * grad_mult).permute(2, 0, 1, 3).to(sd["qp"].dtype),
                    (sd["gk"] * grad_mult).permute(1, 0, 2).to(sd["kp"].dtype),
                    (sd["gw"] * grad_mult).permute(2, 0, 1).to(sd["wp"].dtype),
                ]
                if sd["bp"] is not None and sd["gb"] is not None:
                    tensors.append(sd["bp"])
                    grads.append((sd["gb"] * grad_mult).permute(2, 0, 1).to(sd["bp"].dtype))
                torch.autograd.backward(tensors, grads)
                assert st.batch_loss_gpu is not None
                st.batch_loss_gpu = st.batch_loss_gpu + kl_val.double() * pair_weight
                if self.collect_xray and sd["xray_cnt"] > 0 and st.xray_accum is not None:
                    sh = (sd["xray_share"] / float(sd["xray_cnt"])).clamp_min(1e-12)
                    sh = sh / sh.sum()
                    ent = float(-(sh * torch.log(sh)).sum().item())
                    xray_out = {
                        "sr_std": sum(sd["xray_std"]) / max(1, len(sd["xray_std"])),
                        "sr_p99": sum(sd["xray_p99"]) / max(1, len(sd["xray_p99"])),
                        "eff_heads": math.exp(ent),
                        "min_share": float(sh.min().item()),
                        "max_share": float(sh.max().item()),
                    }
                    for k_x, v_x in xray_out.items():
                        st.xray_accum.setdefault(k_x, []).append(v_x)
            else:
                self.val_losses.setdefault(st.name, []).append(float(kl_val.item()))
                if p_tail is not None and q_tail_idx is not None:
                    with torch.no_grad():
                        key_pos = pos[a:b]
                        qp_s = sd["qp"][q_tail_idx]  # [Qt, G, R, D]
                        kp_s = sd["kp"][a:b]         # [L, G, D]
                        wp_s = sd["wp"][q_tail_idx]  # [Qt, G, R]
                        bp_s = None if sd["bp"] is None else sd["bp"][q_tail_idx]
                        dots = torch.einsum("qgrd,kgd->grqk", qp_s.float(), kp_s.float())
                        sr = dots * wp_s.permute(1, 2, 0).unsqueeze(-1).float()
                        if bp_s is not None:
                            sr = sr + bp_s.permute(1, 2, 0).unsqueeze(-1).float()
                        if st.wrapper.cfg.activation == "lse":
                            sc = torch.logsumexp(sr, dim=1)
                        else:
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

        return attn_out[None], None

    def run_batch(
        self,
        batch: Dict[str, object],
        *,
        backward: bool,
        collect_xray: bool = False,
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
        self.starts = torch.as_tensor(starts_cpu, device=device, dtype=torch.long)
        self.starts_i32 = self.starts.to(torch.int32).contiguous()
        self.seg_ids = torch.as_tensor(seg_ids_np, device=device, dtype=torch.long)
        self.pair_cache = None
        self.backward = backward
        self.collect_xray = collect_xray
        self.eval_budgets = eval_budgets
        self.val_losses = {}
        self.val_masses = {}

        for st in self.students:
            st.wrapper.train(backward)
            if backward:
                st.batch_loss_gpu = torch.zeros((), device=device, dtype=torch.float64)
                st.xray_accum = {} if collect_xray else None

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
            self.pair_cache = None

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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, default=Path("/tmp/pdw/models/qwen3.8-27b"))
    ap.add_argument("--corpus-dir", type=Path, default=Path("/tmp/pdw/corpus_coding_long_v1"))
    ap.add_argument("--train-plan", default="plan-16384")
    ap.add_argument("--val-plans", default="val-swesmith-16384,val-swesmith-65536")
    ap.add_argument("--warm-ckpt", default="/tmp/pdw/checkpoints/s2_ti_rope64_d128_muon_1e3_tok64M.pt")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=240)
    ap.add_argument("--eval-every", type=int, default=60)
    ap.add_argument("--val-batches", type=int, default=4)
    ap.add_argument("--stripe-q", type=int, default=256)
    ap.add_argument("--seed", type=int, default=41)
    ap.add_argument("--only", default="", help="Optional comma-separated subset of student names")
    ap.add_argument("--resume-student-dir", type=Path, default=None, help="Optional dir containing <student>/weights-final.pt to resume from")
    ap.add_argument("--lr-scale", type=float, default=1.0, help="Global LR multiplier (e.g. 0.35 for polish stage)")
    ap.add_argument("--start-batch-offset", type=int, default=0, help="Global batch offset into train_ds to resume on unseen data")
    args = ap.parse_args()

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

    specs = build_default_specs(args.warm_ckpt)
    if args.only.strip():
        want = {x.strip() for x in args.only.split(",") if x.strip()}
        specs = [s for s in specs if s["name"] in want]

    students: List[StudentSlot] = []
    for spec in specs:
        name = str(spec["name"])
        ckpt = None
        resume_p = (args.resume_student_dir / name / "weights-final.pt") if args.resume_student_dir is not None else None
        if resume_p is not None and resume_p.exists():
            ckpt = torch.load(str(resume_p), map_location="cpu", weights_only=False)
            icfg = IndexerV2Config(**ckpt["indexer_cfg"])
            if rank == 0:
                print(f"[resume] Loaded {name} from {resume_p}", flush=True)
        elif spec.get("init_ckpt"):
            ckpt = torch.load(str(spec["init_ckpt"]), map_location="cpu", weights_only=False)
            icfg = IndexerV2Config(**ckpt["indexer_cfg"])
        else:
            icfg = IndexerV2Config(
                hidden_size=int(text.config.hidden_size),
                num_groups=int(text.config.num_key_value_heads),
                heads_per_group=int(spec["heads_per_group"]),
                key_dim=int(spec["key_dim"]),
                rope_mode="legacy",
                rope_dim=int(spec["rope_dim"]),
                rope_theta=10_000_000.0,
                activation=str(spec["activation"]),
                q_rms_norm=True,
                k_rms_norm=True,
                per_group_k=True,
                sink_tokens=4,
                local_window=124,
                page_size=1,
                layer_share_stride=1,
                w_bias_init=float(spec.get("w_bias_init", 0.0)),
            )
        icfg.validate()
        wrapper = StudentWrapper(
            num_attn,
            icfg,
            use_head_bias=bool(spec.get("use_head_bias", False)),
            w_proj_init_std=spec.get("w_proj_init_std"),
            seed=args.seed,
        ).to(device)
        if ckpt is not None:
            wrapper.stack.load_state_dict(ckpt["stack"])
            if wrapper.use_head_bias and ckpt.get("bias_projs") is not None:
                wrapper.bias_projs.load_state_dict(ckpt["bias_projs"])
        # Ensure identical initial weights across DDP ranks
        if world_size > 1:
            for p in wrapper.parameters():
                dist.broadcast(p.data, src=0)

        base_lr = float(spec.get("lr", 3e-3)) * float(args.lr_scale)
        opt = HybridMuonAdamW(
            wrapper.named_parameters(),
            muon_lr=base_lr,
            adamw_lr=min(base_lr, 3e-3),
            muon_momentum=0.95,
            betas=(0.9, 0.95),
            weight_decay=0.0,
        )
        students.append(
            StudentSlot(
                name=name,
                spec=spec,
                wrapper=wrapper,
                optimizer=opt,
                base_lr=base_lr,
                warmup_steps=min(20, max(5, args.steps // 12)),
                input_shift=int(spec.get("input_shift", 0)),
                r_head_dropout=float(spec.get("r_head_dropout", 0.0)),
                z_cal_weight=float(spec.get("z_cal_weight", 0.0)),
                out_dir=args.out_dir / name,
                lse_tau_start=float(spec.get("lse_tau_start", 1.0)),
                lse_tau_anneal_frac=float(spec.get("lse_tau_anneal_frac", 0.4)),
                current_lse_tau=float(spec.get("lse_tau_start", 1.0)),
            )
        )

    train_ds = PackedDataset(args.corpus_dir, args.corpus_dir / args.train_plan, include_metadata=False)
    val_sets = {
        vp.strip(): PackedDataset(args.corpus_dir, args.corpus_dir / vp.strip(), include_metadata=False)
        for vp in args.val_plans.split(",")
        if vp.strip() and (args.corpus_dir / vp.strip() / "manifest.json").exists()
    }
    engine = Track1SharedTeacherEngine(model, att_layers, students, stripe_q=args.stripe_q)
    curve_path = args.out_dir / "curve.jsonl"

    def run_eval(step_num: int, cum_toks: int) -> Dict[str, object]:
        row: Dict[str, object] = {"step": step_num, "tokens": cum_toks, "val": {}}
        for vp_name, vds in val_sets.items():
            kl_acc: Dict[str, List[float]] = {st.name: [] for st in students}
            m_acc: Dict[str, Dict[int, List[float]]] = {st.name: {1024: [], 2048: []} for st in students}
            nb = min(args.val_batches, len(vds))
            for bi in range(rank, nb, world_size):
                kls = engine.run_batch(vds[bi], backward=False, eval_budgets=(1024, 2048))
                for st in students:
                    kl_acc[st.name].append(kls[st.name])
                    for kb in (1024, 2048):
                        ms = engine.val_masses.get(st.name, {}).get(kb) or []
                        if ms:
                            m_acc[st.name][kb].append(sum(ms) / len(ms))
            # All-reduce mean across ranks
            vp_res: Dict[str, Dict[str, float]] = {}
            for st in students:
                vec = torch.tensor(
                    [
                        sum(kl_acc[st.name]),
                        float(len(kl_acc[st.name])),
                        sum(m_acc[st.name][1024]),
                        float(len(m_acc[st.name][1024])),
                        sum(m_acc[st.name][2048]),
                        float(len(m_acc[st.name][2048])),
                    ],
                    device=device,
                    dtype=torch.float64,
                )
                if world_size > 1:
                    dist.all_reduce(vec, op=dist.ReduceOp.SUM)
                vp_res[st.name] = {
                    "kl": round(float(vec[0] / max(vec[1], 1.0)), 5),
                    "m1024": round(float(vec[2] / max(vec[3], 1.0)), 5),
                    "m2048": round(float(vec[4] / max(vec[5], 1.0)), 5),
                }
            row["val"][vp_name] = vp_res
        if rank == 0:
            print(f"\n=== EVAL step={step_num} tokens={cum_toks/1e6:.2f}M ===", flush=True)
            for st in students:
                parts = []
                for vp_name, vp_res in row["val"].items():
                    r_v = vp_res[st.name]
                    short_vp = vp_name.replace("val-swesmith-", "")
                    parts.append(f"{short_vp}: KL={r_v['kl']:.4f} m1k={r_v['m1024']*100:.2f}% m2k={r_v['m2048']*100:.2f}%")
                print(f"  {st.name:34s} | " + " | ".join(parts), flush=True)
            with curve_path.open("a") as f:
                f.write(json.dumps(row) + "\n")
        return row

    if rank == 0:
        print(f"[track1] Training {len(students)} students on {world_size}xH200 for {args.steps} steps ({args.train_plan})", flush=True)

    # Step-0 eval
    run_eval(0, 0)

    cum_tokens = 0
    t_start = time.time()
    n_train = len(train_ds)
    for step in range(1, args.steps + 1):
        t0 = time.time()
        idx = (int(args.start_batch_offset) + (step - 1) * world_size + rank) % n_train
        batch = train_ds[idx]
        step_toks = torch.tensor(int(len(batch["input_ids"])), device=device, dtype=torch.int64)
        if world_size > 1:
            dist.all_reduce(step_toks, op=dist.ReduceOp.SUM)
        cum_tokens += int(step_toks.item())

        for st in students:
            st.optimizer.zero_grad(set_to_none=True)
            if st.lse_tau_start > 1.0:
                anneal_steps = max(1, int(round(args.steps * st.lse_tau_anneal_frac)))
                p_tau = min(1.0, float(step - 1) / float(anneal_steps))
                st.current_lse_tau = 1.0 + (st.lse_tau_start - 1.0) * 0.5 * (1.0 + math.cos(math.pi * p_tau))
            else:
                st.current_lse_tau = 1.0

        do_xray = (step in (1, 10, 30)) or (step % args.eval_every == 0) or (step == args.steps)
        losses = engine.run_batch(batch, backward=True, collect_xray=do_xray)

        # Cosine LR schedule with warmup
        for st in students:
            sync_grads(st.wrapper, world_size)
            torch.nn.utils.clip_grad_norm_(st.wrapper.parameters(), 1.0)
            if step <= st.warmup_steps:
                lr_mult = float(step) / float(max(1, st.warmup_steps))
            else:
                prog = float(step - st.warmup_steps) / float(max(1, args.steps - st.warmup_steps))
                lr_mult = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))
            for pg in st.optimizer.param_groups:
                if "init_lr" not in pg:
                    pg["init_lr"] = pg["lr"]
                pg["lr"] = pg["init_lr"] * lr_mult
            st.optimizer.step()

        dt = time.time() - t0
        if rank == 0 and (do_xray or step % 20 == 0):
            print(f"[step {step:3d}/{args.steps}] {dt:.2f}s cum={cum_tokens/1e6:.2f}M", flush=True)
            for st in students:
                xstr = ""
                if do_xray and st.xray_accum:
                    xa = {k: sum(v) / len(v) for k, v in st.xray_accum.items()}
                    xstr = (
                        f" | sr_std={xa['sr_std']:.3f} p99={xa['sr_p99']:.2f} "
                        f"effH={xa['eff_heads']:.2f}/{st.wrapper.cfg.heads_per_group} "
                        f"min/max={xa['min_share']:.3f}/{xa['max_share']:.3f}"
                    )
                print(f"    {st.name:34s} train_kl={losses[st.name]:.4f}{xstr}", flush=True)

        if step % args.eval_every == 0 or step == args.steps:
            run_eval(step, cum_tokens)

    # Export drop-in checkpoints on rank 0
    if rank == 0:
        for st in students:
            st.out_dir.mkdir(parents=True, exist_ok=True)
            ckpt_payload = {
                "indexer_cfg": st.wrapper.cfg.to_dict(),
                "num_layers": num_attn,
                "attention_layers": att_layers,
                "stack": {k: v.cpu() for k, v in st.wrapper.stack.state_dict().items()},
                "use_head_bias": st.wrapper.use_head_bias,
                "bias_projs": {k: v.cpu() for k, v in st.wrapper.bias_projs.state_dict().items()} if st.wrapper.use_head_bias else None,
                "input_shift": st.input_shift,
                "step": args.steps,
                "tokens": cum_tokens,
            }
            atomic_torch_save(ckpt_payload, st.out_dir / "weights-final.pt")
        print(f"\n[track1] ALL DONE in {(time.time() - t_start)/60:.1f} min -> {args.out_dir}", flush=True)

    engine.close()
    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
