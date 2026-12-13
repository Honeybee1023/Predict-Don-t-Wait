"""Multi-Student Shared-Teacher 8-GPU DDP Indexer Trainer.

Runs ONE frozen 27B Teacher backbone forward per microbatch and trains N distinct
Indexer students simultaneously inside the same attention layer hooks, sharing
the expensive 27B forward pass (~95% of step time) while keeping each student's
exact FP64-verified `fused_group_kl` gradients, optimizer, LR schedule, and
resumable checkpoints completely independent.

Also supports joint 16K + 64K validation of all N students in ONE shared Teacher
forward pass at token milestones (e.g. 0M, 4M, 8M, 16M, 32M, 64M, 118M) for
apples-to-apples Data Scaling curves.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

if "LOCAL_RANK" in os.environ and "TRITON_CACHE_DIR" not in os.environ:
    os.environ["TRITON_CACHE_DIR"] = f"/tmp/pdw/triton_cache_gpu{os.environ['LOCAL_RANK']}"
elif "LOCAL_RANK" in os.environ:
    base_cache = os.environ["TRITON_CACHE_DIR"]
    if not base_cache.endswith(f"_gpu{os.environ['LOCAL_RANK']}"):
        os.environ["TRITON_CACHE_DIR"] = f"{base_cache}_gpu{os.environ['LOCAL_RANK']}"

import numpy as np
import torch
import torch.distributed as dist
from torch import Tensor
from transformers import AutoConfig, AutoModelForCausalLM
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from sparseattn.training_data.batches import PackedDataset

from .ablation_trainer import (
    atomic_json,
    atomic_torch_save,
    compute_layer_striped_loss,
)
from .eval_multi_ckpt import _exact_teacher_probs_for_queries
from .indexer_v2 import IndexerV2Config, LayerSharedIndexerStack
from .muon_opt import HybridMuonAdamW
from .presets import ABLATION_PRESETS
from .shared_p_stripe_kl import StudentKLInput, shared_p_stripe_multi_student_kl


def init_teacher_exact_svd(
    stack: LayerSharedIndexerStack,
    model,
    att_layers: Sequence[int],
    text_config,
) -> None:
    """Initialize a Per-Group-K Indexer stack from Teacher q_proj/k_proj via exact RoPE + NoPE SVD."""
    cfg = stack.cfg
    if not cfg.per_group_k:
        raise ValueError("teacher_init='exact_svd' requires per_group_k=True")
    text_layers = getattr(model.model, "language_model", model.model).layers
    g_t = int(cfg.num_groups)
    h_sub_t = int(cfg.heads_per_group)
    d_t = int(cfg.key_dim)
    td_t = int(getattr(text_config, "head_dim", text_config.hidden_size // text_config.num_attention_heads))
    hg_t = int(text_config.num_attention_heads) // g_t
    hid_t = int(text_config.hidden_size)
    p_rot = float(getattr(text_config, "partial_rotary_factor", 1.0))
    t_rd = int(round(td_t * p_rot))
    with torch.no_grad():
        for l_idx, idx_mod in enumerate(stack.modules_unique):
            native_li = att_layers[l_idx * cfg.layer_share_stride]
            attn = text_layers[native_li].self_attn
            wq_raw = attn.q_proj.weight.detach().float()
            if wq_raw.shape[0] == g_t * hg_t * td_t * 2:
                W_q = wq_raw.view(g_t, hg_t, 2, td_t, hid_t)[:, :, 0, :, :]
            else:
                W_q = wq_raw.view(g_t, hg_t, td_t, hid_t)
            W_k = attn.k_proj.weight.detach().float().view(g_t, td_t, hid_t)
            if type(attn.k_norm).__name__.startswith("Qwen3_5"):
                gamma_k = 1.0 + attn.k_norm.weight.detach().float()
                gamma_q = 1.0 + attn.q_norm.weight.detach().float()
            else:
                gamma_k = attn.k_norm.weight.detach().float()
                gamma_q = attn.q_norm.weight.detach().float()

            W_q_sub = torch.empty((g_t, h_sub_t, td_t, hid_t), dtype=torch.float32, device=W_q.device)
            if h_sub_t <= hg_t:
                chunks = torch.tensor_split(torch.arange(hg_t), h_sub_t)
                for h_i, ch in enumerate(chunks):
                    W_q_sub[:, h_i] = W_q[:, ch.tolist()].mean(dim=1)
            else:
                for h_i in range(h_sub_t):
                    W_q_sub[:, h_i] = W_q[:, h_i % hg_t]

            rd = idx_mod.pos_enc.effective_rope_dim
            if d_t == td_t and rd == t_rd:
                idx_mod.wk.weight.copy_(W_k.reshape(g_t * d_t, hid_t).to(idx_mod.wk.weight.dtype))
                idx_mod.wq.weight.copy_(W_q_sub.reshape(g_t * h_sub_t * d_t, hid_t).to(idx_mod.wq.weight.dtype))
                if idx_mod.k_norm is not None:
                    idx_mod.k_norm.weight.copy_(gamma_k.to(idx_mod.k_norm.weight.dtype))
                if idx_mod.q_norm_weight is not None:
                    idx_mod.q_norm_weight.copy_(gamma_q.to(idx_mod.q_norm_weight.dtype))
            else:
                Wk_eff = W_k * gamma_k[None, :, None]
                Wq_eff = W_q_sub * gamma_q[None, None, :, None]
                wk_out = torch.empty((g_t, d_t, hid_t), dtype=torch.float32, device=W_k.device)
                wq_out = torch.empty((g_t, h_sub_t, d_t, hid_t), dtype=torch.float32, device=W_q.device)
                if rd > 0:
                    pairs_s = rd // 2
                    pairs_t = t_rd // 2
                    step = max(1, pairs_t // pairs_s)
                    lo = [min(i * step, pairs_t - 1) for i in range(pairs_s)]
                    idx_r = lo + [i + pairs_t for i in lo]
                    wk_out[:, :rd] = Wk_eff[:, idx_r]
                    wq_out[:, :, :rd] = Wq_eff[:, :, idx_r]
                d_nope = d_t - rd
                if d_nope > 0:
                    for gi in range(g_t):
                        U, _, _ = torch.linalg.svd(Wk_eff[gi, t_rd:], full_matrices=False)
                        U_top = U[:, :d_nope]
                        wk_out[gi, rd:] = U_top.t() @ Wk_eff[gi, t_rd:]
                        for hi in range(h_sub_t):
                            wq_out[gi, hi, rd:] = U_top.t() @ Wq_eff[gi, hi, t_rd:]
                idx_mod.wk.weight.copy_(wk_out.reshape(g_t * d_t, hid_t).to(idx_mod.wk.weight.dtype))
                idx_mod.wq.weight.copy_(wq_out.reshape(g_t * h_sub_t * d_t, hid_t).to(idx_mod.wq.weight.dtype))
                if idx_mod.k_norm is not None:
                    idx_mod.k_norm.weight.fill_(1.0)
                if idx_mod.q_norm_weight is not None:
                    idx_mod.q_norm_weight.fill_(1.0)
            idx_mod.weights_proj.weight.zero_()


@dataclass
class StudentSlot:
    name: str
    spec: Dict[str, object]
    cfg: IndexerV2Config
    stack: LayerSharedIndexerStack
    optimizer: torch.optim.Optimizer
    base_lr: float
    warmup_tokens: int
    out_dir: Path
    # Per-batch accumulators
    batch_loss_gpu: Optional[Tensor] = None
    layer_val_losses: Optional[List[List[float]]] = None
    val_masses: Optional[Dict[int, List[float]]] = None


class MultiStudentEngine:
    """Shared frozen Teacher backbone driving N Indexer students simultaneously."""

    def __init__(
        self,
        model,
        students: List[StudentSlot],
        seed: int = 41,
        *,
        use_shared_p_stripe: bool = False,
        stripe_q: int = 1024,
    ) -> None:
        self.model = model.eval().requires_grad_(False)
        self.students = students
        self.use_shared_p_stripe = bool(use_shared_p_stripe)
        self.stripe_q = int(stripe_q)
        self.text = getattr(model.model, "language_model", model.model)
        self.text_config = self.text.config
        self.att_layers = [i for i, layer in enumerate(self.text.layers) if hasattr(layer, "self_attn")]
        self.att_index = {native: j for j, native in enumerate(self.att_layers)}
        self.hybrid = len(self.att_layers) != len(self.text.layers)
        self.num_layers = len(self.att_layers)
        self.pose_gen = torch.Generator(device="cpu").manual_seed(int(seed) + 7919)

        self.hidden: Dict[int, Tensor] = {}
        self.key = f"multi_student_{id(self)}"
        ALL_ATTENTION_FUNCTIONS.register(self.key, self._attention)
        self.hooks = [
            self.text.layers[native].self_attn.register_forward_pre_hook(self._make_pre_hook(j), with_kwargs=True)
            for j, native in enumerate(self.att_layers)
        ]

        self.cu: Optional[Tensor] = None
        self.max_seg: int = 0
        self.positions: Optional[Tensor] = None
        self.starts: Optional[Tensor] = None
        self.seg_ids: Optional[Tensor] = None
        self.starts_cpu: Optional[np.ndarray] = None
        self.positions_cpu: Optional[np.ndarray] = None
        self.backward: bool = True
        self.grad_scale: float = 1.0
        self.eval_budgets: Tuple[int, ...] = ()

    def _make_pre_hook(self, layer_idx: int):
        def _hook(module, args, kwargs):
            if self.text_config._attn_implementation == self.key:
                h = kwargs.get("hidden_states", args[0] if args else None)
                self.hidden[layer_idx] = h[0].detach()

        return _hook

    def close(self) -> None:
        for h in self.hooks:
            h.remove()
        self.hooks.clear()

    def _dense_attn(self, q: Tensor, k: Tensor, v: Tensor, scale: float) -> Tuple[Tensor, Tensor]:
        from torch.nn.attention.varlen import AuxRequest, varlen_attn

        out = varlen_attn(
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
        return out[0], out[1]

    def _attention(self, module, query: Tensor, key: Tensor, value: Tensor, attention_mask, **kwargs):
        assert self.cu is not None and self.positions is not None and self.starts is not None and self.seg_ids is not None
        q, k, v = query[0], key[0], value[0]
        layer_idx = self.att_index[module.layer_idx]
        attn_out, teacher_lse = self._dense_attn(q, k, v, module.scaling)
        x_in = self.hidden.pop(layer_idx)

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
                p_tail = _exact_teacher_probs_for_queries(q, k, q_tail_idx, a, b, module.scaling)

        g = k.shape[0]
        n_tok = int(self.positions.numel())
        layer_weight = float(self.grad_scale) / float(self.num_layers)
        v2_supported_acts = ("relu", "identity", "leaky_relu", "silu", "lse", "max", "mix_lse")

        v2_groups: Dict[Tuple[int, int], List[StudentSlot]] = {}
        fallback_students: List[StudentSlot] = []
        for st in self.students:
            if (
                self.backward
                and self.use_shared_p_stripe
                and st.cfg.heads_per_group == 2
                and st.cfg.page_size == 1
                and st.cfg.activation in v2_supported_acts
            ):
                key_sl = (int(st.cfg.sink_tokens), int(st.cfg.local_window))
                v2_groups.setdefault(key_sl, []).append(st)
            else:
                fallback_students.append(st)

        # Fast path (v2): compute Teacher P_stripe ONCE per (sink, local) group for all students!
        for (sink_t, local_t), group_sts in v2_groups.items():
            kl_inputs: List[StudentKLInput] = []
            projs = []
            with torch.enable_grad():
                for st in group_sts:
                    idx_mod = st.stack.for_layer(layer_idx)
                    q0, k0, w0 = idx_mod.project_tokens(
                        x_in,
                        self.positions,
                        cu_seqlens=self.cu,
                        pose_generator=self.pose_gen,
                    )
                    r0 = idx_mod.project_bias_coeffs(x_in) if idx_mod.pos_enc.needs_query_coeffs() else None
                    rb0 = None if r0 is None else idx_mod.pos_enc.rel_bias_rows(r0)
                    act = st.cfg.activation
                    if act in ("silu", "lse", "max", "mix_lse"):
                        score_mode = act
                        neg_slope = 0.0
                    else:
                        score_mode = "linear"
                        neg_slope = 0.0 if act == "relu" else (1.0 if act == "identity" else float(st.cfg.negative_slope))
                    kl_inputs.append(
                        StudentKLInput(
                            q=q0.detach(),
                            k=k0.detach(),
                            w=w0.detach(),
                            grad_scale=layer_weight / float(st.cfg.num_groups * n_tok),
                            rel_bias=None if rb0 is None else rb0.detach(),
                            negative_slope=neg_slope,
                            score_mode=score_mode,
                        )
                    )
                    projs.append((st, q0, k0, w0, rb0))

                kl_outs = shared_p_stripe_multi_student_kl(
                    q,
                    k,
                    teacher_lse,
                    self.starts,
                    self.positions,
                    kl_inputs,
                    sink=sink_t,
                    local=local_t,
                    starts_cpu=self.starts_cpu,
                    stripe_q=self.stripe_q,
                )
                for (st, q0, k0, w0, rb0), (loss_t, gq, gk, gw, grb) in zip(projs, kl_outs):
                    pairs = [
                        (t, gd.to(t.dtype))
                        for t, gd in ((q0, gq), (k0, gk), (w0, gw), (rb0, grb))
                        if t is not None and t.requires_grad
                    ]
                    if pairs:
                        torch.autograd.backward([t for t, _ in pairs], [gd for _, gd in pairs])
                    assert st.batch_loss_gpu is not None
                    st.batch_loss_gpu = st.batch_loss_gpu + loss_t * (1.0 / float(self.num_layers))

        for st in fallback_students:
            idx_mod = st.stack.for_layer(layer_idx)
            with torch.enable_grad() if self.backward else torch.no_grad():
                layer_loss, _, _ = compute_layer_striped_loss(
                    idx_mod,
                    x_in,
                    self.positions,
                    self.cu,
                    self.starts,
                    self.seg_ids,
                    None,
                    objective_mode="nonlocal_kl",
                    backward=self.backward,
                    layer_weight=layer_weight,
                    pose_generator=self.pose_gen,
                    use_triton=True,
                    trim_key_window=True,
                    sync_per_stripe=(not self.backward),
                    starts_cpu=self.starts_cpu,
                    positions_cpu=self.positions_cpu,
                    return_loss_tensor=self.backward,
                    fused_teacher=(q, k, teacher_lse),
                )
            if self.backward:
                assert isinstance(layer_loss, Tensor) and st.batch_loss_gpu is not None
                st.batch_loss_gpu = st.batch_loss_gpu + layer_loss * (1.0 / float(self.num_layers))
            else:
                assert isinstance(layer_loss, float) and st.layer_val_losses is not None
                st.layer_val_losses[layer_idx].append(layer_loss)
                if p_tail is not None and q_tail_idx is not None and st.val_masses is not None:
                    with torch.no_grad():
                        key_pos = self.positions[a:b]
                        iq, ik, iw = idx_mod.project_tokens(x_in[a:b], key_pos)
                        r_all = idx_mod.project_bias_coeffs(x_in[a:b])
                        rel_tail = q_tail_idx - a
                        iq_p = iq[rel_tail]
                        iw_p = iw[rel_tail]
                        r_p = None if r_all is None else r_all[rel_tail]
                        q_pos_p = self.positions[q_tail_idx]
                        for k_bud in self.eval_budgets:
                            chosen = idx_mod.select_positions(
                                iq_p, ik, iw_p, q_pos_p, key_pos, k_bud, kv_heads=g, r=r_p
                            )
                            mass = float(p_tail.gather(-1, chosen).sum(dim=-1).mean().item())
                            st.val_masses.setdefault(k_bud, []).append(mass)

        return attn_out[None], None

    def run_batch(
        self,
        batch: Dict[str, object],
        *,
        backward: bool = True,
        grad_scale: float = 1.0,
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
        self.starts_cpu = np.repeat(cu_np[:-1], seg_lens)
        self.positions_cpu = pos_np
        seg_ids_np = np.repeat(np.arange(len(seg_lens), dtype=np.int64), seg_lens)
        self.starts = torch.as_tensor(self.starts_cpu, device=device, dtype=torch.long)
        self.seg_ids = torch.as_tensor(seg_ids_np, device=device, dtype=torch.long)
        self.backward = backward
        self.grad_scale = float(grad_scale)
        self.eval_budgets = eval_budgets

        for st in self.students:
            st.stack.train(backward)
            if backward:
                st.batch_loss_gpu = torch.zeros((), device=device, dtype=torch.float64)

        packed_kwargs = {}
        if self.hybrid:
            seq_idx = torch.as_tensor(seg_ids_np, device=device, dtype=torch.int32)[None]
            packed_kwargs = dict(seq_idx=seq_idx, cu_seq_lens_q=self.cu, cu_seq_lens_k=self.cu)
        else:
            packed_kwargs = dict(attention_mask={"full_attention": None})

        prev_impl = self.text_config._attn_implementation
        self.text_config._attn_implementation = self.key
        try:
            with torch.no_grad():
                self.text(
                    input_ids=input_ids[None],
                    position_ids=self.positions[None],
                    use_cache=False,
                    **packed_kwargs,
                )
        finally:
            self.text_config._attn_implementation = prev_impl
            self.hidden.clear()

        if backward:
            return {st.name: float(st.batch_loss_gpu.item()) for st in self.students}
        return {}


def _build_student(
    spec: Dict[str, object],
    model,
    att_layers: Sequence[int],
    text_config,
    device: torch.device,
    out_root: Path,
    seed: int,
) -> StudentSlot:
    name = str(spec["name"])
    preset = ABLATION_PRESETS[str(spec.get("preset", "R1_inkling_e1024"))]
    overrides: Dict[str, object] = {
        "hidden_size": int(text_config.hidden_size),
        "num_groups": int(text_config.num_key_value_heads),
    }
    for key in (
        "per_group_k",
        "k_rms_norm",
        "key_dim",
        "heads_per_group",
        "activation",
        "negative_slope",
        "rope_mode",
        "rope_dim",
        "rope_theta",
        "w_bias_init",
    ):
        if key in spec and spec[key] is not None:
            overrides[key] = spec[key]
    if spec.get("teacher_init") == "exact_svd" and float(overrides.get("w_bias_init", 0.0)) == 0.0:
        eff_d = int(overrides.get("key_dim", preset.indexer_cfg.key_dim))
        overrides["w_bias_init"] = eff_d ** -0.5

    ckpt = None
    if spec.get("init_ckpt"):
        ckpt = torch.load(str(spec["init_ckpt"]), map_location="cpu", weights_only=False)
        cfg = IndexerV2Config(**ckpt["indexer_cfg"])
    else:
        cfg = IndexerV2Config(**{**preset.indexer_cfg.to_dict(), **overrides})
    cfg.validate()
    stack = LayerSharedIndexerStack(len(att_layers), cfg, base_seed=seed).to(device)
    if ckpt is not None:
        stack.load_state_dict(ckpt["stack"])
    elif spec.get("teacher_init") == "exact_svd":
        init_teacher_exact_svd(stack, model, att_layers, text_config)

    base_lr = float(spec.get("lr", 2e-3))
    warmup_tokens = int(spec.get("warmup_tokens", 500_000))
    opt_name = str(spec.get("optimizer", "adamw")).lower()
    beta1 = float(spec.get("beta1", 0.9))
    beta2 = float(spec.get("beta2", 0.999))
    wd = float(spec.get("weight_decay", 0.0))
    if opt_name == "muon":
        muon_lr = float(spec.get("muon_lr", base_lr))
        adamw_lr = float(spec.get("adamw_lr", min(base_lr, 3e-3)))
        muon_mom = float(spec.get("muon_momentum", 0.95))
        opt = HybridMuonAdamW(
            stack.named_parameters(),
            muon_lr=muon_lr,
            adamw_lr=adamw_lr,
            muon_momentum=muon_mom,
            betas=(beta1, beta2),
            weight_decay=wd,
        )
    elif opt_name == "adamw":
        opt = torch.optim.AdamW(
            stack.parameters(),
            lr=base_lr,
            betas=(beta1, beta2),
            weight_decay=wd,
            foreach=False,
        )
    else:
        raise ValueError(f"Unknown optimizer={opt_name!r} for student {name}")
    out_dir = out_root / name
    return StudentSlot(
        name=name,
        spec=spec,
        cfg=cfg,
        stack=stack,
        optimizer=opt,
        base_lr=base_lr,
        warmup_tokens=warmup_tokens,
        out_dir=out_dir,
    )


def _run_validation(
    engine: MultiStudentEngine,
    val_ds: PackedDataset,
    max_batches: int,
    budgets: Tuple[int, ...] = (512, 1024, 2048),
) -> Dict[str, Dict[str, float]]:
    for st in engine.students:
        st.layer_val_losses = [[] for _ in range(engine.num_layers)]
        st.val_masses = {}
    for bi, batch in enumerate(val_ds.iterator()):
        if bi >= max_batches:
            break
        engine.run_batch(batch, backward=False, eval_budgets=budgets)

    out: Dict[str, Dict[str, float]] = {}
    for st in engine.students:
        assert st.layer_val_losses is not None and st.val_masses is not None
        per_layer = [float(np.mean(xs)) for xs in st.layer_val_losses]
        out[st.name] = {
            "val_loss": float(np.mean(per_layer)),
            "val_layer_kl_min": float(np.min(per_layer)),
            "val_layer_kl_max": float(np.max(per_layer)),
            "k512": float(np.mean(st.val_masses.get(512, [0.0]))),
            "k1024": float(np.mean(st.val_masses.get(1024, [0.0]))),
            "k2048": float(np.mean(st.val_masses.get(2048, [0.0]))),
        }
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--specs", type=Path, required=True, help="JSON list of student specs")
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--corpus", type=Path, required=True)
    p.add_argument("--plan", type=Path, required=True)
    p.add_argument("--val16-corpus", type=Path, required=True)
    p.add_argument("--val16-plan", type=Path, required=True)
    p.add_argument("--val16-batches", type=int, default=4)
    p.add_argument("--val64-corpus", type=Path)
    p.add_argument("--val64-plan", type=Path)
    p.add_argument("--val64-batches", type=int, default=6)
    p.add_argument("--target-tokens", type=int, required=True)
    p.add_argument("--milestones-m", type=str, default="0,4,8,16,32,64,118", help="Comma-separated M-token eval/save milestones")
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--use-shared-p-stripe", action="store_true", help="Enable v2 stripe-decoupled shared Teacher P kernel")
    p.add_argument("--stripe-q", type=int, default=1024)
    p.add_argument("--lr-schedule", type=str, default="constant", choices=("constant", "cosine"))
    p.add_argument("--min-lr-ratio", type=float, default=0.1)
    p.add_argument("--ddp-backend", type=str, default="nccl", choices=("nccl", "gloo"))
    args = p.parse_args()

    use_ddp = "RANK" in os.environ and int(os.environ.get("WORLD_SIZE", "1")) > 1
    use_gloo = use_ddp and args.ddp_backend == "gloo"
    if use_ddp:
        dist.init_process_group(backend=args.ddp_backend)
        rank = dist.get_rank()
        world_size = dist.get_world_size()
        local_rank = int(os.environ.get("LOCAL_RANK", rank))
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
    else:
        rank = 0
        world_size = 1
        device = torch.device("cuda:0")

    random.seed(args.seed + rank)
    np.random.seed(args.seed + rank)
    torch.manual_seed(args.seed + rank)
    torch.cuda.manual_seed_all(args.seed + rank)

    specs = json.loads(args.specs.read_text())
    args.output.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    model_cls = AutoModelForCausalLM
    if AutoConfig.from_pretrained(args.model, local_files_only=True).model_type == "qwen3_5":
        from transformers import Qwen3_5ForConditionalGeneration as model_cls
    model = model_cls.from_pretrained(
        args.model,
        local_files_only=True,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
    ).to(device)
    model.eval().requires_grad_(False)
    text_config = getattr(model.config, "text_config", model.config)
    att_layers = [
        i
        for i, t in enumerate(getattr(text_config, "layer_types", None) or ["full_attention"] * text_config.num_hidden_layers)
        if t == "full_attention"
    ]
    if len(att_layers) != text_config.num_hidden_layers:
        from transformers.models.qwen3_5 import modeling_qwen3_5 as q35
        if q35.causal_conv1d_fn is None:
            from sparseattn.dsa.backbone import install_fla_conv
            install_fla_conv(model)

    students: List[StudentSlot] = []
    for sp in specs:
        st = _build_student(sp, model, att_layers, text_config, device, args.output, args.seed)
        if use_ddp:
            for param in st.stack.parameters():
                if use_gloo:
                    p_cpu = param.data.cpu()
                    dist.broadcast(p_cpu, src=0)
                    param.data.copy_(p_cpu)
                else:
                    dist.broadcast(param.data, src=0)
        if rank == 0:
            st.out_dir.mkdir(parents=True, exist_ok=True)
            atomic_json(st.out_dir / "config.json", {"spec": sp, "indexer_cfg": st.cfg.to_dict()})
        students.append(st)

    if rank == 0:
        print(
            f"[multi_student] Loaded 27B + {len(students)} students on world_size={world_size} "
            f"in {time.perf_counter() - t0:.1f}s: {[s.name for s in students]}",
            flush=True,
        )

    dataset = PackedDataset(str(args.corpus), str(args.plan), include_metadata=False)
    val16_ds = PackedDataset(str(args.val16_corpus), str(args.val16_plan), include_metadata=False) if rank == 0 else None
    val64_ds = (
        PackedDataset(str(args.val64_corpus), str(args.val64_plan), include_metadata=False)
        if (rank == 0 and args.val64_corpus and args.val64_plan)
        else None
    )

    step = 0
    cum_tokens = 0
    data_state = None
    done_milestones: set[int] = set()
    resume_path = args.output / "resume_state.pt"
    if args.resume and resume_path.exists():
        saved = torch.load(resume_path, map_location="cpu", weights_only=False)
        step = int(saved["step"])
        cum_tokens = int(saved["cum_tokens"])
        data_state = saved["data_state"]
        done_milestones = set(int(m) for m in saved.get("done_milestones", []))
        for st in students:
            st.stack.load_state_dict(saved["stacks"][st.name])
            st.optimizer.load_state_dict(saved["optimizers"][st.name])
        if rank == 0:
            print(f"[multi_student] Resumed from step={step}, cum_tokens={cum_tokens:,}", flush=True)

    milestones_tok = sorted(int(float(x.strip()) * 1_000_000) for x in args.milestones_m.split(",") if x.strip())
    engine = MultiStudentEngine(
        model,
        students,
        seed=args.seed + rank * 997,
        use_shared_p_stripe=args.use_shared_p_stripe,
        stripe_q=args.stripe_q,
    )
    stream = dataset.iterator(state=data_state)

    def _save_and_eval(tag_m: int) -> None:
        if use_ddp:
            dist.barrier()
        if rank == 0:
            te = time.perf_counter()
            assert val16_ds is not None
            v16 = _run_validation(engine, val16_ds, args.val16_batches)
            v64 = _run_validation(engine, val64_ds, args.val64_batches) if val64_ds is not None else {}
            record = {
                "milestone_m": tag_m,
                "step": step,
                "cum_tokens": cum_tokens,
                "eval_s": time.perf_counter() - te,
                "val16": v16,
                "val64": v64,
            }
            with (args.output / "scaling_curve.jsonl").open("a") as f:
                f.write(json.dumps(record) + "\n")
            print(f"\n=== MILESTONE {tag_m}M (step={step}, tokens={cum_tokens:,}, eval={record['eval_s']:.1f}s) ===", flush=True)
            for st in students:
                r16 = v16[st.name]
                r64 = v64.get(st.name)
                s64 = f" | 64K KL={r64['val_loss']:.4f} k2048={r64['k2048']*100:.2f}%" if r64 else ""
                print(
                    f"  {st.name:30s} | 16K KL={r16['val_loss']:.4f} (maxL={r16['val_layer_kl_max']:.4f}) "
                    f"k2048={r16['k2048']*100:.2f}%{s64}",
                    flush=True,
                )
                atomic_torch_save(
                    {
                        "indexer_cfg": st.cfg.to_dict(),
                        "num_layers": len(att_layers),
                        "attention_layers": att_layers,
                        "stack": st.stack.state_dict(),
                        "step": step,
                        "tokens": cum_tokens,
                    },
                    st.out_dir / f"weights-tok{tag_m}M.pt",
                )
            if tag_m >= 16 or cum_tokens >= args.target_tokens:
                atomic_torch_save(
                    {
                        "step": step,
                        "cum_tokens": cum_tokens,
                        "data_state": stream.state_dict(),
                        "done_milestones": sorted(done_milestones | {tag_m}),
                        "stacks": {st.name: st.stack.state_dict() for st in students},
                        "optimizers": {st.name: st.optimizer.state_dict() for st in students},
                    },
                    resume_path,
                )
        done_milestones.add(tag_m)
        if use_ddp:
            dist.barrier()

    try:
        if 0 in milestones_tok and 0 not in done_milestones:
            _save_and_eval(0)

        while cum_tokens < args.target_tokens:
            ts = time.perf_counter()
            for st in students:
                st.optimizer.zero_grad(set_to_none=True)
            step_losses = {st.name: 0.0 for st in students}
            local_tokens = 0
            for _ in range(args.grad_accum):
                # All ranks pull consecutive packs in lockstep so every rank processes a distinct pack
                my_batch = None
                for r_i in range(world_size):
                    try:
                        b = next(stream)
                    except StopIteration:
                        stream = dataset.iterator()
                        b = next(stream)
                    if r_i == rank:
                        my_batch = b
                assert my_batch is not None
                local_tokens += int(len(my_batch["input_ids"]))
                losses = engine.run_batch(
                    my_batch,
                    backward=True,
                    grad_scale=1.0 / float(args.grad_accum * world_size),
                )
                for k_name, v_loss in losses.items():
                    step_losses[k_name] += v_loss / float(args.grad_accum)

            if use_ddp:
                if use_gloo:
                    tok_t = torch.tensor([local_tokens], device="cpu", dtype=torch.long)
                    dist.all_reduce(tok_t, op=dist.ReduceOp.SUM)
                else:
                    tok_t = torch.tensor([local_tokens], device=device, dtype=torch.long)
                    dist.all_reduce(tok_t, op=dist.ReduceOp.SUM)
                step_tokens = int(tok_t.item())
                # Coalesced all_reduce grouped by dtype across all students (1-2 calls total!)
                by_dtype: Dict[torch.dtype, List[Tensor]] = {}
                for st in students:
                    for p_t in st.stack.parameters():
                        if p_t.grad is not None:
                            by_dtype.setdefault(p_t.grad.dtype, []).append(p_t.grad)
                for grads in by_dtype.values():
                    flat = torch._utils._flatten_dense_tensors(grads)
                    if use_gloo:
                        flat_cpu = flat.cpu()
                        dist.all_reduce(flat_cpu, op=dist.ReduceOp.SUM)
                        flat.copy_(flat_cpu)
                    else:
                        dist.all_reduce(flat, op=dist.ReduceOp.SUM)
                    for g_t, synced in zip(grads, torch._utils._unflatten_dense_tensors(flat, grads)):
                        g_t.copy_(synced)
            else:
                step_tokens = local_tokens

            cum_tokens += step_tokens
            step += 1

            for st in students:
                if st.warmup_tokens > 0 and cum_tokens < st.warmup_tokens:
                    lr_mult = float(cum_tokens) / float(st.warmup_tokens)
                elif args.lr_schedule == "cosine" and args.target_tokens > st.warmup_tokens:
                    prog = min(
                        1.0,
                        max(0.0, float(cum_tokens - st.warmup_tokens) / float(args.target_tokens - st.warmup_tokens)),
                    )
                    lr_mult = args.min_lr_ratio + 0.5 * (1.0 - args.min_lr_ratio) * (1.0 + math.cos(math.pi * prog))
                else:
                    lr_mult = 1.0
                if isinstance(st.optimizer, HybridMuonAdamW):
                    st.optimizer.set_lr_multiplier(lr_mult)
                else:
                    cur_lr = st.base_lr * lr_mult
                    for pg in st.optimizer.param_groups:
                        pg["lr"] = cur_lr
                torch.nn.utils.clip_grad_norm_(st.stack.parameters(), 1.0)
                st.optimizer.step()

            step_s = time.perf_counter() - ts
            if rank == 0 and (step <= 3 or step % 16 == 0):
                loss_str = " ".join(f"{st.name}={step_losses[st.name]:.4f}" for st in students)
                print(
                    f"step={step:4d} tok={cum_tokens/1e6:6.2f}M step_s={step_s:.2f} "
                    f"tok/s={step_tokens/step_s:,.0f} | {loss_str}",
                    flush=True,
                )

            for m_tok in milestones_tok:
                m_m = int(round(m_tok / 1_000_000))
                if m_tok > 0 and cum_tokens >= m_tok and m_m not in done_milestones:
                    _save_and_eval(m_m)

        final_m = int(round(cum_tokens / 1_000_000))
        if final_m not in done_milestones:
            _save_and_eval(final_m)
    finally:
        engine.close()
        if use_ddp:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
