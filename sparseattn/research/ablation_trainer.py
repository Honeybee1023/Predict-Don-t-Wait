"""Clean Packed Distillation Trainer for Sparse Attention Ablations (`sparseattn.research.ablation_trainer`).

Trains any `AblationPreset` (`A0..A8`) or custom `IndexerV2Config` on prepared
Longmino packed datasets (`PackedDataset`) with frozen Qwen3-4B teacher:
- Supports token-level (`page_size=1`) and sub-page block (`page_size=16`) indexers.
- Supports per-layer (`layer_share_stride=1`) and cross-layer shared (`layer_share_stride=2`)
  indexers (where leader `hidden[2i]` supervises both `teacher[2i]` and `teacher[2i+1]`,
  matching zero-overhead index reuse at inference).
- Evaluates held-out validation loss AND actual captured teacher mass (`k = 512, 1024, 2048`)
  at every validation milestone.
- Writes atomic checkpoints (`checkpoint.pt`, `metrics.jsonl`, `summary.json`) with exact RNG
  and dataset cursor state.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
from pathlib import Path
import random
import signal
import sys
import time
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers import AutoConfig, AutoModelForCausalLM
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from sparseattn.training_data.batches import PackedDataset

from .fused_group_kl import HAS_TRITON as HAS_FUSED_KL
from .fused_group_kl import fused_group_kl
from .indexer_v2 import CleanGroupIndexer, IndexerV2Config, LayerSharedIndexerStack
from .objectives import (
    build_retrieval_mask,
    build_segment_pages,
    compute_group_distillation_loss,
    pool_teacher_to_pages,
)
from .presets import ABLATION_PRESETS, AblationPreset
from .teacher_tc import prepare_teacher, teacher_stripe


@contextlib.contextmanager
def _matmul_precision_ctx(bmm_precision: str):
    if bmm_precision != "tf32" or not torch.cuda.is_available():
        yield
        return
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = True
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32


def atomic_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n")
    tmp.replace(path)


def atomic_torch_save(state: object, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        torch.save(state, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def ema_label(half_life_tokens: float) -> str:
    h = float(half_life_tokens)
    return f"{h / 1e6:g}M" if h >= 1e6 else f"{h:g}"


class TokenEMA:
    """Exponential moving average of the parameters with a half-life in training tokens, bias-corrected.

    After an update that consumed n tokens: shadow <- d * shadow + (1 - d) * param, weight <- d * weight + (1 - d),
    d = 0.5 ** (n / half_life). shadow and weight start at 0, so the average shadow / weight covers only weights seen
    after updates (no pull toward the initialization). fp32 on the parameters' device; buffers come from the live module.
    """

    def __init__(self, module: nn.Module, half_life_tokens: float, state: Optional[Dict[str, object]] = None):
        self.half_life_tokens = float(half_life_tokens)
        self.label = ema_label(half_life_tokens)
        params = dict(module.named_parameters())
        self.names = [n for n, prm in params.items() if prm.dtype.is_floating_point]
        if state is not None:
            shadow = state["shadow"]
            assert isinstance(shadow, dict)
            self.shadow = {n: shadow[n].to(device=params[n].device, dtype=torch.float32).clone() for n in self.names}
            self.weight = float(state["weight"])  # type: ignore[arg-type]
        else:
            self.shadow = {n: torch.zeros_like(params[n], dtype=torch.float32) for n in self.names}
            self.weight = 0.0

    @torch.no_grad()
    def update(self, module: nn.Module, tokens: int) -> None:
        d = 0.5 ** (float(tokens) / self.half_life_tokens)
        params = dict(module.named_parameters())
        for n in self.names:
            self.shadow[n].mul_(d).add_(params[n].detach().float(), alpha=1.0 - d)
        self.weight = d * self.weight + (1.0 - d)

    def average(self, name: str) -> Tensor:
        return self.shadow[name] / self.weight

    def module_state_dict(self, module: nn.Module) -> Dict[str, Tensor]:
        """The module's state_dict with the EMA average in place of each parameter (same keys and dtypes)."""
        return {k: (self.average(k).to(v.dtype).cpu() if k in self.shadow else v) for k, v in module.state_dict().items()}

    def state_dict(self) -> Dict[str, object]:
        return {"half_life_tokens": self.half_life_tokens, "weight": self.weight,
                "shadow": {n: t.detach().cpu() for n, t in self.shadow.items()}}

    @contextlib.contextmanager
    def swapped_in(self, module: nn.Module):
        """Temporarily load the EMA average into the module (for validation), then restore the live weights."""
        params = dict(module.named_parameters())
        backup = {n: params[n].detach().clone() for n in self.names}
        with torch.no_grad():
            for n in self.names:
                params[n].copy_(self.average(n).to(params[n].dtype))
        try:
            yield
        finally:
            with torch.no_grad():
                for n in self.names:
                    params[n].copy_(backup[n])


def fused_loss_unsupported_reason(cfg: IndexerV2Config, objective_mode: str, has_additive_bias: bool) -> Optional[str]:
    """Return why `--fused-loss` cannot reproduce this configuration, or `None` if it can (the only score bias it
    takes is the `inkling` band)."""
    if objective_mode not in ("full_kl", "nonlocal_kl"):
        return f"objective_mode={objective_mode}"
    if cfg.page_size != 1:
        return f"page_size={cfg.page_size}"
    if cfg.activation not in (
        "relu",
        "leaky_relu",
        "identity",
        "silu",
        "lse",
        "max",
        "mix_lse",
        "scaled_silu",
        "scaled_gelu",
        "scaled_lsoftplus",
        "scaled_posw_silu",
    ):
        return f"activation={cfg.activation}"
    if cfg.heads_per_group < 1:
        return f"heads_per_group={cfg.heads_per_group}"
    if has_additive_bias and cfg.rope_mode != "inkling":
        return f"rope_mode={cfg.rope_mode} adds a score bias"
    return None


def compute_layer_striped_loss(
    idx_mod: CleanGroupIndexer,
    hidden: Tensor,
    positions: Tensor,
    cu_seqlens: Tensor,
    starts: Tensor,
    seg_ids: Tensor,
    prepared_teacher,
    *,
    objective_mode: str,
    top_m: int = 1024,
    query_stripe: int = 256,
    backward: bool = True,
    layer_weight: float = 1.0,
    pose_generator: Optional[torch.Generator] = None,
    cached_leader_proj: Optional[Tuple[Tensor, Tensor, Tensor]] = None,
    use_triton: bool = True,
    trim_key_window: bool = False,
    sync_per_stripe: bool = True,
    bmm_precision: str = "fp32",
    starts_cpu: Optional[np.ndarray] = None,
    positions_cpu: Optional[np.ndarray] = None,
    return_loss_tensor: bool = False,
    fused_teacher: Optional[Tuple[Tensor, Tensor, Tensor]] = None,
) -> Tuple[Union[float, Tensor], Dict[str, float], Tuple[Tensor, Tensor, Tensor]]:
    """Compute exact striped loss (and optional staged backward) for one backbone layer.

    With `fused_teacher=(tq, tk, teacher_lse)` (raw teacher Q/K and the backbone
    flash log-sum-exp `[H, N]`) the stripe loop is replaced by `fused_group_kl`
    (same loss and gradients, no score matrices; training only).
    """
    n = int(positions.numel())
    cfg = idx_mod.cfg

    if cached_leader_proj is None:
        q0, k0, w0 = idx_mod.project_tokens(
            hidden,
            positions,
            cu_seqlens=cu_seqlens,
            pose_generator=pose_generator,
        )
    else:
        q0, k0, w0 = cached_leader_proj

    # rope_mode='inkling': per-query bias coefficients, detached like q/k/w and backpropagated in the same staged pass.
    r0 = idx_mod.project_bias_coeffs(hidden) if idx_mod.pos_enc.needs_query_coeffs() else None
    if r0 is not None and cached_leader_proj is not None:
        raise ValueError("rope_mode='inkling' does not support shared-layer cached projections")

    if fused_teacher is not None:
        reason = fused_loss_unsupported_reason(cfg, objective_mode, idx_mod.pos_enc.has_additive_bias())
        if reason is not None:
            raise ValueError(f"fused loss needs a supported config (reason: {reason})")
        sink, local = (0, 0) if objective_mode == "full_kl" else (int(cfg.sink_tokens), int(cfg.local_window))
        rb0 = None if r0 is None else idx_mod.pos_enc.rel_bias_rows(r0)  # [G, N, E], graph to wr and rel_table
        if cfg.activation in (
            "silu",
            "lse",
            "max",
            "mix_lse",
            "scaled_silu",
            "scaled_gelu",
            "scaled_lsoftplus",
            "scaled_posw_silu",
        ):
            score_mode = cfg.activation
            neg_slope = 0.0
        else:
            score_mode = "linear"
            neg_slope = 0.0 if cfg.activation == "relu" else (1.0 if cfg.activation == "identity" else float(cfg.negative_slope))
        loss_t, gq, gk, gw, grb = fused_group_kl(
            fused_teacher[0],
            fused_teacher[1],
            q0.detach(),
            k0.detach(),
            w0.detach(),
            starts,
            positions,
            fused_teacher[2],
            sink=sink,
            local=local,
            grad_scale=float(layer_weight) / float(cfg.num_groups * n),
            rel_bias=None if rb0 is None else rb0.detach(),
            negative_slope=neg_slope,
            score_mode=score_mode,
        )
        pairs = [(t, gd.to(t.dtype)) for t, gd in ((q0, gq), (k0, gk), (w0, gw), (rb0, grb))
                 if t is not None and t.requires_grad]
        if pairs and backward:  # backward=False: validation loss only (--validation-fused-loss)
            torch.autograd.backward([t for t, _ in pairs], [gd for _, gd in pairs])
        diag = {"target_mass": 0.0, "active_frac": 0.0}
        if return_loss_tensor:
            return loss_t, diag, (q0, k0, w0)
        return float(loss_t.item()), diag, (q0, k0, w0)

    if cfg.page_size > 1:
        token_page_id, page_seg_id, page_end_rel_pos = build_segment_pages(positions, cu_seqlens, cfg.page_size)
        token_page_id_cpu = token_page_id.detach().cpu().numpy()
        num_pages = int(page_end_rel_pos.numel())
        pk0 = idx_mod.pool_keys_to_pages(k0, token_page_id, num_pages)
        page_centers = torch.clamp(page_end_rel_pos.float() - 0.5 * (cfg.page_size - 1), min=0.0)
    else:
        token_page_id = token_page_id_cpu = page_seg_id = page_end_rel_pos = page_centers = None
        num_pages = 0
        pk0 = k0

    if trim_key_window and starts_cpu is None:
        starts_cpu = starts.detach().cpu().numpy()
    if (not sync_per_stripe) and cfg.page_size == 1 and positions_cpu is None:
        positions_cpu = positions.detach().cpu().numpy()

    min_active_rel_q = (
        1
        if objective_mode == "full_kl"
        else (max(0, int(cfg.sink_tokens)) + max(0, int(cfg.local_window)) + 1)
    )

    if backward:
        iq = q0.detach().requires_grad_(True)
        ik = pk0.detach().requires_grad_(True)
        iw = w0.detach().requires_grad_(True)
    else:
        iq, ik, iw = q0.detach(), pk0.detach(), w0.detach()
    ir = None if r0 is None else (r0.detach().requires_grad_(True) if backward else r0.detach())

    total_loss = 0.0
    total_loss_gpu = torch.zeros((), device=positions.device, dtype=torch.float64)
    weighted_mass = 0.0
    weighted_active = 0.0
    need_diag = bool(sync_per_stripe)
    sync_free = not sync_per_stripe

    for begin in range(0, n, query_stripe):
        end = min(begin + query_stripe, n)
        q_len = end - begin
        if sync_free and cfg.page_size == 1 and positions_cpu is not None:
            if int(positions_cpu[begin:end].max()) < min_active_rel_q:
                continue

        stripe_weight = (q_len / float(n)) * float(layer_weight)
        k_start = int(starts_cpu[begin:end].min()) if (trim_key_window and starts_cpu is not None) else 0

        p_tok, _ = teacher_stripe(
            prepared_teacher,
            begin,
            end,
            k_start=k_start,
            need_mask=not (trim_key_window or sync_free),
        )
        q_pos = positions[begin:end]
        q_seg = seg_ids[begin:end]

        with _matmul_precision_ctx(bmm_precision), torch.set_grad_enabled(backward):
            if cfg.page_size == 1:
                k_pos = positions[k_start:end]
                k_seg = seg_ids[k_start:end]
                scores = idx_mod.score_tokens(
                    iq[begin:end],
                    ik[k_start:end],
                    iw[begin:end],
                    q_pos,
                    k_pos,
                    bmm_precision=bmm_precision,
                    r=None if ir is None else ir[begin:end],
                )
                loss_s, diag = compute_group_distillation_loss(
                    scores,
                    p_tok,
                    q_pos,
                    k_pos,
                    q_seg,
                    k_seg,
                    objective_mode=objective_mode,
                    sink_tokens=cfg.sink_tokens,
                    local_window=cfg.local_window,
                    top_m=top_m,
                    use_triton=use_triton,
                    sync_free=sync_free,
                    return_diagnostics=need_diag,
                )
            else:
                # Page-level distillation: pool non-local token teacher probabilities into completed pages.
                k_pos_tok = positions[k_start:end]
                k_seg_tok = seg_ids[k_start:end]
                tok_mask = build_retrieval_mask(
                    q_pos,
                    k_pos_tok,
                    q_seg,
                    k_seg_tok,
                    sink_tokens=cfg.sink_tokens if objective_mode != "full_kl" else 0,
                    local_window=cfg.local_window if objective_mode != "full_kl" else 0,
                )
                assert token_page_id is not None and token_page_id_cpu is not None
                min_page = int(token_page_id_cpu[k_start]) if k_start > 0 else 0
                max_page = int(token_page_id_cpu[end - 1]) + 1
                rel_page_ids = token_page_id[k_start:end] - min_page if min_page > 0 else token_page_id[k_start:end]
                p_page = pool_teacher_to_pages(
                    p_tok, rel_page_ids, max_page - min_page, token_valid_mask=tok_mask
                )
                p_end_sub = page_end_rel_pos[min_page:max_page]
                p_seg_sub = page_seg_id[min_page:max_page]
                p_ctr_sub = page_centers[min_page:max_page]

                scores = idx_mod.score_tokens(
                    iq[begin:end],
                    ik[min_page:max_page],
                    iw[begin:end],
                    q_pos,
                    p_ctr_sub,
                    bmm_precision=bmm_precision,
                )
                loss_s, diag = compute_group_distillation_loss(
                    scores,
                    p_page,
                    q_pos,
                    p_end_sub,
                    q_seg,
                    p_seg_sub,
                    objective_mode="full_kl" if objective_mode == "full_kl" else (
                        "topm_nonlocal_kl" if objective_mode == "topm_nonlocal_kl" else "nonlocal_kl"
                    ),
                    sink_tokens=cfg.sink_tokens if objective_mode != "full_kl" else 0,
                    local_window=cfg.local_window if objective_mode != "full_kl" else 0,
                    top_m=max(1, top_m // cfg.page_size),
                    use_triton=use_triton,
                    sync_free=sync_free,
                    return_diagnostics=need_diag,
                )

            scaled = loss_s * stripe_weight
            if backward and scaled.requires_grad:
                scaled.backward()

        if sync_per_stripe:
            total_loss += float(loss_s.detach().item()) * (q_len / float(n))
            weighted_mass += diag["target_region_mass_mean"] * (q_len / float(n))
            weighted_active += diag["active_query_fraction"] * (q_len / float(n))
        else:
            total_loss_gpu = total_loss_gpu + loss_s.detach().to(torch.float64) * (q_len / float(n))

    if backward:
        grads_out = []
        tensors_out = []
        for orig, detached in ((q0, iq), (pk0, ik), (w0, iw), (r0, ir)):
            if orig is not None and orig.requires_grad:
                g_det = detached.grad if detached.grad is not None else torch.zeros_like(detached)
                tensors_out.append(orig)
                grads_out.append(g_det)
        if tensors_out:
            torch.autograd.backward(tensors_out, grads_out)

    if return_loss_tensor:
        loss_ret: Union[float, Tensor] = (
            torch.tensor(total_loss, device=positions.device, dtype=torch.float64)
            if sync_per_stripe
            else total_loss_gpu
        )
        return loss_ret, {"target_mass": weighted_mass, "active_frac": weighted_active}, (q0, k0, w0)

    final_loss = total_loss if sync_per_stripe else float(total_loss_gpu.item())
    return final_loss, {"target_mass": weighted_mass, "active_frac": weighted_active}, (q0, k0, w0)


class PackedAblationEngine:
    """Hooks frozen backbone layers to distill every attention layer in one forward pass per packed batch.

    Dense Qwen3 (`model.model`, all 36 layers) or hybrid Qwen3.5/3.8 (`model.model.language_model`, where only the
    full-attention layers carry an indexer; layer indices below are compact over those layers, `att_layers` maps them
    to native layer numbers, and the Gated DeltaNet layers get seq_idx/cu_seqlens so they restart at each document).
    """

    def __init__(
        self,
        model,
        stack: LayerSharedIndexerStack,
        *,
        objective_mode: str = "nonlocal_kl",
        top_m: int = 1024,
        query_stripe: int = 256,
        seed: int = 41,
        use_triton: bool = True,
        trim_key_window: bool = False,
        sync_per_stripe: bool = True,
        bmm_precision: str = "fp32",
        fused_loss: bool = False,
        validation_fused_loss: bool = False,
    ) -> None:
        self.model = model.eval().requires_grad_(False)
        self.stack = stack
        self.objective_mode = objective_mode
        self.top_m = int(top_m)
        self.query_stripe = int(query_stripe)
        self.use_triton = bool(use_triton)
        self.trim_key_window = bool(trim_key_window)
        self.sync_per_stripe = bool(sync_per_stripe)
        self.bmm_precision = str(bmm_precision)
        self.fused_loss = bool(fused_loss)
        # Validation through the same fused kernel (loss only, no teacher-mass diagnostics): the striped validation
        # path materializes [8, 256, N] scores per stripe and takes many minutes per 64K/128K batch.
        self.validation_fused_loss = bool(validation_fused_loss) and self.fused_loss
        if self.fused_loss:
            reason = fused_loss_unsupported_reason(stack.cfg, objective_mode, stack.for_layer(0).pos_enc.has_additive_bias())
            if reason is not None or not HAS_FUSED_KL:
                raise ValueError(f"--fused-loss unsupported here: {reason or 'triton unavailable'}")
        self.pose_gen = torch.Generator(device="cpu").manual_seed(int(seed) + 7919)

        self.text = getattr(model.model, "language_model", model.model)
        self.text_config = self.text.config
        self.att_layers = [i for i, layer in enumerate(self.text.layers) if hasattr(layer, "self_attn")]
        self.att_index = {native: j for j, native in enumerate(self.att_layers)}
        self.hybrid = len(self.att_layers) != len(self.text.layers)
        self.num_layers = len(self.att_layers)
        if self.hybrid and stack.cfg.input_shift:
            raise ValueError("input_shift reads the residual one native layer earlier; not defined for hybrid backbones yet")
        self.hidden: Dict[int, Tensor] = {}
        self.leader_hidden_cache: Dict[int, Tensor] = {}
        self.key = f"packed_ablation_{id(self)}"
        ALL_ATTENTION_FUNCTIONS.register(self.key, self._attention)
        self.hooks = [
            self.text.layers[native].self_attn.register_forward_pre_hook(self._make_pre_hook(j), with_kwargs=True)
            for j, native in enumerate(self.att_layers)
        ]
        # input_shift=1: an early-reading leader l needs the residual entering layer l-1 (captured before that layer
        # runs) normalized with layer l's input RMSNorm.
        self.resid: Dict[int, Tensor] = {}
        self.early_leaders = frozenset(i for i in range(self.num_layers) if stack.reads_early(i))
        for i, layer in enumerate(self.text.layers):
            if i + 1 in self.early_leaders:
                self.hooks.append(layer.register_forward_pre_hook(self._make_resid_hook(i), with_kwargs=True))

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
        self.batch_loss: float = 0.0
        self.batch_loss_gpu: Optional[Tensor] = None
        self.layer_calls: int = 0
        self.mass_accum: Dict[int, List[float]] = {}

    def _make_pre_hook(self, layer_idx: int):
        def _hook(module, args, kwargs):
            if self.text_config._attn_implementation == self.key:
                if layer_idx in self.early_leaders:
                    r = self.resid.pop(layer_idx - 1)
                    self.hidden[layer_idx] = self.text.layers[layer_idx].input_layernorm(r[None])[0].detach()
                    return
                h = kwargs.get("hidden_states", args[0] if args else None)
                self.hidden[layer_idx] = h[0].detach()

        return _hook

    def _make_resid_hook(self, layer_idx: int):
        def _hook(module, args, kwargs):
            if self.text_config._attn_implementation == self.key:
                h = kwargs.get("hidden_states", args[0] if args else None)
                self.resid[layer_idx] = h[0].detach()

        return _hook

    def close(self) -> None:
        for h in self.hooks:
            h.remove()
        self.hooks.clear()

    def _dense_backbone_attn(
        self, q: Tensor, k: Tensor, v: Tensor, scale: float, *, want_lse: bool = False
    ) -> Tuple[Tensor, Optional[Tensor]]:
        """Causal same-document attention `[N, H, D]`; with `want_lse` also its log-sum-exp `[H, N]` (fp32)."""
        assert self.cu is not None and self.starts is not None and self.positions is not None
        if want_lse and abs(float(scale) - q.shape[-1] ** -0.5) > 1e-12:
            raise ValueError(f"--fused-loss assumes attention scale head_dim**-0.5, got {scale}")
        if q.is_cuda and q.dtype == torch.bfloat16:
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
                return_aux=AuxRequest(lse=True) if want_lse else None,
            )
            if want_lse:
                return out[0], out[1]
            return (out[0] if isinstance(out, tuple) else out), None
        # CPU / FP32 exact fallback for tests:
        h, n, d = q.shape
        kr = k.repeat_interleave(h // k.shape[0], dim=0).float()
        vr = v.repeat_interleave(h // v.shape[0], dim=0).float()
        cols = torch.arange(n, device=q.device)
        rows = torch.arange(n, device=q.device)
        mask = (cols[None, :] <= rows[:, None]) & (cols[None, :] >= self.starts[:, None])
        logits = torch.matmul(q.float(), kr.transpose(-1, -2)) * scale
        logits = logits.masked_fill(~mask[None, :, :], -torch.inf)
        out = torch.matmul(logits.softmax(dim=-1), vr)
        lse = torch.logsumexp(logits, dim=-1) if want_lse else None
        return out.transpose(0, 1).to(q.dtype), lse

    @torch.no_grad()
    def _measure_captured_mass(
        self,
        idx_mod: CleanGroupIndexer,
        x_in: Tensor,
        prepared,
        budgets: Tuple[int, ...],
    ) -> Dict[int, float]:
        assert self.positions is not None and self.cu is not None and self.seg_ids is not None
        # Sample last document segment (up to last 64 queries) for fast exact mass probe.
        bounds = self.cu.detach().cpu().tolist()
        # Pick the longest segment in the packed batch for meaningful long-range recall measurement!
        seg_idx = max(range(len(bounds) - 1), key=lambda i: bounds[i + 1] - bounds[i])
        a, b = bounds[seg_idx], bounds[seg_idx + 1]
        seg_len = b - a
        if seg_len < 4:
            return {}
        q_start = max(a, b - min(64, seg_len))
        # Align `q_start` down to multiple of 32 for fast Triton teacher_stripe compatibility.
        q_start_aligned = (q_start // 32) * 32
        p_stripe, _ = teacher_stripe(prepared, q_start_aligned, b)  # [G, b - q_start_aligned, b]
        offset = q_start - q_start_aligned
        p_seg = p_stripe[:, offset:, a:b]  # [G, Q_probe, seg_len]

        was_training = idx_mod.training
        idx_mod.eval()
        try:
            iq, ik, iw = idx_mod.project_tokens(x_in[a:b], self.positions[a:b])
            key_pos = self.positions[a:b]
            q_pos = self.positions[q_start:b]
            iq_probe = iq[q_start - a :]
            iw_probe = iw[q_start - a :]
            r_probe = idx_mod.project_bias_coeffs(x_in[q_start:b])  # inkling band coefficients, else None
            g = p_seg.shape[0]
            out = {}
            for k_bud in budgets:
                chosen = idx_mod.select_positions(iq_probe, ik, iw_probe, q_pos, key_pos, k_bud, kv_heads=g, r=r_probe)
                gathered = p_seg.gather(-1, chosen).sum(dim=-1)  # [G, Q_probe]
                out[k_bud] = float(gathered.mean().item())
            return out
        finally:
            idx_mod.train(was_training)

    def _attention(self, module, query: Tensor, key: Tensor, value: Tensor, attention_mask, **kwargs):
        assert self.cu is not None and self.positions is not None and self.starts is not None and self.seg_ids is not None
        q, k, v = query[0], key[0], value[0]
        layer_idx = self.att_index[module.layer_idx]
        use_fused = self.fused_loss and (self.backward or self.validation_fused_loss)
        attn_out, teacher_lse = self._dense_backbone_attn(q, k, v, module.scaling, want_lse=use_fused)

        x_cur = self.hidden.pop(layer_idx)
        leader = self.stack.leader_of(layer_idx)
        if self.stack.is_leader_layer(layer_idx):
            x_in = x_cur
            if self.stack.cfg.layer_share_stride > 1:
                self.leader_hidden_cache[leader] = x_cur
        else:
            x_in = self.leader_hidden_cache[leader]

        idx_mod = self.stack.for_layer(layer_idx)
        prepared = None if use_fused else prepare_teacher(q, k, self.starts)

        with torch.enable_grad():
            use_sync = self.sync_per_stripe or (not self.backward)
            layer_loss, layer_diag, layer_qkw = compute_layer_striped_loss(
                idx_mod,
                x_in,
                self.positions,
                self.cu,
                self.starts,
                self.seg_ids,
                prepared,
                objective_mode=self.objective_mode,
                top_m=self.top_m,
                query_stripe=self.query_stripe,
                backward=self.backward,
                layer_weight=float(self.grad_scale) / float(self.num_layers),
                pose_generator=self.pose_gen,
                use_triton=self.use_triton,
                trim_key_window=self.trim_key_window,
                sync_per_stripe=use_sync,
                bmm_precision=self.bmm_precision,
                starts_cpu=self.starts_cpu,
                positions_cpu=self.positions_cpu,
                return_loss_tensor=not use_sync,
                fused_teacher=(q, k, teacher_lse) if use_fused else None,
            )
        if use_sync:
            assert isinstance(layer_loss, float)
            self.batch_loss += layer_loss / float(self.num_layers)
            if not self.backward:
                self.layer_val_losses.append(layer_loss)
                # Level-2 dead-ReLU health check: sample up to 64 causal queries on the longest segment (<0.3ms/layer).
                with torch.no_grad():
                    q_l, k_l, _ = layer_qkw
                    n_tok = int(q_l.shape[0])
                    if n_tok >= 256:
                        n_probe_k = min(n_tok, 2048)
                        q_idx = torch.linspace(128, n_probe_k - 1, min(64, n_probe_k - 128), dtype=torch.long, device=q_l.device)
                        qs = q_l[q_idx].float()
                        kf = k_l[:n_probe_k].float()
                        if kf.ndim == 3:
                            dots = torch.einsum("qghd,sgd->qghs", qs, kf)
                        else:
                            dots = torch.einsum("qghd,sd->qghs", qs, kf)
                        cmask = torch.arange(n_probe_k, device=q_l.device)[None, :] <= q_idx[:, None]
                        denom = float(cmask.sum().item())
                        if denom > 0:
                            frac = ((dots > 0.0) & cmask[:, None, None, :]).sum(dim=(0, 3)).float() / denom  # [G, H_sub]
                            dead_sh = int((frac < 0.01).sum().item())
                            sat_sh = int((frac > 0.99).sum().item())
                            dead_g = int((frac.max(dim=1).values < 0.01).sum().item())
                            self.dead_subheads_total += dead_sh
                            self.sat_subheads_total += sat_sh
                            self.dead_kv_groups_total += dead_g
            if not self.backward and not use_fused:
                self.mass_accum.setdefault(-1, []).append(layer_diag["target_mass"])
                self.mass_accum.setdefault(-2, []).append(layer_diag["active_frac"])
        else:
            assert isinstance(layer_loss, Tensor) and self.batch_loss_gpu is not None
            self.batch_loss_gpu = self.batch_loss_gpu + layer_loss * (1.0 / float(self.num_layers))
        self.layer_calls += 1

        if not self.backward and self.eval_budgets and not use_fused:
            masses = self._measure_captured_mass(idx_mod, x_in, prepared, self.eval_budgets)
            for k_bud, val in masses.items():
                self.mass_accum.setdefault(k_bud, []).append(val)

        stride = self.stack.cfg.layer_share_stride
        if stride > 1 and ((layer_idx + 1) % stride == 0 or layer_idx + 1 == self.num_layers):
            self.leader_hidden_cache.pop(leader, None)

        return attn_out[None], None

    def run_batch(
        self,
        batch: Dict[str, object],
        *,
        backward: bool = True,
        grad_scale: float = 1.0,
        eval_budgets: Tuple[int, ...] = (),
        return_loss_tensor: bool = False,
    ) -> Dict[str, Union[float, Tensor]]:
        device = next(self.model.parameters()).device
        input_ids = torch.as_tensor(batch["input_ids"], device=device, dtype=torch.long)
        cu_np = np.asarray(batch["cu_seqlens"], dtype=np.int64)
        pos_np = np.asarray(batch["position_ids"], dtype=np.int64)
        seg_lens = np.diff(cu_np)
        n = int(input_ids.numel())

        self.cu = torch.as_tensor(cu_np, device=device, dtype=torch.int32)
        self.max_seg = int(seg_lens.max())
        self.positions = torch.as_tensor(pos_np, device=device, dtype=torch.long)
        self.starts_cpu = np.repeat(cu_np[:-1], seg_lens)
        self.positions_cpu = pos_np
        seg_ids_np = np.repeat(np.arange(len(seg_lens), dtype=np.int64), seg_lens)
        self.starts = torch.as_tensor(self.starts_cpu, device=device, dtype=torch.long)
        self.seg_ids = torch.as_tensor(seg_ids_np, device=device, dtype=torch.long)
        if self.fused_loss and (backward or self.validation_fused_loss) and not np.array_equal(pos_np, np.arange(n, dtype=np.int64) - self.starts_cpu):
            raise ValueError("--fused-loss needs segment-relative positions 0..len-1 in every packed document")
        self.backward = backward
        self.grad_scale = float(grad_scale)
        self.eval_budgets = eval_budgets
        self.batch_loss = 0.0
        self.batch_loss_gpu = torch.zeros((), device=device, dtype=torch.float64)
        self.layer_calls = 0
        self.layer_val_losses: List[float] = []
        self.dead_subheads_total: int = 0
        self.sat_subheads_total: int = 0
        self.dead_kv_groups_total: int = 0
        self.mass_accum = {}
        self.hidden.clear()
        self.leader_hidden_cache.clear()
        self.resid.clear()

        self.stack.train(backward)
        prev = self.text_config._attn_implementation
        self.text_config._attn_implementation = self.key
        packed_kwargs = {}
        if self.hybrid:
            # The causal convolution and the DeltaNet recurrence must restart at every document, like attention.
            # No attention_mask: our attention key has no mask function, so none is built.
            seq_idx = torch.as_tensor(seg_ids_np, device=device, dtype=torch.int32)[None]
            packed_kwargs = dict(seq_idx=seq_idx, cu_seq_lens_q=self.cu, cu_seq_lens_k=self.cu)
        else:
            packed_kwargs = dict(attention_mask={"full_attention": None} if device.type == "cuda" else None)
        try:
            ctx = sdpa_kernel(SDPBackend.FLASH_ATTENTION) if device.type == "cuda" else torch.no_grad()
            with torch.no_grad(), ctx:
                self.text(
                    input_ids=input_ids[None],
                    position_ids=self.positions[None],
                    use_cache=False,
                    **packed_kwargs,
                )
        finally:
            self.text_config._attn_implementation = prev
            self.hidden.clear()
            self.leader_hidden_cache.clear()

        if self.layer_calls != self.num_layers:
            raise RuntimeError(f"Expected {self.num_layers} layer calls, observed {self.layer_calls}")

        use_sync = self.sync_per_stripe or (not backward)
        if return_loss_tensor and not use_sync:
            result: Dict[str, Union[float, Tensor]] = {"loss_tensor": self.batch_loss_gpu}
        elif not use_sync:
            result = {"loss": float(self.batch_loss_gpu.item())}
        else:
            result = {"loss": float(self.batch_loss)}

        if not backward and self.layer_val_losses:
            result["layer_kl_min"] = float(min(self.layer_val_losses))
            result["layer_kl_max"] = float(max(self.layer_val_losses))
            result["dead_kv_groups"] = float(self.dead_kv_groups_total)
            result["dead_subheads"] = float(self.dead_subheads_total)
            result["sat_subheads"] = float(self.sat_subheads_total)

        for k_bud, vals in self.mass_accum.items():
            if not vals:
                continue
            if k_bud == -1:
                result["target_region_mass_mean"] = float(sum(vals) / len(vals))
            elif k_bud == -2:
                result["active_query_fraction"] = float(sum(vals) / len(vals))
            else:
                result[f"teacher_mass_k{k_bud}"] = float(sum(vals) / len(vals))
        return result


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--preset", choices=sorted(ABLATION_PRESETS.keys()), required=True)
    p.add_argument("--k-rms-norm", action="store_true", help="QK-Norm: RMSNorm instead of LayerNorm on the indexer key")
    p.add_argument("--per-group-k", action="store_true", help="Give each KV group its own independent key projection k [T, G, D]")
    p.add_argument("--key-dim", type=int, default=None, help="Override preset indexer key_dim (e.g. 64 or 128)")
    p.add_argument("--heads-per-group", type=int, default=None, help="Override preset indexer heads_per_group (e.g. 2, 4, 8)")
    p.add_argument(
        "--activation",
        choices=(
            "relu",
            "leaky_relu",
            "softplus",
            "identity",
            "silu",
            "lse",
            "max",
            "mix_lse",
            "scaled_silu",
            "scaled_gelu",
            "scaled_lsoftplus",
            "scaled_posw_silu",
        ),
        default=None,
        help="Override preset indexer activation",
    )
    p.add_argument("--negative-slope", type=float, default=None, help="Override leaky_relu negative_slope")
    p.add_argument("--rope-mode", type=str, default=None, help="Override preset rope_mode (e.g. legacy, high_freq, pose_full, inkling, none)")
    p.add_argument("--rope-dim", type=int, default=None, help="Override preset rope_dim (e.g. 32 or 64)")
    p.add_argument("--rope-theta", type=float, default=None, help="Override preset rope_theta (e.g. 1e7)")
    p.add_argument("--w-bias-init", type=float, default=0.0, help="Initial learnable bias added to dynamic sub-head weights w")
    p.add_argument("--teacher-init", choices=("none", "exact_svd"), default="none",
                   help="Warm-start indexer wq/wk/norms from teacher q_proj/k_proj (+ weight SVD when D < head_dim)")
    p.add_argument("--warmup-tokens", type=int, default=0,
                   help="Linear LR warmup over the first N cumulative tokens (prevents step-1 rank-1 ReLU death)")
    p.add_argument("--input-shift", type=int, default=0, choices=(0, 1),
                   help="1: each leader indexer reads the residual entering the previous layer (early-indexer overlap)")
    p.add_argument("--input-shift-keep", type=int, nargs="*", default=None,
                   help="with --input-shift 1: leader layers that keep their own input")
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--corpus", type=Path, required=True)
    p.add_argument("--plan", type=Path, required=True)
    p.add_argument("--validation-corpus", type=Path, default=None)
    p.add_argument("--validation-plan", type=Path)
    p.add_argument("--validation-batches", type=int, default=4)
    p.add_argument("--eval-every", type=int, default=128)
    p.add_argument("--checkpoint-every", type=int, default=128)
    p.add_argument("--steps", type=int, default=751)
    p.add_argument("--grad-accum", type=int, default=1, help="Gradient accumulation micro-steps per optimizer update")
    p.add_argument("--target-tokens", type=int, default=None, help="Stop once cumulative_tokens >= target_tokens")
    p.add_argument(
        "--milestone-tokens",
        type=int,
        nargs="+",
        default=None,
        help="Cumulative token thresholds at which to save standalone weights-tok<N>.pt + validation",
    )
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--seed", type=int, default=41)
    p.add_argument("--query-stripe", type=int, default=256)
    p.add_argument(
        "--fast-key-window",
        action="store_true",
        help="Slice stripe keys to [min(starts[begin:end]), end) (exact, zero numerical change)",
    )
    p.add_argument(
        "--fast-no-sync",
        action="store_true",
        help="Accumulate loss on GPU across stripes/layers/micro-batches and compute target_mass only on validation",
    )
    p.add_argument(
        "--indexer-bmm-precision",
        choices=("fp32", "fp32_fast_combine", "tf32", "bf16"),
        default="fp32",
        help="Precision/kernel path for indexer score_tokens matmul (default: fp32 exact einsum)",
    )
    p.add_argument(
        "--fused-loss",
        action="store_true",
        help="Training steps use fused Triton KL kernels (sparseattn/research/fused_group_kl.py): same loss and "
        "gradients without per-stripe score matrices; validation keeps the striped path",
    )
    p.add_argument(
        "--validation-fused-loss",
        action="store_true",
        help="With --fused-loss, validation computes the same KL loss with the fused kernels (no teacher-mass "
        "diagnostics); needed for 64K/128K validation packs",
    )
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--ema-half-life-tokens",
        type=float,
        nargs="*",
        default=[],
        help="Also keep a bias-corrected EMA of the indexer weights per half-life (training tokens). Each is saved as "
        "weights-ema<H>-tok<N>.pt next to weights-tok<N>.pt, validated at milestones (validation-tok<N>.json 'ema'), "
        "and carried in checkpoint.pt; a resumed/continued run keeps an EMA with the same half-life",
    )
    p.add_argument("--resume", type=Path)
    p.add_argument(
        "--continue-from",
        type=Path,
        default=None,
        help="Continue weights, optimizer state, step, and token_offset from a prior checkpoint onto a new disjoint plan",
    )
    p.add_argument("--device", default="cuda")
    a = p.parse_args()

    grad_accum = max(1, int(a.grad_accum))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    eff_packs = world_size * grad_accum
    use_ddp = world_size > 1
    if use_ddp:
        import torch.distributed as dist

        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl")
        device_str = f"cuda:{local_rank}"
    else:
        device_str = a.device

    out = a.output
    if rank == 0:
        out.mkdir(parents=True, exist_ok=True)
    preset: AblationPreset = ABLATION_PRESETS[a.preset]
    base_lr = float(a.lr if a.lr is not None else preset.lr)
    lr = round(base_lr * (world_size ** 0.5), 12) if use_ddp else base_lr

    torch.backends.cuda.matmul.allow_tf32 = False
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(a.seed)

    stop_flag = [0]
    for sig in (signal.SIGTERM, signal.SIGUSR1):
        signal.signal(sig, lambda signum, _: stop_flag.__setitem__(0, signum))

    if rank == 0:
        atomic_json(
            out / "status.json",
            {"phase": "loading", "preset": a.preset, "world_size": world_size, "grad_accum": grad_accum, "at": time.time()},
        )
    dtype = torch.bfloat16 if device_str.startswith("cuda") else torch.float32
    model_cls = AutoModelForCausalLM
    if AutoConfig.from_pretrained(a.model, local_files_only=True).model_type == "qwen3_5":
        from transformers import Qwen3_5ForConditionalGeneration as model_cls  # hybrid Qwen3.5 / Qwen3.8 checkpoints
    model = model_cls.from_pretrained(
        a.model,
        local_files_only=True,
        dtype=dtype,
        attn_implementation="sdpa" if device_str.startswith("cuda") else "eager",
    ).to(device_str)
    model.eval().requires_grad_(False)
    text_config = getattr(model.config, "text_config", model.config)
    att_layers = [i for i, t in enumerate(getattr(text_config, "layer_types", None) or ["full_attention"] * text_config.num_hidden_layers)
                  if t == "full_attention"]
    if len(att_layers) != text_config.num_hidden_layers:
        from transformers.models.qwen3_5 import modeling_qwen3_5 as q35
        if q35.chunk_gated_delta_rule is None:
            raise RuntimeError("hybrid backbone needs flash-linear-attention: the torch DeltaNet ignores cu_seqlens")
        if q35.causal_conv1d_fn is None:
            from sparseattn.dsa.backbone import install_fla_conv
            install_fla_conv(model)

    overrides: Dict[str, object] = {"hidden_size": int(text_config.hidden_size)}
    kv_heads = int(text_config.num_key_value_heads)
    if preset.indexer_cfg.num_groups not in (1, kv_heads):
        # Indexer groups are the backbone's KV groups (each KV head selects its own keys): 8 for Qwen3-4B, 4 for 27B.
        overrides["num_groups"] = kv_heads
    if a.k_rms_norm:
        overrides["k_rms_norm"] = True
    if a.per_group_k:
        overrides["per_group_k"] = True
    if a.key_dim is not None:
        overrides["key_dim"] = int(a.key_dim)
    if a.heads_per_group is not None:
        overrides["heads_per_group"] = int(a.heads_per_group)
    if a.activation:
        overrides["activation"] = str(a.activation)
    if a.negative_slope is not None:
        overrides["negative_slope"] = float(a.negative_slope)
    if a.rope_mode is not None:
        overrides["rope_mode"] = str(a.rope_mode)
    if a.rope_dim is not None:
        overrides["rope_dim"] = int(a.rope_dim)
    if a.rope_theta is not None:
        overrides["rope_theta"] = float(a.rope_theta)
    w_bias_init = float(a.w_bias_init)
    if a.teacher_init == "exact_svd" and w_bias_init == 0.0:
        eff_d = int(overrides.get("key_dim", preset.indexer_cfg.key_dim))
        w_bias_init = eff_d ** -0.5
    if w_bias_init != 0.0:
        overrides["w_bias_init"] = w_bias_init
    if a.input_shift:
        overrides["input_shift"] = int(a.input_shift)
        overrides["input_shift_keep"] = tuple(int(x) for x in (a.input_shift_keep or ()))
    cfg = IndexerV2Config(**{**preset.indexer_cfg.to_dict(), **overrides})
    cfg.validate()
    stack = LayerSharedIndexerStack(len(att_layers), cfg, base_seed=a.seed).to(device_str)
    if a.teacher_init == "exact_svd" and not (a.resume and a.resume.exists()) and not (a.continue_from and a.continue_from.exists()):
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
                # Qwen3.5/3.8 RMSNorm uses (1 + weight); fallback to weight for standard RMSNorm.
                if type(attn.k_norm).__name__.startswith("Qwen3_5"):
                    gamma_k = 1.0 + attn.k_norm.weight.detach().float()
                    gamma_q = 1.0 + attn.q_norm.weight.detach().float()
                else:
                    gamma_k = attn.k_norm.weight.detach().float()
                    gamma_q = attn.q_norm.weight.detach().float()

                # Group teacher Q heads into h_sub_t student heads
                W_q_sub = torch.empty((g_t, h_sub_t, td_t, hid_t), dtype=torch.float32, device=W_q.device)
                if h_sub_t <= hg_t:
                    chunks = torch.tensor_split(torch.arange(hg_t), h_sub_t)
                    for h_i, ch in enumerate(chunks):
                        W_q_sub[:, h_i] = W_q[:, ch.tolist()].mean(dim=1)
                else:
                    for h_i in range(h_sub_t):
                        W_q_sub[:, h_i] = W_q[:, h_i % hg_t]

                rd = idx_mod.pos_enc.effective_rope_dim
                if d_t == td_t and rd == t_rd and cfg.per_group_k:
                    idx_mod.wk.weight.copy_(W_k.reshape(g_t * d_t, hid_t).to(idx_mod.wk.weight.dtype))
                    idx_mod.wq.weight.copy_(W_q_sub.reshape(g_t * h_sub_t * d_t, hid_t).to(idx_mod.wq.weight.dtype))
                    idx_mod.k_norm.weight.copy_(gamma_k.to(idx_mod.k_norm.weight.dtype))
                    if idx_mod.q_norm_weight is not None:
                        idx_mod.q_norm_weight.copy_(gamma_q.to(idx_mod.q_norm_weight.dtype))
                elif cfg.per_group_k:
                    # Bake gamma_k/gamma_q into weights, preserve RoPE pairs matching legacy theta, SVD compress NoPE dims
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
                            U_top = U[:, :d_nope]  # [td - t_rd, d_nope]
                            wk_out[gi, rd:] = U_top.t() @ Wk_eff[gi, t_rd:]
                            for hi in range(h_sub_t):
                                wq_out[gi, hi, rd:] = U_top.t() @ Wq_eff[gi, hi, t_rd:]
                    idx_mod.wk.weight.copy_(wk_out.reshape(g_t * d_t, hid_t).to(idx_mod.wk.weight.dtype))
                    idx_mod.wq.weight.copy_(wq_out.reshape(g_t * h_sub_t * d_t, hid_t).to(idx_mod.wq.weight.dtype))
                    idx_mod.k_norm.weight.fill_(1.0)
                    if idx_mod.q_norm_weight is not None:
                        idx_mod.q_norm_weight.fill_(1.0)
                else:
                    raise ValueError("--teacher-init exact_svd requires --per-group-k")
                idx_mod.weights_proj.weight.zero_()
        if rank == 0:
            print(f"[teacher_init=exact_svd] Initialized {len(stack.modules_unique)} layers (D={d_t}, H={h_sub_t}, rd={cfg.rope_dim}, w_bias={w_bias_init:.4f})", flush=True)
    if use_ddp:
        for param in stack.parameters():
            dist.broadcast(param.data, src=0)
    opt = torch.optim.AdamW(stack.parameters(), lr=lr, weight_decay=0.0, foreach=False)

    pose_gens = [
        torch.Generator(device="cpu").manual_seed(int(a.seed) + (m_idx * world_size + rank) * 997 + 7919)
        for m_idx in range(grad_accum)
    ]

    # The trainer never reads document metadata; skipping it saves one docs.jsonl open + JSON parse per document
    # (on the NFS corpus 308 -> 214 ms per 16K pack).
    dataset = PackedDataset(str(a.corpus), str(a.plan), include_metadata=False)
    step = 0
    token_offset = 0
    data_state = None
    saved_ema: Dict[str, Dict[str, object]] = {}
    if a.resume and a.resume.exists():
        saved = torch.load(a.resume, map_location="cpu", weights_only=False)
        saved_ema = saved.get("ema") or {}
        stack.load_state_dict(saved["stack"])
        opt.load_state_dict(saved["optimizer"])
        for pg in opt.param_groups:
            pg["lr"] = lr
        step = int(saved["step"])
        token_offset = int(saved.get("token_offset", 0))
        data_state = saved["data_state"]
        random.setstate(saved["rng"]["python"])
        np.random.set_state(saved["rng"]["numpy"])
        torch.set_rng_state(saved["rng"]["torch"])
        if torch.cuda.is_available() and saved["rng"]["cuda"] is not None:
            torch.cuda.set_rng_state_all(saved["rng"]["cuda"])
        if "pose_gens" in saved and len(saved["pose_gens"]) == len(pose_gens):
            for pg_gen, pg_st in zip(pose_gens, saved["pose_gens"]):
                pg_gen.set_state(pg_st)
    elif a.continue_from and a.continue_from.exists():
        saved = torch.load(a.continue_from, map_location="cpu", weights_only=False)
        saved_ema = saved.get("ema") or {}
        stack.load_state_dict(saved["stack"])
        opt.load_state_dict(saved["optimizer"])
        for pg in opt.param_groups:
            pg["lr"] = lr
        step = int(saved["step"])
        token_offset = int(saved["tokens"])
        if "rng" in saved:
            random.setstate(saved["rng"]["python"])
            np.random.set_state(saved["rng"]["numpy"])
            torch.set_rng_state(saved["rng"]["torch"])
            if torch.cuda.is_available() and saved["rng"]["cuda"] is not None:
                # A continuation may use fewer visible GPUs than the run that saved it (e.g. 4-GPU DDP -> 1 GPU).
                for i, st in enumerate(saved["rng"]["cuda"][: torch.cuda.device_count()]):
                    torch.cuda.set_rng_state(st, device=i)

    stream = dataset.iterator(state=data_state)
    # EMAs live on rank 0 only (it saves and validates).
    emas = [TokenEMA(stack, h, saved_ema.get(ema_label(h))) for h in a.ema_half_life_tokens] if rank == 0 else []
    engine = PackedAblationEngine(
        model,
        stack,
        objective_mode=preset.objective_mode,
        top_m=preset.top_m,
        query_stripe=a.query_stripe,
        seed=a.seed + rank * 997,
        trim_key_window=a.fast_key_window,
        sync_per_stripe=not a.fast_no_sync,
        bmm_precision=a.indexer_bmm_precision,
        fused_loss=a.fused_loss,
        validation_fused_loss=a.validation_fused_loss,
    )

    if rank == 0:
        atomic_json(
            out / "config.json",
            {
                "preset": preset.to_dict(),
                "indexer_cfg": cfg.to_dict(),
                "lr": lr,
                "warmup_tokens": int(a.warmup_tokens),
                "world_size": world_size,
                "grad_accum": grad_accum,
                "effective_packs_per_update": eff_packs,
                "steps": a.steps,
                "seed": a.seed,
                "token_offset": token_offset,
                "continue_from": str(a.continue_from) if a.continue_from else None,
                "fast_key_window": bool(a.fast_key_window),
                "fast_no_sync": bool(a.fast_no_sync),
                "indexer_bmm_precision": str(a.indexer_bmm_precision),
                "fused_loss": bool(a.fused_loss),
                "ema_half_life_tokens": [float(h) for h in a.ema_half_life_tokens],
                "ema_carried": sorted(ema_label(h) for h in a.ema_half_life_tokens if ema_label(h) in saved_ema),
                "validation_fused_loss": bool(a.validation_fused_loss),
                "data_identity": dataset.identity,
                "num_parameters": sum(p.numel() for p in stack.parameters()),
            },
        )

    def save_ckpt(tag: str, cum_toks: int) -> None:
        if rank != 0:
            return
        base_meta = {
            "preset": a.preset,
            "indexer_cfg": cfg.to_dict(),
            "objective_mode": preset.objective_mode,
            "num_layers": len(att_layers),
            "attention_layers": att_layers,
            "stack": stack.state_dict(),
            "step": step,
            "tokens": cum_toks,
            "token_offset": token_offset,
        }
        if tag == "final":
            atomic_torch_save(base_meta, out / "weights-final.pt")
        elif tag.startswith("tok"):
            atomic_torch_save(base_meta, out / f"weights-{tag}.pt")
        for e in emas:
            if tag == "final" or tag.startswith("tok"):
                atomic_torch_save({**base_meta, "stack": e.module_state_dict(stack), "weight_type": "ema",
                                   "ema_half_life_tokens": e.half_life_tokens, "ema_weight": e.weight},
                                  out / f"weights-ema{e.label}-{tag}.pt")
        payload = {
            **base_meta,
            "ema": {e.label: e.state_dict() for e in emas},
            "optimizer": opt.state_dict(),
            "data_state": stream.state_dict(),
            "pose_gens": [pg_gen.get_state() for pg_gen in pose_gens],
            "rng": {
                "python": random.getstate(),
                "numpy": np.random.get_state(),
                "torch": torch.get_rng_state(),
                "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            },
        }
        atomic_torch_save(payload, out / "checkpoint.pt")

    val_budgets = (512, 1024, 2048, 4096) if cfg.num_groups == 1 else (512, 1024, 2048)

    val_cache: Dict[str, PackedDataset] = {}

    def run_validation() -> Dict[str, float]:
        if not a.validation_plan or rank != 0:
            return {}
        if "ds" not in val_cache:  # built once: construction checksums every shard (~22 s on NFS for 1744 shards)
            val_corpus = a.validation_corpus if a.validation_corpus is not None else a.corpus
            val_cache["ds"] = PackedDataset(str(val_corpus), str(a.validation_plan), include_metadata=False)
        val_ds = val_cache["ds"]
        n_val = min(a.validation_batches, len(val_ds))
        rows: List[Dict[str, Union[float, Tensor]]] = []
        for idx in range(n_val):
            rows.append(engine.run_batch(val_ds[idx], backward=False, eval_budgets=val_budgets))
        if not rows:
            return {}
        keys = rows[0].keys()
        return {f"val_{k}": float(sum(float(r[k]) for r in rows) / len(rows)) for k in keys}

    milestones = sorted(set(int(m) for m in (a.milestone_tokens or [])))
    saved_milestones: Dict[str, Dict[str, object]] = {}

    try:
        if step == 0:
            val0 = run_validation()
            if rank == 0:
                atomic_json(out / "validation-step0.json", {"step": 0, "tokens": 0, **val0})
            if use_ddp:
                dist.barrier()

        metrics_path = out / "metrics.jsonl"
        last_val: Dict[str, float] = {}
        cum_tokens = token_offset + int(stream.local_tokens)
        while step < a.steps and (a.target_tokens is None or cum_tokens < a.target_tokens) and not stop_flag[0]:
            pack_list = []
            for _ in range(eff_packs):
                try:
                    pack_list.append(next(stream))
                except StopIteration:
                    break
            if len(pack_list) < eff_packs:
                break
            step_packs = eff_packs
            step_tokens = sum(int(b["num_tokens"]) for b in pack_list)
            if a.warmup_tokens > 0:
                w_scale = min(1.0, max(0.01, float(cum_tokens + step_tokens) / float(a.warmup_tokens)))
                cur_lr = lr * w_scale
                for pg in opt.param_groups:
                    pg["lr"] = cur_lr
            else:
                cur_lr = lr

            opt.zero_grad(set_to_none=True)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            g_scale = 1.0 / float(grad_accum)
            if a.fast_no_sync:
                local_loss_gpu = torch.zeros((), device=device_str, dtype=torch.float64)
                for m_idx in range(grad_accum):
                    v_slot = m_idx * world_size + rank
                    engine.pose_gen = pose_gens[m_idx]
                    res_m = engine.run_batch(
                        pack_list[v_slot],
                        backward=True,
                        grad_scale=g_scale,
                        return_loss_tensor=True,
                    )
                    loss_tm = res_m["loss_tensor"]
                    assert isinstance(loss_tm, Tensor)
                    local_loss_gpu = local_loss_gpu + loss_tm * g_scale
                if use_ddp:
                    loss_t = local_loss_gpu.to(torch.float32).view(1)
                    dist.all_reduce(loss_t, op=dist.ReduceOp.AVG)
                    for param in stack.parameters():
                        if param.grad is not None:
                            dist.all_reduce(param.grad, op=dist.ReduceOp.AVG)
                    mean_loss_t = loss_t[0]
                else:
                    mean_loss_t = local_loss_gpu
                grad_norm_t = torch.nn.utils.clip_grad_norm_(stack.parameters(), 1.0, error_if_nonfinite=True)
                opt.step()
                mean_loss = float(mean_loss_t.item())
                grad_norm = float(grad_norm_t.item())
            else:
                local_loss_sum = 0.0
                for m_idx in range(grad_accum):
                    v_slot = m_idx * world_size + rank
                    engine.pose_gen = pose_gens[m_idx]
                    res_m = engine.run_batch(pack_list[v_slot], backward=True, grad_scale=g_scale)
                    local_loss_sum += float(res_m["loss"]) * g_scale
                if use_ddp:
                    loss_t = torch.tensor([local_loss_sum], device=device_str, dtype=torch.float32)
                    dist.all_reduce(loss_t, op=dist.ReduceOp.AVG)
                    mean_loss = float(loss_t.item())
                    for param in stack.parameters():
                        if param.grad is not None:
                            dist.all_reduce(param.grad, op=dist.ReduceOp.AVG)
                else:
                    mean_loss = local_loss_sum

                grad_norm = float(torch.nn.utils.clip_grad_norm_(stack.parameters(), 1.0, error_if_nonfinite=True).item())
                opt.step()
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            prev_step = step
            prev_tokens = cum_tokens
            step += step_packs
            cum_tokens += step_tokens
            for e in emas:
                e.update(stack, step_tokens)

            hit_milestones = [m for m in milestones if prev_tokens < m <= cum_tokens]
            reached_end = (step >= a.steps) or (a.target_tokens is not None and cum_tokens >= a.target_tokens)
            crossed_eval = (
                bool(hit_milestones)
                or reached_end
                or (a.eval_every > 0 and (prev_step // a.eval_every) < (step // a.eval_every))
            )
            crossed_ckpt = (
                bool(hit_milestones)
                or reached_end
                or (a.checkpoint_every > 0 and (prev_step // a.checkpoint_every) < (step // a.checkpoint_every))
            )

            if crossed_eval:
                last_val = run_validation()
                if rank == 0:
                    atomic_json(out / f"validation-step{step:04d}.json", {"step": step, "tokens": cum_tokens, **last_val})
                    dead_g = int(round(float(last_val.get("val_dead_kv_groups", 0.0))))
                    if cfg.activation == "relu" and dead_g > 0:
                        print(
                            f"[ablation_trainer] WARNING step={step} tokens={cum_tokens}: "
                            f"dead_kv_groups={dead_g} dead_subheads={last_val.get('val_dead_subheads', 0):.1f} "
                            f"sat_subheads={last_val.get('val_sat_subheads', 0):.1f} "
                            f"layer_kl=[{last_val.get('val_layer_kl_min', 0):.4f}, {last_val.get('val_layer_kl_max', 0):.4f}]",
                            file=sys.stderr,
                            flush=True,
                        )
                if use_ddp:
                    dist.barrier()
            if hit_milestones:
                for m in hit_milestones:
                    m_tag = f"tok{m}"
                    save_ckpt(m_tag, cum_tokens)
                    if rank == 0:
                        m_info = {
                            "target_tokens": m,
                            "actual_tokens": cum_tokens,
                            "step": step,
                            "checkpoint": str(out / f"weights-{m_tag}.pt"),
                            **last_val,
                        }
                        if emas:
                            m_info["ema"] = {}
                        for e in emas:
                            with e.swapped_in(stack):
                                ema_val = run_validation()
                            m_info["ema"][e.label] = {"checkpoint": str(out / f"weights-ema{e.label}-{m_tag}.pt"),
                                                      "half_life_tokens": e.half_life_tokens, "weight": e.weight, **ema_val}
                        saved_milestones[str(m)] = m_info
                        atomic_json(out / f"validation-{m_tag}.json", m_info)
                if use_ddp:
                    dist.barrier()
            elif crossed_ckpt:
                save_ckpt("latest", cum_tokens)

            if rank == 0:
                rec: Dict[str, object] = {
                    "step": step,
                    "tokens": step_tokens,
                    "cumulative_tokens": cum_tokens,
                    "lr": cur_lr,
                    "loss": mean_loss,
                    "grad_norm": grad_norm,
                    "step_s": dt,
                    "tokens_per_s": float(step_tokens) / max(dt, 1e-9),
                }
                if crossed_eval:
                    rec.update(last_val)
                if hit_milestones:
                    rec["milestones_hit"] = hit_milestones
                with metrics_path.open("a") as f:
                    f.write(json.dumps(rec) + "\n")
                    f.flush()
                atomic_json(
                    out / "status.json",
                    {
                        "phase": "running",
                        "preset": a.preset,
                        "world_size": world_size,
                        "step": step,
                        "target_steps": a.steps,
                        "target_tokens": a.target_tokens,
                        "cumulative_tokens": cum_tokens,
                        "saved_milestones": saved_milestones,
                        "loss": mean_loss,
                        "last_val": last_val,
                        "at": time.time(),
                    },
                )

        save_ckpt("final", cum_tokens)
        final_phase = "interrupted" if stop_flag[0] else "completed"
        summary = {
            "phase": final_phase,
            "preset": a.preset,
            "world_size": world_size,
            "steps": step,
            "target_tokens": a.target_tokens,
            "cumulative_tokens": cum_tokens,
            "saved_milestones": saved_milestones,
            "last_validation": last_val,
            "checkpoint": str(out / "weights-final.pt"),
            "resumable_checkpoint": str(out / "checkpoint.pt"),
            "at": time.time(),
        }
        if rank == 0:
            atomic_json(out / "summary.json", summary)
            atomic_json(out / "status.json", summary)
        if use_ddp:
            dist.barrier()
        return 76 if stop_flag[0] else 0
    finally:
        engine.close()
        if use_ddp:
            import torch.distributed as dist

            if dist.is_initialized():
                dist.destroy_process_group()


if __name__ == "__main__":
    raise SystemExit(main())
