#!/usr/bin/env python3
"""Distributed shared-teacher offline PTQ evaluator (BF16 / FP8 / INT4 / Hadamard-INT4).

Evaluates all checkpoints in a `train_track1a_v2_balancing.py` suite directory on the exact
same validation plans (`val-swesmith-{16384,65536,131072}`, `--val-batches 8`) and exact
64-tail-query Teacher distribution used during training, sharing ONE frozen Teacher forward
per batch across every `(checkpoint, quant_mode)` pair.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
import torch
import torch.distributed as dist
from torch import Tensor
import torch.nn.functional as F
from transformers import AutoConfig, AutoModelForCausalLM
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from scripts.eval_int4_and_subpage_topk import (
    apply_hadamard_torch,
    build_hadamard_matrix_torch,
    bytes_per_token as _base_bytes_per_token,
    prepare_qk_for_quant_mode_torch as _base_prepare_qk,
)
from scripts.train_track1a_v2_balancing import BalancingStudentWrapper, load_student_warmstart
from sparseattn.dsa.backbone import install_fla_conv
from sparseattn.research.eval_multi_ckpt import _exact_teacher_probs_for_queries
from sparseattn.research.indexer_v2 import IndexerV2Config
from sparseattn.training_data.batches import PackedDataset


DEFAULT_QUANT_MODES = (
    "bf16",
    "fp8_k",
    "fp8_qk",
    "int4_pertok",
    "int4_had_pertok",
    "int4_static_p995",
    "int4_had_static_p995",
    "int4_static_p999",
    "int4_had_static_p999",
    "int4_static_absmax",
    "int4_had_static_absmax",
    "int3_pertok",
    "int3_had_pertok",
    "int3_static_p995",
    "int3_had_static_p995",
)


def bytes_per_token(
    key_dim: int,
    quant_mode: str,
    per_group_k: bool = True,
    num_groups: int = 4,
    layer_share_stride: int = 1,
) -> float:
    scale_div = (1.0 if per_group_k else float(num_groups)) * float(max(1, int(layer_share_stride)))
    if quant_mode in ("int3_pertok", "int3_had_pertok"):
        return (0.375 * key_dim + 2.0) / scale_div
    if quant_mode in ("int3_static_p995", "int3_had_static_p995"):
        return (0.375 * key_dim) / scale_div
    return _base_bytes_per_token(key_dim, quant_mode) / scale_div


def _excess_kurtosis(x: Tensor) -> float:
    xf = x.detach().float().reshape(-1)
    if xf.numel() > 500_000:
        stride = max(1, xf.numel() // 500_000)
        xf = xf[::stride]
    m2 = xf.square().mean().clamp_min(1e-12)
    m4 = xf.square().square().mean()
    return float((m4 / (m2 * m2) - 3.0).item())


def _quantize_int3_pertok(k_work: Tensor) -> Tensor:
    sc = k_work.abs().amax(dim=-1, keepdim=True).clamp_min(1e-6) / 3.0
    q = torch.clamp(torch.round(k_work / sc), -3.0, 3.0)
    return q * sc


def _quantize_int3_static(k_work: Tensor, quantile: float = 0.995) -> Tensor:
    kf = k_work.detach().abs().float().reshape(-1)
    if kf.numel() > 1_000_000:
        stride = (kf.numel() + 1_000_000 - 1) // 1_000_000
        kf = kf[::stride]
    sc = float(torch.quantile(kf, quantile).item()) / 3.0
    sc = max(sc, 1e-6)
    q = torch.clamp(torch.round(k_work / sc), -3.0, 3.0)
    return q * sc


def prepare_qk_extended(
    q: Tensor,
    k: Tensor,
    quant_mode: str,
    *,
    h_mat: Optional[Tensor] = None,
) -> Tuple[Tensor, Tensor, Dict[str, float]]:
    if quant_mode.startswith("int3_"):
        use_had = quant_mode.startswith("int3_had_")
        if use_had:
            h = h_mat if h_mat is not None else build_hadamard_matrix_torch(int(q.shape[-1]), device=q.device, dtype=torch.float32)
            q_w = apply_hadamard_torch(q.float(), h)
            k_w = apply_hadamard_torch(k.float(), h)
        else:
            q_w = q.float()
            k_w = k.float()
        rms = k_w.square().mean(dim=-1).sqrt().clamp_min(1e-6)
        crest = float((k_w.abs().amax(dim=-1) / rms).mean().item())
        kurt = _excess_kurtosis(k_w)
        k_deq = _quantize_int3_static(k_w, 0.995) if "static" in quant_mode else _quantize_int3_pertok(k_w)
        return q_w.to(torch.bfloat16).float(), k_deq, {"k_crest_factor": crest, "k_kurtosis": kurt}

    q_e, k_e, meta = _base_prepare_qk(q, k, quant_mode, h_mat=h_mat)
    # Compute kurtosis on the pre-quantized (optionally Hadamard-rotated) keys
    if quant_mode.startswith("int4_had_"):
        h = h_mat if h_mat is not None else build_hadamard_matrix_torch(int(q.shape[-1]), device=q.device, dtype=torch.float32)
        k_w = apply_hadamard_torch(k.float(), h)
    else:
        k_w = k.float()
    meta["k_kurtosis"] = _excess_kurtosis(k_w)
    return q_e, k_e, meta


class QuantEvalStudent:
    def __init__(self, name: str, ckpt_path: Path, num_attn: int, device: torch.device) -> None:
        raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        cfg_d = dict(raw["indexer_cfg"])
        self.cfg = IndexerV2Config(**cfg_d)
        self.name = name
        self.ckpt_path = ckpt_path
        self.input_shift = int(raw.get("input_shift", 0))
        self.trained_k_quant_mode = str(raw.get("k_quant_mode", "none"))
        self.wrapper = BalancingStudentWrapper(
            num_attn,
            self.cfg,
            mlp_bottleneck=int(raw.get("mlp_bottleneck", 0)),
            k_mlp_bottleneck=int(raw.get("k_mlp_bottleneck", 0)),
            separate_qk_mlp=bool(raw.get("separate_qk_mlp", False)),
            q_only_mlp=bool(raw.get("q_only_mlp", False)),
            adapter_type=str(raw.get("adapter_type", "silu")),
            k_quant_mode="none",
        ).to(device)
        load_student_warmstart(self.wrapper, ckpt_path)
        self.wrapper.eval().requires_grad_(False)


class SharedTeacherQuantEngine:
    def __init__(
        self,
        model,
        att_layers: Sequence[int],
        students: Sequence[QuantEvalStudent],
        quant_modes: Sequence[str],
        budgets: Tuple[int, ...] = (1024, 2048, 3072),
        sink: int = 4,
        local: int = 124,
    ) -> None:
        self.model = model
        self.text = getattr(model.model, "language_model", model.model)
        self.att_layers = list(att_layers)
        self.att_index = {native: j for j, native in enumerate(self.att_layers)}
        self.num_layers = len(self.att_layers)
        self.students = list(students)
        self.quant_modes = list(quant_modes)
        self.budgets = budgets
        self.sink = int(sink)
        self.local = int(local)

        device = next(model.parameters()).device
        self.h_mats: Dict[int, Tensor] = {}
        for st in self.students:
            d = int(st.cfg.key_dim)
            if d not in self.h_mats:
                self.h_mats[d] = build_hadamard_matrix_torch(d, device=device, dtype=torch.float32)

        self.key = f"quant_pareto_eval_{id(self)}"
        ALL_ATTENTION_FUNCTIONS.register(self.key, self._attention)

        self.attn_inputs: Dict[int, Tensor] = {}
        self.layer_residuals: Dict[int, Tensor] = {}
        self.native_residuals: Dict[int, Tensor] = {}
        self.needed_shifts = sorted({int(st.input_shift) for st in self.students if int(st.input_shift) > 0})
        self.hooks = []
        hooked_native: set[int] = set()
        for j, native in enumerate(self.att_layers):
            self.hooks.append(
                self.text.layers[native].register_forward_pre_hook(self._make_res_hook(j), with_kwargs=True)
            )
            self.hooks.append(
                self.text.layers[native].self_attn.register_forward_pre_hook(self._make_attn_hook(j), with_kwargs=True)
            )
            for sh in self.needed_shifts:
                if sh != 4 and native >= sh:
                    src_l = native - sh
                    if src_l not in hooked_native:
                        hooked_native.add(src_l)
                        self.hooks.append(
                            self.text.layers[src_l].register_forward_pre_hook(
                                self._make_native_res_hook(src_l), with_kwargs=True
                            )
                        )

        self.cu: Optional[Tensor] = None
        self.positions: Optional[Tensor] = None
        self.batch_results: Dict[Tuple[str, str], Dict[str, List[float]]] = {}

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

    def _attention(
        self,
        module,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        attention_mask: Optional[Tensor],
        scaling: float,
        dropout: float = 0.0,
        **kwargs,
    ):
        from torch.nn.attention.varlen import varlen_attn

        layer_idx = int(module.layer_idx)
        j = self.att_index[layer_idx]
        q_t = query[0].contiguous()
        k_t = key[0].contiguous()
        v_t = value[0].contiguous()
        device = q_t.device
        assert self.cu is not None and self.positions is not None

        attn_out = varlen_attn(
            q_t.transpose(0, 1).contiguous(),
            k_t.transpose(0, 1).contiguous(),
            v_t.transpose(0, 1).contiguous(),
            self.cu,
            self.cu,
            self.max_seg,
            self.max_seg,
            window_size=(-1, 0),
            scale=scaling,
        )

        x_k = self.attn_inputs.pop(j)
        x_q_by_shift: Dict[int, Tensor] = {0: x_k}
        native_l = self.att_layers[j]
        for sh in self.needed_shifts:
            if sh == 4:
                if j > 0 and (j - 1) in self.layer_residuals:
                    x_q_by_shift[4] = self.text.layers[native_l].input_layernorm(
                        self.layer_residuals.pop(j - 1)
                    ).detach()
                else:
                    x_q_by_shift[4] = x_k
            elif native_l >= sh and (native_l - sh) in self.native_residuals:
                src_res = self.native_residuals.pop(native_l - sh)
                x_q_by_shift[sh] = self.text.layers[native_l].input_layernorm(src_res).detach()
                del src_res
            else:
                x_q_by_shift[sh] = x_k
        if 4 not in self.needed_shifts:
            self.layer_residuals.pop(j, None)

        cu_list = self.cu.tolist()
        lens = [cu_list[i + 1] - cu_list[i] for i in range(len(cu_list) - 1)]
        best_seg = int(max(range(len(lens)), key=lambda idx: lens[idx]))
        a, b = cu_list[best_seg], cu_list[best_seg + 1]
        seg_len = b - a
        if seg_len <= self.sink + self.local + 64:
            return attn_out[None], None

        n_q_eval = min(64, seg_len - (self.sink + self.local))
        lo = a + int(seg_len * 0.5)
        hi = b - 1
        q_tail_idx = torch.linspace(lo, hi, steps=n_q_eval, device=device).long().unique()
        p_tail = _exact_teacher_probs_for_queries(q_t, k_t, q_tail_idx, a, b, scaling)  # [G, Q, S]

        pos = self.positions
        key_pos = pos[a:b]
        q_pos = pos[q_tail_idx]
        pk = key_pos[None, :]  # [1, S]
        pq = q_pos[:, None]  # [Q, 1]
        causal = pk <= pq
        floor = (pk < self.sink) | ((pk > pq - self.local) & causal)
        nl_mask = causal & (~floor)  # [Q, S]

        # Normalized teacher non-local distribution for tail KL
        p_nl = torch.where(nl_mask[None, :, :], p_tail.float(), torch.zeros_like(p_tail, dtype=torch.float32))
        p_mass = p_nl.sum(dim=-1, keepdim=True)  # [G, Q, 1]
        valid_q = p_mass.squeeze(-1) > 1e-6  # [G, Q]
        p_nl_norm = torch.where(p_mass > 1e-6, p_nl / p_mass.clamp_min(1e-12), torch.zeros_like(p_nl))
        h_p = (p_nl_norm * torch.log(p_nl_norm.clamp_min(1e-12))).sum(dim=-1)  # [G, Q]

        pos_seg = pos[a:b]
        cu_seg = torch.tensor([0, seg_len], device=device, dtype=torch.int32)
        q_rel_idx = q_tail_idx - a

        with torch.no_grad():
            for st in self.students:
                xq_in = x_q_by_shift.get(st.input_shift, x_k)
                qp_all, kp_seg, wp_all = st.wrapper.project_layer(
                    j,
                    xq_in[a:b],
                    x_k[a:b],
                    pos_seg,
                    cu_seqlens=cu_seg,
                    pose_generator=None,
                )
                qp_s = qp_all[q_rel_idx]  # [Q, G, R, D]
                wp_s = wp_all[q_rel_idx]  # [Q, G, R]
                w_e = wp_s.permute(1, 2, 0).unsqueeze(-1).float()  # [G, R, Q, 1]
                act_s = st.cfg.activation
                h_mat = self.h_mats[int(st.cfg.key_dim)]

                for qm in self.quant_modes:
                    q_eval, k_eval, meta = prepare_qk_extended(
                        qp_s,
                        kp_seg,
                        qm,
                        h_mat=h_mat,
                    )
                    if k_eval.ndim == 3:
                        dots = torch.einsum("qgrd,kgd->grqk", q_eval, k_eval)
                    else:
                        dots = torch.einsum("qgrd,kd->grqk", q_eval, k_eval)
                    if act_s == "lse":
                        sc_raw = torch.logsumexp(dots * w_e, dim=1)
                    elif act_s == "relu":
                        sc_raw = (F.relu(dots) * w_e).sum(dim=1)
                    elif act_s == "max":
                        sc_raw = (dots * w_e).max(dim=1).values
                    else:  # mix_lse
                        sr = dots * w_e
                        sc_raw = 0.5 * sr.mean(dim=1) + 0.5 * torch.logsumexp(sr, dim=1)

                    # Exact tail non-local KL
                    sc_nl = sc_raw.masked_fill(~nl_mask[None], float("-inf"))
                    log_z = torch.logsumexp(sc_nl, dim=-1)  # [G, Q]
                    p_dot_s = (p_nl_norm * sc_raw.masked_fill(~nl_mask[None], 0.0)).sum(dim=-1)
                    row_kl = torch.where(valid_q, h_p + log_z - p_dot_s, torch.zeros_like(h_p))
                    kl_val = float(row_kl[valid_q].mean().item()) if bool(valid_q.any()) else 0.0

                    # Exact Mass@K (matching train_track1a_v2_balancing.py)
                    sc_sel = sc_raw.masked_fill(~causal[None], float("-inf")).masked_fill(floor[None], 1e4)
                    rec = self.batch_results.setdefault(
                        (st.name, qm),
                        {"kl_tail": [], "crest": [], "kurtosis": [], **{f"m{kb}": [] for kb in self.budgets}},
                    )
                    rec["kl_tail"].append(kl_val)
                    rec["crest"].append(float(meta.get("k_crest_factor", 0.0)))
                    rec["kurtosis"].append(float(meta.get("k_kurtosis", 0.0)))
                    pl_rec = self.batch_per_layer_bf16.setdefault(st.name, {}) if qm == "bf16" else None
                    for kb in self.budgets:
                        k_eff = min(kb, sc_sel.shape[-1])
                        chosen = torch.topk(sc_sel, k=k_eff, dim=-1).indices
                        mass = float(p_tail.gather(-1, chosen).sum(dim=-1).mean().item())
                        rec[f"m{kb}"].append(mass)
                        if pl_rec is not None:
                            pl_rec.setdefault(j, {})[f"m{kb}"] = mass

        return attn_out[None], None

    def run_batch(self, batch: Dict[str, object]) -> Tuple[Dict[Tuple[str, str], Dict[str, float]], Dict[str, Dict[int, Dict[str, float]]]]:
        device = next(self.model.parameters()).device
        input_ids = torch.as_tensor(batch["input_ids"], device=device, dtype=torch.long)
        cu_np = np.asarray(batch["cu_seqlens"], dtype=np.int64)
        pos_np = np.asarray(batch["position_ids"], dtype=np.int64)
        seg_lens = np.diff(cu_np)
        self.cu = torch.as_tensor(cu_np, device=device, dtype=torch.int32)
        self.max_seg = int(seg_lens.max())
        self.positions = torch.as_tensor(pos_np, device=device, dtype=torch.long)
        self.batch_results = {}
        self.batch_per_layer_bf16: Dict[str, Dict[int, Dict[str, float]]] = {}
        self.attn_inputs.clear()
        self.layer_residuals.clear()
        self.native_residuals.clear()

        seg_ids_np = np.repeat(np.arange(len(seg_lens), dtype=np.int64), seg_lens)
        seq_idx = torch.as_tensor(seg_ids_np, device=device, dtype=torch.int32)[None]
        old_impl = getattr(self.text.config, "_attn_implementation", "sdpa")
        self.text.config._attn_implementation = self.key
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
            self.text.config._attn_implementation = old_impl
        self.attn_inputs.clear()
        self.layer_residuals.clear()
        self.native_residuals.clear()

        out: Dict[Tuple[str, str], Dict[str, float]] = {}
        for key, lists in self.batch_results.items():
            out[key] = {k: (sum(v) / len(v) if v else 0.0) for k, v in lists.items()}
        return out, self.batch_per_layer_bf16


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, default=Path("/tmp/pdw/models/qwen3.8-27b"))
    ap.add_argument("--corpus-dir", type=Path, default=Path("/tmp/pdw/corpus_coding_long_v1"))
    ap.add_argument("--val-plans", default="val-swesmith-16384,val-swesmith-65536,val-swesmith-131072")
    ap.add_argument("--val-batches", type=int, default=8)
    ap.add_argument("--suite-dir", type=Path, required=True)
    ap.add_argument("--ckpt-filename", default="weights-final.pt")
    ap.add_argument("--quant-modes", default=",".join(DEFAULT_QUANT_MODES))
    ap.add_argument("--budgets", default="512,1024,2048,3072,4096,6144,8192")
    ap.add_argument("--only", default="")
    ap.add_argument("--out-json", type=Path, required=True)
    args = ap.parse_args()

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size > 1:
        dist.init_process_group(backend="nccl")
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")
    torch.backends.cuda.matmul.allow_tf32 = False

    t0 = time.time()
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

    ckpt_paths = sorted(args.suite_dir.glob(f"*/{args.ckpt_filename}"))
    if args.only.strip():
        want = {x.strip() for x in args.only.split(",") if x.strip()}
        ckpt_paths = [p for p in ckpt_paths if p.parent.name in want]
    if not ckpt_paths:
        raise FileNotFoundError(f"No */{args.ckpt_filename} found under {args.suite_dir}")
    students = [QuantEvalStudent(p.parent.name, p, num_attn, device) for p in ckpt_paths]
    quant_modes = [x.strip() for x in args.quant_modes.split(",") if x.strip()]
    budgets = tuple(int(x.strip()) for x in args.budgets.split(",") if x.strip())

    engine = SharedTeacherQuantEngine(model, att_layers, students, quant_modes, budgets=budgets)
    val_plans = [x.strip() for x in args.val_plans.split(",") if x.strip()]
    report: Dict[str, object] = {
        "suite_dir": str(args.suite_dir),
        "ckpt_filename": args.ckpt_filename,
        "val_batches": int(args.val_batches),
        "att_layers": att_layers,
        "budgets": list(budgets),
        "quant_modes": quant_modes,
        "students": {
            st.name: {
                "key_dim": int(st.cfg.key_dim),
                "rope_dim": int(st.cfg.rope_dim),
                "heads_per_group": int(st.cfg.heads_per_group),
                "activation": str(st.cfg.activation),
                "per_group_k": bool(st.cfg.per_group_k),
                "k_rms_norm": bool(st.cfg.k_rms_norm),
                "layer_share_stride": int(st.cfg.layer_share_stride),
                "input_shift": int(st.input_shift),
                "trained_k_quant_mode": str(st.trained_k_quant_mode),
                "bytes_per_tok": {
                    qm: bytes_per_token(
                        int(st.cfg.key_dim),
                        qm,
                        per_group_k=bool(st.cfg.per_group_k),
                        num_groups=int(st.cfg.num_groups),
                        layer_share_stride=int(st.cfg.layer_share_stride),
                    )
                    for qm in quant_modes
                },
            }
            for st in students
        },
        "val": {},
        "per_layer_bf16": {},
    }

    if rank == 0:
        print(
            f"[quant_pareto] Evaluating {len(students)} checkpoints x {len(quant_modes)} quant modes "
            f"x {len(budgets)} budgets across {val_plans} (val_batches={args.val_batches}) on {world_size}xH200",
            flush=True,
        )

    n_metrics = 4 + len(budgets)  # [kl_tail, crest, kurtosis, count, m_b0, m_b1, ...]
    for vp_name in val_plans:
        vds = PackedDataset(args.corpus_dir, args.corpus_dir / vp_name, include_metadata=False)
        nb = min(args.val_batches, len(vds))
        acc = torch.zeros((len(students), len(quant_modes), n_metrics), device=device, dtype=torch.float64)
        pl_acc = torch.zeros((len(students), num_attn, len(budgets) + 1), device=device, dtype=torch.float64)
        for bi in range(rank, nb, world_size):
            bres, pl_res = engine.run_batch(vds[bi])
            for si, st in enumerate(students):
                for qi, qm in enumerate(quant_modes):
                    m = bres.get((st.name, qm))
                    if m is not None:
                        acc[si, qi, 0] += m["kl_tail"]
                        acc[si, qi, 1] += m["crest"]
                        acc[si, qi, 2] += m["kurtosis"]
                        acc[si, qi, 3] += 1.0
                        for bi_k, kb in enumerate(budgets):
                            acc[si, qi, 4 + bi_k] += m[f"m{kb}"]
                pl_st = pl_res.get(st.name, {})
                for lj, ldict in pl_st.items():
                    pl_acc[si, lj, 0] += 1.0
                    for bi_k, kb in enumerate(budgets):
                        pl_acc[si, lj, 1 + bi_k] += ldict[f"m{kb}"]
            torch.cuda.empty_cache()

        if world_size > 1:
            dist.all_reduce(acc, op=dist.ReduceOp.SUM)
            dist.all_reduce(pl_acc, op=dist.ReduceOp.SUM)
        acc_cpu = acc.cpu().tolist()
        pl_cpu = pl_acc.cpu().tolist()
        vp_out: Dict[str, Dict[str, Dict[str, float]]] = {}
        pl_out: Dict[str, List[Dict[str, float]]] = {}
        for si, st in enumerate(students):
            st_out: Dict[str, Dict[str, float]] = {}
            for qi, qm in enumerate(quant_modes):
                cnt = max(acc_cpu[si][qi][3], 1.0)
                entry: Dict[str, float] = {
                    "bytes_per_tok": bytes_per_token(
                        int(st.cfg.key_dim),
                        qm,
                        per_group_k=bool(st.cfg.per_group_k),
                        num_groups=int(st.cfg.num_groups),
                        layer_share_stride=int(st.cfg.layer_share_stride),
                    ),
                    "kl_tail": round(acc_cpu[si][qi][0] / cnt, 5),
                    "k_crest": round(acc_cpu[si][qi][1] / cnt, 3),
                    "k_kurtosis": round(acc_cpu[si][qi][2] / cnt, 3),
                }
                for bi_k, kb in enumerate(budgets):
                    entry[f"m{kb}"] = round(acc_cpu[si][qi][4 + bi_k] / cnt, 5)
                st_out[qm] = entry
            vp_out[st.name] = st_out
            st_pl: List[Dict[str, float]] = []
            for lj, native_l in enumerate(att_layers):
                lcnt = max(pl_cpu[si][lj][0], 1.0)
                lentry: Dict[str, float] = {"layer_id": native_l}
                for bi_k, kb in enumerate(budgets):
                    lentry[f"m{kb}"] = round(pl_cpu[si][lj][1 + bi_k] / lcnt, 5)
                st_pl.append(lentry)
            pl_out[st.name] = st_pl
        report["val"][vp_name] = vp_out
        report["per_layer_bf16"][vp_name] = pl_out

        if rank == 0:
            print(f"\n=== QUANT PARETO ({vp_name}, n={nb}) ===", flush=True)
            for st in students:
                d = int(st.cfg.key_dim)
                row_s = []
                for qm in ("bf16", "int4_static_p995", "int4_had_static_p995", "int4_static_absmax", "int4_had_static_absmax", "int3_static_p995", "int3_had_static_p995"):
                    if qm in vp_out[st.name]:
                        r = vp_out[st.name][qm]
                        m_key = "m3072" if "m3072" in r else f"m{budgets[0]}"
                        row_s.append(f"{qm}:{r[m_key]*100:.2f}%/KL={r['kl_tail']:.3f}")
                print(f"  {st.name:18s} (D={d:3d}) | " + " | ".join(row_s), flush=True)

    if rank == 0:
        report["elapsed_sec"] = round(time.time() - t0, 2)
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, indent=2) + "\n")
        print(f"\n[quant_pareto] DONE in {report['elapsed_sec']}s -> {args.out_json}", flush=True)

    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
