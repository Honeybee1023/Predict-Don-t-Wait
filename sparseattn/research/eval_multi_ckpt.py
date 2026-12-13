"""Evaluate multiple Indexer checkpoints in ONE shared frozen Teacher forward pass.

Supports fast exact full-sequence KL via `fused_group_kl` (16K / 64K / 128K) plus
exact teacher-mass recall (`k512 / k1024 / k2048`) on the longest segment's tail
queries (matching `PackedAblationEngine._measure_captured_mass`).
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch import Tensor
from transformers import AutoConfig, AutoModelForCausalLM
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from .ablation_trainer import compute_layer_striped_loss
from .indexer_v2 import IndexerV2Config, LayerSharedIndexerStack
from sparseattn.training_data.batches import PackedDataset


@dataclass
class LoadedStudent:
    name: str
    path: Path
    stack: LayerSharedIndexerStack
    layer_losses: List[List[float]]
    masses: Dict[int, List[float]]
    deep_masses: Dict[int, List[float]]
    fp8_k_masses: Dict[int, List[float]]
    fp8_k_deep_masses: Dict[int, List[float]]
    fp8_qk_masses: Dict[int, List[float]]
    fp8_qk_deep_masses: Dict[int, List[float]]


def _quantize_fp8_e4m3(x: Tensor) -> Tensor:
    """Per-vector (last-dim) symmetric dynamic FP8 E4M3 fake quantization."""
    xf = x.float()
    amax = xf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
    scale = amax / 448.0
    q = (xf / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return (q.float() * scale).to(x.dtype)


def _load_student(name: str, path: Path, num_layers: int, device: torch.device) -> LoadedStudent:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    cfg = IndexerV2Config(**ckpt["indexer_cfg"])
    stack = LayerSharedIndexerStack(num_layers=num_layers, cfg=cfg)
    sd = ckpt["stack"] if "stack" in ckpt else ckpt["state_dict"]
    stack.load_state_dict(sd, strict=True)
    stack.to(device=device).eval()
    return LoadedStudent(
        name=name,
        path=path,
        stack=stack,
        layer_losses=[[] for _ in range(num_layers)],
        masses={},
        deep_masses={},
        fp8_k_masses={},
        fp8_k_deep_masses={},
        fp8_qk_masses={},
        fp8_qk_deep_masses={},
    )


@torch.no_grad()
def _exact_teacher_probs_for_queries(
    q: Tensor,  # [H_q, N, D]
    k: Tensor,  # [G, N, D]
    q_indices: Tensor,  # [Q_probe] absolute indices within [a, b)
    a: int,
    b: int,
    scale: float,
) -> Tensor:
    """Return `[G, Q_probe, seg_len]` FP32 group-mean teacher causal probabilities."""
    hq, _, d = q.shape
    g = k.shape[0]
    hg = hq // g
    seg_len = b - a
    q_sel = q[:, q_indices, :].float().view(g, hg, -1, d)  # [G, HG, Q, D]
    k_seg = k[:, a:b, :].float()  # [G, S, D]
    logits = torch.einsum("ghqd,gsd->ghqs", q_sel, k_seg) * scale
    rel_q = (q_indices - a)[:, None]  # [Q, 1]
    rel_k = torch.arange(seg_len, device=q.device)[None, :]  # [1, S]
    logits = logits.masked_fill(rel_k > rel_q, float("-inf"))
    probs = logits.softmax(dim=-1).mean(dim=1)  # [G, Q, S]
    return probs


class MultiCheckpointEvaluator:
    def __init__(
        self,
        model,
        students: List[LoadedStudent],
        budgets: Tuple[int, ...] = (512, 1024, 2048),
        eval_fp8_keys: bool = False,
    ) -> None:
        self.model = model.eval().requires_grad_(False)
        self.students = students
        self.budgets = budgets
        self.eval_fp8_keys = bool(eval_fp8_keys)
        self.text = getattr(model.model, "language_model", model.model)
        self.text_config = self.text.config
        self.att_layers = [i for i, layer in enumerate(self.text.layers) if hasattr(layer, "self_attn")]
        self.att_index = {native: j for j, native in enumerate(self.att_layers)}
        self.num_layers = len(self.att_layers)
        self.hidden: Dict[int, Tensor] = {}
        self.key = f"multi_eval_{id(self)}"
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

    @torch.no_grad()
    def _attention(self, module, query: Tensor, key: Tensor, value: Tensor, attention_mask, **kwargs):
        assert self.cu is not None and self.positions is not None and self.starts is not None and self.seg_ids is not None
        q, k, v = query[0], key[0], value[0]
        layer_idx = self.att_index[module.layer_idx]
        attn_out, teacher_lse = self._dense_attn(q, k, v, module.scaling)
        x_in = self.hidden.pop(layer_idx)

        bounds = self.cu.detach().cpu().tolist()
        seg_idx = max(range(len(bounds) - 1), key=lambda i: bounds[i + 1] - bounds[i])
        a, b = bounds[seg_idx], bounds[seg_idx + 1]
        seg_len = b - a

        # Tail 64 queries (identical to ablation_trainer._measure_captured_mass)
        q_tail_start = max(a, b - min(64, seg_len))
        q_tail_idx = torch.arange(q_tail_start, b, device=q.device, dtype=torch.long)
        p_tail = _exact_teacher_probs_for_queries(q, k, q_tail_idx, a, b, module.scaling) if seg_len >= 4 else None

        # Uniform 64 deep queries with relative pos >= seg_len // 2 (specifically probes 32K..64K on 64K packs)
        p_deep = None
        q_deep_idx = None
        if seg_len >= 8192:
            deep_lo = a + seg_len // 2
            q_deep_idx = torch.linspace(deep_lo, b - 1, 64, device=q.device).long().unique()
            p_deep = _exact_teacher_probs_for_queries(q, k, q_deep_idx, a, b, module.scaling)

        g = k.shape[0]
        key_pos = self.positions[a:b]

        for st in self.students:
            idx_mod = st.stack.for_layer(layer_idx)
            layer_loss, _, _ = compute_layer_striped_loss(
                idx_mod,
                x_in,
                self.positions,
                self.cu,
                self.starts,
                self.seg_ids,
                None,
                objective_mode="nonlocal_kl",
                backward=False,
                layer_weight=1.0 / float(self.num_layers),
                use_triton=True,
                trim_key_window=True,
                sync_per_stripe=True,
                starts_cpu=self.starts_cpu,
                positions_cpu=self.positions_cpu,
                return_loss_tensor=False,
                fused_teacher=(q, k, teacher_lse),
            )
            st.layer_losses[layer_idx].append(float(layer_loss))

            if p_tail is not None:
                iq, ik, iw = idx_mod.project_tokens(x_in[a:b], key_pos)
                r_all = idx_mod.project_bias_coeffs(x_in[a:b])
                rel_tail = q_tail_idx - a
                iq_p = iq[rel_tail]
                iw_p = iw[rel_tail]
                r_p = None if r_all is None else r_all[rel_tail]
                q_pos_p = self.positions[q_tail_idx]
                ik_fp8 = _quantize_fp8_e4m3(ik) if self.eval_fp8_keys else None
                iq_p_fp8 = _quantize_fp8_e4m3(iq_p) if self.eval_fp8_keys else None
                for k_bud in self.budgets:
                    chosen = idx_mod.select_positions(iq_p, ik, iw_p, q_pos_p, key_pos, k_bud, kv_heads=g, r=r_p)
                    mass = float(p_tail.gather(-1, chosen).sum(dim=-1).mean().item())
                    st.masses.setdefault(k_bud, []).append(mass)
                    if ik_fp8 is not None and iq_p_fp8 is not None:
                        ch_fk = idx_mod.select_positions(iq_p, ik_fp8, iw_p, q_pos_p, key_pos, k_bud, kv_heads=g, r=r_p)
                        st.fp8_k_masses.setdefault(k_bud, []).append(float(p_tail.gather(-1, ch_fk).sum(dim=-1).mean().item()))
                        ch_fqk = idx_mod.select_positions(iq_p_fp8, ik_fp8, iw_p, q_pos_p, key_pos, k_bud, kv_heads=g, r=r_p)
                        st.fp8_qk_masses.setdefault(k_bud, []).append(float(p_tail.gather(-1, ch_fqk).sum(dim=-1).mean().item()))

                if p_deep is not None and q_deep_idx is not None:
                    rel_deep = q_deep_idx - a
                    iq_d = iq[rel_deep]
                    iw_d = iw[rel_deep]
                    r_d = None if r_all is None else r_all[rel_deep]
                    q_pos_d = self.positions[q_deep_idx]
                    iq_d_fp8 = _quantize_fp8_e4m3(iq_d) if self.eval_fp8_keys else None
                    for k_bud in self.budgets:
                        chosen = idx_mod.select_positions(iq_d, ik, iw_d, q_pos_d, key_pos, k_bud, kv_heads=g, r=r_d)
                        mass = float(p_deep.gather(-1, chosen).sum(dim=-1).mean().item())
                        st.deep_masses.setdefault(k_bud, []).append(mass)
                        if ik_fp8 is not None and iq_d_fp8 is not None:
                            ch_fk = idx_mod.select_positions(iq_d, ik_fp8, iw_d, q_pos_d, key_pos, k_bud, kv_heads=g, r=r_d)
                            st.fp8_k_deep_masses.setdefault(k_bud, []).append(float(p_deep.gather(-1, ch_fk).sum(dim=-1).mean().item()))
                            ch_fqk = idx_mod.select_positions(iq_d_fp8, ik_fp8, iw_d, q_pos_d, key_pos, k_bud, kv_heads=g, r=r_d)
                            st.fp8_qk_deep_masses.setdefault(k_bud, []).append(float(p_deep.gather(-1, ch_fqk).sum(dim=-1).mean().item()))

        return attn_out[None], None

    @torch.no_grad()
    def run_batch(self, batch: Dict[str, object]) -> None:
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
        self.starts = torch.as_tensor(self.starts_cpu, device=device, dtype=torch.long)
        seg_ids_np = np.repeat(np.arange(len(seg_lens), dtype=np.int64), seg_lens)
        self.seg_ids = torch.as_tensor(seg_ids_np, device=device, dtype=torch.long)

        hybrid = len(self.att_layers) != len(self.text.layers)
        packed_kwargs = {}
        if hybrid:
            seq_idx = torch.as_tensor(seg_ids_np, device=device, dtype=torch.int32)[None]
            packed_kwargs = dict(seq_idx=seq_idx, cu_seq_lens_q=self.cu, cu_seq_lens_k=self.cu)
        else:
            packed_kwargs = dict(attention_mask={"full_attention": None})

        prev_impl = self.text_config._attn_implementation
        self.text_config._attn_implementation = self.key
        try:
            self.text(
                input_ids=input_ids[None],
                position_ids=self.positions[None],
                use_cache=False,
                **packed_kwargs,
            )
        finally:
            self.text_config._attn_implementation = prev_impl
            self.hidden.clear()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--corpus", type=Path, required=True)
    p.add_argument("--plan", type=Path, required=True)
    p.add_argument("--max-batches", type=int, default=6)
    p.add_argument("--ckpt", action="append", required=True, help="name=path")
    p.add_argument("--eval-fp8-keys", action="store_true", help="Also simulate FP8 E4M3 K and Q+K quantization recall")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()

    t0 = time.perf_counter()
    device = torch.device("cuda:0")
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
    text = getattr(model.model, "language_model", model.model)
    num_layers = sum(1 for layer in text.layers if hasattr(layer, "self_attn"))
    if num_layers != len(text.layers):
        from transformers.models.qwen3_5 import modeling_qwen3_5 as q35
        if q35.causal_conv1d_fn is None:
            from sparseattn.dsa.backbone import install_fla_conv
            install_fla_conv(model)

    students: List[LoadedStudent] = []
    for spec in args.ckpt:
        name, path_str = spec.split("=", 1)
        students.append(_load_student(name, Path(path_str), num_layers, device))
    print(f"Loaded {len(students)} checkpoints in {time.perf_counter() - t0:.1f}s", flush=True)

    dataset = PackedDataset(str(args.corpus), str(args.plan), include_metadata=False)
    evaluator = MultiCheckpointEvaluator(model, students, eval_fp8_keys=args.eval_fp8_keys)
    try:
        for bi, batch in enumerate(dataset.iterator()):
            if bi >= int(args.max_batches):
                break
            tb = time.perf_counter()
            evaluator.run_batch(batch)
            print(f"Batch {bi + 1}/{args.max_batches} (N={len(batch['input_ids'])}) done in {time.perf_counter() - tb:.1f}s", flush=True)
    finally:
        evaluator.close()

    results = {}
    print("\n=== SUMMARY ===", flush=True)
    for st in students:
        per_layer = [float(np.mean(xs)) for xs in st.layer_losses]
        row = {
            "val_loss": float(np.mean(per_layer)),
            "val_layer_kl_min": float(np.min(per_layer)),
            "val_layer_kl_max": float(np.max(per_layer)),
            "per_layer_kl": per_layer,
            "k512": float(np.mean(st.masses.get(512, [0.0]))),
            "k1024": float(np.mean(st.masses.get(1024, [0.0]))),
            "k2048": float(np.mean(st.masses.get(2048, [0.0]))),
            "deep_k512": float(np.mean(st.deep_masses.get(512, [0.0]))),
            "deep_k1024": float(np.mean(st.deep_masses.get(1024, [0.0]))),
            "deep_k2048": float(np.mean(st.deep_masses.get(2048, [0.0]))),
            "cfg": st.stack.cfg.__dict__,
        }
        fp8_str = ""
        if args.eval_fp8_keys:
            row["fp8_k_k512"] = float(np.mean(st.fp8_k_masses.get(512, [0.0])))
            row["fp8_k_k1024"] = float(np.mean(st.fp8_k_masses.get(1024, [0.0])))
            row["fp8_k_k2048"] = float(np.mean(st.fp8_k_masses.get(2048, [0.0])))
            row["fp8_k_deep_k2048"] = float(np.mean(st.fp8_k_deep_masses.get(2048, [0.0])))
            row["fp8_qk_k2048"] = float(np.mean(st.fp8_qk_masses.get(2048, [0.0])))
            row["fp8_qk_deep_k2048"] = float(np.mean(st.fp8_qk_deep_masses.get(2048, [0.0])))
            fp8_str = (
                f" | FP8-K={row['fp8_k_k2048']*100:.2f}%/deep={row['fp8_k_deep_k2048']*100:.2f}%"
                f" FP8-QK={row['fp8_qk_k2048']*100:.2f}%/deep={row['fp8_qk_deep_k2048']*100:.2f}%"
            )
        results[st.name] = row
        print(
            f"{st.name:32s} | KL={row['val_loss']:.4f} (maxL={row['val_layer_kl_max']:.4f}) | "
            f"tail k512={row['k512']*100:.2f}% k1024={row['k1024']*100:.2f}% k2048={row['k2048']*100:.2f}% | "
            f"deep k2048={row['deep_k2048']*100:.2f}%{fp8_str}",
            flush=True,
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2) + "\n")
    print(f"Wrote {args.output} (total {time.perf_counter() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
