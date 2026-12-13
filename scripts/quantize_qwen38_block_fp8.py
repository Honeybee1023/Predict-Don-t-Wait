#!/usr/bin/env python3
"""Offline Official-Spec 128x128 Block-Scaled FP8 Quantizer for Qwen3.8-27B.

Produces a SGLang 0.5.17 / vLLM / HuggingFace native `weight_block_size=[128, 128]`
dynamic-activation FP8 checkpoint matching the official `Qwen/Qwen3.5-27B-FP8` recipe:

- Quantizes all 2D language-model Linear projections with exact 128x128 block scales:
    * Full-attention: `self_attn.{q,k,v,o}_proj.weight`
    * Gated DeltaNet: `linear_attn.{in_proj_qkv,in_proj_z,out_proj}.weight`
    * MLP: `mlp.{gate,up,down}_proj.weight`
  saving `*.weight` (`float8_e4m3fn`) and `*.weight_scale_inv` (`float32`, `[N/128, K/128]`).
- Preserves precision-critical & small modules in BF16 (`modules_to_not_convert`):
    * `lm_head`, `model.language_model.embed_tokens`
    * All 48 GDN SSM decay/update/conv layers: `linear_attn.{conv1d,in_proj_a,in_proj_b,in_proj_ba}`
    * All vision encoder weights (`model.visual.*`)
    * All MTP draft weights (`mtp.*`) — keeps MTP accept length 100% lossless (optional `--quantize-mtp`)
    * All 1D norms, `A_log`, `dt_bias`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import time
from typing import Dict, List, Set

import torch
from safetensors import safe_open
from safetensors.torch import save_file

FP8_E4M3_MAX = 448.0
QUANT_SUFFIXES = (
    ".self_attn.q_proj.weight",
    ".self_attn.k_proj.weight",
    ".self_attn.v_proj.weight",
    ".self_attn.o_proj.weight",
    ".linear_attn.in_proj_qkv.weight",
    ".linear_attn.in_proj_z.weight",
    ".linear_attn.out_proj.weight",
    ".mlp.gate_proj.weight",
    ".mlp.up_proj.weight",
    ".mlp.down_proj.weight",
)


def should_quantize(name: str, shape: tuple[int, ...], quantize_mtp: bool, block_n: int, block_k: int) -> bool:
    if len(shape) != 2:
        return False
    if name.startswith("model.visual."):
        return False
    if name.startswith("mtp.") and not quantize_mtp:
        return False
    if not name.endswith(QUANT_SUFFIXES):
        return False
    n, k = shape
    if (n % block_n) != 0 or (k % block_k) != 0:
        return False
    return True


@torch.no_grad()
def quantize_block_fp8(
    w: torch.Tensor,
    block_n: int = 128,
    block_k: int = 128,
    device: torch.device | None = None,
) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Exact 128x128 block-wise E4M3 quantization; returns (w_fp8_cpu, scale_inv_f32_cpu, rel_rmse)."""
    n, k = w.shape
    assert n % block_n == 0 and k % block_k == 0, f"Shape {(n, k)} not divisible by {(block_n, block_k)}"
    w_dev = w.to(device=device, dtype=torch.float32) if device is not None else w.float()
    w_blk = w_dev.view(n // block_n, block_n, k // block_k, block_k)
    amax = w_blk.abs().amax(dim=(1, 3)).clamp(min=1e-12)
    scale_inv = (amax / FP8_E4M3_MAX).to(torch.float32)
    q_blk = (w_blk / scale_inv[:, None, :, None]).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX)
    w_fp8 = q_blk.to(torch.float8_e4m3fn).reshape(n, k)
    # Reconstruction error check
    deq = (w_fp8.to(torch.float32).view(n // block_n, block_n, k // block_k, block_k) * scale_inv[:, None, :, None]).reshape(n, k)
    rel_rmse = float((deq - w_dev).pow(2).mean().sqrt().item() / max(1e-12, w_dev.pow(2).mean().sqrt().item()))
    return w_fp8.cpu().contiguous(), scale_inv.cpu().contiguous(), rel_rmse


def build_modules_to_not_convert(all_keys: List[str], quantized_weight_names: Set[str]) -> List[str]:
    """Build exact HF/SGLang `modules_to_not_convert` list covering all non-quantized linear/conv/embed modules."""
    excluded: Set[str] = {
        "lm_head",
        "model.language_model.embed_tokens",
    }
    for k in all_keys:
        if k in quantized_weight_names:
            continue
        if k.endswith(".weight"):
            mod = k[: -len(".weight")]
            # Skip pure 1D norms/biases from the module list unless they are linear/conv/embed/mtp/visual
            if (
                mod.startswith("model.visual.")
                or mod.startswith("mtp.")
                or mod.endswith(".conv1d")
                or mod.endswith(".in_proj_a")
                or mod.endswith(".in_proj_b")
                or mod.endswith(".embed_tokens")
                or mod == "lm_head"
            ):
                excluded.add(mod)
            if mod.endswith(".in_proj_a"):
                # Also explicitly add SGLang's packed module prefix `in_proj_ba`
                excluded.add(mod[: -len(".in_proj_a")] + ".in_proj_ba")
    return sorted(excluded)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, required=True, help="Source BF16 model directory")
    ap.add_argument("--dst", type=Path, required=True, help="Destination 128x128 block-FP8 directory")
    ap.add_argument("--device", default="cuda:0", help="Torch device for fast block quantization (e.g. cuda:0 or cpu)")
    ap.add_argument("--block-size", type=int, default=128)
    ap.add_argument("--quantize-mtp", action="store_true", help="Also quantize mtp.layers.0 linear weights (default: keep BF16)")
    args = ap.parse_args()

    t0 = time.time()
    dev = torch.device(args.device if (args.device.startswith("cuda") and torch.cuda.is_available()) else "cpu")
    args.dst.mkdir(parents=True, exist_ok=True)

    # Copy tokenizer / metadata files (non-safetensors, non-index, non-config)
    for item in args.src.iterdir():
        if item.is_dir():
            continue
        if item.suffix == ".safetensors" or item.name in ("model.safetensors.index.json", "config.json"):
            continue
        shutil.copy2(item, args.dst / item.name)

    src_index = json.loads((args.src / "model.safetensors.index.json").read_text(encoding="utf-8"))
    weight_map: Dict[str, str] = src_index["weight_map"]
    all_keys = sorted(weight_map.keys())
    shards: Dict[str, List[str]] = {}
    for k, fn in weight_map.items():
        shards.setdefault(fn, []).append(k)

    new_weight_map: Dict[str, str] = {}
    quantized_names: Set[str] = set()
    total_size = 0
    rmses: List[float] = []

    print(
        f"[block_fp8] Quantizing {args.src} -> {args.dst} on {dev} "
        f"(block={args.block_size}x{args.block_size}, shards={len(shards)}, quantize_mtp={args.quantize_mtp})",
        flush=True,
    )

    for si, (fn, keys) in enumerate(sorted(shards.items()), start=1):
        out_tensors: Dict[str, torch.Tensor] = {}
        n_q_shard = 0
        with safe_open(args.src / fn, framework="pt", device="cpu") as f:
            for k in keys:
                t = f.get_tensor(k)
                if should_quantize(k, tuple(t.shape), args.quantize_mtp, args.block_size, args.block_size):
                    w_fp8, s_inv, rmse = quantize_block_fp8(t, args.block_size, args.block_size, device=dev)
                    s_name = k + "_scale_inv"
                    out_tensors[k] = w_fp8
                    out_tensors[s_name] = s_inv
                    new_weight_map[k] = fn
                    new_weight_map[s_name] = fn
                    quantized_names.add(k)
                    total_size += w_fp8.numel() * w_fp8.element_size() + s_inv.numel() * s_inv.element_size()
                    rmses.append(rmse)
                    n_q_shard += 1
                else:
                    out_tensors[k] = t
                    new_weight_map[k] = fn
                    total_size += t.numel() * t.element_size()
        save_file(out_tensors, str(args.dst / fn), metadata={"format": "pt"})
        print(
            f"  [{si:2d}/{len(shards)}] {fn}: {len(keys)} tensors ({n_q_shard} quantized to block-FP8) "
            f"elapsed={time.time() - t0:.1f}s",
            flush=True,
        )

    # Write model.safetensors.index.json
    new_index = {
        "metadata": {"total_size": total_size},
        "weight_map": new_weight_map,
    }
    (args.dst / "model.safetensors.index.json").write_text(
        json.dumps(new_index, indent=2) + "\n", encoding="utf-8"
    )

    # Write updated config.json with official HF/SGLang block-wise FP8 quantization_config
    cfg = json.loads((args.src / "config.json").read_text(encoding="utf-8"))
    modules_to_not_convert = build_modules_to_not_convert(all_keys, quantized_names)
    qcfg = {
        "quant_method": "fp8",
        "activation_scheme": "dynamic",
        "weight_per_tensor": False,
        "act_per_tensor": False,
        "weight_block_size": [args.block_size, args.block_size],
        "modules_to_not_convert": modules_to_not_convert,
    }
    cfg["quantization_config"] = qcfg
    if isinstance(cfg.get("text_config"), dict):
        cfg["text_config"]["quantization_config"] = qcfg
    (args.dst / "config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

    mean_rmse = sum(rmses) / max(1, len(rmses))
    max_rmse = max(rmses) if rmses else 0.0
    print(
        f"[block_fp8] DONE in {time.time() - t0:.1f}s: quantized={len(quantized_names)} matrices, "
        f"excluded={len(modules_to_not_convert)} modules, total_size={total_size / 1e9:.2f} GB, "
        f"rel_rmse mean={mean_rmse:.5f} max={max_rmse:.5f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
