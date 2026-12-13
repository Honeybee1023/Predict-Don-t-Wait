"""Clean, self-contained Muon + AdamW Hybrid Optimizer for 2D Indexer projections.

Applies Newton-Schulz orthogonalized Nesterov momentum (Muon) to 2D linear weight
matrices (`wq.weight`, `wk.weight`) with aspect-ratio RMS scaling `sqrt(max(1, out/in))`,
and standard AdamW to 1D / non-matrix parameters (`k_norm`, `q_norm`, `weights_proj`,
`rel_bias` tables, etc.).

Supports per-param-group dynamic `lr_scale` so cosine/warmup schedulers updating
`pg['lr']` work seamlessly across both Muon and AdamW parameter groups.
"""
from __future__ import annotations

from typing import Iterable, List, Optional, Tuple

import math
import torch
from torch import Tensor


@torch.no_grad()
def zeropower_via_newtonschulz5(g: Tensor, steps: int = 5, eps: float = 1e-7) -> Tensor:
    """Quintic Newton-Schulz iteration computing approximate polar factor U V^T of 2D matrix G."""
    assert g.ndim == 2
    a, b, c = (3.4445, -4.7750, 2.0315)
    x = g.bfloat16()
    transposed = x.shape[0] > x.shape[1]
    if transposed:
        x = x.t()
    x = x / (x.norm() + eps)
    for _ in range(steps):
        a_mat = x @ x.t()
        b_mat = b * a_mat + c * (a_mat @ a_mat)
        x = a * x + b_mat @ x
    if transposed:
        x = x.t()
    return x


class HybridMuonAdamW(torch.optim.Optimizer):
    """Muon for 2D projection matrices (`ndim == 2` and `min(shape) >= 32`), AdamW for the rest.

    When an external LR scheduler sets `group["lr"]` from `base_lr * factor`, each group
    carries its own `base_lr` (muon_lr for 2D matrix group, adamw_lr for 1D/aux group)
    so `set_lr_multiplier(mult)` cleanly scales both groups proportionally!
    """

    def __init__(
        self,
        params: Iterable[Tuple[str, torch.nn.Parameter]],
        *,
        muon_lr: float = 0.02,
        adamw_lr: float = 2e-3,
        muon_momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        betas: Tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
        muon_min_dim: int = 128,
    ) -> None:
        muon_params: List[torch.nn.Parameter] = []
        adam_params: List[torch.nn.Parameter] = []
        for name, p in params:
            if not p.requires_grad:
                continue
            # Apply Muon to core 2D bilinear projection matrices (wq, wk); keep small aux/1D params in AdamW
            if (
                p.ndim == 2
                and min(p.shape) >= muon_min_dim
                and "weights_proj" not in name
                and "rel_table" not in name
                and ".wr." not in name
                and not name.endswith(".wr")
            ):
                muon_params.append(p)
            else:
                adam_params.append(p)

        groups = []
        if muon_params:
            groups.append(
                dict(
                    params=muon_params,
                    use_muon=True,
                    lr=float(muon_lr),
                    base_lr=float(muon_lr),
                    momentum=float(muon_momentum),
                    nesterov=bool(nesterov),
                    ns_steps=int(ns_steps),
                    weight_decay=float(weight_decay),
                )
            )
        if adam_params:
            groups.append(
                dict(
                    params=adam_params,
                    use_muon=False,
                    lr=float(adamw_lr),
                    base_lr=float(adamw_lr),
                    betas=tuple(betas),
                    eps=float(eps),
                    weight_decay=float(weight_decay),
                )
            )
        super().__init__(groups, defaults={})

    def set_lr_multiplier(self, mult: float) -> None:
        for group in self.param_groups:
            group["lr"] = float(group["base_lr"]) * float(mult)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = float(group["lr"])
            wd = float(group["weight_decay"])
            if group["use_muon"]:
                mom = float(group["momentum"])
                nesterov = bool(group["nesterov"])
                ns_steps = int(group["ns_steps"])
                for p in group["params"]:
                    g = p.grad
                    if g is None:
                        continue
                    state = self.state[p]
                    if "momentum_buffer" not in state:
                        state["momentum_buffer"] = torch.zeros_like(g)
                    buf = state["momentum_buffer"]
                    buf.mul_(mom).add_(g)
                    upd = g.add(buf, alpha=mom) if nesterov else buf
                    ortho = zeropower_via_newtonschulz5(upd, steps=ns_steps)
                    # Moonlight / Kimi RMS-matched aspect ratio scaling: 0.2 * sqrt(max(out, in))
                    scale = 0.2 * math.sqrt(float(max(p.shape[0], p.shape[1])))
                    if wd != 0.0:
                        p.mul_(1.0 - lr * wd)
                    p.add_(ortho.to(p.dtype), alpha=-lr * scale)
            else:
                b1, b2 = group["betas"]
                eps = float(group["eps"])
                for p in group["params"]:
                    g = p.grad
                    if g is None:
                        continue
                    state = self.state[p]
                    if "step" not in state:
                        state["step"] = 0
                        state["exp_avg"] = torch.zeros_like(p, dtype=torch.float32)
                        state["exp_avg_sq"] = torch.zeros_like(p, dtype=torch.float32)
                    state["step"] += 1
                    t = state["step"]
                    gf = g.float()
                    m = state["exp_avg"]
                    v = state["exp_avg_sq"]
                    m.mul_(b1).add_(gf, alpha=1.0 - b1)
                    v.mul_(b2).addcmul_(gf, gf, value=1.0 - b2)
                    bc1 = 1.0 - b1 ** t
                    bc2 = 1.0 - b2 ** t
                    step_size = lr / bc1
                    denom = (v.sqrt() / math.sqrt(bc2)).add_(eps)
                    if wd != 0.0:
                        p.mul_(1.0 - lr * wd)
                    p.add_((m / denom).to(p.dtype), alpha=-step_size)
        return loss
