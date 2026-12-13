"""Distillation objectives for Sparse Attention Indexers (`sparseattn.research.objectives`).

Supports both exact PyTorch FP32/FP64 reference execution and a fused Triton
forward/backward row kernel on CUDA:
1. `full_kl`: Full causal `KL(p || softmax(I))` per GQA group.
2. `nonlocal_kl`: Mass-weighted conditional KL on the non-local retrieval region
   `R_q = {s in same_doc : sink_tokens <= rel_s <= rel_q - local_window}`,
   paired with deterministic `(sink_tokens, local_window)` selection at inference.
3. `topm_nonlocal_kl`: Truncates teacher mass on `R_q` to its top-`M` keys while
   normalizing student `softmax` over all `s in R_q`, preventing long-context
   background tail dilution from lifting distractor logits.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
from torch import Tensor

OBJECTIVE_MODES = ("full_kl", "nonlocal_kl", "topm_nonlocal_kl")

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:  # pragma: no cover - CPU dev environment
    HAS_TRITON = False


if HAS_TRITON:

    @triton.jit(do_not_specialize=["N", "INV_DENOM"])
    def _masked_kl_kernel(
        S_ptr,
        P_ptr,
        M_ptr,
        Loss_ptr,
        Grad_ptr,
        N,
        INV_DENOM,
        Q_ROWS: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        row = tl.program_id(0)
        q_idx = row % Q_ROWS
        cols = tl.arange(0, BLOCK)
        in_bounds = cols < N
        mask = tl.load(M_ptr + q_idx * N + cols, mask=in_bounds, other=0).to(tl.int1)
        active = tl.sum(mask.to(tl.int32), axis=0)

        s = tl.load(S_ptr + row * N + cols, mask=in_bounds, other=0.0)
        p = tl.load(P_ptr + row * N + cols, mask=in_bounds, other=0.0)
        p = tl.where(mask, p, 0.0)
        mass = tl.sum(p, axis=0)

        # Guard rows with <2 active candidates so `peak = -inf` never forms NaN.
        has_work = (active >= 2) & (mass > 0.0)
        s_masked = tl.where(mask & has_work, s, -float("inf"))
        peak = tl.max(s_masked, axis=0)
        peak_safe = tl.where(has_work, peak, 0.0)
        exp_s = tl.where(mask & has_work, tl.exp(s_masked - peak_safe), 0.0)
        z = tl.sum(exp_s, axis=0)
        z_safe = tl.where(has_work & (z > 0.0), z, 1.0)
        logz = tl.log(z_safe)

        log_q = tl.where(mask & has_work, s - peak_safe - logz, 0.0)
        safe_mass = tl.maximum(mass, 1e-30)
        log_p_cond = tl.log(tl.maximum(p, 1e-30)) - tl.log(safe_mass)
        row_loss = tl.where(has_work, tl.sum(p * (log_p_cond - log_q), axis=0), 0.0)

        q_prob = exp_s / z_safe
        grad = tl.where(mask & has_work, (mass * q_prob - p) * INV_DENOM, 0.0)

        tl.store(Loss_ptr + row, row_loss * INV_DENOM)
        tl.store(Grad_ptr + row * N + cols, grad, mask=in_bounds)


class _FusedMaskedGroupKL(torch.autograd.Function):
    @staticmethod
    def forward(ctx, scores: Tensor, target_p: Tensor, mask: Tensor, inv_denom: float) -> Tensor:
        g, q, n = scores.shape
        scores_c = scores.contiguous()
        target_c = target_p.contiguous()
        mask_c = mask.contiguous()
        losses = torch.empty(g * q, dtype=torch.float32, device=scores.device)
        grad = torch.empty_like(scores_c)
        block = max(32, triton.next_power_of_2(n))
        _masked_kl_kernel[(g * q,)](
            scores_c,
            target_c,
            mask_c,
            losses,
            grad,
            n,
            float(inv_denom),
            Q_ROWS=q,
            BLOCK=block,
            num_warps=8 if block >= 1024 else 4,
            enable_fp_fusion=False,
        )
        ctx.save_for_backward(grad)
        return losses.sum()

    @staticmethod
    def backward(ctx, grad_output: Tensor):
        (grad,) = ctx.saved_tensors
        return grad * grad_output, None, None, None


def build_retrieval_mask(
    query_positions: Tensor,
    key_positions: Tensor,
    query_seg_ids: Optional[Tensor] = None,
    key_seg_ids: Optional[Tensor] = None,
    *,
    sink_tokens: int = 0,
    local_window: int = 0,
) -> Tensor:
    """Build `[Q, S]` boolean mask for either full causal `(0, 0)` or non-local region `R_q`.

    `query_positions` `[Q]` and `key_positions` `[S]` are segment-relative `0..L_seg-1`
    coordinates (standard packed convention). `query_seg_ids` / `key_seg_ids` isolate
    packed documents.
    """
    same_seg = (
        torch.ones((query_positions.numel(), key_positions.numel()), dtype=torch.bool, device=query_positions.device)
        if query_seg_ids is None or key_seg_ids is None
        else (query_seg_ids[:, None] == key_seg_ids[None, :])
    )
    causal = same_seg & (key_positions[None, :] <= query_positions[:, None])
    if sink_tokens <= 0 and local_window <= 0:
        return causal
    not_sink = key_positions[None, :] >= int(sink_tokens)
    not_local = key_positions[None, :] <= (query_positions[:, None] - int(local_window))
    return causal & not_sink & not_local


def _reference_masked_kl(
    scores: Tensor,
    target_p: Tensor,
    mask: Tensor,
    *,
    min_candidates: int,
    normalize_conditional: bool,
    sync_free: bool = False,
) -> Tensor:
    """Exact differentiable PyTorch implementation valid in FP32 and FP64."""
    g, q, _ = scores.shape
    counts = mask.sum(dim=-1)  # [Q]
    row_valid = counts >= min_candidates  # [Q]
    if not sync_free:
        active_queries = int(row_valid.sum().item())
        if active_queries == 0:
            return scores.sum() * 0.0

    # Replace masked entries cleanly without forming `0 * (-inf) = NaN` in backward.
    active_mask = mask & row_valid[:, None]  # [Q, S]
    active_mask_3d = active_mask[None, :, :].expand_as(scores)
    safe_scores = scores.masked_fill(~active_mask_3d, -torch.inf)
    # Rows with zero active entries get 0 before log_softmax to avoid all -inf NaNs.
    has_any = active_mask.any(dim=-1)  # [Q]
    safe_scores = torch.where(has_any[None, :, None], safe_scores, torch.zeros_like(scores))
    log_q = safe_scores.log_softmax(dim=-1)
    log_q = torch.where(active_mask_3d, log_q, torch.zeros_like(log_q))

    p_masked = torch.where(active_mask_3d, target_p, torch.zeros_like(target_p))
    mass = p_masked.sum(dim=-1, keepdim=True)
    if normalize_conditional:
        log_p = p_masked.clamp_min(1e-30).log() - mass.clamp_min(1e-30).log()
    else:
        log_p = p_masked.clamp_min(1e-30).log()
    terms = torch.where(active_mask_3d, p_masked * (log_p - log_q), torch.zeros_like(log_q))
    # Divide by G * max(q, 1) so query-striped accumulation `(loss_s * q_len / N)`
    # is algebraically identical to full-sequence evaluation for any stripe size.
    denom = float(g * max(q, 1))
    return terms.sum() / denom


def full_group_kl(
    scores: Tensor,
    teacher_p: Tensor,
    causal_mask: Tensor,
    *,
    use_triton: bool = True,
    sync_free: bool = False,
) -> Tensor:
    """Full-history causal KL matching legacy `group_fused_kl` semantics."""
    g, q, n = scores.shape
    if (
        use_triton
        and HAS_TRITON
        and scores.is_cuda
        and scores.dtype == torch.float32
        and teacher_p.dtype == torch.float32
        and n <= 65536
    ):
        return _FusedMaskedGroupKL.apply(scores, teacher_p, causal_mask, 1.0 / float(g * max(q, 1)))
    return _reference_masked_kl(
        scores,
        teacher_p,
        causal_mask,
        min_candidates=2,
        normalize_conditional=False,
        sync_free=sync_free,
    )


def nonlocal_group_kl(
    scores: Tensor,
    teacher_p: Tensor,
    retrieval_mask: Tensor,
    *,
    use_triton: bool = True,
    sync_free: bool = False,
) -> Tensor:
    """Mass-weighted conditional KL on non-local retrieval candidates `R_q` (`|R_q| >= 2`)."""
    g, q, n = scores.shape
    if not sync_free:
        active_queries = int((retrieval_mask.sum(dim=-1) >= 2).sum().item())
        if active_queries == 0:
            return scores.sum() * 0.0
    if (
        use_triton
        and HAS_TRITON
        and scores.is_cuda
        and scores.dtype == torch.float32
        and teacher_p.dtype == torch.float32
        and n <= 65536
    ):
        return _FusedMaskedGroupKL.apply(scores, teacher_p, retrieval_mask, 1.0 / float(g * max(q, 1)))
    return _reference_masked_kl(
        scores,
        teacher_p,
        retrieval_mask,
        min_candidates=2,
        normalize_conditional=True,
        sync_free=sync_free,
    )


def topm_nonlocal_group_kl(
    scores: Tensor,
    teacher_p: Tensor,
    retrieval_mask: Tensor,
    *,
    top_m: int = 1024,
    use_triton: bool = True,
    sync_free: bool = False,
) -> Tensor:
    """Budget-aligned Top-M truncated teacher KL over `R_q`.

    Teacher probabilities outside the top `M` entries inside `R_q` are zeroed,
    while student `softmax` remains normalized over ALL `s in R_q` so distractors
    are actively pushed down rather than ignored.
    """
    if top_m < 1:
        raise ValueError(f"top_m must be >= 1, got {top_m}")
    _, _, s = teacher_p.shape
    p_masked = teacher_p.masked_fill(~retrieval_mask[None, :, :], -1.0)
    if s > top_m:
        top_idx = p_masked.topk(min(top_m, s), dim=-1, sorted=False).indices
        keep = torch.zeros_like(teacher_p, dtype=torch.bool).scatter_(-1, top_idx, True)
        p_trunc = torch.where(keep & retrieval_mask[None, :, :], teacher_p, torch.zeros_like(teacher_p))
    else:
        p_trunc = torch.where(retrieval_mask[None, :, :], teacher_p, torch.zeros_like(teacher_p))
    return nonlocal_group_kl(scores, p_trunc, retrieval_mask, use_triton=use_triton, sync_free=sync_free)


def build_segment_pages(
    positions: Tensor,
    cu_seqlens: Optional[Tensor],
    page_size: int,
) -> Tuple[Tensor, Tensor, Tensor]:
    """Map packed tokens `[T]` into document-isolated pages of `page_size` tokens.

    Returns:
      - `token_page_id [T]`: page index `0 .. P_total - 1` for every token
      - `page_seg_id [P_total]`: segment index owning each page
      - `page_end_rel_pos [P_total]`: maximum segment-relative token position inside each page
        (used to enforce strict causality: query at `rel_q` only scores completed historical pages
        when `local_window >= page_size`, or masks incomplete tokens at attention time).
    """
    if page_size < 1:
        raise ValueError(f"page_size must be >= 1, got {page_size}")
    total = positions.numel()
    device = positions.device
    if cu_seqlens is None:
        zeros = torch.nonzero(positions == 0, as_tuple=False).flatten().tolist()
        if not zeros or zeros[0] != 0:
            zeros = [0] + zeros
        bounds = zeros + [total]
    else:
        bounds = [int(x) for x in cu_seqlens.detach().cpu().tolist()]

    token_page_list = []
    page_seg_list = []
    page_end_list = []
    offset = 0
    for seg_idx in range(len(bounds) - 1):
        a, b = bounds[seg_idx], bounds[seg_idx + 1]
        seg_len = b - a
        if seg_len <= 0:
            continue
        n_pages = (seg_len - 1) // page_size + 1
        for p in range(n_pages):
            span = min(page_size, seg_len - p * page_size)
            token_page_list.extend([offset + p] * span)
            page_seg_list.append(seg_idx)
            page_end_list.append(min((p + 1) * page_size - 1, seg_len - 1))
        offset += n_pages

    return (
        torch.tensor(token_page_list, dtype=torch.long, device=device),
        torch.tensor(page_seg_list, dtype=torch.long, device=device),
        torch.tensor(page_end_list, dtype=torch.long, device=device),
    )


def pool_teacher_to_pages(
    teacher_p: Tensor,
    token_page_id: Tensor,
    num_pages: int,
    token_valid_mask: Optional[Tensor] = None,
) -> Tensor:
    """Sum token-level teacher probabilities `[G, Q, S]` into page probabilities `[G, Q, P]`."""
    g, q, _ = teacher_p.shape
    src = teacher_p if token_valid_mask is None else torch.where(token_valid_mask[None], teacher_p, torch.zeros_like(teacher_p))
    out = torch.zeros((g, q, num_pages), dtype=teacher_p.dtype, device=teacher_p.device)
    idx = token_page_id[None, None, :].expand(g, q, -1)
    out.scatter_add_(-1, idx, src)
    return out


def compute_group_distillation_loss(
    scores: Tensor,
    teacher_p: Tensor,
    query_positions: Tensor,
    key_positions: Tensor,
    query_seg_ids: Optional[Tensor] = None,
    key_seg_ids: Optional[Tensor] = None,
    *,
    objective_mode: str = "nonlocal_kl",
    sink_tokens: int = 4,
    local_window: int = 124,
    top_m: int = 1024,
    use_triton: bool = True,
    sync_free: bool = False,
    return_diagnostics: bool = True,
) -> Tuple[Tensor, Dict[str, float]]:
    """Unified loss dispatcher returning `(loss, diagnostics)`."""
    if objective_mode not in OBJECTIVE_MODES:
        raise ValueError(f"Unsupported objective_mode {objective_mode!r}; expected {OBJECTIVE_MODES}")

    if scores.shape[0] == 1 and teacher_p.shape[0] > 1:
        # Minimizing (1/G) sum_g KL(p_g || q_shared) is algebraically identical to KL(mean_g(p_g) || q_shared).
        teacher_p = teacher_p.mean(dim=0, keepdim=True)

    if objective_mode == "full_kl":
        mask = build_retrieval_mask(
            query_positions, key_positions, query_seg_ids, key_seg_ids, sink_tokens=0, local_window=0
        )
        loss = full_group_kl(scores, teacher_p, mask, use_triton=use_triton, sync_free=sync_free)
    else:
        mask = build_retrieval_mask(
            query_positions,
            key_positions,
            query_seg_ids,
            key_seg_ids,
            sink_tokens=sink_tokens,
            local_window=local_window,
        )
        if objective_mode == "nonlocal_kl":
            loss = nonlocal_group_kl(scores, teacher_p, mask, use_triton=use_triton, sync_free=sync_free)
        else:
            loss = topm_nonlocal_group_kl(
                scores, teacher_p, mask, top_m=top_m, use_triton=use_triton, sync_free=sync_free
            )

    if not return_diagnostics:
        return loss, {}

    with torch.no_grad():
        active_rows = mask.sum(dim=-1) >= (1 if objective_mode == "full_kl" else 2)
        nonlocal_mass = (
            float((teacher_p * mask[None]).sum(dim=-1)[:, active_rows].mean().item())
            if bool(active_rows.any())
            else 0.0
        )
        diag = {
            "active_query_fraction": float(active_rows.float().mean().item()),
            "target_region_mass_mean": nonlocal_mass,
        }
    return loss, diag
