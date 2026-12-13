"""Fast 8-KV-group packed teacher probability stripe extractor (`sparseattn.research.teacher_tc`).

On CUDA + BF16, uses `sparseattn.dsa.packed_kernels.teacher_lse` plus a Tensor-Core
Triton kernel to materialize `[8, end - begin, end]` per-KV-group post-softmax
teacher probabilities without allocating `[32, N, N]`.
On CPU or non-BF16 inputs, falls back to exact PyTorch reference computation so
the full training loop can be unit-tested end-to-end on CPU.
"""

from __future__ import annotations

from typing import Tuple

import torch
from torch import Tensor

try:
    import triton as tr
    import triton.language as tl
    from sparseattn.dsa.packed_kernels import teacher_lse

    HAS_CUDA_TEACHER = True
except ImportError:  # pragma: no cover - CPU dev environment
    HAS_CUDA_TEACHER = False


if HAS_CUDA_TEACHER:

    @tr.jit(do_not_specialize=["BEGIN", "END", "K_START"])
    def _group_cache_kernel(
        TQ,
        TK,
        LSE,
        STARTS,
        P,
        N: tl.constexpr,
        BEGIN,
        END,
        K_START,
        M: tl.constexpr,
        B: tl.constexpr,
        D: tl.constexpr,
        R_GROUP: tl.constexpr,
    ):
        rr = tl.arange(0, M)
        rows = BEGIN + tl.program_id(0) * M + rr
        col_base = K_START + tl.program_id(1) * B
        cols = col_base + tl.arange(0, B)
        dd = tl.arange(0, D)
        group = tl.program_id(2)
        starts = tl.load(STARTS + rows, rows < END, N)
        p = tl.zeros((M, B), tl.float32)
        if (col_base < tl.minimum(BEGIN + (tl.program_id(0) + 1) * M, END)) & (
            col_base + B > tl.min(starts)
        ):
            folded = tl.arange(0, R_GROUP * M)
            qr = BEGIN + tl.program_id(0) * M + folded % M
            heads = group * R_GROUP + folded // M
            q = tl.load(TQ + heads[:, None] * N * D + qr[:, None] * D + dd[None, :], qr[:, None] < END, 0.0)
            k = tl.load(TK + group * N * D + cols[None, :] * D + dd[:, None], cols[None, :] < END, 0.0)
            lse = tl.load(LSE + heads * N + qr, qr < END, 0.0)
            logits = tl.dot(q, k, input_precision="tf32x3") * (D**-0.5)
            per_head = tl.exp(logits - lse[:, None])
            p = tl.sum(tl.reshape(per_head, (R_GROUP, M, B)), 0) / R_GROUP
        valid = (rows[:, None] < END) & (cols[None, :] < END) & (cols[None, :] <= rows[:, None]) & (
            cols[None, :] >= starts[:, None]
        )
        p = tl.where(valid, p, 0.0)
        s_len = END - K_START
        offset = (group * (END - BEGIN) + rows[:, None] - BEGIN).to(tl.int64) * s_len + (cols[None, :] - K_START)
        tl.store(P + offset, p, (rows[:, None] < END) & (cols[None, :] < END))


@torch.no_grad()
def prepare_teacher(tq: Tensor, tk: Tensor, starts: Tensor):
    """Prepare per-layer teacher handles for `tq [H, N, D]` and `tk [G, N, D]`."""
    tq_c = tq.contiguous()
    tk_c = tk[:, : tq_c.shape[1], :].contiguous()
    starts_c = starts.contiguous()
    use_fast = (
        HAS_CUDA_TEACHER
        and tq_c.is_cuda
        and tq_c.dtype == torch.bfloat16
        and tk_c.dtype == torch.bfloat16
        and tq_c.shape[0] == 32
        and tk_c.shape[0] == 8
        and tq_c.shape[2] == 128
    )
    if use_fast:
        return ("triton", tq_c, tk_c, teacher_lse(tq_c, tk_c, starts_c), starts_c)
    return ("reference", tq_c, tk_c, None, starts_c)


@torch.no_grad()
def teacher_stripe(
    prepared,
    begin: int,
    end: int,
    *,
    k_start: int = 0,
    need_mask: bool = True,
) -> Tuple[Tensor, Tensor | None]:
    """Compute `[G, end - begin, end - k_start]` group teacher probabilities and optional causal doc mask."""
    backend, tq, tk, lse, starts = prepared
    n = tq.shape[1]
    if not (0 <= k_start <= begin < end <= n):
        raise ValueError(f"Invalid stripe [{begin}, {end}) with k_start={k_start} for sequence length {n}")
    s_len = end - k_start

    if backend == "triton" and (begin % 32 == 0):
        out = torch.empty((8, end - begin, s_len), device=tq.device, dtype=torch.float32)
        _group_cache_kernel[(tr.cdiv(end - begin, 32), tr.cdiv(s_len, 64), 8)](
            tq,
            tk,
            lse,
            starts,
            out,
            n,
            begin,
            end,
            k_start,
            M=32,
            B=64,
            D=128,
            R_GROUP=4,
            num_warps=8,
            num_stages=1,
        )
        if not need_mask:
            return out, None
        rows = torch.arange(begin, end, device=tq.device, dtype=torch.long)
        cols = torch.arange(k_start, end, device=tq.device, dtype=torch.long)
        mask = (cols[None, :] <= rows[:, None]) & (cols[None, :] >= starts[begin:end, None])
        return out, mask

    rows = torch.arange(begin, end, device=tq.device, dtype=torch.long)
    cols = torch.arange(k_start, end, device=tq.device, dtype=torch.long)
    mask = (cols[None, :] <= rows[:, None]) & (cols[None, :] >= starts[begin:end, None])

    h, _, d = tq.shape
    g = tk.shape[0]
    r = h // g
    q_sub = tq[:, begin:end, :].reshape(g, r, end - begin, d).float()
    k_sub = tk[:, k_start:end, :].float()
    logits = torch.einsum("grqd,gsd->grqs", q_sub, k_sub) * (d**-0.5)
    logits = logits.masked_fill(~mask[None, None, :, :], -torch.inf)
    probs = logits.softmax(dim=-1).mean(dim=1)
    probs = torch.where(mask[None, :, :], probs, torch.zeros_like(probs))
    return probs, (mask if need_mask else None)
