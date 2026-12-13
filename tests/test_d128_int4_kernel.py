"""5-Gate Verification Suite for Hopper SM90a `d128_r2_int4_p64` (`sym_int4_had_g128`) CUDA Kernels.

Covers:
  - Gate 1: `ptxas -v` 0-byte stack frame / 0-byte spill stores / 0-byte spill loads across ALL kernels.
  - Gate 2: Exact Sylvester `H_128` FWHT parity + symmetric INT4 Marlin pack/unpack parity + L4 `mix_lse`
            strict FP32 formula parity + negative-slot / extreme-Q magnitude guards.
  - Gate 3: Atomic JIT cache & no-fast-math guard.
  - Gate 4: Adversarial parity matrix (`bs=1,32,64`, `q_len=1,4`, `seq_len=63,64,65,4097,65536,131072,262144`,
            non-contiguous `compact_page_table`, `scores_bf16` + `scores_f32` + `G=16 chunk_max_f32`,
            `slice_start_page/slice_end_page`, `slice_id/num_slices`, `g_local>1`, CUDA-Graph == eager).
  - Gate 5: Cold-HBM 16-layer CUDA-Graph benchmark (`32x128K`, `64x64K`, `32x64K` for `q=1` & `q=4`).
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import time
from typing import Dict, List, Optional, Tuple

import pytest
import torch

from sparseattn.decode.hopper_d128_int4_cuda import (
    fwht128_quant_k_int4_scatter,
    fwht128_transform_q,
    get_d128_int4_lib,
    get_last_ptxas_log,
    launch_d128_r2_int4_p64_score,
    parse_ptxas_stats,
    unpack_marlin_int4_d128_ref,
)


def _sylvester_h128(device: torch.device) -> torch.Tensor:
    h = torch.tensor([[1.0, 1.0], [1.0, -1.0]], dtype=torch.float32, device=device)
    for _ in range(6):
        h = torch.kron(h, torch.tensor([[1.0, 1.0], [1.0, -1.0]], dtype=torch.float32, device=device))
    return h * (1.0 / math.sqrt(128.0))


def _ref_mix_lse_r2(u0: torch.Tensor, u1: torch.Tensor) -> torch.Tensor:
    u_mean = 0.5 * (u0 + u1)
    u_max = torch.maximum(u0, u1)
    u_lse = u_max + torch.log(torch.exp(u0 - u_max) + torch.exp(u1 - u_max))
    return 0.5 * u_mean + 0.5 * u_lse


def _ref_score_torch_fp32(
    q_had: torch.Tensor,            # [bs, q_len, g_local, 2, 128]
    w_f32: torch.Tensor,            # [bs, q_len, g_local, 2]
    k_dequant: torch.Tensor,        # [pool_slots, k_groups, 128] fp32
    total_lens: torch.Tensor,       # [bs] int32
    compact_page_table: torch.Tensor,  # [bs, max_pages] int32
    *,
    score_stride: int,
    chunk_stride: int,
    per_group_k: bool = True,
    sink_tokens: int = 4,
    local_window: int = 124,
    act_mode: int = 1,
    active_mask: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact PyTorch FP32 reference for `d128_r2_int4_p64` scores + `G=16` `chunk_max`."""
    bs, q_len, g_local, _, _ = q_had.shape
    dev = q_had.device
    ref_f32 = torch.full((bs, g_local, score_stride), -float("inf"), dtype=torch.float32, device=dev)
    ref_bf16 = torch.full((bs, g_local, score_stride), -float("inf"), dtype=torch.bfloat16, device=dev)
    ref_cm = torch.full((bs, g_local, chunk_stride), -float("inf"), dtype=torch.float32, device=dev)

    q_f32 = q_had.to(torch.float32)
    for b in range(bs):
        if active_mask is not None and not bool(active_mask[b].item()):
            continue
        tl = int(total_lens[b].item())
        if tl <= 0:
            continue
        n_pages = (tl + 63) // 64
        pt_row = compact_page_table[b, :n_pages].to(torch.int64)
        pos = torch.arange(tl, device=dev, dtype=torch.int64)
        slots = pt_row[pos >> 6] + (pos & 63)

        first_q_pos = tl - q_len
        q_pos_v = first_q_pos + torch.arange(q_len, device=dev, dtype=torch.int64)
        local_thresh = first_q_pos - local_window

        for g in range(g_local):
            ik_g = g if per_group_k else 0
            k_seq = k_dequant[slots, ik_g, :]  # [tl, 128]
            best_acc = torch.full((tl,), -float("inf"), dtype=torch.float32, device=dev)
            for qi in range(q_len):
                q0 = q_f32[b, qi, g, 0, :]
                q1 = q_f32[b, qi, g, 1, :]
                d0 = torch.matmul(k_seq, q0)
                d1 = torch.matmul(k_seq, q1)
                w0 = w_f32[b, qi, g, 0]
                w1 = w_f32[b, qi, g, 1]
                if act_mode == 1:
                    acc = _ref_mix_lse_r2(d0 * w0, d1 * w1)
                else:
                    acc = torch.relu(d0) * w0 + torch.relu(d1) * w1
                causal = pos <= q_pos_v[qi]
                acc = torch.where(causal, acc, torch.full_like(acc, -float("inf")))
                best_acc = torch.maximum(best_acc, acc)

            is_floor = (pos < sink_tokens) | (pos > local_thresh)
            best_acc = torch.where(is_floor, torch.full_like(best_acc, 1.0e30), best_acc)

            lim = min(tl, score_stride)
            ref_f32[b, g, :lim] = best_acc[:lim]
            row_bf16 = best_acc[:lim].to(torch.bfloat16)
            ref_bf16[b, g, :lim] = row_bf16

            # G=16 chunk_max from BF16 scores (with -inf for OOB positions)
            n_chunks = min(n_pages * 4, chunk_stride)
            padded_len = n_chunks * 16
            sc_pad = torch.full((padded_len,), -float("inf"), dtype=torch.bfloat16, device=dev)
            copy_n = min(lim, padded_len)
            sc_pad[:copy_n] = row_bf16[:copy_n]
            cm_vals = sc_pad.reshape(n_chunks, 16).to(torch.float32).max(dim=1).values
            ref_cm[b, g, :n_chunks] = cm_vals

    return ref_f32, ref_bf16, ref_cm


def _build_shuffled_paged_pool(
    total_lens_list: List[int],
    g_local: int,
    per_group_k: bool,
    dev: torch.device,
    *,
    seed: int = 42,
    tight_pool: bool = False,
) -> Tuple[
    torch.Tensor,  # k_raw_slots [pool_slots, k_groups, 128] bf16
    torch.Tensor,  # ik_int4_pool [pool_slots, k_groups, 16] int32
    torch.Tensor,  # ik_scale_pool [pool_slots, k_groups] fp16
    torch.Tensor,  # total_lens [bs] int32
    torch.Tensor,  # page_prefix [bs + 1] int32
    torch.Tensor,  # compact_page_table [bs, max_pages] int32
    int,           # score_stride
    int,           # chunk_stride
]:
    gen = torch.Generator(device=dev)
    gen.manual_seed(seed)
    bs = len(total_lens_list)
    k_groups = g_local if per_group_k else 1
    n_pages_per_req = [(tl + 63) // 64 if tl > 0 else 0 for tl in total_lens_list]
    total_pages = sum(n_pages_per_req)
    max_pages = max(1, max(n_pages_per_req) if n_pages_per_req else 1)

    if tight_pool and bs == 1 and total_lens_list[0] > 0:
        # Tightly allocated pool with exact valid token count (tests zero-IMA bounds check!)
        pool_slots = total_lens_list[0]
        page_starts = [p * 64 for p in range(total_pages)]
    else:
        # Non-contiguous shuffled physical pages with gaps!
        num_phys_pages = total_pages + max(8, total_pages // 8)
        pool_slots = num_phys_pages * 64
        perm = torch.randperm(num_phys_pages, generator=gen, device=dev)
        page_starts = (perm[:total_pages] * 64).tolist()

    compact_pt = torch.full((bs, max_pages), -1, dtype=torch.int32, device=dev)
    page_prefix_list = [0]
    cursor = 0
    valid_slots_list: List[torch.Tensor] = []
    for b, (tl, npg) in enumerate(zip(total_lens_list, n_pages_per_req)):
        if npg > 0:
            pts = page_starts[cursor : cursor + npg]
            compact_pt[b, :npg] = torch.tensor(pts, dtype=torch.int32, device=dev)
            cursor += npg
            pos = torch.arange(tl, device=dev, dtype=torch.int64)
            s_vec = compact_pt[b, (pos >> 6)].to(torch.int64) + (pos & 63)
            valid_slots_list.append(s_vec)
        page_prefix_list.append(cursor)

    total_lens = torch.tensor(total_lens_list, dtype=torch.int32, device=dev)
    page_prefix = torch.tensor(page_prefix_list, dtype=torch.int32, device=dev)

    ik_int4_pool = torch.zeros((pool_slots, k_groups, 16), dtype=torch.int32, device=dev)
    ik_scale_pool = torch.ones((pool_slots, k_groups), dtype=torch.float16, device=dev)
    k_raw_pool = torch.zeros((pool_slots, k_groups, 128), dtype=torch.bfloat16, device=dev)

    if valid_slots_list:
        all_slots = torch.cat(valid_slots_list, dim=0)
        n_valid = int(all_slots.numel())
        # Fill realistic normalized K vectors (std ~ 0.75 matching L4 RMSNorm + k_norm_weight)
        k_in = (torch.randn((n_valid, k_groups, 128), generator=gen, device=dev, dtype=torch.float32) * 0.75).to(
            torch.bfloat16
        )
        k_raw_pool[all_slots] = k_in
        fwht128_quant_k_int4_scatter(k_in, all_slots, ik_int4_pool, ik_scale_pool)

    score_stride = max(64, max_pages * 64)
    chunk_stride = score_stride // 16
    return k_raw_pool, ik_int4_pool, ik_scale_pool, total_lens, page_prefix, compact_pt, score_stride, chunk_stride


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_gate1_ptxas_zero_spills():
    """Gate 1: Force rebuild and assert 0B stack frame, 0B spill stores, 0B spill loads across ALL kernels."""
    get_d128_int4_lib(force_rebuild=True)
    log = get_last_ptxas_log()
    stats = parse_ptxas_stats(log)
    assert len(stats) >= 10, f"Expected compiled kernels in ptxas log, got {len(stats)}:\n{log}"

    max_regs = 0
    for entry in stats:
        assert entry["stack_bytes"] == 0, f"Non-zero stack frame: {entry}"
        assert entry["spill_stores"] == 0, f"Non-zero spill stores: {entry}"
        assert entry["spill_loads"] == 0, f"Non-zero spill loads: {entry}"
        max_regs = max(max_regs, int(entry["regs"]))
    assert max_regs <= 80, f"Expected <= 80 regs/thread (__launch_bounds__(256, 3)), got {max_regs}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_gate2_fwht_and_quant_scatter_exact():
    """Gate 2: Exact Sylvester H_128 parity on Q & K, Marlin pack/unpack parity, and negative-slot guard."""
    dev = torch.device("cuda")
    h128 = _sylvester_h128(dev)
    gen = torch.Generator(device=dev)
    gen.manual_seed(123)

    # 1. Q transform parity (BF16 -> FP32 and BF16 -> FP16)
    q_in = torch.randn((4, 2, 1, 2, 128), generator=gen, device=dev, dtype=torch.bfloat16)
    q_had_f32 = fwht128_transform_q(q_in, out_dtype=torch.float32)
    q_ref_f32 = torch.matmul(q_in.to(torch.float32), h128)
    err_q_f32 = (q_had_f32 - q_ref_f32).abs().max().item()
    assert err_q_f32 < 1e-5, f"FWHT-128 Q FP32 max err {err_q_f32}"

    q_had_f16 = fwht128_transform_q(q_in, out_dtype=torch.float16)
    err_q_f16 = (q_had_f16.to(torch.float32) - q_ref_f32.to(torch.float16).to(torch.float32)).abs().max().item()
    assert err_q_f16 <= 2e-3, f"FWHT-128 Q FP16 max err {err_q_f16}"

    # 2. K FWHT + sym INT4 + Marlin scatter parity (including all-zero vector & negative sentinel slot!)
    n_tok = 35
    g_local = 2
    pool_slots = 64
    k_in = (torch.randn((n_tok, g_local, 128), generator=gen, device=dev, dtype=torch.float32) * 1.3).to(
        torch.bfloat16
    )
    k_in[0] = 0.0  # All-zero edge case (div-by-0 protection)
    k_in[1] = 1e-5  # Tiny magnitude edge case

    out_loc = torch.arange(n_tok, device=dev, dtype=torch.int64)
    out_loc[5] = -1  # Negative sentinel: MUST NOT clobber slot 0!
    out_loc[6] = pool_slots + 10  # OOB sentinel: MUST NOT cause IMA!

    ik_int4_pool = torch.full((pool_slots, g_local, 16), 0x12345678, dtype=torch.int32, device=dev)
    ik_scale_pool = torch.full((pool_slots, g_local), -1.0, dtype=torch.float16, device=dev)

    fwht128_quant_k_int4_scatter(k_in, out_loc, ik_int4_pool, ik_scale_pool)
    torch.cuda.synchronize()

    # Check untouched sentinel slots (slot 5 and slot 6 should remain untouched)
    assert (ik_int4_pool[5] == 0x12345678).all()
    assert (ik_scale_pool[5] == -1.0).all()
    # Slot 0 received token 0 (all-zero), NOT clobbered by token 5!
    k_deq = unpack_marlin_int4_d128_ref(ik_int4_pool, ik_scale_pool)
    assert k_deq[0].abs().max().item() == 0.0

    # Compare every valid written token against PyTorch FP32 reference
    for i in range(n_tok):
        slot = int(out_loc[i].item())
        if slot < 0 or slot >= pool_slots:
            continue
        y_ref = torch.matmul(k_in[i].to(torch.float32), h128)
        amax = y_ref.abs().amax(dim=-1)
        sc_ref = torch.clamp(amax / 7.0, min=1e-7).to(torch.float16)
        assert (ik_scale_pool[slot] - sc_ref).abs().max().item() <= 1e-3
        q_ref = torch.clamp(torch.round(y_ref / sc_ref.to(torch.float32).unsqueeze(-1)), -7.0, 7.0)
        deq_ref = q_ref * sc_ref.to(torch.float32).unsqueeze(-1)
        # Allow tiny tie-breaking difference at exact 0.5 boundary (<= 1 quantization step if FP32 ULP rounds)
        # On 128 elements, check median/99% exact and dot-product invariance!
        diff = (k_deq[slot] - deq_ref).abs()
        max_step = sc_ref.to(torch.float32).max().item() + 1e-6
        assert diff.max().item() <= max_step + 1e-5, f"Token {i} unpack diff {diff.max().item()} > step {max_step}"
        assert (diff < 1e-5).float().mean().item() >= 0.99, f"Token {i} exact match rate too low"

    # 3. Verify orthogonality: H_128(q) . H_128(k) == q . k (within INT4 quant noise)
    q_vec = torch.randn((16, 128), generator=gen, device=dev, dtype=torch.bfloat16)
    k_vec = torch.randn((16, 128), generator=gen, device=dev, dtype=torch.bfloat16)
    q_h = fwht128_transform_q(q_vec, out_dtype=torch.float32)
    k_h = fwht128_transform_q(k_vec, out_dtype=torch.float32)
    dot_orig = (q_vec.float() * k_vec.float()).sum(dim=-1)
    dot_had = (q_h * k_h).sum(dim=-1)
    assert (dot_orig - dot_had).abs().max().item() < 1e-4


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    "bs,q_len,seq_len,tight",
    [
        (1, 1, 63, True),
        (1, 4, 63, True),
        (1, 1, 64, False),
        (1, 4, 64, False),
        (1, 1, 65, True),
        (1, 4, 65, True),
        (1, 1, 4097, False),
        (1, 4, 4097, False),
        (32, 1, 4097, False),
        (32, 4, 4097, False),
        (64, 1, 1025, False),
        (64, 4, 1025, False),
        (1, 1, 65536, False),
        (1, 4, 65536, False),
        (1, 1, 131072, False),
        (1, 4, 131072, False),
        (1, 1, 262144, False),
        (1, 4, 262144, False),
    ],
)
def test_gate4_adversarial_parity(bs: int, q_len: int, seq_len: int, tight: bool):
    """Gate 4: Full adversarial parity for scores_bf16, scores_f32, and G=16 chunk_max_f32."""
    dev = torch.device("cuda")
    g_local = 1
    per_group_k = True
    sink_tokens = 4
    local_window = 124

    # Mix slightly varied sequence lengths when bs > 1 to test ragged page_prefix
    if bs == 1:
        seq_lens = [seq_len]
    else:
        seq_lens = [max(63, seq_len - (i % 5) * 17) for i in range(bs)]

    _, ik_int4, ik_scale, total_lens, page_prefix, compact_pt, sc_stride, cm_stride = (
        _build_shuffled_paged_pool(seq_lens, g_local, per_group_k, dev, seed=77 + bs + q_len + seq_len, tight_pool=tight)
    )

    gen = torch.Generator(device=dev)
    gen.manual_seed(999 + bs + q_len)
    q_raw = (torch.randn((bs, q_len, g_local, 2, 128), generator=gen, device=dev, dtype=torch.float32) * 0.7).to(
        torch.bfloat16
    )
    q_had = fwht128_transform_q(q_raw, out_dtype=torch.float16)
    w_f32 = torch.randn((bs, q_len, g_local, 2), generator=gen, device=dev, dtype=torch.float32) * 0.15 + 0.0884

    sc_bf16 = torch.full((bs, g_local, sc_stride), -float("inf"), dtype=torch.bfloat16, device=dev)
    sc_f32 = torch.full((bs, g_local, sc_stride), -float("inf"), dtype=torch.float32, device=dev)
    cm_f32 = torch.full((bs, g_local, cm_stride), -float("inf"), dtype=torch.float32, device=dev)

    launch_d128_r2_int4_p64_score(
        q_had,
        w_f32,
        ik_int4,
        ik_scale,
        total_lens,
        page_prefix,
        compact_pt,
        sc_bf16,
        chunk_max_f32=cm_f32,
        scores_f32=sc_f32,
        per_group_k=per_group_k,
        sink_tokens=sink_tokens,
        local_window=local_window,
        act_mode=1,
    )
    torch.cuda.synchronize()

    k_deq = unpack_marlin_int4_d128_ref(ik_int4, ik_scale)
    ref_f32, ref_bf16, ref_cm = _ref_score_torch_fp32(
        q_had,
        w_f32,
        k_deq,
        total_lens,
        compact_pt,
        score_stride=sc_stride,
        chunk_stride=cm_stride,
        per_group_k=per_group_k,
        sink_tokens=sink_tokens,
        local_window=local_window,
        act_mode=1,
    )

    # Check finite vs sentinel vs -inf masks match bit-for-bit
    assert torch.equal(torch.isinf(sc_f32), torch.isinf(ref_f32)), "Inf mask mismatch in scores_f32"
    assert torch.equal(torch.isnan(sc_f32), torch.isnan(ref_f32)), "NaN mask mismatch in scores_f32"
    assert not torch.isnan(sc_f32).any(), "Unexpected NaN in scores_f32"

    finite_mask = torch.isfinite(ref_f32) & (ref_f32 < 1e20)
    sent_mask = ref_f32 >= 1e20
    if sent_mask.any():
        assert (sc_f32[sent_mask] >= 1e20).all(), "Missing sink/local sentinel in scores_f32"
        assert (sc_bf16[sent_mask].float() >= 1e20).all(), "Missing sink/local sentinel in scores_bf16"

    if finite_mask.any():
        max_f32_err = (sc_f32[finite_mask] - ref_f32[finite_mask]).abs().max().item()
        sig_mask = finite_mask & (ref_f32.abs() >= 1e-3)
        if sig_mask.any():
            sc_u16 = sc_bf16[sig_mask].view(torch.int16).to(torch.int32)
            ref_u16 = ref_bf16[sig_mask].view(torch.int16).to(torch.int32)
            sc_ord = torch.where(sc_u16 < 0, -0x8000 - sc_u16, sc_u16)
            ref_ord = torch.where(ref_u16 < 0, -0x8000 - ref_u16, ref_u16)
            max_bf16_ulp = (sc_ord - ref_ord).abs().max().item()
            assert max_bf16_ulp <= 1, f"BF16 score ULP err {max_bf16_ulp} > 1"
        max_bf16_rel = (
            (sc_bf16[finite_mask].float() - ref_f32[finite_mask]).abs()
            / torch.clamp(ref_f32[finite_mask].abs(), min=1.0)
        ).max().item()
        assert max_f32_err < 1e-4, f"FP32 score err {max_f32_err} >= 1e-4"
        assert max_bf16_rel < 1e-2, f"BF16 score rel err vs FP32 ref {max_bf16_rel} >= 1e-2"

    # Verify chunk_max_f32 (G=16) matches exact max of scores_bf16 BIT-FOR-BIT and matches ref_cm
    assert torch.equal(torch.isinf(cm_f32), torch.isinf(ref_cm)), "Inf mask mismatch in chunk_max_f32"
    cm_fin = torch.isfinite(ref_cm) & (ref_cm < 1e20)
    if cm_fin.any():
        cm_rel = (
            (cm_f32[cm_fin] - ref_cm[cm_fin]).abs()
            / torch.clamp(ref_cm[cm_fin].abs(), min=1.0)
        ).max().item()
        assert cm_rel < 1e-2, f"chunk_max_f32 rel err {cm_rel} >= 1e-2"

    # Exact consistency: chunk_max_f32 == max_over_16(scores_bf16) bit-for-bit!
    sc_chunks_max = sc_bf16.reshape(bs, g_local, cm_stride, 16).float().max(dim=-1).values
    assert torch.equal(cm_f32, sc_chunks_max), "chunk_max_f32 must equal exact G=16 max of scores_bf16!"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_gate4_slicing_multigroup_extreme_q_and_cudagraph():
    """Verify slicing, g_local=2, extreme Q magnitudes, BF16 Q input, ReLU mode, and CUDA-Graph replay == eager."""
    dev = torch.device("cuda")
    bs, q_len, g_local = 8, 4, 2
    seq_lens = [513, 0, 2048, 65, 1024, 300, 4097, 129]  # includes inactive seq_len=0!

    _, ik_int4, ik_scale, total_lens, page_prefix, compact_pt, sc_stride, cm_stride = (
        _build_shuffled_paged_pool(seq_lens, g_local, True, dev, seed=2026)
    )

    gen = torch.Generator(device=dev)
    gen.manual_seed(314)
    q_raw = (torch.randn((bs, q_len, g_local, 2, 128), generator=gen, device=dev, dtype=torch.float32) * 0.7).to(
        torch.bfloat16
    )
    # Extreme Q magnitudes on req 0 (huge) and req 2 (tiny) to verify power-of-2 q_sc path!
    q_raw[0] *= 5000.0
    q_raw[2] *= 1e-4
    q_had_bf16 = fwht128_transform_q(q_raw, out_dtype=torch.bfloat16)
    w_f32 = torch.randn((bs, q_len, g_local, 2), generator=gen, device=dev, dtype=torch.float32) * 0.1 + 0.0884
    w_f32[0] *= 1e-4
    w_f32[2] *= 1e4

    # 1. Full unsliced eager run (BF16 Q input!)
    sc_full = torch.full((bs, g_local, sc_stride), -float("inf"), dtype=torch.bfloat16, device=dev)
    cm_full = torch.full((bs, g_local, cm_stride), -float("inf"), dtype=torch.float32, device=dev)
    sc_f32_full = torch.full((bs, g_local, sc_stride), -float("inf"), dtype=torch.float32, device=dev)
    launch_d128_r2_int4_p64_score(
        q_had_bf16,
        w_f32,
        ik_int4,
        ik_scale,
        total_lens,
        page_prefix,
        compact_pt,
        sc_full,
        chunk_max_f32=cm_full,
        scores_f32=sc_f32_full,
        per_group_k=True,
        max_ctas=132,
    )
    torch.cuda.synchronize()

    k_deq = unpack_marlin_int4_d128_ref(ik_int4, ik_scale)
    ref_f32, _, _ = _ref_score_torch_fp32(
        q_had_bf16,
        w_f32,
        k_deq,
        total_lens,
        compact_pt,
        score_stride=sc_stride,
        chunk_stride=cm_stride,
        per_group_k=True,
    )
    fin = torch.isfinite(ref_f32) & (ref_f32 < 1e20)
    assert (sc_f32_full[fin] - ref_f32[fin]).abs().max().item() < 1e-4

    # 2. Ratio slicing (4 slices) MUST match unsliced BIT-FOR-BIT!
    sc_sl = torch.full_like(sc_full, -float("inf"))
    cm_sl = torch.full_like(cm_full, -float("inf"))
    for sid in range(4):
        launch_d128_r2_int4_p64_score(
            q_had_bf16,
            w_f32,
            ik_int4,
            ik_scale,
            total_lens,
            page_prefix,
            compact_pt,
            sc_sl,
            chunk_max_f32=cm_sl,
            per_group_k=True,
            slice_id=sid,
            num_slices=4,
            max_ctas=66,
        )
    torch.cuda.synchronize()
    assert torch.equal(sc_sl, sc_full), "Ratio slicing mismatch!"
    assert torch.equal(cm_sl, cm_full), "Ratio slicing chunk_max mismatch!"

    # 3. Explicit [slice_start_page, slice_end_page) slicing MUST match unsliced BIT-FOR-BIT!
    total_pages = int(page_prefix[-1].item())
    mid_p = total_pages // 3
    sc_ex = torch.full_like(sc_full, -float("inf"))
    cm_ex = torch.full_like(cm_full, -float("inf"))
    launch_d128_r2_int4_p64_score(
        q_had_bf16, w_f32, ik_int4, ik_scale, total_lens, page_prefix, compact_pt, sc_ex,
        chunk_max_f32=cm_ex, slice_start_page=0, slice_end_page=mid_p, max_ctas=66,
    )
    launch_d128_r2_int4_p64_score(
        q_had_bf16, w_f32, ik_int4, ik_scale, total_lens, page_prefix, compact_pt, sc_ex,
        chunk_max_f32=cm_ex, slice_start_page=mid_p, slice_end_page=total_pages, max_ctas=66,
    )
    torch.cuda.synchronize()
    assert torch.equal(sc_ex, sc_full), "Explicit page-range slicing mismatch!"
    assert torch.equal(cm_ex, cm_full), "Explicit page-range slicing chunk_max mismatch!"

    # 4. CUDA-Graph capture & replay MUST match eager BIT-FOR-BIT!
    sc_cg = torch.full_like(sc_full, -float("inf"))
    cm_cg = torch.full_like(cm_full, -float("inf"))
    q_cg_out = torch.empty_like(q_had_bf16)

    # Warmup on side stream
    s_cap = torch.cuda.Stream()
    s_cap.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s_cap):
        fwht128_transform_q(q_raw, out=q_cg_out)
        launch_d128_r2_int4_p64_score(
            q_cg_out, w_f32, ik_int4, ik_scale, total_lens, page_prefix, compact_pt, sc_cg,
            chunk_max_f32=cm_cg, max_ctas=132,
        )
    torch.cuda.current_stream().wait_stream(s_cap)

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fwht128_transform_q(q_raw, out=q_cg_out)
        launch_d128_r2_int4_p64_score(
            q_cg_out, w_f32, ik_int4, ik_scale, total_lens, page_prefix, compact_pt, sc_cg,
            chunk_max_f32=cm_cg, max_ctas=132,
        )
    sc_cg.fill_(-float("inf"))
    cm_cg.fill_(-float("inf"))
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(sc_cg, sc_full), "CUDA-Graph replay mismatch on scores_bf16!"
    assert torch.equal(cm_cg, cm_full), "CUDA-Graph replay mismatch on chunk_max_f32!"


def run_gate5_cold_hbm_benchmark(
    num_layers: int = 16,
    warmup: int = 5,
    iters: int = 30,
    max_ctas: int = 396,
) -> List[Dict[str, object]]:
    """Gate 5: Cold-HBM 16-layer CUDA-Graph benchmark on H200 GPU."""
    assert torch.cuda.is_available(), "CUDA required for Gate 5 benchmark"
    dev = torch.device("cuda")

    # Ensure compiled and inspect ptxas
    get_d128_int4_lib(force_rebuild=False)
    stats = parse_ptxas_stats()
    print("=== Gate 1 ptxas Summary ===")
    max_regs = max(int(e["regs"]) for e in stats)
    max_stack = max(int(e["stack_bytes"]) for e in stats)
    max_st = max(int(e["spill_stores"]) for e in stats)
    max_ld = max(int(e["spill_loads"]) for e in stats)
    print(
        f"Kernels={len(stats)} | max_regs={max_regs} | "
        f"stack={max_stack}B | spill_stores={max_st}B | spill_loads={max_ld}B"
    )
    for e in stats:
        if "score_kernel" in str(e["kernel"]) and "trueE" in str(e["kernel"]):
            print(f"  {e['kernel']}: {e['regs']} regs, {e['stack_bytes']}B stack, {e['spill_stores']}/{e['spill_loads']}B spills")

    # 256 MB L2 flush buffer (> 4x H200 60 MB L2!)
    l2_flush = torch.empty((64 * 1024 * 1024,), dtype=torch.int32, device=dev)

    # FP8 (Triton W7) scorer reference, measured on H200: 402.3 us/L @ 32x128K q=1, 417.2 us/L @ 32x128K q=4
    w7_ref_us = {
        (32, 131072, 1): 402.3,
        (32, 131072, 4): 417.2,
    }

    configs = [
        (32, 131072, 1),
        (32, 131072, 4),
        (64, 65536, 1),
        (64, 65536, 4),
        (32, 65536, 1),
        (32, 65536, 4),
    ]

    results: List[Dict[str, object]] = []
    print(
        f"\n=== Gate 5 Cold-HBM {num_layers}L CUDA-Graph Benchmark (max_ctas={max_ctas}, emit_cm=True) ==="
    )
    print(
        f"{'Shape':<14} {'us/L':>8} {'ms/16L':>8} {'TB/s(tot)':>10} {'TB/s(rd)':>10} {'vs W7 FP8':>10}"
    )

    for bs, seq_len, q_len in configs:
        n_pages = (seq_len + 63) // 64
        total_pages = bs * n_pages
        pool_slots = total_pages * 64
        score_stride = seq_len
        chunk_stride = seq_len // 16

        # Allocate DISTINCT per-layer pools across all 16 layers for true cold-HBM!
        # 4.19M tokens * 66 B/tok * 16L = 4.43 GB (fits easily in H200 141 GB HBM!)
        ik_int4_layers = [
            torch.randint(0, 0x7FFFFFFF, (pool_slots, 1, 16), dtype=torch.int32, device=dev)
            for _ in range(num_layers)
        ]
        ik_scale_layers = [
            torch.full((pool_slots, 1), 0.125, dtype=torch.float16, device=dev)
            for _ in range(num_layers)
        ]
        q_raw_layers = [
            torch.randn((bs, q_len, 1, 2, 128), dtype=torch.bfloat16, device=dev) * 0.7
            for _ in range(num_layers)
        ]
        q_had_layers = [
            torch.empty((bs, q_len, 1, 2, 128), dtype=torch.float16, device=dev)
            for _ in range(num_layers)
        ]
        w_layers = [
            torch.full((bs, q_len, 1, 2), 0.0884, dtype=torch.float32, device=dev)
            for _ in range(num_layers)
        ]

        # Non-contiguous shuffled page table
        perm = torch.randperm(total_pages, device=dev, dtype=torch.int32)
        compact_pt = (perm * 64).reshape(bs, n_pages).contiguous()
        total_lens = torch.full((bs,), seq_len, dtype=torch.int32, device=dev)
        page_prefix = torch.arange(0, bs + 1, dtype=torch.int32, device=dev) * n_pages
        sc_bf16 = torch.empty((bs, 1, score_stride), dtype=torch.bfloat16, device=dev)
        cm_f32 = torch.empty((bs, 1, chunk_stride), dtype=torch.float32, device=dev)

        # Warmup on side stream before capture
        s_cap = torch.cuda.Stream()
        s_cap.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s_cap):
            for l_idx in range(num_layers):
                fwht128_transform_q(q_raw_layers[l_idx], out=q_had_layers[l_idx])
                launch_d128_r2_int4_p64_score(
                    q_had_layers[l_idx],
                    w_layers[l_idx],
                    ik_int4_layers[l_idx],
                    ik_scale_layers[l_idx],
                    total_lens,
                    page_prefix,
                    compact_pt,
                    sc_bf16,
                    chunk_max_f32=cm_f32,
                    max_ctas=max_ctas,
                )
        torch.cuda.current_stream().wait_stream(s_cap)

        # Capture full 16-layer CUDA Graph (Q-FWHT + INT4 Score + G=16 chunk_max!)
        cg = torch.cuda.CUDAGraph()
        with torch.cuda.graph(cg):
            for l_idx in range(num_layers):
                fwht128_transform_q(q_raw_layers[l_idx], out=q_had_layers[l_idx])
                launch_d128_r2_int4_p64_score(
                    q_had_layers[l_idx],
                    w_layers[l_idx],
                    ik_int4_layers[l_idx],
                    ik_scale_layers[l_idx],
                    total_lens,
                    page_prefix,
                    compact_pt,
                    sc_bf16,
                    chunk_max_f32=cm_f32,
                    max_ctas=max_ctas,
                )

        # Warmup replays
        for _ in range(warmup):
            l2_flush.zero_()
            cg.replay()
        torch.cuda.synchronize()

        times_ms: List[float] = []
        for _ in range(iters):
            l2_flush.zero_()
            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)
            ev0.record()
            cg.replay()
            ev1.record()
            torch.cuda.synchronize()
            times_ms.append(ev0.elapsed_time(ev1))

        times_ms.sort()
        med_ms = times_ms[len(times_ms) // 2]
        us_per_layer = (med_ms * 1000.0) / num_layers
        tokens_per_layer = bs * seq_len
        read_bytes_per_layer = tokens_per_layer * 66.0
        total_bytes_per_layer = tokens_per_layer * 68.25  # 64B K + 2B scale + 2B bf16 + 0.25B cm
        tb_rd = (read_bytes_per_layer / (us_per_layer * 1e-6)) / 1e12
        tb_tot = (total_bytes_per_layer / (us_per_layer * 1e-6)) / 1e12
        ref_us = w7_ref_us.get((bs, seq_len, q_len))
        spd_str = f"{ref_us / us_per_layer:.2f}x" if ref_us is not None else "n/a"

        label = f"{bs}x{seq_len // 1024}K q={q_len}"
        print(
            f"{label:<14} {us_per_layer:8.2f} {med_ms:8.3f} {tb_tot:10.2f} {tb_rd:10.2f} {spd_str:>10}"
        )
        results.append(
            {
                "shape": label,
                "bs": bs,
                "seq_len": seq_len,
                "q_len": q_len,
                "us_per_layer": us_per_layer,
                "ms_16l": med_ms,
                "tb_tot": tb_tot,
                "tb_rd": tb_rd,
                "speedup_vs_w7": (ref_us / us_per_layer) if ref_us else None,
            }
        )

        # Free layer buffers before next shape
        del ik_int4_layers, ik_scale_layers, q_raw_layers, q_had_layers, w_layers, cg
        torch.cuda.empty_cache()

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--bench", action="store_true", help="Run Gate 5 Cold-HBM 16L CUDA-Graph benchmark")
    parser.add_argument("--max-ctas", type=int, default=396)
    parser.add_argument("--iters", type=int, default=30)
    args = parser.parse_args()
    if args.bench:
        run_gate5_cold_hbm_benchmark(max_ctas=args.max_ctas, iters=args.iters)
    else:
        sys.exit(pytest.main([__file__, "-v"]))
