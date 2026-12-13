"""CPU unit tests for scripts/eval_int4_and_subpage_topk.py.

Covers:
  1. INT4 quantization (per-token absmax, global/static p99.5/p99.9/absmax, FP8, BF16, B/tok).
  2. Hadamard orthogonal rotation invariance (`dot(Q@H, K@H) == dot(Q, K)`), offline fused-weight
     invariance (`W' = (I x H) W`), and key-outlier crest-factor / INT4 MSE reduction.
  3. Zero-retrain Subpage-8/16/32 & Page-64 max/mean/top2mean selection:
     - Always returns exact `k=2048` unique valid causal indices on aligned AND unaligned `q_pos`.
     - Always preserves 100% of `sink=4` and `local=124` floor tokens.
     - Distinguishes max vs mean vs top-2-mean chunk semantics accurately.
  4. Temporal threshold `tau_prev` survivor counting, gap filtering, margin monotonicity,
     and proof that `survivors >= k` guarantees bit-exact top-k with zero fallback.
  5. End-to-end `--smoke` CLI execution producing valid JSON + Markdown tables.
  6. PyTorch parity + Track-1A-v2 / Small-D / Recipe-Lab checkpoint & `.pt` eval-cache
     round-trip tests (executed when PyTorch is available).
"""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path
import random
import sys
from typing import List

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT_PATH = REPO_ROOT / "scripts" / "eval_int4_and_subpage_topk.py"


def _load_eval_module():
    spec = importlib.util.spec_from_file_location("eval_int4_and_subpage_topk", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


EV = _load_eval_module()


# ==============================================================================
# 1. INT4, FP8, BF16 Quantization & Bytes/Token Accounting
# ==============================================================================


def test_bytes_per_token_accounting() -> None:
    assert EV.bytes_per_token(32, "bf16") == 64.0
    assert EV.bytes_per_token(32, "fp8_k") == 32.0
    assert EV.bytes_per_token(32, "fp8_qk") == 32.0
    assert EV.bytes_per_token(32, "int4_pertok") == 18.0
    assert EV.bytes_per_token(32, "int4_static_p995") == 16.0
    assert EV.bytes_per_token(32, "int4_static_p999") == 16.0
    assert EV.bytes_per_token(32, "int4_static_absmax") == 16.0
    assert EV.bytes_per_token(32, "int4_had_static_p999") == 16.0
    assert EV.bytes_per_token(16, "fp8_k") == 16.0
    assert EV.bytes_per_token(64, "int4_static_p999") == 32.0


def test_int4_pertok_bounds_scale_and_edge_cases() -> None:
    vec = [0.0, 3.5, -3.5, 1.0, -4.0, 0.25, -0.5, 2.0]
    deq, codes, scale = EV.quantize_int4_pertok_py(vec)
    assert math.isclose(scale, 4.0 / 7.0, rel_tol=1e-12)
    assert all(-8 <= c <= 7 for c in codes)
    # -4.0 / (4/7) = -7, +3.5 / (4/7) = 6.125 -> 6
    assert codes[4] == -7
    assert codes[1] == 6
    for d_v, c in zip(deq, codes):
        assert math.isclose(d_v, c * scale, rel_tol=1e-12)

    # Zero vector stays finite without division-by-zero
    deq0, codes0, scale0 = EV.quantize_int4_pertok_py([0.0] * 16)
    assert scale0 == 1e-8
    assert codes0 == [0] * 16
    assert deq0 == [0.0] * 16


def test_int4_static_calibration_and_clamping() -> None:
    rng = random.Random(7)
    vals = [rng.gauss(0.0, 1.0) for _ in range(2000)]
    vals[0] = 25.0  # extreme single outlier
    s_995 = EV.calibrate_static_int4_scale_py(vals, "p995")
    s_999 = EV.calibrate_static_int4_scale_py(vals, "p999")
    s_max = EV.calibrate_static_int4_scale_py(vals, "absmax")
    assert 0.0 < s_995 <= s_999 < s_max
    assert math.isclose(s_max, 25.0 / 7.0, rel_tol=1e-12)

    # Values far beyond [-8*s, +7*s] clamp cleanly to [-8, +7]
    deq, codes = EV.quantize_int4_static_py([-100.0, -8.0 * s_999, 0.0, 7.0 * s_999, 100.0], s_999)
    assert codes == [-8, -8, 0, 7, 7]
    assert math.isclose(deq[0], -8.0 * s_999, rel_tol=1e-12)
    assert math.isclose(deq[-1], 7.0 * s_999, rel_tol=1e-12)


# ==============================================================================
# 2. Hadamard Orthogonality, Dot-Product Invariance & Zero-Overhead Weight Fusion
# ==============================================================================


@pytest.mark.parametrize("d", [16, 32, 64])
def test_hadamard_orthogonality_and_dot_invariance(d: int) -> None:
    h = EV.build_hadamard_matrix_py(d)
    assert len(h) == d and len(h[0]) == d
    # Symmetry H == H^T and orthogonality H^T H == I
    for i in range(d):
        for j in range(d):
            assert math.isclose(h[i][j], h[j][i], abs_tol=1e-12)
            dot_ij = sum(h[k][i] * h[k][j] for k in range(d))
            expected = 1.0 if i == j else 0.0
            assert math.isclose(dot_ij, expected, abs_tol=1e-11)

    # Exact dot-product invariance: dot(Q @ H, K @ H) == dot(Q, K)
    rng = random.Random(100 + d)
    for _ in range(10):
        q = [rng.gauss(0.0, 1.5) for _ in range(d)]
        k = [rng.gauss(0.0, 1.5) for _ in range(d)]
        raw_dot = sum(a * b for a, b in zip(q, k))
        q_rot = EV.apply_hadamard_py(q, h)
        k_rot = EV.apply_hadamard_py(k, h)
        rot_dot = sum(a * b for a, b in zip(q_rot, k_rot))
        assert math.isclose(rot_dot, raw_dot, rel_tol=1e-10, abs_tol=1e-10)


def test_hadamard_fused_linear_weight_invariance_and_outlier_crushing() -> None:
    rng = random.Random(123)
    d, h_in, n_heads = 32, 24, 2
    wq = [[rng.gauss(0.0, 0.3) for _ in range(h_in)] for _ in range(n_heads * d)]
    wk = [[rng.gauss(0.0, 0.3) for _ in range(h_in)] for _ in range(d)]
    wq_fused = EV.fuse_hadamard_into_linear_weight(wq, head_dim=d)
    wk_fused = EV.fuse_hadamard_into_linear_weight(wk, head_dim=d)

    xq = [rng.gauss(0.0, 1.0) for _ in range(h_in)]
    xk = [rng.gauss(0.0, 1.0) for _ in range(h_in)]

    def _lin(x: List[float], w: List[List[float]]) -> List[float]:
        return [sum(xi * wi for xi, wi in zip(x, row)) for row in w]

    q_orig = _lin(xq, wq)
    k_orig = _lin(xk, wk)
    q_new = _lin(xq, wq_fused)
    k_new = _lin(xk, wk_fused)
    for hi in range(n_heads):
        dot_orig = sum(q_orig[hi * d + j] * k_orig[j] for j in range(d))
        dot_new = sum(q_new[hi * d + j] * k_new[j] for j in range(d))
        assert math.isclose(dot_new, dot_orig, rel_tol=1e-10, abs_tol=1e-10)

    # Outlier crushing: Hadamard reduces crest factor and static INT4 MSE dramatically!
    h32 = EV.build_hadamard_matrix_py(32)
    keys = []
    for _ in range(64):
        kv = [rng.gauss(0.0, 0.3) for _ in range(32)]
        kv[0] = rng.choice([-1.0, 1.0]) * 8.0  # huge persistent channel outlier
        keys.append(kv)
    keys_rot = [EV.apply_hadamard_py(kv, h32) for kv in keys]

    crest_before = EV.compute_crest_factor_py(keys)
    crest_after = EV.compute_crest_factor_py(keys_rot)
    assert crest_after < 0.65 * crest_before

    sc_raw = EV.calibrate_static_int4_scale_py([v for row in keys for v in row], "absmax")
    sc_rot = EV.calibrate_static_int4_scale_py([v for row in keys_rot for v in row], "absmax")
    mse_raw = sum(
        (v - dv) ** 2 for row in keys for v, dv in zip(row, EV.quantize_int4_static_py(row, sc_raw)[0])
    ) / (64 * 32)
    mse_rot = sum(
        (v - dv) ** 2 for row in keys_rot for v, dv in zip(row, EV.quantize_int4_static_py(row, sc_rot)[0])
    ) / (64 * 32)
    assert mse_rot < 0.25 * mse_raw


# ==============================================================================
# 3. Subpage-8/16/32 & Page-64 Max/Mean/Top2Mean Selection (Exact k=2048!)
# ==============================================================================


@pytest.mark.parametrize("q_pos", [4095, 3501])  # aligned (4096 % 64 == 0) AND unaligned mid-chunk!
def test_subpage_and_page_selection_exact_2048_and_floor_preservation(q_pos: int) -> None:
    s_len = 4096
    k_budget = 2048
    sink = 4
    local = 124
    rng = random.Random(2026 + q_pos)
    raw_scores = [rng.gauss(0.0, 2.0) for _ in range(s_len)]
    key_positions = list(range(s_len))

    expected_sink = set(range(sink))
    expected_local = set(range(q_pos - local + 1, q_pos + 1))
    expected_floor = expected_sink | expected_local

    for sname, csize, rmode in EV.SELECTION_SPECS:
        chosen = EV.select_chunked_topk_py(
            raw_scores, q_pos, key_positions, k_budget, csize, rmode, sink=sink, local=local
        )
        assert len(chosen) == k_budget, f"{sname}: expected {k_budget}, got {len(chosen)}"
        chosen_set = set(chosen)
        assert len(chosen_set) == k_budget, f"{sname}: duplicate indices found!"
        assert all(0 <= idx <= q_pos for idx in chosen), f"{sname}: future/invalid index selected!"
        assert expected_floor.issubset(chosen_set), f"{sname}: missing sink or local floor tokens!"

        # On aligned q_pos=4095 (4096 % 64 == 0), every chunked method selects exact (2048 / C) full chunks!
        if q_pos == 4095 and csize > 1:
            chunks = {idx // csize for idx in chosen}
            assert len(chunks) == k_budget // csize, f"{sname}: expected {k_budget // csize} full chunks"
            for ci in chunks:
                for off in range(csize):
                    assert (ci * csize + off) in chosen_set


def test_chunk_reduce_modes_distinguish_max_mean_and_top2mean() -> None:
    # Construct S=256, k=160, sink=4, local=124 -> 128 floor tokens (chunks 0, 2, 3 at C=64? Let's use C=16 & C=64!)
    # Use S=512, q_pos=511, k=256, sink=4, local=124:
    #   Floor covers [0..3] (chunk 0) and [388..511] (chunks 24..31 for C=16; chunks 6..7 for C=64).
    #   Interior chunks for C=16 are chunks 1..23 ([16..383]).
    #   Put 1 huge spike (100.0) in chunk 2 ([32..47]), and uniform 10.0 across all 16 tokens in chunk 3 ([48..63]).
    s_len = 512
    q_pos = 511
    pos = list(range(s_len))
    raw = [0.0] * s_len
    raw[35] = 100.0  # chunk 2: max=100, mean=6.25
    for i in range(48, 64):
        raw[i] = 10.0  # chunk 3: max=10, mean=10.0

    # Budget = 160 = 10 chunks of 16: 1 sink chunk + 8 local chunks (384..511) = 9 floor chunks -> 1 interior chunk slot!
    ch_max = set(EV.select_chunked_topk_py(raw, q_pos, pos, k=160, chunk_size=16, reduce_mode="max", sink=4, local=124))
    ch_mean = set(EV.select_chunked_topk_py(raw, q_pos, pos, k=160, chunk_size=16, reduce_mode="mean", sink=4, local=124))
    assert 35 in ch_max and 48 not in ch_max
    assert 48 in ch_mean and 35 not in ch_mean

    # Page-64 top2_mean vs max:
    #   Floor chunks at C=64: chunk 0 ([0..63]) and chunks 6..7 ([384..511]) = 3 chunks = 192 tokens.
    #   Budget k=256 = 4 chunks -> 1 interior page slot among pages 1..5!
    raw64 = [0.0] * s_len
    raw64[64 + 5] = 100.0  # page 1: max=100, top2_mean=50
    raw64[128 + 5] = 60.0  # page 2: max=60, top2_mean=60
    raw64[128 + 6] = 60.0
    p_max = set(EV.select_chunked_topk_py(raw64, q_pos, pos, k=256, chunk_size=64, reduce_mode="max", sink=4, local=124))
    p_t2 = set(EV.select_chunked_topk_py(raw64, q_pos, pos, k=256, chunk_size=64, reduce_mode="top2_mean", sink=4, local=124))
    assert (64 + 5) in p_max and (128 + 5) not in p_max
    assert (128 + 5) in p_t2 and (64 + 5) not in p_t2


# ==============================================================================
# 4. Temporal Threshold `tau_prev` Survivor Analysis & Bit-Exact Guarantee
# ==============================================================================


def test_tau_prev_exact_counts_gap_filtering_and_bit_exact_guarantee() -> None:
    # Construct S=16, k=4, query_positions=[10, 11, 14, 15] -> TWO consecutive transitions: (0->1) and (2->3), NOT (1->2)!
    s = 16
    k = 4
    q_pos = [10, 11, 14, 15]

    # Transition 0->1:
    #   q0 causal scores [0..10]: top-4 are {10.0, 9.0, 8.0, 7.0} -> tau_0 = 7.0
    #   q1 causal scores [0..11]: {10.0, 9.0, 8.0, 6.8, 6.6, 6.1, ...}
    #     margin=0.0  (>=7.0): 3 survivors (< 4 -> FAIL)
    #     margin=0.25 (>=6.75): 4 survivors (>= 4 -> PASS)
    #     margin=0.5  (>=6.5): 5 survivors (>= 4 -> PASS)
    #     margin=1.0  (>=6.0): 6 survivors (>= 4 -> PASS)
    q0 = [10.0, 9.0, 8.0, 7.0, 5.0, 4.0, 3.0, 2.0, 1.0, 0.5, 0.1] + [float("-inf")] * 5
    q1 = [10.0, 9.0, 8.0, 6.8, 6.6, 6.1, 3.0, 2.0, 1.0, 0.5, 0.1, 0.0] + [float("-inf")] * 4

    # Transition 2->3:
    #   q2 causal scores [0..14]: top-4 are {5.0, 4.0, 3.0, 2.0} -> tau_2 = 2.0
    #   q3 causal scores [0..15]: {5.0, 4.0, 3.0, 2.1, 1.8, 1.0, ...}
    #     margin=0.0  (>=2.0): 4 survivors (>= 4 -> PASS)
    #     margin=0.25 (>=1.75): 5 survivors (>= 4 -> PASS)
    #     margin=0.5  (>=1.5): 5 survivors (>= 4 -> PASS)
    #     margin=1.0  (>=1.0): 6 survivors (>= 4 -> PASS)
    q2 = [5.0, 4.0, 3.0, 2.0] + [0.0] * 11 + [float("-inf")]
    q3 = [5.0, 4.0, 3.0, 2.1, 1.8, 1.0] + [0.0] * 10

    masked = [q0, q1, q2, q3]
    res = EV.analyze_tau_prev_survivors_py(masked, q_pos, k=k, margins=(0.0, 0.25, 0.5, 1.0))

    assert res["0"]["num_transitions"] == 2
    assert math.isclose(res["0"]["pass_rate"], 0.5)
    assert math.isclose(res["0"]["mean_survivors"], 3.5)
    assert math.isclose(res["0.25"]["pass_rate"], 1.0)
    assert math.isclose(res["0.25"]["mean_survivors"], 4.5)
    assert math.isclose(res["0.5"]["mean_survivors"], 5.0)
    assert math.isclose(res["1"]["mean_survivors"], 6.0)

    # Monotonicity across margins
    ms = ["0", "0.25", "0.5", "1"]
    for a, b in zip(ms, ms[1:]):
        assert res[a]["mean_survivors"] <= res[b]["mean_survivors"]
        assert res[a]["pass_rate"] <= res[b]["pass_rate"]

    # Prove bit-exact top-k guarantee whenever survivors >= k!
    for prev_s, cur_s in ((q0, q1), (q2, q3)):
        tau_prev = sorted(prev_s, reverse=True)[k - 1]
        exact_top = EV.select_exact_topk_py(cur_s, k)
        for m in (0.0, 0.25, 0.5, 1.0):
            surv_idx = [i for i, v in enumerate(cur_s) if v >= tau_prev - m]
            if len(surv_idx) >= k:
                surv_top = sorted(surv_idx, key=lambda i: (-cur_s[i], i))[:k]
                assert surv_top == exact_top


# ==============================================================================
# 5. End-to-End `--smoke` CLI Test (Works Both With and Without PyTorch)
# ==============================================================================


def test_smoke_cli_end_to_end(tmp_path: Path) -> None:
    out_json = tmp_path / "smoke.json"
    out_md = tmp_path / "smoke.md"
    rc = EV.main(
        [
            "--smoke",
            "--smoke-seq-lens",
            "2560",
            "--smoke-q-window",
            "4",
            "--budget",
            "2048",
            "--out-json",
            str(out_json),
            "--out-md",
            str(out_md),
        ]
    )
    assert rc == 0
    assert out_json.is_file()
    assert out_md.is_file()

    data = json.loads(out_json.read_text())
    assert data["schema_version"] == EV.SCHEMA_VERSION
    assert data["config"]["budget"] == 2048
    assert len(data["models"]) >= 1

    for m_name, m_entry in data["models"].items():
        assert "smoke_2560" in m_entry["by_length"]
        ld = m_entry["by_length"]["smoke_2560"]
        assert ld["seq_len"] == 2560

        # (a) Quantization table completeness & deltas
        q_tbl = ld["quantization"]
        for qm in EV.QUANT_MODES:
            assert qm in q_tbl, f"{m_name} missing quant mode {qm}"
            r = q_tbl[qm]
            assert 0.0 <= r["mass@2048"] <= 1.0001
            assert 0.0 <= r["recall@2048"] <= 1.0001
            assert "dkl_vs_bf16" in r and "dkl_vs_fp8" in r
            assert "dmass@2048_vs_bf16" in r and "dmass@2048_vs_fp8" in r
        assert q_tbl["bf16"]["dkl_vs_bf16"] == 0.0
        assert q_tbl["bf16"]["dmass@2048_vs_bf16"] == 0.0
        # Hadamard must reduce key crest factor on the channel-outlier smoke keys
        assert q_tbl["int4_had_static_p999"]["k_crest_factor"] < q_tbl["int4_static_p999"]["k_crest_factor"]

        # (b) Subpage / Page TopK table completeness
        s_tbl = ld["subpage_topk"]
        for sname, _, _ in EV.SELECTION_SPECS:
            assert sname in s_tbl
            assert 0.0 <= s_tbl[sname]["mass@2048"] <= 1.0001
        assert s_tbl["exact_tok"]["mass_drop_vs_exact"] == 0.0
        assert math.isclose(s_tbl["exact_tok"]["overlap_vs_exact@2048"], 1.0)

        # (c) Temporal tau_prev table completeness
        t_tbl = ld["tau_prev"]
        for mk in ("0", "0.25", "0.5", "1"):
            assert mk in t_tbl
            assert t_tbl[mk]["num_transitions"] >= 3
            assert 0.0 <= t_tbl[mk]["pass_rate"] <= 1.0

    md_text = out_md.read_text()
    assert "(a) Key Quantization: INT4 PTQ vs FP8 vs BF16" in md_text
    assert "(b) Zero-Retrain Subpage / Page Max-Reduce TopK vs Exact Token TopK" in md_text
    assert "(c) Temporal Threshold `tau_prev` Exact Top-2048 Survivor Analysis" in md_text


# ==============================================================================
# 6. PyTorch Parity & Checkpoint/Eval-Cache Round-Trip Tests (when torch present)
# ==============================================================================


def test_torch_parity_and_checkpoint_roundtrip(tmp_path: Path) -> None:
    """Verify exact PyTorch <-> Pure-Python parity and all Track-1A-v2 checkpoint variants."""
    if not EV.HAS_TORCH:
        return

    import torch
    from sparseattn.research.indexer_v2 import IndexerV2Config, LayerSharedIndexerStack

    torch.manual_seed(99)

    # 6A. Hadamard dot-product & fused-weight invariance in PyTorch
    for d in (16, 32, 64):
        h = EV.build_hadamard_matrix_torch(d)
        assert torch.allclose(h.t() @ h, torch.eye(d), atol=1e-5)
        q = torch.randn(4, 2, 8, d)
        k = torch.randn(32, 2, d)
        d_raw = torch.einsum("qgrd,sgd->grqs", q, k)
        d_rot = torch.einsum("qgrd,sgd->grqs", EV.apply_hadamard_torch(q, h), EV.apply_hadamard_torch(k, h))
        assert torch.allclose(d_rot, d_raw, atol=1e-4)

        wq = torch.randn(8 * d, 48) * (48.0 ** -0.5)
        wk = torch.randn(2 * d, 48) * (48.0 ** -0.5)
        wq_f = EV.fuse_hadamard_into_linear_weight(wq, d)
        wk_f = EV.fuse_hadamard_into_linear_weight(wk, d)
        xq = torch.randn(3, 48)
        xk = torch.randn(5, 48)
        q0 = (xq @ wq.t()).view(3, 8, d)
        k0 = (xk @ wk.t()).view(5, 2, d)
        q1 = (xq @ wq_f.t()).view(3, 8, d)
        k1 = (xk @ wk_f.t()).view(5, 2, d)
        assert torch.allclose(
            torch.einsum("qrd,sd->qrs", q1[:, :4], k1[:, 0]),
            torch.einsum("qrd,sd->qrs", q0[:, :4], k0[:, 0]),
            rtol=1e-5,
            atol=1e-4,
        )

    # 6B. Subpage/Page TopK parity between PyTorch and Pure-Python (aligned & unaligned q_pos)
    s_len, k_bud, sink, local = 3000, 2048, 4, 124
    raw = torch.randn(2, 3, s_len) * 3.0
    pos = torch.arange(s_len, dtype=torch.long)
    q_pos = torch.tensor([2500, 2501, 2999], dtype=torch.long)
    for sname, csize, rmode in EV.SELECTION_SPECS:
        ch_t = EV.select_chunked_topk_torch(raw, q_pos, pos, k_bud, csize, rmode, sink=sink, local=local)
        assert ch_t.shape == (2, 3, k_bud)
        for g in range(2):
            for qi in range(3):
                got_set = set(ch_t[g, qi].tolist())
                ref_set = set(
                    EV.select_chunked_topk_py(
                        raw[g, qi].tolist(), int(q_pos[qi]), pos.tolist(), k_bud, csize, rmode, sink=sink, local=local
                    )
                )
                assert len(got_set) == k_bud, f"{sname} duplicate idx"
                assert got_set == ref_set, f"{sname} torch/py mismatch at g={g}, q={qi}"

    # 6C. Checkpoint save/load round-trip across lin, hf4, qswiglu256 (both aliases!), sep1024 lse
    ckpt_variants = [
        ("d16_hf4_lin", 16, 4, "high_freq", 4, "relu", 0, False, False, "silu", EV.ResidualMLPAdapter, 0),
        ("d32_pose_lin", 32, 4, "pose_full", 16, "relu", 0, False, False, "silu", EV.ResidualMLPAdapter, 0),
        ("d64_qswiglu", 64, 4, "pose_full", 16, "relu", 16, False, True, "swiglu", EV.PreNormSwiGLUAdapter, 1),
        # Mirrors build_small_d_ladder_specs where adapter_type='prenorm_swiglu' saved ResidualMLPAdapter weights!
        ("d16_ladder_alias", 16, 4, "pose_full", 8, "relu", 16, False, True, "prenorm_swiglu", EV.ResidualMLPAdapter, 0),
        ("d64_sep_lse", 64, 4, "pose_full", 16, "lse", 16, True, False, "silu", EV.ResidualMLPAdapter, 4),
    ]
    ckpt_args: List[str] = []
    for name, kd, rh, rmode, rdim, act, bn, sep, qonly, atype, acls, sh in ckpt_variants:
        icfg = IndexerV2Config(
            hidden_size=32,
            num_groups=2,
            heads_per_group=rh,
            key_dim=kd,
            rope_mode=rmode,
            rope_dim=rdim,
            activation=act,
            q_rms_norm=True,
            k_rms_norm=True,
            per_group_k=True,
            w_bias_init=kd ** -0.5,
        )
        stack = LayerSharedIndexerStack(2, icfg)
        payload = {
            "indexer_cfg": icfg.to_dict(),
            "attention_layers": [3, 7],
            "num_layers": 2,
            "input_shift": sh,
            "stack": stack.state_dict(),
        }
        if bn > 0:
            ads = torch.nn.ModuleList([acls(32, bn) for _ in range(2)])
            payload["adapters"] = ads.state_dict()
            payload["mlp_bottleneck"] = bn
            payload["separate_qk_mlp"] = sep
            payload["q_only_mlp"] = qonly
            payload["adapter_type"] = atype
            if sep and not qonly:
                k_ads = torch.nn.ModuleList([acls(32, bn) for _ in range(2)])
                payload["k_adapters"] = k_ads.state_dict()
        p = tmp_path / name / "weights-final.pt"
        p.parent.mkdir(parents=True, exist_ok=True)
        torch.save(payload, p)
        loaded = EV.load_indexer_checkpoint(p, name=name, device="cpu")
        assert loaded.input_shift == sh
        assert loaded.cfg.key_dim == kd
        if bn > 0:
            assert isinstance(loaded.adapters[0], acls)
        ckpt_args.append(f"{name}={p}")

    # 6D. Offline `.pt` eval-cache save & CLI evaluation (non-smoke path!)
    s_cache = 2560
    x_k = torch.randn(s_cache, 32)
    x_q1 = torch.randn(s_cache, 32)
    x_q4 = torch.randn(s_cache, 32)
    q_idx = torch.arange(s_cache - 4, s_cache, dtype=torch.long)
    p_t = torch.softmax(torch.randn(2, 4, s_cache), dim=-1)
    cache_path = tmp_path / "eval_cache_16k.pt"
    torch.save(
        {
            "16k": {
                "layer_idx": 0,
                "x_k": x_k,
                "x_q_by_shift": {0: x_k, 1: x_q1, 4: x_q4},
                "positions": torch.arange(s_cache, dtype=torch.long),
                "query_indices": q_idx,
                "teacher_probs": p_t,
            }
        },
        cache_path,
    )
    out_json = tmp_path / "real_eval.json"
    out_md = tmp_path / "real_eval.md"
    cli_args = []
    for ca in ckpt_args:
        cli_args.extend(["--ckpt", ca])
    cli_args.extend(["--eval-cache", str(cache_path), "--out-json", str(out_json), "--out-md", str(out_md)])
    rc = EV.main(cli_args)
    assert rc == 0
    res = json.loads(out_json.read_text())
    assert set(res["models"].keys()) == {v[0] for v in ckpt_variants}
    for name in res["models"]:
        assert "16k" in res["models"][name]["by_length"]
