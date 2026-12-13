"""CPU unit tests for trainer speedups (2a key-window slicing, 2b sync-free accum, 2c bmm precision)."""

from __future__ import annotations

import copy
import unittest
from unittest.mock import patch

import numpy as np
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from sparseattn.research import CleanGroupIndexer, IndexerV2Config, LayerSharedIndexerStack
from sparseattn.research.ablation_trainer import PackedAblationEngine, compute_layer_striped_loss
from sparseattn.research.teacher_tc import prepare_teacher, teacher_stripe


def _make_packed_metadata(seg_lengths: list[int]) -> tuple[np.ndarray, np.ndarray, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    cu_np = np.cumsum([0] + seg_lengths, dtype=np.int64)
    pos_np = np.concatenate([np.arange(L, dtype=np.int64) for L in seg_lengths])
    starts_np = np.repeat(cu_np[:-1], seg_lengths)
    seg_np = np.repeat(np.arange(len(seg_lengths), dtype=np.int64), seg_lengths)
    return (
        cu_np,
        pos_np,
        torch.as_tensor(cu_np, dtype=torch.int32),
        torch.as_tensor(pos_np, dtype=torch.long),
        torch.as_tensor(starts_np, dtype=torch.long),
        torch.as_tensor(seg_np, dtype=torch.long),
    )


class TrainerSpeedupParityTests(unittest.TestCase):
    def test_step_2a_key_window_slicing_exact_parity(self) -> None:
        torch.manual_seed(101)
        # Mix short docs (< sink+local+1), mid-stripe boundaries, and long docs
        seg_lengths = [5, 19, 3, 27, 14, 32]
        cu_np, pos_np, cu, positions, starts, seg_ids = _make_packed_metadata(seg_lengths)
        n = int(cu_np[-1])
        starts_np = np.repeat(cu_np[:-1], seg_lengths)

        hidden = torch.randn(n, 32)
        tq = torch.randn(32, n, 16)
        tk = torch.randn(8, n, 16)
        prepared = prepare_teacher(tq, tk, starts)

        # 1. Bitwise teacher_stripe slice check
        for begin in range(0, n, 16):
            end = min(begin + 16, n)
            k_start = int(starts_np[begin:end].min())
            p_full, m_full = teacher_stripe(prepared, begin, end, k_start=0)
            p_trim, m_trim = teacher_stripe(prepared, begin, end, k_start=k_start)
            self.assertTrue(torch.allclose(p_full[:, :, k_start:end], p_trim, rtol=0.0, atol=1e-6))
            assert m_full is not None and m_trim is not None
            self.assertTrue(torch.allclose(m_full[:, k_start:end], m_trim, rtol=0.0, atol=1e-6))

        # 2. Layer loss & gradient parity across modes + page_size=1 and page_size=4
        cases = [
            ("full_kl", IndexerV2Config(hidden_size=32, num_groups=8, heads_per_group=2, key_dim=16, sink_tokens=0, local_window=0)),
            ("nonlocal_kl", IndexerV2Config(hidden_size=32, num_groups=8, heads_per_group=2, key_dim=16, rope_mode="high_freq", rope_dim=8, rope_max_wavelength=64.0, sink_tokens=2, local_window=6)),
            ("topm_nonlocal_kl", IndexerV2Config(hidden_size=32, num_groups=8, heads_per_group=2, key_dim=16, rope_mode="high_freq", rope_dim=8, rope_max_wavelength=64.0, sink_tokens=2, local_window=6)),
            ("nonlocal_kl", IndexerV2Config(hidden_size=32, num_groups=8, heads_per_group=2, key_dim=16, rope_mode="none", rope_dim=0, sink_tokens=2, local_window=4, page_size=4, page_pool="mean_max")),
        ]
        for obj_mode, cfg in cases:
            idx_ref = CleanGroupIndexer(cfg, seed=17)
            idx_fast = copy.deepcopy(idx_ref)

            loss_ref, diag_ref, _ = compute_layer_striped_loss(
                idx_ref,
                hidden,
                positions,
                cu,
                starts,
                seg_ids,
                prepared,
                objective_mode=obj_mode,
                top_m=8,
                query_stripe=12,
                backward=True,
                trim_key_window=False,
                sync_per_stripe=True,
            )
            loss_2a, diag_2a, _ = compute_layer_striped_loss(
                idx_fast,
                hidden,
                positions,
                cu,
                starts,
                seg_ids,
                prepared,
                objective_mode=obj_mode,
                top_m=8,
                query_stripe=12,
                backward=True,
                trim_key_window=True,
                sync_per_stripe=True,
                starts_cpu=starts_np,
                positions_cpu=pos_np,
            )
            self.assertAlmostEqual(float(loss_ref), float(loss_2a), places=7)
            self.assertAlmostEqual(diag_ref["target_mass"], diag_2a["target_mass"], places=7)
            self.assertAlmostEqual(diag_ref["active_frac"], diag_2a["active_frac"], places=7)
            for (n1, p1), (n2, p2) in zip(idx_ref.named_parameters(), idx_fast.named_parameters()):
                self.assertEqual(n1, n2)
                assert p1.grad is not None and p2.grad is not None
                max_g_diff = float((p1.grad - p2.grad).abs().max().item())
                self.assertLess(max_g_diff, 1e-6, f"grad mismatch on {n1} ({obj_mode}): {max_g_diff}")

    def test_step_2b_sync_free_zero_item_calls_and_all_inactive_pack(self) -> None:
        torch.manual_seed(202)
        seg_lengths = [4, 22, 6, 30]
        cu_np, pos_np, cu, positions, starts, seg_ids = _make_packed_metadata(seg_lengths)
        starts_np = np.repeat(cu_np[:-1], seg_lengths)
        n = int(cu_np[-1])

        hidden = torch.randn(n, 32)
        tq = torch.randn(32, n, 16)
        tk = torch.randn(8, n, 16)
        prepared = prepare_teacher(tq, tk, starts)

        cfg = IndexerV2Config(
            hidden_size=32, num_groups=8, heads_per_group=2, key_dim=16,
            rope_mode="high_freq", rope_dim=8, rope_max_wavelength=64.0,
            sink_tokens=2, local_window=6,
        )
        idx_ref = CleanGroupIndexer(cfg, seed=29)
        idx_2ab = copy.deepcopy(idx_ref)

        loss_ref, _, _ = compute_layer_striped_loss(
            idx_ref, hidden, positions, cu, starts, seg_ids, prepared,
            objective_mode="nonlocal_kl", top_m=8, query_stripe=10, backward=True,
        )

        # Count Tensor.item() calls inside sync-free + return_loss_tensor path: MUST be 0!
        orig_item = torch.Tensor.item
        item_calls = [0]

        def counted_item(t: torch.Tensor):
            item_calls[0] += 1
            return orig_item(t)

        with patch.object(torch.Tensor, "item", counted_item):
            loss_t, _, _ = compute_layer_striped_loss(
                idx_2ab,
                hidden,
                positions,
                cu,
                starts,
                seg_ids,
                prepared,
                objective_mode="nonlocal_kl",
                top_m=8,
                query_stripe=10,
                backward=True,
                trim_key_window=True,
                sync_per_stripe=False,
                starts_cpu=starts_np,
                positions_cpu=pos_np,
                return_loss_tensor=True,
            )
        self.assertEqual(item_calls[0], 0, f"Expected 0 .item() calls, got {item_calls[0]}")
        assert isinstance(loss_t, torch.Tensor)
        self.assertAlmostEqual(float(loss_ref), float(loss_t.item()), places=7)
        for (_, p1), (_, p2) in zip(idx_ref.named_parameters(), idx_2ab.named_parameters()):
            assert p1.grad is not None and p2.grad is not None
            self.assertLess(float((p1.grad - p2.grad).abs().max().item()), 1e-6)

        # Edge case: pack where ALL segments are shorter than sink + local + 1 (zero active queries anywhere)
        short_segs = [5, 7, 8, 6]  # all < 2 + 6 + 1 = 9
        cu_s_np, pos_s_np, cu_s, pos_s, starts_s, seg_s = _make_packed_metadata(short_segs)
        starts_s_np = np.repeat(cu_s_np[:-1], short_segs)
        ns = int(cu_s_np[-1])
        h_s = torch.randn(ns, 32)
        prep_s = prepare_teacher(torch.randn(32, ns, 16), torch.randn(8, ns, 16), starts_s)

        idx_s_ref = CleanGroupIndexer(cfg, seed=31)
        idx_s_fast = copy.deepcopy(idx_s_ref)
        l_s_ref, _, _ = compute_layer_striped_loss(
            idx_s_ref, h_s, pos_s, cu_s, starts_s, seg_s, prep_s,
            objective_mode="nonlocal_kl", query_stripe=8, backward=True,
        )
        l_s_fast, _, _ = compute_layer_striped_loss(
            idx_s_fast, h_s, pos_s, cu_s, starts_s, seg_s, prep_s,
            objective_mode="nonlocal_kl", query_stripe=8, backward=True,
            trim_key_window=True, sync_per_stripe=False, starts_cpu=starts_s_np, positions_cpu=pos_s_np,
        )
        self.assertEqual(float(l_s_ref), 0.0)
        self.assertEqual(float(l_s_fast), 0.0)
        for (_, p1), (_, p2) in zip(idx_s_ref.named_parameters(), idx_s_fast.named_parameters()):
            assert p1.grad is not None and p2.grad is not None
            self.assertTrue(torch.equal(p1.grad, p2.grad))

    def test_2step_engine_update_parity_and_2c_modes(self) -> None:
        torch.manual_seed(303)
        qcfg = Qwen3Config(
            vocab_size=128,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=4,
            num_attention_heads=32,
            num_key_value_heads=8,
            head_dim=16,
            max_position_embeddings=512,
        )
        model = Qwen3ForCausalLM(qcfg).eval().requires_grad_(False)

        icfg = IndexerV2Config(
            hidden_size=64,
            num_groups=8,
            heads_per_group=2,
            key_dim=16,
            rope_mode="high_freq",
            rope_dim=8,
            rope_max_wavelength=64.0,
            sink_tokens=2,
            local_window=4,
            layer_share_stride=2,
        )

        # Build 8 synthetic packs (2 updates x grad_accum=4), mixing multi-doc and full-doc packs
        rng = np.random.default_rng(77)
        packs = []
        pack_layouts = [
            [6, 18, 12, 28],
            [64],  # full single-document pack
            [5, 5, 24, 30],
            [16, 16, 16, 16],
            [9, 27, 28],
            [64],
            [3, 19, 21, 21],
            [32, 32],
        ]
        for segs in pack_layouts:
            cu_np = np.cumsum([0] + segs, dtype=np.int64)
            pos_np = np.concatenate([np.arange(L, dtype=np.int64) for L in segs])
            n_tok = int(cu_np[-1])
            packs.append({
                "input_ids": rng.integers(0, 128, size=(n_tok,), dtype=np.int64),
                "position_ids": pos_np,
                "cu_seqlens": cu_np,
                "num_tokens": n_tok,
            })

        def run_two_updates(trim: bool, sync_stripe: bool, prec: str):
            stack = LayerSharedIndexerStack(4, icfg, base_seed=41)
            opt = torch.optim.AdamW(stack.parameters(), lr=2e-3, weight_decay=0.0, foreach=False)
            eng = PackedAblationEngine(
                model,
                stack,
                objective_mode="nonlocal_kl",
                top_m=8,
                query_stripe=16,
                seed=41,
                trim_key_window=trim,
                sync_per_stripe=sync_stripe,
                bmm_precision=prec,
            )
            try:
                val0 = eng.run_batch(packs[0], backward=False, eval_budgets=(8, 16))
                self.assertIn("target_region_mass_mean", val0)
                self.assertIn("teacher_mass_k8", val0)
                history = []
                for upd in range(2):
                    opt.zero_grad(set_to_none=True)
                    g_scale = 0.25
                    if not sync_stripe:
                        orig_item = torch.Tensor.item
                        calls = [0]

                        def track_item(t: torch.Tensor):
                            calls[0] += 1
                            return orig_item(t)

                        with patch.object(torch.Tensor, "item", track_item):
                            loss_acc = torch.zeros((), dtype=torch.float64)
                            for m_idx in range(4):
                                res = eng.run_batch(
                                    packs[upd * 4 + m_idx],
                                    backward=True,
                                    grad_scale=g_scale,
                                    return_loss_tensor=True,
                                )
                                lt = res["loss_tensor"]
                                assert isinstance(lt, torch.Tensor)
                                loss_acc = loss_acc + lt * g_scale
                        # Zero .item() calls across all 4 packs x 4 layers x 4 stripes!
                        self.assertEqual(calls[0], 0)
                        gn = float(torch.nn.utils.clip_grad_norm_(stack.parameters(), 1.0, error_if_nonfinite=True).item())
                        opt.step()
                        mean_loss = float(loss_acc.item())
                    else:
                        mean_loss = 0.0
                        for m_idx in range(4):
                            res = eng.run_batch(packs[upd * 4 + m_idx], backward=True, grad_scale=g_scale)
                            mean_loss += float(res["loss"]) * g_scale
                        gn = float(torch.nn.utils.clip_grad_norm_(stack.parameters(), 1.0, error_if_nonfinite=True).item())
                        opt.step()
                    history.append((mean_loss, gn))
                return history, {k: v.detach().clone() for k, v in stack.state_dict().items()}
            finally:
                eng.close()

        hist_base, w_base = run_two_updates(False, True, "fp32")
        hist_2a, w_2a = run_two_updates(True, True, "fp32")
        hist_2b, w_2b = run_two_updates(False, False, "fp32")
        hist_2ab, w_2ab = run_two_updates(True, False, "fp32")
        hist_2ab_fc, w_2ab_fc = run_two_updates(True, False, "fp32_fast_combine")

        for label, h_cand, w_cand in [
            ("2a", hist_2a, w_2a),
            ("2b", hist_2b, w_2b),
            ("2a+2b", hist_2ab, w_2ab),
            ("2a+2b+fast_combine", hist_2ab_fc, w_2ab_fc),
        ]:
            for u in range(2):
                self.assertLess(abs(hist_base[u][0] - h_cand[u][0]), 1e-6, f"{label} step {u} loss diff")
                self.assertLess(abs(hist_base[u][1] - h_cand[u][1]), 1e-6, f"{label} step {u} grad_norm diff")
            for k in w_base:
                self.assertLess(float((w_base[k] - w_cand[k]).abs().max().item()), 1e-6, f"{label} param {k}")

        # 2c: verify tf32 and bf16 run cleanly and stay close to fp32
        hist_tf32, _ = run_two_updates(True, False, "tf32")
        hist_bf16, _ = run_two_updates(True, False, "bf16")
        for u in range(2):
            self.assertLess(abs(hist_base[u][0] - hist_tf32[u][0]), 1e-5)
            self.assertLess(abs(hist_base[u][0] - hist_bf16[u][0]), 2e-2)
            self.assertGreater(hist_bf16[u][1], 0.0)


if __name__ == "__main__":
    unittest.main()
