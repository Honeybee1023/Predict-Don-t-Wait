"""`--fused-loss` gives the striped trainer's loss and indexer gradients.

CPU: `fused_group_kl_reference` (float64, same contract as the Triton kernels)
against `compute_layer_striped_loss` on the PyTorch path.
CUDA: the Triton kernels (teacher log-sum-exp from flash varlen attention, as in
the trainer) against the reference and against the striped path the trainer
uses without `--fused-loss` (`--fast-key-window --fast-no-sync`, fp32_fast_combine).
Inkling band bias (`rope_mode='inkling'`): the reference against the striped path on
CPU, the kernels against the reference on CUDA (with `d_rel_bias`), and the trainer's
fused and striped paths against each other on every indexer parameter gradient.
"""
import unittest

import numpy as np
import torch

from sparseattn.research.ablation_trainer import compute_layer_striped_loss
from sparseattn.research.fused_group_kl import fused_group_kl, fused_group_kl_reference, teacher_lse_varlen
from sparseattn.research.indexer_v2 import CleanGroupIndexer, IndexerV2Config
from sparseattn.research.teacher_tc import prepare_teacher


def make_pack(doc_lens, device, seed=41, *, heads=32, groups=8, head_dim=128):
    """Default teacher shapes are Qwen3-4B (32 Q heads, 8 KV heads, dim 128); Qwen3.8-27B is 24 / 4 / 256."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    n = int(sum(doc_lens))
    cu = np.concatenate([[0], np.cumsum(doc_lens)]).astype(np.int64)
    seg_lens = np.diff(cu)
    starts = np.repeat(cu[:-1], seg_lens)
    pos = np.arange(n) - starts
    seg = np.repeat(np.arange(len(seg_lens)), seg_lens)
    # Teacher logits with a few sharp keys per row, like real attention.
    tq = (torch.randn(heads, n, head_dim, generator=gen) * 1.5).to(torch.bfloat16)
    tk = (torch.randn(groups, n, head_dim, generator=gen) * 1.5).to(torch.bfloat16)
    q = torch.randn(n, groups, 2, 64, generator=gen).to(torch.bfloat16)
    k = torch.randn(n, 64, generator=gen).to(torch.bfloat16)
    w = torch.randn(n, groups, 2, generator=gen) * 0.3
    t = lambda a: torch.as_tensor(a, device=device)
    return dict(
        n=n, cu=t(cu).int(), starts=t(starts), pos=t(pos), seg=t(seg),
        starts_cpu=starts, pos_cpu=pos,
        tq=tq.to(device), tk=tk.to(device), q=q.to(device), k=k.to(device), w=w.to(device),
    )


def striped(pk, cfg, objective_mode, *, layer_weight, fast):
    idx = CleanGroupIndexer(cfg).to(pk["q"].device)
    q0 = pk["q"].clone().requires_grad_(True)
    k0 = pk["k"].clone().requires_grad_(True)
    w0 = pk["w"].clone().requires_grad_(True)
    prepared = prepare_teacher(pk["tq"], pk["tk"], pk["starts"])
    loss, _, _ = compute_layer_striped_loss(
        idx, None, pk["pos"], pk["cu"], pk["starts"], pk["seg"], prepared,
        objective_mode=objective_mode, layer_weight=layer_weight, cached_leader_proj=(q0, k0, w0),
        use_triton=fast, trim_key_window=fast, sync_per_stripe=not fast,
        bmm_precision="fp32_fast_combine" if fast else "fp32",
        starts_cpu=pk["starts_cpu"], positions_cpu=pk["pos_cpu"],
    )
    return float(loss), q0.grad.float(), k0.grad.float(), w0.grad.float()


def cos(a, b):
    a, b = a.double().flatten(), b.double().flatten()
    return float(a @ b / (a.norm() * b.norm()).clamp_min(1e-300))


class FusedGroupKLTests(unittest.TestCase):
    def check_close(self, got, want, *, loss_rel, min_cos):
        self.assertLess(abs(got[0] - want[0]) / abs(want[0]), loss_rel)
        for name, a, b in zip(("dq", "dk", "dw"), got[1:], want[1:]):
            self.assertGreater(cos(a, b), min_cos, name)
            self.assertLess(float((a - b).norm() / b.norm()), 10 * (1 - min_cos) ** 0.5 + 1e-6, name)

    def run_cpu(self, objective_mode):
        torch.manual_seed(0)
        cfg = IndexerV2Config(hidden_size=64, sink_tokens=4, local_window=16)
        pk = make_pack([150, 40, 3, 90], "cpu")
        sink, local = (0, 0) if objective_mode == "full_kl" else (4, 16)
        lw = 0.7
        loss, dq, dk, dw, _ = fused_group_kl_reference(
            pk["tq"], pk["tk"], pk["q"], pk["k"], pk["w"], pk["starts"], pk["pos"],
            sink=sink, local=local, grad_scale=lw / (8 * pk["n"]),
        )
        want = striped(pk, cfg, objective_mode, layer_weight=lw, fast=False)
        # The striped CPU path keeps q/k grads in bf16 (leaf dtype); compare at that precision.
        self.check_close((float(loss), dq, dk, dw), want, loss_rel=1e-5, min_cos=0.99999)

    def test_cpu_reference_matches_striped_nonlocal(self):
        self.run_cpu("nonlocal_kl")

    def test_cpu_reference_matches_striped_full(self):
        self.run_cpu("full_kl")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA + Triton required")
    def test_triton_matches_reference_and_striped(self):
        cfg = IndexerV2Config(hidden_size=64)  # sink 4, local 124 as in A8/A1/A9
        for objective_mode in ("nonlocal_kl", "full_kl"):
            for doc_lens in ([700, 129, 1, 2, 300, 917], [2048]):
                pk = make_pack(doc_lens, "cuda")
                sink, local = (0, 0) if objective_mode == "full_kl" else (4, 124)
                gs = 1.0 / (8 * pk["n"])
                lse = teacher_lse_varlen(pk["tq"], pk["tk"], pk["cu"], max(doc_lens))
                loss, dq, dk, dw, _ = fused_group_kl(
                    pk["tq"], pk["tk"], pk["q"], pk["k"], pk["w"], pk["starts"], pk["pos"], lse,
                    sink=sink, local=local, grad_scale=gs,
                )
                got = (float(loss), dq, dk, dw)
                ref = fused_group_kl_reference(
                    pk["tq"], pk["tk"], pk["q"], pk["k"], pk["w"], pk["starts"], pk["pos"],
                    sink=sink, local=local, grad_scale=gs,
                )
                with self.subTest(objective_mode=objective_mode, docs=doc_lens, against="float64 reference"):
                    self.check_close(got, (float(ref[0]),) + tuple(ref[1:4]), loss_rel=1e-5, min_cos=0.999999)
                with self.subTest(objective_mode=objective_mode, docs=doc_lens, against="striped trainer path"):
                    self.check_close(got, striped(pk, cfg, objective_mode, layer_weight=1.0, fast=True),
                                     loss_rel=1e-5, min_cos=0.99999)


    @unittest.skipUnless(torch.cuda.is_available(), "CUDA + Triton required")
    def test_triton_qwen38_27b_shapes(self):
        """6 teacher heads per group and head dim 256 (generic kernels; the SM90 TMA path is 4-heads only)."""
        for doc_lens in ([700, 129, 1, 300, 917], [2048]):
            pk = make_pack(doc_lens, "cuda", heads=24, groups=4, head_dim=256)
            gs = 1.0 / (4 * pk["n"])
            lse = teacher_lse_varlen(pk["tq"], pk["tk"], pk["cu"], max(doc_lens))
            gen = torch.Generator(device="cpu").manual_seed(3)
            rb = (torch.randn(4, pk["n"], 1024, generator=gen) * 0.5).cuda()
            for band in (None, rb):
                got = fused_group_kl(pk["tq"], pk["tk"], pk["q"], pk["k"], pk["w"], pk["starts"], pk["pos"], lse,
                                     sink=4, local=124, grad_scale=gs, rel_bias=band)
                ref = fused_group_kl_reference(pk["tq"], pk["tk"], pk["q"], pk["k"], pk["w"], pk["starts"], pk["pos"],
                                               sink=4, local=124, grad_scale=gs, rel_bias=band)
                with self.subTest(docs=doc_lens, band=band is not None):
                    self.check_close((float(got[0]),) + tuple(got[1:4]), (float(ref[0]),) + tuple(ref[1:4]),
                                     loss_rel=1e-5, min_cos=0.999999)
                    if band is not None:
                        self.assertGreater(cos(got[4], ref[4]), 0.999999)


def inkling_case(device, doc_lens, extent, local=124, seed=7):
    """An inkling indexer (random band table: it is zero-initialized in training), hidden states and a teacher."""
    torch.manual_seed(seed)
    cfg = IndexerV2Config(hidden_size=64, rope_mode="inkling", rope_dim=0, rel_bias_extent=extent, rel_bias_rank=4,
                          local_window=local)
    idx = CleanGroupIndexer(cfg).to(device)
    with torch.no_grad():
        idx.pos_enc.rel_table.normal_(0.0, 0.5)
    pk = make_pack(doc_lens, device)
    hidden = torch.randn(pk["n"], 64, generator=torch.Generator().manual_seed(seed))
    # The trainer's hidden states are the bf16 backbone's (project_tokens then runs under bf16 autocast).
    hidden = hidden.to(device, torch.bfloat16 if device == "cuda" else torch.float32)
    return cfg, idx, pk, hidden


def param_grads(idx, run):
    """Run `run()` (which backpropagates into `idx`) and return its loss and every parameter gradient."""
    for p_ in idx.parameters():
        p_.grad = None
    loss = run()
    return float(loss), {n_: p_.grad.detach().double().clone() for n_, p_ in idx.named_parameters() if p_.grad is not None}


def striped_inkling(idx, pk, hidden, objective_mode, *, fast):
    prepared = prepare_teacher(pk["tq"], pk["tk"], pk["starts"])
    loss, _, _ = compute_layer_striped_loss(
        idx, hidden, pk["pos"], pk["cu"], pk["starts"], pk["seg"], prepared, objective_mode=objective_mode,
        use_triton=fast, trim_key_window=fast, sync_per_stripe=not fast,
        bmm_precision="fp32_fast_combine" if fast else "fp32", starts_cpu=pk["starts_cpu"], positions_cpu=pk["pos_cpu"],
    )
    return loss


class InklingBandTests(unittest.TestCase):
    def check_grads(self, got, want, *, loss_rel, min_cos):
        self.assertLess(abs(got[0] - want[0]) / abs(want[0]), loss_rel)
        self.assertEqual(sorted(got[1]), sorted(want[1]))
        for name in want[1]:
            a, b = got[1][name], want[1][name]
            if float(b.abs().max()) == 0.0 or float(a.abs().max()) == 0.0:
                self.assertEqual((float(a.abs().max()), float(b.abs().max())), (0.0, 0.0), name)
                continue
            self.assertGreater(cos(a, b), min_cos, name)
        self.assertIn("pos_enc.rel_table", want[1])
        self.assertIn("wr.weight", want[1])

    def test_cpu_reference_with_band_matches_striped(self):
        for extent in (40, 1000):  # band inside the local window's reach / longer than every document
            cfg, idx, pk, hidden = inkling_case("cpu", [150, 40, 3, 90], extent, local=16)

            def fused_ref():
                q0, k0, w0 = idx.project_tokens(hidden, pk["pos"], cu_seqlens=pk["cu"])
                rb0 = idx.pos_enc.rel_bias_rows(idx.project_bias_coeffs(hidden))
                loss, dq, dk, dw, drb = fused_group_kl_reference(
                    pk["tq"], pk["tk"], q0.detach(), k0.detach(), w0.detach(), pk["starts"], pk["pos"],
                    sink=cfg.sink_tokens, local=16, grad_scale=1.0 / (8 * pk["n"]), rel_bias=rb0.detach(),
                )
                torch.autograd.backward([q0, k0, w0, rb0], [dq.to(q0.dtype), dk.to(k0.dtype), dw.to(w0.dtype), drb])
                return loss

            with self.subTest(extent=extent):
                want = param_grads(idx, lambda: striped_inkling(idx, pk, hidden, "nonlocal_kl", fast=False))
                self.check_grads(param_grads(idx, fused_ref), want, loss_rel=1e-5, min_cos=0.99999)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA + Triton required")
    def test_triton_band_matches_reference_and_trainer_paths(self):
        # extent 97 < local window 124: the band lies inside the excluded local keys, so it must not matter at all.
        for doc_lens, extent in (([700, 129, 1, 2, 300, 917], 300), ([2048], 1024), ([1500, 548], 97)):
            cfg, idx, pk, hidden = inkling_case("cuda", doc_lens, extent)
            gs = 1.0 / (8 * pk["n"])
            lse = teacher_lse_varlen(pk["tq"], pk["tk"], pk["cu"], max(doc_lens))
            rb = torch.randn(8, pk["n"], extent, device="cuda") * 0.7
            got = fused_group_kl(pk["tq"], pk["tk"], pk["q"], pk["k"], pk["w"], pk["starts"], pk["pos"], lse,
                                 sink=4, local=124, grad_scale=gs, rel_bias=rb)
            ref = fused_group_kl_reference(pk["tq"], pk["tk"], pk["q"], pk["k"], pk["w"], pk["starts"], pk["pos"],
                                           sink=4, local=124, grad_scale=gs, rel_bias=rb)
            with self.subTest(docs=doc_lens, extent=extent, against="float64 reference"):
                self.assertLess(abs(float(got[0]) - float(ref[0])) / abs(float(ref[0])), 1e-5)
                names = ("dq", "dk", "dw") if extent <= 124 else ("dq", "dk", "dw", "d_rel_bias")
                for name, a, b in zip(names, got[1:], ref[1:]):
                    self.assertGreater(cos(a, b), 0.999999, name)
                if extent <= 124:
                    self.assertEqual(float(got[4].abs().max()), 0.0)
                    self.assertEqual(float(ref[4].abs().max()), 0.0)
                    plain = fused_group_kl(pk["tq"], pk["tk"], pk["q"], pk["k"], pk["w"], pk["starts"], pk["pos"], lse,
                                           sink=4, local=124, grad_scale=gs)
                    self.assertAlmostEqual(float(plain[0]), float(got[0]), delta=1e-6 * abs(float(plain[0])))
            with self.subTest(docs=doc_lens, extent=extent, against="trainer striped path"):
                fused = param_grads(idx, lambda: compute_layer_striped_loss(
                    idx, hidden, pk["pos"], pk["cu"], pk["starts"], pk["seg"], None, objective_mode="nonlocal_kl",
                    fused_teacher=(pk["tq"], pk["tk"], lse), return_loss_tensor=True)[0])
                want = param_grads(idx, lambda: striped_inkling(idx, pk, hidden, "nonlocal_kl", fast=True))
                # wk / k_norm.bias differ by 1 - cos ~1e-5 with or without an effective band (bf16 key-gradient
                # rounding, same in the extent-97 case); W_r and P agree to < 1e-7.
                self.check_grads(fused, want, loss_rel=1e-5, min_cos=0.9999)
                for name in ("pos_enc.rel_table", "wr.weight"):
                    if extent <= 124:
                        self.assertEqual(float(want[1][name].abs().max()), 0.0, name)
                    else:
                        self.assertGreater(cos(fused[1][name], want[1][name]), 0.999999, name)


if __name__ == "__main__":
    unittest.main()
