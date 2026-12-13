"""Cross-file consistency & boot-assertion guard suite for the locked L4 D128 FP8 champion recipe.

Enforces parity between:
  - `docs/BEST_RECIPE.md`
  - `scripts/_tb21_common.py`
  - `scripts/run_slot1_sglang_tb21_x2.py`
  - `scripts/run_e2e_x5_master.py`

Any intentional change to champion defaults MUST update `docs/BEST_RECIPE.md` and this test suite
in the same commit (see Section 3 of `docs/BEST_RECIPE.md`).
"""

from __future__ import annotations

from pathlib import Path
import sys
import warnings

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
for _p in (str(REPO_ROOT), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from scripts import _tb21_common as common  # noqa: E402
from scripts import run_e2e_x5_master as master  # noqa: E402
from scripts import run_slot1_sglang_tb21_x2 as slot1  # noqa: E402

CANONICAL_FP8_MODEL = "/tmp/pdw/models/qwen3.8-27b-fp8-block128"
CANONICAL_L4_CKPT = "/tmp/pdw/checkpoints/l4_d128_polished_45M_64k.pt"

VERIFIED_L4_FP8_BOOT_LOG = "\n".join(
    [
        "[2026-12-01 18:10:01 TP0] Load weight begin. avail mem=136.50 GB",
        "[2026-12-01 18:10:19 TP0] Load weight end. type=Qwen3NextForCausalLM, dtype=torch.bfloat16, quant=fp8, avail mem=129.05 GB, mem usage=7.45 GB.",
        "[sglang_qwen38_sparse] Installed SGLang Full-CG + q=4 MTP Sparse Attention hook "
        "(k=3072, ik_fp8=True, w7_balanced=False(bs=64), sr3_fast_out=False, d32_int4=0, "
        "d32_acc_fp16=0, c2f_topk=0, c2f_g=16, c2f_cand=8192, c2f_pdl=0, sparse_prefill=False, "
        "sparse_prefill_p32=False(K=4096,dense=2,min=4096), mtp_share=False, "
        f"ckpt={CANONICAL_L4_CKPT})",
        "[tb21_hooks] TP0 fastpath sparse gdn_deferred_commit",
        "[tb21_hooks] TP1 fastpath sparse gdn_deferred_commit",
        "[tb21_hooks] TP2 fastpath sparse gdn_deferred_commit",
        "[tb21_hooks] TP3 fastpath sparse gdn_deferred_commit",
    ]
)


# ---------------------------------------------------------------------------
# 1. Cross-launcher FP8 model path & docs/BEST_RECIPE.md consistency
# ---------------------------------------------------------------------------


def test_champion_model_fp8_path_locked_across_launchers_and_doc() -> None:
    assert slot1.MODEL_FP8 == CANONICAL_FP8_MODEL
    assert master.MODEL_FP8 == CANONICAL_FP8_MODEL
    assert slot1.MODEL_FP8 == master.MODEL_FP8
    assert slot1.LAUNCHER_PRESETS["v2_clean_tb21"]["model_path"] == CANONICAL_FP8_MODEL

    recipe_doc = REPO_ROOT / "docs" / "BEST_RECIPE.md"
    assert recipe_doc.is_file(), "docs/BEST_RECIPE.md must exist as canonical registry"
    doc_text = recipe_doc.read_text(encoding="utf-8")
    assert CANONICAL_FP8_MODEL in doc_text
    assert CANONICAL_L4_CKPT in doc_text
    assert "d128_s1" in doc_text
    assert "v2_clean_tb21" in doc_text


# ---------------------------------------------------------------------------
# 2. SPARSE_ARCH_ENV['d128_s1'] locked champion flags
# ---------------------------------------------------------------------------


def test_d128_s1_sparse_arch_env_locked() -> None:
    assert common.SPARSE_ARCH_ENV is slot1.SPARSE_ARCH_ENV
    assert common.SPARSE_ARCH_ENV is master.SPARSE_ARCH_ENV

    d128 = common.SPARSE_ARCH_ENV["d128_s1"]
    assert d128["SGLANG_SPARSE_IK_FP8"] == "1"
    assert d128["SGLANG_SPARSE_D32_ACC_FP16"] == "0"
    assert d128["SGLANG_SPARSE_PREDICTIVE_SHIFT"] == "1"

    # Zero-overhead L4 D128 SM90 Hadamard-INT4 champion & ZEROALLOC_SAMPLE=0 DSA+IMA guard
    assert common.V2_FASTPATH_BUNDLE_ENV["SGLANG_EAGLE_ZEROALLOC_SAMPLE"] == "0"
    d128_s4 = common.SPARSE_ARCH_ENV["d128_s4"]
    assert d128_s4["SGLANG_SPARSE_IK_INT4_HAD"] == "1"
    assert d128_s4["SGLANG_SPARSE_IK_FP8"] == "1"
    assert d128_s4["SGLANG_SPARSE_D32_ACC_FP16"] == "0"
    assert d128_s4["SGLANG_SPARSE_C2F_TOPK"] == "0"
    assert d128_s4["SGLANG_SPARSE_W7_BALANCED"] == "1"
    assert d128_s4["SGLANG_SPARSE_SR3_FAST_OUT"] == "1"
    assert d128_s4["SGLANG_SPARSE_NATIVE_FA3_GQA"] == "1"
    assert d128_s4["SGLANG_SPARSE_MTP_SHARE_LAST_PAIR"] == "1"
    assert d128_s4["SGLANG_SPARSE_MTP_EXTEND_SHARE"] == "1"
    assert d128_s4["SGLANG_SPARSE_PREDICTIVE_SHIFT"] == "4"
    assert d128_s4["SGLANG_SPARSE_SYNC_ONLY_SLICE"] == "1"
    assert d128_s4["SGLANG_SPARSE_SYNC_MODE"] == "s3_ar"
    assert d128_s4["SGLANG_SPARSE_SYNC_SLICE_CTAS"] == "400"
    assert d128_s4["SGLANG_SPARSE_SYNC_GREEN_AR_SMS"] == "0"
    assert d128_s4["SGLANG_SPARSE_DEFER_K_SCATTER_TO_OPROJ_AR"] == "1"
    assert d128_s4["SGLANG_SPARSE_PREFILL_K_OVERLAP"] == "0"
    assert d128_s4["SGLANG_FASTPATH_MTP_FP8_DRAFT"] == "layer_only"
    assert d128_s4["SGLANG_GDN_V7_FUSED_EPILOGUE"] == "1"
    assert d128_s4["SGLANG_FASTPATH_GDN_EXTEND_FP8_NORM"] == "1"
    assert d128_s4["SGLANG_FASTPATH_GDN_FAST_BA_OVERLAP"] == "0"
    assert d128_s4["SGLANG_GDN_SHORT_EXTEND"] == "0"
    assert d128_s4["SGLANG_GDN_SHORT_EXTEND_V3"] == "0"


def test_mtp_saved_prefix_resolves_live_req_to_token_slot() -> None:
    """Regression: MTP saved-prefix reuse must re-read live REQ_TO_TOKEN slots, not trust stale saved>>20."""
    import ast

    sp_path = REPO_ROOT / "sparseattn" / "decode" / "sglang_qwen38_sparse.py"
    text = sp_path.read_text(encoding="utf-8")
    tree = ast.parse(text)
    fn_node = next(
        n for n in ast.walk(tree)
        if isinstance(n, ast.FunctionDef) and n.name == "_build_mtp_shared_sparse_packed_kernel"
    )
    src = ast.get_source_segment(text, fn_node)
    assert src is not None
    assert "saved_slot = saved >> 20" not in src
    assert "live_slot = tl.load(" in src
    assert "REQ_TO_TOKEN + safe_req_rtt * RTT_STRIDE_B + tl.where(keep, saved_pos, 0)" in src
    assert "live_slot > 0" in src
    assert "saved = (live_slot << 20) | saved_pos" in src

    # Behavioral check mirroring the exact Triton lane logic for remap & invalidation
    def _eval_lane(saved: int, rtt_slot: int, *, kv_pool_slots: int = 6_000_000, tail_start: int = 4036, rtt_cols: int = 8192) -> int:
        saved_pos = saved & 0xFFFFF
        keep = (saved >= 0) and (saved_pos < tail_start) and (rtt_cols <= 0 or saved_pos < rtt_cols)
        live_slot = rtt_slot if keep else -1
        keep_saved = keep and (live_slot > 0) and (kv_pool_slots <= 0 or live_slot < kv_pool_slots)
        return ((live_slot << 20) | saved_pos) if keep_saved else -1

    saved_entry = (71 << 20) | 7
    assert _eval_lane(saved_entry, 71) == ((71 << 20) | 7)
    assert _eval_lane(saved_entry, 199) == ((199 << 20) | 7)
    for bad_slot in (0, -1, 6_000_000):
        assert _eval_lane(saved_entry, bad_slot) == -1


# ---------------------------------------------------------------------------
# 3. ARM_SPECS['sglang_fp8_v2_sparse_d128_s1' & '_d128_s4'] champion spec parity
# ---------------------------------------------------------------------------


def test_master_arm_spec_sglang_fp8_v2_sparse_d128_s1_locked() -> None:
    spec = master.ARM_SPECS["sglang_fp8_v2_sparse_d128_s1"]
    assert spec["model"] == master.MODEL_FP8
    assert spec["sparse_ckpt"].endswith("l4_d128_polished_45M_64k.pt")
    assert spec["sparse_ckpt"] == CANONICAL_L4_CKPT
    assert spec["sparse_arch"] == "d128_s1"
    assert spec["sparse_sink"] == 4
    assert spec["sparse_local"] == 124
    assert spec.get("sparse_dense_above_len", 0) == 0
    assert spec["mem_frac"] == pytest.approx(0.78)
    assert spec["page_size"] == 64
    assert spec["mamba_max_states_per_path"] == 1
    assert spec["tokenizer_worker_num"] == 2
    assert spec["preset"] == "v2_clean_tb21"

    champ = master.ARM_SPECS["sglang_fp8_v2_sparse_d128_s4"]
    assert champ["model"] == master.MODEL_FP8
    assert champ["sparse_ckpt"] == CANONICAL_L4_CKPT
    assert champ["sparse_arch"] == "d128_s4"
    assert champ["sparse_k"] == 3072
    assert champ["sparse_sink"] == 4
    assert champ["sparse_local"] == 124
    assert champ["sparse_dense_above_len"] == 0
    assert champ["mem_frac"] == pytest.approx(0.78)
    assert champ["mamba_ratio"] == pytest.approx(0.22)
    assert champ["max_running"] == 48
    assert champ["enable_prefill_delayer"] is True
    assert champ["page_size"] == 64
    assert champ["mamba_max_states_per_path"] == 1
    assert champ["tokenizer_worker_num"] == 2
    assert champ["preset"] == "v2_clean_tb21"

    # Passing redundant --preset v2_clean_tb21 must NOT clobber d128_s4's mamba_ratio=0.22 / mem_frac=0.78 / prefill-delayer
    m_args = master.build_arg_parser().parse_args(["--preset", "v2_clean_tb21"])
    argv = master.build_sglang_server_argv(champ, args=m_args, port=18100, tp_size=4)
    assert argv[argv.index("--mamba-full-memory-ratio") + 1] == "0.22"
    assert argv[argv.index("--mem-fraction-static") + 1] == "0.78"
    assert argv[argv.index("--max-running-requests") + 1] == "48"
    assert "--enable-prefill-delayer" in argv


# ---------------------------------------------------------------------------
# 4. Sparse fixed-window budget starvation guard
# ---------------------------------------------------------------------------


def test_validate_sparse_window_budget_blocks_l4_starvation_and_passes_champion(
    tmp_path: Path,
) -> None:
    # Champion L4 geometry (k=3072, s=4, l=124) -> 128/3072 = 4.2% -> zero warnings, passes cleanly
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        warns_ok = common.validate_sparse_window_budget(
            3072, 4, 124, sparse_arch="d128_s1"
        )
    assert warns_ok == []
    assert not caught

    # Regression case: applying w8b's s=1024, l=512 to L4 d128_s1 (1536/3072 = 50% > 25%) -> warns + raises
    with pytest.warns(RuntimeWarning, match=r"starvation.*d128_s1"):
        with pytest.raises(ValueError, match=r"1536.*3072"):
            common.validate_sparse_window_budget(
                3072, 1024, 512, sparse_arch="d128_s1"
            )

    # Explicit override allows ablation while still emitting a loud warning
    with pytest.warns(RuntimeWarning, match=r"starvation.*d128_s1"):
        warns_ov = common.validate_sparse_window_budget(
            3072, 1024, 512, sparse_arch="d128_s1", allow_window_starvation=True
        )
    assert len(warns_ov) == 1

    # Non-d128_s1 (e.g. w8b d32_s3 or unspecified) warns loudly without raising when < 100%
    with pytest.warns(RuntimeWarning, match=r"starvation"):
        warns_w8b = common.validate_sparse_window_budget(
            3072, 1024, 512, sparse_arch="d32_s3"
        )
    assert len(warns_w8b) == 1

    # End-to-end wiring in BOTH launchers rejects d128_s1 + s=1024 + l=512 immediately
    s_ap = slot1.build_arg_parser()
    s_args_bad = s_ap.parse_args(
        [
            "--arm-name",
            "bad_l4_window",
            "--preset",
            "v2_clean_tb21",
            "--sparse-ckpt",
            CANONICAL_L4_CKPT,
            "--sparse-arch",
            "d128_s1",
            "--sparse-k",
            "3072",
            "--sparse-sink",
            "1024",
            "--sparse-local",
            "512",
        ]
    )
    with pytest.warns(RuntimeWarning, match=r"starvation"):
        with pytest.raises(ValueError, match=r"d128_s1"):
            slot1.build_server_env(
                s_args_bad,
                slot_gpus="4,5,6,7",
                croot=tmp_path / "c_s",
                hook_dir=tmp_path / "h_s",
                repo_dir=REPO_ROOT,
                nvme_root=tmp_path,
                base_env={"PATH": "/usr/bin"},
            )

    m_ap = master.build_arg_parser()
    m_args_bad = m_ap.parse_args(
        [
            "--preset",
            "v2_clean_tb21",
            "--sparse-k",
            "3072",
            "--sparse-sink",
            "1024",
            "--sparse-local",
            "512",
        ]
    )
    m_spec = master.resolve_arm_spec("sglang_fp8_v2_sparse_d128_s1")
    with pytest.warns(RuntimeWarning, match=r"starvation"):
        with pytest.raises(ValueError, match=r"d128_s1"):
            master.build_sglang_server_env(
                m_spec,
                args=m_args_bad,
                gpus="0,1,2,3",
                croot=tmp_path / "c_m",
                hook_dir=tmp_path / "h_m",
                repo_dir=REPO_ROOT,
                nvme_root=tmp_path,
                base_env={"PATH": "/usr/bin"},
            )


# ---------------------------------------------------------------------------
# 5. Boot-time model quantization & sparse hook receipt assertions
# ---------------------------------------------------------------------------


def test_verify_boot_model_and_sparse_receipt_catches_regressions_and_passes_champion(
    tmp_path: Path,
) -> None:
    # A. Verified real FP8 L4 D128 boot log passes cleanly
    assert (
        common.verify_boot_model_and_sparse_receipt(
            VERIFIED_L4_FP8_BOOT_LOG,
            expected_model_path=CANONICAL_FP8_MODEL,
            expected_sparse_k=3072,
            expected_ik_fp8=True,
            expected_d32_acc_fp16=False,
        )
        == []
    )

    # B. Silent BF16 fallback (Load weight end... mem usage=15.11 GB without quant=fp8) is caught!
    silent_bf16_log = (
        "[2026-12-01 18:01:02 TP0] Load weight begin. avail mem=136.50 GB\n"
        "[2026-12-01 18:01:28 TP0] Load weight end. type=Qwen3NextForCausalLM, "
        "dtype=torch.bfloat16, avail mem=121.39 GB, mem usage=15.11 GB.\n"
    )
    bf16_failures = common.verify_boot_model_and_sparse_receipt(
        silent_bf16_log,
        expected_model_path=CANONICAL_FP8_MODEL,
        expected_sparse_k=3072,
        expected_ik_fp8=True,
        expected_d32_acc_fp16=False,
    )
    assert len(bf16_failures) == 1
    assert "quant=fp8" in bf16_failures[0]
    assert "15.11 GB" in bf16_failures[0]

    # C. Mismatched ik_fp8=False is caught!
    bad_ik_fp8_log = VERIFIED_L4_FP8_BOOT_LOG.replace("ik_fp8=True", "ik_fp8=False")
    ik_failures = common.verify_boot_model_and_sparse_receipt(
        bad_ik_fp8_log,
        expected_model_path=CANONICAL_FP8_MODEL,
        expected_sparse_k=3072,
        expected_ik_fp8=True,
        expected_d32_acc_fp16=False,
    )
    assert len(ik_failures) == 1
    assert "ik_fp8" in ik_failures[0] and "False" in ik_failures[0]

    # D. Mismatched k=2048 vs expected 3072 is caught!
    bad_k_log = VERIFIED_L4_FP8_BOOT_LOG.replace("k=3072", "k=2048")
    k_failures = common.verify_boot_model_and_sparse_receipt(
        bad_k_log,
        expected_model_path=CANONICAL_FP8_MODEL,
        expected_sparse_k=3072,
        expected_ik_fp8=True,
        expected_d32_acc_fp16=False,
    )
    assert len(k_failures) == 1
    assert "k=3072" in k_failures[0] and "k=2048" in k_failures[0]

    # E. Mismatched d32_acc_fp16=1 vs expected False (0) is caught!
    bad_acc_log = VERIFIED_L4_FP8_BOOT_LOG.replace("d32_acc_fp16=0", "d32_acc_fp16=1")
    acc_failures = common.verify_boot_model_and_sparse_receipt(
        bad_acc_log,
        expected_model_path=CANONICAL_FP8_MODEL,
        expected_sparse_k=3072,
        expected_ik_fp8=True,
        expected_d32_acc_fp16=False,
    )
    assert len(acc_failures) == 1
    assert "d32_acc_fp16" in acc_failures[0]

    # F. Integration through verify_sglang_boot_patches (shared by slot1 & master)
    env_champion = {
        "SGLANG_QWEN38_FASTPATH": "1",
        "SGLANG_GDN_DEFERRED_COMMIT": "1",
        "SGLANG_QWEN38_SPARSE_CKPT": CANONICAL_L4_CKPT,
        "SGLANG_QWEN38_SPARSE_K": "3072",
        "SGLANG_SPARSE_IK_FP8": "1",
        "SGLANG_SPARSE_D32_ACC_FP16": "0",
    }
    ok_log_path = tmp_path / "ok_fp8_l4.log"
    ok_log_path.write_text(VERIFIED_L4_FP8_BOOT_LOG + "\n", encoding="utf-8")
    slot1.verify_sglang_boot_patches(
        "l4_fp8:dp0",
        env_champion,
        ok_log_path,
        tp_size=4,
        verify_hooks=True,
        expected_model_path=CANONICAL_FP8_MODEL,
    )
    master.verify_sglang_boot_patches(
        "l4_fp8:dp0",
        env_champion,
        ok_log_path,
        tp_size=4,
        verify_hooks=True,
        expected_model_path=CANONICAL_FP8_MODEL,
    )

    bf16_log_path = tmp_path / "silent_bf16.log"
    bf16_log_path.write_text(
        silent_bf16_log
        + "\n"
        + "\n".join(
            f"[tb21_hooks] TP{r} fastpath sparse gdn_deferred_commit" for r in range(4)
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match=r"quant=fp8"):
        slot1.verify_sglang_boot_patches(
            "l4_fp8:dp0",
            env_champion,
            bf16_log_path,
            tp_size=4,
            verify_hooks=True,
            expected_model_path=CANONICAL_FP8_MODEL,
        )

    bad_k_path = tmp_path / "bad_k.log"
    bad_k_path.write_text(bad_k_log + "\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match=r"k=3072.*k=2048"):
        master.verify_sglang_boot_patches(
            "l4_fp8:dp0",
            env_champion,
            bad_k_path,
            tp_size=4,
            verify_hooks=True,
            expected_model_path=CANONICAL_FP8_MODEL,
        )


def test_ik_int4_had_boot_verification_blocks_silent_fp8_fallback(tmp_path: Path) -> None:
    log_fp8_only = tmp_path / "stale_fp8.log"
    log_fp8_only.write_text(
        "[tb21_hooks] TP0 sparse\n"
        "[sglang_qwen38_sparse] Pre-allocated 16 static FP8 ik_pools\n"
    )
    env = {"SGLANG_QWEN38_SPARSE_CKPT": CANONICAL_L4_CKPT, "SGLANG_SPARSE_IK_INT4_HAD": "1"}
    with pytest.raises(RuntimeError, match=r"ik_int4_had=True"):
        slot1.verify_sglang_boot_patches("d128_s4", env, log_fp8_only, tp_size=1, verify_hooks=True)

    log_int4_ok = tmp_path / "int4_ok.log"
    log_int4_ok.write_text(
        "[tb21_hooks] TP0 sparse\n"
        "[sglang_qwen38_sparse] Pre-allocated 16 static D128_INT4_HAD_P64 ik_pools (ik_int4_had=True)\n"
    )
    slot1.verify_sglang_boot_patches("d128_s4", env, log_int4_ok, tp_size=1, verify_hooks=True)


def test_maybe_sync_repo_snapshot_uses_update_flag_to_prevent_downgrade() -> None:
    import inspect

    src = inspect.getsource(master.maybe_sync_repo_snapshot)
    assert '"-au"' in src and '"-a"' not in src
