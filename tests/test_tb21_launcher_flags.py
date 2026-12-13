"""Unit tests for Wave 5/6 TB2.1 launcher flags, V2 Speed Bundle, preset, router passthrough, and anti-drift guardrails."""

from __future__ import annotations

import importlib.machinery
import importlib.util
from pathlib import Path
import sys
import types
import warnings

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
for _p in (str(REPO_ROOT), str(REPO_ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

if "transformers" not in sys.modules and importlib.util.find_spec("transformers") is None:
    _tf_stub = types.ModuleType("transformers")
    _tf_stub.__spec__ = importlib.machinery.ModuleSpec("transformers", None)

    class _StubAutoTokenizer:
        @staticmethod
        def from_pretrained(*_a, **_kw):
            return None

    _tf_stub.AutoTokenizer = _StubAutoTokenizer  # type: ignore[attr-defined]
    sys.modules["transformers"] = _tf_stub

from scripts import local_sticky_openai_router as router_mod
from scripts import run_slot1_sglang_tb21_x2 as runner


def _make_server_env(args, tmp_path: Path, base_env: dict[str, str] | None = None):
    return runner.build_server_env(
        args,
        slot_gpus="4,5,6,7",
        croot=tmp_path / "cache",
        hook_dir=tmp_path / "hooks",
        repo_dir=REPO_ROOT,
        nvme_root=tmp_path / "nvme",
        base_env={} if base_env is None else base_env,
    )


def _extract_flag_list(argv: list[str], flag: str) -> list[str]:
    idx = argv.index(flag) + 1
    out: list[str] = []
    while idx < len(argv) and not str(argv[idx]).startswith("--"):
        out.append(argv[idx])
        idx += 1
    return out


# ---------------------------------------------------------------------------
# 1. Backward-Compatible Defaults & Anti-Drift Guardrails
# ---------------------------------------------------------------------------


def test_defaults_backward_compatible_with_anti_drift_guardrails(tmp_path: Path):
    ap = runner.build_arg_parser()
    args = ap.parse_args(["--arm-name", "default_arm"])

    assert args.preset is None
    assert args.v2_speed_bundle is False
    assert args.dense_cg_ladder is False
    assert args.cuda_graph_bs is None
    assert args.mtp_fp8_draft is None
    assert args.enable_gdn_short_extend is False
    assert args.force_stream_interval == 0
    assert args.mamba_skip_decode_lock is False
    assert args.detokenizer_worker_num == 0
    assert args.enable_priority_scheduling is False
    assert args.enable_input_ids_passthrough is False
    assert args.enable_edf_priority is False
    assert args.max_prefill_tokens == 32768
    assert args.enforce_disable_flashinfer_allreduce_fusion is True
    assert args.mamba_ratio == 0.25

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        argv = runner.build_sglang_argv(args, tp_size=4)
    assert caught == []

    # Anti-drift guardrails always explicit by default
    assert "--enforce-disable-flashinfer-allreduce-fusion" in argv
    assert argv[argv.index("--max-prefill-tokens") + 1] == "32768"
    assert argv[argv.index("--mamba-full-memory-ratio") + 1] == "0.25"

    # Opt-in flags omitted by default
    for absent in (
        "--cuda-graph-bs",
        "--detokenizer-worker-num",
        "--enable-priority-scheduling",
        "--schedule-low-priority-values-first",
        "--disable-priority-preemption",
    ):
        assert absent not in argv

    env, _ = _make_server_env(args, tmp_path)
    for k in (
        *runner.V2_SPEED_BUNDLE_ENV.keys(),
        "SGLANG_FORCE_STREAM_INTERVAL",
        "SGLANG_OPT_MAMBA_SKIP_DECODE_LOCK",
    ):
        assert k not in env

    rtr_argv = runner.build_router_argv(
        args,
        router_port=18090,
        replica_ports=[18290],
        out_dir=tmp_path,
        repo_dir=REPO_ROOT,
    )
    assert "--enable-input-ids-passthrough" not in rtr_argv
    assert "--enable-edf-priority" not in rtr_argv


# ---------------------------------------------------------------------------
# 2. Dense CUDA Graph Batch-Size Ladder & Explicit --cuda-graph-bs Override
# ---------------------------------------------------------------------------


def test_dense_cg_ladder_clipping_and_explicit_override():
    assert runner.DENSE_CG_BS_LADDER == (
        1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 20, 24, 28, 32, 36, 40, 44, 48, 52, 56, 60, 64
    )

    ap = runner.build_arg_parser()

    # Default max_running_requests=36 clips ladder to <= 36 (closing 3,5,6,7 and 36 holes)
    args_36 = ap.parse_args(["--arm-name", "cg36", "--dense-cg-ladder"])
    argv_36 = runner.build_sglang_argv(args_36, tp_size=4)
    assert _extract_flag_list(argv_36, "--cuda-graph-bs") == [
        "1", "2", "3", "4", "5", "6", "7", "8", "10", "12", "14", "16", "20", "24", "28", "32", "36"
    ]

    # max_running_requests=48 closes 32->40 hole as well
    args_48 = ap.parse_args(["--arm-name", "cg48", "--dense-cg-ladder", "--max-running-requests", "48"])
    argv_48 = runner.build_sglang_argv(args_48, tp_size=4)
    assert _extract_flag_list(argv_48, "--cuda-graph-bs") == [
        "1", "2", "3", "4", "5", "6", "7", "8", "10", "12", "14", "16", "20", "24", "28", "32", "36", "40", "44", "48"
    ]

    # max_running_requests=0 (uncapped) emits full 24-bucket ladder through 64
    args_full = ap.parse_args(["--arm-name", "cg64", "--dense-cg-ladder", "--max-running-requests", "0"])
    argv_full = runner.build_sglang_argv(args_full, tp_size=4)
    assert _extract_flag_list(argv_full, "--cuda-graph-bs") == [str(x) for x in runner.DENSE_CG_BS_LADDER]

    # Explicit --cuda-graph-bs ALWAYS wins over --dense-cg-ladder
    args_exp = ap.parse_args(
        ["--arm-name", "cg_exp", "--dense-cg-ladder", "--cuda-graph-bs", "1, 2, 4, 8, 16"]
    )
    argv_exp = runner.build_sglang_argv(args_exp, tp_size=4)
    assert _extract_flag_list(argv_exp, "--cuda-graph-bs") == ["1", "2", "4", "8", "16"]

    # Explicit --sglang-extra-arg=--cuda-graph-bs-decode avoids duplication
    args_extra = ap.parse_args(
        [
            "--arm-name",
            "cg_extra",
            "--dense-cg-ladder",
            "--sglang-extra-arg=--cuda-graph-bs-decode=1",
        ]
    )
    argv_extra = runner.build_sglang_argv(args_extra, tp_size=4)
    assert "--cuda-graph-bs" not in argv_extra
    assert "--cuda-graph-bs-decode=1" in argv_extra

    # Invalid buckets rejected
    with pytest.raises(ValueError, match="--cuda-graph-bs"):
        runner.build_sglang_argv(
            ap.parse_args(["--arm-name", "bad_cg", "--cuda-graph-bs", "1 0 4"]),
            tp_size=4,
        )


# ---------------------------------------------------------------------------
# 3. V2 Speed Bundle, MTP FP8 Draft, and GDN Short-Extend Controls
# ---------------------------------------------------------------------------


def test_v2_speed_bundle_env_and_overrides(tmp_path: Path):
    ap = runner.build_arg_parser()
    args = ap.parse_args(["--arm-name", "v2_arm", "--v2-speed-bundle"])

    # Even with stale inherited shell vars, V2 bundle enforces exact safe defaults
    stale_shell = {
        "SGLANG_SPARSE_NATIVE_FA3_GQA": "1",
        "SGLANG_GDN_SHORT_EXTEND": "1",
        "SGLANG_GDN_SHORT_EXTEND_V3": "1",
        "SGLANG_FASTPATH_FP8_NORM_CUTE": "1",
    }
    env, _ = _make_server_env(args, tmp_path, base_env=stale_shell)
    assert env["SGLANG_FASTPATH_FP8_NORM_CUTE"] == "0"
    assert env["SGLANG_FASTPATH_MTP_FP8_DRAFT"] == "layer_only"
    assert env["SGLANG_FASTPATH_GDN_FAST_BA"] == "1"
    assert env["SGLANG_FASTPATH_TRACK_FOLD_V2"] == "1"
    assert env["SGLANG_GDN_VERIFY_V7"] == "1"
    assert env["SGLANG_SPARSE_NATIVE_FA3_GQA"] == "0"
    assert env["SGLANG_GDN_SHORT_EXTEND"] == "0"
    assert env["SGLANG_GDN_SHORT_EXTEND_V3"] == "0"

    # --mtp-fp8-draft choices override bundle default and also work standalone
    for mode in ("off", "lm_head_only", "all"):
        a_m = ap.parse_args(["--arm-name", f"v2_{mode}", "--v2-speed-bundle", "--mtp-fp8-draft", mode])
        e_m, _ = _make_server_env(a_m, tmp_path)
        assert e_m["SGLANG_FASTPATH_MTP_FP8_DRAFT"] == mode

    a_standalone = ap.parse_args(["--arm-name", "mtp_only", "--mtp-fp8-draft", "lm_head_only"])
    e_standalone, _ = _make_server_env(a_standalone, tmp_path)
    assert e_standalone["SGLANG_FASTPATH_MTP_FP8_DRAFT"] == "lm_head_only"
    assert "SGLANG_GDN_VERIFY_V7" not in e_standalone

    # --enable-gdn-short-extend opts in cleanly alongside --v2-speed-bundle
    a_se = ap.parse_args(["--arm-name", "v2_se", "--v2-speed-bundle", "--enable-gdn-short-extend"])
    e_se, _ = _make_server_env(a_se, tmp_path)
    assert e_se["SGLANG_GDN_SHORT_EXTEND"] == "1"
    assert e_se["SGLANG_GDN_SHORT_EXTEND_V3"] == "1"
    assert e_se["SGLANG_SPARSE_NATIVE_FA3_GQA"] == "0"

    # Explicit --env-kv ALWAYS wins over --v2-speed-bundle and CLI toggles
    a_kv = ap.parse_args(
        [
            "--arm-name",
            "v2_kv",
            "--v2-speed-bundle",
            "--enable-gdn-short-extend",
            "--env-kv",
            "SGLANG_GDN_VERIFY_V7=0",
            "--env-kv",
            "SGLANG_FASTPATH_MTP_FP8_DRAFT=lm_head_only",
            "--env-kv",
            "SGLANG_GDN_SHORT_EXTEND_V3=0",
        ]
    )
    e_kv, _ = _make_server_env(a_kv, tmp_path)
    assert e_kv["SGLANG_GDN_VERIFY_V7"] == "0"
    assert e_kv["SGLANG_FASTPATH_MTP_FP8_DRAFT"] == "lm_head_only"
    assert e_kv["SGLANG_GDN_SHORT_EXTEND"] == "1"
    assert e_kv["SGLANG_GDN_SHORT_EXTEND_V3"] == "0"


# ---------------------------------------------------------------------------
# 4. Native SGLang Serving Flags & Router Passthrough Verification
# ---------------------------------------------------------------------------


def test_native_serving_flags_and_router_passthrough(tmp_path: Path):
    ap = runner.build_arg_parser()
    args = ap.parse_args(
        [
            "--arm-name",
            "native_flags",
            "--force-stream-interval",
            "100000",
            "--mamba-skip-decode-lock",
            "--detokenizer-worker-num",
            "4",
            "--enable-priority-scheduling",
            "--enable-input-ids-passthrough",
            "--enable-edf-priority",
            "--max-prefill-tokens",
            "65536",
        ]
    )
    argv = runner.build_sglang_argv(args, tp_size=4)
    assert argv[argv.index("--detokenizer-worker-num") + 1] == "4"
    assert argv[argv.index("--max-prefill-tokens") + 1] == "65536"
    assert "--enable-priority-scheduling" in argv
    assert "--schedule-low-priority-values-first" in argv
    assert "--disable-priority-preemption" in argv
    assert "--enforce-disable-flashinfer-allreduce-fusion" in argv

    env, _ = _make_server_env(args, tmp_path)
    assert env["SGLANG_FORCE_STREAM_INTERVAL"] == "100000"
    assert env["SGLANG_OPT_MAMBA_SKIP_DECODE_LOCK"] == "1"

    rtr_argv = runner.build_router_argv(
        args,
        router_port=18090,
        replica_ports=[18290],
        out_dir=tmp_path,
        repo_dir=REPO_ROOT,
    )
    assert "--enable-input-ids-passthrough" in rtr_argv
    assert "--enable-edf-priority" in rtr_argv

    # Verify the forwarded router flags parse cleanly with local_sticky_openai_router's real parser
    rtr_parser = router_mod.build_arg_parser()
    rtr_cli_tail = rtr_argv[rtr_argv.index("--host") :]
    parsed_rtr = rtr_parser.parse_args(rtr_cli_tail)
    assert parsed_rtr.enable_input_ids_passthrough is True
    assert parsed_rtr.enable_edf_priority is True


# ---------------------------------------------------------------------------
# 5. Anti-Drift Guardrails (mamba_full_memory_ratio < 0.25 & AR Fusion)
# ---------------------------------------------------------------------------


def test_mamba_ratio_guardrail_and_ar_fusion_override():
    ap = runner.build_arg_parser()

    # Safe values >= 0.25 emit zero warnings
    assert runner.validate_mamba_full_memory_ratio(0.25) == []
    assert runner.validate_mamba_full_memory_ratio(0.40) == []

    # Low ratio via --mamba-ratio or --mamba-full-memory-ratio alias triggers loud warning
    args_low = ap.parse_args(["--arm-name", "low_mamba", "--mamba-full-memory-ratio", "0.15"])
    assert args_low.mamba_ratio == 0.15
    warns = runner.validate_mamba_full_memory_ratio(args_low.mamba_ratio)
    assert len(warns) == 1
    assert "0.15" in warns[0] and "0.25" in warns[0] and "eviction storm" in warns[0]

    with pytest.warns(RuntimeWarning, match="mamba-full-memory-ratio=0.15"):
        argv_low = runner.build_sglang_argv(args_low, tp_size=4)
    assert argv_low[argv_low.index("--mamba-full-memory-ratio") + 1] == "0.15"

    # Low ratio smuggled via --sglang-extra-arg is ALSO caught
    args_extra_low = ap.parse_args(
        [
            "--arm-name",
            "extra_low",
            "--sglang-extra-arg=--mamba-full-memory-ratio=0.10",
        ]
    )
    with pytest.warns(RuntimeWarning, match="mamba-full-memory-ratio=0.1"):
        runner.build_sglang_argv(args_extra_low, tp_size=4)

    # Extra-arg raising ratio back to >= 0.25 clears warning
    assert (
        runner.validate_mamba_full_memory_ratio(
            0.10, extra_args=["--mamba-full-memory-ratio", "0.25"]
        )
        == []
    )

    # Disabling AR fusion guardrail via CLI or --sglang-extra-arg=--enable-flashinfer-allreduce-fusion
    args_no_ar = ap.parse_args(
        ["--arm-name", "no_ar_guard", "--no-enforce-disable-flashinfer-allreduce-fusion"]
    )
    assert "--enforce-disable-flashinfer-allreduce-fusion" not in runner.build_sglang_argv(args_no_ar, tp_size=4)

    args_en_ar = ap.parse_args(
        [
            "--arm-name",
            "en_ar",
            "--sglang-extra-arg=--enable-flashinfer-allreduce-fusion",
        ]
    )
    argv_en_ar = runner.build_sglang_argv(args_en_ar, tp_size=4)
    assert "--enforce-disable-flashinfer-allreduce-fusion" not in argv_en_ar
    assert "--enable-flashinfer-allreduce-fusion" in argv_en_ar


# ---------------------------------------------------------------------------
# 6. --preset v2_clean_tb21 & Explicit Override Precedence
# ---------------------------------------------------------------------------


def test_preset_v2_clean_tb21_and_explicit_overrides(tmp_path: Path):
    ap = runner.build_arg_parser()

    # Pure preset enables all 7 Wave 5/6 levers + anti-drift guardrails
    args = ap.parse_args(["--arm-name", "v2_clean_run", "--preset", "v2_clean_tb21"])
    assert args.v2_speed_bundle is True
    assert args.dense_cg_ladder is True
    assert args.force_stream_interval == 100000
    assert args.mamba_skip_decode_lock is True
    assert args.enable_priority_scheduling is True
    assert args.enable_input_ids_passthrough is True
    assert args.enable_edf_priority is True

    argv = runner.build_sglang_argv(args, tp_size=4)
    assert "--enforce-disable-flashinfer-allreduce-fusion" in argv
    assert argv[argv.index("--max-prefill-tokens") + 1] == "32768"
    assert "--enable-priority-scheduling" in argv
    assert "--schedule-low-priority-values-first" in argv
    assert "--disable-priority-preemption" in argv
    assert _extract_flag_list(argv, "--cuda-graph-bs") == [
        "1", "2", "3", "4", "5", "6", "7", "8", "10", "12", "14", "16", "20", "24", "28", "32", "36"
    ]

    env, _ = _make_server_env(args, tmp_path)
    for k, v in runner.V2_SPEED_BUNDLE_ENV.items():
        assert env[k] == v
    assert env["SGLANG_FORCE_STREAM_INTERVAL"] == "100000"
    assert env["SGLANG_OPT_MAMBA_SKIP_DECODE_LOCK"] == "1"

    rtr_argv = runner.build_router_argv(
        args,
        router_port=18090,
        replica_ports=[18290],
        out_dir=tmp_path,
        repo_dir=REPO_ROOT,
    )
    assert "--enable-input-ids-passthrough" in rtr_argv
    assert "--enable-edf-priority" in rtr_argv

    # Explicit overrides take precedence without disabling unrelated preset levers
    args_ov = ap.parse_args(
        [
            "--arm-name",
            "v2_clean_override",
            "--preset",
            "v2_clean_tb21",
            "--no-dense-cg-ladder",
            "--force-stream-interval",
            "0",
            "--no-mamba-skip-decode-lock",
            "--no-enable-edf-priority",
            "--mtp-fp8-draft",
            "lm_head_only",
            "--enable-gdn-short-extend",
            "--env-kv",
            "SGLANG_GDN_VERIFY_V7=0",
        ]
    )
    assert args_ov.v2_speed_bundle is True
    assert args_ov.dense_cg_ladder is False
    assert args_ov.force_stream_interval == 0
    assert args_ov.mamba_skip_decode_lock is False
    assert args_ov.enable_priority_scheduling is True
    assert args_ov.enable_input_ids_passthrough is True
    assert args_ov.enable_edf_priority is False

    argv_ov = runner.build_sglang_argv(args_ov, tp_size=4)
    assert "--cuda-graph-bs" not in argv_ov
    assert "--enable-priority-scheduling" in argv_ov

    env_ov, _ = _make_server_env(args_ov, tmp_path)
    assert env_ov["SGLANG_FASTPATH_FP8_NORM_CUTE"] == "0"
    assert env_ov["SGLANG_FASTPATH_MTP_FP8_DRAFT"] == "lm_head_only"
    assert env_ov["SGLANG_FASTPATH_GDN_FAST_BA"] == "1"
    assert env_ov["SGLANG_GDN_VERIFY_V7"] == "0"
    assert env_ov["SGLANG_GDN_SHORT_EXTEND"] == "1"
    assert env_ov["SGLANG_GDN_SHORT_EXTEND_V3"] == "1"
    assert "SGLANG_FORCE_STREAM_INTERVAL" not in env_ov
    assert "SGLANG_OPT_MAMBA_SKIP_DECODE_LOCK" not in env_ov

    rtr_ov = runner.build_router_argv(
        args_ov,
        router_port=18090,
        replica_ports=[18290],
        out_dir=tmp_path,
        repo_dir=REPO_ROOT,
    )
    assert "--enable-input-ids-passthrough" in rtr_ov
    assert "--enable-edf-priority" not in rtr_ov
