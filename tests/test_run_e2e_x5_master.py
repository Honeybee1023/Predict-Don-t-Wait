"""Unit tests for `scripts/run_e2e_x5_master.py` V2 + 5x scaling parity and backwards compatibility."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import types
import warnings

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import run_e2e_x5_master as master  # noqa: E402


EXPECTED_V2_FASTPATH_BUNDLE: dict[str, str] = {
    "SGLANG_QWEN38_FASTPATH": "1",
    "SGLANG_FASTPATH_FP8_QUANT_FUSION": "1",
    "SGLANG_FASTPATH_FP8_NORM_FUSION": "1",
    "SGLANG_FASTPATH_FP8_BF16_ROUND": "1",
    "SGLANG_FASTPATH_FP8_NORM_MAX_M": "512",
    "SGLANG_FASTPATH_FP8_NORM_CUTE": "0",
    "SGLANG_FASTPATH_MTP_FP8_DRAFT": "layer_only",
    "SGLANG_FASTPATH_GDN_FAST_BA": "1",
    "SGLANG_FASTPATH_TRACK_FOLD_V2": "1",
    "SGLANG_FASTPATH_PRUNE_DRAFT_EXTEND_LM_HEAD": "1",
    "SGLANG_FASTPATH_DRAFT_EXTEND_CG": "1",
    "SGLANG_FASTPATH_DEEPGEMM_PDL": "1",
    "SGLANG_FASTPATH_FAST_GDN_FOLD": "0",
    "SGLANG_FASTPATH_ZEROCOPY_GDN_VERIFY": "1",
    "SGLANG_FASTPATH_SHARD_GREEDY_VERIFY": "1",
    "SGLANG_FASTPATH_SHARD_VERIFY_TOPK": "1",
    "SGLANG_FASTPATH_SHARD_VERIFY_TOPP": "1",
    "SGLANG_FASTPATH_SHARD_MTP_LOGITS": "1",
    "SGLANG_FASTPATH_SHARD_MTP_FC": "1",
    "SGLANG_GDN_DEFERRED_COMMIT": "1",
    "SGLANG_GDN_VERIFY_CUDA": "1",
    "SGLANG_GDN_VERIFY_V6": "1",
    "SGLANG_GDN_VERIFY_V7": "1",
    "SGLANG_MAMBA_SYNCFREE_TRACK_INDICES": "1",
    "SGLANG_EAGLE_SYNCFREE_H2D": "1",
    "SGLANG_EAGLE_FAST_DRAFT_EXTEND": "1",
    "SGLANG_EAGLE_ZEROALLOC_SAMPLE": "0",
    "SGLANG_GDN_SYNCFREE_CHUNK_META": "1",
    "SGLANG_MAMBA_LAZY_SYNCFREE_TRACK": "1",
    "SGLANG_EAGLE_STATIC_CHAIN_FASTPATH": "1",
    "SGLANG_SPARSE_NATIVE_FA3_GQA": "0",
    "SGLANG_GDN_SHORT_EXTEND": "0",
    "SGLANG_GDN_SHORT_EXTEND_V3": "0",
}

EXPECTED_D32_S3_ENV: dict[str, str] = {
    "SGLANG_SPARSE_IK_FP8": "1",
    "SGLANG_SPARSE_D32_ACC_FP16": "1",
    "SGLANG_SPARSE_D32_CUDA_CTAS": "400",
    "SGLANG_SPARSE_IK_FP8_STATIC_SCALE": "0.03125",
    "SGLANG_SPARSE_WGMMA_V3": "1",
    "SGLANG_SPARSE_FAST_MAP_POS": "1",
    "SGLANG_SPARSE_C2F_TOPK": "1",
    "SGLANG_SPARSE_C2F_G": "16",
    "SGLANG_SPARSE_C2F_CAND": "8192",
    "SGLANG_SPARSE_FUSED_ADAPTER": "1",
    "SGLANG_SPARSE_ADAPTER_FOLD_NORM": "1",
    "SGLANG_SPARSE_PREDICTIVE_SHIFT": "3",
    "SGLANG_SPARSE_SYNC_ONLY_SLICE": "1",
    "SGLANG_SPARSE_SYNC_MODE": "s3_ar",
    "SGLANG_SPARSE_SYNC_JOIN_BEFORE_GEMM": "0",
    "SGLANG_SPARSE_SYNC_SLICE_CTAS": "400",
    "SGLANG_SPARSE_SYNC_GREEN_AR_SMS": "32",
    "SGLANG_SPARSE_AR_GREEN_SPLIT_LN": "1",
    "SGLANG_SPARSE_DOWN_PROJ_AR_OVERLAP": "1",
    "SGLANG_SPARSE_DEFER_K_SCATTER_TO_OPROJ_AR": "1",
}

EXPECTED_D128_S1_ENV: dict[str, str] = {
    "SGLANG_SPARSE_IK_FP8": "1",
    "SGLANG_SPARSE_D32_ACC_FP16": "0",
    "SGLANG_SPARSE_WGMMA_V3": "0",
    "SGLANG_SPARSE_C2F_TOPK": "0",
    "SGLANG_SPARSE_FUSED_ADAPTER": "0",
    "SGLANG_SPARSE_ADAPTER_FOLD_NORM": "0",
    "SGLANG_SPARSE_PREDICTIVE_SHIFT": "1",
    "SGLANG_SPARSE_SYNC_ONLY_SLICE": "0",
}


def _flag_value(argv: list[str], flag: str) -> str:
    idx = argv.index(flag)
    return argv[idx + 1]


def _flag_values(argv: list[str], flag: str) -> list[str]:
    idx = argv.index(flag) + 1
    out: list[str] = []
    while idx < len(argv) and not argv[idx].startswith("--"):
        out.append(argv[idx])
        idx += 1
    return out


# ---------------------------------------------------------------------------
# 1. Legacy backwards compatibility
# ---------------------------------------------------------------------------


def test_legacy_sglang_ar_backwards_compatibility(tmp_path: Path) -> None:
    ap = master.build_arg_parser()
    args = ap.parse_args([])
    spec = master.resolve_arm_spec("sglang_fp8_ar")

    env, _ = master.build_sglang_server_env(
        spec,
        args=args,
        gpus="0,1",
        croot=tmp_path / "cache",
        hook_dir=tmp_path / "hooks",
        repo_dir=REPO_ROOT,
        nvme_root=tmp_path,
        base_env={"PATH": "/usr/bin"},
    )
    argv = master.build_sglang_server_argv(spec, args=args, port=18100, tp_size=2)

    # No V2 fastpath, scheduler patch, prefill delayer, or PCG fix env vars in legacy mode
    for k in EXPECTED_V2_FASTPATH_BUNDLE:
        assert k not in env
    for k in (
        "SGLANG_UNIFIED_RADIX_SYNCFREE_EVICT",
        "SGLANG_UNIFIED_RADIX_SINGLE_WALK",
        "SGLANG_MAMBA_FIX_BRANCHING_DOUBLE_MISS",
        "SGLANG_PREFILL_DELAYER_FIX",
        "SGLANG_FIX_BREAKABLE_PCG_GDN",
        "SGLANG_OPT_MAMBA_SKIP_DECODE_LOCK",
        "SGLANG_FORCE_STREAM_INTERVAL",
    ):
        assert k not in env
    assert env["PYTHONPATH"].startswith(f"{tmp_path / 'hooks'}:{REPO_ROOT}")

    # Legacy CLI flags intact
    assert _flag_value(argv, "--kv-cache-dtype") == "fp8_e4m3"
    assert _flag_value(argv, "--attention-backend") == "flashinfer"
    assert _flag_value(argv, "--chunked-prefill-size") == "16384"
    assert _flag_value(argv, "--max-mamba-cache-size") == "512"
    assert _flag_value(argv, "--max-running-requests") == "64"
    assert _flag_value(argv, "--cuda-graph-max-bs") == "80"
    assert "--disable-prefill-cuda-graph" in argv
    assert "--mamba-full-memory-ratio" not in argv
    assert "--mamba-max-states-per-path" not in argv
    assert "--tokenizer-worker-num" not in argv
    assert "--cuda-graph-bs" not in argv
    assert "--speculative-algorithm" not in argv
    assert "--enable-priority-scheduling" not in argv
    assert "--enable-prefill-delayer" not in argv
    assert "--enforce-disable-flashinfer-allreduce-fusion" not in argv

    # Legacy router & default jobs stay unchanged
    router_argv = master.build_router_argv(
        rep_ports=[18100, 18101, 18102, 18103],
        backend_type="sglang",
        tok_path="/models/qwen",
        log_dir=tmp_path,
        args=args,
        spec=spec,
        repo_dir=REPO_ROOT,
    )
    assert "--enable-input-ids-passthrough" not in router_argv
    assert "--enable-edf-priority" not in router_argv

    legacy_jobs = master.build_default_jobs(repeats=5, tb21_conc=112, swepro_conc=136)
    tb_arms = [j["arm"] for j in legacy_jobs if j["kind"] == "tb21_x5"]
    assert tb_arms[: len(master.CORE_ARMS_BASELINE_FIRST)] == master.CORE_ARMS_BASELINE_FIRST
    assert any(j["kind"] == "swepro_x5_rollout" for j in legacy_jobs)
    assert any(j["kind"] == "serving_tput" for j in legacy_jobs)


def test_legacy_sglang_dspark_preserves_dspark_flags() -> None:
    ap = master.build_arg_parser()
    args = ap.parse_args([])
    spec = master.resolve_arm_spec("sglang_fp8_dspark")
    argv = master.build_sglang_server_argv(spec, args=args, port=18100, tp_size=2)
    assert _flag_value(argv, "--speculative-algorithm") == "DSPARK"
    assert "--skip-server-warmup" in argv
    assert _flag_value(argv, "--max-running-requests") == "48"
    assert _flag_value(argv, "--cuda-graph-max-bs") == "64"


# ---------------------------------------------------------------------------
# 2. V2 clean TB2.1 preset env bundle + scheduler patches + precedence
# ---------------------------------------------------------------------------


def test_v2_clean_tb21_preset_env_bundle_and_env_kv_override(tmp_path: Path) -> None:
    ap = master.build_arg_parser()
    args = ap.parse_args(
        [
            "--preset",
            "v2_clean_tb21",
            "--env-kv",
            "SGLANG_GDN_VERIFY_V7=0",
            "--env-kv",
            "SGLANG_UNIFIED_RADIX_SYNCFREE_EVICT=0",
            "--env-kv",
            "CUSTOM_PROBE=abc=123",
        ]
    )
    spec = master.resolve_arm_spec("sglang_fp8_v2_dense")
    env, explicit_keys = master.build_sglang_server_env(
        spec,
        args=args,
        gpus="0,1,2,3",
        croot=tmp_path / "cache",
        hook_dir=tmp_path / "hooks",
        repo_dir=REPO_ROOT,
        nvme_root=tmp_path,
        base_env={"PATH": "/usr/bin"},
    )

    assert "SGLANG_GDN_VERIFY_V7" in explicit_keys
    assert env["CUSTOM_PROBE"] == "abc=123"
    for k, expected_v in EXPECTED_V2_FASTPATH_BUNDLE.items():
        if k == "SGLANG_GDN_VERIFY_V7":
            assert env[k] == "0"
        else:
            assert env[k] == expected_v, f"mismatch for {k}: got {env.get(k)!r}"

    # Scheduler & runtime optimization env vars
    assert env["SGLANG_FORCE_STREAM_INTERVAL"] == "100000"
    assert env["SGLANG_OPT_MAMBA_SKIP_DECODE_LOCK"] == "1"
    assert env["SGLANG_UNIFIED_RADIX_SYNCFREE_EVICT"] == "0"  # overridden by --env-kv
    assert env["SGLANG_UNIFIED_RADIX_SINGLE_WALK"] == "1"
    assert env["SGLANG_MAMBA_FIX_BRANCHING_DOUBLE_MISS"] == "1"
    # Opt-in flags stay off by default
    assert "SGLANG_PREFILL_DELAYER_FIX" not in env
    assert "SGLANG_FIX_BREAKABLE_PCG_GDN" not in env


def test_v2_arm_spec_inherits_v2_preset_without_cli_preset_flag(tmp_path: Path) -> None:
    ap = master.build_arg_parser()
    args = ap.parse_args([])
    spec = master.resolve_arm_spec("sglang_fp8_v2_dense")
    env, _ = master.build_sglang_server_env(
        spec,
        args=args,
        gpus="0,1,2,3",
        croot=tmp_path / "cache",
        hook_dir=tmp_path / "hooks",
        repo_dir=REPO_ROOT,
        nvme_root=tmp_path,
        base_env={"PATH": "/usr/bin"},
    )
    for k, v in EXPECTED_V2_FASTPATH_BUNDLE.items():
        assert env[k] == v
    assert env["SGLANG_UNIFIED_RADIX_SYNCFREE_EVICT"] == "1"
    assert env["SGLANG_UNIFIED_RADIX_SINGLE_WALK"] == "1"
    assert env["SGLANG_MAMBA_FIX_BRANCHING_DOUBLE_MISS"] == "1"


def test_mtp_fp8_draft_and_gdn_short_extend_flags(tmp_path: Path) -> None:
    ap = master.build_arg_parser()
    args = ap.parse_args(
        [
            "--preset",
            "v2_clean_tb21",
            "--mtp-fp8-draft",
            "off",
            "--enable-gdn-short-extend",
        ]
    )
    spec = master.resolve_arm_spec("sglang_fp8_v2_dense")
    env, _ = master.build_sglang_server_env(
        spec,
        args=args,
        gpus="0,1,2,3",
        croot=tmp_path / "cache",
        hook_dir=tmp_path / "hooks",
        repo_dir=REPO_ROOT,
        nvme_root=tmp_path,
        base_env={"PATH": "/usr/bin"},
    )
    assert env["SGLANG_FASTPATH_MTP_FP8_DRAFT"] == "off"
    assert env["SGLANG_GDN_SHORT_EXTEND"] == "1"
    assert env["SGLANG_GDN_SHORT_EXTEND_V3"] == "1"


# ---------------------------------------------------------------------------
# 3. Opt-in --enable-prefill-delayer
# ---------------------------------------------------------------------------


def test_enable_prefill_delayer_opt_in(tmp_path: Path) -> None:
    ap = master.build_arg_parser()
    spec = master.resolve_arm_spec("sglang_fp8_v2_dense")

    # Default off
    args_off = ap.parse_args(["--preset", "v2_clean_tb21"])
    env_off, _ = master.build_sglang_server_env(
        spec,
        args=args_off,
        gpus="0,1,2,3",
        croot=tmp_path / "c1",
        hook_dir=tmp_path / "h1",
        repo_dir=REPO_ROOT,
        nvme_root=tmp_path,
        base_env={"PATH": "/usr/bin"},
    )
    argv_off = master.build_sglang_server_argv(spec, args=args_off, port=18100, tp_size=4)
    assert "SGLANG_PREFILL_DELAYER_FIX" not in env_off
    assert "--enable-prefill-delayer" not in argv_off

    # Opt-in on
    args_on = ap.parse_args(["--preset", "v2_clean_tb21", "--enable-prefill-delayer"])
    env_on, _ = master.build_sglang_server_env(
        spec,
        args=args_on,
        gpus="0,1,2,3",
        croot=tmp_path / "c2",
        hook_dir=tmp_path / "h2",
        repo_dir=REPO_ROOT,
        nvme_root=tmp_path,
        base_env={"PATH": "/usr/bin"},
    )
    argv_on = master.build_sglang_server_argv(spec, args=args_on, port=18100, tp_size=4)
    assert env_on["SGLANG_PREFILL_DELAYER_FIX"] == "1"
    assert "--enable-prefill-delayer" in argv_on


# ---------------------------------------------------------------------------
# 4. Generated sitecustomize.py runtime execution & ImportError safety
# ---------------------------------------------------------------------------


def _exec_sitecustomize(
    site_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    synth_sglang_root: Path,
    import_targets: tuple[str, ...],
    env_overrides: dict[str, str],
    available_modules: dict[str, types.ModuleType],
) -> None:
    from sparseattn.decode import _sitecustomize_boot as boot_mod

    # Isolate relevant env vars
    for k in (
        "SPARSEATTN_VLLM_CKPT",
        "SGLANG_QWEN38_FASTPATH",
        "SGLANG_QWEN38_SPARSE_CKPT",
        "SGLANG_GDN_DEFERRED_COMMIT",
        "SGLANG_GDN_SHORT_EXTEND",
        "SGLANG_FIX_BREAKABLE_PCG_GDN",
        "TB21_REPORT_HOOKS",
    ):
        monkeypatch.delenv(k, raising=False)
    for k, v in env_overrides.items():
        monkeypatch.setenv(k, v)

    monkeypatch.syspath_prepend(str(synth_sglang_root))
    for mod_name in (
        "sparseattn.decode.sglang_qwen38_fastpath",
        "sparseattn.decode.sglang_qwen38_sparse",
        "sparseattn.decode.gdn_deferred_commit",
        "sparseattn.decode.gdn_short_extend",
        "sparseattn.decode.sglang_breakable_pcg_fix",
        "sparseattn.decode.sglang_scheduler_patches",
    ):
        if mod_name in available_modules:
            monkeypatch.setitem(sys.modules, mod_name, available_modules[mod_name])
        else:
            monkeypatch.setitem(sys.modules, mod_name, None)  # type: ignore[arg-type]

    def _clear_sglang() -> None:
        for mod_name in list(sys.modules):
            if mod_name == "sglang" or mod_name.startswith("sglang."):
                sys.modules.pop(mod_name, None)

    boot_mod._reset_lazy_sglang_hooks_for_testing()
    _clear_sglang()
    try:
        code = compile(site_path.read_text(encoding="utf-8"), str(site_path), "exec")
        ns: dict[str, object] = {}
        exec(code, ns, ns)
        for target in import_targets:
            importlib.import_module(target)
    finally:
        boot_mod._reset_lazy_sglang_hooks_for_testing()
        _clear_sglang()


def test_sitecustomize_unconditional_scheduler_and_optional_pcg_hooks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    hook_dir = master.ensure_sglang_sitecustomize(tmp_path / "hooks")
    site_file = hook_dir / "sitecustomize.py"
    assert site_file.is_file()
    src = site_file.read_text(encoding="utf-8")
    assert len(src.splitlines()) < 15
    assert "install_lazy_boot" in src
    assert "SPARSEATTN_VLLM_CKPT" not in src

    # Backwards-compatible alias writes identical source
    compat_dir = master.ensure_sparse_sitecustomize(tmp_path / "compat_hooks")
    assert (compat_dir / "sitecustomize.py").read_text(encoding="utf-8") == src

    # Synthetic disk-backed sglang package tree for lazy PathFinder interception
    synth_root = tmp_path / "synth_sglang"
    for rel in (
        "sglang/__init__.py",
        "sglang/srt/__init__.py",
        "sglang/srt/model_executor/__init__.py",
        "sglang/srt/model_executor/model_runner.py",
        "sglang/srt/mem_cache/__init__.py",
        "sglang/srt/mem_cache/unified_radix_cache.py",
        "sglang/srt/managers/__init__.py",
        "sglang/srt/managers/scheduler.py",
    ):
        p = synth_root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("LOADED = True\n", encoding="utf-8")

    calls: list[str] = []

    def _mk_mod(mod_name: str, fn_name: str) -> types.ModuleType:
        m = types.ModuleType(mod_name)
        setattr(m, fn_name, lambda: calls.append(fn_name))
        return m

    mods = {
        "sparseattn.decode.sglang_scheduler_patches": _mk_mod(
            "sparseattn.decode.sglang_scheduler_patches", "install_sglang_scheduler_patches"
        ),
        "sparseattn.decode.sglang_breakable_pcg_fix": _mk_mod(
            "sparseattn.decode.sglang_breakable_pcg_fix", "install_breakable_pcg_gdn_fix"
        ),
        "sparseattn.decode.sglang_qwen38_fastpath": _mk_mod(
            "sparseattn.decode.sglang_qwen38_fastpath", "install_sglang_qwen38_fastpath"
        ),
        "sparseattn.decode.sglang_qwen38_sparse": _mk_mod(
            "sparseattn.decode.sglang_qwen38_sparse", "install_sglang_qwen38_sparse_patch"
        ),
        "sparseattn.decode.gdn_deferred_commit": _mk_mod(
            "sparseattn.decode.gdn_deferred_commit", "install_gdn_deferred_commit"
        ),
        "sparseattn.decode.gdn_short_extend": _mk_mod(
            "sparseattn.decode.gdn_short_extend", "install_gdn_short_extend"
        ),
    }

    # Case 0: CPU worker (no sglang.srt.* imported) -> ZERO hooks fire even when all env flags are set
    _exec_sitecustomize(
        site_file,
        monkeypatch,
        synth_sglang_root=synth_root,
        import_targets=(),
        env_overrides={
            "SGLANG_QWEN38_FASTPATH": "1",
            "SGLANG_QWEN38_SPARSE_CKPT": "/tmp/ckpt.pt",
            "SGLANG_GDN_DEFERRED_COMMIT": "1",
            "SGLANG_GDN_SHORT_EXTEND": "1",
            "SGLANG_FIX_BREAKABLE_PCG_GDN": "1",
        },
        available_modules=mods,
    )
    assert calls == []

    # Case A: No env vars + importing model_runner & scheduler -> unconditionally installs scheduler patches only
    _exec_sitecustomize(
        site_file,
        monkeypatch,
        synth_sglang_root=synth_root,
        import_targets=(
            "sglang.srt.model_executor.model_runner",
            "sglang.srt.managers.scheduler",
        ),
        env_overrides={},
        available_modules=mods,
    )
    assert calls == ["install_sglang_scheduler_patches"]

    # Case B: fastpath + sparse + deferred_commit + short_extend + PCG fix + scheduler
    calls.clear()
    _exec_sitecustomize(
        site_file,
        monkeypatch,
        synth_sglang_root=synth_root,
        import_targets=(
            "sglang.srt.model_executor.model_runner",
            "sglang.srt.managers.scheduler",
        ),
        env_overrides={
            "SGLANG_QWEN38_FASTPATH": "1",
            "SGLANG_QWEN38_SPARSE_CKPT": "/tmp/ckpt.pt",
            "SGLANG_GDN_DEFERRED_COMMIT": "1",
            "SGLANG_GDN_SHORT_EXTEND": "1",
            "SGLANG_FIX_BREAKABLE_PCG_GDN": "1",
        },
        available_modules=mods,
    )
    assert calls == [
        "install_sglang_qwen38_fastpath",
        "install_sglang_qwen38_sparse_patch",
        "install_gdn_deferred_commit",
        "install_gdn_short_extend",
        "install_breakable_pcg_gdn_fix",
        "install_sglang_scheduler_patches",
    ]

    # Case C: Missing optional scheduler_patches / breakable_pcg_fix -> ImportError safely ignored (no os._exit!)
    calls.clear()
    monkeypatch.setattr("os._exit", lambda code: (_ for _ in ()).throw(AssertionError(f"unexpected os._exit({code})")))
    _exec_sitecustomize(
        site_file,
        monkeypatch,
        synth_sglang_root=synth_root,
        import_targets=(
            "sglang.srt.model_executor.model_runner",
            "sglang.srt.managers.scheduler",
        ),
        env_overrides={"SGLANG_FIX_BREAKABLE_PCG_GDN": "1"},
        available_modules={},  # Both scheduler_patches & breakable_pcg_fix raise ImportError
    )
    assert calls == []


# ---------------------------------------------------------------------------
# 5. SGLang CLI flags under v2_clean_tb21 (Mamba, tokenizer, CG ladder, EAGLE, priority)
# ---------------------------------------------------------------------------


def test_v2_clean_tb21_sglang_cli_flags_and_dense_cg_ladder() -> None:
    ap = master.build_arg_parser()
    args = ap.parse_args(["--preset", "v2_clean_tb21"])
    spec = master.resolve_arm_spec("sglang_fp8_v2_dense")
    argv = master.build_sglang_server_argv(spec, args=args, port=18100, tp_size=4)

    assert _flag_value(argv, "--tp-size") == "4"
    assert _flag_value(argv, "--kv-cache-dtype") == "bf16"
    assert _flag_value(argv, "--attention-backend") == "flashinfer"
    assert _flag_value(argv, "--dtype") == "bfloat16"
    assert _flag_value(argv, "--mm-feature-transport") == "cpu"
    assert _flag_value(argv, "--chunked-prefill-size") == "32768"
    assert _flag_value(argv, "--max-prefill-tokens") == "32768"
    assert _flag_value(argv, "--max-running-requests") == "36"
    assert _flag_value(argv, "--mem-fraction-static") == "0.8"
    assert _flag_value(argv, "--mamba-full-memory-ratio") == "0.3"
    assert "--max-mamba-cache-size" not in argv
    assert _flag_value(argv, "--mamba-max-states-per-path") == "1"
    assert _flag_value(argv, "--tokenizer-worker-num") == "2"
    assert "--enforce-disable-flashinfer-allreduce-fusion" in argv
    assert "--disable-prefill-cuda-graph" in argv

    # Dense CG ladder clipped to max_running_requests=36
    expected_ladder = [str(bs) for bs in master.DENSE_CG_BS_LADDER if bs <= 36]
    assert _flag_values(argv, "--cuda-graph-bs") == expected_ladder
    assert "--cuda-graph-max-bs" not in argv

    # EAGLE / MTP3 + linear replayssm spec
    assert _flag_value(argv, "--speculative-algorithm") == "EAGLE"
    assert _flag_value(argv, "--speculative-num-steps") == "3"
    assert _flag_value(argv, "--speculative-eagle-topk") == "1"
    assert _flag_value(argv, "--speculative-num-draft-tokens") == "4"
    assert "--enable-linear-replayssm-spec" in argv

    # Priority scheduling
    assert "--enable-priority-scheduling" in argv
    assert "--schedule-low-priority-values-first" in argv
    assert "--disable-priority-preemption" in argv


def test_sglang_cli_overrides_and_mamba_ratio_warning() -> None:
    ap = master.build_arg_parser()
    spec = master.resolve_arm_spec("sglang_fp8_v2_dense")

    # Explicit --cuda-graph-bs, --no-eagle, --tokenizer-worker-num 0, --mamba-max-states-per-path 0
    args = ap.parse_args(
        [
            "--preset",
            "v2_clean_tb21",
            "--cuda-graph-bs",
            "1,2,4,8",
            "--no-eagle",
            "--tokenizer-worker-num",
            "0",
            "--mamba-max-states-per-path",
            "0",
            "--mamba-ratio",
            "0.20",
        ]
    )
    with pytest.warns(RuntimeWarning, match=r"0\.25"):
        argv = master.build_sglang_server_argv(spec, args=args, port=18100, tp_size=4)

    assert _flag_values(argv, "--cuda-graph-bs") == ["1", "2", "4", "8"]
    assert "--speculative-algorithm" not in argv
    assert "--tokenizer-worker-num" not in argv
    assert "--mamba-max-states-per-path" not in argv
    assert _flag_value(argv, "--mamba-full-memory-ratio") == "0.2"

    # Passthrough alone auto-selects tokenizer-worker-num=2, explicit value overrides
    legacy_spec = master.resolve_arm_spec("sglang_fp8_ar")
    args_pt = ap.parse_args(["--enable-input-ids-passthrough"])
    argv_pt = master.build_sglang_server_argv(legacy_spec, args=args_pt, port=18100, tp_size=2)
    assert _flag_value(argv_pt, "--tokenizer-worker-num") == "2"

    args_pt_custom = ap.parse_args(["--enable-input-ids-passthrough", "--tokenizer-worker-num", "4"])
    argv_pt_custom = master.build_sglang_server_argv(legacy_spec, args=args_pt_custom, port=18100, tp_size=2)
    assert _flag_value(argv_pt_custom, "--tokenizer-worker-num") == "4"


# ---------------------------------------------------------------------------
# 6. Sparse attention CLI & V2 arm profiles (d32_s3 vs d128_s1)
# ---------------------------------------------------------------------------


def test_sparse_d32_s3_arm_exact_env_and_driver_forwarding(tmp_path: Path) -> None:
    ap = master.build_arg_parser()
    args = ap.parse_args(["--preset", "v2_clean_tb21"])
    spec = master.resolve_arm_spec("sglang_fp8_v2_sparse_d32_s3")
    assert spec["dp_size"] == 2 and spec["tp_size"] == 4

    env, _ = master.build_sglang_server_env(
        spec,
        args=args,
        gpus="0,1,2,3",
        croot=tmp_path / "cache",
        hook_dir=tmp_path / "hooks",
        repo_dir=REPO_ROOT,
        nvme_root=tmp_path,
        log_dir=tmp_path / "logs",
        rep_idx=0,
        base_env={"PATH": "/usr/bin"},
    )
    argv = master.build_sglang_server_argv(spec, args=args, port=18100, tp_size=4)

    for k, v in EXPECTED_D32_S3_ENV.items():
        assert env[k] == v, f"d32_s3 mismatch on {k}: got {env.get(k)!r}, expected {v!r}"
    assert env["SGLANG_QWEN38_SPARSE_CKPT"] == master.SPARSE_CKPT
    assert env["SGLANG_QWEN38_SPARSE_K"] == "3072"
    assert env["SGLANG_SPARSE_SINK_TOKENS"] == "1024"
    assert env["SGLANG_SPARSE_LOCAL_WINDOW"] == "512"
    assert env["SGLANG_QWEN38_SPARSE_STATS_DIR"] == str(tmp_path / "logs" / "sparse_stats_rep0")
    assert _flag_value(argv, "--attention-backend") == "fa3"

    drv_cmd = master.build_tb21_driver_argv(
        out_dir=tmp_path / "out",
        arm="sglang_fp8_v2_sparse_d32_s3",
        repeats=5,
        concurrency=80,
        args=args,
        spec=spec,
        repo_dir=REPO_ROOT,
        persist_e2e_root=tmp_path,
    )
    assert _flag_value(drv_cmd, "--sparse-ckpt") == master.SPARSE_CKPT
    assert _flag_value(drv_cmd, "--sparse-arch") == "d32_s3"
    assert _flag_value(drv_cmd, "--sparse-k") == "3072"
    assert _flag_value(drv_cmd, "--sparse-sink") == "1024"
    assert _flag_value(drv_cmd, "--sparse-local") == "512"


def test_sparse_d128_s1_arm_exact_env_and_driver_forwarding(tmp_path: Path) -> None:
    ap = master.build_arg_parser()
    args = ap.parse_args(["--preset", "v2_clean_tb21"])
    spec = master.resolve_arm_spec("sglang_fp8_v2_sparse_d128_s1")
    assert spec["dp_size"] == 2 and spec["tp_size"] == 4
    assert master.SPARSE_CKPT == "/tmp/pdw/checkpoints/l4_d128_polished_45M_64k.pt"
    for arm_name, arm_spec in master.ARM_SPECS.items():
        for k, v in arm_spec.items():
            assert "best_27b_indexer.pt" not in str(v), f"stale checkpoint in {arm_name}.{k}: {v}"

    env, _ = master.build_sglang_server_env(
        spec,
        args=args,
        gpus="4,5,6,7",
        croot=tmp_path / "cache",
        hook_dir=tmp_path / "hooks",
        repo_dir=REPO_ROOT,
        nvme_root=tmp_path,
        log_dir=tmp_path / "logs",
        rep_idx=1,
        base_env={"PATH": "/usr/bin"},
    )
    argv = master.build_sglang_server_argv(spec, args=args, port=18101, tp_size=4)

    for k, v in EXPECTED_D128_S1_ENV.items():
        assert env[k] == v, f"d128_s1 mismatch on {k}: got {env.get(k)!r}, expected {v!r}"
    assert env["SGLANG_QWEN38_SPARSE_CKPT"] == "/tmp/pdw/checkpoints/l4_d128_polished_45M_64k.pt"
    assert env["SGLANG_QWEN38_SPARSE_K"] == "2048"
    assert env["SGLANG_SPARSE_SINK_TOKENS"] == "4"
    assert env["SGLANG_SPARSE_LOCAL_WINDOW"] == "124"
    assert "SGLANG_SPARSE_DENSE_ABOVE_LEN" not in env
    # Ensure d32_s3-only keys are not leaked into d128_s1
    assert "SGLANG_SPARSE_SYNC_MODE" not in env
    assert "SGLANG_SPARSE_D32_CUDA_CTAS" not in env
    assert _flag_value(argv, "--attention-backend") == "fa3"
    assert _flag_value(argv, "--page-size") == "64"

    drv_cmd = master.build_tb21_driver_argv(
        out_dir=tmp_path / "out",
        arm="sglang_fp8_v2_sparse_d128_s1",
        repeats=5,
        concurrency=80,
        args=args,
        spec=spec,
        repo_dir=REPO_ROOT,
        persist_e2e_root=tmp_path,
    )
    assert _flag_value(drv_cmd, "--sparse-ckpt") == "/tmp/pdw/checkpoints/l4_d128_polished_45M_64k.pt"
    assert _flag_value(drv_cmd, "--sparse-arch") == "d128_s1"
    assert _flag_value(drv_cmd, "--sparse-k") == "2048"
    assert _flag_value(drv_cmd, "--sparse-sink") == "4"
    assert _flag_value(drv_cmd, "--sparse-local") == "124"
    assert _flag_value(drv_cmd, "--page-size") == "64"
    assert "--sparse-dense-above-len" not in drv_cmd

    # CLI flags remain 100% overridable on sglang_fp8_v2_sparse_d128_s1 (including 0 values)
    args_ovr = ap.parse_args(
        [
            "--preset",
            "v2_clean_tb21",
            "--sparse-ckpt",
            "/tmp/custom_l4.pt",
            "--sparse-k",
            "4096",
            "--sparse-sink",
            "0",
            "--sparse-local",
            "0",
        ]
    )
    env_ovr, _ = master.build_sglang_server_env(
        spec,
        args=args_ovr,
        gpus="4,5,6,7",
        croot=tmp_path / "cache_ovr",
        hook_dir=tmp_path / "hooks_ovr",
        repo_dir=REPO_ROOT,
        nvme_root=tmp_path,
        base_env={"PATH": "/usr/bin"},
    )
    assert env_ovr["SGLANG_QWEN38_SPARSE_CKPT"] == "/tmp/custom_l4.pt"
    assert env_ovr["SGLANG_QWEN38_SPARSE_K"] == "4096"
    assert env_ovr["SGLANG_SPARSE_SINK_TOKENS"] == "0"
    assert env_ovr["SGLANG_SPARSE_LOCAL_WINDOW"] == "0"
    drv_ovr = master.build_tb21_driver_argv(
        out_dir=tmp_path / "out_ovr",
        arm="sglang_fp8_v2_sparse_d128_s1",
        repeats=5,
        concurrency=80,
        args=args_ovr,
        spec=spec,
        repo_dir=REPO_ROOT,
        persist_e2e_root=tmp_path,
    )
    assert _flag_value(drv_ovr, "--sparse-ckpt") == "/tmp/custom_l4.pt"
    assert _flag_value(drv_ovr, "--sparse-k") == "4096"
    assert _flag_value(drv_ovr, "--sparse-sink") == "0"
    assert _flag_value(drv_ovr, "--sparse-local") == "0"


def test_sparse_cli_overrides_on_dense_arm_auto_selects_fa3(tmp_path: Path) -> None:
    ap = master.build_arg_parser()
    args = ap.parse_args(
        [
            "--preset",
            "v2_clean_tb21",
            "--sparse-ckpt",
            "/tmp/custom_w8b_r8.pt",
            "--sparse-arch",
            "d32_s3",
            "--sparse-k",
            "3072",
            "--sparse-sink",
            "1024",
            "--sparse-local",
            "512",
        ]
    )
    spec = master.resolve_arm_spec("sglang_fp8_v2_dense")
    env, _ = master.build_sglang_server_env(
        spec,
        args=args,
        gpus="0,1,2,3",
        croot=tmp_path / "cache",
        hook_dir=tmp_path / "hooks",
        repo_dir=REPO_ROOT,
        nvme_root=tmp_path,
        base_env={"PATH": "/usr/bin"},
    )
    argv = master.build_sglang_server_argv(spec, args=args, port=18100, tp_size=4)

    assert env["SGLANG_QWEN38_SPARSE_CKPT"] == "/tmp/custom_w8b_r8.pt"
    assert env["SGLANG_QWEN38_SPARSE_K"] == "3072"
    assert env["SGLANG_SPARSE_SINK_TOKENS"] == "1024"
    assert env["SGLANG_SPARSE_LOCAL_WINDOW"] == "512"
    assert env["SGLANG_SPARSE_SYNC_MODE"] == "s3_ar"
    # Auto-switched from flashinfer -> fa3 because sparse_ckpt is set
    assert _flag_value(argv, "--attention-backend") == "fa3"


# ---------------------------------------------------------------------------
# 7. --breakable-pcg-bs and 8192 regression guard
# ---------------------------------------------------------------------------


def test_breakable_pcg_bs_safe_and_8192_guard(tmp_path: Path) -> None:
    ap = master.build_arg_parser()
    spec = master.resolve_arm_spec("sglang_fp8_v2_dense")

    # Safe buckets <= 4096: removes --disable-prefill-cuda-graph (even if passed in extra args) & sets env fix
    args_safe = ap.parse_args(
        [
            "--preset",
            "v2_clean_tb21",
            "--breakable-pcg-bs",
            "64 128 256 512 1024 2048 4096",
            "--sglang-extra-arg=--disable-prefill-cuda-graph",
        ]
    )
    env_safe, _ = master.build_sglang_server_env(
        spec,
        args=args_safe,
        gpus="0,1,2,3",
        croot=tmp_path / "c_safe",
        hook_dir=tmp_path / "h_safe",
        repo_dir=REPO_ROOT,
        nvme_root=tmp_path,
        base_env={"PATH": "/usr/bin"},
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        argv_safe = master.build_sglang_server_argv(spec, args=args_safe, port=18100, tp_size=4)
    assert not caught
    assert env_safe["SGLANG_FIX_BREAKABLE_PCG_GDN"] == "1"
    assert "--disable-prefill-cuda-graph" not in argv_safe
    assert _flag_values(argv_safe, "--cuda-graph-bs-prefill") == [
        "64",
        "128",
        "256",
        "512",
        "1024",
        "2048",
        "4096",
    ]

    # Mixed buckets including 8192: warns (+15.6% / +4.24GB) and drops 8192 by default
    args_8192 = ap.parse_args(
        [
            "--preset",
            "v2_clean_tb21",
            "--breakable-pcg-bs",
            "64 256 4096 8192",
        ]
    )
    with pytest.warns(RuntimeWarning, match=r"\+15\.6%.*\+4\.24GB"):
        argv_8192 = master.build_sglang_server_argv(spec, args=args_8192, port=18100, tp_size=4)
    assert _flag_values(argv_8192, "--cuda-graph-bs-prefill") == ["64", "256", "4096"]
    assert "8192" not in argv_8192

    # Only 8192 without --allow-pcg-8192 raises ValueError
    args_only_8192 = ap.parse_args(
        [
            "--preset",
            "v2_clean_tb21",
            "--breakable-pcg-bs",
            "8192",
        ]
    )
    with pytest.warns(RuntimeWarning, match=r"8192"):
        with pytest.raises(ValueError, match=r"8192"):
            master.build_sglang_server_argv(spec, args=args_only_8192, port=18100, tp_size=4)

    # With --allow-pcg-8192: warns AND preserves 8192
    args_allow = ap.parse_args(
        [
            "--preset",
            "v2_clean_tb21",
            "--breakable-pcg-bs",
            "64 4096 8192",
            "--allow-pcg-8192",
        ]
    )
    with pytest.warns(RuntimeWarning, match=r"\+15\.6%.*\+4\.24GB"):
        argv_allow = master.build_sglang_server_argv(spec, args=args_allow, port=18100, tp_size=4)
    assert _flag_values(argv_allow, "--cuda-graph-bs-prefill") == ["64", "4096", "8192"]


# ---------------------------------------------------------------------------
# 8. Router & 5x scaling wiring (2x(TP=4), 445 trials, CPU-heavy cap, wave-K, LPT order)
# ---------------------------------------------------------------------------


def test_router_argv_and_env_stripping(tmp_path: Path) -> None:
    ap = master.build_arg_parser()
    args = ap.parse_args(["--preset", "v2_clean_tb21"])
    spec = master.resolve_arm_spec("sglang_fp8_v2_dense")

    r_argv = master.build_router_argv(
        rep_ports=[18100, 18101],
        backend_type="sglang",
        tok_path="/models/qwen",
        log_dir=tmp_path,
        args=args,
        spec=spec,
        repo_dir=REPO_ROOT,
    )
    assert _flag_value(r_argv, "--routing-policy") == "session_least_kv"
    assert "--enable-input-ids-passthrough" in r_argv
    assert "--enable-edf-priority" in r_argv
    assert _flag_values(r_argv, "--backends") == ["http://127.0.0.1:18100", "http://127.0.0.1:18101"]

    # vLLM backend must NOT receive SGLang-only passthrough / EDF flags
    vllm_r_argv = master.build_router_argv(
        rep_ports=[18100, 18101],
        backend_type="vllm",
        tok_path="/models/qwen",
        log_dir=tmp_path,
        args=args,
        spec=master.resolve_arm_spec("vllm_fp8_dense"),
        repo_dir=REPO_ROOT,
    )
    assert "--enable-input-ids-passthrough" not in vllm_r_argv
    assert "--enable-edf-priority" not in vllm_r_argv

    # Router env strips all worker-hook env vars
    r_env = master.build_router_env(
        repo_dir=REPO_ROOT,
        base_env={
            "PATH": "/usr/bin",
            "SGLANG_QWEN38_FASTPATH": "1",
            "SGLANG_QWEN38_SPARSE_CKPT": "/tmp/ckpt.pt",
            "SGLANG_FIX_BREAKABLE_PCG_GDN": "1",
            "SGLANG_PREFILL_DELAYER_FIX": "1",
            "SGLANG_UNIFIED_RADIX_SYNCFREE_EVICT": "1",
            "SGLANG_UNIFIED_RADIX_SINGLE_WALK": "1",
            "SGLANG_MAMBA_FIX_BRANCHING_DOUBLE_MISS": "1",
            "SPARSEATTN_VLLM_CKPT": "/tmp/vllm.pt",
        },
    )
    for k in master._ROUTER_STRIP_ENV_KEYS:
        assert k not in r_env
    assert r_env["PYTHONPATH"] == str(REPO_ROOT)


def test_straggler_wave_k_guard_cpu_heavy_cap_and_lpt_order(tmp_path: Path) -> None:
    # Guard clamps requested_k > floor(c / repeats) with RuntimeWarning
    with pytest.warns(RuntimeWarning, match=r"Clamping straggler_wave_k from 24 to 12"):
        assert master.compute_safe_straggler_wave_k(64, 5, requested_k=24) == 12

    # Unrequested default caps cleanly at floor(80 / 5) == 16 without warning
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert master.compute_safe_straggler_wave_k(80, 5, requested_k=None) == 16
        assert master.compute_safe_straggler_wave_k(80, 5, requested_k=10) == 10
    assert not caught

    # Floor at 1 when concurrency < repeats
    with pytest.warns(RuntimeWarning, match=r"to 1"):
        assert master.compute_safe_straggler_wave_k(3, 5, requested_k=4) == 1

    # Real repo configs/tb21_order_v2_fp8_lpt.json resolves by default
    resolved = master.resolve_task_order_file(None, repo_dir=REPO_ROOT, persist_e2e_root=tmp_path)
    assert resolved == REPO_ROOT / "configs" / "tb21_order_v2_fp8_lpt.json"
    assert resolved.is_file()

    # 'dynamic' omits static order file
    assert master.resolve_task_order_file("dynamic", repo_dir=REPO_ROOT, persist_e2e_root=tmp_path) is None

    # Driver argv under v2_clean_tb21 wires 5x scaling defaults
    ap = master.build_arg_parser()
    args = ap.parse_args(["--preset", "v2_clean_tb21"])
    assert args.concurrency == 80
    assert args.max_concurrent_cpu_heavy == 8

    spec = master.resolve_arm_spec("sglang_fp8_v2_dense")
    drv_cmd = master.build_tb21_driver_argv(
        out_dir=tmp_path / "tb21_out",
        arm="sglang_fp8_v2_dense",
        repeats=5,
        concurrency=80,
        args=args,
        spec=spec,
        repo_dir=REPO_ROOT,
        persist_e2e_root=tmp_path,
    )
    assert _flag_value(drv_cmd, "--repeats") == "5"
    assert _flag_value(drv_cmd, "--concurrency") == "80"
    assert _flag_value(drv_cmd, "--repeat-schedule") == "straggler_interleaved"
    assert _flag_value(drv_cmd, "--straggler-wave-k") == "16"
    assert _flag_value(drv_cmd, "--max-concurrent-cpu-heavy") == "8"
    assert _flag_value(drv_cmd, "--task-order-file") == str(REPO_ROOT / "configs" / "tb21_order_v2_fp8_lpt.json")

    # --task-order-file dynamic and --max-concurrent-cpu-heavy 0 omit those flags
    args_dyn = ap.parse_args(
        [
            "--preset",
            "v2_clean_tb21",
            "--task-order-file",
            "dynamic",
            "--max-concurrent-cpu-heavy",
            "0",
        ]
    )
    drv_dyn = master.build_tb21_driver_argv(
        out_dir=tmp_path / "tb21_dyn",
        arm="sglang_fp8_v2_dense",
        repeats=5,
        concurrency=80,
        args=args_dyn,
        spec=spec,
        repo_dir=REPO_ROOT,
        persist_e2e_root=tmp_path,
    )
    assert "--task-order-file" not in drv_dyn
    assert "--max-concurrent-cpu-heavy" not in drv_dyn


def test_build_default_jobs_v2_clean_tb21_preset_2x_tp4() -> None:
    jobs = master.build_default_jobs(repeats=5, tb21_conc=80, preset="v2_clean_tb21")
    assert [j["arm"] for j in jobs] == [
        "sglang_fp8_v2_dense",
        "sglang_fp8_v2_sparse_d32_s3",
        "sglang_fp8_v2_sparse_d128_s1",
    ]
    for j in jobs:
        assert j["kind"] == "tb21_x5"
        assert j["repeats"] == 5
        assert j["concurrency"] == 80
        assert j["repeat_schedule"] == "straggler_interleaved"
        assert j["straggler_wave_k"] == 16
        assert j["max_concurrent_cpu_heavy"] == 8
        spec = master.resolve_arm_spec(j["arm"])
        assert spec["dp_size"] == 2
        assert spec["tp_size"] == 4


def test_help_formatting_and_negative_boolean_overrides(tmp_path: Path) -> None:
    ap = master.build_arg_parser()
    help_text = ap.format_help()
    assert "v2_clean_tb21" in help_text
    assert "--breakable-pcg-bs" in help_text
    assert "--enable-prefill-delayer" in help_text

    args = ap.parse_args(
        [
            "--preset",
            "v2_clean_tb21",
            "--no-v2-speed-bundle",
            "--no-dense-cg-ladder",
            "--no-enable-input-ids-passthrough",
            "--no-enable-edf-priority",
            "--no-unified-radix-syncfree-evict",
            "--no-enforce-disable-flashinfer-allreduce-fusion",
        ]
    )
    spec = master.resolve_arm_spec("sglang_fp8_v2_dense")
    env, _ = master.build_sglang_server_env(
        spec,
        args=args,
        gpus="0,1,2,3",
        croot=tmp_path / "c",
        hook_dir=tmp_path / "h",
        repo_dir=REPO_ROOT,
        nvme_root=tmp_path,
        base_env={"PATH": "/usr/bin"},
    )
    argv = master.build_sglang_server_argv(spec, args=args, port=18100, tp_size=4)
    r_argv = master.build_router_argv(
        rep_ports=[18100, 18101],
        backend_type="sglang",
        tok_path="/models/qwen",
        log_dir=tmp_path,
        args=args,
        spec=spec,
        repo_dir=REPO_ROOT,
    )

    assert "SGLANG_QWEN38_FASTPATH" not in env
    assert "SGLANG_UNIFIED_RADIX_SYNCFREE_EVICT" not in env
    assert "--cuda-graph-bs" not in argv
    assert "--cuda-graph-max-bs" in argv
    assert "--enforce-disable-flashinfer-allreduce-fusion" not in argv
    assert "--enable-input-ids-passthrough" not in r_argv
    assert "--enable-edf-priority" not in r_argv


def test_sparse_validation_and_job_straggler_wave_k_clamp(tmp_path: Path) -> None:
    ap = master.build_arg_parser()
    spec = master.resolve_arm_spec("sglang_fp8_v2_dense")

    args_bad_k = ap.parse_args(["--sparse-k", "0"])
    with pytest.raises(ValueError, match=r"--sparse-k"):
        master.build_sglang_server_env(
            spec,
            args=args_bad_k,
            gpus="0,1,2,3",
            croot=tmp_path / "c",
            hook_dir=tmp_path / "h",
            repo_dir=REPO_ROOT,
            nvme_root=tmp_path,
            base_env={"PATH": "/usr/bin"},
        )

    args_bad_sink = ap.parse_args(["--sparse-sink", "-1"])
    with pytest.raises(ValueError, match=r"--sparse-sink"):
        master.build_sglang_server_env(
            spec,
            args=args_bad_sink,
            gpus="0,1,2,3",
            croot=tmp_path / "c",
            hook_dir=tmp_path / "h",
            repo_dir=REPO_ROOT,
            nvme_root=tmp_path,
            base_env={"PATH": "/usr/bin"},
        )

    args_v2 = ap.parse_args(["--preset", "v2_clean_tb21"])
    with pytest.warns(RuntimeWarning, match=r"Clamping straggler_wave_k from 24 to 12"):
        drv_cmd = master.build_tb21_driver_argv(
            out_dir=tmp_path / "tb21_clamp",
            arm="sglang_fp8_v2_dense",
            repeats=5,
            concurrency=64,
            args=args_v2,
            job={"straggler_wave_k": 24, "max_concurrent_cpu_heavy": 6},
            spec=spec,
            repo_dir=REPO_ROOT,
            persist_e2e_root=tmp_path,
        )
    assert _flag_value(drv_cmd, "--straggler-wave-k") == "12"
    assert _flag_value(drv_cmd, "--max-concurrent-cpu-heavy") == "6"


# ---------------------------------------------------------------------------
# 9. V2 bundle parity (master == slot1), router 65536/4096 defaults, & TP crash watch
# ---------------------------------------------------------------------------


def test_master_v2_bundle_exact_parity_with_slot1_and_fp8_fusion(tmp_path: Path) -> None:
    import run_slot1_sglang_tb21_x2 as slot1_runner

    assert master.V2_FASTPATH_BUNDLE_ENV == EXPECTED_V2_FASTPATH_BUNDLE
    assert master.V2_SPEED_BUNDLE_ENV == EXPECTED_V2_FASTPATH_BUNDLE
    assert slot1_runner.V2_FASTPATH_BUNDLE_ENV == EXPECTED_V2_FASTPATH_BUNDLE
    assert slot1_runner.V2_SPEED_BUNDLE_ENV == EXPECTED_V2_FASTPATH_BUNDLE
    assert len(master.V2_FASTPATH_BUNDLE_ENV) == 33
    assert master.V2_FASTPATH_BUNDLE_ENV["SGLANG_EAGLE_ZEROALLOC_SAMPLE"] == "0"
    assert master.V2_FASTPATH_BUNDLE_ENV["SGLANG_MAMBA_LAZY_SYNCFREE_TRACK"] == "1"

    ap = master.build_arg_parser()
    args = ap.parse_args(
        [
            "--preset",
            "v2_clean_tb21",
            "--env-kv",
            "SGLANG_FASTPATH_FP8_QUANT_FUSION=0",
            "--env-kv",
            "SGLANG_FASTPATH_FP8_NORM_MAX_M=256",
        ]
    )
    spec = master.resolve_arm_spec("sglang_fp8_v2_dense")
    env, _ = master.build_sglang_server_env(
        spec,
        args=args,
        gpus="0,1,2,3",
        croot=tmp_path / "c",
        hook_dir=tmp_path / "h",
        repo_dir=REPO_ROOT,
        nvme_root=tmp_path,
        base_env={"PATH": "/usr/bin"},
    )
    assert env["SGLANG_QWEN38_FASTPATH"] == "1"
    assert env["SGLANG_GDN_DEFERRED_COMMIT"] == "1"
    assert env["SGLANG_GDN_VERIFY_CUDA"] == "1"
    assert env["SGLANG_FASTPATH_DRAFT_EXTEND_CG"] == "1"
    assert env["SGLANG_FASTPATH_FP8_NORM_FUSION"] == "1"
    assert env["SGLANG_FASTPATH_FP8_BF16_ROUND"] == "1"
    # --env-kv overrides win
    assert env["SGLANG_FASTPATH_FP8_QUANT_FUSION"] == "0"
    assert env["SGLANG_FASTPATH_FP8_NORM_MAX_M"] == "256"


def test_master_router_argv_preserves_65536_and_4096_defaults(tmp_path: Path) -> None:
    try:
        import local_sticky_openai_router as router_mod
    except Exception:  # pragma: no cover - aiohttp absent
        pytest.skip("aiohttp not installed")

    ap = master.build_arg_parser()
    for cli, arm in (([], "sglang_fp8_ar"), (["--preset", "v2_clean_tb21"], "sglang_fp8_v2_dense")):
        args = ap.parse_args(cli)
        spec = master.resolve_arm_spec(arm)
        r_argv = master.build_router_argv(
            rep_ports=[18100, 18101],
            backend_type="sglang",
            tok_path="/models/qwen",
            log_dir=tmp_path,
            args=args,
            spec=spec,
            repo_dir=REPO_ROOT,
        )
        assert "--default-max-tokens" not in r_argv
        assert "--min-avail-output-tokens" not in r_argv
        assert r_argv[2].endswith("local_sticky_openai_router.py")
        parsed = router_mod.build_arg_parser().parse_args(r_argv[3:])
        assert parsed.default_max_tokens == 65536
        assert parsed.min_avail_output_tokens == 4096


def test_master_tp_worker_crash_watch_fast_abort_and_cleanup(tmp_path: Path) -> None:
    import threading
    import time

    log_dir = tmp_path / "server_logs"
    log_dir.mkdir()
    rep0 = log_dir / "replica_0.log"
    rep1 = log_dir / "replica_1.log"
    rep0.write_text("INFO replica 0 ready\n", encoding="utf-8")
    rep1.write_text("INFO replica 1 ready\n", encoding="utf-8")

    assert master.detect_cluster_worker_crash(log_dir, dp_size=2) is None

    # Healthy short command succeeds cleanly
    master.run_subprocess_with_worker_crash_watch(
        [sys.executable, "-c", "print('ok')"],
        replica_log_paths=[rep0, rep1],
        poll_interval_s=0.05,
    )

    # Simulated TP worker crash mid-job triggers fast abort + process-group kill well before 30s sleep
    def _inject_crash() -> None:
        time.sleep(0.15)
        with rep1.open("a", encoding="utf-8") as fh:
            fh.write("ERROR Subprocess scheduler_2 (pid=7777) crashed unexpectedly\n")
            fh.flush()

    t0 = time.monotonic()
    injector = threading.Thread(target=_inject_crash, daemon=True)
    injector.start()
    with pytest.raises(RuntimeError, match=r"SGLang TP worker crashed during job.*Subprocess scheduler_"):
        master.run_subprocess_with_worker_crash_watch(
            [sys.executable, "-c", "import time; time.sleep(30)"],
            replica_log_paths=[rep0, rep1],
            poll_interval_s=0.05,
        )
    elapsed = time.monotonic() - t0
    injector.join(timeout=1.0)
    assert elapsed < 3.0, f"Expected fast abort (<3s), took {elapsed:.2f}s"

    crash_msg = master.detect_cluster_worker_crash(log_dir, dp_size=2)
    assert crash_msg is not None and "replica_1" in crash_msg and "Subprocess scheduler_" in crash_msg


# ---------------------------------------------------------------------------
# 10. --page-size, --sparse-dense-above-len, and TB21_REPORT_HOOKS parity
# ---------------------------------------------------------------------------


def test_page_size_defaults_overrides_dedup_and_validation(tmp_path: Path) -> None:
    ap = master.build_arg_parser()
    spec_v2 = master.resolve_arm_spec("sglang_fp8_v2_dense")
    spec_legacy = master.resolve_arm_spec("sglang_fp8_ar")

    # Default page_size=64 overall and under --preset v2_clean_tb21 for both server & driver
    for cli, spec, arm in (
        ([], spec_legacy, "sglang_fp8_ar"),
        (["--preset", "v2_clean_tb21"], spec_v2, "sglang_fp8_v2_dense"),
    ):
        args = ap.parse_args(cli)
        assert args.page_size == 64
        argv = master.build_sglang_server_argv(spec, args=args, port=18100, tp_size=4)
        drv = master.build_tb21_driver_argv(
            out_dir=tmp_path / f"out_{arm}",
            arm=arm,
            repeats=5,
            concurrency=80,
            args=args,
            spec=spec,
            repo_dir=REPO_ROOT,
            persist_e2e_root=tmp_path,
        )
        assert _flag_value(argv, "--page-size") == "64"
        assert _flag_value(drv, "--page-size") == "64"

    # Explicit --page-size 1 overrides preset/spec on both server and driver
    args_p1 = ap.parse_args(["--preset", "v2_clean_tb21", "--page-size", "1"])
    argv_p1 = master.build_sglang_server_argv(spec_v2, args=args_p1, port=18100, tp_size=4)
    drv_p1 = master.build_tb21_driver_argv(
        out_dir=tmp_path / "out_p1",
        arm="sglang_fp8_v2_dense",
        repeats=5,
        concurrency=80,
        args=args_p1,
        spec=spec_v2,
        repo_dir=REPO_ROOT,
        persist_e2e_root=tmp_path,
    )
    assert _flag_value(argv_p1, "--page-size") == "1"
    assert _flag_value(drv_p1, "--page-size") == "1"

    # --page-size 0 omits --page-size from SGLang launch_server while forwarding 0 to driver
    args_p0 = ap.parse_args(["--preset", "v2_clean_tb21", "--page-size", "0"])
    argv_p0 = master.build_sglang_server_argv(spec_v2, args=args_p0, port=18100, tp_size=4)
    drv_p0 = master.build_tb21_driver_argv(
        out_dir=tmp_path / "out_p0",
        arm="sglang_fp8_v2_dense",
        repeats=5,
        concurrency=80,
        args=args_p0,
        spec=spec_v2,
        repo_dir=REPO_ROOT,
        persist_e2e_root=tmp_path,
    )
    assert "--page-size" not in argv_p0
    assert _flag_value(drv_p0, "--page-size") == "0"

    # --sglang-extra-arg / --extra-sglang-arg=--page-size=16 suppresses duplicate --page-size 64
    for extra_flag in ("--sglang-extra-arg=--page-size=16", "--extra-sglang-arg=--page-size=16"):
        args_ex = ap.parse_args(["--preset", "v2_clean_tb21", extra_flag])
        argv_ex = master.build_sglang_server_argv(spec_v2, args=args_ex, port=18100, tp_size=4)
        assert "--page-size" not in argv_ex
        assert "--page-size=16" in argv_ex

    # Negative --page-size raises ValueError
    args_neg = ap.parse_args(["--preset", "v2_clean_tb21", "--page-size", "-4"])
    with pytest.raises(ValueError, match=r"--page-size"):
        master.build_sglang_server_argv(spec_v2, args=args_neg, port=18100, tp_size=4)
    with pytest.raises(ValueError, match=r"--page-size"):
        master.build_tb21_driver_argv(
            out_dir=tmp_path / "out_neg",
            arm="sglang_fp8_v2_dense",
            repeats=5,
            concurrency=80,
            args=args_neg,
            spec=spec_v2,
            repo_dir=REPO_ROOT,
            persist_e2e_root=tmp_path,
        )


def test_sparse_dense_above_len_wiring_override_and_validation(tmp_path: Path) -> None:
    ap = master.build_arg_parser()
    spec = master.resolve_arm_spec("sglang_fp8_v2_sparse_d128_s1")

    # Default 0 = pure sparse: omitted from env and driver argv
    args_def = ap.parse_args(["--preset", "v2_clean_tb21"])
    assert args_def.sparse_dense_above_len == 0
    env_def, _ = master.build_sglang_server_env(
        spec,
        args=args_def,
        gpus="0,1,2,3",
        croot=tmp_path / "c0",
        hook_dir=tmp_path / "h0",
        repo_dir=REPO_ROOT,
        nvme_root=tmp_path,
        base_env={"PATH": "/usr/bin"},
    )
    drv_def = master.build_tb21_driver_argv(
        out_dir=tmp_path / "o0",
        arm="sglang_fp8_v2_sparse_d128_s1",
        repeats=5,
        concurrency=80,
        args=args_def,
        spec=spec,
        repo_dir=REPO_ROOT,
        persist_e2e_root=tmp_path,
    )
    assert "SGLANG_SPARSE_DENSE_ABOVE_LEN" not in env_def
    assert "--sparse-dense-above-len" not in drv_def

    # Positive threshold sets SGLANG_SPARSE_DENSE_ABOVE_LEN and forwards to driver
    args_pos = ap.parse_args(["--preset", "v2_clean_tb21", "--sparse-dense-above-len", "180000"])
    env_pos, _ = master.build_sglang_server_env(
        spec,
        args=args_pos,
        gpus="0,1,2,3",
        croot=tmp_path / "c1",
        hook_dir=tmp_path / "h1",
        repo_dir=REPO_ROOT,
        nvme_root=tmp_path,
        base_env={"PATH": "/usr/bin"},
    )
    drv_pos = master.build_tb21_driver_argv(
        out_dir=tmp_path / "o1",
        arm="sglang_fp8_v2_sparse_d128_s1",
        repeats=5,
        concurrency=80,
        args=args_pos,
        spec=spec,
        repo_dir=REPO_ROOT,
        persist_e2e_root=tmp_path,
    )
    assert env_pos["SGLANG_SPARSE_DENSE_ABOVE_LEN"] == "180000"
    assert _flag_value(drv_pos, "--sparse-dense-above-len") == "180000"

    # --env-kv override wins over CLI flag in server env
    args_ovr = ap.parse_args(
        [
            "--preset",
            "v2_clean_tb21",
            "--sparse-dense-above-len",
            "180000",
            "--env-kv",
            "SGLANG_SPARSE_DENSE_ABOVE_LEN=0",
        ]
    )
    env_ovr, _ = master.build_sglang_server_env(
        spec,
        args=args_ovr,
        gpus="0,1,2,3",
        croot=tmp_path / "c2",
        hook_dir=tmp_path / "h2",
        repo_dir=REPO_ROOT,
        nvme_root=tmp_path,
        base_env={"PATH": "/usr/bin"},
    )
    assert env_ovr["SGLANG_SPARSE_DENSE_ABOVE_LEN"] == "0"

    # Negative value raises ValueError
    args_neg = ap.parse_args(["--preset", "v2_clean_tb21", "--sparse-dense-above-len", "-1"])
    with pytest.raises(ValueError, match=r"--sparse-dense-above-len"):
        master.build_sglang_server_env(
            spec,
            args=args_neg,
            gpus="0,1,2,3",
            croot=tmp_path / "c3",
            hook_dir=tmp_path / "h3",
            repo_dir=REPO_ROOT,
            nvme_root=tmp_path,
            base_env={"PATH": "/usr/bin"},
        )


def test_tb21_report_hooks_env_router_stripping_and_boot_verification(tmp_path: Path) -> None:
    ap = master.build_arg_parser()

    # 1. V2 dense & sparse arms set TB21_REPORT_HOOKS=1 by default
    args_v2 = ap.parse_args(["--preset", "v2_clean_tb21"])
    assert args_v2.verify_hooks is True
    for arm in ("sglang_fp8_v2_dense", "sglang_fp8_v2_sparse_d128_s1", "sglang_fp8_v2_sparse_d32_s3"):
        spec = master.resolve_arm_spec(arm)
        env, _ = master.build_sglang_server_env(
            spec,
            args=args_v2,
            gpus="0,1,2,3",
            croot=tmp_path / f"c_{arm}",
            hook_dir=tmp_path / f"h_{arm}",
            repo_dir=REPO_ROOT,
            nvme_root=tmp_path,
            base_env={"PATH": "/usr/bin"},
        )
        assert env["TB21_REPORT_HOOKS"] == "1", f"expected TB21_REPORT_HOOKS=1 for {arm}"

    # 2. Legacy sglang_fp8_ar (no hooks requested) sets TB21_REPORT_HOOKS=0
    args_legacy = ap.parse_args([])
    env_legacy, _ = master.build_sglang_server_env(
        master.resolve_arm_spec("sglang_fp8_ar"),
        args=args_legacy,
        gpus="0,1",
        croot=tmp_path / "c_leg",
        hook_dir=tmp_path / "h_leg",
        repo_dir=REPO_ROOT,
        nvme_root=tmp_path,
        base_env={"PATH": "/usr/bin"},
    )
    assert env_legacy["TB21_REPORT_HOOKS"] == "0"

    # 3. --no-verify-hooks and --env-kv TB21_REPORT_HOOKS=0 disable reporting
    spec_d128 = master.resolve_arm_spec("sglang_fp8_v2_sparse_d128_s1")
    args_nover = ap.parse_args(["--preset", "v2_clean_tb21", "--no-verify-hooks"])
    assert args_nover.verify_hooks is False
    env_nover, _ = master.build_sglang_server_env(
        spec_d128,
        args=args_nover,
        gpus="0,1,2,3",
        croot=tmp_path / "c_nv",
        hook_dir=tmp_path / "h_nv",
        repo_dir=REPO_ROOT,
        nvme_root=tmp_path,
        base_env={"PATH": "/usr/bin"},
    )
    assert env_nover["TB21_REPORT_HOOKS"] == "0"

    args_kv = ap.parse_args(["--preset", "v2_clean_tb21", "--env-kv", "TB21_REPORT_HOOKS=0"])
    env_kv, _ = master.build_sglang_server_env(
        spec_d128,
        args=args_kv,
        gpus="0,1,2,3",
        croot=tmp_path / "c_kv",
        hook_dir=tmp_path / "h_kv",
        repo_dir=REPO_ROOT,
        nvme_root=tmp_path,
        base_env={"PATH": "/usr/bin"},
    )
    assert env_kv["TB21_REPORT_HOOKS"] == "0"

    # 4. Router env strips TB21_REPORT_HOOKS
    r_env = master.build_router_env(
        repo_dir=REPO_ROOT,
        base_env={"PATH": "/usr/bin", "TB21_REPORT_HOOKS": "1"},
    )
    assert "TB21_REPORT_HOOKS" not in r_env

    # 5. verify_sglang_boot_patches enforces per-TP-rank activation markers on simulated replica log
    env_sparse, _ = master.build_sglang_server_env(
        spec_d128,
        args=args_v2,
        gpus="0,1,2,3",
        croot=tmp_path / "c_sp",
        hook_dir=tmp_path / "h_sp",
        repo_dir=REPO_ROOT,
        nvme_root=tmp_path,
        base_env={"PATH": "/usr/bin"},
    )
    assert master.requested_hooks(env_sparse) == {"fastpath", "sparse", "gdn_deferred_commit"}

    ok_log = tmp_path / "replica_0.log"
    ok_log.write_text(
        "\n".join(
            f"[tb21_hooks] TP{r} fastpath sparse gdn_deferred_commit" for r in range(4)
        )
        + "\n",
        encoding="utf-8",
    )
    master.verify_sglang_boot_patches("sglang_fp8_v2_sparse_d128_s1:dp0", env_sparse, ok_log, tp_size=4, verify_hooks=True)

    bad_log = tmp_path / "replica_bad.log"
    bad_log.write_text(
        "[tb21_hooks] TP0 fastpath sparse gdn_deferred_commit\n"
        "[tb21_hooks] TP1 fastpath gdn_deferred_commit\n"
        "[tb21_hooks] TP2 fastpath sparse gdn_deferred_commit\n"
        "[tb21_hooks] TP3 fastpath sparse gdn_deferred_commit\n",
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match=r"missing activation markers.*1.*sparse"):
        master.verify_sglang_boot_patches("sglang_fp8_v2_sparse_d128_s1:dp0", env_sparse, bad_log, tp_size=4, verify_hooks=True)

    # --no-verify-hooks skips missing marker check (still catches sitecustomize import error)
    master.verify_sglang_boot_patches("sglang_fp8_v2_sparse_d128_s1:dp0", env_sparse, bad_log, tp_size=4, verify_hooks=False)



