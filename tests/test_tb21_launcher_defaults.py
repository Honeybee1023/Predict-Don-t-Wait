"""Unit tests for TB2.1 serving-harness defaults, CPU contention guardrails, and router resilience.

Covers the 4 Wave-7 serving-harness requirements:
  (a) `SGLANG_FASTPATH_MTP_FP8_DRAFT = "layer_only"` default under V2 speed bundle & preset,
      plus standalone/CLI/--env-kv override precedence and fastpath parser parity.
  (b) Unconditional `install_sglang_scheduler_patches()` invocation in generated `sitecustomize.py`,
      plus `--preset v2_clean_tb21` wiring of `SGLANG_UNIFIED_RADIX_SYNCFREE_EVICT=1`,
      `SGLANG_UNIFIED_RADIX_SINGLE_WALK=1`, `--mamba-full-memory-ratio 0.30`, and
      `--mamba-max-states-per-path -1` (all cleanly overrideable for A/B runs).
  (c) Host CPU contention guardrails (`OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MAKEFLAGS`,
      `MAX_JOBS`, `CMAKE_BUILD_PARALLEL_LEVEL`, `CARGO_BUILD_JOBS`, etc. via `APPTAINERENV_*`)
      and CPU-heavy LPT queue staggering (`stagger_cpu_heavy_specs` + `--max-concurrent-cpu-heavy`).
  (d) Router / `httpx.ConnectError` resilience (`http_json` retry/backoff, `probe_router_health`,
      `DEFAULT_RETRY_INCLUDE_EXCEPTIONS`, `count_harbor_log_connect_errors`, router backlog/keepalive,
      and `X-Session-ID` stickiness telemetry).
"""

from __future__ import annotations

from collections import Counter
import email.message
import importlib.machinery
import importlib.util
import io
import json
from pathlib import Path
import sys
import types
import urllib.error
import warnings

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
for _p in (str(REPO_ROOT), str(SCRIPTS_DIR)):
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

from scripts import run_e2e_x5_master as master
from scripts import run_slot1_sglang_tb21_x2 as runner
from scripts import tb21_x5_driver as driver_mod

try:
    from scripts import local_sticky_openai_router as router_mod
except ModuleNotFoundError:  # pragma: no cover - aiohttp absent in minimal env
    router_mod = None

try:
    from sparseattn.decode import sglang_qwen38_fastpath as fastpath_mod
except ModuleNotFoundError:  # pragma: no cover - torch absent in minimal env
    fastpath_mod = None


def _make_server_env(
    args,
    tmp_path: Path,
    *,
    base_env: dict[str, str] | None = None,
) -> tuple[dict[str, str], set[str]]:
    return runner.build_server_env(
        args,
        slot_gpus="4,5,6,7",
        croot=tmp_path / "cache",
        hook_dir=tmp_path / "hooks",
        repo_dir=REPO_ROOT,
        nvme_root=tmp_path / "nvme",
        base_env={} if base_env is None else base_env,
    )


@pytest.fixture
def staged_master(monkeypatch, tmp_path):
    for name in ("SGLANG_PY", "HARBOR_PY", "VLLM_PY", "CPU_PY"):
        path = tmp_path / name
        if name in ("SGLANG_PY", "HARBOR_PY"):
            path.symlink_to(sys.executable)
        monkeypatch.setattr(master, name, str(path))
    monkeypatch.setattr(master, "REPO_DIR", tmp_path)
    monkeypatch.setattr(master, "OUT_ROOT", tmp_path / "out")
    monkeypatch.delenv("SGLANG_QWEN38_SPARSE_CKPT", raising=False)
    (tmp_path / "model").mkdir()
    (tmp_path / "indexer").touch()
    (tmp_path / "scripts").mkdir()
    for name in ("local_sticky_openai_router.py", "gpu_engine_telemetry.py"):
        (tmp_path / "scripts" / name).touch()
    return {"backend": "sglang", "model": str(tmp_path / "model"), "sparse_ckpt": str(tmp_path / "indexer")}


@pytest.mark.parametrize("missing", [
    "SGLANG_PY", "HARBOR_PY", "model", "indexer",
    "scripts/local_sticky_openai_router.py", "scripts/gpu_engine_telemetry.py",
])
def test_master_preflight_precedes_gpu_boot(staged_master, tmp_path, monkeypatch, missing):
    path = tmp_path / missing
    path.rename(tmp_path / "unstaged")
    monkeypatch.setattr(master, "get_healthy_gpus", lambda: pytest.fail("GPU discovery preceded preflight"))
    with pytest.raises(FileNotFoundError) as exc:
        master.start_arm_cluster("staged", "test", staged_master)
    assert str(path) in str(exc.value)


def test_master_preflight_checks_selected_checkpoint(staged_master, tmp_path):
    staged_master["sparse_ckpt"] = str(tmp_path / "obsolete")
    args = master.build_arg_parser().parse_args(["--sparse-ckpt", str(tmp_path / "indexer")])
    master.preflight_check_arm_runtime("test", staged_master, staged_master["model"], args, require_harbor=True)
    args.env_kv = [f"SGLANG_QWEN38_SPARSE_CKPT={tmp_path}/env-override"]
    with pytest.raises(FileNotFoundError, match="env-override"):
        master.preflight_check_arm_runtime("test", staged_master, staged_master["model"], args, require_harbor=True)


def test_dense_sglang_throughput_preflight(staged_master):
    Path(staged_master.pop("sparse_ckpt")).unlink()
    Path(master.HARBOR_PY).unlink()
    master.preflight_check_arm_runtime("dense", staged_master, staged_master["model"], None, require_harbor=False)


def test_master_sidecar_and_router_use_executable_fallbacks(staged_master, tmp_path, monkeypatch):
    # A dangling venv symlink and an existing non-executable file both need fallback.
    Path(master.VLLM_PY).symlink_to(tmp_path / "missing")
    Path(master.CPU_PY).touch(mode=0o600)
    monkeypatch.setattr(master, "get_healthy_gpus", lambda: [(i, 0) for i in range(8)])
    commands = []

    class InterceptLaunch(Exception):
        pass

    def capture(argv, **kwargs):
        commands.append(argv[:3])
        raise InterceptLaunch

    monkeypatch.setattr(master.subprocess, "Popen", capture)
    with pytest.raises(InterceptLaunch):
        master.start_arm_cluster("staged", "test", staged_master, reuse_pgids=[1])
    with pytest.raises(InterceptLaunch):
        master.start_telemetry_sidecar(tmp_path / "telemetry", "job", "staged", 2, None)
    assert commands == [
        [master.SGLANG_PY, "-u", str(tmp_path / "scripts/local_sticky_openai_router.py")],
        [sys.executable, "-u", str(tmp_path / "scripts/gpu_engine_telemetry.py")],
    ]
    assert master.resolve_runtime_python(master.HARBOR_PY, (sys.executable,)) == master.HARBOR_PY
    with pytest.raises(FileNotFoundError, match="CPU_PY"):
        master.resolve_runtime_python(master.CPU_PY, (master.VLLM_PY,))


@pytest.mark.parametrize(("ratio", "cap", "floor", "should_warn"), [
    (0.22, 1, 0.20, False), (0.20, 1, 0.20, False), (0.15, 1, 0.20, True),
    (0.22, -1, 0.25, True), (0.22, 2, 0.25, True), (0.25, -1, 0.25, False),
])
def test_master_mamba_floor_tracks_cap(ratio, cap, floor, should_warn):
    spec = master.resolve_arm_spec("sglang_fp8_v2_sparse_d128_s4", {
        "mamba_ratio": ratio, "mamba_max_states_per_path": cap,
    })
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)
        master.build_sglang_server_argv(spec, port=18100, tp_size=4)
    messages = [str(w.message) for w in caught if "mamba-full-memory-ratio" in str(w.message)]
    assert len(messages) == int(should_warn)
    if should_warn:
        assert f"safe floor {floor:g}" in messages[0]


def test_mamba_floor_uses_last_extra_arg():
    extra = ["--mamba-max-states-per-path=-1", "--mamba-max-states-per-path", "1"]
    assert master.validate_mamba_full_memory_ratio(0.22, mamba_max_states_per_path=-1, extra_args=extra) == []
    with pytest.warns(RuntimeWarning, match="safe floor 0.25"):
        master.validate_mamba_full_memory_ratio(
            0.30, mamba_max_states_per_path=1,
            extra_args=extra + ["--mamba-max-states-per-path=-1", "--mamba-full-memory-ratio=0.22"],
            emit_warning=True,
        )


# ---------------------------------------------------------------------------
# (a) SGLANG_FASTPATH_MTP_FP8_DRAFT = "layer_only"
# ---------------------------------------------------------------------------


def test_mtp_fp8_draft_layer_only_default_and_overrides(tmp_path: Path):
    assert runner.V2_SPEED_BUNDLE_ENV["SGLANG_FASTPATH_MTP_FP8_DRAFT"] == "layer_only"
    if fastpath_mod is not None:
        assert fastpath_mod._parse_mtp_fp8_draft_mode("layer_only") == "layer_only"
    else:
        fp_src = (REPO_ROOT / "sparseattn" / "decode" / "sglang_qwen38_fastpath.py").read_text(encoding="utf-8")
        assert '"layer_only": "layer_only"' in fp_src

    ap = runner.build_arg_parser()

    # --v2-speed-bundle defaults to layer_only even over stale shell values
    args_v2 = ap.parse_args(["--arm-name", "v2_default", "--v2-speed-bundle"])
    env_v2, _ = _make_server_env(
        args_v2,
        tmp_path,
        base_env={"SGLANG_FASTPATH_MTP_FP8_DRAFT": "all"},
    )
    assert env_v2["SGLANG_FASTPATH_MTP_FP8_DRAFT"] == "layer_only"

    # --preset v2_clean_tb21 inherits layer_only
    args_preset = ap.parse_args(["--arm-name", "v2_preset", "--preset", "v2_clean_tb21"])
    env_preset, _ = _make_server_env(args_preset, tmp_path)
    assert env_preset["SGLANG_FASTPATH_MTP_FP8_DRAFT"] == "layer_only"

    # Explicit --mtp-fp8-draft supports all 4 modes and overrides bundle default
    for mode in ("off", "all", "layer_only", "lm_head_only"):
        args_m = ap.parse_args(["--arm-name", f"m_{mode}", "--v2-speed-bundle", "--mtp-fp8-draft", mode])
        env_m, _ = _make_server_env(args_m, tmp_path)
        assert env_m["SGLANG_FASTPATH_MTP_FP8_DRAFT"] == mode

    # Standalone --mtp-fp8-draft layer_only does not pull in unrelated bundle vars
    args_sa = ap.parse_args(["--arm-name", "mtp_sa", "--mtp-fp8-draft", "layer_only"])
    env_sa, _ = _make_server_env(args_sa, tmp_path)
    assert env_sa["SGLANG_FASTPATH_MTP_FP8_DRAFT"] == "layer_only"
    assert "SGLANG_GDN_VERIFY_V7" not in env_sa

    # Explicit --env-kv always wins over --preset and --mtp-fp8-draft
    args_kv = ap.parse_args(
        [
            "--arm-name",
            "mtp_kv",
            "--preset",
            "v2_clean_tb21",
            "--mtp-fp8-draft",
            "all",
            "--env-kv",
            "SGLANG_FASTPATH_MTP_FP8_DRAFT=off",
        ]
    )
    env_kv, _ = _make_server_env(args_kv, tmp_path)
    assert env_kv["SGLANG_FASTPATH_MTP_FP8_DRAFT"] == "off"


# ---------------------------------------------------------------------------
# (b) sitecustomize.py unconditional scheduler patches & v2_clean_tb21 preset
# ---------------------------------------------------------------------------


def test_sitecustomize_always_calls_install_sglang_scheduler_patches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from sparseattn.decode import _sitecustomize_boot as boot_mod

    hook_dir = runner.ensure_sitecustomize(tmp_path / "boot_hooks")
    sc_path = hook_dir / "sitecustomize.py"
    src = sc_path.read_text(encoding="utf-8")

    # Minimal (<15 lines) pure-stdlib shim delegating to _sitecustomize_boot.install_lazy_boot
    compile(src, str(sc_path), "exec")
    assert len(src.splitlines()) < 15
    assert "install_lazy_boot" in src
    assert "SPARSEATTN_VLLM_CKPT" not in src
    assert "SGLANG_PREFILL_DELAYER_FIX" not in src
    assert "SGLANG_MAMBA_CACHE_SKIP_REDUNDANT_MATCH" not in src

    # Synthetic disk-backed sglang scheduler module so PathFinder intercepts it lazily
    synth_root = tmp_path / "synth_sglang"
    for rel in (
        "sglang/__init__.py",
        "sglang/srt/__init__.py",
        "sglang/srt/managers/__init__.py",
        "sglang/srt/managers/scheduler.py",
    ):
        p = synth_root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("LOADED = True\n", encoding="utf-8")

    calls: list[dict[str, str | None]] = []
    fake_mod = types.ModuleType("sparseattn.decode.sglang_scheduler_patches")

    def _fake_install() -> bool:
        calls.append(
            {
                "syncfree": runner.os.environ.get("SGLANG_UNIFIED_RADIX_SYNCFREE_EVICT"),
                "single_walk": runner.os.environ.get("SGLANG_UNIFIED_RADIX_SINGLE_WALK"),
            }
        )
        return True

    fake_mod.install_sglang_scheduler_patches = _fake_install  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "sparseattn.decode.sglang_scheduler_patches", fake_mod)
    monkeypatch.syspath_prepend(str(synth_root))
    for mod_name in list(sys.modules):
        if mod_name == "sglang" or mod_name.startswith("sglang."):
            monkeypatch.delitem(sys.modules, mod_name, raising=False)
    for k in (
        "SPARSEATTN_VLLM_CKPT",
        "SGLANG_QWEN38_FASTPATH",
        "SGLANG_QWEN38_SPARSE_CKPT",
        "SGLANG_GDN_DEFERRED_COMMIT",
        "SGLANG_GDN_SHORT_EXTEND",
        "SGLANG_FIX_BREAKABLE_PCG_GDN",
        "SGLANG_PREFILL_DELAYER_FIX",
        "SGLANG_MAMBA_CACHE_SKIP_REDUNDANT_MATCH",
        "TB21_REPORT_HOOKS",
    ):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("SGLANG_UNIFIED_RADIX_SYNCFREE_EVICT", "1")
    monkeypatch.setenv("SGLANG_UNIFIED_RADIX_SINGLE_WALK", "1")

    boot_mod._reset_lazy_sglang_hooks_for_testing()
    try:
        # Executing sitecustomize.py alone must NOT fire hooks in CPU-only workers
        exec(compile(src, str(sc_path), "exec"), {"__name__": "sitecustomize"})
        assert calls == []

        # Importing scheduler triggers install_sglang_scheduler_patches() unconditionally
        importlib.import_module("sglang.srt.managers.scheduler")
        assert calls == [{"syncfree": "1", "single_walk": "1"}]
    finally:
        boot_mod._reset_lazy_sglang_hooks_for_testing()
        for mod_name in list(sys.modules):
            if mod_name == "sglang" or mod_name.startswith("sglang."):
                sys.modules.pop(mod_name, None)


def test_v2_clean_tb21_preset_unified_radix_mamba_and_ab_overrides(tmp_path: Path):
    ap = runner.build_arg_parser()

    # Non-preset baseline defaults stay unchanged for backwards compatibility
    args_base = ap.parse_args(["--arm-name", "base_arm"])
    assert args_base.unified_radix_syncfree_evict is False
    assert args_base.unified_radix_single_walk is False
    assert args_base.mamba_fix_branching_double_miss is False
    assert args_base.mamba_ratio == pytest.approx(0.25)
    assert args_base.mamba_max_states_per_path == -1
    assert args_base.tokenizer_worker_num == 8
    assert args_base.max_concurrent_cpu_heavy == 0

    argv_base = runner.build_sglang_argv(args_base, tp_size=4)
    assert argv_base[argv_base.index("--mamba-full-memory-ratio") + 1] == "0.25"
    assert "--mamba-max-states-per-path" not in argv_base
    assert argv_base[argv_base.index("--tokenizer-worker-num") + 1] == "8"
    env_base, _ = _make_server_env(args_base, tmp_path)
    assert "SGLANG_UNIFIED_RADIX_SYNCFREE_EVICT" not in env_base
    assert "SGLANG_UNIFIED_RADIX_SINGLE_WALK" not in env_base
    assert "SGLANG_MAMBA_FIX_BRANCHING_DOUBLE_MISS" not in env_base

    # --preset v2_clean_tb21 wires unified-radix + PR #11 branching fix + mamba_ratio=0.30
    # + mamba_max_states_per_path=1 + tokenizer_worker_num=2 + cpu_heavy=6
    args_p = ap.parse_args(["--arm-name", "preset_arm", "--preset", "v2_clean_tb21"])
    assert args_p.unified_radix_syncfree_evict is True
    assert args_p.unified_radix_single_walk is True
    assert args_p.mamba_fix_branching_double_miss is True
    assert args_p.mamba_ratio == pytest.approx(0.30)
    assert args_p.mamba_max_states_per_path == 1
    assert args_p.tokenizer_worker_num == 2
    assert args_p.max_concurrent_cpu_heavy == 6

    argv_p = runner.build_sglang_argv(args_p, tp_size=4)
    assert float(argv_p[argv_p.index("--mamba-full-memory-ratio") + 1]) == pytest.approx(0.30)
    assert argv_p[argv_p.index("--mamba-max-states-per-path") + 1] == "1"
    assert argv_p[argv_p.index("--tokenizer-worker-num") + 1] == "2"

    env_p, _ = _make_server_env(args_p, tmp_path)
    assert env_p["SGLANG_UNIFIED_RADIX_SYNCFREE_EVICT"] == "1"
    assert env_p["SGLANG_UNIFIED_RADIX_SINGLE_WALK"] == "1"
    assert env_p["SGLANG_MAMBA_FIX_BRANCHING_DOUBLE_MISS"] == "1"

    # A/B overrides cleanly disable or tune individual preset levers without affecting others
    args_ab = ap.parse_args(
        [
            "--arm-name",
            "ab_arm",
            "--preset",
            "v2_clean_tb21",
            "--no-unified-radix-syncfree-evict",
            "--no-mamba-fix-branching-double-miss",
            "--mamba-full-memory-ratio",
            "0.25",
            "--mamba-max-states-per-path",
            "2",
            "--tokenizer-worker-num",
            "8",
            "--max-concurrent-cpu-heavy",
            "0",
            "--env-kv",
            "SGLANG_UNIFIED_RADIX_SINGLE_WALK=0",
        ]
    )
    assert args_ab.unified_radix_syncfree_evict is False
    assert args_ab.unified_radix_single_walk is True
    assert args_ab.mamba_fix_branching_double_miss is False
    assert args_ab.mamba_ratio == pytest.approx(0.25)
    assert args_ab.mamba_max_states_per_path == 2
    assert args_ab.tokenizer_worker_num == 8
    assert args_ab.max_concurrent_cpu_heavy == 0

    argv_ab = runner.build_sglang_argv(args_ab, tp_size=4)
    assert argv_ab[argv_ab.index("--mamba-full-memory-ratio") + 1] == "0.25"
    assert argv_ab[argv_ab.index("--mamba-max-states-per-path") + 1] == "2"
    assert argv_ab[argv_ab.index("--tokenizer-worker-num") + 1] == "8"

    env_ab, _ = _make_server_env(args_ab, tmp_path)
    assert "SGLANG_UNIFIED_RADIX_SYNCFREE_EVICT" not in env_ab
    assert "SGLANG_MAMBA_FIX_BRANCHING_DOUBLE_MISS" not in env_ab
    assert env_ab["SGLANG_UNIFIED_RADIX_SINGLE_WALK"] == "0"
    assert env_ab["SGLANG_FASTPATH_MTP_FP8_DRAFT"] == "layer_only"

    # --mamba-max-states-per-path -1 disables the flag under v2_clean_tb21,
    # and --env-kv SGLANG_MAMBA_FIX_BRANCHING_DOUBLE_MISS=0 overrides the preset env
    args_off = ap.parse_args(
        [
            "--arm-name",
            "ab_off",
            "--preset",
            "v2_clean_tb21",
            "--mamba-max-states-per-path",
            "-1",
            "--env-kv",
            "SGLANG_MAMBA_FIX_BRANCHING_DOUBLE_MISS=0",
        ]
    )
    argv_off = runner.build_sglang_argv(args_off, tp_size=4)
    assert "--mamba-max-states-per-path" not in argv_off
    env_off, _ = _make_server_env(args_off, tmp_path)
    assert env_off["SGLANG_MAMBA_FIX_BRANCHING_DOUBLE_MISS"] == "0"

    # Guardrail warning still triggers if ratio overridden below 0.25
    warns = runner.validate_mamba_full_memory_ratio(0.20, emit_warning=False)
    assert len(warns) == 1 and "0.25" in warns[0]


# ---------------------------------------------------------------------------
# (c) Host CPU contention guardrails & CPU-heavy LPT staggering
# ---------------------------------------------------------------------------


def test_container_thread_caps_and_makeflags_propagation(tmp_path: Path):
    # Launcher and driver compute identical caps across concurrency/CPU regimes
    cases = [
        (64, 96, True, None, 1),
        (48, 96, True, None, 2),
        (48, 48, True, None, 1),
        (24, 96, True, None, 2),
        (16, None, False, None, 4),
        (48, 96, True, 3, 3),
    ]
    for conc, avail, prepinned, explicit, expected in cases:
        assert (
            runner.compute_container_thread_cap(
                conc, avail_cpus=avail, prepinned=prepinned, explicit_threads=explicit
            )
            == expected
        )
        assert (
            driver_mod.compute_container_thread_cap(
                conc, avail_cpus=avail, prepinned=prepinned, explicit_threads=explicit
            )
            == expected
        )

    # Stale high host env vars are safely capped and mirrored into APPTAINERENV_*
    stale = {
        "OMP_NUM_THREADS": "192",
        "OPENBLAS_NUM_THREADS": "192",
        "MAKEFLAGS": "-j128",
        "CMAKE_BUILD_PARALLEL_LEVEL": "64",
        "MAX_JOBS": "64",
    }
    drv_cpus = set(range(96))
    env_48 = runner.build_harbor_driver_env(
        "run1",
        tmp_path / "out",
        tmp_path / "job",
        concurrency=48,
        drv_cpus=drv_cpus,
        base_env=stale,
    )
    assert env_48["HARBOR_CONTAINER_OMP_THREADS"] == "2"
    assert env_48["APPTAINERENV_HARBOR_CONTAINER_OMP_THREADS"] == "2"
    for k in runner.CONTAINER_THREAD_ENV_KEYS:
        assert env_48[k] == "2"
        assert env_48[f"APPTAINERENV_{k}"] == "2"
    for k in runner.CONTAINER_BUILD_PARALLEL_ENV_KEYS:
        assert env_48[k] == "2"
        assert env_48[f"APPTAINERENV_{k}"] == "2"
    assert env_48["MAKEFLAGS"] == "-j2"
    assert env_48["APPTAINERENV_MAKEFLAGS"] == "-j2"
    assert env_48["TOKENIZERS_PARALLELISM"] == "false"
    assert env_48["APPTAINERENV_TOKENIZERS_PARALLELISM"] == "false"

    # At C=64, thread & build caps tighten to 1 and MAKEFLAGS=-j1
    env_64 = driver_mod.build_harbor_container_env(64, base_env=stale, avail_cpus=96)
    assert env_64["OMP_NUM_THREADS"] == "1"
    assert env_64["APPTAINERENV_OPENBLAS_NUM_THREADS"] == "1"
    assert env_64["CMAKE_BUILD_PARALLEL_LEVEL"] == "1"
    assert env_64["APPTAINERENV_MAX_JOBS"] == "1"
    assert env_64["MAKEFLAGS"] == "-j1"
    assert env_64["APPTAINERENV_MAKEFLAGS"] == "-j1"

    # Server env also bounds BLAS/OpenMP/Rayon/Tokenizers host threads
    args_s = runner.build_arg_parser().parse_args(["--arm-name", "srv_thr"])
    srv_env, _ = _make_server_env(args_s, tmp_path)
    for k in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "RAYON_NUM_THREADS",
    ):
        assert srv_env[k] == "2"
    assert srv_env["TOKENIZERS_PARALLELISM"] == "false"


def test_cpu_heavy_staggering_tb21_lpt_and_no_tail_clumping():
    expected_heavy = {
        # Existing 6
        "compile-compcert",
        "build-pov-ray",
        "caffe-cifar-10",
        "train-fasttext",
        "install-windows-3.11",
        "protein-assembly",
        # 8 newly-proven CPU-heavy tasks (Explorer AN-2 forensics)
        "extract-moves-from-video",
        "video-processing",
        "sam-cell-seg",
        "dna-assembly",
        "mteb-leaderboard",
        "path-tracing-reverse",
        "make-doom-for-mips",
        "gpt2-codegolf",
    }
    assert len(driver_mod.DEFAULT_CPU_HEAVY_TASKS) == 14
    assert set(driver_mod.DEFAULT_CPU_HEAVY_TASKS) == expected_heavy

    order_path = REPO_ROOT / "configs" / "tb21_order_v2_fp8_lpt.json"
    raw = json.loads(order_path.read_text(encoding="utf-8"))
    tasks = raw["tasks"] if isinstance(raw, dict) else raw
    base_specs = [{"path": f"/tasks/{t['task'] if isinstance(t, dict) else t}"} for t in tasks]
    # All 14 CPU-heavy tasks must be valid TB2.1 tasks present in the LPT order
    assert expected_heavy.issubset({t["task"] if isinstance(t, dict) else t for t in tasks})

    # Full 14-task set: verify exact permutation, relative order, massive window-0 de-clustering, and no tail clump
    for repeats, concurrency, cap in (
        (2, 48, 6),
        (2, 64, 6),
        (5, 48, 4),
        (5, 64, 4),
    ):
        expanded = driver_mod.expand_lpt_task_specs(
            base_specs,
            repeats=repeats,
            repeat_schedule="straggler_interleaved",
            straggler_wave_k=24,
        )
        t0_before = sum(1 for sp in expanded[:concurrency] if Path(sp["path"]).name in expected_heavy)
        assert t0_before >= 24

        # Disabled (cap=0) returns exact unchanged order
        assert driver_mod.stagger_cpu_heavy_specs(expanded, concurrency=concurrency, max_heavy_per_window=0) == expanded

        staggered = driver_mod.stagger_cpu_heavy_specs(
            expanded,
            concurrency=concurrency,
            max_heavy_per_window=cap,
        )
        # Exact permutation: no tasks dropped, duplicated, or modified
        assert len(staggered) == len(expanded)
        assert Counter(sp["path"] for sp in staggered) == Counter(sp["path"] for sp in expanded)

        # Relative order preserved within both heavy and light sub-queues
        assert [sp["path"] for sp in staggered if Path(sp["path"]).name in expected_heavy] == [
            sp["path"] for sp in expanded if Path(sp["path"]).name in expected_heavy
        ]
        assert [sp["path"] for sp in staggered if Path(sp["path"]).name not in expected_heavy] == [
            sp["path"] for sp in expanded if Path(sp["path"]).name not in expected_heavy
        ]

        heavy_idx = [i for i, sp in enumerate(staggered) if Path(sp["path"]).name in expected_heavy]
        gaps = [b - a for a, b in zip(heavy_idx, heavy_idx[1:])]
        assert min(gaps) >= 6  # uniformly spaced across queue, zero consecutive clumping
        t0_after = sum(1 for p in heavy_idx if p < concurrency)
        assert t0_after < t0_before // 2

    # Feasible strict-cap regime (e.g. C=24, cap=4, rep=5 -> 70 heavy in 445 trials, min_gap=6 -> 69*6=414 < 445)
    exp5 = driver_mod.expand_lpt_task_specs(
        base_specs,
        repeats=5,
        repeat_schedule="straggler_interleaved",
        straggler_wave_k=24,
    )
    strict_24 = driver_mod.stagger_cpu_heavy_specs(exp5, concurrency=24, max_heavy_per_window=4)
    heavy_24 = [i for i, sp in enumerate(strict_24) if Path(sp["path"]).name in expected_heavy]
    for start in range(len(strict_24)):
        in_win = sum(1 for p in heavy_24 if start <= p < start + 24)
        assert in_win <= 4, f"Window [{start}, {start + 24}) exceeded cap=4: {in_win}"

    # Feasible strict-cap regime with 6-task subset at C=48/64 preserves strict <= cap and early tail bound
    subset6 = (
        "compile-compcert",
        "build-pov-ray",
        "caffe-cifar-10",
        "train-fasttext",
        "install-windows-3.11",
        "protein-assembly",
    )
    exp2 = driver_mod.expand_lpt_task_specs(base_specs, repeats=2, repeat_schedule="straggler_interleaved")
    staggered6 = driver_mod.stagger_cpu_heavy_specs(
        exp2,
        concurrency=64,
        max_heavy_per_window=6,
        cpu_heavy_tasks=subset6,
    )
    heavy6_idx = [i for i, sp in enumerate(staggered6) if Path(sp["path"]).name in set(subset6)]
    for start in range(len(staggered6)):
        in_win = sum(1 for p in heavy6_idx if start <= p < start + 64)
        assert in_win <= 6
    assert max(heavy6_idx) <= 125


def test_driver_argv_forwarding_for_cpu_guardrails_and_preset(tmp_path: Path):
    ap = runner.build_arg_parser()
    args_p = ap.parse_args(
        [
            "--arm-name",
            "v2_cpu",
            "--preset",
            "v2_clean_tb21",
            "--container-max-threads",
            "2",
            "--cpu-heavy-tasks",
            "compile-compcert",
            "build-pov-ray",
        ]
    )
    argv = runner.build_driver_argv(
        args_p,
        out_dir=tmp_path / "out",
        batched_tasks_slot=tmp_path / "tasks",
        nvme_jobs_slot=tmp_path / "jobs",
        router_port=18090,
        task_order_file=None,
        repo_dir=REPO_ROOT,
    )
    assert argv[argv.index("--container-max-threads") + 1] == "2"
    assert argv[argv.index("--max-concurrent-cpu-heavy") + 1] == "6"
    idx_ht = argv.index("--cpu-heavy-tasks")
    assert argv[idx_ht + 1 : idx_ht + 3] == ["compile-compcert", "build-pov-ray"]

    # Explicitly disabling --max-concurrent-cpu-heavy 0 omits the flag
    args_off = ap.parse_args(
        ["--arm-name", "v2_off", "--preset", "v2_clean_tb21", "--max-concurrent-cpu-heavy", "0"]
    )
    argv_off = runner.build_driver_argv(
        args_off,
        out_dir=tmp_path / "out",
        batched_tasks_slot=tmp_path / "tasks",
        nvme_jobs_slot=tmp_path / "jobs",
        router_port=18090,
        task_order_file=None,
        repo_dir=REPO_ROOT,
    )
    assert "--max-concurrent-cpu-heavy" not in argv_off


# ---------------------------------------------------------------------------
# (d) Router / httpx.ConnectError resilience & X-Session-ID stickiness logging
# ---------------------------------------------------------------------------


def test_http_json_retries_transient_errors_but_never_4xx(monkeypatch: pytest.MonkeyPatch):
    for mod in (runner, driver_mod):
        attempts = {"n": 0}

        class _Resp:
            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def read(self) -> bytes:
                return b'{"ok": true}'

        def _flaky_urlopen(_req, timeout=10):
            attempts["n"] += 1
            if attempts["n"] == 1:
                raise urllib.error.URLError("transient connection reset")
            if attempts["n"] == 2:
                raise urllib.error.HTTPError(
                    "http://127.0.0.1:18090/health",
                    503,
                    "Service Unavailable",
                    email.message.Message(),
                    io.BytesIO(b'{"ok": false}'),
                )
            return _Resp()

        monkeypatch.setattr(mod.urllib.request, "urlopen", _flaky_urlopen)
        res = mod.http_json("http://127.0.0.1:18090/health", retries=2, retry_backoff_s=0.0)
        assert res == {"ok": True}
        assert attempts["n"] == 3

        # 4xx must fail immediately without retrying
        bad_attempts = {"n": 0}

        def _bad_400(_req, timeout=10):
            bad_attempts["n"] += 1
            raise urllib.error.HTTPError(
                "http://127.0.0.1:18090/stats",
                400,
                "Bad Request",
                email.message.Message(),
                io.BytesIO(b"bad"),
            )

        monkeypatch.setattr(mod.urllib.request, "urlopen", _bad_400)
        with pytest.raises(urllib.error.HTTPError):
            mod.http_json("http://127.0.0.1:18090/stats", retries=3, retry_backoff_s=0.0)
        assert bad_attempts["n"] == 1


def test_probe_router_health_retry_allowlist_and_connect_error_counter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    # Default health fail streak is 4 (= 60s at 15s cadence)
    d_args = driver_mod.build_arg_parser().parse_args(["--output", str(tmp_path), "--arm-name", "h_arm"])
    assert d_args.health_fail_streak == 4

    # Default retry allowlist covers httpx/httpcore/litellm connect errors, never timeouts/runtime errors
    for exc_name in (
        "ProcessLookupError",
        "EnvironmentStartTimeoutError",
        "ConnectionError",
        "ConnectError",
        "ConnectTimeout",
        "ReadError",
        "RemoteProtocolError",
        "APIConnectionError",
        "TimeoutError",
    ):
        assert exc_name in driver_mod.DEFAULT_RETRY_INCLUDE_EXCEPTIONS
    for forbidden in ("AgentTimeoutError", "VerifierTimeoutError", "RuntimeError", "ValueError"):
        assert forbidden not in driver_mod.DEFAULT_RETRY_INCLUDE_EXCEPTIONS

    # probe_router_health recovers from transient error and reports detail on persistent 503
    calls = {"n": 0}

    def _flaky_http_json(_url, **_kw):
        calls["n"] += 1
        if calls["n"] == 1:
            return {"ok": True}
        raise urllib.error.HTTPError(
            "http://127.0.0.1:18090/health",
            503,
            "Service Unavailable",
            email.message.Message(),
            io.BytesIO(b'{"ok": false, "backend": "b0"}'),
        )

    monkeypatch.setattr(driver_mod, "http_json", _flaky_http_json)
    ok, detail = driver_mod.probe_router_health("http://127.0.0.1:18090", retry_backoff_s=0.0)
    assert ok is True and detail == "ok"

    ok2, detail2 = driver_mod.probe_router_health("http://127.0.0.1:18090", retry_backoff_s=0.0)
    assert ok2 is False and "HTTP 503" in detail2 and "b0" in detail2

    # count_harbor_log_connect_errors scans transport signatures accurately
    assert driver_mod.count_harbor_log_connect_errors(tmp_path / "missing.log") == {
        "httpx_connect_error": 0,
        "httpcore_connect_error": 0,
        "cannot_connect_to_host": 0,
        "total": 0,
    }
    log_p = tmp_path / "harbor_run.log"
    log_p.write_text(
        "\n".join(
            [
                "INFO normal line",
                "ERROR httpx.ConnectError: All connection attempts failed",
                "ERROR httpcore.ConnectError: [Errno 111] Connection refused",
                "ERROR Cannot connect to host 127.0.0.1:18090 ssl:default",
                "ERROR httpx.ConnectError caused by httpcore.ConnectError",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    counts = driver_mod.count_harbor_log_connect_errors(log_p)
    assert counts == {
        "httpx_connect_error": 2,
        "httpcore_connect_error": 2,
        "cannot_connect_to_host": 1,
        "total": 4,
    }


def test_router_backlog_connector_keepalive_and_stickiness_stats(tmp_path: Path):
    # Verify router backlog=2048 and TCPConnector limits/keepalive are configured
    router_src = (SCRIPTS_DIR / "local_sticky_openai_router.py").read_text(encoding="utf-8")
    assert "backlog=2048" in router_src
    assert "TCPConnector(limit=1024, limit_per_host=512, keepalive_timeout=4.0)" in router_src

    # Verify StickyRouter X-Session-ID stickiness & stats fields read by launcher live_status
    if router_mod is not None:
        rtr = router_mod.StickyRouter(
            backends=["http://127.0.0.1:18290", "http://127.0.0.1:18291"],
            backend_type="sglang",
            history_think_mode="field",
            tokenizer_path="",
            served_name="qwen38-27b",
            stats_out=tmp_path / "router_stats.json",
            calls_jsonl=tmp_path / "router_calls.jsonl",
            tokenizer=object(),
        )
        rep_a1, sid_a1 = rtr._pick_replica([{"role": "user", "content": "hi"}], explicit_session_id="trial_a")
        rep_b1, sid_b1 = rtr._pick_replica([{"role": "user", "content": "hi"}], explicit_session_id="trial_b")
        assert sid_a1 == "trial_a" and sid_b1 == "trial_b"
        assert rep_a1 != rep_b1  # balanced across replicas

        # Subsequent turn with same X-Session-ID sticks even if message history changes completely
        rep_a2, _ = rtr._pick_replica([{"role": "user", "content": "compacted"}], explicit_session_id="trial_a")
        assert rep_a2 == rep_a1

        snap = rtr.snapshot_stats()
        assert snap["routing_policy"] == "session_least_kv"
        assert snap["assigned_prefixes_per_replica"] == [1, 1]
        assert snap["replica_calls"] == [0, 0]
        rtr.tok_pool.shutdown(wait=False)
        rtr._calls_fp.close()


# ---------------------------------------------------------------------------
# (e) Explorer AN-2 Wave-3 fixes: router 0.92/2048/sem=2, split-slot cap=4,
#     DEBIAN_FRONTEND=noninteractive hygiene, and mailman top-8 LPT promotion
# ---------------------------------------------------------------------------


def test_router_fastpath_threshold_092_margin_2048_and_sem_2(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    if router_mod is None:  # pragma: no cover - aiohttp absent
        pytest.skip("aiohttp not installed")

    import asyncio
    import threading
    import time

    for k in (
        "ROUTER_EXACT_TOKENIZE_THRESHOLD_RATIO",
        "ROUTER_CLAMP_SAFETY_MARGIN",
        "ROUTER_EXACT_TOK_CONCURRENCY",
    ):
        monkeypatch.delenv(k, raising=False)

    # CLI defaults match StickyRouter defaults (0.92 / 2048 / 2)
    cli_args = router_mod.build_arg_parser().parse_args(
        [
            "--port",
            "18090",
            "--backends",
            "http://127.0.0.1:18290",
            "--backend-type",
            "sglang",
            "--tokenizer",
            "unused",
            "--stats-out",
            str(tmp_path / "stats.json"),
            "--calls-jsonl",
            str(tmp_path / "calls.jsonl"),
        ]
    )
    assert cli_args.exact_tokenize_threshold_ratio == pytest.approx(0.92)
    assert cli_args.clamp_safety_margin == 2048
    assert cli_args.exact_tok_concurrency == 2

    # CLI overrides win cleanly
    cli_ov = router_mod.build_arg_parser().parse_args(
        [
            "--port",
            "18090",
            "--backends",
            "http://127.0.0.1:18290",
            "--backend-type",
            "sglang",
            "--tokenizer",
            "unused",
            "--exact-tokenize-threshold-ratio",
            "0.85",
            "--clamp-safety-margin",
            "4096",
            "--exact-tok-concurrency",
            "4",
            "--stats-out",
            str(tmp_path / "stats2.json"),
            "--calls-jsonl",
            str(tmp_path / "calls2.jsonl"),
        ]
    )
    assert cli_ov.exact_tokenize_threshold_ratio == pytest.approx(0.85)
    assert cli_ov.clamp_safety_margin == 4096
    assert cli_ov.exact_tok_concurrency == 4

    class _MockTok:
        def __init__(self, delay_s: float = 0.0):
            self.delay_s = delay_s
            self.exact_calls = 0
            self._lock = threading.Lock()
            self.cur_inflight = 0
            self.max_inflight = 0

        def encode(self, text: str, add_special_tokens: bool = False):
            return list(range(len(text.split()))) if text else []

        def apply_chat_template(self, messages, tokenize: bool = True, add_generation_prompt: bool = True, **_kw):
            with self._lock:
                self.exact_calls += 1
                self.cur_inflight += 1
                if self.cur_inflight > self.max_inflight:
                    self.max_inflight = self.cur_inflight
            try:
                if self.delay_s > 0:
                    time.sleep(self.delay_s)
                total = 12
                for m in messages:
                    total += len(str(m.get("content") or "").split()) + 8
                if not tokenize:
                    return "".join(f"<|im_start|>{m.get('role')}\n{m.get('content', '')}<|im_end|>\n" for m in messages) + (
                        "<|im_start|>assistant\n" if add_generation_prompt else ""
                    )
                return list(range(total))
            finally:
                with self._lock:
                    self.cur_inflight -= 1

    async def _run() -> None:
        tok = _MockTok(delay_s=0.05)
        rtr = router_mod.StickyRouter(
            backends=["http://127.0.0.1:18290"],
            backend_type="sglang",
            history_think_mode="field",
            tokenizer_path="",
            served_name="qwen38-27b",
            stats_out=tmp_path / "rtr_stats.json",
            calls_jsonl=tmp_path / "rtr_calls.jsonl",
            max_model_len=262144,
            tokenizer=tok,
        )
        try:
            assert rtr.exact_tokenize_threshold_ratio == pytest.approx(0.92)
            assert rtr.clamp_safety_margin == 2048
            assert rtr.exact_tok_concurrency == 2
            snap = rtr.snapshot_stats()
            assert snap["exact_tokenize_threshold_ratio"] == pytest.approx(0.92)
            assert snap["clamp_safety_margin"] == 2048
            assert snap["exact_tok_concurrency"] == 2

            # 215K prompt + 32768 max_tokens + 64 + 2048 = 249,954 < 262,144 and < 0.92*262144 (241,172) -> fast path!
            msg_215k = [{"role": "user", "content": " ".join(["t"] * 215_000)}]
            clamped_215, _ = await rtr._clamp_max_tokens_if_needed({"messages": msg_215k, "max_tokens": 32768})
            assert clamped_215 is False
            assert tok.exact_calls == 0

            # 228K prompt + 32768 + 64 + 2048 = 262,954 >= 262,144 -> safety margin forces exact fallback!
            msg_228k = [{"role": "user", "content": " ".join(["t"] * 228_000)}]
            clamped_228, _ = await rtr._clamp_max_tokens_if_needed({"messages": msg_228k, "max_tokens": 32768})
            assert clamped_228 is False
            assert tok.exact_calls == 1

            # 235K prompt + 32768 -> exact fallback + accurate clamp (no under-clamping)
            body_235 = {"messages": [{"role": "user", "content": " ".join(["t"] * 235_000)}], "max_tokens": 32768}
            clamped_235, exact_235 = await rtr._clamp_max_tokens_if_needed(body_235)
            assert clamped_235 is True
            assert exact_235 + body_235["max_tokens"] + 64 <= 262144

            # _exact_tok_sem strictly bounds concurrent HF exact tokenizations to <= 2
            tok.max_inflight = 0
            await asyncio.gather(
                *[rtr._run_exact_tokenize({"messages": [{"role": "user", "content": f"hi {i}"}]}) for i in range(6)]
            )
            assert tok.max_inflight <= 2
            assert rtr._exact_tok_sem is not None
            assert rtr._exact_tok_sem._value == 2

            # Verify --enable-input-ids-passthrough path remains unaffected
            rtr_pass = router_mod.StickyRouter(
                backends=["http://127.0.0.1:18290"],
                backend_type="sglang",
                history_think_mode="field",
                tokenizer_path="",
                served_name="qwen38-27b",
                stats_out=tmp_path / "rtr_pass_stats.json",
                calls_jsonl=tmp_path / "rtr_pass_calls.jsonl",
                max_model_len=262144,
                enable_input_ids_passthrough=True,
                tokenizer=_MockTok(delay_s=0.0),
            )
            try:
                assert rtr_pass.enable_input_ids_passthrough is True
                assert rtr_pass.exact_tok_concurrency == 2
                eligible, _, _, _ = rtr_pass._check_input_ids_eligible(
                    {"messages": [{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}]},
                    [{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}],
                )
                assert eligible is True
            finally:
                rtr_pass.tok_pool.shutdown(wait=False)
                rtr_pass._calls_fp.close()
        finally:
            rtr.tok_pool.shutdown(wait=False)
            rtr._calls_fp.close()

    asyncio.run(_run())

    # Env overrides still work when constructor kwargs are omitted
    monkeypatch.setenv("ROUTER_EXACT_TOKENIZE_THRESHOLD_RATIO", "0.88")
    monkeypatch.setenv("ROUTER_CLAMP_SAFETY_MARGIN", "4096")
    monkeypatch.setenv("ROUTER_EXACT_TOK_CONCURRENCY", "3")
    rtr_env = router_mod.StickyRouter(
        backends=["http://127.0.0.1:18290"],
        backend_type="sglang",
        history_think_mode="field",
        tokenizer_path="",
        served_name="qwen38-27b",
        stats_out=tmp_path / "rtr_env_stats.json",
        calls_jsonl=tmp_path / "rtr_env_calls.jsonl",
        tokenizer=object(),
    )
    try:
        assert rtr_env.exact_tokenize_threshold_ratio == pytest.approx(0.88)
        assert rtr_env.clamp_safety_margin == 4096
        assert rtr_env.exact_tok_concurrency == 3
    finally:
        rtr_env.tok_pool.shutdown(wait=False)
        rtr_env._calls_fp.close()


def test_split_harbor_cpus_numa_safe_cpu_heavy_cap(tmp_path: Path):
    ap = runner.build_arg_parser()

    # Single-slot preset stays at 6
    args_single = ap.parse_args(["--arm-name", "single_p", "--preset", "v2_clean_tb21"])
    assert args_single.max_concurrent_cpu_heavy == 6

    # 2-slot --split-harbor-cpus defaults to 4 per slot (both with and without preset)
    args_split_p = ap.parse_args(
        ["--arm-name", "split_p", "--preset", "v2_clean_tb21", "--split-harbor-cpus"]
    )
    assert args_split_p.max_concurrent_cpu_heavy == 4
    argv_split = runner.build_driver_argv(
        args_split_p,
        out_dir=tmp_path / "out",
        batched_tasks_slot=tmp_path / "tasks",
        nvme_jobs_slot=tmp_path / "jobs",
        router_port=18090,
        task_order_file=None,
        repo_dir=REPO_ROOT,
    )
    assert argv_split[argv_split.index("--max-concurrent-cpu-heavy") + 1] == "4"

    args_split_plain = ap.parse_args(["--arm-name", "split_plain", "--split-harbor-cpus"])
    assert args_split_plain.max_concurrent_cpu_heavy == 4

    # Explicit CLI flag always overrides split-slot default (both higher value and 0=off)
    args_override = ap.parse_args(
        [
            "--arm-name",
            "split_ov",
            "--preset",
            "v2_clean_tb21",
            "--split-harbor-cpus",
            "--max-concurrent-cpu-heavy",
            "6",
        ]
    )
    assert args_override.max_concurrent_cpu_heavy == 6

    args_disable = ap.parse_args(
        [
            "--arm-name",
            "split_off",
            "--preset",
            "v2_clean_tb21",
            "--split-harbor-cpus",
            "--max-concurrent-cpu-heavy",
            "0",
        ]
    )
    assert args_disable.max_concurrent_cpu_heavy == 0


def test_non_interactive_debian_frontend_container_hygiene(tmp_path: Path):
    env_launcher = runner.build_harbor_driver_env(
        "run_deb",
        tmp_path / "out",
        tmp_path / "job",
        concurrency=48,
        drv_cpus=set(range(96)),
        base_env={},
    )
    assert env_launcher["APPTAINERENV_DEBIAN_FRONTEND"] == "noninteractive"
    assert env_launcher["SINGULARITYENV_DEBIAN_FRONTEND"] == "noninteractive"

    env_driver = driver_mod.build_harbor_container_env(48, base_env={}, avail_cpus=96)
    assert env_driver["APPTAINERENV_DEBIAN_FRONTEND"] == "noninteractive"
    assert env_driver["SINGULARITYENV_DEBIAN_FRONTEND"] == "noninteractive"

    # Explicit caller overrides are preserved via setdefault
    custom = {
        "APPTAINERENV_DEBIAN_FRONTEND": "teletype",
        "SINGULARITYENV_DEBIAN_FRONTEND": "readline",
    }
    env_launcher_ov = runner.build_harbor_driver_env(
        "run_deb_ov",
        tmp_path / "out",
        tmp_path / "job",
        concurrency=48,
        drv_cpus=set(range(96)),
        base_env=custom,
    )
    assert env_launcher_ov["APPTAINERENV_DEBIAN_FRONTEND"] == "teletype"
    assert env_launcher_ov["SINGULARITYENV_DEBIAN_FRONTEND"] == "readline"

    env_driver_ov = driver_mod.build_harbor_container_env(48, base_env=custom, avail_cpus=96)
    assert env_driver_ov["APPTAINERENV_DEBIAN_FRONTEND"] == "teletype"
    assert env_driver_ov["SINGULARITYENV_DEBIAN_FRONTEND"] == "readline"


# ---------------------------------------------------------------------------
# (f) Serving-harness upgrades: tokenizer_worker_num passthrough default,
#     clean --sparse-* CLI controls (launcher + driver), and opt-in
#     --enable-breakable-pcg-fix / --breakable-pcg-bs + sitecustomize hook
# ---------------------------------------------------------------------------


def test_tokenizer_worker_num_passthrough_default_and_overrides():
    ap = runner.build_arg_parser()

    # Standalone --enable-input-ids-passthrough defaults tokenizer_worker_num to 2
    args_pass = ap.parse_args(["--arm-name", "pass_arm", "--enable-input-ids-passthrough"])
    assert args_pass.tokenizer_worker_num == 2
    argv_pass = runner.build_sglang_argv(args_pass, tp_size=4)
    assert argv_pass[argv_pass.index("--tokenizer-worker-num") + 1] == "2"

    # Explicit --tokenizer-worker-num overrides passthrough default
    args_ov = ap.parse_args(
        [
            "--arm-name",
            "pass_ov",
            "--enable-input-ids-passthrough",
            "--tokenizer-worker-num",
            "4",
        ]
    )
    assert args_ov.tokenizer_worker_num == 4
    argv_ov = runner.build_sglang_argv(args_ov, tp_size=4)
    assert argv_ov[argv_ov.index("--tokenizer-worker-num") + 1] == "4"

    # --tokenizer-worker-num 0 omits the flag completely
    args_zero = ap.parse_args(
        ["--arm-name", "pass_zero", "--preset", "v2_clean_tb21", "--tokenizer-worker-num", "0"]
    )
    assert args_zero.tokenizer_worker_num == 0
    argv_zero = runner.build_sglang_argv(args_zero, tp_size=4)
    assert "--tokenizer-worker-num" not in argv_zero

    # Explicit --sglang-extra-arg --tokenizer-worker-num suppresses duplicate flag emission
    args_extra = ap.parse_args(
        [
            "--arm-name",
            "pass_extra",
            "--preset",
            "v2_clean_tb21",
            "--sglang-extra-arg=--tokenizer-worker-num",
            "--sglang-extra-arg=3",
        ]
    )
    argv_extra = runner.build_sglang_argv(args_extra, tp_size=4)
    assert argv_extra.count("--tokenizer-worker-num") == 1
    assert argv_extra[argv_extra.index("--tokenizer-worker-num") + 1] == "3"


def test_sparse_cli_controls_launcher_and_driver(tmp_path: Path):
    ap = runner.build_arg_parser()

    # Exact parity between launcher and driver SPARSE_ARCH_ENV maps
    assert runner.SPARSE_ARCH_ENV == driver_mod.SPARSE_ARCH_ENV

    # 1) d32_s3 (w8b_r8 K=3072 sink=1024 local=512)
    args_w8b = ap.parse_args(
        [
            "--arm-name",
            "w8b_r8",
            "--preset",
            "v2_clean_tb21",
            "--sparse-ckpt",
            "/ckpt/w8b_r8.pt",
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
    env_w8b, _ = _make_server_env(args_w8b, tmp_path)
    assert env_w8b["SGLANG_QWEN38_SPARSE_CKPT"] == "/ckpt/w8b_r8.pt"
    assert env_w8b["SGLANG_QWEN38_SPARSE_K"] == "3072"
    assert env_w8b["SGLANG_SPARSE_SINK_TOKENS"] == "1024"
    assert env_w8b["SGLANG_SPARSE_LOCAL_WINDOW"] == "512"
    expected_d32_s3 = {
        "SGLANG_SPARSE_IK_FP8": "1",
        "SGLANG_SPARSE_IK_FP8_STATIC_SCALE": "0.03125",
        "SGLANG_SPARSE_D32_ACC_FP16": "1",
        "SGLANG_SPARSE_D32_CUDA_CTAS": "400",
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
    for k, v in expected_d32_s3.items():
        assert env_w8b[k] == v, f"d32_s3 mismatch for {k}: {env_w8b.get(k)!r} != {v!r}"
    assert env_w8b["TB21_REPORT_HOOKS"] == "1"

    argv_w8b = runner.build_sglang_argv(args_w8b, tp_size=4)
    assert argv_w8b[argv_w8b.index("--attention-backend") + 1] == "fa3"
    assert "--disable-prefill-cuda-graph" in argv_w8b

    meta_w8b = runner.build_sparse_config_meta(args_w8b)
    assert meta_w8b is not None
    assert meta_w8b["sparse_ckpt"] == "/ckpt/w8b_r8.pt"
    assert meta_w8b["sparse_arch"] == "d32_s3"
    assert meta_w8b["sparse_k"] == 3072
    assert meta_w8b["sparse_sink"] == 1024
    assert meta_w8b["sparse_local"] == 512

    drv_argv = runner.build_driver_argv(
        args_w8b,
        out_dir=tmp_path / "out",
        batched_tasks_slot=tmp_path / "tasks",
        nvme_jobs_slot=tmp_path / "jobs",
        router_port=18090,
        task_order_file=None,
        repo_dir=REPO_ROOT,
    )
    assert drv_argv[drv_argv.index("--sparse-ckpt") + 1] == "/ckpt/w8b_r8.pt"
    assert drv_argv[drv_argv.index("--sparse-arch") + 1] == "d32_s3"
    assert drv_argv[drv_argv.index("--sparse-k") + 1] == "3072"
    assert drv_argv[drv_argv.index("--sparse-sink") + 1] == "1024"
    assert drv_argv[drv_argv.index("--sparse-local") + 1] == "512"

    # 2) d32_s3 (w7s2_r8 K=2048 without sink/local)
    args_w7s2 = ap.parse_args(
        [
            "--arm-name",
            "w7s2_r8",
            "--sparse-ckpt",
            "/ckpt/w7s2_r8.pt",
            "--sparse-arch",
            "d32_s3",
            "--sparse-k",
            "2048",
        ]
    )
    env_w7s2, _ = _make_server_env(args_w7s2, tmp_path)
    assert env_w7s2["SGLANG_QWEN38_SPARSE_CKPT"] == "/ckpt/w7s2_r8.pt"
    assert env_w7s2["SGLANG_QWEN38_SPARSE_K"] == "2048"
    assert "SGLANG_SPARSE_SINK_TOKENS" not in env_w7s2
    assert "SGLANG_SPARSE_LOCAL_WINDOW" not in env_w7s2

    # 3) d128_s1 (L4 D128 BF16, K=2048) + --env-kv override precedence
    args_d128 = ap.parse_args(
        [
            "--arm-name",
            "l4_d128",
            "--sparse-ckpt",
            "/ckpt/l4_d128.pt",
            "--sparse-arch",
            "d128_s1",
            "--sparse-k",
            "2048",
            "--env-kv",
            "SGLANG_QWEN38_SPARSE_K=4096",
            "--env-kv",
            "SGLANG_SPARSE_PREDICTIVE_SHIFT=2",
        ]
    )
    env_d128, _ = _make_server_env(args_d128, tmp_path)
    assert env_d128["SGLANG_QWEN38_SPARSE_CKPT"] == "/ckpt/l4_d128.pt"
    assert env_d128["SGLANG_QWEN38_SPARSE_K"] == "4096"  # --env-kv wins
    assert env_d128["SGLANG_SPARSE_PREDICTIVE_SHIFT"] == "2"  # --env-kv wins
    assert env_d128["SGLANG_SPARSE_IK_FP8"] == "1"
    assert env_d128["SGLANG_SPARSE_D32_ACC_FP16"] == "0"
    assert env_d128["SGLANG_SPARSE_WGMMA_V3"] == "0"
    assert env_d128["SGLANG_SPARSE_C2F_TOPK"] == "0"
    assert env_d128["SGLANG_SPARSE_FUSED_ADAPTER"] == "0"
    assert env_d128["SGLANG_SPARSE_ADAPTER_FOLD_NORM"] == "0"
    assert env_d128["SGLANG_SPARSE_SYNC_ONLY_SLICE"] == "0"
    assert "SGLANG_SPARSE_SYNC_MODE" not in env_d128

    # 3b) --preset v2_clean_tb21 defaults --model-path to MODEL_FP8 (never silent BF16); no preset keeps MODEL_BF16; explicit overrides win
    assert ap.parse_args(["--arm-name", "plain"]).model_path == runner.MODEL_BF16
    assert ap.parse_args(["--arm-name", "v2", "--preset", "v2_clean_tb21"]).model_path == runner.MODEL_FP8
    assert ap.parse_args(["--arm-name", "v2_bf16", "--preset", "v2_clean_tb21", "--model-path", runner.MODEL_BF16]).model_path == runner.MODEL_BF16

    # 4) tb21_x5_driver.py parser + metadata parity
    d_ap = driver_mod.build_arg_parser()
    d_none = d_ap.parse_args(["--output", str(tmp_path), "--arm-name", "dense_arm"])
    assert driver_mod.build_sparse_config_meta(d_none) is None
    assert runner.build_sparse_config_meta(ap.parse_args(["--arm-name", "dense_arm"])) is None

    d_sparse = d_ap.parse_args(
        [
            "--output",
            str(tmp_path),
            "--arm-name",
            "d128_arm",
            "--sparse-ckpt",
            "/ckpt/l4_d128.pt",
            "--sparse-arch",
            "d128_s1",
            "--sparse-k",
            "2048",
            "--sparse-sink",
            "128",
            "--sparse-local",
            "256",
        ]
    )
    d_meta = driver_mod.build_sparse_config_meta(d_sparse)
    assert d_meta is not None
    assert d_meta["sparse_ckpt"] == "/ckpt/l4_d128.pt"
    assert d_meta["sparse_arch"] == "d128_s1"
    assert d_meta["sparse_k"] == 2048
    assert d_meta["sparse_sink"] == 128
    assert d_meta["sparse_local"] == 256
    assert d_meta["env"] == {
        "SGLANG_SPARSE_IK_FP8": "1",
        "SGLANG_SPARSE_D32_ACC_FP16": "0",
        "SGLANG_SPARSE_WGMMA_V3": "0",
        "SGLANG_SPARSE_C2F_TOPK": "0",
        "SGLANG_SPARSE_FUSED_ADAPTER": "0",
        "SGLANG_SPARSE_ADAPTER_FOLD_NORM": "0",
        "SGLANG_SPARSE_PREDICTIVE_SHIFT": "1",
        "SGLANG_SPARSE_SYNC_ONLY_SLICE": "0",
        "SGLANG_QWEN38_SPARSE_CKPT": "/ckpt/l4_d128.pt",
        "SGLANG_QWEN38_SPARSE_K": "2048",
        "SGLANG_SPARSE_SINK_TOKENS": "128",
        "SGLANG_SPARSE_LOCAL_WINDOW": "256",
    }

    # 5) Invalid negative / non-positive bounds raise ValueError in both scripts
    for bad_flag, bad_val in (("--sparse-k", "0"), ("--sparse-sink", "-1"), ("--sparse-local", "-1")):
        bad_r = ap.parse_args(["--arm-name", "bad_r", bad_flag, bad_val])
        with pytest.raises(ValueError):
            _make_server_env(bad_r, tmp_path)
        bad_d = d_ap.parse_args(["--output", str(tmp_path), "--arm-name", "bad_d", bad_flag, bad_val])
        with pytest.raises(ValueError):
            driver_mod.build_sparse_env(bad_d)


def test_breakable_pcg_fix_opt_in_and_sitecustomize(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    ap = runner.build_arg_parser()

    # Default (baseline and v2_clean_tb21): disabled/empty and no PCG fix env var
    for cli in (["--arm-name", "base_pcg"], ["--arm-name", "v2_pcg", "--preset", "v2_clean_tb21"]):
        args_d = ap.parse_args(cli)
        assert args_d.breakable_pcg_bs == ""
        assert args_d.enable_breakable_pcg_fix is None
        argv_d = runner.build_sglang_argv(args_d, tp_size=4)
        assert "--cuda-graph-bs-prefill" not in argv_d
        env_d, _ = _make_server_env(args_d, tmp_path)
        assert "SGLANG_FIX_BREAKABLE_PCG_GDN" not in env_d

    # Opt-in --breakable-pcg-bs strips --disable-prefill-cuda-graph (even with sparse ckpt
    # or explicit extra arg), passes --cuda-graph-bs-prefill, and sets SGLANG_FIX_BREAKABLE_PCG_GDN=1
    args_pcg = ap.parse_args(
        [
            "--arm-name",
            "pcg_on",
            "--preset",
            "v2_clean_tb21",
            "--sparse-ckpt",
            "/ckpt/w8b_r8.pt",
            "--sglang-extra-arg=--disable-prefill-cuda-graph",
            "--breakable-pcg-bs",
            "64 128 256 512 1024 2048",
        ]
    )
    argv_pcg = runner.build_sglang_argv(args_pcg, tp_size=4)
    assert "--disable-prefill-cuda-graph" not in argv_pcg
    idx_cg = argv_pcg.index("--cuda-graph-bs-prefill")
    assert argv_pcg[idx_cg + 1 : idx_cg + 7] == ["64", "128", "256", "512", "1024", "2048"]
    env_pcg, _ = _make_server_env(args_pcg, tmp_path)
    assert env_pcg["SGLANG_FIX_BREAKABLE_PCG_GDN"] == "1"

    # --no-enable-breakable-pcg-fix keeps buckets without setting SGLANG_FIX_BREAKABLE_PCG_GDN
    args_nofix = ap.parse_args(
        [
            "--arm-name",
            "pcg_nofix",
            "--breakable-pcg-bs",
            "64,128",
            "--no-enable-breakable-pcg-fix",
        ]
    )
    argv_nofix = runner.build_sglang_argv(args_nofix, tp_size=4)
    idx_nf = argv_nofix.index("--cuda-graph-bs-prefill")
    assert argv_nofix[idx_nf + 1 : idx_nf + 3] == ["64", "128"]
    env_nofix, _ = _make_server_env(args_nofix, tmp_path)
    assert "SGLANG_FIX_BREAKABLE_PCG_GDN" not in env_nofix

    # --enable-breakable-pcg-fix alone sets env without forcing --cuda-graph-bs-prefill
    args_fix_only = ap.parse_args(["--arm-name", "pcg_fix_only", "--enable-breakable-pcg-fix"])
    argv_fix_only = runner.build_sglang_argv(args_fix_only, tp_size=4)
    assert "--cuda-graph-bs-prefill" not in argv_fix_only
    env_fix_only, _ = _make_server_env(args_fix_only, tmp_path)
    assert env_fix_only["SGLANG_FIX_BREAKABLE_PCG_GDN"] == "1"

    # --env-kv SGLANG_FIX_BREAKABLE_PCG_GDN=0 overrides auto-enable
    args_env_ov = ap.parse_args(
        [
            "--arm-name",
            "pcg_env_ov",
            "--breakable-pcg-bs",
            "64 128",
            "--env-kv",
            "SGLANG_FIX_BREAKABLE_PCG_GDN=0",
        ]
    )
    env_ov, _ = _make_server_env(args_env_ov, tmp_path)
    assert env_ov["SGLANG_FIX_BREAKABLE_PCG_GDN"] == "0"

    # Invalid bucket list raises ValueError
    for bad_bs in ("64 abc", "0 128"):
        args_bad = ap.parse_args(["--arm-name", "pcg_bad", "--breakable-pcg-bs", bad_bs])
        with pytest.raises(ValueError):
            runner.build_sglang_argv(args_bad, tp_size=4)

    # Buckets <= 4096 emit no warning; > 4096 (e.g. 8192) emits RuntimeWarning AND strips >4096 by default
    assert runner.validate_breakable_pcg_bs(["64", "128", "4096"], emit_warning=False) == []
    args_8192 = ap.parse_args(
        ["--arm-name", "pcg_8192", "--breakable-pcg-bs", "64 128 4096 8192"]
    )
    with pytest.warns(RuntimeWarning, match=r"8192.*4096|4096.*8192"):
        argv_8192 = runner.build_sglang_argv(args_8192, tp_size=4)
    idx_8192 = argv_8192.index("--cuda-graph-bs-prefill")
    assert argv_8192[idx_8192 + 1 : idx_8192 + 4] == ["64", "128", "4096"]
    assert "8192" not in argv_8192

    # Only 8192 without --allow-pcg-8192 warns and raises ValueError
    args_only_8192 = ap.parse_args(["--arm-name", "pcg_only_8192", "--breakable-pcg-bs", "8192"])
    with pytest.warns(RuntimeWarning, match=r"8192"):
        with pytest.raises(ValueError, match=r"8192"):
            runner.build_sglang_argv(args_only_8192, tp_size=4)

    # With --allow-pcg-8192: warns AND preserves 8192
    args_allow_8192 = ap.parse_args(
        ["--arm-name", "pcg_allow_8192", "--breakable-pcg-bs", "64 128 4096 8192", "--allow-pcg-8192"]
    )
    with pytest.warns(RuntimeWarning, match=r"8192.*4096|4096.*8192"):
        argv_allow = runner.build_sglang_argv(args_allow_8192, tp_size=4)
    idx_allow = argv_allow.index("--cuda-graph-bs-prefill")
    assert argv_allow[idx_allow + 1 : idx_allow + 5] == ["64", "128", "4096", "8192"]

    # Generated lazy sitecustomize.py invokes install_breakable_pcg_gdn_fix() on model_runner import
    # when env=1 and module exists, stays silent before model_runner import, skips when env unset,
    # and tolerates ImportError when module is absent.
    from sparseattn.decode import _sitecustomize_boot as boot_mod

    sc_path = runner.ensure_sitecustomize(tmp_path / "hooks_pcg") / "sitecustomize.py"
    src = sc_path.read_text(encoding="utf-8")
    assert len(src.splitlines()) < 15
    assert "install_lazy_boot" in src

    synth_root = tmp_path / "synth_sglang_pcg"
    for rel in (
        "sglang/__init__.py",
        "sglang/srt/__init__.py",
        "sglang/srt/model_executor/__init__.py",
        "sglang/srt/model_executor/model_runner.py",
    ):
        p = synth_root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("LOADED = True\n", encoding="utf-8")

    pcg_calls: list[int] = []
    fake_sched = types.ModuleType("sparseattn.decode.sglang_scheduler_patches")
    fake_sched.install_sglang_scheduler_patches = lambda: None  # type: ignore[attr-defined]
    fake_pcg = types.ModuleType("sparseattn.decode.sglang_breakable_pcg_fix")
    fake_pcg.install_breakable_pcg_gdn_fix = lambda: pcg_calls.append(1)  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "sparseattn.decode.sglang_scheduler_patches", fake_sched)
    monkeypatch.setitem(sys.modules, "sparseattn.decode.sglang_breakable_pcg_fix", fake_pcg)
    monkeypatch.syspath_prepend(str(synth_root))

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

    def _clear_sglang() -> None:
        for mod_name in list(sys.modules):
            if mod_name == "sglang" or mod_name.startswith("sglang."):
                sys.modules.pop(mod_name, None)

    try:
        # 1) Env unset + model_runner import -> hook not called
        boot_mod._reset_lazy_sglang_hooks_for_testing()
        _clear_sglang()
        exec(compile(src, str(sc_path), "exec"), {"__name__": "sitecustomize"})
        importlib.import_module("sglang.srt.model_executor.model_runner")
        assert pcg_calls == []

        # 2) Env=1 -> silent on sitecustomize exec (CPU worker), fires once on model_runner import
        monkeypatch.setenv("SGLANG_FIX_BREAKABLE_PCG_GDN", "1")
        boot_mod._reset_lazy_sglang_hooks_for_testing()
        _clear_sglang()
        exec(compile(src, str(sc_path), "exec"), {"__name__": "sitecustomize"})
        assert pcg_calls == []
        importlib.import_module("sglang.srt.model_executor.model_runner")
        assert pcg_calls == [1]

        # 3) Env=1 + module absent (ImportError via sys.modules[name] = None) -> cleanly ignored
        monkeypatch.setitem(sys.modules, "sparseattn.decode.sglang_breakable_pcg_fix", None)  # type: ignore[arg-type]
        boot_mod._reset_lazy_sglang_hooks_for_testing()
        _clear_sglang()
        exec(compile(src, str(sc_path), "exec"), {"__name__": "sitecustomize"})
        importlib.import_module("sglang.srt.model_executor.model_runner")
        assert pcg_calls == [1]
    finally:
        boot_mod._reset_lazy_sglang_hooks_for_testing()
        _clear_sglang()


# ---------------------------------------------------------------------------
# (g) V2 master-switch & FP8-fusion parity, router 65536/4096 defaults,
#     and fast TP-subprocess crash detection
# ---------------------------------------------------------------------------


def test_v2_clean_tb21_master_switches_fp8_fusion_and_requested_hooks(tmp_path: Path):
    assert runner.V2_SPEED_BUNDLE_ENV == runner.V2_FASTPATH_BUNDLE_ENV
    assert len(runner.V2_FASTPATH_BUNDLE_ENV) == 33
    assert runner.V2_FASTPATH_BUNDLE_ENV["SGLANG_EAGLE_ZEROALLOC_SAMPLE"] == "0"
    assert runner.V2_FASTPATH_BUNDLE_ENV["SGLANG_MAMBA_LAZY_SYNCFREE_TRACK"] == "1"

    required_v2_flags = {
        "SGLANG_QWEN38_FASTPATH": "1",
        "SGLANG_GDN_DEFERRED_COMMIT": "1",
        "SGLANG_GDN_VERIFY_CUDA": "1",
        "SGLANG_FASTPATH_DRAFT_EXTEND_CG": "1",
        "SGLANG_FASTPATH_FP8_QUANT_FUSION": "1",
        "SGLANG_FASTPATH_FP8_NORM_FUSION": "1",
        "SGLANG_FASTPATH_FP8_BF16_ROUND": "1",
        "SGLANG_FASTPATH_FP8_NORM_MAX_M": "512",
        "SGLANG_FASTPATH_FAST_GDN_FOLD": "0",
        "SGLANG_MAMBA_SYNCFREE_TRACK_INDICES": "1",
        "SGLANG_EAGLE_SYNCFREE_H2D": "1",
        "SGLANG_EAGLE_FAST_DRAFT_EXTEND": "1",
        "SGLANG_GDN_SYNCFREE_CHUNK_META": "1",
        "SGLANG_EAGLE_STATIC_CHAIN_FASTPATH": "1",
    }

    ap = runner.build_arg_parser()
    for cli in (
        ["--arm-name", "v2_preset_master", "--preset", "v2_clean_tb21"],
        ["--arm-name", "v2_bundle_master", "--v2-speed-bundle"],
    ):
        args = ap.parse_args(cli)
        env, _ = _make_server_env(args, tmp_path)
        for k, v in runner.V2_FASTPATH_BUNDLE_ENV.items():
            assert env.get(k) == v, f"{cli}: expected {k}={v!r}, got {env.get(k)!r}"
        for k, v in required_v2_flags.items():
            assert env[k] == v
        hooks = runner.requested_hooks(env)
        assert "fastpath" in hooks
        assert "gdn_deferred_commit" in hooks
        assert runner.HOOK_FLAGS["fastpath"][1] == "sglang_qwen38_fastpath"
        assert env["TB21_REPORT_HOOKS"] == "1"

    # Explicit --env-kv overrides must still win over V2_FASTPATH_BUNDLE_ENV
    args_ov = ap.parse_args(
        [
            "--arm-name",
            "v2_ov",
            "--preset",
            "v2_clean_tb21",
            "--env-kv",
            "SGLANG_QWEN38_FASTPATH=0",
            "--env-kv",
            "SGLANG_FASTPATH_FP8_QUANT_FUSION=0",
            "--env-kv",
            "SGLANG_FASTPATH_FP8_NORM_MAX_M=256",
        ]
    )
    env_ov, _ = _make_server_env(args_ov, tmp_path)
    assert env_ov["SGLANG_QWEN38_FASTPATH"] == "0"
    assert env_ov["SGLANG_FASTPATH_FP8_QUANT_FUSION"] == "0"
    assert env_ov["SGLANG_FASTPATH_FP8_NORM_MAX_M"] == "256"
    assert env_ov["SGLANG_GDN_DEFERRED_COMMIT"] == "1"
    assert "fastpath" not in runner.requested_hooks(env_ov)
    assert "gdn_deferred_commit" in runner.requested_hooks(env_ov)


def test_slot1_router_argv_preserves_65536_and_4096_defaults(tmp_path: Path):
    if router_mod is None:  # pragma: no cover - aiohttp absent
        pytest.skip("aiohttp not installed")

    ap = runner.build_arg_parser()
    for cli in (
        ["--arm-name", "rtr_base"],
        ["--arm-name", "rtr_v2", "--preset", "v2_clean_tb21"],
    ):
        args = ap.parse_args(cli)
        rtr_argv = runner.build_router_argv(
            args,
            router_port=18090,
            replica_ports=[18290],
            out_dir=tmp_path,
        )
        assert "--default-max-tokens" not in rtr_argv
        assert "--min-avail-output-tokens" not in rtr_argv
        assert rtr_argv[2].endswith("local_sticky_openai_router.py")
        parsed = router_mod.build_arg_parser().parse_args(rtr_argv[3:])
        assert parsed.default_max_tokens == 65536
        assert parsed.min_avail_output_tokens == 4096


def test_detect_sglang_worker_crash_and_replica_fast_abort(tmp_path: Path):
    # Missing & healthy logs return None
    assert runner.detect_sglang_worker_crash(tmp_path / "missing.log") is None
    healthy_log = tmp_path / "sglang_healthy.log"
    healthy_log.write_text("INFO server ready\nINFO /health 200 OK\n", encoding="utf-8")
    assert runner.detect_sglang_worker_crash(healthy_log) is None

    # Fatal TP-worker crash signatures are caught even when padded past 128KB
    cases = [
        ("Subprocess scheduler_2 (pid=98765) exited unexpectedly", "Subprocess scheduler_"),
        (
            "[E ProcessGroupNCCL.cpp] Process group watchdog thread terminated with exception",
            "Process group watchdog thread terminated",
        ),
        ("RuntimeError: CUDA error: an illegal memory access was encountered", "CUDA error: an illegal memory access"),
    ]
    for idx, (line, expected_sig) in enumerate(cases):
        lp = tmp_path / f"crash_{idx}.log"
        lp.write_text(("INFO warmup line\n" * 10000) + line + "\n", encoding="utf-8")
        assert lp.stat().st_size > 131072
        matched = runner.detect_sglang_worker_crash(lp)
        assert matched is not None and expected_sig in matched

    # detect_sglang_replica_crash catches dead TP worker even while HTTP server Popen is still alive
    import subprocess

    crashed_log = tmp_path / "sglang_slot1.log"
    crashed_log.write_text("INFO booted\nERROR Subprocess scheduler_2 (pid=42) crashed!\n", encoding="utf-8")
    live_proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        reason = runner.detect_sglang_replica_crash([(0, 18290, crashed_log, {}, live_proc)])
    finally:
        live_proc.terminate()
        live_proc.wait(timeout=5.0)
    assert reason is not None
    assert "dp0" in reason and "18290" in reason and "Subprocess scheduler_" in reason

    assert "tp_worker_crash" in runner.RECOMMENDED_NEXT_ACTIONS
    report = runner.build_fatal_abort_report(
        arm_name="v2_arm",
        slot=1,
        trigger_reason=reason,
        triggered_alerts=["tp_worker_crash"],
        active_alerts=["tp_worker_crash"],
        fatal_streaks={},
        grace_samples=1,
        elapsed_min=4.5,
        completed_trials=12,
        total_trials=178,
        live_status={},
    )
    assert report["triggered_alerts"] == ["tp_worker_crash"]
    assert "scheduler" in report["recommended_next_action"].lower()



def test_lpt_order_v2_fp8_mailman_promoted_top8_and_89_unique():
    order_path = REPO_ROOT / "configs" / "tb21_order_v2_fp8_lpt.json"
    data = json.loads(order_path.read_text(encoding="utf-8"))
    tasks = data["tasks"]
    assert data["n_tasks"] == 89
    assert len(tasks) == 89
    assert len(set(tasks)) == 89  # zero duplicates, exact 89 unique tasks

    # mailman promoted into top-8 early wave (and therefore top-10)
    mailman_rank = tasks.index("mailman") + 1
    assert mailman_rank <= 8
    assert mailman_rank <= 10

    # scores_sec stays aligned and monotonically non-increasing
    scores = data["scores_sec"]
    assert set(scores.keys()) == set(tasks)
    score_vals = [float(scores[t]["score_s"]) for t in tasks]
    assert score_vals == sorted(score_vals, reverse=True)


# ---------------------------------------------------------------------------
# (h) Explicit --page-size, PR #12 SGLANG_MAMBA_SYNCFREE_TRACK_INDICES,
#     and opt-in --sparse-dense-above-len across 2x launcher & 5x driver
# ---------------------------------------------------------------------------


def _extract_flag_values(argv: list[str], flag: str) -> list[str]:
    vals: list[str] = []
    i = 0
    while i < len(argv):
        tok = argv[i]
        if tok == flag and i + 1 < len(argv):
            vals.append(argv[i + 1])
            i += 2
        elif tok.startswith(f"{flag}="):
            vals.append(tok.split("=", 1)[1])
            i += 1
        else:
            i += 1
    return vals


def test_page_size_defaults_overrides_and_no_duplicate(tmp_path: Path):
    ap = runner.build_arg_parser()

    # 1) Bare invocation: default 0 -> --page-size omitted from sglang argv
    args_bare = ap.parse_args(["--arm-name", "ps_bare"])
    argv_bare = runner.build_sglang_argv(args_bare, tp_size=4)
    assert args_bare.page_size == 0
    assert _extract_flag_values(argv_bare, "--page-size") == []

    # 2) --preset v2_clean_tb21 defaults --page-size to 64 and forwards it to driver
    args_v2 = ap.parse_args(["--arm-name", "ps_v2", "--preset", "v2_clean_tb21"])
    argv_v2 = runner.build_sglang_argv(args_v2, tp_size=4)
    assert args_v2.page_size == 64
    assert _extract_flag_values(argv_v2, "--page-size") == ["64"]
    drv_v2 = runner.build_driver_argv(
        args_v2,
        out_dir=tmp_path / "out",
        batched_tasks_slot=tmp_path / "tasks",
        nvme_jobs_slot=tmp_path / "jobs",
        router_port=18090,
        task_order_file=None,
    )
    assert _extract_flag_values(drv_v2, "--page-size") == ["64"]

    # 3) --sparse-arch d32_s3 defaults --page-size to 64 even without preset
    args_d32 = ap.parse_args(["--arm-name", "ps_d32", "--sparse-arch", "d32_s3"])
    argv_d32 = runner.build_sglang_argv(args_d32, tp_size=4)
    assert args_d32.page_size == 64
    assert _extract_flag_values(argv_d32, "--page-size") == ["64"]

    # 4) --sparse-arch d128_s1 without preset keeps default 0 (omitted)
    args_d128 = ap.parse_args(["--arm-name", "ps_d128", "--sparse-arch", "d128_s1"])
    argv_d128 = runner.build_sglang_argv(args_d128, tp_size=4)
    assert args_d128.page_size == 0
    assert _extract_flag_values(argv_d128, "--page-size") == []

    # 5) Explicit --page-size overrides preset/d32_s3 (both --page-size 1 and --page-size 0)
    args_ov1 = ap.parse_args(["--arm-name", "ps_ov1", "--preset", "v2_clean_tb21", "--page-size", "1"])
    argv_ov1 = runner.build_sglang_argv(args_ov1, tp_size=4)
    assert _extract_flag_values(argv_ov1, "--page-size") == ["1"]

    args_ov0 = ap.parse_args(["--arm-name", "ps_ov0", "--preset", "v2_clean_tb21", "--page-size", "0"])
    argv_ov0 = runner.build_sglang_argv(args_ov0, tp_size=4)
    assert _extract_flag_values(argv_ov0, "--page-size") == []

    # 6) Extra sglang args must NOT duplicate --page-size (both --sglang-extra-arg and --extra-sglang-arg alias)
    args_extra_split = ap.parse_args(
        [
            "--arm-name",
            "ps_extra_split",
            "--preset",
            "v2_clean_tb21",
            "--sglang-extra-arg=--page-size",
            "--sglang-extra-arg=32",
        ]
    )
    argv_extra_split = runner.build_sglang_argv(args_extra_split, tp_size=4)
    assert _extract_flag_values(argv_extra_split, "--page-size") == ["32"]

    args_extra_eq = ap.parse_args(
        [
            "--arm-name",
            "ps_extra_eq",
            "--sparse-arch",
            "d32_s3",
            "--extra-sglang-arg=--page-size=16",
        ]
    )
    argv_extra_eq = runner.build_sglang_argv(args_extra_eq, tp_size=4)
    assert _extract_flag_values(argv_extra_eq, "--page-size") == ["16"]

    # 7) Negative --page-size rejected in both runner and driver
    args_neg = ap.parse_args(["--arm-name", "ps_neg", "--page-size", "-4"])
    with pytest.raises(ValueError, match="--page-size"):
        runner.build_sglang_argv(args_neg, tp_size=4)
    with pytest.raises(ValueError, match="--page-size"):
        driver_mod.validate_page_size(-4)

    # 8) tb21_x5_driver.py defaults --page-size to 64 and accepts explicit overrides
    dap = driver_mod.build_arg_parser()
    d_default = dap.parse_args(["--output", str(tmp_path / "d1"), "--arm-name", "d1"])
    assert d_default.page_size == 64
    d_ov1 = dap.parse_args(["--output", str(tmp_path / "d2"), "--arm-name", "d2", "--page-size", "1"])
    assert d_ov1.page_size == 1
    d_ov0 = dap.parse_args(["--output", str(tmp_path / "d3"), "--arm-name", "d3", "--page-size", "0"])
    assert d_ov0.page_size == 0


def test_mamba_syncfree_track_indices_bundle_and_overrides(tmp_path: Path):
    assert runner.V2_FASTPATH_BUNDLE_ENV["SGLANG_MAMBA_SYNCFREE_TRACK_INDICES"] == "1"
    assert runner.V2_SPEED_BUNDLE_ENV["SGLANG_MAMBA_SYNCFREE_TRACK_INDICES"] == "1"
    assert "SGLANG_MAMBA_SYNCFREE_TRACK_INDICES" in runner.ROUTER_STRIP_ENV_KEYS

    ap = runner.build_arg_parser()

    # Bare invocation does not set SGLANG_MAMBA_SYNCFREE_TRACK_INDICES
    args_bare = ap.parse_args(["--arm-name", "ti_bare"])
    env_bare, _ = _make_server_env(args_bare, tmp_path)
    assert "SGLANG_MAMBA_SYNCFREE_TRACK_INDICES" not in env_bare

    # V2 preset / speed bundle sets it to "1"
    for cli in (
        ["--arm-name", "ti_v2", "--preset", "v2_clean_tb21"],
        ["--arm-name", "ti_bundle", "--v2-speed-bundle"],
    ):
        args = ap.parse_args(cli)
        env, _ = _make_server_env(args, tmp_path)
        assert env["SGLANG_MAMBA_SYNCFREE_TRACK_INDICES"] == "1"

    # Shell env override (SGLANG_MAMBA_SYNCFREE_TRACK_INDICES=0) is cleanly preserved
    args_shell = ap.parse_args(["--arm-name", "ti_shell", "--preset", "v2_clean_tb21"])
    env_shell, _ = _make_server_env(
        args_shell,
        tmp_path,
        base_env={"SGLANG_MAMBA_SYNCFREE_TRACK_INDICES": "0"},
    )
    assert env_shell["SGLANG_MAMBA_SYNCFREE_TRACK_INDICES"] == "0"

    # --env-kv and --extra-env alias override bundle to "0"
    for flag in ("--env-kv", "--extra-env"):
        args_kv = ap.parse_args(
            ["--arm-name", "ti_kv", "--preset", "v2_clean_tb21", flag, "SGLANG_MAMBA_SYNCFREE_TRACK_INDICES=0"]
        )
        env_kv, _ = _make_server_env(args_kv, tmp_path)
        assert env_kv["SGLANG_MAMBA_SYNCFREE_TRACK_INDICES"] == "0"

    # CLI --no-mamba-syncfree-track-indices disables under preset; --mamba-syncfree-track-indices opts in on bare
    args_cli_off = ap.parse_args(
        ["--arm-name", "ti_cli_off", "--preset", "v2_clean_tb21", "--no-mamba-syncfree-track-indices"]
    )
    env_cli_off, _ = _make_server_env(args_cli_off, tmp_path)
    assert env_cli_off["SGLANG_MAMBA_SYNCFREE_TRACK_INDICES"] == "0"

    args_cli_on = ap.parse_args(["--arm-name", "ti_cli_on", "--mamba-syncfree-track-indices"])
    env_cli_on, _ = _make_server_env(args_cli_on, tmp_path)
    assert env_cli_on["SGLANG_MAMBA_SYNCFREE_TRACK_INDICES"] == "1"

    # Explicit --env-kv beats --no-mamba-syncfree-track-indices
    args_kv_wins = ap.parse_args(
        [
            "--arm-name",
            "ti_kv_wins",
            "--no-mamba-syncfree-track-indices",
            "--env-kv",
            "SGLANG_MAMBA_SYNCFREE_TRACK_INDICES=1",
        ]
    )
    env_kv_wins, _ = _make_server_env(args_kv_wins, tmp_path)
    assert env_kv_wins["SGLANG_MAMBA_SYNCFREE_TRACK_INDICES"] == "1"


def test_sparse_dense_above_len_plumbing_2x_and_5x(tmp_path: Path):
    ap = runner.build_arg_parser()
    dap = driver_mod.build_arg_parser()

    # 1) Default 0: not exported, not forwarded, no sparse_config created on its own
    args_def = ap.parse_args(["--arm-name", "dal_def"])
    assert args_def.sparse_dense_above_len == 0
    env_def, _ = _make_server_env(args_def, tmp_path)
    assert "SGLANG_SPARSE_DENSE_ABOVE_LEN" not in env_def
    assert runner.build_sparse_config_meta(args_def) is None
    drv_def = runner.build_driver_argv(
        args_def,
        out_dir=tmp_path / "out_def",
        batched_tasks_slot=tmp_path / "tasks",
        nvme_jobs_slot=tmp_path / "jobs",
        router_port=18090,
        task_order_file=None,
    )
    assert "--sparse-dense-above-len" not in drv_def

    # 2) Opt-in 180000 in 2x launcher: exported, recorded in metadata, forwarded to driver
    args_opt = ap.parse_args(["--arm-name", "dal_opt", "--sparse-dense-above-len", "180000"])
    env_opt, _ = _make_server_env(args_opt, tmp_path)
    assert env_opt["SGLANG_SPARSE_DENSE_ABOVE_LEN"] == "180000"
    meta_opt = runner.build_sparse_config_meta(args_opt)
    assert meta_opt is not None
    assert meta_opt["sparse_dense_above_len"] == 180000
    assert meta_opt["env"]["SGLANG_SPARSE_DENSE_ABOVE_LEN"] == "180000"
    drv_opt = runner.build_driver_argv(
        args_opt,
        out_dir=tmp_path / "out_opt",
        batched_tasks_slot=tmp_path / "tasks",
        nvme_jobs_slot=tmp_path / "jobs",
        router_port=18090,
        task_order_file=None,
    )
    assert _extract_flag_values(drv_opt, "--sparse-dense-above-len") == ["180000"]

    # 3) Explicit --env-kv / --extra-env overrides --sparse-dense-above-len
    for flag, val in (("--env-kv", "200000"), ("--extra-env", "0")):
        args_ov = ap.parse_args(
            [
                "--arm-name",
                "dal_ov",
                "--sparse-dense-above-len",
                "180000",
                flag,
                f"SGLANG_SPARSE_DENSE_ABOVE_LEN={val}",
            ]
        )
        env_ov, _ = _make_server_env(args_ov, tmp_path)
        assert env_ov["SGLANG_SPARSE_DENSE_ABOVE_LEN"] == val

    # 4) tb21_x5_driver.py: default 0 vs opt-in 180000 + extra_env override + metadata
    d_def = dap.parse_args(["--output", str(tmp_path / "d_def"), "--arm-name", "d_def"])
    assert d_def.sparse_dense_above_len == 0
    assert driver_mod.build_sparse_env(d_def) == {}
    assert driver_mod.build_sparse_config_meta(d_def) is None

    d_opt = dap.parse_args(
        ["--output", str(tmp_path / "d_opt"), "--arm-name", "d_opt", "--sparse-dense-above-len", "180000"]
    )
    assert driver_mod.build_sparse_env(d_opt) == {"SGLANG_SPARSE_DENSE_ABOVE_LEN": "180000"}
    assert driver_mod.build_sparse_env(
        d_opt, extra_env={"SGLANG_SPARSE_DENSE_ABOVE_LEN": "0"}
    ) == {"SGLANG_SPARSE_DENSE_ABOVE_LEN": "0"}
    d_meta = driver_mod.build_sparse_config_meta(d_opt)
    assert d_meta is not None
    assert d_meta["sparse_dense_above_len"] == 180000
    assert d_meta["env"]["SGLANG_SPARSE_DENSE_ABOVE_LEN"] == "180000"

    # 5) Negative threshold rejected in both 2x launcher and 5x driver
    args_neg = ap.parse_args(["--arm-name", "dal_neg", "--sparse-dense-above-len", "-1"])
    with pytest.raises(ValueError, match="--sparse-dense-above-len"):
        _make_server_env(args_neg, tmp_path)
    d_neg = dap.parse_args(
        ["--output", str(tmp_path / "d_neg"), "--arm-name", "d_neg", "--sparse-dense-above-len", "-1"]
    )
    with pytest.raises(ValueError, match="--sparse-dense-above-len"):
        driver_mod.build_sparse_env(d_neg)




def test_d128_s4_hardened_defaults_reach_both_launchers(tmp_path):
    expected = {
        "SGLANG_SPARSE_SR3_PDL": "0",
        "SGLANG_SPARSE_PREFILL_K_OVERLAP": "0",
        "SGLANG_FASTPATH_MTP_FP8_DRAFT": "layer_only",
        "SGLANG_VERIFY_STAGE_BREADCRUMB": "1",
    }
    args = runner.build_arg_parser().parse_args(["--arm-name", "d128", "--sparse-arch", "d128_s4"])
    runner_env, _ = _make_server_env(args, tmp_path)
    master_env, _ = master.build_sglang_server_env(
        master.resolve_arm_spec("sglang_fp8_v2_sparse_d128_s4"),
        gpus="4,5,6,7", croot=tmp_path, hook_dir=tmp_path, base_env={},
    )
    for env in (runner_env, master_env):
        assert {key: env[key] for key in expected} == expected
