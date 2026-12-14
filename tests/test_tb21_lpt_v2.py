"""Unit tests for the named static TB2.1 LPT profile `v2_fp8_p90` and legacy `v1_bf16_dense_initial`."""

from __future__ import annotations

import heapq
import json
import math
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts import _tb21_common as common
from scripts import run_slot1_sglang_tb21_x2 as runner
from scripts import tb21_x5_driver as driver


def _extract_flag_value(argv: list[str], flag: str) -> str | None:
    for i, tok in enumerate(argv):
        if tok == flag and i + 1 < len(argv):
            return argv[i + 1]
        if tok.startswith(f"{flag}="):
            return tok.split("=", 1)[1]
    return None


def _create_fake_tasks(src_dir: Path, names: tuple[str, ...] | list[str]) -> None:
    for name in names:
        tdir = src_dir / name
        tdir.mkdir(parents=True, exist_ok=True)
        (tdir / "task.toml").write_text(
            "[agent]\ntimeout_sec = 900.0\n\n[verifier]\ntimeout_sec = 300.0\n",
            encoding="utf-8",
        )


def _sim_makespan_min(
    task_order: tuple[str, ...] | list[str],
    durs_s: dict[str, float],
    *,
    repeats: int,
    concurrency: int,
    repeat_schedule: str = "straggler_interleaved",
    straggler_wave_k: int = 24,
) -> float:
    specs = [{"path": f"/tasks/{t}"} for t in task_order]
    expanded = driver.expand_lpt_task_specs(
        specs,
        repeats=repeats,
        repeat_schedule=repeat_schedule,
        straggler_wave_k=straggler_wave_k,
        concurrency=concurrency,
    )
    workers = [0.0] * concurrency
    heapq.heapify(workers)
    max_end = 0.0
    for sp in expanded:
        tname = Path(sp["path"]).name
        start = heapq.heappop(workers)
        end = start + durs_s[tname]
        heapq.heappush(workers, end)
        if end > max_end:
            max_end = end
    return max_end / 60.0


def test_named_static_profiles_have_exact_89_canonical_tasks_and_zero_duplicates():
    config_path = REPO_ROOT / "configs" / "tb21_order_v2_fp8_lpt.json"
    canonical_tasks = set(json.loads(config_path.read_text(encoding="utf-8"))["tasks"])
    assert len(canonical_tasks) == 89

    assert common.DEFAULT_TB21_LPT_PROFILE == "v2_fp8_p90"
    assert driver.DEFAULT_TB21_LPT_PROFILE == "v2_fp8_p90"
    assert runner.DEFAULT_TB21_LPT_PROFILE == "v2_fp8_p90"

    assert set(common.TB21_LPT_PROFILES.keys()) == {"v1_bf16_dense_initial", "v2_fp8_p90"}

    for name, order in common.TB21_LPT_PROFILES.items():
        assert isinstance(order, tuple), f"{name} must be immutable tuple"
        assert len(order) == 89, f"{name} has {len(order)} != 89 tasks"
        assert len(set(order)) == 89, f"{name} contains duplicate tasks"
        assert set(order) == canonical_tasks, f"{name} task set diverged from canonical TB2.1 tasks"

    # Legacy v1 profile preserved intact for reproducibility
    v1 = common.get_tb21_lpt_profile("v1_bf16_dense_initial")
    assert v1[0] == "sam-cell-seg"
    assert v1[1] == "install-windows-3.11"
    assert v1[-1] == "vulnerable-secret"

    # v2_fp8_p90 scores cover all 89 tasks and are monotonically non-increasing
    v2 = common.get_tb21_lpt_profile("v2_fp8_p90")
    scores = common.TB21_LPT_V2_FP8_P90_SCORES_SEC
    assert set(scores.keys()) == canonical_tasks
    score_vals = [float(scores[t]["score_s"]) for t in v2]
    p90_vals = [float(scores[t]["p90_s"]) for t in v2]
    assert all(math.isfinite(s) and s > 0.0 for s in score_vals)
    assert all(math.isfinite(p) and p > 0.0 for p in p90_vals)
    assert score_vals == sorted(score_vals, reverse=True)


def test_v2_fp8_p90_promotes_known_fp8_stragglers_over_v1():
    v1_rank = {t: i + 1 for i, t in enumerate(common.TB21_LPT_ORDER_V1_BF16_DENSE_INITIAL)}
    v2_rank = {t: i + 1 for i, t in enumerate(common.TB21_LPT_ORDER_V2_FP8_P90)}

    # Top-19 stragglers launch all 5 repeats at t=0 under 5x C=96 straggler_interleaved
    assert v2_rank["regex-chess"] == 1
    assert v2_rank["mailman"] <= 16
    assert v2_rank["dna-assembly"] <= 19
    assert v2_rank["protein-assembly"] <= 16

    # Top-24 stragglers launch both repeats at t=0 under 2x C=48 straggler_interleaved
    assert v2_rank["gpt2-codegolf"] <= 24
    assert v2_rank["make-doom-for-mips"] <= 24

    # Historical late-launched FP8 stragglers promoted by >= 10 ranks vs v1
    for task_name in (
        "write-compressor",
        "tune-mjcf",
        "chess-best-move",
        "sanitize-git-repo",
        "overfull-hbox",
    ):
        assert v2_rank[task_name] <= v1_rank[task_name] - 10, (
            f"{task_name} not promoted enough: v1={v1_rank[task_name]} -> v2={v2_rank[task_name]}"
        )


def test_profile_resolvers_and_cli_defaults_for_2x_and_5x_drivers(tmp_path: Path):
    assert common.resolve_task_order_profile(None) == "v2_fp8_p90"
    assert common.resolve_task_order_profile("") == "v2_fp8_p90"
    assert common.resolve_task_order_profile("v2_fp8_p90") == "v2_fp8_p90"
    assert common.resolve_task_order_profile("v1_bf16_dense_initial") == "v1_bf16_dense_initial"
    assert common.resolve_task_order_profile("dynamic") is None
    assert common.resolve_task_order_profile("none") is None
    with pytest.raises(ValueError, match="Unsupported TB2.1 LPT profile"):
        common.get_tb21_lpt_profile("nonexistent_profile")

    # 5x driver defaults to v2_fp8_p90 and respects explicit overrides
    drv_ap = driver.build_arg_parser()
    drv_default = drv_ap.parse_args(["--output", str(tmp_path / "out"), "--arm-name", "arm_def"])
    assert drv_default.task_order_profile == "v2_fp8_p90"
    assert drv_default.task_order_file is None
    assert driver.resolve_driver_order_selection(
        drv_default.task_order_file, drv_default.task_order_profile
    ) == (None, "v2_fp8_p90")

    drv_v1 = drv_ap.parse_args(
        ["--output", str(tmp_path / "out"), "--arm-name", "arm_v1", "--task-order-profile", "v1_bf16_dense_initial"]
    )
    assert driver.resolve_driver_order_selection(
        drv_v1.task_order_file, drv_v1.task_order_profile
    ) == (None, "v1_bf16_dense_initial")

    custom_order = tmp_path / "custom.json"
    assert driver.resolve_driver_order_selection(str(custom_order), "v2_fp8_p90") == (
        custom_order.resolve(),
        None,
    )
    assert driver.resolve_driver_order_selection("dynamic", "v2_fp8_p90") == (None, None)
    assert driver.resolve_driver_order_selection(None, "dynamic") == (None, None)

    # 2x runner defaults to v2_fp8_p90 and forwards --task-order-profile to tb21_x5_driver.py
    run_ap = runner.build_arg_parser()
    run_default = run_ap.parse_args(["--arm-name", "arm_x2"])
    assert run_default.task_order_profile == "v2_fp8_p90"
    argv_def = runner.build_driver_argv(
        run_default,
        out_dir=tmp_path / "out",
        batched_tasks_slot=tmp_path / "batched",
        nvme_jobs_slot=tmp_path / "jobs",
        router_port=18090,
        task_order_file=None,
    )
    assert _extract_flag_value(argv_def, "--task-order-file") is None
    assert _extract_flag_value(argv_def, "--task-order-profile") == "v2_fp8_p90"

    run_v1 = run_ap.parse_args(["--arm-name", "arm_x2_v1", "--task-order-profile", "v1_bf16_dense_initial"])
    argv_v1 = runner.build_driver_argv(
        run_v1,
        out_dir=tmp_path / "out",
        batched_tasks_slot=tmp_path / "batched",
        nvme_jobs_slot=tmp_path / "jobs",
        router_port=18090,
        task_order_file=None,
    )
    assert _extract_flag_value(argv_v1, "--task-order-profile") == "v1_bf16_dense_initial"

    run_dyn = run_ap.parse_args(["--arm-name", "arm_x2_dyn", "--task-order-file", "dynamic"])
    argv_dyn = runner.build_driver_argv(
        run_dyn,
        out_dir=tmp_path / "out",
        batched_tasks_slot=tmp_path / "batched",
        nvme_jobs_slot=tmp_path / "jobs",
        router_port=18090,
        task_order_file=None,
    )
    assert _extract_flag_value(argv_dyn, "--task-order-file") is None
    assert _extract_flag_value(argv_dyn, "--task-order-profile") == "dynamic"

    argv_explicit_file = runner.build_driver_argv(
        run_default,
        out_dir=tmp_path / "out",
        batched_tasks_slot=tmp_path / "batched",
        nvme_jobs_slot=tmp_path / "jobs",
        router_port=18090,
        task_order_file=custom_order,
    )
    assert _extract_flag_value(argv_explicit_file, "--task-order-file") == str(custom_order)
    assert _extract_flag_value(argv_explicit_file, "--task-order-profile") is None


def test_prepare_lpt_batched_tasks_applies_profiles_and_preserves_file_precedence(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    src_dir = tmp_path / "src_tasks"
    _create_fake_tasks(src_dir, common.TB21_LPT_ORDER_V2_FP8_P90)

    # 1) Built-in v2_fp8_p90 profile
    specs_v2, source_v2 = driver.prepare_lpt_batched_tasks(
        src_tasks_dir=src_dir,
        dst_tasks_dir=tmp_path / "dst_v2",
        lpt_profile="v2_fp8_p90",
    )
    out_v2 = capsys.readouterr().out
    assert source_v2 == "frozen_static:v2_fp8_p90"
    assert [Path(sp["path"]).name for sp in specs_v2] == list(common.TB21_LPT_ORDER_V2_FP8_P90)
    assert "version=v2_fp8_p90" in out_v2
    assert "stale frozen order" not in out_v2

    # 2) Legacy v1_bf16_dense_initial profile preserved intact + warns about staleness
    specs_v1, source_v1 = driver.prepare_lpt_batched_tasks(
        src_tasks_dir=src_dir,
        dst_tasks_dir=tmp_path / "dst_v1",
        lpt_profile="v1_bf16_dense_initial",
    )
    out_v1 = capsys.readouterr().out
    assert source_v1 == "frozen_static:v1_bf16_dense_initial"
    assert [Path(sp["path"]).name for sp in specs_v1] == list(common.TB21_LPT_ORDER_V1_BF16_DENSE_INITIAL)
    assert "WARNING: Loaded stale frozen order version=v1_bf16_dense_initial" in out_v1

    # 3) Dynamic profile falls back to empirical LPT
    specs_dyn, source_dyn = driver.prepare_lpt_batched_tasks(
        src_tasks_dir=src_dir,
        dst_tasks_dir=tmp_path / "dst_dyn",
        lpt_profile="dynamic",
    )
    assert source_dyn == "empirical_LPT_grouped_repeats"
    assert len(specs_dyn) == 89

    # 4) Explicit frozen_order_file overrides lpt_profile
    custom_file = tmp_path / "custom_order.json"
    reversed_order = list(reversed(common.TB21_LPT_ORDER_V2_FP8_P90))
    custom_file.write_text(
        json.dumps({"version": "custom_test", "tasks": reversed_order}),
        encoding="utf-8",
    )
    specs_file, source_file = driver.prepare_lpt_batched_tasks(
        src_tasks_dir=src_dir,
        dst_tasks_dir=tmp_path / "dst_file",
        frozen_order_file=custom_file,
        lpt_profile="v2_fp8_p90",
    )
    assert source_file == "frozen_static:custom_test"
    assert [Path(sp["path"]).name for sp in specs_file] == reversed_order

    # 5) Explicit selected_names (--task-names subset) still honors existing frozen_order_file
    #    and built-in lpt_profile, while never auto-creating a nonexistent frozen_order_file.
    subset = list(common.TB21_LPT_ORDER_V2_FP8_P90[:10])
    specs_sub_file, source_sub_file = driver.prepare_lpt_batched_tasks(
        src_tasks_dir=src_dir,
        dst_tasks_dir=tmp_path / "dst_sub_file",
        selected_names=subset,
        frozen_order_file=custom_file,
        lpt_profile="v2_fp8_p90",
    )
    assert source_sub_file == "frozen_static:custom_test"
    assert [Path(sp["path"]).name for sp in specs_sub_file] == list(reversed(subset))

    specs_sub_prof, source_sub_prof = driver.prepare_lpt_batched_tasks(
        src_tasks_dir=src_dir,
        dst_tasks_dir=tmp_path / "dst_sub_prof",
        selected_names=list(reversed(subset)),
        lpt_profile="v2_fp8_p90",
    )
    assert source_sub_prof == "frozen_static:v2_fp8_p90"
    assert [Path(sp["path"]).name for sp in specs_sub_prof] == subset

    missing_file = tmp_path / "should_not_create.json"
    specs_sub_missing, source_sub_missing = driver.prepare_lpt_batched_tasks(
        src_tasks_dir=src_dir,
        dst_tasks_dir=tmp_path / "dst_sub_missing",
        selected_names=subset,
        frozen_order_file=missing_file,
        lpt_profile=None,
    )
    assert not missing_file.exists()
    assert source_sub_missing == "empirical_LPT_grouped_repeats"
    assert len(specs_sub_missing) == len(subset)


def test_offline_lpt_simulation_v2_fp8_p90_beats_v1_at_c48_and_c96():
    # Deterministic FP8 p90 durations (capped at 5400s = 4500s agent + 900s verifier cap)
    p90_durs = {
        t: min(5400.0, float(meta["p90_s"]))
        for t, meta in common.TB21_LPT_V2_FP8_P90_SCORES_SEC.items()
    }
    score_durs = {
        t: min(5400.0, float(meta["score_s"]))
        for t, meta in common.TB21_LPT_V2_FP8_P90_SCORES_SEC.items()
    }

    # 5x (C=96, straggler_interleaved): v2_fp8_p90 saves >= 15 min vs v1_bf16_dense_initial
    v1_5x_p90 = _sim_makespan_min(
        common.TB21_LPT_ORDER_V1_BF16_DENSE_INITIAL,
        p90_durs,
        repeats=5,
        concurrency=96,
        repeat_schedule="straggler_interleaved",
    )
    v2_5x_p90 = _sim_makespan_min(
        common.TB21_LPT_ORDER_V2_FP8_P90,
        p90_durs,
        repeats=5,
        concurrency=96,
        repeat_schedule="straggler_interleaved",
    )
    assert v1_5x_p90 - v2_5x_p90 >= 15.0, f"Expected >=15m 5x savings, got {v1_5x_p90:.1f}m -> {v2_5x_p90:.1f}m"

    # 2x (C=48, grouped & straggler_interleaved): v2_fp8_p90 is strictly faster than v1
    v1_2x_grp = _sim_makespan_min(
        common.TB21_LPT_ORDER_V1_BF16_DENSE_INITIAL,
        score_durs,
        repeats=2,
        concurrency=48,
        repeat_schedule="grouped",
    )
    v2_2x_grp = _sim_makespan_min(
        common.TB21_LPT_ORDER_V2_FP8_P90,
        score_durs,
        repeats=2,
        concurrency=48,
        repeat_schedule="grouped",
    )
    assert v2_2x_grp < v1_2x_grp - 3.0, f"Expected >3m 2x grouped savings, got {v1_2x_grp:.1f}m -> {v2_2x_grp:.1f}m"

    v1_2x_si = _sim_makespan_min(
        common.TB21_LPT_ORDER_V1_BF16_DENSE_INITIAL,
        p90_durs,
        repeats=2,
        concurrency=48,
        repeat_schedule="straggler_interleaved",
    )
    v2_2x_si = _sim_makespan_min(
        common.TB21_LPT_ORDER_V2_FP8_P90,
        p90_durs,
        repeats=2,
        concurrency=48,
        repeat_schedule="straggler_interleaved",
    )
    assert v2_2x_si <= v1_2x_si
