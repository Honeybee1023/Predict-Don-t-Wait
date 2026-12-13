#!/usr/bin/env python3
"""Terminal-Bench 2.1 (89 tasks x 5 attempts = 445 trials) E2E Harbor + Terminus-2 Driver.

Runs Harbor `terminus-2` (`interleaved_thinking=true`, `temperature=1.0`, `256K` ctx, `32K` max output)
against our local prefix-sticky OpenAI router (`127.0.0.1:<router_port>`) using pre-unpacked NVMe
Apptainer sandboxes, and produces a unified JSON summary with:
  - `avg_at_5_pct` (`mean` across all trials) & `std_across_5_repeats_pct`
  - `pass_at_5_pct` (% of 89 tasks solved in >=1 of 5 attempts) & `pass_all_5_pct`
  - `e2e_wall_s` / `e2e_wall_min` (end-to-end benchmark completion wall-clock time)
  - `router_stats` (pure `llm_busy_wall_s`, `total_prompt_tokens`, `prefix_cache_hit_rate`,
    `total_completion_tokens`, `effective_output_tok_s_over_span`, `effective_output_tok_s_over_busy`,
    and context-length bucket breakdown).
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from contextlib import contextmanager
from datetime import datetime
import glob
import http.client
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import time
try:
    import tomllib  # type: ignore[import-not-found]
except ModuleNotFoundError:  # Python < 3.11 fallback
    try:
        import tomli as tomllib  # type: ignore[import-not-found]
    except ModuleNotFoundError:
        tomllib = None  # type: ignore[assignment]
import urllib.error
import urllib.request


def _loads_toml(raw: str) -> dict:
    if tomllib is not None:
        return tomllib.loads(raw)
    doc: dict[str, dict] = {}
    cur_sec: dict | None = None
    for ln in raw.splitlines():
        s = ln.split("#", 1)[0].strip()
        if not s:
            continue
        if s.startswith("[") and s.endswith("]"):
            sec_name = s[1:-1].strip()
            cur_sec = doc.setdefault(sec_name, {})
            continue
        if "=" in s and cur_sec is not None:
            k, v = s.split("=", 1)
            k = k.strip()
            v = v.strip()
            if (v.startswith('"') and v.endswith('"')) or (v.startswith("'") and v.endswith("'")):
                cur_sec[k] = v[1:-1]
            elif v.lower() in ("true", "false"):
                cur_sec[k] = v.lower() == "true"
            else:
                try:
                    cur_sec[k] = float(v) if "." in v else int(v)
                except ValueError:
                    cur_sec[k] = v
    return doc


def http_json(
    url: str,
    method: str = "GET",
    body: dict | None = None,
    timeout: int = 30,
    *,
    retries: int = 2,
    retry_backoff_s: float = 0.5,
) -> dict:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    n_retries = max(0, int(retries))
    last_exc: Exception | None = None
    for attempt in range(n_retries + 1):
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            # Never retry 4xx client errors; allow bounded retry on transient 5xx.
            if exc.code < 500 or attempt >= n_retries:
                raise
            last_exc = exc
        except (urllib.error.URLError, http.client.HTTPException, TimeoutError, OSError) as exc:
            if attempt >= n_retries:
                raise
            last_exc = exc
        if retry_backoff_s > 0:
            time.sleep(retry_backoff_s * (2 ** attempt))
    assert last_exc is not None
    raise last_exc


def probe_router_health(
    router_base: str,
    *,
    timeout: int = 12,
    retries: int = 2,
    retry_backoff_s: float = 0.5,
) -> tuple[bool, str]:
    """Probe router `/health` with bounded retry and return `(ok, diagnostic_detail)`."""
    try:
        hd = http_json(
            f"{router_base}/health",
            method="GET",
            timeout=timeout,
            retries=retries,
            retry_backoff_s=retry_backoff_s,
        )
        if bool(hd.get("ok")):
            return True, "ok"
        return False, f"unhealthy payload: {hd}"
    except urllib.error.HTTPError as exc:
        body_snippet = ""
        try:
            raw = exc.read()
            if raw:
                body_snippet = raw.decode("utf-8", errors="replace").strip()[:200]
        except Exception:
            pass
        detail = f"HTTP {exc.code}" + (f": {body_snippet}" if body_snippet else f": {exc.reason}")
        return False, detail
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}"


def count_harbor_log_connect_errors(log_path: Path) -> dict[str, int]:
    """Count transient transport connect-error signatures in a Harbor run/resume log."""
    counts = {
        "httpx_connect_error": 0,
        "httpcore_connect_error": 0,
        "cannot_connect_to_host": 0,
        "total": 0,
    }
    if not log_path.is_file():
        return counts
    try:
        with log_path.open("r", encoding="utf-8", errors="replace") as fh:
            for ln in fh:
                matched = False
                if "httpx.ConnectError" in ln:
                    counts["httpx_connect_error"] += 1
                    matched = True
                if "httpcore.ConnectError" in ln:
                    counts["httpcore_connect_error"] += 1
                    matched = True
                if "Cannot connect to host" in ln:
                    counts["cannot_connect_to_host"] += 1
                    matched = True
                if matched:
                    counts["total"] += 1
    except OSError:
        pass
    return counts


def atomic_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    tmp.replace(path)


_AGENT_TIMEOUT_RE = re.compile(r"(\[agent\]\s*\ntimeout_sec\s*=\s*)([0-9.]+)")


try:
    from scripts import _tb21_common as _common
except ModuleNotFoundError:
    _scripts_dir = str(Path(__file__).resolve().parent)
    if _scripts_dir not in sys.path:
        sys.path.insert(0, _scripts_dir)
    import _tb21_common as _common  # type: ignore[no-redef]

DEFAULT_TB21_LPT_PROFILE = _common.DEFAULT_TB21_LPT_PROFILE
TB21_LPT_ORDER_V1_BF16_DENSE_INITIAL = _common.TB21_LPT_ORDER_V1_BF16_DENSE_INITIAL
TB21_LPT_ORDER_V2_FP8_P90 = _common.TB21_LPT_ORDER_V2_FP8_P90
TB21_LPT_PROFILES = _common.TB21_LPT_PROFILES
TB21_LPT_PROFILE_CHOICES = _common.TB21_LPT_PROFILE_CHOICES
TB21_LPT_V2_FP8_P90_SCORES_SEC = _common.TB21_LPT_V2_FP8_P90_SCORES_SEC
get_tb21_lpt_profile = _common.get_tb21_lpt_profile
resolve_task_order_profile = _common.resolve_task_order_profile

try:
    from tb21_accounting import job_accounting, read_call_ledger
except ModuleNotFoundError:  # Package import from repository root
    from scripts.tb21_accounting import job_accounting, read_call_ledger


def _hardlink_or_copy(src: str, dst: str) -> None:
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def _load_empirical_durations(nvme_jobs_dir: Path | None) -> dict[str, float]:
    """Read empirical task durations (seconds) from prior Harbor runs on NVMe to prevent nominal-short heavy stragglers."""
    if nvme_jobs_dir is None or not nvme_jobs_dir.exists():
        return {}
    by_task: dict[str, list[float]] = defaultdict(list)
    for rf in nvme_jobs_dir.glob("*/*__*/result.json"):
        try:
            d = json.loads(rf.read_text(encoding="utf-8"))
            sa = d.get("started_at")
            fa = d.get("finished_at")
            if not sa or not fa:
                continue
            dur = (datetime.fromisoformat(fa) - datetime.fromisoformat(sa)).total_seconds()
            if dur <= 1.0:
                continue
            raw_name = d.get("task_name") or rf.parent.name.split("__")[0]
            tname = raw_name.split("/")[-1]
            by_task[tname].append(dur)
        except Exception:
            continue
    out: dict[str, float] = {}
    for tname, durs in by_task.items():
        ds = sorted(durs)
        p75 = ds[min(len(ds) - 1, int(len(ds) * 0.75))]
        out[tname] = round(0.7 * p75 + 0.3 * ds[-1], 1)
    return out


def _apply_verifier_timeout_hygiene(
    raw: str,
    doc: dict,
    tname: str,
    verifier_timeout_cap_s: float,
    *,
    warn_high_verifier_timeout: bool = True,
) -> str:
    """Warn on high [verifier] timeout_sec (>1800s) or cap it when verifier_timeout_cap_s > 0."""
    v_raw = (doc.get("verifier") or {}).get("timeout_sec")
    if v_raw is None:
        return raw
    try:
        v_sec = float(v_raw)
    except (TypeError, ValueError):
        return raw
    if verifier_timeout_cap_s > 0.0 and v_sec > verifier_timeout_cap_s:
        cap_val = round(float(verifier_timeout_cap_s), 1)
        lines = raw.splitlines(keepends=True)
        in_verifier = False
        replaced = False
        for i, ln in enumerate(lines):
            stripped = ln.strip()
            if stripped.startswith("[") and stripped.endswith("]"):
                in_verifier = stripped == "[verifier]"
                continue
            if in_verifier and re.match(r"^timeout_sec\s*=", stripped):
                lines[i] = re.sub(
                    r"^(\s*timeout_sec\s*=\s*)([0-9.]+)",
                    rf"\g<1>{cap_val}",
                    ln,
                    count=1,
                )
                replaced = True
                break
        if replaced:
            new_raw = "".join(lines)
            check_doc = _loads_toml(new_raw)
            assert abs(float(check_doc["verifier"]["timeout_sec"]) - cap_val) < 1e-3
            print(
                f"[tb21_x5] Capped [verifier] timeout_sec for {tname}: {v_sec}s -> {cap_val}s",
                flush=True,
            )
            return new_raw
    elif warn_high_verifier_timeout and verifier_timeout_cap_s <= 0.0 and v_sec > 1800.0:
        print(
            f"[tb21_x5] WARNING: {tname} has high [verifier] timeout_sec={v_sec}s (> 1800s; "
            f"pass --verifier-max-timeout-sec to cap)",
            flush=True,
        )
    return raw


def prepare_lpt_batched_tasks(
    src_tasks_dir: Path,
    dst_tasks_dir: Path,
    selected_names: list[str] | None = None,
    timeout_mult: float = 2.5,
    timeout_floor_s: float = 2400.0,
    timeout_cap_s: float = 4500.0,
    nvme_jobs_dir: Path | None = None,
    frozen_order_file: Path | None = None,
    lpt_profile: str | None = None,
    verifier_timeout_cap_s: float = 0.0,
    warn_high_verifier_timeout: bool = True,
) -> tuple[list[dict[str, str]], str]:
    """Stage hardlinked task wrappers (passes Harbor `validate_input_tree`) with batched-fair timeouts, using a frozen static order file or named profile when present."""
    dst_tasks_dir.mkdir(parents=True, exist_ok=True)
    allow = set(selected_names) if selected_names else None
    emp_dur = _load_empirical_durations(nvme_jobs_dir)
    entries: list[tuple[float, float, str, Path]] = []

    for src_t in sorted(src_tasks_dir.iterdir()):
        toml_p = src_t / "task.toml"
        if not src_t.is_dir() or not toml_p.exists():
            continue
        tname = src_t.name
        if allow is not None and tname not in allow:
            continue
        raw = toml_p.read_text(encoding="utf-8")
        doc = _loads_toml(raw)
        orig_t = float((doc.get("agent") or {}).get("timeout_sec", 900.0))
        eff_t = round(min(timeout_cap_s, max(timeout_floor_s, orig_t * timeout_mult)), 1)

        dst_t = dst_tasks_dir / tname
        # Remove any stale symlinked children from earlier run so `resolve().is_relative_to(dst_t)` is 100% satisfied
        if dst_t.exists():
            has_symlinks = any(p.is_symlink() for p in dst_t.rglob("*")) or any(
                c.is_symlink() for c in dst_t.iterdir()
            )
            if has_symlinks:
                shutil.rmtree(dst_t)
        if not dst_t.exists():
            shutil.copytree(src_t, dst_t, symlinks=False, copy_function=_hardlink_or_copy)

        new_raw, n_sub = _AGENT_TIMEOUT_RE.subn(rf"\g<1>{eff_t}", raw, count=1)
        if n_sub == 0:
            new_raw = raw.rstrip() + f"\n\n[agent]\ntimeout_sec = {eff_t}\n"
        new_raw = _apply_verifier_timeout_hygiene(
            new_raw,
            doc,
            tname,
            verifier_timeout_cap_s,
            warn_high_verifier_timeout=warn_high_verifier_timeout,
        )
        check_doc = _loads_toml(new_raw)
        assert abs(float(check_doc["agent"]["timeout_sec"]) - eff_t) < 1e-3
        tmp_toml = dst_t / f"task.toml.tmp.{os.getpid()}"
        tmp_toml.write_text(new_raw, encoding="utf-8")
        tmp_toml.replace(dst_t / "task.toml")
        sort_score = emp_dur.get(tname, orig_t * 0.85)
        entries.append((sort_score, orig_t, tname, dst_t))

    entries.sort(key=lambda x: (x[0], x[1], x[2]), reverse=True)
    order_source = "empirical_LPT_grouped_repeats"

    def _warn_static_order(fver: str, origin_label: str, scores_meta: dict) -> None:
        if fver == "v1_bf16_dense_initial":
            print(
                f"[tb21_x5] WARNING: Loaded stale frozen order version={fver} from {origin_label}; "
                f"prefer static profile v2_fp8_p90 or configs/tb21_order_v2_fp8_lpt.json!",
                flush=True,
            )
        misplaced: list[tuple[str, int, float]] = []
        for idx, (_score, _orig_t, tname, _path) in enumerate(entries):
            if idx < 32:
                continue
            known_dur = emp_dur.get(tname)
            if known_dur is None:
                raw_sc = scores_meta.get(tname)
                if isinstance(raw_sc, (int, float)):
                    known_dur = float(raw_sc)
                elif isinstance(raw_sc, dict) and raw_sc.get("score_s") is not None:
                    known_dur = float(raw_sc["score_s"])
            if known_dur is not None and known_dur >= 1800.0:
                misplaced.append((tname, idx + 1, round(known_dur, 1)))
        if misplaced:
            print(
                f"[tb21_x5] WARNING: Frozen order {origin_label} (version={fver}) places "
                f"{len(misplaced)} empirical straggler(s) (>=1800s) past rank 32: {misplaced}",
                flush=True,
            )

    if allow is None and frozen_order_file is not None:
        if frozen_order_file.exists():
            fdata = json.loads(frozen_order_file.read_text(encoding="utf-8"))
            ftasks = list(fdata.get("tasks") or fdata.get("order") or [])
            fver = str(fdata.get("version") or "v1")
            rank_map = {t: idx for idx, t in enumerate(ftasks)}
            entries.sort(key=lambda x: (rank_map.get(x[2], 100000), -x[0], x[2]))
            order_source = f"frozen_static:{fver}"
            print(
                f"[tb21_x5] Loaded frozen static task order ({len(ftasks)} tasks, version={fver}) from {frozen_order_file}; "
                f"top-10={[x[2] for x in entries[:10]]}",
                flush=True,
            )
            scores_meta = fdata.get("scores_sec") if isinstance(fdata.get("scores_sec"), dict) else {}
            _warn_static_order(fver, str(frozen_order_file), scores_meta)
        else:
            atomic_json(
                frozen_order_file,
                {
                    "version": "v1_initial_lpt",
                    "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "tasks": [x[2] for x in entries],
                },
            )
            order_source = "frozen_static:v1_initial_lpt"
            print(
                f"[tb21_x5] Saved initial frozen static task order ({len(entries)} tasks) to {frozen_order_file}; "
                f"top-10={[x[2] for x in entries[:10]]}",
                flush=True,
            )
    elif allow is None and lpt_profile is not None:
        eff_profile = resolve_task_order_profile(lpt_profile)
        if eff_profile is not None:
            ptasks = get_tb21_lpt_profile(eff_profile)
            rank_map = {t: idx for idx, t in enumerate(ptasks)}
            entries.sort(key=lambda x: (rank_map.get(x[2], 100000), -x[0], x[2]))
            order_source = f"frozen_static:{eff_profile}"
            print(
                f"[tb21_x5] Loaded built-in static task order profile ({len(ptasks)} tasks, version={eff_profile}); "
                f"top-10={[x[2] for x in entries[:10]]}",
                flush=True,
            )
            scores_meta = TB21_LPT_V2_FP8_P90_SCORES_SEC if eff_profile == "v2_fp8_p90" else {}
            _warn_static_order(eff_profile, f"profile:{eff_profile}", scores_meta)
        elif emp_dur:
            top10 = [(t, s) for s, _, t, _ in entries[:10]]
            print(f"[tb21_x5] Empirical LPT loaded ({len(emp_dur)} tasks); top-10={top10}", flush=True)
        else:
            print(f"[tb21_x5] Task order ({order_source}, {len(entries)} tasks); top-10={[x[2] for x in entries[:10]]}", flush=True)
    elif emp_dur:
        top10 = [(t, s) for s, _, t, _ in entries[:10]]
        print(f"[tb21_x5] Empirical LPT loaded ({len(emp_dur)} tasks); top-10={top10}", flush=True)
    else:
        print(f"[tb21_x5] Task order ({order_source}, {len(entries)} tasks); top-10={[x[2] for x in entries[:10]]}", flush=True)

    return [{"path": str(p)} for _, _, _, p in entries], order_source


def resolve_effective_straggler_wave_k(
    straggler_wave_k: int,
    *,
    repeats: int,
    concurrency: int | None = None,
    log_clamp: bool = True,
) -> int:
    """Clamp `straggler_wave_k` to `max(1, concurrency // max(1, repeats))` when `k * repeats > concurrency`.

    Prevents Wave-N of top stragglers (e.g. Wave-5 of Top-24 at C=96, R=5 -> 120 > 96)
    from queueing 15-35 min behind t=0 and inflating tail makespan.
    """
    req_k = max(1, int(straggler_wave_k))
    n_rep = max(1, int(repeats))
    if concurrency is None or int(concurrency) <= 0:
        return req_k
    conc = int(concurrency)
    if req_k * n_rep > conc:
        eff_k = min(req_k, max(1, conc // n_rep))
        if log_clamp and eff_k < req_k:
            print(
                f"[tb21_x5] Clamping straggler_wave_k={req_k} -> {eff_k} "
                f"(repeats={n_rep}, concurrency={conc}; {req_k}*{n_rep}={req_k * n_rep} > {conc}) "
                f"so all {n_rep} repeat waves of top-{eff_k} stragglers launch at t=0",
                flush=True,
            )
        return eff_k
    return req_k


def expand_lpt_task_specs(
    lpt_task_specs: list[dict[str, str]],
    repeats: int,
    *,
    repeat_schedule: str = "straggler_interleaved",
    straggler_wave_k: int = 24,
    concurrency: int | None = None,
) -> list[dict[str, str]]:
    """Expand LPT-ordered task specs across `repeats` attempts.

    Schedules:
      - `straggler_interleaved` (default): round-robins the top-K heaviest tasks across
        all `repeats` waves first, then round-robins the remaining faster tasks across
        all `repeats` waves. Avoids launching `repeats` simultaneous identical copies at
        t=0 (no 5x build/CPU storm) while still starting all `repeats` copies of the top
        stragglers early enough to avoid tail makespan inflation. When `concurrency` is
        provided, effective K is clamped to `min(straggler_wave_k, max(1, concurrency // repeats))`
        whenever `straggler_wave_k * repeats > concurrency`.
      - `interleaved`: pure round-robin across all tasks per wave.
      - `grouped`: legacy `[t0]*R + [t1]*R + ...`.
    """
    n_rep = int(repeats)
    if n_rep <= 0 or not lpt_task_specs:
        return []
    sched = str(repeat_schedule or "straggler_interleaved").strip()
    if sched == "grouped":
        return [spec for spec in lpt_task_specs for _ in range(n_rep)]
    if sched == "interleaved":
        return [spec for _ in range(n_rep) for spec in lpt_task_specs]
    if sched == "straggler_interleaved":
        eff_k = resolve_effective_straggler_wave_k(
            straggler_wave_k,
            repeats=n_rep,
            concurrency=concurrency,
            log_clamp=True,
        )
        k = min(len(lpt_task_specs), eff_k)
        heavy = lpt_task_specs[:k]
        rest = lpt_task_specs[k:]
        expanded = [spec for _ in range(n_rep) for spec in heavy]
        if rest:
            expanded.extend(spec for _ in range(n_rep) for spec in rest)
        return expanded
    raise ValueError(
        f"Unsupported repeat_schedule={repeat_schedule!r}; "
        f"expected one of 'straggler_interleaved', 'interleaved', 'grouped'"
    )


DEFAULT_CPU_HEAVY_TASKS: tuple[str, ...] = (
    "compile-compcert",
    "build-pov-ray",
    "caffe-cifar-10",
    "train-fasttext",
    "install-windows-3.11",
    "protein-assembly",
    "extract-moves-from-video",
    "video-processing",
    "sam-cell-seg",
    "dna-assembly",
    "mteb-leaderboard",
    "path-tracing-reverse",
    "make-doom-for-mips",
    "gpt2-codegolf",
)


def _spec_task_name(spec: dict[str, str]) -> str:
    return Path(str(spec.get("path") or "")).name


def stagger_cpu_heavy_specs(
    specs: list[dict[str, str]],
    *,
    concurrency: int = 64,
    max_heavy_per_window: int = 0,
    cpu_heavy_tasks: tuple[str, ...] | list[str] | set[str] | None = None,
) -> list[dict[str, str]]:
    """Optional queue-level staggering to prevent CPU-heavy tasks clustering at T=0.

    When `max_heavy_per_window > 0` and `< concurrency`, spaces tasks in `cpu_heavy_tasks`
    by at least `ceil(concurrency / max_heavy_per_window)` queue slots so every contiguous
    `concurrency`-wide launch window contains at most `max_heavy_per_window` heavy trials
    (preserving relative order and returning an exact permutation without touching any task
    definition or timeout).
    """
    cap = int(max_heavy_per_window)
    window = max(1, int(concurrency))
    if cap <= 0 or cap >= window or not specs:
        return list(specs)
    heavy_set = {
        str(t).strip()
        for t in (DEFAULT_CPU_HEAVY_TASKS if cpu_heavy_tasks is None else cpu_heavy_tasks)
        if str(t).strip()
    }
    if not heavy_set:
        return list(specs)

    heavy_q: list[dict[str, str]] = []
    light_q: list[dict[str, str]] = []
    for sp in specs:
        if _spec_task_name(sp) in heavy_set:
            heavy_q.append(sp)
        else:
            light_q.append(sp)
    if not heavy_q or not light_q:
        return list(specs)

    n_total = len(specs)
    n_heavy = len(heavy_q)
    min_gap = max(1, math.ceil(window / cap))
    if (n_heavy - 1) * min_gap < n_total:
        heavy_positions = {i * min_gap for i in range(n_heavy)}
    else:
        # Strict min_gap cannot fit all heavy trials inside n_total; spread them uniformly
        # across [0, n_total) so leftover heavy trials never clump at the tail.
        heavy_positions = {(i * n_total) // n_heavy for i in range(n_heavy)}

    out: list[dict[str, str]] = []
    h_idx = 0
    l_idx = 0
    for pos in range(n_total):
        if pos in heavy_positions:
            out.append(heavy_q[h_idx])
            h_idx += 1
        else:
            out.append(light_q[l_idx])
            l_idx += 1
    return out


def _raise_nofile() -> None:
    try:
        import resource

        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        target = min(hard, 65536) if hard != resource.RLIM_INFINITY else 65536
        if soft < target:
            resource.setrlimit(resource.RLIMIT_NOFILE, (target, hard))
    except Exception:
        pass


def _ensure_aligned_singularity_env() -> None:
    scripts_dir = Path(__file__).resolve().parent
    prep = scripts_dir / "prepare_hb_tools.py"
    patcher = scripts_dir / "patch_harbor_singularity.py"
    if prep.exists() and not Path("/tmp/pdw/hb-tools/wheelhouse/.wheels_v1_ready").exists():
        subprocess.run(["python3", str(prep)], check=True)
    sing_py = Path("/tmp/pdw/venv-harbor/lib/python3.12/site-packages/harbor/environments/singularity/singularity.py")
    netns_py = sing_py.with_name("netns_launch.py")
    server_py = sing_py.with_name("server.py")
    t2_py = Path("/tmp/pdw/venv-harbor/lib/python3.12/site-packages/harbor/agents/terminus_2/terminus_2.py")
    trial_py = Path("/tmp/pdw/venv-harbor/lib/python3.12/site-packages/harbor/trial/trial.py")
    if patcher.exists() and sing_py.exists():
        sing_txt = sing_py.read_text(errors="replace")
        netns_txt = netns_py.read_text(errors="replace") if netns_py.exists() else ""
        server_txt = server_py.read_text(errors="replace") if server_py.exists() else ""
        t2_txt = t2_py.read_text(errors="replace") if t2_py.exists() else ""
        trial_txt = trial_py.read_text(errors="replace") if trial_py.exists() else ""
        need_patch = (
            ("hbexec.sock" not in sing_txt or "_install_singularity_verifier_fairness_hook" not in sing_txt)
            or (
                not netns_py.exists()
                or "HARBOR_CPU_PREPINNED" not in netns_txt
                or "HARBOR_VERIFIER_NICE0" not in netns_txt
            )
            or (
                not server_py.exists()
                or "HARBOR_CONTAINER_OMP_THREADS" not in server_txt
                or "HARBOR_CPU_PREPINNED" not in server_txt
                or "HARBOR_VERIFIER_NICE0" not in server_txt
            )
            or (
                t2_py.exists()
                and (
                    "_count_total_tokens_qwen_exact" not in t2_txt
                    or "_install_terminus2_session_header_hook" not in t2_txt
                )
            )
            or (
                trial_py.exists()
                and "TB21_DURABLE_DIR" not in trial_txt
            )
        )
        if need_patch:
            subprocess.run(["python3", str(patcher)], check=True)
        # Post-condition assertions: fail loudly if a stale patcher silently skipped patching!
        assert "hbexec.sock" in sing_py.read_text(errors="replace"), (
            f"Patch verification failed: hbexec.sock missing in {sing_py}"
        )
        if trial_py.exists() and os.environ.get("TB21_DURABLE_DIR"):
            assert "TB21_DURABLE_DIR" in trial_py.read_text(errors="replace"), (
                f"Patch verification failed: TB21_DURABLE_DIR durability hook missing in {trial_py}"
            )
        if t2_py.exists():
            t2_post = t2_py.read_text(errors="replace")
            assert "_count_total_tokens_qwen_exact" in t2_post, (
                f"Patch verification failed: _count_total_tokens_qwen_exact missing in {t2_py} "
                f"(stale {patcher}?)"
            )
            assert "_install_terminus2_session_header_hook" in t2_post, (
                f"Patch verification failed: _install_terminus2_session_header_hook missing in {t2_py} "
                f"(stale {patcher}?)"
            )


@contextmanager
def harbor_segment(harbor_cmd, env, log, segments, segments_path):
    """Forward patrol/driver termination to Harbor's separate process group."""
    def terminate(signum, _frame):
        raise SystemExit(128 + signum)

    previous = signal.signal(signal.SIGTERM, terminate)
    hp = None
    try:
        hp = subprocess.Popen(harbor_cmd, env=env, stdout=log, stderr=subprocess.STDOUT,
                              start_new_session=True)
        yield hp
    except BaseException:
        if hp is not None:
            try:
                os.killpg(hp.pid, signal.SIGTERM)
                time.sleep(1)
                os.killpg(hp.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            hp.wait()
        raise
    finally:
        segments[-1]["end"] = time.time()
        atomic_json(segments_path, segments)
        signal.signal(signal.SIGTERM, previous)


DEFAULT_RETRY_INCLUDE_EXCEPTIONS: tuple[str, ...] = (
    "ProcessLookupError",
    "EnvironmentStartTimeoutError",
    "ConnectionError",
    "ConnectError",
    "ConnectTimeout",
    "ReadError",
    "RemoteProtocolError",
    "APIConnectionError",
    "TimeoutError",
)

CONTAINER_THREAD_ENV_KEYS: tuple[str, ...] = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "GOTO_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "RAYON_NUM_THREADS",
    "GOMAXPROCS",
    "TORCH_NUM_THREADS",
)
CONTAINER_BUILD_PARALLEL_ENV_KEYS: tuple[str, ...] = (
    "CMAKE_BUILD_PARALLEL_LEVEL",
    "CARGO_BUILD_JOBS",
    "MAX_JOBS",
)


def compute_container_thread_cap(
    concurrency: int,
    *,
    avail_cpus: int | None = None,
    prepinned: bool = False,
    explicit_threads: int | str | None = None,
) -> int:
    """Compute a non-invasive per-container thread cap to bound host CPU contention."""
    if explicit_threads is not None and str(explicit_threads).strip() != "":
        try:
            val = int(str(explicit_threads).strip())
            if val > 0:
                return val
        except ValueError:
            pass
    conc = max(1, int(concurrency))
    if conc >= 64:
        cap = 1
    elif conc >= 32 or (prepinned and conc >= 24):
        cap = 2
    else:
        cap = 4
    if avail_cpus is not None and int(avail_cpus) > 0:
        cap = min(cap, max(1, int(avail_cpus) // conc))
    return max(1, cap)


def build_harbor_container_env(
    concurrency: int,
    *,
    base_env: dict[str, str] | None = None,
    avail_cpus: int | None = None,
    container_max_threads: int | None = None,
) -> dict[str, str]:
    """Propagate container concurrency and thread/build caps via APPTAINERENV_*."""
    env = dict(os.environ if base_env is None else base_env)
    conc_s = str(int(concurrency))
    env["HARBOR_CONCURRENCY"] = conc_s
    env["APPTAINERENV_HARBOR_CONCURRENCY"] = conc_s
    prepinned = str(env.get("HARBOR_CPU_PREPINNED", "")).strip() == "1"
    explicit_thr: int | str | None = (
        int(container_max_threads)
        if (container_max_threads is not None and int(container_max_threads) > 0)
        else env.get("HARBOR_CONTAINER_OMP_THREADS")
    )
    eff_threads = compute_container_thread_cap(
        concurrency,
        avail_cpus=avail_cpus,
        prepinned=prepinned,
        explicit_threads=explicit_thr,
    )
    thr_s = str(eff_threads)
    build_s = str(max(1, min(2, eff_threads)))
    makeflags = f"-j{build_s}"
    env["HARBOR_CONTAINER_OMP_THREADS"] = thr_s
    env["APPTAINERENV_HARBOR_CONTAINER_OMP_THREADS"] = thr_s
    for k in CONTAINER_THREAD_ENV_KEYS:
        env[k] = thr_s
        env[f"APPTAINERENV_{k}"] = thr_s
    for k in CONTAINER_BUILD_PARALLEL_ENV_KEYS:
        env[k] = build_s
        env[f"APPTAINERENV_{k}"] = build_s
    env["MAKEFLAGS"] = makeflags
    env["APPTAINERENV_MAKEFLAGS"] = makeflags
    env["TOKENIZERS_PARALLELISM"] = "false"
    env["APPTAINERENV_TOKENIZERS_PARALLELISM"] = "false"
    if str(env.get("HARBOR_VERIFIER_NICE0") or "").strip():
        env.setdefault("APPTAINERENV_HARBOR_VERIFIER_NICE0", str(env["HARBOR_VERIFIER_NICE0"]).strip())
    # Standard non-interactive container hygiene: prevent apt/debconf from blocking on stdin prompts.
    env.setdefault("APPTAINERENV_DEBIAN_FRONTEND", "noninteractive")
    env.setdefault("SINGULARITYENV_DEBIAN_FRONTEND", "noninteractive")
    return env


def _parse_exception_names(raw: list[str] | tuple[str, ...] | str) -> list[str]:
    items = [raw] if isinstance(raw, str) else list(raw)
    out: list[str] = []
    seen: set[str] = set()
    for item in items:
        for tok in str(item).split(","):
            name = tok.strip()
            if name and name not in seen:
                seen.add(name)
                out.append(name)
    return out


def build_retry_config(
    *,
    max_retries: int = 1,
    include_exceptions: list[str] | tuple[str, ...] | str | None = None,
    exclude_exceptions: list[str] | tuple[str, ...] | str | None = None,
    min_wait_sec: float = 2.0,
    max_wait_sec: float = 15.0,
) -> dict:
    """Build Harbor RetryConfig dict restricted to transient startup/infra exceptions.

    Setting `include_exceptions` to an explicit allowlist prevents post-agent-execution
    `RuntimeError` (e.g. verifier failure after an agent corrupts its container shell)
    and `AgentTimeoutError` from triggering solo-tail replays, while preserving retries
    for transient container startup / transport failures.
    """
    n_retries = int(max_retries)
    if n_retries < 0:
        raise ValueError(f"max_retries must be >= 0, got {n_retries}")
    if include_exceptions is None:
        inc = list(DEFAULT_RETRY_INCLUDE_EXCEPTIONS)
    else:
        inc = _parse_exception_names(include_exceptions)
        if not inc:
            raise ValueError(
                "retry include_exceptions must be non-empty (pass --max-retries 0 to disable retries)"
            )
    cfg: dict = {
        "max_retries": n_retries,
        "include_exceptions": inc,
        "min_wait_sec": float(min_wait_sec),
        "max_wait_sec": float(max_wait_sec),
    }
    if exclude_exceptions is not None:
        exc = _parse_exception_names(exclude_exceptions)
        if exc:
            cfg["exclude_exceptions"] = exc
    return cfg


DEFAULT_VERIFIER_MAX_TIMEOUT_SEC: float = 900.0
DEFAULT_PAGE_SIZE: int = _common.V2_CLEAN_TB21_PAGE_SIZE
SPARSE_ARCH_ENV: dict[str, dict[str, str]] = _common.SPARSE_ARCH_ENV
validate_page_size = _common.validate_page_size
validate_sparse_dense_above_len = _common.validate_sparse_dense_above_len


def build_sparse_env(
    args: argparse.Namespace,
    *,
    extra_env: dict[str, str] | None = None,
) -> dict[str, str]:
    """Resolve optional sparse CLI flags into canonical SGLang sparse env vars."""
    env: dict[str, str] = {}
    sparse_arch = getattr(args, "sparse_arch", None)
    if sparse_arch is not None and str(sparse_arch).strip():
        arch_key = str(sparse_arch).strip()
        if arch_key not in SPARSE_ARCH_ENV:
            raise ValueError(
                f"Unsupported --sparse-arch={arch_key!r}; expected one of {sorted(SPARSE_ARCH_ENV)}"
            )
        env.update(SPARSE_ARCH_ENV[arch_key])
    sparse_ckpt = str(getattr(args, "sparse_ckpt", None) or "").strip()
    if sparse_ckpt:
        env["SGLANG_QWEN38_SPARSE_CKPT"] = sparse_ckpt
    sparse_k = getattr(args, "sparse_k", None)
    if sparse_k is not None:
        k_val = int(sparse_k)
        if k_val <= 0:
            raise ValueError(f"--sparse-k must be a positive integer, got {sparse_k!r}")
        env["SGLANG_QWEN38_SPARSE_K"] = str(k_val)
    sparse_sink = getattr(args, "sparse_sink", None)
    if sparse_sink is not None:
        sink_val = int(sparse_sink)
        if sink_val < 0:
            raise ValueError(f"--sparse-sink must be a non-negative integer, got {sparse_sink!r}")
        env["SGLANG_SPARSE_SINK_TOKENS"] = str(sink_val)
    sparse_local = getattr(args, "sparse_local", None)
    if sparse_local is not None:
        local_val = int(sparse_local)
        if local_val < 0:
            raise ValueError(f"--sparse-local must be a non-negative integer, got {sparse_local!r}")
        env["SGLANG_SPARSE_LOCAL_WINDOW"] = str(local_val)
    dal_val = validate_sparse_dense_above_len(getattr(args, "sparse_dense_above_len", None))
    if dal_val > 0:
        env["SGLANG_SPARSE_DENSE_ABOVE_LEN"] = str(dal_val)
    if extra_env:
        env.update({str(k): str(v) for k, v in extra_env.items()})
    return env


def build_sparse_config_meta(args: argparse.Namespace) -> dict[str, object] | None:
    """Return structured sparse-attention metadata dict when any --sparse-* CLI flag is set."""
    resolved_env = build_sparse_env(args)
    if not resolved_env:
        return None
    meta: dict[str, object] = {}
    sparse_ckpt = str(getattr(args, "sparse_ckpt", None) or "").strip()
    if sparse_ckpt:
        meta["sparse_ckpt"] = sparse_ckpt
    sparse_arch = getattr(args, "sparse_arch", None)
    if sparse_arch:
        meta["sparse_arch"] = str(sparse_arch)
    if getattr(args, "sparse_k", None) is not None:
        meta["sparse_k"] = int(args.sparse_k)
    if getattr(args, "sparse_sink", None) is not None:
        meta["sparse_sink"] = int(args.sparse_sink)
    if getattr(args, "sparse_local", None) is not None:
        meta["sparse_local"] = int(args.sparse_local)
    dal_val = validate_sparse_dense_above_len(getattr(args, "sparse_dense_above_len", None))
    if dal_val > 0:
        meta["sparse_dense_above_len"] = dal_val
    meta["env"] = resolved_env
    return meta


def build_verifier_config(
    *,
    max_timeout_sec: float | None = DEFAULT_VERIFIER_MAX_TIMEOUT_SEC,
) -> dict:
    """Build Harbor native VerifierConfig dict for JobConfig.verifier.

    Harbor resolves effective verifier timeouts as
    `min(task.verifier.timeout_sec, verifier.max_timeout_sec) * verifier_timeout_multiplier`,
    so `max_timeout_sec` caps runaway verifiers (e.g. regex-chess 3600s, sam-cell-seg 7200s,
    build-pov-ray 12000s) without lowering smaller per-task timeouts or impacting normal
    5-9 min verifiers (query-optimize 8.3m, mcmc-sampling-stan 5.6m). Passing None or <= 0
    disables the cap cleanly (returns `{}`).
    """
    if max_timeout_sec is None:
        return {}
    cap = float(max_timeout_sec)
    if not math.isfinite(cap):
        raise ValueError(f"verifier max_timeout_sec must be finite, got {max_timeout_sec!r}")
    if cap <= 0.0:
        return {}
    return {"max_timeout_sec": cap}


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", required=True, help="Persistent summary output directory")
    ap.add_argument("--arm-name", required=True)
    ap.add_argument("--harbor-bin", default="/tmp/pdw/venv-harbor/bin/harbor")
    ap.add_argument("--tb-tasks-dir", default="/tmp/pdw/terminal-bench-2.1/tasks")
    ap.add_argument("--batched-tasks-dir", default="/tmp/pdw/terminal-bench-2.1-batched/tasks")
    ap.add_argument("--sif-cache", default="/tmp/pdw/tb21-sif")
    ap.add_argument("--nvme-jobs-root", default="/tmp/pdw/tb21-jobs")
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--concurrency", type=int, default=96)
    ap.add_argument(
        "--repeat-schedule",
        choices=["straggler_interleaved", "interleaved", "grouped"],
        default="straggler_interleaved",
        help="Repeat expansion policy over LPT-ordered tasks (default: straggler_interleaved)",
    )
    ap.add_argument(
        "--straggler-wave-k",
        type=int,
        default=24,
        help="Top-K heavy tasks round-robined first under --repeat-schedule=straggler_interleaved (default: 24)",
    )
    ap.add_argument(
        "--max-concurrent-cpu-heavy",
        type=int,
        default=0,
        help=(
            "Optional queue-level cap on CPU-heavy tasks per concurrency-wide launch window "
            "(<= 0 disables staggering; e.g. 6 spaces compile/QEMU-heavy tasks across waves without altering tasks)"
        ),
    )
    ap.add_argument(
        "--cpu-heavy-tasks",
        nargs="+",
        default=None,
        help=(
            "Optional override list of task names treated as CPU-heavy by --max-concurrent-cpu-heavy "
            f"(space or comma-separated; default: {','.join(DEFAULT_CPU_HEAVY_TASKS)})"
        ),
    )
    ap.add_argument(
        "--container-max-threads",
        type=int,
        default=0,
        help=(
            "Override per-container OMP/BLAS/Rayon/Go/Torch thread cap propagated via APPTAINERENV_* "
            "(<= 0 auto-sizes from concurrency and pinned CPUs)"
        ),
    )
    ap.add_argument(
        "--health-fail-streak",
        type=int,
        default=4,
        help="Consecutive router /health probe failures (15s cadence) before fast-aborting Harbor (default: 4 = 60s)",
    )
    ap.add_argument(
        "--max-input-tokens",
        type=int,
        default=236000,
        help="Terminus-2 model_info.max_input_tokens budget (default 236000 leaves ~26K output headroom below 262144)",
    )
    ap.add_argument("--timeout-mult", type=float, default=2.5)
    ap.add_argument("--timeout-floor-sec", type=float, default=2400.0)
    ap.add_argument("--timeout-cap-sec", type=float, default=4500.0)
    ap.add_argument(
        "--verifier-max-timeout-sec",
        "--verifier-timeout-cap-sec",
        dest="verifier_max_timeout_sec",
        type=float,
        default=DEFAULT_VERIFIER_MAX_TIMEOUT_SEC,
        help=(
            "Harbor native VerifierConfig.max_timeout_sec cap in seconds "
            f"(default: {DEFAULT_VERIFIER_MAX_TIMEOUT_SEC:.0f}s = 15 min; <= 0 disables cap)"
        ),
    )
    ap.add_argument(
        "--max-retries",
        type=int,
        default=1,
        help="Harbor RetryConfig.max_retries per trial (0 disables automatic retries; default: 1)",
    )
    ap.add_argument(
        "--retry-include-exceptions",
        nargs="+",
        default=None,
        help=(
            "Harbor RetryConfig.include_exceptions allowlist (space or comma-separated; "
            f"default: {','.join(DEFAULT_RETRY_INCLUDE_EXCEPTIONS)})"
        ),
    )
    ap.add_argument(
        "--retry-exclude-exceptions",
        nargs="+",
        default=None,
        help="Optional Harbor RetryConfig.exclude_exceptions override (omit to keep Harbor built-in exclusions)",
    )
    ap.add_argument("--router-port", type=int, default=18000)
    ap.add_argument("--served-name", default="qwen38-27b")
    ap.add_argument(
        "--page-size",
        type=int,
        default=DEFAULT_PAGE_SIZE,
        help=(
            f"SGLang KV cache --page-size recorded in final_summary.json "
            f"(default: {DEFAULT_PAGE_SIZE}; 0 = unspecified/SGLang default)"
        ),
    )
    ap.add_argument(
        "--task-order-file",
        default=None,
        help=(
            "Optional static frozen JSON order file (overrides --task-order-profile; "
            "pass 'dynamic' or 'none' to disable static ordering and use live empirical durations)"
        ),
    )
    ap.add_argument(
        "--task-order-profile",
        choices=list(TB21_LPT_PROFILE_CHOICES),
        default=DEFAULT_TB21_LPT_PROFILE,
        help=(
            f"Built-in named static LPT task order profile when --task-order-file is omitted "
            f"(default: {DEFAULT_TB21_LPT_PROFILE}; choices: {', '.join(TB21_LPT_PROFILE_CHOICES)})"
        ),
    )
    ap.add_argument("--task-names", nargs="*", default=None, help="Optional subset of task folder names (smoke test)")
    ap.add_argument(
        "--sparse-ckpt",
        type=str,
        default=None,
        help="Optional sparse indexer checkpoint path recorded in final_summary.json (SGLANG_QWEN38_SPARSE_CKPT)",
    )
    ap.add_argument(
        "--sparse-arch",
        choices=sorted(SPARSE_ARCH_ENV.keys()),
        default=None,
        help="Optional sparse architecture profile recorded in final_summary.json (d32_s3 or d128_s1)",
    )
    ap.add_argument(
        "--sparse-k",
        type=int,
        default=None,
        help="Optional sparse Top-K token budget recorded in final_summary.json (SGLANG_QWEN38_SPARSE_K)",
    )
    ap.add_argument(
        "--sparse-sink",
        type=int,
        default=None,
        help="Optional sparse attention sink token count recorded in final_summary.json (SGLANG_SPARSE_SINK_TOKENS)",
    )
    ap.add_argument(
        "--sparse-local",
        type=int,
        default=None,
        help="Optional sparse attention local window size recorded in final_summary.json (SGLANG_SPARSE_LOCAL_WINDOW)",
    )
    ap.add_argument(
        "--sparse-dense-above-len",
        type=int,
        default=0,
        help=(
            "Optional sequence-length threshold above which sparse decode falls back to dense attention "
            "recorded in final_summary.json (SGLANG_SPARSE_DENSE_ABOVE_LEN; default: 0 = disabled)"
        ),
    )
    ap.add_argument(
        "--resume-filter-error-type",
        action="append",
        default=[],
        help="If set and job_dir/config.json exists, resume existing Harbor job filtering only these error types",
    )
    return ap


def resolve_driver_order_selection(
    task_order_file: str | None,
    task_order_profile: str | None = DEFAULT_TB21_LPT_PROFILE,
) -> tuple[Path | None, str | None]:
    """Resolve effective `(frozen_order_path, lpt_profile)` for `tb21_x5_driver.py`."""
    order_arg = str(task_order_file).strip() if task_order_file is not None else ""
    if order_arg:
        if order_arg.lower() in ("dynamic", "none"):
            return None, None
        return Path(order_arg).resolve(), None
    return None, resolve_task_order_profile(task_order_profile)


def main() -> None:
    _raise_nofile()
    ap = build_arg_parser()
    args = ap.parse_args()

    _ensure_aligned_singularity_env()

    out_dir = Path(args.output).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    final_json = out_dir / "final_summary.json"
    frozen_order_path, eff_lpt_profile = resolve_driver_order_selection(
        args.task_order_file,
        args.task_order_profile,
    )

    nvme_jobs_dir = Path(args.nvme_jobs_root).resolve()
    nvme_jobs_dir.mkdir(parents=True, exist_ok=True)
    job_name = f"tb21_k{args.repeats}_{args.arm_name}"
    job_dir = nvme_jobs_dir / job_name

    page_size_val = validate_page_size(args.page_size)
    dense_above_len_val = validate_sparse_dense_above_len(args.sparse_dense_above_len)
    verifier_cfg = build_verifier_config(max_timeout_sec=args.verifier_max_timeout_sec)
    sparse_cfg = build_sparse_config_meta(args)

    lpt_task_specs, order_source = prepare_lpt_batched_tasks(
        src_tasks_dir=Path(args.tb_tasks_dir).resolve(),
        dst_tasks_dir=Path(args.batched_tasks_dir).resolve(),
        selected_names=args.task_names,
        timeout_mult=args.timeout_mult,
        timeout_floor_s=args.timeout_floor_sec,
        timeout_cap_s=args.timeout_cap_sec,
        nvme_jobs_dir=nvme_jobs_dir,
        frozen_order_file=frozen_order_path,
        lpt_profile=eff_lpt_profile,
        verifier_timeout_cap_s=0.0,
        warn_high_verifier_timeout=not bool(verifier_cfg),
    )
    is_resume = bool(args.resume_filter_error_type) and (job_dir / "config.json").exists()
    if job_dir.exists() and not is_resume:
        shutil.rmtree(job_dir, ignore_errors=True)

    router_base = f"http://127.0.0.1:{args.router_port}"
    try:
        http_json(f"{router_base}/reset_stats", method="POST", body={}, retries=3)
    except Exception as e:
        print(f"[tb21_x5] Warning: router reset_stats failed: {e}", flush=True)
    eff_straggler_wave_k = resolve_effective_straggler_wave_k(
        args.straggler_wave_k,
        repeats=args.repeats,
        concurrency=args.concurrency,
        log_clamp=(args.repeat_schedule == "straggler_interleaved"),
    )
    expanded_lpt_specs = expand_lpt_task_specs(
        lpt_task_specs,
        args.repeats,
        repeat_schedule=args.repeat_schedule,
        straggler_wave_k=eff_straggler_wave_k,
    )
    cpu_heavy_list = (
        _parse_exception_names(args.cpu_heavy_tasks)
        if args.cpu_heavy_tasks is not None
        else list(DEFAULT_CPU_HEAVY_TASKS)
    )
    if int(args.max_concurrent_cpu_heavy) > 0:
        expanded_lpt_specs = stagger_cpu_heavy_specs(
            expanded_lpt_specs,
            concurrency=args.concurrency,
            max_heavy_per_window=args.max_concurrent_cpu_heavy,
            cpu_heavy_tasks=cpu_heavy_list,
        )

    retry_cfg = build_retry_config(
        max_retries=args.max_retries,
        include_exceptions=args.retry_include_exceptions,
        exclude_exceptions=args.retry_exclude_exceptions,
    )

    job_cfg = {
        "schema_version": 1,
        "job_name": job_name,
        "jobs_dir": str(nvme_jobs_dir),
        "n_attempts": 1,
        "n_concurrent_trials": args.concurrency,
        "quiet": True,
        "retry": retry_cfg,
        "environment": {
            "type": "singularity",
            "delete": True,
            "kwargs": {
                "singularity_image_cache_dir": str(args.sif_cache),
            },
        },
        "agents": [
            {
                "name": "terminus-2",
                "model_name": f"hosted_vllm/{args.served_name}",
                "kwargs": {
                    "api_base": f"{router_base}/v1",
                    "interleaved_thinking": True,
                    "temperature": 1.0,
                    "record_terminal_session": False,
                    "suppress_max_turns_warning": True,
                    "llm_kwargs": {
                        "timeout": 3600.0,
                    },
                    "model_info": {
                        "max_input_tokens": args.max_input_tokens,
                        "max_output_tokens": 32768,
                        "input_cost_per_token": 0.0,
                        "output_cost_per_token": 0.0,
                    },
                },
            }
        ],
        "tasks": expanded_lpt_specs,
    }
    if verifier_cfg:
        job_cfg["verifier"] = verifier_cfg

    cfg_path = out_dir / "harbor_job_config.json"
    atomic_json(cfg_path, job_cfg)

    pinned_cpus: int | None = None
    if str(os.environ.get("HARBOR_CPU_PREPINNED", "")).strip() == "1":
        try:
            pinned_cpus = len(os.sched_getaffinity(0))
        except Exception:
            pinned_cpus = None
    env = build_harbor_container_env(
        args.concurrency,
        base_env=os.environ.copy(),
        avail_cpus=pinned_cpus,
        container_max_threads=args.container_max_threads if int(args.container_max_threads) > 0 else None,
    )
    env.update(
        APPTAINER_CACHEDIR="/tmp/pdw/apptainer-cache",
        APPTAINER_TMPDIR="/tmp/pdw/apptainer-tmp",
        TMPDIR="/tmp/pdw/tmp",
        HOME="/tmp/pdw/home",
        HOSTED_VLLM_API_KEY="EMPTY",
        HOSTED_VLLM_API_BASE=f"{router_base}/v1",
        OPENAI_API_KEY="EMPTY",
        LITELLM_LOCAL_MODEL_COST_MAP="True",
    )

    harbor_log = out_dir / ("harbor_resume.log" if is_resume else "harbor_run.log")
    if is_resume:
        harbor_cmd = [args.harbor_bin, "jobs", "resume", "-p", str(job_dir)]
        for et in args.resume_filter_error_type:
            harbor_cmd += ["-f", str(et)]
        print(
            f"[tb21_x5:{args.arm_name}] Resuming Harbor job {job_dir} "
            f"(filter_error_types={args.resume_filter_error_type}) ...",
            flush=True,
        )
    else:
        harbor_cmd = [args.harbor_bin, "run", "-c", str(cfg_path)]
        print(
            f"[tb21_x5:{args.arm_name}] Launching Harbor Terminus-2: repeats={args.repeats}, "
            f"concurrency={args.concurrency}, repeat_schedule={args.repeat_schedule}"
            f"{f'(K={min(len(lpt_task_specs), eff_straggler_wave_k)})' if args.repeat_schedule == 'straggler_interleaved' else ''}, "
            f"max_concurrent_cpu_heavy={int(args.max_concurrent_cpu_heavy) or 'off'}, "
            f"container_threads={env['HARBOR_CONTAINER_OMP_THREADS']}, "
            f"makeflags={env['APPTAINERENV_MAKEFLAGS']}, "
            f"verifier_max_timeout_sec={verifier_cfg.get('max_timeout_sec', 'disabled')}, "
            f"tasks={args.task_names or 'ALL 89'} ...",
            flush=True,
        )
    t0 = time.time()
    ledger_path = out_dir / "router_calls.jsonl"
    segments_path = out_dir / "driver_segments.json"
    segments = []
    if is_resume:
        if not ledger_path.is_file():
            raise RuntimeError("Resume needs the original router_calls.jsonl for full-job accounting")
        if segments_path.exists():
            segments = json.loads(segments_path.read_text())
        elif ledger_path.stat().st_size:
            # Legacy driver left only the call ledger and sampled telemetry.
            segments = [{"ledger_offset": 0}]
    segments.append({"start": t0, "ledger_offset": ledger_path.stat().st_size if ledger_path.exists() else 0})
    atomic_json(segments_path, segments)
    bad_health_streak = 0
    max_health_streak = max(1, int(args.health_fail_streak))
    with harbor_log.open("w") as lf, harbor_segment(harbor_cmd, env, lf, segments, segments_path) as hp:
        while True:
            ret = hp.poll()
            if ret is not None:
                rc = ret
                break
            time.sleep(15.0)
            if hp.poll() is not None:
                rc = hp.returncode
                break
            healthy, health_detail = probe_router_health(router_base, timeout=12, retries=2)
            if healthy:
                if bad_health_streak > 0:
                    print(
                        f"[tb21_x5:{args.arm_name}] INFO: router /health recovered after "
                        f"{bad_health_streak} transient failure(s)",
                        flush=True,
                    )
                bad_health_streak = 0
            else:
                bad_health_streak += 1
                print(
                    f"[tb21_x5:{args.arm_name}] WARNING: router /health unhealthy "
                    f"streak={bad_health_streak}/{max_health_streak} ({health_detail})",
                    flush=True,
                )
                if bad_health_streak >= max_health_streak:
                    raise RuntimeError(
                        f"[tb21_x5:{args.arm_name}] Aborting Harbor fast: serving backend failed /health "
                        f"{max_health_streak}x ({max_health_streak * 15}s; last={health_detail})!"
                    )
    e2e_wall_s = segments[-1]["end"] - t0

    router_stats = {}
    try:
        router_stats = http_json(f"{router_base}/stats", method="GET", retries=3)
    except Exception as e:
        router_stats = {"error": str(e)}

    harbor_res_path = job_dir / "result.json"
    harbor_res = json.loads(harbor_res_path.read_text()) if harbor_res_path.exists() else {}
    if harbor_res_path.exists():
        shutil.copy2(harbor_res_path, out_dir / "harbor_result.json")

    # Parse per-trial results from `<job_dir>/<task_name>__<hash>/result.json`
    by_task: dict[str, list[float]] = defaultdict(list)
    trial_records: list[tuple[float, float, float]] = []  # (trial_dur_s, finish_rel_s, reward)
    earliest_start: datetime | None = None
    parsed_trials: list[dict] = []
    for tf in sorted(glob.glob(f"{job_dir}/*__*/result.json")):
        try:
            td = json.loads(Path(tf).read_text())
        except Exception:
            continue
        parsed_trials.append((tf, td))
        sa = td.get("started_at")
        if sa:
            try:
                dt_s = datetime.fromisoformat(sa)
                if earliest_start is None or dt_s < earliest_start:
                    earliest_start = dt_s
            except Exception:
                pass

    n_trial_files = 0
    n_exceptions = 0
    n_non_timeout = 0
    n_non_timeout_pass = 0
    exception_types: dict[str, int] = defaultdict(int)
    by_task_durs: dict[str, list[float]] = defaultdict(list)
    for tf, td in parsed_trials:
        n_trial_files += 1
        tname = (td.get("task_name") or Path(tf).parent.name.split("__")[0]).split("/")[-1]
        exc = td.get("exception_info")
        etype = ""
        if exc:
            n_exceptions += 1
            etype = exc.get("exception_type") or "UnknownException"
            exception_types[etype] += 1
        vr = td.get("verifier_result") or {}
        rewards = vr.get("rewards") or {}
        rew = float(rewards.get("reward", 0.0) or 0.0)
        if etype != "AgentTimeoutError":
            n_non_timeout += 1
            if rew >= 0.999:
                n_non_timeout_pass += 1
        by_task[tname].append(rew)
        sa, fa = td.get("started_at"), td.get("finished_at")
        dur_s = 0.0
        rel_fin_s = e2e_wall_s
        try:
            if sa and fa:
                dt_sa = datetime.fromisoformat(sa)
                dt_fa = datetime.fromisoformat(fa)
                dur_s = max(0.0, (dt_fa - dt_sa).total_seconds())
                if earliest_start is not None:
                    rel_fin_s = max(0.0, (dt_fa - earliest_start).total_seconds())
        except Exception:
            pass
        by_task_durs[tname].append(dur_s)
        trial_records.append((dur_s, rel_fin_s, rew))

    expected_tasks = len(lpt_task_specs)
    expected_min_trials = max(1, int(expected_tasks * args.repeats * 0.90))
    if n_trial_files < expected_min_trials:
        tail_err = ""
        if harbor_log.exists():
            tail_err = "\n".join(harbor_log.read_text(errors="replace").splitlines()[-30:])
        raise RuntimeError(
            f"[tb21_x5:{args.arm_name}] Harbor aborted early (rc={rc}, n_trial_files={n_trial_files} < {expected_min_trials})!\n{tail_err}"
        )

    n_tasks = len(by_task)
    all_rewards = [r for rs in by_task.values() for r in rs]
    avg_pct = 100.0 * (sum(all_rewards) / max(1, len(all_rewards)))

    # Per-attempt slice statistics (`attempt j` across tasks)
    attempt_rates = []
    for j in range(args.repeats):
        vals = [rs[j] for rs in by_task.values() if len(rs) > j]
        if vals:
            attempt_rates.append(100.0 * sum(vals) / len(vals))
    std_pct = (
        math.sqrt(sum((x - (sum(attempt_rates) / len(attempt_rates))) ** 2 for x in attempt_rates) / (len(attempt_rates) - 1))
        if len(attempt_rates) > 1
        else 0.0
    )

    pass_any = sum(1 for rs in by_task.values() if any(r >= 0.999 for r in rs))
    pass_all = sum(1 for rs in by_task.values() if len(rs) >= args.repeats and all(r >= 0.999 for r in rs[: args.repeats]))
    tot_comp = int(router_stats.get("total_completion_tokens") or 0)
    denom = max(1, len(trial_records))
    solved_by_dur = {
        str(cap_s): round(100.0 * sum(r for d, _, r in trial_records if d <= cap_s) / denom, 2)
        for cap_s in (1800, 2700, 3600, 4500, 7200, 10800, 14400)
    }
    solved_by_wall = {
        f"{m}m": round(100.0 * sum(r for _, rf, r in trial_records if rf <= m * 60.0) / denom, 2)
        for m in (30, 45, 60, 75, 90, 120, 150, 180, 210, 240)
    }
    harbor_log_connect_errors = count_harbor_log_connect_errors(harbor_log)

    summary = {
        "benchmark": "Terminal-Bench 2.1",
        "arm": args.arm_name,
        "harbor_rc": rc,
        "n_tasks": n_tasks,
        "repeats": args.repeats,
        "n_trials": n_trial_files,
        "concurrency": args.concurrency,
        "container_thread_cap": int(env["HARBOR_CONTAINER_OMP_THREADS"]),
        "max_concurrent_cpu_heavy": int(args.max_concurrent_cpu_heavy),
        "max_input_tokens": args.max_input_tokens,
        "scheduling_policy": order_source,
        "repeat_schedule": args.repeat_schedule,
        "straggler_wave_k": (
            min(len(lpt_task_specs), eff_straggler_wave_k)
            if args.repeat_schedule == "straggler_interleaved"
            else None
        ),
        "timeout_policy": {
            "mult": args.timeout_mult,
            "floor_sec": args.timeout_floor_sec,
            "cap_sec": args.timeout_cap_sec,
            "verifier_max_timeout_sec": verifier_cfg.get("max_timeout_sec"),
            "verifier_cap_sec": float(verifier_cfg.get("max_timeout_sec") or 0.0),
        },
        "verifier_policy": verifier_cfg,
        "retry_policy": retry_cfg,
        "harbor_log_connect_errors": harbor_log_connect_errors,
        "n_exceptions": n_exceptions,
        "exception_types": dict(exception_types),
        "non_timeout_trials": n_non_timeout,
        "non_timeout_pass_pct": round(100.0 * n_non_timeout_pass / max(1, n_non_timeout), 2),
        "avg_at_5_pct": round(avg_pct, 2),
        "per_attempt_pct": [round(x, 2) for x in attempt_rates],
        "std_across_5_repeats_pct": round(std_pct, 2),
        "pass_at_5_pct": round(100.0 * pass_any / max(1, n_tasks), 2),
        "pass_all_5_pct": round(100.0 * pass_all / max(1, n_tasks), 2),
        "solved_by_trial_duration_sec": solved_by_dur,
        "solved_by_wall_clock_min": solved_by_wall,
        "e2e_wall_s": round(e2e_wall_s, 3),
        "e2e_wall_min": round(e2e_wall_s / 60.0, 2),
        "e2e_output_tok_per_s": round(tot_comp / max(1e-6, e2e_wall_s), 2),
        "router_stats": router_stats,
        "per_task_pass_counts": {k: sum(1 for r in v if r >= 0.999) for k, v in sorted(by_task.items())},
        "per_task_mean_duration_sec": {
            k: round(sum(ds) / max(1, len(ds)), 1) for k, ds in sorted(by_task_durs.items())
        },
        "page_size": page_size_val if page_size_val > 0 else None,
        "sparse_dense_above_len": dense_above_len_val,
    }
    if sparse_cfg is not None:
        summary["sparse_config"] = sparse_cfg
    ledger = read_call_ledger(out_dir)
    telemetry_path = out_dir / "telemetry_30s.jsonl"
    telemetry = []
    if is_resume and telemetry_path.exists():
        # The patrol can still be appending its final sample.
        with telemetry_path.open() as samples:
            telemetry = [json.loads(line) for line in samples if line.endswith("\n") and line.strip()]
    summary.update(job_accounting(summary, harbor_res, ledger, telemetry))
    router_stats = summary["router_stats"]
    atomic_json(final_json, summary)
    print(
        f"[tb21_x5:{args.arm_name}] COMPLETE: Avg@{args.repeats}={summary['avg_at_5_pct']}% "
        f"(+-{summary['std_across_5_repeats_pct']}%), Pass@{args.repeats}={summary['pass_at_5_pct']}%, "
        f"Wall={summary['e2e_wall_min']} min, LLM_Busy_tok/s={router_stats.get('effective_output_tok_s_over_busy')}, "
        f"exceptions={n_exceptions}",
        flush=True,
    )


if __name__ == "__main__":
    main()
