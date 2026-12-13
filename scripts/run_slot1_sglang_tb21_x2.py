#!/usr/bin/env python3
"""Slot 1 (GPUs 4,5,6,7) Isolated End-to-End Terminal-Bench 2.1 2x (89 x 2 = 178 trials) Runner.

Starts an isolated SGLang DP=1 x TP=4 server on GPUs 4,5,6,7 (backend port 18290) + isolated
prefix-sticky router (port 18090) so Slot 0 (GPUs 0,1,2,3, ports 18050/18150) can run continuous
short-cycle kernel/GDN/Sparse-Attention optimization completely interference-free.

Writes:
  - `<out_dir>/live_status.json`: updated every 30s with completed trials, pass rate so far,
    LLM tok/s, error count, and GPU 4..7 utilization.
  - `<out_dir>/final_summary.json`: written atomically by `tb21_x5_driver.py` upon completion
    (written once all trials finish).
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import glob
import http.client
import json
import math
import os
from pathlib import Path
import resource
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from uuid import uuid4

try:
    from scripts import _tb21_common as _common
except ModuleNotFoundError:
    _scripts_dir = str(Path(__file__).resolve().parent)
    if _scripts_dir not in sys.path:
        sys.path.insert(0, _scripts_dir)
    import _tb21_common as _common  # type: ignore[no-redef]

DEFAULT_MAMBA_MAX_STATES_PER_PATH = _common.DEFAULT_MAMBA_MAX_STATES_PER_PATH
DEFAULT_PAGE_SIZE = _common.DEFAULT_PAGE_SIZE
DEFAULT_TB21_LPT_PROFILE = _common.DEFAULT_TB21_LPT_PROFILE
DENSE_CG_BS_LADDER = _common.DENSE_CG_BS_LADDER
MAX_SAFE_BREAKABLE_PCG_BS = _common.MAX_SAFE_BREAKABLE_PCG_BS
MIN_SAFE_MAMBA_FULL_MEMORY_RATIO = _common.MIN_SAFE_MAMBA_FULL_MEMORY_RATIO
PCG_REGRESSION_BUCKET_THRESHOLD = _common.PCG_REGRESSION_BUCKET_THRESHOLD
ROUTER_STRIP_ENV_KEYS = _common.ROUTER_STRIP_ENV_KEYS
SGLANG_WORKER_CRASH_SIGNATURES = _common.SGLANG_WORKER_CRASH_SIGNATURES
SPARSE_ARCH_ENV = _common.SPARSE_ARCH_ENV
TB21_LPT_ORDER_V1_BF16_DENSE_INITIAL = _common.TB21_LPT_ORDER_V1_BF16_DENSE_INITIAL
TB21_LPT_ORDER_V2_FP8_P90 = _common.TB21_LPT_ORDER_V2_FP8_P90
TB21_LPT_PROFILES = _common.TB21_LPT_PROFILES
TB21_LPT_PROFILE_CHOICES = _common.TB21_LPT_PROFILE_CHOICES
TB21_LPT_V2_FP8_P90_SCORES_SEC = _common.TB21_LPT_V2_FP8_P90_SCORES_SEC
V2_CLEAN_TB21_MAMBA_FULL_MEMORY_RATIO = _common.V2_CLEAN_TB21_MAMBA_FULL_MEMORY_RATIO
V2_CLEAN_TB21_MAMBA_MAX_STATES_PER_PATH = _common.V2_CLEAN_TB21_MAMBA_MAX_STATES_PER_PATH
V2_CLEAN_TB21_PAGE_SIZE = _common.V2_CLEAN_TB21_PAGE_SIZE
V2_CLEAN_TB21_TOKENIZER_WORKER_NUM = _common.V2_CLEAN_TB21_TOKENIZER_WORKER_NUM
V2_FASTPATH_BUNDLE_ENV = _common.V2_FASTPATH_BUNDLE_ENV
V2_SPEED_BUNDLE_ENV = _common.V2_SPEED_BUNDLE_ENV
_extract_last_float_flag = _common._extract_last_float_flag
_has_cli_flag = _common._has_cli_flag
_parse_positive_int_list = _common._parse_positive_int_list
atomic_json = _common.atomic_json
build_dense_cg_bs_list = _common.build_dense_cg_bs_list
detect_sglang_worker_crash = _common.detect_sglang_worker_crash
get_tb21_lpt_profile = _common.get_tb21_lpt_profile
resolve_task_order_profile = _common.resolve_task_order_profile
MAX_D128_S1_FIXED_WINDOW_FRAC = _common.MAX_D128_S1_FIXED_WINDOW_FRAC
validate_mamba_full_memory_ratio = _common.validate_mamba_full_memory_ratio
validate_page_size = _common.validate_page_size
validate_sparse_dense_above_len = _common.validate_sparse_dense_above_len
validate_sparse_window_budget = _common.validate_sparse_window_budget
verify_boot_model_and_sparse_receipt = _common.verify_boot_model_and_sparse_receipt

NVME_ROOT = Path("/tmp/pdw")
REPO_DIR = Path(os.environ.get("TB21_REPO_DIR", str(Path(__file__).resolve().parent.parent)))
SGLANG_PY = str(NVME_ROOT / "venv-sglang" / "bin" / "python")
VLLM_PY = str(NVME_ROOT / "venv-vllm" / "bin" / "python")
MODEL_BF16 = str(NVME_ROOT / "models" / "qwen3.8-27b")
MODEL_FP8 = str(NVME_ROOT / "models" / "qwen3.8-27b-fp8-block128")
PERSIST_E2E_ROOT = Path(os.environ.get("PDW_PERSIST_ROOT", str(Path.home() / "pdw-runs"))) / "e2e-x5"

SLOT_CONFIGS = {
    0: {"gpus": "0,1,2,3", "router_port": 18050, "backend_port": 18150},
    1: {"gpus": "4,5,6,7", "router_port": 18090, "backend_port": 18290},
}
SERVED_NAME = "qwen38-27b"


def _raise_nofile(target: int = 65536) -> None:
    try:
        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        new_soft = min(target, hard) if hard > 0 else target
        if new_soft > soft:
            resource.setrlimit(resource.RLIMIT_NOFILE, (new_soft, hard))
    except Exception:
        pass


def http_json(
    url: str,
    method: str = "GET",
    body: dict | None = None,
    timeout: int = 60,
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


def child_exit_code(child: subprocess.Popen) -> int | None:
    """Observe exit without releasing the session leader's PID before group teardown."""
    if child.returncode is not None:
        return child.returncode
    status = os.waitid(os.P_PID, child.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT)
    if status is None:
        return None
    return status.si_status if status.si_code == os.CLD_EXITED else -status.si_status


def stop_child_groups(leaders: list[subprocess.Popen]) -> list[dict]:
    # Each Popen used start_new_session. In this single-waiter runner an unwaited
    # child (including a zombie) reserves its PID/PGID across TERM and KILL.
    # poll()/wait() can already have released a finished leader's numeric ID.
    errors = []
    pgids = []
    for child in leaders:
        if child.returncode is None:
            try:
                child_exit_code(child)  # WNOWAIT confirms this is still our child.
                pgids.append(child.pid)
            except OSError as exc:
                errors.append({"phase": "verify_leader", "pid": child.pid, "error": str(exc)})
    for sig in (signal.SIGTERM, signal.SIGKILL):
        for pgid in pgids:
            try:
                os.killpg(pgid, sig)
            except ProcessLookupError:
                pass
            except OSError as exc:
                errors.append({"phase": sig.name, "pgid": pgid, "error": str(exc)})
        if sig == signal.SIGTERM and pgids:
            time.sleep(3.0)
    for child in leaders:
        if child.pid in pgids:
            try:
                child.wait(timeout=3)
            except (OSError, subprocess.TimeoutExpired) as exc:
                errors.append({"phase": "wait_leader", "pid": child.pid, "error": str(exc)})
    return errors


def warm_slot_backend(backend_port: int, chunk_size: int) -> None:
    long_toks = max(17000, min(34000, int(chunk_size) + 2048))
    long_prompt = "Warmup token sequence: " + ("alpha beta gamma delta " * (long_toks // 4))
    for max_tok, temp, content in (
        (8, 0.0, "Reply OK."),
        (24, 1.0, "Count from 1 to 10 briefly."),
        (24, 1.0, long_prompt),
    ):
        body: dict = {
            "model": SERVED_NAME,
            "messages": [{"role": "user", "content": content}],
            "max_tokens": max_tok,
            "temperature": temp,
        }
        if temp > 0.0:
            body["top_p"] = 0.95
            body["top_k"] = 20
        http_json(
            f"http://127.0.0.1:{backend_port}/v1/chat/completions",
            method="POST",
            body=body,
            timeout=300,
        )


def poll_slot_gpus(gpu_str: str) -> dict:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "-i",
                gpu_str,
                "--query-gpu=index,utilization.gpu,utilization.memory,power.draw,memory.used,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5,
        )
        rows = [
            [float(x.strip()) for x in ln.split(",")]
            for ln in out.strip().splitlines()
            if ln.strip()
        ]
        if not rows:
            return {}
        return {
            "mean_sm_pct": round(sum(r[1] for r in rows) / len(rows), 1),
            "mean_hbm_bw_pct": round(sum(r[2] for r in rows) / len(rows), 1),
            "mean_power_w": round(sum(r[3] for r in rows) / len(rows), 1),
            "max_mem_mib": round(max(r[4] for r in rows), 0),
            "max_temp_c": round(max(r[5] for r in rows), 1),
            "per_gpu": [
                {
                    "id": int(r[0]),
                    "sm": round(r[1], 1),
                    "hbm": round(r[2], 1),
                    "pwr": round(r[3], 1),
                    "mem": round(r[4], 0),
                    "tmp": round(r[5], 1),
                }
                for r in rows
            ],
        }
    except Exception:
        return {}


_PROM_KEYS = (
    "sglang:time_to_first_token_seconds_sum",
    "sglang:time_to_first_token_seconds_count",
    "sglang:inter_token_latency_seconds_sum",
    "sglang:inter_token_latency_seconds_count",
    "sglang:e2e_request_latency_seconds_sum",
    "sglang:e2e_request_latency_seconds_count",
    "sglang:queue_time_seconds_sum",
    "sglang:queue_time_seconds_count",
    "sglang:num_running_reqs",
    "sglang:num_queue_reqs",
    "sglang:token_usage",
    "sglang:cache_hit_rate",
    "sglang:gen_throughput",
    "sglang:spec_accept_length",
    "sglang:prompt_tokens_total",
    "sglang:generation_tokens_total",
    "sglang:cached_tokens_total",
    "sglang:evicted_tokens_total",
    "sglang:kv_available_tokens",
    "sglang:kv_evictable_tokens",
    "sglang:kv_used_tokens",
    "sglang:mamba_usage",
    "sglang:decode_sum_seq_lens",
)


def scrape_sglang_metrics(port: int) -> tuple[dict[str, float], str]:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/metrics", timeout=5) as r:
            raw = r.read().decode("utf-8", errors="ignore")
    except Exception:
        return {}, ""
    parsed: dict[str, float] = {}
    for ln in raw.splitlines():
        if not ln or ln.startswith("#"):
            continue
        for k in _PROM_KEYS:
            if ln.startswith(k) and (len(ln) == len(k) or ln[len(k)] in (" ", "{")):
                try:
                    val = float(ln.rsplit(" ", 1)[-1])
                    short_k = k.split("sglang:", 1)[-1]
                    parsed[short_k] = parsed.get(short_k, 0.0) + val
                except Exception:
                    pass
                break
    return parsed, raw


def _parse_cpulist(raw: str) -> set[int]:
    out: set[int] = set()
    for tok in str(raw or "").strip().split(","):
        tok = tok.strip()
        if not tok:
            continue
        if "-" in tok:
            a, b = tok.split("-", 1)
            out.update(range(int(a), int(b) + 1))
        else:
            out.add(int(tok))
    return out


def _format_cpulist(cpus: set[int] | list[int] | None) -> str:
    if not cpus:
        return "unpinned"
    vals = sorted(set(int(c) for c in cpus))
    ranges: list[str] = []
    start = prev = vals[0]
    for c in vals[1:]:
        if c == prev + 1:
            prev = c
        else:
            ranges.append(f"{start}-{prev}" if start != prev else str(start))
            start = prev = c
    ranges.append(f"{start}-{prev}" if start != prev else str(start))
    return ",".join(ranges)


def _read_numa_node_cpus(
    node: int,
    *,
    sysfs_root: Path = Path("/sys/devices/system"),
) -> set[int] | None:
    try:
        raw = (sysfs_root / "node" / f"node{int(node)}" / "cpulist").read_text(encoding="utf-8").strip()
        cpus = _parse_cpulist(raw)
        return cpus if cpus else None
    except Exception:
        return None


def _ordered_physical_core_groups(
    allowed: set[int] | list[int] | None = None,
    *,
    sysfs_root: Path = Path("/sys/devices/system"),
) -> list[list[int]]:
    allowed_sorted = sorted(os.sched_getaffinity(0)) if allowed is None else sorted(set(int(c) for c in allowed))
    groups: dict[int, list[int]] = {}
    for c in allowed_sorted:
        key = c
        try:
            raw = (sysfs_root / "cpu" / f"cpu{c}" / "topology" / "thread_siblings_list").read_text(
                encoding="utf-8"
            ).strip()
            parts = _parse_cpulist(raw)
            if parts:
                key = min(parts)
        except Exception:
            pass
        groups.setdefault(key, []).append(c)
    ordered_keys = sorted(groups.keys(), key=lambda k: (-len(groups[k]), k))
    return [groups[k] for k in ordered_keys]


def _resolve_numa_slot_groups(
    *,
    allowed_cpus: set[int] | None = None,
    sysfs_root: Path = Path("/sys/devices/system"),
) -> tuple[list[list[int]], list[list[int]]] | None:
    allowed = set(os.sched_getaffinity(0)) if allowed_cpus is None else set(allowed_cpus)
    n0 = _read_numa_node_cpus(0, sysfs_root=sysfs_root)
    n1 = _read_numa_node_cpus(1, sysfs_root=sysfs_root)
    if not n0 or not n1 or (n0 & n1):
        return None
    n0_allowed = n0 & allowed
    n1_allowed = n1 & allowed
    if not n0_allowed or not n1_allowed:
        return None
    g0 = _ordered_physical_core_groups(n0_allowed, sysfs_root=sysfs_root)
    g1 = _ordered_physical_core_groups(n1_allowed, sysfs_root=sysfs_root)
    if not g0 or not g1:
        return None
    return g0, g1


def compute_slot_cpus(
    slot: int,
    slot_cpu_cores: int | None = None,
    *,
    allowed_cpus: set[int] | None = None,
    sysfs_root: Path = Path("/sys/devices/system"),
) -> set[int] | None:
    """Allocate dedicated physical CPU cores for Slot `slot` (SGLang + router).

    On dual-NUMA hosts (e.g. 256 logical CPUs, 64 phys cores per NUMA node),
    pins Slot 0 strictly inside NUMA node 0 and Slot 1 strictly inside NUMA node 1,
    auto-sizing to `min(16, max(8, numa_phys_cores // 4))` physical cores (16 physical /
    32 logical CPUs per slot on 64-core sockets) unless `slot_cpu_cores` (> 0) overrides it.
    Leaves the remaining 48 physical cores (96 threads) on each socket exclusively for Harbor
    containers, and returns None on small (<20 physical core) hosts.
    """
    try:
        allowed = set(os.sched_getaffinity(0)) if allowed_cpus is None else set(allowed_cpus)
        all_groups = _ordered_physical_core_groups(allowed, sysfs_root=sysfs_root)
        if len(all_groups) < 20:
            return None

        req = int(slot_cpu_cores) if (slot_cpu_cores is not None and int(slot_cpu_cores) > 0) else None
        numa_pair = _resolve_numa_slot_groups(allowed_cpus=allowed, sysfs_root=sysfs_root)
        if numa_pair is not None:
            g0, g1 = numa_pair
            node_groups = g0 if int(slot) == 0 else g1
            numa_phys = len(node_groups)
            if numa_phys >= 10:
                auto_cores = min(16, max(8, numa_phys // 4))
                n_cores = min(req, numa_phys) if req is not None else min(auto_cores, numa_phys)
                n_cores = max(1, n_cores)
                return {c for g in node_groups[:n_cores] for c in g}

        total_phys = len(all_groups)
        auto_cores = min(16, max(6, total_phys // 4))
        max_per_slot = max(1, total_phys // 2)
        n_cores = min(req, max_per_slot) if req is not None else min(auto_cores, max_per_slot)
        n_cores = max(1, n_cores)
        sl = all_groups[0:n_cores] if int(slot) == 0 else all_groups[n_cores : 2 * n_cores]
        return {c for g in sl for c in g}
    except Exception:
        return None


def compute_harbor_driver_cpus(
    slot: int,
    split_slots: bool = False,
    slot_cpu_cores: int | None = None,
    *,
    allowed_cpus: set[int] | None = None,
    sysfs_root: Path = Path("/sys/devices/system"),
) -> set[int] | None:
    """Allocate remaining physical CPU cores for Harbor driver + containers, disjoint from SGLang slots."""
    try:
        allowed = set(os.sched_getaffinity(0)) if allowed_cpus is None else set(allowed_cpus)
        all_groups = _ordered_physical_core_groups(allowed, sysfs_root=sysfs_root)
        if len(all_groups) < 20:
            return None

        s0 = compute_slot_cpus(0, slot_cpu_cores=slot_cpu_cores, allowed_cpus=allowed, sysfs_root=sysfs_root) or set()
        s1 = compute_slot_cpus(1, slot_cpu_cores=slot_cpu_cores, allowed_cpus=allowed, sysfs_root=sysfs_root) or set()
        reserved = s0 | s1

        numa_pair = _resolve_numa_slot_groups(allowed_cpus=allowed, sysfs_root=sysfs_root)
        if numa_pair is not None:
            g0, g1 = numa_pair
            rem0 = [g for g in g0 if not (set(g) & reserved)]
            rem1 = [g for g in g1 if not (set(g) & reserved)]
            if split_slots:
                sl = rem0 if int(slot) == 0 else rem1
                return {c for g in sl for c in g} if sl else None
            rem_both = rem0 + rem1
            return {c for g in rem_both for c in g} if rem_both else None

        rem = [g for g in all_groups if not (set(g) & reserved)]
        if not rem:
            return None
        if split_slots and len(rem) >= 4:
            mid = len(rem) // 2
            sl = rem[:mid] if int(slot) == 0 else rem[mid:]
            return {c for g in sl for c in g}
        return {c for g in rem for c in g}
    except Exception:
        return None


def resolve_task_order_file(
    task_order_arg: str | None,
    *,
    repo_dir: Path = REPO_DIR,
    persist_e2e_root: Path = PERSIST_E2E_ROOT,
) -> Path | None:
    """Resolve --task-order-file: 'dynamic' -> None, explicit path -> Path, else v2 FP8 LPT or legacy frozen order."""
    return _common.resolve_task_order_file(
        task_order_arg,
        repo_dir=repo_dir,
        persist_e2e_root=persist_e2e_root,
        require_legacy_exists=False,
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
    """Compute a non-invasive per-container thread cap to prevent host CPU oversubscription.

    Aligns with `patch_harbor_singularity.py` (`_resolve_default_omp_threads`) while also
    bounding `concurrency * threads <= avail_cpus` whenever the pinned Harbor CPU budget
    `avail_cpus` is known (e.g. 96 logical CPUs under `--split-harbor-cpus` at C=48..64).
    """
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


def build_harbor_driver_env(
    run_id: str,
    out_dir: Path,
    job_dir: Path,
    *,
    concurrency: int,
    drv_cpus: set[int] | None,
    container_max_threads: int | None = None,
    base_env: dict[str, str] | None = None,
) -> dict[str, str]:
    """Build Harbor driver subprocess environment with pre-pinned CPU, concurrency, and thread-cap markers."""
    env = dict(os.environ if base_env is None else base_env)
    env.update(teardown_environment(run_id, out_dir, job_dir))
    conc_s = str(int(concurrency))
    env["HARBOR_CONCURRENCY"] = conc_s
    env["APPTAINERENV_HARBOR_CONCURRENCY"] = conc_s
    if drv_cpus:
        env["HARBOR_CPU_PREPINNED"] = "1"
        env["APPTAINERENV_HARBOR_CPU_PREPINNED"] = "1"

    explicit_thr: int | str | None = (
        int(container_max_threads)
        if (container_max_threads is not None and int(container_max_threads) > 0)
        else env.get("HARBOR_CONTAINER_OMP_THREADS")
    )
    eff_threads = compute_container_thread_cap(
        concurrency,
        avail_cpus=len(drv_cpus) if drv_cpus else None,
        prepinned=bool(drv_cpus),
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
    # Standard non-interactive container hygiene: prevent apt/debconf from blocking on stdin prompts.
    env.setdefault("APPTAINERENV_DEBIAN_FRONTEND", "noninteractive")
    env.setdefault("SINGULARITYENV_DEBIAN_FRONTEND", "noninteractive")
    return env


def build_driver_argv(
    args: argparse.Namespace,
    *,
    out_dir: Path,
    batched_tasks_slot: Path,
    nvme_jobs_slot: Path,
    router_port: int,
    task_order_file: Path | None,
    repo_dir: Path = REPO_DIR,
) -> list[str]:
    """Build tb21_x5_driver.py command line."""
    apply_launcher_preset(args)
    drv_argv = [
        "python3",
        str(repo_dir / "scripts" / "tb21_x5_driver.py"),
        "--output",
        str(out_dir),
        "--arm-name",
        args.arm_name,
        "--batched-tasks-dir",
        str(batched_tasks_slot),
        "--nvme-jobs-root",
        str(nvme_jobs_slot),
        "--repeats",
        str(args.repeats),
        "--concurrency",
        str(args.concurrency),
        "--max-input-tokens",
        str(args.max_input_tokens),
        "--timeout-mult",
        str(args.timeout_mult),
        "--timeout-floor-sec",
        str(args.timeout_floor_sec),
        "--timeout-cap-sec",
        str(args.timeout_cap_sec),
        "--router-port",
        str(router_port),
    ]
    repeat_schedule = getattr(args, "repeat_schedule", None)
    if repeat_schedule:
        drv_argv += ["--repeat-schedule", str(repeat_schedule)]
    straggler_wave_k = getattr(args, "straggler_wave_k", None)
    if straggler_wave_k is not None:
        drv_argv += ["--straggler-wave-k", str(int(straggler_wave_k))]
    verifier_cap = float(getattr(args, "verifier_timeout_cap_sec", 0.0) or 0.0)
    if verifier_cap > 0.0:
        drv_argv += ["--verifier-timeout-cap-sec", str(verifier_cap)]
    container_max_threads = int(getattr(args, "container_max_threads", 0) or 0)
    if container_max_threads > 0:
        drv_argv += ["--container-max-threads", str(container_max_threads)]
    max_cpu_heavy = int(getattr(args, "max_concurrent_cpu_heavy", 0) or 0)
    if max_cpu_heavy > 0:
        drv_argv += ["--max-concurrent-cpu-heavy", str(max_cpu_heavy)]
    cpu_heavy_tasks = getattr(args, "cpu_heavy_tasks", None) or []
    if cpu_heavy_tasks:
        drv_argv += ["--cpu-heavy-tasks", *[str(t) for t in cpu_heavy_tasks]]
    task_names = getattr(args, "task_names", None) or []
    if task_names:
        drv_argv += ["--task-names", *[str(t) for t in task_names]]
    if task_order_file is not None:
        drv_argv += ["--task-order-file", str(task_order_file)]
    else:
        raw_order_file = str(getattr(args, "task_order_file", None) or "").strip().lower()
        if raw_order_file in ("dynamic", "none"):
            drv_argv += ["--task-order-profile", "dynamic"]
        else:
            task_order_profile = getattr(args, "task_order_profile", DEFAULT_TB21_LPT_PROFILE)
            if task_order_profile:
                drv_argv += ["--task-order-profile", str(task_order_profile)]
    sparse_ckpt = str(getattr(args, "sparse_ckpt", None) or "").strip()
    if sparse_ckpt:
        drv_argv += ["--sparse-ckpt", sparse_ckpt]
    sparse_arch = getattr(args, "sparse_arch", None)
    if sparse_arch:
        drv_argv += ["--sparse-arch", str(sparse_arch)]
    sparse_k = getattr(args, "sparse_k", None)
    if sparse_k is not None:
        drv_argv += ["--sparse-k", str(int(sparse_k))]
    sparse_sink = getattr(args, "sparse_sink", None)
    if sparse_sink is not None:
        drv_argv += ["--sparse-sink", str(int(sparse_sink))]
    sparse_local = getattr(args, "sparse_local", None)
    if sparse_local is not None:
        drv_argv += ["--sparse-local", str(int(sparse_local))]
    sparse_dense_above_len = validate_sparse_dense_above_len(
        getattr(args, "sparse_dense_above_len", None)
    )
    if sparse_dense_above_len > 0:
        drv_argv += ["--sparse-dense-above-len", str(sparse_dense_above_len)]
    page_size = validate_page_size(getattr(args, "page_size", None))
    drv_argv += ["--page-size", str(page_size)]
    for et in getattr(args, "resume_filter_error_type", None) or []:
        drv_argv += ["--resume-filter-error-type", str(et)]
    return drv_argv


# sitecustomize runs before TP ranks are assigned, including in tokenizer processes.
# Emit installation evidence inside each initialized target model worker instead.
HOOK_FLAGS = {
    "fastpath": ("SGLANG_QWEN38_FASTPATH", "sglang_qwen38_fastpath", "_FASTPATH_INSTALLED"),
    "sparse": ("SGLANG_QWEN38_SPARSE_CKPT", "sglang_qwen38_sparse", "_SPARSE_INSTALLED"),
    "gdn_deferred_commit": ("SGLANG_GDN_DEFERRED_COMMIT", "gdn_deferred_commit", "_INSTALLED"),
    "gdn_short_extend": ("SGLANG_GDN_SHORT_EXTEND", "gdn_short_extend", "_INSTALLED"),
}


def requested_hooks(env):
    hooks = {name for name, (key, _, _) in HOOK_FLAGS.items()
             if (bool(env.get(key)) if name == "sparse" else env.get(key) == "1")}
    if int(env.get("SGLANG_SPARSE_SYNC_GREEN_AR_SMS") or 0) > 0:
        hooks.add("disjoint_green_contexts")
    if env.get("SGLANG_SPARSE_DG_MQA") == "1":
        hooks.add("DG_MQA_FP8_P64")
    return hooks


def install_worker_hook_reporter():
    from sglang.srt.model_executor.model_runner import ModelRunner

    def _emit_hooks(worker):
        if getattr(worker, "is_draft_worker", False):
            return
        active = []
        attn_be = getattr(worker, "attn_backend", None)
        for name, (_, module, flag) in HOOK_FLAGS.items():
            if name == "gdn_short_extend":
                linear = getattr(attn_be, "linear_attn_backend", None)
                if not getattr(linear, "_short_extend_graphs", None):
                    continue
            if getattr(sys.modules.get("sparseattn.decode." + module), flag, False):
                active.append(name)
        sparse = sys.modules.get("sparseattn.decode.sglang_qwen38_sparse")
        state = getattr(sparse, "_STATE", None)
        if getattr(state, "use_dg_mqa", False) and state.ik_pools:
            active.append("DG_MQA_FP8_P64")
        if getattr(state, "ar_green_stream", None) is not None:
            active.append("disjoint_green_contexts")
        tp_rank = getattr(worker, "tp_rank", None)
        if tp_rank is None:
            tp_rank = getattr(getattr(worker, "ps", None), "tp_rank", None)
        if tp_rank is None:
            tp_rank = getattr(state, "tp_rank", 0)
        os.write(1, f"[tb21_hooks] TP{tp_rank} {' '.join(active)}\n".encode())

    init = ModelRunner.__init__

    def init_and_report(worker, *args, **kwargs):
        init(worker, *args, **kwargs)
        if getattr(worker, "attn_backend", None) is not None:
            _emit_hooks(worker)

    ModelRunner.__init__ = init_and_report

    orig_init_cg = getattr(ModelRunner, "init_cuda_graphs", None)
    if callable(orig_init_cg):
        def init_cg_and_report(worker, *args, **kwargs):
            res = orig_init_cg(worker, *args, **kwargs)
            _emit_hooks(worker)
            return res

        ModelRunner.init_cuda_graphs = init_cg_and_report


def verify_parity_receipt(path: Path, repo: Path) -> None:
    try:
        from check_multiturn_parity import passing_receipt
    except ModuleNotFoundError:
        from scripts.check_multiturn_parity import passing_receipt

    try:
        receipt = json.loads(path.read_text())
        head = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        raise RuntimeError(f"Cannot verify parity receipt {path} against {repo}: {exc}") from exc
    if not passing_receipt(receipt, head):
        raise RuntimeError(f"{path}: require passing check_multiturn_parity.py --reference ... "
                           f"--require-greedy receipt for HEAD {head}")


def verify_sglang_boot_patches(
    arm_name: str,
    env: dict[str, str],
    log_path: Path,
    tp_size: int = 1,
    verify_hooks: bool = True,
    *,
    expected_model_path: str | None = None,
) -> None:
    txt = log_path.read_text(errors="ignore")
    if "Error in sitecustomize" in txt:
        raise RuntimeError(f"[{arm_name}] sitecustomize import error detected in {log_path}")
    if verify_hooks:
        expected = requested_hooks(env)
        receipts = {line.split()[1]: set(line.split()[2:]) for line in txt.splitlines()
                    if line.startswith("[tb21_hooks] TP") and len(line.split()) >= 2}
        missing = {rank: sorted(expected - receipts.get(f"TP{rank}", set())) for rank in range(tp_size)}
        if any(missing.values()):
            raise RuntimeError(f"[{arm_name}] missing activation markers by TP rank {missing} in {log_path}")
    if "SGLANG_SPARSE_GREEN_CTX_AR_SMS" in env:
        raise RuntimeError(f"[{arm_name}] Typo env var SGLANG_SPARSE_GREEN_CTX_AR_SMS detected; use SGLANG_SPARSE_SYNC_GREEN_AR_SMS + SGLANG_SPARSE_SYNC_ONLY_SLICE=1")
    if int(env.get("SGLANG_SPARSE_SYNC_GREEN_AR_SMS", "0") or "0") > 0:
        if env.get("SGLANG_SPARSE_SYNC_ONLY_SLICE", "0") != "1":
            raise RuntimeError(f"[{arm_name}] SGLANG_SPARSE_SYNC_GREEN_AR_SMS > 0 requires SGLANG_SPARSE_SYNC_ONLY_SLICE=1")
        if verify_hooks and "Enabled Disjoint Green Contexts" not in txt:
            raise RuntimeError(f"[{arm_name}] Enabled Disjoint Green Contexts marker missing in {log_path}")
    if env.get("SGLANG_SPARSE_IK_INT4_HAD") == "1":
        if verify_hooks and ("ik_int4_had=True" not in txt or "D128_INT4_HAD_P64" not in txt):
            raise RuntimeError(
                f"[{arm_name}] SGLANG_SPARSE_IK_INT4_HAD=1 requested but live boot log {log_path} "
                f"is missing 'ik_int4_had=True' / 'D128_INT4_HAD_P64' (stale checkout or silent FP8 fallback!)"
            )
    if env.get("SGLANG_GDN_SHORT_EXTEND") == "1":
        has_captured = "[gdn_short_extend] Captured " in txt
        has_zero_captured = "[gdn_short_extend] Captured 0 " in txt
        if verify_hooks and has_zero_captured:
            raise RuntimeError(
                f"[{arm_name}] SGLANG_GDN_SHORT_EXTEND=1 captured 0 EXTEND graphs in {log_path}"
            )
        if not has_captured:
            if verify_hooks and "[gdn_short_extend] Installed" in txt:
                raise RuntimeError(
                    f"[{arm_name}] SGLANG_GDN_SHORT_EXTEND=1 installed but '[gdn_short_extend] Captured' marker missing in {log_path}"
                )
            print(
                f"[{arm_name}] WARN: SGLANG_GDN_SHORT_EXTEND=1 but '[gdn_short_extend] Captured' marker missing in {log_path}",
                flush=True,
            )

    raw_k = env.get("SGLANG_QWEN38_SPARSE_K")
    expected_sparse_k: int | None = None
    if raw_k is not None and str(raw_k).strip():
        try:
            expected_sparse_k = int(str(raw_k).strip())
        except ValueError:
            expected_sparse_k = None
    expected_ik_fp8 = _common._parse_bool_token(env["SGLANG_SPARSE_IK_FP8"]) if env.get("SGLANG_SPARSE_IK_FP8") is not None else None
    expected_d32_acc_fp16 = (
        _common._parse_bool_token(env["SGLANG_SPARSE_D32_ACC_FP16"])
        if env.get("SGLANG_SPARSE_D32_ACC_FP16") is not None
        else None
    )
    eff_model_path = expected_model_path or env.get("TB21_EXPECTED_MODEL_PATH")
    receipt_failures = verify_boot_model_and_sparse_receipt(
        txt,
        expected_model_path=eff_model_path,
        expected_sparse_k=expected_sparse_k,
        expected_ik_fp8=expected_ik_fp8,
        expected_d32_acc_fp16=expected_d32_acc_fp16,
    )
    if receipt_failures:
        raise RuntimeError(
            f"[{arm_name}] boot model/sparse receipt check failed in {log_path}: "
            + "; ".join(receipt_failures)
        )


def ensure_sitecustomize(hook_dir: Path) -> Path:
    return _common.ensure_sglang_sitecustomize(hook_dir, repo_dir=REPO_DIR)


def prepare_dp_cache_env(
    croot: Path,
    dp_idx: int,
    *,
    seed_croot: Path | None = None,
) -> dict[str, str]:
    """Create and return isolated per-DP JIT/runtime cache env vars under `croot/dp{dp_idx}`.

    Isolating per-replica cache roots prevents concurrent `dp0`/`dp1` cold-start
    races on Triton, FlashInfer, TorchInductor, and DeepGEMM cache directories.
    """
    dp_croot = Path(croot) / f"dp{int(dp_idx)}"
    for sub in ("home", "xdg", "flashinfer", "triton", "inductor", "deepgemm"):
        (dp_croot / sub).mkdir(parents=True, exist_ok=True)
    if seed_croot is not None and Path(seed_croot).exists():
        for sub in ("triton", "flashinfer"):
            src = Path(seed_croot) / sub
            if src.exists():
                subprocess.run(
                    ["rsync", "-a", "--ignore-existing", f"{src}/", f"{dp_croot / sub}/"],
                    check=False,
                )
    return {
        "HOME": str(dp_croot / "home"),
        "XDG_CACHE_HOME": str(dp_croot / "xdg"),
        "FLASHINFER_WORKSPACE_BASE": str(dp_croot / "flashinfer"),
        "TRITON_CACHE_DIR": str(dp_croot / "triton"),
        "TORCHINDUCTOR_CACHE_DIR": str(dp_croot / "inductor"),
        "SGLANG_DG_CACHE_DIR": str(dp_croot / "deepgemm"),
    }


IMMEDIATE_ALERT_KEYS = frozenset({"backend_5xx_or_infra", "timeout_spike"})


def evaluate_health_patrol(
    *,
    win_ring: list[tuple[float, int, int, int, int, int, int]],
    alert_streaks: dict[str, int],
    now_ts: float,
    elapsed_m: float,
    rstats: dict,
    sgl_m: dict,
    n_timeout: int,
    n_infra_exc: int,
    host_load_1m: float,
    total_expected: int = 0,
) -> dict:
    """Update rolling 3-min window + alert streaks and evaluate the 8-invariant health patrol."""
    cur_pt = int(rstats.get("total_prompt_tokens") or 0)
    cur_ct = int(rstats.get("total_cached_tokens") or 0)
    cur_comp = int(rstats.get("total_completion_tokens") or 0)
    cur_ok = int(rstats.get("total_calls") or 0)
    cur_err = int(rstats.get("error_calls") or 0)
    cur_len_trunc = int(rstats.get("length_truncated_calls") or 0)
    win_ring.append((now_ts, cur_pt, cur_ct, cur_comp, cur_ok, cur_err, cur_len_trunc))
    if len(win_ring) > 7:
        win_ring.pop(0)
    if len(win_ring) >= 2:
        dt_w = max(1.0, win_ring[-1][0] - win_ring[0][0])
        d_pt = win_ring[-1][1] - win_ring[0][1]
        d_ct = win_ring[-1][2] - win_ring[0][2]
        d_comp = win_ring[-1][3] - win_ring[0][3]
        d_ok = win_ring[-1][4] - win_ring[0][4]
        d_err = win_ring[-1][5] - win_ring[0][5]
        d_len_trunc = win_ring[-1][6] - win_ring[0][6]
        win_hit_pct = (
            round(100.0 * d_ct / d_pt, 2)
            if d_pt > 0
            else (round(100.0 * cur_ct / cur_pt, 2) if cur_pt > 0 else None)
        )
        win_gen_tps = round(d_comp / dt_w, 1)
        win_err_calls = d_err
        win_err_rate_pct = round(100.0 * d_err / max(1, d_ok + d_err), 2)
        win_len_trunc_calls = d_len_trunc
        win_len_trunc_rate_pct = round(100.0 * d_len_trunc / max(1, d_ok), 2)
    else:
        win_hit_pct = round(100.0 * cur_ct / cur_pt, 2) if cur_pt > 0 else None
        win_gen_tps = None
        win_err_calls = cur_err
        win_err_rate_pct = round(100.0 * cur_err / max(1, cur_ok + cur_err), 2)
        win_len_trunc_calls = cur_len_trunc
        win_len_trunc_rate_pct = round(100.0 * cur_len_trunc / max(1, cur_ok), 2)

    dp0_m = sgl_m.get("dp0") or {}
    dp0_tu = dp0_m.get("token_usage")
    per_dp_tu: dict[str, float] = {}
    for dp_k, dp_m in (sgl_m or {}).items():
        if isinstance(dp_m, dict) and dp_m.get("token_usage") is not None:
            try:
                per_dp_tu[str(dp_k)] = float(dp_m["token_usage"])
            except (TypeError, ValueError):
                pass
    max_dp_tu = max(per_dp_tu.values()) if per_dp_tu else None
    tot_infl = sum(int(x) for x in (rstats.get("inflight_per_replica") or []))
    tot_sgl_active = sum(
        int((m.get("num_running_reqs") or 0) + (m.get("num_queue_reqs") or 0))
        for m in sgl_m.values()
    )
    router_gpu_gap = max(0, tot_infl - tot_sgl_active)
    timeout_alert_min = max(5, int(math.ceil(0.08 * max(0, int(total_expected)))))

    # 8-invariant real-time health patrol
    checks = {
        "cache_hit_collapse": (elapsed_m >= 8.0 and win_hit_pct is not None and win_hit_pct < 70.0),
        "err_storm": (win_err_calls >= 10 or (win_err_calls >= 5 and win_err_rate_pct > 10.0)),
        "backend_5xx_or_infra": (int(rstats.get("backend_5xx_calls") or 0) >= 3 or n_infra_exc >= 3),
        "router_gpu_stall": (elapsed_m >= 5.0 and router_gpu_gap >= 10),
        "kv_pressure_cliff": (elapsed_m >= 5.0 and max_dp_tu is not None and max_dp_tu >= 0.92),
        "host_load_overload": (elapsed_m >= 5.0 and host_load_1m >= 120.0),
        "length_trunc_storm": (
            elapsed_m >= 10.0 and win_len_trunc_calls >= 10 and win_len_trunc_rate_pct >= 20.0
        ),
        "timeout_spike": (n_timeout >= timeout_alert_min),
    }
    health_alerts: list[str] = []
    for ak, fired in checks.items():
        alert_streaks[ak] = alert_streaks.get(ak, 0) + 1 if fired else 0
        need = 1 if ak in IMMEDIATE_ALERT_KEYS else 4  # 4 x 30s = 2 min sustained
        if alert_streaks[ak] >= need:
            health_alerts.append(ak)

    return {
        "cur_pt": cur_pt,
        "cur_ct": cur_ct,
        "cur_comp": cur_comp,
        "cur_ok": cur_ok,
        "cur_err": cur_err,
        "cur_len_trunc": cur_len_trunc,
        "win_hit_pct": win_hit_pct,
        "win_gen_tps": win_gen_tps,
        "win_err_calls": win_err_calls,
        "win_err_rate_pct": win_err_rate_pct,
        "win_len_trunc_calls": win_len_trunc_calls,
        "win_len_trunc_rate_pct": win_len_trunc_rate_pct,
        "dp0_tu": dp0_tu,
        "max_dp_tu": max_dp_tu,
        "per_dp_tu": per_dp_tu,
        "router_gpu_gap": router_gpu_gap,
        "timeout_alert_min": timeout_alert_min,
        "checks": checks,
        "health_alerts": health_alerts,
    }


def evaluate_load_patrol(host_load_1m, elapsed_m, alert_streaks, fail_fast_load):
    """Flag audit-level contamination independently of the legacy sustained-fatal tracker."""
    early_high = 0 <= elapsed_m <= 10 and host_load_1m >= 90
    alert_streaks["early_load_90"] = alert_streaks.get("early_load_90", 0) + 1 if early_high else 0
    abort = fail_fast_load is not None and host_load_1m >= fail_fast_load
    alert = abort or host_load_1m >= 120 or alert_streaks["early_load_90"] >= 4
    return alert, abort


def classify_harbor_exception(exception_type: str | None) -> str:
    """Classify Harbor trial exception_type into 'agent_timeout', 'verifier_timeout', or 'infra'.

    Per-task VerifierTimeoutError (e.g. a 900s test script hang inside Singularity) is NOT an
    inference-backend or container-launch failure and must not trigger backend_5xx_or_infra abort.
    """
    et = str(exception_type or "")
    if "AgentTimeoutError" in et:
        return "agent_timeout"
    if "VerifierTimeoutError" in et:
        return "verifier_timeout"
    return "infra"


DEFAULT_FATAL_ALERTS = "err_storm,backend_5xx_or_infra,cache_hit_collapse,host_load_overload"
FATAL_ABORT_EXIT_CODE = 42

RECOMMENDED_NEXT_ACTIONS: dict[str, str] = {
    "err_storm": "Inspect router_calls.jsonl and sglang_slot*.log for 400/5xx error root cause before relaunching.",
    "backend_5xx_or_infra": "Inspect sglang_slot*.log and Harbor trial exception_info for backend crash/OOM or container infra failure.",
    "cache_hit_collapse": "Inspect router routing_policy, SGLang radix cache evictions, and concurrency/max_running_requests.",
    "EARLY_HOST_OVERLOAD": "Check sibling affinity and host load before relaunching.",
    "host_load_overload": "Inspect the teardown report and verify host load/CPU pinning before relaunching.",
    "router_gpu_stall": "Inspect router /stats tok_count_ms_p95 and SGLang /metrics queue depth for router/backend bottleneck.",
    "kv_pressure_cliff": "Lower --concurrency or --max-running-requests, or adjust --mem-frac to relieve KV cache pressure.",
    "length_trunc_storm": "Inspect --max-input-tokens, default_max_tokens, and thinking-loop behavior in router_calls.jsonl.",
    "timeout_spike": "Inspect Harbor trial durations, --timeout-mult/--timeout-floor-sec, and SGLang decode throughput.",
    "tp_worker_crash": "Inspect sglang_slot*.log for crashed TP scheduler subprocess or CUDA/NCCL watchdog error before relaunching.",
}


def detect_sglang_replica_crash(
    sgl_procs: list[tuple[int, int, Path, dict[str, str], subprocess.Popen]],
) -> str | None:
    """Return a human-readable crash reason if any SGLang replica exited or logged a fatal TP worker crash."""
    for r, r_port, r_log_path, _r_env, proc in sgl_procs:
        if (rc := child_exit_code(proc)) is not None:
            return f"SGLang dp{r} (port={r_port}) exited unexpectedly with rc={rc}"
        crash_sig = detect_sglang_worker_crash(r_log_path)
        if crash_sig is not None:
            return f"SGLang dp{r} (port={r_port}) TP worker crashed: {crash_sig} (see {r_log_path})"
    return None


def parse_fatal_alerts(raw: str) -> frozenset[str]:
    return frozenset(tok.strip() for tok in str(raw or "").split(",") if tok.strip())


def update_fatal_abort_tracker(
    *,
    fatal_streaks: dict[str, int],
    health_alerts: list[str],
    fatal_alerts: set[str] | frozenset[str],
    grace_samples: int = 2,
    enabled: bool = False,
) -> dict:
    """Track consecutive active samples of fatal health alerts and decide bounded auto-abort.

    Each alert in `fatal_alerts` must remain present in `health_alerts` for `grace_samples`
    consecutive telemetry samples before triggering an abort. Clearing on any sample resets
    that alert's streak to 0 so 1-sample blips never abort a healthy run.
    """
    grace = max(1, int(grace_samples))
    active_set = set(health_alerts)
    fatal_set = set(fatal_alerts)
    active_fatal = sorted(a for a in fatal_set if a in active_set)

    for alert in fatal_set:
        if alert in active_set:
            fatal_streaks[alert] = fatal_streaks.get(alert, 0) + 1
        else:
            fatal_streaks[alert] = 0

    triggered_alerts = sorted(a for a in fatal_set if fatal_streaks.get(a, 0) >= grace)
    should_abort = bool(enabled and triggered_alerts)
    abort_reason = (
        f"fatal health alert(s) persisted >= {grace} consecutive samples: {', '.join(triggered_alerts)}"
        if should_abort
        else None
    )
    return {
        "enabled": bool(enabled),
        "should_abort": should_abort,
        "triggered_alerts": triggered_alerts,
        "active_fatal_alerts": active_fatal,
        "fatal_streaks": dict(fatal_streaks),
        "grace_samples": grace,
        "abort_reason": abort_reason,
    }


def build_fatal_abort_report(
    *,
    arm_name: str,
    slot: int,
    trigger_reason: str,
    triggered_alerts: list[str],
    active_alerts: list[str],
    fatal_streaks: dict[str, int],
    grace_samples: int,
    elapsed_min: float,
    completed_trials: int,
    total_trials: int,
    live_status: dict,
) -> dict:
    actions = [
        RECOMMENDED_NEXT_ACTIONS[a]
        for a in triggered_alerts
        if a in RECOMMENDED_NEXT_ACTIONS
    ]
    if not actions:
        actions = ["Inspect live_status.json, telemetry_30s.jsonl, router_calls.jsonl, and sglang logs before relaunching."]
    return {
        "aborted_by_patrol": True,
        "arm": arm_name,
        "slot": int(slot),
        "exit_code": FATAL_ABORT_EXIT_CODE,
        "trigger_reason": trigger_reason,
        "triggered_alerts": list(triggered_alerts),
        "active_alerts": list(active_alerts),
        "fatal_streaks": dict(fatal_streaks),
        "fatal_grace_samples": int(grace_samples),
        "elapsed_min": elapsed_min,
        "completed_trials": int(completed_trials),
        "total_trials": int(total_trials),
        "recommended_next_action": " ".join(actions),
        "latest_live_status": dict(live_status),
        "aborted_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


def enrich_final_summary(summary_path: Path, extra_fields: dict) -> dict:
    summary: dict = {}
    if summary_path.exists():
        try:
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
        except Exception:
            summary = {}
    summary.update(extra_fields)
    atomic_json(summary_path, summary)
    return summary


def load_timeseries_jsonl(path: Path) -> list[dict]:
    """Load JSONL telemetry rows safely, skipping malformed or blank lines."""
    rows: list[dict] = []
    if not path.exists():
        return rows
    try:
        for ln in path.read_text(encoding="utf-8", errors="ignore").splitlines():
            ln = ln.strip()
            if not ln:
                continue
            try:
                obj = json.loads(ln)
                if isinstance(obj, dict):
                    rows.append(obj)
            except Exception:
                continue
    except OSError:
        return rows
    return rows


def _extract_sgl_metric_agg(sample: dict, key: str, *, mode: str) -> float | None:
    sgl = sample.get("sglang_metrics")
    if isinstance(sgl, dict) and sgl:
        vals: list[float] = []
        for replica in sgl.values():
            if isinstance(replica, dict) and replica.get(key) is not None:
                try:
                    v = float(replica[key])
                    if math.isfinite(v):
                        vals.append(v)
                except (TypeError, ValueError):
                    pass
        if vals:
            return sum(vals) if mode == "sum" else (sum(vals) / len(vals))
    return None


def _extract_counter(sample: dict, sgl_key: str, fallback_keys: tuple[str, ...]) -> float | None:
    v = _extract_sgl_metric_agg(sample, sgl_key, mode="sum")
    if v is not None:
        return v
    for fk in fallback_keys:
        raw = sample.get(fk)
        if raw is not None:
            try:
                fv = float(raw)
                if math.isfinite(fv):
                    return fv
            except (TypeError, ValueError):
                pass
    return None


def _extract_gauge(sample: dict, sgl_key: str | None, fallback_keys: tuple[str, ...]) -> float | None:
    if sgl_key is not None:
        v = _extract_sgl_metric_agg(sample, sgl_key, mode="mean")
        if v is not None:
            return v
    for fk in fallback_keys:
        if "." in fk:
            head, tail = fk.split(".", 1)
            parent = sample.get(head)
            raw = parent.get(tail) if isinstance(parent, dict) else None
        else:
            raw = sample.get(fk)
        if raw is not None:
            try:
                fv = float(raw)
                if math.isfinite(fv):
                    return fv
            except (TypeError, ValueError):
                pass
    return None


def _extract_sample_times_s(samples: list[dict]) -> list[tuple[float, dict]]:
    """Extract monotonic elapsed seconds for each sample dict."""
    has_elapsed = any(
        isinstance(s, dict) and (s.get("elapsed_s") is not None or s.get("elapsed_min") is not None)
        for s in samples
    )
    raw_pairs: list[tuple[float, dict]] = []
    if has_elapsed:
        for s in samples:
            if not isinstance(s, dict):
                continue
            t_val: float | None = None
            if s.get("elapsed_s") is not None:
                try:
                    t_val = float(s["elapsed_s"])
                except (TypeError, ValueError):
                    t_val = None
            elif s.get("elapsed_min") is not None:
                try:
                    t_val = float(s["elapsed_min"]) * 60.0
                except (TypeError, ValueError):
                    t_val = None
            if t_val is not None and math.isfinite(t_val):
                raw_pairs.append((t_val, s))
    else:
        ts_pairs: list[tuple[float, dict]] = []
        for s in samples:
            if not isinstance(s, dict) or s.get("ts") is None:
                continue
            try:
                tv = float(s["ts"])
                if math.isfinite(tv):
                    ts_pairs.append((tv, s))
            except (TypeError, ValueError):
                continue
        if ts_pairs:
            t0 = min(tv for tv, _ in ts_pairs)
            raw_pairs = [(tv - t0, s) for tv, s in ts_pairs]
    raw_pairs.sort(key=lambda pair: pair[0])
    return raw_pairs


def compute_steady_state_summary(
    samples: list[dict],
    total_trials: int,
    concurrency: int,
) -> dict:
    """Compute steady-state window [T/8, min(3T/4, t_drain)] telemetry summary.

    - `T`: total elapsed seconds (last sample's timestamp).
    - `t_start = T / 8.0`
    - `t_drain`: first sample timestamp where `completed_trials >= max(0, total_trials - concurrency)`
      (or `T` if no sample reaches that threshold).
    - `t_end = min(0.75 * T, t_drain)`
    """
    drain_threshold = max(0, int(total_trials) - int(concurrency))
    base = {
        "valid": False,
        "reason": None,
        "total_samples": 0,
        "window_samples": 0,
        "total_trials": int(total_trials),
        "concurrency": int(concurrency),
        "drain_threshold_trials": drain_threshold,
        "t_total_s": None,
        "t_start_s": None,
        "t_drain_s": None,
        "t_end_s": None,
        "actual_start_s": None,
        "actual_end_s": None,
        "duration_s": None,
        "gen_tokens": None,
        "prompt_tokens": None,
        "cached_tokens": None,
        "evicted_tokens": None,
        "steady_gen_tok_s": None,
        "steady_cache_hit_pct": None,
        "steady_mamba_usage_mean": None,
        "steady_token_usage_mean": None,
        "steady_sm_util_mean": None,
        "steady_spec_accept_mean": None,
    }
    ordered = _extract_sample_times_s(list(samples or []))
    base["total_samples"] = len(ordered)
    if len(ordered) < 2:
        base["reason"] = "insufficient_samples"
        return base

    total_t = ordered[-1][0]
    if total_t <= 0.0:
        base["reason"] = "zero_duration"
        base["t_total_s"] = round(total_t, 2)
        return base

    t_start = total_t / 8.0
    t_drain = total_t
    for t_s, sample in ordered:
        try:
            done = int(sample.get("completed_trials") or 0)
        except (TypeError, ValueError):
            done = 0
        if done >= drain_threshold:
            t_drain = t_s
            break
    t_end = min(0.75 * total_t, t_drain)

    base["t_total_s"] = round(total_t, 2)
    base["t_start_s"] = round(t_start, 2)
    base["t_drain_s"] = round(t_drain, 2)
    base["t_end_s"] = round(t_end, 2)

    if t_end <= t_start:
        base["reason"] = "empty_steady_window"
        return base

    win = [(t_s, sample) for t_s, sample in ordered if t_start <= t_s <= t_end]
    base["window_samples"] = len(win)
    if len(win) < 2:
        base["reason"] = "insufficient_window_samples"
        return base

    t_a, s_a = win[0]
    t_b, s_b = win[-1]
    duration_s = t_b - t_a
    base["actual_start_s"] = round(t_a, 2)
    base["actual_end_s"] = round(t_b, 2)
    base["duration_s"] = round(duration_s, 2)
    if duration_s <= 0.0:
        base["reason"] = "zero_window_duration"
        return base

    def _delta(sgl_key: str, fallback_keys: tuple[str, ...]) -> float | None:
        v0 = _extract_counter(s_a, sgl_key, fallback_keys)
        v1 = _extract_counter(s_b, sgl_key, fallback_keys)
        if v0 is None or v1 is None:
            return None
        return max(0.0, v1 - v0)

    def _mean(sgl_key: str | None, fallback_keys: tuple[str, ...], digits: int) -> float | None:
        vals = [
            v
            for _, sample in win
            if (v := _extract_gauge(sample, sgl_key, fallback_keys)) is not None
        ]
        if not vals:
            return None
        return round(sum(vals) / len(vals), digits)

    d_gen = _delta("generation_tokens_total", ("generation_tokens_total", "gen_tokens", "router_completion_tokens"))
    d_prompt = _delta("prompt_tokens_total", ("prompt_tokens_total", "prompt_tokens", "router_prompt_tokens"))
    d_cached = _delta("cached_tokens_total", ("cached_tokens_total", "cached_tokens", "router_cached_tokens"))
    d_evicted = _delta("evicted_tokens_total", ("evicted_tokens_total", "evicted_tokens"))

    base["valid"] = True
    base["gen_tokens"] = int(round(d_gen)) if d_gen is not None else None
    base["prompt_tokens"] = int(round(d_prompt)) if d_prompt is not None else None
    base["cached_tokens"] = int(round(d_cached)) if d_cached is not None else None
    base["evicted_tokens"] = int(round(d_evicted)) if d_evicted is not None else None
    base["steady_gen_tok_s"] = round(d_gen / duration_s, 2) if d_gen is not None else None
    base["steady_cache_hit_pct"] = (
        round(100.0 * d_cached / d_prompt, 2)
        if (d_cached is not None and d_prompt is not None and d_prompt > 0.0)
        else None
    )
    base["steady_mamba_usage_mean"] = _mean("mamba_usage", ("mamba_usage",), 4)
    base["steady_token_usage_mean"] = _mean("token_usage", ("token_usage",), 4)
    base["steady_sm_util_mean"] = _mean(None, ("gpu_slot.mean_sm_pct", "mean_sm_pct", "sm_util"), 2)
    base["steady_spec_accept_mean"] = _mean("spec_accept_length", ("spec_accept_length", "spec_accept"), 3)
    return base


def teardown_environment(run_id: str, out_dir: Path, job_dir: Path) -> dict[str, str]:
    markers = {"TB21_RUN_ID": run_id, "TB21_OUT_DIR": str(out_dir), "TB21_JOB_DIR": str(job_dir)}
    # Keep the same binding inside Apptainer --cleanenv.
    return {**markers, **{f"APPTAINERENV_{k}": v for k, v in markers.items()}}


def finish_teardown(out_dir: Path, persist_out_dir: Path, job_dir: Path, run_id: str,
                    leaders: list[subprocess.Popen], driver: subprocess.Popen | None,
                    previous_errors=()) -> bool:
    # A zero exit of this invocation's driver follows the Harbor segment's exit.
    # An interrupted driver may leave independent Harbor work in progress.
    errors = list(previous_errors)
    finished = False
    try:
        finished = driver is not None and child_exit_code(driver) == 0
    except OSError as exc:
        errors.append({"phase": "driver_status", "error": str(exc)})
    report = {"run_id": run_id, "out_dir": str(out_dir), "jobs_dir": str(job_dir),
              "pgids": [p.pid for p in leaders], "run_finished": finished}
    errors.extend(stop_child_groups(leaders))
    report.update(passed=True, detail="child process groups stopped")
    if errors:
        report["passed"] = False
        report.setdefault("failures", []).extend(errors)

    live_path = out_dir / "live_status.json"
    live = json.loads(live_path.read_text()) if live_path.exists() else {}

    def record_local():
        name = "teardown_orphan_report.json"
        atomic_json(out_dir / name, report)
        updates = {name: report}
        alert = {"teardown_orphans": report}
        updates["summary.json"] = enrich_final_summary(out_dir / "summary.json", alert)
        live.update(run_id=run_id, teardown_required=True,
                    teardown_state="passed" if report["passed"] else "failed")
        if not report["passed"]:
            # final_summary is the driver's resume sentinel. Leave its creation to
            # the normal completion path, so failed launches remain resumable.
            if (out_dir / "final_summary.json").exists():
                updates["final_summary.json"] = enrich_final_summary(out_dir / "final_summary.json", alert)
            live.update(alert)
            if live.get("phase") not in ("failed", "aborted_by_patrol"):
                live["phase"] = "failed"
            live["health_alerts"] = sorted(set(live.get("health_alerts", [])) | {"teardown_orphans"})
            atomic_json(live_path, live)
        return updates

    updates = record_local()
    try:
        for filename, payload in updates.items():
            atomic_json(persist_out_dir / filename, payload)
        # Publishing "passed" commits teardown. A mirror error can still turn a
        # passing orphan scan into a failure, so publish the state last.
        atomic_json(persist_out_dir / live_path.name, live)
    except OSError as exc:
        report["passed"] = False
        report.setdefault("failures", []).append({"phase": "mirror", "error": str(exc)})
        record_local()
    else:
        atomic_json(live_path, live)
    return report["passed"]


DEFAULT_PREFILL_CG_BS = "64 128 256 512 1024 2048 4096 8192"
DEFAULT_MAMBA_FULL_MEMORY_RATIO: float = MIN_SAFE_MAMBA_FULL_MEMORY_RATIO
DEFAULT_TOKENIZER_WORKER_NUM: int = 8
V2_CLEAN_TB21_MAX_CONCURRENT_CPU_HEAVY: int = 6
V2_CLEAN_TB21_SPLIT_MAX_CONCURRENT_CPU_HEAVY: int = 4
LAUNCHER_PRESETS: dict[str, dict[str, object]] = {
    "v2_clean_tb21": {
        "v2_speed_bundle": True,
        "dense_cg_ladder": True,
        "force_stream_interval": 100000,
        "mamba_skip_decode_lock": True,
        "enable_priority_scheduling": True,
        "enable_input_ids_passthrough": True,
        "enable_edf_priority": True,
        "unified_radix_syncfree_evict": True,
        "unified_radix_single_walk": True,
        "mamba_fix_branching_double_miss": True,
        "mamba_ratio": V2_CLEAN_TB21_MAMBA_FULL_MEMORY_RATIO,
        "mamba_max_states_per_path": V2_CLEAN_TB21_MAMBA_MAX_STATES_PER_PATH,
        "tokenizer_worker_num": V2_CLEAN_TB21_TOKENIZER_WORKER_NUM,
        "page_size": V2_CLEAN_TB21_PAGE_SIZE,
        "max_concurrent_cpu_heavy": V2_CLEAN_TB21_MAX_CONCURRENT_CPU_HEAVY,
        "model_path": MODEL_FP8,
    },
}
_PRESET_BASE_DEFAULTS: dict[str, object] = {
    "v2_speed_bundle": False,
    "dense_cg_ladder": False,
    "force_stream_interval": 0,
    "mamba_skip_decode_lock": False,
    "enable_priority_scheduling": False,
    "enable_input_ids_passthrough": False,
    "enable_edf_priority": False,
    "unified_radix_syncfree_evict": False,
    "unified_radix_single_walk": False,
    "mamba_fix_branching_double_miss": False,
    "mamba_ratio": DEFAULT_MAMBA_FULL_MEMORY_RATIO,
    "mamba_max_states_per_path": DEFAULT_MAMBA_MAX_STATES_PER_PATH,
    "tokenizer_worker_num": DEFAULT_TOKENIZER_WORKER_NUM,
    "page_size": DEFAULT_PAGE_SIZE,
    "max_concurrent_cpu_heavy": 0,
    "model_path": MODEL_BF16,
}


def _parse_prefill_cg_bs(raw: str | list[str | int] | None) -> list[str]:
    """Parse space/comma-separated positive integer bucket sizes for `--cuda-graph-bs-prefill`."""
    return _parse_positive_int_list(raw, flag="--prefill-cg-bs", default_raw=DEFAULT_PREFILL_CG_BS)


def validate_breakable_pcg_bs(
    buckets: str | list[str] | tuple[str, ...] | list[int],
    *,
    allow_pcg_8192: bool = True,
    emit_warning: bool = False,
) -> list[str]:
    """Warn if `--breakable-pcg-bs` includes buckets > 4096 (e.g. 8192 regresses +15.6% & +4.24GB VRAM)."""
    _, warn_msgs = _common.validate_breakable_pcg_bs(
        buckets,
        allow_pcg_8192=allow_pcg_8192,
        emit_warning=emit_warning,
    )
    return warn_msgs


def apply_launcher_preset(args: argparse.Namespace) -> argparse.Namespace:
    """Resolve `--preset`, `--split-harbor-cpus`, `--sparse-arch d32_s3`, and passthrough defaults while preserving explicit CLI overrides."""
    preset_name = getattr(args, "preset", None)
    preset_vals = LAUNCHER_PRESETS.get(preset_name, {}) if preset_name else {}
    split_slots = bool(getattr(args, "split_harbor_cpus", False))
    sparse_arch = str(getattr(args, "sparse_arch", None) or "").strip()
    for field, base_default in _PRESET_BASE_DEFAULTS.items():
        if getattr(args, field, None) is None:
            if field == "max_concurrent_cpu_heavy" and split_slots:
                setattr(args, field, V2_CLEAN_TB21_SPLIT_MAX_CONCURRENT_CPU_HEAVY)
            elif field == "tokenizer_worker_num" and bool(
                getattr(args, "enable_input_ids_passthrough", False)
            ):
                setattr(args, field, preset_vals.get(field, V2_CLEAN_TB21_TOKENIZER_WORKER_NUM))
            elif field == "page_size" and sparse_arch == "d32_s3":
                setattr(args, field, preset_vals.get(field, V2_CLEAN_TB21_PAGE_SIZE))
            else:
                setattr(args, field, preset_vals.get(field, base_default))
    return args


class _LauncherArgumentParser(argparse.ArgumentParser):
    def parse_known_args(self, args=None, namespace=None):
        ns, extras = super().parse_known_args(args=args, namespace=namespace)
        apply_launcher_preset(ns)
        return ns, extras


def apply_v2_speed_bundle_env(
    args: argparse.Namespace,
    env: dict[str, str],
    explicit_env_keys: set[str],
) -> None:
    """Apply full V2 Fastpath/Speed Bundle (incl. master switches), MTP FP8 draft, short-extend, and native SGLang env toggles."""
    apply_launcher_preset(args)
    v2_bundle = bool(getattr(args, "v2_speed_bundle", False))
    mtp_fp8_draft = getattr(args, "mtp_fp8_draft", None)
    enable_short_extend = bool(getattr(args, "enable_gdn_short_extend", False))

    if v2_bundle:
        for key, val in V2_FASTPATH_BUNDLE_ENV.items():
            if key in explicit_env_keys:
                continue
            # Allow clean shell-env override (e.g. SGLANG_MAMBA_SYNCFREE_TRACK_INDICES=0 in env)
            if key == "SGLANG_MAMBA_SYNCFREE_TRACK_INDICES" and key in env:
                continue
            env[key] = val
    mamba_syncfree_ti = getattr(args, "mamba_syncfree_track_indices", None)
    if mamba_syncfree_ti is not None and "SGLANG_MAMBA_SYNCFREE_TRACK_INDICES" not in explicit_env_keys:
        env["SGLANG_MAMBA_SYNCFREE_TRACK_INDICES"] = "1" if bool(mamba_syncfree_ti) else "0"
    if mtp_fp8_draft is not None and "SGLANG_FASTPATH_MTP_FP8_DRAFT" not in explicit_env_keys:
        env["SGLANG_FASTPATH_MTP_FP8_DRAFT"] = str(mtp_fp8_draft)
    if enable_short_extend:
        for key in ("SGLANG_GDN_SHORT_EXTEND", "SGLANG_GDN_SHORT_EXTEND_V3"):
            if key not in explicit_env_keys:
                env[key] = "1"

    force_stream_interval = int(getattr(args, "force_stream_interval", 0) or 0)
    if force_stream_interval > 0 and "SGLANG_FORCE_STREAM_INTERVAL" not in explicit_env_keys:
        env["SGLANG_FORCE_STREAM_INTERVAL"] = str(force_stream_interval)
    if bool(getattr(args, "mamba_skip_decode_lock", False)) and "SGLANG_OPT_MAMBA_SKIP_DECODE_LOCK" not in explicit_env_keys:
        env["SGLANG_OPT_MAMBA_SKIP_DECODE_LOCK"] = "1"
    if (
        bool(getattr(args, "unified_radix_syncfree_evict", False))
        and "SGLANG_UNIFIED_RADIX_SYNCFREE_EVICT" not in explicit_env_keys
    ):
        env["SGLANG_UNIFIED_RADIX_SYNCFREE_EVICT"] = "1"
    if (
        bool(getattr(args, "unified_radix_single_walk", False))
        and "SGLANG_UNIFIED_RADIX_SINGLE_WALK" not in explicit_env_keys
    ):
        env["SGLANG_UNIFIED_RADIX_SINGLE_WALK"] = "1"
    if (
        bool(getattr(args, "mamba_fix_branching_double_miss", False))
        and "SGLANG_MAMBA_FIX_BRANCHING_DOUBLE_MISS" not in explicit_env_keys
    ):
        env["SGLANG_MAMBA_FIX_BRANCHING_DOUBLE_MISS"] = "1"


def _resolve_sparse_ckpt(args: argparse.Namespace) -> str:
    """Resolve effective sparse checkpoint path from `--sparse-ckpt` and `--env-kv` (last wins)."""
    ckpt = str(getattr(args, "sparse_ckpt", None) or "").strip()
    for kv in getattr(args, "env_kv", None) or []:
        s = str(kv)
        if "=" in s:
            k, v = s.split("=", 1)
            if k == "SGLANG_QWEN38_SPARSE_CKPT":
                ckpt = v.strip()
    return ckpt


def apply_sparse_cli_env(
    args: argparse.Namespace,
    env: dict[str, str],
    explicit_env_keys: set[str],
) -> None:
    """Apply clean `--sparse-{arch,ckpt,k,sink,local,dense-above-len}` CLI controls while letting `--env-kv` / `--extra-env` override."""
    sparse_arch = getattr(args, "sparse_arch", None)
    if sparse_arch is not None and str(sparse_arch).strip():
        arch_key = str(sparse_arch).strip()
        if arch_key not in SPARSE_ARCH_ENV:
            raise ValueError(
                f"Unsupported --sparse-arch={arch_key!r}; expected one of {sorted(SPARSE_ARCH_ENV)}"
            )
        for key, val in SPARSE_ARCH_ENV[arch_key].items():
            if key not in explicit_env_keys:
                env[key] = val

    sparse_ckpt = str(getattr(args, "sparse_ckpt", None) or "").strip()
    if sparse_ckpt and "SGLANG_QWEN38_SPARSE_CKPT" not in explicit_env_keys:
        env["SGLANG_QWEN38_SPARSE_CKPT"] = sparse_ckpt

    sparse_k = getattr(args, "sparse_k", None)
    if sparse_k is not None:
        k_val = int(sparse_k)
        if k_val <= 0:
            raise ValueError(f"--sparse-k must be a positive integer, got {sparse_k!r}")
        if "SGLANG_QWEN38_SPARSE_K" not in explicit_env_keys:
            env["SGLANG_QWEN38_SPARSE_K"] = str(k_val)

    sparse_sink = getattr(args, "sparse_sink", None)
    if sparse_sink is not None:
        sink_val = int(sparse_sink)
        if sink_val < 0:
            raise ValueError(f"--sparse-sink must be a non-negative integer, got {sparse_sink!r}")
        if "SGLANG_SPARSE_SINK_TOKENS" not in explicit_env_keys:
            env["SGLANG_SPARSE_SINK_TOKENS"] = str(sink_val)

    sparse_local = getattr(args, "sparse_local", None)
    if sparse_local is not None:
        local_val = int(sparse_local)
        if local_val < 0:
            raise ValueError(f"--sparse-local must be a non-negative integer, got {sparse_local!r}")
        if "SGLANG_SPARSE_LOCAL_WINDOW" not in explicit_env_keys:
            env["SGLANG_SPARSE_LOCAL_WINDOW"] = str(local_val)

    dal_val = validate_sparse_dense_above_len(getattr(args, "sparse_dense_above_len", None))
    if dal_val > 0 and "SGLANG_SPARSE_DENSE_ABOVE_LEN" not in explicit_env_keys:
        env["SGLANG_SPARSE_DENSE_ABOVE_LEN"] = str(dal_val)

    eff_k = int(env["SGLANG_QWEN38_SPARSE_K"]) if env.get("SGLANG_QWEN38_SPARSE_K") else None
    eff_sink = int(env["SGLANG_SPARSE_SINK_TOKENS"]) if env.get("SGLANG_SPARSE_SINK_TOKENS") is not None else None
    eff_local = int(env["SGLANG_SPARSE_LOCAL_WINDOW"]) if env.get("SGLANG_SPARSE_LOCAL_WINDOW") is not None else None
    validate_sparse_window_budget(
        eff_k,
        eff_sink,
        eff_local,
        sparse_arch=str(sparse_arch).strip() if sparse_arch else None,
        allow_window_starvation=(env.get("SGLANG_ALLOW_SPARSE_WINDOW_STARVATION") == "1"),
        emit_warning=True,
    )


def build_sparse_config_meta(args: argparse.Namespace) -> dict[str, object] | None:
    """Return structured sparse metadata dict when any `--sparse-*` CLI flag is provided."""
    tmp_env: dict[str, str] = {}
    apply_sparse_cli_env(args, tmp_env, set())
    if not tmp_env:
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
    meta["env"] = tmp_env
    return meta


def apply_breakable_prefill_cg_env(
    args: argparse.Namespace,
    env: dict[str, str],
    explicit_env_keys: set[str],
) -> None:
    """Apply breakable Prefill CUDA Graph and opt-in GDN/EAGLE PCG fix env toggles."""
    if bool(getattr(args, "breakable_prefill_cg", False)):
        for key in ("SGLANG_GDN_SHORT_EXTEND", "SGLANG_GDN_SHORT_EXTEND_V3"):
            if key not in explicit_env_keys:
                env[key] = "1"
    pcg_bs_raw = str(getattr(args, "breakable_pcg_bs", None) or "").strip()
    pcg_fix_flag = getattr(args, "enable_breakable_pcg_fix", None)
    want_pcg_fix = bool(pcg_fix_flag) if pcg_fix_flag is not None else bool(pcg_bs_raw)
    if want_pcg_fix and "SGLANG_FIX_BREAKABLE_PCG_GDN" not in explicit_env_keys:
        env["SGLANG_FIX_BREAKABLE_PCG_GDN"] = "1"


def build_server_env(
    args: argparse.Namespace,
    *,
    slot_gpus: str,
    croot: Path,
    hook_dir: Path,
    repo_dir: Path = REPO_DIR,
    nvme_root: Path = NVME_ROOT,
    base_env: dict[str, str] | None = None,
) -> tuple[dict[str, str], set[str]]:
    """Build SGLang server subprocess environment with V2 Speed Bundle, sparse CLI, native env flags, and `--env-kv` overrides."""
    apply_launcher_preset(args)
    env = _common.build_sglang_base_env(
        gpus=slot_gpus,
        croot=croot,
        hook_dir=hook_dir,
        repo_dir=repo_dir,
        nvme_root=nvme_root,
        base_env=base_env,
    )
    explicit_env_keys: set[str] = set()
    for kv in getattr(args, "env_kv", None) or []:
        if "=" in kv:
            k, v = kv.split("=", 1)
            env[k] = v
            explicit_env_keys.add(k)
    apply_v2_speed_bundle_env(args, env, explicit_env_keys)
    apply_sparse_cli_env(args, env, explicit_env_keys)
    apply_breakable_prefill_cg_env(args, env, explicit_env_keys)
    verify_hooks = bool(getattr(args, "verify_hooks", True))
    env["TB21_REPORT_HOOKS"] = "1" if verify_hooks and requested_hooks(env) else "0"
    return env, explicit_env_keys


def build_router_argv(
    args: argparse.Namespace,
    *,
    router_port: int,
    replica_ports: list[int],
    out_dir: Path,
    repo_dir: Path = REPO_DIR,
    model_path: str = MODEL_BF16,
) -> list[str]:
    """Build `local_sticky_openai_router.py` command line with optional passthrough & EDF priority flags."""
    apply_launcher_preset(args)
    rtr_argv = [
        VLLM_PY,
        "-u",
        str(repo_dir / "scripts" / "local_sticky_openai_router.py"),
        "--host",
        "127.0.0.1",
        "--port",
        str(router_port),
        "--backends",
        *[f"http://127.0.0.1:{p}" for p in replica_ports],
        "--backend-type",
        "sglang",
        "--history-think-mode",
        "field",
        "--routing-policy",
        "session_least_kv",
        "--tokenizer",
        model_path,
        "--served-name",
        SERVED_NAME,
        "--max-model-len",
        "262144",
        "--stats-out",
        str(out_dir / "router_stats.json"),
        "--calls-jsonl",
        str(out_dir / "router_calls.jsonl"),
    ]
    if bool(getattr(args, "enable_input_ids_passthrough", False)):
        rtr_argv.append("--enable-input-ids-passthrough")
    if bool(getattr(args, "enable_edf_priority", False)):
        rtr_argv.append("--enable-edf-priority")
    return rtr_argv


def build_arg_parser() -> argparse.ArgumentParser:
    ap = _LauncherArgumentParser()
    ap.add_argument("--verify-hooks", action=argparse.BooleanOptionalAction, default=True,
                    help="Verify requested hooks in every TP worker before Harbor (default on)")
    ap.add_argument("--allow-shared-host", action="store_true", help="Override Guardrail #7 load/affinity gate")
    ap.add_argument("--fail-fast-load", type=float, metavar="LOAD",
                    help="Abort immediately at this 1-minute host load (e.g. 120)")
    ap.add_argument("--require-parity-receipt", type=Path, metavar="JSON",
                    help="Require a passing --require-greedy candidate replay from the serving checkout's HEAD")
    ap.add_argument("--slot", type=int, choices=[0, 1], default=1, help="GPU slot: 0 (GPUs 0-3) or 1 (GPUs 4-7)")
    ap.add_argument(
        "--model-path",
        type=str,
        default=None,
        help="Model directory path (default MODEL_FP8 under --preset v2_clean_tb21, MODEL_BF16 otherwise; explicit flag always overrides)",
    )
    ap.add_argument("--split-harbor-cpus", action="store_true", help="Split Harbor driver CPUs cleanly between Slot 0 and Slot 1")
    ap.add_argument(
        "--slot-cpu-cores",
        type=int,
        default=0,
        help="Physical CPU cores pinned to this slot's SGLang + router on its local NUMA node (0 = auto: min(16, max(8, numa_phys_cores // 4)))",
    )
    ap.add_argument(
        "--container-max-threads",
        type=int,
        default=0,
        help="Optional explicit per-container OMP/BLAS/Rayon/Go thread cap forwarded to Harbor containers (0 = auto-size from concurrency & pinned Harbor CPU slice)",
    )
    ap.add_argument("--arm-name", required=True, help="Milestone arm name, e.g. sglang_m1_official_mtp3_x2")
    ap.add_argument(
        "--preset",
        choices=sorted(LAUNCHER_PRESETS.keys()),
        default=None,
        help=(
            "Optional convenience preset (e.g. 'v2_clean_tb21' enables --v2-speed-bundle [MTP FP8 layer_only + PR #12 syncfree track indices], "
            "--dense-cg-ladder, --force-stream-interval 100000, --mamba-skip-decode-lock, "
            "--unified-radix-syncfree-evict, --unified-radix-single-walk, --mamba-fix-branching-double-miss, "
            "--mamba-full-memory-ratio 0.30, --mamba-max-states-per-path 1, --tokenizer-worker-num 2, --page-size 64, "
            "--max-concurrent-cpu-heavy 6, --enable-priority-scheduling, --enable-input-ids-passthrough, "
            "and --enable-edf-priority while respecting any explicit override)"
        ),
    )
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--concurrency", type=int, default=28)
    ap.add_argument(
        "--repeat-schedule",
        choices=["straggler_interleaved", "interleaved", "grouped"],
        default="straggler_interleaved",
        help="Repeat expansion policy forwarded to tb21_x5_driver.py (default: straggler_interleaved)",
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
        default=None,
        help=(
            "Queue-level cap on CPU-heavy compile/QEMU tasks per concurrency-wide launch window "
            "forwarded to tb21_x5_driver.py (default 0 = off, 6 under --preset v2_clean_tb21 single-slot, "
            "or 4 per slot when --split-harbor-cpus is active; explicit flag always overrides)"
        ),
    )
    ap.add_argument(
        "--cpu-heavy-tasks",
        nargs="+",
        default=None,
        help="Optional override list of task names staggered by --max-concurrent-cpu-heavy (forwarded to tb21_x5_driver.py)",
    )
    ap.add_argument(
        "--task-names",
        nargs="+",
        default=None,
        help="Optional subset of TB2.1 task names to run for fast high-signal iteration (forwarded to tb21_x5_driver.py)",
    )
    ap.add_argument("--max-input-tokens", type=int, default=236000, help="Terminus-2 max_input_tokens budget (default 236000)")
    ap.add_argument("--timeout-mult", type=float, default=2.5)
    ap.add_argument("--timeout-floor-sec", type=float, default=2400.0)
    ap.add_argument("--timeout-cap-sec", type=float, default=4500.0)
    ap.add_argument(
        "--verifier-timeout-cap-sec",
        type=float,
        default=0.0,
        help="Optional cap on per-task [verifier] timeout_sec in seconds (0 = warn only when >1800s)",
    )
    ap.add_argument(
        "--task-order-file",
        type=str,
        default=None,
        help="Optional static task order JSON file (overrides --task-order-profile; pass 'dynamic' to use live empirical durations)",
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
    ap.add_argument("--chunk-size", type=int, default=32768)
    ap.add_argument(
        "--max-prefill-tokens",
        type=int,
        default=32768,
        help="SGLang --max-prefill-tokens passed explicitly to prevent drift (default 32768)",
    )
    ap.add_argument(
        "--enforce-disable-flashinfer-allreduce-fusion",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Explicitly pass SGLang --enforce-disable-flashinfer-allreduce-fusion anti-drift guardrail (default on)",
    )
    ap.add_argument(
        "--tokenizer-worker-num",
        type=int,
        default=None,
        help=(
            "SGLang --tokenizer-worker-num (passed when > 0; default 8, or 2 under --preset v2_clean_tb21 / "
            "--enable-input-ids-passthrough to reclaim +4.0 GiB TP0 VRAM; explicit flag always overrides)"
        ),
    )
    ap.add_argument(
        "--detokenizer-worker-num",
        type=int,
        default=0,
        help="SGLang --detokenizer-worker-num (passed when > 0; default 0 = omit and use SGLang default)",
    )
    ap.add_argument(
        "--page-size",
        type=int,
        default=None,
        help=(
            "SGLang KV cache --page-size (passed when > 0; default 0 = omit, or 64 under "
            "--preset v2_clean_tb21 / --sparse-arch d32_s3 so C2F_TOPK=1 and D32_P64 stay active; "
            "explicit flag always overrides, e.g. --page-size 1 or --page-size 0 to omit)"
        ),
    )
    ap.add_argument(
        "--max-running-requests",
        type=int,
        default=36,
        help="SGLang --max-running-requests (passed when > 0; default 36 to avoid bs>=41 decode cliff)",
    )
    ap.add_argument(
        "--mem-frac",
        type=float,
        default=0.80,
        help="SGLang --mem-fraction-static (default 0.80 -> safe headroom for static FP8 ik_pool at ~4.75M KV tokens with mamba-ratio=0.25)",
    )
    ap.add_argument(
        "--mamba-ratio",
        "--mamba-full-memory-ratio",
        dest="mamba_ratio",
        type=float,
        default=None,
        help="SGLang --mamba-full-memory-ratio (default 0.25, or 0.30 under --preset v2_clean_tb21; < 0.25 triggers eviction-storm guardrail warning)",
    )
    ap.add_argument(
        "--mamba-max-states-per-path",
        type=int,
        default=None,
        help=(
            "SGLang UnifiedRadixCache --mamba-max-states-per-path (passed when > 0; default -1 baseline, "
            "or 1 under --preset v2_clean_tb21 for 54x Mamba eviction reduction; explicit flag always overrides)"
        ),
    )
    ap.add_argument(
        "--dense-cg-ladder",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Opt-in: emit dense decode --cuda-graph-bs ladder (1..8,10..16,20..64 clipped to <= --max-running-requests) "
            "to close bs=3,5,6,7 and 32->40 padding holes (explicit --cuda-graph-bs always wins; default off)"
        ),
    )
    ap.add_argument(
        "--cuda-graph-bs",
        type=str,
        default=None,
        help="Explicit space/comma-separated decode batch sizes for SGLang --cuda-graph-bs (always overrides --dense-cg-ladder)",
    )
    ap.add_argument(
        "--v2-speed-bundle",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Opt-in: set verified Wave 5/6 V2 Speed Bundle server env vars "
            "(20-warp FP8 norm, MTP FP8 draft layer_only, GDN fast BA, Track-Fold V2, GDN verify v7, PR #12 syncfree track indices; "
            "explicitly disables Native FA3 GQA and GDN short-extend unless opted in; default off)"
        ),
    )
    ap.add_argument(
        "--mtp-fp8-draft",
        choices=["off", "all", "layer_only", "lm_head_only"],
        default=None,
        help="Override SGLANG_FASTPATH_MTP_FP8_DRAFT mode ('off', 'all', 'layer_only', 'lm_head_only'; defaults to 'layer_only' under --v2-speed-bundle)",
    )
    ap.add_argument(
        "--enable-gdn-short-extend",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Opt-in: set SGLANG_GDN_SHORT_EXTEND=1 and SGLANG_GDN_SHORT_EXTEND_V3=1 (overrides --v2-speed-bundle's explicit 0; default off)",
    )
    ap.add_argument(
        "--force-stream-interval",
        type=int,
        default=None,
        help="When > 0, set SGLANG_FORCE_STREAM_INTERVAL=<N> (e.g. 100000; default 0 = unset)",
    )
    ap.add_argument(
        "--mamba-skip-decode-lock",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Opt-in: set SGLANG_OPT_MAMBA_SKIP_DECODE_LOCK=1 (default off)",
    )
    ap.add_argument(
        "--unified-radix-syncfree-evict",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Opt-in: set SGLANG_UNIFIED_RADIX_SYNCFREE_EVICT=1 (PR #7 sync-free UnifiedRadixCache eviction; enabled under --preset v2_clean_tb21, default off)",
    )
    ap.add_argument(
        "--unified-radix-single-walk",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Opt-in: set SGLANG_UNIFIED_RADIX_SINGLE_WALK=1 (PR #7 single-walk UnifiedRadixCache cache_unfinished_req; enabled under --preset v2_clean_tb21, default off)",
    )
    ap.add_argument(
        "--mamba-fix-branching-double-miss",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Opt-in: set SGLANG_MAMBA_FIX_BRANCHING_DOUBLE_MISS=1 (PR #11 fix for mamba_branching_seqlen "
            "double-miss on recompute prefill; enabled under --preset v2_clean_tb21, default off)"
        ),
    )
    ap.add_argument(
        "--mamba-syncfree-track-indices",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Override SGLANG_MAMBA_SYNCFREE_TRACK_INDICES (PR #12 sync-free Mamba/GDN EXTEND track-index construction; "
            "enabled via V2_FASTPATH_BUNDLE_ENV under --v2-speed-bundle / --preset v2_clean_tb21; pass --no-mamba-syncfree-track-indices to disable)"
        ),
    )
    ap.add_argument(
        "--enable-priority-scheduling",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Opt-in: pass SGLang --enable-priority-scheduling --schedule-low-priority-values-first "
            "--disable-priority-preemption (default off)"
        ),
    )
    ap.add_argument(
        "--enable-input-ids-passthrough",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Opt-in: forward --enable-input-ids-passthrough to local_sticky_openai_router.py (default off)",
    )
    ap.add_argument(
        "--enable-edf-priority",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Opt-in: forward --enable-edf-priority to local_sticky_openai_router.py (default off)",
    )
    ap.add_argument(
        "--sparse-ckpt",
        type=str,
        default=None,
        help="Optional sparse indexer checkpoint path (sets SGLANG_QWEN38_SPARSE_CKPT and selects FA3 unless overridden)",
    )
    ap.add_argument(
        "--sparse-arch",
        choices=sorted(SPARSE_ARCH_ENV.keys()),
        default=None,
        help=(
            "Optional sparse architecture env profile: 'd32_s3' (D32 FP8 WGMMA_V3 + C2F TopK + fused adapter + s3_ar shift=3) "
            "or 'd128_s1' (L4 D128 FP8 + s1_ar shift=1); explicit --env-kv always overrides"
        ),
    )
    ap.add_argument(
        "--sparse-k",
        type=int,
        default=None,
        help="Optional sparse Top-K token budget (sets SGLANG_QWEN38_SPARSE_K, e.g. 2048 or 3072)",
    )
    ap.add_argument(
        "--sparse-sink",
        type=int,
        default=None,
        help="Optional sparse attention sink token count (sets SGLANG_SPARSE_SINK_TOKENS, e.g. 1024)",
    )
    ap.add_argument(
        "--sparse-local",
        type=int,
        default=None,
        help="Optional sparse attention local window size (sets SGLANG_SPARSE_LOCAL_WINDOW, e.g. 512)",
    )
    ap.add_argument(
        "--sparse-dense-above-len",
        type=int,
        default=0,
        help=(
            "Optional sequence-length threshold above which sparse decode falls back to dense attention "
            "(sets SGLANG_SPARSE_DENSE_ABOVE_LEN=<N> when > 0, e.g. 180000; default 0 = disabled)"
        ),
    )
    ap.add_argument("--attn-backend", default="flashinfer")
    ap.add_argument("--dp-size", type=int, default=1, help="Number of independent SGLang replicas across the 4-GPU slot")
    ap.add_argument("--tp-size", type=int, default=4, help="Tensor-parallel size per replica (dp_size * tp_size must equal 4)")
    ap.add_argument("--no-replayssm-spec", action="store_true")
    ap.add_argument(
        "--breakable-prefill-cg",
        action="store_true",
        default=False,
        help=(
            "Opt-in: enable SGLang native breakable Prefill CUDA Graph capture/replay "
            "(omits --disable-prefill-cuda-graph, passes --cuda-graph-bs-prefill from --prefill-cg-bs, "
            "and keeps SGLANG_GDN_SHORT_EXTEND=1 and SGLANG_GDN_SHORT_EXTEND_V3=1 unless explicitly overridden)"
        ),
    )
    ap.add_argument(
        "--prefill-cg-bs",
        type=str,
        default=DEFAULT_PREFILL_CG_BS,
        help=f"Space/comma-separated token buckets for --cuda-graph-bs-prefill when --breakable-prefill-cg is set (default: '{DEFAULT_PREFILL_CG_BS}')",
    )
    ap.add_argument(
        "--enable-breakable-pcg-fix",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Opt-in: set SGLANG_FIX_BREAKABLE_PCG_GDN=1 to install the breakable-PCG GDN/EAGLE fix "
            "(auto-enabled when --breakable-pcg-bs is non-empty unless --no-enable-breakable-pcg-fix is passed; default off)"
        ),
    )
    ap.add_argument(
        "--breakable-pcg-bs",
        type=str,
        default="",
        help=(
            "Opt-in space/comma-separated token buckets for breakable Prefill CUDA Graph "
            "(e.g. '64 128 256 512 1024 2048 4096'; default empty/disabled). When non-empty, removes "
            "--disable-prefill-cuda-graph, passes --cuda-graph-bs-prefill, strips >4096 buckets unless "
            "--allow-pcg-8192 is passed, and sets SGLANG_FIX_BREAKABLE_PCG_GDN=1"
        ),
    )
    ap.add_argument(
        "--allow-pcg-8192",
        action="store_true",
        default=False,
        help="Override the >4096/8192 breakable-PCG regression guard (+15.6%% latency, +4.24GB VRAM)",
    )
    ap.add_argument(
        "--auto-abort-on-fatal",
        action="store_true",
        default=False,
        help="Opt-in bounded circuit breaker: abort run if a fatal patrol alert persists for --fatal-grace-samples",
    )
    ap.add_argument(
        "--fatal-alerts",
        type=str,
        default=DEFAULT_FATAL_ALERTS,
        help=f"Comma-separated fatal patrol alert keys (default: {DEFAULT_FATAL_ALERTS})",
    )
    ap.add_argument(
        "--fatal-grace-samples",
        type=int,
        default=2,
        help="Consecutive 30s samples a fatal alert must stay active before auto-abort triggers (default 2)",
    )
    ap.add_argument(
        "--sglang-extra-arg",
        "--extra-sglang-arg",
        dest="sglang_extra_arg",
        action="append",
        default=[],
        help="Repeatable extra CLI flag passed to sglang.launch_server",
    )
    ap.add_argument(
        "--env-kv",
        "--extra-env",
        dest="env_kv",
        action="append",
        default=[],
        help="Repeatable KEY=VALUE env var for SGLang server (e.g. SPARSE_K=4096)",
    )
    ap.add_argument(
        "--resume-filter-error-type",
        action="append",
        default=[],
        help="Resume existing Harbor job on NVMe filtering only these error types (e.g. InternalServerError)",
    )
    return ap


def build_sglang_argv(args: argparse.Namespace, *, tp_size: int) -> list[str]:
    apply_launcher_preset(args)
    extra_args = list(getattr(args, "sglang_extra_arg", None) or [])
    validate_mamba_full_memory_ratio(float(args.mamba_ratio), extra_args=extra_args, emit_warning=True)
    page_size = validate_page_size(getattr(args, "page_size", None))

    has_sparse_ckpt = bool(_resolve_sparse_ckpt(args))
    attn_backend = "fa3" if (has_sparse_ckpt and str(args.attn_backend) == "flashinfer") else str(args.attn_backend)
    max_prefill_tokens = int(getattr(args, "max_prefill_tokens", None) or args.chunk_size)
    argv = [
        SGLANG_PY,
        "-m",
        "sglang.launch_server",
        "--trust-remote-code",
        "--model-path",
        str(getattr(args, "model_path", None) or MODEL_BF16),
        "--served-model-name",
        SERVED_NAME,
        "--dtype",
        "bfloat16",
        "--kv-cache-dtype",
        "bf16",
        "--tp-size",
        str(tp_size),
        "--attention-backend",
        attn_backend,
        "--mm-feature-transport",
        "cpu",
        "--chunked-prefill-size",
        str(args.chunk_size),
    ]
    if page_size > 0 and not _has_cli_flag(extra_args, "--page-size"):
        argv.extend(["--page-size", str(page_size)])
    if not _has_cli_flag(extra_args, "--max-prefill-tokens"):
        argv.extend(["--max-prefill-tokens", str(max_prefill_tokens)])
    argv.extend(
        [
            "--context-length",
            "262144",
            "--mamba-radix-cache-strategy",
            "extra_buffer",
            "--mamba-ssm-dtype",
            "float32",
            "--mamba-full-memory-ratio",
            str(args.mamba_ratio),
        ]
    )
    if bool(getattr(args, "enforce_disable_flashinfer_allreduce_fusion", True)) and not _has_cli_flag(
        extra_args,
        "--enforce-disable-flashinfer-allreduce-fusion",
        "--enable-flashinfer-allreduce-fusion",
    ):
        argv.append("--enforce-disable-flashinfer-allreduce-fusion")
    if int(args.max_running_requests) > 0:
        argv.extend(["--max-running-requests", str(int(args.max_running_requests))])
    if int(args.tokenizer_worker_num) > 0 and not _has_cli_flag(extra_args, "--tokenizer-worker-num"):
        argv.extend(["--tokenizer-worker-num", str(int(args.tokenizer_worker_num))])
    detok_workers = int(getattr(args, "detokenizer_worker_num", 0) or 0)
    if detok_workers > 0 and not _has_cli_flag(extra_args, "--detokenizer-worker-num"):
        argv.extend(["--detokenizer-worker-num", str(detok_workers)])
    argv.extend(
        [
            "--watchdog-timeout",
            "600",
            "--reasoning-parser",
            "qwen3",
            "--tool-call-parser",
            "qwen3_coder",
            "--enable-metrics",
            "--enable-cache-report",
            "--mem-fraction-static",
            str(args.mem_frac),
            "--speculative-algorithm",
            "EAGLE",
            "--speculative-num-steps",
            "3",
            "--speculative-eagle-topk",
            "1",
            "--speculative-num-draft-tokens",
            "4",
            "--host",
            "127.0.0.1",
        ]
    )
    if not args.no_replayssm_spec:
        argv.append("--enable-linear-replayssm-spec")
    if bool(getattr(args, "enable_priority_scheduling", False)):
        for pflag in (
            "--enable-priority-scheduling",
            "--schedule-low-priority-values-first",
            "--disable-priority-preemption",
        ):
            if not _has_cli_flag(extra_args, pflag):
                argv.append(pflag)
    if not _has_cli_flag(extra_args, "--cuda-graph-bs", "--cuda-graph-bs-decode"):
        explicit_cg_bs = getattr(args, "cuda_graph_bs", None)
        if explicit_cg_bs is not None and str(explicit_cg_bs).strip():
            argv.extend(
                [
                    "--cuda-graph-bs",
                    *_parse_positive_int_list(explicit_cg_bs, flag="--cuda-graph-bs"),
                ]
            )
        elif bool(getattr(args, "dense_cg_ladder", False)):
            argv.extend(["--cuda-graph-bs", *build_dense_cg_bs_list(args.max_running_requests)])
    mamba_max_states = int(getattr(args, "mamba_max_states_per_path", -1) or -1)
    if mamba_max_states > 0 and not _has_cli_flag(extra_args, "--mamba-max-states-per-path"):
        argv.extend(["--mamba-max-states-per-path", str(mamba_max_states)])
    breakable_pcg_bs_raw = str(getattr(args, "breakable_pcg_bs", None) or "").strip()
    breakable_prefill_cg = bool(getattr(args, "breakable_prefill_cg", False))
    if breakable_pcg_bs_raw:
        extra_args = [a for a in extra_args if str(a) != "--disable-prefill-cuda-graph"]
        prefill_cg_buckets, _ = _common.validate_breakable_pcg_bs(
            breakable_pcg_bs_raw,
            allow_pcg_8192=bool(getattr(args, "allow_pcg_8192", False)),
            emit_warning=True,
        )
        if not _has_cli_flag(extra_args, "--cuda-graph-bs-prefill"):
            argv.extend(["--cuda-graph-bs-prefill", *prefill_cg_buckets])
    else:
        has_explicit_prefill_cg = _has_cli_flag(extra_args, "--cuda-graph-bs-prefill")
        has_explicit_disable_prefill_cg = "--disable-prefill-cuda-graph" in extra_args
        if breakable_prefill_cg:
            if not has_explicit_prefill_cg and not has_explicit_disable_prefill_cg:
                prefill_cg_buckets = _parse_prefill_cg_bs(
                    getattr(args, "prefill_cg_bs", DEFAULT_PREFILL_CG_BS)
                )
                argv.extend(["--cuda-graph-bs-prefill", *prefill_cg_buckets])
        elif has_sparse_ckpt and not has_explicit_prefill_cg and not has_explicit_disable_prefill_cg:
            extra_args.append("--disable-prefill-cuda-graph")
    if extra_args:
        argv.extend(extra_args)
    return argv


def main() -> None:
    _raise_nofile(65536)
    ap = build_arg_parser()
    args = ap.parse_args()

    _scripts_dir = str(Path(__file__).resolve().parent)
    if _scripts_dir not in sys.path:
        sys.path.insert(0, _scripts_dir)

    if args.fail_fast_load is not None and not (0 < args.fail_fast_load < math.inf):
        ap.error("--fail-fast-load must be finite and positive")
    if args.require_parity_receipt:
        verify_parity_receipt(args.require_parity_receipt, REPO_DIR)

    mamba_ratio_warnings = validate_mamba_full_memory_ratio(
        float(args.mamba_ratio),
        extra_args=list(args.sglang_extra_arg or []),
        emit_warning=False,
    )
    for wmsg in mamba_ratio_warnings:
        print(f"[GUARDRAIL WARN] {wmsg}", file=sys.stderr, flush=True)

    def guard_host():
        pass

    slot = int(args.slot)
    scfg = SLOT_CONFIGS[slot]
    slot_gpus = str(scfg["gpus"])
    router_port = int(scfg["router_port"])
    backend_port = int(scfg["backend_port"])
    tag = f"slot{slot}_tb21_x2"

    def _log_sig(signum, _frame):
        print(
            f"[{tag}:{args.arm_name}] RECEIVED SIGNAL {signum} at "
            f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} (pid={os.getpid()}, ppid={os.getppid()})",
            flush=True,
        )
        raise SystemExit(128 + signum)

    for _sig in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT):
        signal.signal(_sig, _log_sig)

    persist_out_dir = PERSIST_E2E_ROOT / "slot1_tb21_x2" / args.arm_name
    out_dir = NVME_ROOT / f"slot{slot}_tb21_x2" / args.arm_name
    out_dir.mkdir(parents=True, exist_ok=True)
    live_status_path = out_dir / "live_status.json"
    final_summary_path = out_dir / "final_summary.json"
    if (persist_out_dir / "final_summary.json").exists() or final_summary_path.exists():
        print(f"[{tag}] final_summary.json already exists for {args.arm_name}; refusing to overwrite!", flush=True)
        return

    def _mirror_to_persist(files: list[str]) -> None:
        import shutil as _shutil
        try:
            persist_out_dir.mkdir(parents=True, exist_ok=True)
            for fn in files:
                src = out_dir / fn
                if src.exists():
                    if fn == "live_status.json":
                        atomic_json(persist_out_dir / fn, json.loads(src.read_text()))
                    else:
                        _shutil.copy2(src, persist_out_dir / fn)
        except OSError as _e:
            print(f"[{tag}:{args.arm_name}] WARN: NFS mirror skipped ({_e})", flush=True)

    guard_host()
    croot = NVME_ROOT / "runtime_cache" / f"sglang_slot{slot}_tb21_tp4"
    for sub in ("home", "xdg", "flashinfer", "triton", "inductor", "deepgemm"):
        (croot / sub).mkdir(parents=True, exist_ok=True)
    seed_croot = NVME_ROOT / "runtime_cache" / "sglang_bf16_dp2tp4_dspark_rep0"

    hook_dir = ensure_sitecustomize(out_dir / "boot_hooks")
    slot_cpu_cores_req = int(args.slot_cpu_cores) if int(args.slot_cpu_cores) > 0 else None
    slot_cpus = (
        compute_slot_cpus(slot, slot_cpu_cores=slot_cpu_cores_req)
        if slot_cpu_cores_req is not None
        else compute_slot_cpus(slot)
    )
    slot_cpus_spec = _format_cpulist(slot_cpus)
    print(
        f"[{tag}:{args.arm_name}] Allocated slot{slot} CPUs: {slot_cpus_spec} "
        f"({len(slot_cpus) if slot_cpus else 'unpinned'} logical CPUs, "
        f"--slot-cpu-cores={args.slot_cpu_cores})",
        flush=True,
    )
    slot_preexec = (lambda: os.sched_setaffinity(0, slot_cpus)) if slot_cpus else None
    env, explicit_env_keys = build_server_env(
        args,
        slot_gpus=slot_gpus,
        croot=croot,
        hook_dir=hook_dir,
    )
    dp_size = int(args.dp_size)
    tp_size = int(args.tp_size)
    gpu_list = [g.strip() for g in slot_gpus.split(",") if g.strip()]
    if dp_size * tp_size != len(gpu_list):
        raise ValueError(f"dp_size({dp_size}) * tp_size({tp_size}) != len(slot_gpus)({len(gpu_list)})")

    model_path = str(getattr(args, "model_path", None) or MODEL_BF16)
    if not Path(model_path).exists():
        raise FileNotFoundError(
            f"[{tag}:{args.arm_name}] --model-path does not exist on this host: {model_path!r} "
            f"(canonical FP8 champion: {MODEL_FP8}). Verify NVMe staging before launching SGLang."
        )

    base_sgl_argv = build_sglang_argv(args, tp_size=tp_size)
    breakable_pcg_bs_raw = str(getattr(args, "breakable_pcg_bs", None) or "").strip()
    if breakable_pcg_bs_raw:
        prefill_cg_bs_meta, _ = _common.validate_breakable_pcg_bs(
            breakable_pcg_bs_raw,
            allow_pcg_8192=bool(getattr(args, "allow_pcg_8192", False)),
            emit_warning=False,
        )
    elif bool(args.breakable_prefill_cg):
        prefill_cg_bs_meta = _parse_prefill_cg_bs(args.prefill_cg_bs)
    else:
        prefill_cg_bs_meta = None
    sparse_config_meta = build_sparse_config_meta(args)
    enable_breakable_pcg_fix_eff = env.get("SGLANG_FIX_BREAKABLE_PCG_GDN") == "1"
    sglang_config_meta = {
        "preset": args.preset,
        "dp_size": dp_size,
        "tp_size": tp_size,
        "chunk_size": int(args.chunk_size),
        "max_prefill_tokens": int(args.max_prefill_tokens),
        "enforce_disable_flashinfer_allreduce_fusion": bool(args.enforce_disable_flashinfer_allreduce_fusion),
        "tokenizer_worker_num": int(args.tokenizer_worker_num),
        "detokenizer_worker_num": int(args.detokenizer_worker_num),
        "page_size": validate_page_size(args.page_size),
        "max_running_requests": int(args.max_running_requests),
        "dense_cg_ladder": bool(args.dense_cg_ladder),
        "cuda_graph_bs": args.cuda_graph_bs,
        "v2_speed_bundle": bool(args.v2_speed_bundle),
        "mtp_fp8_draft": args.mtp_fp8_draft,
        "enable_gdn_short_extend": bool(args.enable_gdn_short_extend),
        "force_stream_interval": int(args.force_stream_interval),
        "mamba_skip_decode_lock": bool(args.mamba_skip_decode_lock),
        "unified_radix_syncfree_evict": bool(args.unified_radix_syncfree_evict),
        "unified_radix_single_walk": bool(args.unified_radix_single_walk),
        "mamba_fix_branching_double_miss": bool(args.mamba_fix_branching_double_miss),
        "mamba_syncfree_track_indices": env.get("SGLANG_MAMBA_SYNCFREE_TRACK_INDICES") == "1",
        "enable_priority_scheduling": bool(args.enable_priority_scheduling),
        "enable_input_ids_passthrough": bool(args.enable_input_ids_passthrough),
        "enable_edf_priority": bool(args.enable_edf_priority),
        "slot_cpu_cores": int(args.slot_cpu_cores),
        "slot_cpus_spec": slot_cpus_spec,
        "container_max_threads": int(args.container_max_threads),
        "max_concurrent_cpu_heavy": int(args.max_concurrent_cpu_heavy),
        "mem_frac": float(args.mem_frac),
        "mamba_ratio": float(args.mamba_ratio),
        "mamba_max_states_per_path": int(args.mamba_max_states_per_path),
        "mamba_ratio_warnings": mamba_ratio_warnings,
        "attn_backend": args.attn_backend,
        "sparse_dense_above_len": validate_sparse_dense_above_len(args.sparse_dense_above_len),
        "sparse_config": sparse_config_meta,
        "breakable_prefill_cg": bool(args.breakable_prefill_cg),
        "breakable_pcg_bs": breakable_pcg_bs_raw or None,
        "enable_breakable_pcg_fix": enable_breakable_pcg_fix_eff,
        "prefill_cg_bs": prefill_cg_bs_meta,
        "verify_hooks": args.verify_hooks,
        "allow_shared_host": args.allow_shared_host,
        "fail_fast_load": args.fail_fast_load,
        "parity_receipt": str(args.require_parity_receipt) if args.require_parity_receipt else None,
    }
    fatal_alert_set = parse_fatal_alerts(args.fatal_alerts)

    replica_ports = [backend_port + r for r in range(dp_size)]
    leaders: list[subprocess.Popen] = []
    drv_proc = None
    stop_errors = []
    run_id = uuid4().hex

    def write_live_status(status):
        atomic_json(live_status_path, {**status, "run_id": run_id, "teardown_required": True,
                                       "teardown_state": "pending"})

    nvme_jobs_slot = NVME_ROOT / f"tb21-jobs-slot{slot}"
    job_dir = nvme_jobs_slot / f"tb21_k{args.repeats}_{args.arm_name}"
    t_boot = time.time()
    write_live_status(
        {
            "arm": args.arm_name,
            "preset": args.preset,
            "slot": slot,
            "phase": "booting_sglang",
            "gpus": slot_gpus,
            "dp_size": dp_size,
            "tp_size": tp_size,
            "concurrency": args.concurrency,
            "tokenizer_worker_num": int(args.tokenizer_worker_num),
            "detokenizer_worker_num": int(args.detokenizer_worker_num),
            "page_size": validate_page_size(args.page_size),
            "max_running_requests": int(args.max_running_requests),
            "mamba_ratio": float(args.mamba_ratio),
            "mamba_max_states_per_path": int(args.mamba_max_states_per_path),
            "v2_speed_bundle": bool(args.v2_speed_bundle),
            "dense_cg_ladder": bool(args.dense_cg_ladder),
            "unified_radix_syncfree_evict": bool(args.unified_radix_syncfree_evict),
            "unified_radix_single_walk": bool(args.unified_radix_single_walk),
            "mamba_fix_branching_double_miss": bool(args.mamba_fix_branching_double_miss),
            "mamba_syncfree_track_indices": env.get("SGLANG_MAMBA_SYNCFREE_TRACK_INDICES") == "1",
            "enable_priority_scheduling": bool(args.enable_priority_scheduling),
            "enable_input_ids_passthrough": bool(args.enable_input_ids_passthrough),
            "enable_edf_priority": bool(args.enable_edf_priority),
            "sparse_dense_above_len": validate_sparse_dense_above_len(args.sparse_dense_above_len),
            "sparse_config": sparse_config_meta,
            "breakable_prefill_cg": bool(args.breakable_prefill_cg),
            "breakable_pcg_bs": breakable_pcg_bs_raw or None,
            "enable_breakable_pcg_fix": enable_breakable_pcg_fix_eff,
            "prefill_cg_bs": prefill_cg_bs_meta,
            "auto_abort_on_fatal": bool(args.auto_abort_on_fatal),
            "fatal_alerts": sorted(fatal_alert_set),
            "fatal_grace_samples": int(args.fatal_grace_samples),
            "slot_cpu_cores": int(args.slot_cpu_cores),
            "slot_cpus_spec": slot_cpus_spec,
            "slot_cpus": sorted(slot_cpus) if slot_cpus else None,
            "container_max_threads": int(args.container_max_threads),
            "max_concurrent_cpu_heavy": int(args.max_concurrent_cpu_heavy),
            "sglang_argv": base_sgl_argv + ["--port", str(backend_port)],
            "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        },
    )

    _mirror_to_persist(["live_status.json"])
    try:
        sgl_procs: list[tuple[int, int, Path, dict[str, str], subprocess.Popen]] = []
        for r in range(dp_size):
            r_gpus = ",".join(gpu_list[r * tp_size : (r + 1) * tp_size])
            r_port = replica_ports[r]
            r_env = env.copy()
            r_env["CUDA_VISIBLE_DEVICES"] = r_gpus
            dp_cache_env = prepare_dp_cache_env(croot, r, seed_croot=seed_croot)
            for ck, cv in dp_cache_env.items():
                if ck not in explicit_env_keys:
                    r_env[ck] = cv
            if r_env.get("SGLANG_QWEN38_SPARSE_CKPT") and not r_env.get("SGLANG_QWEN38_SPARSE_STATS_DIR"):
                sdir = (out_dir / "sparse_stats") if dp_size == 1 else (out_dir / "sparse_stats" / f"dp{r}")
                sdir.mkdir(parents=True, exist_ok=True)
                r_env["SGLANG_QWEN38_SPARSE_STATS_DIR"] = str(sdir)
            if not r_env.get("SGLANG_QWEN38_STEP_LOG"):
                step_log_fn = f"step_timing_slot{slot}.jsonl" if dp_size == 1 else f"step_timing_slot{slot}_dp{r}.jsonl"
                r_env["SGLANG_QWEN38_STEP_LOG"] = str(out_dir / step_log_fn)
            r_log_path = out_dir / (f"sglang_slot{slot}.log" if dp_size == 1 else f"sglang_slot{slot}_dp{r}.log")
            r_log = r_log_path.open("w")
            r_argv = base_sgl_argv + ["--port", str(r_port)]
            proc = subprocess.Popen(
                r_argv,
                env=r_env,
                stdin=subprocess.DEVNULL,
                stdout=r_log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                preexec_fn=slot_preexec,
                cwd=str(NVME_ROOT),
            )
            leaders.append(proc)
            sgl_procs.append((r, r_port, r_log_path, r_env, proc))

        rtr_log = (out_dir / f"router_slot{slot}.log").open("w")
        rtr_argv = build_router_argv(
            args,
            router_port=router_port,
            replica_ports=replica_ports,
            out_dir=out_dir,
            model_path=model_path,
        )
        rtr_env = os.environ.copy()
        rtr_env.update(
            OMP_NUM_THREADS="2",
            OPENBLAS_NUM_THREADS="2",
            MKL_NUM_THREADS="2",
            RAYON_NUM_THREADS="2",
            TOKENIZERS_PARALLELISM="false",
            HOME=str(croot / "home"),
            XDG_CACHE_HOME=str(croot / "xdg"),
            PYTHONPATH=str(REPO_DIR),
        )
        for hk in ROUTER_STRIP_ENV_KEYS:
            rtr_env.pop(hk, None)
        rtr_proc = subprocess.Popen(
            rtr_argv,
            env=rtr_env,
            stdin=subprocess.DEVNULL,
            stdout=rtr_log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            preexec_fn=slot_preexec,
            cwd=str(NVME_ROOT),
        )
        leaders.append(rtr_proc)

        print(
            f"[{tag}:{args.arm_name}] Waiting for SGLang DP={dp_size}xTP={tp_size} on GPUs {slot_gpus} "
            f"(ports={replica_ports})...",
            flush=True,
        )
        deadline = time.time() + 900
        ready = False
        while time.time() < deadline:
            for r, r_port, r_lp, _re, proc in sgl_procs:
                if (rc := child_exit_code(proc)) is not None:
                    raise RuntimeError(f"SGLang Slot {slot} dp{r} (port={r_port}) exited early with rc={rc}")
                if (crash_sig := detect_sglang_worker_crash(r_lp)) is not None:
                    raise RuntimeError(
                        f"SGLang Slot {slot} dp{r} (port={r_port}) TP worker crashed during boot: "
                        f"{crash_sig} (see {r_lp})"
                    )
            if (rc := child_exit_code(rtr_proc)) is not None:
                raise RuntimeError(f"Router Slot {slot} exited early with rc={rc}")
            try:
                all_ok = True
                for _r, r_port, _lp, _re, _proc in sgl_procs:
                    with urllib.request.urlopen(f"http://127.0.0.1:{r_port}/health", timeout=5) as resp:
                        if resp.status != 200:
                            all_ok = False
                            break
                if all_ok:
                    st = http_json(f"http://127.0.0.1:{router_port}/health", timeout=15, retries=0)
                    if st.get("ok"):
                        ready = True
                        break
            except Exception:
                pass
            time.sleep(4.0)
        if not ready:
            raise TimeoutError(f"Timed out waiting for Slot {slot} SGLang /health")

        import concurrent.futures
        with concurrent.futures.ThreadPoolExecutor(max_workers=dp_size) as ex:
            futs = [ex.submit(warm_slot_backend, r_port, args.chunk_size) for r_port in replica_ports]
            for fut in futs:
                fut.result()
        for r, _, log_path, rank_env, _ in sgl_procs:
            verify_sglang_boot_patches(
                f"{args.arm_name}:dp{r}",
                rank_env,
                log_path,
                tp_size,
                args.verify_hooks,
                expected_model_path=model_path,
            )
        guard_host()
        if args.require_parity_receipt:
            verify_parity_receipt(args.require_parity_receipt, REPO_DIR)
        boot_s = round(time.time() - t_boot, 1)
        print(
            f"[{tag}:{args.arm_name}] SGLang DP={dp_size}xTP={tp_size} VERIFIED & warmed up in {boot_s}s! "
            f"Launching TB2.1 {args.repeats}x (conc={args.concurrency})...",
            flush=True,
        )

        batched_tasks_slot = NVME_ROOT / f"terminal-bench-2.1-batched-slot{slot}" / "tasks"
        raw_order_arg = str(args.task_order_file).strip() if args.task_order_file is not None else ""
        frozen_order = resolve_task_order_file(raw_order_arg) if raw_order_arg else None
        order_label = (
            str(frozen_order)
            if frozen_order is not None
            else ("dynamic" if raw_order_arg.lower() in ("dynamic", "none") else f"profile:{args.task_order_profile}")
        )

        drv_log = (out_dir / "driver.log").open("w")
        drv_argv = build_driver_argv(
            args,
            out_dir=out_dir,
            batched_tasks_slot=batched_tasks_slot,
            nvme_jobs_slot=nvme_jobs_slot,
            router_port=router_port,
            task_order_file=frozen_order,
        )
        drv_cpus = (
            compute_harbor_driver_cpus(
                slot,
                split_slots=args.split_harbor_cpus,
                slot_cpu_cores=slot_cpu_cores_req,
            )
            if slot_cpu_cores_req is not None
            else compute_harbor_driver_cpus(slot, split_slots=args.split_harbor_cpus)
        )
        drv_preexec = (lambda: os.sched_setaffinity(0, drv_cpus)) if drv_cpus else None
        drv_env = build_harbor_driver_env(
            run_id,
            out_dir,
            job_dir,
            concurrency=args.concurrency,
            drv_cpus=drv_cpus,
            container_max_threads=int(args.container_max_threads) if int(args.container_max_threads) > 0 else None,
        )
        print(
            f"[{tag}:{args.arm_name}] Allocated slot{slot} Harbor CPUs: {_format_cpulist(drv_cpus)} "
            f"({len(drv_cpus) if drv_cpus else 'unpinned'} logical CPUs, split={args.split_harbor_cpus}, "
            f"prepinned={'1' if drv_cpus else '0'}, container_threads={drv_env.get('HARBOR_CONTAINER_OMP_THREADS')}, "
            f"build_jobs={drv_env.get('CMAKE_BUILD_PARALLEL_LEVEL')}, "
            f"makeflags={drv_env.get('APPTAINERENV_MAKEFLAGS')}, "
            f"max_cpu_heavy={int(args.max_concurrent_cpu_heavy) or 'off'}, "
            f"order={order_label})",
            flush=True,
        )
        drv_proc = subprocess.Popen(
            drv_argv,
            env=drv_env,
            stdin=subprocess.DEVNULL,
            stdout=drv_log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            preexec_fn=drv_preexec,
            cwd=str(NVME_ROOT),
        )
        leaders.append(drv_proc)

        t_run = time.time()
        total_expected = 89 * args.repeats
        # Rolling ~3-min window of (ts, prompt_tok, cached_tok, comp_tok, ok_calls, err_calls, len_trunc_calls)
        win_ring: list[tuple[float, int, int, int, int, int, int]] = []
        telemetry_samples: list[dict] = []
        alert_streaks: dict[str, int] = {}
        fatal_streaks: dict[str, int] = {}
        aborted_report: dict | None = None
        last_status_obj: dict = {}
        last_rstats: dict = {}
        rc: int | None = None
        while True:
            rc = child_exit_code(drv_proc)
            if rc is not None:
                break
            tp_crash_reason = detect_sglang_replica_crash(sgl_procs)
            if tp_crash_reason is None:
                time.sleep(30.0)
                rc = child_exit_code(drv_proc)
                if rc is not None:
                    break
                tp_crash_reason = detect_sglang_replica_crash(sgl_procs)
            done_files = glob.glob(f"{job_dir}/*__*/result.json")
            n_done = len(done_files)
            n_pass = 0
            n_exc = 0
            n_timeout = 0
            n_verifier_timeout = 0
            n_infra_exc = 0
            for rf in done_files:
                try:
                    d = json.loads(Path(rf).read_text())
                    ei = d.get("exception_info")
                    if ei:
                        n_exc += 1
                        cls = classify_harbor_exception(ei.get("exception_type"))
                        if cls == "agent_timeout":
                            n_timeout += 1
                        elif cls == "verifier_timeout":
                            n_verifier_timeout += 1
                        else:
                            n_infra_exc += 1
                    rew = float(((d.get("verifier_result") or {}).get("rewards") or {}).get("reward", 0.0) or 0.0)
                    if rew >= 0.999:
                        n_pass += 1
                except Exception:
                    pass
            rstats = {}
            try:
                rstats = http_json(f"http://127.0.0.1:{router_port}/stats", timeout=10, retries=2)
            except Exception:
                pass
            last_rstats = rstats
            now_ts = time.time()
            elapsed_s = round(now_ts - t_run, 2)
            elapsed_m = round(elapsed_s / 60.0, 2)
            if tp_crash_reason is not None:
                sgl_m = {f"dp{r}": {} for r, _ in enumerate(replica_ports)}
            else:
                sgl_m = {
                    f"dp{r}": scrape_sglang_metrics(r_port)[0]
                    for r, r_port in enumerate(replica_ports)
                }
            host_load_1m = os.getloadavg()[0]
            patrol = evaluate_health_patrol(
                win_ring=win_ring,
                alert_streaks=alert_streaks,
                now_ts=now_ts,
                elapsed_m=elapsed_m,
                rstats=rstats,
                sgl_m=sgl_m,
                n_timeout=n_timeout,
                n_infra_exc=n_infra_exc,
                host_load_1m=host_load_1m,
                total_expected=total_expected,
            )
            cur_pt = patrol["cur_pt"]
            cur_ct = patrol["cur_ct"]
            cur_comp = patrol["cur_comp"]
            cur_ok = patrol["cur_ok"]
            cur_err = patrol["cur_err"]
            cur_len_trunc = patrol["cur_len_trunc"]
            win_hit_pct = patrol["win_hit_pct"]
            win_gen_tps = patrol["win_gen_tps"]
            win_err_calls = patrol["win_err_calls"]
            win_err_rate_pct = patrol["win_err_rate_pct"]
            win_len_trunc_calls = patrol["win_len_trunc_calls"]
            win_len_trunc_rate_pct = patrol["win_len_trunc_rate_pct"]
            dp0_tu = patrol["dp0_tu"]
            max_dp_tu = patrol["max_dp_tu"]
            router_gpu_gap = patrol["router_gpu_gap"]
            health_alerts = patrol["health_alerts"]
            load_alert, abort_load = evaluate_load_patrol(host_load_1m, elapsed_m, alert_streaks, args.fail_fast_load)
            if load_alert:
                health_alerts.append("EARLY_HOST_OVERLOAD")
            if tp_crash_reason is not None:
                health_alerts.append("tp_worker_crash")
            abort_state = update_fatal_abort_tracker(
                fatal_streaks=fatal_streaks,
                health_alerts=health_alerts,
                fatal_alerts=fatal_alert_set,
                grace_samples=args.fatal_grace_samples,
                enabled=args.auto_abort_on_fatal,
            )
            if abort_load:
                abort_state.update(should_abort=True, triggered_alerts=["EARLY_HOST_OVERLOAD"],
                                   abort_reason=f"host load {host_load_1m} reached --fail-fast-load {args.fail_fast_load}",
                                   grace_samples=1)
            if tp_crash_reason is not None:
                abort_state.update(
                    should_abort=True,
                    triggered_alerts=["tp_worker_crash"],
                    abort_reason=tp_crash_reason,
                    grace_samples=1,
                )
            status_obj = {
                "arm": args.arm_name,
                "slot": slot,
                "gpus": slot_gpus,
                "concurrency": args.concurrency,
                "tokenizer_worker_num": int(args.tokenizer_worker_num),
                "max_running_requests": int(args.max_running_requests),
                "auto_abort_on_fatal": bool(args.auto_abort_on_fatal),
                "fatal_streaks": abort_state["fatal_streaks"],
                "phase": "running_tb21",
                "elapsed_min": elapsed_m,
                "boot_s": boot_s,
                "completed_trials": n_done,
                "total_trials": total_expected,
                "running_pass_pct": round(100.0 * n_pass / max(1, n_done), 2) if n_done else 0.0,
                "exceptions_so_far": n_exc,
                "agent_timeouts_so_far": n_timeout,
                "verifier_timeouts_so_far": n_verifier_timeout,
                "infra_exceptions_so_far": n_infra_exc,
                "host_load_1m": host_load_1m,
                "router_total_calls": cur_ok,
                "router_routing_policy": rstats.get("routing_policy"),
                "router_inflight": rstats.get("inflight_per_replica"),
                "router_assigned_prefixes": rstats.get("assigned_prefixes_per_replica"),
                "router_replica_calls": rstats.get("replica_calls"),
                "router_input_ids_hits": rstats.get("input_ids_passthrough_hits"),
                "router_input_ids_fallbacks": rstats.get("input_ids_passthrough_fallbacks"),
                "router_input_ids_disabled": rstats.get("input_ids_passthrough_disabled"),
                "router_error_calls": cur_err,
                "router_ovf400_calls": rstats.get("prompt_overflow_400_calls"),
                "router_unclamped400_calls": rstats.get("unclamped_budget_400_calls"),
                "router_5xx_calls": rstats.get("backend_5xx_calls"),
                "router_clamped_calls": rstats.get("clamped_max_tokens_calls"),
                "router_len_trunc_calls": cur_len_trunc,
                "router_tok_count_calls": rstats.get("tok_count_calls"),
                "router_tok_count_fastpath_hits": rstats.get("tok_count_fastpath_hits"),
                "router_tok_count_exact_fallbacks": rstats.get("tok_count_exact_fallbacks"),
                "router_tok_count_ms_p50": rstats.get("tok_count_ms_p50"),
                "router_tok_count_ms_p95": rstats.get("tok_count_ms_p95"),
                "router_busy_tok_s": rstats.get("effective_output_tok_s_over_busy"),
                "router_span_tok_s": rstats.get("effective_output_tok_s_over_span"),
                "router_prefix_cache_hit": rstats.get("prefix_cache_hit_rate"),
                "win_cache_hit_pct": win_hit_pct,
                "win3m_gen_tps": win_gen_tps,
                "win3m_err_calls": win_err_calls,
                "win3m_err_rate_pct": win_err_rate_pct,
                "win3m_len_trunc_calls": win_len_trunc_calls,
                "win3m_len_trunc_rate_pct": win_len_trunc_rate_pct,
                "router_gpu_gap": router_gpu_gap,
                "health_alerts": health_alerts,
                "gpu_slot": poll_slot_gpus(slot_gpus),
                "sglang_metrics": sgl_m,
                "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }
            tel_row = {
                **status_obj,
                "ts": round(now_ts, 2),
                "elapsed_s": elapsed_s,
                "router_prompt_tokens": cur_pt,
                "router_cached_tokens": cur_ct,
                "router_completion_tokens": cur_comp,
                "router_ctx_buckets": rstats.get("ctx_buckets"),
            }
            telemetry_samples.append(tel_row)
            if elapsed_m >= 5.0:
                status_obj["steady_state_summary"] = compute_steady_state_summary(
                    telemetry_samples, total_expected, args.concurrency
                )
            last_status_obj = status_obj
            write_live_status(status_obj)
            try:
                with (out_dir / "telemetry_30s.jsonl").open("a", encoding="utf-8") as _tf:
                    _tf.write(json.dumps(tel_row) + "\n")
            except Exception:
                pass
            _mirror_to_persist(["live_status.json", "telemetry_30s.jsonl"])
            al_s = f" ALERTS={health_alerts}" if health_alerts else ""
            print(
                f"[{tag}:{args.arm_name}] {elapsed_m}m: {n_done}/{total_expected} trials "
                f"(pass={status_obj['running_pass_pct']}%, exc={n_exc}, to={n_timeout}, "
                f"busy_tps={status_obj['router_busy_tok_s']}, win3m_tps={win_gen_tps}, "
                f"win3m_hit={win_hit_pct}%, tok_u={max_dp_tu if max_dp_tu is not None else dp0_tu}, gap={router_gpu_gap}, "
                f"err={cur_err}/win3m={win_err_calls}, "
                f"lt={cur_len_trunc}/win3m={win_len_trunc_calls}({win_len_trunc_rate_pct}%){al_s})",
                flush=True,
            )
            if abort_state["should_abort"]:
                aborted_report = build_fatal_abort_report(
                    arm_name=args.arm_name,
                    slot=slot,
                    trigger_reason=str(abort_state["abort_reason"]),
                    triggered_alerts=abort_state["triggered_alerts"],
                    active_alerts=health_alerts,
                    fatal_streaks=abort_state["fatal_streaks"],
                    grace_samples=abort_state["grace_samples"],
                    elapsed_min=elapsed_m,
                    completed_trials=n_done,
                    total_trials=total_expected,
                    live_status=status_obj,
                )
                abort_report_path = out_dir / "fatal_abort_report.json"
                atomic_json(abort_report_path, aborted_report)
                print(
                    f"[{tag}:{args.arm_name}] FATAL AUTO-ABORT TRIGGERED: {aborted_report['trigger_reason']} "
                    f"(elapsed={elapsed_m}m, completed={n_done}/{total_expected}) -> {abort_report_path}",
                    flush=True,
                )
                stop_errors.extend(stop_child_groups([drv_proc]))
                break

        # Dump final raw Prometheus /metrics (incl. full TTFT/ITL/QueueTime histograms) before stopping SGLang!
        metrics_dump_files: list[str] = []
        if not (aborted_report and "tp_worker_crash" in (aborted_report.get("triggered_alerts") or [])):
            for r, r_port in enumerate(replica_ports):
                _, raw_m = scrape_sglang_metrics(r_port)
                if raw_m:
                    mfn = f"sglang_metrics_final_slot{slot}.txt" if dp_size == 1 else f"sglang_metrics_final_slot{slot}_dp{r}.txt"
                    (out_dir / mfn).write_text(raw_m, encoding="utf-8")
                    metrics_dump_files.append(mfn)

        final_samples = (
            telemetry_samples
            if telemetry_samples
            else load_timeseries_jsonl(out_dir / "telemetry_30s.jsonl")
        )
        steady_state_summary = compute_steady_state_summary(
            final_samples, total_expected, args.concurrency
        )

        def _collect_rich_files() -> list[str]:
            base_files = [
                "live_status.json",
                "final_summary.json",
                "fatal_abort_report.json",
                "harbor_result.json",
                "router_stats.json",
                "router_calls.jsonl",
                "driver_segments.json",
                "telemetry_30s.jsonl",
                "driver.log",
                "harbor_resume.log",
                "harbor_run.log",
                f"router_slot{slot}.log",
            ] + metrics_dump_files
            for pat in (f"sglang_slot{slot}*.log", f"step_timing_slot{slot}*.jsonl"):
                for p in sorted(out_dir.glob(pat)):
                    base_files.append(p.name)
            return base_files

        if aborted_report is not None:
            try:
                last_rstats = http_json(f"http://127.0.0.1:{router_port}/stats", timeout=10)
            except Exception:
                pass
            abort_report_path = out_dir / "fatal_abort_report.json"
            enrich_final_summary(
                final_summary_path,
                {
                    "benchmark": "Terminal-Bench 2.1",
                    "run_id": run_id,
                    "teardown_required": True,
                    "arm": args.arm_name,
                    "slot": slot,
                    "aborted_by_patrol": True,
                    "abort_reason": aborted_report["trigger_reason"],
                    "abort_exit_code": FATAL_ABORT_EXIT_CODE,
                    "triggered_alerts": aborted_report["triggered_alerts"],
                    "active_alerts": aborted_report["active_alerts"],
                    "fatal_abort_report": str(abort_report_path),
                    "recommended_next_action": aborted_report["recommended_next_action"],
                    "elapsed_min": aborted_report["elapsed_min"],
                    "completed_trials": aborted_report["completed_trials"],
                    "total_trials": aborted_report["total_trials"],
                    "running_pass_pct": last_status_obj.get("running_pass_pct", 0.0),
                    "concurrency": args.concurrency,
                    "tokenizer_worker_num": int(args.tokenizer_worker_num),
                    "max_running_requests": int(args.max_running_requests),
                    "sglang_config": sglang_config_meta,
                    "steady_state_summary": steady_state_summary,
                    "router_stats": last_rstats,
                    "aborted_at": aborted_report["aborted_at"],
                },
            )
            write_live_status(
                {
                    "arm": args.arm_name,
                    "slot": slot,
                    "phase": "aborted_by_patrol",
                    "aborted_by_patrol": True,
                    "abort_reason": aborted_report["trigger_reason"],
                    "abort_exit_code": FATAL_ABORT_EXIT_CODE,
                    "fatal_abort_report": str(abort_report_path),
                    "final_summary": str(final_summary_path),
                    "tokenizer_worker_num": int(args.tokenizer_worker_num),
                    "max_running_requests": int(args.max_running_requests),
                    "steady_state_summary": steady_state_summary,
                    "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                },
            )
            _mirror_to_persist(_collect_rich_files())
            sys.exit(FATAL_ABORT_EXIT_CODE)

        if rc != 0:
            write_live_status(
                {
                    "arm": args.arm_name,
                    "slot": slot,
                    "phase": "failed",
                    "driver_rc": rc,
                    "tokenizer_worker_num": int(args.tokenizer_worker_num),
                    "max_running_requests": int(args.max_running_requests),
                    "steady_state_summary": steady_state_summary,
                    "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                },
            )
            _mirror_to_persist(_collect_rich_files())
            sys.exit(rc)

        enrich_final_summary(
            final_summary_path,
            {
                "run_id": run_id,
                "teardown_required": True,
                "tokenizer_worker_num": int(args.tokenizer_worker_num),
                "max_running_requests": int(args.max_running_requests),
                "sglang_config": sglang_config_meta,
                "steady_state_summary": steady_state_summary,
                "aborted_by_patrol": False,
            },
        )
        write_live_status(
            {
                "arm": args.arm_name,
                "slot": slot,
                "phase": "completed",
                "final_summary": str(final_summary_path),
                "tokenizer_worker_num": int(args.tokenizer_worker_num),
                "max_running_requests": int(args.max_running_requests),
                "steady_state_summary": steady_state_summary,
                "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            },
        )
        _mirror_to_persist(_collect_rich_files())
    finally:
        teardown_ok = finish_teardown(out_dir, persist_out_dir, job_dir, run_id,
                                      leaders, drv_proc, stop_errors)
        # Re-mirror step_timing & sparse_stats after clean SGLang exit flushes atexit buffers!
        try:
            import shutil as _shutil
            for pat in (f"step_timing_slot{slot}*.jsonl", f"sglang_slot{slot}*.log"):
                for p in sorted(out_dir.glob(pat)):
                    _shutil.copy2(p, persist_out_dir / p.name)
            sdir = out_dir / "sparse_stats"
            if sdir.is_dir():
                dst_sdir = persist_out_dir / "sparse_stats"
                _shutil.copytree(sdir, dst_sdir, dirs_exist_ok=True)
        except Exception:
            pass
        if not teardown_ok and sys.exc_info()[0] is None:
            raise RuntimeError(f"Teardown requires attention: {out_dir / 'teardown_orphan_report.json'}")
    print(f"[{tag}:{args.arm_name}] ALL DONE -> {final_summary_path} (mirrored -> {persist_out_dir})", flush=True)


if __name__ == "__main__":
    main()
