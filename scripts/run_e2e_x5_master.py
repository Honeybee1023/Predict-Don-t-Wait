#!/usr/bin/env python3
"""Master 8xH200 Saturation & Dynamic Job Queue Orchestrator (`scripts/run_e2e_x5_master.py`).

Designed for two simultaneous goals:
  1. Immediate 100% 8xH200 GPU saturation from minute 0 of allocation handoff:
     - High-saturation serving concurrency (`max_num_seqs=80` / `max_running_requests=80`,
       `TB2.1` concurrency `96`, `SWE-bench Pro` rollout concurrency `80`).
     - Warm cluster keepalive across consecutive jobs sharing the same `arm` (0s reload).
     - Overlapped background CPU container grading (`SWE-bench Pro` Phase 2) running concurrently
       with pure-GPU serving throughput sweeps and tail ablations so GPUs never idle during grading.
  2. Multi-hour Baseline-First overlap buffer + live hot-appendable dynamic queue (`e2e_job_queue.json`):
     - Proven zero-risk baselines (`sglang_fp8_ar`, `sglang_fp8_dspark`, `vllm_bf16_dense`,
       `vllm_fp8_dense`) run first (~3.5-4.5 hours of uninterrupted full-load GPU work), followed by
       `vllm_bf16_sparse_k4096` and `vllm_fp8_sparse_k4096`, `SWE-bench Pro x5` rollouts,
       controlled `32K-256K` serving throughput sweeps, and `k=2048` budget ablations.
     - Between EVERY job, re-syncs `repo_snapshot -> /tmp/pdw/repo` and re-reads
       `e2e_job_queue.json` under `fcntl.flock`, allowing new code/experiments written mid-run
       to be hot-inserted (`--insert-next`) or appended (`--append-job`) with zero restart.
     - Per-job fault isolation (`try/except`): if any experimental job fails, cleans up its PGIDs,
       records the error, and immediately starts the next queued job within seconds.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from contextlib import contextmanager
import fcntl
import glob
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import time
import traceback
import urllib.request
import warnings

try:
    from scripts import _tb21_common as _common
    from scripts.run_slot1_sglang_tb21_x2 import (
        HOOK_FLAGS,
        requested_hooks,
        verify_sglang_boot_patches,
    )
except ModuleNotFoundError:
    _scripts_dir = str(Path(__file__).resolve().parent)
    if _scripts_dir not in sys.path:
        sys.path.insert(0, _scripts_dir)
    import _tb21_common as _common  # type: ignore[no-redef]
    from run_slot1_sglang_tb21_x2 import (  # type: ignore[no-redef]
        HOOK_FLAGS,
        requested_hooks,
        verify_sglang_boot_patches,
    )

HOST = socket.gethostname().split(".")[0]
NVME_ROOT = Path("/tmp/pdw")
REPO_DIR = NVME_ROOT / "repo"
LOCAL_REPO_DIR = _common.LOCAL_REPO_DIR
ROUTER_SCRIPT = Path("scripts/local_sticky_openai_router.py")
TELEMETRY_SCRIPT = Path("scripts/gpu_engine_telemetry.py")
PERSIST_ROOT = Path(os.environ.get("PDW_PERSIST_ROOT", str(Path.home() / "pdw-runs")))
REPO_SNAPSHOT = PERSIST_ROOT / "repo_snapshot"

VLLM_PY = str(NVME_ROOT / "venv-vllm" / "bin" / "python")
SGLANG_PY = str(NVME_ROOT / "venv-sglang" / "bin" / "python")
HARBOR_PY = str(NVME_ROOT / "venv-harbor" / "bin" / "python")
CPU_PY = str(NVME_ROOT / "venv-cpu" / "bin" / "python")

MODEL_BF16 = str(NVME_ROOT / "models" / "qwen3.8-27b")
MODEL_FP8 = str(NVME_ROOT / "models" / "qwen3.8-27b-fp8-block128")
MODEL_DSPARK = str(NVME_ROOT / "models" / "qwen3.8-27b-dspark")
SPARSE_CKPT = str(NVME_ROOT / "checkpoints" / "l4_d128_polished_45M_64k.pt")

OUT_ROOT = PERSIST_ROOT / "e2e-x5"
QUEUE_JSON = OUT_ROOT / "e2e_job_queue.json"
STATUS_JSON = OUT_ROOT / "e2e_x5_master_status.json"
HOST_STATUS_JSON = OUT_ROOT / f"e2e_x5_master_status_{HOST}.json"
SCOREBOARD_JSON = OUT_ROOT / "e2e_x5_scoreboard.json"

ROUTER_PORT = 18000
BASE_REP_PORT = 18100
SERVED_NAME = "qwen38-27b"

DENSE_CG_BS_LADDER = _common.DENSE_CG_BS_LADDER
MIN_SAFE_MAMBA_FULL_MEMORY_RATIO = _common.MIN_SAFE_MAMBA_FULL_MEMORY_RATIO
V2_CLEAN_TB21_MAMBA_FULL_MEMORY_RATIO = _common.V2_CLEAN_TB21_MAMBA_FULL_MEMORY_RATIO
DEFAULT_MAMBA_MAX_STATES_PER_PATH = _common.DEFAULT_MAMBA_MAX_STATES_PER_PATH
V2_CLEAN_TB21_MAMBA_MAX_STATES_PER_PATH = _common.V2_CLEAN_TB21_MAMBA_MAX_STATES_PER_PATH
DEFAULT_TOKENIZER_WORKER_NUM: int = 0
V2_CLEAN_TB21_TOKENIZER_WORKER_NUM = _common.V2_CLEAN_TB21_TOKENIZER_WORKER_NUM
DEFAULT_PAGE_SIZE = _common.DEFAULT_PAGE_SIZE
V2_CLEAN_TB21_PAGE_SIZE = _common.V2_CLEAN_TB21_PAGE_SIZE
V2_CLEAN_TB21_MAX_CONCURRENT_CPU_HEAVY: int = 8  # 2x(TP=4) 8xH200 scaling default
DEFAULT_STRAGGLER_WAVE_K: int = 24
LEGACY_DEFAULT_TB21_CONCURRENCY: int = 144
V2_CLEAN_TB21_DEFAULT_CONCURRENCY: int = 80
MAX_SAFE_BREAKABLE_PCG_BS = _common.MAX_SAFE_BREAKABLE_PCG_BS
PCG_REGRESSION_BUCKET_THRESHOLD = _common.PCG_REGRESSION_BUCKET_THRESHOLD
V2_SPEED_BUNDLE_ENV = _common.V2_SPEED_BUNDLE_ENV
V2_FASTPATH_BUNDLE_ENV = _common.V2_FASTPATH_BUNDLE_ENV
SGLANG_WORKER_CRASH_SIGNATURES = _common.SGLANG_WORKER_CRASH_SIGNATURES
SPARSE_ARCH_ENV = _common.SPARSE_ARCH_ENV
ROUTER_STRIP_ENV_KEYS = _common.ROUTER_STRIP_ENV_KEYS
_ROUTER_STRIP_ENV_KEYS = _common.ROUTER_STRIP_ENV_KEYS
_has_cli_flag = _common._has_cli_flag
_extract_last_float_flag = _common._extract_last_float_flag
_parse_positive_int_list = _common._parse_positive_int_list
build_dense_cg_bs_list = _common.build_dense_cg_bs_list
detect_sglang_worker_crash = _common.detect_sglang_worker_crash
MAX_D128_S1_FIXED_WINDOW_FRAC = _common.MAX_D128_S1_FIXED_WINDOW_FRAC
validate_mamba_full_memory_ratio = _common.validate_mamba_full_memory_ratio
validate_breakable_pcg_bs = _common.validate_breakable_pcg_bs
validate_page_size = _common.validate_page_size
validate_sparse_dense_above_len = _common.validate_sparse_dense_above_len
validate_sparse_window_budget = _common.validate_sparse_window_budget
verify_boot_model_and_sparse_receipt = _common.verify_boot_model_and_sparse_receipt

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
        "concurrency": V2_CLEAN_TB21_DEFAULT_CONCURRENCY,
        "enforce_disable_flashinfer_allreduce_fusion": True,
        "eagle": True,
        "kv_cache_dtype": "bf16",
        "chunk_size": 32768,
        "max_prefill_tokens": 32768,
        "max_running_requests": 36,
        "mem_frac": 0.80,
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
    "mamba_ratio": None,
    "mamba_max_states_per_path": DEFAULT_MAMBA_MAX_STATES_PER_PATH,
    "tokenizer_worker_num": DEFAULT_TOKENIZER_WORKER_NUM,
    "page_size": V2_CLEAN_TB21_PAGE_SIZE,
    "sparse_dense_above_len": 0,
    "max_concurrent_cpu_heavy": 0,
    "concurrency": LEGACY_DEFAULT_TB21_CONCURRENCY,
    "enforce_disable_flashinfer_allreduce_fusion": False,
    "eagle": False,
    "kv_cache_dtype": None,
    "chunk_size": None,
    "max_prefill_tokens": None,
    "max_running_requests": None,
    "mem_frac": None,
}

ARM_SPECS: dict[str, dict] = {
    # H200-verified V2 2x(TP=4) production arms (EAGLE/MTP3 + V2 fastpath + scheduler patches + passthrough/EDF)
    "sglang_fp8_v2_dense": {
        "backend": "sglang",
        "model": MODEL_FP8,
        "preset": "v2_clean_tb21",
        "dp_size": 2,
        "tp_size": 4,
        "dspark": False,
        "eagle": True,
        "kv_cache_dtype": "bf16",
        "attn_backend": "flashinfer",
        "page_size": V2_CLEAN_TB21_PAGE_SIZE,
        "max_running": 36,
        "chunked_prefill": 32768,
        "max_prefill_tokens": 32768,
        "mem_frac": 0.80,
        "mamba_ratio": V2_CLEAN_TB21_MAMBA_FULL_MEMORY_RATIO,
        "mamba_max_states_per_path": V2_CLEAN_TB21_MAMBA_MAX_STATES_PER_PATH,
        "tokenizer_worker_num": V2_CLEAN_TB21_TOKENIZER_WORKER_NUM,
    },
    "sglang_fp8_v2_sparse_d32_s3": {
        "backend": "sglang",
        "model": MODEL_FP8,
        "preset": "v2_clean_tb21",
        "dp_size": 2,
        "tp_size": 4,
        "dspark": False,
        "eagle": True,
        "sparse": True,
        "sparse_ckpt": SPARSE_CKPT,
        "sparse_arch": "d32_s3",
        "sparse_k": 3072,
        "sparse_sink": 1024,
        "sparse_local": 512,
        "kv_cache_dtype": "bf16",
        "attn_backend": "fa3",
        "page_size": V2_CLEAN_TB21_PAGE_SIZE,
        "max_running": 36,
        "chunked_prefill": 32768,
        "max_prefill_tokens": 32768,
        "mem_frac": 0.80,
        "mamba_ratio": V2_CLEAN_TB21_MAMBA_FULL_MEMORY_RATIO,
        "mamba_max_states_per_path": V2_CLEAN_TB21_MAMBA_MAX_STATES_PER_PATH,
        "tokenizer_worker_num": V2_CLEAN_TB21_TOKENIZER_WORKER_NUM,
    },
    "sglang_fp8_v2_sparse_d128_s1": {
        "backend": "sglang",
        "model": MODEL_FP8,
        "preset": "v2_clean_tb21",
        "dp_size": 2,
        "tp_size": 4,
        "dspark": False,
        "eagle": True,
        "sparse": True,
        "sparse_ckpt": SPARSE_CKPT,
        "sparse_arch": "d128_s1",
        "sparse_k": 2048,
        "sparse_sink": 4,
        "sparse_local": 124,
        "kv_cache_dtype": "bf16",
        "attn_backend": "fa3",
        "page_size": V2_CLEAN_TB21_PAGE_SIZE,
        "max_running": 36,
        "chunked_prefill": 32768,
        "max_prefill_tokens": 32768,
        "mem_frac": 0.78,
        "mamba_ratio": V2_CLEAN_TB21_MAMBA_FULL_MEMORY_RATIO,
        "mamba_max_states_per_path": V2_CLEAN_TB21_MAMBA_MAX_STATES_PER_PATH,
        "tokenizer_worker_num": V2_CLEAN_TB21_TOKENIZER_WORKER_NUM,
    },
    # LOCKED ZERO-OVERHEAD SM90 HADAMARD-INT4 CHAMPION (10.486 ms @ 32x128K [10,083 tok/s, +0.24ms vs floor],
    # 14.710 ms @ 64x64K [14,227 tok/s], ~5.1M+ KV/rep @ mf=0.78 with +8.5 GiB VRAM safety margin, PR#1 delayer, 670/670 fast24 0-err)
    "sglang_fp8_v2_sparse_d128_s4": {
        "backend": "sglang",
        "model": MODEL_FP8,
        "preset": "v2_clean_tb21",
        "dp_size": 2,
        "tp_size": 4,
        "dspark": False,
        "eagle": True,
        "sparse": True,
        "sparse_ckpt": SPARSE_CKPT,
        "sparse_arch": "d128_s4",
        "sparse_k": 3072,
        "sparse_sink": 4,
        "sparse_local": 124,
        "sparse_dense_above_len": 0,
        "kv_cache_dtype": "bf16",
        "attn_backend": "fa3",
        "page_size": V2_CLEAN_TB21_PAGE_SIZE,
        "max_running": 48,
        "chunked_prefill": 32768,
        "max_prefill_tokens": 32768,
        "mem_frac": 0.78,
        "mamba_ratio": 0.22,
        "mamba_max_states_per_path": V2_CLEAN_TB21_MAMBA_MAX_STATES_PER_PATH,
        "tokenizer_worker_num": V2_CLEAN_TB21_TOKENIZER_WORKER_NUM,
        "enable_prefill_delayer": True,
    },
    # Proven production baselines on DP=4 x TP=2 (4 independent replicas, 2.86M-3.25M KV tokens/replica,
    # 2x EngineCore parallelism & half the NCCL all_reduce cost of DP=2 x TP=4, zero Mamba Radix eviction!)
    "sglang_fp8_ar": {
        "backend": "sglang",
        "model": MODEL_FP8,
        "dp_size": 4,
        "tp_size": 2,
        "dspark": False,
        "max_running": 64,
        "cg_max_bs": 80,
        "mamba_cache_size": 512,
        "chunked_prefill": 16384,
        "mem_frac": 0.85,
    },
    "sglang_fp8_dspark": {
        "backend": "sglang",
        "model": MODEL_FP8,
        "dp_size": 4,
        "tp_size": 2,
        "dspark": True,
        "max_running": 48,
        "cg_max_bs": 64,
        "mamba_cache_size": 384,
        "chunked_prefill": 16384,
        "mem_frac": 0.80,
    },
    "vllm_bf16_dense": {
        "backend": "vllm",
        "model": MODEL_BF16,
        "dp_size": 4,
        "tp_size": 2,
        "sparse": False,
        "max_seqs": 80,
        "max_batched_tokens": 16384,
        "gpu_mem": 0.86,
    },
    "vllm_fp8_dense": {
        "backend": "vllm",
        "model": MODEL_FP8,
        "dp_size": 4,
        "tp_size": 2,
        "sparse": False,
        "max_seqs": 80,
        "max_batched_tokens": 16384,
        "gpu_mem": 0.86,
    },
    # Fine-tuned 64K Sparse Decode arms (BF16 & FP8 weights, k=4096 & k=2048, DP=4 x TP=2, Hopper Split-KV + sr3 TopK)
    "vllm_bf16_sparse_k4096": {
        "backend": "vllm",
        "model": MODEL_BF16,
        "dp_size": 4,
        "tp_size": 2,
        "sparse": True,
        "k_budget": 4096,
        "ckpt": SPARSE_CKPT,
        "max_seqs": 80,
        "max_batched_tokens": 16384,
        "gpu_mem": 0.86,
    },
    "vllm_fp8_sparse_k4096": {
        "backend": "vllm",
        "model": MODEL_FP8,
        "dp_size": 4,
        "tp_size": 2,
        "sparse": True,
        "k_budget": 4096,
        "ckpt": SPARSE_CKPT,
        "max_seqs": 80,
        "max_batched_tokens": 16384,
        "gpu_mem": 0.86,
    },
    "vllm_fp8_sparse_k2048": {
        "backend": "vllm",
        "model": MODEL_FP8,
        "dp_size": 4,
        "tp_size": 2,
        "sparse": True,
        "k_budget": 2048,
        "ckpt": SPARSE_CKPT,
        "max_seqs": 80,
        "max_batched_tokens": 16384,
        "gpu_mem": 0.86,
    },
    "vllm_bf16_sparse_k2048": {
        "backend": "vllm",
        "model": MODEL_BF16,
        "dp_size": 4,
        "tp_size": 2,
        "sparse": True,
        "k_budget": 2048,
        "ckpt": SPARSE_CKPT,
        "max_seqs": 80,
        "max_batched_tokens": 16384,
        "gpu_mem": 0.86,
    },
    # Pinned-CPU KV + Mamba + ik_cache DMA Offloading arms (64 GiB/replica = 256 GiB pinned CPU pool out of 900 GiB RAM)
    "vllm_fp8_dense_cpuoff64": {
        "backend": "vllm",
        "model": MODEL_FP8,
        "dp_size": 4,
        "tp_size": 2,
        "sparse": False,
        "max_seqs": 96,
        "max_batched_tokens": 16384,
        "gpu_mem": 0.85,
        "kv_offload_gb": 64,
    },
    "vllm_fp8_sparse_k4096_cpuoff64": {
        "backend": "vllm",
        "model": MODEL_FP8,
        "dp_size": 4,
        "tp_size": 2,
        "sparse": True,
        "k_budget": 4096,
        "ckpt": SPARSE_CKPT,
        "max_seqs": 96,
        "max_batched_tokens": 16384,
        "gpu_mem": 0.85,
        "kv_offload_gb": 64,
    },
    # Optional DP=8 x TP=1 pure data-parallel arms (0 NCCL all_reduce, 8 independent EngineCores)
    "sglang_fp8_dspark_dp8": {
        "backend": "sglang",
        "model": MODEL_FP8,
        "dp_size": 8,
        "tp_size": 1,
        "dspark": True,
        "max_running": 28,
        "cg_max_bs": 32,
        "mamba_cache_size": 192,
        "chunked_prefill": 8192,
        "mem_frac": 0.80,
    },
    "vllm_fp8_sparse_k4096_dp8": {
        "backend": "vllm",
        "model": MODEL_FP8,
        "dp_size": 8,
        "tp_size": 1,
        "sparse": True,
        "k_budget": 4096,
        "ckpt": SPARSE_CKPT,
        "max_seqs": 40,
        "max_batched_tokens": 8192,
        "gpu_mem": 0.86,
    },
}

ALL_ARMS = list(ARM_SPECS.keys())
V2_CLEAN_TB21_ARMS = [
    "sglang_fp8_v2_dense",
    "sglang_fp8_v2_sparse_d32_s3",
    "sglang_fp8_v2_sparse_d128_s1",
]
CORE_ARMS_BASELINE_FIRST = [
    "sglang_fp8_ar",
    "sglang_fp8_dspark",
    "vllm_bf16_dense",
    "vllm_fp8_dense",
    "vllm_bf16_sparse_k4096",
    "vllm_fp8_sparse_k4096",
]


def log(msg: str) -> None:
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] [{HOST}] {msg}", flush=True)


def atomic_json(path: Path, obj: object) -> None:
    _common.atomic_json(path, obj, host_tag=HOST)


def write_master_status(payload: dict) -> None:
    enriched = {"host": HOST, "pid": os.getpid(), **payload}
    atomic_json(HOST_STATUS_JSON, enriched)
    atomic_json(STATUS_JSON, enriched)


def http_json(url: str, method: str = "GET", body: dict | None = None, timeout: int = 600) -> dict:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


@contextmanager
def locked_queue(queue_path: Path):
    """Cross-node NFSv4-safe atomic directory lock + local flock around `e2e_job_queue.json`."""
    queue_path.parent.mkdir(parents=True, exist_ok=True)
    dir_lock = queue_path.with_suffix(".json.lockdir")
    t_wait = time.time()
    while True:
        try:
            os.mkdir(dir_lock)
            (dir_lock / "owner").write_text(f"{HOST}:{os.getpid()}:{time.time()}\n")
            break
        except FileExistsError:
            try:
                st = dir_lock.stat()
                if time.time() - st.st_mtime > 120.0:
                    shutil.rmtree(dir_lock, ignore_errors=True)
                    continue
            except OSError:
                pass
            if time.time() - t_wait > 180.0:
                shutil.rmtree(dir_lock, ignore_errors=True)
            time.sleep(0.05)

    lock_path = queue_path.with_suffix(".json.lock")
    try:
        with lock_path.open("a+") as lf:
            fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
            try:
                if queue_path.exists():
                    data = json.loads(queue_path.read_text())
                else:
                    data = {"version": 2, "created_at": time.time(), "jobs": []}
                yield data
                data["updated_at"] = time.time()
                atomic_json(queue_path, data)
            finally:
                fcntl.flock(lf.fileno(), fcntl.LOCK_UN)
    finally:
        shutil.rmtree(dir_lock, ignore_errors=True)


def build_default_jobs(
    repeats: int = 5,
    tb21_conc: int = 112,
    swepro_conc: int = 136,
    *,
    preset: str | None = None,
    max_concurrent_cpu_heavy: int | None = None,
    straggler_wave_k: int | None = None,
) -> list[dict]:
    jobs: list[dict] = []
    if preset == "v2_clean_tb21":
        cpu_heavy_cap = (
            V2_CLEAN_TB21_MAX_CONCURRENT_CPU_HEAVY
            if max_concurrent_cpu_heavy is None
            else int(max_concurrent_cpu_heavy)
        )
        safe_k = compute_safe_straggler_wave_k(
            tb21_conc,
            repeats,
            requested_k=straggler_wave_k,
            emit_warning=False,
        )
        for arm in V2_CLEAN_TB21_ARMS:
            job: dict = {
                "id": f"tb21_x5__{arm}",
                "kind": "tb21_x5",
                "arm": arm,
                "repeats": repeats,
                "concurrency": tb21_conc,
                "repeat_schedule": "straggler_interleaved",
                "straggler_wave_k": safe_k,
                "max_concurrent_cpu_heavy": cpu_heavy_cap,
                "state": "pending",
            }
            jobs.append(job)
        return jobs

    # Phase I: Terminal-Bench 2.1 x5 (Baselines FIRST -> ~3.5-4.5h solid overlap window!)
    for arm in CORE_ARMS_BASELINE_FIRST:
        conc = min(tb21_conc, 96) if "dspark" in arm else tb21_conc
        jobs.append(
            {
                "id": f"tb21_x5__{arm}",
                "kind": "tb21_x5",
                "arm": arm,
                "repeats": repeats,
                "concurrency": conc,
                "state": "pending",
            }
        )
    # Phase II: SWE-bench Pro V2 (Hard-51) x5 Timed GPU Rollouts (Baselines FIRST, zero CPU pytest contention)
    for arm in CORE_ARMS_BASELINE_FIRST:
        conc = min(swepro_conc, 104) if "dspark" in arm else swepro_conc
        jobs.append(
            {
                "id": f"swepro_x5__{arm}",
                "kind": "swepro_x5_rollout",
                "arm": arm,
                "repeats": repeats,
                "concurrency": conc,
                "state": "pending",
            }
        )
    # Phase III: Trigger async background CPU container grading across completed SWE-Pro arms (0.2s)
    # while GPUs stay 100% saturated on controlled serving throughput sweeps + k=2048/DP8/CPU-offload ablations!
    jobs.append(
        {
            "id": "bg_swepro_grade_core",
            "kind": "bg_swepro_grade",
            "arms": list(CORE_ARMS_BASELINE_FIRST),
            "repeats": repeats,
            "grade_workers": 18,
            "state": "pending",
        }
    )
    # Phase IV: Controlled 32K-256K x BS=1..256 Production Serving Throughput Matrix (pure GPU + CPU KV Offload crossover!)
    serving_arms = [
        *CORE_ARMS_BASELINE_FIRST,
        "vllm_fp8_dense_cpuoff64",
        "vllm_fp8_sparse_k4096_cpuoff64",
        "sglang_fp8_dspark_dp8",
        "vllm_fp8_sparse_k4096_dp8",
    ]
    for arm in serving_arms:
        jobs.append(
            {
                "id": f"serving_tput__{arm}",
                "kind": "serving_tput",
                "arm": arm,
                "contexts": [32768, 65536, 131072, 262144],
                "batch_sizes": [1, 16, 64, 128, 256],
                "max_tokens": 192,
                "state": "pending",
            }
        )
    # Phase V: Sparser k=2048 Budget Ablation (consecutive same-arm jobs reuse the same warm cluster!)
    jobs.append(
        {
            "id": "serving_tput__vllm_fp8_sparse_k2048",
            "kind": "serving_tput",
            "arm": "vllm_fp8_sparse_k2048",
            "contexts": [32768, 65536, 131072, 262144],
            "batch_sizes": [1, 16, 64, 128, 256],
            "max_tokens": 192,
            "state": "pending",
        }
    )
    jobs.append(
        {
            "id": "tb21_x5__vllm_fp8_sparse_k2048",
            "kind": "tb21_x5",
            "arm": "vllm_fp8_sparse_k2048",
            "repeats": repeats,
            "concurrency": tb21_conc,
            "state": "pending",
        }
    )
    jobs.append(
        {
            "id": "swepro_x5__vllm_fp8_sparse_k2048",
            "kind": "swepro_x5_rollout",
            "arm": "vllm_fp8_sparse_k2048",
            "repeats": repeats,
            "concurrency": swepro_conc,
            "state": "pending",
        }
    )
    return jobs


def ensure_queue_initialized(
    queue_path: Path,
    default_jobs: list[dict],
    reset_stale_running: bool = True,
    reset_all_running: bool = False,
) -> None:
    with locked_queue(queue_path) as q:
        existing_ids = {j["id"] for j in q.get("jobs", [])}
        if not q.get("jobs"):
            q["jobs"] = default_jobs
        else:
            for dj in default_jobs:
                if dj["id"] not in existing_ids:
                    q["jobs"].append(dj)
        if reset_stale_running or reset_all_running:
            for j in q["jobs"]:
                if j.get("state") == "running" and (
                    reset_all_running or j.get("worker_host") in (None, "", HOST)
                ):
                    j["state"] = "pending"
                    j["reset_from_interrupted_at"] = time.time()


def maybe_sync_repo_snapshot() -> None:
    """Pull any newly pushed code from persistent `repo_snapshot` into `/tmp/pdw/repo` between jobs.

    Uses `rsync -au` (`--update`) so a stale `repo_snapshot` can NEVER silently
    downgrade newer files already synced into `/tmp/pdw/repo`.
    """
    if os.environ.get("SGLANG_SKIP_REPO_SNAPSHOT_SYNC") == "1":
        return
    if (REPO_SNAPSHOT / "scripts" / "run_e2e_x5_master.py").exists() and REPO_DIR.exists():
        if REPO_SNAPSHOT.resolve() != REPO_DIR.resolve():
            subprocess.run(["rsync", "-au", f"{REPO_SNAPSHOT}/", f"{REPO_DIR}/"], check=False)


def get_healthy_gpus() -> list[tuple[int, int]]:
    """Return `[(gpu_index, used_mib), ...]` for all responsive GPUs even if one PCIe device is faulted."""
    res = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        check=False,
    )
    out: list[tuple[int, int]] = []
    for line in (res.stdout or "").splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 2 and parts[0].isdigit():
            try:
                out.append((int(parts[0]), int(float(parts[1]))))
            except ValueError:
                continue
    return out


def check_gpus_clean() -> list[int]:
    return [used for _, used in get_healthy_gpus()]


def stop_pgids(pgids: list[int]) -> None:
    if not pgids:
        return
    for pg in pgids:
        try:
            os.killpg(pg, 15)
        except Exception:
            pass
    t0 = time.time()
    while time.time() - t0 < 15.0:
        if all(not Path(f"/proc/{pg}").exists() for pg in pgids):
            break
        time.sleep(0.5)
    for pg in pgids:
        if Path(f"/proc/{pg}").exists():
            try:
                os.killpg(pg, 9)
            except Exception:
                pass
    time.sleep(3.0)


def _sitecustomize_source() -> str:
    return _common.sitecustomize_source(repo_dir=REPO_DIR)


def ensure_sglang_sitecustomize(hook_dir: Path | None = None) -> Path:
    """Write a lazy pure-stdlib `sitecustomize.py` for SGLang worker/scheduler processes."""
    target_dir = Path(hook_dir) if hook_dir is not None else (NVME_ROOT / "sglang_boot_hooks")
    return _common.ensure_sglang_sitecustomize(target_dir, repo_dir=REPO_DIR)


def ensure_sparse_sitecustomize(hook_dir: Path | None = None) -> Path:
    """Backwards-compatible entrypoint writing the unified lazy pure-stdlib `sitecustomize.py`."""
    target_dir = Path(hook_dir) if hook_dir is not None else (NVME_ROOT / "vllm_sparse_hook")
    return ensure_sglang_sitecustomize(target_dir)


def compute_safe_straggler_wave_k(
    concurrency: int,
    repeats: int,
    requested_k: int | None = None,
    *,
    emit_warning: bool = True,
) -> int:
    """Enforce `straggler_wave_k <= floor(concurrency / repeats)` (at least 1) for 5x scaling.

    Prevents `repeats * straggler_wave_k > concurrency`, which would starve the final repeat waves
    of the heaviest straggler tasks out of the initial launch window and inflate tail makespan.
    """
    conc = max(1, int(concurrency))
    reps = max(1, int(repeats))
    max_safe_k = max(1, conc // reps)
    if requested_k is None:
        return min(DEFAULT_STRAGGLER_WAVE_K, max_safe_k)
    req_k = int(requested_k)
    if req_k <= 0:
        raise ValueError(f"--straggler-wave-k must be positive, got {requested_k!r}")
    if req_k > max_safe_k:
        if emit_warning:
            warnings.warn(
                f"Clamping straggler_wave_k from {req_k} to {max_safe_k} "
                f"(floor(concurrency={conc} / repeats={reps})) so all {reps} repeat waves of top "
                f"stragglers fit inside the initial concurrency window.",
                RuntimeWarning,
                stacklevel=2,
            )
        return max_safe_k
    return req_k


def resolve_task_order_file(
    task_order_arg: str | None = None,
    *,
    repo_dir: Path = REPO_DIR,
    persist_e2e_root: Path = OUT_ROOT,
) -> Path | None:
    """Resolve `--task-order-file`: 'dynamic' -> None, explicit path -> Path, else `configs/tb21_order_v2_fp8_lpt.json`."""
    return _common.resolve_task_order_file(
        task_order_arg,
        repo_dir=repo_dir,
        persist_e2e_root=persist_e2e_root,
        fallback_repo_dir=LOCAL_REPO_DIR if Path(repo_dir) == REPO_DIR else None,
        require_legacy_exists=True,
    )


def apply_master_preset(args: argparse.Namespace) -> argparse.Namespace:
    """Resolve `--preset` defaults on parsed CLI args while recording explicit CLI overrides."""
    if not hasattr(args, "_explicit_cli_fields"):
        explicit = {
            field
            for field in _PRESET_BASE_DEFAULTS
            if getattr(args, field, None) is not None
        }
        setattr(args, "_explicit_cli_fields", explicit)
    preset_name = getattr(args, "preset", None)
    preset_vals = LAUNCHER_PRESETS.get(preset_name, {}) if preset_name else {}
    # Resolve enable_input_ids_passthrough first so tokenizer_worker_num can react to it
    if getattr(args, "enable_input_ids_passthrough", None) is None:
        setattr(
            args,
            "enable_input_ids_passthrough",
            preset_vals.get("enable_input_ids_passthrough", False),
        )
    passthrough_on = bool(getattr(args, "enable_input_ids_passthrough", False))
    for field, base_default in _PRESET_BASE_DEFAULTS.items():
        if getattr(args, field, None) is None:
            if field == "tokenizer_worker_num" and passthrough_on:
                setattr(args, field, preset_vals.get(field, V2_CLEAN_TB21_TOKENIZER_WORKER_NUM))
            else:
                setattr(args, field, preset_vals.get(field, base_default))
    return args


class _MasterArgumentParser(argparse.ArgumentParser):
    def parse_known_args(self, args=None, namespace=None):
        ns, extras = super().parse_known_args(args=args, namespace=namespace)
        apply_master_preset(ns)
        return ns, extras


def _effective_preset_name(spec: dict | None, args: argparse.Namespace | None) -> str | None:
    if args is not None and getattr(args, "preset", None):
        return str(args.preset)
    if spec and spec.get("preset"):
        return str(spec["preset"])
    return None


def _resolve_setting(
    field: str,
    spec: dict | None,
    args: argparse.Namespace | None,
    *,
    spec_key: str | None = None,
    default: object = None,
) -> object:
    """Resolve effective config with precedence: explicit CLI > CLI preset > spec > spec preset > base default."""
    explicit_fields: set[str] = (
        set(getattr(args, "_explicit_cli_fields", ())) if args is not None else set()
    )
    if args is not None and field in explicit_fields:
        return getattr(args, field)
    cli_preset = getattr(args, "preset", None) if args is not None else None
    spec_preset = spec.get("preset") if spec else None
    s_key = spec_key or field
    if cli_preset and str(cli_preset) != str(spec_preset or ""):
        pvals = LAUNCHER_PRESETS.get(str(cli_preset), {})
        if field in pvals:
            return pvals[field]
    if spec and s_key in spec and spec[s_key] is not None:
        return spec[s_key]
    if spec_preset or cli_preset:
        pvals = LAUNCHER_PRESETS.get(str(cli_preset or spec_preset), {})
        if field in pvals:
            return pvals[field]
    if args is not None and getattr(args, field, None) is not None:
        return getattr(args, field)
    if field in _PRESET_BASE_DEFAULTS:
        return _PRESET_BASE_DEFAULTS[field]
    return default


def _collect_explicit_env_kv(
    spec: dict | None,
    args: argparse.Namespace | None,
) -> tuple[dict[str, str], set[str]]:
    """Collect explicit env overrides from `spec['extra_env']` and CLI `--env-kv` (CLI wins)."""
    merged: dict[str, str] = {}
    keys: set[str] = set()
    for ek, ev in ((spec or {}).get("extra_env") or {}).items():
        merged[str(ek)] = str(ev)
        keys.add(str(ek))
    for kv in (getattr(args, "env_kv", None) or [] if args is not None else []):
        s = str(kv)
        if "=" in s:
            k, v = s.split("=", 1)
            merged[k] = v
            keys.add(k)
    return merged, keys


def _resolve_sparse_fields(
    spec: dict | None,
    args: argparse.Namespace | None,
    explicit_env: dict[str, str] | None = None,
) -> dict[str, object]:
    """Resolve effective sparse config (`sparse_ckpt`, `sparse_arch`, `sparse_k`, `sparse_sink`, `sparse_local`)."""
    s = spec or {}
    cli_ckpt = str(getattr(args, "sparse_ckpt", None) or "").strip() if args is not None else ""
    spec_ckpt = str(s.get("sparse_ckpt") or (s.get("ckpt") if s.get("sparse") else "") or "").strip()
    env_ckpt = str((explicit_env or {}).get("SGLANG_QWEN38_SPARSE_CKPT") or "").strip()
    ckpt = env_ckpt or cli_ckpt or spec_ckpt

    cli_arch = getattr(args, "sparse_arch", None) if args is not None else None
    arch = str(cli_arch).strip() if cli_arch else (str(s["sparse_arch"]).strip() if s.get("sparse_arch") else None)

    cli_k = getattr(args, "sparse_k", None) if args is not None else None
    k_val = int(cli_k) if cli_k is not None else (int(s["sparse_k"]) if s.get("sparse_k") is not None else None)

    cli_sink = getattr(args, "sparse_sink", None) if args is not None else None
    sink_val = (
        int(cli_sink)
        if cli_sink is not None
        else (int(s["sparse_sink"]) if s.get("sparse_sink") is not None else None)
    )

    cli_local = getattr(args, "sparse_local", None) if args is not None else None
    local_val = (
        int(cli_local)
        if cli_local is not None
        else (int(s["sparse_local"]) if s.get("sparse_local") is not None else None)
    )

    dal_val = validate_sparse_dense_above_len(
        _resolve_setting("sparse_dense_above_len", spec, args, default=0)
    )

    return {
        "sparse_ckpt": ckpt or None,
        "sparse_arch": arch,
        "sparse_k": k_val,
        "sparse_sink": sink_val,
        "sparse_local": local_val,
        "sparse_dense_above_len": dal_val,
    }


def _resolve_breakable_pcg_bs_raw(spec: dict | None, args: argparse.Namespace | None) -> str:
    cli_raw = str(getattr(args, "breakable_pcg_bs", None) or "").strip() if args is not None else ""
    if cli_raw:
        return cli_raw
    spec_raw = str((spec or {}).get("breakable_pcg_bs") or "").strip()
    return spec_raw


def build_sglang_server_env(
    spec: dict,
    *,
    args: argparse.Namespace | None = None,
    gpus: str,
    croot: Path,
    hook_dir: Path,
    repo_dir: Path = REPO_DIR,
    nvme_root: Path = NVME_ROOT,
    log_dir: Path | None = None,
    rep_idx: int = 0,
    base_env: dict[str, str] | None = None,
) -> tuple[dict[str, str], set[str]]:
    """Build SGLang replica environment with V2 fastpath bundle, scheduler patches, sparse CLI, and PCG fix."""
    if args is not None:
        apply_master_preset(args)
    env = _common.build_sglang_base_env(
        gpus=gpus,
        croot=croot,
        hook_dir=hook_dir,
        repo_dir=repo_dir,
        nvme_root=nvme_root,
        base_env=base_env,
    )

    explicit_env, explicit_env_keys = _collect_explicit_env_kv(spec, args)
    env.update(explicit_env)

    # 1. V2 fastpath + GDN verify/commit bundle
    if bool(_resolve_setting("v2_speed_bundle", spec, args)):
        for k, v in V2_FASTPATH_BUNDLE_ENV.items():
            if k not in explicit_env_keys:
                env[k] = v

    mtp_fp8_draft = getattr(args, "mtp_fp8_draft", None) if args is not None else None
    if mtp_fp8_draft is not None and "SGLANG_FASTPATH_MTP_FP8_DRAFT" not in explicit_env_keys:
        env["SGLANG_FASTPATH_MTP_FP8_DRAFT"] = str(mtp_fp8_draft)

    if args is not None and bool(getattr(args, "enable_gdn_short_extend", False)):
        for k in ("SGLANG_GDN_SHORT_EXTEND", "SGLANG_GDN_SHORT_EXTEND_V3"):
            if k not in explicit_env_keys:
                env[k] = "1"

    force_stream = int(_resolve_setting("force_stream_interval", spec, args) or 0)
    if force_stream > 0 and "SGLANG_FORCE_STREAM_INTERVAL" not in explicit_env_keys:
        env["SGLANG_FORCE_STREAM_INTERVAL"] = str(force_stream)

    if (
        bool(_resolve_setting("mamba_skip_decode_lock", spec, args))
        and "SGLANG_OPT_MAMBA_SKIP_DECODE_LOCK" not in explicit_env_keys
    ):
        env["SGLANG_OPT_MAMBA_SKIP_DECODE_LOCK"] = "1"

    # 2. Scheduler & UnifiedRadixCache patches
    if (
        bool(_resolve_setting("unified_radix_syncfree_evict", spec, args))
        and "SGLANG_UNIFIED_RADIX_SYNCFREE_EVICT" not in explicit_env_keys
    ):
        env["SGLANG_UNIFIED_RADIX_SYNCFREE_EVICT"] = "1"
    if (
        bool(_resolve_setting("unified_radix_single_walk", spec, args))
        and "SGLANG_UNIFIED_RADIX_SINGLE_WALK" not in explicit_env_keys
    ):
        env["SGLANG_UNIFIED_RADIX_SINGLE_WALK"] = "1"
    if (
        bool(_resolve_setting("mamba_fix_branching_double_miss", spec, args))
        and "SGLANG_MAMBA_FIX_BRANCHING_DOUBLE_MISS" not in explicit_env_keys
    ):
        env["SGLANG_MAMBA_FIX_BRANCHING_DOUBLE_MISS"] = "1"

    enable_prefill_delayer = (
        bool(getattr(args, "enable_prefill_delayer", False))
        or bool(spec.get("enable_prefill_delayer", False))
        if args is not None
        else bool(spec.get("enable_prefill_delayer", False))
    )
    if enable_prefill_delayer and "SGLANG_PREFILL_DELAYER_FIX" not in explicit_env_keys:
        env["SGLANG_PREFILL_DELAYER_FIX"] = "1"

    # 3. Sparse attention overrides (--sparse-arch, --sparse-ckpt, --sparse-k, --sparse-sink, --sparse-local, --sparse-dense-above-len)
    sp = _resolve_sparse_fields(spec, args, explicit_env)
    sparse_arch = sp["sparse_arch"]
    if sparse_arch is not None:
        if sparse_arch not in SPARSE_ARCH_ENV:
            raise ValueError(
                f"Unsupported --sparse-arch={sparse_arch!r}; expected one of {sorted(SPARSE_ARCH_ENV)}"
            )
        for k, v in SPARSE_ARCH_ENV[str(sparse_arch)].items():
            if k not in explicit_env_keys:
                env[k] = v
    if sp["sparse_ckpt"] and "SGLANG_QWEN38_SPARSE_CKPT" not in explicit_env_keys:
        env["SGLANG_QWEN38_SPARSE_CKPT"] = str(sp["sparse_ckpt"])
    if sp["sparse_k"] is not None:
        k_val = int(sp["sparse_k"])
        if k_val <= 0:
            raise ValueError(f"--sparse-k must be positive, got {sp['sparse_k']!r}")
        if "SGLANG_QWEN38_SPARSE_K" not in explicit_env_keys:
            env["SGLANG_QWEN38_SPARSE_K"] = str(k_val)
    if sp["sparse_sink"] is not None:
        sink_val = int(sp["sparse_sink"])
        if sink_val < 0:
            raise ValueError(f"--sparse-sink must be non-negative, got {sp['sparse_sink']!r}")
        if "SGLANG_SPARSE_SINK_TOKENS" not in explicit_env_keys:
            env["SGLANG_SPARSE_SINK_TOKENS"] = str(sink_val)
    if sp["sparse_local"] is not None:
        local_val = int(sp["sparse_local"])
        if local_val < 0:
            raise ValueError(f"--sparse-local must be non-negative, got {sp['sparse_local']!r}")
        if "SGLANG_SPARSE_LOCAL_WINDOW" not in explicit_env_keys:
            env["SGLANG_SPARSE_LOCAL_WINDOW"] = str(local_val)
    dal_val = validate_sparse_dense_above_len(sp["sparse_dense_above_len"])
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
    if (
        env.get("SGLANG_QWEN38_SPARSE_CKPT")
        and log_dir is not None
        and "SGLANG_QWEN38_SPARSE_STATS_DIR" not in explicit_env_keys
    ):
        sdir = Path(log_dir) / f"sparse_stats_rep{rep_idx}"
        sdir.mkdir(parents=True, exist_ok=True)
        env["SGLANG_QWEN38_SPARSE_STATS_DIR"] = str(sdir)

    # 4. Breakable Prefill CUDA Graph GDN/EAGLE fix
    pcg_bs_raw = _resolve_breakable_pcg_bs_raw(spec, args)
    pcg_fix_flag = getattr(args, "enable_breakable_pcg_fix", None) if args is not None else None
    want_pcg_fix = bool(pcg_fix_flag) if pcg_fix_flag is not None else bool(pcg_bs_raw)
    if want_pcg_fix and "SGLANG_FIX_BREAKABLE_PCG_GDN" not in explicit_env_keys:
        env["SGLANG_FIX_BREAKABLE_PCG_GDN"] = "1"

    # 5. Worker hook verification (`TB21_REPORT_HOOKS=1` parity with run_slot1_sglang_tb21_x2.py)
    verify_hooks = bool(getattr(args, "verify_hooks", True)) if args is not None else True
    if "TB21_REPORT_HOOKS" not in explicit_env_keys:
        env["TB21_REPORT_HOOKS"] = "1" if (verify_hooks and requested_hooks(env)) else "0"

    return env, explicit_env_keys


def build_sglang_server_argv(
    spec: dict,
    *,
    args: argparse.Namespace | None = None,
    port: int,
    tp_size: int,
) -> list[str]:
    """Build `sglang.launch_server` CLI argv for a replica (supporting legacy & full V2 presets)."""
    if args is not None:
        apply_master_preset(args)
    explicit_env, _ = _collect_explicit_env_kv(spec, args)
    sp = _resolve_sparse_fields(spec, args, explicit_env)
    has_sparse = bool(sp["sparse_ckpt"])

    cli_model = getattr(args, "model_path", None) if args is not None else None
    model_path = str(cli_model) if cli_model else str(spec["model"])

    is_dspark = bool(spec.get("dspark", False))
    use_eagle = bool(_resolve_setting("eagle", spec, args)) and not is_dspark
    if args is not None and bool(getattr(args, "no_eagle", False)):
        use_eagle = False
    is_v2_mode = bool(_effective_preset_name(spec, args)) or use_eagle

    kv_dtype = str(
        _resolve_setting("kv_cache_dtype", spec, args)
        or ("bf16" if is_v2_mode else "fp8_e4m3")
    )

    cli_attn = getattr(args, "attn_backend", None) if args is not None else None
    spec_attn = spec.get("attn_backend")
    if cli_attn:
        attn_backend = str(cli_attn)
    elif spec_attn:
        attn_backend = str(spec_attn)
    else:
        attn_backend = "flashinfer"
    if has_sparse and attn_backend == "flashinfer" and not cli_attn:
        attn_backend = "fa3"

    max_running_resolved = _resolve_setting(
        "max_running_requests",
        spec,
        args,
        spec_key="max_running",
    )
    max_running = int(
        max_running_resolved
        if max_running_resolved is not None
        else (48 if is_dspark else 64)
    )
    chunk_resolved = _resolve_setting(
        "chunk_size",
        spec,
        args,
        spec_key="chunked_prefill",
    )
    chunk_prefill = int(chunk_resolved if chunk_resolved is not None else 16384)
    max_prefill_resolved = _resolve_setting("max_prefill_tokens", spec, args)
    max_prefill_tokens = int(
        max_prefill_resolved if max_prefill_resolved is not None else chunk_prefill
    )
    mem_frac_resolved = _resolve_setting("mem_frac", spec, args)
    mem_frac = float(
        mem_frac_resolved if mem_frac_resolved is not None else (0.80 if is_dspark else 0.85)
    )
    use_hicache = bool(spec.get("hicache", False))

    extra_args: list[str] = [str(x) for x in (spec.get("extra_args") or [])]
    if args is not None and getattr(args, "sglang_extra_arg", None):
        extra_args.extend(str(x) for x in args.sglang_extra_arg)

    mamba_ratio_resolved = _resolve_setting("mamba_ratio", spec, args)
    mamba_ratio: float | None = (
        float(mamba_ratio_resolved) if mamba_ratio_resolved is not None else None
    )
    mamba_max_states = int(_resolve_setting("mamba_max_states_per_path", spec, args) or -1)
    validate_mamba_full_memory_ratio(
        mamba_ratio, mamba_max_states_per_path=mamba_max_states, extra_args=extra_args, emit_warning=True
    )
    page_size = validate_page_size(_resolve_setting("page_size", spec, args, default=DEFAULT_PAGE_SIZE))

    argv = [
        SGLANG_PY,
        "-m",
        "sglang.launch_server",
        "--trust-remote-code",
        "--model-path",
        model_path,
        "--served-model-name",
        SERVED_NAME,
        "--tp-size",
        str(tp_size),
        "--kv-cache-dtype",
        kv_dtype,
        "--attention-backend",
        attn_backend,
        "--chunked-prefill-size",
        str(chunk_prefill),
    ]
    if page_size > 0 and not _has_cli_flag(extra_args, "--page-size"):
        argv.extend(["--page-size", str(page_size)])
    if is_v2_mode:
        argv.extend(["--dtype", "bfloat16", "--mm-feature-transport", "cpu"])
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
        ]
    )
    if mamba_ratio is not None:
        if not _has_cli_flag(extra_args, "--mamba-full-memory-ratio"):
            argv.extend(["--mamba-full-memory-ratio", str(mamba_ratio)])
    else:
        mamba_slots = int(spec.get("mamba_cache_size", 384 if is_dspark else 512))
        if not _has_cli_flag(extra_args, "--max-mamba-cache-size"):
            argv.extend(["--max-mamba-cache-size", str(mamba_slots)])

    if mamba_max_states > 0 and not _has_cli_flag(extra_args, "--mamba-max-states-per-path"):
        argv.extend(["--mamba-max-states-per-path", str(mamba_max_states)])

    if bool(_resolve_setting("enforce_disable_flashinfer_allreduce_fusion", spec, args)) and not _has_cli_flag(
        extra_args,
        "--enforce-disable-flashinfer-allreduce-fusion",
        "--enable-flashinfer-allreduce-fusion",
    ):
        argv.append("--enforce-disable-flashinfer-allreduce-fusion")

    if max_running > 0:
        argv.extend(["--max-running-requests", str(max_running)])

    tok_workers = int(_resolve_setting("tokenizer_worker_num", spec, args) or 0)
    if tok_workers > 0 and not _has_cli_flag(extra_args, "--tokenizer-worker-num"):
        argv.extend(["--tokenizer-worker-num", str(tok_workers)])

    detok_workers = int(getattr(args, "detokenizer_worker_num", 0) or 0) if args is not None else 0
    if detok_workers > 0 and not _has_cli_flag(extra_args, "--detokenizer-worker-num"):
        argv.extend(["--detokenizer-worker-num", str(detok_workers)])

    # CUDA graph batch-size schedule: explicit --cuda-graph-bs > --dense-cg-ladder > legacy --cuda-graph-max-bs
    explicit_cg_bs = getattr(args, "cuda_graph_bs", None) if args is not None else None
    dense_cg_ladder = bool(_resolve_setting("dense_cg_ladder", spec, args))
    if not _has_cli_flag(extra_args, "--cuda-graph-bs", "--cuda-graph-bs-decode"):
        if explicit_cg_bs is not None and str(explicit_cg_bs).strip():
            argv.extend(
                [
                    "--cuda-graph-bs",
                    *_parse_positive_int_list(explicit_cg_bs, flag="--cuda-graph-bs"),
                ]
            )
        elif dense_cg_ladder:
            argv.extend(["--cuda-graph-bs", *build_dense_cg_bs_list(max_running)])
        else:
            cg_max_bs = int(spec.get("cg_max_bs", 64 if is_dspark else 80))
            argv.extend(["--cuda-graph-max-bs", str(cg_max_bs)])

    # Prefill CUDA graph: opt-in --breakable-pcg-bs removes --disable-prefill-cuda-graph & passes --cuda-graph-bs-prefill
    pcg_bs_raw = _resolve_breakable_pcg_bs_raw(spec, args)
    allow_pcg_8192 = bool(getattr(args, "allow_pcg_8192", False)) if args is not None else False
    if pcg_bs_raw:
        extra_args = [a for a in extra_args if str(a) != "--disable-prefill-cuda-graph"]
        pcg_buckets, _ = validate_breakable_pcg_bs(
            pcg_bs_raw,
            allow_pcg_8192=allow_pcg_8192,
            emit_warning=True,
        )
        if not _has_cli_flag(extra_args, "--cuda-graph-bs-prefill"):
            argv.extend(["--cuda-graph-bs-prefill", *pcg_buckets])
    else:
        if not _has_cli_flag(extra_args, "--cuda-graph-bs-prefill", "--disable-prefill-cuda-graph"):
            argv.append("--disable-prefill-cuda-graph")

    if is_v2_mode:
        for flag, val in (
            ("--watchdog-timeout", "600"),
            ("--reasoning-parser", "qwen3"),
            ("--tool-call-parser", "qwen3_coder"),
        ):
            if not _has_cli_flag(extra_args, flag):
                argv.extend([flag, val])

    if bool(_resolve_setting("enable_priority_scheduling", spec, args)):
        for pflag in (
            "--enable-priority-scheduling",
            "--schedule-low-priority-values-first",
            "--disable-priority-preemption",
        ):
            if not _has_cli_flag(extra_args, pflag):
                argv.append(pflag)

    enable_prefill_delayer = (
        bool(getattr(args, "enable_prefill_delayer", False))
        or bool(spec.get("enable_prefill_delayer", False))
        if args is not None
        else bool(spec.get("enable_prefill_delayer", False))
    )
    if enable_prefill_delayer and not _has_cli_flag(extra_args, "--enable-prefill-delayer"):
        argv.append("--enable-prefill-delayer")

    argv.extend(
        [
            "--enable-metrics",
            "--enable-cache-report",
            "--mem-fraction-static",
            str(mem_frac),
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
        ]
    )
    if use_hicache:
        argv += ["--enable-hierarchical-cache"]
    if is_dspark:
        argv += [
            "--skip-server-warmup",
            "--speculative-algorithm",
            "DSPARK",
            "--speculative-draft-model-path",
            MODEL_DSPARK,
            "--speculative-draft-model-quantization",
            "unquant",
            "--speculative-draft-attention-backend",
            "flashinfer",
            "--speculative-dspark-block-size",
            "7",
            "--speculative-num-steps",
            "1",
            "--speculative-eagle-topk",
            "1",
        ]
    elif use_eagle:
        argv += [
            "--speculative-algorithm",
            "EAGLE",
            "--speculative-num-steps",
            "3",
            "--speculative-eagle-topk",
            "1",
            "--speculative-num-draft-tokens",
            "4",
        ]
        no_replayssm = bool(getattr(args, "no_replayssm_spec", False)) if args is not None else False
        if not no_replayssm:
            argv.append("--enable-linear-replayssm-spec")
    if extra_args:
        argv.extend(extra_args)
    return argv


def build_router_argv(
    *,
    rep_ports: list[int],
    backend_type: str,
    tok_path: str,
    log_dir: Path,
    args: argparse.Namespace | None = None,
    spec: dict | None = None,
    router_port: int = ROUTER_PORT,
    repo_dir: Path = REPO_DIR,
    router_python: str = VLLM_PY,
) -> list[str]:
    """Build `local_sticky_openai_router.py` CLI argv with optional passthrough & EDF priority."""
    if args is not None:
        apply_master_preset(args)
    routing_policy = (
        str(getattr(args, "routing_policy", None) or "session_least_kv")
        if args is not None
        else "session_least_kv"
    )
    router_argv = [
        router_python,
        "-u",
        str(Path(repo_dir) / ROUTER_SCRIPT),
        "--host",
        "127.0.0.1",
        "--port",
        str(router_port),
        "--backends",
        *[f"http://127.0.0.1:{p}" for p in rep_ports],
        "--backend-type",
        backend_type,
        "--history-think-mode",
        "field",
        "--routing-policy",
        routing_policy,
        "--tokenizer",
        tok_path,
        "--served-name",
        SERVED_NAME,
        "--max-model-len",
        "262144",
        "--stats-out",
        str(Path(log_dir) / "router_stats.json"),
        "--calls-jsonl",
        str(Path(log_dir) / "router_calls.jsonl"),
    ]
    if backend_type == "sglang":
        if bool(_resolve_setting("enable_input_ids_passthrough", spec, args)):
            router_argv.append("--enable-input-ids-passthrough")
        if bool(_resolve_setting("enable_edf_priority", spec, args)):
            router_argv.append("--enable-edf-priority")
    return router_argv


def build_router_env(
    *,
    repo_dir: Path = REPO_DIR,
    base_env: dict[str, str] | None = None,
) -> dict[str, str]:
    """Build clean router environment stripped of SGLang/vLLM worker hook env vars."""
    env = dict(os.environ if base_env is None else base_env)
    env.update(
        OMP_NUM_THREADS="2",
        OPENBLAS_NUM_THREADS="2",
        MKL_NUM_THREADS="2",
        RAYON_NUM_THREADS="2",
        TOKENIZERS_PARALLELISM="false",
        PYTHONPATH=str(repo_dir),
    )
    for k in _ROUTER_STRIP_ENV_KEYS:
        env.pop(k, None)
    env.pop("TB21_REPORT_HOOKS", None)
    return env


def build_tb21_driver_argv(
    *,
    out_dir: Path,
    arm: str,
    repeats: int,
    concurrency: int,
    args: argparse.Namespace | None = None,
    job: dict | None = None,
    spec: dict | None = None,
    router_port: int = ROUTER_PORT,
    repo_dir: Path = REPO_DIR,
    persist_e2e_root: Path = OUT_ROOT,
) -> list[str]:
    """Build `tb21_x5_driver.py` command line with 5x scaling guards, LPT order, CPU-heavy cap, and sparse metadata."""
    if args is not None:
        apply_master_preset(args)
    job_d = job or {}
    cmd = [
        HARBOR_PY,
        "-u",
        str(Path(repo_dir) / "scripts" / "tb21_x5_driver.py"),
        "--output",
        str(out_dir),
        "--arm-name",
        arm,
        "--repeats",
        str(int(repeats)),
        "--concurrency",
        str(int(concurrency)),
        "--router-port",
        str(int(router_port)),
    ]

    repeat_schedule = (
        job_d.get("repeat_schedule")
        or (getattr(args, "repeat_schedule", None) if args is not None else None)
        or "straggler_interleaved"
    )
    cmd += ["--repeat-schedule", str(repeat_schedule)]

    req_k_raw = job_d.get("straggler_wave_k")
    if req_k_raw is None and args is not None:
        req_k_raw = getattr(args, "straggler_wave_k", None)
    safe_k = compute_safe_straggler_wave_k(
        int(concurrency),
        int(repeats),
        requested_k=int(req_k_raw) if req_k_raw is not None else None,
        emit_warning=True,
    )
    cmd += ["--straggler-wave-k", str(safe_k)]

    if "max_concurrent_cpu_heavy" in job_d and job_d["max_concurrent_cpu_heavy"] is not None:
        max_cpu_heavy = int(job_d["max_concurrent_cpu_heavy"])
    else:
        max_cpu_heavy = int(_resolve_setting("max_concurrent_cpu_heavy", spec, args) or 0)
    if max_cpu_heavy > 0:
        cmd += ["--max-concurrent-cpu-heavy", str(max_cpu_heavy)]

    cpu_heavy_tasks = job_d.get("cpu_heavy_tasks") or (
        getattr(args, "cpu_heavy_tasks", None) if args is not None else None
    )
    if cpu_heavy_tasks:
        cmd += ["--cpu-heavy-tasks", *[str(t) for t in cpu_heavy_tasks]]

    task_order_arg = (
        job_d.get("task_order_file")
        if "task_order_file" in job_d
        else (getattr(args, "task_order_file", None) if args is not None else None)
    )
    order_path = resolve_task_order_file(
        task_order_arg,
        repo_dir=repo_dir,
        persist_e2e_root=persist_e2e_root,
    )
    if order_path is not None:
        cmd += ["--task-order-file", str(order_path)]

    explicit_env, _ = _collect_explicit_env_kv(spec, args)
    sp = _resolve_sparse_fields(spec, args, explicit_env)
    if sp["sparse_ckpt"]:
        cmd += ["--sparse-ckpt", str(sp["sparse_ckpt"])]
    if sp["sparse_arch"]:
        cmd += ["--sparse-arch", str(sp["sparse_arch"])]
    if sp["sparse_k"] is not None:
        cmd += ["--sparse-k", str(int(sp["sparse_k"]))]
    if sp["sparse_sink"] is not None:
        cmd += ["--sparse-sink", str(int(sp["sparse_sink"]))]
    if sp["sparse_local"] is not None:
        cmd += ["--sparse-local", str(int(sp["sparse_local"]))]
    dal_raw = (
        job_d["sparse_dense_above_len"]
        if "sparse_dense_above_len" in job_d and job_d["sparse_dense_above_len"] is not None
        else sp["sparse_dense_above_len"]
    )
    dal_val = validate_sparse_dense_above_len(dal_raw)
    if dal_val > 0:
        cmd += ["--sparse-dense-above-len", str(dal_val)]
    page_size_raw = (
        job_d["page_size"]
        if "page_size" in job_d and job_d["page_size"] is not None
        else _resolve_setting("page_size", spec, args, default=DEFAULT_PAGE_SIZE)
    )
    page_size_val = validate_page_size(page_size_raw)
    cmd += ["--page-size", str(page_size_val)]

    if job_d.get("task_names"):
        cmd += ["--task-names", *[str(t) for t in job_d["task_names"]]]
    return cmd


def resolve_arm_spec(arm: str, custom_spec: dict | None = None) -> dict:
    base = dict(ARM_SPECS.get(arm, {}))
    if custom_spec:
        base.update(custom_spec)
    if not base:
        raise ValueError(f"Unknown arm={arm!r} and no custom_arm_spec provided")
    return base


def detect_cluster_worker_crash(log_dir: Path | None, dp_size: int) -> str | None:
    """Scan SGLang replica logs in `log_dir` for fatal TP worker crash signatures."""
    if log_dir is None:
        return None
    for r_i in range(max(1, int(dp_size))):
        rp_log = log_dir / f"replica_{r_i}.log"
        crash_sig = detect_sglang_worker_crash(rp_log)
        if crash_sig is not None:
            return f"replica_{r_i} TP worker crashed: {crash_sig} (see {rp_log})"
    return None


def run_subprocess_with_worker_crash_watch(
    cmd: list[str],
    *,
    replica_log_paths: list[Path],
    poll_interval_s: float = 15.0,
) -> None:
    """Run a driver command while polling SGLang replica logs for crashed TP workers.

    If a TP rank dies while SGLang's HTTP front-end stays alive on /health, kill the
    driver process group immediately and raise RuntimeError so the master tears down
    the wedged cluster instead of stalling until trial timeouts.
    """
    if not replica_log_paths:
        subprocess.run(cmd, check=True)
        return
    for lp in replica_log_paths:
        crash_sig = detect_sglang_worker_crash(lp)
        if crash_sig is not None:
            raise RuntimeError(f"SGLang TP worker crashed before job start: {crash_sig} (see {lp})")

    def _terminate_watched_proc(p: subprocess.Popen) -> None:
        if p.poll() is not None:
            return
        try:
            os.killpg(p.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        except Exception:
            try:
                p.terminate()
            except Exception:
                pass
        try:
            p.wait(timeout=5.0)
            return
        except subprocess.TimeoutExpired:
            pass
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        except Exception:
            try:
                p.kill()
            except Exception:
                pass
        try:
            p.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            pass

    proc = subprocess.Popen(cmd, start_new_session=True)
    interval = max(0.05, float(poll_interval_s))
    try:
        while True:
            try:
                rc = proc.wait(timeout=interval)
            except subprocess.TimeoutExpired:
                for lp in replica_log_paths:
                    crash_sig = detect_sglang_worker_crash(lp)
                    if crash_sig is not None:
                        _terminate_watched_proc(proc)
                        raise RuntimeError(f"SGLang TP worker crashed during job: {crash_sig} (see {lp})")
                continue
            if rc != 0:
                for lp in replica_log_paths:
                    crash_sig = detect_sglang_worker_crash(lp)
                    if crash_sig is not None:
                        raise RuntimeError(
                            f"Command exited rc={rc} after SGLang TP worker crash: {crash_sig} (see {lp})"
                        )
                raise subprocess.CalledProcessError(rc, cmd)
            return
    except BaseException:
        _terminate_watched_proc(proc)
        raise


def resolve_runtime_python(preferred: str | Path, fallbacks: Sequence[str | Path] = ()) -> str:
    """Select an executable interpreter, preserving its venv symlink path."""
    candidates = (preferred, *fallbacks)
    for path in candidates:
        if Path(path).is_file() and os.access(path, os.X_OK):
            return str(path)
    raise FileNotFoundError(f"No executable Python on {HOST} among: {', '.join(map(str, candidates))}")


def preflight_check_arm_runtime(
    arm: str, spec: dict, model_path: str, args: argparse.Namespace | None, *, require_harbor: bool
) -> None:
    """Check staged files before allocating a replica or starting warmup."""
    if not Path(model_path).is_dir():
        raise FileNotFoundError(f"[{arm}] Missing model directory on {HOST}: {model_path}")
    if spec["backend"] != "sglang":
        return

    resolve_runtime_python(SGLANG_PY)
    if require_harbor:
        resolve_runtime_python(HARBOR_PY)
    explicit_env, _ = _collect_explicit_env_kv(spec, args)
    sparse = _resolve_sparse_fields(spec, args, explicit_env)
    ckpt_key = "SGLANG_QWEN38_SPARSE_CKPT"
    ckpt = explicit_env.get(ckpt_key, sparse["sparse_ckpt"] or os.environ.get(ckpt_key))
    required_files = [REPO_DIR / ROUTER_SCRIPT, REPO_DIR / TELEMETRY_SCRIPT]
    if ckpt:
        # Workers run with cwd=NVME_ROOT. Absolute staged paths pass through unchanged.
        required_files.append(NVME_ROOT / str(ckpt))
    for path in required_files:
        if not path.is_file():
            raise FileNotFoundError(f"[{arm}] Missing runtime file on {HOST}: {path}")


def start_arm_cluster(
    arm: str,
    run_tag: str,
    custom_spec: dict | None = None,
    reuse_pgids: list[int] | None = None,
    reuse_sparse_log_dir: Path | None = None,
    explicit_gpu_ids: list[int] | None = None,
    args: argparse.Namespace | None = None,
    *,
    require_harbor: bool = True,
) -> tuple[list[int], Path]:
    """Start (or attach to warm) `dp_size x TP=tp_size` replicas + sticky router on 127.0.0.1:18000."""
    spec = resolve_arm_spec(arm, custom_spec)
    backend = spec["backend"]
    cli_model = getattr(args, "model_path", None) if args is not None else None
    model_path = str(cli_model) if cli_model else str(spec["model"])
    preflight_check_arm_runtime(arm, spec, model_path, args, require_harbor=require_harbor)
    router_python = resolve_runtime_python(VLLM_PY, (SGLANG_PY,)) if backend == "sglang" else VLLM_PY
    is_sparse = bool(spec.get("sparse", False))
    cli_dp = getattr(args, "dp_size", None) if args is not None else None
    cli_tp = getattr(args, "tp_size", None) if args is not None else None
    dp_size = int(cli_dp) if cli_dp is not None else int(spec.get("dp_size", 4))
    tp_size = int(cli_tp) if cli_tp is not None else int(spec.get("tp_size", 2))
    needed_gpus = dp_size * tp_size
    healthy = get_healthy_gpus()
    avail_ids = explicit_gpu_ids if explicit_gpu_ids is not None else [idx for idx, _ in healthy]
    assert len(avail_ids) >= needed_gpus, (
        f"Need {needed_gpus} healthy GPUs ({dp_size}x{tp_size}) for {arm}, but node {HOST} only has {avail_ids}"
    )
    rep_ports = [BASE_REP_PORT + r for r in range(dp_size)]

    log_dir = OUT_ROOT / "server_logs" / f"{arm}_{run_tag}_{int(time.time())}"
    log_dir.mkdir(parents=True, exist_ok=True)
    procs: list[subprocess.Popen] = []
    pgids: list[int] = []
    sglang_rep_records: list[tuple[int, Path, dict[str, str]]] = []

    if reuse_pgids:
        log(f"Reusing already-warm replica PGIDs {reuse_pgids} for {arm} (dp={dp_size}, tp={tp_size})!")
        pgids.extend(reuse_pgids)
        backend_type = backend
        tok_path = model_path
    elif backend == "vllm":
        used = [u for _, u in healthy]
        if any(u > 1000 for u in used):
            log(f"WARNING: GPUs have memory in use before starting {arm}: {used}")
        hook_dir = ensure_sparse_sitecustomize()
        k_budget = int(spec.get("k_budget", 4096))
        ckpt_path = str(spec.get("ckpt", SPARSE_CKPT))
        max_seqs = int(spec.get("max_seqs", 80))
        max_batched = int(spec.get("max_batched_tokens", 16384))
        gpu_mem = float(spec.get("gpu_mem", 0.86))
        kv_dtype = str(spec.get("kv_cache_dtype", "auto"))
        kv_offload_gb = float(spec.get("kv_offload_gb", 0.0))
        build_dir = NVME_ROOT / "build"
        build_dir.mkdir(parents=True, exist_ok=True)

        for rep in range(dp_size):
            port = rep_ports[rep]
            gpus = ",".join(str(avail_ids[tp_size * rep + g]) for g in range(tp_size))
            ipc = NVME_ROOT / f"vllm-ipc-{arm}-{run_tag}-rep{rep}"
            if ipc.exists():
                shutil.rmtree(ipc, ignore_errors=True)
            ipc.mkdir(parents=True, exist_ok=True)
            croot = NVME_ROOT / "runtime_cache" / f"vllm_{arm}_dp{dp_size}tp{tp_size}_rep{rep}"
            for sub in ("home", "xdg", "flashinfer", "triton", "inductor"):
                (croot / sub).mkdir(parents=True, exist_ok=True)

            env = os.environ.copy()
            if kv_offload_gb > 0.0:
                # vLLM V1 OffloadingConnectorWorker requires expandable_segments NOT to be enabled
                env.pop("PYTORCH_CUDA_ALLOC_CONF", None)
            env.update(
                CUDA_VISIBLE_DEVICES=gpus,
                TMPDIR=str(ipc),
                VLLM_RPC_BASE_PATH=str(ipc),
                VLLM_WORKER_MULTIPROC_METHOD="spawn",
                HOME=str(croot / "home"),
                XDG_CACHE_HOME=str(croot / "xdg"),
                FLASHINFER_WORKSPACE_BASE=str(croot / "flashinfer"),
                TRITON_CACHE_DIR=str(croot / "triton"),
                TORCHINDUCTOR_CACHE_DIR=str(croot / "inductor"),
                MAX_JOBS="4",
                CMAKE_BUILD_PARALLEL_LEVEL="4",
                FLASHINFER_NVCC_THREADS="2",
                PYTHONPATH=f"{hook_dir}:{REPO_DIR}",
                SPARSE_BUILD_DIR=str(build_dir),
                SPARSE_SKIP_AUTOTUNE="1",
                PATH=f"/usr/local/cuda/bin:{os.environ.get('PATH', '')}",
            )
            if is_sparse:
                sdir = log_dir / f"sparse_stats_rep{rep}"
                sdir.mkdir(parents=True, exist_ok=True)
                env["SPARSEATTN_VLLM_CKPT"] = ckpt_path
                env["SPARSEATTN_VLLM_K"] = str(k_budget)
                env["SPARSEATTN_VLLM_STATS_DIR"] = str(sdir)
            else:
                env.pop("SPARSEATTN_VLLM_CKPT", None)
            for ek, ev in (spec.get("extra_env") or {}).items():
                env[str(ek)] = str(ev)

            argv = [
                VLLM_PY,
                "-m",
                "vllm.entrypoints.openai.api_server",
                "--model",
                model_path,
                "--served-model-name",
                SERVED_NAME,
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
                "--dtype",
                "bfloat16",
                "--kv-cache-dtype",
                kv_dtype,
                "--tensor-parallel-size",
                str(tp_size),
                "--max-model-len",
                "262144",
                "--gpu-memory-utilization",
                str(gpu_mem),
                "--max-num-seqs",
                str(max_seqs),
                "--max-num-batched-tokens",
                str(max_batched),
                "--enable-chunked-prefill",
                "--enable-prefix-caching",
                "--language-model-only",
                "--generation-config",
                "auto",
                "--mamba-ssm-cache-dtype",
                "float32",
                "--gdn-prefill-backend",
                "triton",
                "--reasoning-parser",
                "qwen3",
                "--enable-prompt-tokens-details",
            ]
            if kv_offload_gb > 0.0:
                argv += [
                    "--kv-offloading-size",
                    str(kv_offload_gb),
                    "--kv-offloading-backend",
                    str(spec.get("kv_offloading_backend", "native")),
                ]
            if is_sparse:
                cg_mode = str(spec.get("cudagraph_mode", "PIECEWISE"))
                argv += ["--compilation-config", json.dumps({"cudagraph_mode": cg_mode})]
            if spec.get("extra_args"):
                argv.extend(str(x) for x in spec["extra_args"])

            lf = (log_dir / f"replica_{rep}.log").open("w")
            p = subprocess.Popen(
                argv,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=lf,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                cwd=str(NVME_ROOT),
            )
            procs.append(p)
        backend_type = "vllm"
        tok_path = model_path

    elif backend == "sglang":
        used = [u for _, u in healthy]
        if any(u > 1000 for u in used):
            log(f"WARNING: GPUs have memory in use before starting {arm}: {used}")
        hook_dir = ensure_sglang_sitecustomize(log_dir / "boot_hooks")

        for rep in range(dp_size):
            port = rep_ports[rep]
            gpus = ",".join(str(avail_ids[tp_size * rep + g]) for g in range(tp_size))
            legacy_croot = NVME_ROOT / "runtime_cache" / f"sglang_{arm}_dp{dp_size}tp{tp_size}_rep{rep}"
            shared_croot = NVME_ROOT / "runtime_cache" / f"sglang_shared_rep{rep}"
            croot = legacy_croot if (legacy_croot / "flashinfer" / ".cache").exists() else shared_croot
            for sub in ("home", "xdg", "flashinfer", "triton", "inductor", "deepgemm"):
                (croot / sub).mkdir(parents=True, exist_ok=True)

            env, _ = build_sglang_server_env(
                spec,
                args=args,
                gpus=gpus,
                croot=croot,
                hook_dir=hook_dir,
                repo_dir=REPO_DIR,
                nvme_root=NVME_ROOT,
                log_dir=log_dir,
                rep_idx=rep,
            )
            argv = build_sglang_server_argv(
                spec,
                args=args,
                port=port,
                tp_size=tp_size,
            )

            rep_log_path = log_dir / f"replica_{rep}.log"
            lf = rep_log_path.open("w")
            p = subprocess.Popen(
                argv,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=lf,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                cwd=str(NVME_ROOT),
            )
            procs.append(p)
            sglang_rep_records.append((rep, rep_log_path, env))
        backend_type = "sglang"
        tok_path = model_path
    else:
        raise ValueError(f"Unknown backend={backend!r} for arm={arm}")

    router_argv = build_router_argv(
        rep_ports=rep_ports,
        backend_type=backend_type,
        tok_path=tok_path,
        log_dir=log_dir,
        args=args,
        spec=spec,
        router_port=ROUTER_PORT,
        repo_dir=REPO_DIR,
        router_python=router_python,
    )
    router_env = build_router_env(repo_dir=REPO_DIR)
    rlf = (log_dir / "router.log").open("w")
    rproc = subprocess.Popen(
        router_argv,
        env=router_env,
        stdin=subprocess.DEVNULL,
        stdout=rlf,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    procs.append(rproc)
    pgids.extend(p.pid for p in procs)

    try:
        log(f"Waiting for {arm} (DP={dp_size} x TP={tp_size}) cluster + router to become healthy...")
        t0 = time.time()
        deadline = t0 + 1800
        while True:
            for i, p in enumerate(procs):
                if p.poll() is not None:
                    tails = []
                    for r_i in range(dp_size):
                        rp_log = log_dir / f"replica_{r_i}.log"
                        if rp_log.exists():
                            tails.append(f"--- rep{r_i} ---\n{rp_log.read_text(errors='replace')[-1500:]}")
                    tailr = (log_dir / "router.log").read_text(errors="replace")[-1200:] if (log_dir / "router.log").exists() else ""
                    raise RuntimeError(
                        f"Process idx={i} died (rc={p.returncode}) starting {arm}!\n"
                        + "\n".join(tails)
                        + f"\n--- router ---\n{tailr}"
                    )
            for pg in reuse_pgids or []:
                if not Path(f"/proc/{pg}").exists():
                    raise RuntimeError(f"Reused PGID {pg} is not alive when starting {arm}!")
            if backend == "sglang":
                crash_msg = detect_cluster_worker_crash(log_dir, dp_size)
                if crash_msg is not None:
                    raise RuntimeError(f"Fatal SGLang TP worker crash while starting {arm}: {crash_msg}")
            try:
                h = http_json(f"http://127.0.0.1:{ROUTER_PORT}/health", timeout=5)
                if h.get("ok"):
                    break
            except Exception:
                pass
            if time.time() > deadline:
                raise RuntimeError(f"Timeout waiting for {arm} cluster health")
            time.sleep(4)

        log(f"{arm} (DP={dp_size} x TP={tp_size}) healthy in {time.time() - t0:.1f}s! Running warmup & verification probes across all {dp_size} replicas...")

        # 1. Multi-turn arithmetic + preserved `<think>` verification on ALL `dp_size` replicas
        for rep_idx in range(dp_size):
            rep_nonce = f"WARM_{rep_idx}"
            msgs = [
                {"role": "system", "content": f"You are a helpful coding assistant. [{rep_nonce}]"},
                {"role": "user", "content": "Compute 17 * 23 and reply with just the integer."},
            ]
            r1 = http_json(
                f"http://127.0.0.1:{ROUTER_PORT}/v1/chat/completions",
                method="POST",
                body={"model": SERVED_NAME, "messages": msgs, "max_tokens": 1024, "temperature": 0.0},
            )
            m1 = r1["choices"][0]["message"]
            c1_text = m1.get("content") or ""
            rc_text = m1.get("reasoning_content") or ""
            assert len(rc_text) > 5, f"{arm}: empty reasoning_content on warmup {rep_nonce}: {m1}"
            assert "391" in c1_text, f"{arm}: arithmetic gate failed on turn 1 ({rep_nonce}, got content={c1_text!r})"
            msgs2 = msgs + [
                {"role": "assistant", "content": c1_text, "reasoning_content": rc_text},
                {"role": "user", "content": "Add 9 to that number and reply with just the integer."},
            ]
            r2 = http_json(
                f"http://127.0.0.1:{ROUTER_PORT}/v1/chat/completions",
                method="POST",
                body={"model": SERVED_NAME, "messages": msgs2, "max_tokens": 1024, "temperature": 0.0},
            )
            c2_text = r2["choices"][0]["message"].get("content") or ""
            assert "400" in c2_text, f"{arm}: multi-turn arithmetic gate failed on turn 2 ({rep_nonce}, got content={c2_text!r})"
        log(f"[{arm}] Multi-turn arithmetic + preserved-<think> gate PASSED (391 -> 400) across all {dp_size} replicas!")

        # 2. >10K distant-needle retrieval + live sparse decode telemetry check across ALL `dp_size` replicas
        pad_head = "def helper_fn(x):\n    return x * 2 + 1\n" * 150
        needle = "\n# CRITICAL AUDIT PASSKEY: 739184\n"
        pad_tail = "def helper_fn(x):\n    return x * 2 + 1\n" * 520
        for rep_idx in range(dp_size):
            rep_nonce = f"NEEDLE_PROBE_{rep_idx}"
            rp = http_json(
                f"http://127.0.0.1:{ROUTER_PORT}/v1/chat/completions",
                method="POST",
                body={
                    "model": SERVED_NAME,
                    "messages": [
                        {"role": "system", "content": f"Code auditor [{rep_nonce}]"},
                        {
                            "role": "user",
                            "content": (
                                f"{pad_head}{needle}{pad_tail}\n"
                                "Reply with ONLY the 6-digit CRITICAL AUDIT PASSKEY followed by the integers "
                                "from 1 to 80 separated by single spaces. Do not overthink."
                            ),
                        },
                    ],
                    "max_tokens": 4096,
                    "temperature": 0.0,
                },
            )
            mp = rp["choices"][0]["message"]
            cp_text = mp.get("content") or ""
            assert "739184" in cp_text, f"{arm}: >10K distant-needle gate failed on {rep_nonce}! content={cp_text[:250]!r}"
        log(f"[{arm}] >10K distant-needle retrieval gate PASSED (739184) across all {dp_size} replicas!")

        # 3. Production stochastic sampling gate (`temperature=1.0, top_p=0.95, top_k=20`, `ignore_eos=False`)
        # Catches speculative/sampling kernel divergences (e.g. eager AcceptSampling vs folded greedy) at startup!
        for rep_idx in range(dp_size):
            rep_nonce = f"STOCH_PROBE_{rep_idx}"
            rs = http_json(
                f"http://127.0.0.1:{ROUTER_PORT}/v1/chat/completions",
                method="POST",
                body={
                    "model": SERVED_NAME,
                    "messages": [
                        {"role": "system", "content": f"Helpful coding assistant [{rep_nonce}]"},
                        {"role": "user", "content": "Compute 19 * 21 and reply with just the integer."},
                    ],
                    "max_tokens": 1024,
                    "temperature": 1.0,
                    "top_p": 0.95,
                    "top_k": 20,
                },
                timeout=240,
            )
            cs_text = rs["choices"][0]["message"].get("content") or ""
            assert "399" in cs_text, f"{arm}: stochastic sampling gate failed on {rep_nonce}! content={cs_text!r}"
        log(f"[{arm}] Production stochastic sampling gate (temp=1.0, top_p=0.95, top_k=20) PASSED across all {dp_size} replicas!")

        if backend == "sglang" and sglang_rep_records:
            verify_hooks = bool(getattr(args, "verify_hooks", True)) if args is not None else True
            for rep_idx, rep_log_path, rep_env in sglang_rep_records:
                verify_sglang_boot_patches(
                    f"{arm}:dp{rep_idx}",
                    rep_env,
                    rep_log_path,
                    tp_size=tp_size,
                    verify_hooks=verify_hooks,
                    expected_model_path=model_path,
                )
            expected_hooks = sorted(requested_hooks(sglang_rep_records[0][2]))
            log(
                f"[{arm}] SGLang boot patch verification PASSED across all {len(sglang_rep_records)} "
                f"replicas (verify_hooks={verify_hooks}, expected_hooks={expected_hooks})!"
            )

        if backend == "vllm" and is_sparse:
            stats_base = reuse_sparse_log_dir if reuse_sparse_log_dir is not None else log_dir
            stat_files = sorted(glob.glob(str(stats_base / "sparse_stats_rep*" / "sparse_vllm_rank0_*.json")))
            assert len(stat_files) >= dp_size, f"Expected {dp_size} sparse_vllm_rank0 stats JSONs in {stats_base}, got {stat_files}"
            step_counts = []
            for sf in stat_files:
                sd = json.loads(Path(sf).read_text())
                steps = int(sd.get("pure_sparse_decode_steps") or 0)
                assert steps >= 50, f"Expected pure_sparse_decode_steps >= 50, got {sd}"
                step_counts.append(steps)
            log(f"Verified live vLLM Sparse decode telemetry across all {dp_size} replicas: pure_sparse_decode_steps={step_counts}")

        http_json(f"http://127.0.0.1:{ROUTER_PORT}/reset_stats", method="POST", body={})
        return pgids, log_dir
    except Exception:
        stop_pgids(pgids)
        raise


def _read_telemetry_brief(telem_dir: Path) -> dict | None:
    tsum = telem_dir / "telemetry_summary.json"
    if not tsum.exists():
        return None
    try:
        td = json.loads(tsum.read_text())
        return {
            "gpu_hw": {
                k: v
                for k, v in (td.get("gpu_hw") or {}).items()
                if k != "latest_per_gpu"
            },
            "engine_internals": td.get("engine_internals"),
            "sparse_kernel_internals": td.get("sparse_kernel_internals") or None,
            "bottleneck_diagnosis": td.get("bottleneck_diagnosis"),
        }
    except Exception:
        return None


def refresh_scoreboard() -> dict:
    board: dict[str, dict] = {
        "tb21_x5": {},
        "swepro_x5": {},
        "serving_tput": {},
        "updated_at": time.time(),
    }
    if (OUT_ROOT / "tb21_x5").is_dir():
        for arm_dir in sorted((OUT_ROOT / "tb21_x5").iterdir()):
            tb_f = arm_dir / "final_summary.json"
            if tb_f.exists():
                d = json.loads(tb_f.read_text())
                rs = d.get("router_stats") or {}
                board["tb21_x5"][arm_dir.name] = {
                    "avg_at_5_pct": d.get("avg_at_5_pct"),
                    "std_pct": d.get("std_across_5_repeats_pct"),
                    "pass_at_5_pct": d.get("pass_at_5_pct"),
                    "e2e_wall_min": d.get("e2e_wall_min"),
                    "llm_busy_wall_min": round(float(rs.get("llm_busy_wall_s") or 0.0) / 60.0, 2),
                    "e2e_output_tok_s": d.get("e2e_output_tok_per_s"),
                    "llm_busy_output_tok_s": rs.get("effective_output_tok_s_over_busy"),
                    "prefix_cache_hit_rate": rs.get("prefix_cache_hit_rate"),
                    "total_completion_tokens": rs.get("total_completion_tokens"),
                    "n_exceptions": d.get("n_exceptions"),
                    "exception_types": d.get("exception_types"),
                    "solved_by_trial_duration_sec": d.get("solved_by_trial_duration_sec"),
                    "solved_by_wall_clock_min": d.get("solved_by_wall_clock_min"),
                    "telemetry": _read_telemetry_brief(arm_dir / "telemetry"),
                }
    if (OUT_ROOT / "swepro_x5").is_dir():
        for arm_dir in sorted((OUT_ROOT / "swepro_x5").iterdir()):
            sw_final = arm_dir / "final_summary.json"
            sw_roll = arm_dir / "rollout_summary.json"
            if sw_final.exists():
                d = json.loads(sw_final.read_text())
                rs = d.get("router_stats") or {}
                board["swepro_x5"][arm_dir.name] = {
                    "phase": "graded",
                    "avg_at_5_pct": d.get("avg_at_5_pct"),
                    "std_pct": d.get("std_across_5_repeats_pct"),
                    "pass_at_5_pct": d.get("pass_at_5_pct"),
                    "rollout_wall_min": d.get("rollout_wall_min"),
                    "e2e_output_tok_s": d.get("e2e_output_tok_per_s"),
                    "llm_busy_output_tok_s": rs.get("effective_output_tok_s_over_busy"),
                    "prefix_cache_hit_rate": rs.get("prefix_cache_hit_rate"),
                    "total_completion_tokens": d.get("total_completion_tokens"),
                    "max_prompt_tokens": d.get("max_prompt_tokens_observed"),
                    "telemetry": _read_telemetry_brief(arm_dir / "telemetry"),
                }
            elif sw_roll.exists():
                d = json.loads(sw_roll.read_text())
                rs = d.get("router_stats") or {}
                board["swepro_x5"][arm_dir.name] = {
                    "phase": "rollout_complete_pending_grade",
                    "rollout_wall_min": d.get("rollout_wall_min"),
                    "e2e_output_tok_s": d.get("e2e_output_tok_per_s"),
                    "llm_busy_output_tok_s": rs.get("effective_output_tok_s_over_busy"),
                    "prefix_cache_hit_rate": rs.get("prefix_cache_hit_rate"),
                    "total_completion_tokens": d.get("total_completion_tokens"),
                    "max_prompt_tokens": d.get("max_prompt_tokens_observed"),
                    "telemetry": _read_telemetry_brief(arm_dir / "telemetry"),
                }
    if (OUT_ROOT / "serving_tput").is_dir():
        for tf in sorted((OUT_ROOT / "serving_tput").glob("*.json")):
            if tf.name.endswith(".tmp"):
                continue
            try:
                d = json.loads(tf.read_text())
                board["serving_tput"][tf.stem] = {
                    "cells": d.get("cells", []),
                    "telemetry": _read_telemetry_brief(OUT_ROOT / "serving_tput" / f"{tf.stem}_telemetry"),
                }
            except Exception:
                pass
    atomic_json(SCOREBOARD_JSON, board)
    return board


def spawn_swepro_grading_worker(arms: list[str], repeats: int, grade_workers: int) -> subprocess.Popen:
    """Launch low-priority CPU grading across `arms` in the background so GPUs keep running tail jobs!"""
    log_path = OUT_ROOT / f"bg_swepro_grading_{HOST}.log"
    py_snippet = (
        "import glob, os, shutil, subprocess, sys; from pathlib import Path\n"
        "if len(glob.glob('/tmp/pdw/swepro/images/*/.prepared.json')) < 50:\n"
        "    print('[bg_grade] Local /tmp/pdw/swepro/images not ready yet; skipping bg grade on this host', flush=True)\n"
        "    sys.exit(0)\n"
        f"arms = {arms!r}\n"
        f"out_root = Path({str(OUT_ROOT)!r})\n"
        f"driver = {str(REPO_DIR / 'scripts' / 'swepro_x5_driver.py')!r}\n"
        "for arm in arms:\n"
        "    od = out_root / 'swepro_x5' / arm\n"
        "    if not (od / 'rollout_summary.json').exists() or (od / 'final_summary.json').exists():\n"
        "        continue\n"
        "    lk = od / '.grade.lockdir'\n"
        "    try:\n"
        "        os.mkdir(lk)\n"
        "    except FileExistsError:\n"
        "        continue\n"
        "    try:\n"
        f"        subprocess.run([sys.executable, '-u', driver, '--output', str(od), '--arm-name', arm, '--repeats', '{repeats}', '--grade-workers', '{grade_workers}', '--phase', 'grade'], check=False)\n"
        "    finally:\n"
        "        shutil.rmtree(lk, ignore_errors=True)\n"
    )
    lf = log_path.open("a")
    proc = subprocess.Popen(
        ["nice", "-n", "10", CPU_PY, "-u", "-c", py_snippet],
        stdin=subprocess.DEVNULL,
        stdout=lf,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    log(f"Spawned background SWE-bench Pro CPU grading worker PID={proc.pid} for arms={arms} (workers={grade_workers})")
    return proc


def start_telemetry_sidecar(
    telem_dir: Path,
    job_id: str,
    arm: str,
    dp_size: int,
    active_log_dir: Path | None,
    gpu_ids: list[int] | None = None,
) -> subprocess.Popen | None:
    script = REPO_DIR / TELEMETRY_SCRIPT
    if not script.exists():
        return None
    telem_dir.mkdir(parents=True, exist_ok=True)
    rep_ports = [str(BASE_REP_PORT + r) for r in range(dp_size)]
    sdirs = sorted(glob.glob(str(active_log_dir / "sparse_stats_rep*"))) if active_log_dir is not None else []
    cmd = [
        resolve_runtime_python(CPU_PY, (sys.executable,)),
        "-u",
        str(script),
        "--out-dir",
        str(telem_dir),
        "--job-id",
        job_id,
        "--arm",
        arm,
        "--router-port",
        str(ROUTER_PORT),
        "--replica-ports",
        *rep_ports,
    ]
    if gpu_ids:
        cmd += ["--gpu-ids", *[str(g) for g in gpu_ids]]
    if sdirs:
        cmd += ["--sparse-stats-dirs", *sdirs]
    lf = (telem_dir / "telemetry.log").open("a")
    return subprocess.Popen(
        cmd,
        stdin=subprocess.DEVNULL,
        stdout=lf,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )


def stop_telemetry_sidecar(proc: subprocess.Popen | None) -> None:
    if proc is None or proc.poll() is not None:
        return
    try:
        proc.terminate()
        proc.wait(timeout=10)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass


def print_queue_status(queue_path: Path) -> None:
    if not queue_path.exists():
        print(f"Queue file {queue_path} does not exist yet.")
        return
    q = json.loads(queue_path.read_text())
    jobs = q.get("jobs", [])
    counts: dict[str, int] = {}
    for j in jobs:
        counts[j.get("state", "unknown")] = counts.get(j.get("state", "unknown"), 0) + 1
    print(f"=== Dynamic Queue ({queue_path}) | summary={counts} ===")
    for idx, j in enumerate(jobs):
        dur = f"{j['elapsed_min']:.1f}m" if "elapsed_min" in j else "-"
        print(f"  [{idx:02d}] {j.get('state','?'):8s} | {j['id']:38s} | kind={j['kind']:18s} | arm={str(j.get('arm','-')):28s} | dur={dur}")


def build_arg_parser() -> argparse.ArgumentParser:
    ap = _MasterArgumentParser()
    ap.add_argument("--queue-file", type=str, default=str(QUEUE_JSON))
    ap.add_argument("--queue-status", action="store_true")
    ap.add_argument("--init-queue", action="store_true")
    ap.add_argument("--reset-queue", action="store_true", help="Overwrite queue file with fresh default jobs")
    ap.add_argument("--append-job", type=str, default=None, help="JSON dict of job to append at tail of live queue")
    ap.add_argument("--insert-next", type=str, default=None, help="JSON dict of job to insert right after active job")
    ap.add_argument("--skip-job", type=str, default=None, help="Job ID to mark skipped")
    ap.add_argument("--retry-failed", action="store_true", help="Reset any failed jobs back to pending")
    ap.add_argument("--reset-all-running", action="store_true", help="Reset interrupted running jobs across any host on Slurm afterany handoff")
    ap.add_argument(
        "--preset",
        choices=sorted(LAUNCHER_PRESETS.keys()),
        default=None,
        help=(
            "Optional convenience preset (e.g. 'v2_clean_tb21' enables full H200-verified V2 fastpath + "
            "GDN verify/commit env bundle, UnifiedRadixCache/Mamba scheduler patches, --page-size 64, "
            "--mamba-max-states-per-path 1, --mamba-full-memory-ratio 0.30, --tokenizer-worker-num 2, "
            "dense CG ladder, EAGLE MTP3, --enable-priority-scheduling, --enable-input-ids-passthrough, "
            "--enable-edf-priority, --max-concurrent-cpu-heavy 8, and 2x(TP=4) 5x scaling defaults while "
            "preserving explicit overrides)"
        ),
    )
    ap.add_argument("--arms", nargs="+", default=None)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument(
        "--concurrency",
        type=int,
        default=None,
        help=(
            f"Default TB2.1 concurrency ({LEGACY_DEFAULT_TB21_CONCURRENCY} legacy DP=4xTP=2, "
            f"or {V2_CLEAN_TB21_DEFAULT_CONCURRENCY} under --preset v2_clean_tb21 for 2x(TP=4))"
        ),
    )
    ap.add_argument("--swepro-concurrency", type=int, default=136, help="Default SWE-Pro Phase 1 rollout concurrency")
    ap.add_argument("--smoke-only", action="store_true")
    ap.add_argument("--smoke-first-arm", action="store_true")
    ap.add_argument("--reuse-first-arm-pgids", type=int, nargs="*", default=None)
    ap.add_argument("--reuse-sparse-log-dir", type=str, default=None)
    ap.add_argument("--skip-tb21", action="store_true")
    ap.add_argument("--skip-swepro", action="store_true")

    # SGLang serving & V2 fastpath controls
    ap.add_argument("--model-path", type=str, default=None, help="Optional model directory override")
    ap.add_argument("--dp-size", type=int, default=None, help="Optional DP replica count override (e.g. 2 for 2x(TP=4))")
    ap.add_argument("--tp-size", type=int, default=None, help="Optional TP size per replica override (e.g. 4 for 2x(TP=4))")
    ap.add_argument("--kv-cache-dtype", type=str, default=None, help="SGLang --kv-cache-dtype override (bf16 under V2, fp8_e4m3 legacy)")
    ap.add_argument("--attn-backend", type=str, default=None, help="SGLang --attention-backend override (auto-selects fa3 when sparse)")
    ap.add_argument("--chunk-size", type=int, default=None, help="SGLang --chunked-prefill-size override (32768 under V2)")
    ap.add_argument("--max-prefill-tokens", type=int, default=None, help="SGLang --max-prefill-tokens override (32768 under V2)")
    ap.add_argument("--max-running-requests", type=int, default=None, help="SGLang --max-running-requests override (36 under V2)")
    ap.add_argument("--mem-frac", type=float, default=None, help="SGLang --mem-fraction-static override (0.80 under V2)")
    ap.add_argument(
        "--page-size",
        type=int,
        default=None,
        help=(
            f"SGLang KV cache --page-size (default {DEFAULT_PAGE_SIZE} overall and {V2_CLEAN_TB21_PAGE_SIZE} "
            "under --preset v2_clean_tb21 for P64 DG_MQA / FA3 parity; pass 0 to omit from SGLang launch_server)"
        ),
    )
    ap.add_argument(
        "--mamba-ratio",
        "--mamba-full-memory-ratio",
        dest="mamba_ratio",
        type=float,
        default=None,
        help="SGLang Mamba pool ratio (v2_clean_tb21 preset default 0.30). Warn below 0.20 with "
             "--mamba-max-states-per-path 1, or below 0.25 with other caps.",
    )
    ap.add_argument(
        "--mamba-max-states-per-path",
        type=int,
        default=None,
        help="SGLang UnifiedRadixCache --mamba-max-states-per-path (1 under --preset v2_clean_tb21 for 54x eviction reduction; <=0 omits)",
    )
    ap.add_argument(
        "--tokenizer-worker-num",
        type=int,
        default=None,
        help="SGLang --tokenizer-worker-num (2 under --preset v2_clean_tb21 / --enable-input-ids-passthrough for +4 GiB TP0 VRAM)",
    )
    ap.add_argument("--detokenizer-worker-num", type=int, default=0, help="Optional SGLang --detokenizer-worker-num (passed when > 0)")
    ap.add_argument(
        "--enforce-disable-flashinfer-allreduce-fusion",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Pass SGLang --enforce-disable-flashinfer-allreduce-fusion anti-drift flag (on under --preset v2_clean_tb21)",
    )
    ap.add_argument(
        "--dense-cg-ladder",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Emit dense decode --cuda-graph-bs ladder clipped to --max-running-requests (on under --preset v2_clean_tb21)",
    )
    ap.add_argument("--cuda-graph-bs", type=str, default=None, help="Explicit decode --cuda-graph-bs list (overrides --dense-cg-ladder)")
    ap.add_argument("--eagle", action=argparse.BooleanOptionalAction, default=None, help="Enable/disable EAGLE/MTP3 speculative decoding (on under --preset v2_clean_tb21)")
    ap.add_argument("--no-replayssm-spec", action="store_true", default=False, help="Omit --enable-linear-replayssm-spec with EAGLE")
    ap.add_argument(
        "--verify-hooks",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Set TB21_REPORT_HOOKS=1 when hooks are requested and fail startup if any TP rank misses [tb21_hooks] activation markers (default: on)",
    )

    # V2 fastpath & scheduler patch env toggles
    ap.add_argument("--v2-speed-bundle", action=argparse.BooleanOptionalAction, default=None, help="Enable full H200-verified V2 fastpath + GDN verify/commit env bundle")
    ap.add_argument(
        "--mtp-fp8-draft",
        choices=["off", "all", "layer_only", "lm_head_only"],
        default=None,
        help="Override SGLANG_FASTPATH_MTP_FP8_DRAFT mode (defaults to 'layer_only' under V2 bundle)",
    )
    ap.add_argument("--enable-gdn-short-extend", action=argparse.BooleanOptionalAction, default=False, help="Opt-in SGLANG_GDN_SHORT_EXTEND=1 and SGLANG_GDN_SHORT_EXTEND_V3=1")
    ap.add_argument("--force-stream-interval", type=int, default=None, help="Set SGLANG_FORCE_STREAM_INTERVAL=<N> when > 0 (100000 under V2)")
    ap.add_argument("--mamba-skip-decode-lock", action=argparse.BooleanOptionalAction, default=None, help="Set SGLANG_OPT_MAMBA_SKIP_DECODE_LOCK=1 (on under V2)")
    ap.add_argument("--unified-radix-syncfree-evict", action=argparse.BooleanOptionalAction, default=None, help="Set SGLANG_UNIFIED_RADIX_SYNCFREE_EVICT=1 (on under V2)")
    ap.add_argument("--unified-radix-single-walk", action=argparse.BooleanOptionalAction, default=None, help="Set SGLANG_UNIFIED_RADIX_SINGLE_WALK=1 (on under V2)")
    ap.add_argument("--mamba-fix-branching-double-miss", action=argparse.BooleanOptionalAction, default=None, help="Set SGLANG_MAMBA_FIX_BRANCHING_DOUBLE_MISS=1 (on under V2)")
    ap.add_argument(
        "--enable-prefill-delayer",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Opt-in: set SGLANG_PREFILL_DELAYER_FIX=1 and pass --enable-prefill-delayer to SGLang (default off)",
    )
    ap.add_argument(
        "--enable-priority-scheduling",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Pass --enable-priority-scheduling --schedule-low-priority-values-first --disable-priority-preemption (on under V2)",
    )

    # Sparse attention CLI controls (supports both w8b_r8 d32_s3 K=3072 sink=1024 local=512 & L4 d128_s1 K=2048 sink=4 local=124)
    ap.add_argument("--sparse-ckpt", type=str, default=None, help="Optional sparse indexer checkpoint path (sets SGLANG_QWEN38_SPARSE_CKPT)")
    ap.add_argument(
        "--sparse-arch",
        choices=sorted(SPARSE_ARCH_ENV.keys()),
        default=None,
        help="Sparse architecture env profile: 'd32_s3' (w8b_r8 D32 FP8 WGMMA_V3 + C2F + s3_ar) or 'd128_s1' (L4 D128 + shift=1)",
    )
    ap.add_argument("--sparse-k", type=int, default=None, help="Sparse Top-K token budget (SGLANG_QWEN38_SPARSE_K, e.g. 3072 or 2048)")
    ap.add_argument("--sparse-sink", type=int, default=None, help="Sparse attention sink tokens (SGLANG_SPARSE_SINK_TOKENS, e.g. 4 or 1024)")
    ap.add_argument("--sparse-local", type=int, default=None, help="Sparse attention local window (SGLANG_SPARSE_LOCAL_WINDOW, e.g. 124 or 512)")
    ap.add_argument(
        "--sparse-dense-above-len",
        type=int,
        default=None,
        help="Optional SGLANG_SPARSE_DENSE_ABOVE_LEN=<N> threshold (default 0 = pure sparse; >0 falls back to dense above length N)",
    )

    # Opt-in breakable Prefill CUDA Graph controls (with 8192 regression guard)
    ap.add_argument(
        "--breakable-pcg-bs",
        type=str,
        default="",
        help=(
            "Opt-in space/comma-separated buckets for breakable Prefill CUDA Graph (e.g. '64 128 256 512 1024 2048 4096'; "
            "default empty -> --disable-prefill-cuda-graph). Non-empty removes --disable-prefill-cuda-graph, passes "
            "--cuda-graph-bs-prefill, sets SGLANG_FIX_BREAKABLE_PCG_GDN=1, and warns/guards against >= 8192 (+15.6%% / +4.24GB VRAM)"
        ),
    )
    ap.add_argument(
        "--enable-breakable-pcg-fix",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Override SGLANG_FIX_BREAKABLE_PCG_GDN=1 (auto-enabled when --breakable-pcg-bs is non-empty)",
    )
    ap.add_argument(
        "--allow-pcg-8192",
        action="store_true",
        default=False,
        help="Allow >= 8192 buckets in --breakable-pcg-bs despite +15.6%% latency / +4.24GB VRAM regression (still warns)",
    )

    # Router & 5x scaling / TB2.1 driver flags
    ap.add_argument(
        "--routing-policy",
        choices=["session_least_kv", "session_hash", "prefix_hash"],
        default="session_least_kv",
        help="Sticky router routing policy (default: session_least_kv)",
    )
    ap.add_argument(
        "--enable-input-ids-passthrough",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Forward --enable-input-ids-passthrough to local_sticky_openai_router.py (on under --preset v2_clean_tb21)",
    )
    ap.add_argument(
        "--enable-edf-priority",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Forward --enable-edf-priority to local_sticky_openai_router.py (on under --preset v2_clean_tb21)",
    )
    ap.add_argument(
        "--repeat-schedule",
        choices=["straggler_interleaved", "interleaved", "grouped"],
        default="straggler_interleaved",
        help="Repeat expansion policy forwarded to tb21_x5_driver.py (default: straggler_interleaved)",
    )
    ap.add_argument(
        "--straggler-wave-k",
        type=int,
        default=None,
        help="Top-K heavy tasks round-robined first under straggler_interleaved (auto-guarded <= floor(concurrency/repeats))",
    )
    ap.add_argument(
        "--max-concurrent-cpu-heavy",
        type=int,
        default=None,
        help="Queue cap on CPU-heavy compile/QEMU tasks per window forwarded to tb21_x5_driver.py (default 8 under --preset v2_clean_tb21 for 2x(TP=4), 0 legacy)",
    )
    ap.add_argument("--cpu-heavy-tasks", nargs="+", default=None, help="Optional override list of CPU-heavy task names forwarded to tb21_x5_driver.py")
    ap.add_argument(
        "--task-order-file",
        type=str,
        default=None,
        help="Task order JSON forwarded to tb21_x5_driver.py (default: configs/tb21_order_v2_fp8_lpt.json; pass 'dynamic' to omit)",
    )
    ap.add_argument(
        "--sglang-extra-arg",
        "--extra-sglang-arg",
        dest="sglang_extra_arg",
        action="append",
        default=[],
        help="Repeatable extra CLI flag passed to sglang.launch_server",
    )
    ap.add_argument("--env-kv", action="append", default=[], help="Repeatable KEY=VALUE env override for SGLang replicas (highest precedence)")
    return ap


def main() -> None:
    ap = build_arg_parser()
    args = ap.parse_args()

    qpath = Path(args.queue_file)
    qpath.parent.mkdir(parents=True, exist_ok=True)
    valid_kinds = {"tb21_x5", "swepro_x5_rollout", "bg_swepro_grade", "serving_tput", "custom_cmd"}

    def _validate_job_spec(spec: dict) -> dict:
        if not spec.get("id") or spec.get("kind") not in valid_kinds:
            raise ValueError(f"Job must define 'id' and 'kind' in {sorted(valid_kinds)}, got: {spec}")
        if spec["kind"] not in ("bg_swepro_grade", "custom_cmd"):
            if spec.get("arm") not in ARM_SPECS and not isinstance(spec.get("custom_arm_spec"), dict):
                raise ValueError(
                    f"Unknown arm {spec.get('arm')!r} (and no custom_arm_spec dict); valid arms: {sorted(ARM_SPECS)}"
                )
        spec.setdefault("state", "pending")
        return spec

    # Queue management subcommands (safe to run live while master is executing!)
    if args.append_job:
        new_j = _validate_job_spec(json.loads(args.append_job))
        with locked_queue(qpath) as q:
            q.setdefault("jobs", []).append(new_j)
        print_queue_status(qpath)
        return

    if args.insert_next:
        new_j = _validate_job_spec(json.loads(args.insert_next))
        with locked_queue(qpath) as q:
            jobs = q.setdefault("jobs", [])
            ins_idx = next((i for i, j in enumerate(jobs) if j.get("state") == "pending"), len(jobs))
            jobs.insert(ins_idx, new_j)
        print_queue_status(qpath)
        return

    if args.skip_job:
        with locked_queue(qpath) as q:
            for j in q.get("jobs", []):
                if j["id"] == args.skip_job and j.get("state") in ("pending", "failed"):
                    j["state"] = "skipped"
        print_queue_status(qpath)
        return

    if args.retry_failed:
        with locked_queue(qpath) as q:
            for j in q.get("jobs", []):
                if j.get("state") == "failed":
                    j["state"] = "pending"
        print_queue_status(qpath)
        return

    if args.queue_status:
        print_queue_status(qpath)
        return

    if args.smoke_only:
        OUT_ROOT.mkdir(parents=True, exist_ok=True)
        default_arm_list = V2_CLEAN_TB21_ARMS if args.preset == "v2_clean_tb21" else CORE_ARMS_BASELINE_FIRST
        arm = (args.arms or default_arm_list)[0]
        pgids, _ = start_arm_cluster(
            arm,
            "smoke",
            reuse_pgids=list(args.reuse_first_arm_pgids) if args.reuse_first_arm_pgids else None,
            reuse_sparse_log_dir=Path(args.reuse_sparse_log_dir) if args.reuse_sparse_log_dir else None,
            args=args,
        )
        try:
            smoke_out = OUT_ROOT / "smoke_tb21" / arm
            if smoke_out.exists():
                shutil.rmtree(smoke_out, ignore_errors=True)
            subprocess.run(
                [
                    HARBOR_PY,
                    "-u",
                    str(REPO_DIR / "scripts" / "tb21_x5_driver.py"),
                    "--output",
                    str(smoke_out),
                    "--arm-name",
                    f"{arm}_smoke",
                    "--repeats",
                    "1",
                    "--concurrency",
                    "2",
                    "--task-names",
                    "build-pmars",
                ],
                check=True,
            )
            log(f"Smoke test result: {(smoke_out / 'final_summary.json').read_text()}")
        finally:
            stop_pgids(pgids)
        return

    default_jobs = build_default_jobs(
        repeats=args.repeats,
        tb21_conc=args.concurrency,
        swepro_conc=args.swepro_concurrency,
        preset=args.preset,
        max_concurrent_cpu_heavy=args.max_concurrent_cpu_heavy,
        straggler_wave_k=args.straggler_wave_k,
    )
    if args.arms:
        allowed_set = set(args.arms)
        default_jobs = [j for j in default_jobs if j.get("arm") in allowed_set or j["kind"] == "bg_swepro_grade"]
        if not default_jobs and not args.skip_tb21:
            safe_k = compute_safe_straggler_wave_k(
                args.concurrency,
                args.repeats,
                requested_k=args.straggler_wave_k,
                emit_warning=False,
            )
            for arm_name in args.arms:
                if arm_name not in ARM_SPECS:
                    raise ValueError(f"Unknown arm {arm_name!r}; valid arms: {sorted(ARM_SPECS)}")
                default_jobs.append(
                    {
                        "id": f"tb21_x5__{arm_name}",
                        "kind": "tb21_x5",
                        "arm": arm_name,
                        "repeats": args.repeats,
                        "concurrency": args.concurrency,
                        "repeat_schedule": args.repeat_schedule,
                        "straggler_wave_k": safe_k,
                        "max_concurrent_cpu_heavy": int(args.max_concurrent_cpu_heavy or 0),
                        "state": "pending",
                    }
                )
    if args.skip_tb21:
        default_jobs = [j for j in default_jobs if j["kind"] != "tb21_x5"]
    if args.skip_swepro:
        default_jobs = [j for j in default_jobs if j["kind"] not in ("swepro_x5_rollout", "bg_swepro_grade")]
    # Only the Terminal-Bench jobs are part of this release (no SWE-Pro or throughput-sweep drivers).
    default_jobs = [j for j in default_jobs if j["kind"] == "tb21_x5"]

    if args.reset_queue and qpath.exists():
        qpath.unlink()

    ensure_queue_initialized(
        qpath,
        default_jobs,
        reset_stale_running=not args.init_queue,
        reset_all_running=args.reset_all_running,
    )
    if args.init_queue or args.reset_queue:
        print_queue_status(qpath)
        return

    OUT_ROOT.mkdir(parents=True, exist_ok=True)

    healthy_gpus = get_healthy_gpus()
    healthy_ids = [idx for idx, _ in healthy_gpus]
    if len(healthy_ids) < 8:
        log(
            f"HARDWARE GUARD: Node {HOST} has {len(healthy_ids)}/8 healthy GPUs ({healthy_ids}). "
            "Refusing to claim 8xH200 wall-clock jobs from shared queue so 8-GPU benchmarks stay strictly fair! "
            "Switching to 1-replica TP=2 Hopper Kernel + CPU-Offload Canary Audit & CPU-Grading Worker mode."
        )
        canary_dir = OUT_ROOT / f"canary_tp2_{HOST}"
        canary_dir.mkdir(parents=True, exist_ok=True)
        # Prefer contiguous pair (e.g. [2, 3] when GPU 1 is faulted)
        tp2_pair = next(
            ([a, b] for a, b in zip(healthy_ids, healthy_ids[1:]) if b == a + 1),
            healthy_ids[:2],
        )
        canary_arms = [
            "vllm_fp8_sparse_k4096",
            "vllm_fp8_sparse_k4096_cpuoff64",
            "vllm_fp8_dense",
            "sglang_fp8_ar",
        ]
        canary_report: dict[str, dict] = {"host": HOST, "healthy_gpus": healthy_ids, "tp2_pair": tp2_pair, "arms": {}}
        for carm in canary_arms:
            out_f = canary_dir / f"{carm}_tp2_tput.json"
            telem_d = canary_dir / f"{carm}_telemetry"
            if out_f.exists():
                log(f"[Canary {HOST}] {carm} already verified at {out_f}; skipping.")
                continue
            write_master_status({"mode": "degraded_node_canary", "arm": carm, "tp2_pair": tp2_pair, "state": "starting", "at": time.time()})
            c_pgids: list[int] = []
            t_proc: subprocess.Popen | None = None
            t0_c = time.time()
            try:
                c_pgids, c_log_dir = start_arm_cluster(
                    carm,
                    f"{HOST}_canary_tp2",
                    custom_spec={"dp_size": 1, "tp_size": 2},
                    explicit_gpu_ids=tp2_pair,
                    args=args,
                    require_harbor=False,
                )
                write_master_status({"mode": "degraded_node_canary", "arm": carm, "tp2_pair": tp2_pair, "state": "running_sweep", "at": time.time()})
                t_proc = start_telemetry_sidecar(telem_d, f"canary_tp2__{carm}", carm, 1, c_log_dir, gpu_ids=tp2_pair)
                subprocess.run(
                    [
                        resolve_runtime_python(VLLM_PY, (SGLANG_PY,)),
                        "-u",
                        str(REPO_DIR / "scripts" / "serving_throughput_sweep_8xh200.py"),
                        "--arm-name",
                        f"{carm}_tp2_1rep",
                        "--output",
                        str(out_f),
                        "--contexts",
                        "32768",
                        "65536",
                        "131072",
                        "262144",
                        "--batch-sizes",
                        "1",
                        "16",
                        "48",
                        "80",
                        "--max-tokens",
                        "160",
                        "--max-total-ctx-tokens",
                        "5242880",
                    ],
                    check=True,
                )
                stop_telemetry_sidecar(t_proc)
                t_proc = None
                canary_report["arms"][carm] = {
                    "ok": True,
                    "elapsed_min": round((time.time() - t0_c) / 60.0, 2),
                    "tput_file": str(out_f),
                    "telemetry": _read_telemetry_brief(telem_d),
                }
            except Exception as c_exc:
                canary_report["arms"][carm] = {
                    "ok": False,
                    "error": repr(c_exc),
                    "traceback": traceback.format_exc()[-2500:],
                }
                log(f"[Canary {HOST}] ERROR in {carm}: {c_exc!r}")
            finally:
                stop_telemetry_sidecar(t_proc)
                stop_pgids(c_pgids)
            atomic_json(canary_dir / "canary_summary.json", canary_report)

        write_master_status({"mode": "degraded_node_standby_grader", "healthy_gpus": healthy_ids, "state": "standby", "at": time.time()})
        log(f"[Canary {HOST}] Completed 1-replica TP=2 Hopper kernel & CPU-offload audit! Entering standby SWE-Pro CPU grading loop...")
        while not (OUT_ROOT / f"release_{HOST}.flag").exists():
            if (OUT_ROOT / "swepro_x5").is_dir() and len(glob.glob("/tmp/pdw/swepro/images/*/.prepared.json")) >= 50:
                for arm_dir in sorted((OUT_ROOT / "swepro_x5").iterdir()):
                    if (arm_dir / "rollout_summary.json").exists() and not (arm_dir / "final_summary.json").exists():
                        lk = arm_dir / ".grade.lockdir"
                        try:
                            os.mkdir(lk)
                        except FileExistsError:
                            continue
                        try:
                            log(f"[Standby CPU Grader {HOST}] Grading SWE-Pro arm={arm_dir.name} ...")
                            subprocess.run(
                                [
                                    CPU_PY,
                                    "-u",
                                    str(REPO_DIR / "scripts" / "swepro_x5_driver.py"),
                                    "--output",
                                    str(arm_dir),
                                    "--arm-name",
                                    arm_dir.name,
                                    "--repeats",
                                    str(args.repeats),
                                    "--grade-workers",
                                    "28",
                                    "--phase",
                                    "grade",
                                ],
                                check=False,
                            )
                            refresh_scoreboard()
                        finally:
                            shutil.rmtree(lk, ignore_errors=True)
            time.sleep(45)
        return

    active_arm: str | None = None
    active_spec_json: str | None = None
    active_pgids: list[int] = []
    active_log_dir: Path | None = None
    reuse_pgids_once = list(args.reuse_first_arm_pgids) if args.reuse_first_arm_pgids else None
    reuse_sdir_once = Path(args.reuse_sparse_log_dir) if args.reuse_sparse_log_dir else None
    bg_graders: list[subprocess.Popen] = []
    did_first_smoke = False

    try:
        while True:
            maybe_sync_repo_snapshot()

            # Atomically claim next pending job from dynamic queue
            claimed_job: dict | None = None
            with locked_queue(qpath) as q:
                for j in q.get("jobs", []):
                    if j.get("state") == "pending":
                        j["state"] = "running"
                        j["started_at"] = time.time()
                        j["worker_host"] = HOST
                        j["worker_pid"] = os.getpid()
                        claimed_job = dict(j)
                        break

            if claimed_job is None:
                log("No more pending jobs in dynamic queue!")
                break

            jid = claimed_job["id"]
            kind = claimed_job["kind"]
            arm = claimed_job.get("arm")
            custom_spec = claimed_job.get("custom_arm_spec")
            spec_sig = json.dumps(custom_spec, sort_keys=True) if custom_spec else ""
            t_job0 = time.time()
            log(f"=== Starting queued job `{jid}` (kind={kind}, arm={arm}) ===")
            write_master_status({"job_id": jid, "kind": kind, "arm": arm, "state": "starting", "at": t_job0})

            try:
                # Fast check for already-finished outputs on disk (idempotent resume)
                if kind == "tb21_x5":
                    out_dir = Path(claimed_job.get("output_dir") or (OUT_ROOT / "tb21_x5" / str(arm)))
                    if (out_dir / "final_summary.json").exists():
                        prev = json.loads((out_dir / "final_summary.json").read_text())
                        if int(prev.get("n_tasks") or 0) >= 85:
                            log(f"[{jid}] Already completed on disk ({out_dir}); marking done.")
                            with locked_queue(qpath) as q:
                                for j in q["jobs"]:
                                    if j["id"] == jid:
                                        j["state"] = "done"
                                        j["note"] = "already_completed_on_disk"
                            continue
                elif kind == "swepro_x5_rollout":
                    out_dir = Path(claimed_job.get("output_dir") or (OUT_ROOT / "swepro_x5" / str(arm)))
                    reps = int(claimed_job.get("repeats", args.repeats))
                    if (out_dir / "rollout_summary.json").exists():
                        prev = json.loads((out_dir / "rollout_summary.json").read_text())
                        if int(prev.get("n_trials") or 0) >= 50 * reps and int(prev.get("infra_failures") or 0) == 0:
                            log(f"[{jid}] Rollout already completed on disk ({out_dir}); marking done.")
                            with locked_queue(qpath) as q:
                                for j in q["jobs"]:
                                    if j["id"] == jid:
                                        j["state"] = "done"
                                        j["note"] = "already_completed_on_disk"
                            continue

                # Non-cluster CPU background trigger job
                if kind == "bg_swepro_grade":
                    target_arms = list(claimed_job.get("arms") or CORE_ARMS_BASELINE_FIRST)
                    reps = int(claimed_job.get("repeats", args.repeats))
                    gw = int(claimed_job.get("grade_workers", 18))
                    bg_graders.append(spawn_swepro_grading_worker(target_arms, reps, gw))
                    with locked_queue(qpath) as q:
                        for j in q["jobs"]:
                            if j["id"] == jid:
                                j["state"] = "done"
                                j["elapsed_min"] = round((time.time() - t_job0) / 60.0, 2)
                    continue

                # Arbitrary standalone GPU command job (tears down serving cluster first so all 8 GPUs are free!)
                if kind == "custom_cmd":
                    if active_pgids:
                        stop_pgids(active_pgids)
                        active_pgids = []
                        active_arm = None
                        active_spec_json = None
                        active_log_dir = None
                    cmd = claimed_job["cmd"]
                    log(f"[{jid}] Running custom GPU job: {cmd}")
                    write_master_status({"job_id": jid, "kind": kind, "state": "running_custom_cmd", "at": time.time()})
                    subprocess.run(cmd, shell=isinstance(cmd, str), check=True, cwd=str(REPO_DIR))
                    with locked_queue(qpath) as q:
                        for j in q["jobs"]:
                            if j["id"] == jid:
                                j["state"] = "done"
                                j["elapsed_min"] = round((time.time() - t_job0) / 60.0, 2)
                    continue

                # Cluster-backed jobs (`tb21_x5`, `swepro_x5_rollout`, `serving_tput`)
                assert arm is not None, f"Job {jid} requires `arm`"
                arm_spec_resolved = resolve_arm_spec(arm, custom_spec)
                dp_size_resolved = int(args.dp_size) if args.dp_size is not None else int(arm_spec_resolved.get("dp_size", 4))
                need_restart = (active_arm != arm) or (active_spec_json != spec_sig) or not active_pgids
                if not need_restart:
                    if arm_spec_resolved.get("backend", "sglang") == "sglang":
                        crash_msg = detect_cluster_worker_crash(active_log_dir, dp_size_resolved)
                        if crash_msg is not None:
                            log(f"Detected dead TP worker in active `{arm}` cluster ({crash_msg}); forcing restart!")
                            need_restart = True
                if not need_restart:
                    try:
                        h = http_json(f"http://127.0.0.1:{ROUTER_PORT}/health", timeout=5)
                        if not h.get("ok"):
                            need_restart = True
                    except Exception:
                        need_restart = True

                if need_restart:
                    if active_pgids:
                        log(f"Stopping previous cluster `{active_arm}` before starting `{arm}`...")
                        stop_pgids(active_pgids)
                        active_pgids = []
                        active_arm = None
                        active_spec_json = None
                        active_log_dir = None
                    sdir_override = reuse_sdir_once
                    active_pgids, started_log_dir = start_arm_cluster(
                        arm,
                        f"{HOST}_{kind}",
                        custom_spec=custom_spec,
                        reuse_pgids=reuse_pgids_once,
                        reuse_sparse_log_dir=reuse_sdir_once,
                        args=args,
                        require_harbor=(kind == "tb21_x5"),
                    )
                    active_log_dir = sdir_override if sdir_override is not None else started_log_dir
                    reuse_pgids_once = None
                    reuse_sdir_once = None
                    active_arm = arm
                    active_spec_json = spec_sig
                else:
                    log(f"Reusing warm `{arm}` cluster across consecutive jobs (0s reload overhead)!")
                    http_json(f"http://127.0.0.1:{ROUTER_PORT}/reset_stats", method="POST", body={})

                sglang_replica_logs = (
                    [active_log_dir / f"replica_{r_i}.log" for r_i in range(dp_size_resolved)]
                    if (active_log_dir is not None and arm_spec_resolved.get("backend", "sglang") == "sglang")
                    else []
                )

                if args.smoke_first_arm and not did_first_smoke and kind == "tb21_x5":
                    did_first_smoke = True
                    smoke_out = OUT_ROOT / "smoke_tb21" / f"{arm}_{HOST}"
                    if smoke_out.exists():
                        shutil.rmtree(smoke_out, ignore_errors=True)
                    run_subprocess_with_worker_crash_watch(
                        [
                            HARBOR_PY,
                            "-u",
                            str(REPO_DIR / "scripts" / "tb21_x5_driver.py"),
                            "--output",
                            str(smoke_out),
                            "--arm-name",
                            f"{arm}_smoke",
                            "--repeats",
                            "1",
                            "--concurrency",
                            "2",
                            "--task-names",
                            "build-pmars",
                        ],
                        replica_log_paths=sglang_replica_logs,
                    )
                    http_json(f"http://127.0.0.1:{ROUTER_PORT}/reset_stats", method="POST", body={})

                write_master_status({"job_id": jid, "kind": kind, "arm": arm, "state": "running", "at": time.time()})

                if kind == "tb21_x5":
                    out_dir = Path(claimed_job.get("output_dir") or (OUT_ROOT / "tb21_x5" / arm))
                    telem_dir = out_dir / "telemetry"
                elif kind == "swepro_x5_rollout":
                    out_dir = Path(claimed_job.get("output_dir") or (OUT_ROOT / "swepro_x5" / arm))
                    telem_dir = out_dir / "telemetry"
                elif kind == "serving_tput":
                    out_file = Path(claimed_job.get("output_file") or (OUT_ROOT / "serving_tput" / f"{arm}.json"))
                    telem_dir = OUT_ROOT / "serving_tput" / f"{out_file.stem}_telemetry"
                else:
                    raise ValueError(f"Unknown job kind={kind!r} in {jid}")

                telem_proc = start_telemetry_sidecar(telem_dir, jid, arm, dp_size_resolved, active_log_dir)
                try:
                    if kind == "tb21_x5":
                        reps = int(claimed_job.get("repeats", args.repeats))
                        conc = int(claimed_job.get("concurrency", args.concurrency))
                        cmd = build_tb21_driver_argv(
                            out_dir=out_dir,
                            arm=arm,
                            repeats=reps,
                            concurrency=conc,
                            args=args,
                            job=claimed_job,
                            spec=arm_spec_resolved,
                            router_port=ROUTER_PORT,
                            repo_dir=REPO_DIR,
                            persist_e2e_root=OUT_ROOT,
                        )
                        run_subprocess_with_worker_crash_watch(cmd, replica_log_paths=sglang_replica_logs)
                        exp_tasks = len(claimed_job["task_names"]) if claimed_job.get("task_names") else 85
                        fs_data = json.loads((out_dir / "final_summary.json").read_text())
                        if int(fs_data.get("n_tasks") or 0) < exp_tasks:
                            raise RuntimeError(f"Incomplete TB2.1 run: n_tasks={fs_data.get('n_tasks')} < {exp_tasks}")

                    elif kind == "swepro_x5_rollout":
                        reps = int(claimed_job.get("repeats", args.repeats))
                        conc = int(claimed_job.get("concurrency", args.swepro_concurrency))
                        run_subprocess_with_worker_crash_watch(
                            [
                                CPU_PY,
                                "-u",
                                str(REPO_DIR / "scripts" / "swepro_x5_driver.py"),
                                "--output",
                                str(out_dir),
                                "--arm-name",
                                arm,
                                "--repeats",
                                str(reps),
                                "--concurrency",
                                str(conc),
                                "--phase",
                                "rollout",
                            ],
                            replica_log_paths=sglang_replica_logs,
                        )

                    elif kind == "serving_tput":
                        ctxs = [str(x) for x in claimed_job.get("contexts", [32768, 65536, 131072, 262144])]
                        bss = [str(x) for x in claimed_job.get("batch_sizes", [1, 16, 64, 128, 256])]
                        mtoks = str(claimed_job.get("max_tokens", 192))
                        run_subprocess_with_worker_crash_watch(
                            [
                                resolve_runtime_python(VLLM_PY, (SGLANG_PY,)),
                                "-u",
                                str(REPO_DIR / "scripts" / "serving_throughput_sweep_8xh200.py"),
                                "--arm-name",
                                arm,
                                "--output",
                                str(out_file),
                                "--contexts",
                                *ctxs,
                                "--batch-sizes",
                                *bss,
                                "--max-tokens",
                                mtoks,
                            ],
                            replica_log_paths=sglang_replica_logs,
                        )
                finally:
                    stop_telemetry_sidecar(telem_proc)

                with locked_queue(qpath) as q:
                    for j in q["jobs"]:
                        if j["id"] == jid:
                            j["state"] = "done"
                            j["finished_at"] = time.time()
                            j["elapsed_min"] = round((time.time() - t_job0) / 60.0, 2)
                refresh_scoreboard()

            except Exception as exc:
                err_tb = traceback.format_exc()[-3000:]
                log(f"ERROR in job `{jid}` ({exc!r}) — tearing down active cluster and continuing to next queued job!\n{err_tb}")
                if active_pgids:
                    stop_pgids(active_pgids)
                    active_pgids = []
                    active_arm = None
                    active_spec_json = None
                    active_log_dir = None
                with locked_queue(qpath) as q:
                    for j in q["jobs"]:
                        if j["id"] == jid:
                            j["state"] = "failed"
                            j["failed_at"] = time.time()
                            j["elapsed_min"] = round((time.time() - t_job0) / 60.0, 2)
                            j["error"] = repr(exc)
                            j["traceback"] = err_tb

        # Tear down last serving cluster once all GPU jobs in queue finish
        if active_pgids:
            stop_pgids(active_pgids)
            active_pgids = []

        # Wait for any background SWE-Pro grading processes, then grade any remaining ungraded rollouts
        for bg in bg_graders:
            if bg.poll() is None:
                log(f"Waiting for background SWE-Pro grader PID={bg.pid} to finish...")
                bg.wait()

        if (
            not args.skip_swepro
            and (OUT_ROOT / "swepro_x5").is_dir()
            and len(glob.glob("/tmp/pdw/swepro/images/*/.prepared.json")) >= 50
        ):
            for arm_dir in sorted((OUT_ROOT / "swepro_x5").iterdir()):
                if (arm_dir / "rollout_summary.json").exists() and not (arm_dir / "final_summary.json").exists():
                    lk = arm_dir / ".grade.lockdir"
                    try:
                        os.mkdir(lk)
                    except FileExistsError:
                        continue
                    try:
                        log(f"[Final Grade Drain] Grading remaining SWE-Pro arm={arm_dir.name} ...")
                        subprocess.run(
                            [
                                CPU_PY,
                                "-u",
                                str(REPO_DIR / "scripts" / "swepro_x5_driver.py"),
                                "--output",
                                str(arm_dir),
                                "--arm-name",
                                arm_dir.name,
                                "--repeats",
                                str(args.repeats),
                                "--grade-workers",
                                "24",
                                "--phase",
                                "grade",
                            ],
                            check=False,
                        )
                        refresh_scoreboard()
                    finally:
                        shutil.rmtree(lk, ignore_errors=True)

        refresh_scoreboard()
        atomic_json(STATUS_JSON, {"wave": "COMPLETE", "state": "done", "at": time.time()})
        log("ALL QUEUED E2E x5 JOBS COMPLETE!")
    finally:
        if active_pgids:
            stop_pgids(active_pgids)


if __name__ == "__main__":
    main()
