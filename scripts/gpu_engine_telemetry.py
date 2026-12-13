#!/usr/bin/env python3
"""Continuous GPU Hardware + Serving Engine Internal + Sparse Kernel Telemetry Collector.

Runs alongside each benchmark job on 8xH200 without perturbing GPU execution:
  1. Streams `nvidia-smi -l 2` (single persistent subprocess, zero fork storm) for all 8 GPUs:
     SM compute util %, HBM memory controller bandwidth util %, power draw (W), VRAM used (MiB), SM clock (MHz).
  2. Polls replica Prometheus `/metrics` + router `/stats` + `sparse_vllm_rank*.json` every 5s:
     total `Running` / `Waiting` requests, `KV cache usage %`, `preemptions`, `prefix cache hit %`,
     and non-blocking CUDA-Event sparse kernel micro-timings (`selector_ms`, `sparse_attn_ms`, `num_splits`).
  3. Writes append-only `telemetry_timeseries.jsonl` and atomic `telemetry_summary.json` with an automatic
     hardware/engine bottleneck diagnosis (`CLIENT_STARVED`, `KV_PREEMPTING`, `HBM_BW_BOUND`, `COMPUTE_SATURATED`).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import signal
import subprocess
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any


METRIC_PATTERNS = {
    # vLLM V1 Prometheus metrics
    "vllm_running": re.compile(r"^vllm:num_requests_running(?:\{[^}]*\})?\s+([0-9.eE+-]+)", re.M),
    "vllm_waiting": re.compile(r"^vllm:num_requests_waiting(?:\{[^}]*\})?\s+([0-9.eE+-]+)", re.M),
    "vllm_kv_perc": re.compile(r"^vllm:(?:gpu_cache_usage_perc|kv_cache_usage_perc)(?:\{[^}]*\})?\s+([0-9.eE+-]+)", re.M),
    "vllm_preempt": re.compile(r"^vllm:num_preemptions_total(?:\{[^}]*\})?\s+([0-9.eE+-]+)", re.M),
    # SGLang Prometheus metrics
    "sgl_running": re.compile(r"^sglang:num_running_reqs(?:\{[^}]*\})?\s+([0-9.eE+-]+)", re.M),
    "sgl_waiting": re.compile(r"^sglang:num_queue_reqs(?:\{[^}]*\})?\s+([0-9.eE+-]+)", re.M),
    "sgl_token_usage": re.compile(r"^sglang:token_usage(?:\{[^}]*\})?\s+([0-9.eE+-]+)", re.M),
    "sgl_cache_hit": re.compile(r"^sglang:cache_hit_rate(?:\{[^}]*\})?\s+([0-9.eE+-]+)", re.M),
}


def fetch_text(url: str, timeout: float = 2.0) -> str:
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return resp.read().decode("utf-8", errors="replace")


def pct(vals: list[float], q: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round((len(s) - 1) * q))))
    return round(s[idx], 2)


def mean_or_zero(vals: list[float]) -> float:
    return round(sum(vals) / len(vals), 2) if vals else 0.0


def atomic_write_json(path: Path, obj: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    tmp.replace(path)


def diagnose_bottleneck(summary: dict[str, Any]) -> str:
    sm = summary.get("gpu_hw", {}).get("active_mean_sm_util_pct", 0.0)
    bw = summary.get("gpu_hw", {}).get("active_mean_hbm_bw_util_pct", 0.0)
    pwr = summary.get("gpu_hw", {}).get("active_mean_power_w_per_gpu", 0.0)
    eng = summary.get("engine_internals", {})
    waiting = eng.get("mean_waiting_reqs_total", 0.0)
    kv_max = eng.get("max_kv_usage_pct", 0.0)
    preempts = eng.get("delta_preemptions_total", 0.0)

    if preempts > 0 or kv_max >= 94.0:
        return "KV_HBM_SATURATED_OR_PREEMPTING: enable/increase CPU KV offload (`kv_offload_gb`)"
    if sm < 60.0 and bw < 45.0 and waiting < 1.0:
        return "CLIENT_CONCURRENCY_STARVED: GPU batch under-filled (container/tool wait); raise client `--concurrency`"
    if bw >= 70.0 and sm < 80.0:
        return "HBM_MEMORY_BANDWIDTH_BOUND: decode bandwidth-limited (FP8 weights / Sparse KV directly accelerate this)"
    if sm >= 80.0 or pwr >= 500.0:
        return "GPU_COMPUTE_AND_BW_WELL_SATURATED"
    return "MODERATE_MIXED_LOAD"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=str, required=True)
    ap.add_argument("--job-id", type=str, default="unknown")
    ap.add_argument("--arm", type=str, default="unknown")
    ap.add_argument("--router-port", type=int, default=18000)
    ap.add_argument("--replica-ports", type=int, nargs="+", default=[18100, 18101, 18102, 18103])
    ap.add_argument("--sparse-stats-dirs", type=str, nargs="*", default=[])
    ap.add_argument("--gpu-ids", type=int, nargs="*", default=None)
    ap.add_argument("--gpu-interval-s", type=int, default=2)
    ap.add_argument("--engine-interval-s", type=float, default=5.0)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ts_path = out_dir / "telemetry_timeseries.jsonl"
    sum_path = out_dir / "telemetry_summary.json"

    stop_ev = threading.Event()

    def _sig_handler(_signum: int, _frame: Any) -> None:
        stop_ev.set()

    signal.signal(signal.SIGTERM, _sig_handler)
    signal.signal(signal.SIGINT, _sig_handler)

    lock = threading.Lock()
    latest_gpus: dict[int, dict[str, float]] = {}
    sm_samples_all: list[float] = []
    bw_samples_all: list[float] = []
    pwr_samples_all: list[float] = []
    sm_samples_active: list[float] = []
    bw_samples_active: list[float] = []
    pwr_samples_active: list[float] = []
    max_vram_mib = 0.0
    max_sm_clock_mhz = 0.0

    running_samples: list[float] = []
    waiting_samples: list[float] = []
    kv_pct_samples: list[float] = []
    base_preempts: float | None = None
    latest_preempts: float = 0.0
    latest_router: dict[str, Any] = {}
    latest_sparse_kernel: dict[str, Any] = {}
    t_start = time.time()

    def gpu_reader_loop() -> None:
        nonlocal max_vram_mib, max_sm_clock_mhz
        target_ids = list(args.gpu_ids) if args.gpu_ids else None
        cmd = [
            "nvidia-smi",
            *(["-i", ",".join(str(x) for x in target_ids)] if target_ids else []),
            "--query-gpu=index,utilization.gpu,utilization.memory,power.draw,memory.used,clocks.current.sm",
            "--format=csv,noheader,nounits",
            "-l",
            str(args.gpu_interval_s),
        ]
        expected_n = len(target_ids) if target_ids else 8
        last_expected_idx = target_ids[-1] if target_ids else 7
        try:
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1)
        except Exception:
            return
        try:
            batch: dict[int, dict[str, float]] = {}
            assert proc.stdout is not None
            for line in proc.stdout:
                if stop_ev.is_set():
                    break
                parts = [p.strip() for p in line.strip().split(",")]
                if len(parts) < 6:
                    continue
                try:
                    gidx = int(parts[0])
                    sm_u = float(parts[1])
                    bw_u = float(parts[2])
                    pwr_w = float(parts[3])
                    mem_m = float(parts[4])
                    clk_m = float(parts[5])
                except ValueError:
                    continue
                batch[gidx] = {
                    "sm_pct": sm_u,
                    "hbm_bw_pct": bw_u,
                    "power_w": pwr_w,
                    "vram_mib": mem_m,
                    "sm_clock_mhz": clk_m,
                }
                if len(batch) >= expected_n or gidx == last_expected_idx:
                    mean_sm = sum(x["sm_pct"] for x in batch.values()) / len(batch)
                    mean_bw = sum(x["hbm_bw_pct"] for x in batch.values()) / len(batch)
                    mean_pw = sum(x["power_w"] for x in batch.values()) / len(batch)
                    mx_mem = max(x["vram_mib"] for x in batch.values())
                    mx_clk = max(x["sm_clock_mhz"] for x in batch.values())
                    with lock:
                        latest_gpus.update(batch)
                        sm_samples_all.append(mean_sm)
                        bw_samples_all.append(mean_bw)
                        pwr_samples_all.append(mean_pw)
                        if mean_sm >= 5.0 or mean_pw >= 140.0:
                            sm_samples_active.append(mean_sm)
                            bw_samples_active.append(mean_bw)
                            pwr_samples_active.append(mean_pw)
                        if mx_mem > max_vram_mib:
                            max_vram_mib = mx_mem
                        if mx_clk > max_sm_clock_mhz:
                            max_sm_clock_mhz = mx_clk
                    batch = {}
        finally:
            try:
                proc.terminate()
                proc.wait(timeout=2)
            except Exception:
                pass

    t_gpu = threading.Thread(target=gpu_reader_loop, daemon=True)
    t_gpu.start()

    def build_summary() -> dict[str, Any]:
        with lock:
            sm_act = list(sm_samples_active) or list(sm_samples_all)
            bw_act = list(bw_samples_active) or list(bw_samples_all)
            pw_act = list(pwr_samples_active) or list(pwr_samples_all)
            s = {
                "job_id": args.job_id,
                "arm": args.arm,
                "elapsed_s": round(time.time() - t_start, 2),
                "n_gpu_2s_snapshots": len(sm_samples_all),
                "n_active_gpu_snapshots": len(sm_samples_active),
                "gpu_hw": {
                    "active_mean_sm_util_pct": mean_or_zero(sm_act),
                    "active_p50_sm_util_pct": pct(sm_act, 0.50),
                    "active_p90_sm_util_pct": pct(sm_act, 0.90),
                    "active_mean_hbm_bw_util_pct": mean_or_zero(bw_act),
                    "active_p50_hbm_bw_util_pct": pct(bw_act, 0.50),
                    "active_p90_hbm_bw_util_pct": pct(bw_act, 0.90),
                    "active_mean_power_w_per_gpu": mean_or_zero(pw_act),
                    "active_p90_power_w_per_gpu": pct(pw_act, 0.90),
                    "max_vram_used_mib_per_gpu": round(max_vram_mib, 1),
                    "max_sm_clock_mhz": round(max_sm_clock_mhz, 1),
                    "latest_per_gpu": dict(sorted(latest_gpus.items())),
                },
                "engine_internals": {
                    "mean_running_reqs_total": mean_or_zero(running_samples),
                    "p50_running_reqs_total": pct(running_samples, 0.50),
                    "p90_running_reqs_total": pct(running_samples, 0.90),
                    "max_running_reqs_total": round(max(running_samples), 1) if running_samples else 0.0,
                    "mean_waiting_reqs_total": mean_or_zero(waiting_samples),
                    "max_waiting_reqs_total": round(max(waiting_samples), 1) if waiting_samples else 0.0,
                    "mean_kv_usage_pct": mean_or_zero(kv_pct_samples),
                    "max_kv_usage_pct": round(max(kv_pct_samples), 2) if kv_pct_samples else 0.0,
                    "delta_preemptions_total": round(max(0.0, latest_preempts - (base_preempts or 0.0)), 1),
                },
                "router_live": latest_router,
                "sparse_kernel_internals": latest_sparse_kernel,
            }
        s["bottleneck_diagnosis"] = diagnose_bottleneck(s)
        return s

    with ts_path.open("a", encoding="utf-8") as ts_f:
        while not stop_ev.is_set():
            tot_run = 0.0
            tot_wait = 0.0
            kv_percs: list[float] = []
            tot_preempt = 0.0
            got_any_rep = False

            for port in args.replica_ports:
                try:
                    mtxt = fetch_text(f"http://127.0.0.1:{port}/metrics", timeout=1.5)
                    got_any_rep = True
                except Exception:
                    continue
                for k_run in ("vllm_running", "sgl_running"):
                    m = METRIC_PATTERNS[k_run].search(mtxt)
                    if m:
                        tot_run += float(m.group(1))
                        break
                for k_wait in ("vllm_waiting", "sgl_waiting"):
                    m = METRIC_PATTERNS[k_wait].search(mtxt)
                    if m:
                        tot_wait += float(m.group(1))
                        break
                for k_kv in ("vllm_kv_perc", "sgl_token_usage"):
                    m = METRIC_PATTERNS[k_kv].search(mtxt)
                    if m:
                        val = float(m.group(1))
                        # Both vLLM `perc` (0..1) and SGLang `token_usage` (0..1) report fraction in [0, 1].
                        kv_percs.append(val * 100.0 if val <= 1.0001 else val)
                        break
                mp = METRIC_PATTERNS["vllm_preempt"].search(mtxt)
                if mp:
                    tot_preempt += float(mp.group(1))

            r_stat: dict[str, Any] = {}
            try:
                r_raw = json.loads(fetch_text(f"http://127.0.0.1:{args.router_port}/stats", timeout=1.5))
                in_fl = r_raw.get("active_calls", r_raw.get("in_flight"))
                r_stat = {
                    "total_calls": r_raw.get("total_calls"),
                    "error_calls": r_raw.get("error_calls"),
                    "in_flight": in_fl,
                    "inflight_per_replica": r_raw.get("inflight_per_replica"),
                    "prefix_cache_hit_rate": r_raw.get("prefix_cache_hit_rate"),
                    "total_completion_tokens": r_raw.get("total_completion_tokens"),
                    "completion_tok_per_active_s": r_raw.get(
                        "effective_output_tok_s_over_busy", r_raw.get("completion_tok_per_active_s")
                    ),
                    "completion_tok_per_wall_s": r_raw.get(
                        "effective_output_tok_s_over_span", r_raw.get("completion_tok_per_wall_s")
                    ),
                }
            except Exception:
                pass

            sp_stat: dict[str, Any] = {}
            for sdir in args.sparse_stats_dirs:
                sp_dir = Path(sdir)
                if not sp_dir.exists():
                    continue
                for jf in sorted(sp_dir.glob("sparse_vllm_rank0_*.json"))[:1]:
                    try:
                        d = json.loads(jf.read_text())
                        sp_stat = {
                            "used_fast_sr_selector": d.get("used_fast_sr_selector"),
                            "kv_offload_ik_registered": d.get("kv_offload_ik_registered"),
                            "last_num_splits": d.get("last_num_splits"),
                            "est_8pair_selector_ms": d.get("est_8pair_selector_ms"),
                            "est_16layer_sparse_attn_ms": d.get("est_16layer_sparse_attn_ms"),
                            "last_prof_batch_reqs": d.get("last_prof_batch_reqs"),
                            "last_prof_max_seq_len": d.get("last_prof_max_seq_len"),
                            "pure_sparse_decode_steps": d.get("pure_sparse_decode_steps"),
                        }
                        break
                    except Exception:
                        pass
                if sp_stat:
                    break

            with lock:
                if got_any_rep:
                    running_samples.append(tot_run)
                    waiting_samples.append(tot_wait)
                    if kv_percs:
                        kv_pct_samples.append(max(kv_percs))
                    if base_preempts is None:
                        base_preempts = tot_preempt
                    latest_preempts = tot_preempt
                elif r_stat.get("in_flight") is not None:
                    running_samples.append(float(r_stat["in_flight"]))
                if r_stat:
                    latest_router = r_stat
                if sp_stat:
                    latest_sparse_kernel = sp_stat
                gpu_now = {
                    "mean_sm_pct": round(sum(x["sm_pct"] for x in latest_gpus.values()) / len(latest_gpus), 1)
                    if latest_gpus
                    else None,
                    "mean_hbm_bw_pct": round(sum(x["hbm_bw_pct"] for x in latest_gpus.values()) / len(latest_gpus), 1)
                    if latest_gpus
                    else None,
                    "mean_power_w": round(sum(x["power_w"] for x in latest_gpus.values()) / len(latest_gpus), 1)
                    if latest_gpus
                    else None,
                }

            rec = {
                "at": round(time.time(), 2),
                "gpu": gpu_now,
                "running": tot_run if got_any_rep else None,
                "waiting": tot_wait if got_any_rep else None,
                "max_kv_pct": round(max(kv_percs), 2) if kv_percs else None,
                "router_tok_s": r_stat.get("completion_tok_per_active_s"),
                "sparse_kernel": sp_stat or None,
            }
            ts_f.write(json.dumps(rec) + "\n")
            ts_f.flush()
            atomic_write_json(sum_path, build_summary())
            stop_ev.wait(args.engine_interval_s)

    atomic_write_json(sum_path, build_summary())


if __name__ == "__main__":
    main()
