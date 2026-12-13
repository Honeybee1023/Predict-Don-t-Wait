#!/usr/bin/env python3
"""Contention-Aware `nsys --cuda-graph-trace=node` Overlap Profiler for Phase 4.

Profiles a single steady-state lockstep decode operating point (`--conc`, `--ctx-len`)
on isolated GPUs (default `4,5,6,7`, port `30101`), measuring BOTH:
  1. Real wall-clock lockstep throughput (`lockstep_tok_s`, `itl_p50_ms`, `accept_len`)
  2. Exact per-step GPU contention accounting via `analyze_contention_nsys.py`:
     - `wall_ms`, `gpu_union_ms`, `kernel_sum_ms`, `temporal_overlap_us`
     - When `--baseline-json` (serial `L-0`) is provided:
       `net_wall_saved_us`, `net_union_saved_us`, `contention_tax_us`, `true_free_hiding_pct`,
       and exact per-kernel slowdown vs serial!
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import aiohttp
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_contention_nsys import analyze_sqlite, compare_against_serial  # noqa: E402
from bench_real_production_suite import (  # noqa: E402
    MODEL_BF16,
    NVME_ROOT,
    P2_9_PRESET_ENV,
    REPO_DIR,
    SGLANG_PY,
    assert_startup_hooks_match_env,
    build_unique_prompts,
    ensure_sitecustomize,
    load_real_token_corpus,
    parse_sglang_decode_window,
    pct,
    wait_healthy,
)


async def drive_steady_decode_nsys(
    base_url: str,
    log_path: Path,
    tokenizer: AutoTokenizer,
    docs: list[list[int]],
    conc: int,
    ctx_len: int,
    decode_tokens: int,
    prof_duration_s: float,
) -> dict[str, Any]:
    timeout = aiohttp.ClientTimeout(total=900.0)
    connector = aiohttp.TCPConnector(limit=128)
    async with aiohttp.ClientSession(timeout=timeout, connector=connector) as sess:
        async with sess.post(f"{base_url}/flush_cache") as r:
            await r.read()
        await asyncio.sleep(0.3)

        prompts = build_unique_prompts(tokenizer, docs, conc, ctx_len, tag=f"NSYS_C{conc}_L{ctx_len}")

        async def _warm(ids: list[int]) -> None:
            async with sess.post(
                f"{base_url}/generate",
                json={"input_ids": ids, "sampling_params": {"max_new_tokens": 1, "temperature": 0.0, "ignore_eos": True}},
            ) as r:
                if r.status != 200:
                    raise RuntimeError(f"warm HTTP {r.status}: {(await r.text())[:300]}")
                await r.json()

        await asyncio.gather(*(_warm(p) for p in prompts))
        await asyncio.sleep(0.25)

        # Steady-state lockstep decode (+2 continuation tokens -> 99.997% cache hit!)
        log_offset = log_path.stat().st_size if log_path.exists() else 0
        first_tok_seen = 0
        all_decoding = asyncio.Event()

        async def _dec(ids: list[int]) -> dict[str, Any]:
            nonlocal first_tok_seen
            t_start = time.perf_counter()
            t_first: float | None = None
            t_prev: float | None = None
            prev_toks = 0
            itls: list[float] = []
            tok_events: list[tuple[float, int]] = []
            meta: dict[str, Any] = {}
            async with sess.post(
                f"{base_url}/generate",
                json={
                    "input_ids": ids + [198, 198],
                    "stream": True,
                    "sampling_params": {"max_new_tokens": decode_tokens, "temperature": 0.0, "ignore_eos": True},
                },
            ) as r:
                if r.status != 200:
                    raise RuntimeError(f"dec HTTP {r.status}: {(await r.text())[:300]}")
                async for raw in r.content:
                    line = raw.decode("utf-8", errors="ignore").strip()
                    if not line.startswith("data:"):
                        continue
                    body = line[5:].strip()
                    if not body or body == "[DONE]":
                        continue
                    obj = json.loads(body)
                    now = time.perf_counter()
                    mi = obj.get("meta_info") or {}
                    comp = int(mi.get("completion_tokens", 0) or 0)
                    if comp > prev_toks:
                        delta = comp - prev_toks
                        if t_prev is None:
                            t_first = now
                            first_tok_seen += 1
                            if first_tok_seen >= len(prompts):
                                all_decoding.set()
                        else:
                            dt_ms = (now - t_prev) * 1000.0
                            per_tok = dt_ms / max(1, delta)
                            itls.extend([per_tok] * delta)
                            tok_events.append((now, delta))
                        t_prev = now
                        prev_toks = comp
                    if mi:
                        meta = mi
            return {
                "t_first": t_first if t_first is not None else t_start,
                "t_last": t_prev if t_prev is not None else time.perf_counter(),
                "comp_toks": int(meta.get("completion_tokens", prev_toks) or prev_toks),
                "cached_toks": int(meta.get("cached_tokens", 0) or 0),
                "prompt_toks": int(meta.get("prompt_tokens", len(ids) + 2) or (len(ids) + 2)),
                "itls": itls,
                "tok_events": tok_events,
            }

        tasks = [asyncio.create_task(_dec(p)) for p in prompts]
        await asyncio.wait_for(all_decoding.wait(), timeout=180.0)
        # Wait 0.4s for clean steady-state (measure clean pre-profile throughput), then capture nsys
        await asyncio.sleep(0.40)
        admin_key = os.environ.get("SGLANG_ADMIN_API_KEY", "").strip()
        prof_headers = {"Authorization": f"Bearer {admin_key}"} if admin_key else None
        t_prof0 = time.perf_counter()
        async with sess.post(
            f"{base_url}/start_profile",
            json={"activities": ["CUDA_PROFILER"]},
            headers=prof_headers,
        ) as r:
            start_resp = await r.text()
            if r.status >= 400:
                raise RuntimeError(f"/start_profile failed (HTTP {r.status}): {start_resp[:200]}")
        await asyncio.sleep(prof_duration_s)
        async with sess.post(f"{base_url}/stop_profile", headers=prof_headers) as r:
            stop_resp = await r.text()
            if r.status >= 400:
                raise RuntimeError(f"/stop_profile failed (HTTP {r.status}): {stop_resp[:200]}")
        t_prof1 = time.perf_counter()
        dec_res = await asyncio.gather(*tasks)

        sgl_stats = parse_sglang_decode_window(log_path, log_offset, target_bs=conc)
        total_cached = sum(r["cached_toks"] for r in dec_res)
        total_prompt = sum(r["prompt_toks"] for r in dec_res)
        all_itls = [x for r in dec_res for x in r["itls"]]
        ov_start = max(r["t_first"] for r in dec_res)
        ov_end = min(r["t_last"] for r in dec_res)
        ov_toks = sum(d for r in dec_res for (ts, d) in r["tok_events"] if ov_start < ts <= ov_end)
        lockstep_tps = ov_toks / max(1e-6, ov_end - ov_start)
        # Also measure post-profile clean decode TPS (excluding nsys capture window!)
        clean_start = max(ov_start, t_prof1 + 0.05)
        if ov_end > clean_start + 0.25:
            clean_toks = sum(d for r in dec_res for (ts, d) in r["tok_events"] if clean_start < ts <= ov_end)
            clean_post_tps = clean_toks / (ov_end - clean_start)
        else:
            clean_post_tps = lockstep_tps

        return {
            "conc": conc,
            "ctx_len": ctx_len,
            "cache_hit_pct": round(100.0 * total_cached / max(1, total_prompt), 2),
            "lockstep_tok_s": round(lockstep_tps, 1),
            "clean_post_profile_tok_s": round(clean_post_tps, 1),
            "itl_p50_ms": round(pct(all_itls, 50), 3),
            "itl_p90_ms": round(pct(all_itls, 90), 3),
            "prof_wall_ms": round((t_prof1 - t_prof0) * 1000.0, 1),
            "start_resp": start_resp[:160],
            "stop_resp": stop_resp[:160],
            **sgl_stats,
        }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm-name", required=True)
    ap.add_argument("--preset", choices=["none", "p2_9"], default="p2_9")
    ap.add_argument("--gpus", default="4,5,6,7")
    ap.add_argument("--port", type=int, default=30101)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--conc", type=int, default=16)
    ap.add_argument("--ctx-len", type=int, default=65536)
    ap.add_argument("--decode-tokens", type=int, default=384)
    ap.add_argument("--prof-duration-s", type=float, default=0.55)
    ap.add_argument("--spec-steps", type=int, default=3)
    ap.add_argument("--mem-frac", type=float, default=0.78)
    ap.add_argument("--model-path", default=MODEL_BF16)
    ap.add_argument("--kv-cache-dtype", default="bf16")
    ap.add_argument("--mamba-ssm-dtype", default="float32")
    ap.add_argument("--disable-fi-ar", action="store_true")
    ap.add_argument("--enable-fastpath", action="store_true")
    ap.add_argument("--sparse-ckpt", default="")
    ap.add_argument("--baseline-json", type=Path, default=None)
    ap.add_argument("--keep-sqlite", action="store_true")
    ap.add_argument("--sglang-arg", action="append", default=[])
    ap.add_argument("--env", action="append", default=[])
    args = ap.parse_args()

    gpu_ids = [int(x.strip()) for x in args.gpus.split(",") if x.strip()]
    slot_tag = "slot0" if gpu_ids[0] == 0 else "slot1"
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    croot = NVME_ROOT / "runtime_cache" / f"official_warm_{slot_tag}"
    for sub in ("home", "xdg", "flashinfer", "triton", "inductor", "deepgemm"):
        (croot / sub).mkdir(parents=True, exist_ok=True)

    extra_env: dict[str, str] = {}
    if args.preset == "p2_9":
        extra_env.update(P2_9_PRESET_ENV)
        args.enable_fastpath = True
        if not args.sparse_ckpt:
            args.sparse_ckpt = P2_9_PRESET_ENV["SGLANG_QWEN38_SPARSE_CKPT"]
    if args.sparse_ckpt:
        extra_env["SGLANG_QWEN38_SPARSE_CKPT"] = args.sparse_ckpt
    for kv in args.env:
        k, v = kv.split("=", 1)
        extra_env[k.strip()] = v.strip()
    extra_sglang_args: list[str] = []
    if args.disable_fi_ar:
        extra_sglang_args.append("--enforce-disable-flashinfer-allreduce-fusion")
    for a in args.sglang_arg:
        extra_sglang_args.extend(a.split())

    env = os.environ.copy()
    env.pop("PYTORCH_CUDA_ALLOC_CONF", None)
    env.pop("PYTHONPATH", None)
    env.pop("SGLANG_QWEN38_FASTPATH", None)
    env.pop("SGLANG_QWEN38_SPARSE_CKPT", None)
    env.update(
        CUDA_VISIBLE_DEVICES=",".join(str(g) for g in gpu_ids),
        OMP_NUM_THREADS="2",
        MKL_NUM_THREADS="2",
        SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION="0",
        SGLANG_JIT_DEEPGEMM_PRECOMPILE="0",
        SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN="1",
        SGLANG_ENABLE_STRICT_MEM_CHECK_DURING_IDLE="0",
        SGLANG_TORCH_PROFILER_DIR=str(out_dir / "torch_prof"),
        PYTHONNOUSERSITE="1",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        HOME=str(croot / "home"),
        XDG_CACHE_HOME=str(croot / "xdg"),
        FLASHINFER_WORKSPACE_BASE=str(croot / "flashinfer"),
        TRITON_CACHE_DIR=str(croot / "triton"),
        TORCHINDUCTOR_CACHE_DIR=str(croot / "inductor"),
        SGLANG_DG_CACHE_DIR=str(croot / "deepgemm"),
        PATH=f"/usr/local/cuda/bin:{env.get('PATH', '')}",
    )
    if args.enable_fastpath or args.sparse_ckpt:
        hook_dir = ensure_sitecustomize(f"{slot_tag}_{args.arm_name}")
        env["PYTHONPATH"] = f"{hook_dir}:{REPO_DIR}"
        env["SPARSE_BUILD_DIR"] = str(NVME_ROOT / "build")
        env["SPARSE_SKIP_AUTOTUNE"] = "1"
        if args.enable_fastpath:
            env["SGLANG_QWEN38_FASTPATH"] = "1"
        if args.sparse_ckpt:
            env["SGLANG_QWEN38_SPARSE_CKPT"] = args.sparse_ckpt
    env.update(extra_env)

    max_run_reqs = max(32, args.conc)
    cg_bs_list = [1, 4, 8, 16, 32]
    if args.conc > 32:
        for b in (48, 64, args.conc):
            if b <= max_run_reqs and b not in cg_bs_list:
                cg_bs_list.append(b)
        cg_bs_list.sort()

    rep_prefix = out_dir / f"nsys_{args.arm_name}"
    log_path = out_dir / f"sglang_{args.arm_name}.log"
    sgl_cmd = [
        SGLANG_PY, "-m", "sglang.launch_server",
        "--trust-remote-code",
        "--model-path", args.model_path,
        "--served-model-name", "qwen38-27b",
        "--dtype", "bfloat16",
        "--kv-cache-dtype", args.kv_cache_dtype,
        "--tp-size", str(len(gpu_ids)),
        "--mm-feature-transport", "cpu",
        "--chunked-prefill-size", "8192",
        "--max-prefill-tokens", "32768",
        "--context-length", "262144",
        "--mamba-full-memory-ratio", "0.25",
        "--mamba-max-states-per-path", "1",
        "--mamba-ssm-dtype", args.mamba_ssm_dtype,
        "--enable-linear-replayssm-spec",
        "--enable-cache-report",
        "--tokenizer-worker-num", "4",
        "--max-running-requests", str(max_run_reqs),
        "--mem-fraction-static", str(args.mem_frac),
        "--attention-backend", "fa3",
        "--mamba-radix-cache-strategy", "extra_buffer",
        "--speculative-algorithm", "EAGLE",
        "--speculative-num-steps", str(args.spec_steps),
        "--speculative-eagle-topk", "1",
        "--speculative-num-draft-tokens", str(args.spec_steps + 1),
        "--cuda-graph-bs-decode", *[str(b) for b in cg_bs_list],
        "--cuda-graph-bs-prefill", "16", "64", "256", "512", "1024", "2048", "4096",
        "--decode-log-interval", "10",
        "--host", "127.0.0.1",
        "--port", str(args.port),
    ] + (
        []
        if ("--nccl-port" in extra_sglang_args or "--dist-init-addr" in extra_sglang_args)
        else ["--nccl-port", str(args.port + 10000)]
    ) + extra_sglang_args

    nsys_bin = "/opt/nvidia/nsight-systems/2026.3.2/target-linux-x64/nsys"
    if not Path(nsys_bin).exists():
        nsys_bin = "/usr/local/cuda/bin/nsys" if Path("/usr/local/cuda/bin/nsys").exists() else "nsys"

    nsys_cmd = [
        nsys_bin, "profile",
        "--trace=cuda,nvtx",
        "--cuda-graph-trace=node",
        "--capture-range=cudaProfilerApi",
        "--capture-range-end=stop",
        "--force-overwrite=true",
        "-o", str(rep_prefix),
    ] + sgl_cmd

    tok = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    docs = load_real_token_corpus(tok)

    lf = log_path.open("w")
    proc = subprocess.Popen(
        nsys_cmd,
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=lf,
        stderr=subprocess.STDOUT,
        start_new_session=True,
        cwd=str(NVME_ROOT),
    )
    base_url = f"http://127.0.0.1:{args.port}"
    drive_info: dict[str, Any] = {}
    try:
        boot_s = asyncio.run(wait_healthy(proc, base_url, log_path=log_path, timeout_s=480.0))
        assert_startup_hooks_match_env(log_path, extra_env)
        print(f"[nsys:{args.arm_name}] ready in {boot_s:.1f}s (c={args.conc}, L={args.ctx_len}, hooks verified)", flush=True)
        drive_info = asyncio.run(
            drive_steady_decode_nsys(
                base_url, log_path, tok, docs, args.conc, args.ctx_len, args.decode_tokens, args.prof_duration_s
            )
        )
    finally:
        if proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
                proc.wait(timeout=25.0)
            except Exception:
                pass
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except Exception:
            pass
        time.sleep(1.0)
        lf.close()

    rep_file = Path(f"{rep_prefix}.nsys-rep")
    if not rep_file.exists():
        raise RuntimeError(f"Missing {rep_file}! Log tail:\n" + "\n".join(log_path.read_text().splitlines()[-30:]))

    sqlite_file = Path(f"{rep_prefix}.sqlite")
    subprocess.run(
        [nsys_bin, "export", "--type=sqlite", "--force-overwrite=true", "-o", str(sqlite_file), str(rep_file)],
        check=True,
    )
    nsys_metrics = analyze_sqlite(sqlite_file)
    if not args.keep_sqlite and sqlite_file.exists():
        sqlite_file.unlink()

    if args.baseline_json is not None and args.baseline_json.exists():
        base_doc = json.loads(args.baseline_json.read_text())
        base_metrics = base_doc.get("nsys_contention", base_doc)
        nsys_metrics["vs_serial_baseline"] = compare_against_serial(nsys_metrics, base_metrics)

    out_doc = {
        "arm_name": args.arm_name,
        "conc": args.conc,
        "ctx_len": args.ctx_len,
        "extra_env": extra_env,
        "drive": drive_info,
        "nsys_contention": nsys_metrics,
    }
    out_json = out_dir / f"contention_{args.arm_name}.json"
    out_json.write_text(json.dumps(out_doc, indent=2))

    vs = nsys_metrics.get("vs_serial_baseline") or {}
    print(
        f"[CONTENTION:{args.arm_name}] wall={nsys_metrics['wall_ms']}ms union={nsys_metrics['gpu_union_ms']}ms "
        f"ksum={nsys_metrics['kernel_sum_ms']}ms ov={nsys_metrics['temporal_overlap_us']}us "
        f"idx_topk={nsys_metrics['indexer_topk_us']}us "
        f"| net_union_saved={vs.get('net_union_saved_us')}us tax={vs.get('contention_tax_us')}us "
        f"free_hide={vs.get('true_free_hiding_pct')}% "
        f"| clean_tps={drive_info.get('clean_post_profile_tok_s')} sgl_tps={drive_info.get('sgl_pure_tps_p50')}",
        flush=True,
    )


if __name__ == "__main__":
    main()
