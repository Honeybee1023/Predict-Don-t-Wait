#!/usr/bin/env python3
"""Real-Production Blind-Spot Benchmark Suite for Qwen3.8-27B BF16 TP=4.

Extends our lockstep ceiling harness to explicitly measure every real-deployment
cost that pure greedy short/mid-context lockstep benchmarks hide:
  1. Startup & Static Resource Tax:
     - `boot_s`, `kv_available_tokens`, `max_concurrent_64k_sessions`,
       `mamba_pool_size`, captured decode/prefill CG buckets, active hook audit.
  2. Lockstep Decode Scaling Across Mid/Long/Ultra-Long Contexts (`temp=0`):
     - Default: `c1/16K`, `c16/64K`, `c32/64K`, `c8/128K`, `c16/128K`
       (exposes `>96K` indexer protrusion & high-batch HBM contention).
  3. Real Production Sampling Overhead (`c16/64K` & `c32/64K`):
     - `greedy` (`temp=0.0`) -> `P2_7` Sharded Greedy Verify (`512 B` AllGather)
     - `tb21_topk20` (`temp=1.0, top_p=0.95, top_k=20`) -> `SHARD_VERIFY_TOPK`
     - `openai_topp95` (`temp=1.0, top_p=0.95`, `top_k=-1`) -> exposes silent
       `35.8 MB` full-vocab FP32 AllGather fallback cliff!
  4. Prefill Scaling & Indexer K-Write Tax:
     - Cold prefill at `16K`, `64K`, `128K` (`ttft_ms`, `prefill_tok_s`)
     - Warm-64K short `EXTEND` at `+256` and `+2048` (`ttft_ms`, `cached_tokens`)
  5. Mixed Prefill-Decode Interference (Multi-Tenant / Agent ITL P99):
     - Holds `c=16` active `32K` streaming decode requests (`temp=1.0, top_p=0.95,
       top_k=20`) while injecting staggered `+2K`, `+8K`, `+32K` prefill arrivals.
     - Measures quiet ITL vs under-burst ITL p50/p95/p99/max and >100ms/>250ms spikes.
  6. Mamba 256-Boundary Catastrophic Miss Probe (`indep_021` reproducer):
     - Primes a `16,384` (`64 * 256`) prefix, then probes `16,384` (exact replay),
       `16,383` (`256k - 1`), and `16,384 + 64` (`+64` follow-up) to catch
       `cached_tokens -> 0` 1-second TTFT spikes!

Designed to run safely on Slot 1 (GPUs 4-7) using the repo directory containing
this script (`Path(__file__).resolve().parent.parent`), with zero interference
to any live Slot 0 run.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import aiohttp
from transformers import AutoTokenizer

REPO_DIR = Path(__file__).resolve().parent.parent
NVME_ROOT = Path("/tmp/pdw")
MODEL_BF16 = "/tmp/pdw/models/qwen3.8-27b"
SGLANG_PY = os.environ.get("PDW_SGLANG_PY", "/tmp/pdw/venv-sglang/bin/python")
# Prompt corpus for the decode benchmark. The paper used 64 captured Terminal-Bench 2.1 agent sessions
# (JSON with "sessions"); when that file is absent we fall back to public SWE-smith agent trajectories.
SLICE_SRC = Path(os.environ.get("PDW_DECODE_CORPUS", "/tmp/pdw/decode_corpus/replay_slice_64sess.json"))

# Authoritative 100% lossless P2_9 production preset (verified on Slot 0 live TB2.1 2x)
P2_9_PRESET_ENV: dict[str, str] = {
    "QWEN38_SPARSE_BS_CAP": "64",
    "SGLANG_FASTPATH_FAST_GDN_FOLD": "0",
    "SGLANG_FASTPATH_PRUNE_DRAFT_EXTEND_LM_HEAD": "1",
    "SGLANG_FASTPATH_SHARD_GREEDY_VERIFY": "1",
    "SGLANG_FASTPATH_SHARD_MTP_FC": "1",
    "SGLANG_FASTPATH_SHARD_MTP_LOGITS": "1",
    "SGLANG_FASTPATH_SHARD_VERIFY_TOPK": "1",
    "SGLANG_FASTPATH_SHARD_VERIFY_TOPP": "0",
    "SGLANG_FASTPATH_ZEROCOPY_GDN_VERIFY": "1",
    "SGLANG_GDN_DEFERRED_COMMIT": "1",
    "SGLANG_GDN_SHORT_EXTEND": "1",
    "SGLANG_GDN_SHORT_EXTEND_V3": "1",
    "SGLANG_GDN_TRACK_LAYERS_PER_CTA": "1",
    "SGLANG_GDN_VERIFY_BV": "16",
    "SGLANG_GDN_VERIFY_WARPS": "1",
    "SGLANG_OPT_MAMBA_SKIP_DECODE_LOCK": "0",
    "SGLANG_QWEN38_FASTPATH": "1",
    "SGLANG_QWEN38_SPARSE_CKPT": "/tmp/pdw/checkpoints/s2_ti_rope64_d128_muon_1e3_tok64M.pt",
    "SGLANG_QWEN38_SPARSE_K": "1024",
    "SGLANG_SPARSE_IDX_QONLY": "1",
    "SGLANG_SPARSE_IDX_WALL_ALIGN": "16",
    "SGLANG_SPARSE_IK_FP8": "1",
    "SGLANG_SPARSE_INTRA_OVERLAP": "1",
    "SGLANG_SPARSE_MTP_EXTEND_SHARE": "1",
    "SGLANG_SPARSE_MTP_SHARE_LAST_PAIR": "1",
    "SGLANG_SPARSE_OVERLAP_K_SCATTER": "0",
    "SGLANG_SPARSE_PREDICTIVE_SHIFT": "0.5",
    "SGLANG_SPARSE_PREFILL_K_OVERLAP": "0",
    "SGLANG_SPARSE_PREFILL_P32": "0",
    "SGLANG_SPARSE_PRE_WAIT_K_SCATTER": "1",
    "SGLANG_SPARSE_W6_FP8_TC": "1",
    "SGLANG_SPARSE_W6_PERSISTENT": "1",
    "SGLANG_SPARSE_W6_TARGET_CTAS": "528",
}


def assert_startup_hooks_match_env(log_path: Path, env: dict[str, str]) -> None:
    """Fail fast if any requested P2_9/Phase-4 hook env var did not take effect."""
    txt = log_path.read_text(errors="replace") if log_path.exists() else ""
    errs: list[str] = []
    if env.get("SGLANG_QWEN38_SPARSE_CKPT"):
        exp_k = env.get("SGLANG_QWEN38_SPARSE_K", "4096")
        exp_fp8 = "True" if env.get("SGLANG_SPARSE_IK_FP8", "0") == "1" else "False"
        if f"k={exp_k}, ik_fp8={exp_fp8}" not in txt:
            errs.append(f"Expected 'k={exp_k}, ik_fp8={exp_fp8}' in sparse boot banner")
        if env.get("SGLANG_SPARSE_W7_BALANCED", "0") == "1" and "w7_balanced=True" not in txt:
            errs.append("Expected 'w7_balanced=True' in sparse boot banner")
        if env.get("SGLANG_SPARSE_SR3_FAST_OUT", "0") == "1" and "sr3_fast_out=True" not in txt:
            errs.append("Expected 'sr3_fast_out=True' in sparse boot banner")
    if env.get("SGLANG_FASTPATH_SHARD_MTP_LOGITS") == "1":
        if "shard_mtp_logits=True" not in txt:
            errs.append("Expected 'shard_mtp_logits=True' in fastpath MTP banner")
    if env.get("SGLANG_GDN_SHORT_EXTEND_V3") == "1":
        if "v3" not in txt.lower() or "[gdn_short_extend]" not in txt:
            errs.append("Expected GDN Short-EXTEND v3 banner in boot log")
    if env.get("SGLANG_GDN_DEFERRED_COMMIT") == "1":
        if "gdn_deferred_commit" not in txt and "deferred" not in txt.lower():
            errs.append("Expected GDN deferred commit hook loaded in boot log")
    if env.get("SGLANG_GDN_VERIFY_CUDA") == "1":
        if "Loaded native CUDA verify kernel" not in txt:
            errs.append("Expected 'Loaded native CUDA verify kernel' in boot log")
    if env.get("SGLANG_FASTPATH_CUDA", "1") == "1" and env.get("SGLANG_FASTPATH_ZEROCOPY_GDN_VERIFY") == "1":
        if "Native CUDA conv1d_verify_w4_silu ACTIVE" not in txt:
            errs.append("Expected 'Native CUDA conv1d_verify_w4_silu ACTIVE' in boot log")
        if env.get("SGLANG_FASTPATH_FP8_QUANT_FUSION", "0") != "1":
            if "Native CUDA rms_norm_gated_v128 ACTIVE" not in txt:
                errs.append("Expected 'Native CUDA rms_norm_gated_v128 ACTIVE' in boot log")
    if "SGLANG_SPARSE_GREEN_CTX_AR_SMS" in env:
        errs.append("Typo env var SGLANG_SPARSE_GREEN_CTX_AR_SMS detected; use SGLANG_SPARSE_SYNC_GREEN_AR_SMS + SGLANG_SPARSE_SYNC_ONLY_SLICE=1")
    if int(env.get("SGLANG_SPARSE_SYNC_GREEN_AR_SMS", "0") or "0") > 0:
        if env.get("SGLANG_SPARSE_SYNC_ONLY_SLICE", "0") != "1":
            errs.append("SGLANG_SPARSE_SYNC_GREEN_AR_SMS > 0 requires SGLANG_SPARSE_SYNC_ONLY_SLICE=1")
        if "Enabled Disjoint Green Contexts" not in txt:
            errs.append("Expected 'Enabled Disjoint Green Contexts' in boot log for P4_5")
    if errs:
        raise RuntimeError("Startup hook verification FAILED:\n  - " + "\n  - ".join(errs))


def pct(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round((p / 100.0) * (len(s) - 1)))))
    return float(s[idx])


def _load_swesmith_token_corpus(tokenizer: AutoTokenizer, max_docs: int = 64) -> list[list[int]]:
    from datasets import load_dataset

    from sparseattn.research.build_filtered_coding_corpus import _render_swesmith_messages

    docs: list[list[int]] = []
    for row in load_dataset("SWE-bench/SWE-smith-trajectories", split="tool", streaming=True):
        text = _render_swesmith_messages(tokenizer, row.get("messages"))
        if not text:
            continue
        ids = tokenizer.encode(text, add_special_tokens=False)
        if len(ids) >= 8192:
            docs.append(ids)
        if len(docs) >= max_docs:
            break
    print(f"[corpus] {SLICE_SRC} not found; using {len(docs)} SWE-smith trajectories instead", flush=True)
    return docs


def load_real_token_corpus(tokenizer: AutoTokenizer) -> list[list[int]]:
    if not SLICE_SRC.exists():
        return _load_swesmith_token_corpus(tokenizer)
    data = json.loads(SLICE_SRC.read_text())
    docs: list[list[int]] = []
    for sess in data.get("sessions", []):
        parts: list[str] = []
        for m in sess.get("init_messages", []):
            c = m.get("content") or ""
            if isinstance(c, list):
                c = "\n".join(str(x.get("text", "")) for x in c if isinstance(x, dict))
            parts.append(str(c))
        for t in sess.get("turns", []):
            c = t.get("user_content") or ""
            if c:
                parts.append(str(c))
        ids = tokenizer.encode("\n\n".join(parts), add_special_tokens=False)
        if len(ids) >= 2048:
            docs.append(ids)
    if not docs:
        raise RuntimeError(f"No usable real documents found in {SLICE_SRC}")
    print(
        f"[corpus] Loaded {len(docs)} real TB2.1 token streams "
        f"(total {sum(len(d) for d in docs):,} tokens, max={max(len(d) for d in docs):,})",
        flush=True,
    )
    return docs


def build_unique_prompts(
    tokenizer: AutoTokenizer,
    docs: list[list[int]],
    conc: int,
    ctx_len: int,
    tag: str,
) -> list[list[int]]:
    prompts: list[list[int]] = []
    suffix = tokenizer.encode(
        "\n\nSummarize the root cause, key files, and concrete next patch steps in detail.\n",
        add_special_tokens=False,
    )
    for i in range(conc):
        prefix = tokenizer.encode(
            f"[prod_suite tag={tag} req={i:03d} target_ctx={ctx_len}]\n",
            add_special_tokens=False,
        )
        need = max(64, ctx_len - len(prefix) - len(suffix))
        body: list[int] = []
        doc_idx = i % len(docs)
        offset = (i * 1997 + ctx_len * 7) % max(1, len(docs[doc_idx]) - 512)
        while len(body) < need:
            d = docs[doc_idx]
            chunk = d[offset : offset + (need - len(body))]
            body.extend(chunk)
            doc_idx = (doc_idx + 1) % len(docs)
            offset = 0
        prompts.append(prefix + body[:need] + suffix)
    return prompts


# Real uneven-length concurrency scenarios modeled on live TB2.1 traffic
# (all total context sums kept safely below 1.50M tokens to avoid KV eviction at mem_frac=0.78)
SKEWED_SCENARIOS: dict[str, list[int]] = {
    "tb21_c16": [
        200 * 1024, 185 * 1024, 165 * 1024, 150 * 1024,
        128 * 1024, 110 * 1024, 92 * 1024, 80 * 1024,
        64 * 1024, 48 * 1024, 36 * 1024, 24 * 1024,
        16 * 1024, 10 * 1024, 6 * 1024, 4 * 1024,
    ],
    "skew_1x200K_15x16K": [200 * 1024] + [16 * 1024] * 15,
    "tb21_c24": [
        160 * 1024, 148 * 1024, 136 * 1024, 124 * 1024,
        112 * 1024, 100 * 1024, 90 * 1024, 80 * 1024,
        72 * 1024, 64 * 1024, 56 * 1024, 48 * 1024,
        42 * 1024, 36 * 1024, 30 * 1024, 24 * 1024,
        20 * 1024, 16 * 1024, 12 * 1024, 10 * 1024,
        8 * 1024, 6 * 1024, 4 * 1024, 2 * 1024,
    ],
}


def build_skewed_prompts(
    tokenizer: AutoTokenizer,
    docs: list[list[int]],
    ctx_lens: list[int],
    tag: str,
) -> list[list[int]]:
    prompts: list[list[int]] = []
    suffix = tokenizer.encode(
        "\n\nSummarize the root cause, key files, and concrete next patch steps in detail.\n",
        add_special_tokens=False,
    )
    for i, ctx_len in enumerate(ctx_lens):
        prefix = tokenizer.encode(
            f"[prod_suite tag={tag} req={i:03d} target_ctx={ctx_len}]\n",
            add_special_tokens=False,
        )
        need = max(64, ctx_len - len(prefix) - len(suffix))
        body: list[int] = []
        doc_idx = i % len(docs)
        offset = (i * 1997 + ctx_len * 7) % max(1, len(docs[doc_idx]) - 512)
        while len(body) < need:
            d = docs[doc_idx]
            chunk = d[offset : offset + (need - len(body))]
            body.extend(chunk)
            doc_idx = (doc_idx + 1) % len(docs)
            offset = 0
        prompts.append(prefix + body[:need] + suffix)
    return prompts


class GpuTelemetrySampler:
    def __init__(self, gpu_ids: list[int], interval_s: float = 0.25) -> None:
        self.gpu_ids = gpu_ids
        self.interval_s = interval_s
        self.samples: list[dict[str, float]] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _poll_once(self) -> dict[str, float] | None:
        try:
            out = subprocess.check_output(
                [
                    "nvidia-smi",
                    f"--id={','.join(str(g) for g in self.gpu_ids)}",
                    "--query-gpu=utilization.gpu,utilization.memory,memory.used,power.draw",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
                timeout=2.0,
            )
        except Exception:
            return None
        sms, hbms, mems, pwrs = [], [], [], []
        for line in out.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 4:
                continue
            try:
                sms.append(float(parts[0]))
                hbms.append(float(parts[1]))
                mems.append(float(parts[2]))
                pwrs.append(float(parts[3]))
            except ValueError:
                continue
        if not sms:
            return None
        return {
            "t": time.monotonic(),
            "sm": sum(sms) / len(sms),
            "hbm": sum(hbms) / len(hbms),
            "mem": max(mems),
            "pwr": sum(pwrs) / len(pwrs),
        }

    def start(self) -> None:
        self._stop.clear()
        self.samples.clear()

        def _loop() -> None:
            while not self._stop.is_set():
                row = self._poll_once()
                if row is not None:
                    self.samples.append(row)
                self._stop.wait(self.interval_s)

        self._thread = threading.Thread(target=_loop, daemon=True)
        self._thread.start()

    def stop(self) -> dict[str, float]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
        if not self.samples:
            return {}
        return {
            "sm_p50_pct": round(pct([s["sm"] for s in self.samples], 50), 1),
            "hbm_bw_p50_pct": round(pct([s["hbm"] for s in self.samples], 50), 1),
            "hbm_bw_p90_pct": round(pct([s["hbm"] for s in self.samples], 90), 1),
            "peak_mem_mib": round(max(s["mem"] for s in self.samples), 1),
            "power_w_mean": round(sum(s["pwr"] for s in self.samples) / len(self.samples), 1),
            "n_samples": len(self.samples),
        }


def parse_startup_audit(log_path: Path) -> dict[str, Any]:
    txt = log_path.read_text(errors="replace") if log_path.exists() else ""
    audit: dict[str, Any] = {
        "has_fastpath_hook": "[sglang_qwen38_fastpath]" in txt,
        "has_sparse_hook": "[sglang_qwen38_sparse]" in txt,
        "has_gdn_deferred_hook": "[gdn_deferred_commit]" in txt,
        "has_gdn_short_extend_hook": "[gdn_short_extend]" in txt,
    }
    patterns = {
        "mamba_pool_size": r"Mamba Cache is allocated\.\s*max_mamba_cache_size:\s*(\d+)",
        "kv_pool_tokens": r"KV Cache is allocated\. #tokens:\s*(\d+)",
        "avail_kv_tokens": r"available_size=(\d+)",
        "capture_bs": r"Capture cuda graph bs\s*(\[[^\]]+\])",
        "prefill_cg_buckets": r"Capturing prefill cuda graph.*?(?:\[[^\]]+\])",
        "draft_extend_cg": r"(Capture draft extend cuda graph[^\n]+)",
        "ar_backend": r"(AllReduce|trtllm_allreduce|custom_allreduce|pynccl)[^\n]*",
        "mamba_dtype": r"mamba_ssm_dtype=([a-zA-Z0-9_]+)",
        "mamba_strategy": r"mamba_radix_cache_strategy=([a-zA-Z0-9_]+)",
        "sparse_boot": r"(\[sglang_qwen38_sparse\][^\n]+)",
    }
    for key, pat in patterns.items():
        m = re.search(pat, txt)
        if m:
            audit[key] = m.group(1) if m.lastindex else m.group(0)
    kv_tok = None
    for k in ("kv_pool_tokens", "avail_kv_tokens"):
        if k in audit:
            try:
                kv_tok = int(audit[k])
                break
            except ValueError:
                pass
    if kv_tok is not None:
        audit["kv_tokens_int"] = kv_tok
        audit["max_concurrent_64k_sessions"] = round(kv_tok / 65536.0, 2)
    return audit


def parse_sglang_decode_window(log_path: Path, start_offset: int, target_bs: int) -> dict[str, Any]:
    if not log_path.exists():
        return {}
    with log_path.open("rb") as f:
        f.seek(start_offset)
        chunk = f.read().decode("utf-8", errors="replace")
    pat = re.compile(
        r"Decode batch,\s*#running-req:\s*(\d+),\s*#(?:full\s+)?token:\s*(\d+),\s*(?:full\s+)?token usage:\s*([0-9.]+),"
        r"(?:\s*mamba num:\s*\d+,)?(?:\s*mamba usage:\s*([0-9.]+),)?.*?"
        r"accept len(?:gth)?:\s*([0-9.]+),.*?"
        r"gen throughput \(token/s\):\s*([0-9.]+)"
    )
    rows = []
    for m in pat.finditer(chunk):
        bs = int(m.group(1))
        rows.append(
            {
                "bs": bs,
                "tokens": int(m.group(2)),
                "kv_u": float(m.group(3)),
                "mamba_u": float(m.group(4)) if m.group(4) else None,
                "acc": float(m.group(5)),
                "tps": float(m.group(6)),
            }
        )
    if not rows:
        return {}
    steady = [r for r in rows if r["bs"] == target_bs]
    use = steady if steady else rows
    return {
        "sgl_steady_rows": len(steady),
        "sgl_total_rows": len(rows),
        "sgl_pure_tps_p50": round(pct([r["tps"] for r in use], 50), 1),
        "sgl_pure_tps_mean": round(sum(r["tps"] for r in use) / len(use), 1),
        "accept_len_p50": round(pct([r["acc"] for r in use], 50), 2),
        "kv_u_max": round(max(r["kv_u"] for r in use), 3),
        "mamba_u_max": round(max((r["mamba_u"] or 0.0) for r in use), 3),
    }


async def flush_cache(session: aiohttp.ClientSession, base_url: str) -> None:
    async with session.post(f"{base_url}/flush_cache") as resp:
        await resp.read()


async def scrape_kv_metrics(session: aiohttp.ClientSession, base_url: str) -> dict[str, float]:
    out: dict[str, float] = {}
    try:
        async with session.get(f"{base_url}/metrics") as resp:
            txt = await resp.text()
        for metric in (
            "sglang:token_usage",
            "sglang:mamba_usage",
            "sglang:kv_available_tokens",
            "sglang:kv_used_tokens",
            "sglang:spec_accept_length",
        ):
            m = re.search(rf"^{re.escape(metric)}\{{[^}}]*\}}\s+([0-9.eE+-]+)", txt, re.M)
            if not m:
                m = re.search(rf"^{re.escape(metric)}\s+([0-9.eE+-]+)", txt, re.M)
            if m:
                out[metric.split(":", 1)[1]] = float(m.group(1))
    except Exception:
        pass
    return out


async def run_lockstep_point(
    session: aiohttp.ClientSession,
    base_url: str,
    log_path: Path,
    gpu_ids: list[int],
    prompts: list[list[int]],
    max_new_tokens: int,
    sampling_params: dict[str, Any],
    label: str,
    do_flush: bool = True,
) -> dict[str, Any]:
    conc = len(prompts)
    prefill_wall_s = 0.0
    prompt_toks = sum(len(p) for p in prompts)
    if do_flush:
        await flush_cache(session, base_url)
        await asyncio.sleep(0.3)

        # Phase 1: Warm exact KV prefixes via 1-token prefill
        t_pre0 = time.perf_counter()

        async def _warm_one(ids: list[int]) -> dict[str, Any]:
            payload = {
                "input_ids": ids,
                "sampling_params": {"max_new_tokens": 1, "temperature": 0.0, "ignore_eos": True},
            }
            async with session.post(f"{base_url}/generate", json=payload) as resp:
                if resp.status != 200:
                    raise RuntimeError(f"warm HTTP {resp.status}: {(await resp.text())[:300]}")
                return await resp.json()

        warm_res = await asyncio.gather(*[_warm_one(p) for p in prompts])
        t_pre1 = time.perf_counter()
        prompt_toks = sum(int(r.get("meta_info", {}).get("prompt_tokens", len(p))) for r, p in zip(warm_res, prompts))
        prefill_wall_s = max(1e-6, t_pre1 - t_pre0)
        await asyncio.sleep(0.25)

    # Phase 2: Lockstep streaming decode (+2 continuation tokens to hit the leaf Mamba/KV state cleanly)
    log_offset = log_path.stat().st_size if log_path.exists() else 0
    sampler = GpuTelemetrySampler(gpu_ids, interval_s=0.25)
    sampler.start()
    t0 = time.perf_counter()

    sp = {"max_new_tokens": max_new_tokens, "ignore_eos": True}
    sp.update(sampling_params)

    async def _dec_one(ids: list[int]) -> dict[str, Any]:
        payload = {"input_ids": ids + [198, 198], "sampling_params": sp, "stream": True}
        ttft_ms = 0.0
        t_start = time.perf_counter()
        t_first: float | None = None
        t_prev: float | None = None
        prev_toks = 0
        itls: list[float] = []
        tok_events: list[tuple[float, int]] = []
        meta: dict[str, Any] = {}
        last_text = ""
        async with session.post(f"{base_url}/generate", json=payload) as resp:
            if resp.status != 200:
                raise RuntimeError(f"decode HTTP {resp.status}: {(await resp.text())[:300]}")
            async for raw in resp.content:
                line = raw.decode("utf-8", errors="ignore").strip()
                if not line.startswith("data:"):
                    continue
                body = line[5:].strip()
                if not body or body == "[DONE]":
                    continue
                obj = json.loads(body)
                now = time.perf_counter()
                if "text" in obj and isinstance(obj["text"], str):
                    last_text = obj["text"]
                mi = obj.get("meta_info") or {}
                comp = int(mi.get("completion_tokens", 0) or 0)
                if comp > prev_toks:
                    delta = comp - prev_toks
                    if t_prev is None:
                        t_first = now
                        ttft_ms = (now - t_start) * 1000.0
                    else:
                        dt_ms = (now - t_prev) * 1000.0
                        per_tok = dt_ms / max(1, delta)
                        itls.extend([per_tok] * delta)
                        tok_events.append((now, delta))
                    t_prev = now
                    prev_toks = comp
                if mi:
                    meta = mi
        t_end = time.perf_counter()
        return {
            "ttft_ms": ttft_ms,
            "t_first": t_first if t_first is not None else t_start,
            "t_last": t_prev if t_prev is not None else t_end,
            "wall_s": t_end - t_start,
            "dec_s": max(1e-6, (t_end - t_start) - ttft_ms / 1000.0),
            "comp_toks": int(meta.get("completion_tokens", prev_toks) or prev_toks),
            "cached_toks": int(meta.get("cached_tokens", 0) or 0),
            "prompt_toks": int(meta.get("prompt_tokens", len(ids) + 2) or (len(ids) + 2)),
            "itls": itls,
            "tok_events": tok_events,
            "text": last_text,
        }

    dec_res = await asyncio.gather(*[_dec_one(p) for p in prompts])
    t1 = time.perf_counter()
    gpu_stats = sampler.stop()
    sgl_stats = parse_sglang_decode_window(log_path, log_offset, target_bs=conc)

    total_comp = sum(r["comp_toks"] for r in dec_res)
    total_cached = sum(r["cached_toks"] for r in dec_res)
    total_prompt = sum(r["prompt_toks"] for r in dec_res)
    all_itls = [x for r in dec_res for x in r["itls"]]
    wall_s = max(1e-6, t1 - t0)
    ttft_med = pct([r["ttft_ms"] for r in dec_res], 50)
    dec_span_s = max(1e-6, wall_s - ttft_med / 1000.0)
    wall_decode_tps = total_comp / dec_span_s

    ov_start = max(r["t_first"] for r in dec_res)
    ov_end = min(r["t_last"] for r in dec_res)
    if ov_end > ov_start + 0.1:
        ov_toks = sum(d for r in dec_res for (ts, d) in r["tok_events"] if ov_start < ts <= ov_end)
        lockstep_tps = ov_toks / (ov_end - ov_start)
    else:
        lockstep_tps = wall_decode_tps

    row = {
        "label": label,
        "conc": conc,
        "avg_ctx_len": round(total_prompt / max(1, conc), 1),
        "max_ctx_len": max(r["prompt_toks"] for r in dec_res),
        "min_ctx_len": min(r["prompt_toks"] for r in dec_res),
        "sampling_params": sampling_params,
        "prefill_wall_s": round(prefill_wall_s, 3),
        "prefill_tok_s": round(prompt_toks / prefill_wall_s, 1) if prefill_wall_s > 0 else None,
        "cache_hit_pct": round(100.0 * total_cached / max(1, total_prompt), 2),
        "total_comp_tokens": total_comp,
        "wall_s": round(wall_s, 3),
        "ttft_p50_ms": round(ttft_med, 2),
        "lockstep_tok_s": round(lockstep_tps, 1),
        "wall_decode_tok_s": round(wall_decode_tps, 1),
        "per_req_tok_s": round(lockstep_tps / max(1, conc), 2),
        "itl_p50_ms": round(pct(all_itls, 50), 3),
        "itl_p90_ms": round(pct(all_itls, 90), 3),
        "itl_p99_ms": round(pct(all_itls, 99), 3),
        **sgl_stats,
        **gpu_stats,
    }
    if float(sampling_params.get("temperature", 1.0)) == 0.0 and dec_res:
        t0_txt = dec_res[0].get("text") or ""
        row["req0_text_sha256"] = hashlib.sha256(t0_txt.encode("utf-8")).hexdigest()[:16]
        row["req0_text_head"] = t0_txt[:120]
    print(
        f"[lockstep:{label}] tps={row['lockstep_tok_s']} (sgl={row.get('sgl_pure_tps_p50')}, {row['per_req_tok_s']}/req) "
        f"itl50={row['itl_p50_ms']}ms itl99={row['itl_p99_ms']}ms "
        f"acc={row.get('accept_len_p50')} hit={row['cache_hit_pct']}% "
        f"hbm={row.get('hbm_bw_p50_pct')}%",
        flush=True,
    )
    return row


async def run_prefill_scaling_probes(
    session: aiohttp.ClientSession,
    base_url: str,
    tokenizer: AutoTokenizer,
    docs: list[list[int]],
) -> dict[str, Any]:
    out: dict[str, Any] = {"cold_prefill": {}, "warm_64k_extend": {}}

    # Cold prefill: 16K, 64K, 128K (2 reps each, flushed)
    for ctx_len in (16384, 65536, 131072):
        ttfts: list[float] = []
        tok_rates: list[float] = []
        for rep in range(2):
            await flush_cache(session, base_url)
            await asyncio.sleep(0.2)
            ids = build_unique_prompts(tokenizer, docs, 1, ctx_len, f"cold_{ctx_len}_r{rep}")[0]
            t0 = time.perf_counter()
            async with session.post(
                f"{base_url}/generate",
                json={"input_ids": ids, "sampling_params": {"max_new_tokens": 1, "temperature": 0.0, "ignore_eos": True}},
            ) as resp:
                if resp.status != 200:
                    raise RuntimeError(f"cold prefill {ctx_len} HTTP {resp.status}: {(await resp.text())[:300]}")
                j = await resp.json()
            dt = time.perf_counter() - t0
            mi = j.get("meta_info", {})
            ptok = int(mi.get("prompt_tokens", len(ids)) or len(ids))
            ttfts.append(dt * 1000.0)
            tok_rates.append(ptok / max(1e-6, dt))
        out["cold_prefill"][f"{ctx_len // 1024}K"] = {
            "ttft_p50_ms": round(pct(ttfts, 50), 2),
            "ttft_all_ms": [round(x, 2) for x in ttfts],
            "prefill_tok_s": round(pct(tok_rates, 50), 1),
        }
        print(
            f"[cold_prefill:{ctx_len // 1024}K] ttft={out['cold_prefill'][f'{ctx_len // 1024}K']['ttft_p50_ms']}ms "
            f"({out['cold_prefill'][f'{ctx_len // 1024}K']['prefill_tok_s']} tok/s)",
            flush=True,
        )

    # Warm-64K short extend (+256 and +2048, 4 reps each)
    await flush_cache(session, base_url)
    await asyncio.sleep(0.2)
    base_ids = build_unique_prompts(tokenizer, docs, 1, 65536, "warm64k_base")[0]
    async with session.post(
        f"{base_url}/generate",
        json={"input_ids": base_ids, "sampling_params": {"max_new_tokens": 1, "temperature": 0.0, "ignore_eos": True}},
    ) as resp:
        await resp.json()

    for delta in (256, 2048):
        ttfts = []
        cached_list = []
        for rep in range(4):
            extra = tokenizer.encode(f"\n[extend_probe delta={delta} rep={rep}] ", add_special_tokens=False)
            d = docs[(rep + 5) % len(docs)]
            tail = (extra + d)[:delta]
            ids = base_ids + tail
            t0 = time.perf_counter()
            async with session.post(
                f"{base_url}/generate",
                json={"input_ids": ids, "sampling_params": {"max_new_tokens": 1, "temperature": 0.0, "ignore_eos": True}},
            ) as resp:
                if resp.status != 200:
                    raise RuntimeError(f"warm extend +{delta} HTTP {resp.status}: {(await resp.text())[:300]}")
                j = await resp.json()
            dt_ms = (time.perf_counter() - t0) * 1000.0
            mi = j.get("meta_info", {})
            ttfts.append(dt_ms)
            cached_list.append(int(mi.get("cached_tokens", 0) or 0))
        out["warm_64k_extend"][f"+{delta}"] = {
            "ttft_p50_ms": round(pct(ttfts, 50), 2),
            "ttft_mean_ms": round(sum(ttfts) / len(ttfts), 2),
            "ttft_all_ms": [round(x, 2) for x in ttfts],
            "cached_tokens_p50": int(pct([float(c) for c in cached_list], 50)),
        }
        print(
            f"[warm64k_extend:+{delta}] ttft_p50={out['warm_64k_extend'][f'+{delta}']['ttft_p50_ms']}ms "
            f"cached={out['warm_64k_extend'][f'+{delta}']['cached_tokens_p50']}",
            flush=True,
        )
    return out


async def run_mixed_prefill_decode_interference(
    session: aiohttp.ClientSession,
    base_url: str,
    tokenizer: AutoTokenizer,
    docs: list[list[int]],
    gpu_ids: list[int],
    decode_conc: int = 16,
    decode_ctx: int = 32768,
    decode_tokens: int = 1536,
) -> dict[str, Any]:
    """Holds `c=16` active `32K` TB2.1-sampled decode streams while injecting
    staggered `+2K` warm, `+8K` cold, and `+32K` cold prefill arrivals."""
    await flush_cache(session, base_url)
    await asyncio.sleep(0.3)

    dec_prompts = build_unique_prompts(tokenizer, docs, decode_conc, decode_ctx, "mix_dec")
    # Warm the 16 decode prefixes
    async def _warm(ids: list[int]) -> None:
        async with session.post(
            f"{base_url}/generate",
            json={"input_ids": ids, "sampling_params": {"max_new_tokens": 1, "temperature": 0.0, "ignore_eos": True}},
        ) as resp:
            if resp.status != 200:
                raise RuntimeError(f"mix warm HTTP {resp.status}: {(await resp.text())[:300]}")
            await resp.json()

    await asyncio.gather(*[_warm(p) for p in dec_prompts])
    # Also warm 2 extra 32K prefixes for the +2K warm-extend burst injectors
    warm_inj_bases = build_unique_prompts(tokenizer, docs, 2, decode_ctx, "mix_warm_inj")
    await asyncio.gather(*[_warm(p) for p in warm_inj_bases])
    await asyncio.sleep(0.25)

    # Build 6 staggered burst prompts colliding directly with active decode (~5-7s window):
    # 2x (+2K warm), 2x (+8K cold), 2x (+32K cold)
    inj_plan: list[tuple[float, str, list[int]]] = [
        (0.7, "warm_+2K_a", warm_inj_bases[0] + docs[10][:2048]),
        (1.3, "warm_+2K_b", warm_inj_bases[1] + docs[11][:2048]),
        (1.9, "cold_8K_a", build_unique_prompts(tokenizer, docs, 1, 8192, "inj_8k_a")[0]),
        (2.5, "cold_8K_b", build_unique_prompts(tokenizer, docs, 1, 8192, "inj_8k_b")[0]),
        (3.2, "cold_32K_a", build_unique_prompts(tokenizer, docs, 1, 32768, "inj_32k_a")[0]),
        (4.1, "cold_32K_b", build_unique_prompts(tokenizer, docs, 1, 32768, "inj_32k_b")[0]),
    ]

    t_global0 = time.perf_counter()
    quiet_itls: list[float] = []
    burst_itls: list[float] = []
    all_itls: list[float] = []
    burst_ttfts: list[dict[str, Any]] = []
    burst_start_t = t_global0 + 0.65

    sampler = GpuTelemetrySampler(gpu_ids, interval_s=0.25)
    sampler.start()

    async def _stream_dec(ids: list[int]) -> int:
        payload = {
            "input_ids": ids + [198, 198],
            "sampling_params": {
                "max_new_tokens": decode_tokens,
                "temperature": 1.0,
                "top_p": 0.95,
                "top_k": 20,
                "ignore_eos": True,
            },
            "stream": True,
        }
        t_prev: float | None = None
        prev_toks = 0
        async with session.post(f"{base_url}/generate", json=payload) as resp:
            if resp.status != 200:
                raise RuntimeError(f"mix dec HTTP {resp.status}: {(await resp.text())[:300]}")
            async for raw in resp.content:
                line = raw.decode("utf-8", errors="ignore").strip()
                if not line.startswith("data:"):
                    continue
                body = line[5:].strip()
                if not body or body == "[DONE]":
                    continue
                obj = json.loads(body)
                now = time.perf_counter()
                comp = int((obj.get("meta_info") or {}).get("completion_tokens", 0) or 0)
                if comp > prev_toks:
                    if t_prev is not None:
                        dt_ms = (now - t_prev) * 1000.0
                        per_tok = dt_ms / max(1, comp - prev_toks)
                        all_itls.append(dt_ms)  # wall-clock chunk arrival gap (captures true stall!)
                        if now < burst_start_t:
                            quiet_itls.append(per_tok)
                        else:
                            burst_itls.append(per_tok)
                    t_prev = now
                    prev_toks = comp
        return prev_toks

    async def _inject_bursts() -> None:
        for delay_s, name, ids in inj_plan:
            sleep_for = (t_global0 + delay_s) - time.perf_counter()
            if sleep_for > 0:
                await asyncio.sleep(sleep_for)
            t_b0 = time.perf_counter()
            async with session.post(
                f"{base_url}/generate",
                json={"input_ids": ids, "sampling_params": {"max_new_tokens": 1, "temperature": 0.0, "ignore_eos": True}},
            ) as resp:
                if resp.status != 200:
                    raise RuntimeError(f"mix burst {name} HTTP {resp.status}: {(await resp.text())[:300]}")
                j = await resp.json()
            t_b1 = time.perf_counter()
            mi = j.get("meta_info", {})
            burst_ttfts.append(
                {
                    "name": name,
                    "ttft_ms": round((t_b1 - t_b0) * 1000.0, 2),
                    "prompt_tokens": int(mi.get("prompt_tokens", len(ids)) or len(ids)),
                    "cached_tokens": int(mi.get("cached_tokens", 0) or 0),
                }
            )

    dec_tasks = [asyncio.create_task(_stream_dec(p)) for p in dec_prompts]
    inj_task = asyncio.create_task(_inject_bursts())
    comp_counts = await asyncio.gather(*dec_tasks)
    t_dec_done = time.perf_counter()
    await inj_task
    t_global1 = time.perf_counter()
    gpu_stats = sampler.stop()

    dec_wall_s = max(1e-6, t_dec_done - t_global0)
    wall_s = max(1e-6, t_global1 - t_global0)
    total_toks = sum(comp_counts)
    res = {
        "decode_conc": decode_conc,
        "decode_ctx": decode_ctx,
        "total_decode_tokens": total_toks,
        "decode_wall_s": round(dec_wall_s, 3),
        "wall_s": round(wall_s, 3),
        "effective_mixed_decode_tps": round(total_toks / dec_wall_s, 1),
        "quiet_itl_p50_ms": round(pct(quiet_itls, 50), 2),
        "quiet_itl_p95_ms": round(pct(quiet_itls, 95), 2),
        "under_burst_itl_p50_ms": round(pct(burst_itls, 50), 2),
        "under_burst_itl_p95_ms": round(pct(burst_itls, 95), 2),
        "under_burst_itl_p99_ms": round(pct(burst_itls, 99), 2),
        "under_burst_chunk_gap_p99_ms": round(pct(all_itls, 99), 2),
        "under_burst_chunk_gap_max_ms": round(max(all_itls) if all_itls else 0.0, 2),
        "stall_spikes_gt_100ms": sum(1 for x in all_itls if x > 100.0),
        "stall_spikes_gt_250ms": sum(1 for x in all_itls if x > 250.0),
        "burst_injections": burst_ttfts,
        **gpu_stats,
    }
    print(
        f"[mixed_interference] tps={res['effective_mixed_decode_tps']} "
        f"quiet_itl50={res['quiet_itl_p50_ms']}ms burst_itl50/99={res['under_burst_itl_p50_ms']}/{res['under_burst_itl_p99_ms']}ms "
        f"max_stall={res['under_burst_chunk_gap_max_ms']}ms (>100ms={res['stall_spikes_gt_100ms']}, >250ms={res['stall_spikes_gt_250ms']})",
        flush=True,
    )
    return res


async def run_mamba_256_boundary_probe(
    session: aiohttp.ClientSession,
    base_url: str,
    tokenizer: AutoTokenizer,
    docs: list[list[int]],
) -> dict[str, Any]:
    """Reproduces the `indep_021` Mamba 256/8192-multiple boundary cache-miss bug.

    1. Prime an exact `16,384` (= 64 * 256 = 2 * 8192) token prompt with `max_new_tokens=1`.
    2. Probe:
       - `exact_16384`: replay exact `16,384` tokens (SGLang backs up 1 token to
         `16,383` -> drops back to the previous Mamba snapshot: 0 or 8,192!)
       - `minus1_16383`: `16,383` tokens (`64*256 - 1`)
       - `plus64_16448`: `16,384 + 64` tokens (normal multi-turn follow-up)
       - `non256_16500_replay`: prime `16,500`, then replay `16,500` -> should hit `16,384`!
    """
    await flush_cache(session, base_url)
    await asyncio.sleep(0.25)

    p16384 = build_unique_prompts(tokenizer, docs, 1, 16384, "mamba_b256")[0]
    assert len(p16384) == 16384, f"Expected exact 16384 tokens, got {len(p16384)}"

    async def _call(ids: list[int], max_new: int = 1) -> dict[str, Any]:
        t0 = time.perf_counter()
        async with session.post(
            f"{base_url}/generate",
            json={"input_ids": ids, "sampling_params": {"max_new_tokens": max_new, "temperature": 0.0, "ignore_eos": True}},
        ) as resp:
            if resp.status != 200:
                raise RuntimeError(f"mamba probe HTTP {resp.status}: {(await resp.text())[:300]}")
            j = await resp.json()
        dt_ms = (time.perf_counter() - t0) * 1000.0
        mi = j.get("meta_info", {})
        pt = int(mi.get("prompt_tokens", len(ids)) or len(ids))
        ct = int(mi.get("cached_tokens", 0) or 0)
        return {
            "prompt_tokens": pt,
            "cached_tokens": ct,
            "cache_hit_pct": round(100.0 * ct / max(1, pt), 2),
            "ttft_ms": round(dt_ms, 2),
        }

    # Prime 16,384 with 1 output token (also tests real turn where turn 1 ended at 16,384)
    prime_16384 = await _call(p16384, max_new=1)
    # Probe 1: exact 16,384 replay
    exact_16384 = await _call(p16384, max_new=1)
    # Probe 2: 16,383 prefix
    minus1_16383 = await _call(p16384[:-1], max_new=1)
    # Probe 3: 16,384 + 64 follow-up
    plus64_16448 = await _call(p16384 + docs[3][:64], max_new=1)

    # Probe 4: non-256-aligned 16,500 prime + exact replay
    p_non256 = build_unique_prompts(tokenizer, docs, 1, 16500, "mamba_non256")[0]
    prime_16500 = await _call(p_non256, max_new=1)
    replay_16500 = await _call(p_non256, max_new=1)

    miss_toks_exact = exact_16384["prompt_tokens"] - exact_16384["cached_tokens"]
    catastrophic_miss = (exact_16384["cached_tokens"] == 0) or (minus1_16383["cached_tokens"] == 0) or (miss_toks_exact >= 1024)
    res = {
        "prime_16384": prime_16384,
        "exact_16384_replay": exact_16384,
        "minus1_16383_probe": minus1_16383,
        "plus64_16448_followup": plus64_16448,
        "prime_16500": prime_16500,
        "replay_16500": replay_16500,
        "exact_16384_missed_tokens": miss_toks_exact,
        "catastrophic_256_boundary_miss": catastrophic_miss,
    }
    print(
        f"[mamba_256_probe] exact_16384: cached={exact_16384['cached_tokens']} (miss={miss_toks_exact}, {exact_16384['ttft_ms']}ms) | "
        f"minus1_16383: cached={minus1_16383['cached_tokens']} ({minus1_16383['ttft_ms']}ms) | "
        f"plus64: cached={plus64_16448['cached_tokens']} ({plus64_16448['ttft_ms']}ms) | "
        f"replay_16500: cached={replay_16500['cached_tokens']} ({replay_16500['ttft_ms']}ms) | "
        f"BUG={catastrophic_miss}",
        flush=True,
    )
    return res


def ensure_sitecustomize(tag: str) -> Path:
    hook_dir = NVME_ROOT / f"sglang_hooks_prod_{tag}"
    hook_dir.mkdir(parents=True, exist_ok=True)
    sc = hook_dir / "sitecustomize.py"
    repo_str = str(REPO_DIR)
    sc.write_text(
        "import os, sys, traceback\n"
        f"if {repo_str!r} not in sys.path:\n"
        f"    sys.path.insert(0, {repo_str!r})\n"
        "if os.environ.get('SGLANG_QWEN38_FASTPATH', '0') == '1':\n"
        "    try:\n"
        "        from sparseattn.decode.sglang_qwen38_fastpath import install_sglang_qwen38_fastpath\n"
        "        install_sglang_qwen38_fastpath()\n"
        "    except Exception:\n"
        "        traceback.print_exc()\n"
        "        os._exit(1)\n"
        "if os.environ.get('SGLANG_QWEN38_SPARSE_CKPT'):\n"
        "    try:\n"
        "        from sparseattn.decode.sglang_qwen38_sparse import install_sglang_qwen38_sparse_patch\n"
        "        install_sglang_qwen38_sparse_patch()\n"
        "    except Exception:\n"
        "        traceback.print_exc()\n"
        "        os._exit(1)\n"
        "if os.environ.get('SGLANG_GDN_DEFERRED_COMMIT', '0') == '1':\n"
        "    try:\n"
        "        from sparseattn.decode.gdn_deferred_commit import install_gdn_deferred_commit\n"
        "        install_gdn_deferred_commit()\n"
        "    except Exception:\n"
        "        traceback.print_exc()\n"
        "        os._exit(1)\n"
        "if os.environ.get('SGLANG_GDN_SHORT_EXTEND', '0') == '1':\n"
        "    try:\n"
        "        from sparseattn.decode.gdn_short_extend import install_gdn_short_extend\n"
        "        install_gdn_short_extend()\n"
        "    except Exception:\n"
        "        traceback.print_exc()\n"
        "        os._exit(1)\n"
    )
    return hook_dir


def launch_sglang(
    arm_name: str,
    gpu_ids: list[int],
    port: int,
    log_path: Path,
    extra_sglang_args: list[str],
    extra_env: dict[str, str],
    enable_fastpath: bool,
    sparse_ckpt: str | None,
    mamba_ratio: float,
    max_running_requests: int,
    mem_frac: float,
    spec_steps: int,
    model_path: str = MODEL_BF16,
) -> subprocess.Popen:
    slot_tag = "slot0" if gpu_ids[0] == 0 else "slot1"
    croot = NVME_ROOT / "runtime_cache" / f"official_warm_{slot_tag}"
    for sub in ("home", "xdg", "flashinfer", "triton", "inductor", "deepgemm"):
        (croot / sub).mkdir(parents=True, exist_ok=True)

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
    if enable_fastpath or sparse_ckpt or extra_env.get("SGLANG_GDN_DEFERRED_COMMIT") == "1" or extra_env.get("SGLANG_GDN_SHORT_EXTEND") == "1":
        hook_dir = ensure_sitecustomize(f"{slot_tag}_{arm_name}")
        env["PYTHONPATH"] = f"{hook_dir}:{REPO_DIR}"
        env["SPARSE_BUILD_DIR"] = str(NVME_ROOT / "build")
        env["SPARSE_SKIP_AUTOTUNE"] = "1"
        if enable_fastpath:
            env["SGLANG_QWEN38_FASTPATH"] = "1"
        if sparse_ckpt:
            env["SGLANG_QWEN38_SPARSE_CKPT"] = sparse_ckpt
    env.update(extra_env)

    cmd = [
        SGLANG_PY,
        "-m",
        "sglang.launch_server",
        "--trust-remote-code",
        "--model-path",
        model_path,
        "--served-model-name",
        "qwen38-27b",
        "--dtype",
        "bfloat16",
        "--kv-cache-dtype",
        "bf16",
        "--tp-size",
        str(len(gpu_ids)),
        "--mm-feature-transport",
        "cpu",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--context-length",
        "262144",
        "--mem-fraction-static",
        str(mem_frac),
        "--max-running-requests",
        str(max_running_requests),
        "--max-prefill-tokens",
        "32768",
        "--mamba-full-memory-ratio",
        str(mamba_ratio),
        "--enable-cache-report",
        "--enable-metrics",
        "--tokenizer-worker-num",
        "4",
        "--log-level",
        "info",
        "--decode-log-interval",
        "10",
        "--enable-linear-replayssm-spec",
    ]
    if "--chunked-prefill-size" not in extra_sglang_args:
        cmd.extend(["--chunked-prefill-size", "8192"])
    if "--mamba-max-states-per-path" not in extra_sglang_args:
        cmd.extend(["--mamba-max-states-per-path", "1"])
    if "--attention-backend" not in extra_sglang_args:
        cmd.extend(["--attention-backend", "fa3"])
    if "--mamba-radix-cache-strategy" not in extra_sglang_args:
        cmd.extend(["--mamba-radix-cache-strategy", "extra_buffer"])
    if "--mamba-ssm-dtype" not in extra_sglang_args:
        cmd.extend(["--mamba-ssm-dtype", "float32"])
    if "--cuda-graph-max-bs-decode" not in extra_sglang_args and "--cuda-graph-max-bs" not in extra_sglang_args:
        cmd.extend(["--cuda-graph-max-bs-decode", "64"])
    if spec_steps > 0:
        cmd.extend(
            [
                "--speculative-algorithm",
                "EAGLE",
                "--speculative-num-steps",
                str(spec_steps),
                "--speculative-eagle-topk",
                "1",
                "--speculative-num-draft-tokens",
                str(spec_steps + 1),
            ]
        )
    cmd.extend(extra_sglang_args)

    log_path.parent.mkdir(parents=True, exist_ok=True)
    fp = log_path.open("w")
    fp.write(f"CMD: {' '.join(cmd)}\n")
    fp.write(f"EXTRA_ENV: {json.dumps(extra_env, sort_keys=True)}\n")
    fp.flush()
    print(f"[launch:{arm_name}] repo={REPO_DIR} gpus={gpu_ids} port={port}", flush=True)
    return subprocess.Popen(
        cmd,
        stdin=subprocess.DEVNULL,
        stdout=fp,
        stderr=subprocess.STDOUT,
        env=env,
        start_new_session=True,
        cwd=str(NVME_ROOT),
    )


async def wait_healthy(
    proc: subprocess.Popen,
    base_url: str,
    log_path: Path | None = None,
    timeout_s: float = 420.0,
) -> float:
    t0 = time.perf_counter()
    timeout = aiohttp.ClientTimeout(total=10.0)
    async with aiohttp.ClientSession(timeout=timeout) as session:
        while time.perf_counter() - t0 < timeout_s:
            if proc.poll() is not None:
                raise RuntimeError(f"SGLang exited early with code {proc.returncode}")
            if log_path is not None and log_path.exists():
                tail = log_path.read_text(errors="replace")[-8000:]
                if "Scheduler hit an exception" in tail or "Received sigquit" in tail:
                    raise RuntimeError(f"SGLang fatal boot error detected in {log_path}:\n{tail[-1500:]}")
            try:
                async with session.get(f"{base_url}/health") as resp:
                    if resp.status == 200:
                        return time.perf_counter() - t0
            except Exception:
                pass
            await asyncio.sleep(2.0)
    raise TimeoutError(f"SGLang failed to become healthy within {timeout_s}s")


def kill_proc_group(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
        proc.wait(timeout=15.0)
    except Exception:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except Exception:
            pass


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm-name", required=True)
    ap.add_argument("--model-path", default=MODEL_BF16)
    ap.add_argument("--preset", choices=["none", "p2_9"], default="none")
    ap.add_argument("--gpus", default="4,5,6,7")
    ap.add_argument("--port", type=int, default=30101)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--enable-fastpath", action="store_true")
    ap.add_argument("--sparse-ckpt", default="")
    ap.add_argument("--mamba-ratio", type=float, default=0.25)
    ap.add_argument("--max-running-requests", type=int, default=64)
    ap.add_argument("--mem-frac", type=float, default=0.78)
    ap.add_argument("--spec-steps", type=int, default=3)
    ap.add_argument("--decode-tokens", type=int, default=192)
    ap.add_argument("--lockstep-matrix", default="1:16384,16:65536,32:65536,8:131072,16:131072")
    ap.add_argument("--skewed-scenarios", default="tb21_c16,skew_1x200K_15x16K,tb21_c24")
    ap.add_argument("--sampling-points", default="16:65536,32:65536")
    ap.add_argument("--skip-prefill", action="store_true")
    ap.add_argument("--skip-mixed", action="store_true")
    ap.add_argument("--skip-mamba-probe", action="store_true")
    ap.add_argument("--sglang-arg", action="append", default=[])
    ap.add_argument("--env", action="append", default=[])
    args = ap.parse_args()

    gpu_ids = [int(x.strip()) for x in args.gpus.split(",") if x.strip()]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / f"sglang_{args.arm_name}.log"
    result_path = out_dir / f"prod_suite_{args.arm_name}.json"

    extra_env: dict[str, str] = {}
    if args.preset == "p2_9":
        extra_env.update(P2_9_PRESET_ENV)
        args.enable_fastpath = True
        if not args.sparse_ckpt:
            args.sparse_ckpt = P2_9_PRESET_ENV["SGLANG_QWEN38_SPARSE_CKPT"]
    for item in args.env:
        k, v = item.split("=", 1)
        extra_env[k.strip()] = v.strip()

    extra_sglang_args: list[str] = []
    for a in args.sglang_arg:
        extra_sglang_args.extend(a.split())

    tokenizer = AutoTokenizer.from_pretrained(MODEL_BF16, trust_remote_code=True)
    docs = load_real_token_corpus(tokenizer)

    proc = launch_sglang(
        arm_name=args.arm_name,
        gpu_ids=gpu_ids,
        port=args.port,
        log_path=log_path,
        extra_sglang_args=extra_sglang_args,
        extra_env=extra_env,
        enable_fastpath=args.enable_fastpath,
        sparse_ckpt=args.sparse_ckpt or None,
        mamba_ratio=args.mamba_ratio,
        max_running_requests=args.max_running_requests,
        mem_frac=args.mem_frac,
        spec_steps=args.spec_steps,
        model_path=args.model_path,
    )
    base_url = f"http://127.0.0.1:{args.port}"
    try:
        boot_s = asyncio.run(wait_healthy(proc, base_url, log_path=log_path, timeout_s=420.0))
        assert_startup_hooks_match_env(log_path, extra_env)
        print(f"[healthy:{args.arm_name}] ready in {boot_s:.1f}s (hooks verified)", flush=True)

        async def _run_all() -> dict[str, Any]:
            timeout = aiohttp.ClientTimeout(total=1200.0)
            connector = aiohttp.TCPConnector(limit=128)
            async with aiohttp.ClientSession(timeout=timeout, connector=connector) as session:
                # Quick 1-req warmup
                async with session.post(
                    f"{base_url}/generate",
                    json={"text": "Reply OK.", "sampling_params": {"max_new_tokens": 16, "temperature": 0.0}},
                ) as resp:
                    await resp.read()
                await flush_cache(session, base_url)
                kv_metrics = await scrape_kv_metrics(session, base_url)

                # 1. Lockstep greedy matrix (short / 64K / 128K)
                lockstep: list[dict[str, Any]] = []
                for spec in [s.strip() for s in args.lockstep_matrix.split(",") if s.strip()]:
                    c_s, l_s = spec.split(":")
                    conc, ctx_len = int(c_s), int(l_s)
                    prompts = build_unique_prompts(tokenizer, docs, conc, ctx_len, f"ls_{conc}_{ctx_len}")
                    lockstep.append(
                        await run_lockstep_point(
                            session,
                            base_url,
                            log_path,
                            gpu_ids,
                            prompts,
                            max_new_tokens=args.decode_tokens,
                            sampling_params={"temperature": 0.0},
                            label=f"greedy_c{conc}_{ctx_len // 1024}K",
                        )
                    )

                # 1b. Skewed uneven-length real-production scenarios (TB2.1 length distribution)
                skewed: list[dict[str, Any]] = []
                if args.skewed_scenarios and args.skewed_scenarios.strip().lower() != "none":
                    for sc_name in [s.strip() for s in args.skewed_scenarios.split(",") if s.strip()]:
                        if sc_name not in SKEWED_SCENARIOS:
                            raise ValueError(f"Unknown skewed scenario {sc_name!r}; choices={sorted(SKEWED_SCENARIOS)}")
                        ctx_lens = SKEWED_SCENARIOS[sc_name]
                        prompts = build_skewed_prompts(tokenizer, docs, ctx_lens, f"skew_{sc_name}")
                        skewed.append(
                            await run_lockstep_point(
                                session,
                                base_url,
                                log_path,
                                gpu_ids,
                                prompts,
                                max_new_tokens=args.decode_tokens,
                                sampling_params={"temperature": 0.0},
                                label=f"skew_{sc_name}",
                            )
                        )

                # 2. Real sampling regime comparison (greedy vs tb21 top_k=20 vs openai top_k=-1)
                sampling_cmp: dict[str, Any] = {}
                for spec in [s.strip() for s in args.sampling_points.split(",") if s.strip()]:
                    c_s, l_s = spec.split(":")
                    conc, ctx_len = int(c_s), int(l_s)
                    key = f"c{conc}_{ctx_len // 1024}K"
                    prompts = build_unique_prompts(tokenizer, docs, conc, ctx_len, f"samp_{conc}_{ctx_len}")
                    # Flush & warm once, then run all 3 sampling regimes against the SAME warmed KV prefixes!
                    r_greedy = await run_lockstep_point(
                        session,
                        base_url,
                        log_path,
                        gpu_ids,
                        prompts,
                        max_new_tokens=args.decode_tokens,
                        sampling_params={"temperature": 0.0},
                        label=f"{key}_greedy",
                        do_flush=True,
                    )
                    r_tb21 = await run_lockstep_point(
                        session,
                        base_url,
                        log_path,
                        gpu_ids,
                        prompts,
                        max_new_tokens=args.decode_tokens,
                        sampling_params={"temperature": 1.0, "top_p": 0.95, "top_k": 20},
                        label=f"{key}_tb21_topk20",
                        do_flush=False,
                    )
                    r_openai = await run_lockstep_point(
                        session,
                        base_url,
                        log_path,
                        gpu_ids,
                        prompts,
                        max_new_tokens=args.decode_tokens,
                        sampling_params={"temperature": 1.0, "top_p": 0.95, "top_k": -1},
                        label=f"{key}_openai_topp95_nocap",
                        do_flush=False,
                    )
                    g_tps = max(1e-6, r_greedy["lockstep_tok_s"])
                    sampling_cmp[key] = {
                        "greedy": r_greedy,
                        "tb21_topk20": r_tb21,
                        "openai_topp95_nocap": r_openai,
                        "tb21_vs_greedy_pct": round(100.0 * (r_tb21["lockstep_tok_s"] - g_tps) / g_tps, 2),
                        "openai_vs_greedy_pct": round(100.0 * (r_openai["lockstep_tok_s"] - g_tps) / g_tps, 2),
                    }
                    print(
                        f"[sampling_summary:{key}] greedy={g_tps:.1f} | "
                        f"tb21_topk20={r_tb21['lockstep_tok_s']:.1f} ({sampling_cmp[key]['tb21_vs_greedy_pct']:+.1f}%) | "
                        f"openai_topp95={r_openai['lockstep_tok_s']:.1f} ({sampling_cmp[key]['openai_vs_greedy_pct']:+.1f}%)",
                        flush=True,
                    )

                # 3. Cold prefill & warm-64K short extend
                prefill = {} if args.skip_prefill else await run_prefill_scaling_probes(session, base_url, tokenizer, docs)

                # 4. Mixed prefill-decode interference
                mixed = (
                    {}
                    if args.skip_mixed
                    else await run_mixed_prefill_decode_interference(session, base_url, tokenizer, docs, gpu_ids)
                )

                # 5. Mamba 256-boundary catastrophic miss probe
                mamba_probe = (
                    {}
                    if args.skip_mamba_probe
                    else await run_mamba_256_boundary_probe(session, base_url, tokenizer, docs)
                )

                return {
                    "arm_name": args.arm_name,
                    "repo_dir": str(REPO_DIR),
                    "gpus": gpu_ids,
                    "boot_s": round(boot_s, 2),
                    "spec_steps": args.spec_steps,
                    "mem_frac": args.mem_frac,
                    "extra_sglang_args": extra_sglang_args,
                    "extra_env": extra_env,
                    "startup_audit": parse_startup_audit(log_path),
                    "kv_metrics_idle": kv_metrics,
                    "lockstep_decode": lockstep,
                    "skewed_decode": skewed,
                    "sampling_regime_comparison": sampling_cmp,
                    "prefill_scaling": prefill,
                    "mixed_prefill_decode_interference": mixed,
                    "mamba_256_boundary_probe": mamba_probe,
                }

        report = asyncio.run(_run_all())
        result_path.write_text(json.dumps(report, indent=2))
        print(f"[done:{args.arm_name}] saved {result_path}", flush=True)
    finally:
        kill_proc_group(proc)
        time.sleep(2.0)


if __name__ == "__main__":
    main()
