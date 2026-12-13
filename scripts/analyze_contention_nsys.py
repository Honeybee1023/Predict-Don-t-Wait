#!/usr/bin/env python3
"""Contention-Aware Overlap Accounting for `nsys --cuda-graph-trace=node` SQLite Traces.

Computes BOTH temporal overlap AND true zero-contention hiding on GPU0 (or specified
deviceId) across steady-state MTP decode steps:
  - `wall_ms`: median step wall-clock span
  - `gpu_union_ms`: median multi-stream union of busy GPU intervals per step
  - `kernel_sum_ms`: median sum of all individual kernel durations per step
  - `temporal_overlap_us`: `kernel_sum_us - gpu_union_us`
  - Per-category `us/step` (GEMM, AllReduce, GDN, Sparse GQA, Indexer, TopK, Spec/Other)
  - When `--baseline-json` (serial `L-0` run) is provided:
      - `net_wall_saved_us = baseline.wall_us - cur.wall_us`
      - `net_union_saved_us = baseline.gpu_union_us - cur.gpu_union_us`
      - `contention_tax_us = cur.kernel_sum_us - baseline.kernel_sum_us`
      - `true_free_hiding_pct = 100 * net_union_saved_us / baseline.indexer_topk_us`
      - Exact per-kernel contention inflation (`avg_us_cur - avg_us_base`)!
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any


def classify_kernel(name: str) -> str:
    lo = name.lower()
    if any(k in lo for k in ("allreduce", "cross_device_reduce", "nccl", "lamport", "oneshot", "twoshot", "all_reduce")):
        return "allreduce"
    if any(k in lo for k in ("replayssm", "exact_fold", "mamba_cache", "copy_state", "state_copy")):
        return "gdn_fold"
    if any(k in lo for k in ("gated_delta", "delta_rule", "gdn", "fused_recurrent", "fla_", "causal_conv1d", "conv1d", "l2norm", "deferred_commit", "verify_gdn")):
        return "gdn"
    if any(k in lo for k in ("inkling", "indexer", "_w5_", "_w6_", "_w7_", "ik_scatter", "k_only_scatter")):
        return "indexer"
    if any(k in lo for k in ("topk", "sr3", "select_sr", "fast_selector", "build_mtp_shared", "map_sgl_pos")):
        return "topk_map"
    if any(k in lo for k in ("sparse_gqa", "sgl_sparse", "splitk_reduce")):
        return "sparse_gqa"
    if any(k in lo for k in ("flashattnfwd", "flash_fwd", "flash_attn", "fa3", "fmha", "paged_attn", "set_kv_buffer", "store_kv")):
        return "dense_fa3_kv"
    # Check norm/act BEFORE cutlass/gemm because FlashInfer fused_add_rmsnorm contains "cutlass_kernel" in its demangled name!
    if any(k in lo for k in ("rmsnorm", "rms_norm", "rotary", "rope", "silu", "sigmoid", "gelu", "softmax", "rejection", "tree_spec", "eagle", "argmax", "verify", "lse")):
        return "norm_spec"
    if any(k in lo for k in ("per_token_group_quant", "scaled_fp8_quant", "fp8_quant", "group128_fp8")):
        return "fp8_quant"
    if any(k in lo for k in ("gemm", "cutlass", "nvjet", "cublas", "sgemm", "hgemm", "bf16_gemm")):
        return "gemm"
    return "other"


def union_duration_ns(intervals: list[tuple[int, int]]) -> int:
    if not intervals:
        return 0
    s = sorted(intervals)
    cur_a, cur_b = s[0]
    total = 0
    for a, b in s[1:]:
        if a <= cur_b:
            if b > cur_b:
                cur_b = b
        else:
            total += cur_b - cur_a
            cur_a, cur_b = a, b
    total += cur_b - cur_a
    return total


def analyze_sqlite(sqlite_path: Path, device_id: int | None = None) -> dict[str, Any]:
    con = sqlite3.connect(str(sqlite_path))
    cur = con.cursor()

    # Load StringIds map
    sid_map = dict(cur.execute("SELECT id, value FROM StringIds").fetchall())

    # Pick lowest deviceId with kernels if not specified
    if device_id is None:
        devs = [r[0] for r in cur.execute("SELECT DISTINCT deviceId FROM CUPTI_ACTIVITY_KIND_KERNEL ORDER BY deviceId").fetchall()]
        if not devs:
            raise RuntimeError(f"No kernels found in {sqlite_path}")
        device_id = int(devs[0])

    rows = cur.execute(
        """
        SELECT start, end, streamId, COALESCE(demangledName, shortName)
        FROM CUPTI_ACTIVITY_KIND_KERNEL
        WHERE deviceId = ?
        ORDER BY start ASC
        """,
        (device_id,),
    ).fetchall()
    con.close()

    if not rows:
        raise RuntimeError(f"No kernels for deviceId={device_id} in {sqlite_path}")

    # Segment into MTP decode steps using layer-0 / lm_head or verify anchors:
    # Look for `eagle` / `chain_greedy` / `chain_target_only` / `sharded_argmax` / `gdn_replayssm` / `mamba_cache` step boundary
    # Most robust anchor across ALL arms: `nvjet_sm90_tst_512x80` or `_fused_chain_` or `gdn_replayssm` or largest periodic gap/LM-head!
    anchors: list[int] = []
    anchor_patterns = (
        "verifytreegreedy",
        "_fused_chain_greedy_verify",
        "_fused_chain_target_only_verify",
        "_sharded_argmax_stage1",
        "tree_speculative_sampling",
        "gdn_replayssm",
    )
    for pat in anchor_patterns:
        cand = [i for i, r in enumerate(rows) if pat in sid_map.get(r[3], "").lower()]
        if len(cand) >= 5:
            # Deduplicate bursts within 2ms of previous anchor (e.g. multiple calls per step)
            dedup = [cand[0]]
            for idx in cand[1:]:
                if (rows[idx][0] - rows[dedup[-1]][0]) > 2_000_000:
                    dedup.append(idx)
            if len(dedup) >= 5:
                anchors = dedup
                anchor_used = pat
                break
    else:
        raise RuntimeError("Could not find >=5 periodic step anchors in trace")

    # Filter steady-state step intervals (drop outliers > 2x median span, e.g. warmup/prefill)
    raw_spans = [(anchors[i], anchors[i + 1], rows[anchors[i + 1]][0] - rows[anchors[i]][0]) for i in range(len(anchors) - 1)]
    med_span = statistics.median([x[2] for x in raw_spans])
    steady = [x for x in raw_spans if 0.5 * med_span <= x[2] <= 1.6 * med_span]

    wall_us_list: list[float] = []
    union_us_list: list[float] = []
    ksum_us_list: list[float] = []
    ov_us_list: list[float] = []
    cat_steps: dict[str, list[float]] = defaultdict(list)
    kern_durations: dict[str, list[float]] = defaultdict(list)
    kern_counts_per_step: dict[str, list[int]] = defaultdict(list)

    for i0, i1, span_ns in steady:
        step_rows = rows[i0:i1]
        intervals = [(int(r[0]), int(r[1])) for r in step_rows]
        u_ns = union_duration_ns(intervals)
        ks_ns = sum(b - a for a, b in intervals)
        wall_us_list.append(span_ns / 1000.0)
        union_us_list.append(u_ns / 1000.0)
        ksum_us_list.append(ks_ns / 1000.0)
        ov_us_list.append((ks_ns - u_ns) / 1000.0)

        cat_acc: dict[str, float] = defaultdict(float)
        k_cnt: dict[str, int] = defaultdict(int)
        for a, b, _st, nid in step_rows:
            nm = sid_map.get(nid, str(nid))
            dur_us = (b - a) / 1000.0
            cat_acc[classify_kernel(nm)] += dur_us
            kern_durations[nm].append(dur_us)
            k_cnt[nm] += 1
        for c in ("gemm", "allreduce", "gdn", "gdn_fold", "indexer", "topk_map", "sparse_gqa", "dense_fa3_kv", "norm_spec", "fp8_quant", "other"):
            cat_steps[c].append(cat_acc.get(c, 0.0))
        for nm, cnt in k_cnt.items():
            kern_counts_per_step[nm].append(cnt)

    cat_med = {c: round(statistics.median(v), 2) for c, v in cat_steps.items()}
    indexer_topk_us = round(cat_med.get("indexer", 0.0) + cat_med.get("topk_map", 0.0), 2)
    top_kerns = []
    for nm, durs in kern_durations.items():
        cnt_med = statistics.median(kern_counts_per_step[nm])
        avg_us = sum(durs) / len(durs)
        top_kerns.append(
            {
                "name": nm,
                "category": classify_kernel(nm),
                "calls_per_step": round(cnt_med, 1),
                "avg_us": round(avg_us, 2),
                "us_per_step": round(avg_us * cnt_med, 2),
            }
        )
    top_kerns.sort(key=lambda x: x["us_per_step"], reverse=True)

    return {
        "sqlite": str(sqlite_path),
        "device_id": device_id,
        "anchor_used": anchor_used,
        "steady_steps": len(steady),
        "wall_ms": round(statistics.median(wall_us_list) / 1000.0, 4),
        "gpu_union_ms": round(statistics.median(union_us_list) / 1000.0, 4),
        "kernel_sum_ms": round(statistics.median(ksum_us_list) / 1000.0, 4),
        "temporal_overlap_us": round(statistics.median(ov_us_list), 2),
        "gpu_busy_pct": round(100.0 * statistics.median(union_us_list) / max(1e-6, statistics.median(wall_us_list)), 2),
        "indexer_topk_us": indexer_topk_us,
        "categories_us_per_step": cat_med,
        "top_kernels": top_kerns[:30],
    }


def compare_against_serial(cur: dict[str, Any], base: dict[str, Any]) -> dict[str, Any]:
    net_wall_saved_us = round((base["wall_ms"] - cur["wall_ms"]) * 1000.0, 2)
    net_union_saved_us = round((base["gpu_union_ms"] - cur["gpu_union_ms"]) * 1000.0, 2)
    contention_tax_us = round((cur["kernel_sum_ms"] - base["kernel_sum_ms"]) * 1000.0, 2)
    base_idx = max(1e-6, float(base["indexer_topk_us"]))
    true_free_hiding_pct = round(100.0 * net_union_saved_us / base_idx, 2)

    cat_delta = {}
    for k in sorted(set(base["categories_us_per_step"]) | set(cur["categories_us_per_step"])):
        b_v = base["categories_us_per_step"].get(k, 0.0)
        c_v = cur["categories_us_per_step"].get(k, 0.0)
        cat_delta[k] = round(c_v - b_v, 2)

    base_km = {k["name"]: k for k in base.get("top_kernels", [])}
    cur_km = {k["name"]: k for k in cur.get("top_kernels", [])}
    kern_slowdowns = []
    for nm, ck in cur_km.items():
        bk = base_km.get(nm)
        if bk:
            delta_step = round(ck["us_per_step"] - bk["us_per_step"], 2)
            kern_slowdowns.append(
                {
                    "name": nm[:80],
                    "category": ck["category"],
                    "base_avg_us": bk["avg_us"],
                    "cur_avg_us": ck["avg_us"],
                    "ratio": round(ck["avg_us"] / max(1e-6, bk["avg_us"]), 3),
                    "delta_us_per_step": delta_step,
                }
            )
    kern_slowdowns.sort(key=lambda x: x["delta_us_per_step"], reverse=True)
    return {
        "serial_wall_ms": base["wall_ms"],
        "cur_wall_ms": cur["wall_ms"],
        "net_wall_saved_us": net_wall_saved_us,
        "net_union_saved_us": net_union_saved_us,
        "temporal_overlap_us": cur["temporal_overlap_us"],
        "contention_tax_us": contention_tax_us,
        "serial_indexer_topk_us": base["indexer_topk_us"],
        "true_free_hiding_pct": true_free_hiding_pct,
        "category_delta_us_per_step": cat_delta,
        "top_contention_kernels": kern_slowdowns[:12],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("sqlite_path", type=Path)
    ap.add_argument("--device-id", type=int, default=None)
    ap.add_argument("--baseline-json", type=Path, default=None)
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args()

    res = analyze_sqlite(args.sqlite_path, device_id=args.device_id)
    if args.baseline_json is not None:
        base = json.loads(args.baseline_json.read_text())
        res["vs_serial_baseline"] = compare_against_serial(res, base)

    out_txt = json.dumps(res, indent=2)
    if args.out_json is not None:
        args.out_json.write_text(out_txt)
    print(out_txt)


if __name__ == "__main__":
    main()
