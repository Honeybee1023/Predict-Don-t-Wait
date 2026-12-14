"""Rebuild every table and data figure of the report from the raw result files in results/.

    python reproduce/make_tables.py            # writes outputs/tables.md and outputs/figure*.png
    python reproduce/make_tables.py --strict   # exit 1 if any number differs from the report

Needs only the Python standard library (matplotlib is optional, for the figures). Each recomputed number is
compared with the value printed in the report. A difference of up to 0.011 is accepted, because the report
rounds to two or three decimals and some of its deltas are differences of already-rounded values; one-decimal
and integer values get half a unit of their last digit. Tables are named by their caption, not their number.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = ROOT / "outputs"
TOL = 0.011
CHECKS: list[tuple[str, float, float]] = []
LINES: list[str] = []
L128, L64, L16 = "val-swesmith-131072", "val-swesmith-65536", "val-swesmith-16384"


def tolerance(report: float) -> float:
    """Half a unit of the report's last printed digit, and at least TOL."""
    text = repr(report)
    decimals = len(text.split(".")[1]) if "." in text else 0
    return max(TOL, 0.5 * 10 ** -decimals + 1e-9)


def load(rel: str):
    return json.loads((RES / rel).read_text())


def check(name: str, got: float, report: float) -> float:
    CHECKS.append((name, got, report))
    return got


def emit(text: str = "") -> None:
    print(text)
    LINES.append(text)


def table(title: str, header: list[str], rows: list[list]) -> None:
    emit(f"\n### {title}\n")
    emit("| " + " | ".join(header) + " |")
    emit("|" + "|".join("---" for _ in header) + "|")
    for r in rows:
        emit("| " + " | ".join(str(x) for x in r) + " |")


def f2(x: float) -> str:
    return f"{x:.2f}"


def sgn(x: float, d: int = 2) -> str:
    return f"{x:+.{d}f}"


# --------------------------------------------------------------------------------------------------------------
# Decode benchmark (Qwen3.8-27B-FP8, 4xH200, TP=4, EAGLE q=4): cycle anatomy, latency, sparse-stream activity
# --------------------------------------------------------------------------------------------------------------
SHAPES = [("c32_64k", "32 x 64K"), ("c64_64k", "64 x 64K"), ("c32_128k", "32 x 128K")]


def kernels(nsys: dict, needle: str) -> list[dict]:
    return [t for t in nsys["top_kernels"] if needle in t["name"]]


def decode_numbers() -> dict[str, dict]:
    out = {}
    for key, _ in SHAPES:
        d, s = load(f"decode_speed/dense_{key}.json"), load(f"decode_speed/sparse_{key}.json")
        out[key] = {"dense": d, "sparse": s,
                    "dense_ms": d["nsys_contention"]["wall_ms"], "ours_ms": s["nsys_contention"]["wall_ms"],
                    "dense_tps": d["drive"]["sgl_pure_tps_p50"], "ours_tps": s["drive"]["sgl_pure_tps_p50"]}
    return out


def anatomy(dec) -> None:
    rows, rep = [], {
        "Attention (target FA3 + draft split-K)": (18.09, 1.10), "Backbone and indexer GEMMs": (4.35, 4.92),
        "Collectives (all-reduce + all-gather)": (2.04, 1.85), "GDN recurrent layers": (1.67, 1.54),
        "Norms, RoPE, speculative verify": (0.92, 0.99), "INT4 indexer scorer (contended)": (0.00, 4.01),
        "Cluster radix top-k (SR3) + map": (0.00, 0.99), "Indexer prep/scatter, FWHT, quant, other": (0.27, 0.49),
    }
    vals = {}
    for arm in ("dense", "sparse"):
        n = dec["c32_128k"][arm]["nsys_contention"]
        c = {k: v / 1000 for k, v in n["categories_us_per_step"].items()}
        scorer = sum(t["us_per_step"] for t in kernels(n, "int4_p64_score")) / 1000
        vals[arm] = {
            "Attention (target FA3 + draft split-K)": c["dense_fa3_kv"] + c["sparse_gqa"],
            "Backbone and indexer GEMMs": c["gemm"], "Collectives (all-reduce + all-gather)": c["allreduce"],
            "GDN recurrent layers": c["gdn"] + c["gdn_fold"], "Norms, RoPE, speculative verify": c["norm_spec"],
            "INT4 indexer scorer (contended)": scorer, "Cluster radix top-k (SR3) + map": c["topk_map"],
            "Indexer prep/scatter, FWHT, quant, other": c["indexer"] + c["fp8_quant"] + c["other"] - scorer,
        }
    for name, (rd, rs) in rep.items():
        check(f"Anatomy dense {name}", vals["dense"][name], rd)
        check(f"Anatomy sparse {name}", vals["sparse"][name], rs)
        rows.append([name, f2(vals["dense"][name]), f2(vals["sparse"][name])])
    nd, ns = dec["c32_128k"]["dense"]["nsys_contention"], dec["c32_128k"]["sparse"]["nsys_contention"]
    for label, got, r in [("dense kernel sum", nd["kernel_sum_ms"], 27.37), ("sparse kernel sum", ns["kernel_sum_ms"], 15.93),
                          ("dense union", nd["gpu_union_ms"], 27.17), ("sparse union", ns["gpu_union_ms"], 11.15),
                          ("dense busy %", nd["gpu_busy_pct"], 98.8), ("sparse busy %", ns["gpu_busy_pct"], 97.8),
                          ("dense overlap", nd["temporal_overlap_us"] / 1000, 0.19),
                          ("sparse overlap", ns["temporal_overlap_us"] / 1000, 4.77)]:
        check(f"Anatomy {label}", got, r)
    rows += [["Sum of kernel durations (step p50)", f2(nd["kernel_sum_ms"]), f2(ns["kernel_sum_ms"])],
             ["GPU active union / cycle wall p50", f"{nd['gpu_union_ms']:.2f} / {nd['wall_ms']:.2f}",
              f"{ns['gpu_union_ms']:.2f} / {ns['wall_ms']:.2f}"],
             ["All-stream concurrency (sum - union, p50)", f2(nd["temporal_overlap_us"] / 1000), f2(ns["temporal_overlap_us"] / 1000)]]
    table("Anatomy of a 32x128K decode cycle (4xH200, TP4, EAGLE-3 q=4, device-0 Nsight traces), ms per step",
          ["Kernel category", "Dense", "Sparse"], rows)


def decode_latency(dec) -> None:
    report = {"c32_64k": (18.042, 31, 10.402, 53, 1.73, 5608.4, 3.17, 9951.1, 3.27, 1.77),
              "c64_64k": (31.531, 18, 15.351, 23, 2.05, 6476.8, 3.22, 13153.2, 3.20, 2.03),
              "c32_128k": (27.504, 21, 11.395, 48, 2.41, 3457.1, 3.19, 8904.1, 3.19, 2.58)}
    rows = []
    for key, label in SHAPES:
        x, r = dec[key], report[key]
        nd, ns = x["dense"]["nsys_contention"], x["sparse"]["nsys_contention"]
        ad, as_ = x["dense"]["drive"]["accept_len_p50"], x["sparse"]["drive"]["accept_len_p50"]
        sp, gain = x["dense_ms"] / x["ours_ms"], x["ours_tps"] / x["dense_tps"]
        got = (x["dense_ms"], nd["steady_steps"], x["ours_ms"], ns["steady_steps"], sp, x["dense_tps"], ad, x["ours_tps"], as_, gain)
        for n, g, rr in zip(("dense ms", "dense steps", "sparse ms", "sparse steps", "ratio", "dense tok/s", "dense acc",
                             "sparse tok/s", "sparse acc", "tok/s ratio"), got, r):
            check(f"Decode {label} {n}", g, rr)
        rows.append([label, f"{x['dense_ms']:.3f} ({nd['steady_steps']})", f"{x['ours_ms']:.3f} ({ns['steady_steps']})",
                     f"{sp:.2f}x", f"{x['dense_tps']:,.1f} ({ad:.2f})", f"{x['ours_tps']:,.1f} ({as_:.2f})", f"{gain:.2f}x"])
    table("Decode-cycle latency and steady SGLang throughput (Qwen3.8-27B-FP8, 4xH200, TP4, EAGLE-3 q=4)",
          ["B x cached ctx", "Dense ms (steps)", "Sparse ms (steps)", "Ratio", "Dense tok/s (acc.)", "Sparse tok/s (acc.)", "Ratio"], rows)
    d64, d128 = dec["c32_64k"], dec["c32_128k"]
    check("Dense cycle growth 64K->128K (ms)", d128["dense_ms"] - d64["dense_ms"], 9.46)
    check("Sparse cycle growth 64K->128K (ms)", d128["ours_ms"] - d64["ours_ms"], 0.99)
    itl_d, itl_s = d128["dense"]["drive"]["itl_p50_ms"], d128["sparse"]["drive"]["itl_p50_ms"]
    check("Client ITL p50 dense (ms)", itl_d, 7.05)
    check("Client ITL p50 sparse (ms)", itl_s, 2.87)
    emit(f"\nAt B=32, 64K->128K adds {d128['dense_ms'] - d64['dense_ms']:.2f} ms to the dense cycle and "
         f"{d128['ours_ms'] - d64['ours_ms']:.2f} ms to the sparse cycle; client ITL p50 at 32x128K: {itl_d} -> {itl_s} ms.")


def trace_detail(dec) -> None:
    report = {"c32_64k": (31.11, 2.956, 0.643, 65.4, 1.800, 14.57, 10.15, 4.408),
              "c64_64k": (45.98, 4.368, 0.838, 257.4, 2.705, 21.77, 15.08, 6.702),
              "c32_128k": (42.20, 4.009, 0.904, 70.4, 1.848, 15.93, 11.15, 4.772)}
    rows = []
    for key, label in SHAPES:
        n = dec[key]["sparse"]["nsys_contention"]
        sc, sr3, mp = kernels(n, "int4_p64_score")[0], kernels(n, "sr3_cluster_topk")[0], kernels(n, "packed_slot_pos")[0]
        for t, calls in ((sc, 95), (sr3, 16), (mp, 16)):
            check(f"Trace {label} launches {t['name'][:20]}", t["calls_per_step"], calls)
        got = (sc["avg_us"], sc["us_per_step"] / 1000, sr3["us_per_step"] / 1000, mp["us_per_step"],
               n["categories_us_per_step"]["allreduce"] / 1000, n["kernel_sum_ms"], n["gpu_union_ms"], n["temporal_overlap_us"] / 1000)
        for nm, g, r in zip(("slice us", "scorer ms", "SR3 ms", "map us", "AR ms", "sum", "union", "overlap"), got, report[key]):
            check(f"Trace {label} {nm}", g, r)
        rows.append([label, f2(got[0]), f"{got[1]:.3f}", f"{got[2]:.3f}", f"{got[3]:.1f}", f"{got[4]:.3f}",
                     f"{got[5]:.2f} / {got[6]:.2f}", f"{got[7]:.3f}"])
    table("Measured sparse-stream activity across the three Nsight traces (device 0, per step)",
          ["Shape", "Slice (us)", "Scorer sum (ms)", "SR3 (ms)", "Map (us)", "All AR (ms)", "Sum / Union (ms)", "All-stream overlap (ms)"], rows)


def sched_quiet() -> None:
    q = load("decode_speed/quiet_overlap_d16_k2048/summary.json")
    report = {"16x64K": (8.71, 10.11, 9.36, 0.75, 53.6, 0.65), "32x64K": (10.42, 12.04, 11.30, 0.73, 45.3, 0.88),
              "64x64K": (14.52, 16.44, 15.57, 0.87, 45.2, 1.06), "32x128K": (10.95, 13.55, 12.90, 0.65, 25.2, 1.94)}
    rows = []
    for shape, r in report.items():
        floor, ser, ov = q["q_floor_ar64"][shape], q["q_d16v2_ser_nc1"][shape], q["q_d16v2_s1ar_gar32_c400_nc1"][shape]
        saved, hidden, resid = ser - ov, 100 * (ser - ov) / (ser - floor), ov - floor
        for n, g, rr in zip(("proxy", "serial", "overlap", "saved", "hidden %", "residual"), (floor, ser, ov, saved, hidden, resid), r):
            check(f"Quiet study {shape} {n}", g, rr)
        rows.append([shape, f2(floor), f2(ser), f2(ov), f"-{saved:.2f} ms ({hidden:.1f}%) / +{resid:.2f} ms"])
    table("Scheduling design space (b): quiet 3-arm study, D16 FP8, k=2048 (ms per decode step)",
          ["Shape", "Recent-k proxy", "Serial", "Overlap", "Saved vs serial (share hidden) / residual vs proxy"], rows)


def sched_history() -> None:
    early = load("decode_speed/early_bf16_scheduling_reported.json")["cycle_ms"]
    for name, key, r in [("shift-1 overlap", "shift1_overlap", 12.09), ("shift-4 sliced, 132 CTAs", "shift4_sliced_132_ctas", 15.12),
                         ("Green Contexts 48 AR SMs / 336 CTAs", "green_ctx_ar48_scorer336", 11.40),
                         ("Green Contexts 32 AR SMs", "green_ctx_ar32_scorer400", 11.64),
                         ("Green Contexts 64 AR SMs", "green_ctx_ar64_scorer272", 11.72)]:
        check(f"Scheduling history BF16 32x64K {name}", early[key], r)
    # The report divides the two-decimal cycle times (15.12 / 12.09).
    check("Scheduling history 132 CTAs slowdown (%)",
          100 * (round(early["shift4_sliced_132_ctas"], 2) / round(early["shift1_overlap"], 2) - 1), 25.1)
    sweep = {c: load(f"decode_speed/fp8_scorer_cta_sweep/scorer_{c}_ctas_c32_128k.json")["nsys_contention"] for c in (132, 336)}
    for c, (r_wall, r_sc) in ((132, (13.86, 9.80)), (336, (11.90, 5.39))):
        check(f"FP8 D128 CTA sweep {c} CTAs cycle", sweep[c]["wall_ms"], r_wall)
        check(f"FP8 D128 CTA sweep {c} CTAs scorer", sweep[c]["categories_us_per_step"]["indexer"] / 1000, r_sc)
    rows = [["Shift-1 overlap (BF16, 32x64K)", f2(early["shift1_overlap"]), "transcribed"],
            ["Shift-4 sliced, 132 CTAs (BF16, 32x64K)", f2(early["shift4_sliced_132_ctas"]), "transcribed"],
            ["Green Contexts, 48 AR SMs / 336 CTAs (BF16, 32x64K)", f2(early["green_ctx_ar48_scorer336"]), "transcribed"],
            ["FP8 D128, 132 -> 336 scorer CTAs (32x128K)", f"{sweep[132]['wall_ms']:.2f} -> {sweep[336]['wall_ms']:.2f}", "raw traces"]]
    table("Scheduling design space (a): progression across historical builds (cycle ms)", ["Strategy", "Cycle (ms)", "Source"], rows)


# --------------------------------------------------------------------------------------------------------------
# Terminal-Bench 2.1, 89 tasks x 5 trials per arm (and Figure 1b)
# --------------------------------------------------------------------------------------------------------------
def tb_numbers():
    dense = load("terminal_bench/final_5x/dense_fp8_final_summary.json")
    rep = load("terminal_bench/final_5x/sparse_d128_s4_reported.json")

    def from_summary(sm):
        rs = sm["router_stats"]
        pc = sm["per_task_pass_counts"]
        return {"avg5": sm["avg_at_5_pct"], "passed": sum(pc.values()), "all5": sum(v == 5 for v in pc.values()),
                "pass5": sum(v > 0 for v in pc.values()), "timeouts": sm["exception_types"].get("AgentTimeoutError", 0),
                "nt_trials": sm["non_timeout_trials"], "nt_pass": sm["non_timeout_pass_pct"],
                "task_mean_s": sum(sm["per_task_mean_duration_sec"].values()) / len(sm["per_task_mean_duration_sec"]),
                "latency_s": rs["sum_call_latency_s"] / rs["total_calls"], "tps": sm["e2e_output_tok_per_s"],
                "out_tok": rs["total_completion_tokens"], "wall_min": sm["e2e_wall_min"], "calls": rs["total_calls"],
                "calls_gt_128k": rs["ctx_buckets"]["gt_128k"],
                "uncached": rs["total_prompt_tokens"] - rs["total_cached_tokens"],
                "solved_4500": sm["solved_by_trial_duration_sec"]["4500"],
                "curve": {int(k.rstrip("m")): v for k, v in sm["solved_by_wall_clock_min"].items()}, "source": "summary"}

    d = from_summary(dense)
    raw = RES / "terminal_bench/final_5x/sparse_d128_s4_final_summary.json"
    if raw.exists():
        s = from_summary(json.loads(raw.read_text()))
    else:
        s = {"avg5": rep["avg_at_5_pct"], "passed": rep["passed_trials"], "all5": rep["pass_all_5_tasks"],
             "pass5": rep["pass_at_5_tasks"], "timeouts": rep["agent_timeouts"], "nt_trials": rep["non_timeout_trials"],
             "nt_pass": rep["non_timeout_pass_pct"], "task_mean_s": rep["per_task_mean_duration_mean_s"],
             "latency_s": rep["mean_call_latency_s"], "tps": rep["e2e_output_tok_per_s"], "out_tok": rep["total_completion_tokens"],
             "wall_min": rep["e2e_wall_min"], "calls": rep["total_calls"], "calls_gt_128k": rep["calls_gt_128k"],
             "uncached": rep["uncached_prompt_tokens"], "solved_4500": rep["solved_by_trial_duration_sec"]["4500"],
             "curve": {int(k): v for k, v in rep["solved_by_wall_clock_min"].items()}, "source": "reported"}
    return d, s, rep


def terminal_bench(d, s, rep) -> None:
    pv, nv = rep["paired_vs_dense"], rep["nvml_8gpu"]
    diff = 100 * (s["passed"] - d["passed"]) / 445
    ed, es = nv["dense"]["energy_kwh"], nv["sparse"]["energy_kwh"]
    whd, whs = 1000 * ed / d["passed"], 1000 * es / s["passed"]
    for name, got, r in [
        ("dense Avg@5", d["avg5"], 70.79), ("sparse Avg@5", s["avg5"], 72.13), ("Avg@5 diff", diff, 1.35),
        ("dense All@5", d["all5"], 38), ("sparse All@5", s["all5"], 45), ("dense Pass@5", d["pass5"], 82), ("sparse Pass@5", s["pass5"], 79),
        ("dense non-timeout pass", d["nt_pass"], 80.74), ("sparse non-timeout pass", s["nt_pass"], 79.75),
        ("dense timeouts", d["timeouts"], 66), ("sparse timeouts", s["timeouts"], 50),
        ("dense timeouts passing", d["passed"] - round(d["nt_pass"] * d["nt_trials"] / 100), 9),
        ("sparse timeouts passing", s["passed"] - round(s["nt_pass"] * s["nt_trials"] / 100), 6),
        ("timeout change %", 100 * (s["timeouts"] - d["timeouts"]) / d["timeouts"], -24.2),
        ("dense solved by 75 min", d["curve"][75], 48.09), ("sparse solved by 75 min", s["curve"][75], 67.42),
        ("75-min lead (trials)", round(445 * (s["curve"][75] - d["curve"][75]) / 100), 86),
        ("dense solved within 4500 s", d["solved_4500"], 69.44), ("sparse solved within 4500 s", s["solved_4500"], 71.24),
        ("dense mean trial s", d["task_mean_s"], 1620.9), ("sparse mean trial s", s["task_mean_s"], 1287.3),
        ("mean trial ratio", d["task_mean_s"] / s["task_mean_s"], 1.26),
        ("dense makespan", d["wall_min"], 142.41), ("sparse makespan", s["wall_min"], 127.63),
        ("makespan ratio", d["wall_min"] / s["wall_min"], 1.12), ("makespan shorter %", 100 * (1 - s["wall_min"] / d["wall_min"]), 10.38),
        ("dense latency", d["latency_s"], 36.60), ("sparse latency", s["latency_s"], 16.67), ("latency ratio", d["latency_s"] / s["latency_s"], 2.20),
        ("dense calls", d["calls"], 13428), ("sparse calls", s["calls"], 18069),
        ("dense >128K calls", d["calls_gt_128k"], 2475), ("sparse >128K calls", s["calls_gt_128k"], 5707),
        ("dense output M", d["out_tok"] / 1e6, 27.98), ("sparse output M", s["out_tok"] / 1e6, 33.26),
        ("output increase %", 100 * (s["out_tok"] / d["out_tok"] - 1), 18.8),
        ("dense uncached prompt M", d["uncached"] / 1e6, 53.69), ("sparse uncached prompt M", s["uncached"] / 1e6, 99.36),
        ("dense makespan tok/s", d["tps"], 3275), ("sparse makespan tok/s", s["tps"], 4343),
        ("busy-weighted tok/s ratio", nv["sparse"]["busy_weighted_output_tok_per_s"] / nv["dense"]["busy_weighted_output_tok_per_s"], 1.38),
        ("energy change %", 100 * (es - ed) / ed, -17.1), ("dense Wh/solve", whd, 27.8), ("sparse Wh/solve", whs, 22.6),
        ("Wh/solve ratio", whd / whs, 1.23),
        ("tok/J ratio", nv["sparse"]["output_tok_per_joule"] / nv["dense"]["output_tok_per_joule"], 1.43),
    ]:
        check(f"TB {name}", got, r)
    rows = [
        ["Avg@5 accuracy (445 trials)", f"{d['avg5']:.2f}% ({d['passed']}/445)", f"{s['avg5']:.2f}% ({s['passed']}/445)",
         f"{diff:+.2f} pp [{pv['ci95_pp'][0]:+.2f}, {pv['ci95_pp'][1]:+.2f}]"],
        ["All@5 / Pass@5 (89 tasks)", f"{d['all5']} / {d['pass5']}", f"{s['all5']} / {s['pass5']}",
         f"{s['all5'] - d['all5']:+d} / {s['pass5'] - d['pass5']:+d} tasks"],
        ["Non-timeout pass rate / agent timeouts", f"{d['nt_pass']:.2f}% / {d['timeouts']}", f"{s['nt_pass']:.2f}% / {s['timeouts']}",
         f"{s['nt_pass'] - d['nt_pass']:+.2f} pp / {100 * (s['timeouts'] - d['timeouts']) / d['timeouts']:+.1f}%"],
        ["Solved by minute 75 (fleet clock)", f"{d['curve'][75]:.2f}%", f"{s['curve'][75]:.2f}%", f"{s['curve'][75] - d['curve'][75]:+.2f} pp"],
        ["Solved within 4,500 s (per-trial clock)", f"{d['solved_4500']:.2f}%", f"{s['solved_4500']:.2f}%", f"{s['solved_4500'] - d['solved_4500']:+.2f} pp"],
        ["Median paired task-mean duration ratio", "---", "---", f"{pv['per_task_speedup_median']:.2f}x ({pv['tasks_faster']}/89 faster)"],
        ["Mean trial duration", f"{d['task_mean_s']:,.1f} s", f"{s['task_mean_s']:,.1f} s", f"{d['task_mean_s'] / s['task_mean_s']:.2f}x"],
        ["Fleet makespan", f"{d['wall_min']:.2f} min", f"{s['wall_min']:.2f} min", f"{d['wall_min'] / s['wall_min']:.2f}x"],
        ["Mean LLM request latency", f"{d['latency_s']:.2f} s", f"{s['latency_s']:.2f} s", f"{d['latency_s'] / s['latency_s']:.2f}x"],
        ["Output tokens", f"{d['out_tok'] / 1e6:.2f}M", f"{s['out_tok'] / 1e6:.2f}M", f"{100 * (s['out_tok'] / d['out_tok'] - 1):+.1f}%"],
        ["8-GPU energy / Wh per solve", f"{ed:.2f} kWh / {whd:.1f}", f"{es:.2f} kWh / {whs:.1f}", f"{100 * (es - ed) / ed:+.1f}% / {whd / whs:.2f}x"],
    ]
    table("Terminal-Bench 2.1 paired evaluation (89 tasks x 5 trials = 445 per arm, 8xH200 DP2xTP4, C=128)",
          ["Metric", "Dense FP8", "Sparse L-4 (k=3072)", "Delta / ratio"], rows)
    emit(f"\nPer task: {pv['tasks_sparse_better']} improved, {pv['tasks_tied']} tied, {pv['tasks_dense_better']} lower.")
    if s["source"] == "reported":
        emit("The sparse arm's values come from results/terminal_bench/final_5x/sparse_d128_s4_reported.json (its raw "
             "summary was not archived); the dense arm is recomputed from its full summary.")


# --------------------------------------------------------------------------------------------------------------
# Indexer ablations (controlled 128K SWE-smith Mass@3072, Suites A, D, E, F, G) and Figure 4
# --------------------------------------------------------------------------------------------------------------
def m3072(suite: str, arm: str, length: str = L128) -> float:
    return 100 * load(f"indexer_ablations/{suite}/metrics_summary.json")["students"][arm]["val"][length]["m3072"]


def quant(suite: str) -> dict:
    return load(f"indexer_ablations/{suite}/quant_pareto_v2.json")["val"][L128]


def per_layer(suite: str, arm: str, metric: str = "m3072") -> dict[int, float]:
    rows = load(f"indexer_ablations/{suite}/per_layer_eval.json")["val"][L128][arm]
    return {r["layer_id"]: 100 * r[metric] for r in rows}


def ablations() -> None:
    # Lookahead and width sweeps (text of the ablation section)
    for s, r in zip(range(5), (85.35, 83.66, 82.81, 82.11, 81.52)):
        check(f"Suite A lookahead s={s} (R=2)", m3072("suite_a_r_shift", f"rs_d128_s{s}_r2"), r)
    check("Suite A R=16 - R=2 at s=4", m3072("suite_a_r_shift", "rs_d128_s4_r16") - m3072("suite_a_r_shift", "rs_d128_s4_r2"), 1.04)
    check("Suite A signed R=1 at s=4", m3072("suite_a_r_shift", "rs_d128_s4_r1"), 81.08)
    check("Suite A ReLU R=1 at s=4", m3072("suite_a_r_shift", "rs_d128_s4_r1_relu"), 61.75)
    for D, r in zip((16, 32, 64, 128, 256), (69.69, 75.93, 78.34, 82.01, 82.90)):
        check(f"Suite D width D={D} s=4", m3072("suite_d_scaling", f"ds_d{D}_s4_r2"), r)
    check("Suite D s0 (D=128)", m3072("suite_d_scaling", "ds_d128_s0_r2"), 85.52)
    check("Suite D 64K s0", m3072("suite_d_scaling", "ds_d128_s0_r2", L64), 94.79)
    check("Suite D 64K s4", m3072("suite_d_scaling", "ds_d128_s4_r2", L64), 93.79)
    a39 = {s: per_layer("suite_a_per_layer", f"rs_d128_s{s}_r2")[39] for s in (0, 3, 4)}
    check("Suite A L39 s0", a39[0], 92.50)
    check("Suite A L39 s3", a39[3], 91.28)
    check("Suite A L39 s4", a39[4], 87.83)
    a0, a4 = per_layer("suite_a_per_layer", "rs_d128_s0_r2"), per_layer("suite_a_per_layer", "rs_d128_s4_r2")
    check("Suite A share of loss in L27/31/35/39 (%)",
          100 * sum(a0[L] - a4[L] for L in (27, 31, 35, 39)) / sum(a0[L] - a4[L] for L in a0), 63.3)

    # Architecture and routing objective (Suite E) and Hadamard vs RoPE (Suite E quantization audit)
    E = "suite_e_arch_and_recipe"
    st = load(f"indexer_ablations/{E}/metrics_summary.json")["students"]
    base = m3072(E, "ab_anchor_d128_mixlse")
    check("Suite E anchor", base, 82.01)
    rows = [["Anchor (mix-LSE, 50% RoPE, G=4, Muon)", f2(base), "0.00", st["ab_anchor_d128_mixlse"]["deadH"]]]
    for label, arm, r_abs, r_delta, r_dead in [
        ("Pure LSE aggregation", "ab_act_lse", 81.83, -0.18, 1), ("Max aggregation", "ab_act_max", 81.66, -0.35, 1),
        ("ReLU aggregation (DSA-style)", "ab_act_relu", 77.53, -4.47, 1), ("100% RoPE", "ab_d128_rope128", 78.28, -3.73, 0),
        ("0% RoPE", "ab_d128_rope0", 81.23, -0.78, 0), ("Shared keys (G=1)", "ab_shared_k_g1", 80.99, -1.01, 0),
        ("Pair-share (2 layers)", "ab_layer_share2", 81.29, -0.71, 0), ("AdamW instead of Muon", "ab_adamw_only", 81.39, -0.61, 0)]:
        v = m3072(E, arm)
        check(f"Suite E {label}", v, r_abs)
        check(f"Suite E {label} delta", v - base, r_delta)
        check(f"Suite E {label} deadH", st[arm]["deadH"], r_dead)
        rows.append([label, f2(v), sgn(v - base), st[arm]["deadH"]])
    table("Controlled 128K ablations (a): routing objective and architecture (BF16 Mass@3072, %)",
          ["Variant", "Mass@3072", "Delta vs anchor (pp)", "deadH"], rows)
    e0, ea = per_layer(E, "ab_d128_rope0"), per_layer(E, "ab_anchor_d128_mixlse")
    for L, r0, ra in ((27, 81.37, 80.15), (31, 77.96, 75.45), (35, 79.72, 78.83)):
        check(f"0% RoPE L{L}", e0[L], r0)
        check(f"anchor L{L}", ea[L], ra)
    check("0% RoPE L3 drop", e0[3] - ea[3], -9.61)

    qe = quant(E)
    rows = []
    for label, arm, rep in [("0%", "ab_d128_rope0", (-0.05, -0.05, 2.83, 2.81, 0.003, -0.005)),
                            ("50% (deployed)", "ab_anchor_d128_mixlse", (0.41, -0.03, 3.02, 2.83, 0.043, 0.136)),
                            ("100%", "ab_d128_rope128", (1.91, -0.09, 3.57, 2.78, 0.354, 1.725))]:
        x = qe[arm]
        got = (x["int4_static_p995"]["k_kurtosis"], x["int4_had_static_p995"]["k_kurtosis"],
               x["int4_static_p995"]["k_crest"], x["int4_had_static_p995"]["k_crest"],
               100 * (x["int4_had_static_p995"]["m3072"] - x["int4_static_p995"]["m3072"]),
               100 * (x["int3_had_static_p995"]["m3072"] - x["int3_static_p995"]["m3072"]))
        for n, g, r in zip(("kurt raw", "kurt had", "crest raw", "crest had", "dINT4", "dINT3"), got, rep):
            check(f"Hadamard vs RoPE {label} {n}", g, r)
        rows.append([label, f"{got[0]:+.2f} -> {got[1]:+.2f}", f"{got[2]:.2f} -> {got[3]:.2f}", sgn(got[4], 3), sgn(got[5], 3)])
    table("Controlled 128K ablations (b): Hadamard rotation vs RoPE outlier concentration (D=128, static p99.5)",
          ["RoPE fraction", "Excess kurtosis (raw -> rot.)", "Crest (raw -> rot.)", "Delta INT4 (pp)", "Delta INT3 (pp)"], rows)
    anc = qe["ab_anchor_d128_mixlse"]
    check("Per-token Hadamard gain at 50% RoPE", 100 * (anc["int4_had_pertok"]["m3072"] - anc["int4_pertok"]["m3072"]), 0.046)
    check("Absmax Hadamard gain at 50% RoPE", 100 * (anc["int4_had_static_absmax"]["m3072"] - anc["int4_static_absmax"]["m3072"]), 0.172)
    check("Per-token Hadamard-INT4 (production format)", 100 * anc["int4_had_pertok"]["m3072"], 81.69)

    # Appendix quantization audit: RoPE sweep, INT4 QAT vs PTQ, PoSE x 64K polish
    rows = []
    for label, arm, rep in [("0%", "ab_d128_rope0", (80.80, 80.81, 79.21, 79.20)),
                            ("50%", "ab_anchor_d128_mixlse", (81.64, 81.68, 80.23, 80.36)),
                            ("100%", "ab_d128_rope128", (77.62, 77.97, 75.05, 76.78))]:
        x = qe[arm]
        got = [100 * x[m]["m3072"] for m in ("int4_static_p995", "int4_had_static_p995", "int3_static_p995", "int3_had_static_p995")]
        for n, g, r in zip(("INT4 raw", "INT4 had", "INT3 raw", "INT3 had"), got, rep):
            check(f"Quant audit RoPE {label} {n}", g, r)
        rows.append([label, f"{got[0]:.2f} -> {got[1]:.2f}", f"{got[2]:.2f} -> {got[3]:.2f}"])
    table("Appendix quantization audit: RoPE fraction vs INT4/INT3 Mass@3072 (raw -> Hadamard, static p99.5)",
          ["RoPE %", "INT4", "INT3"], rows)

    qd, qf = quant("suite_d_scaling"), quant("suite_f_longctx_pose_and_qat")
    rows = []
    for label, mode, rep in [("BF16", "bf16", (82.01, 81.79)), ("Had-INT4 (p99.5)", "int4_had_static_p995", (81.68, 81.65)),
                             ("Had-INT3 (p99.5)", "int3_had_static_p995", (80.37, 81.07))]:
        p, q = 100 * qd["ds_d128_s4_r2"][mode]["m3072"], 100 * qf["pf_d128_s4_qat_int4"][mode]["m3072"]
        check(f"PTQ {label}", p, rep[0])
        check(f"QAT {label}", q, rep[1])
        rows.append([label, f2(p), f2(q)])
    table("Appendix quantization audit: INT4 QAT vs post-training quantization (D=128, s=4)", ["Mode", "PTQ", "QAT"], rows)
    for D, mode, r in [(128, "int4_had_pertok", -0.041), (256, "int4_had_pertok", -0.104),
                       (128, "int4_had_static_p995", -0.036), (256, "int4_had_static_p995", -0.134)]:
        check(f"QAT - PTQ D={D} {mode}", 100 * (qf[f"pf_d{D}_s4_qat_int4"][mode]["m3072"] - qd[f"ds_d{D}_s4_r2"][mode]["m3072"]), r)
    for D, mode, r in [(128, "int3_had_static_p995", 0.694), (256, "int3_had_static_p995", 0.449),
                       (128, "int3_had_pertok", 0.716), (256, "int3_had_pertok", 0.628)]:
        check(f"QAT INT3 retention D={D} {mode}", 100 * (qf[f"pf_d{D}_s4_qat_int4"][mode]["m3072"] - qd[f"ds_d{D}_s4_r2"][mode]["m3072"]), r)
    p_bf, q_bf = 100 * qd["ds_d128_s4_r2"]["bf16"]["m3072"], 100 * qf["pf_d128_s4_qat_int4"]["bf16"]["m3072"]
    p_q, q_q = 100 * qd["ds_d128_s4_r2"]["int4_had_pertok"]["m3072"], 100 * qf["pf_d128_s4_qat_int4"]["int4_had_pertok"]["m3072"]
    check("QAT quantization loss PTQ", p_bf - p_q, 0.315)
    check("QAT quantization loss QAT", q_bf - q_q, 0.135)
    check("QAT BF16 cost", p_bf - q_bf, 0.221)

    G = "suite_g_64k_polish"
    two = [("Bare", m3072("suite_d_scaling", "ds_d128_s4_r2"), 82.01),
           ("PoSE only", m3072("suite_f_longctx_pose_and_qat", "pf_d128_s4_pose"), 83.16),
           ("64K polish", m3072(G, "pol_d128_s4_bare"), 83.45), ("PoSE + 64K polish", m3072(G, "pol_d128_s4_pose"), 83.85)]
    for n, v, r in two:
        check(f"PoSE x 64K {n}", v, r)
    check("PoSE x 64K interaction", (two[3][1] - two[2][1]) - (two[1][1] - two[0][1]), -0.77)
    check("PoSE+64K D=256", m3072(G, "pol_d256_s4_pose"), 84.14)
    check("PoSE+64K s=0", m3072(G, "pol_d128_s0_pose"), 86.84)
    check("PoSE+64K Had-INT4 per-token", 100 * quant(G)["pol_d128_s4_pose"]["int4_had_pertok"]["m3072"], 83.54)
    check("PoSE+64K gain BF16", two[3][1] - two[0][1], 1.84)
    check("PoSE+64K gain Had-INT4", 100 * quant(G)["pol_d128_s4_pose"]["int4_had_pertok"]["m3072"] - p_q, 1.85)
    table("Appendix quantization audit: PoSE x 64K continued training (BF16, D=128, s=4)", ["Arm", "Mass@3072 (%)"],
          [[n, f2(v)] for n, v, _ in two])

    dep = load("indexer_ablations/deployed_checkpoint/metrics_summary.json")["students"]["deployed_l4_d128_s4_r2_mixlse"]["val"]
    for L, r in ((L16, 96.45), (L64, 92.69), (L128, 81.77)):
        check(f"Deployed checkpoint {L}", 100 * dep[L]["m3072"], r)
    emit("\nDeployed checkpoint Mass@3072 at 16K / 64K / 128K: " + " / ".join(f"{100 * dep[L]['m3072']:.2f}%" for L in (L16, L64, L128)))


def lookahead_loss_and_budget() -> dict[int, float]:
    s0, s4 = per_layer("suite_d_scaling", "ds_d128_s0_r2"), per_layer("suite_d_scaling", "ds_d128_s4_r2")
    drop = {L: s0[L] - s4[L] for L in s0}
    total, worst = sum(drop.values()), drop[27] + drop[31] + drop[35]
    for L, r in ((3, 0.071), (7, 1.961), (27, 7.536), (31, 12.343), (35, 12.436), (39, 4.343), (63, 0.605)):
        check(f"Per-layer drop L{L}", drop[L], r)
    check("Mean per-layer drop", total / len(drop), 3.512)
    check("Share of loss in L27/L31/L35 (%)", 100 * worst / total, 57.5)
    check("Other 13 layers mean drop", (total - worst) / 13, 1.8)
    sw = per_layer("suite_f_longctx_pose_and_qat", "pf_d128_s4_dirswiglu512")
    check("DirectSwiGLU-512 recovered share (%)", 100 * sum(sw[L] - s4[L] for L in (27, 31, 35)) / worst, 7.1)
    emit("\n### Figure 4a. Per-layer 128K Mass@3072 drop from s=0 to s=4 (D=128, Suite D)\n")
    emit(" ".join(f"L{L}:{drop[L]:.3f}" for L in sorted(drop)))
    emit(f"Mean drop {total / len(drop):.3f} pp; L27+L31+L35 = {100 * worst / total:.1f}% of the total.")

    # Uniform k=3072 is the unique optimum on the archived budget grid: secant-slope bound and exact DP.
    budgets = [512, 1024, 2048, 3072, 4096, 6144, 8192]
    q = load("indexer_ablations/suite_d_scaling/quant_pareto_v2.json")["per_layer_bf16"][L128]

    def slopes(arm):
        rows = q[arm]
        down = min(100 * (r["m3072"] - r[f"m{k}"]) / ((3072 - k) / 1024) for r in rows for k in budgets if k < 3072)
        up = max(100 * (r[f"m{k}"] - r["m3072"]) / ((k - 3072) / 1024) for r in rows for k in budgets if k > 3072)
        return down, up

    def dp_gain(arm):
        rows = q[arm]
        best = {0: 0}
        for row in rows:
            nxt: dict[int, int] = {}
            for b, v in best.items():
                for k in budgets:
                    if b + k <= len(rows) * 3072:
                        u = v + round(row[f"m{k}"] * 100000)
                        if u > nxt.get(b + k, -1):
                            nxt[b + k] = u
            best = nxt
        return (max(best.values()) - sum(round(r["m3072"] * 100000) for r in rows)) / 1000 / len(rows)

    d4, u4 = slopes("ds_d128_s4_r2")
    d0, u0 = slopes("ds_d128_s0_r2")
    check("s=4 min downward secant (pp per 1024)", d4, 3.326)
    check("s=4 max upward secant (pp per 1024)", u4, 3.290)
    check("s=0 min downward secant", d0, 3.105)
    check("s=0 max upward secant", u0, 3.206)
    g4, g0 = dp_gain("ds_d128_s4_r2"), dp_gain("ds_d128_s0_r2")
    check("DP gain over uniform k, s=4 (pp)", g4, 0.00)
    check("DP gain over uniform k, s=0 (pp)", g0, 0.006)
    l31 = {r["layer_id"]: r for r in q["ds_d128_s4_r2"]}[31]
    l31_s0 = {r["layer_id"]: r for r in q["ds_d128_s0_r2"]}[31]
    check("L31 s=4 at k=8192", 100 * l31["m8192"], 85.93)
    check("L31 s=0 at k=3072", 100 * l31_s0["m3072"], 87.80)
    emit(f"Budget reallocation: worst-case downward secant {d4:.3f} pp/1024 tokens > best upward {u4:.3f}, so uniform "
         f"k=3072 is the unique optimum at s=4 (exact DP gain {g4:+.3f} pp; at s=0, {g0:+.3f} pp).")
    return drop


def iso_bandwidth():
    qd, qe = quant("suite_d_scaling"), quant("suite_e_arch_and_recipe")
    had = [(qd[f"ds_d{D}_s4_r2"]["int4_had_static_p995"]["bytes_per_tok"], 100 * qd[f"ds_d{D}_s4_r2"]["int4_had_static_p995"]["m3072"])
           for D in (16, 32, 64, 128, 256)]
    fp8 = [(qd[f"ds_d{D}_s4_r2"]["fp8_k"]["bytes_per_tok"], 100 * qd[f"ds_d{D}_s4_r2"]["fp8_k"]["m3072"]) for D in (16, 32, 64, 128, 256)]
    g1 = qe["ab_shared_k_g1"]
    shared = [(g1["int4_had_static_p995"]["bytes_per_tok"], 100 * g1["int4_had_static_p995"]["m3072"]),
              (g1["fp8_k"]["bytes_per_tok"], 100 * g1["fp8_k"]["m3072"])]
    for (b, m), r in zip(had, (68.904, 75.414, 77.932, 81.682, 82.666)):
        check(f"Fig 4b G=4 INT4+H {b:.0f} B", m, r)
    for (b, m), r in zip(fp8, (69.650, 75.897, 78.305, 81.985, 82.883)):
        check(f"Fig 4b G=4 FP8 {b:.0f} B", m, r)
    check("Fig 4b G=1 16 B", shared[0][1], 80.458)
    check("Fig 4b G=1 32 B", shared[1][1], 80.959)
    check("Iso-payload gain at 16 B", shared[0][1] - had[1][1], 5.04)
    check("Iso-payload gain at 32 B", shared[1][1] - had[2][1], 3.03)
    emit("\n### Figure 4b. Key sharing vs width at equal payload (128K Mass@3072 %, s=4)\n")
    emit("G=4, Had-INT4: " + ", ".join(f"{b:.0f} B: {m:.3f}" for b, m in had))
    emit("G=4, FP8:      " + ", ".join(f"{b:.0f} B: {m:.3f}" for b, m in fp8))
    emit("G=1, D=128:    " + ", ".join(f"{b:.0f} B: {m:.3f}" for b, m in shared))
    return had, fp8, shared


# --------------------------------------------------------------------------------------------------------------
# Appendix: Qwen3-4B selector study (long_gen_cot at 128K) and earlier Terminal-Bench runs
# --------------------------------------------------------------------------------------------------------------
def load_long_gen_cot() -> dict[str, dict[str, dict]]:
    scores: dict[str, dict[str, dict]] = {"v1": {}, "v2": {}}
    for line in (RES / "qwen3_4b/long_gen_cot_scores.jsonl").read_text().splitlines():
        r = json.loads(line)
        scores[r["benchmark"]].setdefault(r["arm"], {})[r["item"]] = r["score"]
    return scores


def paired_vs(S: dict, a: str, b: str, B: int = 10000) -> dict:
    """Paired bootstrap over items (10,000 resamples, random.Random(0))."""
    ids = sorted(set(S[a]) & set(S[b]), key=str)
    d = [100 * (S[a][i] - S[b][i]) for i in ids]
    rng = random.Random(0)
    n = len(d)
    bs = sorted(sum(d[rng.randrange(n)] for _ in range(n)) / n for _ in range(B))
    return {"mean": 100 * sum(S[a][i] for i in ids) / n, "diff": sum(d) / n, "lo": bs[int(0.025 * B)], "hi": bs[int(0.975 * B) - 1]}


def mean(S: dict, a: str) -> float:
    return 100 * sum(S[a].values()) / len(S[a])


def qwen3_4b(lgc) -> None:
    V2, V1 = lgc["v2"], lgc["v1"]
    D2, D1 = "bf16:dense_k1024", "grp_bf16ctl:dense_k4096"
    tput = {(r["scheme"], r["kv"], r["idx"], r["k"]): r for r in load("qwen3_4b/decode_throughput_128k.json")}
    dense_tps = tput[("dense", "bf16", "-", None)]["tok_s"]
    spec = [  # label, k, v2 arm, v1 arm, throughput key, report (v2 score, v2 delta, CI lo, CI hi, v1 score, v1 delta, tok/s)
        ("Dense BF16", "all", D2, D1, ("dense", "bf16", "-", None), (86.08, None, None, None, 83.52, None, 203)),
        ("R1, layers 5-8 dense, BF16", 4096, "bf16:r1_L5_8_k4096", "bf16_hybrids_k4096_128k:r1_L5_8_bf16_k4096",
         ("R1+L5-8", "bf16", "bf16", 4096), (85.90, -0.19, -2.08, 1.75, 82.87, -0.65, 625)),
        ("R1, layers 5-8 dense", 2048, "bf16:r1_L5_8_k2048", None, None, (86.52, 0.44, -1.69, 2.65, None, None, None)),
        ("R1s2, layers 5-8 dense", 4096, "bf16:r1s2_L5_8_k4096", "bf16_hybrids_k4096_128k:r1s2_L5_8_bf16_k4096", None,
         (86.06, -0.02, -2.23, 2.25, 81.46, -2.06, None)),
        ("R1s2, layers 5-8 dense, FP8", 4096, "fp8:r1s2_L5_8_k4096", "fp8idx_hybrids_128k:r1s2_L5_8_fp8idx_k4096",
         ("R1s2+L5-8", "fp8", "fp8", 4096), (84.94, -1.15, -3.77, 1.50, 78.40, -5.12, 1101)),
        ("R1, all sparse", 4096, "bf16:r1_k4096", "grp_r1bf16o8:r1s42_s50_16k_o8_k4096", None,
         (84.04, -2.04, -4.46, 0.40, 66.88, -16.65, None)),
        ("R1s2, all sparse, FP8", 4096, "fp8:r1s2_k4096", "grp_r1s2fp8idx:r1s2s42_s50_16k_fp8kv_fp8idx_k4096",
         ("R1s2", "fp8", "fp8", 4096), (80.02, -6.06, -9.65, -2.42, 66.19, -17.33, 1914)),
        ("Grouped oracle", 4096, "bf16:oracle_gqa_8g_k4096", "base:oracle_gqa_8g_k4096", None, (86.81, 0.73, -1.02, 2.52, 80.48, -3.04, None)),
        ("Quest", 4096, "bf16:quest_page16_k4096", "base:quest_page16_k4096", None, (56.17, -29.92, -34.44, -25.54, 54.15, -29.37, None)),
        ("Sinks + window", 4096, "bf16:sink_window_k4096", "base:sink_window_k4096", None, (1.69, -84.40, -87.44, -81.23, 0.13, -83.40, None)),
    ]
    rows = []
    for label, k, a2, a1, tk, rep in spec:
        if a2 == D2:
            check(f"Qwen3-4B {label} v2", mean(V2, a2), rep[0])
            v2 = f2(mean(V2, a2))
        else:
            p = paired_vs(V2, a2, D2)
            for n, g, r in zip(("v2", "v2 delta", "CI lo", "CI hi"), (p["mean"], p["diff"], p["lo"], p["hi"]), rep[:4]):
                check(f"Qwen3-4B {label} {n}", g, r)
            v2 = f"{f2(p['mean'])} ({sgn(p['diff'])} [{sgn(p['lo'])}, {sgn(p['hi'])}])"
        v1 = "---"
        if a1:
            m1 = mean(V1, a1)
            check(f"Qwen3-4B {label} v1", m1, rep[4])
            if a1 != D1:
                check(f"Qwen3-4B {label} v1 delta", m1 - mean(V1, D1), rep[5])
            v1 = f2(m1) if a1 == D1 else f"{f2(m1)} ({sgn(m1 - mean(V1, D1))})"
        tps = "---"
        if tk:
            r = tput[tk]
            check(f"Qwen3-4B {label} tok/s", r["tok_s"], rep[6])
            tps = f"{r['tok_s']:,.0f} ({r['b']}) {r['tok_s'] / dense_tps:.2f}x"
        rows.append([label, k, v2, v1, tps])
    table("Appendix: Qwen3-4B on long_gen_cot (160 tasks, 128K) and single-H200 decode throughput",
          ["Configuration", "k", "v2 score (delta [95% CI])", "v1 score (delta)", "tok/s (concurrency) vs dense"], rows)
    check("Quest gap to learned token selection (pp)", mean(V2, "bf16:r1_k4096") - mean(V2, "bf16:quest_page16_k4096"), 27.9)


def paired_bootstrap_tasks(a: dict[str, int], b: dict[str, int], n_rep: int, n_boot: int = 5000, seed: int = 42):
    """Task-level paired bootstrap of the pass-rate difference (b - a), as in the run audits."""
    tasks = sorted(set(a) & set(b))
    pa, pb = [100 * a[t] / n_rep for t in tasks], [100 * b[t] / n_rep for t in tasks]
    n = len(tasks)
    rng = random.Random(seed)
    draws = []
    for _ in range(n_boot):
        idx = rng.choices(range(n), k=n)
        draws.append(sum(pb[i] for i in idx) / n - sum(pa[i] for i in idx) / n)
    xs = sorted(draws)

    def pct(q):
        pos = q / 100 * (len(xs) - 1)
        lo = int(math.floor(pos))
        hi = min(len(xs) - 1, lo + 1)
        return xs[lo] + (pos - lo) * (xs[hi] - xs[lo])

    return sum(pb) / n - sum(pa) / n, pct(2.5), pct(97.5)


def tb_history() -> None:
    base = "terminal_bench/earlier_runs/"
    rep = load(base + "reported_numbers.json")
    bf16 = load(base + "2026-11-28_sparse_lookahead_bf16_weights/final_summary.json")
    fp8 = load(base + "2026-11-28_sparse_lookahead_fp8_weights/final_summary.json")
    dn = load(base + "2026-11-28_fp8_dense_vs_sparse/dense_final_summary.json")
    sp = load(base + "2026-11-28_fp8_dense_vs_sparse/sparse_final_summary.json")
    to = lambda s: s["exception_types"].get("AgentTimeoutError", 0)  # noqa: E731
    d1 = paired_bootstrap_tasks(bf16["per_task_pass_counts"], fp8["per_task_pass_counts"], 2)
    d2 = paired_bootstrap_tasks(dn["per_task_pass_counts"], sp["per_task_pass_counts"], 2)
    for n, g, r in [("11-28 BF16 sparse", bf16["avg_at_5_pct"], 75.84), ("11-28 FP8 sparse", fp8["avg_at_5_pct"], 79.21),
                    ("11-28 FP8-BF16 diff", d1[0], 3.37), ("11-28 FP8-BF16 CI lo", d1[1], -1.69), ("11-28 FP8-BF16 CI hi", d1[2], 8.43),
                    ("11-28 dense", dn["avg_at_5_pct"], 76.40), ("11-28 sparse", sp["avg_at_5_pct"], 78.65),
                    ("11-28 sparse-dense diff", d2[0], 2.25), ("11-28 sparse-dense CI lo", d2[1], -2.81),
                    ("11-28 sparse-dense CI hi", d2[2], 7.87), ("11-28 timeouts BF16", to(bf16), 17), ("11-28 timeouts FP8", to(fp8), 18),
                    ("11-28 timeouts dense", to(dn), 11), ("11-28 timeouts sparse", to(sp), 9)]:
        check(f"TB history {n}", g, r)
    r26, rs, r27 = (rep["2026-11-26_dense_vs_sparse_k2048_c64"], rep["2026-11-26_sink_window_2048_only"],
                    rep["2026-11-27_bf16_dense_vs_sparse_k1024_c40"])
    rows = [
        ["11-26", "dense / sparse, k=2048", 64, f"{r26['dense_pass_pct']:.2f}% / {r26['sparse_pass_pct']:.2f}%",
         f"{r26['dense_timeouts']} / {r26['sparse_timeouts']}", "reported"],
        ["11-26", "sink + window 2048 only", 64, f"{rs['pass_pct']:.2f}% ({rs['solved_tasks']}/89)", f"{rs['agent_timeouts']} / 89", "reported"],
        ["11-27", "BF16 dense / sparse, k=1024", 40, f"{r27['dense_pass_pct']:.2f}% / {r27['sparse_pass_pct']:.2f}%",
         f"{r27['dense_timeouts']} / {r27['sparse_timeouts']}", "reported"],
        ["11-28", "sparse L-4, BF16 / FP8 weights", 32, f"{bf16['avg_at_5_pct']:.2f}% / {fp8['avg_at_5_pct']:.2f}%",
         f"{to(bf16)} / {to(fp8)}", f"FP8 {d1[0]:+.2f} [{d1[1]:+.2f}, {d1[2]:+.2f}]"],
        ["11-28", "FP8 dense / FP8 sparse L-4", 40, f"{dn['avg_at_5_pct']:.2f}% / {sp['avg_at_5_pct']:.2f}%",
         f"{to(dn)} / {to(sp)}", f"sparse {d2[0]:+.2f} [{d2[1]:+.2f}, {d2[2]:+.2f}]"],
    ]
    table("Appendix: earlier Terminal-Bench 2.1 runs (89 tasks x 2 trials unless noted)",
          ["Date", "Arms", "C", "Pass rate", "Timeouts", "Paired difference [95% CI]"], rows)


# --------------------------------------------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------------------------------------------
def figures(dec, d, s, drop, had, fp8, shared) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        emit("\n(matplotlib not installed: figures skipped)")
        return
    dense_c, ours_c = "#F47230", "#257DE0"
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.6))
    xs = range(len(SHAPES))
    a.bar([x - 0.18 for x in xs], [dec[k]["dense_ms"] for k, _ in SHAPES], 0.36, color=dense_c, label="FP8 dense attention")
    a.bar([x + 0.18 for x in xs], [dec[k]["ours_ms"] for k, _ in SHAPES], 0.36, color=ours_c, label="Sparse INT4 + lookahead (ours)")
    for x, (k, _) in zip(xs, SHAPES):
        a.text(x, dec[k]["dense_ms"] + 0.8, f"{dec[k]['dense_ms'] / dec[k]['ours_ms']:.2f}x", ha="center", fontsize=9, weight="bold")
    a.set_xticks(list(xs), [lbl for _, lbl in SHAPES])
    a.set_ylabel("Median decode-cycle wall time (ms)")
    a.set_title("(a) Decode cycle (4xH200, TP4)")
    a.set_ylim(0, 44)
    a.legend(fontsize=8, frameon=False, loc="upper left")
    for arm, c, ls, lbl in ((d, dense_c, "--", "Dense"), (s, ours_c, "-", "Sparse")):
        pts = sorted((t, v) for t, v in arm["curve"].items() if t <= arm["wall_min"])
        b.plot([0] + [t for t, _ in pts] + [arm["wall_min"]], [0] + [v for _, v in pts] + [arm["avg5"]], ls, color=c,
               marker="o", ms=3, label=lbl)
    b.legend(fontsize=8, frameon=False, loc="lower right")
    b.set_xlabel("Minutes since launch")
    b.set_ylabel("Solved (% of 445 trials)")
    b.set_title("(b) Terminal-Bench 2.1 (8xH200)")
    b.set_xlim(0, 150)
    b.set_ylim(0, 85)
    fig.tight_layout()
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / "figure1_decode_and_terminal_bench.png", dpi=160)
    plt.close(fig)

    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.6))
    layers = sorted(drop)
    a.bar([str(L) for L in layers], [drop[L] for L in layers], color=[ours_c if L in (27, 31, 35) else "#999999" for L in layers])
    a.axhline(sum(drop.values()) / len(drop), ls="--", color="black", lw=0.8)
    a.set_xlabel("Full-attention layer L")
    a.set_ylabel("Mass@3072 loss (pp)")
    a.set_title("(a) Cost of s=4 lookahead by layer")
    a.tick_params(axis="x", labelsize=7)
    b.plot(*zip(*had), "-o", color=ours_c, label="G=4 INT4+H")
    b.plot(*zip(*fp8), "--s", color="#555555", label="G=4 FP8")
    b.plot(*zip(*shared), "D", color="black", label="G=1, D=128")
    b.set_xscale("log", base=2)
    b.set_xlabel("Amortized key payload (B/token/group)")
    b.set_ylabel("Mass@3072 (%)")
    b.set_title("(b) Key sharing vs width (iso-payload)")
    b.legend(fontsize=8, frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(OUT / "figure4_ablations.png", dpi=160)
    plt.close(fig)
    emit(f"\nFigures written to {OUT.relative_to(ROOT)}/figure1_decode_and_terminal_bench.png and figure4_ablations.png")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--strict", action="store_true", help="exit with status 1 if any number differs from the report")
    args = ap.parse_args()

    emit("# Tables and figures recomputed from results/")
    dec = decode_numbers()
    anatomy(dec)
    sched_history()
    sched_quiet()
    decode_latency(dec)
    trace_detail(dec)
    d, s, rep = tb_numbers()
    terminal_bench(d, s, rep)
    ablations()
    drop = lookahead_loss_and_budget()
    had, fp8, shared = iso_bandwidth()
    qwen3_4b(load_long_gen_cot())
    tb_history()
    figures(dec, d, s, drop, had, fp8, shared)

    bad = [(n, g, r) for n, g, r in CHECKS if abs(g - r) > tolerance(r)]
    emit(f"\n## Check against the report: {len(CHECKS) - len(bad)}/{len(CHECKS)} numbers match")
    for n, g, r in bad:
        emit(f"- MISMATCH {n}: recomputed {g:.4f}, report {r}")
    OUT.mkdir(exist_ok=True)
    (OUT / "tables.md").write_text("\n".join(LINES) + "\n")
    print(f"\nWrote {OUT.relative_to(ROOT)}/tables.md")
    return 1 if (bad and args.strict) else 0


if __name__ == "__main__":
    sys.exit(main())
