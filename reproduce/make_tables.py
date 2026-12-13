"""Rebuild every table and data figure of the report from the raw result files in results/.

    python reproduce/make_tables.py            # writes outputs/tables.md and outputs/figure*.png
    python reproduce/make_tables.py --strict   # exit 1 if any number differs from the report

Needs only the Python standard library (matplotlib is optional, for the figures). Each recomputed number is
compared with the value printed in the report; a difference of up to 0.011 is accepted because the report
rounds to two decimals and some deltas there are differences of already-rounded values (one-decimal and
integer values get half a unit of their last digit).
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


def sgn(x: float) -> str:
    return f"{x:+.2f}"


# --------------------------------------------------------------------------------------------------------------
# Table 1 and Appendix A (Qwen3-4B, long_gen_cot at 128K)
# --------------------------------------------------------------------------------------------------------------
def load_long_gen_cot() -> dict[str, dict[str, dict]]:
    scores: dict[str, dict[str, dict]] = {"v1": {}, "v2": {}}
    for line in (RES / "qwen3_4b/long_gen_cot_scores.jsonl").read_text().splitlines():
        r = json.loads(line)
        scores[r["benchmark"]].setdefault(r["arm"], {})[r["item"]] = r["score"]
    return scores


def paired_vs(S: dict, a: str, b: str, B: int = 10000) -> dict:
    """Paired bootstrap over items (10,000 resamples, random.Random(0)), as used for the report."""
    ids = sorted(set(S[a]) & set(S[b]), key=str)
    d = [100 * (S[a][i] - S[b][i]) for i in ids]
    rng = random.Random(0)
    n = len(d)
    bs = sorted(sum(d[rng.randrange(n)] for _ in range(n)) / n for _ in range(B))
    return {"mean": 100 * sum(S[a][i] for i in ids) / n, "diff": sum(d) / n, "lo": bs[int(0.025 * B)],
            "hi": bs[int(0.975 * B) - 1]}


def mean(S: dict, a: str) -> float:
    return 100 * sum(S[a].values()) / len(S[a])


def table1_and_appendix_a(lgc) -> None:
    V2, V1 = lgc["v2"], lgc["v1"]
    D2, D1 = "bf16:dense_k1024", "grp_bf16ctl:dense_k4096"
    rows = []
    for name, arm, rep, rep_ci in [
        ("Oracle top-k", "bf16:oracle_gqa_8g_k4096", (86.81, 0.73), (-1.02, 2.52)),
        ("Learned indexer, all layers sparse", "bf16:r1_k4096", (84.04, -2.04), (-4.46, 0.40)),
        ("Learned indexer, layers 5-8 dense", "bf16:r1_L5_8_k4096", (85.90, -0.19), (-2.08, 1.75)),
        ("Page-level (Quest)", "bf16:quest_page16_k4096", (56.17, -29.92), None),
        ("Sinks + recent window", "bf16:sink_window_k4096", (1.69, -84.39), None),
    ]:
        p = paired_vs(V2, arm, D2)
        check(f"T1 {name} score", p["mean"], rep[0])
        check(f"T1 {name} delta", p["diff"], rep[1])
        if rep_ci:
            check(f"T1 {name} CI lo", p["lo"], rep_ci[0])
            check(f"T1 {name} CI hi", p["hi"], rep_ci[1])
        rows.append([name, f2(p["mean"]), f"{sgn(p['diff'])} [{sgn(p['lo'])}, {sgn(p['hi'])}]"])
    check("T1 dense score", mean(V2, D2), 86.08)
    rows.insert(0, ["Dense attention (reads all)", f2(mean(V2, D2)), "---"])
    table("Table 1. Selector quality, fact copying at 128K (Qwen3-4B, long_gen_cot v2, 160 tasks, k=4096)",
          ["Selector", "Score", "Delta vs dense [95% CI]"], rows)

    tput = {(r["scheme"], r["kv"], r["idx"], r["k"]): r for r in load("qwen3_4b/decode_throughput_128k.json")}
    dense_tps = tput[("dense", "bf16", "-", None)]["tok_s"]
    rows = []
    spec = [  # label, k, v2 arm, v1 arm, throughput key, report (v2 score or delta, v1 score, tok/s)
        ("Dense BF16", "all", D2, D1, ("dense", "bf16", "-", None), (86.08, 83.52, 203)),
        ("R1, layers 5-8 dense, BF16", 4096, "bf16:r1_L5_8_k4096", "bf16_hybrids_k4096_128k:r1_L5_8_bf16_k4096",
         ("R1+L5-8", "bf16", "bf16", 4096), (85.90, 82.87, 625)),
        ("R1, layers 5-8 dense", 2048, "bf16:r1_L5_8_k2048", None, None, (86.52, None, None)),
        ("R1s2, layers 5-8 dense", 4096, "bf16:r1s2_L5_8_k4096", "bf16_hybrids_k4096_128k:r1s2_L5_8_bf16_k4096",
         None, (86.06, 81.46, None)),
        ("R1s2, layers 5-8 dense, FP8", 4096, "fp8:r1s2_L5_8_k4096", None, ("R1s2+L5-8", "fp8", "fp8", 4096),
         (None, None, 1101)),
        ("R1, all sparse", 4096, "bf16:r1_k4096", "grp_r1bf16o8:r1s42_s50_16k_o8_k4096", None, (84.04, 66.88, None)),
        ("R1s2, all sparse, FP8", 4096, "fp8:r1s2_k4096", "grp_r1s2fp8idx:r1s2s42_s50_16k_fp8kv_fp8idx_k4096",
         ("R1s2", "fp8", "fp8", 4096), (80.02, 66.19, 1914)),
        ("Grouped oracle", 4096, "bf16:oracle_gqa_8g_k4096", "base:oracle_gqa_8g_k4096", None, (86.81, 80.48, None)),
        ("Quest", 4096, "bf16:quest_page16_k4096", "base:quest_page16_k4096", None, (56.17, 54.15, None)),
        ("Sinks + window", 4096, "bf16:sink_window_k4096", "base:sink_window_k4096", None, (1.69, 0.13, None)),
    ]
    for label, k, a2, a1, tk, rep in spec:
        if a2 == D2:
            v2 = f2(mean(V2, a2))
        else:
            p = paired_vs(V2, a2, D2)
            if rep[0] is not None:
                check(f"A {label} v2", p["mean"], rep[0])
            v2 = f"{f2(p['mean'])} ({sgn(p['diff'])} [{sgn(p['lo'])}, {sgn(p['hi'])}])"
        v1 = "---"
        if a1:
            m1 = mean(V1, a1)
            check(f"A {label} v1", m1, rep[1])
            v1 = f2(m1) if a1 == D1 else f"{f2(m1)} ({sgn(m1 - mean(V1, D1))})"
        tps = "---"
        if tk:
            r = tput[tk]
            check(f"A {label} tok/s", round(r["tok_s"]), rep[2])
            tps = f"{r['tok_s']:,.0f} ({r['b']}) {r['tok_s'] / dense_tps:.2f}x"
        rows.append([label, k, v2, v1, tps])
    table("Appendix A. Qwen3-4B on long_gen_cot (160 tasks, 128K) and single-H200 decode throughput",
          ["Configuration", "k", "v2 score (delta [95% CI])", "v1 score (delta)", "tok/s (concurrency) vs dense"], rows)


# --------------------------------------------------------------------------------------------------------------
# Table 2: decode speed (Qwen3.8-27B-FP8, 4xH200, TP=4, EAGLE q=4)
# --------------------------------------------------------------------------------------------------------------
SHAPES = [("c32_64k", "32 x 64K"), ("c64_64k", "64 x 64K"), ("c32_128k", "32 x 128K")]


def decode_numbers() -> dict[str, dict]:
    out = {}
    for key, _ in SHAPES:
        d, s = load(f"decode_speed/dense_{key}.json"), load(f"decode_speed/sparse_{key}.json")
        out[key] = {"dense_ms": d["nsys_contention"]["wall_ms"], "ours_ms": s["nsys_contention"]["wall_ms"],
                    "dense_tps": d["drive"]["sgl_pure_tps_p50"], "ours_tps": s["drive"]["sgl_pure_tps_p50"]}
    return out


def table2(dec) -> None:
    report = {"c32_64k": (18.04, 10.40, 1.73, 5608, 9951, 1.77), "c64_64k": (31.53, 15.35, 2.05, 6477, 13153, 2.03),
              "c32_128k": (27.50, 11.40, 2.41, 3457, 8904, 2.58)}
    rows = []
    for key, label in SHAPES:
        x, r = dec[key], report[key]
        sp, gain = x["dense_ms"] / x["ours_ms"], x["ours_tps"] / x["dense_tps"]
        for name, got, rep in zip(("dense ms", "ours ms", "speedup", "dense tok/s", "ours tok/s", "gain"),
                                  (x["dense_ms"], x["ours_ms"], sp, round(x["dense_tps"]), round(x["ours_tps"]), gain), r):
            check(f"T2 {label} {name}", got, rep)
        rows.append([label, f2(x["dense_ms"]), f2(x["ours_ms"]), f"{sp:.2f}x", f"{x['dense_tps']:,.0f}",
                     f"{x['ours_tps']:,.0f}", f"{gain:.2f}x"])
    table("Table 2. Decode speed (Qwen3.8-27B-FP8, single replica, 4xH200, TP=4, EAGLE q=4)",
          ["Batch x context", "Dense ms", "Ours ms", "Speedup", "Dense tok/s", "Ours tok/s", "Gain"], rows)
    d64, d128 = dec["c32_64k"], dec["c32_128k"]
    check("5.2 dense step growth 64K->128K (ms)", d128["dense_ms"] - d64["dense_ms"], 9.46)
    check("5.2 ours step growth 64K->128K (ms)", d128["ours_ms"] - d64["ours_ms"], 0.99)
    emit(f"\nStep time growth from 32x64K to 32x128K: dense +{d128['dense_ms'] - d64['dense_ms']:.2f} ms, "
         f"ours +{d128['ours_ms'] - d64['ours_ms']:.2f} ms.")


# --------------------------------------------------------------------------------------------------------------
# Table 3 and Figure 1b: Terminal-Bench 2.1, 89 tasks x 5 trials per arm
# --------------------------------------------------------------------------------------------------------------
def tb_numbers():
    dense = load("terminal_bench/final_5x/dense_fp8_final_summary.json")
    sparse_raw = RES / "terminal_bench/final_5x/sparse_d128_s4_final_summary.json"
    sparse_rep = load("terminal_bench/final_5x/sparse_d128_s4_reported.json")
    rs = dense["router_stats"]
    d = {"avg5": dense["avg_at_5_pct"], "passed": sum(dense["per_task_pass_counts"].values()),
         "all5": sum(v == 5 for v in dense["per_task_pass_counts"].values()),
         "pass5": sum(v > 0 for v in dense["per_task_pass_counts"].values()),
         "timeouts": dense["exception_types"].get("AgentTimeoutError", 0),
         "task_mean_s": sum(dense["per_task_mean_duration_sec"].values()) / len(dense["per_task_mean_duration_sec"]),
         "latency_s": rs["sum_call_latency_s"] / rs["total_calls"], "tps": dense["e2e_output_tok_per_s"],
         "out_tok": rs["total_completion_tokens"], "wall_min": dense["e2e_wall_min"], "calls": rs["total_calls"],
         "calls_gt_128k": rs["ctx_buckets"]["gt_128k"],
         "curve": {int(k.rstrip("m")): v for k, v in dense["solved_by_wall_clock_min"].items()}}
    if sparse_raw.exists():  # full summary, if it becomes available
        sp = json.loads(sparse_raw.read_text())
        rs = sp["router_stats"]
        s = {"avg5": sp["avg_at_5_pct"], "passed": sum(sp["per_task_pass_counts"].values()),
             "all5": sum(v == 5 for v in sp["per_task_pass_counts"].values()),
             "pass5": sum(v > 0 for v in sp["per_task_pass_counts"].values()),
             "timeouts": sp["exception_types"].get("AgentTimeoutError", 0),
             "task_mean_s": sum(sp["per_task_mean_duration_sec"].values()) / len(sp["per_task_mean_duration_sec"]),
             "latency_s": rs["sum_call_latency_s"] / rs["total_calls"], "tps": sp["e2e_output_tok_per_s"],
             "out_tok": rs["total_completion_tokens"], "wall_min": sp["e2e_wall_min"], "calls": rs["total_calls"],
             "calls_gt_128k": rs["ctx_buckets"]["gt_128k"],
             "curve": {int(k.rstrip("m")): v for k, v in sp["solved_by_wall_clock_min"].items()}}
        s["source"] = "final_summary.json"
    else:
        r = sparse_rep
        s = {"avg5": r["avg_at_5_pct"], "passed": r["passed_trials"], "all5": r["pass_all_5_tasks"],
             "pass5": r["pass_at_5_tasks"], "timeouts": r["agent_timeouts"], "task_mean_s": r["per_task_mean_duration_mean_s"],
             "latency_s": r["mean_call_latency_s"], "tps": r["e2e_output_tok_per_s"], "out_tok": r["total_completion_tokens"],
             "wall_min": r["e2e_wall_min"], "calls": r["total_calls"], "calls_gt_128k": r["calls_gt_128k"],
             "curve": {int(k): v for k, v in r["solved_by_wall_clock_min"].items()}, "source": "reported"}
    return d, s, sparse_rep


def table3(d, s, rep) -> None:
    pv, nv = rep["paired_vs_dense"], rep["nvml_8gpu"]
    for k, dv, sv in [("avg5", 70.79, 72.13), ("all5", 38, 45), ("pass5", 82, 79), ("timeouts", 66, 50),
                      ("task_mean_s", 1620.9, 1287.3), ("latency_s", 36.60, 16.67), ("tps", 3275, 4343),
                      ("wall_min", 142.4, 127.6), ("calls", 13428, 18069), ("calls_gt_128k", 2475, 5707)]:
        tol_round = 1 if k in ("tps",) else (0.1 if k in ("wall_min", "task_mean_s") else 0)
        check(f"T3 dense {k}", round(d[k], 2) if not tol_round else round(d[k] / tol_round) * tol_round, dv)
        check(f"T3 sparse {k}", round(s[k], 2) if not tol_round else round(s[k] / tol_round) * tol_round, sv)
    check("T3 output tokens dense (M)", d["out_tok"] / 1e6, 27.98)
    check("T3 output tokens sparse (M)", s["out_tok"] / 1e6, 33.26)
    check("T3 Avg@5 difference (pp)", 100 * (s["passed"] - d["passed"]) / 445, 1.35)
    timeout_change = 100 * (s["timeouts"] - d["timeouts"]) / d["timeouts"]
    energy_change = 100 * (nv["sparse"]["energy_kwh"] - nv["dense"]["energy_kwh"]) / nv["dense"]["energy_kwh"]
    check("T3 timeouts change %", timeout_change, -24.24)
    check("T3 energy change %", energy_change, -17.14)
    check("T3 latency speedup", d["latency_s"] / s["latency_s"], 2.20)
    check("T3 throughput gain", s["tps"] / d["tps"], 1.33)
    check("T3 wall speedup", d["wall_min"] / s["wall_min"], 1.12)
    check("T3 mean task speedup", d["task_mean_s"] / s["task_mean_s"], 1.26)
    check("T3 output token increase %", 100 * (s["out_tok"] / d["out_tok"] - 1), 18.85)
    check("T3 tok/J gain", nv["sparse"]["output_tok_per_joule"] / nv["dense"]["output_tok_per_joule"], 1.43)
    rows = [
        ["Mean pass rate (Avg@5)", f"{d['avg5']:.2f}% ({d['passed']}/445)", f"{s['avg5']:.2f}% ({s['passed']}/445)",
         f"{100 * (s['passed'] - d['passed']) / 445:+.2f} pp [{pv['ci95_pp'][0]:+.2f}, {pv['ci95_pp'][1]:+.2f}]"],
        ["Tasks solved in all 5 trials (All@5)", f"{d['all5']}/89", f"{s['all5']}/89", f"{s['all5'] - d['all5']:+d} tasks"],
        ["Tasks solved in >=1 trial (Pass@5)", f"{d['pass5']}/89", f"{s['pass5']}/89", f"{s['pass5'] - d['pass5']:+d} tasks"],
        ["Agent timeouts", d["timeouts"], s["timeouts"], f"{timeout_change:+.1f}%"],
        ["Per-task time, mean", f"{d['task_mean_s']:,.1f} s", f"{s['task_mean_s']:,.1f} s",
         f"{d['task_mean_s'] / s['task_mean_s']:.2f}x (median {pv['per_task_speedup_median']:.2f}x)"],
        ["LLM-call latency, mean", f"{d['latency_s']:.2f} s", f"{s['latency_s']:.2f} s", f"{d['latency_s'] / s['latency_s']:.2f}x"],
        ["Output throughput", f"{d['tps']:,.0f} tok/s", f"{s['tps']:,.0f} tok/s", f"{s['tps'] / d['tps']:.2f}x"],
        ["Output tokens", f"{d['out_tok'] / 1e6:.2f}M", f"{s['out_tok'] / 1e6:.2f}M", f"{100 * (s['out_tok'] / d['out_tok'] - 1):+.1f}%"],
        ["Total wall-clock", f"{d['wall_min']:.1f} min", f"{s['wall_min']:.1f} min", f"{d['wall_min'] / s['wall_min']:.2f}x"],
        ["8-GPU energy (mean HBM util.)", f"{nv['dense']['energy_kwh']:.2f} kWh ({nv['dense']['mean_hbm_util_pct']}%)",
         f"{nv['sparse']['energy_kwh']:.2f} kWh ({nv['sparse']['mean_hbm_util_pct']}%)", f"{energy_change:+.1f}%"],
    ]
    table("Table 3. Terminal-Bench 2.1, 89 tasks x 5 trials per arm, 128 concurrent agents on 8xH200",
          ["", "FP8 dense", "Ours (sparse)", "Difference"], rows)
    emit(f"\nCalls: {d['calls']:,} dense vs {s['calls']:,} sparse; calls above 128K tokens: {d['calls_gt_128k']:,} vs "
         f"{s['calls_gt_128k']:,}. Per task: {pv['tasks_sparse_better']} sparse better, {pv['tasks_tied']} tied, "
         f"{pv['tasks_dense_better']} dense better.")
    if s["source"] == "reported":
        emit("Note: the sparse arm's numbers come from results/terminal_bench/final_5x/sparse_d128_s4_reported.json "
             "(its raw summary was not archived); the dense arm is recomputed from its full summary.")


# --------------------------------------------------------------------------------------------------------------
# Table 4, quantization audit, per-layer lookahead loss, DP budget check, iso-bandwidth (Figure 3)
# --------------------------------------------------------------------------------------------------------------
L128 = "val-swesmith-131072"


def m3072(suite: str, arm: str, length: str = L128) -> float:
    return 100 * load(f"indexer_ablations/{suite}/metrics_summary.json")["students"][arm]["val"][length]["m3072"]


def quant(suite: str) -> dict:
    return load(f"indexer_ablations/{suite}/quant_pareto_v2.json")["val"][L128]


def table4() -> None:
    a = {(s, r): m3072("suite_a_r_shift", f"rs_d128_s{s}_r{r}") for s in range(5) for r in (1, 2, 16)
         if (s, r) in {(0, 1), (0, 2), (0, 16), (1, 2), (2, 2), (3, 2), (4, 1), (4, 2), (4, 16)}}
    rep_a = {(0, 1): 84.92, (0, 2): 85.35, (0, 16): 86.12, (1, 2): 83.66, (2, 2): 82.81, (3, 2): 82.11,
             (4, 1): 81.08, (4, 2): 81.52, (4, 16): 82.56}
    for k, v in rep_a.items():
        check(f"T4a shift={k[0]} R={k[1]}", a[k], v)
    rows = [[s] + [f2(a[(s, r)]) if (s, r) in a else "---" for r in (1, 2, 16)] for s in range(5)]
    table("Table 4a. Lookahead (layers ahead) x query sub-heads R, 128K Mass@3072 (%), D=128, Suite A",
          ["Layers ahead", "R=1", "R=2", "R=16"], rows)

    rep_b = {16: (73.66, 69.69), 32: (79.63, 75.93), 64: (82.09, 78.34), 128: (85.52, 82.01), 256: (86.16, 82.90)}
    rows = []
    for D, (r0, r4) in rep_b.items():
        s0, s4 = m3072("suite_d_scaling", f"ds_d{D}_s0_r2"), m3072("suite_d_scaling", f"ds_d{D}_s4_r2")
        check(f"T4b D={D} s0", s0, r0)
        check(f"T4b D={D} s4", s4, r4)
        rows.append([D, f2(s0), f2(s4)])
    table("Table 4b. Key size D, 128K Mass@3072 (%), R=2, Suite D", ["D", "0 layers ahead", "4 layers ahead"], rows)

    base = m3072("suite_e_arch_and_recipe", "ab_anchor_d128_mixlse")
    check("T4c base design", base, 82.01)
    rows = []
    for label, arm, rep in [("ReLU scoring (as in DSA)", "ab_act_relu", -4.48), ("RoPE on all dimensions", "ab_d128_rope128", -3.73),
                            ("One key for all 4 groups (G=1)", "ab_shared_k_g1", -1.01), ("No RoPE (0%)", "ab_d128_rope0", -0.78),
                            ("Shared weights / 2 layers", "ab_layer_share2", -0.71), ("AdamW instead of Muon", "ab_adamw_only", -0.62)]:
        dlt = m3072("suite_e_arch_and_recipe", arm) - base
        check(f"T4c {label}", dlt, rep)
        rows.append([label, sgn(dlt)])
    table(f"Table 4c. Single-component replacements vs the Suite E base design ({base:.2f}%)", ["Replacement", "Delta (pp)"], rows)

    # Quantization audit (Appendix D): RoPE fraction -> key kurtosis and Hadamard gain
    qe = quant("suite_e_arch_and_recipe")
    rows = []
    for label, arm, rep in [("0%", "ab_d128_rope0", (-0.05, -0.05, 80.80, 80.81, 79.21, 79.20)),
                            ("50%", "ab_anchor_d128_mixlse", (0.41, -0.03, 81.64, 81.68, 80.23, 80.36)),
                            ("100%", "ab_d128_rope128", (1.91, -0.09, 77.61, 77.97, 75.05, 76.78))]:
        x = qe[arm]
        vals = (x["int4_static_p995"]["k_kurtosis"], x["int4_had_static_p995"]["k_kurtosis"],
                100 * x["int4_static_p995"]["m3072"], 100 * x["int4_had_static_p995"]["m3072"],
                100 * x["int3_static_p995"]["m3072"], 100 * x["int3_had_static_p995"]["m3072"])
        for n, v, r in zip(("kurt raw", "kurt had", "int4 raw", "int4 had", "int3 raw", "int3 had"), vals, rep):
            check(f"Quant audit RoPE {label} {n}", v, r)
        rows.append([label, f"{vals[0]:+.2f} -> {vals[1]:+.2f}", f"{vals[2]:.2f} -> {vals[3]:.2f}", f"{vals[4]:.2f} -> {vals[5]:.2f}"])
    table("Appendix D. RoPE fraction vs key excess kurtosis and Hadamard gain (128K Mass@3072, static p99.5 clipping)",
          ["RoPE %", "Kurtosis (raw -> Had)", "INT4 (raw -> Had)", "INT3 (raw -> Had)"], rows)

    qd, qf = quant("suite_d_scaling"), quant("suite_f_longctx_pose_and_qat")
    ptq, qat = qd["ds_d128_s4_r2"], qf["pf_d128_s4_qat_int4"]
    rows = []
    for label, mode, rep in [("BF16", "bf16", (82.01, 81.79)), ("Had-INT4 (p99.5)", "int4_had_static_p995", (81.68, 81.65)),
                             ("Had-INT3 (p99.5)", "int3_had_static_p995", (80.37, 81.07))]:
        p, q = 100 * ptq[mode]["m3072"], 100 * qat[mode]["m3072"]
        check(f"PTQ {label}", p, rep[0])
        check(f"QAT {label}", q, rep[1])
        rows.append([label, f2(p), f2(q)])
    table("Appendix D. INT4 QAT vs post-training quantization (D=128, 4 layers ahead)", ["Mode", "PTQ", "QAT"], rows)
    check("3.4 plain INT4 per-token (Suite E base)", 100 * qe["ab_anchor_d128_mixlse"]["int4_pertok"]["m3072"], 81.64)
    check("3.4 Hadamard-INT4 per-token (Suite E base)", 100 * qe["ab_anchor_d128_mixlse"]["int4_had_pertok"]["m3072"], 81.69)

    long2x2 = [("Bare", m3072("suite_d_scaling", "ds_d128_s4_r2"), 82.01),
               ("PoSE only", m3072("suite_f_longctx_pose_and_qat", "pf_d128_s4_pose"), 83.16),
               ("64K polish", m3072("suite_g_64k_polish", "pol_d128_s4_bare"), 83.45),
               ("PoSE + 64K polish", m3072("suite_g_64k_polish", "pol_d128_s4_pose"), 83.84)]
    for n, v, r in long2x2:
        check(f"Long-context 2x2 {n}", v, r)
    check("PoSE+64K D=256", m3072("suite_g_64k_polish", "pol_d256_s4_pose"), 84.14)
    check("PoSE+64K s0", m3072("suite_g_64k_polish", "pol_d128_s0_pose"), 86.84)
    table("Appendix D. PoSE x 64K continued training (BF16, D=128, 4 layers ahead)", ["Arm", "128K Mass@3072 (%)"],
          [[n, f2(v)] for n, v, _ in long2x2])

    dep = load("indexer_ablations/deployed_checkpoint/metrics_summary.json")["students"]["deployed_l4_d128_s4_r2_mixlse"]["val"]
    for L, r in (("val-swesmith-16384", 96.45), ("val-swesmith-65536", 92.69), (L128, 81.77)):
        check(f"Deployed checkpoint {L}", 100 * dep[L]["m3072"], r)
    emit(f"\nDeployed checkpoint Mass@3072 at 16K / 64K / 128K: " +
         " / ".join(f"{100 * dep[L]['m3072']:.2f}%" for L in ("val-swesmith-16384", "val-swesmith-65536", L128)))


def per_layer(suite: str, arm: str) -> dict[int, float]:
    rows = load(f"indexer_ablations/{suite}/per_layer_eval.json")["val"][L128][arm]
    return {r["layer_id"]: 100 * r["m3072"] for r in rows}


def lookahead_loss_and_dp() -> dict[int, float]:
    s0, s4 = per_layer("suite_d_scaling", "ds_d128_s0_r2"), per_layer("suite_d_scaling", "ds_d128_s4_r2")
    drop = {L: s0[L] - s4[L] for L in s0}
    total = sum(drop.values())
    worst = drop[27] + drop[31] + drop[35]
    for L, r in ((27, 7.53), (31, 12.34), (35, 12.44)):
        check(f"Per-layer drop L{L}", drop[L], r)
    check("Share of loss in L27/L31/L35 (%)", 100 * worst / total, 57.5)
    check("Estimated recovery, L27/31/35 at s0 (pp)", worst / len(drop), 2.02)
    check("Estimated recovery incl. L39 (pp)", (worst + drop[39]) / len(drop), 2.29)
    check("Share incl. L39 (%)", 100 * (worst + drop[39]) / total, 65.2)
    swiglu = per_layer("suite_f_longctx_pose_and_qat", "pf_d128_s4_dirswiglu512")
    rec = sum(swiglu[L] - s4[L] for L in (27, 31, 35)) / worst
    check("DirectSwiGLU-512 recovered share (%)", 100 * rec, 7.1)
    emit("\n### Figure 3a / Section 5.4. Per-layer 128K Mass@3072 drop from 0 to 4 layers ahead (D=128, Suite D)\n")
    emit(" ".join(f"L{L}:{drop[L]:.2f}" for L in sorted(drop)))
    emit(f"Mean drop {total / len(drop):.2f} pp; L27+L31+L35 = {100 * worst / total:.1f}% of the total; running them at "
         f"0 layers ahead recovers an estimated +{worst / len(drop):.2f} pp; DirectSwiGLU-512 recovers {100 * rec:.1f}% of their gap.")

    # Exact DP over per-layer budgets (sum of k fixed at 16 x 3072) vs uniform k=3072.
    rows = load("indexer_ablations/suite_d_scaling/quant_pareto_v2.json")["per_layer_bf16"][L128]["ds_d128_s4_r2"]
    budgets = [512, 1024, 2048, 3072, 4096, 6144, 8192]
    cap = len(rows) * 3072
    best = {0: 0}
    for row in rows:
        nxt: dict[int, int] = {}
        for b, v in best.items():
            for k in budgets:
                nb = b + k
                if nb <= cap:
                    u = v + round(row[f"m{k}"] * 100000)
                    if u > nxt.get(nb, -1):
                        nxt[nb] = u
        best = nxt
    opt = max(best.values())
    uniform = sum(round(r["m3072"] * 100000) for r in rows)
    check("DP non-uniform k gain (pp)", (opt - uniform) / 100000 / len(rows) * 100, 0.00)
    emit(f"Exact DP over per-layer k in {budgets} with mean k=3072: best = {opt:,} vs uniform = {uniform:,} "
         f"(gain {(opt - uniform) / 1000 / len(rows):+.2f} pp).")
    return drop


def iso_bandwidth():
    qd, qe = quant("suite_d_scaling"), quant("suite_e_arch_and_recipe")
    had = [(qd[f"ds_d{D}_s4_r2"]["int4_had_static_p995"]["bytes_per_tok"], 100 * qd[f"ds_d{D}_s4_r2"]["int4_had_static_p995"]["m3072"])
           for D in (16, 32, 64, 128, 256)]
    fp8 = [(qd[f"ds_d{D}_s4_r2"]["fp8_k"]["bytes_per_tok"], 100 * qd[f"ds_d{D}_s4_r2"]["fp8_k"]["m3072"]) for D in (16, 32, 64, 128, 256)]
    g1 = qe["ab_shared_k_g1"]
    shared = [(g1["int4_had_static_p995"]["bytes_per_tok"], 100 * g1["int4_had_static_p995"]["m3072"]),
              (g1["fp8_k"]["bytes_per_tok"], 100 * g1["fp8_k"]["m3072"])]
    check("Iso-BW 16 B shared D=128 Had-INT4", shared[0][1], 80.46)
    check("Iso-BW 16 B D=32 Had-INT4", had[1][1], 75.41)
    check("Iso-BW 16 B gain", shared[0][1] - had[1][1], 5.04)
    check("Iso-BW 32 B shared D=128 FP8", shared[1][1], 80.96)
    check("Iso-BW 32 B D=64 Had-INT4", had[2][1], 77.93)
    check("Iso-BW 32 B gain", shared[1][1] - had[2][1], 3.03)
    emit("\n### Figure 3b. Iso-bandwidth Pareto (128K Mass@3072 %, 4 layers ahead)\n")
    emit("Per-group key, Had-INT4: " + ", ".join(f"{b:.0f} B: {m:.2f}" for b, m in had))
    emit("Per-group key, FP8:      " + ", ".join(f"{b:.0f} B: {m:.2f}" for b, m in fp8))
    emit("Shared key (G=1, D=128): " + ", ".join(f"{b:.0f} B: {m:.2f}" for b, m in shared))
    return had, fp8, shared


# --------------------------------------------------------------------------------------------------------------
# Appendix: earlier Terminal-Bench runs
# --------------------------------------------------------------------------------------------------------------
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
                    ("11-28 sparse-dense CI hi", d2[2], 7.87)]:
        check(f"TB history {n}", g, r)
    r26, rs, r27 = (rep["2026-11-26_dense_vs_sparse_k2048_c64"], rep["2026-11-26_sink_window_2048_only"],
                    rep["2026-11-27_bf16_dense_vs_sparse_k1024_c40"])
    rows = [
        ["11-26", "dense / sparse, k=2048", 64, f"{r26['dense_pass_pct']:.2f}% / {r26['sparse_pass_pct']:.2f}%",
         f"{r26['dense_timeouts']} / {r26['sparse_timeouts']}", "reported"],
        ["11-26", "sink + window 2048 only", "---", f"{rs['pass_pct']:.2f}% ({rs['solved_tasks']}/89)", "---", "reported"],
        ["11-27", "BF16 dense / sparse, k=1024", 40, f"{r27['dense_pass_pct']:.2f}% / {r27['sparse_pass_pct']:.2f}%",
         f"{r27['dense_timeouts']} / {r27['sparse_timeouts']}", "reported"],
        ["11-28", "sparse L-4, BF16 / FP8 weights", 32, f"{bf16['avg_at_5_pct']:.2f}% / {fp8['avg_at_5_pct']:.2f}%",
         f"{to(bf16)} / {to(fp8)}", f"FP8 {d1[0]:+.2f} [{d1[1]:+.2f}, {d1[2]:+.2f}]"],
        ["11-28", "FP8 dense / FP8 sparse L-4", 40, f"{dn['avg_at_5_pct']:.2f}% / {sp['avg_at_5_pct']:.2f}%",
         f"{to(dn)} / {to(sp)}", f"sparse {d2[0]:+.2f} [{d2[1]:+.2f}, {d2[2]:+.2f}]"],
    ]
    table("Appendix F. Earlier Terminal-Bench 2.1 runs (89 tasks x 2 trials)",
          ["Date", "Arms", "Concurrency", "Pass rate", "Timeouts", "Paired difference [95% CI]"], rows)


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
    a.bar([x + 0.18 for x in xs], [dec[k]["ours_ms"] for k, _ in SHAPES], 0.36, color=ours_c, label="Sparse INT4 + 4-layer overlap (ours)")
    for x, (k, _) in zip(xs, SHAPES):
        a.text(x, dec[k]["dense_ms"] + 0.8, f"{dec[k]['dense_ms'] / dec[k]['ours_ms']:.2f}x", ha="center", fontsize=9, weight="bold")
    a.set_xticks(list(xs), [lbl for _, lbl in SHAPES])
    a.set_ylabel("ms per decode step")
    a.set_title("(a) Decode step latency")
    a.set_ylim(0, 44)
    a.legend(fontsize=8, frameon=False, loc="upper left")
    for arm, c, ls, lbl in ((d, dense_c, "--", "FP8 dense"), (s, ours_c, "-", "Ours")):
        pts = sorted((t, v) for t, v in arm["curve"].items() if t <= arm["wall_min"])
        b.plot([0] + [t for t, _ in pts] + [arm["wall_min"]], [0] + [v for _, v in pts] + [arm["avg5"]], ls, color=c,
               marker="o", ms=3, label=lbl)
    b.legend(fontsize=8, frameon=False, loc="lower right")
    b.set_xlabel("Minutes since launch")
    b.set_ylabel("Trials solved (% of 445)")
    b.set_title("(b) Terminal-Bench 2.1 progress")
    b.set_xlim(0, 150)
    b.set_ylim(0, 90)
    fig.tight_layout()
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / "figure1_decode_and_terminal_bench.png", dpi=160)
    plt.close(fig)

    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.6))
    layers = sorted(drop)
    a.bar([str(L) for L in layers], [drop[L] for L in layers],
          color=[dense_c if L in (27, 31, 35) else ours_c for L in layers])
    a.set_xlabel("Full-attention layer")
    a.set_ylabel("128K Mass@3072 drop (pp)")
    a.set_title("(a) Per-layer loss from 4-layer lookahead")
    a.tick_params(axis="x", labelsize=7)
    b.plot(*zip(*had), "-o", color=ours_c, label="Per-group key, Had-INT4")
    b.plot(*zip(*fp8), "--^", color="gray", label="Per-group key, FP8")
    b.plot(*zip(*shared), "D", color=dense_c, label="Shared key (G=1, D=128)")
    b.set_xscale("log", base=2)
    b.set_xlabel("Indexer key bytes / token / group")
    b.set_ylabel("128K Mass@3072 (%)")
    b.set_title("(b) Iso-bandwidth Pareto")
    b.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "figure3_ablations.png", dpi=160)
    plt.close(fig)
    emit(f"\nFigures written to {OUT.relative_to(ROOT)}/figure1_decode_and_terminal_bench.png and figure3_ablations.png")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--strict", action="store_true", help="exit with status 1 if any number differs from the report")
    args = ap.parse_args()

    emit("# Tables and figures recomputed from results/")
    table1_and_appendix_a(load_long_gen_cot())
    dec = decode_numbers()
    table2(dec)
    d, s, rep = tb_numbers()
    table3(d, s, rep)
    table4()
    drop = lookahead_loss_and_dp()
    had, fp8, shared = iso_bandwidth()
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
