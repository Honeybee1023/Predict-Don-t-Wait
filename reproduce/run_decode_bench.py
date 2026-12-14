"""Decode-cycle latency table: dense FP8 vs ours on one 4xH200 replica (TP=4), three batch x context points.

Runs scripts/bench_p3_overlap_nsys.py once per arm and shape with exactly the environment recorded in the
paper's receipts (results/decode_speed/*.json, field "extra_env"), then prints the decode-cycle comparison.

The archived sparse runs set SGLANG_SPARSE_K=3072, which the runtime does not read; it falls back to its default
k=4096 (see the report's evaluation protocol). Rerunning with the recorded environment therefore reproduces the
archived k=4096 runs. Pass --sparse-k 3072 to run at the k used in the Terminal-Bench evaluation instead.

    python reproduce/run_decode_bench.py --model /tmp/pdw/models/qwen3.8-27b-fp8-block128 \
        --ckpt /tmp/pdw/checkpoints/l4_d128_polished_45M_64k.pt --gpus 0,1,2,3

Step time is the steady-state wall time per decode step from an Nsight Systems trace (CUDA-graph node
tracing); throughput is SGLang's reported decode tokens/s. Each arm takes roughly 10-20 minutes.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SHAPES = [("c32_64k", 32, 65536), ("c64_64k", 64, 65536), ("c32_128k", 32, 131072)]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="/tmp/pdw/models/qwen3.8-27b-fp8-block128", help="block-128 FP8 checkpoint")
    ap.add_argument("--ckpt", default="/tmp/pdw/checkpoints/l4_d128_polished_45M_64k.pt", help="indexer checkpoint")
    ap.add_argument("--gpus", default="0,1,2,3")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "outputs" / "decode_speed")
    ap.add_argument("--arms", default="dense,sparse", help="comma-separated subset of dense,sparse")
    ap.add_argument("--sparse-k", type=int, default=None,
                    help="set SGLANG_QWEN38_SPARSE_K explicitly (default: recorded environment, i.e. k=4096)")
    ap.add_argument("--shapes", default=",".join(s for s, _, _ in SHAPES), help="subset of " + ",".join(s for s, _, _ in SHAPES))
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    want_arms = set(args.arms.split(","))
    want_shapes = set(args.shapes.split(","))
    for shape, conc, ctx in SHAPES:
        if shape not in want_shapes:
            continue
        for arm in ("dense", "sparse"):
            if arm not in want_arms:
                continue
            receipt = json.loads((ROOT / "results" / "decode_speed" / f"{arm}_{shape}.json").read_text())
            env = dict(receipt["extra_env"])
            env.pop("SGLANG_QWEN38_SPARSE_CKPT", None)
            cmd = [sys.executable, str(ROOT / "scripts" / "bench_p3_overlap_nsys.py"),
                   "--arm-name", f"{arm}_{shape}", "--preset", "none", "--enable-fastpath", "--disable-fi-ar",
                   "--gpus", args.gpus, "--conc", str(conc), "--ctx-len", str(ctx),
                   "--model-path", args.model, "--out-dir", str(args.out_dir)]
            if arm == "sparse":
                cmd += ["--sparse-ckpt", args.ckpt]
                if args.sparse_k is not None:
                    env["SGLANG_QWEN38_SPARSE_K"] = str(args.sparse_k)
            for k, v in sorted(env.items()):
                cmd += ["--env", f"{k}={v}"]
            print("[run]", arm, shape, flush=True)
            subprocess.run(cmd, check=True, cwd=ROOT)

    print("\n| Batch x context | Dense ms | Ours ms | Speedup | Dense tok/s | Ours tok/s | Paper speedup |")
    print("|---|---|---|---|---|---|---|")
    for shape, conc, ctx in SHAPES:
        got = {}
        for arm in ("dense", "sparse"):
            f = args.out_dir / f"contention_{arm}_{shape}.json"
            if f.exists():
                d = json.loads(f.read_text())
                got[arm] = (d["nsys_contention"]["wall_ms"], d["drive"]["sgl_pure_tps_p50"])
        paper = {a: json.loads((ROOT / "results" / "decode_speed" / f"{a}_{shape}.json").read_text())["nsys_contention"]["wall_ms"]
                 for a in ("dense", "sparse")}
        if len(got) == 2:
            print(f"| {conc} x {ctx // 1024}K | {got['dense'][0]:.2f} | {got['sparse'][0]:.2f} | "
                  f"{got['dense'][0] / got['sparse'][0]:.2f}x | {got['dense'][1]:,.0f} | {got['sparse'][1]:,.0f} | "
                  f"{paper['dense'] / paper['sparse']:.2f}x |")
    return 0


if __name__ == "__main__":
    sys.exit(main())
