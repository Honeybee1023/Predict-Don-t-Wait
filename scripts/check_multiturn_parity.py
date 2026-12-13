"""Record/replay fixed Qwen cached-prefix conversations and gate each request.

Record the native server with --output. Replay another server with --reference,
--output, --max-dnll and --min-top1. Candidate arms append the reference
assistant turns, including the T2 warmup, so scored prompt IDs stay paired.
"""

import argparse
import asyncio
import hashlib
import json
import math
import subprocess
from pathlib import Path
from struct import pack

T1 = [48, 96, 128, 64, 256, 80, 112, 320]
T2 = [64, 96, 120, 48, 192, 96]


def compare(reference, candidate, max_dnll, min_top1, require_greedy=False):
    failures = []
    if require_greedy and reference["warm_ids"] != candidate["warm_ids"]:
        failures.append("T2 warmup")
    rows = []
    for key, count in (("T1", len(T1)), ("T2", len(T2)), ("T3", 8)):
        if len(reference[key]) != count or len(candidate[key]) != count:
            raise ValueError(f"{key}: expected {count} requests")
        for i, (r, c) in enumerate(zip(reference[key], candidate[key])):
            n = (T1[i] if key == "T1" else T2[i] if key == "T2" else 80) - 1
            if (
                r["prompt_sha256"] != c["prompt_sha256"]
                or r["scored_ids"] != c["scored_ids"]
                or any(
                    len(x[field]) != n
                    for x in (r, c)
                    for field in ("scored_ids", "lps", "top1")
                )
            ):
                raise ValueError(f"{key}.{i}: unpaired prompt, token IDs or count")
            diff = [a - b for a, b in zip(r["lps"], c["lps"])]
            if not all(math.isfinite(x) for x in diff):
                raise ValueError(f"{key}.{i}: nonfinite logprob difference")
            dnll = sum(diff) / n
            equal = sum(a == b for a, b in zip(r["top1"], c["top1"]))
            row = dict(
                case=key,
                turn=i,
                n=n,
                dnll=dnll,
                max_dlp=max(map(abs, diff)),
                equal=equal,
                top1=equal / n,
                cached=c["cached"],
                ref_cached=r["cached"],
                greedy_exact=(r["out_ids"] == c["out_ids"]) if require_greedy else None,
            )
            if (
                abs(dnll) >= max_dnll
                or equal / n < min_top1
                or c["cached"] != r["cached"]
                or row["greedy_exact"] is False
            ):
                failures.append(f"{key}.{i}")
            rows.append(row)
    return rows, failures


async def replay(args, ref):
    import aiohttp

    if args.inputs:
        cases = json.loads(args.inputs.read_text())["documents"]
        doc, other = (case["input_ids"] for case in cases)
    else:
        from transformers import AutoTokenizer
        from eval_longctx_bench import build_benchmark_cases

        tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
        cases = build_benchmark_cases(args.corpus, tokenizer, [16384], 8, 2, 2)[
            "ppl_cases"
        ][16384]
        doc, other = cases[7]["input_ids"], cases[6]["input_ids"]
    if len(doc) != 16384 or len(other) != 16384:
        raise ValueError("T2 needs two complete 16K documents")
    results = {"T1": [], "T2": [], "T3": []}
    transcript = results if ref is None else ref
    async with aiohttp.ClientSession(
        timeout=aiohttp.ClientTimeout(total=180)
    ) as session:

        async def request(ids, budget, suffix=0):
            payload = dict(
                input_ids=ids,
                sampling_params=dict(max_new_tokens=budget, temperature=0),
            )
            if suffix:
                payload.update(
                    return_logprob=True,
                    logprob_start_len=len(ids) - suffix,
                    top_logprobs_num=1,
                )
            async with session.post(args.url + "/generate", json=payload) as resp:
                resp.raise_for_status()
                obj = await resp.json()
            mi = obj["meta_info"]
            if not suffix:
                return obj["output_ids"]
            pairs = mi["input_token_logprobs"][1:]
            tops = mi["input_top_logprobs"][1:]
            scored = [p[1] for p in pairs]
            if scored != ids[-suffix + 1 :] or len(tops) != len(scored):
                raise ValueError("server returned logprobs for unexpected positions")
            return dict(
                prompt_sha256=hashlib.sha256(pack(f"<{len(ids)}I", *ids)).hexdigest(),
                cached=mi["cached_tokens"],
                scored_ids=scored,
                lps=[p[0] for p in pairs],
                top1=[p[0][1] for p in tops],
                out_ids=obj["output_ids"],
            )

        async def flush():
            async with session.post(args.url + "/flush_cache") as resp:
                resp.raise_for_status()

        for key, deltas, cursor in (("T1", T1, 4096), ("T2", T2, 1000)):
            await flush()
            hist = doc[:4096]
            if key == "T2":
                hist = doc + other
                results["warm_ids"] = await request(hist, 32)
                hist += transcript["warm_ids"]
            for i, length in enumerate(deltas):
                hist += doc[cursor : cursor + length]
                cursor += length
                row = await request(hist, 64, length)
                if key == "T1" and i == 0:
                    if row["cached"] != 0:
                        raise ValueError("T1 cold prefill unexpectedly hit the cache")
                elif row["cached"] < (4096 if key == "T1" else 32768):
                    raise ValueError(f"{key}.{i}: expected a cached prefix")
                results[key].append(row)
                hist += transcript[key][i]["out_ids"]
        await flush()
        shared = doc[:16000]
        await request(shared, 4)
        results["T3"] = await asyncio.gather(
            *(request(shared + other[i * 100 : i * 100 + 80], 64, 80) for i in range(8))
        )
        if any(x["cached"] != 16000 for x in results["T3"]):
            raise ValueError("T3 requires eight hits on the shared 16000-token prefix")
    return results


def passing_receipt(receipt, head):
    if (not isinstance(receipt, dict) or receipt.get("receipt_type") != "check_multiturn_parity/v1"
            or receipt.get("git_sha") != head or receipt.get("passed") is not True
            or receipt.get("greedy_exact") is not True or receipt.get("failures") != []):
        return False
    expected = [(case, i) for case, count in (("T1", len(T1)), ("T2", len(T2)), ("T3", 8))
                for i in range(count)]
    rows = receipt.get("rows")
    return (isinstance(rows, list) and len(rows) == len(expected)
            and all(isinstance(row, dict) and (row.get("case"), row.get("turn")) == key
                    and row.get("greedy_exact") is True for row, key in zip(rows, expected)))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--url", required=True)
    p.add_argument("--model", help="tokenizer used to rebuild the two corpus inputs")
    p.add_argument("--corpus", type=Path)
    p.add_argument("--inputs", type=Path, help="saved two-document selection.json")
    p.add_argument(
        "--short-extend-log",
        type=Path,
        help="require Path A and Path B replay markers from this server launch",
    )
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--reference", type=Path)
    p.add_argument("--max-dnll", type=float, default=0.002)
    p.add_argument("--min-top1", type=float, default=0.998)
    p.add_argument("--require-greedy", action="store_true",
                   help="also require exact generated IDs on every turn and the T2 warmup")
    args = p.parse_args()
    if args.reference and args.reference.resolve() == args.output.resolve():
        p.error("choose a separate output file for the candidate")
    if not (0.0 < args.max_dnll < math.inf and 0.0 < args.min_top1 <= 1.0):
        p.error("thresholds must be finite and positive, with min-top1 at most 1")
    if args.inputs:
        if args.model or args.corpus:
            p.error("use either --inputs or the --model and --corpus pair")
    elif not (args.model and args.corpus):
        p.error("supply --inputs or both --model and --corpus")
    ref = json.loads(args.reference.read_text()) if args.reference else None
    if args.reference:
        compare(ref, ref, args.max_dnll, args.min_top1)
    # Bind candidate evidence to the checker checkout used for this replay.
    git = subprocess.run(["git", "-C", str(Path(__file__).resolve().parents[1]), "rev-parse", "HEAD"],
                         text=True, capture_output=True) if ref is not None else None
    result = asyncio.run(replay(args, ref))
    rows, failures = compare(
        result if ref is None else ref, result, args.max_dnll, args.min_top1,
        args.require_greedy,
    )
    if args.short_extend_log:
        log = args.short_extend_log.read_text()
        for path in ("Path A", "Path B"):
            if f"[gdn_short_extend] {path} upstream graph replay" not in log:
                failures.append(f"missing {path} replay")
    greedy_checked = ref is not None and args.require_greedy
    greedy_exact = greedy_checked and ref["warm_ids"] == result["warm_ids"] and all(row["greedy_exact"] for row in rows)
    passed = ref is not None and not failures
    result.update(rows=rows, failures=failures, receipt_type="check_multiturn_parity/v1",
                  git_sha=git.stdout.strip() if git and git.returncode == 0 else None,
                  passed=passed, greedy_exact=greedy_exact)
    args.output.write_text(json.dumps(result, allow_nan=False) + "\n")
    for row in rows:
        print(
            "{case}.{turn}: dNLL={dnll:+.6f} top1={equal}/{n} max|dlp|={max_dlp:.5f} "
            "cached={cached}/{ref_cached}".format(**row)
        )
    if failures:
        raise SystemExit("Failed: " + ", ".join(failures))


if __name__ == "__main__":
    main()
