"""Full-job accounting from Harbor timestamps, driver segments and router completions."""

from collections import Counter
from datetime import datetime
import json


def read_call_ledger(run_dir, *, live=False):
    path = run_dir / "router_calls.jsonl"
    if not path.exists():
        return None
    segment_file = run_dir / "driver_segments.json"
    recorded = json.loads(segment_file.read_text()) if segment_file.exists() else []
    starts = {}
    for entry in recorded:
        starts.setdefault(entry["ledger_offset"], []).append(entry)
    segments = []
    counts = Counter()
    buckets = Counter()
    intervals = []
    successes = 0
    with path.open("rb") as stream:
        # A new job can reuse an output directory. Its first offset excludes old calls.
        stream.seek(recorded[0]["ledger_offset"] if recorded else 0)
        while True:
            offset = stream.tell()
            # Multiple segments can share an offset when one launched zero requests.
            if offset in starts:
                for driver in starts[offset]:
                    segments.append({"start": None, "end": None, "driver": driver})
                successes = 0
            line = stream.readline()
            if not line:
                break
            try:
                row = json.loads(line)
            except ValueError:
                if live and not line.endswith(b"\n") and not stream.peek(1):
                    break
                raise
            idx = row["call_idx"]
            ok = row["status"] == 200
            # Error rows use successes + errors, while 200 rows number only successes.
            reset = idx == 1 and (successes > 0 or not ok)
            if not segments or (offset not in starts and reset and segments[-1]["start"] is not None):
                segments.append({"start": None, "end": None, "driver": None})
                successes = 0
            seg = segments[-1]
            a, b = row["t_start"], row["t_end"]
            seg["start"] = min(seg["start"], a) if seg["start"] is not None else a
            seg["end"] = max(seg["end"], b) if seg["end"] is not None else b
            intervals.append((a, b))
            counts["attempted_calls"] += 1
            if not ok:
                counts["error_calls"] += 1
                if row.get("error_category") in {"prompt_overflow_400", "unclamped_budget_400", "backend_5xx"}:
                    counts[row["error_category"] + "_calls"] += 1
                continue
            successes += 1
            counts["total_calls"] += 1
            for key in ("prompt_tokens", "cached_tokens", "completion_tokens"):
                counts["total_" + key] += row[key]
            counts["length_truncated_calls"] += row.get("finish_reason") == "length"
            n = row["prompt_tokens"]
            bucket = next((label for limit, label in (
                (16384, "le_16k"), (32768, "16k_32k"), (65536, "32k_64k"), (131072, "64k_128k")
            ) if n <= limit), "gt_128k")
            buckets[bucket] += 1
    if not segments:
        return None
    busy = 0.0
    end = float("-inf")
    for a, b in sorted(intervals):
        busy += max(0.0, b - max(a, end))
        end = max(end, b)
    observed = [s for s in segments if s["start"] is not None]
    span = sum(s["end"] - s["start"] for s in observed)
    stats = {key: counts[key] for key in (
        "attempted_calls", "total_calls", "error_calls", "prompt_overflow_400_calls",
        "unclamped_budget_400_calls", "backend_5xx_calls", "length_truncated_calls",
        "total_prompt_tokens", "total_cached_tokens", "total_completion_tokens",
    )}
    stats.update(
        first_call_at=min((s["start"] for s in observed), default=None), last_call_done_at=end if observed else None,
        ctx_buckets=dict(buckets), active_span_s=round(span, 3), llm_busy_wall_s=round(busy, 3),
        effective_output_tok_s_over_busy=round(counts["total_completion_tokens"] / busy, 2) if busy else 0,
        effective_output_tok_s_over_span=round(counts["total_completion_tokens"] / span, 2) if span else 0,
        prefix_cache_hit_rate=round(counts["total_cached_tokens"] / max(1, counts["total_prompt_tokens"]), 4),
    )
    return {"segments": segments, "router_stats": stats}


def job_accounting(summary, harbor, ledger, telemetry):
    """Recompute from immutable inputs. Historical interrupted walls are lower bounds."""
    snapshot = summary.get("last_segment_router_stats", summary.get("router_stats", {}))
    last = summary.get("last_segment_wall_s", summary.get("e2e_wall_s"))
    segments = (ledger or {}).get("segments", [])
    resumed = len(segments) > 1
    stats = dict(snapshot)
    if ledger:
        stats = dict(ledger["router_stats"]) if resumed else {**ledger["router_stats"], **stats}
    active = elapsed = last
    estimated = False
    if resumed:
        sampled_walls = []
        for row in telemetry:
            minutes = row.get("elapsed_min")
            if minutes is None:
                continue
            wall = 60 * minutes
            if not sampled_walls or wall < sampled_walls[-1]:
                sampled_walls.append(wall)
            else:
                sampled_walls[-1] = wall
        active = 0.0
        for i, seg in enumerate(segments):
            driver = seg["driver"] or {}
            if i == len(segments) - 1 and last is not None:
                wall = last
            elif driver.get("end") is not None:
                wall = driver["end"] - driver["start"]
            else:
                wall = (seg["end"] - driver.get("start", seg["start"])) if seg["end"] is not None else 0.0
                if len(sampled_walls) == len(segments):
                    wall = max(wall, sampled_walls[i])
                estimated = True
            active += wall
        if last is None:
            last = wall
    if harbor.get("started_at") and harbor.get("finished_at"):
        start, end = (datetime.fromisoformat(harbor[k].replace("Z", "+00:00"))
                      for k in ("started_at", "finished_at"))
        elapsed = (end - start).total_seconds()
    elif resumed:
        starts = [(s["driver"] or {}).get("start", s["start"]) for s in segments]
        ends = [(s["driver"] or {}).get("end", s["end"]) for s in segments]
        bounds = [t for t in starts + ends if t is not None]
        elapsed = max(active, max(bounds) - min(bounds)) if bounds else active
        estimated = True
    fields = dict(
        job_elapsed_s=round(elapsed, 3) if elapsed is not None else None,
        active_segment_wall_s=round(active, 3) if active is not None else None,
        last_segment_wall_s=last, segment_wall_estimated=estimated,
        ledger_segments=len(segments), router_stats=stats,
    )
    if resumed:
        fields.update(last_segment_router_stats=snapshot, e2e_wall_s=fields["job_elapsed_s"],
                      e2e_wall_min=round(elapsed / 60, 2),
                      e2e_output_tok_per_s=round(stats["total_completion_tokens"] / max(1e-6, elapsed), 2))
    return fields
