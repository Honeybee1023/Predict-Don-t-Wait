#!/usr/bin/env python3
"""Pre-pull and pre-unpack all 89 Terminal-Bench 2.1 container images onto local NVMe.

Ensures zero Docker pull or `.sif -> sandbox` unpack latency occurs inside any timed
8xH200 Terminal-Bench 2.1 x5 run.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import glob
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import time
import tomllib


def image_to_safe_name(docker_image: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]", "_", docker_image)


def prep_one(task_toml_path: str, cache_dir: Path, unpack: bool = False) -> dict:
    t0 = time.time()
    d = tomllib.load(open(task_toml_path, "rb"))
    task_id = Path(task_toml_path).parent.name
    docker_image = d["environment"]["docker_image"]
    safe = image_to_safe_name(docker_image)
    sif_path = cache_dir / f"{safe}.sif"
    unpacked_dir = cache_dir / "unpacked" / safe

    env = os.environ.copy()
    env.setdefault("APPTAINER_CACHEDIR", "/tmp/pdw/apptainer-cache")
    env.setdefault("APPTAINER_TMPDIR", "/tmp/pdw/apptainer-tmp")
    env.setdefault("TMPDIR", "/tmp/pdw/tmp")

    if not sif_path.exists():
        tmp_sif = cache_dir / f"{safe}.sif.tmp.{os.getpid()}.{task_id}"
        if tmp_sif.exists():
            tmp_sif.unlink()
        uri = docker_image if docker_image.startswith("docker://") else f"docker://{docker_image}"
        for attempt in range(3):
            rc = subprocess.run(
                ["apptainer", "pull", str(tmp_sif), uri],
                env=env,
                capture_output=True,
                text=True,
                timeout=900,
            )
            if rc.returncode == 0 and tmp_sif.exists():
                tmp_sif.rename(sif_path)
                break
            time.sleep(5 * (attempt + 1))
        else:
            raise RuntimeError(f"Failed pulling {docker_image}: {rc.stderr[-800:]}")

    if unpack and not (unpacked_dir / "bin").exists() and not (unpacked_dir / "usr").exists():
        (cache_dir / "unpacked").mkdir(parents=True, exist_ok=True)
        tmp_dir = cache_dir / "unpacked" / f"{safe}.tmp.{os.getpid()}.{task_id}"
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)
        subprocess.run(
            ["apptainer", "--silent", "build", "--sandbox", str(tmp_dir), str(sif_path)],
            env=env,
            check=True,
            timeout=900,
        )
        subprocess.run(["chmod", "-R", "u+rwX", str(tmp_dir)], capture_output=True, timeout=300)
        tmp_dir.rename(unpacked_dir)

    return {
        "task_id": task_id,
        "docker_image": docker_image,
        "sif": str(sif_path),
        "unpacked": str(unpacked_dir) if unpack else None,
        "sec": round(time.time() - t0, 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tb-repo", default="/tmp/pdw/terminal-bench-2.1")
    ap.add_argument("--cache-dir", default="/tmp/pdw/tb21-sif")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--unpack", action="store_true", help="Also unpack .sif into sandbox dirs (not needed with --overlay)")
    ap.add_argument("--out-json", default="/tmp/pdw/tb21-sif/prepull_manifest.json")
    args = ap.parse_args()

    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    for d in ("/tmp/pdw/apptainer-cache", "/tmp/pdw/apptainer-tmp", "/tmp/pdw/tmp"):
        Path(d).mkdir(parents=True, exist_ok=True)

    tomls = sorted(glob.glob(f"{args.tb_repo}/tasks/*/task.toml"))
    print(f"[prepull_tb21] Pre-pulling {len(tomls)} .sif images (unpack={args.unpack}) with {args.workers} workers...", flush=True)
    t0 = time.time()
    done = []
    errors = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(prep_one, p, cache_dir, args.unpack): p for p in tomls}
        for i, fut in enumerate(concurrent.futures.as_completed(futs), 1):
            p = futs[fut]
            tid = Path(p).parent.name
            try:
                res = fut.result()
                done.append(res)
                if i % 10 == 0 or i == len(tomls):
                    print(f"[prepull_tb21] {i}/{len(tomls)} ready (latest={tid} in {res['sec']}s)", flush=True)
            except Exception as e:
                errors[tid] = str(e)
                print(f"[prepull_tb21] ERROR on {tid}: {e}", flush=True)

    summary = {
        "total": len(tomls),
        "ready": len(done),
        "errors": errors,
        "elapsed_s": round(time.time() - t0, 2),
        "items": sorted(done, key=lambda x: x["task_id"]),
    }
    Path(args.out_json).write_text(json.dumps(summary, indent=2) + "\n")
    print(f"[prepull_tb21] Completed {len(done)}/{len(tomls)} in {summary['elapsed_s']}s (errors={len(errors)})", flush=True)
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
