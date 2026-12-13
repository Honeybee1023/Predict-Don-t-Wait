"""One persistent copy of compressed source shards, outside the training loop."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil
import time

from .source import bind_config, digest, file_hash, write_json


def mirror(catalog, output, workers=8, reserve_bytes=100 * 2**30, max_files=None):
    from huggingface_hub import hf_hub_download
    catalog, output = Path(catalog), Path(output)
    manifest = json.loads(catalog.read_text())
    if workers < 1 or reserve_bytes < 0 or (max_files is not None and max_files < 1):
        raise ValueError("Invalid concurrency or reserve")
    bind_config(output, dict(operation="compressed-mirror", source=manifest))
    receipts = output / "receipts"
    receipts.mkdir(exist_ok=True)

    def receipt_for(item):
        return receipts / (digest(item["path"])[:24] + ".json")

    def complete(item):
        path, receipt = output / item["path"], receipt_for(item)
        if not path.is_file() or not receipt.is_file():
            return False
        saved = json.loads(receipt.read_text())
        stat = path.stat()
        return (stat.st_size == item["bytes"] == saved["bytes"]
                and stat.st_mtime_ns == saved["mtime_ns"]
                and saved["sha256"] == item["sha256"])

    pending = [item for item in manifest["files"] if not complete(item)]
    # Conservative: existing incomplete files count again. Quotas must also be checked at deployment.
    required = sum(item["bytes"] for item in pending)
    if shutil.disk_usage(output).free < required + reserve_bytes:
        raise ValueError(f"Insufficient disk space: need {required} bytes plus {reserve_bytes} reserve")
    started = time.monotonic()
    # A bounded first pass measures transfer cost without committing to a long-running mirror job.
    import random
    random.Random(17).shuffle(pending)
    progress = dict(total_files=len(manifest["files"]), completed_files=len(manifest["files"]) - len(pending),
                    downloaded_bytes=0, pending_bytes_at_start=required, status="running")
    if max_files is not None:
        pending = pending[:max_files]
    write_json(output / "progress.json", progress)

    def download(item):
        for attempt in range(4):
            try:
                path = Path(hf_hub_download(manifest["repo"], item["path"], revision=manifest["revision"],
                                           repo_type="dataset", local_dir=output, force_download=(attempt > 0)))
                if path.stat().st_size != item["bytes"] or file_hash(path) != item["sha256"]:
                    raise ValueError(f"Source checksum mismatch: {item['path']}")
                write_json(receipt_for(item), dict(bytes=item["bytes"], sha256=item["sha256"],
                                                  mtime_ns=path.stat().st_mtime_ns))
                return item["bytes"]
            except Exception:
                if attempt == 3:
                    raise
                time.sleep(2 ** attempt)

    executor = ThreadPoolExecutor(max_workers=workers)
    try:
        # Bound the queued work so a failing source does not leave thousands of requests queued.
        for start in range(0, len(pending), workers * 4):
            for size in executor.map(download, pending[start:start + workers * 4]):
                progress["completed_files"] += 1
                progress["downloaded_bytes"] += size
            progress["elapsed_seconds"] = time.monotonic() - started
            write_json(output / "progress.json", progress)
            print(json.dumps(progress), flush=True)
    except BaseException as error:
        progress.update(status="failed", error_type=type(error).__name__)
        write_json(output / "progress.json", progress)
        raise
    finally:
        executor.shutdown(wait=True, cancel_futures=True)
    complete_all = progress["completed_files"] == progress["total_files"]
    progress.update(status="complete" if complete_all else "partial", elapsed_seconds=time.monotonic() - started)
    write_json(output / "progress.json", progress)
    if complete_all:
        write_json(output / "manifest.json", manifest)
    return progress
