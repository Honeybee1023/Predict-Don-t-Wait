"""Select documents from a pinned HF JSONL mixture without prefix/shard bias."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import multiprocessing
import hashlib
import io
import json
from pathlib import Path
import tempfile

DATASET = "allenai/dolma3_longmino_mix-50B-1025"
REVISION = "8c0b3b265f95514c0f1b643c95da518e261a32a7"


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":")).encode()).hexdigest()


def file_hash(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temp.replace(path)


def bind_config(root, config):
    """A directory cannot silently be reused with a different data recipe."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    path = root / "config.json"
    if path.exists() and json.loads(path.read_text()) != config:
        raise ValueError(f"Different data configuration already exists in {root}")
    write_json(path, config)


def selected(key, seed, fraction):
    # Integer comparison avoids platform-dependent random-generator state.
    return int(digest([seed, key]), 16) < int(fraction * (1 << 256))


def discover_subset(output, repo, revision, source_regex, files_per_source=None, seed=17, min_bytes=1024):
    """Pin a subset: sources (``data/<source>/``) matching a regex, ``files_per_source`` shards each.

    For large pools (e.g. Dolma 3 Longmino Pool, one directory per topic x length bucket) where the
    full inventory is not needed. Shards are ordered by a seeded hash of their path, so the choice is
    deterministic for a pinned revision and does not favour early shard numbers. Shards smaller than
    ``min_bytes`` (empty zstd frames) are skipped before choosing.
    """
    import re
    from huggingface_hub import HfApi
    api = HfApi()
    sha = api.dataset_info(repo, revision=revision).sha
    rx = re.compile(source_regex)
    dirs = sorted(e.path for e in api.list_repo_tree(repo, path_in_repo="data", repo_type="dataset", revision=sha)
                  if not hasattr(e, "size") and rx.search(e.path.split("/")[1]))
    if not dirs:
        raise ValueError(f"No source directory matches {source_regex!r}")
    files = []
    for d in dirs:
        entries = [e for e in api.list_repo_tree(repo, path_in_repo=d, repo_type="dataset", revision=sha)
                   if e.path.endswith(".jsonl.zst") and (getattr(e, "size", 0) or 0) >= min_bytes]
        entries.sort(key=lambda e: digest([seed, e.path]))
        for e in entries[:files_per_source] if files_per_source else entries:
            files.append(dict(path=e.path, source=d.split("/")[1], bytes=e.size,
                              sha256=e.lfs.sha256 if getattr(e, "lfs", None) else None))
    manifest = dict(format=1, repo=repo, revision=sha, scope="subset",
                    selection=dict(source_regex=source_regex, files_per_source=files_per_source,
                                   seed=seed, min_bytes=min_bytes),
                    files=sorted(files, key=lambda f: f["path"]))
    write_json(output, manifest)
    return manifest


def discover(output, repo=DATASET, revision=REVISION):
    from huggingface_hub import HfApi
    info = HfApi().dataset_info(repo, revision=revision, files_metadata=True)
    files = []
    for item in info.siblings:
        if item.rfilename.startswith("data/"):
            if not item.rfilename.endswith(".jsonl.zst"):
                raise ValueError(f"Unexpected source format: {item.rfilename}")
            files.append(dict(path=item.rfilename, source=item.rfilename.split("/")[1],
                              bytes=item.size, sha256=item.lfs.sha256 if item.lfs else None))
    if not files:
        raise ValueError("No JSONL shards found")
    manifest = dict(format=1, repo=repo, revision=info.sha, scope="full-mixture",
                    files=sorted(files, key=lambda f: f["path"]))
    write_json(output, manifest)
    return manifest


def read_rows(path):
    """Fail on malformed records; skipping errors would alter sampling."""
    import zstandard
    with open(path, "rb") as raw:
        if str(path).endswith(".zst"):
            stream = zstandard.ZstdDecompressor().stream_reader(raw, read_across_frames=True)
        else:
            stream = raw
        with io.TextIOWrapper(stream, encoding="utf-8", errors="strict") as text:
            for line_number, line in enumerate(text, 1):
                row = json.loads(line)
                if not isinstance(row.get("text"), str):
                    raise ValueError(f"Missing text at {path}:{line_number}")
                yield line_number, row


def sample_shard(item, manifest, config, output, local_root=None, cache_dir=None):
    key = digest(item["path"])[:24]
    target = output / "shards" / (key + ".jsonl")
    done = target.with_suffix(".done.json")
    if done.exists():
        result = json.loads(done.read_text())
        if file_hash(target) != result["sha256"]:
            raise ValueError(f"Corrupt sampled shard: {target}")
        return result
    if local_root is not None:
        path = Path(local_root) / item["path"]
    else:
        from huggingface_hub import hf_hub_download
        path = Path(hf_hub_download(manifest["repo"], item["path"], repo_type="dataset",
                                   revision=manifest["revision"], cache_dir=cache_dir))
    if item.get("sha256") and file_hash(path) != item["sha256"]:
        raise ValueError(f"Source checksum mismatch: {path}")
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_suffix(".tmp")
    counts = dict(scanned=0, train=0, validation=0)
    with temp.open("w", encoding="utf-8") as f:
        for line_number, row in read_rows(path):
            counts["scanned"] += 1
            text_hash = hashlib.sha256(row["text"].encode()).hexdigest()
            # Exact copies share both inclusion and split; their multiplicity is retained.
            if not selected(text_hash, config["sample_seed"], config["fraction"]):
                continue
            split = ("validation" if selected(text_hash, config["split_seed"],
                                               config["validation_fraction"]) else "train")
            counts[split] += 1
            record = dict(id=row.get("id"), text=row["text"], metadata=row.get("metadata"),
                          text_sha256=text_hash, source=item["source"], split=split,
                          source_path=item["path"], source_line=line_number)
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    temp.replace(target)
    result = dict(path=str(target.relative_to(output)), source=item["source"],
                  source_path=item["path"], counts=counts, sha256=file_hash(target))
    write_json(done, result)
    return result


_SAMPLE_CONTEXT = None


def _init_sample_worker(manifest, config, output, local_root, cache_dir):
    global _SAMPLE_CONTEXT
    _SAMPLE_CONTEXT = manifest, config, output, local_root, cache_dir


def _sample_local_shard(item):
    return sample_shard(item, *_SAMPLE_CONTEXT)


def sample(manifest_path, output, fraction, sample_seed=17, validation_fraction=.01,
           split_seed=29, workers=8, local_root=None, cache_dir=None,
           discard_downloads=False):
    if not 0 < fraction <= 1 or not 0 <= validation_fraction < 1 or workers < 1:
        raise ValueError("Require 0 < fraction <= 1, 0 <= validation fraction < 1, workers >= 1")
    manifest = json.loads(Path(manifest_path).read_text())
    output = Path(output)
    config = dict(format=1, operation="document-hash-sample", source=manifest,
                  fraction=fraction, sample_seed=sample_seed,
                  validation_fraction=validation_fraction, split_seed=split_seed)
    bind_config(output, config)
    if discard_downloads and local_root is not None:
        raise ValueError("discard_downloads is only for task-owned network downloads")
    if discard_downloads and cache_dir is not None:
        Path(cache_dir).mkdir(parents=True, exist_ok=True)
    def run(item):
        if discard_downloads:
            # Keep only the sampled texts. Each worker owns its temporary HF
            # cache; shared/user caches and supplied local sources are untouched.
            with tempfile.TemporaryDirectory(prefix="longmino-shard-", dir=cache_dir) as temporary:
                return sample_shard(item, manifest, config, output, cache_dir=temporary)
        return sample_shard(item, manifest, config, output, local_root, cache_dir)
    # executor.map preserves manifest order regardless of download completion order.
    if local_root is not None and workers > 1:
        # Local scans spend time in JSON decoding: use processes rather than GIL-bound threads.
        executor = ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"),
                                       initializer=_init_sample_worker,
                                       initargs=(manifest, config, output, local_root, cache_dir))
        run = _sample_local_shard
    else:
        executor = ThreadPoolExecutor(max_workers=workers)
    try:
        files = []
        for i, result in enumerate(executor.map(run, manifest["files"]), 1):
            files.append(result)
            if i % 100 == 0:
                print(f"sample: {i}/{len(manifest['files'])} shards", flush=True)
    finally:
        executor.shutdown(wait=True, cancel_futures=True)
    counts = {k: sum(f["counts"][k] for f in files) for k in ("scanned", "train", "validation")}
    sources = {}
    for f in files:
        total = sources.setdefault(f["source"], dict(scanned=0, train=0, validation=0))
        for k, n in f["counts"].items():
            total[k] += n
    result = dict(format=1, config_hash=digest(config), config=config, files=files, counts=counts, sources=sources)
    # Published only after ALL planned shards finish; partial data cannot become a mixture.
    write_json(output / "manifest.json", result)
    return result
