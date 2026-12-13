"""Sample the pretokenized files actually consumed by OLMo 3 7B stage 3."""
import csv
import gzip
import hashlib
import io
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from importlib.metadata import version
from pathlib import Path
from threading import local

import numpy as np
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from .source import bind_config, digest, file_hash, selected, write_json

BASE = "https://olmo-data.org"
DECODER_REPO = "allenai/dolma2-tokenizer"
DECODER_REV = "5292e5d6c0f40b67cc765fe41bec991cf4345b5c"
DECODER_SHA = "969c214487b744f1457d8a4f2055fd4ad348edff5322d4f21f2906ceb158a636"
BLOCK = 32768  # sampling cluster in source-token addresses; never an attention boundary
EOS = 100257
_local = local()


def http():
    if not hasattr(_local, "session"):
        s = requests.Session()
        retry = Retry(total=5, backoff_factor=1, status_forcelist=[429, 500, 502, 503, 504])
        s.mount("https://", HTTPAdapter(max_retries=retry))
        _local.session = s
    return _local.session


def category(origin):
    if "/LC_synth/" in origin:
        return "augmented_pdf"
    if "/s2pdf_dedupe" in origin:
        return "natural_pdf"
    return "midtraining"


def gather_ranges(rows, max_tokens=4 * 1024**2):
    """Return runs of adjacent selected spans with a bounded read size."""
    group = []
    for row in rows:
        if group and (row[0] != group[-1][1] or row[1] - group[0][0] > max_tokens):
            yield group
            group = []
        group.append(row)
    if group:
        yield group


def sample_official(output, fraction, seed=17, validation_fraction=.05, split_seed=29,
                    workers=8, decoder_path=None, min_fraction=0.0):
    from huggingface_hub import hf_hub_download
    from olmo_core.data import DataMix
    from tokenizers import Tokenizer

    if not 0 <= min_fraction < fraction <= 1 or not 0 <= validation_fraction < 1 or workers < 1:
        raise ValueError("Invalid sample fraction, min_fraction, split fraction, or worker count")
    path = decoder_path or hf_hub_download(DECODER_REPO, "tokenizer.json", revision=DECODER_REV)
    if file_hash(path) != DECODER_SHA:
        raise ValueError("Unrecognized Dolma decoder")
    decoder = Tokenizer.from_file(str(path))
    urls, _ = DataMix.OLMo_longmino_mix_0625.build(BASE, DECODER_REPO)
    output = Path(output)
    config = dict(operation="olmo3-7b-stage3", olmo_core=version("ai2-olmo-core"),
                  source=dict(mix="OLMo_longmino_mix_0625", urls_sha256=digest(urls)),
                  decoder_sha256=DECODER_SHA, sample_seed=seed, fraction=fraction,
                  block_tokens=BLOCK, split_seed=split_seed, validation_fraction=validation_fraction)
    if min_fraction > 0:
        config["min_fraction"] = min_fraction
    bind_config(output, config)
    for subdir in ("shards", "ranges", "receipts"):
        (output / subdir).mkdir(exist_ok=True)

    def fetch(url):
        name = Path(url).stem
        receipt = output / "receipts" / (name + ".json")
        if receipt.exists():
            result = json.loads(receipt.read_text())
            for item in result["files"] + result["ranges"]:
                if file_hash(output / item["path"]) != item["sha256"]:
                    raise ValueError(f"Damaged cached file {item['path']}")
            return result
        response = http().head(url, timeout=60)
        response.raise_for_status()
        size = int(response.headers["Content-Length"])
        etag = response.headers["ETag"]
        if size % 4:
            raise ValueError(f"Invalid uint32 array size: {url}")
        n = size // 4
        chosen = {i for i in range((n + BLOCK - 1) // BLOCK)
                  if selected([name, i], seed, fraction)
                  and not (min_fraction > 0 and selected([name, i], seed, min_fraction))}
        result = dict(url=url, etag=etag, tokens=n, blocks=len(chosen), files=[], ranges=[])
        if chosen:
            meta = http().get(url.removesuffix(".npy") + ".csv.gz", timeout=90)
            meta.raise_for_status()
            result["metadata_sha256"] = hashlib.sha256(meta.content).hexdigest()
            selected_rows = []
            cursor = 0
            with gzip.open(io.BytesIO(meta.content), "rt") as stream:
                for line, (a, b, doc_id, origin, origin_line) in enumerate(csv.reader(stream), 1):
                    a, b = int(a), int(b)
                    if a != cursor or not a < b <= n:
                        raise ValueError(f"Invalid document offsets: {url}:{line}")
                    cursor = b
                    if a // BLOCK in chosen:
                        selected_rows.append((a, b, line, doc_id, origin, origin_line))
            if cursor != n:
                raise ValueError(f"Incomplete metadata: {url}")
            handles, files = {}, {}
            with ExitStack() as stack:
                for group in gather_ranges(selected_rows):
                    start, end = group[0][0], group[-1][1]
                    lo, hi = start * 4, end * 4 - 1
                    data = http().get(url, headers={"Range": f"bytes={lo}-{hi}", "If-Match": etag},
                                      timeout=90)
                    data.raise_for_status()
                    if (data.status_code != 206 or data.headers.get("Content-Range") !=
                            f"bytes {lo}-{hi}/{size}" or len(data.content) != hi-lo+1 or
                            data.headers.get("ETag") != etag):
                        raise ValueError(f"Upstream byte range or object identity mismatch: {url}")
                    rel = f"ranges/{name}-{start}-{end}.u32"
                    (output / rel).write_bytes(data.content)
                    result["ranges"].append(dict(path=rel, sha256=hashlib.sha256(data.content).hexdigest()))
                    ids = np.frombuffer(data.content, dtype="<u4")
                    for a, b, line, doc_id, origin, origin_line in group:
                        span = ids[a-start:b-start]
                        ended = bool(span[-1] == EOS)
                        text = decoder.decode(span[:len(span)-int(ended)].tolist(), skip_special_tokens=False)
                        split_key = doc_id or [origin, origin_line]
                        split = "validation" if selected(split_key, split_seed, validation_fraction) else "train"
                        source = category(origin)
                        if source not in handles:
                            raw_path = f"shards/{name}-{source}.jsonl"
                            handles[source] = stack.enter_context((output / raw_path).open("w", encoding="utf-8"))
                            files[source] = dict(path=raw_path, source=source, source_path=url,
                                                 counts=dict(train=0, validation=0))
                        row = dict(source_path=url, source_line=line, source=source, id=doc_id,
                                   origin=origin, origin_line=origin_line, split=split, source_eos=ended,
                                   start=a, end=b, range_file=rel, range_start=start, text=text,
                                   text_sha256=hashlib.sha256(text.encode()).hexdigest())
                        handles[source].write(json.dumps(row, ensure_ascii=False) + "\n")
                        files[source]["counts"][split] += 1
            for item in files.values():
                item["sha256"] = file_hash(output / item["path"])
                result["files"].append(item)
        write_json(receipt, result)
        return result

    with ThreadPoolExecutor(max_workers=workers) as executor:
        receipts = []
        for i, r in enumerate(executor.map(fetch, urls), 1):
            receipts.append(r)
            if i % 100 == 0:
                print(f"Longmino: {i}/{len(urls)} upstream files indexed", flush=True)
    files = [item for r in receipts for item in r["files"]]
    counts = Counter()
    for item in files:
        counts.update(item["counts"])
    result = dict(format=2, config=config, receipts_sha256=digest(receipts),
                  upstream_tokens=sum(r["tokens"] for r in receipts),
                  sampled_blocks=sum(r["blocks"] for r in receipts), files=files, counts=dict(counts))
    write_json(output / "manifest.json", result)
    return result
