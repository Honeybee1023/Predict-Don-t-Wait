"""Tokenize complete documents once, with explicit special-token policy."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import importlib.metadata
import json
from pathlib import Path

import numpy as np

from .source import bind_config, digest, file_hash, read_rows, write_json


def tokenizer_snapshot(name, revision, destination):
    from huggingface_hub import HfApi
    from transformers import AutoTokenizer
    local = Path(name).is_dir()
    resolved = None if local else HfApi().model_info(name, revision=revision).sha
    tokenizer = AutoTokenizer.from_pretrained(name, revision=resolved, trust_remote_code=False)
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    tokenizer.save_pretrained(destination)
    identity = dict(name=str(name), revision=resolved,
                    files={p.name: file_hash(p) for p in sorted(destination.iterdir()) if p.is_file()},
                    transformers=importlib.metadata.version("transformers"),
                    tokenizers=importlib.metadata.version("tokenizers"))
    return tokenizer, identity


def encode_texts(tokenizer, texts, policy):
    if policy not in ("none", "eos", "bos-eos", "tokenizer"):
        raise ValueError(f"Unknown special-token policy: {policy}")
    if policy in ("eos", "bos-eos") and tokenizer.eos_token_id is None:
        raise ValueError("Tokenizer has no EOS token")
    if policy == "bos-eos" and tokenizer.bos_token_id is None:
        raise ValueError("Tokenizer has no BOS token")
    encoded = tokenizer(texts, add_special_tokens=(policy == "tokenizer"),
                        truncation=False, padding=False, return_attention_mask=False)["input_ids"]
    for ids in encoded:
        if policy == "bos-eos":
            ids.insert(0, tokenizer.bos_token_id)
        if policy in ("eos", "bos-eos"):
            ids.append(tokenizer.eos_token_id)
    return encoded


def encode_shard(item, raw_root, output, tokenizer, policy, batch_size):
    key = Path(item["path"]).stem
    root = Path(output) / "shards" / key
    root.mkdir(parents=True, exist_ok=True)
    done = root / "done.json"
    if done.exists():
        result = json.loads(done.read_text())
        for name, checksum in result["checksums"].items():
            if file_hash(root / name) != checksum:
                raise ValueError(f"Corrupt token cache: {root / name}")
        return result
    path = Path(raw_root) / item["path"]
    if file_hash(path) != item["sha256"]:
        raise ValueError(f"Corrupt sampled text: {path}")
    indexes, pending = [], []
    counts = {s: dict(documents=0, tokens=0, empty=0) for s in ("train", "validation")}
    offset = 0
    with (root / "tokens.bin.tmp").open("wb") as tokens, (root / "docs.jsonl.tmp").open("wb") as docs:
        def flush():
            nonlocal offset
            encoded = encode_texts(tokenizer, [r["text"] for r in pending], "none" if policy == "source-eos" else policy)
            for row, ids in zip(pending, encoded):
                if policy == "source-eos" and row["source_eos"]:
                    ids.append(tokenizer.eos_token_id)
                split = row["split"]
                if not ids:
                    counts[split]["empty"] += 1
                    continue
                if min(ids) < 0 or max(ids) >= 2**32:
                    raise ValueError("Token ID outside uint32 range")
                meta = {k: v for k, v in row.items() if k not in ("text", "metadata")}
                meta["tokens"] = len(ids)
                indexes.append((offset, len(ids), docs.tell(), int(split == "validation")))
                docs.write((json.dumps(meta, ensure_ascii=False) + "\n").encode())
                np.asarray(ids, dtype="<u4").tofile(tokens)
                offset += len(ids)
                counts[split]["documents"] += 1
                counts[split]["tokens"] += len(ids)
            pending.clear()
        for _, row in read_rows(path):
            pending.append(row)
            if len(pending) >= batch_size:
                flush()
        if pending:
            flush()
    with (root / "index.npy.tmp").open("wb") as f:
        np.save(f, np.asarray(indexes, dtype="<u8").reshape(-1, 4), allow_pickle=False)
    for name in ("tokens.bin", "docs.jsonl", "index.npy"):
        (root / (name + ".tmp")).replace(root / name)
    result = dict(path=str(root.relative_to(output)), source=item["source"], counts=counts,
                  checksums={name: file_hash(root / name) for name in ("tokens.bin", "docs.jsonl", "index.npy")})
    write_json(done, result)
    return result


_TOKENIZER = None


def _init_worker(path):
    global _TOKENIZER
    from transformers import AutoTokenizer
    _TOKENIZER = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)


def _encode_job(args):
    item, raw_root, output, policy, batch_size = args
    return encode_shard(item, raw_root, output, _TOKENIZER, policy, batch_size)


def tokenize(raw_root, output, tokenizer_name, revision=None, policy=None, workers=1, batch_size=8):
    if policy not in ("source-eos", "none", "eos", "bos-eos", "tokenizer") or workers < 1 or batch_size < 1:
        raise ValueError("Explicit special-token policy and positive worker/batch sizes are required")
    raw_root, output = Path(raw_root), Path(output)
    manifest = json.loads((raw_root / "manifest.json").read_text())
    # Snapshot first in a staging directory, so a conflicting tokenizer cannot overwrite a valid cache.
    staging = output / "tokenizer.pending"
    if staging.exists():
        import shutil
        shutil.rmtree(staging)
    tokenizer, identity = tokenizer_snapshot(tokenizer_name, revision, staging)
    config = dict(format=1, operation="tokenize", raw_manifest_hash=digest(manifest),
                  tokenizer=identity, special_tokens=policy)
    bind_config(output, config)
    snapshot = output / "tokenizer"
    if not snapshot.exists():
        staging.rename(snapshot)
    else:
        import shutil
        if {p.name: file_hash(p) for p in snapshot.iterdir() if p.is_file()} != identity["files"]:
            raise ValueError("Saved tokenizer snapshot checksum mismatch")
        shutil.rmtree(staging)
    # Validate the policy even when the sampled corpus is empty.
    encode_texts(tokenizer, [""], "eos" if policy == "source-eos" else policy)
    nonempty = [f for f in manifest["files"] if f["counts"]["train"] + f["counts"]["validation"]]
    if workers == 1:
        files = [encode_shard(f, raw_root, output, tokenizer, policy, batch_size) for f in nonempty]
    else:
        with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(str(snapshot),)) as executor:
            files = list(executor.map(_encode_job, ((f, raw_root, output, policy, batch_size)
                                                   for f in nonempty)))
    counts = {s: {k: sum(f["counts"][s][k] for f in files) for k in ("documents", "tokens", "empty")}
              for s in ("train", "validation")}
    result = dict(format=1, config=config, source=manifest["config"], files=files, counts=counts)
    write_json(output / "manifest.json", result)
    return result
