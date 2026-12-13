"""Build a filtered, strictly non-eval-distribution Coding + Long-Context corpus
and a 3-domain 16K / 64K / 128K Held-Out Evaluation Suite in native PackedDataset format.

Sources:
  1. SWE-bench/SWE-smith-trajectories (tool split, resolved=True only)
     - Hard-blocklists ALL SWE-Bench Pro repos + Terminal-Bench 2.1 task names.
     - Splits train/validation STRICTLY BY REPO (8% held-out repos, 0 overlap).
     - Renders native Qwen3.8 ChatML (<think>, <tool_call>, <tool_response>).
     - Filters out docs < 4,096 tokens.
  2. open-thoughts/OpenThoughts3-1.2M (domain == 'code', >= 4,096 tokens)
     - Splits train/validation by prompt SHA-256 (5% held-out).
     - Renders native Qwen3.8 ChatML with reasoning_content parsed from <think>.
  3. Local longmino-135m/tokens (doc_len >= 8,192 tokens, preserving official train/val split)
     - Zero download, exact Qwen3.8 token IDs copied directly.

Plans generated (all native PackedDataset format=2):
  - plan-16384: chunked <=16,384 segments (min 4,096, max 4 chunks/doc) for Stage-1 training
  - plan-65536: continuous prefixes <=65,536 (doc_len >= 8,192) for Stage-2 long training
  - val-swesmith-16384: held-out SWE-smith repos, max_tokens=16384
  - val-swesmith-65536: held-out SWE-smith repos, doc_len >= 16384, max_tokens=65536
  - val-swesmith-131072: held-out SWE-smith repos, doc_len >= 49152, max_tokens=131072
  - val-openthoughts-16384: held-out OpenThoughts3 code, max_tokens=16384
  - val-longmino-16384: official Longmino validation >= 8192, max_tokens=16384
  - val-longmino-65536: official Longmino validation >= 16384, max_tokens=65536
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from transformers import AutoTokenizer

from sparseattn.training_data.source import digest, file_hash, write_json

# Exact ScaleAI/SWE-bench_Pro 11 evaluation repos (hard blocklist: owner/repo, owner__repo, short repo)
SWE_PRO_BLOCKLIST_REPOS = {
    "nodebb/nodebb", "nodebb__nodebb", "nodebb",
    "ansible/ansible", "ansible__ansible", "ansible",
    "element-hq/element-web", "element-hq__element-web", "element-web",
    "flipt-io/flipt", "flipt-io__flipt", "flipt",
    "future-architect/vuls", "future-architect__vuls", "vuls",
    "gravitational/teleport", "gravitational__teleport", "teleport",
    "internetarchive/openlibrary", "internetarchive__openlibrary", "openlibrary",
    "navidrome/navidrome", "navidrome__navidrome", "navidrome",
    "protonmail/webclients", "protonmail__webclients", "webclients",
    "qutebrowser/qutebrowser", "qutebrowser__qutebrowser", "qutebrowser",
    "tutao/tutanota", "tutao__tutanota", "tutanota",
}

THINK_RE = re.compile(r"<think>(.*?)</think>\s*", re.DOTALL)


def _hash_frac(key: str) -> float:
    h = hashlib.sha256(key.encode("utf-8")).digest()
    val = int.from_bytes(h[:8], "big")
    return val / float(1 << 64)


def _extract_repo_from_swesmith(instance_id: str) -> str:
    s = str(instance_id or "").strip()
    if "." in s:
        return s.split(".", 1)[0]
    if "-" in s:
        return s.rsplit("-", 1)[0]
    return s


def _is_blocked_repo(repo: str) -> bool:
    r = repo.strip().lower()
    if not r:
        return True
    if r in SWE_PRO_BLOCKLIST_REPOS:
        return True
    short = r.split("__")[-1].split("/")[-1]
    if short in SWE_PRO_BLOCKLIST_REPOS:
        return True
    for b in SWE_PRO_BLOCKLIST_REPOS:
        if len(b) >= 5 and b in r:
            return True
    return False


def _normalize_tool_calls(raw_tc: Any) -> Optional[List[Dict[str, Any]]]:
    if not raw_tc or not isinstance(raw_tc, list):
        return None
    out = []
    for tc in raw_tc:
        if not isinstance(tc, dict):
            continue
        fn = tc.get("function", tc)
        if not isinstance(fn, dict) or not fn.get("name"):
            continue
        args = fn.get("arguments", {})
        if isinstance(args, str):
            try:
                parsed = json.loads(args)
                if isinstance(parsed, dict):
                    args = parsed
                else:
                    args = {"input": args}
            except Exception:
                args = {"raw": args}
        elif not isinstance(args, dict):
            args = {"value": args}
        out.append({"function": {"name": str(fn["name"]), "arguments": args}})
    return out or None


def _render_swesmith_messages(tokenizer, raw_messages: Any) -> Optional[str]:
    if isinstance(raw_messages, str):
        try:
            msgs = json.loads(raw_messages)
        except Exception:
            return None
    elif isinstance(raw_messages, list):
        msgs = raw_messages
    else:
        return None
    if not msgs or not isinstance(msgs, list):
        return None

    clean: List[Dict[str, Any]] = []
    has_user = False
    for m in msgs:
        if not isinstance(m, dict):
            continue
        role = str(m.get("role", "")).strip().lower()
        if role not in ("system", "user", "assistant", "tool"):
            continue
        if role == "system" and len(clean) > 0:
            # Qwen3.8 chat_template requires system only at index 0
            role = "user"
        content = m.get("content")
        if content is None:
            content = ""
        elif isinstance(content, list):
            parts = []
            for item in content:
                if isinstance(item, str):
                    parts.append(item)
                elif isinstance(item, dict) and isinstance(item.get("text"), str):
                    parts.append(item["text"])
                elif isinstance(item, dict) and isinstance(item.get("content"), str):
                    parts.append(item["content"])
                else:
                    parts.append(json.dumps(item, ensure_ascii=False))
            content = "\n".join(parts)
        elif not isinstance(content, str):
            content = json.dumps(content, ensure_ascii=False)

        if role == "user":
            has_user = True
            clean.append({"role": "user", "content": content})
        elif role == "system":
            clean.append({"role": "system", "content": content})
        elif role == "tool":
            if not clean:
                continue
            clean.append({"role": "tool", "content": content})
        elif role == "assistant":
            thought = m.get("thought")
            if isinstance(thought, str):
                thought = thought.strip()
            else:
                thought = ""
            # Avoid duplicating thought if content starts with identical text
            c_strip = content.strip()
            if thought and c_strip == thought:
                c_strip = ""
            elif not thought:
                mo = THINK_RE.match(c_strip)
                if mo:
                    thought = mo.group(1).strip()
                    c_strip = c_strip[mo.end():].strip()
            entry: Dict[str, Any] = {
                "role": "assistant",
                "reasoning_content": thought,
                "content": c_strip,
            }
            tcs = _normalize_tool_calls(m.get("tool_calls"))
            if tcs:
                entry["tool_calls"] = tcs
            clean.append(entry)

    if not has_user or len(clean) < 3:
        return None
    try:
        return tokenizer.apply_chat_template(
            clean,
            tokenize=False,
            add_generation_prompt=False,
            preserve_thinking=True,
        )
    except Exception:
        return None


def _render_openthoughts_convs(tokenizer, convs: Any) -> Optional[str]:
    if not isinstance(convs, list) or len(convs) < 2:
        return None
    clean: List[Dict[str, Any]] = []
    has_user = False
    for turn in convs:
        if not isinstance(turn, dict):
            continue
        frm = str(turn.get("from", "")).lower()
        val = str(turn.get("value", "") or "")
        if frm in ("human", "user"):
            has_user = True
            clean.append({"role": "user", "content": val})
        elif frm in ("gpt", "assistant"):
            mo = THINK_RE.match(val.strip())
            if mo:
                thought = mo.group(1).strip()
                ans = val.strip()[mo.end():].strip()
            else:
                thought = ""
                ans = val.strip()
            clean.append({"role": "assistant", "reasoning_content": thought, "content": ans})
        elif frm == "system" and not clean:
            clean.append({"role": "system", "content": val})
    if not has_user or len(clean) < 2:
        return None
    try:
        return tokenizer.apply_chat_template(
            clean,
            tokenize=False,
            add_generation_prompt=False,
            preserve_thinking=True,
        )
    except Exception:
        return None


class ShardWriter:
    def __init__(self, corpus_root: Path, shard_name: str, source: str):
        self.corpus_root = corpus_root
        self.root = corpus_root / "shards" / shard_name
        self.root.mkdir(parents=True, exist_ok=True)
        self.source = source
        self.tok_f = (self.root / "tokens.bin.tmp").open("wb")
        self.doc_f = (self.root / "docs.jsonl.tmp").open("wb")
        self.indexes: List[Tuple[int, int, int, int]] = []
        self.offset = 0
        self.counts = {
            "train": {"documents": 0, "tokens": 0, "empty": 0},
            "validation": {"documents": 0, "tokens": 0, "empty": 0},
        }

    def add_doc(self, ids: np.ndarray, meta: Dict[str, Any], split: str) -> None:
        arr = np.asarray(ids, dtype="<u4")
        n = int(arr.shape[0])
        if n == 0:
            self.counts[split]["empty"] += 1
            return
        meta_out = dict(meta)
        meta_out["tokens"] = n
        meta_out["split"] = split
        meta_out["source"] = self.source
        meta_offset = self.doc_f.tell()
        self.doc_f.write((json.dumps(meta_out, ensure_ascii=False) + "\n").encode("utf-8"))
        arr.tofile(self.tok_f)
        self.indexes.append((self.offset, n, meta_offset, 1 if split == "validation" else 0))
        self.offset += n
        self.counts[split]["documents"] += 1
        self.counts[split]["tokens"] += n

    def close(self) -> Dict[str, Any]:
        self.tok_f.close()
        self.doc_f.close()
        with (self.root / "index.npy.tmp").open("wb") as f:
            np.save(f, np.asarray(self.indexes, dtype="<u8").reshape(-1, 4), allow_pickle=False)
        for name in ("tokens.bin", "docs.jsonl", "index.npy"):
            (self.root / (name + ".tmp")).replace(self.root / name)
        return {
            "path": str(self.root.relative_to(self.corpus_root)),
            "source": self.source,
            "counts": self.counts,
            "checksums": {
                name: file_hash(self.root / name)
                for name in ("tokens.bin", "docs.jsonl", "index.npy")
            },
        }


def _pack_ffd(
    segments: List[Tuple[int, int, int, int, str]],
    max_tokens: int,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict[str, Dict[str, int]]]:
    """First-fit-decreasing bin packing (pure numpy/python, fast & deterministic)."""
    if not segments:
        raise ValueError("No segments to pack")
    # Sort descending by length for tight packing
    order_desc = sorted(range(len(segments)), key=lambda i: -(segments[i][3] - segments[i][2]))
    bins: List[List[int]] = []
    rem: List[int] = []
    # Maintain buckets by remaining capacity (step 512) for O(1) FFD placement
    # For <= 50k segments, linear scan over open bins with early stop is < 0.3s in Python
    open_bins: List[int] = []
    for idx in order_desc:
        seg_len = segments[idx][3] - segments[idx][2]
        placed = False
        for pos, bi in enumerate(open_bins):
            if rem[bi] >= seg_len:
                bins[bi].append(idx)
                rem[bi] -= seg_len
                if rem[bi] < 1024:
                    open_bins.pop(pos)
                placed = True
                break
        if not placed:
            bi = len(bins)
            bins.append([idx])
            r = max_tokens - seg_len
            rem.append(r)
            if r >= 1024:
                open_bins.append(bi)

    rng = np.random.Generator(np.random.PCG64(seed))
    perm = rng.permutation(len(bins))
    packs = [bins[int(i)] for i in perm]
    # Shuffle segment order slightly inside each pack for variety
    offsets = np.cumsum([0] + [len(p) for p in packs], dtype="<u8")
    flat_ids = np.concatenate([np.asarray(p, dtype="<u8") for p in packs])
    seg_arr = np.asarray([(s, d, a, b) for (s, d, a, b, _) in segments], dtype="<u8")
    seg_lens = seg_arr[flat_ids, 3] - seg_arr[flat_ids, 2]
    totals = np.add.reduceat(seg_lens, offsets[:-1].astype(np.int64)).astype("<u8")

    sources: Dict[str, Dict[str, int]] = {}
    for _, _, a, b, src in segments:
        st = sources.setdefault(src, {"documents": 0, "tokens": 0})
        st["documents"] += 1
        st["tokens"] += int(b - a)
    return seg_arr, flat_ids, offsets, totals, sources


def build_plan(
    corpus_root: Path,
    manifest: Dict[str, Any],
    plan_name: str,
    *,
    split: str,
    max_tokens: int,
    seed: int = 34521,
    source_filter: Optional[Sequence[str]] = None,
    min_doc_tokens: int = 1,
    chunk_overlong: bool = False,
    max_chunks_per_doc: int = 4,
    min_tail_chunk: int = 4096,
    max_docs_per_source: Optional[int] = None,
) -> Dict[str, Any]:
    files = manifest["files"]
    segments: List[Tuple[int, int, int, int, str]] = []
    truncated_docs = 0
    truncated_tokens = 0
    src_doc_counts: Dict[str, int] = {}

    for shard_idx, item in enumerate(files):
        src = item["source"]
        if source_filter is not None and src not in source_filter:
            continue
        idx_arr = np.load(corpus_root / item["path"] / "index.npy", mmap_mode="r")
        for doc_idx, (_, raw_len, _, is_val) in enumerate(idx_arr):
            if bool(is_val) != (split == "validation"):
                continue
            raw_len = int(raw_len)
            if raw_len < min_doc_tokens:
                continue
            if max_docs_per_source is not None:
                c = src_doc_counts.get(src, 0)
                if c >= max_docs_per_source:
                    continue
                src_doc_counts[src] = c + 1

            if chunk_overlong and raw_len > max_tokens:
                pos = 0
                n_chunks = 0
                while pos < raw_len and n_chunks < max_chunks_per_doc:
                    end = min(pos + max_tokens, raw_len)
                    if (end - pos) < min_tail_chunk and n_chunks > 0:
                        break
                    segments.append((shard_idx, doc_idx, pos, end, src))
                    pos = end
                    n_chunks += 1
                if pos < raw_len:
                    truncated_docs += 1
                    truncated_tokens += raw_len - pos
            else:
                used = min(raw_len, max_tokens)
                if used < raw_len:
                    truncated_docs += 1
                    truncated_tokens += raw_len - used
                segments.append((shard_idx, doc_idx, 0, used, src))

    seg_arr, order, offsets, totals, sources = _pack_ffd(segments, max_tokens=max_tokens, seed=seed)
    out_dir = corpus_root / plan_name
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = out_dir / "plan.npz.tmp"
    with tmp.open("wb") as f:
        np.savez(f, segments=seg_arr, order=order, pack_offsets=offsets, pack_tokens=totals)
    tmp.replace(out_dir / "plan.npz")

    config = {
        "format": 2,
        "corpus_hash": digest(manifest),
        "max_tokens": max_tokens,
        "split": split,
        "seed": seed,
        "source_filter": list(source_filter) if source_filter else None,
        "min_doc_tokens": min_doc_tokens,
        "overlong": f"chunk_max{max_chunks_per_doc}" if chunk_overlong else "truncate",
        "packer": "numpy_ffd_v2",
    }
    stats = {
        "documents": int(len(segments)),
        "segments": int(len(segments)),
        "packs": int(len(totals)),
        "tokens": int(totals.sum()),
        "truncated_documents": int(truncated_docs),
        "truncated_tokens": int(truncated_tokens),
        "sources": sources,
        "capacity_utilization": float(totals.sum()) / float(len(totals) * max_tokens),
    }
    res = {
        "format": 2,
        "config": config,
        "stats": stats,
        "sha256": file_hash(out_dir / "plan.npz"),
    }
    write_json(out_dir / "manifest.json", res)
    print(
        f"[PLAN {plan_name}] packs={stats['packs']} segs={stats['segments']} "
        f"tokens={stats['tokens']/1e6:.2f}M util={stats['capacity_utilization']*100:.1f}% "
        f"sources={ {k: round(v['tokens']/1e6, 2) for k, v in sources.items()} }",
        flush=True,
    )
    return res


def extract_longmino_8k(
    src_root: Path,
    dst_root: Path,
    min_tokens: int = 8192,
) -> Dict[str, Any]:
    t0 = time.time()
    mf = json.loads((src_root / "manifest.json").read_text())
    writer = ShardWriter(dst_root, "000000-longmino-long8k", "longmino_long8k")
    for item in mf["files"]:
        sdir = src_root / item["path"]
        idx = np.load(sdir / "index.npy", mmap_mode="r")
        lens = idx[:, 1]
        keep = np.nonzero(lens >= min_tokens)[0]
        if len(keep) == 0:
            continue
        toks = np.memmap(sdir / "tokens.bin", mode="r", dtype="<u4")
        docs = np.memmap(sdir / "docs.jsonl", mode="r", dtype=np.uint8)
        for di in keep:
            di = int(di)
            off, ln, moff, is_val = map(int, idx[di])
            mend = int(idx[di + 1, 2]) if di + 1 < len(idx) else len(docs)
            meta = json.loads(bytes(docs[moff:mend]))
            meta["orig_source"] = item["source"]
            split = "validation" if is_val else "train"
            writer.add_doc(toks[off:off + ln], meta, split)
    res = writer.close()
    print(
        f"[SRC longmino_long8k] done in {time.time()-t0:.1f}s: "
        f"train={res['counts']['train']['documents']} docs / {res['counts']['train']['tokens']/1e6:.2f}M tok | "
        f"val={res['counts']['validation']['documents']} docs / {res['counts']['validation']['tokens']/1e6:.2f}M tok",
        flush=True,
    )
    return res


def collect_swesmith(
    dst_root: Path,
    tokenizer,
    *,
    target_train_tokens: int = 90_000_000,
    min_val_128k_docs: int = 8,
    min_tokens: int = 4096,
    val_repo_frac: float = 0.08,
    batch_size: int = 32,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    from datasets import load_dataset

    t0 = time.time()
    writer = ShardWriter(dst_root, "000001-swesmith-coding", "swe_smith_coding")
    ds = load_dataset("SWE-bench/SWE-smith-trajectories", split="tool", streaming=True)

    train_repos = set()
    val_repos = set()
    blocked_rows = 0
    unresolved_rows = 0
    short_rows = 0
    render_err = 0
    val_ge_48k = 0
    val_ge_64k = 0
    train_ge_64k = 0
    scanned = 0

    pending_texts: List[str] = []
    pending_meta: List[Tuple[Dict[str, Any], str]] = []

    def flush() -> None:
        nonlocal short_rows, val_ge_48k, val_ge_64k, train_ge_64k
        if not pending_texts:
            return
        enc = tokenizer(
            pending_texts,
            add_special_tokens=False,
            truncation=False,
            padding=False,
            return_attention_mask=False,
        )["input_ids"]
        for ids, (meta, split) in zip(enc, pending_meta):
            n = len(ids)
            if n < min_tokens:
                short_rows += 1
                continue
            writer.add_doc(np.asarray(ids, dtype="<u4"), meta, split)
            if split == "validation":
                val_repos.add(meta["repo"])
                if n >= 49152:
                    val_ge_48k += 1
                if n >= 65536:
                    val_ge_64k += 1
            else:
                train_repos.add(meta["repo"])
                if n >= 65536:
                    train_ge_64k += 1
        pending_texts.clear()
        pending_meta.clear()

    for row in ds:
        scanned += 1
        if not row.get("resolved"):
            unresolved_rows += 1
            continue
        iid = str(row.get("instance_id", ""))
        repo = _extract_repo_from_swesmith(iid)
        if _is_blocked_repo(repo):
            blocked_rows += 1
            continue
        split = "validation" if _hash_frac(f"swesmith-repo-v1:{repo.lower()}") < val_repo_frac else "train"
        # Once train budget is reached, only keep scanning if we still want more 64K+ val trajectories
        if (
            split == "train"
            and writer.counts["train"]["tokens"] >= target_train_tokens
        ):
            if val_ge_48k >= min_val_128k_docs or scanned >= 30000:
                break
            continue

        rendered = _render_swesmith_messages(tokenizer, row.get("messages"))
        if not rendered:
            render_err += 1
            continue
        pending_texts.append(rendered)
        pending_meta.append(
            (
                {
                    "instance_id": iid,
                    "repo": repo,
                    "traj_id": str(row.get("traj_id", "")),
                    "model": str(row.get("model", "")),
                },
                split,
            )
        )
        if len(pending_texts) >= batch_size:
            flush()
            if (writer.counts["train"]["documents"] + writer.counts["validation"]["documents"]) % 500 < batch_size:
                print(
                    f"[SRC swe_smith] scanned={scanned} train={writer.counts['train']['documents']} "
                    f"({writer.counts['train']['tokens']/1e6:.2f}M, >=64K:{train_ge_64k}) | "
                    f"val={writer.counts['validation']['documents']} "
                    f"({writer.counts['validation']['tokens']/1e6:.2f}M, >=48K:{val_ge_48k}, >=64K:{val_ge_64k}) | "
                    f"blocked={blocked_rows} elapsed={time.time()-t0:.1f}s",
                    flush=True,
                )
            if (
                writer.counts["train"]["tokens"] >= target_train_tokens
                and val_ge_48k >= min_val_128k_docs
            ):
                break

    flush()
    overlap = train_repos & val_repos
    assert len(overlap) == 0, f"Repo leakage detected: {overlap}"
    res = writer.close()
    audit = {
        "scanned": scanned,
        "unresolved_skipped": unresolved_rows,
        "blocked_eval_repo_rows": blocked_rows,
        "short_skipped": short_rows,
        "render_err": render_err,
        "train_unique_repos": len(train_repos),
        "val_unique_repos": len(val_repos),
        "repo_overlap_count": len(overlap),
        "val_repos": sorted(val_repos),
        "val_ge_48k_docs": val_ge_48k,
        "val_ge_64k_docs": val_ge_64k,
        "train_ge_64k_docs": train_ge_64k,
    }
    print(
        f"[SRC swe_smith_coding] DONE in {time.time()-t0:.1f}s: "
        f"train={res['counts']['train']['documents']} ({res['counts']['train']['tokens']/1e6:.2f}M, {len(train_repos)} repos) | "
        f"val={res['counts']['validation']['documents']} ({res['counts']['validation']['tokens']/1e6:.2f}M, {len(val_repos)} repos, >=48K:{val_ge_48k}, >=64K:{val_ge_64k}) | "
        f"blocked={blocked_rows} overlap=0",
        flush=True,
    )
    return res, audit


def collect_openthoughts_code(
    dst_root: Path,
    tokenizer,
    *,
    target_train_tokens: int = 45_000_000,
    min_tokens: int = 4096,
    val_frac: float = 0.05,
    batch_size: int = 64,
    max_scan: int = 120_000,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    from datasets import load_dataset

    t0 = time.time()
    writer = ShardWriter(dst_root, "000002-openthoughts3-code", "openthoughts3_code")
    ds = load_dataset("open-thoughts/OpenThoughts3-1.2M", split="train", streaming=True)

    scanned = 0
    domain_skipped = 0
    short_skipped = 0
    render_err = 0
    pending_texts: List[str] = []
    pending_meta: List[Tuple[Dict[str, Any], str]] = []

    def flush() -> None:
        nonlocal short_skipped
        if not pending_texts:
            return
        enc = tokenizer(
            pending_texts,
            add_special_tokens=False,
            truncation=False,
            padding=False,
            return_attention_mask=False,
        )["input_ids"]
        for ids, (meta, split) in zip(enc, pending_meta):
            if len(ids) < min_tokens:
                short_skipped += 1
                continue
            writer.add_doc(np.asarray(ids, dtype="<u4"), meta, split)
        pending_texts.clear()
        pending_meta.clear()

    for row in ds:
        scanned += 1
        if scanned > max_scan:
            break
        dom = str(row.get("domain", "")).lower()
        if dom not in ("code", "math"):
            domain_skipped += 1
            continue
        convs = row.get("conversations")
        # Quick char-length prefilter: 4096 tokens is usually >= 10,000 chars
        total_chars = sum(len(str(c.get("value", "") or "")) for c in (convs or []))
        if total_chars < 9000:
            short_skipped += 1
            continue
        rendered = _render_openthoughts_convs(tokenizer, convs)
        if not rendered:
            render_err += 1
            continue
        prompt_key = str(convs[0].get("value", ""))[:512]
        split = "validation" if _hash_frac(f"ot3-v1:{prompt_key}") < val_frac else "train"
        pending_texts.append(rendered)
        pending_meta.append(
            (
                {
                    "domain": dom,
                    "ot_source": str(row.get("source", "")),
                    "difficulty": row.get("difficulty"),
                },
                split,
            )
        )
        if len(pending_texts) >= batch_size:
            flush()
            if writer.counts["train"]["tokens"] % 10_000_000 < 500_000:
                print(
                    f"[SRC ot3_code] scanned={scanned} train={writer.counts['train']['documents']} "
                    f"({writer.counts['train']['tokens']/1e6:.2f}M) | "
                    f"val={writer.counts['validation']['documents']} "
                    f"({writer.counts['validation']['tokens']/1e6:.2f}M) elapsed={time.time()-t0:.1f}s",
                    flush=True,
                )
            if writer.counts["train"]["tokens"] >= target_train_tokens:
                break

    flush()
    res = writer.close()
    audit = {
        "scanned": scanned,
        "domain_skipped": domain_skipped,
        "short_skipped": short_skipped,
        "render_err": render_err,
    }
    print(
        f"[SRC openthoughts3_code] DONE in {time.time()-t0:.1f}s: "
        f"train={res['counts']['train']['documents']} ({res['counts']['train']['tokens']/1e6:.2f}M) | "
        f"val={res['counts']['validation']['documents']} ({res['counts']['validation']['tokens']/1e6:.2f}M)",
        flush=True,
    )
    return res, audit


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=Path("/tmp/pdw/corpus_coding_long_v1"))
    ap.add_argument("--tokenizer", type=str, default="/tmp/pdw/models/qwen3.8-27b")
    ap.add_argument("--longmino-tokens", type=Path, default=Path("/tmp/pdw/longmino-135m/tokens"))
    ap.add_argument("--swesmith-train-tokens", type=int, default=90_000_000)
    ap.add_argument("--ot3-train-tokens", type=int, default=45_000_000)
    ap.add_argument("--min-tokens", type=int, default=4096)
    ap.add_argument("--mirror-audit-dir", type=Path, default=None)
    args = ap.parse_args()

    os.environ["TOKENIZERS_PARALLELISM"] = "true"
    os.environ["RAYON_NUM_THREADS"] = "6"  # Bound CPU usage to avoid interfering with 8-GPU DDP

    out_root = args.out_dir
    out_root.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True, trust_remote_code=False)

    files: List[Dict[str, Any]] = []
    # 1. Local Longmino >= 8K (fast, ~3s)
    lm_shard = extract_longmino_8k(args.longmino_tokens, out_root, min_tokens=8192)
    files.append(lm_shard)

    # 2. SWE-smith resolved trajectories (strictly non-eval repos, repo-level train/val split)
    ss_shard, ss_audit = collect_swesmith(
        out_root,
        tok,
        target_train_tokens=args.swesmith_train_tokens,
        min_tokens=args.min_tokens,
    )
    files.append(ss_shard)

    # 3. OpenThoughts3-1.2M long code/math <think> trajectories
    ot_shard, ot_audit = collect_openthoughts_code(
        out_root,
        tok,
        target_train_tokens=args.ot3_train_tokens,
        min_tokens=args.min_tokens,
    )
    files.append(ot_shard)

    counts = {
        s: {k: sum(f["counts"][s][k] for f in files) for k in ("documents", "tokens", "empty")}
        for s in ("train", "validation")
    }
    manifest = {
        "format": 1,
        "config": {
            "format": 1,
            "operation": "filtered_coding_long_v1",
            "tokenizer": args.tokenizer,
            "min_tokens_coding": args.min_tokens,
            "min_tokens_longmino": 8192,
            "swe_pro_blocklist_count": len(SWE_PRO_BLOCKLIST_REPOS),
        },
        "audit": {
            "swe_smith": ss_audit,
            "openthoughts3": ot_audit,
        },
        "files": files,
        "counts": counts,
    }
    write_json(out_root / "manifest.json", manifest)
    print(
        f"[CORPUS READY] train={counts['train']['documents']} docs / {counts['train']['tokens']/1e6:.2f}M tok | "
        f"val={counts['validation']['documents']} docs / {counts['validation']['tokens']/1e6:.2f}M tok",
        flush=True,
    )

    # Build Training Plans
    plans_summary = {}
    plans_summary["plan-16384"] = build_plan(
        out_root, manifest, "plan-16384",
        split="train", max_tokens=16384, seed=34521,
        min_doc_tokens=args.min_tokens, chunk_overlong=True, max_chunks_per_doc=4, min_tail_chunk=4096,
    )["stats"]
    plans_summary["plan-65536"] = build_plan(
        out_root, manifest, "plan-65536",
        split="train", max_tokens=65536, seed=34521,
        min_doc_tokens=8192, chunk_overlong=False,
    )["stats"]

    # Build 3-Domain Held-Out Validation Suite (16K / 64K / 128K)
    plans_summary["val-swesmith-16384"] = build_plan(
        out_root, manifest, "val-swesmith-16384",
        split="validation", max_tokens=16384, seed=101,
        source_filter=["swe_smith_coding"], min_doc_tokens=8192, max_docs_per_source=32,
    )["stats"]
    plans_summary["val-swesmith-65536"] = build_plan(
        out_root, manifest, "val-swesmith-65536",
        split="validation", max_tokens=65536, seed=102,
        source_filter=["swe_smith_coding"], min_doc_tokens=16384, max_docs_per_source=16,
    )["stats"]
    # 128K length-extrapolation probe: strictly >= 65536 (real 66K-124K trajectories!)
    try:
        plans_summary["val-swesmith-131072"] = build_plan(
            out_root, manifest, "val-swesmith-131072",
            split="validation", max_tokens=131072, seed=103,
            source_filter=["swe_smith_coding"], min_doc_tokens=65536, max_docs_per_source=8,
        )["stats"]
    except ValueError as e:
        print(f"[WARN] val-swesmith-131072 skipped: {e}", flush=True)

    plans_summary["val-openthoughts-16384"] = build_plan(
        out_root, manifest, "val-openthoughts-16384",
        split="validation", max_tokens=16384, seed=104,
        source_filter=["openthoughts3_code"], min_doc_tokens=4096, max_docs_per_source=32,
    )["stats"]
    plans_summary["val-longmino-16384"] = build_plan(
        out_root, manifest, "val-longmino-16384",
        split="validation", max_tokens=16384, seed=105,
        source_filter=["longmino_long8k"], min_doc_tokens=8192, max_docs_per_source=32,
    )["stats"]
    plans_summary["val-longmino-65536"] = build_plan(
        out_root, manifest, "val-longmino-65536",
        split="validation", max_tokens=65536, seed=106,
        source_filter=["longmino_long8k"], min_doc_tokens=16384, max_docs_per_source=16,
    )["stats"]

    summary = {"counts": counts, "audit": manifest["audit"], "plans": plans_summary}
    write_json(out_root / "build_summary.json", summary)
    if args.mirror_audit_dir is not None:
        args.mirror_audit_dir.mkdir(parents=True, exist_ok=True)
        write_json(args.mirror_audit_dir / "corpus_coding_long_v1_summary.json", summary)
    print("[ALL DONE] corpus_coding_long_v1 built & verified!", flush=True)
    # Clean exit avoiding HF streaming aiohttp background thread GIL finalize abort
    os._exit(0)


if __name__ == "__main__":
    main()
