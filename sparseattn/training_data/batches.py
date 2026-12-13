"""Deterministic finite packing plans and resumable, CPU-only input batches."""
from __future__ import annotations

from collections import OrderedDict
from importlib.metadata import version
import random
import json
from pathlib import Path

import numpy as np

from .source import digest, file_hash, write_json


def permute_packs(order, offsets, pack_tokens, seed):
    """One uniform permutation without replacement; never rearrange inside packs."""
    order = np.asarray(order, dtype="<u8")
    offsets = np.asarray(offsets, dtype="<u8")
    pack_tokens = np.asarray(pack_tokens, dtype="<u8")
    if (not len(pack_tokens) or len(offsets) != len(pack_tokens) + 1
            or offsets[0] != 0 or offsets[-1] != len(order)
            or np.any(offsets[1:] <= offsets[:-1])):
        raise ValueError("Invalid pack boundaries")
    rng_seed = int(digest(["pack-order-v1", int(seed)])[:16], 16)
    rng = np.random.Generator(np.random.PCG64(rng_seed))
    source = rng.permutation(len(pack_tokens)).astype("<u8")
    parts = [order[int(offsets[int(i)]):int(offsets[int(i) + 1])] for i in source]
    shuffled_offsets = np.r_[0, np.cumsum([len(p) for p in parts])].astype("<u8")
    return np.concatenate(parts), shuffled_offsets, pack_tokens[source], source


def make_plan(corpus, output, max_tokens=65536, seed=34521, split="train"):
    """Pack retained document occurrences with OLMo-core; train on one finite shuffle."""
    from olmo_core.data.utils import InstancePacker, get_rng

    if not 0 < max_tokens < 2**31 or split not in ("train", "validation"):
        raise ValueError("Invalid sequence length or split")
    corpus, output = Path(corpus), Path(output)
    manifest = json.loads((corpus / "manifest.json").read_text())
    config = dict(format=2, corpus_hash=digest(manifest), max_tokens=max_tokens,
                  split=split, seed=seed, source_seed=123, overlong="truncate",
                  packer="olmo_core.data.utils.InstancePacker", olmo_core=version("ai2-olmo-core"))
    header = output / "manifest.json"
    if header.exists() and json.loads(header.read_text())["config"] != config:
        raise ValueError("Packing plan directory belongs to a different configuration")

    files = manifest["files"]
    shards = list(range(len(files)))
    random.Random(config["source_seed"]).shuffle(shards)
    segments, bins, sources = [], [], {}
    truncated_docs = truncated_tokens = 0
    # Empty or very sparse shards are common after document subsampling. Pool the retained
    # occurrences before best-fit. Bound the sort workspace for a multi-billion-token cache.
    group_start = 0
    def pack_group():
        group = np.asarray(segments[group_start:], dtype=np.int64)
        if not len(group):
            return
        ends = np.cumsum(group[:, 3])
        starts = ends - group[:, 3]
        packed, sorted_spans, count = InstancePacker(max_tokens).pack_documents(
            np.column_stack((starts, ends)))
        assert count == int(ends[-1])
        ids = np.searchsorted(starts, sorted_spans[:, 0]) + group_start
        bins.extend(ids[instance] for instance in packed)

    for shard in shards:
        item = files[shard]
        index_path = corpus / item["path"] / "index.npy"
        if file_hash(index_path) != item["checksums"]["index.npy"]:
            raise ValueError(f"Corrupt index: {index_path}")
        for doc, (_, raw_length, _, validation) in enumerate(np.load(index_path, mmap_mode="r")):
            if bool(validation) != (split == "validation"):
                continue
            raw_length = int(raw_length)
            used = min(raw_length, max_tokens)
            if used < 1:
                raise ValueError("Empty encoded document; use the EOS tokenizer policy")
            truncated_docs += int(used < raw_length)
            truncated_tokens += raw_length - used
            segments.append((shard, doc, 0, used))
            source = sources.setdefault(item["source"], dict(documents=0, tokens=0))
            source["documents"] += 1
            source["tokens"] += used
            if len(segments) - group_start == 65536:
                pack_group()
                group_start = len(segments)
    pack_group()
    if not bins:
        raise ValueError(f"No documents in {split} split")
    segments = np.asarray(segments, dtype="<u8")
    order = np.arange(len(bins), dtype=np.uint32)
    get_rng(seed + 1).shuffle(order)  # first epoch of the OLMo FSL loader
    packs = [bins[i] for i in order]
    offsets = np.cumsum([0] + [len(pack) for pack in packs], dtype=np.uint64)
    ids = np.concatenate(packs).astype("<u8")
    totals = np.add.reduceat(segments[ids, 3], offsets[:-1].astype(np.int64))
    stats = dict(documents=len(segments), segments=len(segments), packs=len(packs),
                 tokens=int(totals.sum()), truncated_documents=truncated_docs,
                 truncated_tokens=truncated_tokens, sources=sources,
                 capacity_utilization=float(totals.sum()) / (len(packs) * max_tokens))
    output.mkdir(parents=True, exist_ok=True)
    temp = output / "plan.npz.tmp"
    with temp.open("wb") as f:
        np.savez(f, segments=segments, order=ids, pack_offsets=offsets, pack_tokens=totals)
    temp.replace(output / "plan.npz")
    result = dict(format=2, config=config, stats=stats, sha256=file_hash(output / "plan.npz"))
    write_json(header, result)
    return result


class PackedDataset:
    """Map-style batches of unpadded tokens, with explicit independent sequences.

    DO NOT pass input_ids alone to a normal causal model: the consumer MUST use
    cu_seqlens to prevent cross-document attention. No L×L mask is allocated.
    """
    def __init__(self, corpus, plan, include_metadata=True):
        self.root = Path(corpus)
        self.manifest = json.loads((self.root / "manifest.json").read_text())
        self.plan = json.loads((Path(plan) / "manifest.json").read_text())
        if digest(self.manifest) != self.plan["config"]["corpus_hash"]:
            raise ValueError("Plan refers to a different corpus/tokenizer")
        if file_hash(Path(plan) / "plan.npz") != self.plan["sha256"]:
            raise ValueError("Packing plan checksum mismatch")
        with np.load(Path(plan) / "plan.npz", allow_pickle=False) as archive:
            self.segments = archive["segments"]
            self.order = archive["order"]
            self.offsets = archive["pack_offsets"]
            self.pack_tokens = archive["pack_tokens"]
        self.cumulative_tokens = np.cumsum(self.pack_tokens, dtype=np.uint64)
        self.identity = digest(self.plan)
        self.include_metadata = include_metadata
        self._cache = OrderedDict()
        # Verify once BEFORE training/prefetch starts, never in the first batch touching a shard.
        for item in self.manifest["files"]:
            for name, expected in item["checksums"].items():
                if file_hash(self.root / item["path"] / name) != expected:
                    raise ValueError(f"Token cache checksum mismatch: {item['path']}/{name}")

    def __getstate__(self):
        state = dict(self.__dict__)
        state["_cache"] = OrderedDict()  # Workers reopen mmap, not pickle its contents.
        return state

    def __len__(self):
        return len(self.pack_tokens)

    def _shard(self, number):
        if number in self._cache:
            self._cache.move_to_end(number)
            return self._cache[number]
        item = self.manifest["files"][number]
        root = self.root / item["path"]
        value = (np.memmap(root / "tokens.bin", mode="r", dtype="<u4"),
                 np.load(root / "index.npy", mmap_mode="r", allow_pickle=False),
                 np.memmap(root / "docs.jsonl", mode="r", dtype=np.uint8) if self.include_metadata else None)
        self._cache[number] = value
        if len(self._cache) > 16:
            self._cache.popitem(last=False)
        return value

    def __getitem__(self, batch_index):
        if batch_index < 0 or batch_index >= len(self):
            raise IndexError(batch_index)
        ids = self.order[int(self.offsets[batch_index]):int(self.offsets[batch_index + 1])]
        tokens, positions, bounds, metadata = [], [], [0], []
        for sid in ids:
            shard, doc, start, end = map(int, self.segments[int(sid)])
            data, index, docs = self._shard(shard)
            offset, _, meta_offset, _ = map(int, index[doc])
            tokens.append(np.array(data[offset + start:offset + end], dtype=np.int64))
            positions.append(np.arange(end - start, dtype=np.int64))
            bounds.append(bounds[-1] + end - start)
            if self.include_metadata:
                meta_end = int(index[doc + 1, 2]) if doc + 1 < len(index) else len(docs)
                meta = json.loads(bytes(docs[meta_offset:meta_end]))
                meta.update(token_start=start, token_end=end)
                metadata.append(meta)
        return dict(input_ids=np.concatenate(tokens), position_ids=np.concatenate(positions),
                    cu_seqlens=np.asarray(bounds, dtype=np.int32),
                    max_seqlen=int(max(np.diff(bounds))), num_tokens=bounds[-1],
                    documents=metadata, batch_index=int(batch_index))

    def iterator(self, token_budget=None, rank=0, world_size=1, state=None):
        return BatchIterator(self, token_budget, rank, world_size, state)

    def prefetch(self, token_budget=None, rank=0, world_size=1, state=None,
                 workers=2, prefetch_factor=2, pin_memory=True):
        return PrefetchedIterator(self, token_budget, rank, world_size, state,
                                  workers, prefetch_factor, pin_memory)


class BatchIterator:
    """Resume from the NEXT unconsumed pack, not a worker's prefetched cursor.

    token_budget chooses a GLOBAL prefix, including its final complete pack.
    Increasing it preserves that prefix. Ranks stride over the same plan.
    """
    def __init__(self, dataset, token_budget=None, rank=0, world_size=1, state=None):
        if world_size < 1 or not 0 <= rank < world_size:
            raise ValueError("Invalid rank/world size")
        if token_budget is not None and token_budget < 1:
            raise ValueError("Token budget must be positive")
        self.dataset, self.rank, self.world_size = dataset, rank, world_size
        if token_budget is None:
            self.limit = len(dataset)
        else:
            self.limit = min(len(dataset), int(np.searchsorted(dataset.cumulative_tokens, token_budget)) + 1)
        self.next_batch = rank
        self.local_tokens = 0
        if state is not None:
            expected = dict(plan=dataset.identity, rank=rank, world_size=world_size)
            if any(state.get(k) != v for k, v in expected.items()):
                raise ValueError("Resume state belongs to a different plan/rank/world size")
            self.next_batch = int(state["next_batch"])
            if self.next_batch < rank or (self.next_batch - rank) % world_size:
                raise ValueError("Invalid resume cursor")
            self.local_tokens = int(state["local_tokens"])

    def __iter__(self):
        return self

    def __next__(self):
        if self.next_batch >= self.limit:
            raise StopIteration
        result = self.dataset[self.next_batch]
        self.next_batch += self.world_size
        self.local_tokens += result["num_tokens"]
        return result

    def state_dict(self):
        return dict(plan=self.dataset.identity, rank=self.rank, world_size=self.world_size,
                    next_batch=self.next_batch, local_tokens=self.local_tokens)


def as_torch(batch):
    """CPU conversion only; device transfer and attention kernels belong to training."""
    import torch
    return {k: torch.from_numpy(v) if isinstance(v, np.ndarray) else v for k, v in batch.items()}


class PrefetchedIterator(BatchIterator):
    """PyTorch workers prefetch, but checkpoint state advances only on delivery.

    Save state after consuming the returned batch (not after requesting the next
    batch). Unconsumed prefetched packs are safely fetched again after resume.
    """
    def __init__(self, dataset, token_budget=None, rank=0, world_size=1, state=None,
                 workers=2, prefetch_factor=2, pin_memory=True):
        super().__init__(dataset, token_budget, rank, world_size, state)
        if workers < 0 or prefetch_factor < 1:
            raise ValueError("Invalid prefetch settings")
        from torch.utils.data import DataLoader
        options = dict(num_workers=workers, pin_memory=pin_memory)
        if workers:
            options.update(prefetch_factor=prefetch_factor, multiprocessing_context="spawn")
        self._loader = DataLoader(dataset, batch_size=None,
                                  sampler=range(self.next_batch, self.limit, world_size), **options)
        self._iterator = iter(self._loader)

    def __next__(self):
        result = next(self._iterator)
        if int(result["batch_index"]) != self.next_batch:
            raise RuntimeError("Prefetch changed the deterministic batch order")
        self.next_batch += self.world_size
        self.local_tokens += result["num_tokens"]
        return result
