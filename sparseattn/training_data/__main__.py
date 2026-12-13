import argparse
import json

from .source import DATASET, REVISION, discover, discover_subset, sample


def main():
    parser = argparse.ArgumentParser(description="Longmino text → token cache → independent-document batches")
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("longmino", help="Sample the official OLMo 3 7B stage-3 training stream")
    p.add_argument("--output", required=True)
    p.add_argument("--fraction", type=float, required=True)
    p.add_argument("--min-fraction", type=float, default=0.0,
                   help="Exclude blocks selected at <= min-fraction under the same seed for disjoint continuation")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--decoder", help="Local pinned Dolma tokenizer.json")
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--split-seed", type=int, default=29)
    p.add_argument("--validation-fraction", type=float, default=.05)
    p = commands.add_parser("catalog", help="Pin the complete HF file inventory; no text download")
    p.add_argument("--output", required=True)
    p.add_argument("--dataset", default=DATASET)
    p.add_argument("--revision", default=REVISION)
    p.add_argument("--source-regex", help="Pin only data/<source>/ directories matching this regex (subset catalog)")
    p.add_argument("--files-per-source", type=int, help="With --source-regex: shards per source, chosen by seeded hash")
    p.add_argument("--select-seed", type=int, default=17)
    p.add_argument("--min-bytes", type=int, default=1024, help="With --source-regex: skip smaller (empty) shards")
    p = commands.add_parser("mirror", help="Download and verify one reusable compressed copy; no tokenization")
    p.add_argument("--catalog", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--reserve-gib", type=float, default=100)
    p.add_argument("--max-files", type=int, help="Bound a transfer pilot; rerun without this limit to complete")
    p = commands.add_parser("sample", help="Scan ALL catalog shards; sample complete documents by hash")
    p.add_argument("--catalog", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--fraction", required=True, type=float)
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--validation-fraction", type=float, default=.01)
    p.add_argument("--split-seed", type=int, default=29)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--local-root", help="Already downloaded HF layout; avoids network")
    p.add_argument("--cache-dir")
    p = commands.add_parser("tokenize", help="Encode full documents with a chosen tokenizer; no truncation")
    p.add_argument("--raw", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--tokenizer", required=True)
    p.add_argument("--revision")
    p.add_argument("--special-tokens", required=True, choices=["source-eos", "none", "eos", "bos-eos", "tokenizer"])
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--batch-size", type=int, default=8)
    p = commands.add_parser("plan", help="Build a deterministic finite packing plan")
    p.add_argument("--corpus", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--max-tokens", default=65536, type=int)
    p.add_argument("--seed", type=int, default=34521)
    p.add_argument("--split", choices=["train", "validation"], default="train")
    p = commands.add_parser("inspect", help="Read a bounded prefix and report actual source/token/history counts")
    p.add_argument("--corpus", required=True)
    p.add_argument("--plan", required=True)
    p.add_argument("--batches", type=int, default=10)
    args = parser.parse_args()
    if args.command == "longmino":
        from .longmino import sample_official
        result = sample_official(args.output, args.fraction, args.seed, args.validation_fraction,
                                 args.split_seed, args.workers, args.decoder, args.min_fraction)["counts"]
    elif args.command == "catalog":
        if args.source_regex:
            result = discover_subset(args.output, args.dataset, args.revision, args.source_regex,
                                     args.files_per_source, args.select_seed, args.min_bytes)
        else:
            result = discover(args.output, args.dataset, args.revision)
        result = dict(revision=result["revision"], files=len(result["files"]),
                      bytes=sum(f["bytes"] for f in result["files"]))
    elif args.command == "mirror":
        from .mirror import mirror
        result = mirror(args.catalog, args.output, args.workers, int(args.reserve_gib * 2**30), args.max_files)
    elif args.command == "sample":
        result = sample(args.catalog, args.output, args.fraction, args.seed,
                        args.validation_fraction, args.split_seed, args.workers, args.local_root, args.cache_dir)
        result = result["counts"]
    elif args.command == "tokenize":
        from .encode import tokenize
        result = tokenize(args.raw, args.output, args.tokenizer, args.revision,
                          args.special_tokens, args.workers, args.batch_size)["counts"]
    elif args.command == "plan":
        from .batches import make_plan
        result = make_plan(args.corpus, args.output, args.max_tokens, args.seed, args.split)["stats"]
    else:
        from .batches import PackedDataset
        if args.batches < 1:
            parser.error("--batches must be positive")
        dataset = PackedDataset(args.corpus, args.plan)
        result = dict(batches=min(args.batches, len(dataset)), tokens=0, sources={}, history_queries={})
        for i in range(result["batches"]):
            batch = dataset[i]
            result["tokens"] += batch["num_tokens"]
            for doc in batch["documents"]:
                length = doc["token_end"] - doc["token_start"]
                result["sources"][doc["source"]] = result["sources"].get(doc["source"], 0) + length
                for k in (2048, 8192, 16384, 32768, 65536, 98304):
                    # Eligible causal keys include self; count queries with > k such keys.
                    result["history_queries"][str(k)] = result["history_queries"].get(str(k), 0) + max(0, length - k)
        result["plan_stats"] = dataset.plan["stats"]
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
