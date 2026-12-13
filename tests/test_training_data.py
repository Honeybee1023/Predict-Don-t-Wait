"""Scientific semantics: selection, boundaries, coverage, mixture, and resume."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import zstandard

from sparseattn.training_data.source import digest, file_hash, sample, write_json
from sparseattn.training_data.encode import tokenize
from sparseattn.training_data.batches import PackedDataset, as_torch, make_plan


class DataTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.upstream = self.root / "upstream"
        self.files = []
        self.expected = []
        for source in ("short", "long"):
            for shard in range(3):
                rows = []
                for i in range(40):
                    text = ("alpha " * (3 if source == "short" else 31)) + f"{shard}-{i}"
                    rows.append(dict(id=f"{source}-{shard}-{i}", text=text, metadata={"source": source}))
                    self.expected.append(text)
                self.add_shard(source, shard, rows)
        write_json(self.root / "catalog.json", dict(format=1, repo="fixture", revision="fixed",
                                                    scope="fixture", files=self.files))
        self.tokenizer = self.root / "tokenizer-a"
        self.make_tokenizer(self.tokenizer)

    def add_shard(self, source, number, rows):
        name = f"data/{source}/{number}.jsonl.zst"
        path = self.upstream / name
        path.parent.mkdir(parents=True, exist_ok=True)
        raw = "".join(json.dumps(row) + "\n" for row in rows).encode()
        path.write_bytes(zstandard.ZstdCompressor().compress(raw))
        self.files.append(dict(path=name, source=source, bytes=path.stat().st_size, sha256=file_hash(path)))

    def make_tokenizer(self, path, byte_level=False):
        from tokenizers import Tokenizer, models, pre_tokenizers
        from transformers import PreTrainedTokenizerFast
        if byte_level:
            vocabulary = {c: i + 3 for i, c in enumerate(sorted(pre_tokenizers.ByteLevel.alphabet()))}
            backend = Tokenizer(models.BPE(vocab={"[UNK]": 0, "[BOS]": 1, "[EOS]": 2, **vocabulary}, merges=[], unk_token="[UNK]"))
            backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        else:
            backend = Tokenizer(models.WordLevel({"[UNK]": 0, "[BOS]": 1, "[EOS]": 2, "alpha": 3}, unk_token="[UNK]"))
            backend.pre_tokenizer = pre_tokenizers.Whitespace()
        tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]",
                                           bos_token="[BOS]", eos_token="[EOS]")
        tokenizer.save_pretrained(path)
        return tokenizer

    def prepare(self, fraction=1, validation=0, output="raw", workers=1):
        return sample(self.root / "catalog.json", self.root / output, fraction,
                      validation_fraction=validation, local_root=self.upstream, workers=workers)

    def encode(self, output="encoded", policy="eos", workers=1):
        return tokenize(self.root / "raw", self.root / output, str(self.tokenizer),
                        policy=policy, workers=workers)

    def texts(self, folder):
        return [json.loads(line) for p in sorted((self.root / folder / "shards").glob("*.jsonl"))
                for line in p.read_text().splitlines()]

    def test_official_span_crossing_sample_block_and_missing_eos(self):
        import gzip
        from unittest.mock import Mock, patch
        from requests import Response
        from olmo_core.data import DataMix
        from sparseattn.training_data import longmino

        def response(code, headers, data=b""):
            result = Response()
            result.status_code, result.headers, result._content = code, headers, data
            return result

        # The second record starts in selected block 0 and ends in unselected block 1.
        ids = np.array([3, longmino.EOS, 3, 3, 3, 3, 3, longmino.EOS], dtype="<u4")
        rows = b"0,2,doc1,/source/a,1\n2,7,doc2,/source/a,2\n7,8,doc3,/source/a,3\n"
        session = Mock()
        session.head.return_value = response(200, {"Content-Length": "32", "ETag": "v1"})
        session.get.side_effect = [
            response(200, {}, gzip.compress(rows)),
            response(206, {"Content-Range": "bytes 0-27/32", "ETag": "v1"}, ids[:7].tobytes())]
        decoder = self.tokenizer / "tokenizer.json"
        select = lambda key, seed, fraction: isinstance(key, list) and key[1] == 0
        with patch.object(DataMix, "build", return_value=(["https://example/000001.npy"], [])), \
             patch.object(longmino, "BLOCK", 4), patch.object(longmino, "DECODER_SHA", file_hash(decoder)), \
             patch.object(longmino, "http", return_value=session), patch.object(longmino, "selected", select):
            data = longmino.sample_official(self.root/"raw", .5, workers=1, decoder_path=decoder)
        self.assertEqual(data["counts"], {"train":2,"validation":0})
        self.encode(policy="source-eos")
        make_plan(self.root/"encoded", self.root/"plan", 64)
        batch = PackedDataset(self.root/"encoded", self.root/"plan")[0]
        actual = {d["id"]: batch["input_ids"][a:b].tolist()
                  for d,a,b in zip(batch["documents"], batch["cu_seqlens"], batch["cu_seqlens"][1:])}
        self.assertEqual(actual, {"doc1":[3,2],"doc2":[3]*5})

    def test_hash_sample_nested_independent_of_workers_and_split(self):
        self.prepare(.3, .2, "small", workers=2)
        self.prepare(.6, .2, "large")
        self.prepare(.3, .2, "again")
        small, large, again = (self.texts(x) for x in ("small", "large", "again"))
        self.assertEqual(small, again)
        a, b = ({r["text_sha256"] for r in rows} for rows in (small, large))
        self.assertTrue(a < b)
        self.assertEqual({r["source"] for r in small}, {"short", "long"})
        for r in small:
            self.assertEqual(r["split"], next(x["split"] for x in large if x["text_sha256"] == r["text_sha256"]))
        train = {r["text_sha256"] for r in large if r["split"] == "train"}
        valid = {r["text_sha256"] for r in large if r["split"] == "validation"}
        self.assertFalse(train & valid)

    def test_duplicates_preserve_multiplicity_and_share_split(self):
        self.add_shard("duplicate", 0, [dict(text=self.expected[0], id="different-id")])
        write_json(self.root / "catalog.json", dict(repo="fixture", revision="fixed", files=self.files))
        self.prepare(validation=.5)
        rows = [r for r in self.texts("raw") if r["text"] == self.expected[0]]
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["split"], rows[1]["split"])

    def test_resume_checks_configuration_and_corruption(self):
        result = self.prepare()
        self.assertEqual(result, self.prepare(workers=2))
        with self.assertRaisesRegex(ValueError, "Different data configuration"):
            self.prepare(.5)
        path = self.root / "raw" / result["files"][0]["path"]
        path.write_text("broken")
        with self.assertRaisesRegex(ValueError, "Corrupt sampled shard"):
            self.prepare()

    def test_incomplete_source_never_publishes_complete_manifest(self):
        (self.upstream / self.files[-1]["path"]).unlink()
        with self.assertRaises(FileNotFoundError):
            self.prepare()
        self.assertFalse((self.root / "raw/manifest.json").exists())
        self.assertTrue(list((self.root / "raw/shards").glob("*.done.json")))

    def test_retokenize_same_text_and_no_implicit_truncation(self):
        self.prepare()
        a = self.encode()
        self.assertEqual(a, self.encode())
        other = self.root / "tokenizer-b"
        self.make_tokenizer(other, byte_level=True)
        b = tokenize(self.root / "raw", self.root / "encoded-b", str(other), policy="none")
        self.assertEqual(a["counts"]["train"]["documents"], 240)
        self.assertGreater(b["counts"]["train"]["tokens"], a["counts"]["train"]["tokens"])
        with self.assertRaisesRegex(ValueError, "Different data configuration"):
            tokenize(self.root / "raw", self.root / "encoded", str(other), policy="none")

    def test_packing_conserves_every_token_and_resets_boundaries(self):
        self.prepare()
        encoded = self.encode()
        result = make_plan(self.root / "encoded", self.root / "plan", 64)
        self.assertEqual(result["stats"]["tokens"], encoded["counts"]["train"]["tokens"])
        dataset = PackedDataset(self.root / "encoded", self.root / "plan")
        seen = set()
        for batch in dataset.iterator():
            bounds = batch["cu_seqlens"]
            self.assertEqual(bounds[0], 0)
            self.assertEqual(bounds[-1], len(batch["input_ids"]))
            self.assertLessEqual(batch["num_tokens"], 64)
            for meta, a, b in zip(batch["documents"], bounds[:-1], bounds[1:]):
                self.assertEqual(batch["position_ids"][a:b].tolist(), list(range(int(b - a))))
                self.assertEqual(batch["input_ids"][b - 1], 2)  # EOS once per whole document.
                key = (meta["source_path"], meta["source_line"])
                self.assertNotIn(key, seen)
                seen.add(key)
        self.assertEqual(len(seen), 240)
        tensor_batch = as_torch(dataset[0])
        self.assertEqual(str(tensor_batch["cu_seqlens"].dtype), "torch.int32")
        self.assertEqual(str(tensor_batch["input_ids"].dtype), "torch.int64")

    def test_overlong_documents_keep_one_prefix(self):
        self.prepare()
        self.encode()
        result = make_plan(self.root / "encoded", self.root / "plan", 16)
        dataset = PackedDataset(self.root / "encoded", self.root / "plan")
        recovered = {}
        for batch in dataset.iterator():
            for meta, a, b in zip(batch["documents"], batch["cu_seqlens"][:-1], batch["cu_seqlens"][1:]):
                key = (meta["source_path"], meta["source_line"])
                recovered.setdefault(key, []).append((meta["token_start"], batch["input_ids"][a:b].tolist()))
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(self.tokenizer)
        for row in self.texts("raw"):
            chunks = sorted(recovered[(row["source_path"], row["source_line"])])
            ids = [token for _, chunk in chunks for token in chunk]
            self.assertEqual(len(chunks), 1)
            self.assertEqual(ids, (tokenizer.encode(row["text"], add_special_tokens=False) + [2])[:16])
        self.assertGreater(result["stats"]["truncated_documents"], 0)

    def test_resume_budget_extension_and_disjoint_ranks(self):
        self.prepare()
        self.encode()
        make_plan(self.root / "encoded", self.root / "plan", 64)
        dataset = PackedDataset(self.root / "encoded", self.root / "plan")
        iterator = dataset.iterator(token_budget=130)
        first = list(iterator)
        state = json.loads(json.dumps(iterator.state_dict()))
        self.assertGreaterEqual(state["local_tokens"], 130)
        self.assertLess(state["local_tokens"], 194)
        resumed = list(dataset.iterator(state=state))
        self.assertEqual([b["batch_index"] for b in first + resumed], list(range(len(dataset))))
        for actual, expected in zip(resumed, list(dataset.iterator())[len(first):]):
            np.testing.assert_array_equal(actual["input_ids"], expected["input_ids"])
        ranks = [{b["batch_index"] for b in dataset.iterator(rank=r, world_size=3)} for r in range(3)]
        self.assertEqual(set.union(*ranks), set(range(len(dataset))))
        self.assertEqual(sum(map(len, ranks)), len(dataset))
        with self.assertRaisesRegex(ValueError, "different plan/rank"):
            dataset.iterator(rank=1, world_size=3, state=state)

    def test_plan_matches_official_packer_and_binds_length(self):
        import random
        from olmo_core.data.utils import InstancePacker
        self.prepare()
        self.encode()
        corpus = self.root / "encoded"
        make_plan(corpus, self.root / "plan", 64)
        dataset = PackedDataset(corpus, self.root / "plan")
        shards = list(range(len(dataset.manifest["files"])))
        random.Random(123).shuffle(shards)
        lengths, references = [], []
        for shard in shards:
            index = np.load(corpus / dataset.manifest["files"][shard]["path"] / "index.npy")
            for doc, (_, n, _, _) in enumerate(index):
                lengths.append(min(int(n), 64))
                references.append((shard, doc))
        ends = np.cumsum(lengths)
        starts = ends - lengths
        bins, spans, _ = InstancePacker(64).pack_documents(np.column_stack((starts, ends)))
        expected = [tuple(references[i] for i in np.searchsorted(starts, spans[ids, 0])) for ids in bins]
        actual = []
        for a, b in zip(dataset.offsets[:-1], dataset.offsets[1:]):
            actual.append(tuple(map(tuple, dataset.segments[dataset.order[a:b], :2].tolist())))
        self.assertCountEqual(actual, expected)
        with self.assertRaisesRegex(ValueError, "different configuration"):
            make_plan(corpus, self.root / "plan", 63)

    def test_parallel_encoding_same_content(self):
        self.prepare()
        a = self.encode()
        b = self.encode("encoded-parallel", workers=2)
        self.assertEqual(a, b)

    def test_prefetch_resume_commits_delivered_not_queued_batches(self):
        self.prepare()
        self.encode()
        make_plan(self.root / "encoded", self.root / "plan", 64)
        dataset = PackedDataset(self.root / "encoded", self.root / "plan", include_metadata=False)
        stream = dataset.prefetch(workers=2, prefetch_factor=3, pin_memory=False)
        first = next(stream)
        self.assertEqual(first["documents"], [])
        state = json.loads(json.dumps(stream.state_dict()))
        self.assertEqual(state["next_batch"], 1)
        restarted = dataset.prefetch(state=state, workers=0, pin_memory=False)
        for actual in restarted:
            expected = dataset[actual["batch_index"]]
            np.testing.assert_array_equal(actual["input_ids"].numpy(), expected["input_ids"])
        self.assertEqual(restarted.state_dict()["local_tokens"], dataset.plan["stats"]["tokens"])

    def test_mirror_partial_resume_and_single_copy(self):
        from unittest.mock import patch
        from sparseattn.training_data.mirror import mirror
        import shutil
        calls = []
        def download(repo, filename, **kwargs):
            calls.append(filename)
            dst = Path(kwargs["local_dir"]) / filename
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(self.upstream / filename, dst)
            return str(dst)
        output = self.root / "mirror"
        with patch("huggingface_hub.hf_hub_download", side_effect=download):
            result = mirror(self.root / "catalog.json", output, workers=2, reserve_bytes=0, max_files=2)
            self.assertEqual(result["status"], "partial")
            self.assertFalse((output / "manifest.json").exists())
            result = mirror(self.root / "catalog.json", output, workers=2, reserve_bytes=0)
            self.assertEqual(result["status"], "complete")
            self.assertEqual(len(calls), len(self.files))
            mirror(self.root / "catalog.json", output, workers=2, reserve_bytes=0)
            self.assertEqual(len(calls), len(self.files))
            damaged = output / self.files[0]["path"]
            damaged.write_bytes(b"damaged")
            mirror(self.root / "catalog.json", output, workers=2, reserve_bytes=0)
            self.assertEqual(len(calls), len(self.files) + 1)

    def test_mirror_transient_failure_retries_and_verifies_before_completion(self):
        from unittest.mock import patch
        from sparseattn.training_data.mirror import mirror
        import shutil
        attempts = {}
        def flaky_download(repo, filename, **kwargs):
            attempts[filename] = attempts.get(filename, 0) + 1
            if attempts[filename] == 1:
                raise TimeoutError("simulated interrupted transfer")
            self.assertTrue(kwargs["force_download"])
            dst = Path(kwargs["local_dir"]) / filename
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(self.upstream / filename, dst)
            return str(dst)
        output = self.root / "mirror"
        with patch("huggingface_hub.hf_hub_download", side_effect=flaky_download), patch("time.sleep"):
            result = mirror(self.root / "catalog.json", output, workers=2, reserve_bytes=0)
        self.assertEqual(result["status"], "complete")
        self.assertEqual(set(attempts.values()), {2})
        for item in self.files:
            self.assertEqual(file_hash(output / item["path"]), item["sha256"])


if __name__ == "__main__":
    unittest.main()
