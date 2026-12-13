"""Verify the documented SGLang patch stack on pristine sources from a wheel."""

import argparse
from email.parser import BytesParser
from itertools import combinations
from pathlib import Path
import py_compile
import re
import subprocess
from tempfile import TemporaryDirectory
from zipfile import ZipFile


def verify(wheel_path):
    directory = Path(__file__).resolve().parent
    order = re.search(r"^Apply in exact order: `([^`]+)`", (directory / "README.md").read_text(), re.M)
    patches = [next(directory.glob(f"{name}_*.patch")) for name in order[1].split(" -> ")]
    targets = {
        p: set(re.findall(r"^\+\+\+ b/python/(\S+)", p.read_text(), re.M))
        for p in patches
    }
    pr14 = next(p for p in patches if p.name.startswith("pr14_"))
    if targets[pr14] != {"sglang/srt/layers/attention/flashattention_backend.py",
                         "sglang/srt/speculative/eagle_worker_v2.py"}:
        raise ValueError("PR #14 must contain only the draft-extend and prefill rotation changes")

    with ZipFile(wheel_path) as wheel:
        metadata_name, = [name for name in wheel.namelist() if name.endswith(".dist-info/METADATA")]
        metadata = BytesParser().parsebytes(wheel.read(metadata_name), headersonly=True)
        if metadata["Name"] != "sglang":
            raise ValueError("Expected an SGLang wheel")
        version = metadata["Version"]
        members = set(wheel.namelist())

        def apply(sequence, compile_files=False):
            files = set.union(*(targets[p] for p in sequence))
            with TemporaryDirectory() as tmp:
                work = Path(tmp)
                for name in files & members:
                    wheel.extract(name, work)
                for patch in sequence:
                    result = subprocess.run(
                        ["patch", "--batch", "--forward", "--fuzz=0", "-p2", "-i", str(patch)],
                        cwd=work, capture_output=True, text=True,
                    )
                    if result.returncode:
                        raise ValueError(f"SGLang {version}, {patch.name}:\n{result.stdout}{result.stderr}")
                if compile_files:
                    for name in files:
                        py_compile.compile(str(work / name), doraise=True)
                return {name: (work / name).read_bytes() for name in files}

        for patch in patches:
            apply([patch])
        stacked = apply(patches, compile_files=True)
        pairs = [(a, b) for a, b in combinations(patches, 2) if targets[a] & targets[b]]
        for a, b in pairs:
            if apply([a, b]) != apply([b, a]):
                raise ValueError(f"Apply order changes output for {a.name} and {b.name}")
    print(f"SGLang {version}: {len(patches)} patches individually and stacked, "
          f"{len(stacked)} files compiled, {len(pairs)} overlapping pairs commute.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wheel", type=Path)
    verify(parser.parse_args().wheel)
