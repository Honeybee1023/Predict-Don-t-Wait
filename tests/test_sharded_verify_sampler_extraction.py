"""Pure-CPU verification tests for extracting `sglang_sharded_verify_sampler.py`.

Validates:
1. Clean import of `sparseattn.decode.sglang_sharded_verify_sampler` with ZERO
   imports from `sglang_qwen38_sparse` or any sparse-indexer module (both runtime
   `sys.modules` and full AST scan including lazy imports).
2. Exact object identity (`is`) for every re-exported function and class between
   `sglang_qwen38_fastpath` and `sglang_sharded_verify_sampler`.
3. Shared mutable module globals (`_IN_DE_GRAPH_CAPTURE`, `_LAST_DE_CAPTURE_PRUNED`)
   stay unified across both modules with zero split global state.
4. `py_compile` hygiene on both modules.
"""

from __future__ import annotations

import ast
from contextlib import contextmanager
import importlib
import py_compile
import sys
import types
from pathlib import Path
from typing import Any, Iterator

REPO_ROOT = Path(__file__).resolve().parent.parent
DECODE_DIR = REPO_ROOT / "sparseattn" / "decode"
SHARDED_VERIFY_PY = DECODE_DIR / "sglang_sharded_verify_sampler.py"
FASTPATH_PY = DECODE_DIR / "sglang_qwen38_fastpath.py"

EXPECTED_REEXPORTED_CALLABLES_AND_CLASSES = (
    "_sharded_argmax_partial_kernel",
    "_sharded_argmax_pack_splits_kernel",
    "_sharded_argmax_finalize_kernel",
    "_fused_chain_greedy_verify_kernel",
    "sharded_argmax_allgather",
    "_ShardedArgmaxProxy",
    "_PreSelectedDraftLogits",
    "_patch_mtp_draft_topk1_postprocess",
    "_patch_mtp_module",
    "_fused_mtp_dual_gemma_rmsnorm_cat_masked_kernel",
    "fused_mtp_dual_gemma_rmsnorm_cat_any_slice",
    "_pack_local_topk_fp32_kernel",
    "_local_shard_lse_kernel",
    "_pack_local_topk_lse_fp32_kernel",
    "_fused_chain_target_only_verify_from_topk_kernel",
    "_patch_target_logits_processors_in_tree",
    "_apply_broadcast_vocab_mods_inplace_kernel",
    "apply_broadcast_vocab_mods_inplace",
    "_patch_eagle_verify_sampler",
    "_patch_de_graph_wrapper",
    "_patch_eagle_draft_extend_cuda_graph",
)

EXPECTED_LIVE_GLOBALS = (
    "_IN_DE_GRAPH_CAPTURE",
    "_LAST_DE_CAPTURE_PRUNED",
)


@contextmanager
def _scoped_import_env() -> Iterator[None]:
    """Provide minimal torch/triton stubs on CPU-only hosts and restore `sys.modules`."""
    saved: dict[str, Any] = {}
    added: list[str] = []

    def _install(name: str, mod: Any) -> None:
        if name in sys.modules:
            saved.setdefault(name, sys.modules[name])
        else:
            added.append(name)
        sys.modules[name] = mod

    if "torch" not in sys.modules:
        try:
            import torch  # noqa: F401
        except ImportError:
            fake_torch = types.ModuleType("torch")

            class _FakeTensor:
                pass

            fake_torch.Tensor = _FakeTensor  # type: ignore[attr-defined]
            fake_torch.bfloat16 = "bfloat16"  # type: ignore[attr-defined]
            fake_torch.float16 = "float16"  # type: ignore[attr-defined]
            fake_torch.float32 = "float32"  # type: ignore[attr-defined]
            fake_torch.int32 = "int32"  # type: ignore[attr-defined]
            fake_torch.int64 = "int64"  # type: ignore[attr-defined]
            fake_torch.bool = "bool"  # type: ignore[attr-defined]
            fake_torch.no_grad = lambda: (lambda fn: fn)  # type: ignore[attr-defined]
            fake_torch.cuda = types.SimpleNamespace(is_available=lambda: False)  # type: ignore[attr-defined]
            fake_nn = types.ModuleType("torch.nn")
            fake_nn.Module = object  # type: ignore[attr-defined]
            fake_nn.Parameter = _FakeTensor  # type: ignore[attr-defined]
            fake_nn_f = types.ModuleType("torch.nn.functional")
            fake_nn.functional = fake_nn_f  # type: ignore[attr-defined]
            fake_torch.nn = fake_nn  # type: ignore[attr-defined]
            _install("torch", fake_torch)
            _install("torch.nn", fake_nn)
            _install("torch.nn.functional", fake_nn_f)

    if "triton" not in sys.modules:
        try:
            import triton  # noqa: F401
        except ImportError:
            fake_tl = types.ModuleType("triton.language")
            fake_tl.constexpr = Any  # type: ignore[attr-defined]
            fake_triton = types.ModuleType("triton")
            fake_triton.jit = lambda fn=None, **_kw: (fn if fn is not None else (lambda f: f))  # type: ignore[attr-defined]
            fake_triton.autotune = lambda **_kw: (lambda f: f)  # type: ignore[attr-defined]
            fake_triton.Config = lambda *a, **kw: None  # type: ignore[attr-defined]
            fake_triton.cdiv = lambda a, b: (a + b - 1) // b  # type: ignore[attr-defined]
            fake_triton.next_power_of_2 = lambda n: 1 << max(0, int(n) - 1).bit_length()  # type: ignore[attr-defined]
            fake_triton.language = fake_tl  # type: ignore[attr-defined]
            _install("triton", fake_triton)
            _install("triton.language", fake_tl)

    fresh_targets = (
        "sparseattn.decode.sglang_sharded_verify_sampler",
        "sparseattn.decode.sglang_qwen38_fastpath",
    )
    for mod_name in fresh_targets:
        if mod_name in sys.modules:
            saved.setdefault(mod_name, sys.modules.pop(mod_name))
        elif mod_name not in added:
            added.append(mod_name)

    try:
        yield
    finally:
        for name in list(added) + list(fresh_targets):
            if name not in saved:
                sys.modules.pop(name, None)
        for name, mod in saved.items():
            sys.modules[name] = mod


def test_py_compile_extracted_modules() -> None:
    py_compile.compile(str(SHARDED_VERIFY_PY), doraise=True)
    py_compile.compile(str(FASTPATH_PY), doraise=True)


def test_clean_import_with_zero_sparse_indexer_imports() -> None:
    # 1) Full AST scan (including lazy function-local imports)
    src = SHARDED_VERIFY_PY.read_text(encoding="utf-8")
    tree = ast.parse(src)
    imported_modules: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported_modules.append(alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                imported_modules.append(node.module)
                for alias in node.names:
                    imported_modules.append(f"{node.module}.{alias.name}")

    forbidden_substrings = (
        "sglang_qwen38_sparse",
        "sparseattn.indexer",
        "v2_decode_kernels",
        "fast_selector",
        "dpkv_tp_engine",
        "c2f_topk",
        "wgmma_p64",
        "sparse_gqa",
    )
    for mod_name in imported_modules:
        for bad in forbidden_substrings:
            assert bad not in mod_name, (
                f"Forbidden sparse-indexer import {mod_name!r} found in {SHARDED_VERIFY_PY.name}"
            )

    # 2) Runtime import check: importing sglang_sharded_verify_sampler does NOT load sparse modules
    with _scoped_import_env():
        assert "sparseattn.decode.sglang_qwen38_sparse" not in sys.modules
        sv = importlib.import_module("sparseattn.decode.sglang_sharded_verify_sampler")
        assert sv is not None
        assert "sparseattn.decode.sglang_qwen38_sparse" not in sys.modules
        for loaded_name in sys.modules:
            assert "sglang_qwen38_sparse" not in loaded_name
            assert not loaded_name.startswith("sparseattn.indexer")


def test_reexport_object_identity_and_all_coverage() -> None:
    with _scoped_import_env():
        sv = importlib.import_module("sparseattn.decode.sglang_sharded_verify_sampler")
        fp = importlib.import_module("sparseattn.decode.sglang_qwen38_fastpath")

        expected_all = set(EXPECTED_REEXPORTED_CALLABLES_AND_CLASSES) | set(EXPECTED_LIVE_GLOBALS)
        assert set(sv.__all__) == expected_all

        for name in EXPECTED_REEXPORTED_CALLABLES_AND_CLASSES:
            sv_obj = getattr(sv, name)
            fp_obj = getattr(fp, name)
            assert fp_obj is sv_obj, (
                f"Re-export identity mismatch for {name}: fastpath={fp_obj!r} vs sharded_verify={sv_obj!r}"
            )


def test_shared_de_graph_capture_globals_no_split_state() -> None:
    with _scoped_import_env():
        sv = importlib.import_module("sparseattn.decode.sglang_sharded_verify_sampler")
        fp = importlib.import_module("sparseattn.decode.sglang_qwen38_fastpath")

        # Initial values match identically
        for name in EXPECTED_LIVE_GLOBALS:
            assert getattr(fp, name) is getattr(sv, name)
            assert getattr(fp, name) is False

        # Mutating in sglang_sharded_verify_sampler is immediately observed on sglang_qwen38_fastpath
        sv._IN_DE_GRAPH_CAPTURE = True
        sv._LAST_DE_CAPTURE_PRUNED = True
        try:
            assert fp._IN_DE_GRAPH_CAPTURE is True
            assert fp._LAST_DE_CAPTURE_PRUNED is True
            assert fp._IN_DE_GRAPH_CAPTURE is sv._IN_DE_GRAPH_CAPTURE
            assert fp._LAST_DE_CAPTURE_PRUNED is sv._LAST_DE_CAPTURE_PRUNED
        finally:
            sv._IN_DE_GRAPH_CAPTURE = False
            sv._LAST_DE_CAPTURE_PRUNED = False

        assert fp._IN_DE_GRAPH_CAPTURE is False
        assert fp._LAST_DE_CAPTURE_PRUNED is False


def test_verify_stall_breadcrumb_event_generations_and_idle(monkeypatch):
    with _scoped_import_env():
        sv = importlib.import_module("sparseattn.decode.sglang_sharded_verify_sampler")

        class Event:
            def __init__(self, *, enable_timing):
                assert not enable_timing
                self.queries = 0
                self.records = 0
                self.ready = False

            def record(self):
                self.records += 1

            def query(self):
                self.queries += 1
                if isinstance(self.ready, Exception):
                    raise self.ready
                return self.ready

        monkeypatch.setattr(sv.torch.cuda, "Event", Event, raising=False)
        tracker = sv._VerifyStageBreadcrumb(rank=3, threshold=90)
        tracker.begin(bs=8, n_rows=32, is_sharded=True)
        tracker.state["k_cap"] = 20
        for stage in ("post_topk", "post_pack", "post_gather"):
            tracker.record(stage)
        tracker.finish(tracker.state)
        start = tracker.state["ts_mono"]
        assert tracker.stall_line(start + 89) is None
        assert all(ev.queries == 0 and ev.records == 1 for ev in tracker.events.values())
        for stage in ("post_graph", "post_topk", "post_pack"):
            tracker.events[stage].ready = True
        line = tracker.stall_line(start + 90)
        assert "rank=3 pid=" in line and "step=1 bs=8 n_rows=32 k_cap=20 is_sharded=True" in line
        assert "elapsed_s=90.0 post_graph=True post_topk=True post_pack=True post_gather=False post_verify=False" in line
        assert tracker.stall_line(start + 105) is None

        # Stall inside final broadcast (or Greedy A / Radix Top-P) after host return must NOT be suppressed.
        tracker.begin(bs=4, n_rows=16, is_sharded=True)
        tracker.events["post_graph"].ready = True
        tracker.events["post_verify"].ready = False
        tracker.finish(tracker.state)
        line = tracker.stall_line(tracker.state["ts_mono"] + 91)
        assert "step=2 bs=4" in line and "post_graph=True post_topk=unrecorded post_pack=unrecorded post_gather=unrecorded post_verify=False" in line

        tracker.begin(bs=10, n_rows=40, is_sharded=True)
        tracker.events["post_graph"].ready = RuntimeError("driver")
        line = tracker.stall_line(tracker.state["ts_mono"] + 91)
        assert "step=3 bs=10" in line and "post_graph=query_error(RuntimeError)" in line
        assert "post_topk=unrecorded post_pack=unrecorded post_gather=unrecorded post_verify=unrecorded" in line
        assert tracker.events["post_gather"].queries == 1

        tracker.begin(bs=1, n_rows=4, is_sharded=False)
        tracker.events["post_graph"].ready = True
        tracker.events["post_verify"].ready = True
        tracker.finish(tracker.state)
        assert tracker.stall_line(tracker.state["ts_mono"] + 120) is None
