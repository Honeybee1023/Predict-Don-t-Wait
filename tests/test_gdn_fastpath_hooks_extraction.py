"""Pure-CPU verification tests for extracting `sglang_gdn_fastpath_hooks.py`.

Validates:
1. Clean import of `sparseattn.decode.sglang_gdn_fastpath_hooks` with ZERO
   imports from `sglang_qwen38_sparse`, `sglang_qwen38_fastpath`, or any
   sparse-indexer module (both runtime `sys.modules` and full AST scan
   including lazy function-local imports).
2. Exact object identity (`is`) for every re-exported callable, kernel, and
   constant between `sglang_qwen38_fastpath` and `sglang_gdn_fastpath_hooks`,
   with complete `__all__` coverage.
3. Shared mutable module globals (`_FASTPATH_CUDA_LIB`, `_FASTPATH_CUDA_TRIED`,
   `_LOGGED_FIRST_CONV1D_CUDA`, `_LOGGED_FIRST_RMSNORM_CUDA`,
   `_POST_GDN_INPUT_PROJ_HOOK`, `_POST_GDN_CORE_HOOK`,
   `_ZEROCOPY_GDN_VERIFY_ACTIVE`, `_ZEROCOPY_GDN_HOOKS_INSTALLED`) stay
   unified across both modules with zero split global state.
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
GDN_HOOKS_PY = DECODE_DIR / "sglang_gdn_fastpath_hooks.py"
FASTPATH_PY = DECODE_DIR / "sglang_qwen38_fastpath.py"

EXPECTED_REEXPORTED_SYMBOLS = (
    "_get_fastpath_cuda_lib",
    "_fused_single_qkvzba_split_kernel",
    "fused_single_qkvzba_split",
    "set_post_gdn_input_proj_hook",
    "set_post_gdn_core_hook",
    "_fuse_gdn_modules_in_tree",
    "_rms_norm_gated_strided_z_kernel",
    "rms_norm_gated_strided_z",
    "_fast_causal_conv1d_verify_w4_silu_kernel",
    "fast_causal_conv1d_verify_w4_silu",
    "_install_zerocopy_gdn_verify_hooks",
    "_patch_gdn_replayssm_fold",
    "_FAST_BA_TUPLE_LINEAR_CLASSES",
    "_patch_gdn_fast_ba_in_tree",
    "_patch_gdn_track_fold_v2",
    "dispatch_gdn_track_fold_v2",
)

EXPECTED_LIVE_GLOBALS = (
    "_FASTPATH_CUDA_LIB",
    "_FASTPATH_CUDA_TRIED",
    "_LOGGED_FIRST_CONV1D_CUDA",
    "_LOGGED_FIRST_RMSNORM_CUDA",
    "_POST_GDN_INPUT_PROJ_HOOK",
    "_POST_GDN_CORE_HOOK",
    "_ZEROCOPY_GDN_VERIFY_ACTIVE",
    "_ZEROCOPY_GDN_HOOKS_INSTALLED",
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
            fake_torch.float8_e4m3fn = "float8_e4m3fn"  # type: ignore[attr-defined]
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
        "sparseattn.decode.sglang_gdn_fastpath_hooks",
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


def test_py_compile_extracted_gdn_modules() -> None:
    py_compile.compile(str(GDN_HOOKS_PY), doraise=True)
    py_compile.compile(str(FASTPATH_PY), doraise=True)


def test_clean_import_with_zero_sparse_indexer_imports() -> None:
    # 1) Full AST scan (including lazy function-local imports)
    src = GDN_HOOKS_PY.read_text(encoding="utf-8")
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
        "sglang_qwen38_fastpath",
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
                f"Forbidden import {mod_name!r} found in {GDN_HOOKS_PY.name}"
            )

    # 2) Runtime import check: importing sglang_gdn_fastpath_hooks does NOT load sparse modules or fastpath
    with _scoped_import_env():
        assert "sparseattn.decode.sglang_qwen38_sparse" not in sys.modules
        assert "sparseattn.decode.sglang_qwen38_fastpath" not in sys.modules
        gdn = importlib.import_module("sparseattn.decode.sglang_gdn_fastpath_hooks")
        assert gdn is not None
        assert "sparseattn.decode.sglang_qwen38_sparse" not in sys.modules
        assert "sparseattn.decode.sglang_qwen38_fastpath" not in sys.modules
        for loaded_name in sys.modules:
            assert "sglang_qwen38_sparse" not in loaded_name
            assert not loaded_name.startswith("sparseattn.indexer")


def test_reexport_object_identity_and_all_coverage() -> None:
    with _scoped_import_env():
        gdn = importlib.import_module("sparseattn.decode.sglang_gdn_fastpath_hooks")
        fp = importlib.import_module("sparseattn.decode.sglang_qwen38_fastpath")

        expected_all = set(EXPECTED_REEXPORTED_SYMBOLS) | set(EXPECTED_LIVE_GLOBALS)
        assert set(gdn.__all__) == expected_all

        for name in EXPECTED_REEXPORTED_SYMBOLS:
            gdn_obj = getattr(gdn, name)
            fp_obj = getattr(fp, name)
            assert fp_obj is gdn_obj, (
                f"Re-export identity mismatch for {name}: fastpath={fp_obj!r} vs gdn_hooks={gdn_obj!r}"
            )


def test_shared_gdn_globals_no_split_state() -> None:
    with _scoped_import_env():
        gdn = importlib.import_module("sparseattn.decode.sglang_gdn_fastpath_hooks")
        fp = importlib.import_module("sparseattn.decode.sglang_qwen38_fastpath")

        # Initial values match identically
        for name in EXPECTED_LIVE_GLOBALS:
            assert getattr(fp, name) is getattr(gdn, name)

        # Hook setters invoked via sglang_qwen38_fastpath mutate the single source of truth in gdn_hooks
        sentinel_ip = object()
        sentinel_core = object()
        fp.set_post_gdn_input_proj_hook(sentinel_ip)
        fp.set_post_gdn_core_hook(sentinel_core)
        try:
            assert gdn._POST_GDN_INPUT_PROJ_HOOK is sentinel_ip
            assert fp._POST_GDN_INPUT_PROJ_HOOK is sentinel_ip
            assert gdn._POST_GDN_CORE_HOOK is sentinel_core
            assert fp._POST_GDN_CORE_HOOK is sentinel_core
        finally:
            fp.set_post_gdn_input_proj_hook(None)
            fp.set_post_gdn_core_hook(None)

        # Mutating other live flags in sglang_gdn_fastpath_hooks is immediately visible on sglang_qwen38_fastpath
        sentinel_lib = object()
        gdn._FASTPATH_CUDA_LIB = sentinel_lib
        gdn._FASTPATH_CUDA_TRIED = True
        gdn._LOGGED_FIRST_CONV1D_CUDA = True
        gdn._LOGGED_FIRST_RMSNORM_CUDA = True
        gdn._ZEROCOPY_GDN_VERIFY_ACTIVE = True
        gdn._ZEROCOPY_GDN_HOOKS_INSTALLED = True
        try:
            assert fp._FASTPATH_CUDA_LIB is sentinel_lib
            assert fp._FASTPATH_CUDA_TRIED is True
            assert fp._LOGGED_FIRST_CONV1D_CUDA is True
            assert fp._LOGGED_FIRST_RMSNORM_CUDA is True
            assert fp._ZEROCOPY_GDN_VERIFY_ACTIVE is True
            assert fp._ZEROCOPY_GDN_HOOKS_INSTALLED is True
        finally:
            gdn._FASTPATH_CUDA_LIB = None
            gdn._FASTPATH_CUDA_TRIED = False
            gdn._LOGGED_FIRST_CONV1D_CUDA = False
            gdn._LOGGED_FIRST_RMSNORM_CUDA = False
            gdn._ZEROCOPY_GDN_VERIFY_ACTIVE = False
            gdn._ZEROCOPY_GDN_HOOKS_INSTALLED = False

        for name in EXPECTED_LIVE_GLOBALS:
            assert getattr(fp, name) is getattr(gdn, name)
