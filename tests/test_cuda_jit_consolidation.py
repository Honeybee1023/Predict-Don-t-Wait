"""Pure-CPU unit tests for CUDA JIT consolidation (Win #5) and lazy sitecustomize boot (Win #7)."""

from __future__ import annotations

import ast
import ctypes
import fcntl
import importlib
import os
import py_compile
import subprocess
import sys
import types
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, List
from unittest import mock

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
DECODE_DIR = REPO_ROOT / "sparseattn" / "decode"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sparseattn.decode import _cuda_jit as cuda_jit
from sparseattn.decode import _sitecustomize_boot as boot_mod

MIGRATED_MODULES = (
    "subpage_topk_cuda",
    "d32_p64_cuda",
    "d16_p64_cuda",
    "fp8_quant_fusion",
    "sglang_gdn_fastpath_hooks",
)

ALL_OWNED_FILES = (
    DECODE_DIR / "_cuda_jit.py",
    DECODE_DIR / "subpage_topk_cuda.py",
    DECODE_DIR / "d32_p64_cuda.py",
    DECODE_DIR / "d16_p64_cuda.py",
    DECODE_DIR / "fp8_quant_fusion.py",
    DECODE_DIR / "sglang_gdn_fastpath_hooks.py",
    DECODE_DIR / "_sitecustomize_boot.py",
    Path(__file__),
)


class _FakeSym:
    def __init__(self) -> None:
        self.argtypes: Any = None
        self.restype: Any = None
        self.calls: int = 0

    def __call__(self, *args: Any) -> int:
        self.calls += 1
        return 0


class _FakeCDLL:
    """Pure-Python `ctypes.CDLL` stand-in recording loaded `.so` path and configured symbols."""

    def __init__(self, path: str) -> None:
        self.path = path
        self.configured_syms: dict[str, _FakeSym] = {}

    def __getattr__(self, name: str) -> _FakeSym:
        sym = _FakeSym()
        setattr(self, name, sym)
        self.configured_syms[name] = sym
        return sym


@contextmanager
def _scoped_torch_triton_stubs() -> Iterator[None]:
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
            fake_torch.cuda = types.SimpleNamespace(  # type: ignore[attr-defined]
                is_available=lambda: False,
                get_device_capability=lambda: (9, 0),
            )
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

    fresh_targets = tuple(f"sparseattn.decode.{m}" for m in MIGRATED_MODULES)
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


# =============================================================================
# 1. `_cuda_jit.build_and_load_cuda_file` (.cu-on-disk helper + invariants)
# =============================================================================


def test_build_and_load_cuda_file_lock_atomic_replace_cache_and_invalidation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cu_file = tmp_path / "demo_kernel.cu"
    cu_file.write_text('extern "C" int demo_op() { return 0; }\n', encoding="utf-8")
    build_dir = tmp_path / "cache"

    events: List[str] = []
    ptxas_msg = "ptxas info : Used 32 registers, 0 bytes spill stores, 0 bytes spill loads\n"
    real_replace = os.replace

    def fake_flock(fd: int, op: int) -> None:
        events.append(f"flock:{op}")

    def spy_replace(src: Any, dst: Any) -> None:
        events.append(f"replace:{Path(src).name}->{Path(dst).name}")
        real_replace(src, dst)

    def fake_run(cmd: List[str], **kwargs: Any) -> types.SimpleNamespace:
        out_path = Path(cmd[cmd.index("-o") + 1])
        compiled_cu = Path(cmd[cmd.index("-o") - 1])
        # Compiles directly from the on-disk .cu file (no .tmp.cu copy)
        assert compiled_cu == cu_file
        assert out_path.name.endswith(f".{os.getpid()}.tmp.so")
        assert "--use_fast_math" not in cmd
        out_path.write_bytes(b"FAKE_ELF_FILE")
        events.append(f"nvcc:{compiled_cu.name}->{out_path.name}")
        return types.SimpleNamespace(returncode=0, stdout="", stderr=ptxas_msg)

    monkeypatch.setattr(cuda_jit.fcntl, "flock", fake_flock)
    monkeypatch.setattr(cuda_jit.os, "replace", spy_replace)
    monkeypatch.setattr(cuda_jit.subprocess, "run", fake_run)
    monkeypatch.setattr(cuda_jit.ctypes, "CDLL", _FakeCDLL)

    def _cfg(lib: _FakeCDLL) -> _FakeCDLL:
        lib.demo_op.argtypes = []
        lib.demo_op.restype = ctypes.c_int
        return lib

    # 1) Cold build
    lib1, log1 = cuda_jit.build_and_load_cuda_file(
        "demo_disk",
        cu_file,
        build_dir=build_dir,
        extra_nvcc_flags=("-Xptxas=-v",),
        arch="sm_90a",
        allow_fast_math=False,
        configure_fn=_cfg,
    )
    assert Path(lib1.path).exists()
    assert log1 == ptxas_msg
    assert lib1.demo_op.restype is ctypes.c_int
    assert events[0] == f"flock:{fcntl.LOCK_EX}"
    assert any(e.startswith("nvcc:demo_kernel.cu->") for e in events)
    assert any(e.startswith("replace:") and ".tmp.so->libdemo_disk_" in e for e in events)
    assert list(build_dir.glob("*.tmp.*")) == []

    # 2) Cache hit: acquires LOCK_EX, skips nvcc, returns persisted ptxas log
    events.clear()
    lib2, log2 = cuda_jit.build_and_load_cuda_file(
        "demo_disk",
        cu_file,
        build_dir=build_dir,
        extra_nvcc_flags=("-Xptxas=-v",),
        arch="sm_90a",
        allow_fast_math=False,
        configure_fn=_cfg,
    )
    assert lib2.path == lib1.path
    assert log2 == ptxas_msg
    assert events == [f"flock:{fcntl.LOCK_EX}"]

    # 3) Editing the .cu file changes the SHA-256 key and produces a fresh .so
    events.clear()
    cu_file.write_text('extern "C" int demo_op() { return 42; }\n', encoding="utf-8")
    lib3, log3 = cuda_jit.build_and_load_cuda_file(
        "demo_disk",
        cu_file,
        build_dir=build_dir,
        extra_nvcc_flags=("-Xptxas=-v",),
        arch="sm_90a",
        allow_fast_math=False,
        configure_fn=_cfg,
    )
    assert lib3.path != lib1.path
    assert Path(lib3.path).exists()
    assert log3 == ptxas_msg
    assert any(e.startswith("nvcc:demo_kernel.cu->") for e in events)


@pytest.mark.parametrize(
    "bad_flag",
    ["--use_fast_math", "-use_fast_math", "-ffast-math", "-ftz=true", "-prec-div=false", "-prec-sqrt=false"],
)
def test_build_and_load_cuda_file_rejects_fast_math_and_missing_file(
    tmp_path: Path, bad_flag: str
) -> None:
    cu_file = tmp_path / "strict.cu"
    cu_file.write_text("__global__ void k() {}\n", encoding="utf-8")
    build_dir = tmp_path / "never_created"

    with mock.patch.object(cuda_jit.subprocess, "run") as m_run:
        with pytest.raises(ValueError, match="Forbidden fast-math nvcc flag"):
            cuda_jit.build_and_load_cuda_file(
                "strict_file",
                cu_file,
                build_dir=build_dir,
                extra_nvcc_flags=(bad_flag,),
                allow_fast_math=False,
            )
        assert not m_run.called
        assert not build_dir.exists()

    with pytest.raises(FileNotFoundError, match="CUDA source file not found"):
        cuda_jit.build_and_load_cuda_file(
            "missing_file",
            tmp_path / "does_not_exist.cu",
            build_dir=build_dir,
        )


def test_build_and_load_cuda_file_cleans_tmp_so_on_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cu_file = tmp_path / "broken.cu"
    cu_file.write_text("bad cuda", encoding="utf-8")
    build_dir = tmp_path / "fail_cache"

    def fake_run(cmd: List[str], **kwargs: Any) -> types.SimpleNamespace:
        out_path = Path(cmd[cmd.index("-o") + 1])
        out_path.write_bytes(b"PARTIAL")
        return types.SimpleNamespace(returncode=2, stdout="", stderr="nvcc error")

    monkeypatch.setattr(cuda_jit.subprocess, "run", fake_run)
    with pytest.raises(RuntimeError, match="nvcc broken_file build failed"):
        cuda_jit.build_and_load_cuda_file("broken_file", cu_file, build_dir=build_dir)

    assert list(build_dir.glob("*.tmp.*")) == []
    assert list(build_dir.glob("*.so")) == []


# =============================================================================
# 2. All 6 migrated modules: zero inline subprocess.* calls & _cuda_jit delegation
# =============================================================================


@pytest.mark.parametrize("mod_name", MIGRATED_MODULES)
def test_migrated_modules_have_zero_inline_subprocess_calls_and_import_cuda_jit(mod_name: str) -> None:
    path = DECODE_DIR / f"{mod_name}.py"
    src = path.read_text(encoding="utf-8")
    tree = ast.parse(src)

    # Confirm delegation import from sparseattn.decode._cuda_jit
    jit_imports: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module == "sparseattn.decode._cuda_jit":
            jit_imports.extend(alias.name for alias in node.names)
    assert any(name in ("build_and_load_cuda_so", "build_and_load_cuda_file") for name in jit_imports), (
        f"{path.name} must import build_and_load_cuda_so or build_and_load_cuda_file from _cuda_jit"
    )

    # Confirm zero inline subprocess.* calls (run/Popen/check_call/check_output/call)
    subprocess_calls: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if isinstance(node.func.value, ast.Name) and node.func.value.id == "subprocess":
                subprocess_calls.append(f"subprocess.{node.func.attr}")
    assert subprocess_calls == [], f"Found forbidden inline subprocess calls in {path.name}: {subprocess_calls}"


def test_all_migrated_modules_delegate_to_cuda_jit_with_flock_and_exact_contracts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SPARSE_BUILD_DIR", str(tmp_path / "sparse_build"))
    monkeypatch.setenv("FP8_NORM_CUDA_CACHE_DIR", str(tmp_path / "fp8_norm"))
    monkeypatch.setenv("FASTPATH_CUDA_CACHE_DIR", str(tmp_path / "fastpath"))
    monkeypatch.delenv("SPARSE_D32_LSE_SFU_EXP2", raising=False)
    monkeypatch.delenv("SPARSE_D32_LSE_F16X2", raising=False)
    monkeypatch.delenv("SPARSE_D32_LSE_F16X2_ALU", raising=False)

    flock_ops: List[int] = []
    seen_cmds: List[List[str]] = []

    def fake_flock(fd: int, op: int) -> None:
        flock_ops.append(op)

    def fake_run(cmd: List[str], **kwargs: Any) -> types.SimpleNamespace:
        seen_cmds.append(list(cmd))
        out_path = Path(cmd[cmd.index("-o") + 1])
        out_path.write_bytes(b"FAKE_SO")
        return types.SimpleNamespace(returncode=0, stdout="", stderr=f"ptxas:{out_path.name}")

    monkeypatch.setattr(cuda_jit.fcntl, "flock", fake_flock)
    monkeypatch.setattr(cuda_jit.subprocess, "run", fake_run)
    monkeypatch.setattr(cuda_jit.ctypes, "CDLL", _FakeCDLL)

    with _scoped_torch_triton_stubs():
        subpage = importlib.import_module("sparseattn.decode.subpage_topk_cuda")
        d32 = importlib.import_module("sparseattn.decode.d32_p64_cuda")
        d16 = importlib.import_module("sparseattn.decode.d16_p64_cuda")
        fp8 = importlib.import_module("sparseattn.decode.fp8_quant_fusion")
        gdn_hooks = importlib.import_module("sparseattn.decode.sglang_gdn_fastpath_hooks")

        # 1) subpage_topk_cuda (previously missing fcntl.flock!)
        flock_ops.clear()
        lib_sp = subpage.build_subpage_topk_cuda_lib()
        assert str(tmp_path / "sparse_build") in lib_sp.path
        assert flock_ops == [fcntl.LOCK_EX]
        assert "ptxas:" in subpage.get_last_ptxas_log()
        assert {
            "subpage_prep_qw_and_prefix",
            "d16_p64_subpage_score_launch",
            "subpage_topk_gather_launch",
        }.issubset(lib_sp.configured_syms)
        # Warm cache hit under flock skips nvcc
        n_before = len(seen_cmds)
        subpage._LIB = None
        flock_ops.clear()
        lib_sp2 = subpage.build_subpage_topk_cuda_lib()
        assert lib_sp2.path == lib_sp.path
        assert flock_ops == [fcntl.LOCK_EX]
        assert len(seen_cmds) == n_before

        # 2) d32_p64_cuda (previously missing fcntl.flock!)
        flock_ops.clear()
        lib_d32 = d32.get_d32_cuda_lib()
        assert str(tmp_path / "sparse_build") in lib_d32.path
        assert flock_ops == [fcntl.LOCK_EX]
        assert "ptxas:" in d32.get_last_ptxas_log()
        assert {
            "d32_prep_qw_and_prefix",
            "d32_pack_int4_k",
            "d32_k_norm_rope_int4_scatter",
            "d32_p64_score_launch",
            "d32_p64_score_lse_launch",
        }.issubset(lib_d32.configured_syms)

        # 3) d16_p64_cuda (previously missing fcntl.flock!)
        flock_ops.clear()
        lib_d16 = d16.get_d16_cuda_lib()
        assert str(tmp_path / "sparse_build") in lib_d16.path
        assert flock_ops == [fcntl.LOCK_EX]
        assert "ptxas:" in d16.get_last_ptxas_log()
        assert {"d16_prep_qw_and_prefix", "d16_p64_score_launch"}.issubset(lib_d16.configured_syms)

        # 5) fp8_quant_fusion (on-disk fp8_norm_cuda.cu, STRICT NO --use_fast_math)
        flock_ops.clear()
        lib_fp8 = fp8._get_fp8_norm_cuda_lib()
        assert lib_fp8 is not None
        assert str(tmp_path / "fp8_norm") in lib_fp8.path
        assert flock_ops == [fcntl.LOCK_EX]
        assert "--use_fast_math" not in seen_cmds[-1]
        assert seen_cmds[-1][seen_cmds[-1].index("-o") - 1].endswith("fp8_norm_cuda.cu")
        assert len(lib_fp8.launch_fused_gemma_add_rmsnorm_group128_fp8.argtypes) == 16
        assert lib_fp8.launch_fused_gemma_add_rmsnorm_group128_fp8.restype is ctypes.c_int

        # 6) sglang_gdn_fastpath_hooks (on-disk fastpath_cuda.cu, STRICT NO --use_fast_math)
        flock_ops.clear()
        lib_gdn = gdn_hooks._get_fastpath_cuda_lib()
        assert lib_gdn is not None
        assert str(tmp_path / "fastpath") in lib_gdn.path
        assert flock_ops == [fcntl.LOCK_EX]
        assert "--use_fast_math" not in seen_cmds[-1]
        assert seen_cmds[-1][seen_cmds[-1].index("-o") - 1].endswith("fastpath_cuda.cu")
        assert {
            "launch_conv1d_verify_w4_silu_cuda",
            "launch_rms_norm_gated_v128_cuda",
            "launch_rms_norm_gated_v128_fp8",
        }.issubset(lib_gdn.configured_syms)


# =============================================================================
# 3. Pure-stdlib lazy `sparseattn/decode/_sitecustomize_boot.py`
# =============================================================================


def test_sitecustomize_boot_top_level_imports_are_pure_stdlib() -> None:
    src = (DECODE_DIR / "_sitecustomize_boot.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    allowed_top_level = {"__future__", "os", "sys", "importlib", "importlib.machinery", "typing"}
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name in allowed_top_level, f"Disallowed top-level import: {alias.name}"
        elif isinstance(node, ast.ImportFrom):
            assert node.module in allowed_top_level, f"Disallowed top-level from-import: {node.module}"


def test_sitecustomize_boot_fresh_subprocess_cpu_only_keeps_torch_and_sglang_unimported() -> None:
    code = (
        "import sys\n"
        f"sys.path.insert(0, {str(REPO_ROOT)!r})\n"
        "from sparseattn.decode._sitecustomize_boot import (\n"
        "    _LazySglangHookFinder,\n"
        "    install_lazy_sglang_hooks,\n"
        ")\n"
        "f1 = install_lazy_sglang_hooks()\n"
        "f2 = install_lazy_sglang_hooks()\n"
        "assert f1 is f2\n"
        "finders = [f for f in sys.meta_path if isinstance(f, _LazySglangHookFinder)]\n"
        "assert len(finders) == 1\n"
        "assert 'torch' not in sys.modules\n"
        "assert 'triton' not in sys.modules\n"
        "assert 'sglang' not in sys.modules\n"
        "assert 'sparseattn.decode.sglang_qwen38_fastpath' not in sys.modules\n"
        "assert 'sparseattn.decode.sglang_qwen38_sparse' not in sys.modules\n"
        "assert 'sparseattn.decode.gdn_deferred_commit' not in sys.modules\n"
        "assert 'sparseattn.decode.sglang_scheduler_patches' not in sys.modules\n"
        "print('CPU_SUBPROCESS_CLEAN')\n"
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert "CPU_SUBPROCESS_CLEAN" in res.stdout


def test_sitecustomize_boot_triggers_worker_and_scheduler_hooks_idempotently(tmp_path: Path) -> None:
    # Build a synthetic disk-backed `sglang` package tree in tmp_path so PathFinder finds it.
    for rel in (
        "sglang/__init__.py",
        "sglang/srt/__init__.py",
        "sglang/srt/model_executor/__init__.py",
        "sglang/srt/model_executor/model_runner.py",
        "sglang/srt/mem_cache/__init__.py",
        "sglang/srt/mem_cache/unified_radix_cache.py",
        "sglang/srt/managers/__init__.py",
        "sglang/srt/managers/scheduler.py",
    ):
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("LOADED = True\n", encoding="utf-8")

    # 1) ModelRunner trigger with ALL GPU-worker env flags enabled (all 6 fire once in order)
    worker_code = (
        "import json, os, sys, types\n"
        f"sys.path.insert(0, {str(tmp_path)!r})\n"
        f"sys.path.insert(0, {str(REPO_ROOT)!r})\n"
        "os.environ['SGLANG_QWEN38_FASTPATH'] = '1'\n"
        "os.environ['SGLANG_QWEN38_SPARSE_CKPT'] = '/tmp/fake_ckpt.pt'\n"
        "os.environ['SGLANG_GDN_DEFERRED_COMMIT'] = '1'\n"
        "os.environ['SGLANG_GDN_SHORT_EXTEND'] = '1'\n"
        "os.environ['SGLANG_FIX_BREAKABLE_PCG_GDN'] = '1'\n"
        "os.environ['TB21_REPORT_HOOKS'] = '1'\n"
        "from sparseattn.decode._sitecustomize_boot import install_lazy_sglang_hooks\n"
        "install_lazy_sglang_hooks()\n"
        "assert 'torch' not in sys.modules and 'sglang' not in sys.modules\n"
        "calls = []\n"
        "def _stub(mod_name, fn_name):\n"
        "    m = types.ModuleType(mod_name)\n"
        "    setattr(m, fn_name, lambda: calls.append(fn_name))\n"
        "    sys.modules[mod_name] = m\n"
        "_stub('sparseattn.decode.sglang_qwen38_fastpath', 'install_sglang_qwen38_fastpath')\n"
        "_stub('sparseattn.decode.sglang_qwen38_sparse', 'install_sglang_qwen38_sparse_patch')\n"
        "_stub('sparseattn.decode.gdn_deferred_commit', 'install_gdn_deferred_commit')\n"
        "_stub('sparseattn.decode.gdn_short_extend', 'install_gdn_short_extend')\n"
        "_stub('sparseattn.decode.sglang_breakable_pcg_fix', 'install_breakable_pcg_gdn_fix')\n"
        "_stub('scripts.run_slot1_sglang_tb21_x2', 'install_worker_hook_reporter')\n"
        "_stub('sparseattn.decode.sglang_scheduler_patches', 'install_sglang_scheduler_patches')\n"
        "import sglang.srt.model_executor.model_runner as mr\n"
        "assert mr.LOADED is True\n"
        "install_lazy_sglang_hooks()\n"  # Must be idempotent!
        "print(json.dumps(calls))\n"
    )
    r1 = subprocess.run([sys.executable, "-c", worker_code], capture_output=True, text=True, check=True)
    assert r1.stdout.strip() == (
        '["install_sglang_qwen38_fastpath", '
        '"install_sglang_qwen38_sparse_patch", '
        '"install_gdn_deferred_commit", '
        '"install_gdn_short_extend", '
        '"install_breakable_pcg_gdn_fix", '
        '"install_worker_hook_reporter"]'
    )

    # 2) ModelRunner trigger with ALL worker env flags UNSET -> zero hooks fire
    worker_no_flags = (
        "import json, os, sys, types\n"
        f"sys.path.insert(0, {str(tmp_path)!r})\n"
        f"sys.path.insert(0, {str(REPO_ROOT)!r})\n"
        "for k in ('SGLANG_QWEN38_FASTPATH', 'SGLANG_QWEN38_SPARSE_CKPT', 'SGLANG_GDN_DEFERRED_COMMIT', "
        "'SGLANG_GDN_SHORT_EXTEND', 'SGLANG_FIX_BREAKABLE_PCG_GDN', 'TB21_REPORT_HOOKS'):\n"
        "    os.environ.pop(k, None)\n"
        "from sparseattn.decode._sitecustomize_boot import install_lazy_sglang_hooks\n"
        "install_lazy_sglang_hooks()\n"
        "calls = []\n"
        "def _stub(mod_name, fn_name):\n"
        "    m = types.ModuleType(mod_name)\n"
        "    setattr(m, fn_name, lambda: calls.append(fn_name))\n"
        "    sys.modules[mod_name] = m\n"
        "_stub('sparseattn.decode.sglang_qwen38_fastpath', 'install_sglang_qwen38_fastpath')\n"
        "_stub('sparseattn.decode.sglang_qwen38_sparse', 'install_sglang_qwen38_sparse_patch')\n"
        "_stub('sparseattn.decode.gdn_deferred_commit', 'install_gdn_deferred_commit')\n"
        "_stub('sparseattn.decode.gdn_short_extend', 'install_gdn_short_extend')\n"
        "_stub('sparseattn.decode.sglang_breakable_pcg_fix', 'install_breakable_pcg_gdn_fix')\n"
        "import sglang.srt.model_executor.model_runner\n"
        "print(json.dumps(calls))\n"
    )
    r2 = subprocess.run([sys.executable, "-c", worker_no_flags], capture_output=True, text=True, check=True)
    assert r2.stdout.strip() == "[]"

    # 3) Scheduler trigger: importing unified_radix_cache then scheduler calls patches ONCE
    sched_code = (
        "import json, sys, types\n"
        f"sys.path.insert(0, {str(tmp_path)!r})\n"
        f"sys.path.insert(0, {str(REPO_ROOT)!r})\n"
        "from sparseattn.decode._sitecustomize_boot import install_lazy_sglang_hooks\n"
        "install_lazy_sglang_hooks()\n"
        "calls = []\n"
        "m = types.ModuleType('sparseattn.decode.sglang_scheduler_patches')\n"
        "m.install_sglang_scheduler_patches = lambda: calls.append('install_sglang_scheduler_patches')\n"
        "sys.modules['sparseattn.decode.sglang_scheduler_patches'] = m\n"
        "import sglang.srt.mem_cache.unified_radix_cache as urc\n"
        "import sglang.srt.managers.scheduler as sch\n"
        "assert urc.LOADED is True and sch.LOADED is True\n"
        "install_lazy_sglang_hooks()\n"
        "print(json.dumps(calls))\n"
    )
    r3 = subprocess.run([sys.executable, "-c", sched_code], capture_output=True, text=True, check=True)
    assert r3.stdout.strip() == '["install_sglang_scheduler_patches"]'

    # 4) Direct scheduler import (without unified_radix_cache first) also triggers once
    sched_direct = (
        "import json, sys, types\n"
        f"sys.path.insert(0, {str(tmp_path)!r})\n"
        f"sys.path.insert(0, {str(REPO_ROOT)!r})\n"
        "from sparseattn.decode._sitecustomize_boot import install_lazy_sglang_hooks\n"
        "install_lazy_sglang_hooks()\n"
        "calls = []\n"
        "m = types.ModuleType('sparseattn.decode.sglang_scheduler_patches')\n"
        "m.install_sglang_scheduler_patches = lambda: calls.append('install_sglang_scheduler_patches')\n"
        "sys.modules['sparseattn.decode.sglang_scheduler_patches'] = m\n"
        "import sglang.srt.managers.scheduler as sch\n"
        "assert sch.LOADED is True\n"
        "print(json.dumps(calls))\n"
    )
    r4 = subprocess.run([sys.executable, "-c", sched_direct], capture_output=True, text=True, check=True)
    assert r4.stdout.strip() == '["install_sglang_scheduler_patches"]'


def test_sitecustomize_source_and_write_sitecustomize_cpu_worker_isolation(tmp_path: Path) -> None:
    hook_dir = tmp_path / "boot_hooks"
    sc_path = boot_mod.write_sitecustomize(hook_dir, repo_dir=REPO_ROOT)
    assert sc_path == hook_dir / "sitecustomize.py"
    src = sc_path.read_text(encoding="utf-8")
    assert len(src.splitlines()) < 15
    assert "SPARSEATTN_VLLM_CKPT" not in src
    assert "install_lazy_boot" in src
    compile(src, str(sc_path), "exec")

    # CPU-only subprocess booted via PYTHONPATH=<hook_dir> with ALL GPU env flags set
    # must NEVER import torch, triton, sglang, or any sparseattn.decode.* GPU module.
    env = dict(os.environ)
    env["PYTHONPATH"] = str(hook_dir)
    env["SGLANG_QWEN38_FASTPATH"] = "1"
    env["SGLANG_QWEN38_SPARSE_CKPT"] = "/tmp/fake.pt"
    env["SGLANG_GDN_DEFERRED_COMMIT"] = "1"
    env["SGLANG_GDN_SHORT_EXTEND"] = "1"
    env["SGLANG_FIX_BREAKABLE_PCG_GDN"] = "1"
    cpu_probe = (
        "import sys\n"
        "assert sys.modules.get('tilelang') is None and 'tilelang' in sys.modules\n"
        "for forbidden in ('torch', 'triton', 'sglang', 'sparseattn.decode.sglang_qwen38_fastpath', "
        "'sparseattn.decode.sglang_qwen38_sparse', 'sparseattn.decode.gdn_deferred_commit', "
        "'sparseattn.decode.gdn_short_extend', 'sparseattn.decode.sglang_breakable_pcg_fix', "
        "'sparseattn.decode.sglang_scheduler_patches'):\n"
        "    assert forbidden not in sys.modules, f'CPU worker eagerly imported {forbidden}'\n"
        "print('SITECUSTOMIZE_CPU_ISOLATED')\n"
    )
    res = subprocess.run(
        [sys.executable, "-c", cpu_probe],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "SITECUSTOMIZE_CPU_ISOLATED" in res.stdout


# =============================================================================
# 4. Syntax / py_compile verification across all owned files
# =============================================================================


@pytest.mark.parametrize("path", ALL_OWNED_FILES)
def test_py_compile_all_owned_files(tmp_path: Path, path: Path) -> None:
    py_compile.compile(str(path), cfile=str(tmp_path / f"{path.stem}.pyc"), doraise=True)
