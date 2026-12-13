"""Pure-CPU unit tests for `sparseattn.decode._cuda_jit`, `_proto` promotions, and deduplicated CUDA builders."""

from __future__ import annotations

import fcntl
import os
import py_compile
import sys
import types
from pathlib import Path
from typing import Any, List
from unittest import mock

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sparseattn.decode import _cuda_jit as cuda_jit
from sparseattn.decode import c2f_topk_cuda
from sparseattn.decode import gdn_in_proj_ba_cuda
from sparseattn.decode import gdn_verify_v7_cuda
from sparseattn.decode import gdn_verify_v7_proto
from sparseattn.decode import mtp_fp8_draft
from sparseattn.decode import mtp_fp8_draft_proto
from sparseattn.decode import wgmma_p64_cuda


class _FakeCDLL:
    """Pure-Python `ctypes.CDLL` stand-in recording loaded `.so` path and configured symbols."""

    def __init__(self, path: str) -> None:
        self.path = path
        self.configured_syms: dict[str, Any] = {}

    def __getattr__(self, name: str) -> Any:
        sym = types.SimpleNamespace(argtypes=None, restype=None)
        setattr(self, name, sym)
        self.configured_syms[name] = sym
        return sym


# =============================================================================
# 1. `_cuda_jit.py` unit tests
# =============================================================================


def test_cuda_cache_key_is_deterministic_and_sensitive_to_all_inputs() -> None:
    src = 'extern "C" int kernel_a() { return 0; }\n'
    k1 = cuda_jit.compute_cuda_cache_key(src, arch="sm_90a", extra_nvcc_flags=("-Xptxas=-v",))
    k2 = cuda_jit.compute_cuda_cache_key(src, arch="sm_90a", extra_nvcc_flags=("-Xptxas=-v",))
    assert k1 == k2
    assert len(k1) == 12
    int(k1, 16)

    # Sensitive to cu_src, arch, and extra_nvcc_flags
    assert cuda_jit.compute_cuda_cache_key(src + " ", arch="sm_90a", extra_nvcc_flags=("-Xptxas=-v",)) != k1
    assert cuda_jit.compute_cuda_cache_key(src, arch="sm_100a", extra_nvcc_flags=("-Xptxas=-v",)) != k1
    assert cuda_jit.compute_cuda_cache_key(src, arch="sm_90a", extra_nvcc_flags=()) != k1
    # Delimiter separation avoids flag-boundary ambiguity
    assert cuda_jit.compute_cuda_cache_key(src, extra_nvcc_flags=("a", "bc")) != cuda_jit.compute_cuda_cache_key(
        src, extra_nvcc_flags=("ab", "c")
    )


@pytest.mark.parametrize(
    "bad_flag",
    [
        "--use_fast_math",
        "-use_fast_math",
        "-ffast-math",
        "-ftz=true",
        "-prec-div=false",
        "-prec-sqrt=false",
    ],
)
def test_fast_math_safety_guard_rejects_by_default(tmp_path: Path, bad_flag: str) -> None:
    build_dir = tmp_path / "should_not_be_created"
    with mock.patch.object(cuda_jit.subprocess, "run") as m_run:
        with pytest.raises(ValueError, match="Forbidden fast-math nvcc flag"):
            cuda_jit.build_and_load_cuda_so(
                "strict_fp32_kernel",
                "__global__ void k() {}",
                build_dir=build_dir,
                extra_nvcc_flags=(bad_flag,),
                allow_fast_math=False,
            )
        assert not m_run.called
        assert not build_dir.exists()

    with pytest.raises(ValueError, match="Forbidden fast-math nvcc flag"):
        cuda_jit.build_nvcc_cmd(
            Path("/tmp/a.cu"),
            Path("/tmp/a.so"),
            extra_nvcc_flags=(bad_flag,),
            allow_fast_math=False,
        )


def test_fast_math_allowed_only_with_explicit_opt_in_and_gencode_no_arch_conflict() -> None:
    cmd_std = cuda_jit.build_nvcc_cmd(
        Path("/tmp/a.cu"),
        Path("/tmp/a.so"),
        arch="sm_90a",
        extra_nvcc_flags=("--use_fast_math", "-Xptxas=-v"),
        allow_fast_math=True,
        nvcc_bin="/usr/local/cuda/bin/nvcc",
    )
    assert cmd_std[:7] == [
        "/usr/local/cuda/bin/nvcc",
        "--shared",
        "-Xcompiler",
        "-fPIC",
        "-O3",
        "-arch=sm_90a",
        "-std=c++17",
    ]
    assert "--use_fast_math" in cmd_std
    assert "-Xptxas=-v" in cmd_std

    # Explicit -gencode suppresses duplicate -arch= to avoid CUDA 12/13 nvcc fatal conflict
    cmd_gc = cuda_jit.build_nvcc_cmd(
        Path("/tmp/a.cu"),
        Path("/tmp/a.so"),
        arch="sm_90a",
        extra_nvcc_flags=("-gencode=arch=compute_90a,code=sm_90a", "--use_fast_math"),
        allow_fast_math=True,
        nvcc_bin="/usr/local/cuda/bin/nvcc",
    )
    assert "-gencode=arch=compute_90a,code=sm_90a" in cmd_gc
    assert "-arch=sm_90a" not in cmd_gc


def test_find_nvcc_consistency(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("NVCC_BIN", raising=False)
    with mock.patch.object(cuda_jit.shutil, "which", return_value="/opt/cuda/bin/nvcc"):
        assert cuda_jit.find_nvcc() == "/opt/cuda/bin/nvcc"
    with mock.patch.object(cuda_jit.shutil, "which", return_value=None):
        assert cuda_jit.find_nvcc() == "/usr/local/cuda/bin/nvcc"
    assert cuda_jit.find_nvcc("/custom/nvcc") == "/custom/nvcc"
    monkeypatch.setenv("NVCC_BIN", "/env/nvcc")
    assert cuda_jit.find_nvcc() == "/env/nvcc"


def test_build_and_load_flock_atomic_replace_cache_hit_and_force_rebuild(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    events: List[str] = []
    ptxas_msg = "ptxas info : Used 48 registers, 0 bytes smem\n"
    real_replace = os.replace

    def fake_flock(fd: int, op: int) -> None:
        events.append(f"flock:{op}")

    def spy_replace(src: Any, dst: Any) -> None:
        events.append(f"replace:{Path(src).name}->{Path(dst).name}")
        real_replace(src, dst)

    def fake_run(cmd: List[str], **kwargs: Any) -> types.SimpleNamespace:
        out_path = Path(cmd[cmd.index("-o") + 1])
        cu_path = Path(cmd[cmd.index("-o") - 1])
        assert out_path.name.endswith(f".{os.getpid()}.tmp.so")
        assert cu_path.name.endswith(f".{os.getpid()}.tmp.cu")
        assert cu_path.exists()
        out_path.write_bytes(b"FAKE_ELF_SO")
        events.append(f"nvcc:{out_path.name}")
        return types.SimpleNamespace(returncode=0, stdout="", stderr=ptxas_msg)

    monkeypatch.setattr(cuda_jit.fcntl, "flock", fake_flock)
    monkeypatch.setattr(cuda_jit.os, "replace", spy_replace)
    monkeypatch.setattr(cuda_jit.subprocess, "run", fake_run)
    monkeypatch.setattr(cuda_jit.ctypes, "CDLL", _FakeCDLL)

    configured: List[str] = []

    def _cfg(lib: _FakeCDLL) -> _FakeCDLL:
        configured.append(lib.path)
        lib.my_sym.restype = int
        return lib

    cu_src = 'extern "C" int my_sym() { return 0; }\n'
    build_dir = tmp_path / "jit_cache"

    # 1) Cold build: acquires LOCK_EX, runs nvcc into .tmp.so, atomically replaces, cleans tmp files
    lib1, log1 = cuda_jit.build_and_load_cuda_so(
        "unit_demo",
        cu_src,
        build_dir=build_dir,
        extra_nvcc_flags=("-Xptxas=-v",),
        configure_fn=_cfg,
    )
    assert Path(lib1.path).exists()
    assert log1 == ptxas_msg
    assert configured == [lib1.path]
    assert events[0] == f"flock:{fcntl.LOCK_EX}"
    assert any(e.startswith("nvcc:") for e in events)
    assert any(e.startswith("replace:") and ".tmp.so->libunit_demo_" in e for e in events)
    # No leftover .tmp.cu / .tmp.so files
    assert list(build_dir.glob("*.tmp.*")) == []

    # 2) Cache hit: acquires LOCK_EX, skips subprocess.run completely, returns persisted ptxas log
    events.clear()
    lib2, log2 = cuda_jit.build_and_load_cuda_so(
        "unit_demo",
        cu_src,
        build_dir=build_dir,
        extra_nvcc_flags=("-Xptxas=-v",),
        configure_fn=_cfg,
    )
    assert lib2.path == lib1.path
    assert log2 == ptxas_msg
    assert events == [f"flock:{fcntl.LOCK_EX}"]

    # 3) force_rebuild=True: recompiles even though .so already exists
    events.clear()
    lib3, log3 = cuda_jit.build_and_load_cuda_so(
        "unit_demo",
        cu_src,
        build_dir=build_dir,
        extra_nvcc_flags=("-Xptxas=-v",),
        force_rebuild=True,
        configure_fn=_cfg,
    )
    assert lib3.path == lib1.path
    assert log3 == ptxas_msg
    assert any(e.startswith("nvcc:") for e in events)
    assert list(build_dir.glob("*.tmp.*")) == []


def test_build_and_load_cleans_up_temp_files_on_nvcc_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fake_run(cmd: List[str], **kwargs: Any) -> types.SimpleNamespace:
        out_path = Path(cmd[cmd.index("-o") + 1])
        # Simulate nvcc leaving a partial .tmp.so before failing
        out_path.write_bytes(b"CORRUPT_PARTIAL")
        return types.SimpleNamespace(returncode=1, stdout="", stderr="nvcc fatal : syntax error")

    monkeypatch.setattr(cuda_jit.subprocess, "run", fake_run)
    build_dir = tmp_path / "fail_cache"

    with pytest.raises(RuntimeError, match="nvcc broken_kernel build failed"):
        cuda_jit.build_and_load_cuda_so(
            "broken_kernel",
            "this is not valid cuda",
            build_dir=build_dir,
        )

    assert list(build_dir.glob("*.tmp.*")) == []
    assert list(build_dir.glob("*.so")) == []


# =============================================================================
# 2. Module promotions & backward-compatible `_proto` shims
# =============================================================================


def test_gdn_verify_v7_promotion_and_proto_shim_identity() -> None:
    proto_path = REPO_ROOT / "sparseattn" / "decode" / "gdn_verify_v7_proto.py"
    cuda_path = REPO_ROOT / "sparseattn" / "decode" / "gdn_verify_v7_cuda.py"
    assert cuda_path.exists()
    # Thin shim stays small (< 80 lines) while full implementation lives in gdn_verify_v7_cuda.py
    assert len(proto_path.read_text(encoding="utf-8").splitlines()) < 80

    assert set(gdn_verify_v7_proto.__all__) == set(gdn_verify_v7_cuda.__all__)
    for sym in (
        *gdn_verify_v7_cuda.__all__,
        "_GDN_V7_KERNELS_CU",
        "_GDN_V7_CUDA_SRC",
        "_LAUNCH_VERIFY_V7_ARGTYPES",
        "_LAUNCH_TRACK_FOLD_V7_ARGTYPES",
        "_nvcc_build_cmd",
        "_validate_verify_tensors",
    ):
        assert getattr(gdn_verify_v7_proto, sym) is getattr(gdn_verify_v7_cuda, sym), (
            f"Shim mismatch for symbol {sym}"
        )


def test_mtp_fp8_draft_promotion_and_proto_shim_identity() -> None:
    proto_path = REPO_ROOT / "sparseattn" / "decode" / "mtp_fp8_draft_proto.py"
    promoted_path = REPO_ROOT / "sparseattn" / "decode" / "mtp_fp8_draft.py"
    assert promoted_path.exists()
    assert len(proto_path.read_text(encoding="utf-8").splitlines()) < 100

    assert set(mtp_fp8_draft_proto.__all__) == set(mtp_fp8_draft.__all__)
    for sym in (
        *mtp_fp8_draft.__all__,
        "_is_torch_tensor",
        "_MTP_LAYER_LINEAR_ATTRS",
        "_MTP_SKIP_ATTRS",
        "_SGLANG_TUPLE_LINEAR_CLASSES",
    ):
        assert getattr(mtp_fp8_draft_proto, sym) is getattr(mtp_fp8_draft, sym), (
            f"Shim mismatch for symbol {sym}"
        )

    # Pure-Python quantization smoke test through promoted module matches proto shim
    w = mtp_fp8_draft.PureTensor2D([[0.02 * ((r + c) % 11 - 5) for c in range(128)] for r in range(128)])
    q1, s1 = mtp_fp8_draft.quantize_weight_block128_fp8(w)
    q2, s2 = mtp_fp8_draft_proto.quantize_weight_block128_fp8(w)
    assert q1.shape == q2.shape == (128, 128)
    assert s1.shape == s2.shape == (1, 1)


# =============================================================================
# 3. Deduplicated builders keep exact env vars, flags, and ptxas logs
# =============================================================================


def test_deduplicated_cuda_builders_preserve_contracts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GDN_V7_BUILD_DIR", str(tmp_path / "v7"))
    monkeypatch.setenv("GDN_IN_PROJ_BA_CUDA_CACHE_DIR", str(tmp_path / "ba"))
    monkeypatch.setenv("SPARSE_BUILD_DIR", str(tmp_path / "c2f"))
    monkeypatch.setenv("SPARSEATTN_CUDA_CACHE", str(tmp_path / "wgmma"))

    seen_cmds: List[List[str]] = []

    def fake_run(cmd: List[str], **kwargs: Any) -> types.SimpleNamespace:
        seen_cmds.append(list(cmd))
        out_path = Path(cmd[cmd.index("-o") + 1])
        out_path.write_bytes(b"FAKE_SO")
        return types.SimpleNamespace(returncode=0, stdout="", stderr=f"ptxas:{out_path.name}")

    monkeypatch.setattr(cuda_jit.subprocess, "run", fake_run)
    monkeypatch.setattr(cuda_jit.ctypes, "CDLL", _FakeCDLL)

    # Reset module caches via monkeypatch so global state restores cleanly
    monkeypatch.setattr(gdn_verify_v7_cuda, "_GDN_V7_LIB", None)
    monkeypatch.setattr(gdn_verify_v7_cuda, "_LAST_PTXAS_LOG", "")
    monkeypatch.setattr(gdn_in_proj_ba_cuda, "_CUDA_LIB_CACHE", None)
    monkeypatch.setattr(c2f_topk_cuda, "_LIB", None)
    monkeypatch.setattr(c2f_topk_cuda, "_LAST_PTXAS_LOG", "")
    monkeypatch.setattr(wgmma_p64_cuda, "_LIB_CACHE", None)
    monkeypatch.setattr(wgmma_p64_cuda, "_LAST_PTXAS_LOG", "")

    v7_lib = gdn_verify_v7_cuda.load_gdn_v7_lib()
    assert str(tmp_path / "v7") in v7_lib.path
    assert "ptxas:" in gdn_verify_v7_cuda.get_last_ptxas_log()
    assert "--use_fast_math" not in seen_cmds[-1]

    ba_lib = gdn_in_proj_ba_cuda._get_cuda_lib()
    assert str(tmp_path / "ba") in ba_lib.path
    assert "--use_fast_math" not in seen_cmds[-1]
    assert "launch_fused_gemma_add_rmsnorm_fp8_and_ba_raw" in ba_lib.configured_syms
    assert "launch_fast_in_proj_ba_bf16_raw" in ba_lib.configured_syms

    c2f_lib = c2f_topk_cuda.build_c2f_topk_cuda_lib()
    assert str(tmp_path / "c2f") in c2f_lib.path
    assert "ptxas:" in c2f_topk_cuda.get_last_ptxas_log()
    assert "--use_fast_math" in seen_cmds[-1]

    wgmma_lib = wgmma_p64_cuda.get_wgmma_v3_lib()
    assert str(tmp_path / "wgmma") in wgmma_lib.path
    assert "ptxas:" in wgmma_p64_cuda.get_last_ptxas_log()
    assert "-gencode=arch=compute_90a,code=sm_90a" in seen_cmds[-1]
    assert "-arch=sm_90a" not in seen_cmds[-1]


def test_py_compile_all_owned_files(tmp_path: Path) -> None:
    files = [
        REPO_ROOT / "sparseattn" / "decode" / "_cuda_jit.py",
        REPO_ROOT / "sparseattn" / "decode" / "gdn_verify_v7_cuda.py",
        REPO_ROOT / "sparseattn" / "decode" / "gdn_verify_v7_proto.py",
        REPO_ROOT / "sparseattn" / "decode" / "mtp_fp8_draft.py",
        REPO_ROOT / "sparseattn" / "decode" / "mtp_fp8_draft_proto.py",
        REPO_ROOT / "sparseattn" / "decode" / "gdn_in_proj_ba_cuda.py",
        REPO_ROOT / "sparseattn" / "decode" / "c2f_topk_cuda.py",
        REPO_ROOT / "sparseattn" / "decode" / "wgmma_p64_cuda.py",
    ]
    for i, path in enumerate(files):
        py_compile.compile(str(path), cfile=str(tmp_path / f"f{i}.pyc"), doraise=True)
