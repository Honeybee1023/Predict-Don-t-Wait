"""Shared safe CUDA JIT compilation & ctypes loading helper for SM90a decode kernels.

Centralizes the direct `nvcc --shared -Xcompiler -fPIC` build-and-load flow
(avoiding PyTorch `load_inline`'s `torch/types.h` injection) with:
  - Deterministic SHA-256 cache keying over `(cu_src, arch, extra_nvcc_flags)`.
  - Strict FP32 numerical safety guard: rejects `--use_fast_math` / `-use_fast_math`
    (and related fast-math flags) unless the caller explicitly opts in with
    `allow_fast_math=True`.
  - Per-key `fcntl.flock(LOCK_EX)` serialization across multi-rank launches.
  - PID-unique `.tmp.cu` / `.tmp.so` staging with atomic `os.replace(tmp_so, so_path)`
    and guaranteed `finally:` cleanup on failure or success.
  - Captured `ptxas` compiler stderr/log returned alongside the loaded `ctypes.CDLL`.
"""

from __future__ import annotations

import ctypes
import fcntl
import hashlib
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any, Callable, List, Optional, Sequence, Tuple, Union

_FORBIDDEN_FAST_MATH_TOKENS: Tuple[str, ...] = (
    "--use_fast_math",
    "-use_fast_math",
    "-ffast-math",
    "-ftz=true",
    "-prec-div=false",
    "-prec-sqrt=false",
)

_BASE_DEFAULT_FLAGS: Tuple[str, ...] = ("-O3", "-std=c++17")


def find_nvcc(nvcc_bin: Optional[str] = None) -> str:
    """Resolve the `nvcc` executable consistently across all CUDA JIT modules."""
    if nvcc_bin:
        return nvcc_bin
    env_nvcc = os.environ.get("NVCC_BIN")
    if env_nvcc:
        return env_nvcc
    return shutil.which("nvcc") or "/usr/local/cuda/bin/nvcc"


def validate_nvcc_flags(
    extra_nvcc_flags: Sequence[str],
    *,
    allow_fast_math: bool = False,
) -> Tuple[str, ...]:
    """Validate and normalize extra `nvcc` flags, blocking fast-math unless opted in."""
    flags = tuple(str(fl) for fl in extra_nvcc_flags)
    if not allow_fast_math:
        for fl in flags:
            for forbidden in _FORBIDDEN_FAST_MATH_TOKENS:
                if forbidden in fl:
                    raise ValueError(
                        f"Forbidden fast-math nvcc flag {fl!r} rejected "
                        "(pass allow_fast_math=True only for non-FP32-critical kernels)."
                    )
    return flags


def compute_cuda_cache_key(
    cu_src: str,
    *,
    arch: str = "sm_90a",
    extra_nvcc_flags: Sequence[str] = (),
    length: int = 12,
) -> str:
    """Compute a deterministic truncated SHA-256 key over `(cu_src, arch, extra_nvcc_flags)`."""
    h = hashlib.sha256()
    h.update(cu_src.encode("utf-8"))
    h.update(b"\0arch=")
    h.update(arch.encode("utf-8"))
    for fl in extra_nvcc_flags:
        h.update(b"\0flag=")
        h.update(str(fl).encode("utf-8"))
    return h.hexdigest()[:length]


def build_nvcc_cmd(
    cu_path: Union[str, Path],
    so_path: Union[str, Path],
    *,
    arch: str = "sm_90a",
    extra_nvcc_flags: Sequence[str] = (),
    allow_fast_math: bool = False,
    nvcc_bin: Optional[str] = None,
) -> List[str]:
    """Build a direct `nvcc --shared -Xcompiler -fPIC -O3 -arch={arch} -std=c++17` command.

    If `extra_nvcc_flags` supplies an explicit `-gencode` / `--generate-code` flag,
    `-arch={arch}` is omitted to avoid conflicting `nvcc` architecture options.
    """
    validated_flags = validate_nvcc_flags(extra_nvcc_flags, allow_fast_math=allow_fast_math)
    nvcc = find_nvcc(nvcc_bin)
    has_gencode = any(
        fl.startswith("-gencode") or fl.startswith("--generate-code") for fl in validated_flags
    )

    cmd: List[str] = [nvcc, "--shared", "-Xcompiler", "-fPIC", "-O3"]
    if not has_gencode:
        cmd.append(f"-arch={arch}")
    cmd.append("-std=c++17")

    base_set = set(cmd)
    for fl in validated_flags:
        if fl not in base_set:
            cmd.append(fl)

    cmd.extend([str(cu_path), "-o", str(so_path)])
    return cmd


def _build_and_load_locked(
    name: str,
    cu_src: str,
    *,
    cu_path: Optional[Path],
    build_dir: Union[str, Path],
    extra_nvcc_flags: Sequence[str] = (),
    arch: str = "sm_90a",
    allow_fast_math: bool = False,
    force_rebuild: bool = False,
    configure_fn: Optional[Callable[[ctypes.CDLL], Any]] = None,
    nvcc_bin: Optional[str] = None,
    cache_key: Optional[str] = None,
) -> Tuple[ctypes.CDLL, str]:
    """Shared file-locked, atomic `nvcc` JIT build and `ctypes.CDLL` loader."""
    validated_flags = validate_nvcc_flags(extra_nvcc_flags, allow_fast_math=allow_fast_math)
    key = (
        cache_key
        if cache_key is not None
        else compute_cuda_cache_key(cu_src, arch=arch, extra_nvcc_flags=validated_flags)
    )

    out_dir = Path(build_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    so_path = out_dir / f"lib{name}_{key}.so"
    log_path = out_dir / f"lib{name}_{key}.ptxas.log"
    lock_path = out_dir / f".build_{name}_{key}.lock"

    ptxas_stderr = ""
    with open(lock_path, "w") as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        if force_rebuild or not so_path.exists():
            pid = os.getpid()
            tmp_cu: Optional[Path] = None
            compile_cu: Path
            if cu_path is None:
                tmp_cu = out_dir / f"{name}_{key}.{pid}.tmp.cu"
                tmp_cu.write_text(cu_src, encoding="utf-8")
                compile_cu = tmp_cu
            else:
                compile_cu = cu_path
            tmp_so = out_dir / f"{name}_{key}.{pid}.tmp.so"
            try:
                cmd = build_nvcc_cmd(
                    compile_cu,
                    tmp_so,
                    arch=arch,
                    extra_nvcc_flags=validated_flags,
                    allow_fast_math=allow_fast_math,
                    nvcc_bin=nvcc_bin,
                )
                res = subprocess.run(cmd, capture_output=True, text=True)
                stderr_txt = res.stderr or ""
                stdout_txt = res.stdout or ""
                if stdout_txt:
                    ptxas_stderr = f"{stderr_txt}\n{stdout_txt}" if stderr_txt else stdout_txt
                else:
                    ptxas_stderr = stderr_txt
                if res.returncode != 0:
                    raise RuntimeError(
                        f"nvcc {name} build failed (rc={res.returncode}):\n{ptxas_stderr}"
                    )
                os.replace(tmp_so, so_path)
                if ptxas_stderr:
                    tmp_log = out_dir / f"{name}_{key}.{pid}.tmp.log"
                    try:
                        tmp_log.write_text(ptxas_stderr, encoding="utf-8")
                        os.replace(tmp_log, log_path)
                    finally:
                        if tmp_log.exists():
                            try:
                                tmp_log.unlink()
                            except OSError:
                                pass
            finally:
                cleanup_paths = (tmp_cu, tmp_so) if tmp_cu is not None else (tmp_so,)
                for p in cleanup_paths:
                    if p.exists():
                        try:
                            p.unlink()
                        except OSError:
                            pass
        elif log_path.exists():
            try:
                ptxas_stderr = log_path.read_text(encoding="utf-8")
            except OSError:
                ptxas_stderr = ""

    lib = ctypes.CDLL(str(so_path))
    if configure_fn is not None:
        configured = configure_fn(lib)
        if configured is not None:
            lib = configured
    return lib, ptxas_stderr


def build_and_load_cuda_so(
    name: str,
    cu_src: str,
    *,
    build_dir: Union[str, Path],
    extra_nvcc_flags: Sequence[str] = (),
    arch: str = "sm_90a",
    allow_fast_math: bool = False,
    force_rebuild: bool = False,
    configure_fn: Optional[Callable[[ctypes.CDLL], Any]] = None,
    nvcc_bin: Optional[str] = None,
    cache_key: Optional[str] = None,
) -> Tuple[ctypes.CDLL, str]:
    """File-locked, atomic `nvcc` JIT build and `ctypes.CDLL` loader for inline CUDA source.

    Returns `(lib, ptxas_stderr)` where `ptxas_stderr` contains the compiler/ptxas
    diagnostic output (persisted alongside the `.so` for cache-hit inspection).
    """
    return _build_and_load_locked(
        name,
        cu_src,
        cu_path=None,
        build_dir=build_dir,
        extra_nvcc_flags=extra_nvcc_flags,
        arch=arch,
        allow_fast_math=allow_fast_math,
        force_rebuild=force_rebuild,
        configure_fn=configure_fn,
        nvcc_bin=nvcc_bin,
        cache_key=cache_key,
    )


def build_and_load_cuda_file(
    name: str,
    cu_path: Union[str, Path],
    *,
    build_dir: Union[str, Path],
    extra_nvcc_flags: Sequence[str] = (),
    arch: str = "sm_90a",
    allow_fast_math: bool = False,
    force_rebuild: bool = False,
    configure_fn: Optional[Callable[[ctypes.CDLL], Any]] = None,
    nvcc_bin: Optional[str] = None,
    cache_key: Optional[str] = None,
) -> Tuple[ctypes.CDLL, str]:
    """File-locked, atomic `nvcc` JIT build and `ctypes.CDLL` loader for a `.cu` file on disk.

    Hashes the on-disk `.cu` file contents together with `(arch, extra_nvcc_flags)`,
    rejects fast-math flags unless `allow_fast_math=True`, serializes compilation under
    `fcntl.flock(LOCK_EX)`, compiles directly from `cu_path` into a PID-unique `.tmp.so`,
    commits atomically via `os.replace()`, persists `.ptxas.log`, and applies `configure_fn`.
    """
    # Validate flags before filesystem access so forbidden fast-math raises immediately.
    validate_nvcc_flags(extra_nvcc_flags, allow_fast_math=allow_fast_math)
    src_path = Path(cu_path)
    if not src_path.exists():
        raise FileNotFoundError(f"CUDA source file not found: {src_path}")
    cu_src = src_path.read_text(encoding="utf-8")
    return _build_and_load_locked(
        name,
        cu_src,
        cu_path=src_path,
        build_dir=build_dir,
        extra_nvcc_flags=extra_nvcc_flags,
        arch=arch,
        allow_fast_math=allow_fast_math,
        force_rebuild=force_rebuild,
        configure_fn=configure_fn,
        nvcc_bin=nvcc_bin,
        cache_key=cache_key,
    )


__all__ = [
    "build_and_load_cuda_file",
    "build_and_load_cuda_so",
    "build_nvcc_cmd",
    "compute_cuda_cache_key",
    "find_nvcc",
    "validate_nvcc_flags",
]
