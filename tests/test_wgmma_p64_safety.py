"""Pure-CPU safety regression tests for `sparseattn/decode/wgmma_p64_cuda.py`.

Verifies:
  1. `build_compact_page_table_kernel`, its C++ `extern "C"` wrapper, ctypes
     signature, and Python launcher index rows by explicit `PT_STRIDE`
     (`page_table_out.stride(0)`) instead of `MAX_PAGES`, preventing silent
     row `b >= 1` corruption when reusing a wider cached buffer (`max_pages < pt_stride`).
  2. `MODE==1, R_HEADS==8, OVERLAP==True` (and its symmetric `MODE==0` branch)
     emit `wgmma_reg_barrier8(d0)` / `wgmma_reg_barrier8(d1)` immediately after
     every `wgmma_wait<...>()`, preventing `ptxas` from hoisting epilogue reads
     above `WARPGROUP.DEPBAR.LE`.
  3. The compiled `.so` cache key hashes `_WGMMA_P64_CUDA_SRC` so any CUDA
     source edit deterministically invalidates stale cached `.so` binaries.
"""

from __future__ import annotations

import ctypes
import re
import sys
import types
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sparseattn.decode import _cuda_jit as cuda_jit
from sparseattn.decode import wgmma_p64_cuda as wv3


def _extract_brace_block(src: str, header_pos: int) -> str:
    """Return the `{ ... }` block starting at the first `{` at or after `header_pos`."""
    open_idx = src.index("{", header_pos)
    depth = 0
    for idx in range(open_idx, len(src)):
        ch = src[idx]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return src[open_idx : idx + 1]
    raise AssertionError("Unmatched brace while extracting CUDA block")


def _extract_mode_r8_overlap_block(src: str, mode: int) -> str:
    """Extract the `else if constexpr (OVERLAP)` (`R_HEADS == 8`) block for `MODE == mode`."""
    kernel_pos = src.index("wgmma_v3_fp8rs_kernel(")
    loop_pos = src.index("int p = p_start;", kernel_pos)
    mode0_anchor = src.index("if constexpr (MODE == 0)", loop_pos)
    mode0_block = _extract_brace_block(src, mode0_anchor)
    if mode == 0:
        mode_block = mode0_block
    elif mode == 1:
        mode1_anchor = src.index("} else {", mode0_anchor + len(mode0_block) - 1)
        mode_block = _extract_brace_block(src, mode1_anchor + 2)
    else:
        raise ValueError(f"Unsupported mode={mode}")

    r16_anchor = mode_block.index("if constexpr (OVERLAP && R_HEADS == 16)")
    r16_block = _extract_brace_block(mode_block, r16_anchor)
    r8_anchor = mode_block.index("else if constexpr (OVERLAP)", r16_anchor + len(r16_block))
    return _extract_brace_block(mode_block, r8_anchor)


# =============================================================================
# 1. build_compact_page_table_kernel explicit PT_STRIDE safety
# =============================================================================


def test_build_compact_page_table_cuda_and_cpp_use_pt_stride() -> None:
    src = wv3._WGMMA_P64_CUDA_SRC

    # Device kernel signature and row pointer calculation must use PT_STRIDE, never MAX_PAGES.
    kern_pos = src.index("__global__ void build_compact_page_table_kernel(")
    kern_body = _extract_brace_block(src, kern_pos)
    kern_sig = src[kern_pos : src.index("{", kern_pos)]
    assert "int BS, int RTT_STRIDE, int PT_STRIDE, int MAX_PAGES, int MAX_REQS, int RTT_COLS" in kern_sig
    assert "int32_t* pt_row = PAGE_TABLE + (int64_t)b * PT_STRIDE;" in kern_body
    assert "(int64_t)b * MAX_PAGES" not in kern_body
    assert "b * MAX_PAGES" not in kern_body

    # C++ extern "C" launcher accepts pt_stride + bounds, guards <= 0, and forwards them to the kernel.
    wrap_pos = src.index("int launch_build_compact_page_table(")
    wrap_body = _extract_brace_block(src, wrap_pos)
    wrap_sig = src[wrap_pos : src.index("{", wrap_pos)]
    assert (
        "int bs, int rtt_stride, int pt_stride, int max_pages, int max_reqs, int rtt_cols, uint64_t stream_u64"
        in wrap_sig
    )
    assert "if (pt_stride <= 0) pt_stride = max_pages;" in wrap_body
    assert "bs, rtt_stride, pt_stride, max_pages, max_reqs, rtt_cols" in wrap_body


def test_configure_lib_signatures_includes_pt_stride() -> None:
    class _FakeLib:
        def __init__(self) -> None:
            self.launch_build_compact_page_table = types.SimpleNamespace(argtypes=None, restype=None)
            self.launch_map_pos_compact_pt = types.SimpleNamespace(argtypes=None, restype=None)
            self.launch_wgmma_v3_fp8 = types.SimpleNamespace(argtypes=None, restype=None)
            self.launch_wgmma_v3_d32_int4 = types.SimpleNamespace(argtypes=None, restype=None)

    fake_lib = _FakeLib()
    wv3._configure_lib_signatures(fake_lib)  # type: ignore[arg-type]
    assert fake_lib.launch_build_compact_page_table.argtypes == (
        [ctypes.c_uint64] * 4 + [ctypes.c_int] * 6 + [ctypes.c_uint64]
    )
    assert fake_lib.launch_build_compact_page_table.restype is ctypes.c_int


def test_python_launch_build_compact_page_table_passes_strided_row_stride(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _StridedMockTensor:
        def __init__(
            self,
            ptr: int,
            shape: tuple[int, ...],
            strides: tuple[int, ...],
            device: str = "cuda:0",
        ) -> None:
            self._ptr = ptr
            self.shape = shape
            self._strides = strides
            self.ndim = len(shape)
            self.device = device

        def data_ptr(self) -> int:
            return self._ptr

        def stride(self, dim: int | None = None) -> Any:
            if dim is None:
                return self._strides
            return self._strides[dim]

    fake_torch = types.SimpleNamespace(
        cuda=types.SimpleNamespace(
            current_stream=lambda dev: types.SimpleNamespace(cuda_stream=0xCAFEBABE),
        ),
    )
    monkeypatch.setattr(wv3, "torch", fake_torch)

    calls: list[tuple[Any, ...]] = []
    fake_lib = types.SimpleNamespace(
        launch_build_compact_page_table=lambda *args: (calls.append(args) or 0),
    )
    monkeypatch.setattr(wv3, "get_wgmma_v3_lib", lambda: fake_lib)

    rpi = _StridedMockTensor(0x1000, (4,), (1,))
    pp = _StridedMockTensor(0x2000, (5,), (1,))
    rtt = _StridedMockTensor(0x3000, (8, 131072), (131072, 1))
    # Simulate cached buffer buf = empty((64, 2048)) sliced to buf[:4, :512]:
    # shape == (4, 512), strides == (2048, 1) -> pt_stride (2048) != max_pages (512)!
    pt_slice = _StridedMockTensor(0x4000, (4, 512), (2048, 1))

    # Existing 6-positional-arg call site must automatically pass pt_stride = stride(0) = 2048
    # plus req_to_token bounds (max_reqs=8, rtt_cols=131072).
    wv3.launch_build_compact_page_table(rpi, pp, rtt, pt_slice, 4, 512)
    assert len(calls) == 1
    assert calls[0] == (0x1000, 0x2000, 0x3000, 0x4000, 4, 131072, 2048, 512, 8, 131072, 0xCAFEBABE)

    # Explicit pt_stride matching the actual pitch is honored; oversized pt_stride is rejected.
    calls.clear()
    wv3.launch_build_compact_page_table(rpi, pp, rtt, pt_slice, 4, 512, pt_stride=2048)
    assert calls[0] == (0x1000, 0x2000, 0x3000, 0x4000, 4, 131072, 2048, 512, 8, 131072, 0xCAFEBABE)
    with pytest.raises(ValueError, match="actual row stride"):
        wv3.launch_build_compact_page_table(rpi, pp, rtt, pt_slice, 4, 512, pt_stride=4096)

    # Guardrails: non-contiguous dim-1, non-2D, or pt_stride < max_pages must raise ValueError.
    pt_col_major = _StridedMockTensor(0x5000, (4, 512), (1, 4))
    with pytest.raises(ValueError, match="2D contiguous on dim 1"):
        wv3.launch_build_compact_page_table(rpi, pp, rtt, pt_col_major, 4, 512)

    pt_1d = _StridedMockTensor(0x5000, (512,), (1,))
    with pytest.raises(ValueError, match="2D contiguous on dim 1"):
        wv3.launch_build_compact_page_table(rpi, pp, rtt, pt_1d, 4, 512)

    pt_too_narrow = _StridedMockTensor(0x5000, (4, 256), (256, 1))
    with pytest.raises(ValueError, match="row stride"):
        wv3.launch_build_compact_page_table(rpi, pp, rtt, pt_too_narrow, 4, 512)


def test_strided_compact_page_table_row_indexing_matches_readers() -> None:
    """Pure-Python memory-layout check reproducing `buf[:bs, :mp]` where `mp < buf.shape[1]`."""
    bs = 4
    buf_cols = 2048
    max_pages = 512
    pt_stride = buf_cols  # stride(0) of buf[:bs, :max_pages]
    sentinel = -999999
    backing = [sentinel] * (bs * buf_cols)

    # Simulate fixed build_compact_page_table_kernel: writes at b * PT_STRIDE + lp.
    for b in range(bs):
        n_pages = 100 + b * 37
        for lp in range(min(n_pages, max_pages)):
            backing[b * pt_stride + lp] = b * 100000 + lp * 64

    # Simulate wgmma_v3 / map_pos_compact_pt / c2f_topk readers: read at b * PT_STRIDE + lp.
    for b in range(bs):
        n_pages = 100 + b * 37
        for lp in range(min(n_pages, max_pages)):
            assert backing[b * pt_stride + lp] == b * 100000 + lp * 64


# =============================================================================
# 2. wgmma_reg_barrier8(d0/d1) in MODE==1 & MODE==0, R_HEADS==8, OVERLAP==True
# =============================================================================


def test_wgmma_reg_barrier8_is_zero_instruction_inline_asm() -> None:
    src = wv3._WGMMA_P64_CUDA_SRC
    pos = src.index("__device__ __forceinline__ void wgmma_reg_barrier8(uint32_t d[8])")
    body = _extract_brace_block(src, pos)
    assert 'asm volatile(""' in body
    for i in range(8):
        assert f'"+r"(d[{i}])' in body
    assert '"memory"' in body


@pytest.mark.parametrize("mode", [1, 0])
def test_r8_overlap_branches_guard_every_wgmma_wait_with_reg_barrier8(mode: int) -> None:
    block = _extract_mode_r8_overlap_block(wv3._WGMMA_P64_CUDA_SRC, mode=mode)

    # Every wgmma_wait<...>() must be immediately followed by wgmma_reg_barrier8(d0|d1).
    waits = re.findall(r"wgmma_wait<[01]>\(\);", block)
    pairs = re.findall(
        r"wgmma_wait<[01]>\(\);\s*wgmma_reg_barrier8\((d[01])\);",
        block,
    )
    assert len(waits) == 5
    assert len(pairs) == len(waits), (
        f"MODE=={mode} R_HEADS==8 OVERLAP==True has {len(waits)} wgmma_wait sites "
        f"but only {len(pairs)} immediately followed by wgmma_reg_barrier8"
    )
    # Exact ping-pong sequence: while(d0, d1), tail_if(d0, d1), tail_else(d0).
    assert pairs == ["d0", "d1", "d0", "d1", "d0"]

    # Every retired accumulator barrier must match the accumulator read by the next epilogue.
    epilogue_accs = re.findall(r"run_epilogue_fast\((d[01]),", block)
    assert epilogue_accs == pairs

    # MODE==1 tail also protects source registers a0..a3 across in-flight WGMMA.
    if mode == 1:
        src_barriers = re.findall(r"wgmma_src_barrier4\((a0_[01]),", block)
        assert src_barriers == ["a0_0", "a0_1", "a0_0", "a0_1", "a0_0"]


# =============================================================================
# 3. Cache key hash invalidates stale .so on any CUDA source change
# =============================================================================


def test_cuda_cache_key_changes_when_wgmma_source_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src_current = wv3._WGMMA_P64_CUDA_SRC
    key_current = cuda_jit.compute_cuda_cache_key(
        src_current, arch="sm_90a", extra_nvcc_flags=wv3._WGMMA_EXTRA_NVCC_FLAGS
    )

    # Mutating either fixed bug produces a strictly different cache key.
    src_old_stride = src_current.replace(
        "int32_t* pt_row = PAGE_TABLE + (int64_t)b * PT_STRIDE;",
        "int32_t* pt_row = PAGE_TABLE + (int64_t)b * MAX_PAGES;",
        1,
    )
    assert src_old_stride != src_current
    key_old_stride = cuda_jit.compute_cuda_cache_key(
        src_old_stride, arch="sm_90a", extra_nvcc_flags=wv3._WGMMA_EXTRA_NVCC_FLAGS
    )
    assert key_old_stride != key_current

    src_missing_barrier = src_current.replace("wgmma_reg_barrier8(d0);", "", 1)
    assert src_missing_barrier != src_current
    key_missing_barrier = cuda_jit.compute_cuda_cache_key(
        src_missing_barrier, arch="sm_90a", extra_nvcc_flags=wv3._WGMMA_EXTRA_NVCC_FLAGS
    )
    assert key_missing_barrier != key_current

    # End-to-end check on get_wgmma_v3_lib: changing _WGMMA_P64_CUDA_SRC triggers a new .so build.
    monkeypatch.setenv("SPARSEATTN_CUDA_CACHE", str(tmp_path))
    built_paths: list[str] = []

    def fake_run(cmd: list[str], **kwargs: Any) -> types.SimpleNamespace:
        out_path = Path(cmd[cmd.index("-o") + 1])
        out_path.write_bytes(b"FAKE_ELF")
        built_paths.append(out_path.name)
        return types.SimpleNamespace(returncode=0, stdout="", stderr="")

    class _FakeCDLL:
        def __init__(self, path: str) -> None:
            self.path = path

        def __getattr__(self, name: str) -> Any:
            sym = types.SimpleNamespace(argtypes=None, restype=None)
            setattr(self, name, sym)
            return sym

    monkeypatch.setattr(cuda_jit.subprocess, "run", fake_run)
    monkeypatch.setattr(cuda_jit.ctypes, "CDLL", _FakeCDLL)
    monkeypatch.setattr(wv3, "_LIB_CACHE", None)

    lib1 = wv3.get_wgmma_v3_lib()
    assert f"libwgmma_v3_{key_current}.so" == Path(lib1.path).name
    assert len(built_paths) == 1

    # Simulate a CUDA source change -> must rebuild under a new hashed .so path.
    monkeypatch.setattr(wv3, "_WGMMA_P64_CUDA_SRC", src_current + "\n// bump\n")
    monkeypatch.setattr(wv3, "_LIB_CACHE", None)
    lib2 = wv3.get_wgmma_v3_lib()
    assert Path(lib2.path).name != Path(lib1.path).name
    assert len(built_paths) == 2
