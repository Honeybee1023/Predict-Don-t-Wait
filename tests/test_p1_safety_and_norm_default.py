"""Pure-CPU unit tests for P1 safety, concurrency hygiene, WGMMA WAR fixes, and norm default.

Runs cleanly with or without PyTorch/Triton installed (zero GPU/SSH required).
"""

from __future__ import annotations

import ast
import ctypes
import importlib.util
import math
import os
import py_compile
import re
import struct
import sys
import types
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
DECODE_DIR = REPO_ROOT / "sparseattn" / "decode"

FP8_QUANT_FUSION_PY = DECODE_DIR / "fp8_quant_fusion.py"
RADIX_TOPP_PY = DECODE_DIR / "radix_sharded_topp.py"
C2F_TOPK_PY = DECODE_DIR / "c2f_topk_cuda.py"
WGMMA_P64_PY = DECODE_DIR / "wgmma_p64_cuda.py"
FASTPATH_PY = DECODE_DIR / "sglang_qwen38_fastpath.py"
GDN_HOOKS_PY = DECODE_DIR / "sglang_gdn_fastpath_hooks.py"
SHARDED_VERIFY_PY = DECODE_DIR / "sglang_sharded_verify_sampler.py"
FASTPATH_CU = DECODE_DIR / "fastpath_cuda.cu"


def _load_module_with_optional_stubs(
    mod_name: str, path: Path, *, stub_torch_triton: bool = True
) -> types.ModuleType:
    """Import a module cleanly on CPU-only hosts even when torch/triton are absent."""
    saved: dict[str, Any] = {}
    injected: list[str] = []
    if stub_torch_triton:
        if "torch" not in sys.modules:
            try:
                import torch  # noqa: F401
            except ImportError:
                fake_torch = types.ModuleType("torch")

                class _FakeTensor:
                    pass

                fake_torch.Tensor = _FakeTensor
                fake_torch.float16 = "float16"
                fake_torch.bfloat16 = "bfloat16"
                fake_torch.float32 = "float32"
                fake_torch.int16 = "int16"
                fake_torch.int32 = "int32"
                fake_torch.int64 = "int64"
                fake_torch.bool = "bool"
                fake_torch.float8_e4m3fn = "float8_e4m3fn"
                fake_nn = types.ModuleType("torch.nn")
                fake_nn.Module = object
                fake_nn_f = types.ModuleType("torch.nn.functional")
                fake_nn.functional = fake_nn_f
                fake_torch.nn = fake_nn
                fake_torch.cuda = types.SimpleNamespace(is_available=lambda: False)
                sys.modules["torch"] = fake_torch
                sys.modules["torch.nn"] = fake_nn
                sys.modules["torch.nn.functional"] = fake_nn_f
                injected.extend(["torch", "torch.nn", "torch.nn.functional"])
        if "triton" not in sys.modules:
            try:
                import triton  # noqa: F401
            except ImportError:
                fake_tl = types.ModuleType("triton.language")
                fake_tl.constexpr = Any
                fake_triton = types.ModuleType("triton")
                fake_triton.jit = lambda fn=None, **kw: (fn if fn is not None else (lambda f: f))
                fake_triton.autotune = lambda **kw: (lambda f: f)
                fake_triton.Config = lambda *a, **kw: None
                fake_triton.language = fake_tl
                sys.modules["triton"] = fake_triton
                sys.modules["triton.language"] = fake_tl
                injected.extend(["triton", "triton.language"])
    if injected:
        sv_key = "sparseattn.decode.sglang_sharded_verify_sampler"
        saved[sv_key] = sys.modules.pop(sv_key, None)
    try:
        spec = importlib.util.spec_from_file_location(mod_name, str(path))
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        saved[mod_name] = sys.modules.get(mod_name)
        sys.modules[mod_name] = mod
        spec.loader.exec_module(mod)
        return mod
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v
        for k in injected:
            sys.modules.pop(k, None)


# =============================================================================
# 1. py_compile on ALL modified Python files
# =============================================================================


@pytest.mark.parametrize(
    "path",
    [FP8_QUANT_FUSION_PY, RADIX_TOPP_PY, C2F_TOPK_PY, WGMMA_P64_PY, FASTPATH_PY, SHARDED_VERIFY_PY],
)
def test_py_compile_all_modified_files(path: Path) -> None:
    py_compile.compile(str(path), doraise=True)


# =============================================================================
# 2. fp8_quant_fusion._uses_cute_gemma_norm default + opt-in toggle
# =============================================================================


def test_uses_cute_gemma_norm_default_off_and_toggles(monkeypatch: pytest.MonkeyPatch) -> None:
    mod = _load_module_with_optional_stubs("_test_fp8_quant_fusion", FP8_QUANT_FUSION_PY)

    # Docstring records the H200 48L CUDA-Graph measurement.
    doc = mod._uses_cute_gemma_norm.__doc__ or ""
    assert "161.6 us" in doc and "406.8 us" in doc

    # Default (unset) -> False (fast 20-warp kernel).
    monkeypatch.delenv("SGLANG_FASTPATH_FP8_NORM_CUTE", raising=False)
    assert mod._uses_cute_gemma_norm() is False

    # Explicit "0" / "false" / "off" -> False.
    for val in ("0", "false", "no", "off", ""):
        monkeypatch.setenv("SGLANG_FASTPATH_FP8_NORM_CUTE", val)
        assert mod._uses_cute_gemma_norm() is False

    # Explicit "1" / "true" -> True (A/B benchmark toggle).
    for val in ("1", "true", "yes", "on"):
        monkeypatch.setenv("SGLANG_FASTPATH_FP8_NORM_CUTE", val)
        assert mod._uses_cute_gemma_norm() is True

    # "auto" delegates to the flashinfer probe.
    monkeypatch.setenv("SGLANG_FASTPATH_FP8_NORM_CUTE", "auto")
    mod._probe_flashinfer_cute_gemma_norm.cache_clear()
    fake_sgl_kernel = types.ModuleType("sgl_kernel")
    fake_sgl_kernel.elementwise = types.SimpleNamespace(
        _has_flashinfer=True,
        _flashinfer_norm=types.SimpleNamespace(_USE_CUDA_NORM=False),
    )
    monkeypatch.setitem(sys.modules, "sgl_kernel", fake_sgl_kernel)
    assert mod._uses_cute_gemma_norm() is True

    mod._probe_flashinfer_cute_gemma_norm.cache_clear()
    fake_sgl_kernel.elementwise._flashinfer_norm._USE_CUDA_NORM = True
    assert mod._uses_cute_gemma_norm() is False


# =============================================================================
# 3. radix_sharded_topp.py: -0.0 canonicalization, Pass-2/3 consistency,
#    top_p == 1.0 exact bypass, int64 rng_base, all--inf guard
# =============================================================================


def _py_bf16_u16_to_ord16(raw_u16: int) -> int:
    """Pure-Python mirror of radix_sharded_topp._bf16_i16_to_ord16."""
    u16 = raw_u16 & 0xFFFF
    if u16 == 0x8000:
        u16 = 0
    is_neg = (u16 & 0x8000) != 0
    is_nan = (u16 & 0x7FFF) > 0x7F80
    if is_nan:
        return 0
    return ((~u16) & 0xFFFF) if is_neg else (u16 ^ 0x8000)


def _u16_bf16_to_float(u16: int) -> float:
    return struct.unpack(">f", struct.pack(">I", (u16 & 0xFFFF) << 16))[0]


def _float_to_bf16_u16(val: float) -> int:
    bits = struct.unpack(">I", struct.pack(">f", val))[0]
    return (bits >> 16) & 0xFFFF


def test_radix_topp_neg_zero_canonicalization_all_bf16_patterns() -> None:
    src = RADIX_TOPP_PY.read_text(encoding="utf-8")
    # Both Triton kernel and PyTorch draft_ord16 path canonicalize -0.0 (0x8000) -> 0.
    assert "u16 = tl.where(u16 == 0x8000, 0, u16)" in src
    assert "dl_i16 = torch.where(dl_i16 == 0x8000, torch.zeros_like(dl_i16), dl_i16)" in src

    # Exhaustive check across all 65,536 BF16 bit patterns.
    pos_zero = _py_bf16_u16_to_ord16(0x0000)
    neg_zero = _py_bf16_u16_to_ord16(0x8000)
    assert pos_zero == neg_zero == 0x8000
    assert (pos_zero >> 8) == (neg_zero >> 8) == 128
    assert (pos_zero & 0xFF) == (neg_zero & 0xFF) == 0

    non_nan: list[tuple[float, int, int]] = []
    for raw in range(0x10000):
        f = _u16_bf16_to_float(raw)
        o = _py_bf16_u16_to_ord16(raw)
        if math.isnan(f):
            assert o == 0
        else:
            non_nan.append((f, o, raw))

    # Strict monotonicity across all non-NaN BF16 values, with -0.0 == +0.0.
    non_nan.sort(key=lambda t: (t[0], t[2]))
    for (f0, o0, _), (f1, o1, _) in zip(non_nan, non_nan[1:]):
        if f0 == f1:
            assert o0 == o1
        else:
            assert o0 < o1


def test_radix_topp_pass2_pass3_threshold_consistency_and_topp_one() -> None:
    src = RADIX_TOPP_PY.read_text(encoding="utf-8")
    # Pass 2 and Pass 3 must use identical scaled & prob thresholds (no -40.0 / > 0.0 drift).
    assert "scaled > -40.0" not in src
    assert src.count("prob = tl.where(finite & (scaled > -20.0), tl.exp(scaled) * inv_z, 0.0)") == 2
    assert src.count("active = finite & (prob >= 1e-8)") == 2
    # Exact full-vocab bypass when req_p >= 1.0.
    assert "is_full = req_p >= 1.0" in src
    # int64 rng_base avoids int32 overflow.
    assert "rng_base = row.to(tl.int64) * VOCAB_SIZE" in src
    assert "rng_base + global_v.to(tl.int64)" in src
    # All--inf row guard prevents (-inf) - (-inf) = NaN.
    assert "lmax_finite = torch.isfinite(lmax_all) & torch.isfinite(gmax).unsqueeze(1)" in src

    # Pure-Python simulation of Pass 1 + Pass 2 + Pass 3 on a low-temp distribution where a
    # single BF16 hi-bin contains both active (prob >= 1e-8) and sub-threshold (prob < 1e-8) tokens.
    logits_u16 = (
        [_float_to_bf16_u16(10.0)] * 2
        + [_float_to_bf16_u16(9.0)] * 5
        + [_float_to_bf16_u16(8.0625)] * 200  # Same hi-bin as 9.0/10.0, tiny prob at T=0.1!
        + [0x8000, 0x0000]  # -0.0 and +0.0
    )
    temp = 0.1
    inv_t = 1.0 / temp
    xs = [_u16_bf16_to_float(u) for u in logits_u16]
    gmax = max(x * inv_t for x in xs)
    gz = sum(math.exp(x * inv_t - gmax) for x in xs)
    inv_z = 1.0 / gz

    hist_hi = [0.0] * 256
    for u, x in zip(logits_u16, xs):
        scaled = x * inv_t - gmax
        prob = math.exp(scaled) * inv_z if scaled > -20.0 else 0.0
        if prob >= 1e-8:
            ord16 = _py_bf16_u16_to_ord16(u)
            hist_hi[ord16 >> 8] += prob

    # For EVERY hi-bin, Pass 3 with identical predicate reproduces hist_hi[hi] exactly.
    for target_hi in range(256):
        hist_lo = [0.0] * 256
        for u, x in zip(logits_u16, xs):
            ord16 = _py_bf16_u16_to_ord16(u)
            if (ord16 >> 8) != target_hi:
                continue
            scaled = x * inv_t - gmax
            prob = math.exp(scaled) * inv_z if scaled > -20.0 else 0.0
            if prob >= 1e-8:
                hist_lo[ord16 & 0xFF] += prob
        assert math.isclose(sum(hist_lo), hist_hi[target_hi], rel_tol=1e-6, abs_tol=1e-12)

    # All--inf row guard simulation.
    lmax_all = [float("-inf")] * 4
    lsum_all = [0.0] * 4
    row_gmax = max(lmax_all)
    diffs = [
        (lm - row_gmax) if (math.isfinite(lm) and math.isfinite(row_gmax)) else float("-inf")
        for lm in lmax_all
    ]
    gz_inf = max(sum(ls * math.exp(d) for ls, d in zip(lsum_all, diffs)), 1e-20)
    assert math.isfinite(gz_inf) and gz_inf == 1e-20


# =============================================================================
# 4. fcntl.flock + atomic os.replace concurrency hygiene
# =============================================================================


@pytest.mark.parametrize("path", [FP8_QUANT_FUSION_PY, C2F_TOPK_PY, WGMMA_P64_PY])
def test_nvcc_builders_use_flock_and_atomic_replace(path: Path) -> None:
    src = path.read_text(encoding="utf-8")
    tree = ast.parse(src)
    imports = {
        alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.Import)
        for alias in node.names
    }
    assert "fcntl" in imports
    assert "fcntl.flock(" in src
    assert "fcntl.LOCK_EX" in src
    assert ".tmp.so" in src
    assert "os.replace(tmp_so, so_path)" in src


def test_radix_sharded_topp_is_pure_triton_no_nvcc() -> None:
    src = RADIX_TOPP_PY.read_text(encoding="utf-8")
    assert "nvcc" not in src
    assert "subprocess" not in src


def test_c2f_and_wgmma_flock_prevents_redundant_nvcc_compile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    c2f = _load_module_with_optional_stubs("_test_c2f_flock", C2F_TOPK_PY, stub_torch_triton=False)
    wgmma = _load_module_with_optional_stubs("_test_wgmma_flock", WGMMA_P64_PY, stub_torch_triton=False)

    monkeypatch.setenv("SPARSE_BUILD_DIR", str(tmp_path / "c2f"))
    monkeypatch.setenv("SPARSEATTN_CUDA_CACHE", str(tmp_path / "wgmma"))

    events: list[str] = []

    def fake_flock(fd: int, op: int) -> None:
        events.append(f"flock:{op}")

    def fake_run(cmd: list[str], **kwargs: Any) -> types.SimpleNamespace:
        out_idx = cmd.index("-o") + 1
        out_path = Path(cmd[out_idx])
        assert out_path.name.endswith(".tmp.so")
        out_path.write_bytes(b"ELF_FAKE")
        events.append(f"nvcc:{out_path.name}")
        return types.SimpleNamespace(returncode=0, stdout="", stderr="")

    class FakeCDLL:
        def __init__(self, path: str) -> None:
            self.path = path

        def __getattr__(self, name: str) -> Any:
            sym = types.SimpleNamespace(argtypes=None, restype=None)
            setattr(self, name, sym)
            return sym

    monkeypatch.setattr(c2f.fcntl, "flock", fake_flock)
    monkeypatch.setattr(c2f.subprocess, "run", fake_run)
    monkeypatch.setattr(c2f.ctypes, "CDLL", FakeCDLL)
    c2f._LIB = None

    lib1 = c2f.build_c2f_topk_cuda_lib()
    assert Path(lib1.path).exists()
    assert events[0].startswith("flock:")
    assert any(e.startswith("nvcc:") for e in events)

    # Simulate second rank (fresh process cache `_LIB = None`) hitting warm cache under lock.
    events.clear()
    c2f._LIB = None
    lib2 = c2f.build_c2f_topk_cuda_lib()
    assert lib2.path == lib1.path
    assert events == [f"flock:{c2f.fcntl.LOCK_EX}"]  # No redundant nvcc!

    # Same verification for wgmma_p64_cuda.
    events.clear()
    monkeypatch.setattr(wgmma.fcntl, "flock", fake_flock)
    monkeypatch.setattr(wgmma.subprocess, "run", fake_run)
    monkeypatch.setattr(wgmma.ctypes, "CDLL", FakeCDLL)
    wgmma._LIB_CACHE = None

    wlib1 = wgmma.get_wgmma_v3_lib()
    assert Path(wlib1.path).exists()
    assert events[0].startswith("flock:")
    assert any(e.startswith("nvcc:") for e in events)

    events.clear()
    wgmma._LIB_CACHE = None
    wlib2 = wgmma.get_wgmma_v3_lib()
    assert wlib2.path == wlib1.path
    assert events == [f"flock:{wgmma.fcntl.LOCK_EX}"]


# =============================================================================
# 5. wgmma_p64_cuda.py: SM90 WGMMA WAR hazard fixes + BF16 w_t cast + act_mode=0 guard
# =============================================================================


def test_wgmma_war_hazard_fixes_in_cuda_source() -> None:
    src = WGMMA_P64_PY.read_text(encoding="utf-8")
    # Old hazardous overwrite in MODE==0 OVERLAP and INT4 !ACT_LSE is completely gone.
    assert "k0_2 = k0_4" not in src
    assert "k0_4 = 0" not in src
    # INT4 issue_wgmma_16 takes hoisted caller-owned operand-A arrays a[4], c[4].
    assert "auto issue_wgmma_16 = [&](uint32_t d[N_REGS], uint32_t k0, uint32_t k1,\n                              uint32_t a[4], uint32_t c[4])" in src
    # Both FP8 MODE==0 OVERLAP and INT4 loops emit wgmma_src_barrier after retiring wgmma_wait.
    assert "wgmma_src_barrier2(k0_0, k1_0);" in src
    assert "wgmma_src_barrier2(k0_1, k1_1);" in src
    assert "wgmma_src_barrier4(a0[0], a0[1], a0[2], a0[3]);" in src
    assert "wgmma_src_barrier4(c0[0], c0[1], c0[2], c0[3]);" in src
    assert "wgmma_src_barrier4(a1[0], a1[1], a1[2], a1[3]);" in src
    assert "wgmma_src_barrier4(c1[0], c1[1], c1[2], c1[3]);" in src


def test_wgmma_launch_bf16_weight_cast_and_sm_cm_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    wgmma = _load_module_with_optional_stubs("_test_wgmma_launch", WGMMA_P64_PY, stub_torch_triton=False)

    class _MockTensor:
        def __init__(self, dtype: str, ptr: int, shape: tuple[int, ...] = (2, 16)) -> None:
            self.dtype = dtype
            self._ptr = ptr
            self.shape = shape
            self.device = "cuda:0"

        def data_ptr(self) -> int:
            return self._ptr

        def stride(self, dim: int = 0) -> int:
            return self.shape[-1]

        def is_contiguous(self) -> bool:
            return True

        def to(self, dtype: str) -> "_MockTensor":
            return _MockTensor(dtype, self._ptr + 0x1000, self.shape)

    fake_torch = types.SimpleNamespace(
        float16="float16",
        bfloat16="bfloat16",
        float32="float32",
        cuda=types.SimpleNamespace(
            current_stream=lambda dev: types.SimpleNamespace(cuda_stream=12345),
            get_device_properties=lambda dev: types.SimpleNamespace(multi_processor_count=132),
        ),
    )
    monkeypatch.setattr(wgmma, "torch", fake_torch)

    captured: list[tuple[Any, ...]] = []
    fake_lib = types.SimpleNamespace(
        launch_wgmma_v3_fp8=lambda *args: (captured.append(args) or 0),
        launch_wgmma_v3_d32_int4=lambda *args: (captured.append(args) or 0),
    )
    monkeypatch.setattr(wgmma, "get_wgmma_v3_lib", lambda: fake_lib)

    t_f16 = _MockTensor("float16", 0x100)
    t_bf16 = _MockTensor("bfloat16", 0x200)
    t_f32 = _MockTensor("float32", 0x300)
    t_i32 = _MockTensor("int32", 0x400)

    # 1) BF16 w_t in FP8 branch must cast to float32 (avoiding 2x OOB read on BF16 pointer).
    wgmma.launch_wgmma_v3_score(
        t_f16, t_bf16, t_f16, None, t_i32, t_i32, t_i32, t_i32, t_bf16, None,
        2, 128, 0, 0, 0, 0, 1, 8, 1, d_dim=16, is_int4=False,
    )
    assert len(captured) == 1
    args = captured[0]
    w_is_f16_arg = args[3]
    w_ptr_arg = args[6]
    assert w_is_f16_arg == 0
    assert w_ptr_arg == 0x200 + 0x1000  # Cast FP32 buffer, NOT raw BF16 ptr 0x200!

    # 2) Passing both sm_f32 and chunk_max_out in FP8 act_mode=0 must raise ValueError.
    with pytest.raises(ValueError, match="does not support writing both sm_f32 and chunk_max_out"):
        wgmma.launch_wgmma_v3_score(
            t_f16, t_f16, t_f16, None, t_i32, t_i32, t_i32, t_i32, t_bf16, t_f32,
            2, 128, 16, 0, 0, 0, 1, 8, 1, d_dim=32, is_int4=False, act_mode=0,
            chunk_max_out=t_f32,
        )

    # 3) act_mode=1 (ReGLU) allows both sm_f32 and chunk_max_out cleanly.
    captured.clear()
    wgmma.launch_wgmma_v3_score(
        t_f16, t_f16, t_f16, None, t_i32, t_i32, t_i32, t_i32, t_bf16, t_f32,
        2, 128, 16, 0, 0, 0, 1, 8, 1, d_dim=32, is_int4=False, act_mode=1,
        chunk_max_out=t_f32,
    )
    assert len(captured) == 1


# =============================================================================
# 6. sglang_qwen38_fastpath.py & fastpath_cuda.cu fixes
# =============================================================================


def test_fastpath_dead_code_topp_one_gdn_gate_conv1d_zero_and_fp8_clamp() -> None:
    fp_src = FASTPATH_PY.read_text(encoding="utf-8")
    gdn_src = GDN_HOOKS_PY.read_text(encoding="utf-8")
    sv_src = SHARDED_VERIFY_PY.read_text(encoding="utf-8")
    combined_src = fp_src + "\n" + gdn_src + "\n" + sv_src
    cu_src = FASTPATH_CU.read_text(encoding="utf-8")

    # Dead fused_mtp_dual_gemma_rmsnorm_cat & unreachable SGLANG_FASTPATH_SHARD_TOPP_K removed.
    assert "def _fused_mtp_dual_gemma_rmsnorm_cat_kernel" not in combined_src
    assert "def fused_mtp_dual_gemma_rmsnorm_cat(" not in combined_src
    assert "SGLANG_FASTPATH_SHARD_TOPP_K" not in combined_src
    # Active replacement & scripts/test_p32_sharded_topp.py dependencies remain intact (in extracted module).
    assert "def fused_mtp_dual_gemma_rmsnorm_cat_any_slice(" in sv_src
    assert "def _local_shard_lse_kernel(" in sv_src
    assert "def _pack_local_topk_lse_fp32_kernel(" in sv_src

    # top_p == 1.0 allowed in sharded verify dispatch (no `< 1.0` leftover).
    assert "0.0 < float(r.sampling_params.top_p) < 1.0" not in combined_src
    assert "0.0 < float(r.sampling_params.top_p) <= 1.0" in sv_src

    # GDN input_layernorm FP8 fusion gated on lin_attn._fastpath_qkvzba_fused.
    assert 'and getattr(lin_attn, "_fastpath_qkvzba_fused", False)' in fp_src

    # Triton conv1d kernel zeroes padded rows (cs_slot == pad_slot_id).
    assert re.search(
        r"if \(cs_slot == pad_slot_id\).*:\s+zeros = tl\.zeros\(\(BLOCK_N,\), dtype=tl\.float32\)",
        gdn_src,
    )

    # CUDA conv1d kernel zeroes padded rows before returning.
    assert re.search(
        r"if \(cs_slot == pad_slot_id[^)]*\)\s*\{\s*const __nv_bfloat16 zero_bf = __float2bfloat16\(0\.0f\);",
        cu_src,
    )

    # Symmetric FP8 clamp in rms_norm_gated_v128_cuda_kernel.
    assert "fmaxf(fminf(values[j] * factor, 448.f), -448.f)" in cu_src


def test_preselected_draft_logits_getitem_applies_slices_masks_and_select_index() -> None:
    if importlib.util.find_spec("torch") is not None:
        pytest.skip("exercises the module against a stub Tensor; runs only where PyTorch is not installed")
    mod = _load_module_with_optional_stubs("_test_fastpath_ps", FASTPATH_PY)

    class _TinyTensor(mod.Tensor):  # type: ignore[misc]
        def __init__(self, rows: list[list[int]], dtype: str = "float32") -> None:
            self.rows = rows
            self.dtype = dtype
            self.ndim = 1 if (rows and not isinstance(rows[0], list)) else 2
            self.shape = (len(rows),) if self.ndim == 1 else (len(rows), len(rows[0]) if rows else 0)

        def __getitem__(self, item: Any) -> "_TinyTensor":
            if isinstance(item, slice):
                return _TinyTensor(self.rows[item], self.dtype)
            if isinstance(item, _TinyTensor) and item.dtype == mod.torch.bool:
                return _TinyTensor([r for r, keep in zip(self.rows, item.rows) if keep], self.dtype)
            if isinstance(item, int):
                return _TinyTensor(self.rows[item], self.dtype)
            raise TypeError(f"unexpected item {item!r}")

    data = _TinyTensor([[i, i + 100] for i in range(10)])
    wrap = mod._PreSelectedDraftLogits(data)

    # 1) Real sub-slice applies slice bounds and preserves _PreSelectedDraftLogits wrapper.
    sub = wrap[2:6]
    assert isinstance(sub, mod._PreSelectedDraftLogits)
    assert sub._tensor.rows == [[2, 102], [3, 103], [4, 104], [5, 105]]

    # 2) Replay slice [:raw_num_tokens] (stop > bs) keeps all pre-selected rows.
    full = wrap[:40]
    assert isinstance(full, mod._PreSelectedDraftLogits)
    assert full._tensor.rows == data.rows

    # 3) 1D integer select_index with unpruned offsets (>= len(data)) unwraps in O(1) without OOB!
    sel_idx = _TinyTensor([3, 7, 11, 15, 19, 23, 27, 31, 35, 39], dtype="int64")
    unwrapped = full[sel_idx]
    assert unwrapped.rows == data.rows

    # 4) 1D boolean mask actually filters rows.
    mask = _TinyTensor([i % 2 == 0 for i in range(10)], dtype=mod.torch.bool)
    masked = wrap[mask]
    assert masked.rows == [[0, 100], [2, 102], [4, 104], [6, 106], [8, 108]]

    # 5) Scalar index forwards cleanly.
    row3 = wrap[3]
    assert row3.rows == [3, 103]
