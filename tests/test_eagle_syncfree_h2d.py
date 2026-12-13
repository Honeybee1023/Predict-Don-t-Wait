"""Unit tests for PR #13: Zero-Sync Pinned H2D for EAGLE-3 Decode & EXTEND Paths.

Verifies without requiring a GPU:
1. Strict zero pageable H2D guarantee via ``PageableH2DTrapTensor``: ANY CPU->CUDA
   ``.to(...)`` call with ``pin_memory=False`` (even with ``non_blocking=True``)
   or ``non_blocking=False`` raises ``PageableH2DViolationError``.
2. Bit-exact parity against verbatim SGLang 0.5.23 implementations of:
   - ``speculative/eagle_utils.py::eagle_prepare_for_decode`` (including the
     ``num_needed_tokens == 0`` zero-alloc/zero-H2D fast path and pure-Python
     PR #26972 ``row_width`` assert)
   - ``mem_cache/allocation.py::alloc_for_extend`` (3 pageable H2Ds -> 1 packed
     pinned async ``int64`` H2D + ``schedule_batch`` rebinding without forced import)
   - ``model_executor/forward_batch_info.py::ForwardBatch.init_new`` (packed
     pinned async ``int32`` ``[extend_seq_lens, extend_prefix_lens]`` + pinned
     ``global_num_tokens*``, mRoPE list restoration, ``DECODE``/``IDLE``/
     ``TARGET_VERIFY`` safety, full ``*args, **kwargs`` forwarding)
3. PR #12 + PR #13 composability in both installation orders.
4. Opt-in ``SGLANG_EAGLE_SYNCFREE_H2D`` env gating, idempotency, single banner,
   and upstream patch zero-sparse-coupling verification.
"""

from __future__ import annotations

import copy
import importlib.util
import logging
import random
import sys
import types
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, Iterator, List, Optional, Tuple

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
PATCH_MODULE_PATH = REPO_ROOT / "sparseattn" / "decode" / "sglang_scheduler_patches.py"
UPSTREAM_PATCH_PATH = (
    REPO_ROOT / "docs" / "upstream_prs" / "v0_5_17" / "pr13_eagle_extend_pinned_h2d_v0523.patch"
)


def _load_patch_module():
    spec = importlib.util.spec_from_file_location(
        "sglang_scheduler_patches_pr13_under_test", PATCH_MODULE_PATH
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# Strict Pageable-H2D Trap Tensor & lightweight torch stub
# ---------------------------------------------------------------------------


class PageableH2DViolationError(AssertionError):
    """Raised whenever a CPU->CUDA H2D transfer is unpinned or blocking."""


class _H2DMonitor:
    def __init__(self, trap: bool = True):
        self.trap = trap
        self.violations: List[str] = []
        self.pinned_h2d_events: List[Dict[str, Any]] = []
        self.cpu_tensor_allocs: int = 0

    def record_h2d(
        self,
        *,
        shape: Tuple[int, ...],
        dtype: str,
        pin_memory: bool,
        non_blocking: bool,
        dst_device: str,
    ) -> None:
        if not pin_memory or not non_blocking:
            msg = (
                f"Forbidden pageable/blocking H2D to {dst_device}: "
                f"shape={shape} dtype={dtype} pin_memory={pin_memory} "
                f"non_blocking={non_blocking}"
            )
            self.violations.append(msg)
            if self.trap:
                raise PageableH2DViolationError(msg)
        else:
            self.pinned_h2d_events.append(
                {
                    "shape": shape,
                    "dtype": dtype,
                    "pin_memory": pin_memory,
                    "non_blocking": non_blocking,
                    "dst_device": dst_device,
                }
            )


_ACTIVE_H2D_MONITOR = _H2DMonitor(trap=False)


@contextmanager
def h2d_trap(enabled: bool = True) -> Iterator[_H2DMonitor]:
    global _ACTIVE_H2D_MONITOR
    prev = _ACTIVE_H2D_MONITOR
    mon = _H2DMonitor(trap=enabled)
    _ACTIVE_H2D_MONITOR = mon
    try:
        yield mon
    finally:
        _ACTIVE_H2D_MONITOR = prev


def _norm_dev(device: Any) -> str:
    return "cpu" if device is None else str(device)


def _is_cuda_dev(device: str) -> bool:
    return device.startswith("cuda")


def _cast_nested(data: Any, dtype: str) -> Any:
    if isinstance(data, list):
        return [_cast_nested(x, dtype) for x in data]
    if dtype == "bool":
        return bool(data)
    return int(data)


class PageableH2DTrapTensor:
    """Minimal 0D/1D/2D tensor that traps unpinned or blocking CPU->CUDA H2D."""

    def __init__(
        self,
        data: Any,
        *,
        dtype: str = "int64",
        device: str = "cpu",
        pin_memory: bool = False,
    ):
        self.dtype = str(dtype)
        self.device = _norm_dev(device)
        self.pin_memory = bool(pin_memory)
        if isinstance(data, PageableH2DTrapTensor):
            self._data = _cast_nested(copy.deepcopy(data._data), self.dtype)
        elif isinstance(data, (list, tuple)):
            self._data = _cast_nested(list(data), self.dtype)
        else:
            self._data = _cast_nested(data, self.dtype)

    @property
    def shape(self) -> Tuple[int, ...]:
        dims: List[int] = []
        cur = self._data
        while isinstance(cur, list):
            dims.append(len(cur))
            if not cur:
                break
            cur = cur[0]
        return tuple(dims)

    def __len__(self) -> int:
        if not isinstance(self._data, list):
            raise TypeError("len() of 0-d tensor")
        return len(self._data)

    def is_pinned(self) -> bool:
        return self.pin_memory and self.device == "cpu"

    def to(
        self,
        device: Any = None,
        dtype: Any = None,
        non_blocking: bool = False,
        **kwargs: Any,
    ) -> "PageableH2DTrapTensor":
        if device is None and "device" in kwargs:
            device = kwargs["device"]
        # Handle positional dtype-only call like t.to(torch.int64)
        if device in ("int32", "int64", "uint64", "bool"):
            dtype = device
            device = None
        dst_dev = self.device if device is None else _norm_dev(device)
        dst_dtype = self.dtype if dtype is None else str(dtype)

        if self.device == "cpu" and _is_cuda_dev(dst_dev):
            _ACTIVE_H2D_MONITOR.record_h2d(
                shape=self.shape,
                dtype=dst_dtype,
                pin_memory=self.pin_memory,
                non_blocking=bool(non_blocking),
                dst_device=dst_dev,
            )

        return PageableH2DTrapTensor(
            copy.deepcopy(self._data),
            dtype=dst_dtype,
            device=dst_dev,
            pin_memory=False if _is_cuda_dev(dst_dev) else self.pin_memory,
        )

    def tolist(self) -> Any:
        return copy.deepcopy(self._data)

    def max(self) -> "PageableH2DTrapTensor":
        flat = self._flatten(self._data)
        return PageableH2DTrapTensor(max(flat), dtype=self.dtype, device=self.device)

    @classmethod
    def _flatten(cls, obj: Any) -> List[int]:
        if not isinstance(obj, list):
            return [int(obj)]
        out: List[int] = []
        for x in obj:
            out.extend(cls._flatten(x))
        return out

    def __int__(self) -> int:
        if isinstance(self._data, list):
            raise TypeError("only 0-d tensor can be converted to int")
        return int(self._data)

    def __getitem__(self, idx: Any) -> "PageableH2DTrapTensor":
        val = self._data[idx]
        return PageableH2DTrapTensor(
            val,
            dtype=self.dtype,
            device=self.device,
            pin_memory=self.pin_memory,
        )

    def __eq__(self, other: Any) -> Any:
        if isinstance(other, PageableH2DTrapTensor):
            return self._data == other._data
        return NotImplemented

    def __repr__(self) -> str:
        return (
            f"PageableH2DTrapTensor({self._data!r}, dtype={self.dtype}, "
            f"device={self.device!r}, pin={self.pin_memory})"
        )


def _build_fake_torch(*, cuda_available: bool = True) -> types.ModuleType:
    ft = types.ModuleType("torch")
    ft.Tensor = PageableH2DTrapTensor
    ft.int32 = "int32"
    ft.int64 = "int64"
    ft.uint64 = "uint64"
    ft.bool = "bool"

    def _tensor(
        data: Any,
        *,
        dtype: Any = None,
        device: Any = None,
        pin_memory: bool = False,
    ) -> PageableH2DTrapTensor:
        dev = _norm_dev(device)
        if dev == "cpu":
            _ACTIVE_H2D_MONITOR.cpu_tensor_allocs += 1
        dt = "int64" if dtype is None else str(dtype)
        return PageableH2DTrapTensor(
            data, dtype=dt, device=dev, pin_memory=bool(pin_memory)
        )

    def _empty(
        shape: Any,
        *,
        dtype: Any = "int64",
        device: Any = "cpu",
    ) -> PageableH2DTrapTensor:
        if isinstance(shape, int):
            shape = (shape,)
        if len(shape) == 1:
            data: Any = [0] * shape[0]
        elif len(shape) == 2:
            data = [[0] * shape[1] for _ in range(shape[0])]
        else:
            data = []
        return PageableH2DTrapTensor(data, dtype=str(dtype), device=_norm_dev(device))

    def _full(
        shape: Any,
        fill_value: int,
        *,
        dtype: Any = "int64",
        device: Any = "cpu",
    ) -> PageableH2DTrapTensor:
        if isinstance(shape, int):
            shape = (shape,)
        assert len(shape) == 1
        return PageableH2DTrapTensor(
            [fill_value] * shape[0], dtype=str(dtype), device=_norm_dev(device)
        )

    def _cat(tensors: List[PageableH2DTrapTensor], dim: int = 0) -> PageableH2DTrapTensor:
        assert dim == 0
        dev = tensors[0].device if tensors else "cpu"
        dt = tensors[0].dtype if tensors else "int64"
        out: List[Any] = []
        for t in tensors:
            out.extend(t.tolist())
        return PageableH2DTrapTensor(out, dtype=dt, device=dev)

    ft.tensor = _tensor
    ft.empty = _empty
    ft.full = _full
    ft.cat = _cat
    ft.cuda = SimpleNamespace(is_available=lambda: cuda_available)
    return ft


# ---------------------------------------------------------------------------
# Verbatim SGLang 0.5.23 stubs for eagle_utils, allocation, forward_batch_info
# ---------------------------------------------------------------------------


@dataclass
class _StubReqKvInfo:
    kv_allocated_len: int
    swa_evicted_seqlen: int = 0


class _StubForwardMode:
    def __init__(self, mode: str):
        self.mode = mode  # "EXTEND", "DECODE", "TARGET_VERIFY", "IDLE"

    def is_decode_or_idle(self) -> bool:
        return self.mode in ("DECODE", "IDLE")

    def is_decode(self) -> bool:
        return self.mode == "DECODE"

    def is_target_verify(self) -> bool:
        return self.mode == "TARGET_VERIFY"

    def is_idle(self) -> bool:
        return self.mode == "IDLE"

    def is_extend(self, include_draft_extend_v2: bool = False) -> bool:
        return self.mode == "EXTEND"


@contextmanager
def sglang_pr13_stub_env(
    *,
    cuda_available: bool = True,
    pin_available: bool = True,
    eagle_topk: int = 4,
    alloc_reserve: int = 8,
    preload_schedule_batch: bool = True,
) -> Iterator[SimpleNamespace]:
    """Build isolated SGLang 0.5.23 stubs matching verbatim lines of the 3 target files."""
    fake_torch = _build_fake_torch(cuda_available=cuda_available)

    sglang_pkg = types.ModuleType("sglang")
    srt_pkg = types.ModuleType("sglang.srt")
    utils_pkg = types.ModuleType("sglang.srt.utils")
    common_mod = types.ModuleType("sglang.srt.utils.common")
    spec_pkg = types.ModuleType("sglang.srt.speculative")
    mem_cache_pkg = types.ModuleType("sglang.srt.mem_cache")
    model_exec_pkg = types.ModuleType("sglang.srt.model_executor")
    managers_pkg = types.ModuleType("sglang.srt.managers")

    def is_pin_memory_available(device: Any = None) -> bool:
        if device is not None and str(device).startswith("cpu"):
            return False
        return bool(pin_available and cuda_available)

    common_mod.is_pin_memory_available = is_pin_memory_available

    # --- 1. sglang.srt.speculative.eagle_utils (verbatim 0.5.23) ---
    eagle_mod = types.ModuleType("sglang.srt.speculative.eagle_utils")
    eagle_mod.alloc_calls: List[Dict[str, Any]] = []

    def _get_alloc_reserve_per_decode() -> int:
        return alloc_reserve

    def _get_spec() -> Any:
        return SimpleNamespace(speculative_eagle_topk=eagle_topk)

    def _alloc_for_spec_decode(
        tree_cache,
        req_to_token_pool,
        *,
        reqs,
        req_pool_indices,
        cur_kv_lens,
        cur_kv_lens_cpu,
        nxt_kv_lens,
        nxt_kv_lens_cpu,
        num_needed_tokens,
        batch=None,
    ) -> None:
        eagle_mod.alloc_calls.append(
            {
                "reqs": list(reqs),
                "req_pool_indices": req_pool_indices,
                "cur_kv_lens": cur_kv_lens,
                "cur_kv_lens_cpu": cur_kv_lens_cpu,
                "nxt_kv_lens": nxt_kv_lens,
                "nxt_kv_lens_cpu": nxt_kv_lens_cpu,
                "num_needed_tokens": num_needed_tokens,
            }
        )
        for i, req in enumerate(reqs):
            req.kv.kv_allocated_len = max(
                req.kv.kv_allocated_len, int(nxt_kv_lens_cpu[i])
            )

    def _orig_eagle_prepare_for_decode(batch, *extra_args, **extra_kwargs):
        if extra_args or extra_kwargs:
            return ("orig_eagle_fallback", extra_args, extra_kwargs)
        batch.maybe_evict_swa()
        bs = batch.batch_size()
        if batch.sampling_info.penalizer_orchestrator.is_required:
            batch.cumulate_penalty_output_tokens()
        page_size = batch.token_to_kv_pool_allocator.page_size
        double_alloc = eagle_mod.get_alloc_reserve_per_decode()
        cur_kv_lens = [0] * bs
        nxt_kv_lens = [0] * bs
        num_needed_tokens = 0
        for i, r in enumerate(batch.reqs):
            cur = r.kv.kv_allocated_len
            nxt = max(
                cur,
                (r.kv_committed_len + double_alloc + page_size - 1)
                // page_size
                * page_size,
            )
            cur_kv_lens[i] = cur
            nxt_kv_lens[i] = nxt
            num_needed_tokens += nxt - cur
            r.decode_batch_idx += 1

        # Verbatim 0.5.23: unpinned CPU tensors + 2 pageable H2Ds!
        cur_kv_lens_cpu = fake_torch.tensor(cur_kv_lens, dtype=fake_torch.int32, device="cpu")
        nxt_kv_lens_cpu = fake_torch.tensor(nxt_kv_lens, dtype=fake_torch.int32, device="cpu")
        if page_size > 1 and (eagle_mod.get_spec().speculative_eagle_topk or 1) > 1:
            max_alloc_len = int(nxt_kv_lens_cpu.max())
            row_width = batch.req_to_token_pool.req_to_token.shape[1]
            assert max_alloc_len <= row_width, (
                f"spec v2 page>1 topk>1 draft over-allocation ({max_alloc_len}) exceeds "
                f"req_to_token row width ({row_width}); page_size={page_size}. Widen the "
                f"row to hold committed + get_alloc_reserve_per_decode (PR #26972)."
            )
        cur_kv_lens_device = cur_kv_lens_cpu.to(device=batch.device, non_blocking=True)
        nxt_kv_lens_device = nxt_kv_lens_cpu.to(device=batch.device, non_blocking=True)
        eagle_mod.alloc_for_spec_decode(
            batch.tree_cache,
            batch.req_to_token_pool,
            reqs=batch.reqs,
            req_pool_indices=batch.req_pool_indices,
            cur_kv_lens=cur_kv_lens_device,
            cur_kv_lens_cpu=cur_kv_lens_cpu,
            nxt_kv_lens=nxt_kv_lens_device,
            nxt_kv_lens_cpu=nxt_kv_lens_cpu,
            num_needed_tokens=num_needed_tokens,
            batch=batch,
        )

    eagle_mod.get_alloc_reserve_per_decode = _get_alloc_reserve_per_decode
    eagle_mod.get_spec = _get_spec
    eagle_mod.alloc_for_spec_decode = _alloc_for_spec_decode
    eagle_mod.eagle_prepare_for_decode = _orig_eagle_prepare_for_decode

    # --- 2. sglang.srt.mem_cache.allocation (verbatim 0.5.23) ---
    alloc_mod = types.ModuleType("sglang.srt.mem_cache.allocation")
    alloc_mod.is_pin_memory_available = is_pin_memory_available
    alloc_mod._is_npu = False
    alloc_mod.write_calls: List[Dict[str, Any]] = []
    alloc_mod.paged_alloc_calls: List[Dict[str, Any]] = []
    alloc_mod.fail_alloc_req_slots = False

    def _alloc_req_slots(req_to_token_pool, reqs, tree_cache) -> List[int]:
        if alloc_mod.fail_alloc_req_slots:
            raise RuntimeError("alloc_req_slots runs out of memory.")
        return [100 + i for i in range(len(reqs))]

    def _alloc_page_size(batch) -> int:
        return batch.tree_cache.page_size

    def _alloc_token_slots(tree_cache, num_tokens: int):
        return fake_torch.tensor(
            list(range(1000, 1000 + num_tokens)), dtype=fake_torch.int64, device="cuda:0"
        )

    def _alloc_paged_token_slots_extend(
        *,
        tree_cache,
        prefix_lens,
        prefix_lens_cpu,
        seq_lens,
        seq_lens_cpu,
        last_loc,
        extend_num_tokens,
        req_pool_indices,
        dsv4_state_lens,
        batch,
    ):
        alloc_mod.paged_alloc_calls.append(
            {
                "prefix_lens": prefix_lens,
                "prefix_lens_cpu": prefix_lens_cpu,
                "seq_lens": seq_lens,
                "seq_lens_cpu": seq_lens_cpu,
                "last_loc": last_loc,
                "extend_num_tokens": extend_num_tokens,
                "req_pool_indices": req_pool_indices,
            }
        )
        return fake_torch.tensor(
            list(range(2000, 2000 + extend_num_tokens)),
            dtype=fake_torch.int64,
            device=batch.device,
        )

    def _compute_dsv4_state_lens(batch, is_decode: bool = False):
        return None

    def _write_cache_indices(
        out_cache_loc,
        req_pool_indices_device,
        req_pool_indices_cpu,
        prefix_lens_device,
        prefix_lens_cpu,
        seq_lens,
        seq_lens_cpu,
        extend_lens_device,
        extend_lens_cpu,
        prefix_tensors,
        req_to_token_pool,
    ):
        alloc_mod.write_calls.append(
            {
                "out_cache_loc": out_cache_loc,
                "req_pool_indices_device": req_pool_indices_device,
                "req_pool_indices_cpu": req_pool_indices_cpu,
                "prefix_lens_device": prefix_lens_device,
                "prefix_lens_cpu": prefix_lens_cpu,
                "extend_lens_device": extend_lens_device,
                "extend_lens_cpu": extend_lens_cpu,
            }
        )

    def _orig_alloc_for_extend(batch, *extra_args, **extra_kwargs):
        if extra_args or extra_kwargs:
            return ("orig_alloc_fallback", extra_args, extra_kwargs)
        batch.maybe_evict_swa()
        prefix_tensors = [r.prefix_indices for r in batch.reqs]
        # Verbatim 0.5.23: 3 unpinned pageable H2Ds!
        prefix_lens_cpu = fake_torch.tensor(batch.prefix_lens, dtype=fake_torch.int64)
        extend_lens_cpu = fake_torch.tensor(batch.extend_lens, dtype=fake_torch.int64)
        prefix_lens_device = prefix_lens_cpu.to(batch.device, non_blocking=True)
        extend_lens_device = extend_lens_cpu.to(batch.device, non_blocking=True)
        req_pool_indices = alloc_mod.alloc_req_slots(
            batch.req_to_token_pool, batch.reqs, batch.tree_cache
        )
        req_pool_indices_cpu = fake_torch.tensor(req_pool_indices, dtype=fake_torch.int64)
        req_pool_indices_device = req_pool_indices_cpu.to(
            batch.device, non_blocking=True
        )
        alloc_page_size = alloc_mod._alloc_page_size(batch)
        if alloc_page_size == 1:
            out_cache_loc = alloc_mod.alloc_token_slots(
                batch.tree_cache, batch.extend_num_tokens
            )
        else:
            last_loc = [
                (
                    t[-1:]
                    if len(t) > 0
                    else fake_torch.full((1,), -1, device=batch.device)
                )
                for t in prefix_tensors
            ]
            out_cache_loc = alloc_mod.alloc_paged_token_slots_extend(
                tree_cache=batch.tree_cache,
                prefix_lens=prefix_lens_device,
                prefix_lens_cpu=prefix_lens_cpu,
                seq_lens=batch.seq_lens,
                seq_lens_cpu=batch.seq_lens_cpu,
                last_loc=fake_torch.cat(last_loc),
                extend_num_tokens=batch.extend_num_tokens,
                req_pool_indices=req_pool_indices_device,
                dsv4_state_lens=alloc_mod._compute_dsv4_state_lens(
                    batch, is_decode=False
                ),
                batch=batch,
            )
        alloc_mod.write_calls.append(
            {
                "out_cache_loc": out_cache_loc,
                "req_pool_indices_device": req_pool_indices_device,
                "req_pool_indices_cpu": req_pool_indices_cpu,
                "prefix_lens_device": prefix_lens_device,
                "prefix_lens_cpu": prefix_lens_cpu,
                "extend_lens_device": extend_lens_device,
                "extend_lens_cpu": extend_lens_cpu,
            }
        )
        for req, seq_len in zip(batch.reqs, batch.seq_lens_cpu.tolist()):
            if req.kv is None:
                req.kv = _StubReqKvInfo(kv_allocated_len=seq_len, swa_evicted_seqlen=0)
            else:
                req.kv.kv_allocated_len = seq_len
        return out_cache_loc, req_pool_indices_device, req_pool_indices_cpu

    alloc_mod.alloc_req_slots = _alloc_req_slots
    alloc_mod._alloc_page_size = _alloc_page_size
    alloc_mod.alloc_token_slots = _alloc_token_slots
    alloc_mod.alloc_paged_token_slots_extend = _alloc_paged_token_slots_extend
    alloc_mod._compute_dsv4_state_lens = _compute_dsv4_state_lens
    alloc_mod.write_cache_indices = _write_cache_indices
    alloc_mod.maybe_write_dsv4_extend = lambda *a, **kw: None
    alloc_mod._alloc_extend_loc_with_kv_reuse = lambda *a, **kw: None
    alloc_mod.alloc_for_extend = _orig_alloc_for_extend

    # --- 3. sglang.srt.speculative.spec_info (for spec_scale_global_num_tokens) ---
    spec_info_mod = types.ModuleType("sglang.srt.speculative.spec_info")

    def _spec_scale_global_num_tokens(spec_info, g_tokens, g_tokens_lp):
        factor = getattr(spec_info, "scale", 1)
        return [x * factor for x in g_tokens], [x * factor for x in g_tokens_lp]

    spec_info_mod.spec_scale_global_num_tokens = _spec_scale_global_num_tokens

    # --- 4. sglang.srt.model_executor.forward_batch_info (verbatim 0.5.23) ---
    fb_mod = types.ModuleType("sglang.srt.model_executor.forward_batch_info")
    fb_mod.is_pin_memory_available = is_pin_memory_available
    fb_mod.init_new_kwargs_log: List[Dict[str, Any]] = []
    fb_mod.mrope_observed_types: List[Tuple[type, type]] = []
    fb_mod.raise_in_init_new = False

    class ForwardBatch:
        def __init__(self, **kwargs: Any):
            for k, v in kwargs.items():
                setattr(self, k, v)
            self.extend_seq_lens = None
            self.extend_prefix_lens = None
            self.extend_seq_lens_cpu = None
            self.extend_prefix_lens_cpu = None
            self.extend_start_loc = None
            self.positions = None
            self.original_global_num_tokens_cpu = None
            self.global_num_tokens_cpu = None
            self.global_num_tokens_gpu = None
            self.global_num_tokens_for_logprob_cpu = None
            self.global_num_tokens_for_logprob_gpu = None
            self.mrope_positions = None

        def _compute_mrope_positions(self, model_runner, batch) -> None:
            fb_mod.mrope_observed_types.append(
                (type(batch.extend_lens), type(batch.prefix_lens))
            )
            assert isinstance(
                batch.extend_lens, list
            ), f"mRoPE requires list extend_lens, got {type(batch.extend_lens)}"
            assert isinstance(
                batch.prefix_lens, list
            ), f"mRoPE requires list prefix_lens, got {type(batch.prefix_lens)}"
            positions = []
            for ext_len, pre_len in zip(batch.extend_lens, batch.prefix_lens):
                positions.extend(range(pre_len, pre_len + ext_len))
            self.mrope_positions = positions

        @classmethod
        def init_new(
            cls,
            batch,
            model_runner,
            *,
            capture_hidden_mode=None,
            return_hidden_states_before_norm: bool = False,
        ):
            fb_mod.init_new_kwargs_log.append(
                {
                    "capture_hidden_mode": capture_hidden_mode,
                    "return_hidden_states_before_norm": return_hidden_states_before_norm,
                }
            )
            if fb_mod.raise_in_init_new:
                raise ValueError("synthetic init_new failure")

            if batch.forward_mode.is_decode_or_idle():
                extend_seq_lens = extend_prefix_lens = None
            else:
                extend_seq_lens = batch.extend_lens
                extend_prefix_lens = batch.prefix_lens

            ret = cls(
                forward_mode=batch.forward_mode,
                batch_size=len(batch.seq_lens),
                mamba_track_mask=getattr(batch, "mamba_track_mask", None),
                mamba_track_seqlens=getattr(batch, "mamba_track_seqlens", None),
                capture_hidden_mode=capture_hidden_mode,
                return_hidden_states_before_norm=return_hidden_states_before_norm,
            )
            device = model_runner.device

            if getattr(batch, "global_num_tokens", None) is not None:
                assert batch.global_num_tokens_for_logprob is not None
                if getattr(batch, "spec_info", None) is not None:
                    g_tok, g_lp = _spec_scale_global_num_tokens(
                        batch.spec_info,
                        batch.global_num_tokens,
                        batch.global_num_tokens_for_logprob,
                    )
                else:
                    g_tok = batch.global_num_tokens
                    g_lp = batch.global_num_tokens_for_logprob
                ret.original_global_num_tokens_cpu = batch.global_num_tokens
                ret.global_num_tokens_cpu = g_tok
                # Verbatim 0.5.23: 2 unpinned pageable H2Ds!
                ret.global_num_tokens_gpu = fake_torch.tensor(
                    g_tok, dtype=fake_torch.int64
                ).to(device, non_blocking=True)
                ret.global_num_tokens_for_logprob_cpu = g_lp
                ret.global_num_tokens_for_logprob_gpu = fake_torch.tensor(
                    g_lp, dtype=fake_torch.int64
                ).to(device, non_blocking=True)

            if ret.forward_mode.is_idle():
                ret.positions = fake_torch.empty((0,), dtype=fake_torch.int64, device=device)
                return ret

            if ret.forward_mode.is_decode() or ret.forward_mode.is_target_verify():
                ret.positions = batch.seq_lens
            else:
                if isinstance(extend_seq_lens, list):
                    assert isinstance(extend_prefix_lens, list)
                    # Verbatim 0.5.23: 2 unpinned pageable H2Ds!
                    ret.extend_seq_lens = fake_torch.tensor(
                        extend_seq_lens, dtype=fake_torch.int32
                    ).to(device, non_blocking=True)
                    ret.extend_prefix_lens = fake_torch.tensor(
                        extend_prefix_lens, dtype=fake_torch.int32
                    ).to(device, non_blocking=True)
                    ret.extend_prefix_lens_cpu = extend_prefix_lens
                    ret.extend_seq_lens_cpu = extend_seq_lens
                else:
                    assert isinstance(extend_seq_lens, fake_torch.Tensor)
                    ret.extend_seq_lens = extend_seq_lens
                    ret.extend_prefix_lens = extend_prefix_lens

                # Compute deterministic positions & extend_start_loc on device
                ext_vals = ret.extend_seq_lens.tolist()
                pre_vals = ret.extend_prefix_lens.tolist()
                starts = []
                pos = []
                acc = 0
                for p, e in zip(pre_vals, ext_vals):
                    starts.append(acc)
                    pos.extend(range(p, p + e))
                    acc += e
                ret.extend_start_loc = fake_torch.tensor(
                    starts, dtype=fake_torch.int32, device=device
                )
                ret.positions = fake_torch.tensor(
                    pos, dtype=fake_torch.int32, device=device
                )

            if getattr(model_runner.model_config, "model_is_mrope", False):
                ret._compute_mrope_positions(model_runner, batch)

            return ret

    fb_mod.ForwardBatch = ForwardBatch

    # --- 5. Optional preloaded schedule_batch ---
    sb_mod = types.ModuleType("sglang.srt.managers.schedule_batch")
    sb_mod.ReqKvInfo = _StubReqKvInfo
    sb_mod.alloc_for_extend = alloc_mod.alloc_for_extend

    injected: Dict[str, types.ModuleType] = {
        "torch": fake_torch,
        "sglang": sglang_pkg,
        "sglang.srt": srt_pkg,
        "sglang.srt.utils": utils_pkg,
        "sglang.srt.utils.common": common_mod,
        "sglang.srt.speculative": spec_pkg,
        "sglang.srt.speculative.eagle_utils": eagle_mod,
        "sglang.srt.speculative.spec_info": spec_info_mod,
        "sglang.srt.mem_cache": mem_cache_pkg,
        "sglang.srt.mem_cache.allocation": alloc_mod,
        "sglang.srt.model_executor": model_exec_pkg,
        "sglang.srt.model_executor.forward_batch_info": fb_mod,
        "sglang.srt.managers": managers_pkg,
    }
    if preload_schedule_batch:
        injected["sglang.srt.managers.schedule_batch"] = sb_mod

    managed_keys = set(injected.keys()) | {"sglang.srt.managers.schedule_batch"}
    saved = {k: sys.modules.get(k) for k in managed_keys}
    try:
        sys.modules.pop("sglang.srt.managers.schedule_batch", None)
        sys.modules.update(injected)
        yield SimpleNamespace(
            torch=fake_torch,
            eagle_mod=eagle_mod,
            alloc_mod=alloc_mod,
            fb_mod=fb_mod,
            sb_mod=sb_mod,
            common_mod=common_mod,
        )
    finally:
        for k, prev in saved.items():
            if prev is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = prev


def _make_eagle_batch(
    torch_mod,
    *,
    reqs_spec: List[Tuple[int, int]],  # (kv_allocated_len, kv_committed_len)
    page_size: int = 64,
    row_width: int = 4096,
    device: str = "cuda:0",
    penalizer_required: bool = False,
):
    reqs = [
        SimpleNamespace(
            kv=_StubReqKvInfo(kv_allocated_len=alloc_len),
            kv_committed_len=comm_len,
            decode_batch_idx=0,
        )
        for alloc_len, comm_len in reqs_spec
    ]
    evict_calls = [0]
    penalty_calls = [0]
    req_to_token = SimpleNamespace(shape=(len(reqs) + 4, row_width))
    batch = SimpleNamespace(
        reqs=reqs,
        device=device,
        batch_size=lambda: len(reqs),
        maybe_evict_swa=lambda: evict_calls.__setitem__(0, evict_calls[0] + 1),
        sampling_info=SimpleNamespace(
            penalizer_orchestrator=SimpleNamespace(is_required=penalizer_required)
        ),
        cumulate_penalty_output_tokens=lambda: penalty_calls.__setitem__(
            0, penalty_calls[0] + 1
        ),
        token_to_kv_pool_allocator=SimpleNamespace(page_size=page_size),
        req_to_token_pool=SimpleNamespace(req_to_token=req_to_token),
        tree_cache=SimpleNamespace(page_size=page_size),
        req_pool_indices=torch_mod.tensor(
            list(range(len(reqs))), dtype=torch_mod.int64, device=device
        ),
        _evict_calls=evict_calls,
        _penalty_calls=penalty_calls,
    )
    return batch


def _make_extend_batch(
    torch_mod,
    *,
    prefix_lens: List[int],
    extend_lens: List[int],
    page_size: int = 64,
    device: str = "cuda:0",
    existing_kv: bool = False,
):
    seq_lens = [p + e for p, e in zip(prefix_lens, extend_lens)]
    reqs = []
    for i, p in enumerate(prefix_lens):
        prefix_idx = (
            torch_mod.tensor(list(range(10 * i, 10 * i + p)), dtype=torch_mod.int64, device=device)
            if p > 0
            else torch_mod.empty((0,), dtype=torch_mod.int64, device=device)
        )
        reqs.append(
            SimpleNamespace(
                prefix_indices=prefix_idx,
                req_pool_idx=None,
                dllm_incomplete_ids=None,
                kv=_StubReqKvInfo(kv_allocated_len=0) if existing_kv else None,
            )
        )
    evict_calls = [0]
    return SimpleNamespace(
        reqs=reqs,
        device=device,
        prefix_lens=list(prefix_lens),
        extend_lens=list(extend_lens),
        extend_num_tokens=sum(extend_lens),
        seq_lens=torch_mod.tensor(seq_lens, dtype=torch_mod.int64, device=device),
        seq_lens_cpu=torch_mod.tensor(seq_lens, dtype=torch_mod.int64, device="cpu"),
        tree_cache=SimpleNamespace(page_size=page_size),
        req_to_token_pool=SimpleNamespace(device=device),
        is_dllm=lambda: False,
        maybe_evict_swa=lambda: evict_calls.__setitem__(0, evict_calls[0] + 1),
        _evict_calls=evict_calls,
    )


# ---------------------------------------------------------------------------
# 1. Oracle tests: prove verbatim 0.5.23 triggers the exact pageable H2D bugs
# ---------------------------------------------------------------------------


def test_verbatim_oracle_triggers_pageable_h2d_violations() -> None:
    with sglang_pr13_stub_env() as env:
        # 1a. eagle_prepare_for_decode triggers 2 pageable H2Ds EVEN when num_needed_tokens == 0!
        b_zero = _make_eagle_batch(
            env.torch, reqs_spec=[(128, 100), (192, 160)], page_size=64
        )
        with h2d_trap(enabled=False) as mon:
            env.eagle_mod.eagle_prepare_for_decode(b_zero)
        assert len(mon.violations) == 2
        assert len(mon.pinned_h2d_events) == 0

        # 1b. alloc_for_extend triggers 3 pageable H2Ds!
        b_ext = _make_extend_batch(
            env.torch, prefix_lens=[64, 0, 128], extend_lens=[16, 32, 64], page_size=64
        )
        with h2d_trap(enabled=False) as mon:
            env.alloc_mod.alloc_for_extend(b_ext)
        assert len(mon.violations) == 3
        assert len(mon.pinned_h2d_events) == 0

        # 1c. ForwardBatch.init_new triggers 2 pageable H2Ds on EXTEND (+2 with global_num_tokens)
        fb_batch = SimpleNamespace(
            forward_mode=_StubForwardMode("EXTEND"),
            seq_lens=env.torch.tensor([80, 32], dtype=env.torch.int64, device="cuda:0"),
            extend_lens=[16, 32],
            prefix_lens=[64, 0],
            global_num_tokens=[16, 32],
            global_num_tokens_for_logprob=[16, 32],
            spec_info=None,
        )
        mr = SimpleNamespace(
            device="cuda:0", model_config=SimpleNamespace(model_is_mrope=False)
        )
        with h2d_trap(enabled=False) as mon:
            env.fb_mod.ForwardBatch.init_new(
                fb_batch, mr, capture_hidden_mode="FULL", return_hidden_states_before_norm=True
            )
        assert len(mon.violations) == 4
        assert len(mon.pinned_h2d_events) == 0


# ---------------------------------------------------------------------------
# 2. eagle_prepare_for_decode: num_needed_tokens == 0 fast path & > 0 packed pinned H2D
# ---------------------------------------------------------------------------


def test_eagle_prepare_num_needed_zero_fast_path_zero_alloc_zero_h2d() -> None:
    patches = _load_patch_module()
    with sglang_pr13_stub_env(alloc_reserve=8, eagle_topk=4) as env:
        assert patches.install_eagle_syncfree_h2d() is True
        batch = _make_eagle_batch(
            env.torch,
            reqs_spec=[(128, 100), (192, 180), (64, 56)],
            page_size=64,
            row_width=4096,
            penalizer_required=True,
        )
        with h2d_trap(enabled=True) as mon:
            env.eagle_mod.eagle_prepare_for_decode(batch)

        # ZERO CPU tensor allocations, ZERO H2D copies, ZERO alloc_for_spec_decode calls!
        assert mon.cpu_tensor_allocs == 0
        assert len(mon.violations) == 0
        assert len(mon.pinned_h2d_events) == 0
        assert len(env.eagle_mod.alloc_calls) == 0
        # All side effects preserved:
        assert batch._evict_calls[0] == 1
        assert batch._penalty_calls[0] == 1
        assert [r.decode_batch_idx for r in batch.reqs] == [1, 1, 1]
        assert [r.kv.kv_allocated_len for r in batch.reqs] == [128, 192, 64]


def test_eagle_prepare_row_width_assert_preserved_even_when_num_needed_zero() -> None:
    patches = _load_patch_module()
    with sglang_pr13_stub_env(alloc_reserve=8, eagle_topk=4) as env:
        assert patches.install_eagle_syncfree_h2d() is True
        batch = _make_eagle_batch(
            env.torch,
            reqs_spec=[(256, 200)],  # nxt == cur == 256 -> num_needed_tokens == 0, but > row_width=128
            page_size=64,
            row_width=128,
        )
        with h2d_trap(enabled=True) as mon:
            with pytest.raises(AssertionError, match="PR #26972"):
                env.eagle_mod.eagle_prepare_for_decode(batch)
        assert mon.cpu_tensor_allocs == 0
        assert len(mon.violations) == 0


def test_eagle_prepare_num_needed_gt_zero_single_packed_pinned_h2d_and_50_fuzz_parity() -> None:
    rng = random.Random(20261201)
    patches = _load_patch_module()

    for trial in range(50):
        page_size = rng.choice([1, 16, 64])
        bs = rng.randint(1, 12)
        reserve = rng.choice([4, 8, 16])
        reqs_spec = []
        for _ in range(bs):
            comm = rng.randint(1, 512)
            # Mix already-allocated (nxt == cur) and boundary-crossing (nxt > cur)
            cur = ((comm + rng.randint(0, page_size)) // page_size) * page_size
            reqs_spec.append((cur, comm))

        # Run verbatim oracle
        with sglang_pr13_stub_env(alloc_reserve=reserve, eagle_topk=4) as env_ref:
            b_ref = _make_eagle_batch(
                env_ref.torch, reqs_spec=reqs_spec, page_size=page_size, row_width=4096
            )
            with h2d_trap(enabled=False):
                env_ref.eagle_mod.eagle_prepare_for_decode(b_ref)
            ref_call = env_ref.eagle_mod.alloc_calls[0]
            ref_alloc_lens = [r.kv.kv_allocated_len for r in b_ref.reqs]
            ref_decode_idx = [r.decode_batch_idx for r in b_ref.reqs]

        # Run patched PR #13 under strict trap
        with sglang_pr13_stub_env(alloc_reserve=reserve, eagle_topk=4) as env_new:
            assert patches.install_eagle_syncfree_h2d() is True
            b_new = _make_eagle_batch(
                env_new.torch, reqs_spec=reqs_spec, page_size=page_size, row_width=4096
            )
            with h2d_trap(enabled=True) as mon:
                env_new.eagle_mod.eagle_prepare_for_decode(b_new)

            assert len(mon.violations) == 0
            assert [r.kv.kv_allocated_len for r in b_new.reqs] == ref_alloc_lens
            assert [r.decode_batch_idx for r in b_new.reqs] == ref_decode_idx

            if ref_call["num_needed_tokens"] == 0:
                assert len(mon.pinned_h2d_events) == 0
                assert mon.cpu_tensor_allocs == 0
                assert len(env_new.eagle_mod.alloc_calls) == 0
            else:
                assert len(mon.pinned_h2d_events) == 1
                ev = mon.pinned_h2d_events[0]
                assert ev["shape"] == (2, bs)
                assert ev["dtype"] == "int32"
                assert ev["pin_memory"] is True
                assert ev["non_blocking"] is True
                new_call = env_new.eagle_mod.alloc_calls[0]
                assert new_call["num_needed_tokens"] == ref_call["num_needed_tokens"]
                assert new_call["cur_kv_lens"].tolist() == ref_call["cur_kv_lens"].tolist()
                assert new_call["nxt_kv_lens"].tolist() == ref_call["nxt_kv_lens"].tolist()
                assert new_call["cur_kv_lens_cpu"].tolist() == ref_call["cur_kv_lens_cpu"].tolist()
                assert new_call["nxt_kv_lens_cpu"].tolist() == ref_call["nxt_kv_lens_cpu"].tolist()
                assert new_call["cur_kv_lens"].dtype == "int32"
                assert new_call["nxt_kv_lens"].dtype == "int32"
                assert new_call["cur_kv_lens"].device == "cuda:0"
                assert new_call["nxt_kv_lens"].device == "cuda:0"


def test_eagle_prepare_cpu_device_and_kwargs_fallback() -> None:
    patches = _load_patch_module()
    with sglang_pr13_stub_env(cuda_available=False, pin_available=False) as env:
        assert patches.install_eagle_syncfree_h2d() is True
        batch = _make_eagle_batch(
            env.torch, reqs_spec=[(0, 10), (64, 62)], page_size=64, device="cpu"
        )
        with h2d_trap(enabled=True) as mon:
            env.eagle_mod.eagle_prepare_for_decode(batch)
        assert len(mon.violations) == 0
        assert len(env.eagle_mod.alloc_calls) == 1
        assert [r.kv.kv_allocated_len for r in batch.reqs] == [64, 128]
        # Extra kwargs forward cleanly to original function
        fb = env.eagle_mod.eagle_prepare_for_decode(batch, future_flag=True)
        assert fb == ("orig_eagle_fallback", (), {"future_flag": True})


# ---------------------------------------------------------------------------
# 3. alloc_for_extend: 3 pageable H2Ds -> 1 packed pinned async int64 H2D
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("page_size", [1, 64])
@pytest.mark.parametrize("existing_kv", [False, True])
def test_alloc_for_extend_single_packed_pinned_h2d_and_parity(
    page_size: int, existing_kv: bool
) -> None:
    patches = _load_patch_module()
    prefix_lens = [0, 64, 128, 0]
    extend_lens = [32, 16, 48, 64]

    # Reference oracle
    with sglang_pr13_stub_env() as env_ref:
        b_ref = _make_extend_batch(
            env_ref.torch,
            prefix_lens=prefix_lens,
            extend_lens=extend_lens,
            page_size=page_size,
            existing_kv=existing_kv,
        )
        with h2d_trap(enabled=False):
            ref_out, ref_idx_dev, ref_idx_cpu = env_ref.alloc_mod.alloc_for_extend(b_ref)
        ref_kv = [r.kv.kv_allocated_len for r in b_ref.reqs]
        ref_write = env_ref.alloc_mod.write_calls[0]

    # Patched PR #13
    with sglang_pr13_stub_env(preload_schedule_batch=True) as env_new:
        assert patches.install_eagle_syncfree_h2d() is True
        # schedule_batch.alloc_for_extend MUST be rebound too!
        assert env_new.sb_mod.alloc_for_extend is env_new.alloc_mod.alloc_for_extend

        b_new = _make_extend_batch(
            env_new.torch,
            prefix_lens=prefix_lens,
            extend_lens=extend_lens,
            page_size=page_size,
            existing_kv=existing_kv,
        )
        with h2d_trap(enabled=True) as mon:
            new_out, new_idx_dev, new_idx_cpu = env_new.sb_mod.alloc_for_extend(b_new)

        assert len(mon.violations) == 0
        assert len(mon.pinned_h2d_events) == 1
        ev = mon.pinned_h2d_events[0]
        assert ev["shape"] == (3, len(prefix_lens))
        assert ev["dtype"] == "int64"
        assert ev["pin_memory"] is True
        assert ev["non_blocking"] is True

        assert new_out.tolist() == ref_out.tolist()
        assert new_idx_dev.tolist() == ref_idx_dev.tolist()
        assert new_idx_cpu.tolist() == ref_idx_cpu.tolist()
        assert new_idx_dev.dtype == "int64" and new_idx_dev.device == "cuda:0"
        assert new_idx_cpu.dtype == "int64" and new_idx_cpu.device == "cpu"
        assert [r.kv.kv_allocated_len for r in b_new.reqs] == ref_kv

        new_write = env_new.alloc_mod.write_calls[0]
        assert new_write["prefix_lens_device"].tolist() == ref_write["prefix_lens_device"].tolist()
        assert new_write["extend_lens_device"].tolist() == ref_write["extend_lens_device"].tolist()
        assert new_write["prefix_lens_cpu"].tolist() == ref_write["prefix_lens_cpu"].tolist()
        assert new_write["extend_lens_cpu"].tolist() == ref_write["extend_lens_cpu"].tolist()

        # Extra kwargs forward cleanly to original function
        fb = env_new.alloc_mod.alloc_for_extend(b_new, extra_kw=123)
        assert fb == ("orig_alloc_fallback", (), {"extra_kw": 123})


def test_alloc_for_extend_oom_fails_before_pinned_alloc_and_no_forced_sb_import() -> None:
    patches = _load_patch_module()
    with sglang_pr13_stub_env(preload_schedule_batch=False) as env:
        assert "sglang.srt.managers.schedule_batch" not in sys.modules
        assert patches.install_eagle_syncfree_h2d() is True
        # MUST NOT force-import schedule_batch (avoids circular boot imports!)
        assert "sglang.srt.managers.schedule_batch" not in sys.modules

        env.alloc_mod.fail_alloc_req_slots = True
        b = _make_extend_batch(env.torch, prefix_lens=[64], extend_lens=[16])
        with h2d_trap(enabled=True) as mon:
            with pytest.raises(RuntimeError, match="out of memory"):
                env.alloc_mod.alloc_for_extend(b)
        assert mon.cpu_tensor_allocs == 0
        assert len(mon.pinned_h2d_events) == 0


# ---------------------------------------------------------------------------
# 4. ForwardBatch.init_new: pinned packed H2D, kwargs, mRoPE, modes, DP globals
# ---------------------------------------------------------------------------


def test_forward_batch_init_new_extend_packed_pinned_kwargs_mrope_and_non_mutation() -> None:
    patches = _load_patch_module()
    with sglang_pr13_stub_env() as env:
        assert patches.install_eagle_syncfree_h2d() is True

        orig_ext = [16, 48, 32]
        orig_pre = [64, 0, 128]
        batch = SimpleNamespace(
            forward_mode=_StubForwardMode("EXTEND"),
            seq_lens=env.torch.tensor([80, 48, 160], dtype=env.torch.int64, device="cuda:0"),
            extend_lens=orig_ext,
            prefix_lens=orig_pre,
            global_num_tokens=None,
            global_num_tokens_for_logprob=None,
            spec_info=None,
        )
        mr = SimpleNamespace(
            device="cuda:0", model_config=SimpleNamespace(model_is_mrope=True)
        )

        with h2d_trap(enabled=True) as mon:
            ret = env.fb_mod.ForwardBatch.init_new(
                batch,
                mr,
                capture_hidden_mode="FULL",
                return_hidden_states_before_norm=True,
            )

        assert len(mon.violations) == 0
        assert len(mon.pinned_h2d_events) == 1
        assert mon.pinned_h2d_events[0]["shape"] == (2, 3)
        assert mon.pinned_h2d_events[0]["dtype"] == "int32"
        assert mon.pinned_h2d_events[0]["pin_memory"] is True
        assert mon.pinned_h2d_events[0]["non_blocking"] is True

        # Exact values, dtypes, CPU mirrors, kwargs preservation
        assert ret.extend_seq_lens.tolist() == orig_ext
        assert ret.extend_prefix_lens.tolist() == orig_pre
        assert ret.extend_seq_lens.dtype == "int32" and ret.extend_seq_lens.device == "cuda:0"
        assert ret.extend_prefix_lens.dtype == "int32" and ret.extend_prefix_lens.device == "cuda:0"
        assert ret.extend_seq_lens_cpu == orig_ext
        assert ret.extend_prefix_lens_cpu == orig_pre
        assert ret.capture_hidden_mode == "FULL"
        assert ret.return_hidden_states_before_norm is True
        assert env.fb_mod.init_new_kwargs_log[-1] == {
            "capture_hidden_mode": "FULL",
            "return_hidden_states_before_norm": True,
        }
        # mRoPE saw Python lists, NOT GPU tensors!
        assert env.fb_mod.mrope_observed_types == [(list, list)]
        assert ret.mrope_positions == (
            list(range(64, 80)) + list(range(0, 48)) + list(range(128, 160))
        )
        # ScheduleBatch fields restored cleanly (zero mutation)
        assert batch.extend_lens is orig_ext
        assert batch.prefix_lens is orig_pre
        assert not hasattr(batch, "_sparseattn_orig_extend_lens")

        # Exception inside init_new STILL restores batch.extend_lens / prefix_lens
        env.fb_mod.raise_in_init_new = True
        with h2d_trap(enabled=True):
            with pytest.raises(ValueError, match="synthetic init_new failure"):
                env.fb_mod.ForwardBatch.init_new(
                    batch, mr, capture_hidden_mode="LAST", return_hidden_states_before_norm=False
                )
        assert batch.extend_lens is orig_ext
        assert batch.prefix_lens is orig_pre
        assert not hasattr(batch, "_sparseattn_orig_extend_lens")


@pytest.mark.parametrize("mode", ["DECODE", "IDLE", "TARGET_VERIFY"])
def test_forward_batch_init_new_non_extend_modes_do_zero_extend_h2d(mode: str) -> None:
    patches = _load_patch_module()
    with sglang_pr13_stub_env() as env:
        assert patches.install_eagle_syncfree_h2d() is True
        # Stale lists on batch MUST NOT trigger extend H2D in DECODE/IDLE/TARGET_VERIFY!
        batch = SimpleNamespace(
            forward_mode=_StubForwardMode(mode),
            seq_lens=env.torch.tensor([100, 200], dtype=env.torch.int64, device="cuda:0"),
            extend_lens=[16, 32],
            prefix_lens=[84, 168],
            global_num_tokens=None,
            global_num_tokens_for_logprob=None,
            spec_info=None,
        )
        mr = SimpleNamespace(
            device="cuda:0", model_config=SimpleNamespace(model_is_mrope=False)
        )
        with h2d_trap(enabled=True) as mon:
            ret = env.fb_mod.ForwardBatch.init_new(
                batch, mr, capture_hidden_mode="NULL", return_hidden_states_before_norm=False
            )
        assert len(mon.violations) == 0
        assert len(mon.pinned_h2d_events) == 0
        assert ret.extend_seq_lens is None
        assert ret.extend_prefix_lens is None
        assert ret.extend_seq_lens_cpu is None
        assert ret.extend_prefix_lens_cpu is None


def test_forward_batch_init_new_dp_global_num_tokens_pinned_and_spec_scaled() -> None:
    patches = _load_patch_module()
    with sglang_pr13_stub_env() as env:
        assert patches.install_eagle_syncfree_h2d() is True
        mr = SimpleNamespace(
            device="cuda:0", model_config=SimpleNamespace(model_is_mrope=False)
        )

        # Equal length + spec_info scaling -> 1 packed (2, dp) pinned H2D + 1 extend (2, bs) pinned H2D
        batch = SimpleNamespace(
            forward_mode=_StubForwardMode("EXTEND"),
            seq_lens=env.torch.tensor([80, 48], dtype=env.torch.int64, device="cuda:0"),
            extend_lens=[16, 48],
            prefix_lens=[64, 0],
            global_num_tokens=[16, 48],
            global_num_tokens_for_logprob=[8, 24],
            spec_info=SimpleNamespace(scale=3),
        )
        with h2d_trap(enabled=True) as mon:
            ret = env.fb_mod.ForwardBatch.init_new(
                batch, mr, capture_hidden_mode="FULL", return_hidden_states_before_norm=False
            )
        assert len(mon.violations) == 0
        assert len(mon.pinned_h2d_events) == 2
        assert mon.pinned_h2d_events[0]["shape"] == (2, 2)  # extend [seq, prefix] int32
        assert mon.pinned_h2d_events[1]["shape"] == (2, 2)  # global [tokens, logprob] int64
        assert ret.original_global_num_tokens_cpu == [16, 48]
        assert ret.global_num_tokens_cpu == [48, 144]
        assert ret.global_num_tokens_for_logprob_cpu == [24, 72]
        assert ret.global_num_tokens_gpu.tolist() == [48, 144]
        assert ret.global_num_tokens_for_logprob_gpu.tolist() == [24, 72]
        assert batch.global_num_tokens == [16, 48]  # restored!

        # Unequal lengths fallback -> 2 individual pinned H2Ds (still 0 pageable H2D!)
        batch_uneq = SimpleNamespace(
            forward_mode=_StubForwardMode("DECODE"),
            seq_lens=env.torch.tensor([80, 48], dtype=env.torch.int64, device="cuda:0"),
            extend_lens=None,
            prefix_lens=None,
            global_num_tokens=[4, 4, 4],
            global_num_tokens_for_logprob=[2, 2],
            spec_info=None,
        )
        with h2d_trap(enabled=True) as mon2:
            ret2 = env.fb_mod.ForwardBatch.init_new(
                batch_uneq, mr, capture_hidden_mode=None, return_hidden_states_before_norm=False
            )
        assert len(mon2.violations) == 0
        assert len(mon2.pinned_h2d_events) == 2
        assert ret2.global_num_tokens_gpu.tolist() == [4, 4, 4]
        assert ret2.global_num_tokens_for_logprob_gpu.tolist() == [2, 2]


# ---------------------------------------------------------------------------
# 5. PR #12 + PR #13 composability (both install orders!)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("order", ["pr12_then_pr13", "pr13_then_pr12"])
def test_pr12_and_pr13_composability_both_orders(order: str) -> None:
    patches = _load_patch_module()
    with sglang_pr13_stub_env() as env:
        if order == "pr12_then_pr13":
            assert patches.install_mamba_syncfree_track_indices() is True
            assert patches.install_eagle_syncfree_h2d() is True
        else:
            assert patches.install_eagle_syncfree_h2d() is True
            assert patches.install_mamba_syncfree_track_indices() is True

        batch = SimpleNamespace(
            forward_mode=_StubForwardMode("EXTEND"),
            seq_lens=env.torch.tensor([128, 64], dtype=env.torch.int64, device="cuda:0"),
            extend_lens=[64, 64],
            prefix_lens=[64, 0],
            mamba_track_mask=env.torch.tensor(
                [True, False], dtype=env.torch.bool, device="cuda:0"
            ),
            mamba_track_seqlens=env.torch.tensor(
                [128, 0], dtype=env.torch.int64, device="cuda:0"
            ),
            mamba_track_mask_cpu=[True, False],
            mamba_track_seqlens_cpu=[128, 0],
            global_num_tokens=None,
            global_num_tokens_for_logprob=None,
            spec_info=None,
        )
        mr = SimpleNamespace(
            device="cuda:0", model_config=SimpleNamespace(model_is_mrope=False)
        )

        with h2d_trap(enabled=True) as mon:
            ret = env.fb_mod.ForwardBatch.init_new(
                batch,
                mr,
                capture_hidden_mode="FULL",
                return_hidden_states_before_norm=True,
            )

        assert len(mon.violations) == 0
        assert len(mon.pinned_h2d_events) == 1
        # PR #13 invariants:
        assert ret.extend_seq_lens.tolist() == [64, 64]
        assert ret.extend_prefix_lens.tolist() == [64, 0]
        assert ret.extend_seq_lens_cpu == [64, 64]
        assert ret.extend_prefix_lens_cpu == [64, 0]
        # PR #12 invariants:
        assert ret.mamba_track_mask_cpu == [True, False]
        assert ret.mamba_track_seqlens_cpu == [128, 0]
        # Kwargs preservation:
        assert ret.capture_hidden_mode == "FULL"
        assert ret.return_hidden_states_before_norm is True


# ---------------------------------------------------------------------------
# 6. Opt-in env gating, idempotency, single banner, and patch file audit
# ---------------------------------------------------------------------------


def test_opt_in_idempotent_single_banner_and_patch_file_cleanliness(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    patches = _load_patch_module()
    for var in (
        "SGLANG_PREFILL_DELAYER_FIX",
        "SGLANG_MAMBA_CACHE_SKIP_REDUNDANT_MATCH",
        "SGLANG_UNIFIED_RADIX_SYNCFREE_EVICT",
        "SGLANG_UNIFIED_RADIX_SINGLE_WALK",
        "SGLANG_MAMBA_FIX_BRANCHING_DOUBLE_MISS",
        "SGLANG_MAMBA_SYNCFREE_TRACK_INDICES",
        "SGLANG_EAGLE_SYNCFREE_H2D",
    ):
        monkeypatch.delenv(var, raising=False)

    # Default off even when SGLang modules are importable
    with sglang_pr13_stub_env():
        assert patches.install_sglang_scheduler_patches() is False
        assert patches.get_installed_patches()["eagle_syncfree_h2d"] is False

    # Graceful no-op when SGLang modules are not installed
    monkeypatch.setenv("SGLANG_EAGLE_SYNCFREE_H2D", "1")
    assert patches.install_sglang_scheduler_patches() is False
    assert patches.get_installed_patches()["eagle_syncfree_h2d"] is False

    # Idempotent double-install emits exactly 1 banner and never double-wraps
    with sglang_pr13_stub_env() as env:
        with caplog.at_level(logging.INFO):
            assert patches.install_sglang_scheduler_patches() is True
            fn_eagle_1 = env.eagle_mod.eagle_prepare_for_decode
            fn_alloc_1 = env.alloc_mod.alloc_for_extend
            fn_fb_1 = env.fb_mod.ForwardBatch.init_new.__func__
            assert patches.install_sglang_scheduler_patches() is True
            assert env.eagle_mod.eagle_prepare_for_decode is fn_eagle_1
            assert env.alloc_mod.alloc_for_extend is fn_alloc_1
            assert env.fb_mod.ForwardBatch.init_new.__func__ is fn_fb_1

        banners = [
            rec.message
            for rec in caplog.records
            if "[sglang_scheduler_patches] Installed:" in rec.message
        ]
        assert len(banners) == 1
        assert "eagle_syncfree_h2d" in banners[0]
        assert patches.get_installed_patches()["eagle_syncfree_h2d"] is True

    # Upstream patch file exists, targets the 3 exact files, and has zero sparse coupling
    assert UPSTREAM_PATCH_PATH.exists(), f"Missing {UPSTREAM_PATCH_PATH}"
    patch_txt = UPSTREAM_PATCH_PATH.read_text()
    assert "sparseattn" not in patch_txt.lower()
    assert "a/python/sglang/srt/speculative/eagle_utils.py" in patch_txt
    assert "a/python/sglang/srt/mem_cache/allocation.py" in patch_txt
    assert "a/python/sglang/srt/model_executor/forward_batch_info.py" in patch_txt
    assert "if num_needed_tokens == 0:" in patch_txt
    assert "pin_memory=is_pin_memory_available(" in patch_txt
