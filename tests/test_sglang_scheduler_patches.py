"""Pure-CPU unit tests for SGLang PrefillDelayer (Bugs 1-3) and MambaRadixCache (Bug 4) patches.

Runs cleanly on CPU-only hosts with zero GPU, zero SSH, and zero external
torch/numpy/sglang runtime dependencies by loading the snapshotted SGLang v0.5.23+
source modules directly against a faithful lightweight tensor/radix stub harness.
"""

from __future__ import annotations

import copy
import importlib.util
import logging
import os
import subprocess
import sys
import types
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
PATCH_MODULE_PATH = REPO_ROOT / "sparseattn" / "decode" / "sglang_scheduler_patches.py"
UPSTREAM_PATCH_PATH = (
    REPO_ROOT / "docs" / "upstream_prs" / "sglang_prefill_delayer_and_mamba_cache.patch"
)
# Unpacked `sglang` package from the SGLang 0.5.17 wheel (the directory that contains `srt/`); tests that load
# real SGLang sources are skipped when it is not set.
SGLANG_SNAP_ROOT = Path(os.environ.get("SGLANG_SRC", "/nonexistent-sglang-src"))
SNAP_PREFILL_DELAYER = SGLANG_SNAP_ROOT / "srt" / "managers" / "prefill_delayer.py"
SNAP_MAMBA_RADIX = SGLANG_SNAP_ROOT / "srt" / "mem_cache" / "mamba_radix_cache.py"


# ---------------------------------------------------------------------------
# Lightweight pure-Python torch / numpy / SGLang harness
# ---------------------------------------------------------------------------


class FakeTensor:
    """Minimal pure-Python 1D/2D/3D int64 tensor supporting SGLang's scheduler/radix ops."""

    def __init__(self, data: Any, dtype: str = "int64", device: str = "cpu"):
        self.dtype = dtype
        self.device = device
        if isinstance(data, FakeTensor):
            self._data = copy.deepcopy(data._data)
        elif isinstance(data, (list, tuple)):
            self._data = copy.deepcopy(list(data))
        else:
            # 0-D scalar
            self._data = int(data)

    @property
    def shape(self) -> Tuple[int, ...]:
        if not isinstance(self._data, list):
            return ()
        dims: List[int] = []
        cur: Any = self._data
        while isinstance(cur, list):
            dims.append(len(cur))
            if len(cur) == 0:
                break
            cur = cur[0]
        return tuple(dims)

    def __len__(self) -> int:
        if not isinstance(self._data, list):
            raise TypeError("len() of 0-d FakeTensor")
        return len(self._data)

    def clone(self) -> "FakeTensor":
        return FakeTensor(copy.deepcopy(self._data), dtype=self.dtype, device=self.device)

    def to(self, dtype: Any = None, copy: bool = False, device: Any = None) -> "FakeTensor":
        d = dtype if dtype is not None else self.dtype
        dev = device if device is not None else self.device
        return FakeTensor(self._data if copy else self._data, dtype=d, device=dev)

    def tolist(self) -> Any:
        return copy.deepcopy(self._data)

    def item(self) -> int:
        cur = self._data
        while isinstance(cur, list):
            assert len(cur) == 1, f"item() requires 1 element, got {self._data}"
            cur = cur[0]
        return int(cur)

    def unsqueeze(self, dim: int) -> "FakeTensor":
        if not isinstance(self._data, list):
            return FakeTensor([self._data], dtype=self.dtype, device=self.device)
        if dim == 0:
            return FakeTensor([copy.deepcopy(self._data)], dtype=self.dtype, device=self.device)
        if dim == -1:
            return FakeTensor([[x] for x in self._data], dtype=self.dtype, device=self.device)
        raise NotImplementedError(f"unsqueeze(dim={dim})")

    def view(self, *shape: int) -> "FakeTensor":
        flat = self._flatten_list(self._data)
        if shape == (-1,):
            return FakeTensor(flat, dtype=self.dtype, device=self.device)
        raise NotImplementedError(f"view({shape})")

    def flatten(self) -> "FakeTensor":
        return FakeTensor(self._flatten_list(self._data), dtype=self.dtype, device=self.device)

    @classmethod
    def _flatten_list(cls, obj: Any) -> List[int]:
        if not isinstance(obj, list):
            return [int(obj)]
        out: List[int] = []
        for x in obj:
            out.extend(cls._flatten_list(x))
        return out

    def min(self) -> "FakeTensor":
        return FakeTensor(min(self._flatten_list(self._data)), dtype=self.dtype, device=self.device)

    def max(self) -> "FakeTensor":
        return FakeTensor(max(self._flatten_list(self._data)), dtype=self.dtype, device=self.device)

    def sum(self) -> "FakeTensor":
        return FakeTensor(sum(self._flatten_list(self._data)), dtype=self.dtype, device=self.device)

    def __getitem__(self, idx: Any) -> "FakeTensor":
        if isinstance(idx, tuple):
            return self._index_nd(self._data, idx)
        if isinstance(idx, slice):
            return FakeTensor(self._data[idx], dtype=self.dtype, device=self.device)
        val = self._data[idx]
        return FakeTensor(val, dtype=self.dtype, device=self.device)

    def _index_nd(self, data: Any, indices: Tuple[Any, ...]) -> "FakeTensor":
        if not indices:
            return FakeTensor(data, dtype=self.dtype, device=self.device)
        first, *rest = indices
        if isinstance(first, slice):
            sliced = data[first]
            if not rest:
                return FakeTensor(sliced, dtype=self.dtype, device=self.device)
            return FakeTensor(
                [self._index_nd(elem, tuple(rest))._data for elem in sliced],
                dtype=self.dtype,
                device=self.device,
            )
        return self._index_nd(data[first], tuple(rest))

    def __setitem__(self, idx: Any, value: Any) -> None:
        raw = value._data if isinstance(value, FakeTensor) else value
        if isinstance(idx, tuple):
            row_idx, col_idx = idx
            if isinstance(col_idx, slice):
                self._data[row_idx][col_idx] = copy.deepcopy(raw)
            else:
                self._data[row_idx][col_idx] = copy.deepcopy(raw)
            return
        self._data[idx] = copy.deepcopy(raw)

    def numel(self) -> int:
        if not isinstance(self._data, list):
            return 1
        return len(self._flatten_list(self._data))

    def __floordiv__(self, denom: int) -> "FakeTensor":
        if not isinstance(self._data, list):
            return FakeTensor(int(self._data) // denom, dtype=self.dtype, device=self.device)
        return FakeTensor(
            [int(x) // denom for x in self._flatten_list(self._data)],
            dtype=self.dtype,
            device=self.device,
        )

    def __repr__(self) -> str:
        return f"FakeTensor({self._data!r})"


def _build_fake_torch(all_gather_hook: Optional[Any] = None) -> types.ModuleType:
    ft = types.ModuleType("torch")
    ft.Tensor = FakeTensor
    ft.int64 = "int64"
    ft.device = lambda d="cpu": str(d)

    def _zeros_nested(shape: Tuple[int, ...]) -> Any:
        if len(shape) == 0:
            return 0
        if len(shape) == 1:
            return [0] * shape[0]
        return [_zeros_nested(shape[1:]) for _ in range(shape[0])]

    def _empty(shape: Tuple[int, ...], dtype: str = "int64", device: str = "cpu") -> FakeTensor:
        if isinstance(shape, int):
            shape = (shape,)
        return FakeTensor(_zeros_nested(tuple(shape)), dtype=dtype, device=device)

    def _tensor(data: Any, dtype: str = "int64", device: str = "cpu") -> FakeTensor:
        return FakeTensor(data, dtype=dtype, device=device)

    def _cat(tensors: Sequence[FakeTensor]) -> FakeTensor:
        out: List[int] = []
        dev = tensors[0].device if tensors else "cpu"
        dt = tensors[0].dtype if tensors else "int64"
        for t in tensors:
            out.extend(t.tolist())
        return FakeTensor(out, dtype=dt, device=dev)

    def _equal(a: FakeTensor, b: FakeTensor) -> bool:
        return a.tolist() == b.tolist()

    ft.empty = _empty
    ft.tensor = _tensor
    ft.cat = _cat
    ft.equal = _equal

    dist = types.ModuleType("torch.distributed")
    dist.calls = []

    def _all_gather_into_tensor(out_flat: FakeTensor, inp: FakeTensor, group: Any = None) -> None:
        dist.calls.append((inp.tolist(), group))
        if all_gather_hook is not None:
            all_gather_hook(out_flat, inp, group)

    dist.all_gather_into_tensor = _all_gather_into_tensor
    ft.distributed = dist
    return ft


class StubRadixKey:
    """Exact behavioral match for SGLang's RadixKey(token_ids, extra_key)."""

    def __init__(self, token_ids: Sequence[int], extra_key: Any = None):
        self.token_ids = list(token_ids)
        self.extra_key = extra_key

    def __len__(self) -> int:
        return len(self.token_ids)

    def __getitem__(self, item: Any) -> "StubRadixKey":
        if isinstance(item, slice):
            return StubRadixKey(self.token_ids[item], self.extra_key)
        return self.token_ids[item]

    def child_key(self, page_size: int) -> Any:
        if page_size == 1:
            return (self.token_ids[0], self.extra_key)
        return (tuple(self.token_ids[:page_size]), self.extra_key)

    def match(self, other: "StubRadixKey", page_size: int = 1) -> int:
        if self.extra_key != other.extra_key:
            return 0
        limit = min(len(self.token_ids), len(other.token_ids))
        i = 0
        while i < limit and self.token_ids[i] == other.token_ids[i]:
            i += 1
        return (i // page_size) * page_size


def _load_patches_module() -> types.ModuleType:
    mod_name = "sparseattn_sglang_scheduler_patches_under_test"
    spec = importlib.util.spec_from_file_location(mod_name, str(PATCH_MODULE_PATH))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


@contextmanager
def sglang_stub_environment(
    *,
    all_gather_hook: Optional[Any] = None,
    mamba_cache_chunk_size: int = 16,
    scheduler_cls: Optional[type] = None,
) -> Iterator[SimpleNamespace]:
    """Load real snapshotted prefill_delayer.py and mamba_radix_cache.py in an isolated sys.modules sandbox."""
    if not (SNAP_PREFILL_DELAYER.exists() and SNAP_MAMBA_RADIX.exists()):
        pytest.skip("set SGLANG_SRC to an unpacked SGLang 0.5.17 `sglang` package directory")

    fake_torch = _build_fake_torch(all_gather_hook=all_gather_hook)
    fake_numpy = types.ModuleType("numpy")
    fake_numpy.float64 = float

    # Build minimal sglang.srt namespace modules required by the real source files.
    sglang_pkg = types.ModuleType("sglang")
    srt_pkg = types.ModuleType("sglang.srt")
    managers_pkg = types.ModuleType("sglang.srt.managers")
    mem_cache_pkg = types.ModuleType("sglang.srt.mem_cache")

    environ_mod = types.ModuleType("sglang.srt.environ")
    environ_mod.envs = SimpleNamespace(
        SGLANG_NCCL_ALL_GATHER_IN_OVERLAP_SCHEDULER_SYNC_BATCH=SimpleNamespace(get=lambda: False)
    )

    utils_mod = types.ModuleType("sglang.srt.utils")
    utils_mod.get_bool_env_var = lambda name, default="false": os.environ.get(name, default).lower() in ("1", "true")

    runtime_ctx_mod = types.ModuleType("sglang.srt.runtime_context")
    runtime_ctx_mod.get_server_args = lambda: SimpleNamespace(
        mamba_cache_chunk_size=mamba_cache_chunk_size
    )
    runtime_ctx_mod.get_parallel = lambda: SimpleNamespace(tp_rank=0)

    # Mem-cache base classes & dataclasses
    class TokenToKVPoolAllocator:
        pass

    class PagedTokenToKVPoolAllocator:
        pass

    class UnifiedMambaTokenToKVPoolAllocator:
        pass

    alloc_mod = types.ModuleType("sglang.srt.mem_cache.allocator")
    alloc_mod.TokenToKVPoolAllocator = TokenToKVPoolAllocator
    alloc_mod.PagedTokenToKVPoolAllocator = PagedTokenToKVPoolAllocator

    multi_alloc_mod = types.ModuleType("sglang.srt.mem_cache.multi_ended_allocator")
    multi_alloc_mod.UnifiedMambaTokenToKVPoolAllocator = UnifiedMambaTokenToKVPoolAllocator

    @dataclass
    class InsertParams:
        key: Any
        value: Any = None
        mamba_value: Any = None
        prev_prefix_len: int = 0
        chunked: bool = False

    @dataclass
    class InsertResult:
        prefix_len: int = 0
        mamba_exist: bool = False

    @dataclass
    class MatchPrefixParams:
        key: Any
        cow_mamba: bool = False
        req: Any = None

    @dataclass
    class MatchResult:
        device_indices: Any
        last_device_node: Any
        last_host_node: Any = None
        best_match_node: Any = None
        mamba_branching_seqlen: Any = None

    @dataclass
    class EvictParams:
        num_tokens: int = 0
        mamba_num: int = 0

    @dataclass
    class EvictResult:
        num_tokens_evicted: int = 0
        mamba_num_evicted: int = 0

    @dataclass
    class IncLockRefResult:
        pass

    @dataclass
    class DecLockRefParams:
        pass

    @dataclass
    class DecLockRefResult:
        pass

    class BasePrefixCache:
        pass

    base_cache_mod = types.ModuleType("sglang.srt.mem_cache.base_prefix_cache")
    base_cache_mod.BasePrefixCache = BasePrefixCache
    base_cache_mod.DecLockRefParams = DecLockRefParams
    base_cache_mod.DecLockRefResult = DecLockRefResult
    base_cache_mod.EvictParams = EvictParams
    base_cache_mod.EvictResult = EvictResult
    base_cache_mod.IncLockRefResult = IncLockRefResult
    base_cache_mod.InsertParams = InsertParams
    base_cache_mod.InsertResult = InsertResult
    base_cache_mod.MatchPrefixParams = MatchPrefixParams
    base_cache_mod.MatchResult = MatchResult

    class KVCacheEventMixin:
        def _record_all_cleared_event(self):
            pass

        def _record_store_event(self, node):
            pass

        def _record_remove_event(self, node):
            pass

    events_mod = types.ModuleType("sglang.srt.mem_cache.events")
    events_mod.KVCacheEventMixin = KVCacheEventMixin

    mem_pool_mod = types.ModuleType("sglang.srt.mem_cache.memory_pool")
    mem_pool_mod.HybridReqToTokenPool = object

    radix_cache_mod = types.ModuleType("sglang.srt.mem_cache.radix_cache")
    radix_cache_mod.RadixKey = StubRadixKey

    mc_utils_mod = types.ModuleType("sglang.srt.mem_cache.utils")

    def _split_node_hash_value(hash_value, split_len, page_size):
        if hash_value is None:
            return None, None
        n = split_len // page_size
        return hash_value[:n], hash_value[n:]

    mc_utils_mod.split_node_hash_value = _split_node_hash_value

    sched_mod = types.ModuleType("sglang.srt.managers.scheduler")
    sched_mod.TEST_RETRACT = False
    sched_mod.TEST_RETRACT_NO_PREFILL_BS = 0
    if scheduler_cls is not None:
        sched_mod.Scheduler = scheduler_cls

    injected: Dict[str, types.ModuleType] = {
        "torch": fake_torch,
        "torch.distributed": fake_torch.distributed,
        "numpy": fake_numpy,
        "sglang": sglang_pkg,
        "sglang.srt": srt_pkg,
        "sglang.srt.environ": environ_mod,
        "sglang.srt.utils": utils_mod,
        "sglang.srt.runtime_context": runtime_ctx_mod,
        "sglang.srt.managers": managers_pkg,
        "sglang.srt.managers.scheduler": sched_mod,
        "sglang.srt.mem_cache": mem_cache_pkg,
        "sglang.srt.mem_cache.allocator": alloc_mod,
        "sglang.srt.mem_cache.multi_ended_allocator": multi_alloc_mod,
        "sglang.srt.mem_cache.base_prefix_cache": base_cache_mod,
        "sglang.srt.mem_cache.events": events_mod,
        "sglang.srt.mem_cache.memory_pool": mem_pool_mod,
        "sglang.srt.mem_cache.radix_cache": radix_cache_mod,
        "sglang.srt.mem_cache.utils": mc_utils_mod,
    }

    saved: Dict[str, Any] = {}
    keys_to_manage = list(injected.keys()) + [
        "sglang.srt.managers.prefill_delayer",
        "sglang.srt.mem_cache.mamba_radix_cache",
    ]
    for k in keys_to_manage:
        saved[k] = sys.modules.get(k)

    try:
        sys.modules.update(injected)

        # Load real snapshotted prefill_delayer.py
        pd_spec = importlib.util.spec_from_file_location(
            "sglang.srt.managers.prefill_delayer", str(SNAP_PREFILL_DELAYER)
        )
        assert pd_spec is not None and pd_spec.loader is not None
        pd_mod = importlib.util.module_from_spec(pd_spec)
        sys.modules["sglang.srt.managers.prefill_delayer"] = pd_mod
        pd_spec.loader.exec_module(pd_mod)

        # Load real snapshotted mamba_radix_cache.py
        mrc_spec = importlib.util.spec_from_file_location(
            "sglang.srt.mem_cache.mamba_radix_cache", str(SNAP_MAMBA_RADIX)
        )
        assert mrc_spec is not None and mrc_spec.loader is not None
        mrc_mod = importlib.util.module_from_spec(mrc_spec)
        sys.modules["sglang.srt.mem_cache.mamba_radix_cache"] = mrc_mod
        mrc_spec.loader.exec_module(mrc_mod)

        yield SimpleNamespace(
            torch=fake_torch,
            pd_mod=pd_mod,
            mrc_mod=mrc_mod,
            sched_mod=sched_mod,
            RadixKey=StubRadixKey,
            TokenToKVPoolAllocator=TokenToKVPoolAllocator,
            InsertParams=InsertParams,
            MatchPrefixParams=MatchPrefixParams,
        )
    finally:
        for k, prev in saved.items():
            if prev is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = prev


def _make_server_args(
    *,
    queue_min_ratio: Optional[float] = None,
    max_delay_ms: Optional[float] = None,
    enable_dp_attention: bool = False,
) -> SimpleNamespace:
    return SimpleNamespace(
        prefill_delayer_queue_min_ratio=queue_min_ratio,
        prefill_delayer_max_delay_ms=max_delay_ms,
        enable_dp_attention=enable_dp_attention,
        disable_overlap_schedule=False,
    )


# ---------------------------------------------------------------------------
# 1. Opt-in, graceful no-op, and idempotency tests
# ---------------------------------------------------------------------------


def test_opt_in_default_and_graceful_noop(monkeypatch: pytest.MonkeyPatch) -> None:
    patches = _load_patches_module()
    monkeypatch.delenv("SGLANG_PREFILL_DELAYER_FIX", raising=False)
    monkeypatch.delenv("SGLANG_MAMBA_CACHE_SKIP_REDUNDANT_MATCH", raising=False)
    monkeypatch.delenv("SGLANG_UNIFIED_RADIX_SYNCFREE_EVICT", raising=False)
    monkeypatch.delenv("SGLANG_UNIFIED_RADIX_SINGLE_WALK", raising=False)
    monkeypatch.delenv("SGLANG_MAMBA_FIX_BRANCHING_DOUBLE_MISS", raising=False)
    monkeypatch.delenv("SGLANG_MAMBA_SYNCFREE_TRACK_INDICES", raising=False)
    monkeypatch.delenv("SGLANG_EAGLE_SYNCFREE_H2D", raising=False)
    # Disabled by default -> returns False without touching anything.
    assert patches.install_sglang_scheduler_patches() is False
    assert patches.get_installed_patches() == {
        "prefill_delayer_fix": False,
        "mamba_cache_skip_redundant_match": False,
        "unified_radix_syncfree_evict": False,
        "unified_radix_single_walk": False,
        "mamba_fix_branching_double_miss": False,
        "mamba_syncfree_track_indices": False,
        "eagle_syncfree_h2d": False,
        "eagle_fast_draft_extend": False,
        "eagle_zeroalloc_sample": False,
        "gdn_syncfree_chunk_meta": False,
        "mamba_lazy_syncfree_track": False,
        "eagle_static_chain_fastpath": False,
        "pcg_gdn_slice_extend": False,
    }

    # Even when enabled, gracefully returns False if sglang isn't installed.
    monkeypatch.setenv("SGLANG_PREFILL_DELAYER_FIX", "1")
    monkeypatch.setenv("SGLANG_MAMBA_CACHE_SKIP_REDUNDANT_MATCH", "1")
    monkeypatch.setenv("SGLANG_UNIFIED_RADIX_SYNCFREE_EVICT", "1")
    monkeypatch.setenv("SGLANG_UNIFIED_RADIX_SINGLE_WALK", "1")
    monkeypatch.setenv("SGLANG_MAMBA_FIX_BRANCHING_DOUBLE_MISS", "1")
    monkeypatch.setenv("SGLANG_MAMBA_SYNCFREE_TRACK_INDICES", "1")
    monkeypatch.setenv("SGLANG_EAGLE_SYNCFREE_H2D", "1")
    assert patches.install_sglang_scheduler_patches() is False


def test_install_idempotent_and_single_banner(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    patches = _load_patches_module()
    monkeypatch.setenv("SGLANG_PREFILL_DELAYER_FIX", "1")
    monkeypatch.setenv("SGLANG_MAMBA_CACHE_SKIP_REDUNDANT_MATCH", "1")
    monkeypatch.delenv("SGLANG_UNIFIED_RADIX_SYNCFREE_EVICT", raising=False)
    monkeypatch.delenv("SGLANG_UNIFIED_RADIX_SINGLE_WALK", raising=False)
    monkeypatch.delenv("SGLANG_MAMBA_FIX_BRANCHING_DOUBLE_MISS", raising=False)
    monkeypatch.delenv("SGLANG_MAMBA_SYNCFREE_TRACK_INDICES", raising=False)
    monkeypatch.delenv("SGLANG_EAGLE_SYNCFREE_H2D", raising=False)
    with sglang_stub_environment():
        with caplog.at_level(logging.INFO):
            assert patches.install_sglang_scheduler_patches() is True
            assert patches.install_sglang_scheduler_patches() is True
        banners = [
            rec.message
            for rec in caplog.records
            if "[sglang_scheduler_patches] Installed:" in rec.message
        ]
        assert len(banners) == 1
        assert patches.get_installed_patches() == {
            "prefill_delayer_fix": True,
            "mamba_cache_skip_redundant_match": True,
            "unified_radix_syncfree_evict": False,
            "unified_radix_single_walk": False,
            "mamba_fix_branching_double_miss": False,
            "mamba_syncfree_track_indices": False,
            "eagle_syncfree_h2d": False,
            "eagle_fast_draft_extend": False,
            "eagle_zeroalloc_sample": False,
            "gdn_syncfree_chunk_meta": False,
            "mamba_lazy_syncfree_track": False,
            "eagle_static_chain_fastpath": False,
            "pcg_gdn_slice_extend": False,
        }


# ---------------------------------------------------------------------------
# 2. Bug 1 tests: short-EXTEND coalescing, large prefill bypass, EMA resilience
# ---------------------------------------------------------------------------


def test_bug1_short_extend_delays_and_coalesces_on_min_queue(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    patches = _load_patches_module()
    monkeypatch.setenv("SGLANG_PREFILL_DELAYER_FIX", "1")
    monkeypatch.setenv("SGLANG_PREFILL_DELAYER_MIN_QUEUE", "4")
    monkeypatch.setenv("SGLANG_PREFILL_DELAYER_MIN_EXTEND_TOKENS", "1024")
    monkeypatch.setenv("SGLANG_PREFILL_DELAYER_MAX_PASSES", "4")

    with sglang_stub_environment() as env:
        assert patches.install_sglang_scheduler_patches() is True
        delayer = env.pd_mod.PrefillDelayer(
            dp_size=1,
            attn_tp_size=4,
            cpu_group=None,
            server_args=_make_server_args(queue_min_ratio=0.25),
            max_delay_passes=30,  # SGLang default capped to env MAX_PASSES=4
            token_usage_low_watermark=0.1,
        )

        # Simulate heavily EMA-decayed max_prefill_bs (<= 1, even 0!)
        for waiting, nt in [(1, 56), (2, 112), (3, 168)]:
            out = delayer._negotiate_should_allow_prefill(
                local_prefillable=True,
                token_usage=0.5,
                running_batch=16,
                max_prefill_bs=0,  # EMA-decayed!
                max_running_requests=128,
                waiting_queue_len=waiting,
                queued_extend_tokens=nt,
            )
            assert out.output_allow is False
            assert out.output_reason == "delay"

        # 4th request arrives -> hits min_queue=4 -> coalesces & fires immediately!
        out4 = delayer._negotiate_should_allow_prefill(
            local_prefillable=True,
            token_usage=0.5,
            running_batch=16,
            max_prefill_bs=0,
            max_running_requests=128,
            waiting_queue_len=4,
            queued_extend_tokens=224,
        )
        assert out4.output_allow is True
        assert out4.output_reason == "wait_success"
        assert out4.wait_forward_passes == 3
        assert delayer._curr_state is None


def test_bug1_short_extend_bounded_by_max_passes_and_extend_tokens_coalesce(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    patches = _load_patches_module()
    monkeypatch.setenv("SGLANG_PREFILL_DELAYER_FIX", "1")
    monkeypatch.setenv("SGLANG_PREFILL_DELAYER_MIN_QUEUE", "4")
    monkeypatch.setenv("SGLANG_PREFILL_DELAYER_MIN_EXTEND_TOKENS", "1024")
    monkeypatch.setenv("SGLANG_PREFILL_DELAYER_MAX_PASSES", "4")

    with sglang_stub_environment() as env:
        assert patches.install_sglang_scheduler_patches() is True
        delayer = env.pd_mod.PrefillDelayer(
            dp_size=1,
            attn_tp_size=4,
            cpu_group=None,
            server_args=_make_server_args(),
            max_delay_passes=30,
            token_usage_low_watermark=0.1,
        )

        # Single nt=56 request stays alone -> delays exactly 4 passes, releases on pass 5.
        for step in range(4):
            out = delayer._negotiate_should_allow_prefill(
                local_prefillable=True,
                token_usage=0.5,
                running_batch=12,
                max_prefill_bs=1,
                max_running_requests=128,
                waiting_queue_len=1,
                queued_extend_tokens=56,
            )
            assert out.output_allow is False
            assert delayer._curr_state.delayed_count == step + 1

        out_timeout = delayer._negotiate_should_allow_prefill(
            local_prefillable=True,
            token_usage=0.5,
            running_batch=12,
            max_prefill_bs=1,
            max_running_requests=128,
            waiting_queue_len=1,
            queued_extend_tokens=56,
        )
        assert out_timeout.output_allow is True
        assert out_timeout.output_reason == "wait_timeout"
        assert out_timeout.wait_forward_passes == 4
        assert delayer._curr_state is None

        # Next: waiting=1 (nt=56) delays pass 1, then a second request brings total
        # queued_extend_tokens to 1056 >= 1024 -> fires immediately on pass 2!
        out_d1 = delayer._negotiate_should_allow_prefill(
            local_prefillable=True,
            token_usage=0.5,
            running_batch=12,
            max_prefill_bs=0,
            max_running_requests=128,
            waiting_queue_len=1,
            queued_extend_tokens=56,
        )
        assert out_d1.output_allow is False

        out_tok_release = delayer._negotiate_should_allow_prefill(
            local_prefillable=True,
            token_usage=0.5,
            running_batch=12,
            max_prefill_bs=0,
            max_running_requests=128,
            waiting_queue_len=2,
            queued_extend_tokens=1056,
        )
        assert out_tok_release.output_allow is True
        assert out_tok_release.output_reason == "wait_success"
        assert out_tok_release.wait_forward_passes == 1
        assert delayer._curr_state is None


def test_bug1_immediate_fire_cases_never_delay(monkeypatch: pytest.MonkeyPatch) -> None:
    """Large prefill, empty running_batch, chunked_req in flight, and low KV watermark all fire with 0 delay."""
    patches = _load_patches_module()
    monkeypatch.setenv("SGLANG_PREFILL_DELAYER_FIX", "1")
    monkeypatch.setenv("SGLANG_PREFILL_DELAYER_MIN_QUEUE", "4")
    monkeypatch.setenv("SGLANG_PREFILL_DELAYER_MIN_EXTEND_TOKENS", "1024")
    monkeypatch.setenv("SGLANG_PREFILL_DELAYER_MAX_PASSES", "4")

    with sglang_stub_environment() as env:
        assert patches.install_sglang_scheduler_patches() is True
        delayer = env.pd_mod.PrefillDelayer(
            dp_size=1,
            attn_tp_size=4,
            cpu_group=None,
            server_args=_make_server_args(),
            max_delay_passes=4,
            token_usage_low_watermark=0.15,
        )

        # 1. Large prefill (nt=4096) fires immediately with 0 delay
        out_large = delayer._negotiate_should_allow_prefill(
            local_prefillable=True,
            token_usage=0.6,
            running_batch=16,
            max_prefill_bs=0,
            max_running_requests=128,
            waiting_queue_len=1,
            queued_extend_tokens=4096,
        )
        assert out_large.output_allow is True
        assert out_large.output_reason == "no_wait"
        assert delayer._curr_state is None

        # 2. Empty running_batch fires immediately with 0 delay
        out_empty_run = delayer._negotiate_should_allow_prefill(
            local_prefillable=True,
            token_usage=0.6,
            running_batch=0,
            max_prefill_bs=0,
            max_running_requests=128,
            waiting_queue_len=1,
            queued_extend_tokens=56,
        )
        assert out_empty_run.output_allow is True
        assert out_empty_run.output_reason == "no_wait"
        assert delayer._curr_state is None

        # 3. Low KV token watermark safety valve fires immediately
        out_wm = delayer._negotiate_should_allow_prefill(
            local_prefillable=True,
            token_usage=0.05,
            running_batch=16,
            max_prefill_bs=0,
            max_running_requests=128,
            waiting_queue_len=1,
            queued_extend_tokens=56,
        )
        assert out_wm.output_allow is True
        assert out_wm.output_reason == "token_watermark"
        assert delayer._curr_state is None

        # 4. In-flight chunked prefill fires immediately AND clears any prior delay state
        out_d = delayer._negotiate_should_allow_prefill(
            local_prefillable=True,
            token_usage=0.6,
            running_batch=16,
            max_prefill_bs=0,
            max_running_requests=128,
            waiting_queue_len=1,
            queued_extend_tokens=56,
        )
        assert out_d.output_allow is False
        assert delayer._curr_state is not None

        out_chunked = delayer._negotiate_should_allow_prefill(
            local_prefillable=True,
            token_usage=0.6,
            running_batch=16,
            max_prefill_bs=0,
            max_running_requests=128,
            waiting_queue_len=1,
            queued_extend_tokens=56,
            chunked_in_flight=True,
        )
        assert out_chunked.output_allow is True
        assert delayer._curr_state is None

        # 5. Waiting queue emptying mid-delay cleanly resets state
        assert (
            delayer._negotiate_should_allow_prefill(
                local_prefillable=True,
                token_usage=0.6,
                running_batch=16,
                waiting_queue_len=1,
                queued_extend_tokens=56,
            ).output_allow
            is False
        )
        assert delayer._curr_state is not None
        out_none = delayer._negotiate_should_allow_prefill(
            local_prefillable=False, token_usage=0.6
        )
        assert out_none.output_allow is True
        assert delayer._curr_state is None


# ---------------------------------------------------------------------------
# 3. Bug 2 & TP=4 Determinism tests
# ---------------------------------------------------------------------------


def test_bug2_dp1_zero_gloo_and_tp4_determinism_under_skewed_clocks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify ZERO all_gather calls on dp_size==1 and 100% identical TP=4 decisions under clock skew."""
    patches = _load_patches_module()
    monkeypatch.setenv("SGLANG_PREFILL_DELAYER_FIX", "1")
    monkeypatch.setenv("SGLANG_PREFILL_DELAYER_MIN_QUEUE", "4")
    monkeypatch.setenv("SGLANG_PREFILL_DELAYER_MIN_EXTEND_TOKENS", "1024")
    monkeypatch.setenv("SGLANG_PREFILL_DELAYER_MAX_PASSES", "4")
    monkeypatch.setenv("SGLANG_PREFILL_DELAYER_MAX_DELAY_MS", "50")

    def _forbid_all_gather(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("all_gather_into_tensor MUST NOT be called when dp_size == 1")

    with sglang_stub_environment(all_gather_hook=_forbid_all_gather) as env:
        assert patches.install_sglang_scheduler_patches() is True

        # Instantiate 4 independent TP ranks with dp_size=1, attn_tp_size=4
        ranks = [
            env.pd_mod.PrefillDelayer(
                dp_size=1,
                attn_tp_size=4,
                cpu_group=None,
                server_args=_make_server_args(queue_min_ratio=0.25, max_delay_ms=50.0),
                max_delay_passes=30,
                token_usage_low_watermark=0.1,
            )
            for _ in range(4)
        ]

        # Direct _gather_info call on dp_size==1 also invokes zero Gloo collectives.
        gathered = ranks[0]._gather_info(
            local_prefillable=True,
            local_token_watermark_force_allow=False,
            running_batch=8,
            max_prefill_bs=0,
            waiting_queue_len=1,
            queued_extend_tokens=56,
        )
        assert gathered.shape == (1, 7)
        assert len(env.torch.distributed.calls) == 0

        # Skew each rank's wall clock aggressively across the 50ms boundary!
        # Rank 0: +0ms, Rank 1: +80ms (>50ms!), Rank 2: +300ms, Rank 3: -40ms
        clock_offsets_sec = [0.0, 0.080, 0.300, -0.040]
        base_t = 1000.0
        current_t = [base_t]

        scenario = [
            # 4 short-EXTEND delay passes + 1 timeout release
            dict(local_prefillable=True, token_usage=0.5, running_batch=16, max_prefill_bs=0, waiting_queue_len=1, queued_extend_tokens=56),
            dict(local_prefillable=True, token_usage=0.5, running_batch=16, max_prefill_bs=0, waiting_queue_len=1, queued_extend_tokens=56),
            dict(local_prefillable=True, token_usage=0.5, running_batch=16, max_prefill_bs=0, waiting_queue_len=2, queued_extend_tokens=112),
            dict(local_prefillable=True, token_usage=0.5, running_batch=16, max_prefill_bs=0, waiting_queue_len=2, queued_extend_tokens=112),
            dict(local_prefillable=True, token_usage=0.5, running_batch=16, max_prefill_bs=0, waiting_queue_len=2, queued_extend_tokens=112),
            # Empty queue pass
            dict(local_prefillable=False, token_usage=0.5, running_batch=16, max_prefill_bs=0, waiting_queue_len=0, queued_extend_tokens=0),
            # Delay 2 passes then coalesce on min_queue=4
            dict(local_prefillable=True, token_usage=0.5, running_batch=16, max_prefill_bs=0, waiting_queue_len=1, queued_extend_tokens=64),
            dict(local_prefillable=True, token_usage=0.5, running_batch=16, max_prefill_bs=0, waiting_queue_len=3, queued_extend_tokens=192),
            dict(local_prefillable=True, token_usage=0.5, running_batch=16, max_prefill_bs=0, waiting_queue_len=4, queued_extend_tokens=256),
            # Large prefill fires immediately
            dict(local_prefillable=True, token_usage=0.5, running_batch=16, max_prefill_bs=0, waiting_queue_len=1, queued_extend_tokens=2048),
        ]

        expected_allows = [False, False, False, False, True, True, False, False, True, True]

        for step_idx, (kwargs, exp_allow) in enumerate(zip(scenario, expected_allows)):
            # Advance rank 1 & 2 clocks by an extra +100ms on later steps so they
            # would definitely diverge if local perf_counter() ever influenced control flow.
            decisions = []
            for rank_id, delayer in enumerate(ranks):
                rank_clock = base_t + step_idx * 0.015 + clock_offsets_sec[rank_id] * (step_idx + 1)
                current_t[0] = rank_clock
                monkeypatch.setattr(patches.time, "perf_counter", lambda: current_t[0])
                monkeypatch.setattr(env.pd_mod.time, "perf_counter", lambda: current_t[0])
                out = delayer._negotiate_should_allow_prefill(**kwargs)
                decisions.append(
                    (
                        out.output_allow,
                        out.output_reason,
                        delayer._curr_state.delayed_count if delayer._curr_state else 0,
                    )
                )
            # ALL 4 TP ranks MUST agree 100% on allow, reason, and delayed_count!
            assert len(set(decisions)) == 1, f"TP divergence at step {step_idx}: {decisions}"
            assert decisions[0][0] is exp_allow

        assert len(env.torch.distributed.calls) == 0


def test_bug2_dp_gt_1_still_runs_all_gather(monkeypatch: pytest.MonkeyPatch) -> None:
    """When dp_size > 1, all_gather_into_tensor is still used to sync across DP ranks."""
    patches = _load_patches_module()
    monkeypatch.setenv("SGLANG_PREFILL_DELAYER_FIX", "1")
    monkeypatch.setenv("SGLANG_PREFILL_DELAYER_MIN_QUEUE", "4")
    monkeypatch.setenv("SGLANG_PREFILL_DELAYER_MAX_PASSES", "4")

    def _dp2_gather(out_flat: FakeTensor, inp: FakeTensor, group: Any) -> None:
        # Simulate DP=2 where both DP ranks send identical local_info
        vals = inp.tolist()
        out_flat._data = vals + vals

    with sglang_stub_environment(all_gather_hook=_dp2_gather) as env:
        assert patches.install_sglang_scheduler_patches() is True
        delayer = env.pd_mod.PrefillDelayer(
            dp_size=2,
            attn_tp_size=1,
            cpu_group="fake_gloo_group",
            server_args=_make_server_args(enable_dp_attention=True),
            max_delay_passes=4,
            token_usage_low_watermark=0.1,
        )
        # Note: our FakeTensor.flatten() returns a new copy, so populate buffer directly in hook:
        def _dp2_fill(out_flat: FakeTensor, inp: FakeTensor, group: Any) -> None:
            v = inp.tolist()
            delayer._global_info_buffer._data = [[list(v)], [list(v)]]

        env.torch.distributed.all_gather_into_tensor = lambda o, i, group=None: (
            env.torch.distributed.calls.append((i.tolist(), group)),
            _dp2_fill(o, i, group),
        )

        out = delayer._negotiate_should_allow_prefill(
            local_prefillable=True,
            token_usage=0.5,
            running_batch=8,
            waiting_queue_len=1,
            queued_extend_tokens=64,
        )
        assert len(env.torch.distributed.calls) == 1
        assert out.output_allow is False
        assert out.output_reason == "delay"


# ---------------------------------------------------------------------------
# 4. Bug 3 tests: Early short-circuit skips calc_priority & init_next_round_input
# ---------------------------------------------------------------------------


def test_bug3_early_short_circuit_skips_priority_and_init_and_probes_radix_readonly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Delayed passes must invoke ZERO calc_priority, ZERO init_next_round_input, ZERO Mamba allocs."""
    patches = _load_patches_module()
    monkeypatch.setenv("SGLANG_PREFILL_DELAYER_FIX", "1")
    monkeypatch.setenv("SGLANG_PREFILL_DELAYER_MIN_QUEUE", "4")
    monkeypatch.setenv("SGLANG_PREFILL_DELAYER_MIN_EXTEND_TOKENS", "1024")
    monkeypatch.setenv("SGLANG_PREFILL_DELAYER_MAX_PASSES", "4")

    class FakeReq:
        def __init__(self, token_ids: List[int], rid: str = "r0"):
            self.origin_input_ids = list(token_ids)
            self.output_ids: List[int] = []
            self.prefix_indices = None
            self.extra_key = None
            self.rid = rid
            self.init_calls = 0

        def finished(self) -> bool:
            return False

        def init_next_round_input(self, tree_cache: Any = None) -> None:
            self.init_calls += 1

    class FakeScheduler:
        def __init__(self, prefill_delayer: Any, tree_cache: Any):
            self.prefill_delayer = prefill_delayer
            self.tree_cache = tree_cache
            self.waiting_queue: List[FakeReq] = []
            self.chunked_req: Optional[FakeReq] = None
            self.max_prefill_bs: float = 16.0
            self.max_running_requests: int = 128
            self.enable_priority_preemption = False
            self.min_free_slots_delayer = None
            self.grammar_manager = SimpleNamespace(has_waiting_grammars=lambda: False)
            self.pool_stats_observer = SimpleNamespace(
                get_pool_stats=lambda: SimpleNamespace(get_max_pool_usage=lambda: 0.5)
            )
            self.calc_priority_calls = 0
            self.mamba_alloc_calls = 0
            self.policy = SimpleNamespace(calc_priority=self._calc_priority)

        def _calc_priority(self, waiting_queue: Any, running_batch: Any) -> None:
            self.calc_priority_calls += 1

        def get_num_allocatable_reqs(self, running_bs: int) -> int:
            return self.max_running_requests - running_bs

        def get_new_batch_prefill(self, running_batch: Any) -> Any:
            from sglang.srt.managers.prefill_delayer import (
                PrefillDelayerSinglePassExecutor,
            )

            single_pass = None
            if self.prefill_delayer:
                self.max_prefill_bs *= 0.998
                max_pool_usage = (
                    self.pool_stats_observer.get_pool_stats().get_max_pool_usage()
                )
                single_pass = PrefillDelayerSinglePassExecutor(
                    self.prefill_delayer, token_usage=max_pool_usage
                )
            ret, running_batch = self._get_new_batch_prefill_raw(
                prefill_delayer_single_pass=single_pass,
                running_batch=running_batch,
            )
            if self.prefill_delayer:
                single_pass.finalize(actual_prefill=ret is not None)
            return SimpleNamespace(batch_to_run=ret, running_batch=running_batch)

        def _get_new_batch_prefill_raw(
            self, prefill_delayer_single_pass: Any, running_batch: Any
        ) -> Tuple[Optional[List[FakeReq]], Any]:
            if (
                running_batch.batch_is_full or len(self.waiting_queue) == 0
            ) and self.chunked_req is None:
                return None, running_batch
            self.policy.calc_priority(self.waiting_queue, running_batch)
            can_run: List[FakeReq] = []
            if self.chunked_req is not None:
                self.chunked_req.init_next_round_input()
                can_run.append(self.chunked_req)
            for req in self.waiting_queue:
                req.init_next_round_input(self.tree_cache)
                self.mamba_alloc_calls += 1
                if prefill_delayer_single_pass is not None:
                    allow = prefill_delayer_single_pass.negotiate_should_allow_prefill(
                        local_prefillable=True,
                        running_batch=len(running_batch.reqs),
                        max_prefill_bs=int(self.max_prefill_bs),
                        max_running_requests=self.max_running_requests,
                        waiting_queue_len=len(self.waiting_queue),
                    )
                    if not allow:
                        break
                can_run.append(req)
            if not can_run:
                return None, running_batch
            self.waiting_queue = [r for r in self.waiting_queue if r not in can_run]
            self.max_prefill_bs = max(self.max_prefill_bs, len(can_run))
            return can_run, running_batch

    with sglang_stub_environment() as env:
        env.sched_mod.Scheduler = FakeScheduler
        assert patches.install_sglang_scheduler_patches() is True

        # Build a real MambaRadixCache containing a 2000-token cached conversation prefix
        cache = _build_mamba_cache(env, page_size=1, enable_extra_buffer=True)
        cached_prefix = list(range(100, 2100))
        res_ins = cache.insert(
            env.InsertParams(
                key=env.RadixKey(cached_prefix, None),
                value=env.torch.tensor(list(range(2000))),
                mamba_value=env.torch.tensor([7]),
                prev_prefix_len=0,
            )
        )
        assert res_ins.prefix_len == 0 and res_ins.mamba_exist is False
        tree_snapshot_before = _snapshot_mamba_tree(cache)

        delayer = env.pd_mod.PrefillDelayer(
            dp_size=1,
            attn_tp_size=4,
            cpu_group=None,
            server_args=_make_server_args(queue_min_ratio=0.25),
            max_delay_passes=30,
            token_usage_low_watermark=0.1,
        )
        sched = FakeScheduler(prefill_delayer=delayer, tree_cache=cache)
        running_batch = SimpleNamespace(reqs=[object()] * 16, batch_is_full=False)

        # Simulate 500 pure-decode passes with empty waiting queue: max_prefill_bs MUST NOT decay!
        for _ in range(500):
            plan = sched.get_new_batch_prefill(running_batch)
            assert plan.batch_to_run is None
        assert sched.max_prefill_bs == 16.0

        # Enqueue a multi-turn agent request: 2000 cached tokens + 56 new tool-output tokens!
        r_short = FakeReq(cached_prefix + list(range(9000, 9056)), rid="agent_turn")
        sched.waiting_queue = [r_short]

        # Passes 1..4 MUST delay AND execute ZERO calc_priority, ZERO init_next_round_input,
        # ZERO mamba_alloc_calls, and ZERO mutations to MambaRadixCache!
        for _ in range(4):
            plan = sched.get_new_batch_prefill(running_batch)
            assert plan.batch_to_run is None
            assert sched.calc_priority_calls == 0
            assert r_short.init_calls == 0
            assert sched.mamba_alloc_calls == 0
            assert _snapshot_mamba_tree(cache) == tree_snapshot_before

        # Pass 5 hits max_delay_passes=4 -> fires prefill!
        plan5 = sched.get_new_batch_prefill(running_batch)
        assert plan5.batch_to_run == [r_short]
        assert sched.calc_priority_calls == 1
        assert r_short.init_calls == 1
        assert sched.mamba_alloc_calls == 1

        # Now enqueue a COLD 2056-token request (not in radix cache -> 2056 >= 1024)
        # -> fires IMMEDIATELY on pass 1 with ZERO delay!
        r_cold = FakeReq(list(range(50000, 52056)), rid="cold_prefill")
        sched.waiting_queue = [r_cold]
        plan_cold = sched.get_new_batch_prefill(running_batch)
        assert plan_cold.batch_to_run == [r_cold]
        assert sched.calc_priority_calls == 2
        assert r_cold.init_calls == 1

        # Now enqueue a short 56-token request while running_batch is EMPTY -> fires IMMEDIATELY!
        r_idle = FakeReq(cached_prefix + list(range(9100, 9156)), rid="idle_turn")
        sched.waiting_queue = [r_idle]
        empty_running = SimpleNamespace(reqs=[], batch_is_full=False)
        plan_idle = sched.get_new_batch_prefill(empty_running)
        assert plan_idle.batch_to_run == [r_idle]

        # Now test in-flight chunked_req -> fires IMMEDIATELY even with running_batch=16!
        r_chunk = FakeReq(list(range(70000, 70056)), rid="chunked")
        sched.chunked_req = r_chunk
        sched.waiting_queue = []
        plan_chunk = sched.get_new_batch_prefill(running_batch)
        assert plan_chunk.batch_to_run == [r_chunk]
        assert r_chunk.init_calls == 1


# ---------------------------------------------------------------------------
# 5. Bug 4 tests: MambaRadixCache.cache_unfinished_req bit-for-bit equivalence
# ---------------------------------------------------------------------------


def _build_mamba_cache(
    env: SimpleNamespace,
    *,
    page_size: int = 1,
    enable_extra_buffer: bool = True,
) -> Any:
    """Construct a real MambaRadixCache instance wired to deterministic fake allocators."""

    class FakeKVAllocator(env.TokenToKVPoolAllocator):
        def __init__(self):
            self.device = "cpu"
            self.freed_segments: List[Tuple[List[int], int]] = []
            self._avail = 100000

        def free_segment(self, indices: FakeTensor, start_pos: int = 0) -> None:
            vals = indices.tolist()
            self.freed_segments.append((vals, start_pos))
            self._avail += len(vals)

        def available_size(self) -> int:
            return self._avail

    class FakeMambaAllocator:
        def __init__(self):
            self._next_slot = 10
            self.freed_slots: List[List[int]] = []

        def alloc(self, n: int) -> FakeTensor:
            slots = list(range(self._next_slot, self._next_slot + n))
            self._next_slot += n
            return env.torch.tensor(slots)

        def free(self, slots: FakeTensor) -> None:
            self.freed_slots.append(slots.tolist())

    class FakeMambaPool:
        def __init__(self):
            self.copies: List[Tuple[List[int], List[int]]] = []
            self.replayssm_write_pos = None

        def copy_from(self, src: FakeTensor, dst: FakeTensor) -> None:
            self.copies.append((src.tolist(), dst.tolist()))

    class FakeReqToTokenPool:
        def __init__(self):
            self.req_to_token = FakeTensor([[0] * 512 for _ in range(16)])
            self.mamba_allocator = FakeMambaAllocator()
            self.mamba_pool = FakeMambaPool()
            self.mamba_ckpt_pool = None
            self.writes: List[Tuple[int, int, int, List[int]]] = []

        def write(self, indices: Tuple[int, slice], values: FakeTensor) -> None:
            row_idx, slc = indices
            vals = values.tolist()
            self.req_to_token[row_idx, slc] = vals
            self.writes.append((row_idx, slc.start or 0, slc.stop or 0, vals))

        def donate_mamba_ping_pong_slot(self, req: Any, new_slot: FakeTensor) -> FakeTensor:
            old = req.mamba_ping_pong_slot.clone()
            req.mamba_ping_pong_slot = new_slot.clone()
            return old

        def translate_mamba_indices(self, idx: FakeTensor) -> FakeTensor:
            return idx

    kv_alloc = FakeKVAllocator()
    req_pool = FakeReqToTokenPool()
    params = SimpleNamespace(
        req_to_token_pool=req_pool,
        token_to_kv_pool_allocator=kv_alloc,
        page_size=page_size,
        disable=False,
        enable_kv_cache_events=False,
        enable_mamba_extra_buffer=enable_extra_buffer,
        enable_mamba_extra_buffer_lazy=False,
        enable_metrics=False,
    )
    return env.mrc_mod.MambaRadixCache(params)


def _snapshot_mamba_tree(cache: Any) -> Dict[str, Any]:
    """Capture complete structural, refcount, LRU, and Mamba state of MambaRadixCache."""

    def _node_key(n: Any) -> Tuple[Any, ...]:
        path = []
        cur = n
        while cur is not None and cur is not cache.root_node:
            path.append(tuple(cur.key.token_ids))
            cur = cur.parent
        return tuple(reversed(path))

    def _dump_node(n: Any) -> Dict[str, Any]:
        return {
            "key": list(n.key.token_ids) if n.key is not None else [],
            "value": n.value.tolist() if isinstance(n.value, FakeTensor) else list(n.value),
            "mamba_value": n.mamba_value.tolist() if n.mamba_value is not None else None,
            "full_lock_ref": n.full_lock_ref,
            "mamba_lock_ref": n.mamba_lock_ref,
            "children": {
                repr(k): _dump_node(child)
                for k, child in sorted(n.children.items(), key=lambda kv: repr(kv[0]))
            },
        }

    def _lru_order(lru: Any) -> List[Tuple[Any, ...]]:
        order = []
        cur = getattr(lru.head, lru.nxt)
        while cur is not lru.tail:
            order.append(_node_key(cur))
            cur = getattr(cur, lru.nxt)
        return order

    return {
        "tree": _dump_node(cache.root_node),
        "full_evictable_size": cache.full_evictable_size(),
        "mamba_evictable_size": cache.mamba_evictable_size(),
        "full_protected_size": cache.full_protected_size(),
        "mamba_protected_size": cache.mamba_protected_size(),
        "full_lru_order": _lru_order(cache.full_lru_list),
        "mamba_lru_order": _lru_order(cache.mamba_lru_list),
        "freed_kv": list(cache.token_to_kv_pool_allocator.freed_segments),
        "freed_mamba": list(cache.req_to_token_pool.mamba_allocator.freed_slots),
        "pool_writes": list(cache.req_to_token_pool.writes),
    }


@pytest.mark.parametrize(
    "page_size,enable_extra_buffer",
    [
        (1, True),
        (1, False),
        (16, True),
    ],
)
def test_bug4_mamba_cache_unfinished_req_exact_equivalence(
    monkeypatch: pytest.MonkeyPatch,
    page_size: int,
    enable_extra_buffer: bool,
) -> None:
    """Bit-for-bit differential oracle: unpatched (insert+match_prefix) vs patched single-walk."""
    patches = _load_patches_module()
    monkeypatch.delenv("SGLANG_PREFILL_DELAYER_FIX", raising=False)
    monkeypatch.setenv("SGLANG_MAMBA_CACHE_SKIP_REDUNDANT_MATCH", "1")

    def _run_workload(apply_patch: bool) -> Tuple[Dict[str, Any], List[Dict[str, Any]], int]:
        with sglang_stub_environment(mamba_cache_chunk_size=16) as env:
            # Reset TreeNode counters so both runs start from identical state
            env.mrc_mod.TreeNode.counter = 0
            env.mrc_mod.TreeNode.last_access_time_counter_float = 1.0

            if apply_patch:
                assert patches.install_sglang_scheduler_patches() is True

            cache = _build_mamba_cache(
                env, page_size=page_size, enable_extra_buffer=enable_extra_buffer
            )

            match_calls = 0
            orig_match = cache.match_prefix

            def _counting_match(params: Any) -> Any:
                nonlocal match_calls
                match_calls += 1
                return orig_match(params)

            cache.match_prefix = _counting_match

            def _make_req(
                req_pool_idx: int,
                tokens: List[int],
                kv_row: List[int],
                track_len: int,
                ping_pong_slot: int,
            ) -> Any:
                cache.req_to_token_pool.req_to_token[
                    req_pool_idx, slice(0, len(kv_row))
                ] = list(kv_row)
                r = SimpleNamespace(
                    req_pool_idx=req_pool_idx,
                    extra_key=None,
                    cache_protected_len=0,
                    mamba_last_track_seqlen=track_len,
                    last_node=cache.root_node,
                    prefix_indices=env.torch.empty((0,)),
                    mamba_ping_pong_slot=env.torch.tensor([ping_pong_slot]),
                    mamba_pool_idx=env.torch.tensor(ping_pong_slot),
                    extend_range=SimpleNamespace(end=len(tokens)),
                    _tokens=list(tokens),
                )
                r.get_fill_ids = lambda: r._tokens
                return r

            req_snapshots: List[Dict[str, Any]] = []

            # Scenario A: Multi-chunk prefill (3 chunks: 32 -> 64 -> 96 + 5 unaligned trailing tokens)
            seq_a = list(range(1000, 1101))
            kv_a = list(range(10000, 10101))
            r_a = _make_req(0, seq_a[:32], kv_a[:32], track_len=32, ping_pong_slot=1)
            cache.inc_lock_ref(r_a.last_node)
            cache.cache_unfinished_req(r_a, chunked=True)
            req_snapshots.append(
                {
                    "tag": "chunk1",
                    "prefix": r_a.prefix_indices.tolist(),
                    "protected": r_a.cache_protected_len,
                    "mamba": r_a.last_node.mamba_value.tolist(),
                }
            )

            # Chunk 2 (extends 32 -> 64)
            r_a._tokens = seq_a[:64]
            cache.req_to_token_pool.req_to_token[0, slice(32, 64)] = kv_a[32:64]
            r_a.mamba_last_track_seqlen = 64
            cache.cache_unfinished_req(r_a, chunked=True)
            req_snapshots.append(
                {
                    "tag": "chunk2",
                    "prefix": r_a.prefix_indices.tolist(),
                    "protected": r_a.cache_protected_len,
                    "mamba": r_a.last_node.mamba_value.tolist(),
                }
            )

            # Chunk 3 (extends 64 -> 101, track_len=96 -> 5 trailing tokens uncached!)
            r_a._tokens = seq_a[:101]
            cache.req_to_token_pool.req_to_token[0, slice(64, 101)] = kv_a[64:101]
            r_a.mamba_last_track_seqlen = 96 if enable_extra_buffer else 101
            if not enable_extra_buffer and page_size != 1:
                # For page_size > 1 without extra buffer, keep page-aligned
                r_a._tokens = seq_a[:96]
            cache.cache_unfinished_req(r_a, chunked=True)
            req_snapshots.append(
                {
                    "tag": "chunk3",
                    "prefix": r_a.prefix_indices.tolist(),
                    "protected": r_a.cache_protected_len,
                    "mamba": r_a.last_node.mamba_value.tolist(),
                }
            )

            # Scenario B: Shared prefix causing _split_node + tombstone creation!
            # Shares first 16 tokens of seq_a[0:32], then diverges at token 16..48
            seq_b = seq_a[:16] + list(range(2000, 2032))
            kv_b = list(range(20000, 20048))
            r_b = _make_req(1, seq_b, kv_b, track_len=48, ping_pong_slot=2)
            cache.inc_lock_ref(r_b.last_node)
            cache.cache_unfinished_req(r_b, chunked=True)
            req_snapshots.append(
                {
                    "tag": "split_branch",
                    "prefix": r_b.prefix_indices.tolist(),
                    "protected": r_b.cache_protected_len,
                    "mamba": r_b.last_node.mamba_value.tolist(),
                }
            )

            # Scenario C: Tombstone revival! Insert exact 16-token split node (mamba_value was None!)
            seq_c = seq_a[:16]
            kv_c = list(range(30000, 30016))
            r_c = _make_req(2, seq_c, kv_c, track_len=16, ping_pong_slot=3)
            cache.inc_lock_ref(r_c.last_node)
            cache.cache_unfinished_req(r_c, chunked=True)
            req_snapshots.append(
                {
                    "tag": "tombstone_revive",
                    "prefix": r_c.prefix_indices.tolist(),
                    "protected": r_c.cache_protected_len,
                    "mamba": r_c.last_node.mamba_value.tolist(),
                }
            )

            # Scenario D: Duplicate exact prefix hit (mamba_exist == True)!
            # Must free donated mamba slot AND refresh mamba_lru_list MRU identically!
            seq_d = seq_a[:32]
            kv_d = list(range(40000, 40032))
            r_d = _make_req(3, seq_d, kv_d, track_len=32, ping_pong_slot=4)
            cache.inc_lock_ref(r_d.last_node)
            cache.cache_unfinished_req(r_d, chunked=True)
            req_snapshots.append(
                {
                    "tag": "duplicate_hit",
                    "prefix": r_d.prefix_indices.tolist(),
                    "protected": r_d.cache_protected_len,
                    "mamba": r_d.last_node.mamba_value.tolist(),
                }
            )

            # Scenario E: Zero-length page_aligned_len == 0 edge case
            r_e = _make_req(4, [], [], track_len=0, ping_pong_slot=5)
            cache.inc_lock_ref(r_e.last_node)
            cache.cache_unfinished_req(r_e, chunked=True)
            req_snapshots.append(
                {
                    "tag": "zero_len",
                    "prefix": r_e.prefix_indices.tolist(),
                    "protected": r_e.cache_protected_len,
                    "mamba": None,
                }
            )

            locked_snapshot = _snapshot_mamba_tree(cache)

            # Unlock all requests and run SGLang's strict built-in LRU sanity_check()!
            for r in (r_a, r_b, r_c, r_d, r_e):
                cache.dec_lock_ref(r.last_node)
            cache.sanity_check()

            return locked_snapshot, req_snapshots, match_calls

    orig_snap, orig_reqs, orig_match_calls = _run_workload(apply_patch=False)
    patched_snap, patched_reqs, patched_match_calls = _run_workload(apply_patch=True)

    # Patched path MUST make ZERO match_prefix() calls during cache_unfinished_req!
    assert orig_match_calls == 7
    assert patched_match_calls == 0

    # Every single request output, tree node, lock ref, evictable size, LRU order,
    # freed KV segment, freed Mamba slot, and pool write MUST be bit-for-bit identical!
    assert patched_reqs == orig_reqs
    assert patched_snap == orig_snap


# ---------------------------------------------------------------------------
# 6. Upstream unified diff patch verification
# ---------------------------------------------------------------------------


def test_upstream_patch_header_and_clean_dry_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert UPSTREAM_PATCH_PATH.exists(), f"Missing patch {UPSTREAM_PATCH_PATH}"
    patch_text = UPSTREAM_PATCH_PATH.read_text()

    # Verify crisp header & all 3 target files are present
    assert "TP Determinism Invariant" in patch_text
    assert "a/python/sglang/srt/managers/prefill_delayer.py" in patch_text
    assert "a/python/sglang/srt/managers/scheduler.py" in patch_text
    assert "a/python/sglang/srt/mem_cache/mamba_radix_cache.py" in patch_text

    if not SGLANG_SNAP_ROOT.exists():
        return

    # 1. Verify clean dry-run against the read-only snapshot
    res = subprocess.run(
        ["patch", "-p3", "--dry-run", "-d", str(SGLANG_SNAP_ROOT), "-i", str(UPSTREAM_PATCH_PATH)],
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, f"patch --dry-run failed:\n{res.stdout}\n{res.stderr}"

    # 2. Apply patch to a temp copy, compile all 3 files, and execute patched classes directly!
    import py_compile
    import shutil

    patched_root = tmp_path / "sglang_src_patched"
    for rel in (
        "srt/managers/prefill_delayer.py",
        "srt/managers/scheduler.py",
        "srt/mem_cache/mamba_radix_cache.py",
    ):
        dst = patched_root / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(SGLANG_SNAP_ROOT / rel, dst)

    apply_res = subprocess.run(
        ["patch", "-p3", "-d", str(patched_root), "-i", str(UPSTREAM_PATCH_PATH)],
        capture_output=True,
        text=True,
    )
    assert apply_res.returncode == 0, f"patch apply failed:\n{apply_res.stdout}\n{apply_res.stderr}"

    for rel in (
        "srt/managers/prefill_delayer.py",
        "srt/managers/scheduler.py",
        "srt/mem_cache/mamba_radix_cache.py",
    ):
        py_compile.compile(str(patched_root / rel), doraise=True)

    # Execute patched upstream prefill_delayer.py & mamba_radix_cache.py inside stub sandbox
    def _forbid_all_gather(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("Patched upstream PrefillDelayer called all_gather for dp_size==1")

    with sglang_stub_environment(all_gather_hook=_forbid_all_gather) as env:
        pd_spec = importlib.util.spec_from_file_location(
            "upstream_patched_prefill_delayer",
            str(patched_root / "srt/managers/prefill_delayer.py"),
        )
        assert pd_spec is not None and pd_spec.loader is not None
        pd_up = importlib.util.module_from_spec(pd_spec)
        pd_spec.loader.exec_module(pd_up)

        sa = _make_server_args(queue_min_ratio=0.25, max_delay_ms=50.0)
        sa.prefill_delayer_min_queue = 4
        sa.prefill_delayer_min_extend_tokens = 1024
        ranks = [
            pd_up.PrefillDelayer(
                dp_size=1,
                attn_tp_size=4,
                cpu_group=None,
                server_args=sa,
                max_delay_passes=4,
                token_usage_low_watermark=0.1,
            )
            for _ in range(4)
        ]
        # Skewed clocks across TP=4 ranks -> identical allow/delay & zero Gloo calls
        offsets = [0.0, 0.120, 0.500, -0.050]
        for step in range(5):
            outs = []
            for rid, d in enumerate(ranks):
                tval = 2000.0 + step * 0.015 + offsets[rid] * (step + 1)
                monkeypatch.setattr(pd_up.time, "perf_counter", lambda v=tval: v)
                o = d._negotiate_should_allow_prefill(
                    local_prefillable=True,
                    token_usage=0.5,
                    running_batch=16,
                    max_prefill_bs=0,
                    waiting_queue_len=1,
                    queued_extend_tokens=56,
                )
                outs.append((o.output_allow, o.output_reason))
            assert len(set(outs)) == 1
            assert outs[0][0] is (step == 4)
        assert len(env.torch.distributed.calls) == 0

        # Execute patched upstream mamba_radix_cache.py directly and confirm 0 match_prefix calls
        mrc_spec = importlib.util.spec_from_file_location(
            "upstream_patched_mamba_radix_cache",
            str(patched_root / "srt/mem_cache/mamba_radix_cache.py"),
        )
        assert mrc_spec is not None and mrc_spec.loader is not None
        mrc_up = importlib.util.module_from_spec(mrc_spec)
        mrc_spec.loader.exec_module(mrc_up)
        env.mrc_mod = mrc_up
        cache = _build_mamba_cache(env, page_size=1, enable_extra_buffer=True)

        def _forbid_match(*args: Any, **kwargs: Any) -> Any:
            raise AssertionError("Patched upstream cache_unfinished_req called match_prefix!")

        cache.match_prefix = _forbid_match
        tokens = list(range(100, 132))
        kv_row = list(range(500, 532))
        cache.req_to_token_pool.req_to_token[0, slice(0, 32)] = kv_row
        req = SimpleNamespace(
            req_pool_idx=0,
            extra_key=None,
            cache_protected_len=0,
            mamba_last_track_seqlen=32,
            last_node=cache.root_node,
            prefix_indices=env.torch.empty((0,)),
            mamba_ping_pong_slot=env.torch.tensor([1]),
            mamba_pool_idx=env.torch.tensor(1),
            extend_range=SimpleNamespace(end=32),
            get_fill_ids=lambda: tokens,
        )
        cache.inc_lock_ref(req.last_node)
        cache.cache_unfinished_req(req, chunked=True)
        assert req.prefix_indices.tolist() == kv_row
        assert req.cache_protected_len == 32
        cache.dec_lock_ref(req.last_node)
        cache.sanity_check()


# ---------------------------------------------------------------------------
# 7. UnifiedRadixCache patches: Sync-free evict (Bugs #1-#2) & Single-walk (Bug #3)
# ---------------------------------------------------------------------------


@contextmanager
def unified_radix_stub_environment() -> Iterator[SimpleNamespace]:
    """Isolated pure-CPU sandbox mirroring SGLang 0.5.23's UnifiedRadixCache modules."""
    from enum import Enum, IntEnum, auto
    from typing import NamedTuple

    fake_torch = _build_fake_torch()
    unique_sync_calls = [0]

    def _fake_unique(t: FakeTensor) -> FakeTensor:
        unique_sync_calls[0] += 1
        seen = sorted(set(t.tolist()))
        return FakeTensor(seen, dtype=t.dtype, device=t.device)

    fake_torch.unique = _fake_unique
    fake_torch.unique_sync_calls = unique_sync_calls

    class ComponentType(IntEnum):
        FULL = 0
        MAMBA = 1
        SWA = 2

    BASE_COMPONENT_TYPE = ComponentType.FULL

    class LRURefreshPhase(Enum):
        WALKDOWN = auto()
        MATCH_END = auto()
        INSERT_END = auto()

    time_counter = [10.0]

    def get_and_increase_time_counter() -> float:
        time_counter[0] += 1.0
        return time_counter[0]

    @dataclass
    class FreeComponentDeviceSlot:
        indices: List[FakeTensor]
        component_type: ComponentType

    @dataclass
    class OtherComponentAction:
        component_type: ComponentType

    @dataclass
    class InsertParams:
        key: Any = None
        value: Any = None
        mamba_value: Any = None
        prev_prefix_len: int = 0
        chunked: bool = False

    @dataclass
    class InsertResult:
        prefix_len: int = 0
        mamba_exist: bool = False
        last_device_node: Any = None

    @dataclass
    class MatchPrefixParams:
        key: Any
        cow_mamba: bool = False
        req: Any = None

    # Faithful NamedTuple matching SGLang 0.5.23 base_prefix_cache.py:166-206
    # (all 4 leading fields are REQUIRED positional/keyword arguments!).
    class MatchResult(NamedTuple):
        device_indices: Any
        last_device_node: Any
        last_host_node: Any
        best_match_node: Any
        host_hit_length: int = 0
        swa_host_hit_length: int = 0
        mamba_host_hit_length: int = 0
        mamba_branching_seqlen: Optional[int] = None
        cache_protected_len: Optional[int] = None
        full_kv_hit_length: int = 0
        cache_actions: Sequence[Any] = ()

    class FakePagedAllocator:
        """Mirrors SGLang 0.5.23 PagedTokenToKVPoolAllocator (allocator/paged.py)."""

        def __init__(self, page_size: int = 64):
            self.page_size = page_size
            self.device = "cpu"
            self.is_not_in_free_group = True
            self.free_group: List[FakeTensor] = []
            self.free_page_reps_group: List[FakeTensor] = []
            self.free_pages = FakeTensor([9000, 9001, 9002])
            self.free_calls: List[List[int]] = []
            self.free_segment_calls: List[Tuple[List[int], int]] = []
            self.group_begin_calls = 0
            self.group_end_calls = 0
            self.release_cat_calls = 0

        def _release_page_ids(self, *page_ids: FakeTensor) -> None:
            self.release_cat_calls += 1
            self.free_pages = fake_torch.cat((*page_ids, self.free_pages))

        def free(self, free_index: FakeTensor) -> None:
            self.free_calls.append(free_index.tolist())
            if free_index.numel() == 0:
                return
            if self.is_not_in_free_group:
                self._release_page_ids(fake_torch.unique(free_index // self.page_size))
            else:
                self.free_group.append(free_index)

        def free_segment(self, free_index: FakeTensor, *, start_pos: int) -> None:
            self.free_segment_calls.append((free_index.tolist(), start_pos))
            if free_index.numel() == 0:
                return
            ps = self.page_size
            offset = start_pos % ps
            if offset == 0:
                pieces = (free_index[::ps],)
            else:
                pieces = (free_index[:1], free_index[ps - offset :: ps])
            if self.is_not_in_free_group:
                self._release_page_ids(*(p // ps for p in pieces))
            else:
                self.free_page_reps_group.extend(pieces)

        def free_group_begin(self) -> None:
            self.group_begin_calls += 1
            self.is_not_in_free_group = False
            self.free_group = []
            self.free_page_reps_group = []

        def free_group_end(self) -> None:
            self.group_end_calls += 1
            self.is_not_in_free_group = True
            if self.free_group:
                self.free(fake_torch.cat(self.free_group))
                self.free_group = []
            if self.free_page_reps_group:
                self._release_page_ids(
                    fake_torch.cat(self.free_page_reps_group) // self.page_size
                )
                self.free_page_reps_group = []

    class MambaSlotAllocator:
        """Mirrors SGLang 0.5.23 MambaSlotAllocator (allocator/mamba.py, no free_group initially)."""

        def __init__(self, size: int = 16, device: str = "cpu"):
            self.size = size
            self.device = device
            self.cat_calls = 0
            self.clear()

        def free(self, free_index: FakeTensor) -> None:
            if free_index.numel() == 0:
                return
            self.cat_calls += 1
            self.free_slots = fake_torch.cat((self.free_slots, free_index))

        def clear(self) -> None:
            self.free_slots = FakeTensor(list(range(1, self.size + 1)), device=self.device)

    class FullComponent:
        component_type = ComponentType.FULL

        def __init__(self, cache: Any):
            self.cache = cache
            self.other_actions: List[Any] = []

        def create_match_validator(self, match_device_only: bool = False):
            if match_device_only:
                return lambda node: node.component_data[ComponentType.FULL].value is not None
            return lambda node: (
                node.component_data[ComponentType.FULL].value is not None
                or node.backuped
            )

        def refresh_lru(self, phase: Any, node: Any, root_node: Any) -> None:
            return

        def apply_component_action(self, action: Any) -> None:
            if isinstance(action, FreeComponentDeviceSlot):
                alloc = self.cache.token_to_kv_pool_allocator
                for indices in action.indices:
                    if self.cache.is_swa_enabled:
                        alloc.full_attn_allocator.free(indices)
                    else:
                        alloc.free(indices)
                return
            self.other_actions.append(action)

    class MambaComponent:
        component_type = ComponentType.MAMBA

        def __init__(self, cache: Any):
            self.cache = cache
            self.lru_mru_events: List[int] = []

        def create_match_validator(self, match_device_only: bool = False):
            if match_device_only:
                return lambda node: node.component_data[ComponentType.MAMBA].value is not None
            return lambda node: (
                node.component_data[ComponentType.MAMBA].value is not None
                or node.component_data[ComponentType.MAMBA].host_value is not None
            )

        def refresh_lru(self, phase: Any, node: Any, root_node: Any) -> None:
            if phase == LRURefreshPhase.MATCH_END:
                if node.component_data[ComponentType.MAMBA].value is not None:
                    self.lru_mru_events.append(node.id)

        def apply_component_action(self, action: Any) -> None:
            if isinstance(action, FreeComponentDeviceSlot):
                for indices in action.indices:
                    self.cache.req_to_token_pool.mamba_allocator.free(indices)
                return
            raise AssertionError(f"Unhandled Mamba action {action}")

    class SWAComponent:
        component_type = ComponentType.SWA

        def __init__(self, cache: Any, sliding_window_size: int = 128):
            self.cache = cache
            self.sliding_window_size = sliding_window_size
            self.lru_mru_events: List[int] = []

        def create_match_validator(self, match_device_only: bool = False):
            # Stateful top-down validator mirroring swa_component.py:197-222!
            window = self.sliding_window_size
            state = {"len": float("inf")}

            def validator(node: Any) -> bool:
                cd = node.component_data[ComponentType.SWA]
                if cd.value is None and (match_device_only or cd.host_value is None):
                    state["len"] = 0
                    return False
                state["len"] += len(node.key)
                return state["len"] >= window

            return validator

        def refresh_lru(self, phase: Any, node: Any, root_node: Any) -> None:
            if phase == LRURefreshPhase.MATCH_END:
                self.lru_mru_events.append(node.id)

    @dataclass
    class ComponentData:
        value: Optional[FakeTensor] = None
        host_value: Optional[FakeTensor] = None

    class StubUnifiedNode:
        def __init__(
            self,
            node_id: int,
            parent: Optional["StubUnifiedNode"],
            key_tokens: Sequence[int],
            full_value: Optional[FakeTensor] = None,
            mamba_value: Optional[FakeTensor] = None,
            swa_value: Optional[FakeTensor] = None,
            backuped: bool = False,
        ):
            self.id = node_id
            self.parent = parent
            self.key = StubRadixKey(key_tokens, None)
            self.children: Dict[Any, "StubUnifiedNode"] = {}
            self.backuped = backuped
            self.last_access_time = 0.0
            self.component_data = {
                ComponentType.FULL: ComponentData(value=full_value),
                ComponentType.MAMBA: ComponentData(value=mamba_value),
                ComponentType.SWA: ComponentData(value=swa_value),
            }

        @property
        def evicted(self) -> bool:
            return self.component_data[ComponentType.FULL].value is None

    class StubUnifiedTreeCore:
        def __init__(
            self,
            components: Sequence[Any],
            page_size: int = 64,
            enable_hicache: bool = False,
        ):
            self.page_size = page_size
            self.enable_hicache = enable_hicache
            self.components = tuple(components)
            self.root_node = StubUnifiedNode(0, None, [], full_value=FakeTensor([]))
            self._node_arena: Dict[int, StubUnifiedNode] = {0: self.root_node}
            self._next_id = 1
            self.empty_match_result = MatchResult(
                device_indices=FakeTensor([]),
                last_device_node=0,
                last_host_node=0,
                best_match_node=0,
            )
            self.match_prefix_calls = 0

        def add_node(
            self,
            parent: StubUnifiedNode,
            key_tokens: Sequence[int],
            full_value: FakeTensor,
            mamba_value: Optional[FakeTensor] = None,
            swa_value: Optional[FakeTensor] = None,
            backuped: bool = False,
        ) -> StubUnifiedNode:
            nid = self._next_id
            self._next_id += 1
            node = StubUnifiedNode(
                nid,
                parent,
                key_tokens,
                full_value=full_value,
                mamba_value=mamba_value,
                swa_value=swa_value,
                backuped=backuped,
            )
            parent.children[node.key.child_key(self.page_size)] = node
            self._node_arena[nid] = node
            return node

        def node_by_id(self, node_id: int) -> StubUnifiedNode:
            return self._node_arena[node_id]

        def match_prefix(self, params: MatchPrefixParams) -> MatchResult:
            self.match_prefix_calls += 1
            key = params.key
            if len(key) == 0:
                return self.empty_match_result
            node = self.root_node
            child_key = key.child_key(self.page_size)
            value: List[FakeTensor] = []
            best_match_node = node
            best_match_device_node = node
            best_match_device_value_len = 0
            separate_device_match = self.enable_hicache
            if separate_device_match:
                validators = tuple(c.create_match_validator() for c in self.components)
                device_validators = tuple(
                    c.create_match_validator(match_device_only=True)
                    for c in self.components
                )
            else:
                validators = tuple(
                    c.create_match_validator(match_device_only=True)
                    for c in self.components
                )
                device_validators = validators

            while len(key) > 0 and child_key in node.children:
                child = node.children[child_key]
                if child.evicted and not child.backuped:
                    break
                prefix_len = child.key.match(key, page_size=self.page_size)
                assert prefix_len == len(child.key)
                if not child.evicted:
                    value.append(child.component_data[BASE_COMPONENT_TYPE].value)
                node = child
                matched = all([v(node) for v in validators])
                if matched:
                    best_match_node = node
                if not separate_device_match:
                    if matched:
                        best_match_device_value_len = len(value)
                        best_match_device_node = node
                elif all([v(node) for v in device_validators]):
                    best_match_device_value_len = len(value)
                    best_match_device_node = node
                key = key[prefix_len:]
                if len(key):
                    child_key = key.child_key(self.page_size)

            node_update = best_match_node
            for comp in self.components:
                if comp.component_type == BASE_COMPONENT_TYPE:
                    continue
                comp.refresh_lru(LRURefreshPhase.MATCH_END, node_update, self.root_node)

            cur_time = get_and_increase_time_counter()
            while node_update is not None:
                node_update.last_access_time = cur_time
                cur_time -= 0.00001
                node_update = node_update.parent

            if best_match_device_value_len > 0:
                device_indices = fake_torch.cat(value[:best_match_device_value_len])
            else:
                device_indices = self.empty_match_result.device_indices
            return MatchResult(
                device_indices=device_indices,
                last_device_node=best_match_device_node.id,
                last_host_node=(
                    best_match_node.id
                    if self.enable_hicache
                    else best_match_device_node.id
                ),
                best_match_node=best_match_node.id,
            )

    class UnifiedRadixCache:
        """Minimal faithful mirror of SGLang 0.5.23 UnifiedRadixCache for Bugs #1-#3."""

        def __init__(
            self,
            *,
            token_to_kv_pool_allocator: Any,
            mamba_allocator: Optional[Any] = None,
            is_swa_enabled: bool = False,
            is_mamba_enabled: bool = False,
            page_size: int = 64,
            tree_core: Optional[Any] = None,
        ):
            self.token_to_kv_pool_allocator = token_to_kv_pool_allocator
            self.req_to_token_pool = SimpleNamespace(mamba_allocator=mamba_allocator)
            self.is_swa_enabled = is_swa_enabled
            self.is_mamba_enabled = is_mamba_enabled
            self.page_size = page_size
            self.disable = False
            self.tree_components = (
                (ComponentType.FULL, ComponentType.MAMBA)
                if is_mamba_enabled
                else (ComponentType.FULL,)
            )
            self.components: Dict[ComponentType, Any] = {
                ComponentType.FULL: FullComponent(self),
            }
            if is_mamba_enabled:
                self.components[ComponentType.MAMBA] = MambaComponent(self)
            self.tree_core = tree_core
            self.evict_leaves_plan: List[Tuple[FakeTensor, Optional[FakeTensor]]] = []
            self.fail_on_leaf_idx: Optional[int] = None
            self.insert_target_node_id: Optional[int] = None
            self.insert_prefix_len: int = 0

        def _evict_components(
            self,
            request_by_type: Dict[ComponentType, int],
            tracker: Dict[ComponentType, int],
        ) -> None:
            for ct in self.tree_components:
                req_cnt = request_by_type[ct]
                if tracker[ct] >= req_cnt:
                    continue
                for idx, (full_indices, mamba_slot) in enumerate(self.evict_leaves_plan):
                    if self.fail_on_leaf_idx is not None and idx == self.fail_on_leaf_idx:
                        raise RuntimeError(f"Injected eviction error on leaf {idx}")
                    self.components[ComponentType.FULL].apply_component_action(
                        FreeComponentDeviceSlot([full_indices], ComponentType.FULL)
                    )
                    tracker[ComponentType.FULL] += full_indices.numel()
                    if mamba_slot is not None and ComponentType.MAMBA in self.components:
                        self.components[ComponentType.MAMBA].apply_component_action(
                            FreeComponentDeviceSlot([mamba_slot], ComponentType.MAMBA)
                        )
                        tracker[ComponentType.MAMBA] += mamba_slot.numel()
                    if tracker[ct] >= req_cnt:
                        break

        def insert(self, params: InsertParams) -> InsertResult:
            return InsertResult(
                prefix_len=self.insert_prefix_len,
                last_device_node=self.insert_target_node_id,
            )

        def match_prefix(self, params: MatchPrefixParams) -> MatchResult:
            return self.tree_core.match_prefix(params)

        def cache_unfinished_req(
            self, req: Any, chunked: bool = False, **kwargs: Any
        ) -> Tuple[FakeTensor, int]:
            radix_key = req.radix_key
            insert_params = InsertParams(key=radix_key, value=req.values, chunked=chunked)
            _result = self.insert(insert_params)
            match_result = self.match_prefix(MatchPrefixParams(key=radix_key))
            req.prefix_indices = match_result.device_indices
            req.last_node = match_result.last_device_node
            return match_result.device_indices, match_result.last_device_node

    # Assemble isolated sglang.srt.mem_cache.* namespace modules
    sglang_pkg = types.ModuleType("sglang")
    srt_pkg = types.ModuleType("sglang.srt")
    mem_cache_pkg = types.ModuleType("sglang.srt.mem_cache")
    alloc_pkg = types.ModuleType("sglang.srt.mem_cache.allocator")
    mamba_alloc_mod = types.ModuleType("sglang.srt.mem_cache.allocator.mamba")
    mamba_alloc_mod.MambaSlotAllocator = MambaSlotAllocator

    bpc_mod = types.ModuleType("sglang.srt.mem_cache.base_prefix_cache")
    bpc_mod.MatchResult = MatchResult
    bpc_mod.MatchPrefixParams = MatchPrefixParams
    bpc_mod.InsertParams = InsertParams
    bpc_mod.InsertResult = InsertResult

    uc_pkg = types.ModuleType("sglang.srt.mem_cache.unified_cache")
    comps_pkg = types.ModuleType("sglang.srt.mem_cache.unified_cache.components")
    comps_pkg.ComponentType = ComponentType
    comps_pkg.BASE_COMPONENT_TYPE = BASE_COMPONENT_TYPE
    comps_pkg.LRURefreshPhase = LRURefreshPhase
    comps_pkg.get_and_increase_time_counter = get_and_increase_time_counter

    fc_mod = types.ModuleType(
        "sglang.srt.mem_cache.unified_cache.components.full_component"
    )
    fc_mod.FullComponent = FullComponent
    fc_mod.FreeComponentDeviceSlot = FreeComponentDeviceSlot

    urc_mod = types.ModuleType("sglang.srt.mem_cache.unified_radix_cache")
    urc_mod.UnifiedRadixCache = UnifiedRadixCache

    injected: Dict[str, types.ModuleType] = {
        "torch": fake_torch,
        "sglang": sglang_pkg,
        "sglang.srt": srt_pkg,
        "sglang.srt.mem_cache": mem_cache_pkg,
        "sglang.srt.mem_cache.allocator": alloc_pkg,
        "sglang.srt.mem_cache.allocator.mamba": mamba_alloc_mod,
        "sglang.srt.mem_cache.base_prefix_cache": bpc_mod,
        "sglang.srt.mem_cache.unified_cache": uc_pkg,
        "sglang.srt.mem_cache.unified_cache.components": comps_pkg,
        "sglang.srt.mem_cache.unified_cache.components.full_component": fc_mod,
        "sglang.srt.mem_cache.unified_radix_cache": urc_mod,
    }
    saved = {k: sys.modules.get(k) for k in injected}
    try:
        sys.modules.update(injected)
        yield SimpleNamespace(
            torch=fake_torch,
            ComponentType=ComponentType,
            LRURefreshPhase=LRURefreshPhase,
            FreeComponentDeviceSlot=FreeComponentDeviceSlot,
            OtherComponentAction=OtherComponentAction,
            FakePagedAllocator=FakePagedAllocator,
            MambaSlotAllocator=MambaSlotAllocator,
            FullComponent=FullComponent,
            MambaComponent=MambaComponent,
            SWAComponent=SWAComponent,
            StubUnifiedTreeCore=StubUnifiedTreeCore,
            UnifiedRadixCache=UnifiedRadixCache,
            MatchPrefixParams=MatchPrefixParams,
            MatchResult=MatchResult,
            RadixKey=StubRadixKey,
            time_counter=time_counter,
        )
    finally:
        for k, prev in saved.items():
            if prev is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = prev


def test_unified_radix_bug1_full_component_free_segment_and_safe_fallbacks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Bug #1: page-aligned FullComponent frees use free_segment(..., start_pos=0) with ZERO torch.unique syncs,
    and safely fall back to free() when free_segment is absent or indices are not page-aligned."""
    patches = _load_patches_module()
    monkeypatch.setenv("SGLANG_UNIFIED_RADIX_SYNCFREE_EVICT", "1")
    monkeypatch.delenv("SGLANG_UNIFIED_RADIX_SINGLE_WALK", raising=False)
    monkeypatch.delenv("SGLANG_PREFILL_DELAYER_FIX", raising=False)
    monkeypatch.delenv("SGLANG_MAMBA_CACHE_SKIP_REDUNDANT_MATCH", raising=False)

    with unified_radix_stub_environment() as env:
        assert patches.install_sglang_scheduler_patches() is True

        # 1. Standard PagedTokenToKVPoolAllocator (page_size=64), page-aligned indices (64 & 128 tokens)
        paged_alloc = env.FakePagedAllocator(page_size=64)
        cache = env.UnifiedRadixCache(token_to_kv_pool_allocator=paged_alloc, page_size=64)
        full_comp = cache.components[env.ComponentType.FULL]

        page1 = FakeTensor(list(range(64, 128)))   # page id 1
        page23 = FakeTensor(list(range(128, 256))) # page ids 2, 3
        full_comp.apply_component_action(
            env.FreeComponentDeviceSlot([page1, page23], env.ComponentType.FULL)
        )
        assert env.torch.unique_sync_calls[0] == 0
        assert len(paged_alloc.free_calls) == 0
        assert len(paged_alloc.free_segment_calls) == 2
        assert paged_alloc.free_segment_calls[0][1] == 0
        assert paged_alloc.free_segment_calls[1][1] == 0
        assert set(paged_alloc.free_pages.tolist()) == {1, 2, 3, 9000, 9001, 9002}

        # 2. SWA enabled -> routes to alloc.full_attn_allocator.free_segment(..., start_pos=0)
        swa_full_alloc = env.FakePagedAllocator(page_size=64)
        swa_wrapper = SimpleNamespace(
            full_attn_allocator=swa_full_alloc,
            swa_attn_allocator=env.FakePagedAllocator(page_size=64),
        )
        cache_swa = env.UnifiedRadixCache(
            token_to_kv_pool_allocator=swa_wrapper, is_swa_enabled=True, page_size=64
        )
        cache_swa.components[env.ComponentType.FULL].apply_component_action(
            env.FreeComponentDeviceSlot([FakeTensor(list(range(320, 384)))], env.ComponentType.FULL)
        )
        assert env.torch.unique_sync_calls[0] == 0
        assert len(swa_full_alloc.free_segment_calls) == 1
        assert len(swa_full_alloc.free_calls) == 0
        assert 5 in swa_full_alloc.free_pages.tolist()

        # 3. Safety fallback A: non-page-aligned partial fragment (70 tokens with page_size=64) -> falls back to free()
        partial_alloc = env.FakePagedAllocator(page_size=64)
        cache_partial = env.UnifiedRadixCache(token_to_kv_pool_allocator=partial_alloc, page_size=64)
        partial_indices = FakeTensor(list(range(64, 134)))  # 70 % 64 == 6 != 0
        cache_partial.components[env.ComponentType.FULL].apply_component_action(
            env.FreeComponentDeviceSlot([partial_indices], env.ComponentType.FULL)
        )
        assert len(partial_alloc.free_segment_calls) == 0
        assert len(partial_alloc.free_calls) == 1
        assert env.torch.unique_sync_calls[0] == 1  # fallback ran unique safely

        # 4. Safety fallback B: custom allocator WITHOUT free_segment -> falls back to free()
        class LegacyFreeOnlyAllocator:
            page_size = 64

            def __init__(self):
                self.freed: List[List[int]] = []

            def free(self, idx: FakeTensor) -> None:
                self.freed.append(idx.tolist())

        legacy_alloc = LegacyFreeOnlyAllocator()
        cache_legacy = env.UnifiedRadixCache(token_to_kv_pool_allocator=legacy_alloc, page_size=64)
        cache_legacy.components[env.ComponentType.FULL].apply_component_action(
            env.FreeComponentDeviceSlot([page1], env.ComponentType.FULL)
        )
        assert legacy_alloc.freed == [page1.tolist()]

        # 5. Non-FreeComponentDeviceSlot action delegates cleanly to original apply_component_action
        other = env.OtherComponentAction(env.ComponentType.FULL)
        full_comp.apply_component_action(other)
        assert full_comp.other_actions == [other]


def test_unified_radix_bug2_evict_components_free_group_and_exception_cleanup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Bug #2: _evict_components wraps KV & Mamba frees in free_group_begin()/free_group_end(),
    batches into 1 torch.cat per eviction, preserves nested outer groups, and flushes cleanly in finally on error."""
    patches = _load_patches_module()
    monkeypatch.setenv("SGLANG_UNIFIED_RADIX_SYNCFREE_EVICT", "1")
    monkeypatch.delenv("SGLANG_UNIFIED_RADIX_SINGLE_WALK", raising=False)
    monkeypatch.delenv("SGLANG_PREFILL_DELAYER_FIX", raising=False)
    monkeypatch.delenv("SGLANG_MAMBA_CACHE_SKIP_REDUNDANT_MATCH", raising=False)

    with unified_radix_stub_environment() as env:
        assert patches.install_sglang_scheduler_patches() is True

        # 1. Normal 5-leaf hybrid (FULL + MAMBA) eviction -> 1 group, 0 unique syncs, 1 KV cat, 1 Mamba cat!
        kv_alloc = env.FakePagedAllocator(page_size=64)
        mamba_alloc = env.MambaSlotAllocator(size=4)
        cache = env.UnifiedRadixCache(
            token_to_kv_pool_allocator=kv_alloc,
            mamba_allocator=mamba_alloc,
            is_mamba_enabled=True,
            page_size=64,
        )
        cache.evict_leaves_plan = [
            (FakeTensor(list(range(p * 64, (p + 1) * 64))), FakeTensor([100 + p]))
            for p in range(1, 6)
        ]
        tracker = {env.ComponentType.FULL: 0, env.ComponentType.MAMBA: 0}
        cache._evict_components(
            {env.ComponentType.FULL: 320, env.ComponentType.MAMBA: 0},
            tracker,
        )
        assert tracker[env.ComponentType.FULL] == 320
        assert tracker[env.ComponentType.MAMBA] == 5
        assert env.torch.unique_sync_calls[0] == 0
        assert kv_alloc.group_begin_calls == 1
        assert kv_alloc.group_end_calls == 1
        assert kv_alloc.is_not_in_free_group is True
        assert kv_alloc.release_cat_calls == 1  # 5 leaves batched into 1 release!
        assert {1, 2, 3, 4, 5}.issubset(set(kv_alloc.free_pages.tolist()))
        assert mamba_alloc.cat_calls == 1       # 5 mamba slots batched into 1 cat!
        assert mamba_alloc.is_not_in_free_group is True
        assert {101, 102, 103, 104, 105}.issubset(set(mamba_alloc.free_slots.tolist()))

        # 2. Exception mid-eviction (fails on leaf 2 after evicting leaves 0 and 1):
        #    finally MUST close both free groups and flush leaves 0 & 1 with ZERO leaks!
        kv_alloc_err = env.FakePagedAllocator(page_size=64)
        mamba_alloc_err = env.MambaSlotAllocator(size=4)
        cache_err = env.UnifiedRadixCache(
            token_to_kv_pool_allocator=kv_alloc_err,
            mamba_allocator=mamba_alloc_err,
            is_mamba_enabled=True,
            page_size=64,
        )
        cache_err.evict_leaves_plan = [
            (FakeTensor(list(range(p * 64, (p + 1) * 64))), FakeTensor([200 + p]))
            for p in range(1, 6)
        ]
        cache_err.fail_on_leaf_idx = 2
        with pytest.raises(RuntimeError, match="Injected eviction error on leaf 2"):
            cache_err._evict_components(
                {env.ComponentType.FULL: 320, env.ComponentType.MAMBA: 0},
                {env.ComponentType.FULL: 0, env.ComponentType.MAMBA: 0},
            )
        assert kv_alloc_err.group_begin_calls == 1
        assert kv_alloc_err.group_end_calls == 1
        assert kv_alloc_err.is_not_in_free_group is True
        assert {1, 2}.issubset(set(kv_alloc_err.free_pages.tolist()))
        assert 3 not in kv_alloc_err.free_pages.tolist()
        assert mamba_alloc_err.is_not_in_free_group is True
        assert {201, 202}.issubset(set(mamba_alloc_err.free_slots.tolist()))
        assert 203 not in mamba_alloc_err.free_slots.tolist()

        # 3. Re-entrancy guard: if an outer free group is ALREADY open, do NOT clobber or close it!
        kv_alloc_outer = env.FakePagedAllocator(page_size=64)
        kv_alloc_outer.free_group_begin()
        kv_alloc_outer.free_segment(FakeTensor(list(range(640, 704))), start_pos=0)  # page 10 queued
        cache_outer = env.UnifiedRadixCache(
            token_to_kv_pool_allocator=kv_alloc_outer, page_size=64
        )
        cache_outer.evict_leaves_plan = [(FakeTensor(list(range(704, 768))), None)]  # page 11
        cache_outer._evict_components(
            {env.ComponentType.FULL: 64}, {env.ComponentType.FULL: 0}
        )
        # Outer group must STILL be open and hold BOTH page 10 and page 11!
        assert kv_alloc_outer.group_begin_calls == 1
        assert kv_alloc_outer.group_end_calls == 0
        assert kv_alloc_outer.is_not_in_free_group is False
        kv_alloc_outer.free_group_end()
        assert {10, 11}.issubset(set(kv_alloc_outer.free_pages.tolist()))

        # 4. No-op eviction (already satisfied) skips opening/closing free groups
        kv_alloc_noop = env.FakePagedAllocator(page_size=64)
        cache_noop = env.UnifiedRadixCache(
            token_to_kv_pool_allocator=kv_alloc_noop, page_size=64
        )
        cache_noop._evict_components(
            {env.ComponentType.FULL: 0}, {env.ComponentType.FULL: 0}
        )
        assert kv_alloc_noop.group_begin_calls == 0
        assert kv_alloc_noop.group_end_calls == 0


def test_unified_radix_bug3_single_walk_parity_including_hybrid_mamba_ancestor_and_swa(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Bug #3: resolve_inserted_device_match & patched cache_unfinished_req match full match_prefix()
    bit-for-bit across Full+Mamba, hybrid missing-Mamba leaf -> ancestor fallback, all-tombstone -> root,
    stateful SWA+Mamba ordering, zero-len root, and non-Python tree_core fallback."""
    patches = _load_patches_module()
    monkeypatch.setenv("SGLANG_UNIFIED_RADIX_SINGLE_WALK", "1")
    monkeypatch.delenv("SGLANG_UNIFIED_RADIX_SYNCFREE_EVICT", raising=False)
    monkeypatch.delenv("SGLANG_PREFILL_DELAYER_FIX", raising=False)
    monkeypatch.delenv("SGLANG_MAMBA_CACHE_SKIP_REDUNDANT_MATCH", raising=False)

    with unified_radix_stub_environment() as env:
        assert patches.install_sglang_scheduler_patches() is True

        def _build_tree(include_swa: bool = False):
            kv_alloc = env.FakePagedAllocator(page_size=64)
            cache = env.UnifiedRadixCache(
                token_to_kv_pool_allocator=kv_alloc,
                mamba_allocator=env.MambaSlotAllocator(size=8),
                is_mamba_enabled=True,
                page_size=64,
            )
            comps = [
                cache.components[env.ComponentType.FULL],
                cache.components[env.ComponentType.MAMBA],
            ]
            if include_swa:
                comps.append(env.SWAComponent(cache, sliding_window_size=128))
            tc = env.StubUnifiedTreeCore(comps, page_size=64)
            cache.tree_core = tc
            # Build 4-level chain (each edge = 64 tokens):
            #   n1 (64 toks): Full=ok, Mamba=None (tombstone), SWA=ok (len=64)
            #   n2 (64 toks): Full=ok, Mamba=slot 11,          SWA=ok (len=128 >= 128)
            #   n3 (64 toks): Full=ok, Mamba=None (tombstone), SWA=ok (len=192)
            #   n4 (64 toks): Full=ok, Mamba=slot 12,          SWA=ok (len=256)
            t1, t2, t3, t4 = (
                list(range(0, 64)),
                list(range(64, 128)),
                list(range(128, 192)),
                list(range(192, 256)),
            )
            v1, v2, v3, v4 = (
                FakeTensor(list(range(1000, 1064))),
                FakeTensor(list(range(2000, 2064))),
                FakeTensor(list(range(3000, 3064))),
                FakeTensor(list(range(4000, 4064))),
            )
            n1 = tc.add_node(tc.root_node, t1, v1, mamba_value=None, swa_value=v1 if include_swa else None)
            n2 = tc.add_node(n1, t2, v2, mamba_value=FakeTensor([11]), swa_value=v2 if include_swa else None)
            n3 = tc.add_node(n2, t3, v3, mamba_value=None, swa_value=v3 if include_swa else None)
            n4 = tc.add_node(n3, t4, v4, mamba_value=FakeTensor([12]), swa_value=v4 if include_swa else None)
            return cache, tc, (n1, n2, n3, n4), (t1, t2, t3, t4), (v1, v2, v3, v4)

        # Differential check across 4 cases (both Full+Mamba and Full+Mamba+SWA!):
        #   - n4: leaf has Full + Mamba -> matches n4 (256 tokens)
        #   - n3: leaf has Full KV ONLY (NO Mamba!) -> MUST walk up to nearest valid Mamba ancestor n2 (128 tokens)!
        #   - n1: path has NO Mamba anywhere -> MUST fall back to root_node (0 tokens)!
        #   - root (node 0): zero-length key -> empty indices, root_node, no timestamp bump!
        for include_swa in (False, True):
            for case_idx, depth in enumerate([4, 3, 1, 0]):
                env.time_counter[0] = 100.0
                cache_ref, tc_ref, nodes_ref, toks, _ = _build_tree(include_swa=include_swa)
                key_tokens = sum(toks[:depth], [])
                target_id_ref = nodes_ref[depth - 1].id if depth > 0 else tc_ref.root_node.id
                ref_res = tc_ref.match_prefix(
                    env.MatchPrefixParams(key=env.RadixKey(key_tokens, None))
                )
                ref_times = [tc_ref.root_node.last_access_time] + [
                    n.last_access_time for n in nodes_ref
                ]
                ref_mamba_lru = list(tc_ref.components[1].lru_mru_events)
                ref_swa_lru = list(tc_ref.components[2].lru_mru_events) if include_swa else []

                # Run patched cache_unfinished_req on an identical tree
                env.time_counter[0] = 100.0
                cache_opt, tc_opt, nodes_opt, _, _ = _build_tree(include_swa=include_swa)
                target_id_opt = nodes_opt[depth - 1].id if depth > 0 else tc_opt.root_node.id
                cache_opt.insert_target_node_id = target_id_opt
                req = SimpleNamespace(
                    radix_key=env.RadixKey(key_tokens, None),
                    values=FakeTensor(list(range(len(key_tokens)))),
                )
                opt_indices, opt_last_node = cache_opt.cache_unfinished_req(req)
                opt_times = [tc_opt.root_node.last_access_time] + [
                    n.last_access_time for n in nodes_opt
                ]
                opt_mamba_lru = list(tc_opt.components[1].lru_mru_events)
                opt_swa_lru = list(tc_opt.components[2].lru_mru_events) if include_swa else []

                # ZERO tree_core.match_prefix() walks occurred during cache_unfinished_req!
                assert tc_opt.match_prefix_calls == 0
                assert opt_last_node == ref_res.last_device_node
                assert opt_indices.tolist() == ref_res.device_indices.tolist()
                assert opt_times == ref_times
                assert opt_mamba_lru == ref_mamba_lru
                assert opt_swa_lru == ref_swa_lru

                # Explicit semantic checks on the hybrid Mamba ancestor fallback case!
                if depth == 3:
                    assert opt_last_node == nodes_opt[1].id  # n2 (nearest valid Mamba ancestor!)
                    assert len(opt_indices) == 128
                elif depth == 1:
                    assert opt_last_node == tc_opt.root_node.id
                    assert len(opt_indices) == 0
                elif depth == 4:
                    assert opt_last_node == nodes_opt[3].id
                    assert len(opt_indices) == 256

        # Normal match_prefix() AFTER cache_unfinished_req is completely unaffected (disarmed in finally)
        cache_post, tc_post, nodes_post, toks, _ = _build_tree(include_swa=False)
        cache_post.insert_target_node_id = nodes_post[3].id
        req_post = SimpleNamespace(
            radix_key=env.RadixKey(sum(toks, []), None), values=FakeTensor(list(range(256)))
        )
        cache_post.cache_unfinished_req(req_post)
        assert tc_post.match_prefix_calls == 0
        post_res = cache_post.match_prefix(
            env.MatchPrefixParams(key=env.RadixKey(sum(toks, []), None), cow_mamba=True)
        )
        assert tc_post.match_prefix_calls == 1
        assert post_res.last_device_node == nodes_post[3].id

        # Non-Python tree_core (no node_by_id) cleanly falls back to orig match_prefix()
        class OpaqueTreeCore:
            def __init__(self):
                self.calls = 0

            def match_prefix(self, params: Any) -> Any:
                self.calls += 1
                return env.MatchResult(
                    device_indices=FakeTensor([42]),
                    last_device_node=99,
                    last_host_node=99,
                    best_match_node=99,
                )

        opaque_tc = OpaqueTreeCore()
        assert patches.resolve_inserted_device_match(opaque_tc, 99) is None
        cache_opaque = env.UnifiedRadixCache(
            token_to_kv_pool_allocator=env.FakePagedAllocator(page_size=64),
            tree_core=opaque_tc,
        )
        cache_opaque.insert_target_node_id = 99
        req_op = SimpleNamespace(radix_key=env.RadixKey([1, 2], None), values=FakeTensor([42]))
        idx_op, nid_op = cache_opaque.cache_unfinished_req(req_op)
        assert opaque_tc.calls == 1
        assert nid_op == 99 and idx_op.tolist() == [42]


def test_unified_radix_patches_idempotent_and_default_off(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Verify both new env gates default to off and install idempotently with a single banner."""
    patches = _load_patches_module()
    monkeypatch.delenv("SGLANG_PREFILL_DELAYER_FIX", raising=False)
    monkeypatch.delenv("SGLANG_MAMBA_CACHE_SKIP_REDUNDANT_MATCH", raising=False)
    monkeypatch.delenv("SGLANG_UNIFIED_RADIX_SYNCFREE_EVICT", raising=False)
    monkeypatch.delenv("SGLANG_UNIFIED_RADIX_SINGLE_WALK", raising=False)
    monkeypatch.delenv("SGLANG_MAMBA_FIX_BRANCHING_DOUBLE_MISS", raising=False)
    monkeypatch.delenv("SGLANG_EAGLE_SYNCFREE_H2D", raising=False)

    with unified_radix_stub_environment():
        # Default-off: does NOT patch anything when env vars are unset!
        assert patches.install_sglang_scheduler_patches() is False
        assert patches.get_installed_patches()["unified_radix_syncfree_evict"] is False
        assert patches.get_installed_patches()["unified_radix_single_walk"] is False

        monkeypatch.setenv("SGLANG_UNIFIED_RADIX_SYNCFREE_EVICT", "1")
        monkeypatch.setenv("SGLANG_UNIFIED_RADIX_SINGLE_WALK", "1")
        with caplog.at_level(logging.INFO):
            assert patches.install_sglang_scheduler_patches() is True
            assert patches.install_sglang_scheduler_patches() is True
        banners = [
            rec.message
            for rec in caplog.records
            if "[sglang_scheduler_patches] Installed:" in rec.message
        ]
        assert len(banners) == 1
        assert "unified_radix_syncfree_evict" in banners[0]
        assert "unified_radix_single_walk" in banners[0]
        assert patches.get_installed_patches() == {
            "prefill_delayer_fix": False,
            "mamba_cache_skip_redundant_match": False,
            "unified_radix_syncfree_evict": True,
            "unified_radix_single_walk": True,
            "mamba_fix_branching_double_miss": False,
            "mamba_syncfree_track_indices": False,
            "eagle_syncfree_h2d": False,
            "eagle_fast_draft_extend": False,
            "eagle_zeroalloc_sample": False,
            "gdn_syncfree_chunk_meta": False,
            "mamba_lazy_syncfree_track": False,
            "eagle_static_chain_fastpath": False,
            "pcg_gdn_slice_extend": False,
        }


# ---------------------------------------------------------------------------
# 8. PR #11 tests: mamba_branching_seqlen double-miss fix
# ---------------------------------------------------------------------------

PR11_PATCH_PATH = (
    REPO_ROOT / "docs" / "upstream_prs" / "v0_5_17" / "pr11_mamba_branching_double_miss.patch"
)


@contextmanager
def schedule_batch_mamba_stub_environment(
    *,
    mamba_cache_chunk_size: int = 64,
    mamba_track_interval: int = 256,
    lazy_extra_buffer: bool = False,
    ping_pong_size: int = 2,
    include_prepare_method: bool = True,
) -> Iterator[SimpleNamespace]:
    """Isolated pure-CPU sandbox faithfully reproducing SGLang 0.5.23's
    ``ScheduleBatch._mamba_radix_cache_v2_req_prepare_for_extend`` (lines 2554-2638).
    """
    from typing import NamedTuple

    class _Range(NamedTuple):
        start: int
        end: int

        @property
        def length(self) -> int:
            return self.end - self.start

    class _MambaRadixCacheV2TrackEntry(NamedTuple):
        track_mask: bool
        track_index: int
        track_seqlen: int

    class FakeServerArgs:
        def __init__(self) -> None:
            self.mamba_cache_chunk_size = mamba_cache_chunk_size
            self.mamba_track_interval = mamba_track_interval
            self._lazy = lazy_extra_buffer

        def enable_mamba_extra_buffer_lazy(self) -> bool:
            return self._lazy

    server_args = FakeServerArgs()

    class FakeReqToTokenPool:
        def __init__(self, pp_size: int = 2, lazy: bool = False) -> None:
            self.mamba_ping_pong_track_buffer_size = pp_size
            self.enable_mamba_extra_buffer_lazy = lazy

        def get_mamba_ping_pong_other_idx(self, idx: int) -> int:
            return 1 - idx if self.mamba_ping_pong_track_buffer_size == 2 else idx

        def get_mamba_ping_pong_keep_idx(self, req: Any) -> int:
            if self.enable_mamba_extra_buffer_lazy:
                return req.mamba_next_track_idx
            return self.get_mamba_ping_pong_other_idx(req.mamba_next_track_idx)

    class FakeScheduleBatch:
        def __init__(self, chunked_req: Any = None) -> None:
            self.req_to_token_pool = FakeReqToTokenPool(
                pp_size=ping_pong_size, lazy=lazy_extra_buffer
            )
            self.chunked_req = chunked_req

    def _mamba_radix_cache_v2_req_prepare_for_extend(
        self: FakeScheduleBatch, req: Any
    ) -> _MambaRadixCacheV2TrackEntry:
        sa = sb_mod.get_server_args()
        chunk_sz = sa.mamba_cache_chunk_size

        def _force_track_h(i: int) -> int:
            assert i % chunk_sz == 0
            return i + 1

        mask = req.extend_range.length >= chunk_sz
        track_index = req.mamba_ping_pong_track_buffer[req.mamba_next_track_idx].item()
        mamba_track_seqlen = -1
        if mask:
            mamba_track_seqlen = len(req.prefix_indices) + req.extend_range.length
            mamba_track_seqlen_aligned = (
                len(req.prefix_indices)
                + (req.extend_range.length // chunk_sz) * chunk_sz
            )
            mamba_track_fla_chunk_aligned = (
                len(req.prefix_indices)
                + (req.extend_range.length // chunk_sz) * chunk_sz
            )
            if mamba_track_fla_chunk_aligned != mamba_track_seqlen_aligned:
                mamba_track_seqlen = _force_track_h(mamba_track_seqlen_aligned)

            if not sa.enable_mamba_extra_buffer_lazy():
                req.mamba_next_track_idx = (
                    self.req_to_token_pool.get_mamba_ping_pong_other_idx(
                        req.mamba_next_track_idx
                    )
                )
            if req.mamba_branching_seqlen is not None:
                branching_seqlen_aligned_mask = (
                    req.mamba_branching_seqlen - len(req.prefix_indices)
                ) % chunk_sz == 0
                if (
                    req.mamba_branching_seqlen > len(req.prefix_indices)
                    and req.mamba_branching_seqlen < mamba_track_seqlen
                    and branching_seqlen_aligned_mask
                ):
                    mamba_track_seqlen = _force_track_h(req.mamba_branching_seqlen)
                    mamba_track_seqlen_aligned = req.mamba_branching_seqlen
            req.mamba_last_track_seqlen = mamba_track_seqlen_aligned

        return _MambaRadixCacheV2TrackEntry(
            track_mask=mask,
            track_index=track_index,
            track_seqlen=mamba_track_seqlen,
        )

    if include_prepare_method:
        FakeScheduleBatch._mamba_radix_cache_v2_req_prepare_for_extend = (
            _mamba_radix_cache_v2_req_prepare_for_extend
        )

    sglang_pkg = types.ModuleType("sglang")
    srt_pkg = types.ModuleType("sglang.srt")
    managers_pkg = types.ModuleType("sglang.srt.managers")
    sb_mod = types.ModuleType("sglang.srt.managers.schedule_batch")
    sb_mod.ScheduleBatch = FakeScheduleBatch
    sb_mod.get_server_args = lambda: server_args

    injected = {
        "sglang": sglang_pkg,
        "sglang.srt": srt_pkg,
        "sglang.srt.managers": managers_pkg,
        "sglang.srt.managers.schedule_batch": sb_mod,
    }
    saved = {k: sys.modules.get(k) for k in injected}
    try:
        sys.modules.update(injected)
        yield SimpleNamespace(
            sb_mod=sb_mod,
            ScheduleBatch=FakeScheduleBatch,
            Range=_Range,
            TrackEntry=_MambaRadixCacheV2TrackEntry,
            server_args=server_args,
        )
    finally:
        for k, prev in saved.items():
            if prev is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = prev


def _make_mamba_extend_req(
    *,
    prefix_len: int,
    extend_len: int,
    full_len: Optional[int] = None,
    branching_seqlen: Optional[int] = None,
    ping_pong_slots: Tuple[int, int] = (10, 11),
    next_track_idx: int = 0,
    range_cls: Any,
) -> Any:
    total = prefix_len + extend_len if full_len is None else full_len
    return SimpleNamespace(
        prefix_indices=FakeTensor(list(range(prefix_len))),
        extend_range=range_cls(prefix_len, prefix_len + extend_len),
        full_untruncated_fill_ids=list(range(total)),
        mamba_branching_seqlen=branching_seqlen,
        mamba_ping_pong_track_buffer=FakeTensor(list(ping_pong_slots)),
        mamba_next_track_idx=next_track_idx,
        mamba_last_track_seqlen=None,
    )


def test_pr11_turn_k_recompute_large_tail_short_decode_hits_on_turn_k_plus_1(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """End-to-end Turn k recompute (large tail + <256 decode) -> Turn k+1 full cache hit.

    Uses real snapshotted MambaRadixCache + SGLang 0.5.23's exact
    _mamba_radix_cache_v2_req_prepare_for_extend logic:
    - Turn k-1 caches 20,032 tokens (Mamba state at 20,032).
    - Turn k hits a mid-sequence BPE drift at token 1,024 (and also tested at
      19,456), rolling back Mamba to 0 with mamba_branching_seqlen = 1,024
      (or 19,456), recomputes to 20,200, then decodes 80 tokens (< 256, no
      decode track boundary crossed) and finishes.
    - Unpatched: Turn k commits only branching_seqlen -> Turn k+1 double-misses
      the entire tail (19,136 / 704 tokens).
    - Patched: Turn k commits end_aligned = 20,160 -> Turn k+1 hits 20,160!
    """

    def _run_two_turns(
        *, apply_patch: bool, drift_pos: int
    ) -> Tuple[int, int, int]:
        patches = _load_patches_module()
        monkeypatch.delenv("SGLANG_PREFILL_DELAYER_FIX", raising=False)
        monkeypatch.delenv("SGLANG_MAMBA_CACHE_SKIP_REDUNDANT_MATCH", raising=False)
        monkeypatch.delenv("SGLANG_UNIFIED_RADIX_SYNCFREE_EVICT", raising=False)
        monkeypatch.delenv("SGLANG_UNIFIED_RADIX_SINGLE_WALK", raising=False)
        monkeypatch.delenv("SGLANG_MAMBA_BRANCHING_MAX_TAIL", raising=False)
        if apply_patch:
            monkeypatch.setenv("SGLANG_MAMBA_FIX_BRANCHING_DOUBLE_MISS", "1")
        else:
            monkeypatch.delenv("SGLANG_MAMBA_FIX_BRANCHING_DOUBLE_MISS", raising=False)

        with sglang_stub_environment(mamba_cache_chunk_size=64) as env:
            # Mount ScheduleBatch inside the same sandbox alongside real MambaRadixCache.
            with schedule_batch_mamba_stub_environment(
                mamba_cache_chunk_size=64, mamba_track_interval=256
            ) as sb_env:
                if apply_patch:
                    assert patches.install_sglang_scheduler_patches() is True

                cache = _build_mamba_cache(env, page_size=64, enable_extra_buffer=True)
                # Resize req_to_token rows to hold >21K tokens for the 20K multi-turn test.
                cache.req_to_token_pool.req_to_token = FakeTensor(
                    [[0] * 21000 for _ in range(4)]
                )

                # Turn k-1: caches 20,032 tokens (exact multiple of 64).
                turn_prev_tokens = list(range(1000, 1000 + 20032))
                res_prev = cache.insert(
                    env.InsertParams(
                        key=env.RadixKey(turn_prev_tokens, None),
                        value=env.torch.tensor(list(range(20032))),
                        mamba_value=env.torch.tensor([1]),
                        prev_prefix_len=0,
                    )
                )
                assert res_prev.prefix_len == 0 and res_prev.mamba_exist is False

                # Turn k: shares prefix [0..drift_pos], diverges at drift_pos, total 20,200 tokens.
                turn_k_prompt = turn_prev_tokens[:drift_pos] + list(
                    range(500000, 500000 + (20200 - drift_pos))
                )
                match_k = cache.match_prefix(
                    env.MatchPrefixParams(key=env.RadixKey(turn_k_prompt, None))
                )
                # Edge split at drift_pos creates tombstone -> Mamba rolls back to 0!
                assert len(match_k.device_indices) == 0
                assert match_k.mamba_branching_seqlen == drift_pos

                # Prepare Turn k extend pass.
                batch = sb_env.ScheduleBatch()
                kv_row_k = list(range(100000, 100000 + 20200))
                cache.req_to_token_pool.req_to_token[0, slice(0, 20200)] = kv_row_k
                req_k = SimpleNamespace(
                    req_pool_idx=0,
                    extra_key=None,
                    cache_protected_len=0,
                    last_node=match_k.last_device_node,
                    prefix_indices=match_k.device_indices,
                    extend_range=sb_env.Range(0, 20200),
                    full_untruncated_fill_ids=turn_k_prompt,
                    mamba_branching_seqlen=match_k.mamba_branching_seqlen,
                    mamba_ping_pong_track_buffer=FakeTensor([20, 21]),
                    mamba_ping_pong_slot=FakeTensor([20]),
                    mamba_next_track_idx=0,
                    mamba_last_track_seqlen=None,
                    mamba_pool_idx=FakeTensor(5),
                    get_fill_ids=lambda: turn_k_prompt,
                )
                cache.inc_lock_ref(req_k.last_node)

                track_entry = batch._mamba_radix_cache_v2_req_prepare_for_extend(req_k)
                assert track_entry.track_mask is True
                turn_k_tracked = int(req_k.mamba_last_track_seqlen)

                # Post-prefill cache_unfinished_req commits turn_k_tracked and clears
                # mamba_last_track_seqlen = None (mirroring batch_result_processor.py:278).
                cache.cache_unfinished_req(req_k, chunked=False)
                assert req_k.mamba_last_track_seqlen is None

                # Turn k decodes 80 tokens (20,200 -> 20,280): crosses NO 256-token
                # boundary (20,224 would cross if 20200..20280, so pick 20,225..20,305
                # equivalent: decode doesn't hit boundary -> mamba_last_track_seqlen stays None).
                # On finish, cache_finished_req sees mamba_last_track_seqlen=None -> inserts nothing;
                # release lock on req_k.last_node.
                cache.dec_lock_ref(req_k.last_node)
                cache.sanity_check()

                # Turn k+1 arrives with Turn k's prompt + 80 decoded tokens + 128 tool tokens.
                turn_k1_prompt = (
                    turn_k_prompt
                    + list(range(700000, 700080))
                    + list(range(800000, 800128))
                )
                match_k1 = cache.match_prefix(
                    env.MatchPrefixParams(key=env.RadixKey(turn_k1_prompt, None))
                )
                return turn_k_tracked, len(match_k1.device_indices), track_entry.track_seqlen

    # Case A: Early drift at 1,024 (19,136-token tail)
    unp_track, unp_hit, unp_seq = _run_two_turns(apply_patch=False, drift_pos=1024)
    assert unp_track == 1024
    assert unp_seq == 1025  # _force_track_h(1024)
    assert unp_hit == 1024  # DOUBLE-MISS: 19,136 tokens lost!

    pat_track, pat_hit, pat_seq = _run_two_turns(apply_patch=True, drift_pos=1024)
    assert pat_track == 20160
    assert pat_seq == 20200  # Unaligned end-of-prefill -> extracts h at 20,160
    assert pat_hit == 20160  # ZERO DOUBLE-MISS: saves 19,136 tokens!

    # Case B: Late drift at 19,456 (704-token tail > 256)
    unp_track2, unp_hit2, _ = _run_two_turns(apply_patch=False, drift_pos=19456)
    assert unp_track2 == 19456 and unp_hit2 == 19456
    pat_track2, pat_hit2, _ = _run_two_turns(apply_patch=True, drift_pos=19456)
    assert pat_track2 == 20160 and pat_hit2 == 20160


def test_pr11_short_tail_sibling_branching_preserved_and_tiny_prefix_guarded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Short-tail sibling forks still cache the branch point; tiny prefix matches do not."""
    patches = _load_patches_module()
    monkeypatch.delenv("SGLANG_PREFILL_DELAYER_FIX", raising=False)
    monkeypatch.delenv("SGLANG_MAMBA_CACHE_SKIP_REDUNDANT_MATCH", raising=False)
    monkeypatch.delenv("SGLANG_UNIFIED_RADIX_SYNCFREE_EVICT", raising=False)
    monkeypatch.delenv("SGLANG_UNIFIED_RADIX_SINGLE_WALK", raising=False)
    monkeypatch.delenv("SGLANG_MAMBA_BRANCHING_MAX_TAIL", raising=False)
    monkeypatch.setenv("SGLANG_MAMBA_FIX_BRANCHING_DOUBLE_MISS", "1")

    with schedule_batch_mamba_stub_environment(
        mamba_cache_chunk_size=64, mamba_track_interval=256
    ) as env:
        assert patches.install_sglang_scheduler_patches() is True
        batch = env.ScheduleBatch()

        # 1. Classic sibling branching: 10K shared system prompt (9,984) + 192-tok query ->
        #    tail_tokens = 192 <= 256 and 192 <= 9,984 -> PRESERVES branching point 9,984!
        req_sibling = _make_mamba_extend_req(
            prefix_len=0,
            extend_len=10200,  # end_aligned = 10,176
            branching_seqlen=9984,
            range_cls=env.Range,
        )
        entry_sib = batch._mamba_radix_cache_v2_req_prepare_for_extend(req_sibling)
        assert entry_sib.track_mask is True
        assert entry_sib.track_seqlen == 9985  # _force_track_h(9984)
        assert req_sibling.mamba_last_track_seqlen == 9984

        # 2. Exact boundary: tail_tokens == 256 <= branch_gain (2,048) -> tracks 2,048!
        req_exact_bound = _make_mamba_extend_req(
            prefix_len=0,
            extend_len=2304,  # end_aligned = 2,304
            branching_seqlen=2048,
            range_cls=env.Range,
        )
        entry_bound = batch._mamba_radix_cache_v2_req_prepare_for_extend(req_exact_bound)
        assert entry_bound.track_seqlen == 2049
        assert req_exact_bound.mamba_last_track_seqlen == 2048

        # 3. Just over boundary: tail_tokens = 320 > 256 -> keeps end_aligned = 2,368!
        req_over = _make_mamba_extend_req(
            prefix_len=0,
            extend_len=2368,  # exact multiple of 64 -> fast last_recurrent_state path!
            branching_seqlen=2048,
            range_cls=env.Range,
        )
        entry_over = batch._mamba_radix_cache_v2_req_prepare_for_extend(req_over)
        assert entry_over.track_seqlen == 2368
        assert req_over.mamba_last_track_seqlen == 2368

        # 4. Tiny accidental prefix match: branching=64, end_aligned=320 ->
        #    tail_tokens = 256 > branch_gain (64) -> keeps end_aligned = 320!
        req_tiny = _make_mamba_extend_req(
            prefix_len=0,
            extend_len=330,  # end_aligned = 320
            branching_seqlen=64,
            range_cls=env.Range,
        )
        entry_tiny = batch._mamba_radix_cache_v2_req_prepare_for_extend(req_tiny)
        assert entry_tiny.track_seqlen == 330
        assert req_tiny.mamba_last_track_seqlen == 320

        # 5. Zero tail loss (branching == end_aligned with unaligned trailing tokens):
        #    prefix=0, extend=20010, end_aligned=19968, branching=19968 -> tracks 19968!
        req_zero_tail = _make_mamba_extend_req(
            prefix_len=0,
            extend_len=20010,
            branching_seqlen=19968,
            range_cls=env.Range,
        )
        entry_zero = batch._mamba_radix_cache_v2_req_prepare_for_extend(req_zero_tail)
        assert entry_zero.track_seqlen == 19969
        assert req_zero_tail.mamba_last_track_seqlen == 19968


def test_pr11_chunked_prefill_intermediate_vs_final_chunk(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Intermediate chunked-prefill chunks track branching for free; final chunk guards tail."""
    patches = _load_patches_module()
    monkeypatch.delenv("SGLANG_PREFILL_DELAYER_FIX", raising=False)
    monkeypatch.delenv("SGLANG_MAMBA_CACHE_SKIP_REDUNDANT_MATCH", raising=False)
    monkeypatch.delenv("SGLANG_UNIFIED_RADIX_SYNCFREE_EVICT", raising=False)
    monkeypatch.delenv("SGLANG_UNIFIED_RADIX_SINGLE_WALK", raising=False)
    monkeypatch.delenv("SGLANG_MAMBA_BRANCHING_MAX_TAIL", raising=False)
    monkeypatch.setenv("SGLANG_MAMBA_FIX_BRANCHING_DOUBLE_MISS", "1")

    with schedule_batch_mamba_stub_environment(
        mamba_cache_chunk_size=64, mamba_track_interval=256
    ) as env:
        assert patches.install_sglang_scheduler_patches() is True

        # Scenario A: branching=2,048 inside intermediate Chunk 1 of a 20,200-token prompt.
        # Chunk 1 (0..8192): intermediate -> tracks 2,048 for siblings!
        req_c1 = _make_mamba_extend_req(
            prefix_len=0,
            extend_len=8192,
            full_len=20200,
            branching_seqlen=2048,
            range_cls=env.Range,
        )
        batch_c1 = env.ScheduleBatch(chunked_req=req_c1)
        e1 = batch_c1._mamba_radix_cache_v2_req_prepare_for_extend(req_c1)
        assert e1.track_seqlen == 2049
        assert req_c1.mamba_last_track_seqlen == 2048

        # Even if batch.chunked_req is None, extend_range.end < len(full_untruncated_fill_ids)
        # still detects intermediate chunk cleanly.
        req_c1_alt = _make_mamba_extend_req(
            prefix_len=0,
            extend_len=8192,
            full_len=20200,
            branching_seqlen=2048,
            range_cls=env.Range,
        )
        batch_no_ref = env.ScheduleBatch(chunked_req=None)
        e1_alt = batch_no_ref._mamba_radix_cache_v2_req_prepare_for_extend(req_c1_alt)
        assert e1_alt.track_seqlen == 2049
        assert req_c1_alt.mamba_last_track_seqlen == 2048

        # Final Chunk 3 (16384..20200): branching=2,048 <= prefix_len -> tracks 20,160!
        req_c3 = _make_mamba_extend_req(
            prefix_len=16384,
            extend_len=20200 - 16384,
            full_len=20200,
            branching_seqlen=2048,
            range_cls=env.Range,
        )
        batch_c3 = env.ScheduleBatch(chunked_req=None)
        e3 = batch_c3._mamba_radix_cache_v2_req_prepare_for_extend(req_c3)
        assert e3.track_seqlen == 20200
        assert req_c3.mamba_last_track_seqlen == 20160

        # Scenario B: branching=17,024 falls in FINAL Chunk 3 (16384..20200) ->
        # tail = 20,160 - 17,024 = 3,136 > 256 -> keeps end_aligned = 20,160!
        req_final_branch = _make_mamba_extend_req(
            prefix_len=16384,
            extend_len=20200 - 16384,
            full_len=20200,
            branching_seqlen=17024,
            range_cls=env.Range,
        )
        e_final = batch_c3._mamba_radix_cache_v2_req_prepare_for_extend(req_final_branch)
        assert e_final.track_seqlen == 20200
        assert req_final_branch.mamba_last_track_seqlen == 20160


@pytest.mark.parametrize("lazy_extra_buffer", [False, True])
def test_pr11_ping_pong_invariants_tp4_determinism_and_max_tail_override(
    monkeypatch: pytest.MonkeyPatch,
    lazy_extra_buffer: bool,
) -> None:
    """Verify eager/lazy ping-pong slot invariance, exception restoration, TP=4 determinism,
    and SGLANG_MAMBA_BRANCHING_MAX_TAIL=0 override."""
    patches = _load_patches_module()
    monkeypatch.delenv("SGLANG_PREFILL_DELAYER_FIX", raising=False)
    monkeypatch.delenv("SGLANG_MAMBA_CACHE_SKIP_REDUNDANT_MATCH", raising=False)
    monkeypatch.delenv("SGLANG_UNIFIED_RADIX_SYNCFREE_EVICT", raising=False)
    monkeypatch.delenv("SGLANG_UNIFIED_RADIX_SINGLE_WALK", raising=False)
    monkeypatch.delenv("SGLANG_MAMBA_BRANCHING_MAX_TAIL", raising=False)
    monkeypatch.setenv("SGLANG_MAMBA_FIX_BRANCHING_DOUBLE_MISS", "1")

    with schedule_batch_mamba_stub_environment(
        mamba_cache_chunk_size=64,
        mamba_track_interval=256,
        lazy_extra_buffer=lazy_extra_buffer,
    ) as env:
        assert patches.install_sglang_scheduler_patches() is True

        # TP=4 determinism: 4 independent ranks produce 100% identical outputs & slot transitions!
        cases = [
            dict(prefix_len=0, extend_len=20200, branching_seqlen=1024),
            dict(prefix_len=0, extend_len=10200, branching_seqlen=9984),
            dict(prefix_len=0, extend_len=4096, branching_seqlen=512),
            dict(prefix_len=0, extend_len=32, branching_seqlen=None),  # mask=False
        ]
        for case in cases:
            rank_outputs = []
            for _rank in range(4):
                batch = env.ScheduleBatch()
                slots = (30, -1) if lazy_extra_buffer else (30, 31)
                req = _make_mamba_extend_req(
                    ping_pong_slots=slots,
                    next_track_idx=0,
                    range_cls=env.Range,
                    **case,
                )
                entry = batch._mamba_radix_cache_v2_req_prepare_for_extend(req)
                # Original req.mamba_branching_seqlen MUST never be mutated!
                assert req.mamba_branching_seqlen == case["branching_seqlen"]
                # Ping-pong index transition invariant:
                if entry.track_mask:
                    expected_next = 0 if lazy_extra_buffer else 1
                    assert req.mamba_next_track_idx == expected_next
                    assert batch.req_to_token_pool.get_mamba_ping_pong_keep_idx(req) == 0
                    assert entry.track_index == 30
                else:
                    assert req.mamba_next_track_idx == 0
                    assert req.mamba_last_track_seqlen is None
                rank_outputs.append(
                    (
                        entry.track_mask,
                        entry.track_index,
                        entry.track_seqlen,
                        req.mamba_last_track_seqlen,
                        req.mamba_next_track_idx,
                    )
                )
            assert len(set(rank_outputs)) == 1

    # Verify SGLANG_MAMBA_BRANCHING_MAX_TAIL=0 forces end-of-prefill on final chunk
    # even for short 192-tok tails, while still allowing intermediate chunks.
    patches_strict = _load_patches_module()
    monkeypatch.setenv("SGLANG_MAMBA_FIX_BRANCHING_DOUBLE_MISS", "1")
    monkeypatch.setenv("SGLANG_MAMBA_BRANCHING_MAX_TAIL", "0")
    with schedule_batch_mamba_stub_environment(
        mamba_cache_chunk_size=64,
        mamba_track_interval=256,
        lazy_extra_buffer=lazy_extra_buffer,
    ) as env:
        assert patches_strict.install_sglang_scheduler_patches() is True
        batch = env.ScheduleBatch()
        req_short_tail = _make_mamba_extend_req(
            prefix_len=0,
            extend_len=10200,  # end_aligned=10,176, tail=192 > 0
            branching_seqlen=9984,
            range_cls=env.Range,
        )
        entry = batch._mamba_radix_cache_v2_req_prepare_for_extend(req_short_tail)
        assert entry.track_seqlen == 10200
        assert req_short_tail.mamba_last_track_seqlen == 10176
        assert req_short_tail.mamba_branching_seqlen == 9984

        # Intermediate chunk still tracks branching=2,048 under MAX_TAIL=0!
        req_mid = _make_mamba_extend_req(
            prefix_len=0,
            extend_len=8192,
            full_len=20200,
            branching_seqlen=2048,
            range_cls=env.Range,
        )
        batch_mid = env.ScheduleBatch(chunked_req=req_mid)
        e_mid = batch_mid._mamba_radix_cache_v2_req_prepare_for_extend(req_mid)
        assert e_mid.track_seqlen == 2049
        assert req_mid.mamba_last_track_seqlen == 2048


def test_pr11_opt_in_idempotent_banner_fallback_and_patch_file(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Verify PR #11 default-off, idempotent single banner, zero-error fallback, and patch file."""
    patches = _load_patches_module()
    monkeypatch.delenv("SGLANG_PREFILL_DELAYER_FIX", raising=False)
    monkeypatch.delenv("SGLANG_MAMBA_CACHE_SKIP_REDUNDANT_MATCH", raising=False)
    monkeypatch.delenv("SGLANG_UNIFIED_RADIX_SYNCFREE_EVICT", raising=False)
    monkeypatch.delenv("SGLANG_UNIFIED_RADIX_SINGLE_WALK", raising=False)
    monkeypatch.delenv("SGLANG_MAMBA_FIX_BRANCHING_DOUBLE_MISS", raising=False)
    monkeypatch.delenv("SGLANG_MAMBA_BRANCHING_MAX_TAIL", raising=False)
    monkeypatch.delenv("SGLANG_EAGLE_SYNCFREE_H2D", raising=False)

    # 1. Default-off even when ScheduleBatch is importable.
    with schedule_batch_mamba_stub_environment():
        assert patches.install_sglang_scheduler_patches() is False
        assert patches.get_installed_patches()["mamba_fix_branching_double_miss"] is False

    # 2. Zero-error fallback when ScheduleBatch lacks _mamba_radix_cache_v2_req_prepare_for_extend.
    monkeypatch.setenv("SGLANG_MAMBA_FIX_BRANCHING_DOUBLE_MISS", "1")
    with schedule_batch_mamba_stub_environment(include_prepare_method=False):
        assert patches.install_sglang_scheduler_patches() is False
        assert patches.get_installed_patches()["mamba_fix_branching_double_miss"] is False

    # 3. Idempotent double install emits exactly one visible banner.
    with schedule_batch_mamba_stub_environment():
        with caplog.at_level(logging.INFO):
            assert patches.install_sglang_scheduler_patches() is True
            assert patches.install_sglang_scheduler_patches() is True
        banners = [
            rec.message
            for rec in caplog.records
            if "[sglang_scheduler_patches] Installed:" in rec.message
        ]
        assert len(banners) == 1
        assert "mamba_fix_branching_double_miss" in banners[0]
        assert patches.get_installed_patches() == {
            "prefill_delayer_fix": False,
            "mamba_cache_skip_redundant_match": False,
            "unified_radix_syncfree_evict": False,
            "unified_radix_single_walk": False,
            "mamba_fix_branching_double_miss": True,
            "mamba_syncfree_track_indices": False,
            "eagle_syncfree_h2d": False,
            "eagle_fast_draft_extend": False,
            "eagle_zeroalloc_sample": False,
            "gdn_syncfree_chunk_meta": False,
            "mamba_lazy_syncfree_track": False,
            "eagle_static_chain_fastpath": False,
            "pcg_gdn_slice_extend": False,
        }

    # 4. Verify upstream PR #11 unified diff patch file exists and has clean metadata.
    assert PR11_PATCH_PATH.exists(), f"Missing patch {PR11_PATCH_PATH}"
    patch_text = PR11_PATCH_PATH.read_text()
    assert "PR #11" in patch_text
    assert "TP Determinism Invariant" in patch_text
    assert "a/python/sglang/srt/managers/schedule_batch.py" in patch_text
    assert "is_intermediate_chunk" in patch_text
    assert "mamba_track_interval" in patch_text




def test_eagle_topk_one_checks_paged_row_width_before_allocation(monkeypatch):
    from test_eagle_syncfree_h2d import _make_eagle_batch, sglang_pr13_stub_env

    patches = _load_patches_module()
    with sglang_pr13_stub_env(alloc_reserve=8, eagle_topk=1) as env:
        assert patches.install_eagle_syncfree_h2d()
        batch = _make_eagle_batch(env.torch, reqs_spec=[(128, 125)], page_size=64, row_width=128)
        monkeypatch.setattr(env.eagle_mod, "alloc_for_spec_decode",
                            lambda *a, **kw: pytest.fail("over-width KV allocation"))
        with pytest.raises(AssertionError, match=r"over-allocation \(192\).*row width \(128\)"):
            env.eagle_mod.eagle_prepare_for_decode(batch)
        assert batch.reqs[0].kv.kv_allocated_len == 128
        assert batch.reqs[0].decode_batch_idx == 0
