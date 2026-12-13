"""Offline unit tests for:
1. GDN short-extend v3 capacity bucket mapping, padding invariants, and P0 _save_conv / track_conv_indices safety.
2. NUMA-aware CPU pinning in scripts/run_slot1_sglang_tb21_x2.py (compute_slot_cpus / compute_harbor_driver_cpus).
3. Steady-state telemetry window computation (compute_steady_state_summary / load_timeseries_jsonl).
"""

from __future__ import annotations

import importlib.util
import json
import sys
import types
from pathlib import Path

import pytest

from scripts import run_slot1_sglang_tb21_x2 as runner


REPO_ROOT = Path(__file__).resolve().parents[1]
GDN_V3_PATH = REPO_ROOT / "sparseattn" / "decode" / "gdn_short_extend_v3.py"


class _FakeBoolResult:
    def __init__(self, vals: list[bool]):
        self._vals = list(vals)

    def __and__(self, other: "_FakeBoolResult") -> "_FakeBoolResult":
        return _FakeBoolResult([a and b for a, b in zip(self._vals, other._vals)])

    def all(self) -> "_FakeBoolResult":
        return _FakeBoolResult([all(self._vals)])

    def item(self) -> bool:
        return bool(self._vals[0]) if self._vals else True


class _FakeTensor:
    """Minimal tensor stub supporting the attributes used by gdn_short_extend_v3._replay."""

    def __init__(
        self,
        *,
        shape: tuple[int, ...],
        dtype: str = "bf16",
        ptr: int = 0x1000,
        values: list[int] | None = None,
        is_cuda: bool = False,
        version: int = 0,
    ):
        self.shape = tuple(shape)
        self.dtype = dtype
        self._ptr = int(ptr)
        self._values = list(values) if values is not None else None
        self.is_cuda = bool(is_cuda)
        self._version = int(version)

    def numel(self) -> int:
        if self._values is not None:
            return len(self._values)
        n = 1
        for d in self.shape:
            n *= d
        return n

    def data_ptr(self) -> int:
        return self._ptr

    def stride(self) -> tuple[int, ...]:
        if len(self.shape) == 2:
            return (self.shape[1], 1)
        if len(self.shape) == 1:
            return (1,)
        return tuple(1 for _ in self.shape)

    def __ge__(self, other: int) -> _FakeBoolResult:
        assert self._values is not None
        return _FakeBoolResult([v >= other for v in self._values])

    def __gt__(self, other: int) -> _FakeBoolResult:
        assert self._values is not None
        return _FakeBoolResult([v > other for v in self._values])

    def __lt__(self, other: int) -> _FakeBoolResult:
        assert self._values is not None
        return _FakeBoolResult([v < other for v in self._values])

    def __getitem__(self, item):
        if isinstance(item, tuple) and len(item) == 2 and isinstance(item[1], slice):
            stop = item[1].stop if item[1].stop is not None else self.shape[1]
            start = item[1].start or 0
            return _FakeTensor(
                shape=(self.shape[0], max(0, stop - start)),
                dtype=self.dtype,
                ptr=self._ptr,
                is_cuda=self.is_cuda,
            )
        return self

    def clone(self) -> "_FakeTensor":
        return _FakeTensor(
            shape=self.shape,
            dtype=self.dtype,
            ptr=self._ptr + 1,
            values=self._values,
            is_cuda=self.is_cuda,
            version=self._version,
        )


def _load_gdn_v3_module():
    """Import gdn_short_extend_v3.py without requiring GPU/torch/triton installed."""
    saved = {k: sys.modules.get(k) for k in ("torch", "triton", "triton.language")}
    stubbed = False
    try:
        if "torch" not in sys.modules:
            try:
                import torch  # noqa: F401
            except ImportError:
                stubbed = True
                fake_torch = types.ModuleType("torch")
                fake_torch.Tensor = _FakeTensor
                fake_torch.cuda = types.SimpleNamespace(CUDAGraph=object)
                fake_torch.inference_mode = lambda: (lambda fn: fn)
                sys.modules["torch"] = fake_torch

        if "triton" not in sys.modules:
            try:
                import triton  # noqa: F401
            except ImportError:
                stubbed = True

                class _FakeKernel:
                    def __init__(self, fn):
                        self.fn = fn
                        self.calls = []

                    def __getitem__(self, grid):
                        def _launch(*args, **kwargs):
                            self.calls.append((grid, args, kwargs))
                            return None

                        return _launch

                fake_tl = types.ModuleType("triton.language")
                fake_tl.constexpr = int
                fake_triton = types.ModuleType("triton")
                fake_triton.jit = lambda fn: _FakeKernel(fn)
                fake_triton.cdiv = lambda a, b: (a + b - 1) // b
                fake_triton.next_power_of_2 = lambda n: 1 << (max(1, int(n)) - 1).bit_length()
                fake_triton.language = fake_tl
                sys.modules["triton"] = fake_triton
                sys.modules["triton.language"] = fake_tl

        spec = importlib.util.spec_from_file_location("_test_gdn_short_extend_v3", GDN_V3_PATH)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    finally:
        if stubbed:
            for k, prev in saved.items():
                if prev is None:
                    sys.modules.pop(k, None)
                else:
                    sys.modules[k] = prev


# ---------------------------------------------------------------------------
# 1. GDN short-extend v3 capacity mapping, padding invariants, & P0 safety
# ---------------------------------------------------------------------------


def test_gdn_v3_capacity_maps_all_lengths_1_to_2048_to_captured_buckets():
    mod = _load_gdn_v3_module()
    mod.reset_replay_stats()

    expected_caps = (16, 32, 64, 128, 192, 256, 512, 1024, 2048)
    assert mod.CAPTURED_CAPACITIES == expected_caps
    cap_set = set(expected_caps)

    for length in range(1, 2049):
        cap = mod._capacity(length)
        assert cap in cap_set, f"length={length} returned uncaptured capacity {cap}"
        assert cap >= length
        assert mod._chunk_o_block_size(length) == mod._chunk_o_block_size(cap)
        assert (length + 63) // 64 <= (cap + 63) // 64 <= 32

    # Spot-check the exact intermediate ranges that previously missed captured buckets.
    assert mod.select_capacity(1) == 16
    assert mod.select_capacity(17) == 32
    assert mod.select_capacity(33) == 64
    assert mod.select_capacity(256) == 256
    assert mod.select_capacity(257) == 512
    assert mod.select_capacity(320) == 512
    assert mod.select_capacity(380) == 512
    assert mod.select_capacity(448) == 512
    assert mod.select_capacity(513) == 1024
    assert mod.select_capacity(700) == 1024
    assert mod.select_capacity(960) == 1024
    assert mod.select_capacity(1025) == 2048
    assert mod.select_capacity(1200) == 2048
    assert mod.select_capacity(1984) == 2048
    assert mod.select_capacity(2048) == 2048

    stats = mod.get_replay_stats()
    assert stats["capacity_lookups"] == 2048
    assert stats["bucket_hits"] == 2048
    assert stats["misses_len"] == 0
    assert stats["bucket_hit_rate"] == 1.0

    # Above max captured bucket falls through cleanly and counts as a length miss.
    assert mod._capacity(2049) == 2112
    stats_after = mod.get_replay_stats()
    assert stats_after["misses_len"] == 1
    assert stats_after["capacity_lookups"] == 2049


def test_gdn_v3_verify_capacity_invariants_rejects_invalid_tables():
    mod = _load_gdn_v3_module()
    mod.verify_capacity_invariants(mod.CAPTURED_CAPACITIES)

    with pytest.raises(ValueError):
        mod.verify_capacity_invariants(())
    with pytest.raises(ValueError):
        mod.verify_capacity_invariants((16, 64, 128))  # missing 32 breaks chunk_fwd_o BT=32
    with pytest.raises(ValueError):
        mod.verify_capacity_invariants((32, 64, 128))  # missing 16 breaks chunk_fwd_o BT=16
    with pytest.raises(ValueError):
        mod.verify_capacity_invariants((16, 32, 64, 64, 128))  # non-strictly increasing
    with pytest.raises(ValueError):
        mod.verify_capacity_invariants((16, 32, 64, 100, 128))  # >64 not multiple of 64


def _build_replay_fixtures(
    mod,
    *,
    cap_len: int = 512,
    conv_width: int = 3,
    track: bool = False,
    track_conv_indices: list[int] | None = None,
    track_is_cuda: bool = False,
    prefix_len: int = 0,
    in_slot: int = 0,
    num_state_checkpoints: int = 0,
    state_checkpoint_cu_starts=None,
):
    conv = _FakeTensor(shape=(8, 64, conv_width), dtype="bf16", ptr=0x2000)
    ssm = _FakeTensor(shape=(8, 4, 16, 16), dtype="fp32", ptr=0x3000)

    class _MockGraph:
        def __init__(self):
            self.replay_calls = 0

        def replay(self):
            self.replay_calls += 1

    graph = _MockGraph()
    io = mod._Inputs(
        qkv=_FakeTensor(shape=(cap_len, 64), dtype="bf16"),
        a=_FakeTensor(shape=(cap_len, 4), dtype="bf16"),
        b=_FakeTensor(shape=(cap_len, 4), dtype="bf16"),
        query_start_loc=_FakeTensor(shape=(2,), dtype="i32"),
        slot=_FakeTensor(shape=(1,), dtype="i32"),
        prefix=_FakeTensor(shape=(1,), dtype="i32"),
        meta=_FakeTensor(shape=(8 + conv_width,), dtype="i32"),
        schedules=(),
        output=_FakeTensor(shape=(1, cap_len), dtype="bf16"),
    )
    cap = mod._Replay(inputs=io, graph=graph, state_ptrs=(conv.data_ptr(), ssm.data_ptr()))

    md = types.SimpleNamespace(
        has_mamba_track_mask=track,
        mamba_cache_indices=_FakeTensor(shape=(1,), dtype="i32", values=[in_slot]),
        query_start_loc=_FakeTensor(shape=(2,), dtype="i32", values=[0, cap_len]),
        track_ssm_h_src=_FakeTensor(shape=(1,), dtype="i32", values=[0]) if track else _FakeTensor(shape=(0,), dtype="i32", values=[]),
        track_ssm_h_dst=_FakeTensor(shape=(1,), dtype="i32", values=[1]) if track else _FakeTensor(shape=(0,), dtype="i32", values=[]),
        track_ssm_final_src=_FakeTensor(shape=(0,), dtype="i32", values=[]),
        track_ssm_final_dst=_FakeTensor(shape=(0,), dtype="i32", values=[]),
        track_conv_indices=_FakeTensor(
            shape=(len(track_conv_indices or []),),
            dtype="i32",
            values=list(track_conv_indices or []),
            is_cuda=track_is_cuda,
        ),
        conv_states_mask_indices=_FakeTensor(shape=(1,), dtype="i32", values=[1]) if track else _FakeTensor(shape=(0,), dtype="i32", values=[]),
        num_state_checkpoints=num_state_checkpoints,
        state_checkpoint_cu_starts=state_checkpoint_cu_starts,
    )
    state = types.SimpleNamespace(conv=[conv], temporal=ssm)
    backend = types.SimpleNamespace(
        forward_metadata=md,
        req_to_token_pool=types.SimpleNamespace(mamba2_layer_cache=lambda _lid: state),
    )
    layer = types.SimpleNamespace(layer_id=0)
    batch = types.SimpleNamespace(
        extend_prefix_lens=_FakeTensor(shape=(1,), dtype="i32", values=[prefix_len]),
        extend_prefix_lens_cpu=[prefix_len],
    )
    return cap, backend, layer, batch, graph


def test_gdn_v3_replay_tracks_exact_padded_multi_chunk_and_cap_overflow():
    mod = _load_gdn_v3_module()
    mod.reset_replay_stats()

    stage_calls = []

    class _SpyStage:
        def __getitem__(self, grid):
            def _launch(*args, **kwargs):
                stage_calls.append((grid, args, kwargs))

            return _launch

    mod._stage = _SpyStage()
    cap, backend, layer, batch, graph = _build_replay_fixtures(mod, cap_len=512, track=False)

    # 1. Exact fit: 512 -> cap 512
    mq = _FakeTensor(shape=(512, 64), dtype="bf16")
    a = _FakeTensor(shape=(512, 4), dtype="bf16")
    b = _FakeTensor(shape=(512, 4), dtype="bf16")
    out = mod._replay(cap, backend, layer, batch, mq, a, b, 512)
    assert out is not None and out.shape == (1, 512)

    # 2. Same-chunk padded fit: 490 (8 chunks) -> cap 512 (8 chunks)
    out = mod._replay(cap, backend, layer, batch, mq, a, b, 490)
    assert out is not None and out.shape == (1, 490)

    # 3. Multi-chunk padded fit: 380 (6 chunks) -> cap 512 (8 chunks)
    out = mod._replay(cap, backend, layer, batch, mq, a, b, 380)
    assert out is not None and out.shape == (1, 380)

    # 4. Overflow length > cap_len must refuse replay and count misses_cap
    out_overflow = mod._replay(cap, backend, layer, batch, mq, a, b, 513)
    assert out_overflow is None

    assert graph.replay_calls == 3
    assert len(stage_calls) == 3
    stats = mod.get_replay_stats()
    assert stats["hits"] == 3
    assert stats["padded_hits"] == 2
    assert stats["multi_chunk_padded_hits"] == 1
    assert stats["misses_cap"] == 1


def test_gdn_v3_save_conv_prior_taps_and_save_ssm_dtype_and_checkpoint_guards():
    src = GDN_V3_PATH.read_text(encoding="utf-8")
    # Fix 1: _save_conv reads prior conv[in_slot, :, W + t] when t < 0 and prefix > 0.
    assert "in_slot = tl.load(meta)" in src
    assert "prefix = tl.load(meta + 1)" in src
    assert "length = tl.load(meta + 3) - tl.load(meta + 2)" in src
    assert "prior_pos = W + t" in src
    assert "conv + (in_slot.to(tl.int64) * D + d) * W + prior_pos.to(tl.int64)" in src
    assert "val = tl.where(t < 0, prior_val, qkv_val)" in src
    # Fix 3: _save_ssm casts to ssm.dtype.element_ty (not hardcoded tl.float32).
    assert "ssm_ty = ssm.dtype.element_ty" in src
    assert ".to(tl.float32)" not in src

    # Behavioral check of _save_conv prior tap alignment: prefix=511 crossing a 512-token
    # boundary at extend token 0 with W=3 (d_conv=4) uses track_conv_indices=[-2, -1, 0].
    # Prior conv_state[in_slot] holds [tok_508, tok_509, tok_510] at positions [0, 1, 2].
    prior_conv = [508, 509, 510]
    ext_qkv = [511, 512, 513]
    W = 3
    saved = [prior_conv[W + t] if t < 0 else ext_qkv[t] for t in (-2, -1, 0)]
    assert saved == [509, 510, 511]

    mod = _load_gdn_v3_module()
    mod.reset_replay_stats()

    stage_calls = []

    class _SpyStage:
        def __getitem__(self, grid):
            def _launch(*args, **kwargs):
                stage_calls.append(grid)

            return _launch

    mod._stage = _SpyStage()
    mq = _FakeTensor(shape=(128, 64), dtype="bf16")
    a = _FakeTensor(shape=(128, 4), dtype="bf16")
    b = _FakeTensor(shape=(128, 4), dtype="bf16")

    # 1. Valid in-bounds track_conv_indices [61, 62, 63] for length=80 -> replays safely.
    cap, backend, layer, batch, graph = _build_replay_fixtures(
        mod, cap_len=128, conv_width=3, track=True, track_conv_indices=[61, 62, 63], track_is_cuda=True
    )
    out = mod._replay(cap, backend, layer, batch, mq, a, b, 80)
    assert out is not None and out.shape == (1, 80)
    assert graph.replay_calls == 1

    # Cache invalidates when length shrinks so index 63 becomes OOB (== length).
    assert mod._replay(cap, backend, layer, batch, mq, a, b, 63) is None
    assert graph.replay_calls == 1

    # 2. Prefix-cached continuation (prefix=511 > 0, valid in_slot=2) with negative taps [-2, -1, 0]
    #    within [-W, -1] -> replays safely so _save_conv copies conv[in_slot, :, W + t].
    cap_pref, be_pref, layer_pref, batch_pref, graph_pref = _build_replay_fixtures(
        mod,
        cap_len=128,
        conv_width=3,
        track=True,
        track_conv_indices=[-2, -1, 0],
        track_is_cuda=True,
        prefix_len=511,
        in_slot=2,
    )
    out_pref = mod._replay(cap_pref, be_pref, layer_pref, batch_pref, mq, a, b, 16)
    assert out_pref is not None and out_pref.shape == (1, 16)
    assert graph_pref.replay_calls == 1

    # 3. Negative track_conv_indices when has_initial_state is False (prefix=0) -> eager fallback.
    cap_nopref, be_nopref, layer_nopref, batch_nopref, graph_nopref = _build_replay_fixtures(
        mod, cap_len=128, conv_width=3, track=True, track_conv_indices=[-1, 0, 1], track_is_cuda=True, prefix_len=0, in_slot=2
    )
    assert mod._replay(cap_nopref, be_nopref, layer_nopref, batch_nopref, mq, a, b, 16) is None
    assert graph_nopref.replay_calls == 0

    # 4. Negative track_conv_indices when in_slot is unavailable (-1) -> eager fallback.
    cap_badslot, be_badslot, layer_badslot, batch_badslot, graph_badslot = _build_replay_fixtures(
        mod, cap_len=128, conv_width=3, track=True, track_conv_indices=[-1, 0, 1], track_is_cuda=True, prefix_len=511, in_slot=-1
    )
    assert mod._replay(cap_badslot, be_badslot, layer_badslot, batch_badslot, mq, a, b, 16) is None
    assert graph_badslot.replay_calls == 0

    # 5. Negative track_conv_indices below -W (e.g. -4 for W=3) -> eager fallback.
    cap_low, be_low, layer_low, batch_low, graph_low = _build_replay_fixtures(
        mod, cap_len=128, conv_width=3, track=True, track_conv_indices=[-4, -3, -2], track_is_cuda=False, prefix_len=511, in_slot=2
    )
    assert mod._replay(cap_low, be_low, layer_low, batch_low, mq, a, b, 16) is None
    assert graph_low.replay_calls == 0

    # 6. Out-of-range track_conv_indices >= length ([78, 79, 80] for length=80) -> eager fallback.
    cap_hi, be_hi, layer_hi, batch_hi, graph_hi = _build_replay_fixtures(
        mod, cap_len=128, conv_width=3, track=True, track_conv_indices=[78, 79, 80], track_is_cuda=False
    )
    assert mod._replay(cap_hi, be_hi, layer_hi, batch_hi, mq, a, b, 80) is None
    assert graph_hi.replay_calls == 0

    # 7. Fix 2: num_state_checkpoints > 0 or state_checkpoint_cu_starts is not None -> eager fallback.
    cap_ckpt1, be_ckpt1, layer_ckpt1, batch_ckpt1, graph_ckpt1 = _build_replay_fixtures(
        mod, cap_len=128, conv_width=3, track=False, num_state_checkpoints=2
    )
    assert mod._replay(cap_ckpt1, be_ckpt1, layer_ckpt1, batch_ckpt1, mq, a, b, 64) is None
    assert graph_ckpt1.replay_calls == 0

    cap_ckpt2, be_ckpt2, layer_ckpt2, batch_ckpt2, graph_ckpt2 = _build_replay_fixtures(
        mod,
        cap_len=128,
        conv_width=3,
        track=False,
        num_state_checkpoints=0,
        state_checkpoint_cu_starts=_FakeTensor(shape=(2,), dtype="i32", values=[0, 1]),
    )
    assert mod._replay(cap_ckpt2, be_ckpt2, layer_ckpt2, batch_ckpt2, mq, a, b, 64) is None
    assert graph_ckpt2.replay_calls == 0

    stats = mod.get_replay_stats()
    assert stats["hits"] == 2
    assert stats["misses_track"] == 7
    assert len(stage_calls) == 2


# ---------------------------------------------------------------------------
# 2. NUMA-aware CPU pinning (compute_slot_cpus / compute_harbor_driver_cpus)
# ---------------------------------------------------------------------------


def _make_dual_numa_256_sysfs(tmp_path: Path) -> tuple[Path, set[int], set[int], set[int]]:
    sysfs = tmp_path / "sysfs"
    (sysfs / "node" / "node0").mkdir(parents=True)
    (sysfs / "node" / "node1").mkdir(parents=True)
    (sysfs / "node" / "node0" / "cpulist").write_text("0-63,128-191\n", encoding="utf-8")
    (sysfs / "node" / "node1" / "cpulist").write_text("64-127,192-255\n", encoding="utf-8")
    for phys in range(128):
        sibs = f"{phys},{phys + 128}\n"
        for cpu in (phys, phys + 128):
            topo = sysfs / "cpu" / f"cpu{cpu}" / "topology"
            topo.mkdir(parents=True)
            (topo / "thread_siblings_list").write_text(sibs, encoding="utf-8")
    n0 = set(range(0, 64)) | set(range(128, 192))
    n1 = set(range(64, 128)) | set(range(192, 256))
    return sysfs, set(range(256)), n0, n1


def test_numa_256_cpu_auto_allocation_is_local_sized_and_disjoint(tmp_path: Path):
    sysfs, allowed, n0, n1 = _make_dual_numa_256_sysfs(tmp_path)

    s0 = runner.compute_slot_cpus(0, allowed_cpus=allowed, sysfs_root=sysfs)
    s1 = runner.compute_slot_cpus(1, allowed_cpus=allowed, sysfs_root=sysfs)
    assert s0 is not None and s1 is not None

    # Strict NUMA locality.
    assert s0.issubset(n0)
    assert s1.issubset(n1)
    assert s0.isdisjoint(s1)

    # Auto-sized: min(16, max(8, 64 // 4)) = 16 physical cores = 32 logical CPUs per slot (leaving 48 phys = 96 logical for Harbor per NUMA node).
    s0_phys = {c for c in s0 if c < 128}
    s1_phys = {c for c in s1 if c < 128}
    assert len(s0_phys) == 16 and len(s0) == 32
    assert len(s1_phys) == 16 and len(s1) == 32

    # Harbor unsplit gets all remaining 96 physical cores (192 logical CPUs) across both nodes.
    h_all = runner.compute_harbor_driver_cpus(0, split_slots=False, allowed_cpus=allowed, sysfs_root=sysfs)
    assert h_all is not None
    assert h_all.isdisjoint(s0)
    assert h_all.isdisjoint(s1)
    assert (s0 | s1 | h_all) == allowed

    # Harbor split keeps Slot 0 Harbor on NUMA 0 and Slot 1 Harbor on NUMA 1, partitioning all 256 CPUs.
    h0 = runner.compute_harbor_driver_cpus(0, split_slots=True, allowed_cpus=allowed, sysfs_root=sysfs)
    h1 = runner.compute_harbor_driver_cpus(1, split_slots=True, allowed_cpus=allowed, sysfs_root=sysfs)
    assert h0 is not None and h1 is not None
    assert h0.issubset(n0) and h1.issubset(n1)
    assert h0.isdisjoint(s0) and h0.isdisjoint(s1) and h0.isdisjoint(h1)
    assert h1.isdisjoint(s0) and h1.isdisjoint(s1)
    assert (s0 | s1 | h0 | h1) == allowed


def test_numa_256_cpu_custom_slot_cpu_cores_override(tmp_path: Path):
    sysfs, allowed, n0, n1 = _make_dual_numa_256_sysfs(tmp_path)

    s0 = runner.compute_slot_cpus(0, slot_cpu_cores=24, allowed_cpus=allowed, sysfs_root=sysfs)
    s1 = runner.compute_slot_cpus(1, slot_cpu_cores=24, allowed_cpus=allowed, sysfs_root=sysfs)
    h0 = runner.compute_harbor_driver_cpus(0, split_slots=True, slot_cpu_cores=24, allowed_cpus=allowed, sysfs_root=sysfs)
    h1 = runner.compute_harbor_driver_cpus(1, split_slots=True, slot_cpu_cores=24, allowed_cpus=allowed, sysfs_root=sysfs)

    assert s0 is not None and s1 is not None and h0 is not None and h1 is not None
    assert s0.issubset(n0) and len(s0) == 48
    assert s1.issubset(n1) and len(s1) == 48
    assert h0.issubset(n0) and len(h0) == 80
    assert h1.issubset(n1) and len(h1) == 80
    assert (s0 | s1 | h0 | h1) == allowed


def test_small_16_cpu_host_returns_none_unpinned(tmp_path: Path):
    sysfs = tmp_path / "sysfs_small"
    for cpu in range(16):
        topo = sysfs / "cpu" / f"cpu{cpu}" / "topology"
        topo.mkdir(parents=True)
        (topo / "thread_siblings_list").write_text(f"{cpu}\n", encoding="utf-8")

    allowed = set(range(16))
    assert runner.compute_slot_cpus(0, allowed_cpus=allowed, sysfs_root=sysfs) is None
    assert runner.compute_slot_cpus(1, allowed_cpus=allowed, sysfs_root=sysfs) is None
    assert runner.compute_harbor_driver_cpus(0, split_slots=False, allowed_cpus=allowed, sysfs_root=sysfs) is None
    assert runner.compute_harbor_driver_cpus(1, split_slots=True, allowed_cpus=allowed, sysfs_root=sysfs) is None


def test_non_numa_large_host_fallback_keeps_slots_and_harbor_disjoint(tmp_path: Path):
    sysfs = tmp_path / "sysfs_single_node"
    for cpu in range(48):
        topo = sysfs / "cpu" / f"cpu{cpu}" / "topology"
        topo.mkdir(parents=True)
        (topo / "thread_siblings_list").write_text(f"{cpu}\n", encoding="utf-8")

    allowed = set(range(48))
    s0 = runner.compute_slot_cpus(0, allowed_cpus=allowed, sysfs_root=sysfs)
    s1 = runner.compute_slot_cpus(1, allowed_cpus=allowed, sysfs_root=sysfs)
    h = runner.compute_harbor_driver_cpus(0, split_slots=False, allowed_cpus=allowed, sysfs_root=sysfs)

    assert s0 is not None and s1 is not None and h is not None
    assert len(s0) == 12 and len(s1) == 12 and len(h) == 24
    assert s0.isdisjoint(s1) and h.isdisjoint(s0) and h.isdisjoint(s1)
    assert (s0 | s1 | h) == allowed


def test_cli_parser_exposes_slot_cpu_cores_flag():
    parser = runner.build_arg_parser()
    args_default = parser.parse_args(["--arm-name", "test_arm"])
    assert args_default.slot_cpu_cores == 0
    args_custom = parser.parse_args(["--arm-name", "test_arm", "--slot-cpu-cores", "24"])
    assert args_custom.slot_cpu_cores == 24


# ---------------------------------------------------------------------------
# 3. Steady-state telemetry window computation
# ---------------------------------------------------------------------------


def _make_sample(
    *,
    elapsed_s: float,
    completed_trials: int,
    gen_tokens: float,
    prompt_tokens: float,
    cached_tokens: float,
    evicted_tokens: float,
    mamba_usage: float,
    token_usage: float,
    sm_util: float,
    spec_accept: float,
) -> dict:
    return {
        "elapsed_s": elapsed_s,
        "elapsed_min": round(elapsed_s / 60.0, 2),
        "completed_trials": completed_trials,
        "sglang_metrics": {
            "dp0": {
                "generation_tokens_total": gen_tokens,
                "prompt_tokens_total": prompt_tokens,
                "cached_tokens_total": cached_tokens,
                "evicted_tokens_total": evicted_tokens,
                "mamba_usage": mamba_usage,
                "token_usage": token_usage,
                "spec_accept_length": spec_accept,
            }
        },
        "gpu_slot": {"mean_sm_pct": sm_util},
    }


def test_steady_state_normal_drain_uses_three_quarters_window():
    # T = 2400s -> t_start = 300s, 3T/4 = 1800s.
    # Drain threshold = 178 - 16 = 162, reached at t = 2100s (> 1800s).
    samples = []
    gen = prompt = cached = evicted = 0.0
    for t in range(0, 2401, 300):
        if t > 0:
            if t <= 300:
                # Warmup (slow)
                gen += 300 * 200.0
                prompt += 300 * 1000.0
                cached += 300 * 500.0
                evicted += 1000.0
            elif t <= 1800:
                # Steady state: 1000 gen tok/s, 90% cache hit
                gen += 300 * 1000.0
                prompt += 300 * 10000.0
                cached += 300 * 9000.0
                evicted += 500.0
            else:
                # Post-3T/4 drain tail (very slow)
                gen += 300 * 100.0
                prompt += 300 * 1000.0
                cached += 300 * 200.0
                evicted += 2000.0
        done = 162 if t >= 2100 else int(t * 150 / 2100)
        in_steady = 300 <= t <= 1800
        samples.append(
            _make_sample(
                elapsed_s=float(t),
                completed_trials=done,
                gen_tokens=gen,
                prompt_tokens=prompt,
                cached_tokens=cached,
                evicted_tokens=evicted,
                mamba_usage=0.60 if in_steady else 0.10,
                token_usage=0.45 if in_steady else 0.05,
                sm_util=88.0 if in_steady else 20.0,
                spec_accept=3.2 if in_steady else 1.5,
            )
        )

    summary = runner.compute_steady_state_summary(samples, total_trials=178, concurrency=16)
    assert summary["valid"] is True
    assert summary["t_total_s"] == 2400.0
    assert summary["t_start_s"] == 300.0
    assert summary["t_drain_s"] == 2100.0
    assert summary["t_end_s"] == 1800.0
    assert summary["duration_s"] == 1500.0
    assert summary["window_samples"] == 6  # t = 300, 600, 900, 1200, 1500, 1800
    assert summary["gen_tokens"] == 1_500_000
    assert summary["prompt_tokens"] == 15_000_000
    assert summary["cached_tokens"] == 13_500_000
    assert summary["evicted_tokens"] == 2500
    assert summary["steady_gen_tok_s"] == 1000.0
    assert summary["steady_cache_hit_pct"] == 90.0
    assert summary["steady_mamba_usage_mean"] == 0.6
    assert summary["steady_token_usage_mean"] == 0.45
    assert summary["steady_sm_util_mean"] == 88.0
    assert summary["steady_spec_accept_mean"] == 3.2


def test_steady_state_early_drain_caps_window_at_t_drain_excluding_tail():
    # T = 2400s -> t_start = 300s, 3T/4 = 1800s.
    # Drain threshold = 178 - 16 = 162, reached early at t = 1200s (< 1800s).
    samples = []
    gen = prompt = cached = evicted = 0.0
    for t in range(0, 2401, 300):
        if t > 0:
            if t <= 300:
                gen += 300 * 300.0
                prompt += 300 * 1000.0
                cached += 300 * 600.0
                evicted += 100.0
            elif t <= 1200:
                # True steady state: 1200 gen tok/s, 95% cache hit
                gen += 300 * 1200.0
                prompt += 300 * 20000.0
                cached += 300 * 19000.0
                evicted += 200.0
            else:
                # Severe tail straggler: 50 gen tok/s, 10% cache hit
                gen += 300 * 50.0
                prompt += 300 * 1000.0
                cached += 300 * 100.0
                evicted += 9000.0
        done = 162 if t >= 1200 else int(t * 150 / 1200)
        in_steady = 300 <= t <= 1200
        samples.append(
            _make_sample(
                elapsed_s=float(t),
                completed_trials=done,
                gen_tokens=gen,
                prompt_tokens=prompt,
                cached_tokens=cached,
                evicted_tokens=evicted,
                mamba_usage=0.72 if in_steady else 0.08,
                token_usage=0.55 if in_steady else 0.04,
                sm_util=92.5 if in_steady else 12.0,
                spec_accept=3.6 if in_steady else 1.2,
            )
        )

    summary = runner.compute_steady_state_summary(samples, total_trials=178, concurrency=16)
    assert summary["valid"] is True
    assert summary["t_drain_s"] == 1200.0
    assert summary["t_end_s"] == 1200.0
    assert summary["t_end_s"] < 0.75 * summary["t_total_s"]
    assert summary["duration_s"] == 900.0
    assert summary["gen_tokens"] == 1_080_000
    assert summary["steady_gen_tok_s"] == 1200.0
    assert summary["steady_cache_hit_pct"] == 95.0
    assert summary["steady_mamba_usage_mean"] == 0.72
    assert summary["steady_token_usage_mean"] == 0.55
    assert summary["steady_sm_util_mean"] == 92.5
    assert summary["steady_spec_accept_mean"] == 3.6


def test_steady_state_multi_dp_replicas_and_epoch_ts_fallback():
    base_ts = 1_700_000_000.0
    samples = [
        {
            "ts": base_ts + t,
            "completed_trials": 0,
            "sglang_metrics": {
                "dp0": {
                    "generation_tokens_total": t * 400.0,
                    "prompt_tokens_total": t * 2000.0,
                    "cached_tokens_total": t * 1800.0,
                    "evicted_tokens_total": t * 2.0,
                    "mamba_usage": 0.40,
                    "token_usage": 0.30,
                    "spec_accept_length": 2.8,
                },
                "dp1": {
                    "generation_tokens_total": t * 600.0,
                    "prompt_tokens_total": t * 3000.0,
                    "cached_tokens_total": t * 2700.0,
                    "evicted_tokens_total": t * 3.0,
                    "mamba_usage": 0.60,
                    "token_usage": 0.50,
                    "spec_accept_length": 3.2,
                },
            },
            "gpu_slot": {"mean_sm_pct": 85.0},
        }
        for t in (0, 200, 400, 600, 800, 1000, 1200, 1400, 1600)
    ]

    summary = runner.compute_steady_state_summary(samples, total_trials=178, concurrency=16)
    assert summary["valid"] is True
    assert summary["t_start_s"] == 200.0
    assert summary["t_end_s"] == 1200.0
    assert summary["duration_s"] == 1000.0
    assert summary["steady_gen_tok_s"] == 1000.0  # 400 + 600 summed across dp0 + dp1
    assert summary["steady_cache_hit_pct"] == 90.0  # 4500 / 5000
    assert summary["evicted_tokens"] == 5000
    assert summary["steady_mamba_usage_mean"] == 0.5
    assert summary["steady_token_usage_mean"] == 0.4
    assert summary["steady_spec_accept_mean"] == 3.0


def test_steady_state_edge_cases_are_crash_free():
    # Empty samples
    s_empty = runner.compute_steady_state_summary([], total_trials=178, concurrency=16)
    assert s_empty["valid"] is False
    assert s_empty["reason"] == "insufficient_samples"

    # Single sample
    s_one = runner.compute_steady_state_summary([{"elapsed_s": 0.0}], total_trials=178, concurrency=16)
    assert s_one["valid"] is False
    assert s_one["reason"] == "insufficient_samples"

    # Zero total duration
    s_zero = runner.compute_steady_state_summary(
        [{"elapsed_s": 0.0}, {"elapsed_s": 0.0}], total_trials=178, concurrency=16
    )
    assert s_zero["valid"] is False
    assert s_zero["reason"] == "zero_duration"

    # Instant drain (t_drain <= t_start)
    s_instant = runner.compute_steady_state_summary(
        [
            {"elapsed_s": 0.0, "completed_trials": 200},
            {"elapsed_s": 1000.0, "completed_trials": 200},
        ],
        total_trials=178,
        concurrency=16,
    )
    assert s_instant["valid"] is False
    assert s_instant["reason"] == "empty_steady_window"

    # Sparse samples: only 1 sample lands in [T/8, 3T/4]
    s_sparse = runner.compute_steady_state_summary(
        [
            {"elapsed_s": 0.0, "completed_trials": 0},
            {"elapsed_s": 500.0, "completed_trials": 10},
            {"elapsed_s": 1000.0, "completed_trials": 50},
        ],
        total_trials=178,
        concurrency=16,
    )
    assert s_sparse["valid"] is False
    assert s_sparse["reason"] == "insufficient_window_samples"


def test_load_timeseries_jsonl_handles_missing_and_malformed_lines(tmp_path: Path):
    missing = tmp_path / "does_not_exist.jsonl"
    assert runner.load_timeseries_jsonl(missing) == []

    p = tmp_path / "telemetry_30s.jsonl"
    p.write_text(
        "\n".join(
            [
                json.dumps({"elapsed_s": 0.0, "completed_trials": 0}),
                "",
                "{not valid json",
                json.dumps([1, 2, 3]),
                json.dumps({"elapsed_s": 30.0, "completed_trials": 2}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    rows = runner.load_timeseries_jsonl(p)
    assert len(rows) == 2
    assert rows[0]["elapsed_s"] == 0.0
    assert rows[1]["completed_trials"] == 2


# ---------------------------------------------------------------------------
# 4. Multi-DP hygiene & GDN short-extend boot patch verification
# ---------------------------------------------------------------------------


def test_evaluate_health_patrol_catches_kv_pressure_cliff_on_non_dp0_replica():
    win_ring: list = []
    streaks: dict = {}
    base_ts = 1000.0
    rstats = {
        "total_prompt_tokens": 100_000,
        "total_cached_tokens": 90_000,
        "total_completion_tokens": 5_000,
        "total_calls": 100,
        "error_calls": 0,
        "length_truncated_calls": 0,
        "backend_5xx_calls": 0,
        "inflight_per_replica": [4, 4],
    }
    # dp0 is healthy (0.45), but dp1 hits KV pressure cliff (0.94 >= 0.92).
    sgl_m = {
        "dp0": {"token_usage": 0.45, "num_running_reqs": 4, "num_queue_reqs": 0},
        "dp1": {"token_usage": 0.94, "num_running_reqs": 4, "num_queue_reqs": 0},
    }
    patrol = {}
    for step in range(4):
        patrol = runner.evaluate_health_patrol(
            win_ring=win_ring,
            alert_streaks=streaks,
            now_ts=base_ts + step * 30.0,
            elapsed_m=6.0 + step * 0.5,
            rstats=rstats,
            sgl_m=sgl_m,
            n_timeout=0,
            n_infra_exc=0,
            host_load_1m=20.0,
        )
    assert patrol["dp0_tu"] == 0.45
    assert patrol["max_dp_tu"] == 0.94
    assert patrol["per_dp_tu"] == {"dp0": 0.45, "dp1": 0.94}
    assert patrol["checks"]["kv_pressure_cliff"] is True
    assert "kv_pressure_cliff" in patrol["health_alerts"]


def test_prepare_dp_cache_env_isolates_dp0_and_dp1_caches(tmp_path: Path):
    croot = tmp_path / "runtime_cache" / "sglang_slot1_tb21_tp4"
    seed = tmp_path / "seed_cache"
    (seed / "triton").mkdir(parents=True)
    (seed / "triton" / "cached_kernel.cubin").write_text("ok", encoding="utf-8")

    env0 = runner.prepare_dp_cache_env(croot, 0, seed_croot=seed)
    env1 = runner.prepare_dp_cache_env(croot, 1, seed_croot=seed)

    keys = (
        "HOME",
        "XDG_CACHE_HOME",
        "FLASHINFER_WORKSPACE_BASE",
        "TRITON_CACHE_DIR",
        "TORCHINDUCTOR_CACHE_DIR",
        "SGLANG_DG_CACHE_DIR",
    )
    for k in keys:
        p0, p1 = Path(env0[k]), Path(env1[k])
        assert p0.is_dir() and p1.is_dir()
        assert p0 != p1
        assert str(croot / "dp0") in str(p0)
        assert str(croot / "dp1") in str(p1)
    assert (Path(env0["TRITON_CACHE_DIR"]) / "cached_kernel.cubin").exists()
    assert (Path(env1["TRITON_CACHE_DIR"]) / "cached_kernel.cubin").exists()


def test_verify_sglang_boot_patches_gdn_short_extend_capture_checks(tmp_path: Path, capsys):
    env = {"SGLANG_GDN_SHORT_EXTEND": "1"}
    rank_lines = [f"[tb21_hooks] TP{r} gdn_short_extend" for r in range(4)]

    # 1. Valid boot log with Installed + Captured 432 graphs -> passes silently.
    log_ok = tmp_path / "ok.log"
    log_ok.write_text(
        "\n".join(
            [
                "[gdn_short_extend] Installed GDN Short-EXTEND upstream graph replay",
                "[gdn_short_extend] Captured 432 upstream EXTEND graphs",
                *rank_lines,
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    runner.verify_sglang_boot_patches("arm:dp0", env, log_ok, tp_size=4, verify_hooks=True)
    assert capsys.readouterr().out == ""

    # 2. Zero captured graphs -> raises RuntimeError.
    log_zero = tmp_path / "zero.log"
    log_zero.write_text(
        "\n".join(
            [
                "[gdn_short_extend] Installed GDN Short-EXTEND upstream graph replay",
                "[gdn_short_extend] Captured 0 upstream EXTEND graphs",
                *rank_lines,
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="captured 0 EXTEND graphs"):
        runner.verify_sglang_boot_patches("arm:dp0", env, log_zero, tp_size=4, verify_hooks=True)

    # 3. Installed but Captured marker missing -> raises RuntimeError.
    log_miss = tmp_path / "miss.log"
    log_miss.write_text(
        "\n".join(
            [
                "[gdn_short_extend] Installed GDN Short-EXTEND upstream graph replay",
                *rank_lines,
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="Captured"):
        runner.verify_sglang_boot_patches("arm:dp0", env, log_miss, tp_size=4, verify_hooks=True)

    # 4. verify_hooks=False with missing Captured -> emits warning without raising.
    runner.verify_sglang_boot_patches("arm:dp0", env, log_miss, tp_size=4, verify_hooks=False)
    assert "WARN: SGLANG_GDN_SHORT_EXTEND=1" in capsys.readouterr().out
