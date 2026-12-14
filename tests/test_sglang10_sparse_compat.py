"""Exercise the staged schedule with an opaque upstream handle and a quantized readout."""
import sys
from types import ModuleType, SimpleNamespace

from test_native_fa3_and_cursor_wiring import _load_sparse_mod, _scoped_fake_env


def test_predictor_snapshots_completed_residual(_scoped_fake_env, monkeypatch):
    mod = _load_sparse_mod()
    monkeypatch.setattr(mod, "_is_sparse_decode_or_verify_batch", lambda fb: True)
    handle, readout, snapshot = object(), (object(), object()), object()
    written = SimpleNamespace(clone=lambda: snapshot)
    batch = SimpleNamespace(positions=object(), residual_stream=SimpleNamespace(residual=None))
    collector = object()

    def prepare(value, fb, *, capture_gathered):
        assert value is handle and capture_gathered is collector
        fb.residual_stream.residual = written
        return readout

    def meta(target, residual, positions, fb):
        assert residual is written and positions is batch.positions and fb is batch
        return target

    boundary = SimpleNamespace(prepare=prepare)
    prep = (object(), "prep", 0, 6)
    mod._bind_sparse_stage(boundary, None, prep, "pre_gqa", meta, None)
    assert boundary.prepare(handle, batch, capture_gathered=collector) is readout
    assert mod._STATE._sync_attn_prep_ctx == (prep, snapshot, prep[0], batch.positions, batch)


def test_standalone_fa3_is_resolved_lazily(_scoped_fake_env, monkeypatch):
    mod = _load_sparse_mod()
    fa3 = ModuleType("sgl_fa3")

    def op(q, k_cache, v_cache, page_table, cache_seqlens):
        pass

    fa3.flash_attn_with_kvcache = op
    monkeypatch.setitem(sys.modules, "sgl_fa3", fa3)
    mod._reset_native_fa3_cache()
    fn, params = mod._get_native_fa3_fn()
    assert fn is op
    assert {"page_table", "cache_seqlens"} <= params


def test_score_slice_starts_before_native_reduction(_scoped_fake_env, monkeypatch):
    mod = _load_sparse_mod()
    events = []
    stream = SimpleNamespace(record_event=lambda: "ready")
    monkeypatch.setattr(mod.torch.cuda, "current_stream", lambda: stream, raising=False)
    monkeypatch.setattr(mod, "_is_sparse_decode_or_verify_batch", lambda fb: fb.verify)
    monkeypatch.setattr(mod, "_SYNC_JOIN_BEFORE_GEMM", False)
    monkeypatch.setattr(mod._STATE, "sync_active_job", {"pid": 1})
    batch = SimpleNamespace(positions=object(), verify=True)
    entry = (object(), "w7", 2, 6)
    readout = object()

    def dispatch(action, event, residual, meta, pos, fb):
        assert action is entry and event == "ready"
        assert residual is None and meta is None and pos is batch.positions and fb is batch
        events.append("slice")

    def prepare(value, fb):
        events.append("native reduction")
        return readout

    boundary = SimpleNamespace(prepare=prepare)
    mod._bind_sparse_stage(boundary, entry, None, None, None, dispatch)
    assert boundary.prepare(object(), batch) is readout
    batch.verify = False
    assert boundary.prepare(object(), batch) is readout
    assert events == ["slice", "native reduction", "native reduction"]
