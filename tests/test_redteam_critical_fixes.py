"""CPU regression tests for verified CRITICAL / HIGH / MEDIUM serving reliability fixes:
  1. scripts/local_sticky_openai_router.py:
     - CancelledError cleanup for streaming & non-streaming (inflight, inflight_kv_est, _active_calls -> 0)
     - Post-prepare SSE error closes/returns StreamResponse cleanly instead of returning a 502 JSON response
     - Systemless Turn-1 -> Turn-2 multi-turn session stickiness (and preserved system-prompt stickiness)
     - Incremental UTF-8 SSE decoding when multi-byte characters split across TCP chunks
     - handle_reset_stats mid-flight safety (preserves active inflight_kv_est, resets _active_since = now)
     - Configurable exact_tokenize_threshold_ratio (0.87 CLI/env win while preserving 5% safety margin)
  2. sparseattn/decode/gdn_deferred_commit.py & sparseattn/decode/gdn_verify_cuda.cu:
     - Tree-verify fallback preserves pending_parity and delegates both commit hooks to orig_commit/orig_fold_commit
     - GDNAttnBackend.init_forward_metadata_replay_cuda_graph flushes pending slots on non-verify/tree-verify replay
     - gdn_verify_cuda.cu MAX_S / max_seq_len / MAX_C validation & device __trap() guards
  3. sparseattn/decode/sglang_qwen38_sparse.py:
     - _build_sync_schedule_for_layer & _dispatch_sync_window num_w7 >= 1 guard (no silent zero-scoring)
     - _dg_mqa_max_sink_local_kernel HEAD_SPLITS sum per query before Q_PER_REQ causal max
     - _record_stream_recursive / _run_on_ar_green handles nested ((bf16_o, q_o, s_o), residual) tuples
     - _zero_valid_req_slots masks -1 / out-of-range sentinels without clobbering slot 0
     - _hiding_recent_table MAX_REQS_CAP guard and max_ctx_len <= (1 << 20) assertion
"""

from __future__ import annotations

import asyncio
from contextlib import contextmanager
import importlib
import importlib.machinery
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import types
from typing import Any

import aiohttp
from aiohttp import web
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


# ---------------------------------------------------------------------------
# Helpers: load router module safely even when transformers is absent
# ---------------------------------------------------------------------------


def _load_router_mod():
    added_tf = False
    if "transformers" not in sys.modules and importlib.util.find_spec("transformers") is None:
        tf_stub = types.ModuleType("transformers")
        tf_stub.__spec__ = importlib.machinery.ModuleSpec("transformers", None)

        class _StubAutoTokenizer:
            @staticmethod
            def from_pretrained(*_a, **_kw):
                raise RuntimeError("mock tokenizer required in unit tests")

        tf_stub.AutoTokenizer = _StubAutoTokenizer  # type: ignore[attr-defined]
        sys.modules["transformers"] = tf_stub
        added_tf = True
    try:
        spec = importlib.util.spec_from_file_location(
            "local_sticky_openai_router_redteam",
            str(REPO_ROOT / "scripts" / "local_sticky_openai_router.py"),
        )
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    finally:
        if added_tf:
            sys.modules.pop("transformers", None)


class _MockTokenizer:
    def __init__(self) -> None:
        self.encode_calls = 0
        self.apply_chat_template_calls = 0

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        self.encode_calls += 1
        return list(range(len(text.split()))) if text else []

    def apply_chat_template(
        self, msgs: list[dict], tokenize: bool = True, add_generation_prompt: bool = True, **_kw
    ) -> list[int]:
        self.apply_chat_template_calls += 1
        total = 12 if add_generation_prompt else 4
        for m in msgs:
            total += 8 + len(str(m.get("content") or "").split())
        return list(range(total))


def _make_router(router_mod, td: Path, backends: list[str], **kwargs):
    return router_mod.StickyRouter(
        backends=backends,
        backend_type="sglang",
        history_think_mode="field",
        tokenizer_path="unused",
        served_name="qwen38-27b",
        stats_out=td / "stats.json",
        calls_jsonl=td / "calls.jsonl",
        tokenizer=_MockTokenizer(),
        **kwargs,
    )


class _FakeReq:
    def __init__(self, body: dict[str, Any], headers: dict[str, str] | None = None):
        self._body = body
        self.headers = headers or {}

    async def json(self) -> dict[str, Any]:
        return self._body


# ---------------------------------------------------------------------------
# 1. Router regression tests
# ---------------------------------------------------------------------------


def test_router_cancelled_error_cleans_up_non_streaming_and_streaming() -> None:
    router_mod = _load_router_mod()

    async def _run() -> None:
        with tempfile.TemporaryDirectory() as td:
            rtr = _make_router(router_mod, Path(td), ["http://127.0.0.1:9001"])
            try:
                started = asyncio.Event()
                release = asyncio.Event()

                class _BlockingResp:
                    status = 200

                    async def __aenter__(self):
                        started.set()
                        await release.wait()
                        return self

                    async def __aexit__(self, *args):
                        return False

                    async def text(self) -> str:
                        return "{}"

                class _FakeSession:
                    def post(self, *_a, **_kw):
                        return _BlockingResp()

                rtr.session = _FakeSession()  # type: ignore[assignment]

                # 1A: Non-streaming request cancelled while waiting on upstream
                req1 = _FakeReq({"messages": [{"role": "user", "content": "hello"}], "stream": False})
                task1 = asyncio.create_task(rtr.handle_chat_completions(req1))  # type: ignore[arg-type]
                await started.wait()
                assert rtr.inflight == [1]
                assert rtr.inflight_kv_est[0] > 0
                assert rtr._active_calls == 1

                task1.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task1

                assert rtr.inflight == [0]
                assert rtr.inflight_kv_est == [0]
                assert rtr._active_calls == 0
                assert rtr._active_since is None

                # 1B: Streaming request cancelled mid-stream after prepare()
                started.clear()
                chunk_sent = asyncio.Event()

                class _StreamContent:
                    async def iter_any(self):
                        yield b'data: {"choices":[{"delta":{"content":"hi"}}]}\n\n'
                        chunk_sent.set()
                        await release.wait()

                class _BlockingStreamResp:
                    status = 200
                    content = _StreamContent()

                    async def __aenter__(self):
                        started.set()
                        return self

                    async def __aexit__(self, *args):
                        return False

                class _FakeStreamSession:
                    def post(self, *_a, **_kw):
                        return _BlockingStreamResp()

                class _MockStreamResponse:
                    def __init__(self, *args, **kwargs):
                        self.written: list[bytes] = []
                        self.prepared = False
                        self.eof_written = False

                    async def prepare(self, _req):
                        self.prepared = True

                    async def write(self, data: bytes):
                        self.written.append(data)

                    async def write_eof(self):
                        self.eof_written = True

                orig_sr = router_mod.web.StreamResponse
                router_mod.web.StreamResponse = _MockStreamResponse
                try:
                    rtr.session = _FakeStreamSession()  # type: ignore[assignment]
                    req2 = _FakeReq({"messages": [{"role": "user", "content": "stream"}], "stream": True})
                    task2 = asyncio.create_task(rtr.handle_chat_completions(req2))  # type: ignore[arg-type]
                    await chunk_sent.wait()
                    assert rtr.inflight == [1]
                    assert rtr._active_calls == 1

                    task2.cancel()
                    with pytest.raises(asyncio.CancelledError):
                        await task2

                    assert rtr.inflight == [0]
                    assert rtr.inflight_kv_est == [0]
                    assert rtr._active_calls == 0
                    assert rtr._active_since is None
                finally:
                    router_mod.web.StreamResponse = orig_sr
            finally:
                rtr._calls_fp.close()
                rtr.tok_pool.shutdown(wait=False)

    asyncio.run(_run())


def test_router_post_prepare_sse_error_returns_stream_response_not_502_json() -> None:
    router_mod = _load_router_mod()

    async def _run() -> None:
        with tempfile.TemporaryDirectory() as td:
            rtr = _make_router(router_mod, Path(td), ["http://127.0.0.1:9001"])
            created_sresp: list[Any] = []

            class _FailingStreamContent:
                async def iter_any(self):
                    yield b'data: {"choices":[{"delta":{"content":"partial"}}]}\n\n'
                    raise RuntimeError("upstream mid-stream disconnect")

            class _FailingStreamResp:
                status = 200
                content = _FailingStreamContent()

                async def __aenter__(self):
                    return self

                async def __aexit__(self, *args):
                    return False

            class _FakeSession:
                def post(self, *_a, **_kw):
                    return _FailingStreamResp()

            class _MockStreamResponse:
                def __init__(self, *args, **kwargs):
                    self.written: list[bytes] = []
                    self.prepared = False
                    self.eof_written = False
                    created_sresp.append(self)

                async def prepare(self, _req):
                    self.prepared = True

                async def write(self, data: bytes):
                    self.written.append(data)

                async def write_eof(self):
                    self.eof_written = True

            orig_sr = router_mod.web.StreamResponse
            router_mod.web.StreamResponse = _MockStreamResponse
            try:
                rtr.session = _FakeSession()  # type: ignore[assignment]
                req = _FakeReq({"messages": [{"role": "user", "content": "hi"}], "stream": True})
                resp = await rtr.handle_chat_completions(req)  # type: ignore[arg-type]

                assert len(created_sresp) == 1
                assert resp is created_sresp[0], "Must return prepared StreamResponse, not json_response(502)"
                assert resp.prepared is True
                assert resp.eof_written is True
                assert rtr.error_calls == 1
                assert rtr.backend_5xx_calls == 1
                assert rtr.inflight == [0]
                assert rtr.inflight_kv_est == [0]
                assert rtr._active_calls == 0
            finally:
                router_mod.web.StreamResponse = orig_sr
                rtr._calls_fp.close()
                rtr.tok_pool.shutdown(wait=False)

    asyncio.run(_run())


def test_router_systemless_and_system_multiturn_stickiness() -> None:
    router_mod = _load_router_mod()
    with tempfile.TemporaryDirectory() as td:
        rtr = _make_router(
            router_mod,
            Path(td),
            ["http://127.0.0.1:9001", "http://127.0.0.1:9002", "http://127.0.0.1:9003"],
        )
        try:
            # Systemless Turn 1 (len(messages) == 1)
            turn1 = [{"role": "user", "content": "solve equation x + 2 = 5"}]
            rep1, sid1 = rtr._pick_replica(turn1, explicit_session_id=None, est_kv=2048)
            asst1 = {"role": "assistant", "content": "x = 3", "reasoning_content": "5 - 2 = 3"}
            rtr._register_session_turn(sid1, rep1, turn1, asst1, 2200)

            # Inflate load on rep1 so a fresh session would NOT pick rep1
            rtr.inflight_kv_est[rep1] += 200_000
            rtr.inflight[rep1] += 10

            # Systemless Turn 2 must stick to rep1 and sid1!
            turn2 = turn1 + [asst1, {"role": "user", "content": "now solve 2x = 10"}]
            rep2, sid2 = rtr._pick_replica(turn2, explicit_session_id=None, est_kv=2500)
            assert rep2 == rep1
            assert sid2 == sid1

            # System-prompt Turn 1 -> Turn 2 still sticks identically
            sys_turn1 = [
                {"role": "system", "content": "You are a helpful coding assistant."},
                {"role": "user", "content": "write a fibonacci function"},
            ]
            srep1, ssid1 = rtr._pick_replica(sys_turn1, explicit_session_id=None, est_kv=2048)
            sasst1 = {"role": "assistant", "content": "def fib(n): ..."}
            rtr._register_session_turn(ssid1, srep1, sys_turn1, sasst1, 2400)
            rtr.inflight_kv_est[srep1] += 200_000
            rtr.inflight[srep1] += 10

            sys_turn2 = sys_turn1 + [sasst1, {"role": "user", "content": "add memoization"}]
            srep2, ssid2 = rtr._pick_replica(sys_turn2, explicit_session_id=None, est_kv=2600)
            assert srep2 == srep1
            assert ssid2 == ssid1
        finally:
            rtr._calls_fp.close()
            rtr.tok_pool.shutdown(wait=False)


def test_router_incremental_utf8_sse_decoding_across_split_chunks() -> None:
    router_mod = _load_router_mod()

    async def _run() -> None:
        with tempfile.TemporaryDirectory() as td:
            rtr = _make_router(router_mod, Path(td), ["http://127.0.0.1:9001"])
            # 3-byte CJK + 4-byte emoji split right across UTF-8 codepoint boundaries
            full_text = "你好世界🚀✅"
            payload1 = (
                "data: "
                + json.dumps(
                    {"choices": [{"delta": {"content": full_text}}]},
                    ensure_ascii=False,
                )
                + "\n\n"
            ).encode("utf-8")
            payload2 = (
                'data: {"choices":[{"delta":{},"finish_reason":"stop"}],'
                '"usage":{"prompt_tokens":10,"completion_tokens":6}}\n\n'
                "data: [DONE]\n\n"
            ).encode("utf-8")

            # Cut payload1 right inside a multi-byte UTF-8 sequence (e.g. 1 byte at a time!)
            split_chunks = [payload1[i : i + 1] for i in range(len(payload1))] + [payload2]

            class _SplitContent:
                async def iter_any(self):
                    for ch in split_chunks:
                        yield ch

            class _SplitResp:
                status = 200
                content = _SplitContent()

                async def __aenter__(self):
                    return self

                async def __aexit__(self, *args):
                    return False

            class _FakeSession:
                def post(self, *_a, **_kw):
                    return _SplitResp()

            class _MockStreamResponse:
                def __init__(self, *args, **kwargs):
                    self.written: list[bytes] = []

                async def prepare(self, _req):
                    pass

                async def write(self, data: bytes):
                    self.written.append(data)

                async def write_eof(self):
                    pass

            orig_sr = router_mod.web.StreamResponse
            router_mod.web.StreamResponse = _MockStreamResponse
            try:
                rtr.session = _FakeSession()  # type: ignore[assignment]
                req = _FakeReq({"messages": [{"role": "user", "content": "hi"}], "stream": True})
                await rtr.handle_chat_completions(req)  # type: ignore[arg-type]

                lines = (Path(td) / "calls.jsonl").read_text(encoding="utf-8").strip().splitlines()
                assert len(lines) == 1
                rec = json.loads(lines[0])
                assert rec["content_chars"] == len(full_text)
                assert rec["finish_reason"] == "stop"
            finally:
                router_mod.web.StreamResponse = orig_sr
                rtr._calls_fp.close()
                rtr.tok_pool.shutdown(wait=False)

    asyncio.run(_run())


def test_router_reset_stats_midflight_preserves_active_kv_and_resets_active_since() -> None:
    router_mod = _load_router_mod()

    async def _run() -> None:
        with tempfile.TemporaryDirectory() as td:
            rtr = _make_router(
                router_mod,
                Path(td),
                ["http://127.0.0.1:9001", "http://127.0.0.1:9002"],
            )
            try:
                old_t = time.time() - 120.0
                rtr._mark_enter(old_t)
                rtr.inflight[0] = 1
                rtr.inflight_kv_est[0] = 16384
                rtr.inflight[1] = 0
                rtr.inflight_kv_est[1] = 4096  # stale idle residual

                before_reset = time.time()
                resp = await rtr.handle_reset_stats(None)  # type: ignore[arg-type]
                assert resp.status == 200
                # Active replica keeps its inflight_kv_est; idle replica is zeroed
                assert rtr.inflight_kv_est == [16384, 0]
                assert rtr._active_calls == 1
                assert rtr._active_since is not None
                assert rtr._active_since >= before_reset - 0.05

                snap = rtr.snapshot_stats()
                # Busy wall time must NOT include the 120s from before reset!
                assert snap["llm_busy_wall_s"] < 5.0
            finally:
                rtr._calls_fp.close()
                rtr.tok_pool.shutdown(wait=False)

    asyncio.run(_run())


def test_router_exact_tokenize_threshold_ratio_087_env_and_safety_margin() -> None:
    router_mod = _load_router_mod()

    async def _run() -> None:
        with tempfile.TemporaryDirectory() as td:
            old_env = os.environ.get("ROUTER_EXACT_TOKENIZE_THRESHOLD_RATIO")
            os.environ["ROUTER_EXACT_TOKENIZE_THRESHOLD_RATIO"] = "0.87"
            try:
                rtr = _make_router(router_mod, Path(td), ["http://127.0.0.1:9001"], max_model_len=262144)
                try:
                    assert abs(rtr.exact_tokenize_threshold_ratio - 0.87) < 1e-9
                    # 205K tokens (~78% of 262K) with max_tokens=4096:
                    # est + max_tokens + 64 + 5% (13107) = ~222K < 262K -> stays on fast path!
                    msg_205k = [{"role": "user", "content": " ".join(["tok"] * 205_000)}]
                    body_fast = {"messages": msg_205k, "max_tokens": 4096}
                    before = rtr.tokenizer.apply_chat_template_calls
                    clamped, _ = await rtr._clamp_max_tokens_if_needed(body_fast)
                    assert clamped is False
                    assert rtr.tokenizer.apply_chat_template_calls == before

                    # Same 205K prompt with large max_tokens=56000:
                    # est + 56000 + 64 + 2048 >= 262144 -> safety margin STILL forces exact fallback!
                    body_exact = {"messages": msg_205k, "max_tokens": 56000}
                    before2 = rtr.tokenizer.apply_chat_template_calls
                    await rtr._clamp_max_tokens_if_needed(body_exact)
                    assert rtr.tokenizer.apply_chat_template_calls == before2 + 1
                finally:
                    rtr._calls_fp.close()
                    rtr.tok_pool.shutdown(wait=False)
            finally:
                if old_env is None:
                    os.environ.pop("ROUTER_EXACT_TOKENIZE_THRESHOLD_RATIO", None)
                else:
                    os.environ["ROUTER_EXACT_TOKENIZE_THRESHOLD_RATIO"] = old_env

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# Scoped pure-Python torch/triton/sglang shim for CPU unit tests
# ---------------------------------------------------------------------------


class _FakeDType:
    def __init__(self, name: str):
        self.name = name

    def __repr__(self) -> str:
        return f"torch.{self.name}"


_DTYPES = {
    "float32": _FakeDType("float32"),
    "float16": _FakeDType("float16"),
    "bfloat16": _FakeDType("bfloat16"),
    "float8_e4m3fn": _FakeDType("float8_e4m3fn"),
    "int32": _FakeDType("int32"),
    "int64": _FakeDType("int64"),
    "uint8": _FakeDType("uint8"),
    "bool": _FakeDType("bool"),
}


class _MiniTensor:
    _next_ptr = 0x10000000

    def __init__(
        self,
        data: list[int] | None = None,
        *,
        shape: tuple[int, ...] | None = None,
        dtype: _FakeDType = _DTYPES["int32"],
        device: str = "cpu",
        tag: str = "t",
    ):
        if data is not None:
            self._data = list(data)
            self.shape = (len(self._data),) if shape is None else tuple(shape)
        else:
            self.shape = tuple(shape or (1,))
            n = 1
            for d in self.shape:
                n *= d
            self._data = [0] * n
        self.dtype = dtype
        self.device = device
        self.tag = tag
        self.is_cuda = str(device).startswith("cuda")
        self.recorded_streams: list[Any] = []
        _MiniTensor._next_ptr += 4096
        self._ptr = _MiniTensor._next_ptr

    def data_ptr(self) -> int:
        return self._ptr

    def numel(self) -> int:
        n = 1
        for d in self.shape:
            n *= d
        return n

    @property
    def ndim(self) -> int:
        return len(self.shape)

    def stride(self, dim: int = 0) -> int:
        s = 1
        for d in self.shape[dim + 1 :]:
            s *= d
        return s

    def long(self) -> "_MiniTensor":
        return _MiniTensor(list(self._data), shape=self.shape, dtype=_DTYPES["int64"], device=self.device)

    def to(self, *args, **kwargs) -> "_MiniTensor":
        return self

    def zero_(self) -> "_MiniTensor":
        self._data = [0] * len(self._data)
        return self

    def record_stream(self, stream: Any) -> None:
        self.recorded_streams.append(stream)

    def tolist(self) -> list[int]:
        return list(self._data)

    def __getitem__(self, item):
        if isinstance(item, slice):
            vals = self._data[item]
            return _MiniTensor(vals, dtype=self.dtype, device=self.device)
        if isinstance(item, _MiniTensor) and item.dtype == _DTYPES["bool"]:
            vals = [v for v, m in zip(self._data, item._data) if m]
            return _MiniTensor(vals, dtype=self.dtype, device=self.device)
        return self._data[item]

    def __ge__(self, other: int) -> "_MiniTensor":
        return _MiniTensor([1 if v >= other else 0 for v in self._data], dtype=_DTYPES["bool"], device=self.device)

    def __lt__(self, other: int) -> "_MiniTensor":
        return _MiniTensor([1 if v < other else 0 for v in self._data], dtype=_DTYPES["bool"], device=self.device)

    def __and__(self, other: "_MiniTensor") -> "_MiniTensor":
        return _MiniTensor(
            [1 if (a and b) else 0 for a, b in zip(self._data, other._data)],
            dtype=_DTYPES["bool"],
            device=self.device,
        )

    def index_fill_(self, dim: int, idx: "_MiniTensor", val: int) -> "_MiniTensor":
        assert dim == 0
        for i in idx._data:
            assert 0 <= i < len(self._data), f"OOB index {i}"
            self._data[i] = val
        return self


@contextmanager
def _scoped_fake_torch_and_sglang():
    saved_modules: dict[str, Any] = {}
    added_names: list[str] = []

    def _install(name: str, mod: Any) -> None:
        if name in sys.modules:
            saved_modules[name] = sys.modules[name]
        else:
            added_names.append(name)
        sys.modules[name] = mod

    torch_mod = types.ModuleType("torch")
    torch_mod.Tensor = _MiniTensor  # type: ignore[attr-defined]
    for k, v in _DTYPES.items():
        setattr(torch_mod, k, v)
    torch_mod.zeros = lambda shape, dtype=_DTYPES["int32"], device="cpu": _MiniTensor(
        shape=shape if isinstance(shape, tuple) else (shape,), dtype=dtype, device=device
    )  # type: ignore[attr-defined]
    torch_mod.empty_like = lambda t: _MiniTensor(shape=t.shape, dtype=t.dtype, device=t.device)  # type: ignore[attr-defined]
    torch_mod.tensor = lambda data, dtype=_DTYPES["int32"], device="cpu": _MiniTensor(
        list(data), dtype=dtype, device=device
    )  # type: ignore[attr-defined]
    torch_mod.device = lambda d: str(d)  # type: ignore[attr-defined]
    cuda_ns = types.SimpleNamespace(
        is_available=lambda: False,
        is_current_stream_capturing=lambda: False,
        current_stream=lambda *_a, **_kw: types.SimpleNamespace(cuda_stream=0),
        get_device_capability=lambda: (9, 0),
    )
    torch_mod.cuda = cuda_ns  # type: ignore[attr-defined]
    nn_mod = types.ModuleType("torch.nn")
    nn_mod.Module = object  # type: ignore[attr-defined]
    nn_func = types.ModuleType("torch.nn.functional")
    nn_mod.functional = nn_func  # type: ignore[attr-defined]
    torch_mod.nn = nn_mod  # type: ignore[attr-defined]

    triton_mod = types.ModuleType("triton")
    triton_mod.jit = lambda fn=None, **_kw: (fn if fn is not None else (lambda f: f))  # type: ignore[attr-defined]
    triton_mod.autotune = lambda **_kw: (lambda f: f)  # type: ignore[attr-defined]
    triton_mod.Config = lambda *a, **kw: (a, kw)  # type: ignore[attr-defined]
    triton_mod.cdiv = lambda a, b: (a + b - 1) // b  # type: ignore[attr-defined]
    triton_mod.next_power_of_2 = lambda n: 1 << max(0, (int(n) - 1)).bit_length()  # type: ignore[attr-defined]
    tl_mod = types.ModuleType("triton.language")
    tl_mod.constexpr = Any  # type: ignore[attr-defined]
    triton_mod.language = tl_mod  # type: ignore[attr-defined]

    _install("torch", torch_mod)
    _install("torch.nn", nn_mod)
    _install("torch.nn.functional", nn_func)
    _install("triton", triton_mod)
    _install("triton.language", tl_mod)

    # Ensure fresh imports of our modules under test
    for mod_name in (
        "sparseattn.decode.gdn_deferred_commit",
        "sparseattn.decode.sglang_qwen38_sparse",
    ):
        if mod_name in sys.modules:
            saved_modules[mod_name] = sys.modules.pop(mod_name)
        else:
            added_names.append(mod_name)

    try:
        yield torch_mod, _install
    finally:
        for name in added_names:
            sys.modules.pop(name, None)
        for name, mod in saved_modules.items():
            sys.modules[name] = mod


# ---------------------------------------------------------------------------
# 2. gdn_deferred_commit & gdn_verify_cuda.cu regression tests
# ---------------------------------------------------------------------------


def test_gdn_deferred_commit_tree_verify_fallback_and_replay_cuda_graph_hook() -> None:
    with _scoped_fake_torch_and_sglang() as (torch_mod, _install):
        # Build minimal fake sglang modules required by install_gdn_deferred_commit()
        calls: dict[str, list[Any]] = {
            "orig_verify": [],
            "orig_fold_commit": [],
            "orig_commit": [],
            "orig_replay_cg": [],
            "flush": [],
            "commit_deferred": [],
            "run_verify_deferred": [],
        }

        sglang_pkg = types.ModuleType("sglang")
        kernels_pkg = types.ModuleType("sglang.kernels")
        ops_pkg = types.ModuleType("sglang.kernels.ops")
        attn_pkg = types.ModuleType("sglang.kernels.ops.attention")
        fla_pkg = types.ModuleType("sglang.kernels.ops.attention.fla")
        gfold_mod = types.ModuleType("sglang.kernels.ops.attention.fla.gdn_replayssm_spec_fold")

        def _orig_fold_commit(**kw):
            calls["orig_fold_commit"].append(kw)

        gfold_mod.commit_gdn_replayssm_fold_after_verify = _orig_fold_commit  # type: ignore[attr-defined]

        srt_pkg = types.ModuleType("sglang.srt")
        layers_pkg = types.ModuleType("sglang.srt.layers")
        lattn_pkg = types.ModuleType("sglang.srt.layers.attention")
        linear_pkg = types.ModuleType("sglang.srt.layers.attention.linear")
        gb_mod = types.ModuleType("sglang.srt.layers.attention.linear.gdn_backend")

        class _FakeGDNAttnBackend:
            def _replayssm_fold_target_verify(self, **kw):
                calls["orig_verify"].append(kw)
                return "orig_verify_out"

            def init_forward_metadata(self, forward_batch):
                return "meta"

            def init_forward_metadata_replay_cuda_graph(
                self, bs, req_pool_indices, seq_lens, seq_lens_sum, encoder_lens, forward_mode, spec_info
            ):
                calls["orig_replay_cg"].append((bs, forward_mode))
                return "replay_meta"

        gb_mod.GDNAttnBackend = _FakeGDNAttnBackend  # type: ignore[attr-defined]

        mc_pkg = types.ModuleType("sglang.srt.mem_cache")
        mp_mod = types.ModuleType("sglang.srt.mem_cache.memory_pool")

        class _FakeMambaPool:
            def copy_from(self, src, dst):
                pass

            def clear_slots(self, idx):
                pass

            def clear(self):
                pass

            def get_cpu_copy(self, idx):
                pass

        mp_mod.MambaPool = _FakeMambaPool  # type: ignore[attr-defined]

        spec_pkg = types.ModuleType("sglang.srt.speculative")
        su_mod = types.ModuleType("sglang.srt.speculative.spec_utils")

        def _orig_commit(target_worker, batch, accept_lens, accept_index, draft_token_num):
            calls["orig_commit"].append(batch)
            # Upstream orig_commit lazily calls gfold.commit_gdn_replayssm_fold_after_verify!
            spec_state = target_worker.model_runner.req_to_token_pool.get_speculative_mamba2_params_all_layers()
            gfold_mod.commit_gdn_replayssm_fold_after_verify(
                spec_state=spec_state,
                state_batch_indices=batch.req_pool_indices,
                accept_lens=accept_lens,
                last_correct_step_indices=accept_lens,
            )

        su_mod.commit_mamba_states_after_verify = _orig_commit  # type: ignore[attr-defined]
        su_mod._verify_commit_step_indices = lambda **kw: (kw["accept_lens"], kw["accept_lens"])  # type: ignore[attr-defined]

        for name, mod in [
            ("sglang", sglang_pkg),
            ("sglang.kernels", kernels_pkg),
            ("sglang.kernels.ops", ops_pkg),
            ("sglang.kernels.ops.attention", attn_pkg),
            ("sglang.kernels.ops.attention.fla", fla_pkg),
            ("sglang.kernels.ops.attention.fla.gdn_replayssm_spec_fold", gfold_mod),
            ("sglang.srt", srt_pkg),
            ("sglang.srt.layers", layers_pkg),
            ("sglang.srt.layers.attention", lattn_pkg),
            ("sglang.srt.layers.attention.linear", linear_pkg),
            ("sglang.srt.layers.attention.linear.gdn_backend", gb_mod),
            ("sglang.srt.mem_cache", mc_pkg),
            ("sglang.srt.mem_cache.memory_pool", mp_mod),
            ("sglang.srt.speculative", spec_pkg),
            ("sglang.srt.speculative.spec_utils", su_mod),
        ]:
            _install(name, mod)

        import sparseattn.decode.gdn_deferred_commit as gdc

        # Stub out GPU kernel launchers so we can test the hook state machine purely on CPU
        gdc.flush_pending_gdn_slots = lambda pool, slots, null_block_id=-1: calls["flush"].append(slots.tolist())
        gdc.commit_deferred_after_verify = lambda **kw: calls["commit_deferred"].append(kw)
        gdc.run_verify_deferred = lambda **kw: (calls["run_verify_deferred"].append(kw), "deferred_out")[1]

        old_flag = os.environ.get("SGLANG_GDN_DEFERRED_COMMIT")
        os.environ["SGLANG_GDN_DEFERRED_COMMIT"] = "1"
        try:
            gdc._INSTALLED = False
            assert gdc.install_gdn_deferred_commit() is True

            # Set up fake mamba pool + spec_state
            spec_state = types.SimpleNamespace(
                temporal=_MiniTensor(shape=(2, 8, 4, 8, 8), dtype=_DTYPES["float32"]),
                replayssm_rawv=_MiniTensor(shape=(2, 8, 4, 4, 8), dtype=_DTYPES["bfloat16"]),
                replayssm_rawk=_MiniTensor(shape=(2, 8, 2, 4, 8), dtype=_DTYPES["bfloat16"]),
                replayssm_g=_MiniTensor(shape=(2, 8, 4, 4), dtype=_DTYPES["float32"]),
                replayssm_beta=_MiniTensor(shape=(2, 8, 4, 4), dtype=_DTYPES["float32"]),
            )

            class _Pool:
                replayssm_spec_fold = True
                replayssm_is_kda = False

                def get_speculative_mamba2_params_all_layers(self):
                    return spec_state

            mamba_pool = _Pool()
            st = gdc._get_or_init_deferred(mamba_pool)
            assert st is not None
            assert st.pending_parity.tolist() == [0] * 8

            req_pool = types.SimpleNamespace(
                mamba_pool=mamba_pool,
                get_speculative_mamba2_params_all_layers=lambda: spec_state,
                get_mamba_indices=lambda idx: idx,
                mamba2_layer_index=lambda lid: lid,
            )
            backend = _FakeGDNAttnBackend()
            backend.req_to_token_pool = req_pool
            backend.forward_metadata = types.SimpleNamespace(
                mamba_cache_indices=_MiniTensor([2, 5, 7, 1], dtype=_DTYPES["int32"])
            )
            layer = types.SimpleNamespace(layer_id=0, A_log=None, dt_bias=None)
            layer_cache = types.SimpleNamespace(
                replayssm_rawv=None, replayssm_rawk=None, replayssm_g=None, replayssm_beta=None
            )
            worker = types.SimpleNamespace(model_runner=types.SimpleNamespace(req_to_token_pool=req_pool))

            def _fmode(idle=False, verify=False):
                return types.SimpleNamespace(is_idle=lambda: idle, is_target_verify=lambda: verify)

            # Test A: Tree-verify fallback (retrieve_parent_token is not None)
            out = backend._replayssm_fold_target_verify(
                layer=layer,
                query=None,
                key=None,
                value=None,
                a=None,
                b=None,
                layer_cache=layer_cache,
                ssm_states=spec_state.temporal,
                cache_indices=_MiniTensor([2, 5]),
                query_start_loc=None,
                retrieve_parent_token=_MiniTensor([0, 1]),
            )
            assert out == "orig_verify_out"
            assert calls["flush"][-1] == [2, 5]
            assert len(calls["orig_verify"]) == 1

            tree_batch = types.SimpleNamespace(
                forward_mode=_fmode(verify=True),
                req_pool_indices=_MiniTensor([2, 5]),
                mamba_track_indices=None,
                spec_info=None,
            )
            su_mod.commit_mamba_states_after_verify(
                worker, tree_batch, _MiniTensor([2, 3]), _MiniTensor([0, 1]), 4
            )
            # Both commit_mamba_states_after_verify AND nested gfold.commit must delegate to orig!
            assert len(calls["orig_commit"]) == 1
            assert len(calls["orig_fold_commit"]) == 1
            assert len(calls["commit_deferred"]) == 0
            assert st.pending_parity.tolist() == [0] * 8
            assert st.last_verify_used_fallback is False

            # Test B: CUDA-graph replay tree-verify (no Python verify call, identified via batch.spec_info.topk > 1)
            cg_tree_batch = types.SimpleNamespace(
                forward_mode=_fmode(verify=True),
                req_pool_indices=_MiniTensor([2, 5]),
                mamba_track_indices=None,
                spec_info=types.SimpleNamespace(topk=2, retrieve_parent_token=None),
            )
            su_mod.commit_mamba_states_after_verify(
                worker, cg_tree_batch, _MiniTensor([2, 3]), _MiniTensor([0, 1]), 4
            )
            assert len(calls["orig_commit"]) == 2
            assert len(calls["orig_fold_commit"]) == 2
            assert len(calls["commit_deferred"]) == 0
            assert st.pending_parity.tolist() == [0] * 8

            # Test C: Subsequent linear verify resumes deferred commit cleanly
            out_lin = backend._replayssm_fold_target_verify(
                layer=layer,
                query=None,
                key=None,
                value=None,
                a=None,
                b=None,
                layer_cache=layer_cache,
                ssm_states=spec_state.temporal,
                cache_indices=_MiniTensor([2, 5]),
                query_start_loc=None,
                retrieve_parent_token=None,
            )
            assert out_lin == "deferred_out"
            lin_batch = types.SimpleNamespace(
                forward_mode=_fmode(verify=True),
                req_pool_indices=_MiniTensor([2, 5]),
                mamba_track_indices=None,
                spec_info=types.SimpleNamespace(topk=1, retrieve_parent_token=None),
            )
            su_mod.commit_mamba_states_after_verify(
                worker, lin_batch, _MiniTensor([2, 3]), _MiniTensor([0, 1]), 4
            )
            assert len(calls["commit_deferred"]) == 1

            # Test D: init_forward_metadata_replay_cuda_graph flushes active slots on DECODE replay,
            # does NOT flush on linear TARGET_VERIFY or IDLE replay, and flushes on tree TARGET_VERIFY!
            calls["flush"].clear()
            backend.init_forward_metadata_replay_cuda_graph(
                2, _MiniTensor([2, 5]), None, 0, None, _fmode(verify=False), None
            )
            assert calls["flush"] == [[2, 5]]

            calls["flush"].clear()
            backend.init_forward_metadata_replay_cuda_graph(
                2, _MiniTensor([2, 5]), None, 0, None, _fmode(verify=True), types.SimpleNamespace(topk=1)
            )
            assert calls["flush"] == []

            calls["flush"].clear()
            backend.init_forward_metadata_replay_cuda_graph(
                2, _MiniTensor([2, 5]), None, 0, None, _fmode(idle=True), None
            )
            assert calls["flush"] == []

            calls["flush"].clear()
            backend.init_forward_metadata_replay_cuda_graph(
                2, _MiniTensor([2, 5]), None, 0, None, _fmode(verify=True), types.SimpleNamespace(topk=2)
            )
            assert calls["flush"] == [[2, 5]]
        finally:
            if old_flag is None:
                os.environ.pop("SGLANG_GDN_DEFERRED_COMMIT", None)
            else:
                os.environ["SGLANG_GDN_DEFERRED_COMMIT"] = old_flag


def test_gdn_verify_cuda_source_has_max_s_and_max_seq_len_guards() -> None:
    cu_src = (REPO_ROOT / "sparseattn" / "decode" / "gdn_verify_cuda.cu").read_text(encoding="utf-8")
    assert "constexpr int MAX_S_V4 = 8;" in cu_src
    assert "constexpr int MAX_S_V6 = 4;" in cu_src
    assert "const bool is_v6 = (cfg < 0 || cfg >= 6);" in cu_src
    assert "MAX_C <= 0 || MAX_C > max_s" in cu_src
    assert "max_seq_len < 0 || max_seq_len > max_s" in cu_src
    assert "return (int)cudaErrorInvalidValue;" in cu_src
    assert 'extern "C" int launch_gdn_verify_deferred_cuda_checked(' in cu_src
    assert 'extern "C" int launch_gdn_verify_deferred_cuda(' in cu_src
    # Both V4 and V6 device kernels trap instead of silently leaving output uninitialized
    assert cu_src.count("if (seq_len > MAX_S || n_pend > MAX_S) {\n        __trap();\n    }") == 2


# ---------------------------------------------------------------------------
# 3. sglang_qwen38_sparse.py regression tests
# ---------------------------------------------------------------------------


def test_sglang_qwen38_sparse_schedule_guard_recursive_record_stream_and_bounds() -> None:
    with _scoped_fake_torch_and_sglang() as (_torch_mod, _install):
        import sparseattn.decode.sglang_qwen38_sparse as sq

        attn_layers = tuple(range(3, 64, 4))  # 3, 7, 11, ...
        leader = types.SimpleNamespace(layer_id=11, _sparse_pair_id=2)

        # 3A: CRITICAL #3 — _build_sync_schedule_for_layer MUST reject num_w7 < 1 (no silent 0-slice scoring!)
        for bad_mode, lid, offset in [
            ("ar", 11, 1),
            ("gdn_ar", 11, 1),
            ("post_gdn", 11, 1),
            ("ar7", 1, 1),
            ("s3_ar", 4, 1),           # start_l=3 in attn_layers -> num_w7=0
            ("s3_ar_early_topk", 4, 1),  # start_l=3 in attn_layers -> 0 w7 slices placed
        ]:
            with pytest.raises(ValueError, match="need >= 1 scoring slice"):
                sq._build_sync_schedule_for_layer(bad_mode, lid, offset, attn_layers, leader)

        # Valid schedules must pass with num_w7 >= 1 and exact w7 count
        for ok_mode, lid, offset, exp_w7 in [
            ("s1_ar", 11, 1, 1),
            ("ar", 11, 2, 2),
            ("gdn_ar", 11, 3, 2),
            ("s3_ar", 11, 3, 5),
        ]:
            sched = sq._build_sync_schedule_for_layer(ok_mode, lid, offset, attn_layers, leader)
            w7s = [v for v in sched.values() if v[1] == "w7"]
            assert len(w7s) == exp_w7
            assert all(v[3] == exp_w7 and v[3] >= 1 for v in sched.values())

        # 3B: MEDIUM #14 — _record_stream_recursive records stream on ALL leaf tensors in nested tuples/lists
        bf16_o = _MiniTensor(tag="bf16_o")
        q_o = _MiniTensor(tag="q_o")
        s_o = _MiniTensor(tag="s_o")
        residual = _MiniTensor(tag="residual")
        extra_t = _MiniTensor(tag="extra")
        nested = ((bf16_o, q_o, s_o), residual, [extra_t, None, "non_tensor"])
        fake_stream = object()
        sq._record_stream_recursive(nested, fake_stream)
        for t in (bf16_o, q_o, s_o, residual, extra_t):
            assert t.recorded_streams == [fake_stream], f"Missing record_stream on {t.tag}"

        # 3C: Researcher I P1 — _zero_valid_req_slots masks -1 and >= cap_r without clobbering slot 0
        valid_buf = _MiniTensor([111, 222, 333, 444], dtype=_DTYPES["int32"])
        sq._zero_valid_req_slots(valid_buf, _MiniTensor([-1, 2, 99], dtype=_DTYPES["int32"]), bs=3)
        assert valid_buf.tolist() == [111, 222, 0, 444]

        # When slot 0 IS genuinely in the batch alongside -1, slot 0 IS zeroed
        sq._zero_valid_req_slots(valid_buf, _MiniTensor([0, -1], dtype=_DTYPES["int32"]), bs=2)
        assert valid_buf.tolist() == [0, 222, 0, 444]

        # 3D: 20-bit max_ctx_len guard in ensure_static_pools
        st = sq._STATE
        with pytest.raises(ValueError, match="20-bit packed key_pos limit"):
            st.ensure_static_pools(
                total_kv_slots=1024,
                max_bs=4,
                max_ctx_len=(1 << 20) + 1,
                dev="cpu",
            )


def test_sglang_qwen38_sparse_source_invariants_mqa_dispatch_and_hiding_table() -> None:
    src = (REPO_ROOT / "sparseattn" / "decode" / "sglang_qwen38_sparse.py").read_text(encoding="utf-8")
    # CRITICAL #3 runtime check in _dispatch_sync_window
    assert 'if int(job["num_w7"]) < 1 or int(job["slices_completed"]) != int(job["num_w7"]):' in src
    # HIGH #10 _dg_mqa_max_sink_local_kernel sums over HEAD_SPLITS per query q then maxes over Q_PER_REQ
    assert "HEAD_SPLITS: tl.constexpr = 1," in src
    assert "for q in tl.static_range(0, Q_PER_REQ):" in src
    assert "causal = (offs <= pos_start + q) if Q_PER_REQ > 1 else m" in src
    assert "for hs in tl.static_range(1, HEAD_SPLITS):" in src
    assert "HEAD_SPLITS=head_splits," in src
    # MEDIUM #14 _run_on_ar_green calls _record_stream_recursive
    assert "_record_stream_recursive(res, cur_s)" in src
    # Researcher I P1 _hiding_recent_table MAX_REQS_CAP guard & no remaining clamp(0, cap_r - 1) clobbering
    assert "in_req = (r >= 0) & (r < MAX_REQS_CAP)" in src
    assert "clamp(0, cap_r - 1)" not in src.split("def _zero_valid_req_slots", 1)[1].split(
        "def _can_defer_k_scatter_for_layer", 1
    )[1]
