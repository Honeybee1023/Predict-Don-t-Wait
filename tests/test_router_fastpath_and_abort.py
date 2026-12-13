#!/usr/bin/env python3
"""Tests for:
  1. StickyRouter incremental per-message cached token counting fast path,
     asyncio.to_thread exact fallback, overflow clamping parity near 262,144,
     100-message conversation microbenchmark, and /stats latency telemetry.
  2. run_slot1_sglang_tb21_x2.py CLI defaults (--tokenizer-worker-num 8,
     --max-running-requests 36, --auto-abort-on-fatal), SGLang argv builder,
     and final_summary enrichment.
  3. Bounded auto-abort circuit breaker (disabled by default, non-fatal alerts
     ignored, transient 1-sample alert resets counter, sustained fatal alert
     fires abort with exact structured fatal_abort_report schema).
"""

from __future__ import annotations

import asyncio
import importlib.machinery
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import time
import types
import unittest

import aiohttp
from aiohttp import web

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"


def _load_script_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


if "transformers" not in sys.modules and importlib.util.find_spec("transformers") is None:
    _tf_stub = types.ModuleType("transformers")
    _tf_stub.__spec__ = importlib.machinery.ModuleSpec("transformers", None)

    class _StubAutoTokenizer:
        @staticmethod
        def from_pretrained(*_a, **_kw):
            raise RuntimeError("AutoTokenizer.from_pretrained should be mocked in offline unit tests")

    _tf_stub.AutoTokenizer = _StubAutoTokenizer  # type: ignore[attr-defined]
    sys.modules["transformers"] = _tf_stub

router_mod = _load_script_module("local_sticky_openai_router", SCRIPTS_DIR / "local_sticky_openai_router.py")
runner_mod = _load_script_module("run_slot1_sglang_tb21_x2", SCRIPTS_DIR / "run_slot1_sglang_tb21_x2.py")


class _RealisticMockTokenizer:
    """Deterministic tokenizer mimicking Qwen3 ChatML framing + per-call counters."""

    def __init__(self, *, exact_delay_s: float = 0.0, framing_per_msg: int = 8, base_framing: int = 12) -> None:
        self.encode_calls = 0
        self.apply_chat_template_calls = 0
        self.exact_delay_s = exact_delay_s
        self.framing_per_msg = framing_per_msg
        self.base_framing = base_framing

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        self.encode_calls += 1
        if not text:
            return []
        # Deterministic word-level tokenization (1 token per whitespace-separated word)
        n = len(text.split())
        return list(range(n))

    def apply_chat_template(
        self,
        msgs: list[dict],
        tokenize: bool = True,
        add_generation_prompt: bool = True,
        tools=None,
        **_kw,
    ) -> list[int]:
        self.apply_chat_template_calls += 1
        if self.exact_delay_s > 0:
            time.sleep(self.exact_delay_s)
        total = self.base_framing if add_generation_prompt else 4
        for m in msgs:
            total += self.framing_per_msg
            ct = m.get("content") or ""
            if not isinstance(ct, str):
                ct = json.dumps(ct, sort_keys=True)
            total += len(ct.split())
            rc = m.get("reasoning_content") or m.get("reasoning") or ""
            total += len(str(rc).split())
            tc = m.get("tool_calls")
            if tc:
                total += len(json.dumps(tc, sort_keys=True).split()) + 8 * (len(tc) if isinstance(tc, list) else 1)
        if tools:
            ts = json.dumps(tools, sort_keys=True)
            total += len(ts.split()) + 16 * (len(tools) if isinstance(tools, list) else 1)
        return list(range(total))


def _make_words(n: int, prefix: str = "tok") -> str:
    return " ".join(f"{prefix}{i}" for i in range(n))


class TestRouterFastPathAndClamping(unittest.TestCase):
    def _make_router(self, td: Path, tokenizer, *, max_model_len: int = 262144, backend_url: str = "http://127.0.0.1:1"):
        return router_mod.StickyRouter(
            backends=[backend_url],
            backend_type="sglang",
            history_think_mode="field",
            tokenizer_path="unused",
            served_name="qwen38-27b",
            stats_out=td / "stats.json",
            calls_jsonl=td / "calls.jsonl",
            max_model_len=max_model_len,
            tokenizer=tokenizer,
        )

    def test_exact_overflow_clamping_parity_near_262144(self) -> None:
        """Sweep prompt lengths across fast-path and exact-fallback regimes near 262,144.
        Verify exact clamping parity and ZERO under-clamping across every case.
        """
        async def _run() -> None:
            with tempfile.TemporaryDirectory() as td:
                tok = _RealisticMockTokenizer()
                rtr = self._make_router(Path(td), tok, max_model_len=262144)
                try:
                    # (prompt_words, req_max_tokens, expect_exact_fallback)
                    # Note: 0.92 * 262144 = 241172; default clamp threshold for max_tokens=32768 is 262144-32768-64 = 229312.
                    cases = [
                        (120_000, 32768, False),  # Well below 0.92*262K -> fast path
                        (180_000, 32768, False),  # Below 0.92*262K -> fast path
                        (198_000, 32768, False),  # Below 0.92*262K & safe headroom -> fast path
                        (242_000, 1024, True),    # > 0.92*262K -> exact fallback even with small max_tokens
                        (229_250, 32768, True),   # Just below clamp boundary -> exact fallback
                        (229_312, 32768, True),   # Right at clamp boundary -> exact fallback
                        (235_000, 32768, True),   # Must clamp to exact avail
                        (250_000, 32768, True),   # Must clamp to exact avail
                        (261_900, 32768, True),   # Near hard overflow -> clamp tightly
                        (262_050, 32768, True),   # Exact avail ~54 >= 16 -> clamp tightly
                        (115_000, 150_000, True), # Below 0.75*262K, but large max_tokens forces exact fallback & clamp!
                    ]
                    for n_words, req_max, expect_exact in cases:
                        msgs = [
                            {"role": "system", "content": "you are a coding agent"},
                            {"role": "user", "content": _make_words(n_words, prefix=f"w{n_words}_")},
                        ]
                        body = {"messages": msgs, "max_tokens": req_max}

                        exact_before = tok.apply_chat_template_calls
                        clamped, counted = await rtr._clamp_max_tokens_if_needed(body)
                        exact_delta = tok.apply_chat_template_calls - exact_before

                        # Compute reference exact prompt length & expected clamp directly
                        ref_exact = rtr._tokenize_sync({"messages": msgs})
                        ref_avail = 262144 - ref_exact - 64
                        ref_should_clamp = ref_avail >= 16 and req_max > ref_avail
                        ref_max_after = ref_avail if ref_should_clamp else req_max

                        self.assertEqual(
                            exact_delta > 0,
                            expect_exact,
                            f"n_words={n_words}, req_max={req_max}: expected exact={expect_exact}, got delta={exact_delta}",
                        )
                        self.assertEqual(
                            clamped,
                            ref_should_clamp,
                            f"Clamping mismatch at n_words={n_words}, req_max={req_max}",
                        )
                        self.assertEqual(
                            body["max_tokens"],
                            ref_max_after,
                            f"Clamped max_tokens mismatch at n_words={n_words}, req_max={req_max}",
                        )
                        if ref_avail >= 16:
                            # CRITICAL INVARIANT: never under-clamp (would cause backend 400!)
                            self.assertLessEqual(
                                ref_exact + body["max_tokens"] + 64,
                                262144,
                                f"UNDER-CLAMPED at n_words={n_words}, req_max={req_max}!",
                            )
                        self.assertGreater(counted, 0)
                finally:
                    rtr._calls_fp.close()
                    rtr.tok_pool.shutdown(wait=False)

        asyncio.run(_run())

    def test_cache_invalidation_on_message_edit_and_tool_calls(self) -> None:
        """Mutating role, content, reasoning_content, or tool_calls must produce a new cache key."""
        async def _run() -> None:
            with tempfile.TemporaryDirectory() as td:
                tok = _RealisticMockTokenizer()
                rtr = self._make_router(Path(td), tok, max_model_len=262144)
                try:
                    m1 = {"role": "user", "content": _make_words(500, "a")}
                    m2 = {
                        "role": "assistant",
                        "content": _make_words(300, "b"),
                        "reasoning_content": _make_words(400, "r"),
                        "tool_calls": [{"id": "c1", "function": {"name": "bash", "arguments": '{"cmd": "ls -la"}'}}],
                    }
                    b1 = {"messages": [m1, m2], "max_tokens": 32768}
                    _, est1 = await rtr._clamp_max_tokens_if_needed(b1)
                    enc_after_1 = tok.encode_calls

                    # Identical messages -> 100% cache hit, zero new encode calls
                    _, est2 = await rtr._clamp_max_tokens_if_needed({"messages": [dict(m1), dict(m2)], "max_tokens": 32768})
                    self.assertEqual(est1, est2)
                    self.assertEqual(tok.encode_calls, enc_after_1)

                    # Edit tool_calls -> cache miss for m2 only
                    m2_edited = dict(m2)
                    m2_edited["tool_calls"] = [
                        {"id": "c1", "function": {"name": "bash", "arguments": '{"cmd": "echo one two three four five"}'}}
                    ]
                    _, est3 = await rtr._clamp_max_tokens_if_needed({"messages": [m1, m2_edited], "max_tokens": 32768})
                    self.assertGreater(tok.encode_calls, enc_after_1)
                    self.assertGreater(est3, est1)
                finally:
                    rtr._calls_fp.close()
                    rtr.tok_pool.shutdown(wait=False)

        asyncio.run(_run())

    def test_exact_fallback_does_not_block_event_loop(self) -> None:
        """Verify slow exact apply_chat_template runs in worker thread via asyncio.to_thread."""
        async def _run() -> None:
            with tempfile.TemporaryDirectory() as td:
                tok = _RealisticMockTokenizer(exact_delay_s=0.12)
                rtr = self._make_router(Path(td), tok, max_model_len=4096)
                try:
                    # Trigger exact fallback (> 0.75 * 4096 = 3072)
                    body = {
                        "messages": [{"role": "user", "content": _make_words(3500, "z")}],
                        "max_tokens": 1024,
                    }
                    ticks = 0

                    async def _heartbeat() -> None:
                        nonlocal ticks
                        for _ in range(5):
                            await asyncio.sleep(0.015)
                            ticks += 1

                    res, _ = await asyncio.gather(
                        rtr._clamp_max_tokens_if_needed(body),
                        _heartbeat(),
                    )
                    clamped, exact_pt = res
                    self.assertTrue(clamped)
                    self.assertGreater(exact_pt, 3500)
                    # Heartbeat must complete concurrently while apply_chat_template sleeps in worker thread
                    self.assertEqual(ticks, 5)
                    self.assertEqual(tok.apply_chat_template_calls, 1)
                finally:
                    rtr._calls_fp.close()
                    rtr.tok_pool.shutdown(wait=False)

        asyncio.run(_run())

    def test_microbenchmark_100_message_long_conversation_speedup(self) -> None:
        """Benchmark incremental fast path vs full-history apply_chat_template on 100-message (~150K-token) conversation."""
        async def _run() -> None:
            with tempfile.TemporaryDirectory() as td:
                tok = _RealisticMockTokenizer()
                rtr = self._make_router(Path(td), tok, max_model_len=262144)
                try:
                    # Build 95 historical messages (~1,400 tokens each -> ~133K tokens)
                    history = [
                        {
                            "role": "user" if i % 2 == 0 else "assistant",
                            "content": _make_words(1400, prefix=f"m{i}_"),
                        }
                        for i in range(95)
                    ]
                    # Warm the per-message cache on turn 95
                    await rtr._clamp_max_tokens_if_needed({"messages": list(history), "max_tokens": 32768})
                    self.assertEqual(tok.apply_chat_template_calls, 0)

                    # Measure 10 incremental turns (turns 96..105, adding 1 new 1,400-token message per turn)
                    # Deserialize fresh JSON per turn so strings are newly allocated just like real HTTP requests.
                    fast_times_ms: list[float] = []
                    exact_times_ms: list[float] = []
                    cur_msgs = list(history)
                    for step in range(10):
                        cur_msgs.append(
                            {
                                "role": "user" if step % 2 == 0 else "assistant",
                                "content": _make_words(1400, prefix=f"inc{step}_"),
                            }
                        )
                        raw_json = json.dumps(cur_msgs)
                        body_fast = {"messages": json.loads(raw_json), "max_tokens": 32768}
                        t0 = time.perf_counter()
                        await rtr._clamp_max_tokens_if_needed(body_fast)
                        fast_times_ms.append((time.perf_counter() - t0) * 1000.0)

                        body_exact = {"messages": json.loads(raw_json), "max_tokens": 32768}
                        t1 = time.perf_counter()
                        await asyncio.to_thread(rtr._tokenize_sync, body_exact)
                        exact_times_ms.append((time.perf_counter() - t1) * 1000.0)

                    mean_fast_ms = sum(fast_times_ms) / len(fast_times_ms)
                    mean_exact_ms = sum(exact_times_ms) / len(exact_times_ms)
                    speedup = mean_exact_ms / max(1e-6, mean_fast_ms)
                    print(
                        f"\n[bench] 100-msg (~145K tok) turn latency: "
                        f"fast_path={mean_fast_ms:.2f}ms vs exact_apply_chat_template={mean_exact_ms:.2f}ms "
                        f"({speedup:.1f}x speedup)",
                        flush=True,
                    )
                    # Fast path should avoid all apply_chat_template calls during fast turns
                    self.assertEqual(tok.apply_chat_template_calls, 10)  # only the 10 explicit exact baseline calls
                    self.assertGreater(speedup, 5.0, f"Expected >5x speedup, got {speedup:.2f}x")
                finally:
                    rtr._calls_fp.close()
                    rtr.tok_pool.shutdown(wait=False)

        asyncio.run(_run())

    def test_http_stats_exposes_tok_count_latency_and_hit_fallback_fields(self) -> None:
        """End-to-end HTTP test verifying /stats exposes all 5 tok_count telemetry fields and /reset_stats clears them."""
        async def _run() -> None:
            with tempfile.TemporaryDirectory() as td:
                td_p = Path(td)
                seen_max_tokens: list[int] = []

                async def backend_chat(request: web.Request) -> web.Response:
                    body = await request.json()
                    seen_max_tokens.append(int(body.get("max_tokens") or 0))
                    return web.json_response(
                        {
                            "choices": [
                                {
                                    "message": {"role": "assistant", "content": "ok"},
                                    "finish_reason": "stop",
                                }
                            ],
                            "usage": {"prompt_tokens": 1000, "completion_tokens": 10},
                        }
                    )

                b_app = web.Application()
                b_app.router.add_post("/v1/chat/completions", backend_chat)
                b_runner = web.AppRunner(b_app)
                await b_runner.setup()
                b_site = web.TCPSite(b_runner, "127.0.0.1", 0)
                await b_site.start()
                b_port = b_site._server.sockets[0].getsockname()[1]

                tok = _RealisticMockTokenizer()
                rtr = self._make_router(td_p, tok, max_model_len=8192, backend_url=f"http://127.0.0.1:{b_port}")
                rtr.default_max_tokens = 2048
                r_app = web.Application()
                r_app.on_startup.append(rtr.start_session)
                r_app.on_cleanup.append(rtr.close_session)
                r_app.router.add_get("/stats", rtr.handle_stats)
                r_app.router.add_post("/reset_stats", rtr.handle_reset_stats)
                r_app.router.add_post("/v1/chat/completions", rtr.handle_chat_completions)
                r_runner = web.AppRunner(r_app)
                await r_runner.setup()
                r_site = web.TCPSite(r_runner, "127.0.0.1", 0)
                await r_site.start()
                r_port = r_site._server.sockets[0].getsockname()[1]

                try:
                    async with aiohttp.ClientSession() as cli:
                        base = f"http://127.0.0.1:{r_port}"
                        # 1. Fast-path hit: ~4000 tokens (< 0.75 * 8192 = 6144; 4000+2048+64+409 < 8192)
                        msg_fast = [{"role": "user", "content": _make_words(3500, "fp")}]
                        async with cli.post(f"{base}/v1/chat/completions", json={"messages": msg_fast}) as r1:
                            self.assertEqual(r1.status, 200)
                        # 2. Second fast-path hit (cached!)
                        async with cli.post(f"{base}/v1/chat/completions", json={"messages": msg_fast}) as r2:
                            self.assertEqual(r2.status, 200)
                        # 3. Exact fallback + clamp: ~6800 tokens (> 0.75 * 8192 = 6144, avail ~1300 < 2048)
                        msg_exact = [{"role": "user", "content": _make_words(6800, "ex")}]
                        async with cli.post(f"{base}/v1/chat/completions", json={"messages": msg_exact}) as r3:
                            self.assertEqual(r3.status, 200)

                        async with cli.get(f"{base}/stats") as rs:
                            stats = await rs.json()

                        for field in (
                            "tok_count_ms_p50",
                            "tok_count_ms_p95",
                            "tok_count_calls",
                            "tok_count_fastpath_hits",
                            "tok_count_exact_fallbacks",
                        ):
                            self.assertIn(field, stats, f"Missing /stats field: {field}")

                        self.assertEqual(stats["tok_count_calls"], 3)
                        self.assertEqual(stats["tok_count_fastpath_hits"], 2)
                        self.assertEqual(stats["tok_count_exact_fallbacks"], 1)
                        self.assertGreaterEqual(stats["tok_count_ms_p50"], 0.0)
                        self.assertGreaterEqual(stats["tok_count_ms_p95"], stats["tok_count_ms_p50"])
                        self.assertEqual(stats["clamped_max_tokens_calls"], 1)
                        # Verify backend saw unclamped 2048 for first 2 and clamped < 2048 for 3rd
                        self.assertEqual(seen_max_tokens[0], 2048)
                        self.assertEqual(seen_max_tokens[1], 2048)
                        self.assertLess(seen_max_tokens[2], 2048)

                        # Reset clears all 5 telemetry fields
                        async with cli.post(f"{base}/reset_stats") as rr:
                            self.assertEqual(rr.status, 200)
                        async with cli.get(f"{base}/stats") as rs2:
                            stats2 = await rs2.json()
                        self.assertEqual(stats2["tok_count_calls"], 0)
                        self.assertEqual(stats2["tok_count_fastpath_hits"], 0)
                        self.assertEqual(stats2["tok_count_exact_fallbacks"], 0)
                        self.assertEqual(stats2["tok_count_ms_p50"], 0.0)
                        self.assertEqual(stats2["tok_count_ms_p95"], 0.0)
                finally:
                    await r_runner.cleanup()
                    await b_runner.cleanup()

        asyncio.run(_run())


class TestRunnerCLIAndSGLangArgv(unittest.TestCase):
    def test_cli_defaults_for_throughput_levers_and_auto_abort(self) -> None:
        ap = runner_mod.build_arg_parser()
        args = ap.parse_args(["--arm-name", "test_arm"])
        self.assertEqual(args.tokenizer_worker_num, 8)
        self.assertEqual(args.max_running_requests, 36)
        self.assertFalse(args.auto_abort_on_fatal)
        self.assertEqual(
            args.fatal_alerts,
            "err_storm,backend_5xx_or_infra,cache_hit_collapse,host_load_overload",
        )
        self.assertEqual(args.fatal_grace_samples, 2)

    def test_sglang_argv_builder_includes_and_omits_levers(self) -> None:
        ap = runner_mod.build_arg_parser()
        # Default: both levers passed
        args_default = ap.parse_args(["--arm-name", "test_arm"])
        argv_default = runner_mod.build_sglang_argv(args_default, tp_size=4)
        idx_tw = argv_default.index("--tokenizer-worker-num")
        self.assertEqual(argv_default[idx_tw + 1], "8")
        idx_mr = argv_default.index("--max-running-requests")
        self.assertEqual(argv_default[idx_mr + 1], "36")

        # Custom values
        args_custom = ap.parse_args(
            ["--arm-name", "test_arm", "--tokenizer-worker-num", "12", "--max-running-requests", "28"]
        )
        argv_custom = runner_mod.build_sglang_argv(args_custom, tp_size=4)
        self.assertEqual(argv_custom[argv_custom.index("--tokenizer-worker-num") + 1], "12")
        self.assertEqual(argv_custom[argv_custom.index("--max-running-requests") + 1], "28")

        # Zero disables passing flags to SGLang
        args_zero = ap.parse_args(
            ["--arm-name", "test_arm", "--tokenizer-worker-num", "0", "--max-running-requests", "0"]
        )
        argv_zero = runner_mod.build_sglang_argv(args_zero, tp_size=4)
        self.assertNotIn("--tokenizer-worker-num", argv_zero)
        self.assertNotIn("--max-running-requests", argv_zero)
        self.assertNotIn("--disable-prefill-cuda-graph", argv_zero)

        # Sparse checkpoint automatically disables prefill CUDA graph (and never duplicates)
        args_sparse = ap.parse_args(
            ["--arm-name", "test_arm", "--env-kv", "SGLANG_QWEN38_SPARSE_CKPT=/tmp/ckpt.pt"]
        )
        argv_sparse = runner_mod.build_sglang_argv(args_sparse, tp_size=4)
        self.assertEqual(argv_sparse.count("--disable-prefill-cuda-graph"), 1)
        self.assertEqual(argv_sparse[argv_sparse.index("--attention-backend") + 1], "fa3")
        args_sparse_dup = ap.parse_args(
            [
                "--arm-name",
                "test_arm",
                "--env-kv",
                "SGLANG_QWEN38_SPARSE_CKPT=/tmp/ckpt.pt",
                "--sglang-extra-arg=--disable-prefill-cuda-graph",
            ]
        )
        argv_sparse_dup = runner_mod.build_sglang_argv(args_sparse_dup, tp_size=4)
        self.assertEqual(argv_sparse_dup.count("--disable-prefill-cuda-graph"), 1)

        # Native UnifiedRadixCache --mamba-max-states-per-path passthrough & dedup
        self.assertNotIn("--mamba-max-states-per-path", argv_default)
        args_mamba_cap = ap.parse_args(
            ["--arm-name", "test_arm", "--mamba-max-states-per-path", "1"]
        )
        argv_mamba_cap = runner_mod.build_sglang_argv(args_mamba_cap, tp_size=4)
        idx_mc = argv_mamba_cap.index("--mamba-max-states-per-path")
        self.assertEqual(argv_mamba_cap[idx_mc + 1], "1")
        args_mamba_cap_dup = ap.parse_args(
            [
                "--arm-name",
                "test_arm",
                "--mamba-max-states-per-path",
                "1",
                "--sglang-extra-arg=--mamba-max-states-per-path=2",
            ]
        )
        argv_mamba_cap_dup = runner_mod.build_sglang_argv(args_mamba_cap_dup, tp_size=4)
        self.assertNotIn("--mamba-max-states-per-path", argv_mamba_cap_dup)
        self.assertIn("--mamba-max-states-per-path=2", argv_mamba_cap_dup)

    def test_enrich_final_summary_merges_throughput_levers(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "final_summary.json"
            p.write_text(json.dumps({"arm": "a1", "avg_at_5_pct": 55.1}), encoding="utf-8")
            out = runner_mod.enrich_final_summary(
                p,
                {
                    "tokenizer_worker_num": 8,
                    "max_running_requests": 36,
                    "aborted_by_patrol": False,
                },
            )
            disk = json.loads(p.read_text(encoding="utf-8"))
            self.assertEqual(out, disk)
            self.assertEqual(disk["avg_at_5_pct"], 55.1)
            self.assertEqual(disk["tokenizer_worker_num"], 8)
            self.assertEqual(disk["max_running_requests"], 36)
            self.assertFalse(disk["aborted_by_patrol"])


class TestAutoAbortCircuitBreaker(unittest.TestCase):
    def setUp(self) -> None:
        self.fatal_set = runner_mod.parse_fatal_alerts(runner_mod.DEFAULT_FATAL_ALERTS)

    def test_disabled_by_default_never_aborts(self) -> None:
        streaks: dict[str, int] = {}
        for _ in range(10):
            res = runner_mod.update_fatal_abort_tracker(
                fatal_streaks=streaks,
                health_alerts=["err_storm", "backend_5xx_or_infra"],
                fatal_alerts=self.fatal_set,
                grace_samples=2,
                enabled=False,
            )
            self.assertFalse(res["should_abort"])
            self.assertIsNone(res["abort_reason"])
            self.assertFalse(res["enabled"])

    def test_non_fatal_alerts_never_abort(self) -> None:
        streaks: dict[str, int] = {}
        non_fatal = ["router_gpu_stall", "kv_pressure_cliff", "length_trunc_storm", "timeout_spike"]
        for _ in range(10):
            res = runner_mod.update_fatal_abort_tracker(
                fatal_streaks=streaks,
                health_alerts=non_fatal,
                fatal_alerts=self.fatal_set,
                grace_samples=2,
                enabled=True,
            )
            self.assertFalse(res["should_abort"])
            self.assertEqual(res["triggered_alerts"], [])
            self.assertEqual(res["active_fatal_alerts"], [])

    def test_transient_one_sample_alert_resets_counter(self) -> None:
        streaks: dict[str, int] = {}
        # Sample 1: fatal alert fires once -> streak=1, must NOT abort
        r1 = runner_mod.update_fatal_abort_tracker(
            fatal_streaks=streaks,
            health_alerts=["err_storm"],
            fatal_alerts=self.fatal_set,
            grace_samples=2,
            enabled=True,
        )
        self.assertFalse(r1["should_abort"])
        self.assertEqual(streaks["err_storm"], 1)

        # Sample 2: alert clears -> streak resets to 0
        r2 = runner_mod.update_fatal_abort_tracker(
            fatal_streaks=streaks,
            health_alerts=[],
            fatal_alerts=self.fatal_set,
            grace_samples=2,
            enabled=True,
        )
        self.assertFalse(r2["should_abort"])
        self.assertEqual(streaks["err_storm"], 0)

        # Sample 3: another single-sample blip -> streak=1 again, still must NOT abort
        r3 = runner_mod.update_fatal_abort_tracker(
            fatal_streaks=streaks,
            health_alerts=["err_storm"],
            fatal_alerts=self.fatal_set,
            grace_samples=2,
            enabled=True,
        )
        self.assertFalse(r3["should_abort"])
        self.assertEqual(streaks["err_storm"], 1)

    def test_sustained_fatal_alert_fires_abort_and_builds_structured_report(self) -> None:
        streaks: dict[str, int] = {}
        # Sample 1: active -> grace not met yet
        r1 = runner_mod.update_fatal_abort_tracker(
            fatal_streaks=streaks,
            health_alerts=["cache_hit_collapse", "router_gpu_stall"],
            fatal_alerts=self.fatal_set,
            grace_samples=2,
            enabled=True,
        )
        self.assertFalse(r1["should_abort"])
        self.assertEqual(streaks["cache_hit_collapse"], 1)

        # Sample 2: still active -> fires abort!
        r2 = runner_mod.update_fatal_abort_tracker(
            fatal_streaks=streaks,
            health_alerts=["cache_hit_collapse", "router_gpu_stall"],
            fatal_alerts=self.fatal_set,
            grace_samples=2,
            enabled=True,
        )
        self.assertTrue(r2["should_abort"])
        self.assertEqual(r2["triggered_alerts"], ["cache_hit_collapse"])
        self.assertIsNotNone(r2["abort_reason"])
        self.assertIn("cache_hit_collapse", r2["abort_reason"])

        live_status = {
            "arm": "sglang_test_arm",
            "slot": 1,
            "elapsed_min": 14.5,
            "completed_trials": 22,
            "total_trials": 178,
            "win_cache_hit_pct": 42.1,
            "tokenizer_worker_num": 8,
            "max_running_requests": 36,
        }
        report = runner_mod.build_fatal_abort_report(
            arm_name="sglang_test_arm",
            slot=1,
            trigger_reason=r2["abort_reason"],
            triggered_alerts=r2["triggered_alerts"],
            active_alerts=["cache_hit_collapse", "router_gpu_stall"],
            fatal_streaks=r2["fatal_streaks"],
            grace_samples=r2["grace_samples"],
            elapsed_min=14.5,
            completed_trials=22,
            total_trials=178,
            live_status=live_status,
        )
        self.assertTrue(report["aborted_by_patrol"])
        self.assertEqual(report["exit_code"], 42)
        self.assertEqual(report["trigger_reason"], r2["abort_reason"])
        self.assertEqual(report["triggered_alerts"], ["cache_hit_collapse"])
        self.assertEqual(report["active_alerts"], ["cache_hit_collapse", "router_gpu_stall"])
        self.assertEqual(report["elapsed_min"], 14.5)
        self.assertEqual(report["completed_trials"], 22)
        self.assertEqual(report["total_trials"], 178)
        self.assertEqual(report["latest_live_status"], live_status)
        self.assertIn("radix cache", report["recommended_next_action"].lower())

    def test_custom_grace_samples_and_custom_fatal_alerts(self) -> None:
        streaks: dict[str, int] = {}
        custom_set = runner_mod.parse_fatal_alerts("timeout_spike, kv_pressure_cliff")
        for step in (1, 2):
            res = runner_mod.update_fatal_abort_tracker(
                fatal_streaks=streaks,
                health_alerts=["timeout_spike"],
                fatal_alerts=custom_set,
                grace_samples=3,
                enabled=True,
            )
            self.assertFalse(res["should_abort"], f"Should not abort at step {step}")
        res3 = runner_mod.update_fatal_abort_tracker(
            fatal_streaks=streaks,
            health_alerts=["timeout_spike"],
            fatal_alerts=custom_set,
            grace_samples=3,
            enabled=True,
        )
        self.assertTrue(res3["should_abort"])
        self.assertEqual(res3["triggered_alerts"], ["timeout_spike"])


class _ChatMLMockTokenizer:
    """Deterministic ChatML tokenizer supporting both append-only (preserve_thinking) and
    non-append-only (strip historical <think>) templates for exact-boundary verification tests.
    """

    def __init__(
        self,
        *,
        strip_think_mode: str = "none",  # "none" | "before_last_user" | "all_except_last_assistant"
    ) -> None:
        self.strip_think_mode = strip_think_mode
        self.encode_calls = 0
        self.apply_chat_template_calls = 0
        self.full_history_renders = 0
        self.last_thread_names: list[str] = []
        self._vocab: dict[str, int] = {}

    def _tok_id(self, piece: str) -> int:
        tid = self._vocab.get(piece)
        if tid is None:
            tid = 100 + len(self._vocab)
            self._vocab[piece] = tid
        return tid

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        import threading

        self.encode_calls += 1
        self.last_thread_names.append(threading.current_thread().name)
        if not text:
            return []
        # Deterministic whitespace-preserving tokenization that treats special tags as atomic tokens
        pieces = text.replace("\n", " <NL> ").split()
        return [self._tok_id(p) for p in pieces]

    def apply_chat_template(
        self,
        msgs: list[dict],
        tokenize: bool = True,
        add_generation_prompt: bool = True,
        tools=None,
        **_kw,
    ):
        import threading

        self.apply_chat_template_calls += 1
        self.last_thread_names.append(threading.current_thread().name)
        if len(msgs) >= 6:
            self.full_history_renders += 1

        last_user_idx = -1
        last_asst_idx = -1
        for idx, m in enumerate(msgs):
            if m.get("role") == "user":
                last_user_idx = idx
            elif m.get("role") == "assistant":
                last_asst_idx = idx

        parts: list[str] = []
        for idx, m in enumerate(msgs):
            role = m.get("role", "")
            ct = str(m.get("content") or "")
            rc = str(m.get("reasoning_content") or "")
            include_rc = bool(rc)
            if role == "assistant" and include_rc:
                if self.strip_think_mode == "before_last_user" and idx < last_user_idx:
                    include_rc = False
                elif self.strip_think_mode == "all_except_last_assistant" and idx < last_asst_idx:
                    include_rc = False
            if role == "assistant" and include_rc:
                body = f"<think>\n{rc}\n</think>\n{ct}"
            else:
                body = ct
            parts.append(f"<|im_start|>{role}\n{body}<|im_end|>\n")
        if add_generation_prompt:
            parts.append("<|im_start|>assistant\n")
        rendered = "".join(parts)
        if not tokenize:
            return rendered
        return self.encode(rendered, add_special_tokens=False)


class TestRouterFramingInputIdsAndEDF(unittest.TestCase):
    def _make_router(
        self,
        td: Path,
        tokenizer,
        *,
        max_model_len: int = 262144,
        backend_url: str = "http://127.0.0.1:1",
        enable_input_ids_passthrough: bool = False,
        input_ids_cache_max_sessions: int = 256,
        enable_edf_priority: bool = False,
    ):
        return router_mod.StickyRouter(
            backends=[backend_url],
            backend_type="sglang",
            history_think_mode="field",
            tokenizer_path="unused",
            served_name="qwen38-27b",
            stats_out=td / "stats.json",
            calls_jsonl=td / "calls.jsonl",
            max_model_len=max_model_len,
            enable_input_ids_passthrough=enable_input_ids_passthrough,
            input_ids_cache_max_sessions=input_ids_cache_max_sessions,
            enable_edf_priority=enable_edf_priority,
            tokenizer=tokenizer,
        )

    def test_cli_flags_default_disabled(self) -> None:
        ap = router_mod.build_arg_parser()
        args = ap.parse_args(
            [
                "--port",
                "9000",
                "--backends",
                "http://127.0.0.1:8000",
                "--backend-type",
                "sglang",
                "--tokenizer",
                "unused",
                "--stats-out",
                "/tmp/s.json",
                "--calls-jsonl",
                "/tmp/c.jsonl",
            ]
        )
        self.assertFalse(args.enable_input_ids_passthrough)
        self.assertFalse(args.enable_edf_priority)
        args_on = ap.parse_args(
            [
                "--port",
                "9000",
                "--backends",
                "http://127.0.0.1:8000",
                "--backend-type",
                "sglang",
                "--tokenizer",
                "unused",
                "--stats-out",
                "/tmp/s.json",
                "--calls-jsonl",
                "/tmp/c.jsonl",
                "--enable-input-ids-passthrough",
                "--enable-edf-priority",
            ]
        )
        self.assertTrue(args_on.enable_input_ids_passthrough)
        self.assertTrue(args_on.enable_edf_priority)

    def test_framing_overhead_10_prevents_premature_exact_fallback_on_700_msg_chat_and_uses_tok_pool(self) -> None:
        """Verify +10 framing overhead stays strictly conservative above Qwen3.8's ~6-8 tok/msg,
        avoids premature exact fallback on 700-message chats (where old +24 inflated past 0.75*262K),
        and wires tokenization work onto self.tok_pool ('router-tok' threads).
        """
        async def _run() -> None:
            with tempfile.TemporaryDirectory() as td:
                tok = _RealisticMockTokenizer(framing_per_msg=8, base_framing=12)
                rtr = self._make_router(Path(td), tok, max_model_len=262144)
                try:
                    # 1. Exact per-message framing overhead is +10 (and +16 per tool call)
                    self.assertEqual(
                        rtr._count_single_message_tokens({"role": "user", "content": "one two three"}),
                        3 + 10,
                    )
                    self.assertEqual(
                        rtr._count_single_message_tokens(
                            {
                                "role": "assistant",
                                "content": "ok",
                                "tool_calls": [{"id": "1"}, {"id": "2"}],
                            }
                        ),
                        1 + len(json.dumps([{"id": "1"}, {"id": "2"}], sort_keys=True, separators=(",", ":")).split())
                        + 10
                        + 32,
                    )

                    # 2. 700-message chat with 260 words/msg:
                    #    Actual tokens: 12 + 700*(260+8) = 187,612 (< 0.75*262144 = 196,608)
                    #    Old +24 estimate: 64 + 700*(260+24) = 198,864 (>= 196,608 -> PREMATURE exact fallback!)
                    #    New +10 estimate: 64 + 700*(260+10) = 189,064 (< 196,608 -> fast path hit!)
                    msgs_700 = [
                        {
                            "role": "user" if i % 2 == 0 else "assistant",
                            "content": _make_words(260, prefix=f"m{i}_"),
                        }
                        for i in range(700)
                    ]
                    body = {"messages": msgs_700, "max_tokens": 32768}
                    clamped, est_tok = await rtr._clamp_max_tokens_if_needed(body)
                    exact_ref = rtr._tokenize_sync({"messages": msgs_700})

                    self.assertFalse(clamped)
                    self.assertEqual(exact_ref, 12 + 700 * (260 + 8))
                    self.assertEqual(est_tok, 64 + 700 * (260 + 10))
                    # Strictly conservative (est >= exact) yet only +1,452 tok over exact (vs +11,252 with +24)
                    self.assertGreaterEqual(est_tok, exact_ref)
                    self.assertLess(est_tok - exact_ref, 2000)
                    self.assertEqual(rtr.tok_count_fastpath_hits, 1)
                    self.assertEqual(rtr.tok_count_exact_fallbacks, 0)
                    # Only the direct exact_ref call above invoked apply_chat_template (0 during _clamp!)
                    self.assertEqual(tok.apply_chat_template_calls, 1)

                    # 3. Verify self.tok_pool ("router-tok") is actually used for async tokenization
                    tok_chatml = _ChatMLMockTokenizer()
                    rtr_pool = self._make_router(Path(td), tok_chatml, max_model_len=4096)
                    try:
                        await rtr_pool._run_exact_tokenize(
                            {"messages": [{"role": "user", "content": "hello world"}]}
                        )
                        self.assertTrue(
                            any(name.startswith("router-tok") for name in tok_chatml.last_thread_names),
                            f"Expected router-tok worker thread, got {tok_chatml.last_thread_names}",
                        )
                    finally:
                        rtr_pool._calls_fp.close()
                        rtr_pool.tok_pool.shutdown(wait=False)
                finally:
                    rtr._calls_fp.close()
                    rtr.tok_pool.shutdown(wait=False)

        asyncio.run(_run())

    def test_input_ids_passthrough_incremental_cache_hit_and_guards_e2e(self) -> None:
        """End-to-end HTTP test verifying:
          - Incremental prefix cache hits on multi-turn conversations (both X-Session-ID & headerless lineage),
          - 100% bit-exact input_ids matching full apply_chat_template(tokenize=True),
          - Zero full-history renders after initial verification turns,
          - Exact clamping from len(input_ids) with zero heuristic fallback,
          - Safe per-request fallback on tools / 1-message / unknown chat_template_kwargs,
          - Bounded LRU eviction at input_ids_cache_max_sessions.
        """
        async def _run() -> None:
            with tempfile.TemporaryDirectory() as td:
                td_p = Path(td)
                received_bodies: list[dict] = []
                turn_counter = [0]

                async def backend_chat(request: web.Request) -> web.Response:
                    body = await request.json()
                    received_bodies.append(body)
                    turn_counter[0] += 1
                    idx = turn_counter[0]
                    return web.json_response(
                        {
                            "choices": [
                                {
                                    "message": {
                                        "role": "assistant",
                                        "reasoning_content": f"think step {idx}",
                                        "content": f"answer step {idx}",
                                    },
                                    "finish_reason": "stop",
                                }
                            ],
                            "usage": {
                                "prompt_tokens": len(body.get("input_ids") or [0]),
                                "completion_tokens": 12,
                            },
                        }
                    )

                b_app = web.Application()
                b_app.router.add_post("/v1/chat/completions", backend_chat)
                b_runner = web.AppRunner(b_app)
                await b_runner.setup()
                b_site = web.TCPSite(b_runner, "127.0.0.1", 0)
                await b_site.start()
                b_port = b_site._server.sockets[0].getsockname()[1]

                tok = _ChatMLMockTokenizer(strip_think_mode="none")
                rtr = self._make_router(
                    td_p,
                    tok,
                    max_model_len=2048,
                    backend_url=f"http://127.0.0.1:{b_port}",
                    enable_input_ids_passthrough=True,
                    input_ids_cache_max_sessions=3,
                )
                r_app = web.Application()
                r_app.on_startup.append(rtr.start_session)
                r_app.on_cleanup.append(rtr.close_session)
                r_app.router.add_get("/stats", rtr.handle_stats)
                r_app.router.add_post("/v1/chat/completions", rtr.handle_chat_completions)
                r_runner = web.AppRunner(r_app)
                await r_runner.setup()
                r_site = web.TCPSite(r_runner, "127.0.0.1", 0)
                await r_site.start()
                r_port = r_site._server.sockets[0].getsockname()[1]

                try:
                    async with aiohttp.ClientSession() as cli:
                        base = f"http://127.0.0.1:{r_port}"
                        # Headerless multi-turn conversation (6 turns -> 12 messages)
                        msgs = [
                            {"role": "system", "content": "you are a helpful coding agent"},
                            {"role": "user", "content": "turn 1 prompt"},
                        ]
                        full_renders_after_turn3 = 0
                        for turn in range(1, 7):
                            async with cli.post(
                                f"{base}/v1/chat/completions",
                                json={"messages": msgs, "max_tokens": 256},
                            ) as resp:
                                self.assertEqual(resp.status, 200)
                                data = await resp.json()
                            sent = received_bodies[-1]
                            self.assertIn("input_ids", sent, f"Turn {turn} should emit input_ids")
                            expected_ids = tok.apply_chat_template(
                                rtr._normalize_inbound_messages(msgs),
                                tokenize=True,
                                add_generation_prompt=True,
                            )
                            self.assertEqual(
                                sent["input_ids"],
                                expected_ids,
                                f"Turn {turn} input_ids mismatch vs full apply_chat_template!",
                            )
                            if turn == 3:
                                # Snapshot after Turn 3 verification (excluding the test's own reference call)
                                full_renders_after_turn3 = tok.full_history_renders
                            elif turn >= 4:
                                # Only our own expected_ids check above incremented full_history_renders (+1),
                                # meaning the router did ZERO full-history renders!
                                self.assertEqual(
                                    tok.full_history_renders,
                                    full_renders_after_turn3 + (turn - 3),
                                    f"Router unexpectedly ran full-history apply_chat_template on turn {turn}",
                                )
                            asst = data["choices"][0]["message"]
                            msgs = list(msgs) + [
                                {
                                    "role": "assistant",
                                    "reasoning_content": asst["reasoning_content"],
                                    "content": asst["content"],
                                },
                                {"role": "user", "content": f"turn {turn + 1} follow up"},
                            ]

                        # Exact clamping from len(input_ids) with ZERO heuristic fallback
                        long_msgs = list(msgs) + [{"role": "user", "content": _make_words(1600, "clamp")}]
                        async with cli.post(
                            f"{base}/v1/chat/completions",
                            json={"messages": long_msgs, "max_tokens": 1000},
                        ) as resp:
                            self.assertEqual(resp.status, 200)
                        sent_clamp = received_bodies[-1]
                        self.assertIn("input_ids", sent_clamp)
                        self.assertEqual(
                            sent_clamp["max_tokens"],
                            2048 - len(sent_clamp["input_ids"]) - 64,
                        )
                        self.assertEqual(rtr.tok_count_exact_fallbacks, 0)

                        # Guard 3: tools present -> per-request fallback without disabling passthrough
                        async with cli.post(
                            f"{base}/v1/chat/completions",
                            json={
                                "messages": msgs[:2],
                                "tools": [{"type": "function", "function": {"name": "bash"}}],
                                "max_tokens": 128,
                            },
                        ) as resp:
                            self.assertEqual(resp.status, 200)
                        self.assertNotIn("input_ids", received_bodies[-1])
                        self.assertFalse(rtr._input_ids_disabled)

                        # Guard 2: empty messages (< 1 message) -> per-request fallback
                        async with cli.post(
                            f"{base}/v1/chat/completions",
                            json={"messages": [], "max_tokens": 128},
                        ) as resp:
                            self.assertEqual(resp.status, 200)
                        self.assertNotIn("input_ids", received_bodies[-1])

                        # Bounded LRU check: send 5 distinct X-Session-ID sessions, cache stays <= 3
                        for s_i in range(5):
                            async with cli.post(
                                f"{base}/v1/chat/completions",
                                headers={"X-Session-ID": f"lru_sess_{s_i}"},
                                json={
                                    "messages": [
                                        {"role": "system", "content": f"sys {s_i}"},
                                        {"role": "user", "content": f"hello {s_i}"},
                                    ],
                                    "max_tokens": 64,
                                },
                            ) as resp:
                                self.assertEqual(resp.status, 200)
                        self.assertLessEqual(len(rtr._input_ids_cache), 3)

                        async with cli.get(f"{base}/stats") as rs:
                            stats = await rs.json()
                        self.assertTrue(stats["enable_input_ids_passthrough"])
                        self.assertFalse(stats["input_ids_passthrough_disabled"])
                        self.assertGreaterEqual(stats["input_ids_passthrough_hits"], 12)
                        self.assertGreaterEqual(stats["input_ids_cache_hits"], 5)
                        self.assertEqual(stats["input_ids_passthrough_fallbacks"], 2)
                finally:
                    await r_runner.cleanup()
                    await b_runner.cleanup()

        asyncio.run(_run())

    def test_input_ids_passthrough_auto_disables_on_non_append_only_template_mismatch(self) -> None:
        """Verify exact-boundary self-check catches BOTH:
          (a) first-call split mismatch (template strips <think> before last user), AND
          (b) retroactive Turn-3 mismatch (template strips <think> from earlier assistant when a new assistant arrives),
        auto-disables input_ids passthrough with a loud warning, and falls back to standard messages.
        """
        async def _run_case(strip_mode: str) -> None:
            with tempfile.TemporaryDirectory() as td:
                td_p = Path(td)
                received_bodies: list[dict] = []

                async def backend_chat(request: web.Request) -> web.Response:
                    body = await request.json()
                    received_bodies.append(body)
                    return web.json_response(
                        {
                            "choices": [
                                {
                                    "message": {
                                        "role": "assistant",
                                        "reasoning_content": "secret thought",
                                        "content": "visible answer",
                                    },
                                    "finish_reason": "stop",
                                }
                            ],
                            "usage": {"prompt_tokens": 50, "completion_tokens": 10},
                        }
                    )

                b_app = web.Application()
                b_app.router.add_post("/v1/chat/completions", backend_chat)
                b_runner = web.AppRunner(b_app)
                await b_runner.setup()
                b_site = web.TCPSite(b_runner, "127.0.0.1", 0)
                await b_site.start()
                b_port = b_site._server.sockets[0].getsockname()[1]

                tok = _ChatMLMockTokenizer(strip_think_mode=strip_mode)
                rtr = self._make_router(
                    td_p,
                    tok,
                    max_model_len=4096,
                    backend_url=f"http://127.0.0.1:{b_port}",
                    enable_input_ids_passthrough=True,
                )
                r_app = web.Application()
                r_app.on_startup.append(rtr.start_session)
                r_app.on_cleanup.append(rtr.close_session)
                r_app.router.add_get("/stats", rtr.handle_stats)
                r_app.router.add_post("/v1/chat/completions", rtr.handle_chat_completions)
                r_runner = web.AppRunner(r_app)
                await r_runner.setup()
                r_site = web.TCPSite(r_runner, "127.0.0.1", 0)
                await r_site.start()
                r_port = r_site._server.sockets[0].getsockname()[1]

                try:
                    async with aiohttp.ClientSession() as cli:
                        base = f"http://127.0.0.1:{r_port}"
                        hdr = {"X-Session-ID": "mismatch_sess"}
                        if strip_mode == "before_last_user":
                            # Single 4-msg call with assistant reasoning before user -> caught on first split check!
                            msgs = [
                                {"role": "system", "content": "sys"},
                                {"role": "user", "content": "u1"},
                                {"role": "assistant", "reasoning_content": "t1", "content": "a1"},
                                {"role": "user", "content": "u2"},
                            ]
                            async with cli.post(
                                f"{base}/v1/chat/completions",
                                headers=hdr,
                                json={"messages": msgs, "max_tokens": 128},
                            ) as resp:
                                self.assertEqual(resp.status, 200)
                            self.assertNotIn("input_ids", received_bodies[-1])
                            self.assertTrue(rtr._input_ids_disabled)
                            self.assertEqual(rtr.input_ids_passthrough_hits, 0)
                            self.assertEqual(rtr.input_ids_passthrough_fallbacks, 1)
                        else:
                            # all_except_last_assistant: Turn 1 ([sys, u1]) & Turn 2 ([sys, u1, a1, u2]) match,
                            # then Turn 3 ([sys, u1, a1, u2, a2, u3]) retroactively strips a1's <think> -> CAUGHT!
                            t1 = [
                                {"role": "system", "content": "sys"},
                                {"role": "user", "content": "u1"},
                            ]
                            t2 = t1 + [
                                {"role": "assistant", "reasoning_content": "t1", "content": "a1"},
                                {"role": "user", "content": "u2"},
                            ]
                            t3 = t2 + [
                                {"role": "assistant", "reasoning_content": "t2", "content": "a2"},
                                {"role": "user", "content": "u3"},
                            ]
                            for m_turn in (t1, t2):
                                async with cli.post(
                                    f"{base}/v1/chat/completions",
                                    headers=hdr,
                                    json={"messages": m_turn, "max_tokens": 128},
                                ) as resp:
                                    self.assertEqual(resp.status, 200)
                                # Turns 1-2 WERE bit-exact!
                                self.assertEqual(
                                    received_bodies[-1]["input_ids"],
                                    tok.apply_chat_template(
                                        rtr._normalize_inbound_messages(m_turn),
                                        tokenize=True,
                                        add_generation_prompt=True,
                                    ),
                                )
                            # Turn 3 triggers mismatch -> auto-disabled & falls back cleanly to standard messages!
                            async with cli.post(
                                f"{base}/v1/chat/completions",
                                headers=hdr,
                                json={"messages": t3, "max_tokens": 128},
                            ) as resp:
                                self.assertEqual(resp.status, 200)
                            self.assertNotIn("input_ids", received_bodies[-1])
                            self.assertTrue(rtr._input_ids_disabled)
                            self.assertEqual(len(rtr._input_ids_cache), 0)

                        # Subsequent call stays disabled and never emits input_ids
                        async with cli.post(
                            f"{base}/v1/chat/completions",
                            headers=hdr,
                            json={
                                "messages": [
                                    {"role": "system", "content": "sys"},
                                    {"role": "user", "content": "after disable"},
                                ],
                                "max_tokens": 64,
                            },
                        ) as resp:
                            self.assertEqual(resp.status, 200)
                        self.assertNotIn("input_ids", received_bodies[-1])

                        async with cli.get(f"{base}/stats") as rs:
                            stats = await rs.json()
                        self.assertTrue(stats["input_ids_passthrough_disabled"])
                        self.assertGreaterEqual(stats["input_ids_passthrough_fallbacks"], 2)
                finally:
                    await r_runner.cleanup()
                    await b_runner.cleanup()

        asyncio.run(_run_case("before_last_user"))
        asyncio.run(_run_case("all_except_last_assistant"))

    def test_edf_priority_header_and_automatic_session_first_seen_ordering(self) -> None:
        """Verify native SGLang EDF priority forwarding:
          1. Disabled by default -> no priority injected,
          2. Explicit X-Trial-Deadline-Epoch header -> forwarded as int(priority),
          3. Explicit body['priority'] (including 0) -> preserved untouched,
          4. Headerless / no-deadline requests -> automatic int(session_first_seen[sid])
             giving older sessions strictly smaller priority values across multi-turn chats.
        """
        async def _run() -> None:
            with tempfile.TemporaryDirectory() as td:
                td_p = Path(td)
                seen_priorities: list[int | None] = []

                async def backend_chat(request: web.Request) -> web.Response:
                    body = await request.json()
                    seen_priorities.append(body.get("priority"))
                    return web.json_response(
                        {
                            "choices": [
                                {
                                    "message": {
                                        "role": "assistant",
                                        "content": f"reply_{len(seen_priorities)}",
                                    },
                                    "finish_reason": "stop",
                                }
                            ],
                            "usage": {"prompt_tokens": 20, "completion_tokens": 5},
                        }
                    )

                b_app = web.Application()
                b_app.router.add_post("/v1/chat/completions", backend_chat)
                b_runner = web.AppRunner(b_app)
                await b_runner.setup()
                b_site = web.TCPSite(b_runner, "127.0.0.1", 0)
                await b_site.start()
                b_port = b_site._server.sockets[0].getsockname()[1]

                # First verify disabled-by-default injects nothing
                tok = _RealisticMockTokenizer()
                rtr_off = self._make_router(
                    td_p,
                    tok,
                    backend_url=f"http://127.0.0.1:{b_port}",
                    enable_edf_priority=False,
                )
                rtr_on = self._make_router(
                    td_p,
                    tok,
                    backend_url=f"http://127.0.0.1:{b_port}",
                    enable_edf_priority=True,
                )
                app_off = web.Application()
                app_off.on_startup.append(rtr_off.start_session)
                app_off.on_cleanup.append(rtr_off.close_session)
                app_off.router.add_post("/v1/chat/completions", rtr_off.handle_chat_completions)
                run_off = web.AppRunner(app_off)
                await run_off.setup()
                site_off = web.TCPSite(run_off, "127.0.0.1", 0)
                await site_off.start()
                port_off = site_off._server.sockets[0].getsockname()[1]

                app_on = web.Application()
                app_on.on_startup.append(rtr_on.start_session)
                app_on.on_cleanup.append(rtr_on.close_session)
                app_on.router.add_get("/stats", rtr_on.handle_stats)
                app_on.router.add_post("/v1/chat/completions", rtr_on.handle_chat_completions)
                run_on = web.AppRunner(app_on)
                await run_on.setup()
                site_on = web.TCPSite(run_on, "127.0.0.1", 0)
                await site_on.start()
                port_on = site_on._server.sockets[0].getsockname()[1]

                try:
                    async with aiohttp.ClientSession() as cli:
                        # 1. Disabled router does not inject priority even with header
                        async with cli.post(
                            f"http://127.0.0.1:{port_off}/v1/chat/completions",
                            headers={"X-Trial-Deadline-Epoch": "1735689900"},
                            json={"messages": [{"role": "user", "content": "hi"}]},
                        ) as r0:
                            self.assertEqual(r0.status, 200)
                        self.assertIsNone(seen_priorities[-1])

                        base = f"http://127.0.0.1:{port_on}"

                        # 2. Explicit X-Trial-Deadline-Epoch header forwarded as int
                        async with cli.post(
                            f"{base}/v1/chat/completions",
                            headers={"X-Session-ID": "hdr_sess", "X-Trial-Deadline-Epoch": "1735689900"},
                            json={"messages": [{"role": "user", "content": "deadline test"}]},
                        ) as r1:
                            self.assertEqual(r1.status, 200)
                        self.assertEqual(seen_priorities[-1], 1735689900)

                        # 3. Explicit body["priority"] == 0 is preserved untouched
                        async with cli.post(
                            f"{base}/v1/chat/completions",
                            headers={"X-Session-ID": "explicit_prio", "X-Trial-Deadline-Epoch": "1735689900"},
                            json={"messages": [{"role": "user", "content": "zero prio"}], "priority": 0},
                        ) as r2:
                            self.assertEqual(r2.status, 200)
                        self.assertEqual(seen_priorities[-1], 0)

                        # 4. Automatic session_first_seen ordering without custom header (Harbor zero-change path)
                        #    Pre-seed older session A (t - 600s) vs fresh session B (now) to keep test fast & deterministic.
                        now_ts = time.time()
                        rtr_on.session_first_seen["sess_old"] = now_ts - 600.0
                        async with cli.post(
                            f"{base}/v1/chat/completions",
                            headers={"X-Session-ID": "sess_old"},
                            json={"messages": [{"role": "user", "content": "old session turn 1"}]},
                        ) as r3:
                            self.assertEqual(r3.status, 200)
                        prio_old_t1 = seen_priorities[-1]

                        async with cli.post(
                            f"{base}/v1/chat/completions",
                            headers={"X-Session-ID": "sess_new"},
                            json={"messages": [{"role": "user", "content": "new session turn 1"}]},
                        ) as r4:
                            self.assertEqual(r4.status, 200)
                        prio_new_t1 = seen_priorities[-1]

                        # Older session has strictly smaller priority (runs first under --schedule-low-priority-values-first)
                        self.assertIsNotNone(prio_old_t1)
                        self.assertIsNotNone(prio_new_t1)
                        self.assertLess(prio_old_t1, prio_new_t1)
                        self.assertEqual(prio_old_t1, int(now_ts - 600.0))

                        # Headerless multi-turn session preserves its original first_seen priority on Turn 2!
                        m_hl_t1 = [
                            {"role": "system", "content": "headerless edf sys"},
                            {"role": "user", "content": "headerless turn 1"},
                        ]
                        async with cli.post(
                            f"{base}/v1/chat/completions",
                            json={"messages": m_hl_t1},
                        ) as r5:
                            self.assertEqual(r5.status, 200)
                            d5 = await r5.json()
                        prio_hl_t1 = seen_priorities[-1]
                        # Backdate this headerless session's first_seen by 120s to verify Turn 2 uses the SAME sid!
                        hl_sid = next(
                            s for s in rtr_on.session_first_seen if s not in ("hdr_sess", "explicit_prio", "sess_old", "sess_new")
                        )
                        rtr_on.session_first_seen[hl_sid] = float(prio_hl_t1) - 120.0
                        m_hl_t2 = m_hl_t1 + [
                            {"role": "assistant", "content": d5["choices"][0]["message"]["content"]},
                            {"role": "user", "content": "headerless turn 2"},
                        ]
                        async with cli.post(
                            f"{base}/v1/chat/completions",
                            json={"messages": m_hl_t2},
                        ) as r6:
                            self.assertEqual(r6.status, 200)
                        self.assertEqual(seen_priorities[-1], int(float(prio_hl_t1) - 120.0))

                        async with cli.get(f"{base}/stats") as rs:
                            stats = await rs.json()
                        self.assertTrue(stats["enable_edf_priority"])
                finally:
                    await run_off.cleanup()
                    await run_on.cleanup()
                    await b_runner.cleanup()

        asyncio.run(_run())


    def test_input_ids_passthrough_strict_qwen3_user_query_template(self):
        class StrictQwen3Tokenizer:
            def apply_chat_template(
                self,
                messages,
                *,
                tokenize=True,
                add_generation_prompt=False,
                **kwargs,
            ):
                if not any(m.get("role") == "user" for m in messages):
                    raise ValueError("No user query found in messages.")
                parts = []
                for m in messages:
                    role = m.get("role", "user")
                    content = m.get("content", "")
                    if role == "assistant":
                        parts.append(f"<|im_start|>assistant\n<think>\n\n</think>\n\n{content}<|im_end|>\n")
                    else:
                        parts.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
                if add_generation_prompt:
                    parts.append("<|im_start|>assistant\n<think>\n")
                rendered = "".join(parts)
                if not tokenize:
                    return rendered
                return self.encode(rendered, add_special_tokens=False)

            def encode(self, text, add_special_tokens=False):
                return [ord(c) for c in text]

        with tempfile.TemporaryDirectory() as td:
            r = router_mod.StickyRouter(
                backends=["http://127.0.0.1:30000"],
                backend_type="sglang",
                history_think_mode="field",
                tokenizer_path=td,
                served_name="qwen38-27b",
                stats_out=Path(td) / "stats.json",
                calls_jsonl=Path(td) / "calls.jsonl",
                enable_input_ids_passthrough=True,
                tokenizer=StrictQwen3Tokenizer(),
            )
            # Turn 1: [system, user] — split_prefix is [system] which would raise on Qwen3 template!
            t1 = [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "hello"},
            ]
            res1 = r._try_build_input_ids_sync(
                t1, session_id="s1", tpl_extra_kw={}, add_gen=True, tpl_cfg_key="k0"
            )
            self.assertIsNotNone(res1)
            self.assertFalse(r._input_ids_disabled)
            r._commit_input_ids_cache("s1", res1["n_msgs"], res1["prefix_hash"], res1["cache_entry"])

            # Turn 2: [system, user, assistant, user] -> cache hit + assistant-first delta!
            t2 = t1 + [
                {"role": "assistant", "content": "world"},
                {"role": "user", "content": "next"},
            ]
            res2 = r._try_build_input_ids_sync(
                t2, session_id="s1", tpl_extra_kw={}, add_gen=True, tpl_cfg_key="k0"
            )
            self.assertIsNotNone(res2)
            self.assertTrue(res2["cache_hit"])
            self.assertFalse(r._input_ids_disabled)
            expected_t2 = r.tokenizer.apply_chat_template(t2, tokenize=True, add_generation_prompt=True)
            self.assertEqual(res2["input_ids"], expected_t2)
            r._commit_input_ids_cache("s1", res2["n_msgs"], res2["prefix_hash"], res2["cache_entry"])

            # Turn 3: user-only delta ([user]) -> uses _DELTA_ANCHOR_SYS_USER_ASST without failing!
            t3 = t2 + [{"role": "user", "content": "followup"}]
            res3 = r._try_build_input_ids_sync(
                t3, session_id="s1", tpl_extra_kw={}, add_gen=True, tpl_cfg_key="k0"
            )
            self.assertIsNotNone(res3)
            self.assertTrue(res3["cache_hit"])
            self.assertFalse(r._input_ids_disabled)
            expected_t3 = r.tokenizer.apply_chat_template(t3, tokenize=True, add_generation_prompt=True)
            self.assertEqual(res3["input_ids"], expected_t3)


if __name__ == "__main__":
    unittest.main()
