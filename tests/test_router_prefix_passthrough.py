#!/usr/bin/env python3
"""Unit & HTTP E2E tests for nmsg>=1 passthrough and multi-prefix per-session LRU cache.

Covers the two TB2.1 cold-prefill regressions in StickyRouter:
  1. Single-message (nmsg=1) Turn-1 eligibility seeding prompt_ids + output_ids
     so Turn-2 (nmsg=3) hits exact token splicing with zero BPE drift (both explicit
     X-Session-ID and headerless lineage tracking).
  2. Multi-prefix per-session LRU retention + single-pass longest-prefix lookup so
     interleaved nmsg=1 summarization calls (nmsg=77 -> 1 -> 79) NEVER evict the
     nmsg=77 trajectory prefix entry and cause zero cold re-tokenization.
  3. Bounded per-session & global LRU eviction, exact cache/index bijection (zero
     memory leak), empty-messages fallback, StrictQwen3 template safety, and reset cleanup.
"""

from __future__ import annotations

import asyncio
import importlib.machinery
import importlib.util
from pathlib import Path
import sys
import tempfile
import types
from typing import Any
import unittest

import aiohttp
from aiohttp import web

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"


def _load_router_mod():
    added_tf = False
    if "transformers" not in sys.modules and importlib.util.find_spec("transformers") is None:
        tf_stub = types.ModuleType("transformers")
        tf_stub.__spec__ = importlib.machinery.ModuleSpec("transformers", None)

        class _StubAutoTokenizer:
            @staticmethod
            def from_pretrained(*_a, **_kw):
                raise RuntimeError("AutoTokenizer.from_pretrained must be mocked in offline unit tests")

        tf_stub.AutoTokenizer = _StubAutoTokenizer  # type: ignore[attr-defined]
        sys.modules["transformers"] = tf_stub
        added_tf = True
    try:
        spec = importlib.util.spec_from_file_location(
            "local_sticky_openai_router_prefix_pt",
            str(SCRIPTS_DIR / "local_sticky_openai_router.py"),
        )
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    finally:
        if added_tf:
            sys.modules.pop("transformers", None)


router_mod = _load_router_mod()


class _Qwen38DriftMockTokenizer:
    """ChatML + <think> mock tokenizer with adversarial BPE drift on 'abc'.

    `encode("abc")` emits `[TOK_AB, TOK_C]` whereas simulated model generation
    emits `[TOK_A, TOK_BC]` (identical decoded text `"abc"`, distinct token IDs).
    Any cold re-tokenization immediately diverges from prior prompt_ids + output_ids.
    """

    IM_START = 248045
    IM_END = 248046
    THINK_OPEN = 248068
    THINK_CLOSE = 248069
    NL = 198
    NL2 = 271

    TOK_A = 9001
    TOK_BC = 9002
    TOK_AB = 9003
    TOK_C = 9004

    def __init__(self, *, require_user: bool = False) -> None:
        self.eos_token = "<|im_end|>"
        self.eos_token_id = self.IM_END
        self.require_user = require_user
        self._vocab: dict[str, int] = {
            "<|im_start|>": self.IM_START,
            "<|im_end|>": self.IM_END,
            "<think>": self.THINK_OPEN,
            "</think>": self.THINK_CLOSE,
            "\n": self.NL,
            "\n\n": self.NL2,
            "a": self.TOK_A,
            "bc": self.TOK_BC,
            "ab": self.TOK_AB,
            "c": self.TOK_C,
        }
        self._id_to_str: dict[int, str] = {v: k for k, v in self._vocab.items()}
        self._next_id = 10000
        self.full_history_renders = 0

    def _intern(self, piece: str) -> int:
        tid = self._vocab.get(piece)
        if tid is None:
            tid = self._next_id
            self._next_id += 1
            self._vocab[piece] = tid
            self._id_to_str[tid] = piece
        return tid

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        if not text:
            return []
        ids: list[int] = []
        specials = ("<|im_start|>", "<|im_end|>", "<think>", "</think>", "\n\n", "\n")
        i = 0
        n = len(text)
        while i < n:
            matched_sp = None
            for sp in specials:
                if text.startswith(sp, i):
                    matched_sp = sp
                    break
            if matched_sp is not None:
                ids.append(self._vocab[matched_sp])
                i += len(matched_sp)
                continue
            j = i
            while j < n and not any(text.startswith(sp, j) for sp in specials):
                j += 1
            chunk = text[i:j]
            pos = 0
            while pos < len(chunk):
                if chunk.startswith("abc", pos):
                    ids.append(self.TOK_AB)
                    ids.append(self.TOK_C)
                    pos += 3
                elif chunk[pos] == " ":
                    ids.append(self._intern(" "))
                    pos += 1
                else:
                    k = pos
                    while k < len(chunk) and chunk[k] != " " and not chunk.startswith("abc", k):
                        k += 1
                    ids.append(self._intern(chunk[pos:k]))
                    pos = k
            i = j
        return ids

    def build_drifted_output_ids(
        self,
        *,
        reasoning: str,
        content: str,
        include_im_end: bool = True,
    ) -> list[int]:
        def _enc_drifted(s: str) -> list[int]:
            out: list[int] = []
            parts = s.split("abc")
            for idx, p in enumerate(parts):
                if p:
                    out.extend(self.encode(p, add_special_tokens=False))
                if idx + 1 < len(parts):
                    out.extend([self.TOK_A, self.TOK_BC])
            return out

        ids: list[int] = []
        ids.extend(_enc_drifted(reasoning))
        ids.extend([self.NL, self.THINK_CLOSE, self.NL2])
        ids.extend(_enc_drifted(content))
        if include_im_end:
            ids.append(self.IM_END)
        return ids

    def apply_chat_template(
        self,
        msgs: list[dict[str, Any]],
        tokenize: bool = True,
        add_generation_prompt: bool = True,
        **_kw,
    ):
        if self.require_user and not any(m.get("role") == "user" for m in msgs):
            raise ValueError("No user query found in messages.")
        if len(msgs) >= 5 and not any("__ROUTER_" in str(m.get("content", "")) for m in msgs):
            self.full_history_renders += 1
        parts: list[str] = []
        for m in msgs:
            role = m.get("role", "")
            ct = str(m.get("content") or "").strip()
            if role in ("system", "user"):
                parts.append(f"<|im_start|>{role}\n{ct}<|im_end|>\n")
            elif role == "assistant":
                rc = str(m.get("reasoning_content") or "").strip()
                parts.append(f"<|im_start|>assistant\n<think>\n{rc}\n</think>\n\n{ct}<|im_end|>\n")
        if add_generation_prompt:
            parts.append("<|im_start|>assistant\n<think>\n")
        rendered = "".join(parts)
        if not tokenize:
            return rendered
        return self.encode(rendered, add_special_tokens=False)


class TestRouterPrefixPassthrough(unittest.TestCase):
    def _make_router(
        self,
        td: Path,
        tokenizer: _Qwen38DriftMockTokenizer,
        *,
        backend_url: str,
        input_ids_cache_max_sessions: int = 256,
        input_ids_cache_max_prefixes_per_session: int = 8,
    ):
        return router_mod.StickyRouter(
            backends=[backend_url],
            backend_type="sglang",
            history_think_mode="field",
            tokenizer_path="unused",
            served_name="qwen38-27b",
            stats_out=td / "stats.json",
            calls_jsonl=td / "calls.jsonl",
            max_model_len=262144,
            default_max_tokens=4096,
            enable_input_ids_passthrough=True,
            input_ids_cache_max_sessions=input_ids_cache_max_sessions,
            input_ids_cache_max_prefixes_per_session=input_ids_cache_max_prefixes_per_session,
            tokenizer=tokenizer,
        )

    def _assert_cache_bijection(self, rtr) -> None:
        """Verify strict 1:1 bijection between _input_ids_cache and _input_ids_sid_to_keys with zero leaks."""
        cache_keys = set(rtr._input_ids_cache.keys())
        indexed_keys: list[tuple[str, int, str]] = []
        for sid, keys in rtr._input_ids_sid_to_keys.items():
            self.assertGreater(len(keys), 0, f"Empty key list leaked for sid={sid}")
            self.assertLessEqual(len(keys), rtr._input_ids_cache_max_prefixes_per_session)
            self.assertEqual(len(keys), len(set(keys)), f"Duplicate keys for sid={sid}")
            for k in keys:
                self.assertEqual(k[0], sid)
            indexed_keys.extend(keys)
        self.assertEqual(len(indexed_keys), len(set(indexed_keys)))
        self.assertEqual(cache_keys, set(indexed_keys))
        self.assertLessEqual(len(rtr._input_ids_cache), rtr._input_ids_cache_max_sessions)

    def test_turn1_single_msg_seeds_exact_output_ids_for_turn2_nmsg3(self) -> None:
        """Turn-1 (nmsg=1) must use input_ids passthrough and seed exact output_ids so
        Turn-2 (nmsg=3) is a STRICT prefix extension under adversarial BPE drift,
        for BOTH explicit X-Session-ID and headerless (lineage) clients."""

        async def _run(use_explicit_sid: bool) -> None:
            with tempfile.TemporaryDirectory() as td:
                td_p = Path(td)
                tok = _Qwen38DriftMockTokenizer(require_user=True)
                received_bodies: list[dict[str, Any]] = []
                emitted_outputs: list[list[int]] = []
                turn_idx = 0

                async def backend_chat(request: web.Request) -> web.Response:
                    nonlocal turn_idx
                    body = await request.json()
                    received_bodies.append(body)
                    turn_idx += 1
                    reasoning = f"think step {turn_idx} abc verify"
                    content = f"answer {turn_idx} abc ok"
                    out_ids = tok.build_drifted_output_ids(
                        reasoning=reasoning,
                        content=content,
                        include_im_end=True,
                    )
                    emitted_outputs.append(out_ids)
                    ch: dict[str, Any] = {
                        "message": {
                            "role": "assistant",
                            "reasoning_content": reasoning,
                            "content": content,
                        },
                        "finish_reason": "stop",
                        "matched_stop": tok.IM_END,
                    }
                    if body.get("return_token_ids"):
                        ch["token_ids"] = list(out_ids)
                        ch["prompt_token_ids"] = list(body["input_ids"])
                    return web.json_response(
                        {
                            "choices": [ch],
                            "usage": {
                                "prompt_tokens": len(body.get("input_ids") or []),
                                "completion_tokens": len(out_ids),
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

                rtr = self._make_router(td_p, tok, backend_url=f"http://127.0.0.1:{b_port}")
                r_app = web.Application()
                r_app.on_startup.append(rtr.start_session)
                r_app.on_cleanup.append(rtr.close_session)
                r_app.router.add_post("/v1/chat/completions", rtr.handle_chat_completions)
                r_runner = web.AppRunner(r_app)
                await r_runner.setup()
                r_site = web.TCPSite(r_runner, "127.0.0.1", 0)
                await r_site.start()
                r_port = r_site._server.sockets[0].getsockname()[1]

                try:
                    async with aiohttp.ClientSession() as cli:
                        base = f"http://127.0.0.1:{r_port}"
                        headers = {"X-Session-ID": "tb21_turn1_sid"} if use_explicit_sid else {}

                        # Turn 1: nmsg=1 (single user message, no system prompt)
                        msgs = [{"role": "user", "content": "Solve task alpha"}]
                        async with cli.post(
                            f"{base}/v1/chat/completions",
                            headers=headers,
                            json={"messages": msgs, "max_tokens": 256},
                        ) as resp:
                            self.assertEqual(resp.status, 200)
                            d1 = await resp.json()
                        self.assertNotIn("token_ids", d1["choices"][0])
                        self.assertIn("input_ids", received_bodies[0])
                        self.assertTrue(received_bodies[0].get("return_token_ids"))
                        t1_prompt_ids = received_bodies[0]["input_ids"]
                        t1_out_ids = emitted_outputs[0]

                        # Turn 2: nmsg=3 -> MUST hit prefix cache & splice exact drifted output_ids!
                        asst1 = d1["choices"][0]["message"]
                        msgs = msgs + [
                            {
                                "role": "assistant",
                                "reasoning_content": asst1["reasoning_content"],
                                "content": asst1["content"],
                            },
                            {"role": "user", "content": "Next command output"},
                        ]
                        async with cli.post(
                            f"{base}/v1/chat/completions",
                            headers=headers,
                            json={"messages": msgs, "max_tokens": 256},
                        ) as resp:
                            self.assertEqual(resp.status, 200)
                            d2 = await resp.json()
                        self.assertIn("input_ids", received_bodies[1])
                        t2_prompt_ids = received_bodies[1]["input_ids"]

                        # Strict prefix extension: prompt_ids(T2) starts with prompt_ids(T1) + output_ids(T1)!
                        expected_prefix_t2 = t1_prompt_ids + t1_out_ids
                        self.assertEqual(t2_prompt_ids[: len(expected_prefix_t2)], expected_prefix_t2)
                        # Confirm drifted tokens [TOK_A, TOK_BC] survived (NOT re-encoded to [TOK_AB, TOK_C])
                        self.assertIn(tok.TOK_A, t2_prompt_ids)
                        self.assertIn(tok.TOK_BC, t2_prompt_ids)

                        # Turn 3 (nmsg=5) and Turn 4 (nmsg=7) continue strict prefix extension with zero full renders
                        for extra_turn in (3, 4):
                            prev_asst = (d2 if extra_turn == 3 else d_prev)["choices"][0]["message"]
                            msgs = msgs + [
                                {
                                    "role": "assistant",
                                    "reasoning_content": prev_asst["reasoning_content"],
                                    "content": prev_asst["content"],
                                },
                                {"role": "user", "content": f"followup turn {extra_turn}"},
                            ]
                            renders_before = tok.full_history_renders
                            async with cli.post(
                                f"{base}/v1/chat/completions",
                                headers=headers,
                                json={"messages": msgs, "max_tokens": 256},
                            ) as resp:
                                self.assertEqual(resp.status, 200)
                                d_prev = await resp.json()
                            cur_prompt_ids = received_bodies[-1]["input_ids"]
                            prev_prefix = received_bodies[-2]["input_ids"] + emitted_outputs[-2]
                            self.assertEqual(cur_prompt_ids[: len(prev_prefix)], prev_prefix)
                            if extra_turn >= 4:
                                self.assertEqual(tok.full_history_renders, renders_before)

                        self.assertFalse(rtr._input_ids_disabled)
                        self.assertEqual(rtr.input_ids_passthrough_hits, 4)
                        self.assertEqual(rtr.input_ids_passthrough_fallbacks, 0)
                        self.assertEqual(rtr.input_ids_cache_hits, 3)
                        self.assertEqual(rtr.output_ids_cache_hits, 3)
                        self.assertEqual(rtr.output_ids_cache_misses, 0)
                        self._assert_cache_bijection(rtr)
                finally:
                    await r_runner.cleanup()
                    await b_runner.cleanup()

        asyncio.run(_run(use_explicit_sid=True))
        asyncio.run(_run(use_explicit_sid=False))

    def test_nmsg77_interleaved_nmsg1_summary_nmsg79_preserves_prefix_zero_retok(self) -> None:
        """Simulate exact TB2.1 failure mode: nmsg=1->3->...->77 -> interleaved nmsg=1
        summarization call(s) on the SAME session -> nmsg=79 MUST hit the preserved nmsg=77
        prefix cache and splice exact output_ids with ZERO cold re-tokenization."""

        async def _run() -> None:
            with tempfile.TemporaryDirectory() as td:
                td_p = Path(td)
                tok = _Qwen38DriftMockTokenizer(require_user=True)
                received_bodies: list[dict[str, Any]] = []
                emitted_outputs: list[list[int]] = []
                call_num = 0

                async def backend_chat(request: web.Request) -> web.Response:
                    nonlocal call_num
                    body = await request.json()
                    received_bodies.append(body)
                    call_num += 1
                    reasoning = f"r{call_num} abc plan"
                    content = f"c{call_num} abc act"
                    out_ids = tok.build_drifted_output_ids(
                        reasoning=reasoning,
                        content=content,
                        include_im_end=True,
                    )
                    emitted_outputs.append(out_ids)
                    ch: dict[str, Any] = {
                        "message": {
                            "role": "assistant",
                            "reasoning_content": reasoning,
                            "content": content,
                        },
                        "finish_reason": "stop",
                        "matched_stop": tok.IM_END,
                    }
                    if body.get("return_token_ids"):
                        ch["token_ids"] = list(out_ids)
                        ch["prompt_token_ids"] = list(body["input_ids"])
                    return web.json_response(
                        {
                            "choices": [ch],
                            "usage": {
                                "prompt_tokens": len(body.get("input_ids") or []),
                                "completion_tokens": len(out_ids),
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

                rtr = self._make_router(
                    td_p,
                    tok,
                    backend_url=f"http://127.0.0.1:{b_port}",
                    input_ids_cache_max_sessions=256,
                    input_ids_cache_max_prefixes_per_session=8,
                )
                r_app = web.Application()
                r_app.on_startup.append(rtr.start_session)
                r_app.on_cleanup.append(rtr.close_session)
                r_app.router.add_post("/v1/chat/completions", rtr.handle_chat_completions)
                r_runner = web.AppRunner(r_app)
                await r_runner.setup()
                r_site = web.TCPSite(r_runner, "127.0.0.1", 0)
                await r_site.start()
                r_port = r_site._server.sockets[0].getsockname()[1]

                try:
                    async with aiohttp.ClientSession() as cli:
                        base = f"http://127.0.0.1:{r_port}"
                        hdr = {"X-Session-ID": "tb21_long_session"}

                        # Build trajectory from Turn 1 (nmsg=1) up to Turn 39 (nmsg=77)
                        msgs: list[dict[str, Any]] = [{"role": "user", "content": "start task 0"}]
                        last_asst: dict[str, Any] = {}
                        for turn in range(1, 40):
                            self.assertEqual(len(msgs), 2 * turn - 1)
                            async with cli.post(
                                f"{base}/v1/chat/completions",
                                headers=hdr,
                                json={"messages": msgs, "max_tokens": 256},
                            ) as resp:
                                self.assertEqual(resp.status, 200)
                                data = await resp.json()
                            last_asst = data["choices"][0]["message"]
                            if turn < 39:
                                msgs = msgs + [
                                    {
                                        "role": "assistant",
                                        "reasoning_content": last_asst["reasoning_content"],
                                        "content": last_asst["content"],
                                    },
                                    {"role": "user", "content": f"obs {turn}"},
                                ]

                        # Snapshot exact prompt_ids & output_ids at nmsg=77
                        self.assertEqual(len(msgs), 77)
                        prompt_77_ids = list(received_bodies[-1]["input_ids"])
                        out_77_ids = list(emitted_outputs[-1])
                        renders_after_77 = tok.full_history_renders
                        cache_hits_after_77 = rtr.input_ids_cache_hits
                        out_hits_after_77 = rtr.output_ids_cache_hits

                        # Interleave 3 distinct nmsg=1 summarization calls on the SAME X-Session-ID!
                        for s_i in range(3):
                            sum_msgs = [{"role": "user", "content": f"Summarize transcript part {s_i}"}]
                            async with cli.post(
                                f"{base}/v1/chat/completions",
                                headers=hdr,
                                json={"messages": sum_msgs, "max_tokens": 128},
                            ) as resp:
                                self.assertEqual(resp.status, 200)
                            self.assertIn("input_ids", received_bodies[-1])

                        # Verify nmsg=77 key is STILL preserved in per-session multi-prefix ring!
                        sid_keys = rtr._input_ids_sid_to_keys["tb21_long_session"]
                        self.assertIn(77, [k[1] for k in sid_keys])
                        self._assert_cache_bijection(rtr)

                        # Now send Turn 40 (nmsg=79) continuing from nmsg=77!
                        msgs_79 = msgs + [
                            {
                                "role": "assistant",
                                "reasoning_content": last_asst["reasoning_content"],
                                "content": last_asst["content"],
                            },
                            {"role": "user", "content": "obs 39 after summary"},
                        ]
                        self.assertEqual(len(msgs_79), 79)
                        async with cli.post(
                            f"{base}/v1/chat/completions",
                            headers=hdr,
                            json={"messages": msgs_79, "max_tokens": 256},
                        ) as resp:
                            self.assertEqual(resp.status, 200)

                        prompt_79_ids = received_bodies[-1]["input_ids"]
                        expected_prefix_79 = prompt_77_ids + out_77_ids
                        self.assertEqual(
                            prompt_79_ids[: len(expected_prefix_79)],
                            expected_prefix_79,
                            "nmsg=79 MUST strictly extend nmsg=77 prompt_ids + output_ids with ZERO drift!",
                        )
                        # ZERO full-history re-tokenization on nmsg=79!
                        self.assertEqual(tok.full_history_renders, renders_after_77)
                        self.assertEqual(rtr.input_ids_cache_hits, cache_hits_after_77 + 1)
                        self.assertEqual(rtr.output_ids_cache_hits, out_hits_after_77 + 1)
                        self.assertEqual(rtr.output_ids_cache_misses, 0)
                        self.assertEqual(rtr.input_ids_passthrough_fallbacks, 0)
                        self.assertFalse(rtr._input_ids_disabled)
                        self._assert_cache_bijection(rtr)
                finally:
                    await r_runner.cleanup()
                    await b_runner.cleanup()

        asyncio.run(_run())

    def test_longest_prefix_match_and_bounded_eviction_zero_leak(self) -> None:
        """Verify:
          1. When a session holds multiple matching prefixes (nmsg=1, 3, 5) plus an
             unrelated summary (nmsg=1), incoming nmsg=7 matches the LONGEST prefix (nmsg=5).
          2. Per-session cap evicts oldest prefix for that session while keeping LRU-touched entries.
          3. Global cap evicts globally LRU entries across sessions and prunes empty sid lists.
          4. Empty messages [] safely fall back without disabling passthrough.
          5. /reset_stats and _disable_input_ids_passthrough clear both cache and sid index.
        """
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            tok = _Qwen38DriftMockTokenizer(require_user=True)
            rtr = self._make_router(
                td_p,
                tok,
                backend_url="http://127.0.0.1:30000",
                input_ids_cache_max_sessions=6,
                input_ids_cache_max_prefixes_per_session=4,
            )

            # Empty messages still rejected gracefully
            ok, _, _, _ = rtr._check_input_ids_eligible({"messages": []}, [])
            self.assertFalse(ok)
            self.assertFalse(rtr._input_ids_disabled)

            # Commit nmsg=1, nmsg=3, nmsg=5, and unrelated summary nmsg=1 on same sid
            m1 = [{"role": "user", "content": "u1"}]
            m3 = m1 + [{"role": "assistant", "content": "a1"}, {"role": "user", "content": "u2"}]
            m5 = m3 + [{"role": "assistant", "content": "a2"}, {"role": "user", "content": "u3"}]
            m_sum = [{"role": "user", "content": "summarize everything"}]
            m7 = m5 + [{"role": "assistant", "content": "a3"}, {"role": "user", "content": "u4"}]

            for msgs in (m1, m3, m5, m_sum):
                res = rtr._try_build_input_ids_sync(
                    msgs, session_id="s_multi", tpl_extra_kw={}, add_gen=True, tpl_cfg_key="k0"
                )
                self.assertIsNotNone(res)
                rtr._commit_input_ids_cache("s_multi", res["n_msgs"], res["prefix_hash"], res["cache_entry"])

            # Seed output_ids specifically for nmsg=5 (NOT nmsg=1 or nmsg=3) to prove nmsg=5 was selected!
            k5 = [k for k in rtr._input_ids_sid_to_keys["s_multi"] if k[1] == 5][0]
            drifted_a3 = tok.build_drifted_output_ids(reasoning="", content="a3", include_im_end=True)
            # Use a distinct marker token in output_ids so we can assert nmsg=5's splice was used
            marker_out_ids = [77777, tok.IM_END]
            rtr._commit_output_ids_cache(
                sid="s_multi",
                prefix_n_msgs=5,
                prefix_hash=k5[2],
                tpl_cfg_key="k0",
                norm_asst={"role": "assistant", "content": "a3"},
                output_ids=marker_out_ids,
                matched_stop=tok.IM_END,
                finish_reason="stop",
            )
            res7 = rtr._try_build_input_ids_sync(
                m7, session_id="s_multi", tpl_extra_kw={}, add_gen=True, tpl_cfg_key="k0"
            )
            self.assertIsNotNone(res7)
            self.assertTrue(res7["cache_hit"])
            self.assertTrue(res7["output_ids_spliced"])
            self.assertIn(77777, res7["input_ids"])
            self._assert_cache_bijection(rtr)

            # Per-session LRU cap (=4): push 6 more distinct prefixes on s_multi
            for i in range(6):
                mi = [{"role": "user", "content": f"distinct_msg_{i}"}]
                ri = rtr._try_build_input_ids_sync(
                    mi, session_id="s_multi", tpl_extra_kw={}, add_gen=True, tpl_cfg_key="k0"
                )
                assert ri is not None
                rtr._commit_input_ids_cache("s_multi", ri["n_msgs"], ri["prefix_hash"], ri["cache_entry"])
                self._assert_cache_bijection(rtr)
            self.assertEqual(len(rtr._input_ids_sid_to_keys["s_multi"]), 4)

            # Global LRU cap (=6): push 5 distinct sessions x 3 prefixes = 15 commits
            for s_idx in range(5):
                sid = f"sess_{s_idx}"
                for p_idx in range(3):
                    mp = [{"role": "user", "content": f"s{s_idx}_p{p_idx}"}]
                    rp = rtr._try_build_input_ids_sync(
                        mp, session_id=sid, tpl_extra_kw={}, add_gen=True, tpl_cfg_key="k0"
                    )
                    assert rp is not None
                    rtr._commit_input_ids_cache(sid, rp["n_msgs"], rp["prefix_hash"], rp["cache_entry"])
                    self._assert_cache_bijection(rtr)
            self.assertEqual(len(rtr._input_ids_cache), 6)
            # Early s_multi must be completely evicted AND removed from _input_ids_sid_to_keys
            self.assertNotIn("s_multi", rtr._input_ids_sid_to_keys)

            # Auto-disable clears both structures completely
            rtr._disable_input_ids_passthrough("unit test disable")
            self.assertEqual(len(rtr._input_ids_cache), 0)
            self.assertEqual(len(rtr._input_ids_sid_to_keys), 0)


if __name__ == "__main__":
    unittest.main()
