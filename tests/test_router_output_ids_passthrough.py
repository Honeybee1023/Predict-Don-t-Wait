#!/usr/bin/env python3
"""Unit & HTTP E2E tests for exact output_ids caching & splicing in StickyRouter.

Verifies:
  1. Multi-turn prompt_ids(t+1) is a STRICT prefix-extension of prompt_ids(t) + output_ids(t)
     even under adversarial BPE boundary drift (["a", "bc"] vs ["ab", "c"]), for both
     headerless (Harbor/Terminus-2) and explicit X-Session-ID conversations.
  2. Exact Qwen3.8 chat-template alignment across reasoning_content, content, `<|im_end|>`
     stop token inclusion/exclusion, `matched_stop` variants, and `enable_thinking=False`.
  3. Strict OpenAI JSON sanitization: router-injected `return_token_ids` strips SGLang-only
     `token_ids` and `prompt_token_ids` before returning to clients, while preserving them
     if explicitly requested by the caller; streaming requests NEVER inject `return_token_ids`.
  4. 100% safe fallback on edited/compacted/reasoning-stripped assistant messages, custom
     string stops, length truncation, missing `token_ids`, upstream 400 rejection of
     `return_token_ids`, and `preserve_thinking=False`.
  5. Bounded LRU eviction (zero memory leak), telemetry counters in `/stats`, and `/reset_stats`.
"""

from __future__ import annotations

import asyncio
import importlib.machinery
import importlib.util
import json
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
            "local_sticky_openai_router_outids",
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
    """Mock tokenizer matching real Qwen3.8-27B ChatML + `<think>` template AND explicit BPE drift.

    Special tokens match real Qwen3.8-27B IDs:
      - `<|im_start|>`: 248045
      - `<|im_end|>`:   248046 (eos_token)
      - `<think>`:      248068
      - `</think>`:     248069
      - `\\n`:          198
      - `\\n\\n`:       271

    Explicit BPE drift vocabulary:
      - `"a"`  -> 9001
      - `"bc"` -> 9002
      - `"ab"` -> 9003
      - `"c"`  -> 9004
      When re-encoding the decoded string `"abc"`, `encode()` ALWAYS emits `[9003, 9004]`
      (`["ab", "c"]`), whereas the simulated model generates `[9001, 9002]` (`["a", "bc"]`),
      whose decoded text is IDENTICAL (`"abc"`).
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

    def __init__(self) -> None:
        self.eos_token = "<|im_end|>"
        self.eos_token_id = self.IM_END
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
            # Scan until next special token
            j = i
            while j < n and not any(text.startswith(sp, j) for sp in specials):
                j += 1
            chunk = text[i:j]
            # Tokenize word-by-word preserving exact spaces, with explicit "abc" -> ["ab", "c"] BPE rule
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

    def decode(self, token_ids: list[int]) -> str:
        return "".join(self._id_to_str.get(tid, f"<unk:{tid}>") for tid in token_ids)

    def build_drifted_output_ids(
        self,
        *,
        reasoning: str,
        content: str,
        include_im_end: bool = True,
        enable_thinking: bool = True,
    ) -> list[int]:
        """Simulate SGLang generation emitting ['a', 'bc'] for every 'abc' occurrence."""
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
        if enable_thinking:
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
        enable_thinking: bool = True,
        preserve_thinking: bool = True,
        **_kw,
    ):
        if len(msgs) >= 4 and not any("__ROUTER_" in str(m.get("content", "")) for m in msgs):
            self.full_history_renders += 1
        last_user_idx = -1
        for idx, m in enumerate(msgs):
            if m.get("role") == "user":
                last_user_idx = idx
        parts: list[str] = []
        for idx, m in enumerate(msgs):
            role = m.get("role", "")
            ct = str(m.get("content") or "").strip()
            if role in ("system", "user"):
                parts.append(f"<|im_start|>{role}\n{ct}<|im_end|>\n")
            elif role == "assistant":
                rc = str(m.get("reasoning_content") or "").strip()
                parts.append("<|im_start|>assistant\n")
                if preserve_thinking or idx > last_user_idx:
                    parts.append(f"<think>\n{rc}\n</think>\n\n{ct}")
                else:
                    parts.append(ct)
                parts.append("<|im_end|>\n")
        if add_generation_prompt:
            parts.append("<|im_start|>assistant\n")
            if not enable_thinking:
                parts.append("<think>\n\n</think>\n\n")
            else:
                parts.append("<think>\n")
        rendered = "".join(parts)
        if not tokenize:
            return rendered
        return self.encode(rendered, add_special_tokens=False)


class TestRouterOutputIdsPassthrough(unittest.TestCase):
    def _make_router(
        self,
        td: Path,
        tokenizer: _Qwen38DriftMockTokenizer,
        *,
        backend_url: str,
        enable_input_ids_passthrough: bool = True,
        input_ids_cache_max_sessions: int = 256,
        output_ids_cache_max_entries: int | None = None,
        backend_type: str = "sglang",
    ):
        return router_mod.StickyRouter(
            backends=[backend_url],
            backend_type=backend_type,
            history_think_mode="field",
            tokenizer_path="unused",
            served_name="qwen38-27b",
            stats_out=td / "stats.json",
            calls_jsonl=td / "calls.jsonl",
            max_model_len=16384,
            enable_input_ids_passthrough=enable_input_ids_passthrough,
            input_ids_cache_max_sessions=input_ids_cache_max_sessions,
            output_ids_cache_max_entries=output_ids_cache_max_entries,
            tokenizer=tokenizer,
        )

    async def _start_server(self, app: web.Application) -> tuple[web.AppRunner, int]:
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]
        return runner, port

    def test_multiturn_bpe_drift_strict_prefix_extension_headerless_and_explicit_sid(self) -> None:
        """Verify prompt_ids(t+1) strictly extends prompt_ids(t) + output_ids(t) across 5 turns
        under BPE drift (['a','bc'] vs ['ab','c']), with response token_ids stripped for clients.
        """
        async def _run(use_explicit_sid: bool) -> None:
            with tempfile.TemporaryDirectory() as td:
                td_p = Path(td)
                tok = _Qwen38DriftMockTokenizer()
                received_bodies: list[dict[str, Any]] = []
                generated_outputs: list[list[int]] = []
                turn_idx = [0]

                async def backend_chat(request: web.Request) -> web.Response:
                    body = await request.json()
                    received_bodies.append(body)
                    turn_idx[0] += 1
                    t = turn_idx[0]
                    reasoning = f"think abc step {t}"
                    content = f"reply abc step {t}"
                    out_ids = tok.build_drifted_output_ids(
                        reasoning=reasoning,
                        content=content,
                        include_im_end=True,
                        enable_thinking=True,
                    )
                    # Sanity: decoded text contains "abc" and naive re-encode drifts!
                    decoded = tok.decode(out_ids)
                    self.assertIn("abc", decoded)
                    self.assertNotEqual(out_ids, tok.encode(decoded, add_special_tokens=False))
                    generated_outputs.append(out_ids)

                    choice: dict[str, Any] = {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "reasoning_content": reasoning,
                            "content": content,
                        },
                        "finish_reason": "stop",
                        "matched_stop": tok.IM_END,
                    }
                    if body.get("return_token_ids"):
                        choice["token_ids"] = list(out_ids)
                        choice["prompt_token_ids"] = list(body["input_ids"])
                    return web.json_response(
                        {
                            "id": f"cmpl-{t}",
                            "object": "chat.completion",
                            "choices": [choice],
                            "usage": {
                                "prompt_tokens": len(body["input_ids"]),
                                "completion_tokens": len(out_ids),
                            },
                        }
                    )

                b_app = web.Application()
                b_app.router.add_post("/v1/chat/completions", backend_chat)
                b_runner, b_port = await self._start_server(b_app)

                rtr = self._make_router(td_p, tok, backend_url=f"http://127.0.0.1:{b_port}")
                r_app = web.Application()
                r_app.on_startup.append(rtr.start_session)
                r_app.on_cleanup.append(rtr.close_session)
                r_app.router.add_get("/stats", rtr.handle_stats)
                r_app.router.add_post("/reset_stats", rtr.handle_reset_stats)
                r_app.router.add_post("/v1/chat/completions", rtr.handle_chat_completions)
                r_runner, r_port = await self._start_server(r_app)

                try:
                    async with aiohttp.ClientSession() as cli:
                        base = f"http://127.0.0.1:{r_port}"
                        headers = {"X-Session-ID": "sess-drift-1"} if use_explicit_sid else {}
                        msgs: list[dict[str, Any]] = [
                            {"role": "system", "content": "you are a coding agent"},
                            {"role": "user", "content": "start task 1"},
                        ]
                        prev_prompt_ids: list[int] | None = None
                        prev_output_ids: list[int] | None = None
                        expected_spliced_tokens = 0

                        for turn in range(1, 6):
                            async with cli.post(
                                f"{base}/v1/chat/completions",
                                headers=headers,
                                json={"messages": msgs, "max_tokens": 256},
                            ) as resp:
                                self.assertEqual(resp.status, 200)
                                data = await resp.json()

                            # Strict OpenAI client hygiene: router-injected token_ids/prompt_token_ids MUST be stripped!
                            ch0 = data["choices"][0]
                            self.assertNotIn("token_ids", ch0)
                            self.assertNotIn("prompt_token_ids", ch0)

                            sent = received_bodies[-1]
                            self.assertTrue(sent.get("return_token_ids"))
                            cur_prompt_ids = sent["input_ids"]

                            if prev_prompt_ids is not None and prev_output_ids is not None:
                                expected_prefix = prev_prompt_ids + prev_output_ids
                                # CRITICAL INVARIANT: strict prefix-extension of prompt_ids(t) + output_ids(t)!
                                self.assertEqual(
                                    cur_prompt_ids[: len(expected_prefix)],
                                    expected_prefix,
                                    f"Turn {turn} broke prefix continuity with prompt_ids({turn-1}) + output_ids({turn-1})!",
                                )
                                # Next token right after `<|im_end|>` (248046) MUST be `\n` (198) then `<|im_start|>` (248045) — NO double `<|im_end|>`!
                                after = cur_prompt_ids[len(expected_prefix) :]
                                self.assertEqual(after[0], tok.NL)
                                self.assertEqual(after[1], tok.IM_START)
                                # Must contain the exact generated tokens [TOK_A, TOK_BC], NOT re-encoded [TOK_AB, TOK_C]!
                                naive_reencoded = tok.apply_chat_template(
                                    rtr._normalize_inbound_messages(msgs),
                                    tokenize=True,
                                    add_generation_prompt=True,
                                )
                                self.assertNotEqual(cur_prompt_ids, naive_reencoded)
                                self.assertIn(tok.TOK_A, cur_prompt_ids)
                                self.assertIn(tok.TOK_BC, cur_prompt_ids)
                                self.assertNotIn(tok.TOK_AB, cur_prompt_ids)
                                # Exact decoded string MUST match the Qwen3.8 chat template text verbatim!
                                expected_text = tok.apply_chat_template(
                                    rtr._normalize_inbound_messages(msgs),
                                    tokenize=False,
                                    add_generation_prompt=True,
                                )
                                self.assertEqual(tok.decode(cur_prompt_ids), expected_text)
                                expected_spliced_tokens += len(prev_output_ids)

                            prev_prompt_ids = cur_prompt_ids
                            prev_output_ids = generated_outputs[-1]
                            asst = ch0["message"]
                            msgs = list(msgs) + [
                                {
                                    "role": "assistant",
                                    "reasoning_content": asst["reasoning_content"],
                                    "content": asst["content"],
                                },
                                {"role": "user", "content": f"follow up {turn + 1}"},
                            ]

                        async with cli.get(f"{base}/stats") as rs:
                            stats = await rs.json()
                        self.assertFalse(stats["input_ids_passthrough_disabled"])
                        self.assertEqual(stats["output_ids_cache_hits"], 4)
                        self.assertEqual(stats["output_ids_cache_misses"], 0)
                        self.assertEqual(stats["output_ids_tokens_spliced"], expected_spliced_tokens)

                        # Verify calls.jsonl logged output_ids_spliced_tokens on Turns 2..5
                        call_recs = [
                            json.loads(ln)
                            for ln in (td_p / "calls.jsonl").read_text(encoding="utf-8").splitlines()
                            if ln.strip()
                        ]
                        self.assertEqual(len(call_recs), 5)
                        self.assertNotIn("output_ids_spliced_tokens", call_recs[0])
                        for rec in call_recs[1:]:
                            self.assertGreater(rec.get("output_ids_spliced_tokens", 0), 0)

                        # Verify /reset_stats clears counters & cache cleanly
                        async with cli.post(f"{base}/reset_stats") as rr:
                            self.assertEqual(rr.status, 200)
                        async with cli.get(f"{base}/stats") as rs2:
                            stats2 = await rs2.json()
                        self.assertEqual(stats2["output_ids_cache_hits"], 0)
                        self.assertEqual(stats2["output_ids_cache_misses"], 0)
                        self.assertEqual(stats2["output_ids_tokens_spliced"], 0)
                        self.assertEqual(len(rtr._output_ids_cache), 0)
                finally:
                    await r_runner.cleanup()
                    await b_runner.cleanup()

        asyncio.run(_run(use_explicit_sid=False))
        asyncio.run(_run(use_explicit_sid=True))

    def test_stop_token_alignment_variants_and_enable_thinking_false(self) -> None:
        """Verify exact `<|im_end|>` / `\\n` alignment when:
          (a) backend omits `<|im_end|>` from token_ids (appends `[IM_END, NL]`),
          (b) backend includes `<|im_end|>` with `matched_stop=None` (dedups via eos_token -> appends `[NL]`),
          (c) `enable_thinking=False` (empty reasoning, prefilled `<think>\\n\\n</think>\\n\\n`).
        """
        async def _run() -> None:
            with tempfile.TemporaryDirectory() as td:
                td_p = Path(td)
                tok = _Qwen38DriftMockTokenizer()
                received_bodies: list[dict[str, Any]] = []
                mode = ["omit_eos"]
                last_out_ids: list[list[int]] = []

                async def backend_chat(request: web.Request) -> web.Response:
                    body = await request.json()
                    received_bodies.append(body)
                    m = mode[0]
                    if m == "omit_eos":
                        out_ids = tok.build_drifted_output_ids(
                            reasoning="plan abc", content="ans abc", include_im_end=False
                        )
                        rc, ct, ms = "plan abc", "ans abc", tok.IM_END
                    elif m == "include_eos_no_matched_stop":
                        out_ids = tok.build_drifted_output_ids(
                            reasoning="plan abc", content="ans abc", include_im_end=True
                        )
                        rc, ct, ms = "plan abc", "ans abc", None
                    else:
                        out_ids = tok.build_drifted_output_ids(
                            reasoning="", content="plain abc", include_im_end=True, enable_thinking=False
                        )
                        rc, ct, ms = None, "plain abc", tok.IM_END
                    last_out_ids.append(out_ids)
                    return web.json_response(
                        {
                            "choices": [
                                {
                                    "message": {"role": "assistant", "reasoning_content": rc, "content": ct},
                                    "finish_reason": "stop",
                                    "matched_stop": ms,
                                    "token_ids": out_ids,
                                    "prompt_token_ids": body["input_ids"],
                                }
                            ],
                            "usage": {"prompt_tokens": len(body["input_ids"]), "completion_tokens": len(out_ids)},
                        }
                    )

                b_app = web.Application()
                b_app.router.add_post("/v1/chat/completions", backend_chat)
                b_runner, b_port = await self._start_server(b_app)

                rtr = self._make_router(td_p, tok, backend_url=f"http://127.0.0.1:{b_port}")
                r_app = web.Application()
                r_app.on_startup.append(rtr.start_session)
                r_app.on_cleanup.append(rtr.close_session)
                r_app.router.add_post("/v1/chat/completions", rtr.handle_chat_completions)
                r_runner, r_port = await self._start_server(r_app)

                try:
                    async with aiohttp.ClientSession() as cli:
                        base = f"http://127.0.0.1:{r_port}"

                        # (a) Backend omits IM_END from token_ids -> router appends [IM_END, NL]
                        mode[0] = "omit_eos"
                        m1 = [{"role": "system", "content": "sys"}, {"role": "user", "content": "u1"}]
                        async with cli.post(
                            f"{base}/v1/chat/completions",
                            headers={"X-Session-ID": "s_omit"},
                            json={"messages": m1, "max_tokens": 128},
                        ) as r1:
                            d1 = await r1.json()
                        p1 = received_bodies[-1]["input_ids"]
                        o1 = last_out_ids[-1]
                        m2 = m1 + [
                            d1["choices"][0]["message"],
                            {"role": "user", "content": "u2"},
                        ]
                        async with cli.post(
                            f"{base}/v1/chat/completions",
                            headers={"X-Session-ID": "s_omit"},
                            json={"messages": m2, "max_tokens": 128},
                        ) as r2:
                            self.assertEqual(r2.status, 200)
                        p2 = received_bodies[-1]["input_ids"]
                        self.assertEqual(p2[: len(p1) + len(o1)], p1 + o1)
                        self.assertEqual(p2[len(p1) + len(o1) : len(p1) + len(o1) + 3], [tok.IM_END, tok.NL, tok.IM_START])

                        # (b) Backend includes IM_END with matched_stop=None -> dedups IM_END, appends [NL]
                        mode[0] = "include_eos_no_matched_stop"
                        async with cli.post(
                            f"{base}/v1/chat/completions",
                            headers={"X-Session-ID": "s_none_ms"},
                            json={"messages": m1, "max_tokens": 128},
                        ) as r3:
                            d3 = await r3.json()
                        p3 = received_bodies[-1]["input_ids"]
                        o3 = last_out_ids[-1]
                        m4 = m1 + [d3["choices"][0]["message"], {"role": "user", "content": "u2"}]
                        async with cli.post(
                            f"{base}/v1/chat/completions",
                            headers={"X-Session-ID": "s_none_ms"},
                            json={"messages": m4, "max_tokens": 128},
                        ) as r4:
                            self.assertEqual(r4.status, 200)
                        p4 = received_bodies[-1]["input_ids"]
                        self.assertEqual(p4[: len(p3) + len(o3)], p3 + o3)
                        self.assertEqual(p4[len(p3) + len(o3) : len(p3) + len(o3) + 2], [tok.NL, tok.IM_START])

                        # (c) enable_thinking=False -> prefilled `<think>\n\n</think>\n\n` + drifted content + IM_END
                        mode[0] = "no_think"
                        ctk = {"enable_thinking": False}
                        async with cli.post(
                            f"{base}/v1/chat/completions",
                            headers={"X-Session-ID": "s_nothink"},
                            json={"messages": m1, "chat_template_kwargs": ctk, "max_tokens": 128},
                        ) as r5:
                            d5 = await r5.json()
                        p5 = received_bodies[-1]["input_ids"]
                        o5 = last_out_ids[-1]
                        m6 = m1 + [
                            {"role": "assistant", "content": d5["choices"][0]["message"]["content"]},
                            {"role": "user", "content": "u2"},
                        ]
                        async with cli.post(
                            f"{base}/v1/chat/completions",
                            headers={"X-Session-ID": "s_nothink"},
                            json={"messages": m6, "chat_template_kwargs": ctk, "max_tokens": 128},
                        ) as r6:
                            self.assertEqual(r6.status, 200)
                        p6 = received_bodies[-1]["input_ids"]
                        self.assertEqual(p6[: len(p5) + len(o5)], p5 + o5)
                        self.assertEqual(
                            tok.decode(p6),
                            tok.apply_chat_template(m6, tokenize=False, add_generation_prompt=True, enable_thinking=False),
                        )
                        self.assertEqual(rtr.output_ids_cache_hits, 3)
                        self.assertEqual(rtr.output_ids_cache_misses, 0)
                finally:
                    await r_runner.cleanup()
                    await b_runner.cleanup()

        asyncio.run(_run())

    def test_safe_fallbacks_edited_compacted_missing_token_ids_length_and_string_stop(self) -> None:
        """Verify 100% safe fallback to HF apply_chat_template when:
          - assistant content or reasoning_content is edited / compacted / stripped,
          - upstream omits `token_ids`,
          - finish_reason == 'length' or matched_stop is a custom string stop,
          - upstream rejects `return_token_ids` with 400 (auto-disables injection and retries cleanly).
        """
        async def _run() -> None:
            with tempfile.TemporaryDirectory() as td:
                td_p = Path(td)
                tok = _Qwen38DriftMockTokenizer()
                received_bodies: list[dict[str, Any]] = []
                backend_mode = ["normal"]

                async def backend_chat(request: web.Request) -> web.Response:
                    body = await request.json()
                    received_bodies.append(body)
                    bm = backend_mode[0]
                    if bm == "reject_rt" and body.get("return_token_ids"):
                        return web.json_response(
                            {"error": {"message": "Extra inputs are not permitted: return_token_ids"}},
                            status=422,
                        )
                    out_ids = tok.build_drifted_output_ids(reasoning="plan abc", content="ans abc", include_im_end=True)
                    ch: dict[str, Any] = {
                        "message": {"role": "assistant", "reasoning_content": "plan abc", "content": "ans abc"},
                        "finish_reason": "length" if bm == "length" else "stop",
                        "matched_stop": "STOP_STR" if bm == "str_stop" else tok.IM_END,
                    }
                    if bm not in ("omit_field", "reject_rt") and body.get("return_token_ids"):
                        ch["token_ids"] = out_ids
                        ch["prompt_token_ids"] = body["input_ids"]
                    return web.json_response(
                        {
                            "choices": [ch],
                            "usage": {"prompt_tokens": len(body.get("input_ids") or [1]), "completion_tokens": len(out_ids)},
                        }
                    )

                b_app = web.Application()
                b_app.router.add_post("/v1/chat/completions", backend_chat)
                b_runner, b_port = await self._start_server(b_app)

                rtr = self._make_router(td_p, tok, backend_url=f"http://127.0.0.1:{b_port}")
                r_app = web.Application()
                r_app.on_startup.append(rtr.start_session)
                r_app.on_cleanup.append(rtr.close_session)
                r_app.router.add_post("/v1/chat/completions", rtr.handle_chat_completions)
                r_runner, r_port = await self._start_server(r_app)

                try:
                    async with aiohttp.ClientSession() as cli:
                        base = f"http://127.0.0.1:{r_port}"
                        m1 = [{"role": "system", "content": "sys"}, {"role": "user", "content": "u1"}]

                        # 1. Edited assistant content -> cache miss & exact HF re-tokenization
                        backend_mode[0] = "normal"
                        async with cli.post(
                            f"{base}/v1/chat/completions",
                            headers={"X-Session-ID": "s_edit"},
                            json={"messages": m1, "max_tokens": 128},
                        ) as r1:
                            self.assertEqual(r1.status, 200)
                        m2_edited = m1 + [
                            {"role": "assistant", "reasoning_content": "plan abc", "content": "ans abc EDITED"},
                            {"role": "user", "content": "u2"},
                        ]
                        async with cli.post(
                            f"{base}/v1/chat/completions",
                            headers={"X-Session-ID": "s_edit"},
                            json={"messages": m2_edited, "max_tokens": 128},
                        ) as r2:
                            self.assertEqual(r2.status, 200)
                        self.assertEqual(
                            received_bodies[-1]["input_ids"],
                            tok.apply_chat_template(m2_edited, tokenize=True, add_generation_prompt=True),
                        )
                        self.assertEqual(rtr.output_ids_cache_hits, 0)
                        self.assertEqual(rtr.output_ids_cache_misses, 1)

                        # 2. Client stripped reasoning_content -> cache miss & exact HF re-tokenization
                        async with cli.post(
                            f"{base}/v1/chat/completions",
                            headers={"X-Session-ID": "s_strip_rc"},
                            json={"messages": m1, "max_tokens": 128},
                        ) as r3:
                            self.assertEqual(r3.status, 200)
                        m2_no_rc = m1 + [
                            {"role": "assistant", "content": "ans abc"},
                            {"role": "user", "content": "u2"},
                        ]
                        async with cli.post(
                            f"{base}/v1/chat/completions",
                            headers={"X-Session-ID": "s_strip_rc"},
                            json={"messages": m2_no_rc, "max_tokens": 128},
                        ) as r4:
                            self.assertEqual(r4.status, 200)
                        self.assertEqual(
                            received_bodies[-1]["input_ids"],
                            tok.apply_chat_template(m2_no_rc, tokenize=True, add_generation_prompt=True),
                        )
                        self.assertEqual(rtr.output_ids_cache_misses, 2)

                        # 3. Upstream omits token_ids, finish_reason='length', and custom string stop -> never splice
                        for bm, sid in [("omit_field", "s_omit_f"), ("length", "s_len"), ("str_stop", "s_str")]:
                            backend_mode[0] = bm
                            async with cli.post(
                                f"{base}/v1/chat/completions",
                                headers={"X-Session-ID": sid},
                                json={"messages": m1, "max_tokens": 128},
                            ) as ra:
                                self.assertEqual(ra.status, 200)
                            m2_same = m1 + [
                                {"role": "assistant", "reasoning_content": "plan abc", "content": "ans abc"},
                                {"role": "user", "content": "u2"},
                            ]
                            async with cli.post(
                                f"{base}/v1/chat/completions",
                                headers={"X-Session-ID": sid},
                                json={"messages": m2_same, "max_tokens": 128},
                            ) as rb:
                                self.assertEqual(rb.status, 200)
                            self.assertEqual(
                                received_bodies[-1]["input_ids"],
                                tok.apply_chat_template(m2_same, tokenize=True, add_generation_prompt=True),
                            )
                        self.assertEqual(rtr.output_ids_cache_hits, 0)
                        self.assertEqual(rtr.output_ids_cache_misses, 5)

                        # 4. Upstream rejects return_token_ids with 422 -> auto-disables injection & retries transparently
                        backend_mode[0] = "reject_rt"
                        prev_count = len(received_bodies)
                        async with cli.post(
                            f"{base}/v1/chat/completions",
                            headers={"X-Session-ID": "s_rej"},
                            json={"messages": m1, "max_tokens": 128},
                        ) as rr1:
                            self.assertEqual(rr1.status, 200)
                        self.assertEqual(len(received_bodies), prev_count + 2)
                        self.assertTrue(received_bodies[-2].get("return_token_ids"))
                        self.assertNotIn("return_token_ids", received_bodies[-1])
                        self.assertTrue(rtr._output_ids_return_disabled)

                        # Next call never sends return_token_ids
                        async with cli.post(
                            f"{base}/v1/chat/completions",
                            headers={"X-Session-ID": "s_rej2"},
                            json={"messages": m1, "max_tokens": 128},
                        ) as rr2:
                            self.assertEqual(rr2.status, 200)
                        self.assertNotIn("return_token_ids", received_bodies[-1])
                finally:
                    await r_runner.cleanup()
                    await b_runner.cleanup()

        asyncio.run(_run())

    def test_client_explicit_return_token_ids_preserved_and_stream_never_injects(self) -> None:
        """Explicit caller return_token_ids is passed through untouched; stream=True never injects it."""
        async def _run() -> None:
            with tempfile.TemporaryDirectory() as td:
                td_p = Path(td)
                tok = _Qwen38DriftMockTokenizer()
                received_bodies: list[dict[str, Any]] = []

                async def backend_chat(request: web.Request) -> web.StreamResponse:
                    body = await request.json()
                    received_bodies.append(body)
                    if body.get("stream"):
                        if body.get("return_token_ids"):
                            return web.json_response(
                                {"error": {"message": "return_token_ids is not supported with streaming"}},
                                status=400,
                            )
                        resp = web.StreamResponse(status=200, headers={"Content-Type": "text/event-stream"})
                        await resp.prepare(request)
                        await resp.write(
                            b'data: {"choices":[{"delta":{"content":"hi"},"finish_reason":"stop"}],'
                            b'"usage":{"prompt_tokens":10,"completion_tokens":1}}\n\n'
                            b"data: [DONE]\n\n"
                        )
                        await resp.write_eof()
                        return resp
                    out_ids = tok.build_drifted_output_ids(reasoning="r abc", content="c abc", include_im_end=True)
                    return web.json_response(
                        {
                            "choices": [
                                {
                                    "message": {"role": "assistant", "reasoning_content": "r abc", "content": "c abc"},
                                    "finish_reason": "stop",
                                    "matched_stop": tok.IM_END,
                                    "token_ids": out_ids,
                                    "prompt_token_ids": body["input_ids"],
                                }
                            ],
                            "usage": {"prompt_tokens": len(body["input_ids"]), "completion_tokens": len(out_ids)},
                        }
                    )

                b_app = web.Application()
                b_app.router.add_post("/v1/chat/completions", backend_chat)
                b_runner, b_port = await self._start_server(b_app)

                rtr = self._make_router(td_p, tok, backend_url=f"http://127.0.0.1:{b_port}")
                r_app = web.Application()
                r_app.on_startup.append(rtr.start_session)
                r_app.on_cleanup.append(rtr.close_session)
                r_app.router.add_post("/v1/chat/completions", rtr.handle_chat_completions)
                r_runner, r_port = await self._start_server(r_app)

                try:
                    async with aiohttp.ClientSession() as cli:
                        base = f"http://127.0.0.1:{r_port}"
                        m1 = [{"role": "system", "content": "sys"}, {"role": "user", "content": "u1"}]

                        # 1. Streaming request MUST NOT inject return_token_ids
                        async with cli.post(
                            f"{base}/v1/chat/completions",
                            headers={"X-Session-ID": "s_stream"},
                            json={"messages": m1, "stream": True, "max_tokens": 64},
                        ) as rs:
                            self.assertEqual(rs.status, 200)
                            await rs.text()
                        self.assertNotIn("return_token_ids", received_bodies[-1])

                        # 2. Client explicitly asking return_token_ids=True gets token_ids preserved AND cached!
                        async with cli.post(
                            f"{base}/v1/chat/completions",
                            headers={"X-Session-ID": "s_explicit_rt"},
                            json={"messages": m1, "return_token_ids": True, "max_tokens": 64},
                        ) as r1:
                            self.assertEqual(r1.status, 200)
                            d1 = await r1.json()
                        self.assertIn("token_ids", d1["choices"][0])
                        self.assertIn("prompt_token_ids", d1["choices"][0])
                        p1 = d1["choices"][0]["prompt_token_ids"]
                        o1 = d1["choices"][0]["token_ids"]

                        # Next turn (without return_token_ids) still splices o1 cleanly and strips response token_ids!
                        m2 = m1 + [d1["choices"][0]["message"], {"role": "user", "content": "u2"}]
                        async with cli.post(
                            f"{base}/v1/chat/completions",
                            headers={"X-Session-ID": "s_explicit_rt"},
                            json={"messages": m2, "max_tokens": 64},
                        ) as r2:
                            self.assertEqual(r2.status, 200)
                            d2 = await r2.json()
                        self.assertNotIn("token_ids", d2["choices"][0])
                        self.assertEqual(received_bodies[-1]["input_ids"][: len(p1) + len(o1)], p1 + o1)
                        self.assertEqual(rtr.output_ids_cache_hits, 1)
                finally:
                    await r_runner.cleanup()
                    await b_runner.cleanup()

        asyncio.run(_run())

    def test_preserve_thinking_false_refuses_splice_and_lru_cache_is_bounded(self) -> None:
        """Verify preserve_thinking=False never splices corrupted <think> history and LRU stays bounded."""
        async def _run() -> None:
            with tempfile.TemporaryDirectory() as td:
                td_p = Path(td)
                tok = _Qwen38DriftMockTokenizer()
                received_bodies: list[dict[str, Any]] = []

                async def backend_chat(request: web.Request) -> web.Response:
                    body = await request.json()
                    received_bodies.append(body)
                    out_ids = tok.build_drifted_output_ids(reasoning="secret abc", content="vis abc", include_im_end=True)
                    ch: dict[str, Any] = {
                        "message": {"role": "assistant", "reasoning_content": "secret abc", "content": "vis abc"},
                        "finish_reason": "stop",
                        "matched_stop": tok.IM_END,
                    }
                    if body.get("return_token_ids") and "input_ids" in body:
                        ch["token_ids"] = out_ids
                        ch["prompt_token_ids"] = body["input_ids"]
                    return web.json_response(
                        {
                            "choices": [ch],
                            "usage": {"prompt_tokens": len(body.get("input_ids") or [10]), "completion_tokens": len(out_ids)},
                        }
                    )

                b_app = web.Application()
                b_app.router.add_post("/v1/chat/completions", backend_chat)
                b_runner, b_port = await self._start_server(b_app)

                rtr = self._make_router(
                    td_p,
                    tok,
                    backend_url=f"http://127.0.0.1:{b_port}",
                    output_ids_cache_max_entries=3,
                )
                r_app = web.Application()
                r_app.on_startup.append(rtr.start_session)
                r_app.on_cleanup.append(rtr.close_session)
                r_app.router.add_post("/v1/chat/completions", rtr.handle_chat_completions)
                r_runner, r_port = await self._start_server(r_app)

                try:
                    async with aiohttp.ClientSession() as cli:
                        base = f"http://127.0.0.1:{r_port}"

                        # 1. Bounded LRU: 6 distinct sessions -> _output_ids_cache stays <= 3
                        for i in range(6):
                            msgs_i = [
                                {"role": "system", "content": f"sys {i}"},
                                {"role": "user", "content": f"u {i}"},
                            ]
                            async with cli.post(
                                f"{base}/v1/chat/completions",
                                headers={"X-Session-ID": f"lru_{i}"},
                                json={"messages": msgs_i, "max_tokens": 64},
                            ) as resp:
                                self.assertEqual(resp.status, 200)
                        self.assertLessEqual(len(rtr._output_ids_cache), 3)

                        # 2. preserve_thinking=False -> splice spec probe rejects (with_asst_user drops <think>)
                        #    and falls back 100% safely to exact HF apply_chat_template (zero leaked <think> tokens!)
                        ctk_strip = {"preserve_thinking": False}
                        m1 = [{"role": "system", "content": "sys"}, {"role": "user", "content": "u1"}]
                        async with cli.post(
                            f"{base}/v1/chat/completions",
                            headers={"X-Session-ID": "s_pt_false"},
                            json={"messages": m1, "chat_template_kwargs": ctk_strip, "max_tokens": 64},
                        ) as r1:
                            self.assertEqual(r1.status, 200)
                        m2 = m1 + [
                            {"role": "assistant", "reasoning_content": "secret abc", "content": "vis abc"},
                            {"role": "user", "content": "u2"},
                        ]
                        async with cli.post(
                            f"{base}/v1/chat/completions",
                            headers={"X-Session-ID": "s_pt_false"},
                            json={"messages": m2, "chat_template_kwargs": ctk_strip, "max_tokens": 64},
                        ) as r2:
                            self.assertEqual(r2.status, 200)
                        self.assertEqual(rtr.output_ids_cache_hits, 0)
                        self.assertEqual(rtr.output_ids_cache_misses, 1)
                        expected_pt_false = tok.apply_chat_template(
                            m2, tokenize=True, add_generation_prompt=True, preserve_thinking=False
                        )
                        self.assertEqual(received_bodies[-1]["input_ids"], expected_pt_false)
                        self.assertNotIn(tok.THINK_CLOSE, received_bodies[-1]["input_ids"])
                        self.assertNotIn(tok.TOK_A, received_bodies[-1]["input_ids"])
                finally:
                    await r_runner.cleanup()
                    await b_runner.cleanup()

        asyncio.run(_run())


if __name__ == "__main__":
    unittest.main()
