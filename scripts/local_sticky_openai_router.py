#!/usr/bin/env python3
"""Prefix-sticky OpenAI-compatible router + telemetry proxy for 8xH200 E2E benchmarks.

Sits on `127.0.0.1:<port>` in front of `N` local vLLM or SGLang replicas (e.g. `DP=4 x TP=2` or `DP=8 x TP=1`):
  1. Sticky task/prefix routing: hashes `(messages[0], messages[1])` and assigns new task prefixes
     to the replica with the fewest assigned task prefixes (tie-broken by live inflight count),
     giving balanced load across all `N` replicas AND 100% multi-turn + cross-repeat (`x5`) prefix-cache locality.
  2. Preserved-thinking (`<think>...</think>`) normalization across vLLM 0.23 and SGLang 0.5.17.
  3. Non-blocking `/tokenize` endpoint offloaded to a `ThreadPoolExecutor` so 100K-token Jinja
     `apply_chat_template` calls never stall the `asyncio` HTTP proxy loop.
  4. Enforces `--default-max-tokens` (`32768`) whenever omitted by clients (`Terminus-2` / `litellm`)
     so runaway `<think>` loops cannot spin to 60K-200K tokens on a single turn.
  5. Supports both non-streaming JSON normalization (`stream=False`, used by `Terminus-2` & `mini-swe-agent`)
     and native SSE passthrough (`stream=True`, used by `serving_throughput_sweep_8xh200.py` for TTFT/ITL).
"""

from __future__ import annotations

import argparse
import asyncio
import codecs
from collections import OrderedDict, deque
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import re
import threading
import time
from typing import Any
import zlib

import aiohttp
from aiohttp import web
from transformers import AutoTokenizer

THINK_RE = re.compile(r"^\s*<think>\s*(.*?)\s*</think>\s*(.*)$", re.DOTALL)


class StickyRouter:
    def __init__(
        self,
        *,
        backends: list[str],
        backend_type: str,
        history_think_mode: str,
        tokenizer_path: str,
        served_name: str,
        stats_out: Path,
        calls_jsonl: Path,
        default_max_tokens: int = 65536,
        max_model_len: int = 262144,
        max_input_tokens: int = 0,
        min_avail_output_tokens: int = 16,
        routing_policy: str = "session_least_kv",
        enforce_qwen38_thinking_sampling: bool = True,
        exact_tokenize_threshold_ratio: float | None = None,
        clamp_safety_margin: int | None = None,
        exact_tok_concurrency: int | None = None,
        tok_pool_workers: int | None = None,
        msg_tok_cache_max_entries: int = 65536,
        enable_input_ids_passthrough: bool = False,
        input_ids_cache_max_sessions: int = 256,
        input_ids_cache_max_prefixes_per_session: int = 8,
        output_ids_cache_max_entries: int | None = None,
        enable_edf_priority: bool = False,
        tokenizer: Any = None,
    ) -> None:
        self.backends = [b.rstrip("/") for b in backends]
        self.backend_type = backend_type  # "vllm" or "sglang"
        self.history_think_mode = history_think_mode
        self.served_name = served_name
        self.stats_out = stats_out
        self.calls_jsonl = calls_jsonl
        self.default_max_tokens = default_max_tokens
        self.max_model_len = max_model_len
        self.max_input_tokens = (
            int(max_input_tokens)
            if int(max_input_tokens) > 0
            else max(0, int(max_model_len) - int(default_max_tokens))
        )
        self.min_avail_output_tokens = max(1, int(min_avail_output_tokens))
        self.routing_policy = routing_policy
        self.enforce_sampling = enforce_qwen38_thinking_sampling
        if exact_tokenize_threshold_ratio is None:
            env_ratio = os.environ.get("ROUTER_EXACT_TOKENIZE_THRESHOLD_RATIO", "").strip()
            exact_tokenize_threshold_ratio = float(env_ratio) if env_ratio else 0.92
        self.exact_tokenize_threshold_ratio = max(0.05, min(0.98, float(exact_tokenize_threshold_ratio)))
        if clamp_safety_margin is None:
            env_margin = os.environ.get("ROUTER_CLAMP_SAFETY_MARGIN", "").strip()
            clamp_safety_margin = int(env_margin) if env_margin else 2048
        self.clamp_safety_margin = max(0, int(clamp_safety_margin))
        if exact_tok_concurrency is None:
            env_conc = os.environ.get("ROUTER_EXACT_TOK_CONCURRENCY", "").strip()
            exact_tok_concurrency = int(env_conc) if env_conc else 2
        self.exact_tok_concurrency = max(1, int(exact_tok_concurrency))
        if tok_pool_workers is None:
            env_workers = os.environ.get("ROUTER_TOK_POOL_WORKERS", "").strip()
            tok_pool_workers = int(env_workers) if env_workers else 16
        tok_workers_val = int(tok_pool_workers)
        if tok_workers_val < 1:
            raise ValueError(f"tok_pool_workers must be >= 1, got {tok_pool_workers!r}")
        self.tok_pool_workers = tok_workers_val
        self._msg_tok_cache_max = max(256, int(msg_tok_cache_max_entries))
        self.enable_input_ids_passthrough = bool(enable_input_ids_passthrough)
        self._input_ids_cache_max_sessions = max(1, int(input_ids_cache_max_sessions))
        self._input_ids_cache_max_prefixes_per_session = max(
            1, int(input_ids_cache_max_prefixes_per_session)
        )
        self._output_ids_cache_max_entries = (
            max(1, int(output_ids_cache_max_entries))
            if output_ids_cache_max_entries is not None
            else max(256, self._input_ids_cache_max_sessions * 4)
        )
        self.enable_edf_priority = bool(enable_edf_priority)

        self.stats_out.parent.mkdir(parents=True, exist_ok=True)
        self.calls_jsonl.parent.mkdir(parents=True, exist_ok=True)
        self._calls_fp = self.calls_jsonl.open("a", buffering=1, encoding="utf-8")

        if tokenizer is not None:
            self.tokenizer = tokenizer
        else:
            print(
                f"[router] Loading tokenizer from {tokenizer_path} (routing_policy={routing_policy}) ...",
                flush=True,
            )
            self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, trust_remote_code=True)
        self.tok_pool = ThreadPoolExecutor(max_workers=self.tok_pool_workers, thread_name_prefix="router-tok")
        self._tok_cache_lock = threading.Lock()
        self._msg_tok_cache: OrderedDict[tuple[Any, ...], int] = OrderedDict()
        self._tools_tok_cache: OrderedDict[tuple[int, int], int] = OrderedDict()
        self._input_ids_cache_lock = threading.Lock()
        self._input_ids_cache: OrderedDict[tuple[str, int, str], dict[str, Any]] = OrderedDict()
        self._input_ids_sid_to_keys: dict[str, list[tuple[str, int, str]]] = {}
        self._input_ids_verified_phases: set[tuple[str, str]] = set()
        self._output_ids_cache: OrderedDict[tuple[str, int, str, str, str], dict[str, Any]] = OrderedDict()
        self._asst_splice_spec_cache: dict[tuple[str, bool], dict[str, Any] | None] = {}
        self._output_ids_return_disabled = False
        self._input_ids_disabled = False
        self._input_ids_disable_reason: str | None = None
        self._exact_tok_sem: asyncio.Semaphore | None = None
        self._exact_tok_sem_loop: asyncio.AbstractEventLoop | None = None
        self.session: aiohttp.ClientSession | None = None

        self.sticky_map: dict[str, int] = {}
        # session_id_or_lineage_hash -> (replica_idx, last_total_kv_tokens, last_seen_ts)
        self.session_state: dict[str, tuple[int, int, float]] = {}
        self.session_first_seen: dict[str, float] = {}
        self.lineage_to_session: dict[str, str] = {}
        self._next_anon_sess = 0
        self.assigned_prefixes = [0] * len(self.backends)
        self.inflight = [0] * len(self.backends)
        self.inflight_kv_est = [0] * len(self.backends)
        self.replica_calls = [0] * len(self.backends)
        self.replica_completion_tokens = [0] * len(self.backends)
        self._backend_booted = [False] * len(self.backends)

        self.started_at = time.time()
        self.first_call_at: float | None = None
        self.last_call_done_at: float | None = None
        self.total_calls = 0
        self.error_calls = 0
        self.prompt_overflow_400_calls = 0
        self.unclamped_budget_400_calls = 0
        self.backend_5xx_calls = 0
        self.clamped_max_tokens_calls = 0
        self.length_truncated_calls = 0
        self.tok_count_calls = 0
        self.tok_count_fastpath_hits = 0
        self.tok_count_exact_fallbacks = 0
        self.input_ids_passthrough_hits = 0
        self.input_ids_passthrough_fallbacks = 0
        self.input_ids_cache_hits = 0
        self.output_ids_cache_hits = 0
        self.output_ids_cache_misses = 0
        self.output_ids_tokens_spliced = 0
        self._tok_count_latencies_ms: deque[float] = deque(maxlen=4096)
        self.total_prompt_tokens = 0
        self.total_cached_tokens = 0
        self.total_completion_tokens = 0
        self.sum_call_latency_s = 0.0
        self.ctx_buckets = {
            "le_16k": 0,
            "16k_32k": 0,
            "32k_64k": 0,
            "64k_128k": 0,
            "gt_128k": 0,
        }
        self._active_calls = 0
        self._active_since: float | None = None
        self.llm_busy_wall_s = 0.0

    async def start_session(self, _app: web.Application) -> None:
        timeout = aiohttp.ClientTimeout(total=7200, connect=30, sock_read=7200)
        connector = aiohttp.TCPConnector(limit=1024, limit_per_host=512, keepalive_timeout=4.0)
        self.session = aiohttp.ClientSession(timeout=timeout, connector=connector)

    async def close_session(self, _app: web.Application) -> None:
        self._write_stats()
        self._calls_fp.flush()
        self._calls_fp.close()
        self.tok_pool.shutdown(wait=False)
        if self.session is not None:
            await self.session.close()

    @staticmethod
    def _msg_sig(m: dict[str, Any]) -> str:
        rc = str(m.get("reasoning_content") or m.get("reasoning") or "")
        ct = str(m.get("content") or "")
        return f"{m.get('role', '')}:{rc[:512]}:{rc[-512:]}:{ct[:512]}:{ct[-512:]}:{len(rc)}:{len(ct)}"

    def _resident_kv_per_replica(self, now: float, ttl_s: float = 180.0) -> list[int]:
        res = [0] * len(self.backends)
        stale = []
        for sid, (rep, kv_tok, ts) in self.session_state.items():
            if now - ts <= ttl_s:
                res[rep] += kv_tok
            elif now - ts > 1800.0:
                stale.append(sid)
        for sid in stale:
            self.session_state.pop(sid, None)
            self.session_first_seen.pop(sid, None)
        return res

    def _record_session_first_seen(self, sid: str, now: float | None = None) -> float:
        ts = self.session_first_seen.get(sid)
        if ts is None:
            ts = time.time() if now is None else now
            self.session_first_seen[sid] = ts
            if len(self.session_first_seen) > 50000:
                for old_sid in list(self.session_first_seen.keys())[:10000]:
                    if old_sid not in self.session_state:
                        self.session_first_seen.pop(old_sid, None)
        return ts

    @staticmethod
    def _get_header_ci(headers: Any, name: str) -> str | None:
        if not headers:
            return None
        val = headers.get(name)
        if val is not None:
            return str(val)
        lname = name.lower()
        for k, v in headers.items():
            if str(k).lower() == lname:
                return str(v)
        return None

    def _resolve_edf_priority(
        self,
        headers: Any,
        sid: str,
        body: dict[str, Any],
        *,
        now: float | None = None,
    ) -> int | None:
        """Resolve native SGLang EDF priority when --enable-edf-priority is active.

        Respects explicit `body["priority"]`, then `X-Trial-Deadline-Epoch` header
        (Unix seconds), then automatic `int(session_first_seen[sid])` so older
        sessions closer to trial deadline run first under `--schedule-low-priority-values-first`.
        """
        if not self.enable_edf_priority:
            return None
        if body.get("priority") is not None:
            return int(body["priority"])
        raw_deadline = self._get_header_ci(headers, "X-Trial-Deadline-Epoch")
        if raw_deadline is not None and raw_deadline.strip():
            try:
                prio = int(float(raw_deadline.strip()))
                body["priority"] = prio
                return prio
            except (TypeError, ValueError):
                pass
        first_ts = self._record_session_first_seen(sid, now=now)
        prio = int(first_ts)
        body["priority"] = prio
        return prio

    @staticmethod
    def _head_key(messages: list[dict[str, Any]]) -> str:
        head_slice = (
            messages[:2]
            if (messages and messages[0].get("role") == "system")
            else messages[:1]
        )
        head = [f"{m.get('role', '')}:{m.get('content', '')}" for m in head_slice]
        return hashlib.sha256("\n---\n".join(head).encode("utf-8", errors="ignore")).hexdigest()[:24]

    def _peek_session_id(
        self,
        messages: list[dict[str, Any]],
        explicit_session_id: str | None = None,
    ) -> str | None:
        """Read-only session ID lookup (no replica-assignment mutation) for pre-routing cache probes."""
        if self.routing_policy in ("prefix_hash", "session_hash"):
            return explicit_session_id or self._head_key(messages)
        if explicit_session_id:
            return explicit_session_id
        head_key = self._head_key(messages)
        for pos in range(len(messages) - 1, 0, -1):
            if messages[pos].get("role") == "assistant":
                lin_key = hashlib.sha256(
                    f"{head_key}|{pos}|{self._msg_sig(messages[pos])}".encode("utf-8", errors="ignore")
                ).hexdigest()[:28]
                sid = self.lineage_to_session.get(lin_key)
                if sid and sid in self.session_state:
                    return sid
                break
        return None

    def _pick_replica(
        self,
        messages: list[dict[str, Any]],
        explicit_session_id: str | None = None,
        est_kv: int = 1024,
    ) -> tuple[int, str]:
        head_key = self._head_key(messages)
        single_replica = len(self.backends) == 1
        now = time.time()

        if self.routing_policy == "prefix_hash":
            idx = 0 if single_replica else self.sticky_map.get(head_key)
            if idx is None:
                idx = min(range(len(self.backends)), key=lambda i: (self.assigned_prefixes[i], self.inflight[i], i))
                self.sticky_map[head_key] = idx
                self.assigned_prefixes[idx] += 1
            elif single_replica and head_key not in self.sticky_map:
                self.sticky_map[head_key] = 0
                self.assigned_prefixes[0] += 1
            sid = explicit_session_id or head_key
            self._record_session_first_seen(sid, now)
            return idx, sid

        if self.routing_policy == "session_hash":
            skey = explicit_session_id or head_key
            idx = 0 if single_replica else self.sticky_map.get(skey)
            if idx is None:
                hval = int(hashlib.sha256(skey.encode("utf-8", errors="ignore")).hexdigest()[:12], 16)
                idx = hval % len(self.backends)
                self.sticky_map[skey] = idx
                self.assigned_prefixes[idx] += 1
            elif single_replica and skey not in self.sticky_map:
                self.sticky_map[skey] = 0
                self.assigned_prefixes[0] += 1
            self._record_session_first_seen(skey, now)
            return idx, skey

        # 1. Explicit X-Session-ID header if provided by client
        if explicit_session_id and explicit_session_id in self.session_state:
            rep, kv_tok, _ = self.session_state[explicit_session_id]
            self.session_state[explicit_session_id] = (rep, max(kv_tok, est_kv), now)
            self._record_session_first_seen(explicit_session_id, now)
            return rep, explicit_session_id

        # 2. Assistant-turn lineage lookup for headerless multi-turn clients (e.g. Harbor Terminus-2)
        if not explicit_session_id:
            for pos in range(len(messages) - 1, 0, -1):
                if messages[pos].get("role") == "assistant":
                    lin_key = hashlib.sha256(
                        f"{head_key}|{pos}|{self._msg_sig(messages[pos])}".encode("utf-8", errors="ignore")
                    ).hexdigest()[:28]
                    sid = self.lineage_to_session.get(lin_key)
                    if sid and sid in self.session_state:
                        rep, kv_tok, _ = self.session_state[sid]
                        self.session_state[sid] = (rep, max(kv_tok, est_kv), now)
                        self._record_session_first_seen(sid, now)
                        return rep, sid
                    break

        # 3. Brand-new session (Turn 1): assign to replica with lowest effective KV load (or 0 on single replica)
        if single_replica:
            idx = 0
            if len(self.session_state) > 2048:
                self._resident_kv_per_replica(now)
        else:
            res_kv = self._resident_kv_per_replica(now)
            idx = min(
                range(len(self.backends)),
                key=lambda i: (
                    self.inflight_kv_est[i] + int(0.35 * res_kv[i]),
                    self.inflight[i],
                    self.assigned_prefixes[i],
                    i,
                ),
            )
        sid = explicit_session_id or f"{head_key[:12]}_{self._next_anon_sess}"
        if not explicit_session_id:
            self._next_anon_sess += 1
        self.session_state[sid] = (idx, max(1024, est_kv), now)
        self._record_session_first_seen(sid, now)
        self.assigned_prefixes[idx] += 1
        return idx, sid

    @staticmethod
    def _compute_output_diagnostics(
        rc_text: str,
        ct_text: str,
        *,
        raw_text: str = "",
    ) -> dict[str, Any]:
        """Lightweight O(1) death-spiral diagnostics on the last 4096 chars of output."""
        full_text = f"{rc_text}{ct_text}"
        has_close_think = bool(
            "</think>" in full_text
            or "</think>" in raw_text
            or (len(ct_text) > 0 and len(rc_text) > 0)
        )
        tail_bytes = full_text[-4096:].encode("utf-8", errors="ignore")
        tail_zlib_ratio = (
            round(len(zlib.compress(tail_bytes, level=1)) / len(tail_bytes), 4)
            if tail_bytes
            else None
        )
        return {
            "tail_zlib_ratio": tail_zlib_ratio,
            "has_close_think": has_close_think,
        }

    def _register_session_turn(
        self,
        sid: str,
        rep: int,
        req_messages: list[dict[str, Any]],
        assistant_msg: dict[str, Any] | None,
        total_kv_tok: int,
    ) -> None:
        now = time.time()
        prev_kv = self.session_state.get(sid, (rep, 0, now))[1]
        self.session_state[sid] = (rep, max(prev_kv, total_kv_tok), now)
        if assistant_msg is not None and len(req_messages) >= 1:
            head_key = self._head_key(req_messages)
            asst_pos = len(req_messages)
            lin_key = hashlib.sha256(
                f"{head_key}|{asst_pos}|{self._msg_sig(assistant_msg)}".encode("utf-8", errors="ignore")
            ).hexdigest()[:28]
            self.lineage_to_session[lin_key] = sid
            if len(self.lineage_to_session) > 50000:
                # Trim oldest 10K entries
                for k in list(self.lineage_to_session.keys())[:10000]:
                    self.lineage_to_session.pop(k, None)

    def _normalize_inbound_messages(self, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for m in messages:
            role = m.get("role")
            content = m.get("content")
            if content is None:
                content = ""
            if role == "assistant":
                r = m.get("reasoning_content")
                if r is None:
                    r = m.get("reasoning")
                d: dict[str, Any] = {"role": "assistant", "content": content}
                if r:
                    if self.history_think_mode == "inline":
                        if "<think>" not in str(content):
                            d["content"] = f"<think>\n{r}\n</think>\n{content}"
                    else:
                        d["reasoning"] = r
                        d["reasoning_content"] = r
                if "tool_calls" in m and m["tool_calls"]:
                    d["tool_calls"] = m["tool_calls"]
                out.append(d)
            else:
                nm = dict(m)
                if nm.get("content") is None:
                    nm["content"] = ""
                out.append(nm)
        return out

    @staticmethod
    def _normalize_outbound_response(resp: dict[str, Any]) -> dict[str, Any]:
        for ch in resp.get("choices") or []:
            msg = ch.get("message")
            if not isinstance(msg, dict):
                continue
            r = msg.get("reasoning_content")
            if r is None:
                r = msg.get("reasoning")
            content = msg.get("content") or ""
            if not r and isinstance(content, str) and ("<think>" in content or "</think>" in content):
                m = THINK_RE.match(content)
                if m:
                    r = m.group(1)
                    msg["content"] = m.group(2)
                elif "</think>" in content:
                    parts = content.split("</think>", 1)
                    r = parts[0].lstrip()
                    if r.startswith("<think>"):
                        r = r[len("<think>") :].lstrip()
                    msg["content"] = parts[1].lstrip()
                elif content.lstrip().startswith("<think>") and "</think>" not in content:
                    r = content.lstrip()[len("<think>") :].lstrip()
                    msg["content"] = ""
            if r is not None:
                msg["reasoning_content"] = r
                msg["reasoning"] = r
        return resp

    def _bucket_for_prompt(self, n: int) -> str:
        if n <= 16384:
            return "le_16k"
        if n <= 32768:
            return "16k_32k"
        if n <= 65536:
            return "32k_64k"
        if n <= 131072:
            return "64k_128k"
        return "gt_128k"

    def _mark_enter(self, now: float) -> None:
        if self.first_call_at is None:
            self.first_call_at = now
        if self._active_calls == 0:
            self._active_since = now
        self._active_calls += 1

    def _mark_exit(self, now: float) -> None:
        self._active_calls = max(0, self._active_calls - 1)
        self.last_call_done_at = now
        if self._active_calls == 0 and self._active_since is not None:
            self.llm_busy_wall_s += max(0.0, now - self._active_since)
            self._active_since = None

    @staticmethod
    def _percentile(samples: list[float], pct: float) -> float:
        if not samples:
            return 0.0
        s = sorted(samples)
        if len(s) == 1:
            return round(s[0], 3)
        idx = (pct / 100.0) * (len(s) - 1)
        lo = int(idx)
        hi = min(len(s) - 1, lo + 1)
        frac = idx - lo
        return round(s[lo] * (1.0 - frac) + s[hi] * frac, 3)

    def snapshot_stats(self) -> dict[str, Any]:
        now = time.time()
        busy = self.llm_busy_wall_s
        if self._active_calls > 0 and self._active_since is not None:
            busy += max(0.0, now - self._active_since)
        span = 0.0
        if self.first_call_at is not None:
            end_t = now if self._active_calls > 0 else (self.last_call_done_at or now)
            span = max(1e-6, end_t - self.first_call_at)
        tok_lat = list(self._tok_count_latencies_ms)
        return {
            "backend_type": self.backend_type,
            "history_think_mode": self.history_think_mode,
            "backends": self.backends,
            "served_name": self.served_name,
            "started_at": self.started_at,
            "first_call_at": self.first_call_at,
            "last_call_done_at": self.last_call_done_at,
            "active_span_s": round(span, 3),
            "llm_busy_wall_s": round(busy, 3),
            "active_calls": self._active_calls,
            "total_calls": self.total_calls,
            "error_calls": self.error_calls,
            "prompt_overflow_400_calls": self.prompt_overflow_400_calls,
            "unclamped_budget_400_calls": self.unclamped_budget_400_calls,
            "backend_5xx_calls": self.backend_5xx_calls,
            "clamped_max_tokens_calls": self.clamped_max_tokens_calls,
            "length_truncated_calls": self.length_truncated_calls,
            "tok_count_calls": self.tok_count_calls,
            "tok_count_fastpath_hits": self.tok_count_fastpath_hits,
            "tok_count_exact_fallbacks": self.tok_count_exact_fallbacks,
            "tok_count_ms_p50": self._percentile(tok_lat, 50.0),
            "tok_count_ms_p95": self._percentile(tok_lat, 95.0),
            "exact_tokenize_threshold_ratio": self.exact_tokenize_threshold_ratio,
            "clamp_safety_margin": self.clamp_safety_margin,
            "exact_tok_concurrency": self.exact_tok_concurrency,
            "tok_pool_workers": self.tok_pool_workers,
            "enable_input_ids_passthrough": self.enable_input_ids_passthrough,
            "input_ids_passthrough_disabled": self._input_ids_disabled,
            "input_ids_passthrough_hits": self.input_ids_passthrough_hits,
            "input_ids_passthrough_fallbacks": self.input_ids_passthrough_fallbacks,
            "input_ids_cache_hits": self.input_ids_cache_hits,
            "output_ids_cache_hits": self.output_ids_cache_hits,
            "output_ids_cache_misses": self.output_ids_cache_misses,
            "output_ids_tokens_spliced": self.output_ids_tokens_spliced,
            "enable_edf_priority": self.enable_edf_priority,
            "total_prompt_tokens": self.total_prompt_tokens,
            "total_cached_tokens": self.total_cached_tokens,
            "prefix_cache_hit_rate": round(
                self.total_cached_tokens / max(1, self.total_prompt_tokens), 4
            ),
            "total_completion_tokens": self.total_completion_tokens,
            "effective_output_tok_s_over_span": round(
                self.total_completion_tokens / span, 2
            )
            if span > 0
            else 0.0,
            "effective_output_tok_s_over_busy": round(
                self.total_completion_tokens / busy, 2
            )
            if busy > 0
            else 0.0,
            "sum_call_latency_s": round(self.sum_call_latency_s, 3),
            "routing_policy": self.routing_policy,
            "max_input_tokens": self.max_input_tokens,
            "min_avail_output_tokens": self.min_avail_output_tokens,
            "assigned_prefixes_per_replica": list(self.assigned_prefixes),
            "inflight_per_replica": list(self.inflight),
            "inflight_kv_est_per_replica": list(self.inflight_kv_est),
            "resident_kv_est_per_replica": self._resident_kv_per_replica(now),
            "replica_calls": list(self.replica_calls),
            "replica_completion_tokens": list(self.replica_completion_tokens),
            "ctx_buckets": dict(self.ctx_buckets),
        }

    def _write_stats(self) -> None:
        snap = self.snapshot_stats()
        tmp = self.stats_out.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(snap, indent=2) + "\n")
        tmp.replace(self.stats_out)

    async def handle_health(self, _req: web.Request) -> web.Response:
        assert self.session is not None

        async def _probe(idx: int, b: str) -> tuple[str, int, str]:
            # Once an SGLang backend has passed initial /health readiness, also accept /get_model_info
            # if SGLang's synthetic /health_generate endpoint blocks behind non-streaming prefills.
            if self.backend_type == "sglang" and self._backend_booted[idx]:
                try:
                    async with self.session.get(f"{b}/health", timeout=aiohttp.ClientTimeout(total=4)) as r:
                        if r.status == 200:
                            return b, 200, ""
                except asyncio.TimeoutError:
                    pass
                except Exception as e:
                    return b, 0, str(e)
                try:
                    async with self.session.get(f"{b}/get_model_info", timeout=aiohttp.ClientTimeout(total=4)) as r:
                        return b, r.status, ""
                except Exception as e:
                    return b, 0, str(e)
            try:
                async with self.session.get(f"{b}/health", timeout=aiohttp.ClientTimeout(total=15)) as r:
                    if r.status == 200:
                        self._backend_booted[idx] = True
                    return b, r.status, ""
            except Exception as e:
                return b, 0, str(e)

        results = await asyncio.gather(*(_probe(i, b) for i, b in enumerate(self.backends)))
        for b, st, err in results:
            if st != 200:
                payload: dict[str, Any] = {"ok": False, "backend": b}
                if err:
                    payload["error"] = err
                else:
                    payload["status"] = st
                return web.json_response(payload, status=503)
        return web.json_response({"ok": True, "backends": len(self.backends)})

    async def handle_models(self, _req: web.Request) -> web.Response:
        return web.json_response(
            {
                "object": "list",
                "data": [
                    {
                        "id": self.served_name,
                        "object": "model",
                        "owned_by": "local",
                        "max_model_len": self.max_model_len,
                    }
                ],
            }
        )

    async def handle_stats(self, _req: web.Request) -> web.Response:
        self._write_stats()
        return web.json_response(self.snapshot_stats())

    async def handle_reset_stats(self, _req: web.Request) -> web.Response:
        self.first_call_at = None
        self.last_call_done_at = None
        self.total_calls = 0
        self.error_calls = 0
        self.prompt_overflow_400_calls = 0
        self.unclamped_budget_400_calls = 0
        self.backend_5xx_calls = 0
        self.clamped_max_tokens_calls = 0
        self.length_truncated_calls = 0
        self.tok_count_calls = 0
        self.tok_count_fastpath_hits = 0
        self.tok_count_exact_fallbacks = 0
        self.input_ids_passthrough_hits = 0
        self.input_ids_passthrough_fallbacks = 0
        self.input_ids_cache_hits = 0
        self.output_ids_cache_hits = 0
        self.output_ids_cache_misses = 0
        self.output_ids_tokens_spliced = 0
        self._tok_count_latencies_ms.clear()
        with self._tok_cache_lock:
            self._msg_tok_cache.clear()
            self._tools_tok_cache.clear()
        with self._input_ids_cache_lock:
            self._input_ids_cache.clear()
            self._input_ids_sid_to_keys.clear()
            self._output_ids_cache.clear()
            self._asst_splice_spec_cache.clear()
        self.total_prompt_tokens = 0
        self.total_cached_tokens = 0
        self.total_completion_tokens = 0
        self.sum_call_latency_s = 0.0
        for k in self.ctx_buckets:
            self.ctx_buckets[k] = 0
        now = time.time()
        self.llm_busy_wall_s = 0.0
        self._active_since = now if self._active_calls > 0 else None
        self.sticky_map.clear()
        self.session_state.clear()
        self.session_first_seen.clear()
        self.lineage_to_session.clear()
        self.assigned_prefixes = [0] * len(self.backends)
        for i in range(len(self.backends)):
            if self.inflight[i] == 0:
                self.inflight_kv_est[i] = 0
        self.replica_calls = [0] * len(self.backends)
        self.replica_completion_tokens = [0] * len(self.backends)
        self._write_stats()
        return web.json_response({"reset": True})

    @staticmethod
    def _serialize_msg_field(val: Any) -> str:
        if val is None:
            return ""
        if isinstance(val, str):
            return val
        return json.dumps(val, sort_keys=True, ensure_ascii=False, separators=(",", ":"))

    @classmethod
    def _message_cache_key(cls, m: dict[str, Any]) -> tuple[Any, ...]:
        role = str(m.get("role") or "")
        content_s = cls._serialize_msg_field(m.get("content"))
        rc = m.get("reasoning_content")
        if rc is None:
            rc = m.get("reasoning")
        rc_s = cls._serialize_msg_field(rc)
        tc = m.get("tool_calls")
        tc_s = cls._serialize_msg_field(tc) if tc else ""
        name_s = str(m.get("name") or "")
        tcid_s = str(m.get("tool_call_id") or "")
        # Zero-copy C SipHash-1-3 over full text + exact lengths (in-process LRU cache only).
        return (
            role,
            name_s,
            tcid_s,
            len(content_s),
            hash(content_s),
            len(rc_s),
            hash(rc_s),
            len(tc_s),
            hash(tc_s),
        )

    @staticmethod
    def _extract_token_ids(raw: Any) -> list[int]:
        if hasattr(raw, "keys") and "input_ids" in raw:
            raw = raw["input_ids"]
        if isinstance(raw, list):
            return raw
        return list(raw)

    def _encode_ids(self, text: str) -> list[int]:
        if not text:
            return []
        return self._extract_token_ids(self.tokenizer.encode(text, add_special_tokens=False))

    def _encode_len(self, text: str) -> int:
        if not text:
            return 0
        return len(self._encode_ids(text))

    def _count_single_message_tokens(self, m: dict[str, Any]) -> int:
        """Strictly conservative per-message token count including chat-template framing."""
        content_s = self._serialize_msg_field(m.get("content"))
        rc = m.get("reasoning_content")
        if rc is None:
            rc = m.get("reasoning")
        rc_s = self._serialize_msg_field(rc)
        tc = m.get("tool_calls")
        tc_s = self._serialize_msg_field(tc) if tc else ""
        name_s = str(m.get("name") or "")
        tcid_s = str(m.get("tool_call_id") or "")
        tok = (
            self._encode_len(content_s)
            + self._encode_len(rc_s)
            + self._encode_len(tc_s)
            + self._encode_len(name_s)
            + self._encode_len(tcid_s)
        )
        # Conservative ChatML framing overhead (+10 tok/msg vs Qwen3.8's ~6-8 actual tok/msg + tool call XML tags).
        tc_extra = 16 * len(tc) if isinstance(tc, list) else (16 if tc else 0)
        return tok + 10 + tc_extra

    def _estimate_prompt_tokens_fast_sync(self, body: dict[str, Any]) -> int:
        """Incremental per-message cached conservative prompt token estimate (no Jinja template render)."""
        msgs = body.get("messages") or []
        keys = [self._message_cache_key(m) for m in msgs]
        total = 64  # Base framing overhead (BOS + system/generation prompt)
        misses: list[tuple[int, tuple[Any, ...]]] = []

        with self._tok_cache_lock:
            for idx, key in enumerate(keys):
                cached = self._msg_tok_cache.get(key)
                if cached is not None:
                    self._msg_tok_cache.move_to_end(key)
                    total += cached
                else:
                    misses.append((idx, key))

        if misses:
            computed: dict[tuple[Any, ...], int] = {}
            for idx, key in misses:
                if key not in computed:
                    computed[key] = self._count_single_message_tokens(msgs[idx])
                total += computed[key]
            with self._tok_cache_lock:
                for key, val in computed.items():
                    self._msg_tok_cache[key] = val
                    self._msg_tok_cache.move_to_end(key)
                while len(self._msg_tok_cache) > self._msg_tok_cache_max:
                    self._msg_tok_cache.popitem(last=False)

        tools = body.get("tools")
        if tools:
            tools_s = self._serialize_msg_field(tools)
            t_key = (len(tools_s), hash(tools_s))
            with self._tok_cache_lock:
                t_tok = self._tools_tok_cache.get(t_key)
                if t_tok is not None:
                    self._tools_tok_cache.move_to_end(t_key)
            if t_tok is None:
                n_tools = len(tools) if isinstance(tools, list) else 1
                raw_t = self._encode_len(tools_s)
                t_tok = int(raw_t * 1.15) + 64 * n_tools + 64
                with self._tok_cache_lock:
                    self._tools_tok_cache[t_key] = t_tok
                    self._tools_tok_cache.move_to_end(t_key)
                    while len(self._tools_tok_cache) > 512:
                        self._tools_tok_cache.popitem(last=False)
            total += t_tok

        return total

    _ALLOWED_CHAT_TEMPLATE_KWARGS = frozenset({"enable_thinking", "preserve_thinking", "add_generation_prompt"})
    _DELTA_ANCHOR_SYS = [{"role": "system", "content": "__ROUTER_DELTA_ANCHOR__"}]
    _DELTA_ANCHOR_SYS_USER = [
        {"role": "system", "content": "__ROUTER_DELTA_ANCHOR__"},
        {"role": "user", "content": "__ROUTER_DELTA_USER__"},
    ]
    _DELTA_ANCHOR_SYS_USER_ASST = [
        {"role": "system", "content": "__ROUTER_DELTA_ANCHOR__"},
        {"role": "user", "content": "__ROUTER_DELTA_USER__"},
        {"role": "assistant", "content": "__ROUTER_DELTA_ASST__"},
    ]

    @staticmethod
    def _prefix_sha256_update(hasher: "hashlib._Hash", m: dict[str, Any]) -> None:
        raw = json.dumps(m, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode(
            "utf-8", errors="surrogatepass"
        )
        hasher.update(len(raw).to_bytes(8, "little"))
        hasher.update(raw)

    def _disable_input_ids_passthrough(self, reason: str) -> None:
        should_warn = False
        with self._input_ids_cache_lock:
            if not self._input_ids_disabled:
                self._input_ids_disabled = True
                self._input_ids_disable_reason = reason
                should_warn = True
            self._input_ids_cache.clear()
            self._input_ids_sid_to_keys.clear()
            self._output_ids_cache.clear()
            self._asst_splice_spec_cache.clear()
        if should_warn:
            print(
                f"[router][WARNING] Auto-disabling input_ids passthrough (falling back to standard messages): {reason}",
                flush=True,
            )

    @staticmethod
    def _is_valid_token_id_list(val: Any) -> bool:
        return (
            isinstance(val, list)
            and len(val) > 0
            and all(isinstance(x, int) and not isinstance(x, bool) and x >= 0 for x in val)
        )

    @classmethod
    def _assistant_output_digest(cls, norm_asst: dict[str, Any]) -> str:
        ct = norm_asst.get("content")
        ct_s = ct if isinstance(ct, str) else cls._serialize_msg_field(ct)
        rc = norm_asst.get("reasoning_content")
        if rc is None:
            rc = norm_asst.get("reasoning")
        rc_s = rc if isinstance(rc, str) else cls._serialize_msg_field(rc)
        tc = norm_asst.get("tool_calls")
        tc_s = cls._serialize_msg_field(tc) if tc else ""
        h = hashlib.sha256()
        for part in (ct_s, rc_s, tc_s):
            raw = part.encode("utf-8", errors="surrogatepass")
            h.update(len(raw).to_bytes(8, "little"))
            h.update(raw)
        return h.hexdigest()

    def _commit_output_ids_cache(
        self,
        *,
        sid: str,
        prefix_n_msgs: int,
        prefix_hash: str,
        tpl_cfg_key: str,
        norm_asst: dict[str, Any],
        output_ids: list[int],
        matched_stop: int | str | None,
        finish_reason: str | None,
    ) -> None:
        asst_digest = self._assistant_output_digest(norm_asst)
        key = (sid, prefix_n_msgs, prefix_hash, tpl_cfg_key, asst_digest)
        entry = {
            "output_ids": list(output_ids),
            "matched_stop": matched_stop,
            "finish_reason": finish_reason,
        }
        with self._input_ids_cache_lock:
            if self._input_ids_disabled:
                return
            self._output_ids_cache[key] = entry
            self._output_ids_cache.move_to_end(key)
            while len(self._output_ids_cache) > self._output_ids_cache_max_entries:
                self._output_ids_cache.popitem(last=False)

    def _lookup_output_ids_cache(
        self,
        *,
        sid: str,
        prefix_n_msgs: int,
        prefix_hash: str,
        tpl_cfg_key: str,
        norm_asst: dict[str, Any],
    ) -> dict[str, Any] | None:
        asst_digest = self._assistant_output_digest(norm_asst)
        key = (sid, prefix_n_msgs, prefix_hash, tpl_cfg_key, asst_digest)
        with self._input_ids_cache_lock:
            entry = self._output_ids_cache.get(key)
            if entry is not None:
                self._output_ids_cache.move_to_end(key)
            return entry

    def _get_assistant_splice_spec_sync(
        self,
        tpl_extra_kw: dict[str, Any],
        tpl_cfg_key: str,
        has_reasoning: bool,
    ) -> dict[str, Any] | None:
        cache_key = (tpl_cfg_key, has_reasoning)
        with self._input_ids_cache_lock:
            if cache_key in self._asst_splice_spec_cache:
                return self._asst_splice_spec_cache[cache_key]

        spec: dict[str, Any] | None = None
        try:
            anchor = self._DELTA_ANCHOR_SYS_USER
            a_nogen = self.tokenizer.apply_chat_template(
                anchor, tokenize=False, add_generation_prompt=False, **tpl_extra_kw
            )
            a_gen = self.tokenizer.apply_chat_template(
                anchor, tokenize=False, add_generation_prompt=True, **tpl_extra_kw
            )
            if isinstance(a_nogen, str) and isinstance(a_gen, str) and a_gen.startswith(a_nogen):
                gen_suffix_str = a_gen[len(a_nogen) :]
                sentinel_ct = "__ROUTER_ASST_CONTENT_SENTINEL__"
                sentinel_rc = "__ROUTER_ASST_REASON_SENTINEL__"
                if has_reasoning:
                    if self.history_think_mode == "inline":
                        probe_asst: dict[str, Any] = {
                            "role": "assistant",
                            "content": f"<think>\n{sentinel_rc}\n</think>\n{sentinel_ct}",
                        }
                    else:
                        probe_asst = {
                            "role": "assistant",
                            "content": sentinel_ct,
                            "reasoning_content": sentinel_rc,
                            "reasoning": sentinel_rc,
                        }
                else:
                    probe_asst = {"role": "assistant", "content": sentinel_ct}
                probe_user = {"role": "user", "content": "__ROUTER_NEXT_USER_SENTINEL__"}
                with_asst = self.tokenizer.apply_chat_template(
                    anchor + [probe_asst], tokenize=False, add_generation_prompt=False, **tpl_extra_kw
                )
                with_asst_user = self.tokenizer.apply_chat_template(
                    anchor + [probe_asst, probe_user], tokenize=False, add_generation_prompt=False, **tpl_extra_kw
                )
                with_two_turns = self.tokenizer.apply_chat_template(
                    anchor + [probe_asst, probe_user, probe_asst, probe_user],
                    tokenize=False,
                    add_generation_prompt=False,
                    **tpl_extra_kw,
                )
                if (
                    isinstance(with_asst, str)
                    and isinstance(with_asst_user, str)
                    and isinstance(with_two_turns, str)
                    and with_asst.startswith(a_nogen)
                    and with_asst_user.startswith(with_asst)
                    and with_two_turns.startswith(with_asst_user)
                ):
                    asst_rendered = with_asst[len(a_nogen) :]
                    next_user_str = with_asst_user[len(with_asst) :]
                    if (
                        asst_rendered.startswith(gen_suffix_str)
                        and sentinel_ct in asst_rendered
                        and (not has_reasoning or sentinel_rc in asst_rendered)
                    ):
                        asst_close_str = asst_rendered[
                            asst_rendered.rindex(sentinel_ct) + len(sentinel_ct) :
                        ]
                        asst_close_ids = self._encode_ids(asst_close_str)
                        next_user_ids = self._encode_ids(next_user_str)
                        if self._encode_ids(asst_close_str + next_user_str) == asst_close_ids + next_user_ids:
                            stop_prefix_ids: list[int] = []
                            post_stop_close_ids: list[int] = list(asst_close_ids)
                            eos_tok = getattr(self.tokenizer, "eos_token", None)
                            eos_id = getattr(self.tokenizer, "eos_token_id", None)
                            if isinstance(eos_tok, str) and eos_tok and asst_close_str.startswith(eos_tok):
                                eos_tok_ids = self._encode_ids(eos_tok)
                                after_eos_ids = self._encode_ids(asst_close_str[len(eos_tok) :])
                                if eos_tok_ids and eos_tok_ids + after_eos_ids == asst_close_ids:
                                    stop_prefix_ids = eos_tok_ids
                                    post_stop_close_ids = after_eos_ids
                            elif asst_close_str.startswith("<|im_end|>"):
                                im_end_ids = self._encode_ids("<|im_end|>")
                                after_im_end_ids = self._encode_ids(asst_close_str[len("<|im_end|>") :])
                                if im_end_ids and im_end_ids + after_im_end_ids == asst_close_ids:
                                    stop_prefix_ids = im_end_ids
                                    post_stop_close_ids = after_im_end_ids
                            elif (
                                isinstance(eos_id, int)
                                and not isinstance(eos_id, bool)
                                and asst_close_ids
                                and asst_close_ids[0] == eos_id
                            ):
                                stop_prefix_ids = [eos_id]
                                post_stop_close_ids = asst_close_ids[1:]
                            spec = {
                                "gen_suffix_str": gen_suffix_str,
                                "gen_suffix_ids": self._encode_ids(gen_suffix_str),
                                "asst_close_str": asst_close_str,
                                "asst_close_ids": asst_close_ids,
                                "stop_prefix_ids": stop_prefix_ids,
                                "post_stop_close_ids": post_stop_close_ids,
                            }
        except Exception:
            spec = None

        with self._input_ids_cache_lock:
            self._asst_splice_spec_cache[cache_key] = spec
        return spec

    @staticmethod
    def _resolve_trailing_close_ids(
        spec: dict[str, Any],
        out_ids: list[int],
        matched_stop: int | str | None,
        finish_reason: str | None,
    ) -> list[int] | None:
        if finish_reason != "stop" or isinstance(matched_stop, str) or not out_ids:
            return None
        asst_close_ids: list[int] = spec["asst_close_ids"]
        if isinstance(matched_stop, int) and not isinstance(matched_stop, bool):
            if not asst_close_ids or asst_close_ids[0] != matched_stop:
                return None
            if out_ids[-1] == matched_stop:
                return list(asst_close_ids[1:])
            return list(asst_close_ids)
        if matched_stop is None:
            sp: list[int] = spec["stop_prefix_ids"]
            if sp and len(out_ids) >= len(sp) and out_ids[-len(sp) :] == sp:
                return list(spec["post_stop_close_ids"])
            return list(asst_close_ids)
        return None

    def _check_input_ids_eligible(
        self,
        body: dict[str, Any],
        orig_messages: Any,
    ) -> tuple[bool, dict[str, Any], bool, str]:
        if not self.enable_input_ids_passthrough or self._input_ids_disabled or self.tokenizer is None:
            return False, {}, True, ""
        if body.get("input_ids") is not None:
            return False, {}, True, ""
        if not isinstance(orig_messages, list) or len(orig_messages) < 1:
            return False, {}, True, ""
        if body.get("continue_final_message"):
            return False, {}, True, ""
        if (
            body.get("tools")
            or body.get("tool_choice")
            or body.get("documents")
            or body.get("functions")
            or body.get("function_call")
        ):
            return False, {}, True, ""
        raw_ctk = body.get("chat_template_kwargs")
        if raw_ctk is not None:
            if not isinstance(raw_ctk, dict) or not set(raw_ctk.keys()).issubset(self._ALLOWED_CHAT_TEMPLATE_KWARGS):
                return False, {}, True, ""
        for m in orig_messages:
            if not isinstance(m, dict):
                return False, {}, True, ""
            ct = m.get("content")
            if ct is not None and not isinstance(ct, str):
                return False, {}, True, ""
            if m.get("tool_calls"):
                return False, {}, True, ""
        add_gen = (
            bool(raw_ctk.get("add_generation_prompt", body.get("add_generation_prompt", True)))
            if isinstance(raw_ctk, dict)
            else bool(body.get("add_generation_prompt", True))
        )
        tpl_extra_kw = {k: v for k, v in (raw_ctk or {}).items() if k != "add_generation_prompt"}
        tpl_cfg_key = json.dumps(
            {"mode": self.history_think_mode, "add_gen": add_gen, "kw": tpl_extra_kw},
            sort_keys=True,
            separators=(",", ":"),
        )
        return True, tpl_extra_kw, add_gen, tpl_cfg_key

    def _render_delta_and_gen_sync(
        self,
        delta_msgs: list[dict[str, Any]],
        tpl_extra_kw: dict[str, Any],
        add_gen: bool,
    ) -> tuple[str, list[int], str, list[int]]:
        anchor = (
            self._DELTA_ANCHOR_SYS_USER
            if (delta_msgs and delta_msgs[0].get("role") == "assistant")
            else self._DELTA_ANCHOR_SYS_USER_ASST
        )
        anchor_str = self.tokenizer.apply_chat_template(
            anchor, tokenize=False, add_generation_prompt=False, **tpl_extra_kw
        )
        if not isinstance(anchor_str, str):
            raise ValueError("apply_chat_template(tokenize=False) did not return str")
        with_delta_no_gen = self.tokenizer.apply_chat_template(
            anchor + delta_msgs, tokenize=False, add_generation_prompt=False, **tpl_extra_kw
        )
        if not isinstance(with_delta_no_gen, str) or not with_delta_no_gen.startswith(anchor_str):
            raise ValueError("chat template is not prefix-preserving across delta anchor")
        delta_no_gen_str = with_delta_no_gen[len(anchor_str) :]
        if add_gen:
            with_delta_gen = self.tokenizer.apply_chat_template(
                anchor + delta_msgs, tokenize=False, add_generation_prompt=True, **tpl_extra_kw
            )
            if not isinstance(with_delta_gen, str) or not with_delta_gen.startswith(with_delta_no_gen):
                raise ValueError("chat template generation prompt is not a clean suffix")
            gen_suffix_str = with_delta_gen[len(with_delta_no_gen) :]
        else:
            gen_suffix_str = ""
        return (
            delta_no_gen_str,
            self._encode_ids(delta_no_gen_str),
            gen_suffix_str,
            self._encode_ids(gen_suffix_str),
        )

    def _commit_input_ids_cache(
        self,
        sid: str,
        n_msgs: int,
        prefix_hash: str,
        entry: dict[str, Any],
    ) -> None:
        key = (sid, n_msgs, prefix_hash)
        with self._input_ids_cache_lock:
            if self._input_ids_disabled:
                return
            self._input_ids_cache[key] = entry
            self._input_ids_cache.move_to_end(key)
            sid_keys = self._input_ids_sid_to_keys.setdefault(sid, [])
            if key in sid_keys:
                sid_keys.remove(key)
            sid_keys.append(key)
            while len(sid_keys) > self._input_ids_cache_max_prefixes_per_session:
                evicted_sid_key = sid_keys.pop(0)
                self._input_ids_cache.pop(evicted_sid_key, None)
            while len(self._input_ids_cache) > self._input_ids_cache_max_sessions:
                evicted_key, _ = self._input_ids_cache.popitem(last=False)
                ev_sid = evicted_key[0]
                ev_keys = self._input_ids_sid_to_keys.get(ev_sid)
                if ev_keys is not None:
                    try:
                        ev_keys.remove(evicted_key)
                    except ValueError:
                        pass
                    if not ev_keys:
                        self._input_ids_sid_to_keys.pop(ev_sid, None)

    def _try_build_input_ids_sync(
        self,
        norm_msgs: list[dict[str, Any]],
        *,
        session_id: str | None,
        tpl_extra_kw: dict[str, Any],
        add_gen: bool,
        tpl_cfg_key: str,
    ) -> dict[str, Any] | None:
        n_total = len(norm_msgs)
        candidates_by_n: dict[int, list[tuple[tuple[str, int, str], dict[str, Any]]]] = {}
        with self._input_ids_cache_lock:
            if self._input_ids_disabled:
                return None
            if session_id:
                sid_keys = self._input_ids_sid_to_keys.get(session_id)
                if sid_keys:
                    for ck in sid_keys:
                        ce = self._input_ids_cache.get(ck)
                        if (
                            ce is not None
                            and ce.get("tpl_cfg_key") == tpl_cfg_key
                            and 0 < ck[1] <= n_total
                        ):
                            candidates_by_n.setdefault(ck[1], []).append((ck, ce))

        h = hashlib.sha256()
        h.update(tpl_cfg_key.encode("utf-8"))
        matched_key: tuple[str, int, str] | None = None
        cached_entry: dict[str, Any] | None = None
        for idx, m in enumerate(norm_msgs, start=1):
            self._prefix_sha256_update(h, m)
            cands = candidates_by_n.get(idx)
            if cands:
                cur_hash = h.hexdigest()[:32]
                for ck, ce in reversed(cands):
                    if ck[2] == cur_hash:
                        matched_key = ck
                        cached_entry = ce
                        break
        full_hash = h.hexdigest()[:32]

        prefix_matched = matched_key is not None and cached_entry is not None
        cached_n = matched_key[1] if matched_key is not None else 0
        cached_hash = matched_key[2] if matched_key is not None else ""
        if prefix_matched and matched_key is not None:
            with self._input_ids_cache_lock:
                if matched_key in self._input_ids_cache:
                    self._input_ids_cache.move_to_end(matched_key)
                sid_keys = self._input_ids_sid_to_keys.get(session_id) if session_id else None
                if sid_keys is not None and matched_key in sid_keys:
                    sid_keys.remove(matched_key)
                    sid_keys.append(matched_key)

        try:
            if prefix_matched and cached_entry is not None:
                cached_prefix_ids: list[int] = cached_entry["prefix_ids"]
                cached_prefix_str: str = cached_entry["prefix_prompt"]
                delta = norm_msgs[cached_n:]
                attempted_output_ids_splice = False
                used_output_ids_splice = False
                spliced_tokens_count = 0
                delta_ids_ref: list[int] | None = None
                gen_suffix_ids_ref: list[int] | None = None
                if not delta:
                    new_prefix_ids = cached_prefix_ids
                    new_prefix_str = cached_prefix_str
                    gen_suffix_ids: list[int] = cached_entry["gen_suffix_ids"]
                    candidate_ids = new_prefix_ids + gen_suffix_ids
                    phases_to_verify: list[str] = []
                else:
                    first_delta = delta[0]
                    if first_delta.get("role") == "assistant":
                        attempted_output_ids_splice = True
                        if (
                            session_id is not None
                            and cached_entry.get("add_gen") is True
                            and not first_delta.get("tool_calls")
                            and isinstance(first_delta.get("content", ""), str)
                        ):
                            out_entry = self._lookup_output_ids_cache(
                                sid=session_id,
                                prefix_n_msgs=cached_n,
                                prefix_hash=cached_hash,
                                tpl_cfg_key=tpl_cfg_key,
                                norm_asst=first_delta,
                            )
                            if out_entry is not None:
                                has_reasoning = bool(
                                    first_delta.get("reasoning_content") or first_delta.get("reasoning")
                                )
                                spec = self._get_assistant_splice_spec_sync(
                                    tpl_extra_kw, tpl_cfg_key, has_reasoning
                                )
                                if (
                                    spec is not None
                                    and spec["gen_suffix_ids"] == cached_entry["gen_suffix_ids"]
                                ):
                                    trailing_close_ids = self._resolve_trailing_close_ids(
                                        spec,
                                        out_entry["output_ids"],
                                        out_entry.get("matched_stop"),
                                        out_entry.get("finish_reason"),
                                    )
                                    if trailing_close_ids is not None:
                                        spliced_out_ids: list[int] = out_entry["output_ids"]
                                        asst_spliced_ids = (
                                            cached_entry["gen_suffix_ids"]
                                            + spliced_out_ids
                                            + trailing_close_ids
                                        )
                                        rem_msgs = delta[1:]
                                        if rem_msgs:
                                            _rem_str, rem_ids, _gen_str, gen_suffix_ids = (
                                                self._render_delta_and_gen_sync(
                                                    rem_msgs, tpl_extra_kw, add_gen
                                                )
                                            )
                                        else:
                                            rem_ids = []
                                            gen_suffix_ids = list(spec["gen_suffix_ids"]) if add_gen else []
                                        new_prefix_ids = cached_prefix_ids + asst_spliced_ids + rem_ids
                                        candidate_ids = new_prefix_ids + gen_suffix_ids
                                        used_output_ids_splice = True
                                        spliced_tokens_count = len(spliced_out_ids)

                    phases_to_verify = []
                    with self._input_ids_cache_lock:
                        if (tpl_cfg_key, "first_incremental") not in self._input_ids_verified_phases:
                            phases_to_verify.append("first_incremental")
                        if (
                            cached_entry.get("has_assistant")
                            and (tpl_cfg_key, "with_asst_in_prefix") not in self._input_ids_verified_phases
                        ):
                            phases_to_verify.append("with_asst_in_prefix")
                        needs_prefix_prompt = (
                            tpl_cfg_key,
                            "with_asst_in_prefix",
                        ) not in self._input_ids_verified_phases

                    if not used_output_ids_splice:
                        delta_str, delta_ids, _gen_str, gen_suffix_ids = self._render_delta_and_gen_sync(
                            delta, tpl_extra_kw, add_gen
                        )
                        new_prefix_ids = cached_prefix_ids + delta_ids
                        new_prefix_str = (cached_prefix_str + delta_str) if needs_prefix_prompt else ""
                        candidate_ids = new_prefix_ids + gen_suffix_ids
                        delta_ids_ref = delta_ids
                        gen_suffix_ids_ref = gen_suffix_ids
                    elif phases_to_verify or needs_prefix_prompt:
                        delta_str_ref, delta_ids_ref, _g_str_ref, gen_suffix_ids_ref = (
                            self._render_delta_and_gen_sync(delta, tpl_extra_kw, add_gen)
                        )
                        new_prefix_str = cached_prefix_str + delta_str_ref
                    else:
                        new_prefix_str = ""

                if phases_to_verify:
                    full_ids = self._extract_token_ids(
                        self.tokenizer.apply_chat_template(
                            norm_msgs, tokenize=True, add_generation_prompt=add_gen, **tpl_extra_kw
                        )
                    )
                    if used_output_ids_splice or cached_entry.get("has_spliced_output"):
                        assert delta_ids_ref is not None and gen_suffix_ids_ref is not None
                        verify_base_ids = (
                            self._encode_ids(cached_prefix_str)
                            if cached_entry.get("has_spliced_output")
                            else cached_prefix_ids
                        )
                        verify_cand_ids = verify_base_ids + delta_ids_ref + gen_suffix_ids_ref
                    else:
                        verify_cand_ids = candidate_ids
                    if verify_cand_ids != full_ids:
                        self._disable_input_ids_passthrough(
                            f"incremental boundary mismatch (cached_n={cached_n}, n_msgs={len(norm_msgs)}, "
                            f"cand_len={len(verify_cand_ids)}, full_len={len(full_ids)})"
                        )
                        return None
                    with self._input_ids_cache_lock:
                        for ph in phases_to_verify:
                            self._input_ids_verified_phases.add((tpl_cfg_key, ph))
                return {
                    "input_ids": candidate_ids,
                    "cache_hit": True,
                    "n_msgs": len(norm_msgs),
                    "prefix_hash": full_hash,
                    "tpl_cfg_key": tpl_cfg_key,
                    "add_gen": add_gen,
                    "output_ids_splice_attempted": attempted_output_ids_splice,
                    "output_ids_spliced": used_output_ids_splice,
                    "output_ids_spliced_tokens": spliced_tokens_count,
                    "cache_entry": {
                        "prefix_ids": new_prefix_ids,
                        "prefix_prompt": new_prefix_str,
                        "gen_suffix_ids": gen_suffix_ids,
                        "tpl_cfg_key": tpl_cfg_key,
                        "add_gen": add_gen,
                        "has_assistant": any(m.get("role") == "assistant" for m in norm_msgs),
                        "has_spliced_output": bool(
                            used_output_ids_splice or cached_entry.get("has_spliced_output")
                        ),
                    },
                }

            # Cache miss: render full prompt once and verify exact prefix/delta boundary on first call for tpl_cfg_key.
            prefix_str_no_gen = self.tokenizer.apply_chat_template(
                norm_msgs, tokenize=False, add_generation_prompt=False, **tpl_extra_kw
            )
            if not isinstance(prefix_str_no_gen, str):
                self._disable_input_ids_passthrough("apply_chat_template(tokenize=False) did not return str")
                return None
            full_ids = self._extract_token_ids(
                self.tokenizer.apply_chat_template(
                    norm_msgs, tokenize=True, add_generation_prompt=add_gen, **tpl_extra_kw
                )
            )
            if add_gen:
                full_str = self.tokenizer.apply_chat_template(
                    norm_msgs, tokenize=False, add_generation_prompt=True, **tpl_extra_kw
                )
                if not isinstance(full_str, str) or not full_str.startswith(prefix_str_no_gen):
                    self._disable_input_ids_passthrough("generation prompt is not a clean suffix of no-gen prompt")
                    return None
                gen_suffix_str = full_str[len(prefix_str_no_gen) :]
            else:
                gen_suffix_str = ""
            prefix_ids_no_gen = self._encode_ids(prefix_str_no_gen)
            gen_suffix_ids = self._encode_ids(gen_suffix_str)
            if prefix_ids_no_gen + gen_suffix_ids != full_ids:
                self._disable_input_ids_passthrough(
                    f"gen-suffix boundary mismatch (n_msgs={len(norm_msgs)}, "
                    f"cand_len={len(prefix_ids_no_gen) + len(gen_suffix_ids)}, full_len={len(full_ids)})"
                )
                return None

            with self._input_ids_cache_lock:
                needs_first_split = (tpl_cfg_key, "first_split") not in self._input_ids_verified_phases
            if needs_first_split and len(norm_msgs) >= 2 and any(m.get("role") == "user" for m in norm_msgs[:-1]):
                split_prefix = norm_msgs[:-1]
                split_delta = norm_msgs[-1:]
                sp_str = self.tokenizer.apply_chat_template(
                    split_prefix, tokenize=False, add_generation_prompt=False, **tpl_extra_kw
                )
                if not isinstance(sp_str, str):
                    self._disable_input_ids_passthrough("apply_chat_template(tokenize=False) did not return str")
                    return None
                sp_ids = self._encode_ids(sp_str)
                _sd_str, sd_ids, _sg_str, sg_ids = self._render_delta_and_gen_sync(
                    split_delta, tpl_extra_kw, add_gen
                )
                if sp_ids + sd_ids + sg_ids != full_ids:
                    self._disable_input_ids_passthrough(
                        f"first-call split boundary mismatch (n_msgs={len(norm_msgs)}, "
                        f"split_len={len(sp_ids) + len(sd_ids) + len(sg_ids)}, full_len={len(full_ids)})"
                    )
                    return None
                with self._input_ids_cache_lock:
                    self._input_ids_verified_phases.add((tpl_cfg_key, "first_split"))
                    if any(m.get("role") == "assistant" for m in split_prefix):
                        self._input_ids_verified_phases.add((tpl_cfg_key, "with_asst_in_prefix"))

            return {
                "input_ids": full_ids,
                "cache_hit": False,
                "n_msgs": len(norm_msgs),
                "prefix_hash": full_hash,
                "tpl_cfg_key": tpl_cfg_key,
                "add_gen": add_gen,
                "output_ids_splice_attempted": False,
                "output_ids_spliced": False,
                "output_ids_spliced_tokens": 0,
                "cache_entry": {
                    "prefix_ids": prefix_ids_no_gen,
                    "prefix_prompt": prefix_str_no_gen,
                    "gen_suffix_ids": gen_suffix_ids,
                    "tpl_cfg_key": tpl_cfg_key,
                    "add_gen": add_gen,
                    "has_assistant": any(m.get("role") == "assistant" for m in norm_msgs),
                    "has_spliced_output": False,
                },
            }
        except Exception as exc:
            self._disable_input_ids_passthrough(f"template error during incremental build: {exc}")
            return None

    def _get_exact_tok_sem(self, loop: asyncio.AbstractEventLoop) -> asyncio.Semaphore:
        if self._exact_tok_sem is None or self._exact_tok_sem_loop is not loop:
            self._exact_tok_sem = asyncio.Semaphore(self.exact_tok_concurrency)
            self._exact_tok_sem_loop = loop
        return self._exact_tok_sem

    async def _try_build_input_ids(
        self,
        body: dict[str, Any],
        orig_messages: Any,
        norm_msgs: list[dict[str, Any]],
        *,
        session_id: str | None,
    ) -> dict[str, Any] | None:
        if not self.enable_input_ids_passthrough or body.get("input_ids") is not None:
            return None
        eligible, tpl_extra_kw, add_gen, tpl_cfg_key = self._check_input_ids_eligible(body, orig_messages)
        if not eligible:
            self.input_ids_passthrough_fallbacks += 1
            return None
        loop = asyncio.get_running_loop()
        async with self._get_exact_tok_sem(loop):
            res = await loop.run_in_executor(
                self.tok_pool,
                lambda: self._try_build_input_ids_sync(
                    norm_msgs,
                    session_id=session_id,
                    tpl_extra_kw=tpl_extra_kw,
                    add_gen=add_gen,
                    tpl_cfg_key=tpl_cfg_key,
                ),
            )
        if res is None:
            self.input_ids_passthrough_fallbacks += 1
            return None
        self.input_ids_passthrough_hits += 1
        if res.get("cache_hit"):
            self.input_ids_cache_hits += 1
        if res.get("output_ids_splice_attempted"):
            if res.get("output_ids_spliced"):
                self.output_ids_cache_hits += 1
                self.output_ids_tokens_spliced += int(res.get("output_ids_spliced_tokens") or 0)
            else:
                self.output_ids_cache_misses += 1
        return res

    async def _run_exact_tokenize(self, body: dict[str, Any]) -> int:
        loop = asyncio.get_running_loop()
        async with self._get_exact_tok_sem(loop):
            return await loop.run_in_executor(self.tok_pool, self._tokenize_sync, body)

    def _tokenize_sync(self, body: dict[str, Any]) -> int:
        msgs = body.get("messages")
        add_gen = bool(body.get("add_generation_prompt", True))
        if msgs is not None:
            norm = []
            for m in msgs:
                if m.get("role") == "assistant":
                    r = m.get("reasoning_content")
                    if r is None:
                        r = m.get("reasoning")
                    d: dict[str, Any] = {"role": "assistant", "content": m.get("content") or ""}
                    if r:
                        d["reasoning_content"] = r
                    if m.get("tool_calls"):
                        d["tool_calls"] = m["tool_calls"]
                    norm.append(d)
                else:
                    nm = dict(m)
                    if nm.get("content") is None:
                        nm["content"] = ""
                    norm.append(nm)
            tpl_kwargs: dict[str, Any] = {
                "tokenize": True,
                "add_generation_prompt": add_gen,
            }
            if body.get("tools"):
                tpl_kwargs["tools"] = body["tools"]
            try:
                ids = self.tokenizer.apply_chat_template(norm, **tpl_kwargs)
            except Exception:
                tpl_kwargs.pop("tools", None)
                ids = self.tokenizer.apply_chat_template(norm, **tpl_kwargs)
            if hasattr(ids, "keys") and "input_ids" in ids:
                ids = ids["input_ids"]
            return len(ids)
        prompt = body.get("prompt", "")
        return len(self.tokenizer.encode(prompt, add_special_tokens=False))

    async def handle_tokenize(self, req: web.Request) -> web.Response:
        body = await req.json()
        count = await self._run_exact_tokenize(body)
        return web.json_response({"count": count, "max_model_len": self.max_model_len})

    def _record_usage(
        self,
        rep: int,
        dt: float,
        t0: float,
        t1: float,
        usage: dict[str, Any],
        extra: dict[str, Any] | None = None,
    ) -> None:
        p_tok = int(usage.get("prompt_tokens") or 0)
        c_tok = int(usage.get("completion_tokens") or 0)
        ptd = usage.get("prompt_tokens_details") or {}
        cached_tok = int(ptd.get("cached_tokens") or usage.get("cached_tokens") or 0)

        self.total_calls += 1
        if extra and extra.get("finish_reason") == "length":
            self.length_truncated_calls += 1
        self.replica_calls[rep] += 1
        self.replica_completion_tokens[rep] += c_tok
        self.total_prompt_tokens += p_tok
        self.total_cached_tokens += cached_tok
        self.total_completion_tokens += c_tok
        self.sum_call_latency_s += dt
        self.ctx_buckets[self._bucket_for_prompt(p_tok)] += 1

        rec = {
            "call_idx": self.total_calls,
            "t_start": round(t0, 3),
            "t_end": round(t1, 3),
            "latency_s": round(dt, 3),
            "replica": rep,
            "status": 200,
            "prompt_tokens": p_tok,
            "cached_tokens": cached_tok,
            "uncached_tokens": max(0, p_tok - cached_tok),
            "completion_tokens": c_tok,
        }
        if extra:
            rec.update(extra)
        self._calls_fp.write(json.dumps(rec) + "\n")
        if (self.total_calls & 7) == 0:
            self._calls_fp.flush()
            self._write_stats()

    @staticmethod
    def _parse_backend_input_tokens(raw: str) -> int:
        for pat in (
            r"(\d+)\s+tokens\s+from\s+the\s+input\s+messages",
            r"The\s+input\s+\((\d+)\s+tokens\)",
            r"\((\d+)\s+in\s+the\s+messages",
            r"contains\s+(?:at\s+least\s+)?(\d+)\s+input\s+tokens",
        ):
            m = re.search(pat, raw)
            if m:
                return int(m.group(1))
        return 0

    def _record_error(self, rep: int, dt: float, t0: float, t1: float, status: int, err_text: str) -> None:
        self.error_calls += 1
        err_category = "other"
        if status >= 500:
            self.backend_5xx_calls += 1
            err_category = "backend_5xx"
        elif status == 400:
            pin = self._parse_backend_input_tokens(err_text)
            if pin >= self.max_model_len - 128 or "is longer than the model's context length" in err_text:
                self.prompt_overflow_400_calls += 1
                err_category = "prompt_overflow_400"
            elif "context length" in err_text.lower() or "max_model_len" in err_text.lower():
                self.unclamped_budget_400_calls += 1
                err_category = "unclamped_budget_400"
        rec = {
            "call_idx": self.total_calls + self.error_calls,
            "t_start": round(t0, 3),
            "t_end": round(t1, 3),
            "latency_s": round(dt, 3),
            "replica": rep,
            "status": status,
            "error_category": err_category,
            "error": err_text[:500],
        }
        self._calls_fp.write(json.dumps(rec) + "\n")
        self._calls_fp.flush()
        self._write_stats()

    @staticmethod
    def _set_output_limit(body: dict[str, Any], avail: int) -> None:
        updated = False
        if "max_completion_tokens" in body:
            body["max_completion_tokens"] = avail
            updated = True
        if "max_tokens" in body or not updated:
            body["max_tokens"] = avail

    async def _count_prompt_tokens_for_clamp(
        self,
        body: dict[str, Any],
        *,
        cur_max: int,
        margin: int = 64,
    ) -> tuple[int, bool]:
        """Count prompt tokens using incremental per-message cache fast path, falling back to exact
        `apply_chat_template` in `self.tok_pool` when within safety margin of context limit.
        Returns `(prompt_tokens, used_exact)`.
        """
        t0 = time.perf_counter()
        msgs = body.get("messages")
        used_exact = False
        if msgs is None:
            prompt_tok = await self._run_exact_tokenize(body)
            used_exact = True
        else:
            loop = asyncio.get_running_loop()
            est_tok = await loop.run_in_executor(self.tok_pool, self._estimate_prompt_tokens_fast_sync, body)
            exact_ratio_limit = int(self.max_model_len * self.exact_tokenize_threshold_ratio)
            clamp_safety_margin = self.clamp_safety_margin
            needs_exact = (
                est_tok >= exact_ratio_limit
                or (est_tok + cur_max + margin + clamp_safety_margin) >= self.max_model_len
            )
            if needs_exact:
                prompt_tok = await self._run_exact_tokenize(body)
                used_exact = True
            else:
                prompt_tok = est_tok

        dt_ms = (time.perf_counter() - t0) * 1000.0
        self.tok_count_calls += 1
        if used_exact:
            self.tok_count_exact_fallbacks += 1
        else:
            self.tok_count_fastpath_hits += 1
        self._tok_count_latencies_ms.append(dt_ms)
        return prompt_tok, used_exact

    async def _clamp_max_tokens_if_needed(
        self,
        body: dict[str, Any],
        min_avail: int | None = None,
        margin: int = 64,
        exact_prompt_tokens: int | None = None,
    ) -> tuple[bool, int]:
        eff_min_avail = self.min_avail_output_tokens if min_avail is None else int(min_avail)
        cur_max = max(
            int(body.get("max_tokens") or 0),
            int(body.get("max_completion_tokens") or 0),
        )
        if cur_max <= eff_min_avail:
            return False, int(exact_prompt_tokens) if exact_prompt_tokens is not None else 0
        if exact_prompt_tokens is not None:
            prompt_tok = int(exact_prompt_tokens)
            used_exact = True
        else:
            prompt_tok, used_exact = await self._count_prompt_tokens_for_clamp(
                body, cur_max=cur_max, margin=margin
            )
        avail = self.max_model_len - prompt_tok - margin
        if avail >= eff_min_avail and cur_max > avail:
            # Safety guard: never clamp from an approximate estimate; always verify exact before clamping.
            if not used_exact:
                t0 = time.perf_counter()
                prompt_tok = await self._run_exact_tokenize(body)
                dt_ms = (time.perf_counter() - t0) * 1000.0
                self.tok_count_calls += 1
                self.tok_count_exact_fallbacks += 1
                self._tok_count_latencies_ms.append(dt_ms)
                avail = self.max_model_len - prompt_tok - margin
            if avail >= eff_min_avail and cur_max > avail:
                self._set_output_limit(body, avail)
                self.clamped_max_tokens_calls += 1
                return True, prompt_tok
        return False, prompt_tok

    async def handle_chat_completions(self, req: web.Request) -> web.StreamResponse:
        assert self.session is not None
        body = await req.json()
        orig_messages = body.get("messages") or []
        approx_chars = sum(
            len(str(m.get("content") or ""))
            + len(str(m.get("reasoning_content") or m.get("reasoning") or ""))
            + (len(str(m.get("tool_calls"))) if m.get("tool_calls") else 0)
            for m in orig_messages
        )
        if body.get("tools"):
            approx_chars += len(str(body["tools"]))
        est_kv = max(1024, approx_chars // 3)
        explicit_sid = req.headers.get("X-Session-ID")
        body["messages"] = self._normalize_inbound_messages(orig_messages)
        body["model"] = self.served_name
        client_asked_token_ids = bool(body.get("return_token_ids"))
        client_asked_prompt_token_ids = bool(body.get("return_prompt_token_ids"))
        injected_return_token_ids = False
        is_stream = bool(body.get("stream", False))
        body["stream"] = is_stream
        if "max_tokens" not in body and "max_completion_tokens" not in body and self.default_max_tokens > 0:
            body["max_tokens"] = self.default_max_tokens
        if self.enforce_sampling:
            body.setdefault("temperature", 1.0)
            body.setdefault("top_p", 0.95)
            body.setdefault("top_k", 20)

        # Tokenize/clamp BEFORE replica selection so no await separates _pick_replica from inflight accounting!
        cur_max = max(
            int(body.get("max_tokens") or 0),
            int(body.get("max_completion_tokens") or 0),
        )
        input_ids_result: dict[str, Any] | None = None
        used_input_ids = False
        if self.enable_input_ids_passthrough and body.get("input_ids") is None:
            peeked_sid = self._peek_session_id(orig_messages, explicit_sid)
            input_ids_result = await self._try_build_input_ids(
                body,
                orig_messages,
                body["messages"],
                session_id=peeked_sid,
            )
            if input_ids_result is not None:
                built_ids: list[int] = input_ids_result["input_ids"]
                body["input_ids"] = built_ids
                used_input_ids = True
                est_kv = max(1024, len(built_ids))
                if cur_max > self.min_avail_output_tokens:
                    await self._clamp_max_tokens_if_needed(body, exact_prompt_tokens=len(built_ids))

        if not used_input_ids:
            avail_budget = max(0, self.max_model_len - cur_max)
            clamp_char_threshold = min(120_000, avail_budget // 2)
            if approx_chars >= clamp_char_threshold and cur_max > self.min_avail_output_tokens:
                _, counted_pt = await self._clamp_max_tokens_if_needed(body)
                if counted_pt > 0:
                    est_kv = max(1024, counted_pt)

        rep, sid = self._pick_replica(orig_messages, explicit_sid, est_kv=est_kv)
        if input_ids_result is not None:
            self._commit_input_ids_cache(
                sid,
                input_ids_result["n_msgs"],
                input_ids_result["prefix_hash"],
                input_ids_result["cache_entry"],
            )
        edf_priority = self._resolve_edf_priority(req.headers, sid, body)
        t0 = time.time()
        self._mark_enter(t0)
        self.inflight[rep] += 1
        self.inflight_kv_est[rep] += est_kv
        inflight_at_start = self.inflight[rep]
        inflight_kv_at_start = self.inflight_kv_est[rep]
        n_messages = len(orig_messages)
        exited = False

        def _exit_inflight(now: float | None = None) -> float:
            nonlocal exited
            t_end = time.time() if now is None else now
            if not exited:
                exited = True
                self.inflight[rep] = max(0, self.inflight[rep] - 1)
                self.inflight_kv_est[rep] = max(0, self.inflight_kv_est[rep] - est_kv)
                self._mark_exit(t_end)
            return t_end

        try:
            if is_stream:
                if isinstance(body.get("stream_options"), dict):
                    body["stream_options"]["include_usage"] = True
                else:
                    body["stream_options"] = {"include_usage": True}
                last_usage: dict[str, Any] = {}
                stream_rc_parts: list[str] = []
                stream_ct_parts: list[str] = []
                stream_finish_reason: str | None = None
                t_first_tok: float | None = None
                prepared = False
                sresp: web.StreamResponse | None = None

                def _consume_sse_line(raw_ln: str) -> None:
                    nonlocal last_usage, stream_finish_reason, t_first_tok
                    ls = raw_ln.strip()
                    if ls.startswith("data:") and ls[5:].strip() != "[DONE]":
                        try:
                            evt = json.loads(ls[5:].strip())
                            if evt.get("usage"):
                                last_usage = evt["usage"]
                            chs = evt.get("choices") or []
                            if chs:
                                if chs[0].get("finish_reason"):
                                    stream_finish_reason = str(chs[0]["finish_reason"])
                                dl = chs[0].get("delta") or {}
                                rc_d = dl.get("reasoning_content") or dl.get("reasoning")
                                ct_d = dl.get("content")
                                if (rc_d or ct_d) and t_first_tok is None:
                                    t_first_tok = time.time()
                                if rc_d:
                                    stream_rc_parts.append(str(rc_d))
                                if ct_d:
                                    stream_ct_parts.append(str(ct_d))
                        except Exception:
                            pass

                try:
                    async with self.session.post(f"{self.backends[rep]}/v1/chat/completions", json=body) as r:
                        if r.status != 200:
                            raw_err = await r.text()
                            t1 = _exit_inflight()
                            self._record_error(rep, t1 - t0, t0, t1, r.status, raw_err)
                            return web.Response(text=raw_err, status=r.status, content_type="application/json")
                        sresp = web.StreamResponse(status=200, headers={"Content-Type": "text/event-stream"})
                        await sresp.prepare(req)
                        prepared = True
                        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
                        s_buf = ""
                        async for chunk in r.content.iter_any():
                            await sresp.write(chunk)
                            s_buf += decoder.decode(chunk, final=False)
                            while "\n" in s_buf:
                                raw_ln, s_buf = s_buf.split("\n", 1)
                                _consume_sse_line(raw_ln)
                        s_buf += decoder.decode(b"", final=True)
                        while "\n" in s_buf:
                            raw_ln, s_buf = s_buf.split("\n", 1)
                            _consume_sse_line(raw_ln)
                        if s_buf.strip():
                            _consume_sse_line(s_buf)
                        try:
                            await sresp.write_eof()
                        except (ConnectionResetError, RuntimeError):
                            pass
                except Exception as e:
                    # If client already received the final usage/[DONE] chunk and closed the socket early,
                    # record usage normally instead of counting a false 502 error.
                    if not (last_usage and ("closing transport" in str(e).lower() or isinstance(e, ConnectionResetError))):
                        t1 = _exit_inflight()
                        self._record_error(rep, t1 - t0, t0, t1, 502, str(e))
                        if prepared and sresp is not None:
                            try:
                                await sresp.write_eof()
                            except Exception:
                                pass
                            return sresp
                        return web.json_response({"error": {"message": str(e)}}, status=502)

                t1 = _exit_inflight()
                rc_joined = "".join(stream_rc_parts)
                ct_joined = "".join(stream_ct_parts)
                if last_usage:
                    stream_diag = self._compute_output_diagnostics(rc_joined, ct_joined)
                    stream_extra: dict[str, Any] = {
                        "session_id": sid,
                        "n_messages": n_messages,
                        "inflight_at_start": inflight_at_start,
                        "inflight_kv_est_at_start": inflight_kv_at_start,
                        "stream": True,
                        "ttft_s": round(t_first_tok - t0, 4) if t_first_tok is not None else None,
                        "finish_reason": stream_finish_reason,
                        "reasoning_chars": len(rc_joined),
                        "content_chars": len(ct_joined),
                        **stream_diag,
                    }
                    if used_input_ids:
                        stream_extra["input_ids_passthrough"] = True
                    if edf_priority is not None:
                        stream_extra["edf_priority"] = edf_priority
                    self._record_usage(
                        rep,
                        t1 - t0,
                        t0,
                        t1,
                        last_usage,
                        extra=stream_extra,
                    )
                    tot_kv = int(last_usage.get("prompt_tokens") or 0) + int(last_usage.get("completion_tokens") or 0)
                else:
                    if stream_finish_reason == "length":
                        self.length_truncated_calls += 1
                    tot_kv = est_kv
                asst_stream = {
                    "role": "assistant",
                    "reasoning_content": rc_joined,
                    "content": ct_joined,
                }
                self._register_session_turn(sid, rep, orig_messages, asst_stream, tot_kv)
                assert sresp is not None
                return sresp

            if (
                used_input_ids
                and input_ids_result is not None
                and input_ids_result.get("add_gen")
                and self.backend_type == "sglang"
                and not self._output_ids_return_disabled
                and not client_asked_token_ids
            ):
                body["return_token_ids"] = True
                injected_return_token_ids = True

            try:
                try:
                    async with self.session.post(
                        f"{self.backends[rep]}/v1/chat/completions",
                        json=body,
                    ) as r:
                        raw = await r.text()
                        status = r.status
                except aiohttp.ServerDisconnectedError:
                    if time.time() - t0 >= 1.0:
                        raise
                    async with self.session.post(
                        f"{self.backends[rep]}/v1/chat/completions",
                        json=body,
                    ) as r:
                        raw = await r.text()
                        status = r.status
                if injected_return_token_ids and status in (400, 422) and "return_token_ids" in raw:
                    self._output_ids_return_disabled = True
                    body.pop("return_token_ids", None)
                    injected_return_token_ids = False
                    print(
                        f"[router][WARNING] Upstream rejected return_token_ids (status={status}); "
                        f"disabling output_ids caching and retrying without return_token_ids.",
                        flush=True,
                    )
                    async with self.session.post(
                        f"{self.backends[rep]}/v1/chat/completions",
                        json=body,
                    ) as r_rt:
                        raw = await r_rt.text()
                        status = r_rt.status
                if status == 400 and ("context length" in raw.lower() or "max_model_len" in raw.lower()):
                    # Handle SGLang ("N tokens from the input messages", "The input (N tokens)") and
                    # vLLM V0/V1 ("(N in the messages", "contains [at least] N input tokens").
                    parsed_in = self._parse_backend_input_tokens(raw)
                    if parsed_in > 0:
                        est_in = parsed_in
                    elif isinstance(body.get("input_ids"), list):
                        est_in = len(body["input_ids"])
                    else:
                        est_in = await self._run_exact_tokenize(body)
                    cur_max = max(
                        int(body.get("max_tokens") or 0),
                        int(body.get("max_completion_tokens") or 0),
                    )
                    avail = self.max_model_len - est_in - 64
                    if avail >= max(128, self.min_avail_output_tokens) and cur_max > avail:
                        self._set_output_limit(body, avail)
                        self.clamped_max_tokens_calls += 1
                        async with self.session.post(
                            f"{self.backends[rep]}/v1/chat/completions",
                            json=body,
                        ) as r2:
                            raw = await r2.text()
                            status = r2.status
                        if status == 400 and ("context length" in raw.lower() or "max_model_len" in raw.lower()) and avail > 1024:
                            self._set_output_limit(body, avail - 768)
                            async with self.session.post(
                                f"{self.backends[rep]}/v1/chat/completions",
                                json=body,
                            ) as r3:
                                raw = await r3.text()
                                status = r3.status
            except Exception as e:
                t1 = _exit_inflight()
                self._record_error(rep, t1 - t0, t0, t1, 502, str(e))
                return web.json_response({"error": {"message": str(e)}}, status=502)

            t1 = _exit_inflight()
            dt = t1 - t0

            if status != 200:
                self._record_error(rep, dt, t0, t1, status, raw)
                return web.Response(text=raw, status=status, content_type="application/json")

            parsed_raw = json.loads(raw)
            raw_ch0 = (parsed_raw.get("choices") or [{}])[0]
            raw_token_ids = raw_ch0.get("token_ids") if isinstance(raw_ch0, dict) else None
            if raw_token_ids is None and isinstance(raw_ch0, dict):
                raw_token_ids = raw_ch0.get("output_ids")
            raw_prompt_token_ids = raw_ch0.get("prompt_token_ids") if isinstance(raw_ch0, dict) else None
            raw_matched_stop = raw_ch0.get("matched_stop") if isinstance(raw_ch0, dict) else None
            if injected_return_token_ids:
                for _ch in parsed_raw.get("choices") or []:
                    if isinstance(_ch, dict):
                        _ch.pop("token_ids", None)
                        if not client_asked_prompt_token_ids:
                            _ch.pop("prompt_token_ids", None)
            raw_msg = raw_ch0.get("message") if isinstance(raw_ch0, dict) else None
            raw_ct = str((raw_msg or {}).get("content") or "") if isinstance(raw_msg, dict) else ""
            resp = self._normalize_outbound_response(parsed_raw)
            usage = resp.get("usage") or {}
            ch0 = (resp.get("choices") or [{}])[0]
            asst_out = ch0.get("message")
            finish_reason = ch0.get("finish_reason")
            if (
                used_input_ids
                and input_ids_result is not None
                and input_ids_result.get("add_gen")
                and not self._input_ids_disabled
                and isinstance(asst_out, dict)
                and finish_reason == "stop"
                and not isinstance(raw_matched_stop, str)
                and self._is_valid_token_id_list(raw_token_ids)
            ):
                prompt_ids_ok = True
                if raw_prompt_token_ids is not None:
                    prompt_ids_ok = (
                        self._is_valid_token_id_list(raw_prompt_token_ids)
                        and raw_prompt_token_ids == input_ids_result["input_ids"]
                    )
                if prompt_ids_ok:
                    norm_asst_list = self._normalize_inbound_messages([asst_out])
                    if norm_asst_list:
                        self._commit_output_ids_cache(
                            sid=sid,
                            prefix_n_msgs=input_ids_result["n_msgs"],
                            prefix_hash=input_ids_result["prefix_hash"],
                            tpl_cfg_key=input_ids_result["tpl_cfg_key"],
                            norm_asst=norm_asst_list[0],
                            output_ids=raw_token_ids,
                            matched_stop=raw_matched_stop,
                            finish_reason=finish_reason,
                        )
            rc_text = str((asst_out or {}).get("reasoning_content") or "") if isinstance(asst_out, dict) else ""
            ct_text = str((asst_out or {}).get("content") or "") if isinstance(asst_out, dict) else ""
            rc_len = len(rc_text)
            ct_len = len(ct_text)
            nonstream_diag = self._compute_output_diagnostics(rc_text, ct_text, raw_text=raw_ct)
            nonstream_extra: dict[str, Any] = {
                "session_id": sid,
                "n_messages": n_messages,
                "inflight_at_start": inflight_at_start,
                "inflight_kv_est_at_start": inflight_kv_at_start,
                "stream": False,
                "finish_reason": finish_reason,
                "reasoning_chars": rc_len,
                "content_chars": ct_len,
                **nonstream_diag,
            }
            if used_input_ids:
                nonstream_extra["input_ids_passthrough"] = True
                if input_ids_result is not None and input_ids_result.get("output_ids_spliced"):
                    nonstream_extra["output_ids_spliced_tokens"] = int(
                        input_ids_result.get("output_ids_spliced_tokens") or 0
                    )
            if edf_priority is not None:
                nonstream_extra["edf_priority"] = edf_priority
            self._record_usage(
                rep,
                dt,
                t0,
                t1,
                usage,
                extra=nonstream_extra,
            )
            tot_kv = int(usage.get("prompt_tokens") or 0) + int(usage.get("completion_tokens") or 0)
            self._register_session_turn(sid, rep, orig_messages, asst_out if isinstance(asst_out, dict) else None, tot_kv)
            return web.json_response(resp)
        finally:
            _exit_inflight()


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--backends", nargs="+", required=True)
    ap.add_argument("--backend-type", choices=["vllm", "sglang"], required=True)
    ap.add_argument("--history-think-mode", choices=["field", "inline"], default="field")
    ap.add_argument(
        "--routing-policy",
        choices=["session_least_kv", "session_hash", "prefix_hash"],
        default="session_least_kv",
        help="session_least_kv balances new sessions by live KV; session_hash hashes session ID statelessly; prefix_hash hashes (msg0, msg1)",
    )
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--served-name", default="qwen38-27b")
    ap.add_argument("--default-max-tokens", type=int, default=65536)
    ap.add_argument("--max-model-len", type=int, default=262144)
    ap.add_argument(
        "--max-input-tokens",
        type=int,
        default=0,
        help="Advisory max input token budget (0 derives max_model_len - default_max_tokens).",
    )
    ap.add_argument(
        "--min-avail-output-tokens",
        type=int,
        default=4096,
        help="Minimum remaining output token headroom required before clamping max_tokens (default 4096).",
    )
    ap.add_argument(
        "--exact-tokenize-threshold-ratio",
        type=float,
        default=float(os.environ.get("ROUTER_EXACT_TOKENIZE_THRESHOLD_RATIO", "0.92")),
        help="Fraction of max_model_len above which exact HF chat-template tokenization runs (default 0.92; clamp safety margin still forces exact check whenever est+max_tokens+margin+clamp_safety_margin>=max_model_len).",
    )
    ap.add_argument(
        "--clamp-safety-margin",
        type=int,
        default=int(os.environ.get("ROUTER_CLAMP_SAFETY_MARGIN", "2048")),
        help="Safety token buffer above conservative fast-path estimate before forcing exact tokenization (default 2048).",
    )
    def _positive_int(raw: str) -> int:
        val = int(raw)
        if val < 1:
            raise argparse.ArgumentTypeError(f"must be >= 1, got {val}")
        return val

    ap.add_argument(
        "--exact-tok-concurrency",
        type=int,
        default=int(os.environ.get("ROUTER_EXACT_TOK_CONCURRENCY", "2")),
        help="Max concurrent exact HF chat-template tokenizations to bound GIL contention (default 2).",
    )
    ap.add_argument(
        "--tok-pool-workers",
        type=_positive_int,
        default=_positive_int(os.environ.get("ROUTER_TOK_POOL_WORKERS", "16")),
        help="Number of ThreadPoolExecutor worker threads for router tokenization (int >= 1; default 16).",
    )
    ap.add_argument(
        "--enable-input-ids-passthrough",
        action="store_true",
        default=False,
        help="Opt-in incremental ChatML input_ids prefix cache & passthrough for SGLang /v1/chat/completions (auto-disables on exact-boundary mismatch).",
    )
    ap.add_argument(
        "--enable-edf-priority",
        action="store_true",
        default=False,
        help="Opt-in native SGLang EDF priority forwarding via X-Trial-Deadline-Epoch header or automatic session_first_seen timestamp.",
    )
    ap.add_argument("--stats-out", required=True)
    ap.add_argument("--calls-jsonl", required=True)
    return ap


def main() -> None:
    args = build_arg_parser().parse_args()
    max_input_tokens = (
        args.max_input_tokens
        if args.max_input_tokens > 0
        else max(1, args.max_model_len - args.default_max_tokens)
    )

    router = StickyRouter(
        backends=args.backends,
        backend_type=args.backend_type,
        history_think_mode=args.history_think_mode,
        tokenizer_path=args.tokenizer,
        served_name=args.served_name,
        stats_out=Path(args.stats_out),
        calls_jsonl=Path(args.calls_jsonl),
        default_max_tokens=args.default_max_tokens,
        max_model_len=args.max_model_len,
        max_input_tokens=max_input_tokens,
        min_avail_output_tokens=args.min_avail_output_tokens,
        routing_policy=args.routing_policy,
        exact_tokenize_threshold_ratio=args.exact_tokenize_threshold_ratio,
        clamp_safety_margin=args.clamp_safety_margin,
        exact_tok_concurrency=args.exact_tok_concurrency,
        tok_pool_workers=args.tok_pool_workers,
        enable_input_ids_passthrough=args.enable_input_ids_passthrough,
        enable_edf_priority=args.enable_edf_priority,
    )
    app = web.Application(client_max_size=128 * 1024 * 1024)
    app.on_startup.append(router.start_session)
    app.on_cleanup.append(router.close_session)
    app.router.add_get("/health", router.handle_health)
    app.router.add_get("/v1/models", router.handle_models)
    app.router.add_get("/stats", router.handle_stats)
    app.router.add_post("/reset_stats", router.handle_reset_stats)
    app.router.add_post("/tokenize", router.handle_tokenize)
    app.router.add_post("/v1/chat/completions", router.handle_chat_completions)
    web.run_app(app, host=args.host, port=args.port, access_log=None, backlog=2048)


if __name__ == "__main__":
    main()
