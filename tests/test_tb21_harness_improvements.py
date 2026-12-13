from __future__ import annotations

import asyncio
from collections import Counter
import importlib.machinery
import importlib.util
import math
from pathlib import Path
import sys
import types
from unittest.mock import patch

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
for _p in (str(REPO_ROOT), str(REPO_ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

if "transformers" not in sys.modules and importlib.util.find_spec("transformers") is None:
    _tf_stub = types.ModuleType("transformers")
    _tf_stub.__spec__ = importlib.machinery.ModuleSpec("transformers", None)

    class _StubAutoTokenizer:
        @staticmethod
        def from_pretrained(*_a, **_kw):
            return _FakeTokenizer()

    _tf_stub.AutoTokenizer = _StubAutoTokenizer  # type: ignore[attr-defined]
    sys.modules["transformers"] = _tf_stub


class _FakeTokenizer:
    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [1] * max(1, len(str(text)) // 4)

    def apply_chat_template(self, messages, tokenize: bool = True, add_generation_prompt: bool = True, **_kw):
        n = sum(len(str(m.get("content") or "")) // 4 + 8 for m in messages) + 12
        return [1] * n


import local_sticky_openai_router as router_mod
import patch_harbor_singularity as patcher_mod
import run_slot1_sglang_tb21_x2 as runner_mod
import tb21_x5_driver as driver_mod


def _load_embedded_module(source_code: str, name: str) -> dict:
    ns: dict = {"__name__": name}
    exec(compile(source_code, f"<{name}>", "exec"), ns)
    return ns


# ---------------------------------------------------------------------------
# 1. Interleaved / straggler-wave LPT repeat scheduling
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("repeats", [1, 2, 5])
def test_expand_lpt_straggler_interleaved_properties(repeats: int):
    tasks = [{"path": f"/tasks/task_{i:02d}"} for i in range(89)]
    expanded = driver_mod.expand_lpt_task_specs(
        tasks,
        repeats,
        repeat_schedule="straggler_interleaved",
        straggler_wave_k=24,
    )
    paths = [s["path"] for s in expanded]

    # (a) NO two identical tasks appear within the first min(24, len(tasks)) entries
    first_wave = paths[: min(24, len(tasks))]
    assert len(first_wave) == len(set(first_wave)), "Duplicate task launched in first wave!"
    assert first_wave == [t["path"] for t in tasks[:24]]

    # (b) ALL `repeats` copies of the top-18 stragglers appear within the first 24 * repeats entries
    head_counts = Counter(paths[: 24 * repeats])
    for i in range(18):
        tpath = tasks[i]["path"]
        assert head_counts[tpath] == repeats, (
            f"Top straggler #{i} ({tpath}) only has {head_counts[tpath]}/{repeats} copies in first {24 * repeats} slots"
        )

    # (c) Exact multiset equality with all repeats * len(tasks) trials
    assert len(paths) == repeats * len(tasks)
    assert Counter(paths) == {t["path"]: repeats for t in tasks}


def test_expand_lpt_modes_and_small_smoke_list():
    # Small smoke list (len < K): straggler_interleaved matches pure interleaved
    small_tasks = [{"path": f"/tasks/smoke_{i}"} for i in range(10)]
    si = driver_mod.expand_lpt_task_specs(small_tasks, 5, repeat_schedule="straggler_interleaved", straggler_wave_k=24)
    inter = driver_mod.expand_lpt_task_specs(small_tasks, 5, repeat_schedule="interleaved")
    grouped = driver_mod.expand_lpt_task_specs(small_tasks, 5, repeat_schedule="grouped")

    assert si == inter
    assert len({s["path"] for s in si[:10]}) == 10
    assert [s["path"] for s in grouped[:5]] == ["/tasks/smoke_0"] * 5
    assert Counter(s["path"] for s in si) == Counter(s["path"] for s in grouped)

    # Pure interleaved on 89x5 pushes 5th copy of task_00 to index 356, whereas
    # straggler_interleaved(K=24) launches 5th copy of task_00 at index 96 and task_17 at index 113.
    full_tasks = [{"path": f"/tasks/task_{i:02d}"} for i in range(89)]
    si_full = [s["path"] for s in driver_mod.expand_lpt_task_specs(full_tasks, 5, repeat_schedule="straggler_interleaved")]
    inter_full = [s["path"] for s in driver_mod.expand_lpt_task_specs(full_tasks, 5, repeat_schedule="interleaved")]
    assert [idx for idx, p in enumerate(si_full) if p == "/tasks/task_00"][-1] == 96
    assert [idx for idx, p in enumerate(si_full) if p == "/tasks/task_17"][-1] == 113
    assert [idx for idx, p in enumerate(inter_full) if p == "/tasks/task_00"][-1] == 356

    with pytest.raises(ValueError, match="Unsupported repeat_schedule"):
        driver_mod.expand_lpt_task_specs(small_tasks, 2, repeat_schedule="invalid_mode")


def test_repeat_schedule_cli_defaults_and_runner_forwarding(tmp_path: Path):
    drv_parser = driver_mod.build_arg_parser()
    drv_args = drv_parser.parse_args(["--output", str(tmp_path), "--arm-name", "arm_x5"])
    assert drv_args.repeat_schedule == "straggler_interleaved"
    assert drv_args.straggler_wave_k == 24

    run_parser = runner_mod.build_arg_parser()
    run_args = run_parser.parse_args(["--arm-name", "arm_x5", "--repeats", "5", "--concurrency", "48"])
    assert run_args.repeat_schedule == "straggler_interleaved"
    assert run_args.straggler_wave_k == 24

    argv = runner_mod.build_driver_argv(
        run_args,
        out_dir=tmp_path / "out",
        batched_tasks_slot=tmp_path / "batched",
        nvme_jobs_slot=tmp_path / "jobs",
        router_port=18090,
        task_order_file=None,
        repo_dir=REPO_ROOT,
    )
    assert "--repeat-schedule" in argv
    assert argv[argv.index("--repeat-schedule") + 1] == "straggler_interleaved"
    assert "--straggler-wave-k" in argv
    assert argv[argv.index("--straggler-wave-k") + 1] == "24"


# ---------------------------------------------------------------------------
# 2. Dual-slot OMP oversubscription fix + HARBOR_CPU_PREPINNED propagation
# ---------------------------------------------------------------------------
def test_dual_slot_omp_thread_resolution(monkeypatch: pytest.MonkeyPatch):
    ns = _load_embedded_module(patcher_mod.STDLIB_SERVER_PY, "test_stdlib_server_omp")
    resolve_fn = ns["_resolve_default_omp_threads"]

    monkeypatch.delenv("HARBOR_CONTAINER_OMP_THREADS", raising=False)
    monkeypatch.delenv("HARBOR_CONCURRENCY", raising=False)
    monkeypatch.delenv("HARBOR_CPU_PREPINNED", raising=False)

    # Unpinned regimes
    for conc, expected in [
        ("0", "4"),
        ("16", "4"),
        ("24", "4"),
        ("31", "4"),
        ("32", "2"),
        ("40", "2"),  # dual-slot C=40+40 must drop to 2 (not 4!)
        ("48", "2"),
        ("63", "2"),
        ("64", "1"),  # high concurrency drops to 1
        ("96", "1"),
    ]:
        monkeypatch.setenv("HARBOR_CONCURRENCY", conc)
        assert resolve_fn() == expected, f"unpinned conc={conc}"

    # Pre-pinned regimes (HARBOR_CPU_PREPINNED=1 drops to 2 at >=24)
    monkeypatch.setenv("HARBOR_CPU_PREPINNED", "1")
    for conc, expected in [
        ("16", "4"),
        ("23", "4"),
        ("24", "2"),
        ("28", "2"),
        ("40", "2"),
        ("63", "2"),
        ("64", "1"),
    ]:
        monkeypatch.setenv("HARBOR_CONCURRENCY", conc)
        assert resolve_fn() == expected, f"prepinned conc={conc}"

    # Explicit override always wins
    monkeypatch.setenv("HARBOR_CONCURRENCY", "96")
    monkeypatch.setenv("HARBOR_CONTAINER_OMP_THREADS", "3")
    assert resolve_fn() == "3"


def test_prepinned_env_propagates_through_apptainer_cleanenv(tmp_path: Path):
    assert '"HARBOR_CPU_PREPINNED"' in patcher_mod.NETNS_LAUNCH_PY
    env_pinned = runner_mod.build_harbor_driver_env(
        "run-omp", tmp_path / "out", tmp_path / "job", concurrency=40, drv_cpus={0, 1, 2, 3}, base_env={}
    )
    assert env_pinned["HARBOR_CPU_PREPINNED"] == "1"
    assert env_pinned["APPTAINERENV_HARBOR_CPU_PREPINNED"] == "1"

    env_unpinned = runner_mod.build_harbor_driver_env(
        "run-omp2", tmp_path / "out", tmp_path / "job", concurrency=40, drv_cpus=None, base_env={}
    )
    assert "APPTAINERENV_HARBOR_CPU_PREPINNED" not in env_unpinned


# ---------------------------------------------------------------------------
# 3. Per-trial sticky X-Session-ID header injection in Terminus-2 patch
# ---------------------------------------------------------------------------
_SYNTHETIC_TERMINUS2_SRC = '''import logging
import time
from pathlib import Path


class Chat:
    def __init__(self, messages=None):
        self._messages = list(messages or [])

    @property
    def messages(self):
        return self._messages

    def reset_response_chain(self):
        pass


class LLMResponse:
    def __init__(self, content=""):
        self.content = content


class Terminus2:
    def __init__(self, logs_dir: Path, model_name: str = "hosted_vllm/qwen38-27b"):
        self.logs_dir = Path(logs_dir)
        self._model_name = model_name
        self.logger = logging.getLogger("synthetic_t2")
        self._llm_call_kwargs = {}
        self._api_request_times = []
        self._pending_handoff_prompt = None

    def _count_total_tokens(self, chat: Chat) -> int:
        """Count total tokens across all messages in the chat."""
        from litellm.utils import token_counter

        return token_counter(model=self._model_name, messages=chat.messages)

    def _unwind_messages_to_free_tokens(self, chat: Chat, target_free_tokens: int = 4000):
        context_limit = 236000
        while len(chat.messages) > 1:  # Keep at least the first message
            current_tokens = self._count_total_tokens(chat)
            free_tokens = context_limit - current_tokens

            if free_tokens >= target_free_tokens:
                break
            chat._messages.pop()

    async def _summarize(self, chat: Chat, summary_prompt: str):
        if False:
            self._unwind_messages_to_free_tokens(chat, target_free_tokens=4000)
            try:
                start_time = time.time()
                llm_response = await chat.chat(
                    summary_prompt,
                    **self._llm_call_kwargs,
                )
                end_time = time.time()
                request_time_ms = (end_time - start_time) * 1000
                self._api_request_times.append(request_time_ms)

            except Exception as e:
                self.logger.error(f"Even fallback chat failed: {e}")
                llm_response = LLMResponse(
                    content="Technical difficulties. Please continue with the task."
                )
            return llm_response

    async def run(self, instruction: str, environment=None, context=None, call_fn=None, caller_headers=None):
        import asyncio as _asyncio
        out = []
        for turn in range(2):
            await _asyncio.sleep(0)
            kw = {"messages": [{"role": "user", "content": f"{instruction}:{turn}"}]}
            if caller_headers is not None:
                kw["extra_headers"] = caller_headers
            out.append(await call_fn(**kw))
        return out
'''


def test_patch_terminus2_injects_per_trial_x_session_id_concurrently(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    site_dir = tmp_path / "site-packages"
    t2_dir = site_dir / "harbor" / "agents" / "terminus_2"
    t2_dir.mkdir(parents=True)
    t2_py = t2_dir / "terminus_2.py"
    t2_py.write_text(_SYNTHETIC_TERMINUS2_SRC, encoding="utf-8")

    # Apply patch_terminus2 twice to confirm idempotence
    patcher_mod.patch_terminus2(site_dir)
    patched_once = t2_py.read_text(encoding="utf-8")
    patcher_mod.patch_terminus2(site_dir)
    patched_twice = t2_py.read_text(encoding="utf-8")
    assert patched_once == patched_twice
    assert "_install_terminus2_session_header_hook" in patched_once

    # Prepare stub litellm + harbor.llms.lite_llm that bound `from litellm import acompletion` BEFORE patching
    recorded_headers: list[dict | None] = []

    async def fake_acompletion(*_a, **kw):
        recorded_headers.append(kw.get("extra_headers"))
        return dict(kw.get("extra_headers") or {})

    fake_litellm = types.ModuleType("litellm")
    fake_litellm.acompletion = fake_acompletion  # type: ignore[attr-defined]
    fake_harbor_llms = types.ModuleType("harbor.llms.lite_llm")
    fake_harbor_llms.acompletion = fake_acompletion  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "litellm", fake_litellm)
    monkeypatch.setitem(sys.modules, "harbor.llms.lite_llm", fake_harbor_llms)

    spec = importlib.util.spec_from_file_location("harbor_test_t2_mod", t2_py)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    # Confirm both litellm.acompletion AND rebound harbor.llms.lite_llm.acompletion are wrapped
    assert getattr(fake_litellm.acompletion, "_hb_session_header_wrapped", False) is True
    assert fake_harbor_llms.acompletion is fake_litellm.acompletion

    async def _run_concurrent():
        a0 = mod.Terminus2(tmp_path / "jobs" / "regex-chess__rep0" / "agent")
        a1 = mod.Terminus2(tmp_path / "jobs" / "regex-chess__rep1" / "agent")
        shared_extra = {"X-Custom": "keep-me"}
        r0, r1 = await asyncio.gather(
            a0.run("solve", call_fn=fake_litellm.acompletion, caller_headers=shared_extra),
            a1.run("solve", call_fn=fake_harbor_llms.acompletion),
        )
        # Caller dict must not be mutated
        assert shared_extra == {"X-Custom": "keep-me"}
        assert r0 == [
            {"X-Custom": "keep-me", "X-Session-ID": "regex-chess__rep0"},
            {"X-Custom": "keep-me", "X-Session-ID": "regex-chess__rep0"},
        ]
        assert r1 == [
            {"X-Session-ID": "regex-chess__rep1"},
            {"X-Session-ID": "regex-chess__rep1"},
        ]

        # Explicit caller X-Session-ID must be preserved (not overwritten)
        r_explicit = await a0.run(
            "solve",
            call_fn=fake_litellm.acompletion,
            caller_headers={"X-Session-ID": "caller-explicit-id"},
        )
        assert all(h["X-Session-ID"] == "caller-explicit-id" for h in r_explicit)

        # Escape hatch disables injection cleanly
        monkeypatch.setenv("HARBOR_DISABLE_SESSION_HEADER", "1")
        r_disabled = await a0.run("solve", call_fn=fake_litellm.acompletion)
        assert r_disabled == [{}, {}]
        monkeypatch.delenv("HARBOR_DISABLE_SESSION_HEADER", raising=False)

    asyncio.run(_run_concurrent())

    # End-to-end check with StickyRouter DP=2: explicit X-Session-ID pins each trial to its replica
    # even after a simulated context compaction reset alters the message history.
    with patch.object(router_mod.AutoTokenizer, "from_pretrained", return_value=_FakeTokenizer()):
        rtr = router_mod.StickyRouter(
            backends=["http://127.0.0.1:30001", "http://127.0.0.1:30002"],
            backend_type="sglang",
            history_think_mode="field",
            tokenizer_path=str(tmp_path),
            served_name="qwen38-27b",
            stats_out=tmp_path / "stats.json",
            calls_jsonl=tmp_path / "calls.jsonl",
        )
    t1_msgs = [{"role": "user", "content": "Same prompt for repeat 0 and 1"}]
    rep0, sid0 = rtr._pick_replica(t1_msgs, explicit_session_id="regex-chess__rep0", est_kv=50000)
    rep1, sid1 = rtr._pick_replica(t1_msgs, explicit_session_id="regex-chess__rep1", est_kv=50000)
    assert sid0 == "regex-chess__rep0" and sid1 == "regex-chess__rep1"
    assert rep0 != rep1  # balanced across DP=2 replicas

    # After context compaction replaces messages completely, X-Session-ID still pins each trial!
    compacted_msgs = [{"role": "user", "content": "Compacted summary handoff"}]
    rep0_after, _ = rtr._pick_replica(compacted_msgs, explicit_session_id="regex-chess__rep0", est_kv=12000)
    rep1_after, _ = rtr._pick_replica(compacted_msgs, explicit_session_id="regex-chess__rep1", est_kv=12000)
    assert rep0_after == rep0
    assert rep1_after == rep1


# ---------------------------------------------------------------------------
# 4. Rate-based timeout_spike threshold in evaluate_health_patrol
# ---------------------------------------------------------------------------
def _eval_patrol_timeout(n_timeout: int, total_expected: int | None = None) -> dict:
    kw = dict(
        win_ring=[],
        alert_streaks={},
        now_ts=1_700_000_000.0,
        elapsed_m=20.0,
        rstats={
            "total_prompt_tokens": 10000,
            "total_cached_tokens": 9500,
            "total_completion_tokens": 2000,
            "total_calls": 50,
            "error_calls": 0,
            "backend_5xx_calls": 0,
            "length_truncated_calls": 0,
            "inflight_per_replica": [4],
        },
        sgl_m={"dp0": {"token_usage": 0.4, "num_running_reqs": 4, "num_queue_reqs": 0}},
        n_timeout=n_timeout,
        n_infra_exc=0,
        host_load_1m=40.0,
    )
    if total_expected is not None:
        kw["total_expected"] = total_expected
    return runner_mod.evaluate_health_patrol(**kw)


def test_timeout_spike_threshold_scales_with_total_expected():
    # Legacy default (total_expected omitted -> 0): floor of 5
    out_legacy_4 = _eval_patrol_timeout(4)
    out_legacy_5 = _eval_patrol_timeout(5)
    assert out_legacy_4["timeout_alert_min"] == 5
    assert "timeout_spike" not in out_legacy_4["health_alerts"]
    assert "timeout_spike" in out_legacy_5["health_alerts"]

    # Tiny smoke runs keep floor of 5
    for tiny_n in (10, 50, 62):
        assert max(5, int(math.ceil(0.08 * tiny_n))) == 5
        assert "timeout_spike" not in _eval_patrol_timeout(4, total_expected=tiny_n)["health_alerts"]
        assert "timeout_spike" in _eval_patrol_timeout(5, total_expected=tiny_n)["health_alerts"]

    # 2x TB2.1 (178 trials): ceil(0.08 * 178) = 15
    out_2x_14 = _eval_patrol_timeout(14, total_expected=178)
    out_2x_15 = _eval_patrol_timeout(15, total_expected=178)
    assert out_2x_14["timeout_alert_min"] == 15
    assert "timeout_spike" not in out_2x_14["health_alerts"]
    assert "timeout_spike" in out_2x_15["health_alerts"]

    # 5x TB2.1 (445 trials): ceil(0.08 * 445) = 36 (no noisy alert at 5 = 1.1%!)
    out_5x_5 = _eval_patrol_timeout(5, total_expected=445)
    out_5x_35 = _eval_patrol_timeout(35, total_expected=445)
    out_5x_36 = _eval_patrol_timeout(36, total_expected=445)
    assert out_5x_5["timeout_alert_min"] == 36
    assert "timeout_spike" not in out_5x_5["health_alerts"]
    assert "timeout_spike" not in out_5x_35["health_alerts"]
    assert "timeout_spike" in out_5x_36["health_alerts"]


# ---------------------------------------------------------------------------
# 5. Harbor RetryConfig transient-exception allowlist (blocks RuntimeError replays)
# ---------------------------------------------------------------------------
def _harbor_would_retry(retry_cfg: dict, exc_type: str) -> bool:
    """Mirror Harbor TrialQueue RetryConfig eligibility semantics."""
    if int(retry_cfg.get("max_retries", 0)) <= 0:
        return False
    exclude = set(retry_cfg.get("exclude_exceptions") or ())
    if exc_type in exclude:
        return False
    include = retry_cfg.get("include_exceptions")
    if include:
        return exc_type in set(include)
    return True


def test_default_retry_config_allowlists_transient_infra_only(tmp_path: Path):
    args = driver_mod.build_arg_parser().parse_args(["--output", str(tmp_path), "--arm-name", "arm_retry"])
    assert args.max_retries == 1
    assert args.retry_include_exceptions is None
    assert args.retry_exclude_exceptions is None

    cfg = driver_mod.build_retry_config(
        max_retries=args.max_retries,
        include_exceptions=args.retry_include_exceptions,
        exclude_exceptions=args.retry_exclude_exceptions,
    )
    assert cfg == {
        "max_retries": 1,
        "include_exceptions": list(driver_mod.DEFAULT_RETRY_INCLUDE_EXCEPTIONS),
        "min_wait_sec": 2.0,
        "max_wait_sec": 15.0,
    }
    assert "exclude_exceptions" not in cfg

    # Genuine transient startup / infra errors remain retryable
    for transient_exc in (
        "ProcessLookupError",
        "EnvironmentStartTimeoutError",
        "ConnectionError",
        "TimeoutError",
        "ConnectError",
        "APIConnectionError",
    ):
        assert _harbor_would_retry(cfg, transient_exc) is True

    # Post-agent-execution RuntimeError (e.g. broken /bin/bash in mailman verifier)
    # and AgentTimeoutError must NEVER trigger a solo-tail retry!
    for non_retry_exc in ("RuntimeError", "AgentTimeoutError", "VerifierTimeoutError", "ValueError"):
        assert _harbor_would_retry(cfg, non_retry_exc) is False


def test_retry_config_custom_overrides_and_zero_max_retries(tmp_path: Path):
    parser = driver_mod.build_arg_parser()

    # --max-retries 0 disables all retries cleanly
    args_zero = parser.parse_args(["--output", str(tmp_path), "--arm-name", "arm_z", "--max-retries", "0"])
    cfg_zero = driver_mod.build_retry_config(
        max_retries=args_zero.max_retries,
        include_exceptions=args_zero.retry_include_exceptions,
        exclude_exceptions=args_zero.retry_exclude_exceptions,
    )
    assert cfg_zero["max_retries"] == 0
    assert _harbor_would_retry(cfg_zero, "ProcessLookupError") is False
    assert _harbor_would_retry(cfg_zero, "RuntimeError") is False

    # Comma- and space-separated custom include/exclude overrides deduplicate cleanly
    args_custom = parser.parse_args(
        [
            "--output",
            str(tmp_path),
            "--arm-name",
            "arm_c",
            "--max-retries",
            "2",
            "--retry-include-exceptions",
            "ProcessLookupError,ConnectionError",
            "ConnectionError",
            "CustomInfraError",
            "--retry-exclude-exceptions",
            "ConnectionError,RuntimeError",
        ]
    )
    cfg_custom = driver_mod.build_retry_config(
        max_retries=args_custom.max_retries,
        include_exceptions=args_custom.retry_include_exceptions,
        exclude_exceptions=args_custom.retry_exclude_exceptions,
    )
    assert cfg_custom["max_retries"] == 2
    assert cfg_custom["include_exceptions"] == ["ProcessLookupError", "ConnectionError", "CustomInfraError"]
    assert cfg_custom["exclude_exceptions"] == ["ConnectionError", "RuntimeError"]
    assert _harbor_would_retry(cfg_custom, "ProcessLookupError") is True
    assert _harbor_would_retry(cfg_custom, "CustomInfraError") is True
    assert _harbor_would_retry(cfg_custom, "ConnectionError") is False  # exclude overrides include
    assert _harbor_would_retry(cfg_custom, "TimeoutError") is False

    # Guard rails: negative max_retries and empty include_exceptions are rejected
    with pytest.raises(ValueError, match="max_retries must be >= 0"):
        driver_mod.build_retry_config(max_retries=-1)
    with pytest.raises(ValueError, match="must be non-empty"):
        driver_mod.build_retry_config(include_exceptions=[""])


def test_driver_main_writes_retry_allowlist_to_harbor_job_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    import json

    class _StopBeforeLaunch(RuntimeError):
        pass

    out_dir = tmp_path / "out"
    nvme_dir = tmp_path / "nvme_jobs"
    monkeypatch.setattr(driver_mod, "_ensure_aligned_singularity_env", lambda: None)
    monkeypatch.setattr(
        driver_mod,
        "prepare_lpt_batched_tasks",
        lambda **_kw: ([{"path": str(tmp_path / "task_a")}], "test_order"),
    )
    monkeypatch.setattr(driver_mod, "http_json", lambda *_a, **_kw: {"ok": True})

    def _abort_launch(*_a, **_kw):
        raise _StopBeforeLaunch()

    monkeypatch.setattr(driver_mod, "harbor_segment", _abort_launch)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "tb21_x5_driver.py",
            "--output",
            str(out_dir),
            "--arm-name",
            "arm_cfg_check",
            "--nvme-jobs-root",
            str(nvme_dir),
            "--repeats",
            "1",
            "--concurrency",
            "4",
        ],
    )
    with pytest.raises(_StopBeforeLaunch):
        driver_mod.main()

    job_cfg = json.loads((out_dir / "harbor_job_config.json").read_text(encoding="utf-8"))
    assert job_cfg["retry"] == {
        "max_retries": 1,
        "include_exceptions": list(driver_mod.DEFAULT_RETRY_INCLUDE_EXCEPTIONS),
        "min_wait_sec": 2.0,
        "max_wait_sec": 15.0,
    }
    assert job_cfg["verifier"] == {"max_timeout_sec": 900.0}


# ---------------------------------------------------------------------------
# 6. Harbor native VerifierConfig.max_timeout_sec capping
# ---------------------------------------------------------------------------
_HARBOR_VERIFIER_CONFIG_FIELDS = frozenset(
    {
        "override_timeout_sec",
        "max_timeout_sec",
        "include_logs",
        "exclude_logs",
        "env",
        "import_path",
        "kwargs",
        "disable",
        "extra_allowed_hosts",
    }
)


def _harbor_resolve_verifier_timeout_sec(
    task_timeout_sec: float,
    verifier_cfg: dict | None,
    *,
    multiplier: float = 1.0,
) -> float:
    """Mirror Harbor Trial._compute_verifier_timeout_sec / _resolve_timeout_sec."""
    vcfg = verifier_cfg or {}
    base_sec = vcfg.get("override_timeout_sec") or task_timeout_sec
    max_sec = vcfg.get("max_timeout_sec")
    return min(float(base_sec), float(max_sec) if max_sec else float("inf")) * float(multiplier)


def test_build_verifier_config_defaults_custom_disabled_and_validation():
    # Default cap = 900.0s (15 min)
    default_cfg = driver_mod.build_verifier_config()
    assert default_cfg == {"max_timeout_sec": 900.0}
    assert set(default_cfg).issubset(_HARBOR_VERIFIER_CONFIG_FIELDS)
    assert "override_timeout_sec" not in default_cfg

    # Smaller per-task timeouts stay untouched; normal 5-9m verifiers stay well below 900s;
    # runaway verifiers (regex-chess 3600s, sam-cell-seg 7200s, build-pov-ray 12000s) cap at 900s.
    assert _harbor_resolve_verifier_timeout_sec(120.0, default_cfg) == 120.0
    assert _harbor_resolve_verifier_timeout_sec(300.0, default_cfg) == 300.0
    assert _harbor_resolve_verifier_timeout_sec(600.0, default_cfg) == 600.0
    assert _harbor_resolve_verifier_timeout_sec(900.0, default_cfg) == 900.0
    assert _harbor_resolve_verifier_timeout_sec(1800.0, default_cfg) == 900.0  # query-optimize (8.3m actual)
    assert _harbor_resolve_verifier_timeout_sec(3600.0, default_cfg) == 900.0  # regex-chess (60m hang)
    assert _harbor_resolve_verifier_timeout_sec(7200.0, default_cfg) == 900.0  # sam-cell-seg
    assert _harbor_resolve_verifier_timeout_sec(12000.0, default_cfg) == 900.0  # build-pov-ray

    # Custom cap
    assert driver_mod.build_verifier_config(max_timeout_sec=1200) == {"max_timeout_sec": 1200.0}
    assert driver_mod.build_verifier_config(max_timeout_sec=600.5) == {"max_timeout_sec": 600.5}

    # Disabled cleanly for 0, negative, or None
    for disabled_val in (0, 0.0, -1, -900.0, None):
        cfg_dis = driver_mod.build_verifier_config(max_timeout_sec=disabled_val)
        assert cfg_dis == {}
        assert _harbor_resolve_verifier_timeout_sec(3600.0, cfg_dis) == 3600.0

    # Non-finite values are rejected
    for bad_val in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match="must be finite"):
            driver_mod.build_verifier_config(max_timeout_sec=bad_val)


def test_verifier_max_timeout_cli_default_and_legacy_alias(tmp_path: Path):
    parser = driver_mod.build_arg_parser()

    args_def = parser.parse_args(["--output", str(tmp_path), "--arm-name", "arm_def"])
    assert args_def.verifier_max_timeout_sec == 900.0

    args_new = parser.parse_args(
        ["--output", str(tmp_path), "--arm-name", "arm_new", "--verifier-max-timeout-sec", "1200"]
    )
    assert args_new.verifier_max_timeout_sec == 1200.0

    # Backwards-compatible alias forwarded by run_slot1_sglang_tb21_x2.py
    args_alias = parser.parse_args(
        ["--output", str(tmp_path), "--arm-name", "arm_alias", "--verifier-timeout-cap-sec", "1800"]
    )
    assert args_alias.verifier_max_timeout_sec == 1800.0

    args_zero = parser.parse_args(
        ["--output", str(tmp_path), "--arm-name", "arm_zero", "--verifier-max-timeout-sec", "0"]
    )
    assert args_zero.verifier_max_timeout_sec == 0.0


@pytest.mark.parametrize(
    ("extra_argv", "expected_verifier", "expected_warn"),
    [
        ([], {"max_timeout_sec": 900.0}, False),
        (["--verifier-max-timeout-sec", "1200"], {"max_timeout_sec": 1200.0}, False),
        (["--verifier-timeout-cap-sec", "1500"], {"max_timeout_sec": 1500.0}, False),
        (["--verifier-max-timeout-sec", "0"], None, True),
        (["--verifier-max-timeout-sec", "-60"], None, True),
    ],
)
def test_driver_main_writes_native_harbor_verifier_config(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    extra_argv: list[str],
    expected_verifier: dict | None,
    expected_warn: bool,
):
    import json

    class _StopBeforeLaunch(RuntimeError):
        pass

    src_tasks = tmp_path / "src_tasks"
    batched_tasks = tmp_path / "batched_tasks"
    for tname, v_sec in (("short-task", 300.0), ("regex-chess", 3600.0)):
        tdir = src_tasks / tname
        tdir.mkdir(parents=True)
        (tdir / "task.toml").write_text(
            f"[agent]\ntimeout_sec = 900.0\n\n[verifier]\ntimeout_sec = {v_sec}\n",
            encoding="utf-8",
        )

    out_dir = tmp_path / "out"
    nvme_dir = tmp_path / "nvme_jobs"
    captured_cmd: list[str] = []
    captured_prepare_kwargs: dict = {}
    orig_prepare = driver_mod.prepare_lpt_batched_tasks

    def _spy_prepare(**kw):
        captured_prepare_kwargs.update(kw)
        return orig_prepare(**kw)

    def _abort_launch(harbor_cmd, *_a, **_kw):
        captured_cmd.extend(harbor_cmd)
        raise _StopBeforeLaunch()

    monkeypatch.setattr(driver_mod, "_ensure_aligned_singularity_env", lambda: None)
    monkeypatch.setattr(driver_mod, "prepare_lpt_batched_tasks", _spy_prepare)
    monkeypatch.setattr(driver_mod, "http_json", lambda *_a, **_kw: {"ok": True})
    monkeypatch.setattr(driver_mod, "harbor_segment", _abort_launch)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "tb21_x5_driver.py",
            "--output",
            str(out_dir),
            "--arm-name",
            "arm_verifier_cap",
            "--tb-tasks-dir",
            str(src_tasks),
            "--batched-tasks-dir",
            str(batched_tasks),
            "--nvme-jobs-root",
            str(nvme_dir),
            "--repeats",
            "1",
            "--concurrency",
            "4",
            *extra_argv,
        ],
    )
    with pytest.raises(_StopBeforeLaunch):
        driver_mod.main()

    cfg_path = out_dir / "harbor_job_config.json"
    job_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))

    # Harbor CLI invocation uses native `-c <harbor_job_config.json>`
    assert captured_cmd == ["/tmp/pdw/venv-harbor/bin/harbor", "run", "-c", str(cfg_path)]

    # Staged task.toml [verifier] timeout_sec stays untouched (single source of truth = Harbor JobConfig.verifier)
    assert captured_prepare_kwargs["verifier_timeout_cap_s"] == 0.0
    assert captured_prepare_kwargs["warn_high_verifier_timeout"] is expected_warn
    short_toml = driver_mod._loads_toml((batched_tasks / "short-task" / "task.toml").read_text(encoding="utf-8"))
    chess_toml = driver_mod._loads_toml((batched_tasks / "regex-chess" / "task.toml").read_text(encoding="utf-8"))
    assert float(short_toml["verifier"]["timeout_sec"]) == 300.0
    assert float(chess_toml["verifier"]["timeout_sec"]) == 3600.0

    # Native Harbor JobConfig.verifier schema validation
    if expected_verifier is None:
        assert "verifier" not in job_cfg
        assert _harbor_resolve_verifier_timeout_sec(3600.0, job_cfg.get("verifier")) == 3600.0
    else:
        assert job_cfg["verifier"] == expected_verifier
        assert set(job_cfg["verifier"]).issubset(_HARBOR_VERIFIER_CONFIG_FIELDS)
        assert _harbor_resolve_verifier_timeout_sec(300.0, job_cfg["verifier"]) == 300.0
        assert _harbor_resolve_verifier_timeout_sec(3600.0, job_cfg["verifier"]) == expected_verifier["max_timeout_sec"]


# ---------------------------------------------------------------------------
# 7. Router --tok-pool-workers configurability (default 16, int >= 1)
# ---------------------------------------------------------------------------
def test_router_tok_pool_workers_cli_env_and_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.delenv("ROUTER_TOK_POOL_WORKERS", raising=False)
    base_argv = [
        "--port",
        "18090",
        "--backends",
        "http://127.0.0.1:18290",
        "--backend-type",
        "sglang",
        "--tokenizer",
        "unused",
        "--stats-out",
        str(tmp_path / "stats.json"),
        "--calls-jsonl",
        str(tmp_path / "calls.jsonl"),
    ]
    cli_def = router_mod.build_arg_parser().parse_args(base_argv)
    assert cli_def.tok_pool_workers == 16

    cli_ov = router_mod.build_arg_parser().parse_args([*base_argv, "--tok-pool-workers", "24"])
    assert cli_ov.tok_pool_workers == 24

    for bad in ("0", "-4"):
        with pytest.raises(SystemExit):
            router_mod.build_arg_parser().parse_args([*base_argv, "--tok-pool-workers", bad])

    rtr_def = router_mod.StickyRouter(
        backends=["http://127.0.0.1:18290"],
        backend_type="sglang",
        history_think_mode="field",
        tokenizer_path="",
        served_name="qwen38-27b",
        stats_out=tmp_path / "s_def.json",
        calls_jsonl=tmp_path / "c_def.jsonl",
        tokenizer=_FakeTokenizer(),
    )
    try:
        assert rtr_def.tok_pool_workers == 16
        assert rtr_def.tok_pool._max_workers == 16
        assert rtr_def.snapshot_stats()["tok_pool_workers"] == 16
    finally:
        rtr_def.tok_pool.shutdown(wait=False)
        rtr_def._calls_fp.close()

    rtr_custom = router_mod.StickyRouter(
        backends=["http://127.0.0.1:18290"],
        backend_type="sglang",
        history_think_mode="field",
        tokenizer_path="",
        served_name="qwen38-27b",
        stats_out=tmp_path / "s_24.json",
        calls_jsonl=tmp_path / "c_24.jsonl",
        tok_pool_workers=24,
        tokenizer=_FakeTokenizer(),
    )
    try:
        assert rtr_custom.tok_pool_workers == 24
        assert rtr_custom.tok_pool._max_workers == 24
        assert rtr_custom.snapshot_stats()["tok_pool_workers"] == 24
    finally:
        rtr_custom.tok_pool.shutdown(wait=False)
        rtr_custom._calls_fp.close()

    monkeypatch.setenv("ROUTER_TOK_POOL_WORKERS", "12")
    rtr_env = router_mod.StickyRouter(
        backends=["http://127.0.0.1:18290"],
        backend_type="sglang",
        history_think_mode="field",
        tokenizer_path="",
        served_name="qwen38-27b",
        stats_out=tmp_path / "s_env.json",
        calls_jsonl=tmp_path / "c_env.jsonl",
        tokenizer=_FakeTokenizer(),
    )
    try:
        assert rtr_env.tok_pool_workers == 12
        assert rtr_env.tok_pool._max_workers == 12
    finally:
        rtr_env.tok_pool.shutdown(wait=False)
        rtr_env._calls_fp.close()

    with pytest.raises(ValueError, match="tok_pool_workers must be >= 1"):
        router_mod.StickyRouter(
            backends=["http://127.0.0.1:18290"],
            backend_type="sglang",
            history_think_mode="field",
            tokenizer_path="",
            served_name="qwen38-27b",
            stats_out=tmp_path / "s_bad.json",
            calls_jsonl=tmp_path / "c_bad.jsonl",
            tok_pool_workers=0,
            tokenizer=_FakeTokenizer(),
        )


# ---------------------------------------------------------------------------
# 8. tb21_x5_driver straggler_wave_k clamp + sensible 4500s timeout cap
# ---------------------------------------------------------------------------
def test_straggler_wave_k_clamp_and_driver_timeout_defaults(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    # 5x @ C=96 with K=24 -> 120 > 96 -> clamps cleanly to 19 with log message
    eff_96 = driver_mod.resolve_effective_straggler_wave_k(24, repeats=5, concurrency=96)
    assert eff_96 == 19
    assert "Clamping straggler_wave_k=24 -> 19" in capsys.readouterr().out

    # 5x @ C=48 -> 9; 5x @ C=4 -> floor 1; 2x @ C=48 -> unchanged 24 (no clamp log)
    assert driver_mod.resolve_effective_straggler_wave_k(24, repeats=5, concurrency=48) == 9
    assert "Clamping straggler_wave_k=24 -> 9" in capsys.readouterr().out
    assert driver_mod.resolve_effective_straggler_wave_k(24, repeats=5, concurrency=4) == 1
    assert "Clamping straggler_wave_k=24 -> 1" in capsys.readouterr().out
    assert driver_mod.resolve_effective_straggler_wave_k(24, repeats=2, concurrency=48) == 24
    assert capsys.readouterr().out == ""

    # expand_lpt_task_specs with concurrency=96 places all 5 waves of top-19 inside slots [0, 95)
    tasks = [{"path": f"/tasks/task_{i:02d}"} for i in range(89)]
    expanded = driver_mod.expand_lpt_task_specs(
        tasks,
        5,
        repeat_schedule="straggler_interleaved",
        straggler_wave_k=24,
        concurrency=96,
    )
    assert len(expanded) == 445
    assert Counter(s["path"] for s in expanded) == {t["path"]: 5 for t in tasks}
    head_96 = Counter(s["path"] for s in expanded[:96])
    for i in range(19):
        assert head_96[tasks[i]["path"]] == 5, f"Top straggler #{i} missing Wave-5 in initial C=96 window"

    # Driver CLI timeout defaults match prepare_lpt_batched_tasks / run_slot1 (4500s cap, not 10800s!)
    parser = driver_mod.build_arg_parser()
    args_def = parser.parse_args(["--output", str(tmp_path), "--arm-name", "arm_t"])
    assert args_def.timeout_mult == pytest.approx(2.5)
    assert args_def.timeout_floor_sec == pytest.approx(2400.0)
    assert args_def.timeout_cap_sec == pytest.approx(4500.0)

    args_ov = parser.parse_args(
        ["--output", str(tmp_path), "--arm-name", "arm_ov", "--timeout-cap-sec", "7200"]
    )
    assert args_ov.timeout_cap_sec == pytest.approx(7200.0)

    # End-to-end check: driver main() clamps straggler_wave_k in generated harbor_job_config.json
    import json

    class _StopBeforeLaunch(RuntimeError):
        pass

    out_dir = tmp_path / "out_clamp"
    nvme_dir = tmp_path / "nvme_clamp"
    fake_tasks = [{"path": str(tmp_path / f"t_{i:02d}")} for i in range(12)]
    monkeypatch.setattr(driver_mod, "_ensure_aligned_singularity_env", lambda: None)
    monkeypatch.setattr(driver_mod, "prepare_lpt_batched_tasks", lambda **_kw: (fake_tasks, "test_order"))
    monkeypatch.setattr(driver_mod, "http_json", lambda *_a, **_kw: {"ok": True})
    monkeypatch.setattr(driver_mod, "harbor_segment", lambda *_a, **_kw: (_ for _ in ()).throw(_StopBeforeLaunch()))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "tb21_x5_driver.py",
            "--output",
            str(out_dir),
            "--arm-name",
            "arm_clamp",
            "--nvme-jobs-root",
            str(nvme_dir),
            "--repeats",
            "5",
            "--concurrency",
            "20",
            "--straggler-wave-k",
            "24",
        ],
    )
    with pytest.raises(_StopBeforeLaunch):
        driver_mod.main()

    job_cfg = json.loads((out_dir / "harbor_job_config.json").read_text(encoding="utf-8"))
    # C=20, R=5 -> effective K = 4, so all 5 repeats of t_00..t_03 occupy the first 20 slots!
    first_20 = Counter(sp["path"] for sp in job_cfg["tasks"][:20])
    for i in range(4):
        assert first_20[fake_tasks[i]["path"]] == 5


# ---------------------------------------------------------------------------
# 9. Verifier fairness guard: nice=0 verifiers + host fcntl.flock slot pool
# ---------------------------------------------------------------------------
def test_verifier_fairness_nice0_and_flock_slot_pool(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    import os
    import subprocess

    # (a) NETNS_LAUNCH_PY: HARBOR_VERIFIER_NICE0=1 skips supervisor nice(15), unset preserves nice(15)
    netns_ns = _load_embedded_module(patcher_mod.NETNS_LAUNCH_PY, "test_netns_verifier_nice0")
    nice_calls: list[int] = []
    with monkeypatch.context() as mp:
        mp.setattr(netns_ns["os"], "nice", lambda n: nice_calls.append(n) or n)
        mp.setenv("HARBOR_CPU_PREPINNED", "1")

        mp.delenv("HARBOR_VERIFIER_NICE0", raising=False)
        netns_ns["_isolate_container_cpus_and_nice"]()
        assert nice_calls == [15]

        nice_calls.clear()
        mp.setenv("HARBOR_VERIFIER_NICE0", "1")
        netns_ns["_isolate_container_cpus_and_nice"]()
        assert nice_calls == []
    assert '"HARBOR_VERIFIER_NICE0"' in patcher_mod.NETNS_LAUNCH_PY

    # Driver build_harbor_container_env also mirrors HARBOR_VERIFIER_NICE0 into APPTAINERENV_*
    drv_env = driver_mod.build_harbor_container_env(
        48, base_env={"HARBOR_VERIFIER_NICE0": "1"}, avail_cpus=96
    )
    assert drv_env["APPTAINERENV_HARBOR_VERIFIER_NICE0"] == "1"

    # (b) STDLIB_SERVER_PY: verifier vs agent classification + child nice(15) vs nice(0)
    srv_ns = _load_embedded_module(patcher_mod.STDLIB_SERVER_PY, "test_srv_verifier_fairness")
    is_ver = srv_ns["_is_verifier_exec"]
    assert is_ver("bash /tests/test.sh > /logs/verifier/test-stdout.txt 2>&1") is True
    assert is_ver("pytest /tests/test_outputs.py") is True
    assert is_ver("python3 /custom/grade.py", {"_HB_VERIFIER_PHASE": "1"}) is True
    assert is_ver("bash /tests/test.sh", {"_HB_VERIFIER_PHASE": "0"}) is False
    assert is_ver("tmux -S /tmp/.runtime-tmux/default send-keys -t main 'ls' Enter") is False
    assert is_ver("mkdir -p /tests") is False
    assert is_ver("cp -r /staging/up_deadbeef_tests/. /tests/") is False
    assert is_ver("cat /logs/verifier/reward.txt") is False

    # Verify _apply_agent_nice elevates child to nice>=15 while parent stays at initial nice
    parent_nice = os.nice(0)
    p_agent = subprocess.run(
        [sys.executable, "-c", "import os; print(os.nice(0))"],
        capture_output=True,
        text=True,
        preexec_fn=srv_ns["_apply_agent_nice"],
        check=True,
    )
    p_ver = subprocess.run(
        [sys.executable, "-c", "import os; print(os.nice(0))"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert int(p_agent.stdout.strip()) >= 15
    assert int(p_ver.stdout.strip()) == parent_nice

    # (c) patch_verifier + SINGULARITY_VERIFIER_FAIRNESS_HOOK_PY fcntl.flock slot pool
    site_dir = tmp_path / "site-packages"
    v_dir = site_dir / "harbor" / "verifier"
    v_dir.mkdir(parents=True)
    v_py = v_dir / "verifier.py"
    v_py.write_text(
        "class Verifier:\n"
        "    def __init__(self, env):\n"
        "        self._env = env\n"
        "    async def verify(self, cmd='python3 /custom/grade.py', env=None):\n"
        "        await self._env.exec('mkdir -p /tests')\n"
        "        await self._env.exec('cp -r /staging/up_1_tests/. /tests/')\n"
        "        return await self._env.exec(cmd, env=env)\n",
        encoding="utf-8",
    )
    assert patcher_mod.patch_verifier(site_dir) is True
    v_once = v_py.read_text(encoding="utf-8")
    assert patcher_mod.patch_verifier(site_dir) is True
    assert v_py.read_text(encoding="utf-8") == v_once
    assert "_install_verifier_phase_hook" in v_once

    v_spec = importlib.util.spec_from_file_location("harbor.verifier.verifier", v_py)
    assert v_spec is not None and v_spec.loader is not None
    v_mod = importlib.util.module_from_spec(v_spec)
    monkeypatch.setitem(sys.modules, "harbor.verifier.verifier", v_mod)
    v_spec.loader.exec_module(v_mod)

    sing_src = (
        "import asyncio\n"
        "class SingularityEnvironment:\n"
        "    def __init__(self):\n"
        "        self.active_verifiers = 0\n"
        "        self.max_active_verifiers = 0\n"
        "        self.calls = []\n"
        "    async def exec(self, command, cwd=None, env=None, timeout_sec=None, user=None):\n"
        "        is_v = isinstance(env, dict) and env.get('_HB_VERIFIER_PHASE') == '1'\n"
        "        self.calls.append((command, dict(env) if isinstance(env, dict) else env))\n"
        "        if command == 'fail /tests/test.sh':\n"
        "            raise RuntimeError('boom')\n"
        "        if is_v:\n"
        "            self.active_verifiers += 1\n"
        "            self.max_active_verifiers = max(self.max_active_verifiers, self.active_verifiers)\n"
        "            try:\n"
        "                await asyncio.sleep(0.04)\n"
        "            finally:\n"
        "                self.active_verifiers -= 1\n"
        "        return {'command': command, 'env': env}\n"
        + patcher_mod.SINGULARITY_VERIFIER_FAIRNESS_HOOK_PY
    )
    sing_ns = _load_embedded_module(sing_src, "test_sing_verifier_fairness")

    lock_dir = tmp_path / "verifier_slots"
    monkeypatch.setenv("HARBOR_MAX_CONCURRENT_VERIFIERS", "3")
    monkeypatch.setenv("HARBOR_VERIFIER_LOCK_DIR", str(lock_dir))
    monkeypatch.setenv("HARBOR_VERIFIER_SLOT_POLL_SEC", "0.005")

    async def _run_fairness():
        senv = sing_ns["SingularityEnvironment"]()
        caller_env = {"FOO": "bar"}

        # 8 concurrent verifiers + 4 concurrent tmux agent commands:
        # verifiers strictly capped at <=3 via fcntl.flock; tmux never tagged or blocked!
        ver_tasks = [
            senv.exec("bash /tests/test.sh > /logs/verifier/test-stdout.txt 2>&1", env=caller_env)
            for _ in range(8)
        ]
        agent_tasks = [
            senv.exec("tmux -S /tmp/.runtime-tmux/default send-keys -t main 'make -j2' Enter")
            for _ in range(4)
        ]
        results = await asyncio.gather(*ver_tasks, *agent_tasks)
        assert caller_env == {"FOO": "bar"}  # caller dict never mutated
        assert senv.max_active_verifiers <= 3
        assert senv.max_active_verifiers == 3
        for r in results[:8]:
            assert r["env"] == {"FOO": "bar", "_HB_VERIFIER_PHASE": "1"}
        for r in results[8:]:
            assert r["env"] is None

        # Exception inside verifier releases flock slot cleanly
        with pytest.raises(RuntimeError, match="boom"):
            await senv.exec("fail /tests/test.sh")

        # Verifier.verify() context tags custom verifier command while skipping mkdir/cp staging
        senv.calls.clear()
        ver_obj = v_mod.Verifier(senv)
        res_custom = await ver_obj.verify("python3 /custom/grade.py")
        assert res_custom["env"] == {"_HB_VERIFIER_PHASE": "1"}
        staging_calls = [c for c in senv.calls if c[0].startswith(("mkdir -p ", "cp -r /staging/"))]
        assert len(staging_calls) == 2
        assert all(c[1] is None for c in staging_calls)

        # Disabled when HARBOR_MAX_CONCURRENT_VERIFIERS=0 (runs all 6 concurrently)
        monkeypatch.setenv("HARBOR_MAX_CONCURRENT_VERIFIERS", "0")
        senv.max_active_verifiers = 0
        await asyncio.gather(*[senv.exec("bash /tests/test.sh") for _ in range(6)])
        assert senv.max_active_verifiers == 6

    asyncio.run(_run_fairness())



