"""Shared constants & helpers for TB2.1 SGLang launchers (`run_slot1_sglang_tb21_x2.py` & `run_e2e_x5_master.py`).

Single source of truth for:
  - CUDA graph decode batch-size ladder (`DENSE_CG_BS_LADDER`) & `build_dense_cg_bs_list`
  - V2 speed/fastpath & sparse architecture env profiles (`V2_SPEED_BUNDLE_ENV`, `V2_FASTPATH_BUNDLE_ENV`, `SPARSE_ARCH_ENV`)
  - Mamba memory ratio & breakable Prefill CUDA Graph (`>4096` / `8192`) regression guardrails
  - Pure-stdlib lazy `sitecustomize.py` generation (`ensure_sglang_sitecustomize`, `sitecustomize_source`)
  - Atomic JSON writes, CLI flag parsing, base SGLang server env, router env stripping, & task-order resolution
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import sys
import warnings

LOCAL_REPO_DIR: Path = Path(__file__).resolve().parent.parent

DENSE_CG_BS_LADDER: tuple[int, ...] = (
    1,
    2,
    3,
    4,
    5,
    6,
    7,
    8,
    10,
    12,
    14,
    16,
    20,
    24,
    28,
    32,
    36,
    40,
    44,
    48,
    52,
    56,
    60,
    64,
)

MIN_SAFE_MAMBA_FULL_MEMORY_RATIO: float = 0.25
V2_CLEAN_TB21_MAMBA_FULL_MEMORY_RATIO: float = 0.30
DEFAULT_MAMBA_MAX_STATES_PER_PATH: int = -1
V2_CLEAN_TB21_MAMBA_MAX_STATES_PER_PATH: int = 1
V2_CLEAN_TB21_TOKENIZER_WORKER_NUM: int = 2
DEFAULT_PAGE_SIZE: int = 0
V2_CLEAN_TB21_PAGE_SIZE: int = 64
MAX_SAFE_BREAKABLE_PCG_BS: int = 4096
PCG_REGRESSION_BUCKET_THRESHOLD: int = 8192
MAX_D128_S1_FIXED_WINDOW_FRAC: float = 0.25

# Full H200-verified V2 fastpath + FP8 fusion + GDN verify/commit bundle
# (single source of truth shared by `run_slot1_sglang_tb21_x2.py` and `run_e2e_x5_master.py`;
# every key remains overridable via `--env-kv` / `--extra-env`)
V2_FASTPATH_BUNDLE_ENV: dict[str, str] = {
    "SGLANG_QWEN38_FASTPATH": "1",
    "SGLANG_FASTPATH_FP8_QUANT_FUSION": "1",
    "SGLANG_FASTPATH_FP8_NORM_FUSION": "1",
    "SGLANG_FASTPATH_FP8_BF16_ROUND": "1",
    "SGLANG_FASTPATH_FP8_NORM_MAX_M": "512",
    "SGLANG_FASTPATH_FP8_NORM_CUTE": "0",
    "SGLANG_FASTPATH_MTP_FP8_DRAFT": "layer_only",
    "SGLANG_FASTPATH_GDN_FAST_BA": "1",
    "SGLANG_FASTPATH_TRACK_FOLD_V2": "1",
    "SGLANG_FASTPATH_PRUNE_DRAFT_EXTEND_LM_HEAD": "1",
    "SGLANG_FASTPATH_DRAFT_EXTEND_CG": "1",
    "SGLANG_FASTPATH_DEEPGEMM_PDL": "1",
    "SGLANG_FASTPATH_FAST_GDN_FOLD": "0",
    "SGLANG_FASTPATH_ZEROCOPY_GDN_VERIFY": "1",
    "SGLANG_FASTPATH_SHARD_GREEDY_VERIFY": "1",
    "SGLANG_FASTPATH_SHARD_VERIFY_TOPK": "1",
    "SGLANG_FASTPATH_SHARD_VERIFY_TOPP": "1",
    "SGLANG_FASTPATH_SHARD_MTP_LOGITS": "1",
    "SGLANG_FASTPATH_SHARD_MTP_FC": "1",
    "SGLANG_GDN_DEFERRED_COMMIT": "1",
    "SGLANG_GDN_VERIFY_CUDA": "1",
    "SGLANG_GDN_VERIFY_V6": "1",
    "SGLANG_GDN_VERIFY_V7": "1",
    "SGLANG_MAMBA_SYNCFREE_TRACK_INDICES": "1",
    "SGLANG_EAGLE_SYNCFREE_H2D": "1",
    "SGLANG_EAGLE_FAST_DRAFT_EXTEND": "1",
    # Disabled after Slot 0 bisect caught TP3 kvcache.cuh:209 DSA+IMA on temp=1.0 mixed-logprob decode
    "SGLANG_EAGLE_ZEROALLOC_SAMPLE": "0",
    "SGLANG_GDN_SYNCFREE_CHUNK_META": "1",
    "SGLANG_MAMBA_LAZY_SYNCFREE_TRACK": "1",
    "SGLANG_EAGLE_STATIC_CHAIN_FASTPATH": "1",
    "SGLANG_SPARSE_NATIVE_FA3_GQA": "0",
    "SGLANG_GDN_SHORT_EXTEND": "0",
    "SGLANG_GDN_SHORT_EXTEND_V3": "0",
}

# Backwards-compatible alias kept identical to `V2_FASTPATH_BUNDLE_ENV` so `--v2-speed-bundle`
# and `--preset v2_clean_tb21` always enable the master switches (`SGLANG_QWEN38_FASTPATH=1`,
# `SGLANG_GDN_DEFERRED_COMMIT=1`, `SGLANG_GDN_VERIFY_CUDA=1`, FP8 fusion, PR #12 sync-free
# track indices, PR #13 sync-free pinned H2D, PR #14 A/B fast draft-extend, PR #15 A sync-free
# GDN chunk metadata, PR #16 static chain fastpath, etc.)
V2_SPEED_BUNDLE_ENV: dict[str, str] = dict(V2_FASTPATH_BUNDLE_ENV)

SPARSE_ARCH_ENV: dict[str, dict[str, str]] = {
    "d32_s3": {
        "SGLANG_SPARSE_IK_FP8": "1",
        "SGLANG_SPARSE_IK_FP8_STATIC_SCALE": "0.03125",
        "SGLANG_SPARSE_D32_ACC_FP16": "1",
        "SGLANG_SPARSE_D32_CUDA_CTAS": "400",
        "SGLANG_SPARSE_WGMMA_V3": "1",
        "SGLANG_SPARSE_FAST_MAP_POS": "1",
        "SGLANG_SPARSE_C2F_TOPK": "1",
        "SGLANG_SPARSE_C2F_G": "16",
        "SGLANG_SPARSE_C2F_CAND": "8192",
        "SGLANG_SPARSE_FUSED_ADAPTER": "1",
        "SGLANG_SPARSE_ADAPTER_FOLD_NORM": "1",
        "SGLANG_SPARSE_PREDICTIVE_SHIFT": "3",
        "SGLANG_SPARSE_SYNC_ONLY_SLICE": "1",
        "SGLANG_SPARSE_SYNC_MODE": "s3_ar",
        "SGLANG_SPARSE_SYNC_JOIN_BEFORE_GEMM": "0",
        "SGLANG_SPARSE_SYNC_SLICE_CTAS": "400",
        "SGLANG_SPARSE_SYNC_GREEN_AR_SMS": "32",
        "SGLANG_SPARSE_AR_GREEN_SPLIT_LN": "1",
        "SGLANG_SPARSE_DOWN_PROJ_AR_OVERLAP": "1",
        "SGLANG_SPARSE_DEFER_K_SCATTER_TO_OPROJ_AR": "1",
    },
    "d128_s1": {
        "SGLANG_SPARSE_IK_FP8": "1",
        "SGLANG_SPARSE_D32_ACC_FP16": "0",
        "SGLANG_SPARSE_WGMMA_V3": "0",
        "SGLANG_SPARSE_C2F_TOPK": "0",
        "SGLANG_SPARSE_FUSED_ADAPTER": "0",
        "SGLANG_SPARSE_ADAPTER_FOLD_NORM": "0",
        "SGLANG_SPARSE_PREDICTIVE_SHIFT": "1",
        "SGLANG_SPARSE_SYNC_ONLY_SLICE": "0",
    },
    # LOCKED ZERO-OVERHEAD L4 D=128 SM90 HADAMARD-INT4 CHAMPION (10.486 ms @ 32x128K [10,083 tok/s, +0.24ms vs floor],
    # 14.710 ms @ 64x64K [14,227 tok/s], 66 B/tok, 5.55-5.65M KV/rep, 4/4 220K NIAH, 4/4 231K T=1.0, 670/670 fast24 0-err)
    "d128_s4": {
        "SGLANG_SPARSE_IK_INT4_HAD": "1",
        "SGLANG_SPARSE_IK_FP8": "1",
        "SGLANG_SPARSE_D32_ACC_FP16": "0",
        "SGLANG_SPARSE_WGMMA_V3": "0",
        "SGLANG_SPARSE_C2F_TOPK": "0",
        "SGLANG_SPARSE_FUSED_ADAPTER": "0",
        "SGLANG_SPARSE_ADAPTER_FOLD_NORM": "0",
        "SGLANG_SPARSE_W7_BALANCED": "1",
        "SGLANG_SPARSE_SR3_FAST_OUT": "1",
        "SGLANG_SPARSE_NATIVE_FA3_GQA": "1",
        "SGLANG_SPARSE_MTP_SHARE_LAST_PAIR": "1",
        "SGLANG_SPARSE_MTP_EXTEND_SHARE": "1",
        "SGLANG_SPARSE_PREDICTIVE_SHIFT": "4",
        "SGLANG_SPARSE_SYNC_ONLY_SLICE": "1",
        "SGLANG_SPARSE_SYNC_MODE": "s3_ar",
        "SGLANG_SPARSE_SYNC_SLICE_CTAS": "400",
        "SGLANG_SPARSE_SYNC_GREEN_AR_SMS": "0",
        "SGLANG_SPARSE_SYNC_JOIN_BEFORE_GEMM": "0",
        "SGLANG_SPARSE_DEFER_K_SCATTER_TO_OPROJ_AR": "1",
        "SGLANG_SPARSE_DOWN_PROJ_AR_OVERLAP": "1",
        "SGLANG_SPARSE_PREFILL_K_OVERLAP": "0",
        "SGLANG_SPARSE_SR3_PDL": "0",
        "SGLANG_VERIFY_STAGE_BREADCRUMB": "1",
        "SGLANG_FASTPATH_MTP_FP8_DRAFT": "layer_only",
        "SGLANG_GDN_V7_FUSED_EPILOGUE": "1",
        "SGLANG_FASTPATH_GDN_EXTEND_FP8_NORM": "1",
        "SGLANG_FASTPATH_GDN_FAST_BA_OVERLAP": "0",
        "SGLANG_GDN_SHORT_EXTEND": "0",
        "SGLANG_GDN_SHORT_EXTEND_V3": "0",
    },
}

SGLANG_WORKER_CRASH_SIGNATURES: tuple[str, ...] = (
    "Subprocess scheduler_",
    "Process group watchdog thread terminated",
    "CUDA error: an illegal memory access",
    "CUDA error: misaligned address",
    "CUDA error: device-side assert triggered",
    "Watchdog caught collective operation timeout",
)

ROUTER_STRIP_ENV_KEYS: tuple[str, ...] = (
    "SPARSEATTN_VLLM_CKPT",
    "SGLANG_QWEN38_FASTPATH",
    "SGLANG_QWEN38_SPARSE_CKPT",
    "SGLANG_GDN_DEFERRED_COMMIT",
    "SGLANG_GDN_SHORT_EXTEND",
    "SGLANG_GDN_SHORT_EXTEND_V3",
    "SGLANG_FIX_BREAKABLE_PCG_GDN",
    "SGLANG_PREFILL_DELAYER_FIX",
    "SGLANG_MAMBA_CACHE_SKIP_REDUNDANT_MATCH",
    "SGLANG_UNIFIED_RADIX_SYNCFREE_EVICT",
    "SGLANG_UNIFIED_RADIX_SINGLE_WALK",
    "SGLANG_MAMBA_FIX_BRANCHING_DOUBLE_MISS",
    "SGLANG_MAMBA_SYNCFREE_TRACK_INDICES",
    "SGLANG_EAGLE_SYNCFREE_H2D",
    "SGLANG_EAGLE_FAST_DRAFT_EXTEND",
    "SGLANG_EAGLE_ZEROALLOC_SAMPLE",
    "SGLANG_GDN_SYNCFREE_CHUNK_META",
    "SGLANG_MAMBA_LAZY_SYNCFREE_TRACK",
    "SGLANG_EAGLE_STATIC_CHAIN_FASTPATH",
)


def detect_sglang_worker_crash(log_path: Path | str, *, tail_bytes: int = 131072) -> str | None:
    """Scan the tail of an SGLang server log for unrecoverable TP-worker / NCCL / CUDA crash lines.

    When one TP rank dies with SIGABRT/SIGSEGV (`Subprocess scheduler_X crashed` /
    `Process group watchdog thread terminated`), SGLang's uvicorn frontend often keeps returning
    HTTP 200 on `/health` while surviving TP ranks spin at 100% in NCCL. Detecting the fatal log
    signature allows launchers to fail-fast and tear down the wedged replica immediately.
    """
    path = Path(log_path)
    try:
        with path.open("rb") as fh:
            fh.seek(0, os.SEEK_END)
            size = fh.tell()
            if size <= 0:
                return None
            max_tail = max(1, int(tail_bytes))
            if size > max_tail:
                fh.seek(size - max_tail)
            else:
                fh.seek(0)
            raw = fh.read()
    except OSError:
        return None
    text = raw.decode("utf-8", errors="replace")
    for line in text.splitlines():
        for sig in SGLANG_WORKER_CRASH_SIGNATURES:
            if sig in line:
                return line.strip()[:300]
    return None


def atomic_json(path: Path, obj: object, *, host_tag: str | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    suffix = f".tmp.{host_tag}.{os.getpid()}" if host_tag else f".tmp.{os.getpid()}"
    tmp = path.with_name(path.name + suffix)
    tmp.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def _has_cli_flag(extra_args: list[str], *flags: str) -> bool:
    for arg in extra_args:
        s = str(arg)
        for flag in flags:
            if s == flag or s.startswith(f"{flag}="):
                return True
    return False


def _extract_last_float_flag(extra_args: list[str] | None, flag: str) -> float | None:
    if not extra_args:
        return None
    found: float | None = None
    i = 0
    n = len(extra_args)
    while i < n:
        tok = str(extra_args[i])
        val_str: str | None = None
        if tok == flag and i + 1 < n:
            val_str = str(extra_args[i + 1])
            i += 2
        elif tok.startswith(f"{flag}="):
            val_str = tok.split("=", 1)[1]
            i += 1
        else:
            i += 1
            continue
        try:
            found = float(val_str)
        except (TypeError, ValueError):
            pass
    return found


def _parse_positive_int_list(
    raw: str | list[str | int] | tuple[str | int, ...] | None,
    *,
    flag: str,
    default_raw: str | None = None,
) -> list[str]:
    if raw is None:
        tokens = default_raw.split() if default_raw is not None else []
    elif isinstance(raw, (list, tuple)):
        tokens = [str(x).strip() for x in raw if str(x).strip()]
    else:
        tokens = [tok for tok in str(raw).replace(",", " ").split() if tok]
    if not tokens:
        raise ValueError(f"{flag} must specify at least one positive integer bucket")
    parsed: list[str] = []
    for tok in tokens:
        val = int(tok)
        if val <= 0:
            raise ValueError(f"{flag} buckets must be positive integers, got {tok!r}")
        parsed.append(str(val))
    return parsed


def build_dense_cg_bs_list(max_running_requests: int | None) -> list[str]:
    """Return `DENSE_CG_BS_LADDER` clipped to `<= max_running_requests` (when > 0)."""
    cap = (
        int(max_running_requests)
        if (max_running_requests is not None and int(max_running_requests) > 0)
        else None
    )
    vals = [bs for bs in DENSE_CG_BS_LADDER if cap is None or bs <= cap]
    if not vals:
        vals = [1]
    return [str(bs) for bs in vals]


def validate_page_size(page_size: int | None) -> int:
    """Validate optional `--page-size` (`>= 0`; `0` or `None` omits the flag / uses SGLang default)."""
    if page_size is None:
        return 0
    val = int(page_size)
    if val < 0:
        raise ValueError(f"--page-size must be a non-negative integer, got {page_size!r}")
    return val


def validate_sparse_dense_above_len(dense_above_len: int | None) -> int:
    """Validate optional `--sparse-dense-above-len` (`>= 0`; `0` or `None` disables dense fallback)."""
    if dense_above_len is None:
        return 0
    val = int(dense_above_len)
    if val < 0:
        raise ValueError(
            f"--sparse-dense-above-len must be a non-negative integer, got {dense_above_len!r}"
        )
    return val


def validate_sparse_window_budget(
    sparse_k: int | None,
    sparse_sink: int | None,
    sparse_local: int | None,
    *,
    sparse_arch: str | None = None,
    allow_window_starvation: bool = False,
    emit_warning: bool = True,
) -> list[str]:
    """Guard against fixed sink+local windows starving dynamic Top-K retrieval budget.

    Warns loudly whenever `(sink + local) > 0.25 * k`. For `sparse_arch == "d128_s1"` (L4),
    raises `ValueError` unless `allow_window_starvation=True` so w8b's `s=1024+l=512` (which
    starved dynamic Top-K by 50% and dropped TB2.1 79.21% -> 71.8%) can never be applied to L4.
    """
    if sparse_k is None:
        return []
    k_val = int(sparse_k)
    if k_val <= 0:
        return []
    if sparse_sink is None and sparse_local is None:
        return []
    sink_val = max(0, int(sparse_sink)) if sparse_sink is not None else 0
    local_val = max(0, int(sparse_local)) if sparse_local is not None else 0
    fixed_tokens = sink_val + local_val
    if fixed_tokens <= MAX_D128_S1_FIXED_WINDOW_FRAC * k_val:
        return []

    arch = str(sparse_arch or "").strip()
    frac_pct = 100.0 * fixed_tokens / float(k_val)
    dyn_tokens = max(0, k_val - fixed_tokens)
    msg = (
        f"Sparse fixed window budget starvation (sparse_arch={arch or 'unspecified'}): "
        f"sink({sink_val}) + local({local_val}) = {fixed_tokens} consumes {frac_pct:.1f}% "
        f"(> {int(MAX_D128_S1_FIXED_WINDOW_FRAC * 100)}%) of sparse_k={k_val}, leaving only "
        f"{dyn_tokens} dynamic Top-K tokens! For L4 d128_s1 use s=4, l=124 (128 fixed tokens); "
        f"applying w8b's s=1024+l=512 to L4 caused the 79.21% -> 71.8% TB2.1 regression."
    )
    if emit_warning:
        warnings.warn(msg, RuntimeWarning, stacklevel=2)
    if (arch in ("d128_s1", "d128_s4") or fixed_tokens >= k_val) and not allow_window_starvation:
        raise ValueError(
            msg + " Pass allow_window_starvation=True / SGLANG_ALLOW_SPARSE_WINDOW_STARVATION=1 to override."
        )
    return [msg]


def _parse_bool_token(raw: str) -> bool | None:
    low = str(raw).strip().lower()
    if low in ("1", "true", "yes", "on"):
        return True
    if low in ("0", "false", "no", "off"):
        return False
    return None


def verify_boot_model_and_sparse_receipt(
    log_text: str,
    *,
    expected_model_path: str | None,
    expected_sparse_k: int | None,
    expected_ik_fp8: bool | None,
    expected_d32_acc_fp16: bool | None = None,
) -> list[str]:
    """Audit SGLang boot log for silent BF16 weight fallback and sparse hook config drift.

    Returns a list of human-readable failure strings (empty list means all checks passed):
      1. If `expected_model_path` contains 'fp8' (case-insensitive) and the log contains
         `Load weight end.` WITHOUT `quant=fp8`, flags a silent BF16 fallback.
      2. If `[sglang_qwen38_sparse] Installed` is present in the log, verifies reported
         `k=`, `ik_fp8=`, and `d32_acc_fp16=` match the requested non-None expectations.
    """
    failures: list[str] = []
    text = str(log_text or "")
    lines = text.splitlines()

    if expected_model_path and "fp8" in str(expected_model_path).lower():
        load_end_lines = [ln.strip() for ln in lines if "Load weight end." in ln]
        if load_end_lines and "quant=fp8" not in text.lower():
            sample = load_end_lines[0][:240]
            failures.append(
                f"Silent BF16 fallback detected: expected FP8 model ({expected_model_path!r}) "
                f"but boot log has 'Load weight end.' without 'quant=fp8' (observed: {sample})"
            )

    installed_lines = [ln.strip() for ln in lines if "[sglang_qwen38_sparse] Installed" in ln]
    if installed_lines:
        for ln in installed_lines:
            if expected_sparse_k is not None:
                m_k = re.search(r"\bk=(\d+)\b", ln)
                if m_k is not None:
                    actual_k = int(m_k.group(1))
                    if actual_k != int(expected_sparse_k):
                        failures.append(
                            f"Sparse k mismatch in [sglang_qwen38_sparse] Installed: "
                            f"expected k={int(expected_sparse_k)}, got k={actual_k}"
                        )
            if expected_ik_fp8 is not None:
                m_ik = re.search(r"\bik_fp8=([A-Za-z0-9]+)\b", ln)
                if m_ik is not None:
                    actual_ik = _parse_bool_token(m_ik.group(1))
                    if actual_ik is not None and actual_ik != bool(expected_ik_fp8):
                        failures.append(
                            f"Sparse ik_fp8 mismatch in [sglang_qwen38_sparse] Installed: "
                            f"expected ik_fp8={bool(expected_ik_fp8)}, got ik_fp8={m_ik.group(1)}"
                        )
            if expected_d32_acc_fp16 is not None:
                m_acc = re.search(r"\bd32_acc_fp16=([A-Za-z0-9]+)\b", ln)
                if m_acc is not None:
                    actual_acc = _parse_bool_token(m_acc.group(1))
                    if actual_acc is not None and actual_acc != bool(expected_d32_acc_fp16):
                        failures.append(
                            f"Sparse d32_acc_fp16 mismatch in [sglang_qwen38_sparse] Installed: "
                            f"expected d32_acc_fp16={int(bool(expected_d32_acc_fp16))}, "
                            f"got d32_acc_fp16={m_acc.group(1)}"
                        )

    return list(dict.fromkeys(failures))


def validate_mamba_full_memory_ratio(
    mamba_ratio: float | None,
    *,
    mamba_max_states_per_path: int = DEFAULT_MAMBA_MAX_STATES_PER_PATH,
    extra_args: list[str] | None = None,
    emit_warning: bool = False,
) -> list[str]:
    """Check the pool ratio against the floor for the effective per-path state cap."""
    override = _extract_last_float_flag(extra_args, "--mamba-full-memory-ratio")
    eff_raw = override if override is not None else mamba_ratio
    if eff_raw is None:
        return []
    effective = float(eff_raw)
    msgs: list[str] = []
    cap_override = _extract_last_float_flag(extra_args, "--mamba-max-states-per-path")
    cap = cap_override if cap_override is not None else mamba_max_states_per_path
    floor = 0.20 if cap == 1 else MIN_SAFE_MAMBA_FULL_MEMORY_RATIO
    if effective < floor:
        msg = (
            f"--mamba-full-memory-ratio={effective:g} is below the safe floor "
            f"{floor:g} for --mamba-max-states-per-path={cap:g}; "
            f"risk of a UnifiedRadixCache eviction storm. Use >= {floor:g}."
        )
        msgs.append(msg)
        if emit_warning:
            warnings.warn(msg, RuntimeWarning, stacklevel=2)
    return msgs


def validate_breakable_pcg_bs(
    raw: str | list[str | int] | tuple[str | int, ...],
    *,
    allow_pcg_8192: bool = False,
    emit_warning: bool = True,
) -> tuple[list[str], list[str]]:
    """Parse and validate `--breakable-pcg-bs`, warning & stripping buckets > 4096 (e.g. 8192).

    H200 benchmarking showed bucket 8192 regresses latency by +15.6% and consumes +4.24GB VRAM.
    By default (`allow_pcg_8192=False`), buckets > 4096 are dropped with a RuntimeWarning
    (raising ValueError if no safe buckets <= 4096 remain). Passing `allow_pcg_8192=True`
    preserves > 4096 buckets while still emitting the regression warning.
    """
    buckets = _parse_positive_int_list(raw, flag="--breakable-pcg-bs")
    oversized = [b for b in buckets if int(b) > MAX_SAFE_BREAKABLE_PCG_BS]
    safe = [b for b in buckets if int(b) <= MAX_SAFE_BREAKABLE_PCG_BS]
    warn_msgs: list[str] = []
    if oversized:
        action_note = (
            "Keeping because --allow-pcg-8192 is set."
            if allow_pcg_8192
            else f"Dropping > {MAX_SAFE_BREAKABLE_PCG_BS} bucket(s) (pass --allow-pcg-8192 to override)."
        )
        msg = (
            f"--breakable-pcg-bs includes oversized bucket(s) {oversized} (> {MAX_SAFE_BREAKABLE_PCG_BS}); "
            f"bucket 8192 regresses +15.6% latency and +4.24GB VRAM! {action_note}"
        )
        warn_msgs.append(msg)
        if emit_warning:
            warnings.warn(msg, RuntimeWarning, stacklevel=2)
        if not allow_pcg_8192:
            if not safe:
                raise ValueError(
                    f"--breakable-pcg-bs={raw!r} contains only oversized buckets > {MAX_SAFE_BREAKABLE_PCG_BS} "
                    f"(e.g. {PCG_REGRESSION_BUCKET_THRESHOLD}); use buckets <= {MAX_SAFE_BREAKABLE_PCG_BS} "
                    f"(e.g. '64 128 256 512 1024 2048 4096') or pass --allow-pcg-8192."
                )
            return safe, warn_msgs
    return buckets, warn_msgs


# ---------------------------------------------------------------------------
# Named static TB2.1 LPT task-order profiles (all 89 canonical TB2.1 tasks)
# ---------------------------------------------------------------------------
# Preserved legacy BF16 dense initial order (`tb21_frozen_order.json`) for exact reproducibility.
TB21_LPT_ORDER_V1_BF16_DENSE_INITIAL: tuple[str, ...] = (
    "sam-cell-seg",
    "install-windows-3.11",
    "train-fasttext",
    "schemelike-metacircular-eval",
    "regex-chess",
    "build-pov-ray",
    "mcmc-sampling-stan",
    "path-tracing",
    "circuit-fibsqrt",
    "caffe-cifar-10",
    "compile-compcert",
    "path-tracing-reverse",
    "make-mips-interpreter",
    "feal-differential-cryptanalysis",
    "winning-avg-corewars",
    "mailman",
    "extract-moves-from-video",
    "mteb-leaderboard",
    "video-processing",
    "dna-assembly",
    "feal-linear-cryptanalysis",
    "fix-ocaml-gc",
    "protein-assembly",
    "filter-js-from-html",
    "dna-insert",
    "portfolio-optimization",
    "large-scale-text-editing",
    "financial-document-processor",
    "rstan-to-pystan",
    "git-multibranch",
    "nginx-request-logging",
    "make-doom-for-mips",
    "gpt2-codegolf",
    "gcode-to-text",
    "qemu-startup",
    "largest-eigenval",
    "cobol-modernization",
    "torch-pipeline-parallelism",
    "adaptive-rejection-sampler",
    "configure-git-webserver",
    "build-cython-ext",
    "tune-mjcf",
    "llm-inference-batching-scheduler",
    "polyglot-rust-c",
    "write-compressor",
    "pypi-server",
    "model-extraction-relu-logits",
    "custom-memory-heap-crash",
    "qemu-alpine-ssh",
    "query-optimize",
    "chess-best-move",
    "headless-terminal",
    "crack-7z-hash",
    "reshard-c4-data",
    "mteb-retrieve",
    "pytorch-model-cli",
    "pytorch-model-recovery",
    "raman-fitting",
    "code-from-image",
    "torch-tensor-parallelism",
    "hf-model-inference",
    "sanitize-git-repo",
    "polyglot-c-py",
    "break-filter-js-from-html",
    "bn-fit-modify",
    "sparql-university",
    "overfull-hbox",
    "sqlite-with-gcov",
    "cancel-async-tasks",
    "merge-diff-arc-agi-task",
    "build-pmars",
    "extract-elf",
    "regex-log",
    "distribution-search",
    "password-recovery",
    "sqlite-db-truncate",
    "kv-store-grpc",
    "db-wal-recovery",
    "multi-source-data-merger",
    "git-leak-recovery",
    "log-summary-date-ranges",
    "count-dataset-tokens",
    "openssl-selfsigned-cert",
    "prove-plus-comm",
    "constraints-scheduling",
    "modernize-scientific-stack",
    "fix-code-vulnerability",
    "fix-git",
    "vulnerable-secret",
)

# Empirical FP8 LPT profile (`v2_fp8_p90`), ranked by `0.7 * p90 + 0.3 * max` across all 7 clean
# completed FP8 TB2.1 x2 runs (14 trials/task = 1,246 trials; excluding crashed
# `wave5_v2` with 172/178 errors): `l4_b128_m25`, `l4_lossless`, `dense_fp8`, `p7_qfusv2_c64`,
# `p7_qfusv2_c64_v2`, `wave5_v3`, and `w8b_mcap1_c64`.
TB21_LPT_V2_FP8_P90_SCORES_SEC: dict[str, dict[str, float]] = {
    "regex-chess": {"score_s": 5702.6, "p90_s": 4670.9},
    "circuit-fibsqrt": {"score_s": 4593.0, "p90_s": 4560.2},
    "make-mips-interpreter": {"score_s": 4554.2, "p90_s": 4553.9},
    "install-windows-3.11": {"score_s": 4549.2, "p90_s": 4548.1},
    "path-tracing-reverse": {"score_s": 4531.1, "p90_s": 4530.8},
    "winning-avg-corewars": {"score_s": 4525.7, "p90_s": 4523.2},
    "feal-linear-cryptanalysis": {"score_s": 4517.0, "p90_s": 4512.2},
    "compile-compcert": {"score_s": 4477.5, "p90_s": 4460.0},
    "train-fasttext": {"score_s": 4449.9, "p90_s": 4397.8},
    "caffe-cifar-10": {"score_s": 4438.8, "p90_s": 4389.5},
    "path-tracing": {"score_s": 4431.9, "p90_s": 4389.1},
    "build-pov-ray": {"score_s": 4340.4, "p90_s": 4263.8},
    "extract-moves-from-video": {"score_s": 4310.7, "p90_s": 4217.3},
    "schemelike-metacircular-eval": {"score_s": 4207.9, "p90_s": 4053.1},
    "protein-assembly": {"score_s": 4161.6, "p90_s": 4003.1},
    "mailman": {"score_s": 3668.6, "p90_s": 3653.7},
    "feal-differential-cryptanalysis": {"score_s": 3476.9, "p90_s": 3019.9},
    "dna-assembly": {"score_s": 3407.5, "p90_s": 2925.8},
    "mteb-leaderboard": {"score_s": 3247.4, "p90_s": 3041.6},
    "mcmc-sampling-stan": {"score_s": 3182.1, "p90_s": 3129.0},
    "sam-cell-seg": {"score_s": 3086.2, "p90_s": 2708.1},
    "video-processing": {"score_s": 2823.9, "p90_s": 2773.9},
    "gpt2-codegolf": {"score_s": 2499.0, "p90_s": 2480.5},
    "make-doom-for-mips": {"score_s": 2456.4, "p90_s": 2456.0},
    "adaptive-rejection-sampler": {"score_s": 2427.1, "p90_s": 2417.2},
    "git-multibranch": {"score_s": 2423.0, "p90_s": 2363.7},
    "write-compressor": {"score_s": 2420.2, "p90_s": 2419.2},
    "gcode-to-text": {"score_s": 2415.1, "p90_s": 2414.4},
    "largest-eigenval": {"score_s": 2411.2, "p90_s": 2410.7},
    "fix-ocaml-gc": {"score_s": 2177.9, "p90_s": 2070.6},
    "custom-memory-heap-crash": {"score_s": 2144.1, "p90_s": 1539.3},
    "tune-mjcf": {"score_s": 2140.6, "p90_s": 2015.6},
    "llm-inference-batching-scheduler": {"score_s": 2124.2, "p90_s": 1936.2},
    "dna-insert": {"score_s": 2026.4, "p90_s": 1619.6},
    "qemu-startup": {"score_s": 2013.7, "p90_s": 1803.2},
    "chess-best-move": {"score_s": 1997.6, "p90_s": 1819.9},
    "qemu-alpine-ssh": {"score_s": 1955.3, "p90_s": 1759.3},
    "polyglot-rust-c": {"score_s": 1929.0, "p90_s": 1682.0},
    "rstan-to-pystan": {"score_s": 1845.8, "p90_s": 1789.9},
    "query-optimize": {"score_s": 1790.0, "p90_s": 1739.2},
    "torch-pipeline-parallelism": {"score_s": 1780.3, "p90_s": 1727.7},
    "configure-git-webserver": {"score_s": 1668.7, "p90_s": 1347.8},
    "financial-document-processor": {"score_s": 1633.2, "p90_s": 1039.6},
    "build-cython-ext": {"score_s": 1589.8, "p90_s": 1540.1},
    "sanitize-git-repo": {"score_s": 1575.8, "p90_s": 1217.4},
    "model-extraction-relu-logits": {"score_s": 1541.8, "p90_s": 1368.4},
    "overfull-hbox": {"score_s": 1386.7, "p90_s": 1349.7},
    "cobol-modernization": {"score_s": 1227.4, "p90_s": 1153.1},
    "sparql-university": {"score_s": 1218.2, "p90_s": 1209.4},
    "crack-7z-hash": {"score_s": 1203.1, "p90_s": 604.5},
    "torch-tensor-parallelism": {"score_s": 1194.7, "p90_s": 1172.3},
    "raman-fitting": {"score_s": 1166.3, "p90_s": 1038.6},
    "merge-diff-arc-agi-task": {"score_s": 1159.1, "p90_s": 949.6},
    "filter-js-from-html": {"score_s": 1142.3, "p90_s": 1047.3},
    "code-from-image": {"score_s": 960.2, "p90_s": 891.4},
    "reshard-c4-data": {"score_s": 926.2, "p90_s": 876.4},
    "sqlite-with-gcov": {"score_s": 874.6, "p90_s": 758.2},
    "break-filter-js-from-html": {"score_s": 846.2, "p90_s": 753.3},
    "bn-fit-modify": {"score_s": 842.8, "p90_s": 828.9},
    "large-scale-text-editing": {"score_s": 755.7, "p90_s": 694.4},
    "polyglot-c-py": {"score_s": 741.6, "p90_s": 733.0},
    "count-dataset-tokens": {"score_s": 729.8, "p90_s": 522.7},
    "mteb-retrieve": {"score_s": 718.8, "p90_s": 640.0},
    "headless-terminal": {"score_s": 704.5, "p90_s": 620.8},
    "portfolio-optimization": {"score_s": 702.2, "p90_s": 648.9},
    "pytorch-model-cli": {"score_s": 692.1, "p90_s": 617.8},
    "password-recovery": {"score_s": 688.4, "p90_s": 629.8},
    "extract-elf": {"score_s": 640.1, "p90_s": 602.6},
    "nginx-request-logging": {"score_s": 618.0, "p90_s": 609.4},
    "pypi-server": {"score_s": 595.1, "p90_s": 578.6},
    "pytorch-model-recovery": {"score_s": 572.2, "p90_s": 476.7},
    "git-leak-recovery": {"score_s": 560.5, "p90_s": 397.0},
    "db-wal-recovery": {"score_s": 531.2, "p90_s": 518.4},
    "build-pmars": {"score_s": 491.9, "p90_s": 468.3},
    "cancel-async-tasks": {"score_s": 478.4, "p90_s": 382.1},
    "regex-log": {"score_s": 471.2, "p90_s": 455.1},
    "distribution-search": {"score_s": 462.5, "p90_s": 421.7},
    "prove-plus-comm": {"score_s": 386.1, "p90_s": 361.6},
    "hf-model-inference": {"score_s": 385.9, "p90_s": 360.2},
    "constraints-scheduling": {"score_s": 369.2, "p90_s": 356.1},
    "fix-code-vulnerability": {"score_s": 332.7, "p90_s": 239.3},
    "sqlite-db-truncate": {"score_s": 272.7, "p90_s": 225.5},
    "kv-store-grpc": {"score_s": 209.3, "p90_s": 203.9},
    "modernize-scientific-stack": {"score_s": 192.1, "p90_s": 171.6},
    "openssl-selfsigned-cert": {"score_s": 177.2, "p90_s": 164.5},
    "log-summary-date-ranges": {"score_s": 158.1, "p90_s": 146.6},
    "multi-source-data-merger": {"score_s": 149.6, "p90_s": 147.0},
    "fix-git": {"score_s": 120.1, "p90_s": 100.4},
    "vulnerable-secret": {"score_s": 95.9, "p90_s": 90.4},
}

TB21_LPT_ORDER_V2_FP8_P90: tuple[str, ...] = tuple(TB21_LPT_V2_FP8_P90_SCORES_SEC.keys())

DEFAULT_TB21_LPT_PROFILE: str = "v2_fp8_p90"

TB21_LPT_PROFILES: dict[str, tuple[str, ...]] = {
    "v1_bf16_dense_initial": TB21_LPT_ORDER_V1_BF16_DENSE_INITIAL,
    "v2_fp8_p90": TB21_LPT_ORDER_V2_FP8_P90,
}

TB21_LPT_PROFILE_CHOICES: tuple[str, ...] = (
    "v2_fp8_p90",
    "v1_bf16_dense_initial",
    "dynamic",
    "none",
)


def get_tb21_lpt_profile(profile_name: str) -> tuple[str, ...]:
    """Return the immutable 89-task tuple for a named static TB2.1 LPT profile."""
    key = str(profile_name or "").strip()
    if key not in TB21_LPT_PROFILES:
        raise ValueError(
            f"Unsupported TB2.1 LPT profile {profile_name!r}; "
            f"expected one of {sorted(TB21_LPT_PROFILES)}"
        )
    return TB21_LPT_PROFILES[key]


def resolve_task_order_profile(profile_arg: str | None) -> str | None:
    """Resolve `--task-order-profile`: None/'' -> `v2_fp8_p90`, 'dynamic'/'none' -> None, else validated name."""
    if profile_arg is None:
        return DEFAULT_TB21_LPT_PROFILE
    raw = str(profile_arg).strip()
    if not raw:
        return DEFAULT_TB21_LPT_PROFILE
    if raw.lower() in ("dynamic", "none"):
        return None
    get_tb21_lpt_profile(raw)
    return raw


def resolve_task_order_file(
    task_order_arg: str | None,
    *,
    repo_dir: Path,
    persist_e2e_root: Path,
    fallback_repo_dir: Path | None = None,
    require_legacy_exists: bool = False,
) -> Path | None:
    """Resolve `--task-order-file`: 'dynamic'/'none' -> None, explicit path -> Path, else v2 FP8 LPT or legacy frozen."""
    if task_order_arg is not None:
        raw = str(task_order_arg).strip()
        if raw.lower() in ("dynamic", "none"):
            return None
        if raw:
            return Path(raw)
    v2_order = Path(repo_dir) / "configs" / "tb21_order_v2_fp8_lpt.json"
    if v2_order.is_file():
        return v2_order
    if fallback_repo_dir is not None:
        local_v2 = Path(fallback_repo_dir) / "configs" / "tb21_order_v2_fp8_lpt.json"
        if local_v2.is_file():
            return local_v2
    legacy_frozen = Path(persist_e2e_root) / "tb21_frozen_order.json"
    if not require_legacy_exists or legacy_frozen.is_file():
        return legacy_frozen
    return None


def _import_sitecustomize_boot():
    repo_str = str(LOCAL_REPO_DIR)
    if repo_str not in sys.path:
        sys.path.insert(0, repo_str)
    from sparseattn.decode import _sitecustomize_boot

    return _sitecustomize_boot


def resolve_boot_repo_dir(repo_dir: Path | None = None) -> Path:
    """Pick `repo_dir` when it contains `_sitecustomize_boot.py`, else fall back to `LOCAL_REPO_DIR`."""
    if repo_dir is not None:
        cand = Path(repo_dir)
        if (cand / "sparseattn" / "decode" / "_sitecustomize_boot.py").is_file():
            return cand
    return LOCAL_REPO_DIR


def sitecustomize_source(repo_dir: Path | None = None) -> str:
    """Return minimal (<15 lines) pure-stdlib `sitecustomize.py` delegating to `_sitecustomize_boot`."""
    boot = _import_sitecustomize_boot()
    return boot.sitecustomize_source(repo_dir=resolve_boot_repo_dir(repo_dir))


def ensure_sglang_sitecustomize(
    hook_dir: Path,
    *,
    repo_dir: Path | None = None,
) -> Path:
    """Write lazy pure-stdlib `sitecustomize.py` into `hook_dir` and return `hook_dir`."""
    boot = _import_sitecustomize_boot()
    target_dir = Path(hook_dir)
    boot.write_sitecustomize(target_dir, repo_dir=resolve_boot_repo_dir(repo_dir))
    return target_dir


def build_sglang_base_env(
    *,
    gpus: str,
    croot: Path,
    hook_dir: Path,
    repo_dir: Path,
    nvme_root: Path,
    base_env: dict[str, str] | None = None,
) -> dict[str, str]:
    """Construct the common SGLang server subprocess environment shared across launchers."""
    env = dict(os.environ if base_env is None else base_env)
    env.pop("PYTORCH_CUDA_ALLOC_CONF", None)
    prev_pypath = env.get("PYTHONPATH", "")
    pypath = f"{hook_dir}:{repo_dir}" + (f":{prev_pypath}" if prev_pypath else "")
    env.update(
        CUDA_VISIBLE_DEVICES=gpus,
        OMP_NUM_THREADS="2",
        OPENBLAS_NUM_THREADS="2",
        MKL_NUM_THREADS="2",
        NUMEXPR_NUM_THREADS="2",
        RAYON_NUM_THREADS="2",
        TOKENIZERS_PARALLELISM="false",
        SGLANG_RAGGED_VERIFY_MODE="static",
        SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION="0",
        SGLANG_JIT_DEEPGEMM_PRECOMPILE="0",
        SPARSE_BUILD_DIR=str(nvme_root / "build"),
        SPARSE_SKIP_AUTOTUNE="1",
        MAX_JOBS="4",
        CMAKE_BUILD_PARALLEL_LEVEL="4",
        FLASHINFER_NVCC_THREADS="2",
        HOME=str(croot / "home"),
        XDG_CACHE_HOME=str(croot / "xdg"),
        FLASHINFER_WORKSPACE_BASE=str(croot / "flashinfer"),
        TRITON_CACHE_DIR=str(croot / "triton"),
        TORCHINDUCTOR_CACHE_DIR=str(croot / "inductor"),
        SGLANG_DG_CACHE_DIR=str(croot / "deepgemm"),
        PYTHONPATH=pypath,
        PATH=f"/usr/local/cuda/bin:{env.get('PATH', '')}",
    )
    return env
