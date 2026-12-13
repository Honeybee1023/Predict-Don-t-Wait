"""Zero-Retrain Induction-Cursor Pinning Prototype & SGLang Integration Analysis.

Hypothesis
----------
During multi-token copy, needle extraction, and verbatim code-file quoting
(MRCR, NIAH-MK, Terminal-Bench 2.1 file edits), once attention attends strongly
to a past position ``p*`` at step ``t-1``, step ``t`` almost always needs the
contiguous forward continuation ``p* + 1, p* + 2, ..., p* + W`` (the
"induction cursor") — even when the lightweight sparse indexer misses ``p* + 1``
because the payload token has weak key/query semantic overlap with the current
prefix.

Clean Mechanism (Exact ``K = 2048`` Budget, Zero Attention Kernel Changes)
--------------------------------------------------------------------------
1. **Seed Extraction (Two Modes)**:
   - **Mode A (``"attention_mass"``)**: Extract the top-``M`` interior
     (non-sink, non-local) positions from step ``t-1``'s dense/sparse
     ``softmax(qk)`` attention mass (averaged/summed across GQA heads). Useful
     for oracle diagnostics and offline ablations.
   - **Mode B (``"indexer_score"`` — Zero-Extra-Compute Production Mode)**:
     Extract the top-``M`` interior positions directly from step ``t-1``'s
     sparse-indexer scores (already materialized in ``_score_buf`` / registers
     during Top-K in ``sglang_qwen38_sparse.py``). Requires ZERO attention
     weight materialization!

2. **Forward Lookahead Expansion & Clamping**:
   Expand each seed ``p`` into ``[p + 1, ..., p + W]`` (or ``[p + 1, ...,
   p + W + (q_per_req - 1)]`` during EAGLE-3 ``q=4`` target verify), clamped
   strictly into the interior interval ``[SINK_TOKENS, seq_len - LOCAL_WINDOW)``
   and deduplicated while preserving priority order (seed rank, then offset).
   With ``M = 8, W = 8``, at most ``64`` interior tokens are pinned — just
   ``3.125%`` of ``K = 2048``!

3. **Budget-Exact Union into ``sel_idx: [B, K]``**:
   - ``"sentinel_boost"`` (default, CUDA-graph friendly): Boost floor tokens
     (sinks + local window) to ``FLOOR_SENTINEL = 1e30`` and valid interior
     cursor tokens to ``CURSOR_SENTINEL = 1e20`` before the existing Top-K.
     Preserves exact ``K`` budget, zero duplicates, 100% floor preservation,
     and ZERO extra KV reads.
   - ``"tail_replace"`` (post-Top-K alternative for fused streaming Top-K
     kernels): Replaces the lowest-scoring non-floor tail entries of
     ``base_sel_idx`` with any missing pinned cursor tokens.

Dual Backend
------------
Runs seamlessly on PyTorch (CPU or CUDA) when ``torch`` is installed, and falls
back cleanly to pure-Python stdlib when ``torch`` is absent so CPU unit tests
and dry-run harnesses work anywhere.
"""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass, field
import math
from typing import Any, Deque, Dict, Hashable, Iterable, List, Optional, Sequence, Tuple, Union

try:
    import torch
    from torch import Tensor

    HAS_TORCH = True
except ImportError:  # Pure-Python CPU fallback when torch is absent
    torch = None  # type: ignore[assignment]
    Tensor = Any  # type: ignore[misc,assignment]
    HAS_TORCH = False


# Canonical Qwen3.8-27B sparse-decode constants (aligned with sglang_qwen38_sparse.py)
DEFAULT_K_BUDGET: int = 2048
DEFAULT_SINK_TOKENS: int = 4
DEFAULT_LOCAL_WINDOW: int = 124
QWEN38_27B_FULL_ATTN_LAYERS: Tuple[int, ...] = tuple(range(3, 64, 4))  # 16 layers: 3,7,...,63

# Strictly ordered sentinels in float32:
#   FLOOR_SENTINEL (1e30) >> CURSOR_SENTINEL (1e20) >> finite indexer scores (<= 1e15)
FLOOR_SENTINEL: float = 1.0e30
CURSOR_SENTINEL: float = 1.0e20
SCORE_CLAMP_ABS: float = 1.0e15

VALID_SEED_MODES: Tuple[str, ...] = ("attention_mass", "indexer_score")
VALID_PIN_STRATEGIES: Tuple[str, ...] = ("sentinel_boost", "tail_replace")


@dataclass(frozen=True)
class InductionCursorConfig:
    """Configuration for zero-retrain induction-cursor pinning."""

    num_seeds: int = 8  # M in {0, 4, 8, 16}
    lookahead_window: int = 8  # W in {4, 8, 16}
    k_budget: int = DEFAULT_K_BUDGET
    sink_tokens: int = DEFAULT_SINK_TOKENS
    local_window: int = DEFAULT_LOCAL_WINDOW
    seed_mode: str = "indexer_score"  # "attention_mass" (Mode A) | "indexer_score" (Mode B)
    pin_strategy: str = "sentinel_boost"  # "sentinel_boost" | "tail_replace"
    max_pinned_tokens: Optional[int] = None  # Optional hard cap <= M * W
    min_seed_score: Optional[float] = None  # Optional threshold to filter weak noise seeds
    carry_prior_seeds: bool = False  # Optional temporal persistence across 1-step dips
    prior_seed_decay: float = 0.5
    history_len: int = 4
    expand_verify_lookahead: bool = True  # Extend W by (q_per_req - 1) on EAGLE-3 verify steps

    def __post_init__(self) -> None:
        if self.num_seeds < 0:
            raise ValueError(f"num_seeds must be >= 0, got {self.num_seeds}")
        if self.lookahead_window < 0:
            raise ValueError(f"lookahead_window must be >= 0, got {self.lookahead_window}")
        if self.k_budget <= 0:
            raise ValueError(f"k_budget must be > 0, got {self.k_budget}")
        if self.sink_tokens < 0 or self.local_window < 0:
            raise ValueError(
                f"sink_tokens ({self.sink_tokens}) and local_window ({self.local_window}) must be >= 0"
            )
        if self.seed_mode not in VALID_SEED_MODES:
            raise ValueError(f"seed_mode={self.seed_mode!r} not in {VALID_SEED_MODES}")
        if self.pin_strategy not in VALID_PIN_STRATEGIES:
            raise ValueError(f"pin_strategy={self.pin_strategy!r} not in {VALID_PIN_STRATEGIES}")
        if self.max_pinned_tokens is not None and self.max_pinned_tokens < 0:
            raise ValueError(f"max_pinned_tokens must be >= 0, got {self.max_pinned_tokens}")
        if not (0.0 <= self.prior_seed_decay <= 1.0):
            raise ValueError(f"prior_seed_decay must be in [0, 1], got {self.prior_seed_decay}")
        if self.history_len <= 0:
            raise ValueError(f"history_len must be > 0, got {self.history_len}")

    @property
    def effective_max_pins(self) -> int:
        return self.effective_max_pins_for_q(1)

    def effective_max_pins_for_q(self, q_per_req: int = 1) -> int:
        extra_q = max(0, int(q_per_req) - 1) if self.expand_verify_lookahead else 0
        raw = self.num_seeds * (self.lookahead_window + extra_q)
        if self.max_pinned_tokens is not None:
            return min(raw, self.max_pinned_tokens)
        return raw


@dataclass
class PinningResult:
    """Output of ``apply_induction_cursor_pinning`` with telemetry."""

    sel_idx: Any  # Tensor [B, K] / [B, G, K] / [K] or nested List[int]
    sel_scores: Any  # Original (unboosted) scores at sel_idx (same shape as sel_idx)
    pinned_positions: List[List[int]]  # Per-row deduplicated interior pinned positions applied
    num_pinned: List[int]  # Per-row count of applied pinned interior positions
    num_newly_rescued: List[int]  # Pinned positions that would have been MISSED by base Top-K
    k_effective: int
    pin_strategy: str


@dataclass(frozen=True)
class SGLangIntegrationFootprint:
    """Exact memory & latency footprint analysis for wiring Mode B into sglang_qwen38_sparse.py."""

    max_reqs_cap: int
    num_tracked_slots: int  # 8 (stride-2 pairs) or 16 (unshared full-attn layers)
    num_seeds_m: int
    lookahead_w: int
    k_budget: int
    batch_size: int
    g_local: int
    hbm_bw_tb_s: float
    seed_table_bytes: int
    meta_table_bytes: int
    total_state_bytes: int
    pinned_budget_tokens: int
    pinned_budget_fraction: float
    extra_kv_reads_bytes: int
    pre_topk_boost_hbm_bytes_per_layer: int
    post_topk_extract_hbm_bytes_per_layer: int
    projected_mem_us_per_layer: float
    projected_fused_us_per_layer: float
    projected_unfused_us_per_layer: float
    under_2us_budget: bool
    cuda_graph_compatible: bool
    attention_kernel_changes_required: bool
    wiring_points: Tuple[str, ...]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# ==============================================================================
# Internal Helpers: Interior Bounds, Softmax, Pure-Python / PyTorch Conversions
# ==============================================================================


def _is_torch_tensor(x: Any) -> bool:
    return HAS_TORCH and isinstance(x, torch.Tensor)


def compute_interior_bounds(
    seq_len: int,
    sink_tokens: int = DEFAULT_SINK_TOKENS,
    local_window: int = DEFAULT_LOCAL_WINDOW,
) -> Tuple[int, int]:
    """Return ``(sink_end, local_start)`` so interior tokens are ``[sink_end, local_start)``.

    Floor tokens are ``[0, sink_end) U [local_start, seq_len)``.
    """
    seq_len_i = max(0, int(seq_len))
    sink_end = min(max(0, int(sink_tokens)), seq_len_i)
    local_start = max(sink_end, seq_len_i - max(0, int(local_window)))
    return sink_end, local_start


def _softmax_py(logits: Sequence[float]) -> List[float]:
    if not logits:
        return []
    m = max(logits)
    if not math.isfinite(m):
        return [0.0] * len(logits)
    exps = [math.exp(v - m) if math.isfinite(v) else 0.0 for v in logits]
    s = sum(exps)
    if s <= 0.0:
        return [0.0] * len(logits)
    inv_s = 1.0 / s
    return [e * inv_s for e in exps]


def _clamp_finite_score(val: float) -> float:
    if math.isnan(val):
        return -SCORE_CLAMP_ABS
    if val > SCORE_CLAMP_ABS:
        return SCORE_CLAMP_ABS
    if val < -SCORE_CLAMP_ABS:
        return -SCORE_CLAMP_ABS
    return float(val)


def _normalize_seq_lens(
    seq_lens: Optional[Union[int, Sequence[int], Any]],
    batch_size: int,
    max_s: int,
) -> List[int]:
    if seq_lens is None:
        return [max_s] * batch_size
    if isinstance(seq_lens, int):
        v = max(0, min(int(seq_lens), max_s))
        return [v] * batch_size
    if _is_torch_tensor(seq_lens):
        vals = [int(x) for x in seq_lens.detach().cpu().reshape(-1).tolist()]
    else:
        vals = [int(x) for x in seq_lens]
    if len(vals) == 1 and batch_size > 1:
        vals = vals * batch_size
    if len(vals) != batch_size:
        raise ValueError(f"Expected {batch_size} seq_lens, got {len(vals)}")
    return [max(0, min(v, max_s)) for v in vals]


def _normalize_row_list_py(
    scores: Any,
) -> Tuple[List[List[float]], Tuple[int, ...]]:
    """Flatten 1D ``[S]``, 2D ``[B, S]``, or 3D ``[B, G, S]`` scores into ``(rows, lead_shape)``."""
    if _is_torch_tensor(scores):
        t = scores.detach().cpu().to(torch.float32)
        if t.ndim == 1:
            return [t.tolist()], ()
        if t.ndim == 2:
            return t.tolist(), (int(t.shape[0]),)
        if t.ndim == 3:
            b, g, s = int(t.shape[0]), int(t.shape[1]), int(t.shape[2])
            return t.reshape(b * g, s).tolist(), (b, g)
        raise ValueError(f"Expected 1D/2D/3D scores tensor, got shape {tuple(t.shape)}")

    if not isinstance(scores, (list, tuple)):
        raise TypeError(f"Unsupported scores type: {type(scores).__name__}")
    if len(scores) == 0:
        return [], (0,)
    first = scores[0]
    if isinstance(first, (int, float)):
        return [[float(x) for x in scores]], ()
    if isinstance(first, (list, tuple)):
        if len(first) == 0:
            return [[] for _ in scores], (len(scores),)
        inner = first[0]
        if isinstance(inner, (int, float)):
            return [[float(x) for x in row] for row in scores], (len(scores),)
        if isinstance(inner, (list, tuple)):
            b = len(scores)
            g = len(first)
            rows: List[List[float]] = []
            for req_rows in scores:
                if len(req_rows) != g:
                    raise ValueError("Inconsistent group dimension in 3D scores")
                for grp_row in req_rows:
                    rows.append([float(x) for x in grp_row])
            return rows, (b, g)
    raise TypeError("Unsupported nested structure for scores")


def _reshape_rows_py(rows: List[List[Any]], lead_shape: Tuple[int, ...]) -> Any:
    if lead_shape == ():
        return rows[0] if rows else []
    if len(lead_shape) == 1:
        return rows
    b, g = lead_shape
    out: List[List[List[Any]]] = []
    idx = 0
    for _ in range(b):
        grp_list: List[List[Any]] = []
        for _ in range(g):
            grp_list.append(rows[idx])
            idx += 1
        out.append(grp_list)
    return out


# ==============================================================================
# 1. Seed Extraction (Mode A: Attention-Mass | Mode B: Indexer-Score)
# ==============================================================================


def extract_cursor_seeds(
    values: Any,
    *,
    num_seeds: int = 8,
    seq_lens: Optional[Union[int, Sequence[int], Any]] = None,
    sink_tokens: int = DEFAULT_SINK_TOKENS,
    local_window: int = DEFAULT_LOCAL_WINDOW,
    mode: str = "indexer_score",
    from_logits: bool = False,
    head_reduce: str = "mean",
    min_score: Optional[float] = None,
) -> Tuple[List[List[int]], List[List[float]]]:
    """Extract top-``M`` interior (non-sink, non-local) cursor seeds from step ``t-1``.

    Supports BOTH:
    - **Mode A (``"attention_mass"``)**: ``values`` is attention probabilities
      (or raw ``qk`` logits when ``from_logits=True``) of shape ``[S]``,
      ``[B, S]``, or multi-head ``[B, H, S]`` (reduced across ``H`` via
      ``head_reduce in {"mean", "sum", "max"}``).
    - **Mode B (``"indexer_score"``)**: ``values`` is sparse-indexer scores of
      shape ``[S]``, ``[B, S]``, or ``[B, G, S]`` (flattened to ``B*G`` rows
      when 3D with ``mode="indexer_score"``).

    Returns
    -------
    ``(seeds_per_row, scores_per_row)`` where each entry is a list of length
    ``<= num_seeds`` ordered by descending strength, containing strictly unique
    positions in ``[sink_tokens, seq_len - local_window)``.
    """
    if mode not in VALID_SEED_MODES:
        raise ValueError(f"mode={mode!r} must be one of {VALID_SEED_MODES}")
    if num_seeds <= 0:
        # Determine batch count cleanly
        if _is_torch_tensor(values):
            if values.ndim == 1:
                n_rows = 1
            elif values.ndim == 2 or (values.ndim == 3 and mode == "attention_mass"):
                n_rows = int(values.shape[0])
            elif values.ndim == 3:
                n_rows = int(values.shape[0]) * int(values.shape[1])
            else:
                raise ValueError(f"Unsupported values ndim={values.ndim}")
        else:
            rows_tmp, lead = _normalize_row_list_py(values)
            if len(lead) == 2 and mode == "attention_mass":
                n_rows = lead[0]
            else:
                n_rows = len(rows_tmp)
        return ([[] for _ in range(n_rows)], [[] for _ in range(n_rows)])

    # Fast PyTorch path
    if _is_torch_tensor(values):
        t = values.detach().to(torch.float32)
        if mode == "attention_mass":
            if t.ndim == 1:
                t = t.unsqueeze(0)  # [1, S]
            elif t.ndim == 3:
                # [B, H, S]
                if from_logits:
                    t = torch.softmax(t, dim=-1)
                if head_reduce == "mean":
                    t = t.mean(dim=1)
                elif head_reduce == "sum":
                    t = t.sum(dim=1)
                elif head_reduce == "max":
                    t = t.max(dim=1).values
                else:
                    raise ValueError(f"Unsupported head_reduce={head_reduce!r}")
                from_logits = False
            elif t.ndim != 2:
                raise ValueError(f"Mode A expects 1D/2D/3D tensor, got shape {tuple(t.shape)}")
            if from_logits:
                t = torch.softmax(t, dim=-1)
        else:
            # Mode B: indexer_score
            if t.ndim == 1:
                t = t.unsqueeze(0)
            elif t.ndim == 3:
                t = t.reshape(-1, int(t.shape[-1]))
            elif t.ndim != 2:
                raise ValueError(f"Mode B expects 1D/2D/3D tensor, got shape {tuple(t.shape)}")

        b_rows, max_s = int(t.shape[0]), int(t.shape[1])
        lens = _normalize_seq_lens(seq_lens, b_rows, max_s)
        seeds_out: List[List[int]] = []
        scores_out: List[List[float]] = []
        for r in range(b_rows):
            slen = lens[r]
            sink_end, local_start = compute_interior_bounds(slen, sink_tokens, local_window)
            n_int = local_start - sink_end
            if n_int <= 0:
                seeds_out.append([])
                scores_out.append([])
                continue
            interior = t[r, sink_end:local_start]
            m_eff = min(num_seeds, n_int)
            top_v, top_i = torch.topk(interior, k=m_eff, largest=True, sorted=True)
            row_seeds: List[int] = []
            row_scores: List[float] = []
            for v_f, rel_idx in zip(top_v.cpu().tolist(), top_i.cpu().tolist()):
                if not math.isfinite(v_f):
                    continue
                if min_score is not None and v_f < min_score:
                    continue
                row_seeds.append(sink_end + int(rel_idx))
                row_scores.append(float(v_f))
            seeds_out.append(row_seeds)
            scores_out.append(row_scores)
        return seeds_out, scores_out

    # Pure-Python path
    rows, lead = _normalize_row_list_py(values)
    if mode == "attention_mass" and len(lead) == 2:
        # [B, H, S] -> reduce across H
        b, h = lead
        reduced_rows: List[List[float]] = []
        for bi in range(b):
            head_rows = rows[bi * h : (bi + 1) * h]
            if from_logits:
                head_rows = [_softmax_py(hr) for hr in head_rows]
            s_len = len(head_rows[0]) if head_rows else 0
            if head_reduce == "mean":
                inv_h = 1.0 / max(1, h)
                reduced_rows.append([sum(hr[j] for hr in head_rows) * inv_h for j in range(s_len)])
            elif head_reduce == "sum":
                reduced_rows.append([sum(hr[j] for hr in head_rows) for j in range(s_len)])
            elif head_reduce == "max":
                reduced_rows.append([max(hr[j] for hr in head_rows) for j in range(s_len)])
            else:
                raise ValueError(f"Unsupported head_reduce={head_reduce!r}")
        rows = reduced_rows
        from_logits = False
    elif mode == "attention_mass" and from_logits:
        rows = [_softmax_py(r) for r in rows]

    b_rows = len(rows)
    max_s = max((len(r) for r in rows), default=0)
    lens = _normalize_seq_lens(seq_lens, b_rows, max_s)

    seeds_out = []
    scores_out = []
    for r in range(b_rows):
        row = rows[r]
        slen = min(lens[r], len(row))
        sink_end, local_start = compute_interior_bounds(slen, sink_tokens, local_window)
        if local_start <= sink_end:
            seeds_out.append([])
            scores_out.append([])
            continue
        cands = [
            (row[pos], pos)
            for pos in range(sink_end, local_start)
            if math.isfinite(row[pos]) and (min_score is None or row[pos] >= min_score)
        ]
        # Sort descending by score, deterministic ascending tie-break by position
        cands.sort(key=lambda pair: (-pair[0], pair[1]))
        top_cands = cands[:num_seeds]
        seeds_out.append([pos for _, pos in top_cands])
        scores_out.append([float(val) for val, _ in top_cands])
    return seeds_out, scores_out


# ==============================================================================
# 2. Forward Lookahead Expansion & Clamping
# ==============================================================================


def expand_cursor_seeds(
    cursor_seeds: Sequence[int],
    *,
    seq_len: int,
    lookahead_window: int = 8,
    sink_tokens: int = DEFAULT_SINK_TOKENS,
    local_window: int = DEFAULT_LOCAL_WINDOW,
    q_per_req: int = 1,
    expand_verify_lookahead: bool = True,
    max_pinned_tokens: Optional[int] = None,
) -> List[int]:
    """Expand seed positions ``p`` into deduplicated ``[p + 1, ..., p + W_eff]``.

    Positions are strictly clamped/filtered into the interior range
    ``[SINK_TOKENS, seq_len - LOCAL_WINDOW)`` so pinned positions never collide
    with sink tokens, local window tokens, or out-of-range indices.

    Priority order: preserves seed ranking first, then forward offset ``1..W_eff``
    so if ``max_pinned_tokens`` truncates the set, the strongest seeds' nearest
    continuations are always kept.
    """
    if lookahead_window <= 0 or not cursor_seeds:
        return []
    sink_end, local_start = compute_interior_bounds(seq_len, sink_tokens, local_window)
    if local_start <= sink_end:
        return []

    extra_q = max(0, int(q_per_req) - 1) if expand_verify_lookahead else 0
    w_eff = int(lookahead_window) + extra_q
    cap = max_pinned_tokens if max_pinned_tokens is not None else len(cursor_seeds) * w_eff
    if cap <= 0:
        return []

    seen = set()
    pinned: List[int] = []
    # Interleave by offset or seed-first? Seed-first guarantees top-1 seed gets its
    # full lookahead span; offset-first guarantees every top-M seed gets p+1 before
    # lower seeds get p+W. Offset-major (1..W_eff across seeds 0..M-1) is strictly
    # better when multiple parallel needles/cursors are active under tight caps!
    for delta in range(1, w_eff + 1):
        for seed in cursor_seeds:
            p = int(seed) + delta
            if p < sink_end or p >= local_start:
                continue
            if p in seen:
                continue
            seen.add(p)
            pinned.append(p)
            if len(pinned) >= cap:
                return pinned
    return pinned


# ==============================================================================
# 3. Core Pinning Fusion: ``apply_induction_cursor_pinning(...)``
# ==============================================================================


def _normalize_seeds_for_rows(
    cursor_seeds: Optional[Any],
    n_rows: int,
    lead_shape: Tuple[int, ...],
) -> List[List[int]]:
    """Normalize ``cursor_seeds`` to a list of ``n_rows`` integer lists."""
    if cursor_seeds is None:
        return [[] for _ in range(n_rows)]
    if _is_torch_tensor(cursor_seeds):
        t = cursor_seeds.detach().cpu().to(torch.int64)
        if t.ndim == 1:
            if n_rows == 1:
                return [[int(x) for x in t.tolist() if int(x) >= 0]]
            raise ValueError(f"1D cursor_seeds incompatible with n_rows={n_rows}")
        if t.ndim == 2:
            raw_rows = [[int(x) for x in row if int(x) >= 0] for row in t.tolist()]
        elif t.ndim == 3:
            b, g, m = int(t.shape[0]), int(t.shape[1]), int(t.shape[2])
            raw_rows = [[int(x) for x in row if int(x) >= 0] for row in t.reshape(b * g, m).tolist()]
        else:
            raise ValueError(f"Unsupported cursor_seeds ndim={t.ndim}")
    else:
        if len(cursor_seeds) == 0:
            return [[] for _ in range(n_rows)]
        first = cursor_seeds[0]
        if isinstance(first, int):
            if n_rows == 1:
                raw_rows = [[int(x) for x in cursor_seeds if int(x) >= 0]]
            else:
                raise ValueError(f"1D cursor_seeds incompatible with n_rows={n_rows}")
        elif isinstance(first, (list, tuple)):
            if len(first) > 0 and isinstance(first[0], (list, tuple)):
                raw_rows = []
                for req_g in cursor_seeds:
                    for grp in req_g:
                        raw_rows.append([int(x) for x in grp if int(x) >= 0])
            else:
                raw_rows = [[int(x) for x in row if int(x) >= 0] for row in cursor_seeds]
        else:
            raise TypeError(f"Unsupported cursor_seeds element type: {type(first).__name__}")

    # Broadcast per-request seeds across GQA groups if scores are [B, G, S] and seeds are [B, M]
    if len(lead_shape) == 2 and len(raw_rows) == lead_shape[0]:
        b, g = lead_shape
        expanded: List[List[int]] = []
        for bi in range(b):
            for _ in range(g):
                expanded.append(list(raw_rows[bi]))
        return expanded
    if len(raw_rows) != n_rows:
        raise ValueError(f"Expected {n_rows} seed rows (lead_shape={lead_shape}), got {len(raw_rows)}")
    return raw_rows


def _apply_pinning_single_row_py(
    row_scores: Sequence[float],
    seq_len: int,
    pinned_cands: Sequence[int],
    *,
    k_budget: int,
    sink_tokens: int,
    local_window: int,
    pin_strategy: str,
    pad_value: int,
    pad_to_k: bool,
) -> Tuple[List[int], List[float], List[int], int]:
    """Pure-Python exact budget-preserving selection for a single sequence row."""
    slen = min(int(seq_len), len(row_scores))
    k_eff = min(int(k_budget), slen)
    out_k = int(k_budget) if pad_to_k else k_eff
    if k_eff <= 0:
        return ([pad_value] * out_k, [float("-inf")] * out_k, [], 0)

    sink_end, local_start = compute_interior_bounds(slen, sink_tokens, local_window)
    floor_sinks = list(range(0, sink_end))
    floor_local = list(range(local_start, slen))
    n_floor = len(floor_sinks) + len(floor_local)
    interior_budget = max(0, k_eff - n_floor)

    # Filter & cap pinned candidates to strictly interior and <= interior_budget
    applied_pins: List[int] = []
    seen_pin = set()
    for p in pinned_cands:
        if len(applied_pins) >= interior_budget:
            break
        if sink_end <= p < local_start and p not in seen_pin:
            seen_pin.add(p)
            applied_pins.append(p)

    # Compute base (no-cursor) Top-K interior selection for rescue telemetry & tail_replace
    # Handle extreme edge case where k_eff < n_floor: preserve sinks + newest local tokens
    if k_eff <= n_floor:
        if k_eff <= len(floor_sinks):
            chosen = floor_sinks[:k_eff]
        else:
            rem = k_eff - len(floor_sinks)
            chosen = floor_sinks + floor_local[-rem:]
        chosen_scores = [float(row_scores[i]) for i in chosen]
        if pad_to_k and len(chosen) < out_k:
            chosen.extend([pad_value] * (out_k - len(chosen)))
            chosen_scores.extend([float("-inf")] * (out_k - len(chosen_scores)))
        return chosen, chosen_scores, [], 0

    if pin_strategy == "sentinel_boost":
        # Score-boosted Top-K: floor = 1e30, pinned = 1e20, interior = clamped score
        pin_rank = {p: idx for idx, p in enumerate(applied_pins)}
        boosted: List[Tuple[float, int]] = []
        base_int_scored: List[Tuple[float, int]] = []
        for pos in range(slen):
            raw_s = _clamp_finite_score(float(row_scores[pos]))
            if pos < sink_end or pos >= local_start:
                boosted.append((FLOOR_SENTINEL, pos))
            elif pos in pin_rank:
                # Subtle rank tie-break keeps priority deterministic if ever tied
                boosted.append((CURSOR_SENTINEL - pin_rank[pos] * 1.0e12, pos))
                base_int_scored.append((raw_s, pos))
            else:
                boosted.append((raw_s, pos))
                base_int_scored.append((raw_s, pos))

        boosted.sort(key=lambda pair: (-pair[0], pair[1]))
        chosen = [pos for _, pos in boosted[:k_eff]]

        base_int_scored.sort(key=lambda pair: (-pair[0], pair[1]))
        base_interior_set = {pos for _, pos in base_int_scored[:interior_budget]}
        rescued = sum(1 for p in applied_pins if p not in base_interior_set)
    elif pin_strategy == "tail_replace":
        # Base Top-K first, then replace lowest-scoring non-floor tail slots
        interior_scored = [
            (_clamp_finite_score(float(row_scores[pos])), pos)
            for pos in range(sink_end, local_start)
        ]
        interior_scored.sort(key=lambda pair: (-pair[0], pair[1]))
        base_int = [pos for _, pos in interior_scored[:interior_budget]]
        base_int_set = set(base_int)
        missing_pins = [p for p in applied_pins if p not in base_int_set]
        rescued = len(missing_pins)
        if missing_pins:
            # Replace lowest-scoring non-pinned tail entries of base_int
            pin_set = set(applied_pins)
            kept: List[int] = []
            # Walk from best to worst; drop from the tail among non-pinned entries
            replaceable_slots = [i for i, pos in enumerate(base_int) if pos not in pin_set]
            drop_slots = set(replaceable_slots[-len(missing_pins) :])
            for i, pos in enumerate(base_int):
                if i not in drop_slots:
                    kept.append(pos)
            kept.extend(missing_pins)
            final_int = kept
        else:
            final_int = base_int
        chosen = floor_sinks + floor_local + final_int
    else:
        raise ValueError(f"Unknown pin_strategy={pin_strategy!r}")

    chosen_scores = [float(row_scores[i]) for i in chosen]
    if pad_to_k and len(chosen) < out_k:
        chosen.extend([pad_value] * (out_k - len(chosen)))
        chosen_scores.extend([float("-inf")] * (out_k - len(chosen_scores)))
    return chosen, chosen_scores, applied_pins, rescued


def apply_induction_cursor_pinning(
    indexer_scores: Any,
    cursor_seeds: Optional[Any],
    *,
    k_budget: int = DEFAULT_K_BUDGET,
    lookahead_window: int = 8,
    sink_tokens: int = DEFAULT_SINK_TOKENS,
    local_window: int = DEFAULT_LOCAL_WINDOW,
    seq_lens: Optional[Union[int, Sequence[int], Any]] = None,
    q_per_req: int = 1,
    expand_verify_lookahead: bool = True,
    max_pinned_tokens: Optional[int] = None,
    pin_strategy: str = "sentinel_boost",
    base_sel_idx: Optional[Any] = None,
    pad_value: int = -1,
    pad_to_k: bool = True,
) -> PinningResult:
    """Fuse induction-cursor lookahead tokens into ``K``-budget sparse selection.

    100% compatible with the ``sel_idx: [B, K]`` (and ``[B, G, K]`` / ``[K]``)
    sparse token-selection interface.

    Parameters
    ----------
    indexer_scores:
        Current-step sparse indexer scores of shape ``[B, S]`` (canonical),
        ``[B, G, S]`` (group-aware), or ``[S]`` (single sequence). May be a
        ``torch.Tensor`` or nested Python list.
    cursor_seeds:
        Previous step's top-``M`` seed positions (``[B, M]``, ``[B, G, M]``,
        ``[M]``, or ``None`` for baseline ``M=0``). Negative entries (``-1``)
        are treated as padding and ignored.
    k_budget:
        Target sparse token budget ``K`` (default ``2048``).
    lookahead_window:
        Forward expansion width ``W`` (default ``8`` -> ``[p+1 .. p+8]``).
    sink_tokens, local_window:
        Always-selected floor regions ``[0, sink_tokens)`` and
        ``[seq_len - local_window, seq_len)``.
    seq_lens:
        Optional per-request valid sequence lengths (for padded batches).
    q_per_req:
        Query tokens per request (``1`` for decode, ``4`` for EAGLE-3 verify).
    pin_strategy:
        - ``"sentinel_boost"`` (default): Boost floor tokens to ``1e30`` and
          valid interior cursor tokens to ``1e20`` before Top-K.
        - ``"tail_replace"``: Replace lowest-scoring non-floor tail slots of
          ``base_sel_idx`` (or base Top-K if not supplied) with missing pinned
          cursor tokens.
    base_sel_idx:
        Optional precomputed ``[B, K]`` base Top-K indices (used only when
        ``pin_strategy == "tail_replace"``).

    Returns
    -------
    ``PinningResult`` containing ``sel_idx`` (same container/device type as
    ``indexer_scores``), unboosted ``sel_scores``, per-row applied pinned
    positions, and rescue counts.
    """
    if pin_strategy not in VALID_PIN_STRATEGIES:
        raise ValueError(f"pin_strategy={pin_strategy!r} must be one of {VALID_PIN_STRATEGIES}")
    if k_budget <= 0:
        raise ValueError(f"k_budget must be > 0, got {k_budget}")

    # ------------------------------------------------------------------
    # PyTorch Reference Path (CPU or CUDA)
    # ------------------------------------------------------------------
    if _is_torch_tensor(indexer_scores):
        dev = indexer_scores.device
        orig_ndim = indexer_scores.ndim
        if orig_ndim == 1:
            scores_2d = indexer_scores.unsqueeze(0)
            lead_shape: Tuple[int, ...] = ()
        elif orig_ndim == 2:
            scores_2d = indexer_scores
            lead_shape = (int(indexer_scores.shape[0]),)
        elif orig_ndim == 3:
            b, g, s = (
                int(indexer_scores.shape[0]),
                int(indexer_scores.shape[1]),
                int(indexer_scores.shape[2]),
            )
            scores_2d = indexer_scores.reshape(b * g, s)
            lead_shape = (b, g)
        else:
            raise ValueError(f"Expected 1D/2D/3D indexer_scores, got shape {tuple(indexer_scores.shape)}")

        n_rows, max_s = int(scores_2d.shape[0]), int(scores_2d.shape[1])
        # Expand seq_lens across G if 3D
        if len(lead_shape) == 2 and seq_lens is not None and not isinstance(seq_lens, int):
            req_lens = _normalize_seq_lens(seq_lens, lead_shape[0], max_s)
            row_lens = [req_lens[bi] for bi in range(lead_shape[0]) for _ in range(lead_shape[1])]
        else:
            row_lens = _normalize_seq_lens(seq_lens, n_rows, max_s)

        seed_rows = _normalize_seeds_for_rows(cursor_seeds, n_rows, lead_shape)

        # Effective output K across batch
        max_valid_k = min(k_budget, max(row_lens) if row_lens else 0)
        out_k = k_budget if pad_to_k else max_valid_k

        # Upcast scores to float32 and clamp finite interior scores
        scores_f32 = scores_2d.to(torch.float32)
        clamped_f32 = torch.nan_to_num(
            scores_f32, nan=-SCORE_CLAMP_ABS, posinf=SCORE_CLAMP_ABS, neginf=-SCORE_CLAMP_ABS
        ).clamp(-SCORE_CLAMP_ABS, SCORE_CLAMP_ABS)

        pos_arange = torch.arange(max_s, device=dev, dtype=torch.int64)
        sel_idx_out = torch.full((n_rows, out_k), pad_value, dtype=torch.int64, device=dev)
        sel_scores_out = torch.full((n_rows, out_k), float("-inf"), dtype=torch.float32, device=dev)

        pinned_per_row: List[List[int]] = []
        num_pinned_per_row: List[int] = []
        rescued_per_row: List[int] = []

        # Base selection buffer if provided for tail_replace
        base_2d: Optional[Tensor] = None
        if base_sel_idx is not None:
            b_t = base_sel_idx.to(device=dev, dtype=torch.int64)
            base_2d = b_t.unsqueeze(0) if orig_ndim == 1 else b_t.reshape(n_rows, -1)

        for r in range(n_rows):
            slen = row_lens[r]
            k_eff = min(k_budget, slen)
            if k_eff <= 0:
                pinned_per_row.append([])
                num_pinned_per_row.append(0)
                rescued_per_row.append(0)
                continue

            sink_end, local_start = compute_interior_bounds(slen, sink_tokens, local_window)
            n_floor = sink_end + (slen - local_start)
            interior_budget = max(0, k_eff - n_floor)

            cands = expand_cursor_seeds(
                seed_rows[r],
                seq_len=slen,
                lookahead_window=lookahead_window,
                sink_tokens=sink_tokens,
                local_window=local_window,
                q_per_req=q_per_req,
                expand_verify_lookahead=expand_verify_lookahead,
                max_pinned_tokens=max_pinned_tokens,
            )
            applied = cands[:interior_budget]
            pinned_per_row.append(applied)
            num_pinned_per_row.append(len(applied))

            # Construct base floor-boosted scores on valid [0, slen)
            row_valid = clamped_f32[r, :slen].clone()
            p_valid = pos_arange[:slen]
            is_sink = p_valid < sink_end
            is_local = p_valid >= local_start
            # Priority ordering for pathological k_eff < n_floor: sinks > newer local > older local
            if k_eff < n_floor:
                floor_vals = torch.where(
                    is_sink,
                    torch.full_like(row_valid, FLOOR_SENTINEL + 1.0e24),
                    FLOOR_SENTINEL + p_valid.to(torch.float32) * 1.0e18,
                )
                row_base = torch.where(is_sink | is_local, floor_vals, row_valid)
            else:
                row_base = torch.where(
                    is_sink | is_local,
                    torch.full_like(row_valid, FLOOR_SENTINEL),
                    row_valid,
                )

            if base_2d is not None and pin_strategy == "tail_replace":
                base_idx_row = base_2d[r]
                base_idx_row = base_idx_row[(base_idx_row >= 0) & (base_idx_row < slen)][:k_eff]
            else:
                _, base_idx_row = torch.topk(row_base, k=k_eff, largest=True, sorted=True)

            base_set = set(base_idx_row.cpu().tolist())
            rescued = sum(1 for p in applied if p not in base_set)
            rescued_per_row.append(rescued)

            if pin_strategy == "sentinel_boost":
                row_boosted = row_base.clone()
                if applied:
                    pin_t = torch.tensor(applied, dtype=torch.int64, device=dev)
                    # Descending tiny offset preserves priority order cleanly
                    pin_vals = CURSOR_SENTINEL - torch.arange(
                        len(applied), dtype=torch.float32, device=dev
                    ) * 1.0e12
                    row_boosted[pin_t] = pin_vals
                _, chosen = torch.topk(row_boosted, k=k_eff, largest=True, sorted=True)
            else:
                # tail_replace: replace lowest-scoring non-floor, non-pinned tail slots
                missing = [p for p in applied if p not in base_set]
                if missing:
                    base_list = base_idx_row.cpu().tolist()
                    pin_set = set(applied)
                    # Sort base_list interior non-pinned entries by ascending score to find tail
                    replaceable = [
                        (float(clamped_f32[r, pos].item()), slot_i)
                        for slot_i, pos in enumerate(base_list)
                        if (sink_end <= pos < local_start) and (pos not in pin_set)
                    ]
                    replaceable.sort(key=lambda pair: (pair[0], -pair[1]))
                    drop_slots = {slot_i for _, slot_i in replaceable[: len(missing)]}
                    final_list = [pos for slot_i, pos in enumerate(base_list) if slot_i not in drop_slots]
                    final_list.extend(missing[: len(drop_slots)])
                    chosen = torch.tensor(final_list, dtype=torch.int64, device=dev)
                else:
                    chosen = base_idx_row

            sel_idx_out[r, :k_eff] = chosen
            sel_scores_out[r, :k_eff] = scores_f32[r, chosen]

        if orig_ndim == 1:
            final_idx: Any = sel_idx_out.squeeze(0)
            final_sc: Any = sel_scores_out.squeeze(0)
        elif orig_ndim == 2:
            final_idx = sel_idx_out
            final_sc = sel_scores_out
        else:
            final_idx = sel_idx_out.reshape(lead_shape[0], lead_shape[1], out_k)
            final_sc = sel_scores_out.reshape(lead_shape[0], lead_shape[1], out_k)

        return PinningResult(
            sel_idx=final_idx,
            sel_scores=final_sc,
            pinned_positions=pinned_per_row,
            num_pinned=num_pinned_per_row,
            num_newly_rescued=rescued_per_row,
            k_effective=out_k,
            pin_strategy=pin_strategy,
        )

    # ------------------------------------------------------------------
    # Pure-Python Reference Path (Zero Torch/NumPy Dependency)
    # ------------------------------------------------------------------
    rows, lead_shape = _normalize_row_list_py(indexer_scores)
    n_rows = len(rows)
    max_s = max((len(r) for r in rows), default=0)
    if len(lead_shape) == 2 and seq_lens is not None and not isinstance(seq_lens, int):
        req_lens = _normalize_seq_lens(seq_lens, lead_shape[0], max_s)
        row_lens = [req_lens[bi] for bi in range(lead_shape[0]) for _ in range(lead_shape[1])]
    else:
        row_lens = _normalize_seq_lens(seq_lens, n_rows, max_s)

    seed_rows = _normalize_seeds_for_rows(cursor_seeds, n_rows, lead_shape)
    out_idx_rows: List[List[int]] = []
    out_sc_rows: List[List[float]] = []
    pinned_per_row = []
    num_pinned_per_row = []
    rescued_per_row = []

    for r in range(n_rows):
        slen = min(row_lens[r], len(rows[r]))
        cands = expand_cursor_seeds(
            seed_rows[r],
            seq_len=slen,
            lookahead_window=lookahead_window,
            sink_tokens=sink_tokens,
            local_window=local_window,
            q_per_req=q_per_req,
            expand_verify_lookahead=expand_verify_lookahead,
            max_pinned_tokens=max_pinned_tokens,
        )
        chosen, chosen_sc, applied, rescued = _apply_pinning_single_row_py(
            rows[r],
            slen,
            cands,
            k_budget=k_budget,
            sink_tokens=sink_tokens,
            local_window=local_window,
            pin_strategy=pin_strategy,
            pad_value=pad_value,
            pad_to_k=pad_to_k,
        )
        out_idx_rows.append(chosen)
        out_sc_rows.append(chosen_sc)
        pinned_per_row.append(applied)
        num_pinned_per_row.append(len(applied))
        rescued_per_row.append(rescued)

    k_eff_out = len(out_idx_rows[0]) if out_idx_rows else 0
    return PinningResult(
        sel_idx=_reshape_rows_py(out_idx_rows, lead_shape),
        sel_scores=_reshape_rows_py(out_sc_rows, lead_shape),
        pinned_positions=pinned_per_row,
        num_pinned=num_pinned_per_row,
        num_newly_rescued=rescued_per_row,
        k_effective=k_eff_out,
        pin_strategy=pin_strategy,
    )


# ==============================================================================
# 4. Stateful Per-Request Ring Tracker (q=1 Decode & EAGLE-3 q=4 Verify)
# ==============================================================================


@dataclass
class _RequestCursorSlot:
    req_id: Hashable
    # Per-layer (or layer-pair) seeds and strengths
    seeds_by_layer: Dict[int, List[int]] = field(default_factory=dict)
    scores_by_layer: Dict[int, List[float]] = field(default_factory=dict)
    history_by_layer: Dict[int, Deque[Tuple[int, ...]]] = field(default_factory=dict)
    step_count: int = 0
    total_accepted_tokens: int = 0
    last_seq_len: int = 0
    last_touch_tick: int = 0


class InductionCursorTracker:
    """Stateful per-request ring tracker for batched decode & EAGLE-3 verify.

    Supports:
    - Batched decode (``B`` concurrent requests, heterogeneous ``seq_lens``).
    - Standard ``q=1`` decode steps AND EAGLE-3 ``q=4`` speculative verify
      steps with variable ``accept_len in {1, 2, 3, 4}``.
    - Both Mode A (``"attention_mass"``) and Mode B (``"indexer_score"``).
    - Per-layer or shared-pair cursor tracking (indexed by ``layer_idx``).
    - Fixed-capacity ring eviction (LRU) + explicit ``reset_requests`` /
      ``evict_requests`` when requests finish or recycle SGLang pool slots.
    """

    def __init__(
        self,
        config: Optional[InductionCursorConfig] = None,
        *,
        max_requests: int = 512,
    ) -> None:
        if max_requests <= 0:
            raise ValueError(f"max_requests must be > 0, got {max_requests}")
        self.config = config or InductionCursorConfig()
        self.max_requests = int(max_requests)
        self._slots: Dict[Hashable, _RequestCursorSlot] = {}
        self._tick: int = 0

        # Telemetry counters
        self.total_updates: int = 0
        self.total_advances: int = 0
        self.total_evictions: int = 0
        self.total_pin_queries: int = 0
        self.total_pinned_tokens_emitted: int = 0

    def __len__(self) -> int:
        return len(self._slots)

    def __contains__(self, req_id: Hashable) -> bool:
        return req_id in self._slots

    def _get_or_alloc_slot(self, req_id: Hashable) -> _RequestCursorSlot:
        self._tick += 1
        slot = self._slots.get(req_id)
        if slot is not None:
            slot.last_touch_tick = self._tick
            return slot
        if len(self._slots) >= self.max_requests:
            # LRU ring eviction of oldest untouched request slot
            victim_id = min(self._slots.items(), key=lambda kv: kv[1].last_touch_tick)[0]
            del self._slots[victim_id]
            self.total_evictions += 1
        slot = _RequestCursorSlot(req_id=req_id, last_touch_tick=self._tick)
        self._slots[req_id] = slot
        return slot

    def reset_requests(self, req_ids: Iterable[Hashable]) -> int:
        """Clear cursor state for given requests (e.g. reused SGLang slot). Returns count cleared."""
        cleared = 0
        for rid in req_ids:
            if rid in self._slots:
                del self._slots[rid]
                cleared += 1
        return cleared

    def evict_requests(self, req_ids: Iterable[Hashable]) -> int:
        """Evict finished requests from the tracker. Returns count evicted."""
        evicted = self.reset_requests(req_ids)
        self.total_evictions += evicted
        return evicted

    def clear(self) -> None:
        """Clear all tracked requests."""
        self._slots.clear()

    def get_seeds(
        self,
        req_ids: Sequence[Hashable],
        *,
        layer_idx: int = 0,
    ) -> List[List[int]]:
        """Return current active cursor seeds ``[B, <=M]`` for ``req_ids`` at ``layer_idx``."""
        out: List[List[int]] = []
        for rid in req_ids:
            slot = self._slots.get(rid)
            if slot is None:
                out.append([])
            else:
                out.append(list(slot.seeds_by_layer.get(layer_idx, [])))
        return out

    def get_history(self, req_id: Hashable, *, layer_idx: int = 0) -> List[Tuple[int, ...]]:
        """Return ring history of past seed tuples for ``req_id`` at ``layer_idx``."""
        slot = self._slots.get(req_id)
        if slot is None or layer_idx not in slot.history_by_layer:
            return []
        return list(slot.history_by_layer[layer_idx])

    def get_pinned_positions(
        self,
        req_ids: Sequence[Hashable],
        seq_lens: Union[int, Sequence[int]],
        *,
        layer_idx: int = 0,
        q_per_req: int = 1,
    ) -> List[List[int]]:
        """Expand active seeds for ``req_ids`` into deduplicated interior pinned positions."""
        b = len(req_ids)
        lens = [int(seq_lens)] * b if isinstance(seq_lens, int) else [int(x) for x in seq_lens]
        if len(lens) != b:
            raise ValueError(f"Expected {b} seq_lens, got {len(lens)}")
        pinned_batch: List[List[int]] = []
        for rid, slen in zip(req_ids, lens):
            slot = self._slots.get(rid)
            seeds = slot.seeds_by_layer.get(layer_idx, []) if slot is not None else []
            pinned = expand_cursor_seeds(
                seeds,
                seq_len=slen,
                lookahead_window=self.config.lookahead_window,
                sink_tokens=self.config.sink_tokens,
                local_window=self.config.local_window,
                q_per_req=q_per_req,
                expand_verify_lookahead=self.config.expand_verify_lookahead,
                max_pinned_tokens=self.config.effective_max_pins_for_q(q_per_req),
            )
            pinned_batch.append(pinned)
            self.total_pin_queries += 1
            self.total_pinned_tokens_emitted += len(pinned)
        return pinned_batch

    def apply_to_step(
        self,
        req_ids: Sequence[Hashable],
        indexer_scores: Any,
        *,
        seq_lens: Optional[Union[int, Sequence[int], Any]] = None,
        layer_idx: int = 0,
        q_per_req: int = 1,
        base_sel_idx: Optional[Any] = None,
        pad_to_k: bool = True,
    ) -> PinningResult:
        """Apply current tracked cursor seeds to this step's ``indexer_scores``."""
        seeds = self.get_seeds(req_ids, layer_idx=layer_idx)
        return apply_induction_cursor_pinning(
            indexer_scores,
            seeds,
            k_budget=self.config.k_budget,
            lookahead_window=self.config.lookahead_window,
            sink_tokens=self.config.sink_tokens,
            local_window=self.config.local_window,
            seq_lens=seq_lens,
            q_per_req=q_per_req,
            expand_verify_lookahead=self.config.expand_verify_lookahead,
            max_pinned_tokens=self.config.effective_max_pins_for_q(q_per_req),
            pin_strategy=self.config.pin_strategy,
            base_sel_idx=base_sel_idx,
            pad_to_k=pad_to_k,
        )

    def advance_cursors(
        self,
        req_ids: Sequence[Hashable],
        accept_lens: Union[int, Sequence[int]],
        *,
        seq_lens: Optional[Union[int, Sequence[int]]] = None,
        layer_idx: Optional[int] = None,
    ) -> None:
        """Advance stored cursor seeds forward by ``accept_len`` (1..4 for EAGLE-3 verify).

        Shifts every stored seed ``p -> p + accept_len`` and drops any seed that
        has drifted into the local window ``>= seq_len - local_window``.
        If ``layer_idx`` is ``None``, advances all tracked layers for each request.
        """
        b = len(req_ids)
        acc_list = [int(accept_lens)] * b if isinstance(accept_lens, int) else [int(x) for x in accept_lens]
        if len(acc_list) != b:
            raise ValueError(f"Expected {b} accept_lens, got {len(acc_list)}")
        if seq_lens is None:
            len_list: List[Optional[int]] = [None] * b
        elif isinstance(seq_lens, int):
            len_list = [int(seq_lens)] * b
        else:
            len_list = [int(x) for x in seq_lens]
            if len(len_list) != b:
                raise ValueError(f"Expected {b} seq_lens, got {len(len_list)}")

        for rid, acc, slen_opt in zip(req_ids, acc_list, len_list):
            if acc < 0:
                raise ValueError(f"accept_len must be >= 0, got {acc}")
            slot = self._slots.get(rid)
            if slot is None:
                continue
            self._tick += 1
            slot.last_touch_tick = self._tick
            slot.total_accepted_tokens += acc
            if slen_opt is not None:
                slot.last_seq_len = slen_opt
            eff_slen = slot.last_seq_len

            target_layers = [layer_idx] if layer_idx is not None else list(slot.seeds_by_layer.keys())
            for lid in target_layers:
                old_seeds = slot.seeds_by_layer.get(lid, [])
                old_scores = slot.scores_by_layer.get(lid, [1.0] * len(old_seeds))
                sink_end, local_start = (
                    compute_interior_bounds(eff_slen, self.config.sink_tokens, self.config.local_window)
                    if eff_slen > 0
                    else (self.config.sink_tokens, 10**12)
                )
                new_seeds: List[int] = []
                new_scores: List[float] = []
                seen = set()
                for p, sc in zip(old_seeds, old_scores):
                    np = p + acc
                    if sink_end <= np < local_start and np not in seen:
                        seen.add(np)
                        new_seeds.append(np)
                        new_scores.append(sc)
                slot.seeds_by_layer[lid] = new_seeds
                slot.scores_by_layer[lid] = new_scores
                hist = slot.history_by_layer.setdefault(lid, deque(maxlen=self.config.history_len))
                hist.append(tuple(new_seeds))
            self.total_advances += 1

    def update(
        self,
        req_ids: Sequence[Hashable],
        values: Any,
        *,
        seq_lens: Union[int, Sequence[int]],
        layer_idx: int = 0,
        accept_lens: Union[int, Sequence[int]] = 1,
        mode: Optional[str] = None,
        from_logits: bool = False,
        head_reduce: str = "mean",
        per_query_verify: bool = False,
        pooled_verify: bool = False,
    ) -> List[List[int]]:
        """Observe step ``t-1`` scores/attention and update per-request cursor seeds.

        Handles all three decode/verify shapes cleanly:
        1. Standard ``q=1`` decode: ``values`` is ``[B, S]`` (or ``[B, H, S]``
           for Mode A), ``accept_lens=1``.
        2. EAGLE-3 ``q=4`` per-query verify (``per_query_verify=True``):
           ``values`` is ``[B, Q, S]`` (or ``[B, Q, H, S]`` for Mode A). For
           each request ``b``, selects query slot ``j = accept_len[b] - 1``
           (the last accepted token that directly predicts step ``t``!).
        3. EAGLE-3 ``q=4`` pooled verify (``pooled_verify=True``, matching
           SGLang's W7 register-pooled score buffer): ``values`` is ``[B, S]``.
           Extracts seeds from the pooled scores and shifts them forward by
           ``accept_len[b] - 1`` so the next step's ``[p+1 .. p+W]`` starts
           immediately after the accepted burst!
        """
        eff_mode = mode or self.config.seed_mode
        if eff_mode not in VALID_SEED_MODES:
            raise ValueError(f"mode={eff_mode!r} not in {VALID_SEED_MODES}")

        b = len(req_ids)
        lens = [int(seq_lens)] * b if isinstance(seq_lens, int) else [int(x) for x in seq_lens]
        acc_list = [int(accept_lens)] * b if isinstance(accept_lens, int) else [int(x) for x in accept_lens]
        if len(lens) != b:
            raise ValueError(f"Expected {b} seq_lens, got {len(lens)}")
        if len(acc_list) != b:
            raise ValueError(f"Expected {b} accept_lens, got {len(acc_list)}")
        for a in acc_list:
            if a <= 0:
                raise ValueError(f"accept_len must be >= 1 during update, got {a}")

        # Slice last accepted query slot when per_query_verify=True
        eff_values = values
        eff_lens = list(lens)
        if per_query_verify:
            if _is_torch_tensor(values):
                q_dim = int(values.shape[1])
                rows_sel = []
                for bi in range(b):
                    q_idx = min(acc_list[bi] - 1, q_dim - 1)
                    rows_sel.append(values[bi, q_idx])
                eff_values = torch.stack(rows_sel, dim=0)
            else:
                rows_sel_py = []
                for bi in range(b):
                    q_rows = values[bi]
                    q_idx = min(acc_list[bi] - 1, len(q_rows) - 1)
                    rows_sel_py.append(q_rows[q_idx])
                eff_values = rows_sel_py

        fresh_seeds, fresh_scores = extract_cursor_seeds(
            eff_values,
            num_seeds=self.config.num_seeds,
            seq_lens=eff_lens,
            sink_tokens=self.config.sink_tokens,
            local_window=self.config.local_window,
            mode=eff_mode,
            from_logits=from_logits,
            head_reduce=head_reduce,
            min_score=self.config.min_seed_score,
        )

        updated_batch: List[List[int]] = []
        for bi, rid in enumerate(req_ids):
            slot = self._get_or_alloc_slot(rid)
            acc = acc_list[bi]
            slen = eff_lens[bi]
            sink_end, local_start = compute_interior_bounds(
                slen, self.config.sink_tokens, self.config.local_window
            )

            # Pooled verify scores anchor near the start of the verify block, so
            # advance extracted seeds by (accept_len - 1) to align with the last accepted token.
            shift = (acc - 1) if (pooled_verify and not per_query_verify and acc > 1) else 0
            cand_map: Dict[int, float] = {}
            for p, sc in zip(fresh_seeds[bi], fresh_scores[bi]):
                np = p + shift
                if sink_end <= np < local_start:
                    if np not in cand_map or sc > cand_map[np]:
                        cand_map[np] = sc

            # Optional carry-over of prior seeds shifted by accept_len
            if self.config.carry_prior_seeds and self.config.prior_seed_decay > 0.0:
                prev_seeds = slot.seeds_by_layer.get(layer_idx, [])
                prev_scores = slot.scores_by_layer.get(layer_idx, [])
                for p, sc in zip(prev_seeds, prev_scores):
                    np = p + acc
                    decayed = sc * self.config.prior_seed_decay
                    if sink_end <= np < local_start:
                        if np not in cand_map or decayed > cand_map[np]:
                            cand_map[np] = decayed

            ranked = sorted(cand_map.items(), key=lambda kv: (-kv[1], kv[0]))[: self.config.num_seeds]
            new_seeds = [pos for pos, _ in ranked]
            new_scores = [sc for _, sc in ranked]

            slot.seeds_by_layer[layer_idx] = new_seeds
            slot.scores_by_layer[layer_idx] = new_scores
            slot.step_count += 1
            slot.total_accepted_tokens += acc
            slot.last_seq_len = slen
            hist = slot.history_by_layer.setdefault(layer_idx, deque(maxlen=self.config.history_len))
            hist.append(tuple(new_seeds))
            updated_batch.append(new_seeds)
            self.total_updates += 1

        return updated_batch

    def telemetry(self) -> Dict[str, Any]:
        avg_pins = (
            self.total_pinned_tokens_emitted / self.total_pin_queries
            if self.total_pin_queries > 0
            else 0.0
        )
        return {
            "active_requests": len(self._slots),
            "max_requests": self.max_requests,
            "total_updates": self.total_updates,
            "total_advances": self.total_advances,
            "total_evictions": self.total_evictions,
            "total_pin_queries": self.total_pin_queries,
            "avg_pinned_tokens": round(avg_pins, 3),
        }


# ==============================================================================
# 5. Exact Memory & Latency Footprint Analysis for ``sglang_qwen38_sparse.py``
# ==============================================================================


def analyze_sglang_integration_footprint(
    *,
    max_reqs_cap: int = 512,
    num_full_attn_layers: int = 16,
    layer_share_stride: int = 2,
    num_seeds_m: int = 8,
    lookahead_w: int = 8,
    k_budget: int = DEFAULT_K_BUDGET,
    batch_size: int = 64,
    g_local: int = 1,
    hbm_bw_tb_s: float = 4.8,  # NVIDIA H200 SXM5 HBM3e bandwidth (4.8 TB/s)
) -> SGLangIntegrationFootprint:
    """Compute exact HBM state and per-layer latency footprint for Mode B wiring.

    Demonstrates how Mode B (``"indexer_score"`` cursor) wires directly into
    ``sparseattn/decode/sglang_qwen38_sparse.py`` with ``< 2 us/layer`` overhead,
    100% CUDA-graph compatibility, and ZERO attention kernel changes:

    1. **Static Request-Indexed Buffer** (allocated alongside ``req_last_pair_packed``
       in ``ensure_static_pools``):
       ``req_cursor_seeds: int32[max_reqs_cap, n_slots, g_local, M]``
       where ``n_slots = num_full_attn_layers // layer_share_stride`` (= 8 for
       stride-2 pair sharing, or 16 for unshared layers).
       At ``max_reqs_cap=512, n_slots=8, g_local=1, M=8``: only **128 KB** HBM!
       Plus ``req_cursor_valid_len: int32[max_reqs_cap]`` (2 KB) to auto-reset
       seeds when a request slot is recycled or when ``seq_len`` shrinks.

    2. **Pre-TopK Sentinel Boost (Fused into W7 Floor Pass or 1 tiny CUDA-Graph Kernel)**:
       Reads ``M=8`` ``int32`` seeds (32 B/req) via ``req_pool_indices[b]``,
       expands ``[p + 1 .. p + W]`` in registers, clamps to
       ``[SINK_TOKENS, seq_len - LOCAL_WINDOW)``, and writes ``<= M*W = 64``
       ``CURSOR_SENTINEL`` scalars into ``_score_buf`` / ``_score_bf16_buf``.
       - Memory traffic at ``B=64, g_local=1``: ``64 * (32 + 64*4) = 18.4 KB``.
       - Pure HBM time at 4.8 TB/s: ``0.004 us``!
       - Fused into floor-marking pass of W7: **~0.35 us/layer** (zero extra launch).
       - Standalone tiny CUDA-graph kernel (1 CTA/req): **~1.2 us/layer** (graph replay).

    3. **Post-TopK / In-TopK Mode B Seed Extraction**:
       Reads the top ``M`` interior (non-sink, non-local) winners from the
       already-sorted/selected Top-K output (or tracks top-``M`` interior
       indices in warp registers during the existing Top-K pass) and stores
       ``M=8`` ``int32`` indices (32 B/req) to ``req_cursor_seeds[req_pool_idx]``.
       - Memory traffic at ``B=64``: ``2.0 KB`` -> ``< 0.001 us`` HBM, **~0.3 us** fused.
       - For EAGLE-3 ``TARGET_VERIFY (q=4)``: after verification produces
         ``accept_len in {1..4}``, the existing tiny metadata update kernel
         shifts ``req_cursor_seeds[req_pool_idx] += (accept_len - 1)``.

    4. **Zero Attention Kernel Changes & Zero Extra KV Reads**:
       Output ``_sel_pos_buf: [B, G, K]`` has the exact same shape ``K = 2048``,
       exact same ``int32/int64`` dtype, and zero duplicates. Downstream sparse
       attention (``sparse_gqa_d256_v2``, FlashInfer / FA3 sparse decode) is
       100% untouched.
    """
    n_slots = max(1, num_full_attn_layers // max(1, layer_share_stride))
    seed_table_bytes = max_reqs_cap * n_slots * g_local * num_seeds_m * 4  # int32
    meta_table_bytes = max_reqs_cap * 4  # int32 valid_len / generation tag
    total_state_bytes = seed_table_bytes + meta_table_bytes

    pinned_tokens = num_seeds_m * lookahead_w
    pinned_frac = pinned_tokens / float(k_budget)

    # Pre-TopK boost: read M int32 seeds + write up to M*W float32 sentinels per (b, g)
    pre_bytes = batch_size * g_local * (num_seeds_m * 4 + pinned_tokens * 4)
    # Post-TopK extract: read small top-(M+128) slice or register spill + write M int32 seeds
    post_bytes = batch_size * g_local * ((num_seeds_m + 128) * 4 + num_seeds_m * 4)

    total_io_bytes = pre_bytes + post_bytes
    bw_bytes_per_us = hbm_bw_tb_s * 1.0e6  # 1 TB/s = 1e6 B/us
    mem_us = total_io_bytes / bw_bytes_per_us

    # Conservative Hopper/H200 CUDA-graph kernel overhead model:
    # - Fused into existing floor-mark + Top-K pass: ~0.40 us fixed register/sync overhead + mem_us
    # - Unfused 2 tiny CUDA-graph kernels (boost + extract): ~1.30 us graph dispatch + mem_us
    fused_us = round(0.40 + mem_us, 4)
    unfused_us = round(1.30 + mem_us, 4)

    wiring_points = (
        "ensure_static_pools: allocate req_cursor_seeds[max_reqs_cap, n_pairs, g_local, M] (int32)",
        "W7 floor-mark / pre-TopK hook: scatter CURSOR_SENTINEL to _score_buf[p+1..p+W] for req_pool_indices",
        "Top-K epilogue (Mode B): write top-M interior winners to req_cursor_seeds[req_pool_indices]",
        "TARGET_VERIFY (q=4) accept hook: expand W_eff = W + 3 pre-TopK; shift seeds by (accept_len - 1) post-verify",
        "Request eviction/reset: zero req_cursor_seeds when req_last_pair_valid_len resets",
    )

    return SGLangIntegrationFootprint(
        max_reqs_cap=max_reqs_cap,
        num_tracked_slots=n_slots,
        num_seeds_m=num_seeds_m,
        lookahead_w=lookahead_w,
        k_budget=k_budget,
        batch_size=batch_size,
        g_local=g_local,
        hbm_bw_tb_s=hbm_bw_tb_s,
        seed_table_bytes=seed_table_bytes,
        meta_table_bytes=meta_table_bytes,
        total_state_bytes=total_state_bytes,
        pinned_budget_tokens=pinned_tokens,
        pinned_budget_fraction=round(pinned_frac, 6),
        extra_kv_reads_bytes=0,
        pre_topk_boost_hbm_bytes_per_layer=pre_bytes,
        post_topk_extract_hbm_bytes_per_layer=post_bytes,
        projected_mem_us_per_layer=round(mem_us, 6),
        projected_fused_us_per_layer=fused_us,
        projected_unfused_us_per_layer=unfused_us,
        under_2us_budget=(unfused_us < 2.0 and fused_us < 2.0),
        cuda_graph_compatible=True,
        attention_kernel_changes_required=False,
        wiring_points=wiring_points,
    )


__all__ = [
    "CURSOR_SENTINEL",
    "DEFAULT_K_BUDGET",
    "DEFAULT_LOCAL_WINDOW",
    "DEFAULT_SINK_TOKENS",
    "FLOOR_SENTINEL",
    "HAS_TORCH",
    "InductionCursorConfig",
    "InductionCursorTracker",
    "PinningResult",
    "QWEN38_27B_FULL_ATTN_LAYERS",
    "SGLangIntegrationFootprint",
    "VALID_PIN_STRATEGIES",
    "VALID_SEED_MODES",
    "analyze_sglang_integration_footprint",
    "apply_induction_cursor_pinning",
    "compute_interior_bounds",
    "expand_cursor_seeds",
    "extract_cursor_seeds",
]
