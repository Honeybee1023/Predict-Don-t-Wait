"""Native SGLang FA3 Sparse-GQA (`page_size=1`, `causal=True`) runtime helpers.

Extracted from `sparseattn.decode.sglang_qwen38_sparse` for modularity and upstream
PR-readiness. Lazily imports the installed SGLang FA3 operator
ONLY when Native FA3 is explicitly enabled (`SGLANG_SPARSE_NATIVE_FA3_GQA=1`).
Zero `.item()` calls; 100% CUDA-Graph safe with pre-allocated static buffers.
"""

from __future__ import annotations

import inspect
import os
from typing import Callable, Optional, Tuple

import torch
from torch import Tensor
import triton
import triton.language as tl

__all__ = [
    "_sgl_extract_fa3_pt_seqlens_kernel",
    "_reset_native_fa3_cache",
    "_get_native_fa3_fn",
    "_can_use_native_fa3_gqa",
    "_pick_native_fa3_splits",
    "_build_fa3_page_table_and_seqlens",
    "dispatch_native_fa3_gqa",
]

_NATIVE_FA3_CACHE: Optional[Tuple[object, frozenset]] = None
_NATIVE_FA3_LOAD_TRIED: bool = False


@triton.jit
def _sgl_extract_fa3_pt_seqlens_kernel(
    SEL_PACKED,         # [BS, 1, K_EFF] int64: (flat_slot << 20) | key_pos, -1 invalid
    RAW_SEQ_LENS,       # [BS] int32/int64
    TOTAL_LENS,         # [BS] int32/int64
    PAGE_TABLE_OUT,     # [BS, K_EFF] int32
    CACHE_SEQLENS_OUT,  # [BS] int32
    k_eff,
    stride_sel_b,
    stride_pt_b,
    k_short=0,
    k_long_thresh=0,
    kv_pool_slots=0,
    BLOCK_K: tl.constexpr = 512,
):
    """Fused CUDA-Graph-safe extraction of FA3 `page_table` (`sel_packed >> 20`) and `cache_seqlens`."""
    pid_k = tl.program_id(0)
    b = tl.program_id(1)
    offs = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
    m = offs < k_eff
    b_i64 = b.to(tl.int64)
    sel_base = b_i64 * stride_sel_b
    pt_base = b_i64 * stride_pt_b
    packed = tl.load(SEL_PACKED + sel_base + offs, mask=m, other=-1)
    valid = packed >= 0
    slot = tl.where(valid, packed >> 20, 0)
    oob = ((slot >= kv_pool_slots) & (kv_pool_slots > 0)) | (slot > 0x7fffffff)
    slot = tl.where(oob, 0, slot).to(tl.int32)
    tl.store(PAGE_TABLE_OUT + pt_base + offs, slot, mask=m)
    if pid_k == 0:
        rsl = tl.load(RAW_SEQ_LENS + b).to(tl.int32)
        tl_v = tl.load(TOTAL_LENS + b).to(tl.int32)
        base_l = tl.minimum(tl_v, k_eff)
        use_short = (tl_v <= k_long_thresh) & (k_long_thresh > 0) & (k_short > 0)
        clamped_l = tl.where(use_short, tl.minimum(base_l, k_short), base_l)
        eff_l = tl.where((rsl > 0) & (tl_v > 0), clamped_l, 0)
        tl.store(CACHE_SEQLENS_OUT + b, eff_l)


def _reset_native_fa3_cache() -> None:
    """Reset lazy FA3 import cache (used by unit tests)."""
    global _NATIVE_FA3_CACHE, _NATIVE_FA3_LOAD_TRIED
    _NATIVE_FA3_CACHE = None
    _NATIVE_FA3_LOAD_TRIED = False


def _get_native_fa3_fn() -> Tuple[Optional[object], frozenset]:
    """Resolve the standalone FA3 wheel or its legacy sgl-kernel location on first use."""
    global _NATIVE_FA3_CACHE, _NATIVE_FA3_LOAD_TRIED
    if _NATIVE_FA3_LOAD_TRIED:
        if _NATIVE_FA3_CACHE is not None:
            return _NATIVE_FA3_CACHE
        return None, frozenset()
    _NATIVE_FA3_LOAD_TRIED = True
    try:
        try:
            from sgl_fa3 import flash_attn_with_kvcache as _fa3_fn
        except ModuleNotFoundError as exc:
            if exc.name != "sgl_fa3":
                raise
            from sgl_kernel.flash_attn import flash_attn_with_kvcache as _fa3_fn

        try:
            sig_params = frozenset(inspect.signature(_fa3_fn).parameters.keys())
        except Exception:
            sig_params = frozenset(("cache_seqlens", "page_table", "softmax_scale", "causal"))
        _NATIVE_FA3_CACHE = (_fa3_fn, sig_params)
        return _NATIVE_FA3_CACHE
    except Exception as exc:
        print(
            f"[sglang_qwen38_sparse] WARN: SGLANG_SPARSE_NATIVE_FA3_GQA=1 requested but "
            f"flash_attn_with_kvcache unavailable ({exc}); falling back to Triton.",
            flush=True,
        )
        _NATIVE_FA3_CACHE = None
        return None, frozenset()


def _can_use_native_fa3_gqa(
    *,
    bs: int,
    q_per_req: int,
    h_local: int,
    hk_local: int,
    head_dim: int,
    k_eff: int,
    dense_max_len: int,
    dense_above_len: int = 0,
    sel_is_sorted_packed: bool,
    sink_tokens: int,
    local_window: int,
    q_is_bf16: bool,
    k_is_bf16: bool,
    v_is_bf16: bool,
    enabled: Optional[bool] = None,
) -> bool:
    """Exact eligibility & causality guard for Native SGLang FA3 (`page_size=1`, `causal=True`).

    Mathematical equivalence for `q_per_req > 1` (EAGLE-3 verify):
      FA3 `causal=True` masks key index `j <= L_b - q_per_req + qi` where `L_b = min(total_len, k_eff)`.
      Exact causal sparse attention masks `key_pos[j] <= total_len - q_per_req + qi`.
      These are identical iff:
        1. `hk_local == 1` (single shared `page_table` `[bs, k_eff]` per request, e.g. TP=4),
        2. `dense_max_len <= k_eff` and `dense_above_len <= 0` (no per-request dense bypass),
        3. `sel_is_sorted_packed` is True (hole-free, strictly ascending `key_pos` in `[0 .. L_b-1]`;
           excludes subpage padded tails, MTP layer-64 masked holes, and STUDY_FLOOR=1), and
        4. Either `q_per_req == 1`, or (`local_window >= 1` and
           `sink_tokens + local_window + q_per_req - 1 <= k_eff`), which guarantees that all
           `q_per_req` verify tokens `[total_len - q_per_req .. total_len - 1]` are pinned by
           `FLOOR_SENTINEL` and occupy exact indices `[L_b - q_per_req .. L_b - 1]`.
    """
    if not bool(enabled):
        return False
    if int(bs) <= 0 or int(q_per_req) <= 0 or int(k_eff) <= 0:
        return False
    if int(hk_local) != 1:
        return False
    if int(h_local) <= 0 or (int(h_local) % int(hk_local)) != 0:
        return False
    if int(head_dim) not in (64, 128, 256):
        return False
    if not (q_is_bf16 and k_is_bf16 and v_is_bf16):
        return False
    if int(dense_max_len) > int(k_eff):
        return False
    if int(dense_above_len) > 0:
        return False
    if not bool(sel_is_sorted_packed):
        return False
    if int(q_per_req) > 1:
        if int(local_window) < 1:
            return False
        min_floor = max(0, int(sink_tokens)) + int(local_window) + int(q_per_req) - 1
        if min_floor > int(k_eff):
            return False
    return True


def _pick_native_fa3_splits(
    *,
    bs: int,
    hk_local: int,
    k_eff: int,
    q_per_req: int,
    splits: int = 0,
    adaptive_k: bool = False,
) -> int:
    """Resolve FA3 `num_splits` (`0` = defer to FA3 heuristic; `> 0` = explicit).

    Explicit positive `splits` (argument or `SGLANG_SPARSE_NATIVE_FA3_SPLITS`) is always
    respected verbatim. When `splits <= 0` (auto) and either `bs >= 64` or adaptive `k`
    (`k_short`/`k_long_thresh`) is active, picks a power-of-2 split count `>= 2` (matching
    `pick_num_splits_v2` clamped to `[2, 16]`) so FA3 never selects `num_splits=1` and
    stalls on mixed-length waves.
    """
    eff_splits = int(splits)
    if eff_splits > 0:
        return eff_splits
    env_ov = os.environ.get("SGLANG_SPARSE_NATIVE_FA3_SPLITS", "").strip()
    if env_ov:
        try:
            parsed = int(env_ov)
            if parsed > 0:
                return parsed
        except ValueError:
            pass
    if int(bs) < 64 and not bool(adaptive_k):
        return 0
    base_ctas = max(1, int(bs) * max(1, int(hk_local)))
    target_ctas = 128 if int(q_per_req) >= 4 else 256
    max_by_k = max(2, int(k_eff) // 128)
    raw = min(16, max(2, (target_ctas + base_ctas - 1) // base_ctas), max_by_k)
    for p2 in (16, 8, 4, 2):
        if raw >= p2:
            return p2
    return 2


def _build_fa3_page_table_and_seqlens(
    sel_packed: Tensor,
    raw_seq_lens: Tensor,
    total_lens: Tensor,
    *,
    bs: int,
    k_eff: int,
    fa3_pt_buf: Optional[Tensor] = None,
    fa3_cseq_buf: Optional[Tensor] = None,
    k_short: int = 0,
    k_long_thresh: int = 0,
    kv_pool_slots: int = 0,
) -> Tuple[Tensor, Tensor]:
    """Extract contiguous `page_table: [bs, k_eff]` (int32) and `cache_seqlens: [bs]` (int32).

    Uses pre-allocated static buffers via a contiguous flat view (zero alloc, 0 `.item()`,
    100% CUDA-Graph safe) and a stride-safe fused Triton kernel on CUDA, with an exact
    CPU/mock fallback for unit testing.
    """
    dev = sel_packed.device
    need_pt = bs * k_eff
    if (
        fa3_pt_buf is not None
        and fa3_pt_buf.device == dev
        and fa3_pt_buf.is_contiguous()
        and int(fa3_pt_buf.numel()) >= need_pt
    ):
        pt_out = fa3_pt_buf.reshape(-1)[:need_pt].view(bs, k_eff)
    else:
        pt_out = torch.empty((bs, k_eff), dtype=torch.int32, device=dev)
    if (
        fa3_cseq_buf is not None
        and fa3_cseq_buf.device == dev
        and int(fa3_cseq_buf.shape[0]) >= bs
    ):
        cseq_out = fa3_cseq_buf[:bs]
    else:
        cseq_out = torch.empty((bs,), dtype=torch.int32, device=dev)

    stride_sel_b = int(sel_packed.stride(0))
    stride_pt_b = int(pt_out.stride(0))
    k_short_i = max(0, int(k_short))
    k_long_thresh_i = max(0, int(k_long_thresh))
    kv_pool_slots_i = max(0, int(kv_pool_slots))

    if getattr(dev, "type", str(dev)) == "cuda" and torch.cuda.is_available():
        block_k = 512 if k_eff >= 512 else 128
        _sgl_extract_fa3_pt_seqlens_kernel[(triton.cdiv(k_eff, block_k), bs)](
            sel_packed,
            raw_seq_lens,
            total_lens,
            pt_out,
            cseq_out,
            k_eff,
            stride_sel_b,
            stride_pt_b,
            k_short_i,
            k_long_thresh_i,
            kv_pool_slots_i,
            BLOCK_K=block_k,
            num_warps=4,
        )
        return pt_out, cseq_out

    sel_rows = sel_packed.contiguous().view(bs, k_eff).tolist()
    rsl_list = raw_seq_lens.tolist()
    tl_list = total_lens.tolist()

    def _safe_slot(p: int) -> int:
        if p < 0:
            return 0
        s = p >> 20
        if s > 0x7fffffff or (kv_pool_slots_i > 0 and s >= kv_pool_slots_i):
            return 0
        return s

    pt_rows = [[_safe_slot(int(p)) for p in row] for row in sel_rows]
    cseq_vals = []
    for b in range(bs):
        rsl_v = int(rsl_list[b])
        tl_v = int(tl_list[b])
        if rsl_v > 0 and tl_v > 0:
            k_row = (
                min(k_eff, k_short_i)
                if (k_long_thresh_i > 0 and k_short_i > 0 and tl_v <= k_long_thresh_i)
                else k_eff
            )
            cseq_vals.append(min(tl_v, k_row))
        else:
            cseq_vals.append(0)
    pt_out.copy_(torch.tensor(pt_rows, dtype=torch.int32, device=dev))
    cseq_out.copy_(torch.tensor(cseq_vals, dtype=torch.int32, device=dev))
    return pt_out, cseq_out


_last_pt_builder = (None, False)


def _builder_accepts_pool_bound(builder: Callable) -> bool:
    global _last_pt_builder
    previous, accepts_bound = _last_pt_builder
    if builder is previous:
        return accepts_bound
    try:
        inspect.signature(builder).bind_partial(kv_pool_slots=0)
    except (TypeError, ValueError):
        accepts_bound = False
    else:
        accepts_bound = True
    _last_pt_builder = (builder, accepts_bound)
    return accepts_bound


def dispatch_native_fa3_gqa(
    q_3d: Tensor,
    k_buf: Tensor,
    v_buf: Tensor,
    sel_packed: Tensor,
    raw_seq_lens: Tensor,
    total_lens: Tensor,
    out_3d: Tensor,
    *,
    q_per_req: int,
    scale: float,
    dense_max_len: int = 0,
    dense_above_len: int = 0,
    sel_is_sorted_packed: bool = False,
    sink_tokens: int = 4,
    local_window: int = 124,
    enabled: bool = False,
    splits: int = 0,
    pack_gqa: bool = False,
    fa3_pt_buf: Optional[Tensor] = None,
    fa3_cseq_buf: Optional[Tensor] = None,
    k_short: int = 0,
    k_long_thresh: int = 0,
    get_fa3_fn: Optional[Callable[[], Tuple[Optional[object], frozenset]]] = None,
    can_use_fn: Optional[Callable[..., bool]] = None,
    build_pt_fn: Optional[Callable[..., Tuple[Tensor, Tensor]]] = None,
) -> bool:
    """Attempt Native SGLang FA3 (`page_size=1`, `causal=True`) dispatch; returns True if handled."""
    bs = int(total_lens.shape[0])
    hk_local = int(k_buf.shape[1])
    h_local = int(q_3d.shape[1])
    head_dim = int(q_3d.shape[2])
    k_eff = int(sel_packed.shape[2])

    eligibility_fn = can_use_fn if can_use_fn is not None else _can_use_native_fa3_gqa
    if not eligibility_fn(
        bs=bs,
        q_per_req=q_per_req,
        h_local=h_local,
        hk_local=hk_local,
        head_dim=head_dim,
        k_eff=k_eff,
        dense_max_len=dense_max_len,
        dense_above_len=dense_above_len,
        sel_is_sorted_packed=sel_is_sorted_packed,
        sink_tokens=sink_tokens,
        local_window=local_window,
        q_is_bf16=(q_3d.dtype == torch.bfloat16),
        k_is_bf16=(k_buf.dtype == torch.bfloat16),
        v_is_bf16=(v_buf.dtype == torch.bfloat16),
        enabled=enabled,
    ):
        return False

    loader_fn = get_fa3_fn if get_fa3_fn is not None else _get_native_fa3_fn
    fa3_fn, fa3_params = loader_fn()
    if fa3_fn is None:
        return False

    pt_builder = build_pt_fn if build_pt_fn is not None else _build_fa3_page_table_and_seqlens
    pt_kwargs = {
        "bs": bs,
        "k_eff": k_eff,
        "fa3_pt_buf": fa3_pt_buf,
        "fa3_cseq_buf": fa3_cseq_buf,
    }
    if build_pt_fn is None or int(k_short) > 0 or int(k_long_thresh) > 0:
        pt_kwargs["k_short"] = int(k_short)
        pt_kwargs["k_long_thresh"] = int(k_long_thresh)
    if build_pt_fn is None or _builder_accepts_pool_bound(build_pt_fn):
        pt_kwargs["kv_pool_slots"] = int(k_buf.shape[0])
    page_table, cache_seqlens = pt_builder(
        sel_packed,
        raw_seq_lens,
        total_lens,
        **pt_kwargs,
    )
    q_4d = q_3d.view(bs, q_per_req, h_local, head_dim)
    k_4d = k_buf.view(int(k_buf.shape[0]), 1, hk_local, head_dim)
    v_4d = v_buf.view(int(v_buf.shape[0]), 1, hk_local, head_dim)
    out_4d = out_3d.view(bs, q_per_req, h_local, head_dim)
    fa3_kwargs = {
        "cache_seqlens": cache_seqlens,
        "page_table": page_table,
        "softmax_scale": float(scale),
        "causal": True,
    }
    if "out" in fa3_params:
        fa3_kwargs["out"] = out_4d
    adaptive_k = int(k_long_thresh) > 0 and int(k_short) > 0
    eff_splits = _pick_native_fa3_splits(
        bs=bs,
        hk_local=hk_local,
        k_eff=k_eff,
        q_per_req=q_per_req,
        splits=splits,
        adaptive_k=adaptive_k,
    )
    if eff_splits > 0 and "num_splits" in fa3_params:
        fa3_kwargs["num_splits"] = eff_splits
    if bool(pack_gqa) and "pack_gqa" in fa3_params:
        fa3_kwargs["pack_gqa"] = True
    res = fa3_fn(q_4d, k_4d, v_4d, **fa3_kwargs)
    if "out" not in fa3_params and res is not None:
        out_3d.copy_(res.reshape(out_3d.shape))
    return True
