"""Unified Training-Free, Oracle, and V2-Learned Sparse Attention Baselines.

Provides:
1. Exact lexicographic tie-breaking (`ranked_topk_ids`: FP32 descending, oldest key ascending).
2. Pure selector functions (`select_baseline_positions`) covering:
   - `dense`
   - `oracle_shared` (1 shared set across all 32 Q heads)
   - `oracle_kv` (8 per-KV-group sets — exact GQA group upper bound)
   - `oracle_head` (32 independent head sets)
   - `sink_window` (StreamingLLM: `sink` earliest + `k - sink` local tokens)
   - `quest_page16` (Quest GQA page=16 channel-wise min/max bounding-box upper bound,
     reformulated via exact `0.5 * (q . (k_min + k_max) + |q| . (k_max - k_min))` GEMMs)
   - `snapkv_window` (Observation-window pooled heavy-hitters + sink + local window)
   - `backbone_qk_subdim` (Zero-training native Qwen post-RoPE Q/K top-energy 32D proxy + floor)
   - `learned_v2` (`LayerSharedIndexerStack` / `CleanGroupIndexer` checkpoints)
3. `BaselineDecodeBinding`: HuggingFace `ALL_ATTENTION_FUNCTIONS` harness supporting both
   `prefill_mode='sparse'` (all-phase sparse, matching `generation_eval.py`) and
   `prefill_mode='dense_prefill'` (dense prompt prefill + sparse cached decode), with
   incremental O(1) decode state updates.
"""

from __future__ import annotations

from contextlib import contextmanager
import time
from typing import Dict, Optional, Set, Tuple

import torch
from torch import Tensor
import torch.nn.functional as F
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from .indexer_v2 import LayerSharedIndexerStack
from .triton_sparse_infer import can_use_triton_grouped_attn, triton_grouped_selected_attention

BASELINE_METHODS = (
    "dense",
    "oracle_shared",
    "oracle_kv",
    "oracle_head",
    "oracle_shared_floor",
    "oracle_kv_floor",
    "sink_window",
    "quest_page16",
    "snapkv_window",
    "backbone_qk_subdim",
    "learned_v2",
    "hier_v2",
)


def ranked_topk_ids(priority: Tensor, count: int) -> Tensor:
    """Exact lexicographic `(FP32 score descending, key index ascending)` Top-K."""
    s = priority.shape[-1]
    k_eff = min(int(count), s)
    if k_eff < 1 or s >= 2**19:
        raise ValueError(f"Invalid count={count} or sequence length S={s} (limit 524287)")
    if priority.ndim >= 3 and priority.shape[-2] > 1 and s >= 8192 and k_eff < s:
        p_f = priority.float()
        cutoff = p_f.topk(k_eff, dim=-1, sorted=False).values.amin(dim=-1, keepdim=True)
        pos = torch.arange(s, device=priority.device, dtype=torch.float32)
        order = torch.where(
            p_f > cutoff,
            2.0 * s - pos,
            torch.where(p_f == cutoff, float(s) - pos, -torch.inf),
        )
        ids = order.topk(k_eff, dim=-1, sorted=False).indices
        chosen = p_f.gather(-1, ids)
        bits = (chosen.contiguous() + 0.0).view(torch.int32).long()
        ordered = torch.where(bits < 0, ~bits, bits ^ 0x80000000) & 0xFFFFFFFF
        packed = (ordered << 19) + ((2**19 - 1) - ids)
        return ids.gather(-1, packed.argsort(dim=-1, descending=True))

    bits = (priority.float().contiguous() + 0.0).view(torch.int32).long()
    ordered = torch.where(bits < 0, ~bits, bits ^ 0x80000000) & 0xFFFFFFFF
    pos = torch.arange(s, device=priority.device, dtype=torch.long)
    view_shape = (1,) * (priority.ndim - 1) + (s,)
    packed = (ordered << 19) + ((2**19 - 1) - pos.view(view_shape))
    return packed.topk(k_eff, dim=-1, sorted=True).indices


def grouped_selected_attention(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    indices: Tensor,
    positions: Tensor,
    scale: float,
) -> Tensor:
    """Compute exact selected causal attention for `q [H, T, D]`, `k/v [G, S, D]`."""
    h, t, d = q.shape
    g, _, _ = k.shape
    r = h // g

    if indices.ndim == 2:
        indices = indices[None, :, :].expand(g, -1, -1)
    elif indices.shape[0] == 1 and g > 1:
        indices = indices.expand(g, -1, -1)

    if indices.shape[0] == g:
        if can_use_triton_grouped_attn(q, indices, g):
            return triton_grouped_selected_attention(q, k, v, indices, positions, scale)
        g_idx = torch.arange(g, device=q.device, dtype=torch.long)[:, None, None]
        compute_dtype = q.dtype if (q.is_cuda and q.dtype in (torch.bfloat16, torch.float16)) else torch.float32
        k_sel = k[g_idx, indices].to(compute_dtype)  # [G, T, K, D]
        v_sel = v[g_idx, indices].to(compute_dtype)  # [G, T, K, D]
        q_grp = q.reshape(g, r, t, d).permute(0, 2, 1, 3).to(compute_dtype)  # [G, T, R, D]
        scores = torch.matmul(q_grp, k_sel.transpose(-1, -2)).float() * float(scale)  # [G, T, R, K]
        invalid = (indices > positions[None, :, None])[:, :, None, :]
        scores = scores.masked_fill(invalid, -torch.inf)
        probs = scores.softmax(dim=-1)
        out = torch.matmul(probs.to(compute_dtype), v_sel)  # [G, T, R, D]
        return out.permute(0, 2, 1, 3).reshape(h, t, d).to(q.dtype)

    if indices.shape[0] == h:
        kv_map = torch.arange(h, device=q.device, dtype=torch.long) // r
        compute_dtype = q.dtype if (q.is_cuda and q.dtype in (torch.bfloat16, torch.float16)) else torch.float32
        k_sel = k[kv_map[:, None, None], indices].to(compute_dtype)
        v_sel = v[kv_map[:, None, None], indices].to(compute_dtype)
        scores = torch.matmul(q.to(compute_dtype)[:, :, None, :], k_sel.transpose(-1, -2)).squeeze(-2).float() * float(scale)
        scores = scores.masked_fill(indices > positions[None, :, None], -torch.inf)
        probs = scores.softmax(dim=-1)
        out = torch.matmul(probs.to(compute_dtype)[:, :, None, :], v_sel).squeeze(-2)
        return out.to(q.dtype)

    raise ValueError(f"Unsupported indices shape {tuple(indices.shape)} for H={h}, G={g}")


def compute_quest_page_bounds(k: Tensor, page_size: int = 16) -> Tuple[Tensor, Tensor]:
    """Compute per-KV-group channel-wise `(k_min, k_max)` of shape `[G, num_pages, D]`."""
    g, s, d = k.shape
    if s <= 0:
        raise ValueError("k must have at least 1 token")
    num_pages = (s + page_size - 1) // page_size
    pad = num_pages * page_size - s
    kf = k.float()
    if pad > 0:
        tail = kf[:, -1:, :].expand(g, pad, d)
        kf = torch.cat((kf, tail), dim=1)
    viewed = kf.view(g, num_pages, page_size, d)
    return viewed.amin(dim=2), viewed.amax(dim=2)


def compute_snapkv_prefix_scores(
    q_tail: Tensor,
    k_prefix: Tensor,
    obs_positions: Tensor,
    scale: float,
    pool_kernel: int = 5,
) -> Tensor:
    """Compute `[G, S_prefix]` heavy-hitter importance from the last `W_obs` prompt queries."""
    h, w_obs, d = q_tail.shape
    g, s, _ = k_prefix.shape
    r = h // g
    q_grp = q_tail.reshape(g, r, w_obs, d).float()
    key_idx = torch.arange(s, device=q_tail.device, dtype=torch.long)
    vis = key_idx[None, :] <= obs_positions[:, None]
    logits = torch.einsum("grwd,gsd->grws", q_grp, k_prefix.float()) * float(scale)
    logits = logits.masked_fill(~vis[None, None, :, :], -torch.inf)
    probs = logits.softmax(dim=-1).mean(dim=(1, 2))  # [G, S_prefix]
    if pool_kernel > 1 and s >= pool_kernel:
        probs = F.avg_pool1d(
            probs[:, None, :],
            kernel_size=pool_kernel,
            stride=1,
            padding=pool_kernel // 2,
        ).squeeze(1)
    return probs


def select_baseline_positions(
    method: str,
    q: Tensor,
    k: Tensor,
    positions: Tensor,
    budget: int,
    *,
    scale: float,
    sink_tokens: int = 4,
    local_window: int = 124,
    page_size: int = 16,
    sub_dim: int = 32,
    quest_bounds: Optional[Tuple[Tensor, Tensor]] = None,
    snapkv_prefix_scores: Optional[Tensor] = None,
) -> Tensor:
    """Select causal positions `[G, T, k_eff]` (or `[H, T, k_eff]` for `oracle_head`)."""
    h, t, d = q.shape
    g, s, _ = k.shape
    r = h // g
    k_eff = min(int(budget), s)
    key_idx = torch.arange(s, device=q.device, dtype=torch.long)
    visible = key_idx[None, :] <= positions[:, None]  # [T, S]

    if method == "sink_window":
        n_sink = min(int(sink_tokens), k_eff)
        j = torch.arange(k_eff, device=q.device, dtype=torch.long)[None, :]  # [1, k_eff]
        p = positions[:, None]  # [T, 1]
        v_sink = (p + 1).clamp(min=0, max=n_sink)
        sink_part = (v_sink - 1) - j
        win_part = p - (j - v_sink)
        ids_1 = torch.where(j < v_sink, sink_part, torch.where(j <= p, win_part, j))
        return ids_1[None, :, :].expand(g, -1, -1).contiguous()

    if method in ("oracle_shared", "oracle_kv", "oracle_head", "oracle_shared_floor", "oracle_kv_floor"):
        q_grp = q.reshape(g, r, t, d).float()
        scores = torch.einsum("grtd,gsd->grts", q_grp, k.float()) * float(scale)
        scores = scores.masked_fill(~visible[None, None, :, :], -torch.inf)
        probs = scores.softmax(dim=-1)
        if method == "oracle_head":
            return ranked_topk_ids(probs.reshape(h, t, s), k_eff)
        if method in ("oracle_kv", "oracle_kv_floor"):
            pri = probs.mean(dim=1)  # [G, T, S]
            if method == "oracle_kv_floor":
                floor = visible & ((key_idx[None, :] < sink_tokens) | (key_idx[None, :] > positions[:, None] - local_window))
                pri = pri.masked_fill(floor[None, :, :], 1e30).masked_fill(~visible[None, :, :], -torch.inf)
            return ranked_topk_ids(pri, k_eff)
        pri_sh = probs.reshape(h, t, s).sum(dim=0, keepdim=True)  # [1, T, S]
        if method == "oracle_shared_floor":
            floor = visible & ((key_idx[None, :] < sink_tokens) | (key_idx[None, :] > positions[:, None] - local_window))
            pri_sh = pri_sh.masked_fill(floor[None, :, :], 1e30).masked_fill(~visible[None, :, :], -torch.inf)
        return ranked_topk_ids(pri_sh, k_eff).expand(g, -1, -1).contiguous()

    if method == "quest_page16":
        k_min, k_max = quest_bounds if quest_bounds is not None else compute_quest_page_bounds(k, page_size=page_size)
        num_pages = k_min.shape[1]
        q_grp = q.reshape(g, r, t, d).float()
        # Exact identity since k_max >= k_min elementwise:
        # sum_d max(q_d * k_min_d, q_d * k_max_d) = 0.5 * (q . (k_min + k_max) + |q| . (k_max - k_min))
        k_mid = 0.5 * (k_min + k_max)
        k_rad = 0.5 * (k_max - k_min)
        page_ub = (
            torch.einsum("grtd,gpd->grtp", q_grp, k_mid)
            + torch.einsum("grtd,gpd->grtp", q_grp.abs(), k_rad)
        ).mean(dim=1)  # [G, T, P]

        page_idx = torch.arange(num_pages, device=q.device, dtype=torch.long)
        page_end = torch.clamp((page_idx + 1) * page_size - 1, max=s - 1)
        query_page = positions // page_size

        # Completed pages strictly precede `positions` so zero future keys in incomplete pages leak.
        completed = (page_idx[None, :] < query_page[:, None]) & (page_end[None, :] <= positions[:, None])
        is_current_or_sink = (page_idx[None, :] == query_page[:, None]) | (
            (sink_tokens > 0) & (page_idx[None, :] == 0)
        )
        page_scores = torch.where(completed[None, :, :], page_ub, torch.full_like(page_ub, -torch.inf))
        page_scores = torch.where(is_current_or_sink[None, :, :], torch.full_like(page_scores, 1e30), page_scores)
        page_scores = page_scores.masked_fill(page_idx[None, None, :] > query_page[None, :, None], -torch.inf)

        p_keep = min(num_pages, (k_eff + page_size - 1) // page_size + 2)
        if num_pages > p_keep + 4:
            top_pages = ranked_topk_ids(page_scores, p_keep)  # [G, T, p_keep]
            top_p_scores = page_scores.gather(-1, top_pages)
            offs = torch.arange(page_size, device=q.device, dtype=torch.long)
            cand_ids = (top_pages[..., None] * page_size + offs).reshape(g, t, p_keep * page_size)
            cand_scores = top_p_scores[..., None].expand(g, t, p_keep, page_size).reshape(g, t, p_keep * page_size)
            in_bounds = (cand_ids < s) & (cand_ids <= positions[None, :, None])
            cand_scores = cand_scores.masked_fill(~in_bounds, -torch.inf)
            safe_ids = cand_ids.clamp(max=s - 1)
            bits = (cand_scores.float().contiguous() + 0.0).view(torch.int32).long()
            ordered = torch.where(bits < 0, ~bits, bits ^ 0x80000000) & 0xFFFFFFFF
            # Ensure out-of-range (>= s) slots sort strictly after valid (< s) -inf padding slots
            tie_id = torch.where(cand_ids < s, safe_ids, torch.full_like(safe_ids, (2**19) - 1))
            packed = (ordered << 19) + ((2**19 - 1) - tie_id)
            pick = packed.topk(k_eff, dim=-1, sorted=True).indices
            return safe_ids.gather(-1, pick)

        token_pages = (key_idx // page_size)[None, None, :].expand(g, t, s)
        token_scores = page_scores.gather(-1, token_pages)
        token_scores = token_scores.masked_fill(~visible[None, :, :], -torch.inf)
        return ranked_topk_ids(token_scores, k_eff)

    if method == "backbone_qk_subdim":
        d_sub = min(int(sub_dim), d)
        q_grp = q.reshape(g, r, t, d).float()
        chan_energy = q_grp.abs().mean(dim=(1, 2))  # [G, D]
        top_ch = chan_energy.topk(d_sub, dim=-1, sorted=False).indices
        q_sub = q_grp.gather(-1, top_ch[:, None, None, :].expand(g, r, t, d_sub))
        k_sub = k.float().gather(-1, top_ch[:, None, :].expand(g, s, d_sub))
        scores = (torch.einsum("grtd,gsd->grts", q_sub, k_sub) * float(scale)).mean(dim=1)

        floor = visible & ((key_idx[None, :] < sink_tokens) | (key_idx[None, :] > positions[:, None] - local_window))
        scores = scores.masked_fill(floor[None, :, :], 1e30)
        scores = scores.masked_fill(~visible[None, :, :], -torch.inf)
        return ranked_topk_ids(scores, k_eff)

    if method == "snapkv_window":
        if snapkv_prefix_scores is not None and snapkv_prefix_scores.shape[-1] <= s:
            scores = torch.full((g, t, s), -1e20, dtype=torch.float32, device=q.device)
            p_len = snapkv_prefix_scores.shape[-1]
            scores[:, :, :p_len] = snapkv_prefix_scores[:, None, :]
        else:
            w_obs = min(64, t)
            obs_scores = compute_snapkv_prefix_scores(q[:, -w_obs:, :], k, positions[-w_obs:], scale)
            scores = obs_scores[:, None, :].expand(g, t, s).clone()

        floor = visible & ((key_idx[None, :] < sink_tokens) | (key_idx[None, :] > positions[:, None] - local_window))
        scores = scores.masked_fill(floor[None, :, :], 1e30)
        scores = scores.masked_fill(~visible[None, :, :], -torch.inf)
        return ranked_topk_ids(scores, k_eff)

    raise ValueError(f"Unsupported baseline method: {method!r}")


class BaselineDecodeBinding:
    """Unified generation binding for all training-free baselines, GQA oracles, and `LayerSharedIndexerStack`."""

    def __init__(
        self,
        model,
        *,
        learned_stack: Optional[LayerSharedIndexerStack] = None,
        coarse_stack: Optional[LayerSharedIndexerStack] = None,
        coarse_budget: int = 4096,
        query_chunk: int = 64,
        prefill_mode: str = "sparse",
        sink_tokens: int = 4,
        local_window: int = 124,
        page_size: int = 16,
        sub_dim: int = 32,
    ) -> None:
        if prefill_mode not in ("sparse", "dense_prefill"):
            raise ValueError(f"prefill_mode must be 'sparse' or 'dense_prefill', got {prefill_mode!r}")
        self.model = model.eval().requires_grad_(False)
        self.learned_stack = learned_stack
        self.coarse_stack = coarse_stack
        self.coarse_budget = int(coarse_budget)
        self.query_chunk = int(query_chunk)
        self.prefill_mode = prefill_mode
        self.sink_tokens = int(sink_tokens)
        self.local_window = int(local_window)
        self.page_size = int(page_size)
        self.sub_dim = int(sub_dim)

        self.method = "dense"
        self.budget = 1024
        self.prompt_len = 0
        self.hidden: Dict[int, Tensor] = {}
        self.index_keys: Dict[int, Tensor] = {}
        self.coarse_index_keys: Dict[int, Tensor] = {}
        self.shared_indices_cache: Dict[Tuple[int, int, int], Tensor] = {}
        self.quest_cache: Dict[int, Tuple[Tensor, Tensor, int]] = {}
        self.snapkv_cache: Dict[int, Tensor] = {}
        self.trace: Dict[str, int] = {}

        self.key = f"research_baseline_{id(self)}"
        ALL_ATTENTION_FUNCTIONS.register(self.key, self.attention)
        self.handles = [
            layer.self_attn.register_forward_pre_hook(self._capture_hidden, with_kwargs=True)
            for layer in model.model.layers
        ]

    def _capture_hidden(self, module, args, kwargs) -> None:
        if self.model.config._attn_implementation == self.key:
            h = kwargs.get("hidden_states", args[0] if args else None)
            if h.shape[0] != 1:
                raise ValueError("BaselineDecodeBinding supports batch=1 unpadded evaluation")
            self.hidden[module.layer_idx] = h[0].detach()

    def close(self) -> None:
        for h in self.handles:
            h.remove()
        self.handles.clear()

    @contextmanager
    def bound(self, method: str, budget: int, prompt_len: int = 0):
        if method not in BASELINE_METHODS or budget < 1:
            raise ValueError(f"Invalid method={method!r} or budget={budget}")
        if method == "learned_v2" and self.learned_stack is None:
            raise ValueError("method='learned_v2' requires learned_stack")
        if method == "hier_v2":
            if self.learned_stack is None or self.coarse_stack is None:
                raise ValueError("method='hier_v2' requires both coarse_stack and learned_stack")
            c_g = self.coarse_stack.cfg.num_groups
            f_g = self.learned_stack.cfg.num_groups
            if c_g not in (1, f_g):
                raise ValueError(
                    f"method='hier_v2' requires coarse num_groups in (1, {f_g}), got {c_g}"
                )
            if self.coarse_stack.cfg.layer_share_stride != self.learned_stack.cfg.layer_share_stride:
                raise ValueError("method='hier_v2' requires matching layer_share_stride between coarse and fine stacks")
        prev = self.model.config._attn_implementation
        self.method = method
        self.budget = int(budget)
        self.prompt_len = int(prompt_len)
        self.hidden.clear()
        self.index_keys.clear()
        self.coarse_index_keys.clear()
        self.shared_indices_cache.clear()
        self.quest_cache.clear()
        self.snapkv_cache.clear()
        self.trace.clear()
        self.model.config._attn_implementation = self.key
        try:
            yield
        finally:
            self.model.config._attn_implementation = prev
            self.hidden.clear()
            self.index_keys.clear()
            self.coarse_index_keys.clear()
            self.shared_indices_cache.clear()
            self.quest_cache.clear()
            self.snapkv_cache.clear()

    def _update_quest_bounds(self, layer_idx: int, k: Tensor) -> Tuple[Tensor, Tensor]:
        s = k.shape[1]
        cached = self.quest_cache.get(layer_idx)
        p_size = self.page_size
        if cached is None or s - cached[2] > p_size:
            k_min, k_max = compute_quest_page_bounds(k, page_size=p_size)
            self.quest_cache[layer_idx] = (k_min, k_max, s)
            return k_min, k_max
        k_min_prev, k_max_prev, prev_s = cached
        # Recompute only from the page containing `prev_s - 1` onward (O(1) per decode token!).
        dirty_page = max(0, (prev_s - 1) // p_size)
        dirty_start = dirty_page * p_size
        tail_min, tail_max = compute_quest_page_bounds(k[:, dirty_start:, :], page_size=p_size)
        if dirty_page == 0:
            k_min, k_max = tail_min, tail_max
        else:
            k_min = torch.cat((k_min_prev[:, :dirty_page, :], tail_min), dim=1)
            k_max = torch.cat((k_max_prev[:, :dirty_page, :], tail_max), dim=1)
        self.quest_cache[layer_idx] = (k_min, k_max, s)
        return k_min, k_max

    def _dense_sdpa(self, q: Tensor, k: Tensor, v: Tensor, t: int, s: int, prefix: int, positions: Tensor, scale: float) -> Tensor:
        h = q.shape[0]
        if q.is_cuda:
            from torch.nn.attention.bias import causal_lower_right

            mask = causal_lower_right(t, s) if t > 1 and prefix > 0 else None
            return F.scaled_dot_product_attention(
                q[None],
                k[None],
                v[None],
                attn_mask=mask,
                is_causal=(t > 1 and prefix == 0),
                scale=scale,
                enable_gqa=True,
            )[0]
        kr = k.repeat_interleave(h // k.shape[0], dim=0)
        vr = v.repeat_interleave(h // v.shape[0], dim=0)
        vis = torch.arange(s, device=q.device)[None, :] <= positions[:, None]
        return F.scaled_dot_product_attention(q[None], kr[None], vr[None], attn_mask=vis[None, None], scale=scale)[0]

    def attention(self, module, query: Tensor, key: Tensor, value: Tensor, attention_mask, **kwargs):
        if query.shape[0] != 1 or attention_mask is not None:
            raise ValueError("Only batch=1 unpadded causal attention is supported")
        q, k, v = query[0], key[0], value[0]
        h, t, d = q.shape
        g, s, _ = k.shape
        prefix = s - t
        positions = torch.arange(prefix, s, device=q.device, dtype=torch.long)
        layer_idx = module.layer_idx
        hidden = self.hidden.pop(layer_idx)
        is_decode = t == 1 and prefix > 0
        phase = "decode" if is_decode else "prefill"
        self.trace[f"{layer_idx}:{phase}"] = self.trace.get(f"{layer_idx}:{phase}", 0) + t

        # Maintain learned_v2 / hier_v2 key caches across prefill chunks even when prefill_mode == 'dense_prefill'!
        learned_proj = None
        coarse_proj = None
        if self.method in ("learned_v2", "hier_v2"):
            assert self.learned_stack is not None
            leader = self.learned_stack.leader_of(layer_idx)
            if self.learned_stack.is_leader_layer(layer_idx):
                idx_mod = self.learned_stack.for_layer(layer_idx)
                iq, ik_new, iw = idx_mod.project_tokens(hidden, positions)
                prev_ik = self.index_keys.get(leader)
                ik_full = torch.cat((prev_ik, ik_new), dim=0) if prefix > 0 and prev_ik is not None else ik_new
                self.index_keys[leader] = ik_full
                learned_proj = (idx_mod, iq, ik_full, iw)
                if self.method == "hier_v2":
                    assert self.coarse_stack is not None
                    c_mod = self.coarse_stack.for_layer(layer_idx)
                    cq, ck_new, cw = c_mod.project_tokens(hidden, positions)
                    prev_ck = self.coarse_index_keys.get(leader)
                    ck_full = torch.cat((prev_ck, ck_new), dim=0) if prefix > 0 and prev_ck is not None else ck_new
                    self.coarse_index_keys[leader] = ck_full
                    coarse_proj = (c_mod, cq, ck_full, cw)

        # Update SnapKV heavy-hitter summary at the final prefill chunk (`s == prompt_len`).
        if self.method == "snapkv_window" and not is_decode and self.prompt_len > 0 and s == self.prompt_len:
            w_obs = min(64, t)
            self.snapkv_cache[layer_idx] = compute_snapkv_prefix_scores(
                q[:, -w_obs:, :], k, positions[-w_obs:], module.scaling
            )

        # Update Quest page bounds incrementally if needed.
        quest_bounds = None
        if self.method == "quest_page16" and (is_decode or self.prefill_mode == "sparse"):
            quest_bounds = self._update_quest_bounds(layer_idx, k)

        run_dense = (
            self.method == "dense"
            or self.budget >= s
            or (not is_decode and self.prefill_mode == "dense_prefill")
        )
        if run_dense:
            out = self._dense_sdpa(q, k, v, t, s, prefix, positions, module.scaling)
            return out.transpose(0, 1)[None].contiguous(), None

        out = torch.empty_like(q)
        for start in range(0, t, self.query_chunk):
            end = min(start + self.query_chunk, t)
            pos_chunk = positions[start:end]
            stop = prefix + end
            if self.method == "learned_v2":
                assert self.learned_stack is not None
                leader = self.learned_stack.leader_of(layer_idx)
                cache_key = (leader, prefix + start, prefix + end)
                if self.learned_stack.is_leader_layer(layer_idx):
                    assert learned_proj is not None
                    idx_mod, iq, ik_full, iw = learned_proj
                    key_pos = torch.arange(stop, device=q.device, dtype=torch.long)
                    indices = idx_mod.select_positions(
                        iq[start:end],
                        ik_full[:stop],
                        iw[start:end],
                        pos_chunk,
                        key_pos,
                        self.budget,
                        kv_heads=g,
                    )
                    if self.learned_stack.cfg.layer_share_stride > 1:
                        self.shared_indices_cache[cache_key] = indices
                else:
                    indices = self.shared_indices_cache[cache_key]
            elif self.method == "hier_v2":
                assert self.learned_stack is not None and self.coarse_stack is not None
                leader = self.learned_stack.leader_of(layer_idx)
                cache_key = (leader, prefix + start, prefix + end)
                if self.learned_stack.is_leader_layer(layer_idx):
                    assert learned_proj is not None and coarse_proj is not None
                    idx_mod, iq, ik_full, iw = learned_proj
                    c_mod, cq, ck_full, cw = coarse_proj
                    key_pos = torch.arange(stop, device=q.device, dtype=torch.long)
                    c_g = c_mod.cfg.num_groups
                    f_g = idx_mod.cfg.num_groups
                    c_sel = c_mod.select_positions(
                        cq[start:end],
                        ck_full[:stop],
                        cw[start:end],
                        pos_chunk,
                        key_pos,
                        self.coarse_budget,
                        kv_heads=c_g,
                    )  # [c_g, Q_chunk, M_eff]
                    if c_g == 1:
                        c_ids_1 = c_sel[0]  # [Q_chunk, M_eff]
                        k_cand = ik_full[c_ids_1]  # [Q_chunk, M_eff, D]
                        q_chunk_len = end - start
                        r_sub = iq.shape[2]
                        q_flat = iq[start:end].reshape(q_chunk_len, f_g * r_sub, iq.shape[3]).float()
                        dots = (
                            torch.bmm(q_flat, k_cand.float().transpose(1, 2))
                            .permute(1, 0, 2)
                            .reshape(f_g, r_sub, q_chunk_len, c_ids_1.shape[-1])
                        )
                        c_ids_f = c_sel.expand(f_g, -1, -1)
                    else:
                        k_cand = ik_full[c_sel]  # [f_g, Q_chunk, M_eff, D]
                        dots = torch.einsum("qgrd,gqmd->grqm", iq[start:end].float(), k_cand.float())
                        c_ids_f = c_sel
                    act = idx_mod._activate(dots)
                    f_scores = torch.einsum("qgr,grqm->gqm", iw[start:end].float(), act)
                    if idx_mod.pos_enc.mode == "log_distance":
                        slope = F.softplus(idx_mod.pos_enc.raw_slope)
                        tau = idx_mod.pos_enc.raw_log_tau.exp().clamp(min=1.0, max=1_000_000.0)
                        dist = (pos_chunk[None, :, None] - c_ids_f).clamp_min(0).float()
                        f_scores = f_scores - slope[:, None, None] * torch.log1p(dist / tau[:, None, None])
                    vis_cand = c_ids_f <= pos_chunk[None, :, None]
                    floor_cand = torch.zeros_like(vis_cand)
                    if idx_mod.cfg.sink_tokens > 0:
                        floor_cand |= vis_cand & (c_ids_f < idx_mod.cfg.sink_tokens)
                    if idx_mod.cfg.local_window > 0:
                        floor_cand |= vis_cand & (c_ids_f > (pos_chunk[None, :, None] - idx_mod.cfg.local_window))
                    f_scores = f_scores.masked_fill(floor_cand, 1e30)
                    f_scores = f_scores.masked_fill(~vis_cand, -torch.inf)
                    k_eff = min(self.budget, c_ids_f.shape[-1])
                    bits = (f_scores.float().contiguous() + 0.0).view(torch.int32).long()
                    ordered = torch.where(bits < 0, ~bits, bits ^ 0x80000000) & 0xFFFFFFFF
                    packed = (ordered << 19) + ((2**19 - 1) - c_ids_f)
                    rel_top = packed.topk(k_eff, dim=-1, sorted=True).indices
                    indices = c_ids_f.gather(-1, rel_top)
                    if indices.shape[0] == 1 and g > 1:
                        indices = indices.expand(g, -1, -1).contiguous()
                    if self.learned_stack.cfg.layer_share_stride > 1:
                        self.shared_indices_cache[cache_key] = indices
                else:
                    indices = self.shared_indices_cache[cache_key]
            else:
                q_bounds_stop = None
                if quest_bounds is not None:
                    n_pages_stop = (stop + self.page_size - 1) // self.page_size
                    q_bounds_stop = (quest_bounds[0][:, :n_pages_stop, :], quest_bounds[1][:, :n_pages_stop, :])
                snap_scores = self.snapkv_cache.get(layer_idx) if is_decode else None
                indices = select_baseline_positions(
                    self.method,
                    q[:, start:end, :],
                    k[:, :stop, :],
                    pos_chunk,
                    self.budget,
                    scale=module.scaling,
                    sink_tokens=self.sink_tokens,
                    local_window=self.local_window,
                    page_size=self.page_size,
                    sub_dim=self.sub_dim,
                    quest_bounds=q_bounds_stop,
                    snapkv_prefix_scores=snap_scores,
                )
            out[:, start:end, :] = grouped_selected_attention(
                q[:, start:end, :],
                k[:, :stop, :],
                v[:, :stop, :],
                indices,
                pos_chunk,
                module.scaling,
            )
            if self.method in ("learned_v2", "hier_v2") and self.learned_stack is not None:
                # Free follower cache once last layer in share stride finishes.
                stride = self.learned_stack.cfg.layer_share_stride
                if stride > 1 and ((layer_idx + 1) % stride == 0 or layer_idx + 1 == self.learned_stack.num_layers):
                    self.shared_indices_cache.pop((self.learned_stack.leader_of(layer_idx), prefix + start, prefix + end), None)

        return out.transpose(0, 1)[None].contiguous(), None

    @torch.inference_mode()
    def generate(
        self,
        ids: Tensor,
        method: str,
        budget: int,
        max_new_tokens: int,
        eos_ids: Set[int],
        prefill_chunk: int = 4096,
    ) -> Dict[str, object]:
        if ids.ndim != 2 or ids.shape[0] != 1 or ids.shape[1] < 1 or max_new_tokens < 1:
            raise ValueError("Expected `[1, seq_len]` ids and `max_new_tokens >= 1`")
        prompt_len = int(ids.shape[1])
        generated = []
        cache = None
        begin = time.monotonic()
        with self.bound(method, budget, prompt_len=prompt_len):
            for start in range(0, prompt_len, prefill_chunk):
                res = self.model.model(
                    input_ids=ids[:, start : start + prefill_chunk],
                    past_key_values=cache,
                    use_cache=True,
                )
                cache = res.past_key_values
            logits = self.model.lm_head(res.last_hidden_state[:, -1])
            if ids.is_cuda:
                torch.cuda.synchronize()
            prefill_seconds = time.monotonic() - begin
            decode_begin = time.monotonic()
            for step in range(max_new_tokens):
                if not torch.isfinite(logits).all():
                    raise FloatingPointError("Non-finite logits during BaselineDecodeBinding.generate")
                tok = int(logits.argmax(dim=-1).item())
                generated.append(tok)
                if tok in eos_ids or step + 1 == max_new_tokens:
                    break
                res = self.model.model(
                    input_ids=ids.new_tensor([[tok]]),
                    past_key_values=cache,
                    use_cache=True,
                )
                cache = res.past_key_values
                logits = self.model.lm_head(res.last_hidden_state[:, -1])
            if ids.is_cuda:
                torch.cuda.synchronize()
            decode_seconds = time.monotonic() - decode_begin
            trace = dict(self.trace)
        return {
            "output_ids": generated,
            "stop": "eos" if generated[-1] in eos_ids else "length",
            "prefill_seconds": prefill_seconds,
            "decode_seconds": decode_seconds,
            "seconds": time.monotonic() - begin,
            "prefill_mode": self.prefill_mode,
            "trace": trace,
        }
