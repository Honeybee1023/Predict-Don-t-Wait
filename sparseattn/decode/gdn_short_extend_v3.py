"""CUDA graph capture and replay of the installed SGLang GDN EXTEND implementation."""

from dataclasses import dataclass, field
from types import SimpleNamespace

import torch
import triton
import triton.language as tl


@triton.jit
def _stage(
    qkv,
    a,
    b,
    slot,
    prefix,
    qsl,
    conv_src,
    conv_dst,
    h_src,
    h_dst,
    final_src,
    final_dst,
    buf_qkv,
    buf_a,
    buf_b,
    meta,
    D: tl.constexpr,
    H: tl.constexpr,
    W: tl.constexpr,
    SM0: tl.constexpr,
    SM1: tl.constexpr,
    SA0: tl.constexpr,
    SA1: tl.constexpr,
    SB0: tl.constexpr,
    SB1: tl.constexpr,
    TRACK: tl.constexpr,
    FROM_H: tl.constexpr,
    HEAD_BLOCK: tl.constexpr,
    BLOCK: tl.constexpr,
):
    t, tile = tl.program_id(0), tl.program_id(1)
    d = tile * BLOCK + tl.arange(0, BLOCK)
    tl.store(buf_qkv + t * D + d, tl.load(qkv + t * SM0 + d * SM1, d < D, 0), d < D)
    if tile == 0:
        head = tl.arange(0, HEAD_BLOCK)
        tl.store(
            buf_a + t * H + head,
            tl.load(a + t * SA0 + head * SA1, head < H, 0),
            head < H,
        )
        tl.store(
            buf_b + t * H + head,
            tl.load(b + t * SB0 + head * SB1, head < H, 0),
            head < H,
        )
        if t == 0:
            tl.store(meta, tl.load(slot))
            tl.store(meta + 1, tl.load(prefix))
            tl.store(meta + 2, tl.load(qsl))
            tl.store(meta + 3, tl.load(qsl + 1))
            if TRACK:
                tl.store(meta + 4, tl.load(conv_dst))
                for i in tl.static_range(W):
                    tl.store(meta + 5 + i, tl.load(conv_src + i))
                if FROM_H:
                    tl.store(meta + 5 + W, tl.load(h_dst))
                    tl.store(meta + 6 + W, tl.load(h_src))
                    tl.store(meta + 7 + W, -1)
                else:
                    tl.store(meta + 5 + W, tl.load(final_dst))
                    tl.store(meta + 6 + W, -1)
                    tl.store(meta + 7 + W, tl.load(final_src))
            else:
                tl.store(meta + 4, -1)
                tl.store(meta + 5 + W, -1)


@triton.jit
def _save_conv(qkv, conv, meta, D: tl.constexpr, W: tl.constexpr, BLOCK: tl.constexpr):
    dst = tl.load(meta + 4)
    if dst >= 0:
        in_slot = tl.load(meta)
        prefix = tl.load(meta + 1)
        length = tl.load(meta + 3) - tl.load(meta + 2)
        d = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        conv_ty = conv.dtype.element_ty
        for i in tl.static_range(W):
            t = tl.load(meta + 5 + i)
            in_qkv = (d < D) & (t >= 0) & (t < length)
            prior_pos = W + t
            in_prior = (
                (d < D)
                & (t < 0)
                & (prefix > 0)
                & (in_slot >= 0)
                & (prior_pos >= 0)
                & (prior_pos < W)
            )
            qkv_val = tl.load(qkv + t.to(tl.int64) * D + d, in_qkv, 0).to(conv_ty)
            prior_val = tl.load(
                conv + (in_slot.to(tl.int64) * D + d) * W + prior_pos.to(tl.int64),
                in_prior,
                0,
            ).to(conv_ty)
            val = tl.where(t < 0, prior_val, qkv_val)
            tl.store(conv + (dst.to(tl.int64) * D + d) * W + i, val, d < D)


@triton.jit
def _save_ssm(h, ssm, meta, N: tl.constexpr, W: tl.constexpr, BLOCK: tl.constexpr):
    dst = tl.load(meta + 5 + W)
    if dst >= 0:
        h_idx = tl.load(meta + 6 + W)
        off = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        ssm_ty = ssm.dtype.element_ty
        if h_idx >= 0:
            x = tl.load(h + h_idx.to(tl.int64) * N + off, off < N, 0).to(ssm_ty)
        else:
            src = tl.load(meta + 7 + W)
            x = tl.load(ssm + src.to(tl.int64) * N + off, off < N, 0).to(ssm_ty)
        tl.store(ssm + dst.to(tl.int64) * N + off, x, off < N)


@dataclass
class _Inputs:
    qkv: torch.Tensor
    a: torch.Tensor
    b: torch.Tensor
    query_start_loc: torch.Tensor
    slot: torch.Tensor
    prefix: torch.Tensor
    meta: torch.Tensor
    # FLA's tensor_cache can evict the chunk schedules after capture.
    schedules: tuple
    logged: set = field(default_factory=set)
    output: torch.Tensor | None = None


@dataclass
class _Replay:
    inputs: _Inputs
    graph: torch.cuda.CUDAGraph
    state_ptrs: tuple[int, int]
    has_h: bool = True


# Must stay in exact ascending sync with the captured capacities in
# sparseattn/decode/gdn_short_extend.py:init_graphs().
CAPTURED_CAPACITIES: tuple[int, ...] = (16, 32, 64, 128, 192, 256, 512, 1024, 2048)

_REPLAY_STATS: dict[str, int] = {
    "capacity_lookups": 0,
    "bucket_hits": 0,
    "hits": 0,
    "misses_len": 0,
    "misses_cap": 0,
    "misses_ptr": 0,
    "misses_dtype": 0,
    "misses_track": 0,
    "padded_hits": 0,
    "multi_chunk_padded_hits": 0,
}


def reset_replay_stats() -> None:
    for k in _REPLAY_STATS:
        _REPLAY_STATS[k] = 0


def get_replay_stats() -> dict[str, int | float]:
    out: dict[str, int | float] = dict(_REPLAY_STATS)
    lookups = out["capacity_lookups"]
    out["bucket_hit_rate"] = round(out["bucket_hits"] / lookups, 6) if lookups > 0 else 1.0
    return out


def _chunk_o_block_size(length: int) -> int:
    """Match chunk_fwd_o's BT = min(64, max(16, next_power_of_2(T)))."""
    n = max(1, int(length))
    np2 = 1 << (n - 1).bit_length()
    return min(64, max(16, np2))


def select_capacity(
    length: int,
    capacities: tuple[int, ...] = CAPTURED_CAPACITIES,
) -> int:
    """Return the smallest captured bucket capacity >= length.

    For 1 <= length <= max(capacities), this ALWAYS returns an element of
    `capacities`, avoiding bucket-lookup misses on intermediate chunk counts
    such as 257..448, 513..960, and 1025..1984.

    Padding safety (verified against SGLang's TritonGDNKernel / FLA kernels):
    - `_stage` writes exact `query_start_loc = [0, length]` into `io.meta[2:4]`.
    - `causal_conv1d_fwd` (varlen) reads `seqlen = qsl[1] - qsl[0] = length` and
      updates `conv_states` from the exact trailing `W` tokens of `0..length-1`.
    - `chunk_local_cumsum`, `chunk_gated_delta_rule_fwd_kkt_solve_kernel`,
      `recompute_w_u_fwd_kernel`, and `chunk_fwd_kernel_o` all compute `T = eos - bos
      = length` and early-return or mask all loads/stores with `o_t < T`.
    - `chunk_gated_delta_rule_fwd_kernel_h_blockdim64` computes `T = eos - bos = length`
      and `NT = cdiv(T, 64)` dynamically on GPU, looping exactly `NT` times and
      writing `h[0..NT-1]` plus the exact final state at `length - 1` into `ssm[slot]`.
    - `chunk_fwd_o` tile width `BT` is identical (`16` for <=16, `32` for <=32, `64`
      for >=33), and `NT_BUCKET == 0` for all `cap <= 2048`.
    """
    if not capacities:
        raise ValueError("capacities must be non-empty")
    n = int(length)
    for cap in capacities:
        if n <= cap:
            return cap
    return (n + 63) // 64 * 64


def verify_capacity_invariants(
    capacities: tuple[int, ...] = CAPTURED_CAPACITIES,
) -> None:
    """Verify that `select_capacity` maps every 1..max(capacities) safely to a captured bucket."""
    if not capacities:
        raise ValueError("capacities must be non-empty")
    prev = 0
    for cap in capacities:
        if cap <= prev:
            raise ValueError(f"capacities must be strictly increasing positive ints, got {capacities}")
        if cap > 64 and cap % 64 != 0:
            raise ValueError(f"captured capacity > 64 must be a multiple of 64, got {cap}")
        prev = cap
    for req in (16, 32, 64):
        if req not in capacities:
            raise ValueError(f"capacities must include {req} to preserve chunk_fwd_o BT specialization")
    max_cap = capacities[-1]
    cap_set = set(capacities)
    for length in range(1, max_cap + 1):
        cap = select_capacity(length, capacities)
        if cap not in cap_set or cap < length:
            raise AssertionError(f"length={length} mapped to invalid cap={cap} (not in {capacities})")
        if _chunk_o_block_size(length) != _chunk_o_block_size(cap):
            raise AssertionError(
                f"chunk_fwd_o BT mismatch for length={length} (BT={_chunk_o_block_size(length)}) "
                f"vs cap={cap} (BT={_chunk_o_block_size(cap)})"
            )
        if (length + 63) // 64 > (cap + 63) // 64:
            raise AssertionError(f"chunk count exceeds cap for length={length}, cap={cap}")
        if cap <= 2048 and ((length + 63) // 64 > 32 or (cap + 63) // 64 > 32):
            raise AssertionError(f"NT_BUCKET invariant violated for length={length}, cap={cap}")


verify_capacity_invariants(CAPTURED_CAPACITIES)


def _capacity(length: int) -> int:
    _REPLAY_STATS["capacity_lookups"] += 1
    cap = select_capacity(length, CAPTURED_CAPACITIES)
    if 0 < length <= CAPTURED_CAPACITIES[-1]:
        _REPLAY_STATS["bucket_hits"] += 1
    else:
        _REPLAY_STATS["misses_len"] += 1
    return cap


def _make_inputs(layer, capacity):
    try:
        from sglang.kernels.ops.attention.fla.index import (
            prepare_chunk_indices,
            prepare_chunk_offsets,
            prepare_lens,
        )
    except ImportError:
        prepare_chunk_indices = None
        prepare_chunk_offsets = None
        prepare_lens = None

    weight = layer.conv_weights
    # Live slot, prefix, query bounds, conv destination/token indices,
    # then SSM destination, h source, and final source.
    width = weight.shape[1] - 1
    meta = torch.full((8 + width,), -1, device=weight.device, dtype=torch.int32)
    meta[:4] = torch.tensor([0, 0, 0, capacity], device=weight.device)
    qsl = meta[2:4]
    if prepare_lens is not None:
        schedules = (
            prepare_lens(qsl),
            prepare_chunk_indices(qsl, 64),
            prepare_chunk_indices(qsl, min(capacity, 64)),
            prepare_chunk_offsets(qsl, 64),
        )
    else:
        schedules = ()
    a = weight.new_zeros((capacity, layer.num_v_heads))
    return _Inputs(
        weight.new_zeros((capacity, weight.shape[0])),
        a,
        torch.zeros_like(a),
        qsl,
        meta[:1],
        meta[1:2],
        meta,
        schedules,
    )


def _capture(orig, backend, layer, inputs, pool):
    """Capture native EXTEND and checkpoint copies into the shared graph pool."""
    capacity = inputs.qkv.shape[0]
    metadata = SimpleNamespace(
        query_start_loc=inputs.query_start_loc,
        mamba_cache_indices=inputs.slot,
        retrieve_next_token=None,
        retrieve_next_sibling=None,
        retrieve_parent_token=None,
        has_mamba_track_mask=False,
        state_checkpoint_cu_starts=None,
        num_state_checkpoints=0,
        state_checkpoint_every_n_tokens=None,
    )
    batch = SimpleNamespace(
        forward_mode=SimpleNamespace(is_target_verify=lambda: False),
        extend_prefix_lens=inputs.prefix,
        extend_seq_lens_cpu=[capacity],
    )
    intermediate = []

    def extend(**kwargs):
        result = backend.kernel_dispatcher.extend(**kwargs)
        h_state = (
            result[2]
            if (isinstance(result, (tuple, list)) and len(result) > 2)
            else None
        )
        intermediate[:] = [h_state]
        return result

    capture_backend = SimpleNamespace(
        forward_metadata=metadata,
        req_to_token_pool=backend.req_to_token_pool,
        kernel_dispatcher=SimpleNamespace(extend=extend),
    )
    state = backend.req_to_token_pool.mamba2_layer_cache(layer.layer_id)
    conv, ssm = state.conv[0], state.temporal
    saved_conv, saved_ssm = conv[0].clone(), ssm[0].clone()
    graph = torch.cuda.CUDAGraph()
    try:

        def body():
            width = conv.shape[-1]
            dim = inputs.qkv.shape[-1]
            _save_conv[(triton.cdiv(dim, 128),)](
                inputs.qkv, conv, inputs.meta, dim, width, 128
            )
            out = orig(capture_backend, layer, batch, inputs.qkv, inputs.a, inputs.b)
            n = ssm[0].numel()
            h_buf = intermediate[0] if (intermediate and intermediate[0] is not None) else ssm
            _save_ssm[(triton.cdiv(n, 512),)](
                h_buf, ssm, inputs.meta, n, width, 512
            )
            return out

        warm = body()
        if inputs.output is None:
            inputs.output = torch.empty_like(warm)
        with torch.cuda.graph(graph, pool=pool):
            inputs.output.copy_(body())
    finally:
        conv[0].copy_(saved_conv)
        ssm[0].copy_(saved_ssm)
    has_h = bool(intermediate and intermediate[0] is not None)
    return _Replay(inputs, graph, (conv.data_ptr(), ssm.data_ptr()), has_h=has_h)


def _has_initial_state(batch) -> bool:
    """Return True iff the singleton extend batch carries a prior prefix state."""
    prefix_cpu = getattr(batch, "extend_prefix_lens_cpu", None)
    if prefix_cpu is not None and len(prefix_cpu) > 0:
        return int(prefix_cpu[0]) > 0
    prefix_t = getattr(batch, "extend_prefix_lens", None)
    if prefix_t is not None and prefix_t.numel() > 0:
        return bool((prefix_t > 0).all().item())
    return False


def _conv_indices_in_bounds(
    md,
    batch,
    slot,
    conv_indices,
    length: int,
    conv_width: int,
) -> bool:
    """Return True iff every tracked conv token index can be satisfied safely by `_save_conv`.

    - Indices in `[0, length)` read directly from staged `qkv[t]`.
    - Negative indices in `[-W, -1]` read prior prefix taps `conv[in_slot, :, W + t]`,
      which is valid only when `has_initial_state` (`prefix > 0`) and `in_slot >= 0`.
    - Any index `>= length` or `< -W`, or any negative index without a valid prior state,
      falls back to eager `orig(...)`.
    Caches the check on `md` for CUDA tensors so a 48-layer forward syncs at most once.
    """
    is_cuda = bool(getattr(conv_indices, "is_cuda", False))
    prefix_cpu = getattr(batch, "extend_prefix_lens_cpu", None)
    prefix_key = (
        ("cpu", int(prefix_cpu[0]))
        if (prefix_cpu is not None and len(prefix_cpu) > 0)
        else (
            "t",
            id(getattr(batch, "extend_prefix_lens", None)),
            getattr(getattr(batch, "extend_prefix_lens", None), "_version", None),
        )
    )
    cache_key = (
        id(conv_indices),
        getattr(conv_indices, "_version", None),
        id(slot),
        getattr(slot, "_version", None),
        prefix_key,
        int(length),
        int(conv_width),
    )
    if is_cuda:
        cached = getattr(md, "_gdn_short_extend_conv_idx_ok", None)
        if cached is not None and cached[0] == cache_key:
            return bool(cached[1])
    if bool(((conv_indices >= 0) & (conv_indices < length)).all().item()):
        ok = True
    elif not bool(((conv_indices >= -conv_width) & (conv_indices < length)).all().item()):
        ok = False
    else:
        slot_ok = slot is not None and slot.numel() == 1 and bool((slot >= 0).all().item())
        ok = bool(slot_ok and _has_initial_state(batch))
    if is_cuda:
        try:
            md._gdn_short_extend_conv_idx_ok = (cache_key, ok)
        except Exception:
            pass
    return ok


@torch.inference_mode()
def _replay(cap, backend, layer, batch, mq, a, b, length):
    md = backend.forward_metadata
    state = backend.req_to_token_pool.mamba2_layer_cache(layer.layer_id)
    conv, ssm = state.conv[0], state.temporal
    if cap.state_ptrs != (conv.data_ptr(), ssm.data_ptr()):
        _REPLAY_STATS["misses_ptr"] += 1
        return None
    io = cap.inputs
    cap_len = int(io.qkv.shape[0])
    if length <= 0 or length > cap_len:
        _REPLAY_STATS["misses_cap"] += 1
        return None
    if mq.dtype != io.qkv.dtype or a.dtype != io.a.dtype or b.dtype != io.b.dtype:
        _REPLAY_STATS["misses_dtype"] += 1
        return None
    # `_capture` hardcodes `num_state_checkpoints=0` and `state_checkpoint_cu_starts=None`,
    # so any request using FlashInfer/multi-checkpoint state tracking must fall back to eager.
    num_ckpt = getattr(md, "num_state_checkpoints", 0)
    if (num_ckpt is not None and int(num_ckpt) > 0) or (
        getattr(md, "state_checkpoint_cu_starts", None) is not None
    ):
        _REPLAY_STATS["misses_track"] += 1
        return None
    # Stage this call's values and the native backend's selected indices.
    # Each singleton tracks either one h or one final state, or neither.
    slot = md.mamba_cache_indices
    track = md.has_mamba_track_mask
    from_h = track and md.track_ssm_h_src.numel() == 1
    if from_h and not getattr(cap, "has_h", True):
        _REPLAY_STATS["misses_track"] += 1
        return None
    conv_width = int(conv.shape[-1])
    if track and (
        md.track_ssm_h_src.numel() + md.track_ssm_final_src.numel() != 1
        or md.track_conv_indices.numel() != conv_width
        or md.conv_states_mask_indices.numel() != 1
        or not _conv_indices_in_bounds(
            md, batch, slot, md.track_conv_indices, length, conv_width
        )
    ):
        _REPLAY_STATS["misses_track"] += 1
        return None
    _stage[(length, triton.cdiv(mq.shape[1], 256))](
        mq,
        a,
        b,
        slot,
        batch.extend_prefix_lens,
        md.query_start_loc,
        md.track_conv_indices if track else slot,
        md.conv_states_mask_indices if track else slot,
        md.track_ssm_h_src if from_h else slot,
        md.track_ssm_h_dst if from_h else slot,
        md.track_ssm_final_src if track and not from_h else slot,
        md.track_ssm_final_dst if track and not from_h else slot,
        io.qkv,
        io.a,
        io.b,
        io.meta,
        mq.shape[1],
        a.shape[1],
        conv.shape[-1],
        *mq.stride(),
        *a.stride(),
        *b.stride(),
        track,
        from_h,
        triton.next_power_of_2(a.shape[1]),
        256,
    )
    cap.graph.replay()
    _REPLAY_STATS["hits"] += 1
    if length < cap_len:
        _REPLAY_STATS["padded_hits"] += 1
        if (length + 63) // 64 < (cap_len + 63) // 64:
            _REPLAY_STATS["multi_chunk_padded_hits"] += 1
    return io.output[:, :length].clone()
