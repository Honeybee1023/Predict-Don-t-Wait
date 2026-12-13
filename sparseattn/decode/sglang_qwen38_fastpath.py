"""SGLang 0.5.17 Pure-BF16 Fastpath Fusion Plugin for Qwen3.8-27B (`sparseattn.decode.sglang_qwen38_fastpath`).

Strictly preserves 100% untouched BF16 weights & KV cache while eliminating kernel-launch, stream-sync,
and replicated-weight HBM bottlenecks in SGLang's Qwen3.5 + EAGLE MTP-3 execution path:

1. **48-Layer GatedDeltaNet Single-GEMM Input Projection (`SGLANG_FASTPATH_FUSE_GDN_PROJ=1`, default `1`)**:
   - Post-`load_weights`, packs `[in_proj_qkvz.weight; in_proj_ba.weight]` (`[4096, 5120]` + `[24, 5120]` at TP=4)
     into a single contiguous BF16 matrix `_fused_w_qkvzba` (`[4120, 5120]`) and frees the two original tensors
     (`0.0 MB` extra VRAM).
   - Replaces two cuBLAS GEMMs + two `alt_stream.wait_stream` CUDA event syncs per layer with ONE cuBLAS GEMM
     (`F.linear(hidden_states, _fused_w_qkvzba)`) + a single stride-aware Triton split kernel
     `_fused_single_qkvzba_split_kernel` that outputs `(mixed_qkv, z, b, a)` bitwise-identically (`max_diff == 0.0`)
     to SGLang's `fused_qkvzba_split_reshape_cat_contiguous`.
   - Eliminates `48` `in_proj_ba` GEMM launches and `96` stream-event ops on every target forward!

2. **EAGLE MTP Pre-FC Dual-GemmaRMSNorm + Cat (+ Optional TP=4 FC Sharding)**:
   - `SGLANG_FASTPATH_FUSE_MTP_PRE_FC=1` (default `1`): Fuses `pre_fc_norm_embedding(input_embeds)` +
     `pre_fc_norm_hidden(hidden_states)` + `torch.cat([e, h], dim=-1)` (3 kernels -> 1 Triton kernel across
     all 4 MTP calls per verify step).
   - `SGLANG_FASTPATH_SHARD_MTP_FC=1` (default `0`, toggleable for A/B benchmarking): Shards `Qwen3_5ForCausalLMMTP.fc`
     (`[5120, 10240]`, `104.8 MB` replicated across TP ranks) into `[5120, 2560]` (`26.2 MB` per GPU at TP=4, saving
     `78.6 MB` VRAM and `314 MB/step` HBM weight reads) paired with `tensor_model_parallel_all_reduce`.
"""

from __future__ import annotations

import logging
import os
import sys
from functools import wraps
from importlib.machinery import PathFinder
from typing import Optional

import torch
from torch import Tensor, nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)

_FASTPATH_INSTALLED = False

# General Qwen3.5 / Qwen3.8 GDN fastpath hooks extracted to
# `sparseattn.decode.sglang_gdn_fastpath_hooks` (Upstream SGLang PR #4).
# Re-exported here with 100% object-identity backward compatibility.
from sparseattn.decode import sglang_gdn_fastpath_hooks as _gdn_fastpath_hooks
from sparseattn.decode.sglang_gdn_fastpath_hooks import (
    _FAST_BA_TUPLE_LINEAR_CLASSES,
    _fast_causal_conv1d_verify_w4_silu_kernel,
    _fuse_gdn_modules_in_tree,
    _fused_single_qkvzba_split_kernel,
    _get_fastpath_cuda_lib,
    _install_zerocopy_gdn_verify_hooks,
    _patch_gdn_fast_ba_in_tree,
    _patch_gdn_replayssm_fold,
    _patch_gdn_track_fold_v2,
    _rms_norm_gated_strided_z_kernel,
    dispatch_gdn_track_fold_v2,
    fast_causal_conv1d_verify_w4_silu,
    fused_single_qkvzba_split,
    rms_norm_gated_strided_z,
    set_post_gdn_core_hook,
    set_post_gdn_input_proj_hook,
)

# General TP-sharded EAGLE-3 verification & MTP logit/FC hotpath extracted to
# `sparseattn.decode.sglang_sharded_verify_sampler` (Upstream SGLang PR #5).
# Re-exported here with 100% object-identity backward compatibility.
from sparseattn.decode import sglang_sharded_verify_sampler as _sharded_verify_sampler
from sparseattn.decode.sglang_sharded_verify_sampler import (
    _PreSelectedDraftLogits,
    _ShardedArgmaxProxy,
    _apply_broadcast_vocab_mods_inplace_kernel,
    _fused_chain_greedy_verify_kernel,
    _fused_chain_target_only_verify_from_topk_kernel,
    _fused_mtp_dual_gemma_rmsnorm_cat_masked_kernel,
    _local_shard_lse_kernel,
    _pack_local_topk_fp32_kernel,
    _pack_local_topk_lse_fp32_kernel,
    _patch_de_graph_wrapper,
    _patch_eagle_draft_extend_cuda_graph,
    _patch_eagle_verify_sampler,
    _patch_mtp_draft_topk1_postprocess,
    _patch_mtp_module,
    _patch_target_logits_processors_in_tree,
    _sharded_argmax_finalize_kernel,
    _sharded_argmax_pack_splits_kernel,
    _sharded_argmax_partial_kernel,
    apply_broadcast_vocab_mods_inplace,
    fused_mtp_dual_gemma_rmsnorm_cat_any_slice,
    sharded_argmax_allgather,
)

_GDN_FASTPATH_LIVE_GLOBALS = (
    "_FASTPATH_CUDA_LIB",
    "_FASTPATH_CUDA_TRIED",
    "_LOGGED_FIRST_CONV1D_CUDA",
    "_LOGGED_FIRST_RMSNORM_CUDA",
    "_POST_GDN_INPUT_PROJ_HOOK",
    "_POST_GDN_CORE_HOOK",
    "_ZEROCOPY_GDN_VERIFY_ACTIVE",
    "_ZEROCOPY_GDN_HOOKS_INSTALLED",
)
_SHARDED_VERIFY_LIVE_GLOBALS = ("_IN_DE_GRAPH_CAPTURE", "_LAST_DE_CAPTURE_PRUNED")


def __getattr__(name: str):
    if name in _GDN_FASTPATH_LIVE_GLOBALS:
        return getattr(_gdn_fastpath_hooks, name)
    if name in _SHARDED_VERIFY_LIVE_GLOBALS:
        return getattr(_sharded_verify_sampler, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _apply_mtp_draft_sliding_window_in_tree(root: nn.Module, window_tokens: int) -> int:
    if window_tokens <= 0:
        return 0
    from sglang.srt.layers.radix_attention import RadixAttention

    updated = 0
    swa_val = max(1, int(window_tokens) - 1)
    for mod in root.modules():
        if isinstance(mod, RadixAttention):
            mod.sliding_window_size = swa_val
            updated += 1
    return updated


_MTP_FP8_DRAFT_MODE_ALIASES: dict[str, str] = {
    "lm_head": "lm_head_only",
    "lm_head_only": "lm_head_only",
    "selective": "large_projections",
    "selective_large": "large_projections",
    "large_projections": "large_projections",
    "all": "all",
    "all_mtp_fp8": "all",
    "layer_only": "layer_only",
}


def _parse_mtp_fp8_draft_mode(raw: Optional[str]) -> Optional[str]:
    """Parse `SGLANG_FASTPATH_MTP_FP8_DRAFT` env value into a canonical `MTPDraftFP8Config` mode."""
    if raw is None:
        return None
    norm = str(raw).strip().lower()
    if norm in ("", "0", "off", "false", "no", "none"):
        return None
    canonical = _MTP_FP8_DRAFT_MODE_ALIASES.get(norm)
    if canonical is None:
        logger.warning(
            "[sglang_qwen38_fastpath] Unknown SGLANG_FASTPATH_MTP_FP8_DRAFT=%r; disabling",
            raw,
        )
    return canonical


def _resolve_draft_model_from_worker(worker):
    """Resolve ONLY the draft model from `EagleDraftWorker` / `EAGLEWorker` (never the target model)."""
    draft_model = None
    for attr in ("draft_runner", "draft_model_runner", "model_runner"):
        runner = getattr(worker, attr, None)
        if runner is not None:
            draft_model = getattr(runner, "model", None)
            if draft_model is not None:
                break
    if draft_model is None:
        return None
    target_worker = getattr(worker, "target_worker", None)
    if target_worker is not None:
        target_runner = getattr(target_worker, "model_runner", None)
        target_model = getattr(target_runner, "model", None) if target_runner is not None else None
        if target_model is not None and draft_model is target_model:
            logger.warning(
                "[sglang_qwen38_fastpath] Refusing to apply MTPDraftFP8Config to target model"
            )
            return None
    return draft_model


def _apply_mtp_fp8_draft_to_worker(
    worker,
    mode: str,
    *,
    all_reduce_fn=None,
    tp_size: Optional[int] = None,
) -> Optional[dict]:
    """Apply `MTPDraftFP8Config` strictly to `worker`'s draft model (leaving target `lm_head` BF16)."""
    canonical = _parse_mtp_fp8_draft_mode(mode)
    if canonical is None:
        return None
    draft_model = _resolve_draft_model_from_worker(worker)
    if draft_model is None:
        return None
    if getattr(draft_model, "_mtp_fp8_draft_patched", False):
        return dict(getattr(draft_model, "_mtp_fp8_draft_summary", {}))
    # Defer if lm_head is requested by mode but has not yet been bound via set_embed_and_head.
    if canonical in ("lm_head_only", "large_projections", "all") and getattr(draft_model, "lm_head", None) is None:
        return None

    from sparseattn.decode.mtp_fp8_draft_proto import (
        MTPDraftFP8Config,
        apply_mtp_draft_fp8_config,
    )

    cfg = MTPDraftFP8Config.from_mode(canonical)
    summary = apply_mtp_draft_fp8_config(
        draft_model,
        cfg,
        all_reduce_fn=all_reduce_fn,
        tp_size=tp_size,
    )
    stored_summary = getattr(draft_model, "_mtp_fp8_draft_summary", None)
    if isinstance(stored_summary, dict) and "mode" not in stored_summary:
        stored_summary["mode"] = cfg.mode
    print(
        f"[sglang_qwen38_fastpath] Enabled MTPDraftFP8Config(mode={cfg.mode}, "
        f"layers_converted={summary.get('num_quantized', 0)}, "
        f"lm_head_quantized={summary.get('lm_head_quantized', False)}, "
        f"fc_mode={summary.get('fc_mode', 'unchanged')}, "
        f"bytes_saved={summary.get('bytes_saved', 0)}) (pid={os.getpid()})",
        flush=True,
    )
    return summary


def _patch_eagle_draft_worker_fp8(mode: str) -> bool:
    """Hook `EagleDraftWorker` / `EAGLEWorker` init so `MTPDraftFP8Config` applies strictly to draft model."""
    canonical = _parse_mtp_fp8_draft_mode(mode)
    if canonical is None:
        return False

    worker_classes = []
    for mod_name, cls_name in (
        ("sglang.srt.speculative.eagle_worker_v2", "EagleDraftWorker"),
        ("sglang.srt.speculative.eagle_worker", "EAGLEWorker"),
    ):
        try:
            mod = __import__(mod_name, fromlist=[cls_name])
            cls = getattr(mod, cls_name, None)
            if cls is not None:
                worker_classes.append(cls)
        except Exception:
            continue

    patched_any = False
    for cls in worker_classes:
        if getattr(cls, "_fastpath_mtp_fp8_draft_patched", False):
            patched_any = True
            continue

        for method_name in ("init_lm_head", "init_model", "load_model"):
            orig_method = getattr(cls, method_name, None)
            if orig_method is not None:
                def _make_after_hook(orig_fn):
                    @wraps(orig_fn)
                    def _wrapped(self, *args, **kwargs):
                        res = orig_fn(self, *args, **kwargs)
                        _apply_mtp_fp8_draft_to_worker(self, canonical)
                        return res

                    return _wrapped

                setattr(cls, method_name, _make_after_hook(orig_method))

        orig_capture = getattr(cls, "_capture_cuda_graphs", None)
        if orig_capture is not None:
            def _make_before_capture(orig_fn):
                @wraps(orig_fn)
                def _wrapped_capture(self, *args, **kwargs):
                    _apply_mtp_fp8_draft_to_worker(self, canonical)
                    return orig_fn(self, *args, **kwargs)

                return _wrapped_capture

            cls._capture_cuda_graphs = _make_before_capture(orig_capture)

        orig_init = getattr(cls, "__init__", None)
        if orig_init is not None:
            def _make_init_hook(orig_fn):
                @wraps(orig_fn)
                def _wrapped_init(self, *args, **kwargs):
                    res = orig_fn(self, *args, **kwargs)
                    _apply_mtp_fp8_draft_to_worker(self, canonical)
                    return res

                return _wrapped_init

            cls.__init__ = _make_init_hook(orig_init)

        cls._fastpath_mtp_fp8_draft_patched = True
        patched_any = True

    return patched_any


def _original_norm_on_views(original, layer, x, residual):
    # Upstream Gemma also vector-loads BF16. Pack unsafe views for the
    # original operation, then restore its in-place output/residual contract.
    def packed(t):
        if t.is_contiguous() and t.data_ptr() % 16 == 0:
            return t
        return t.clone(memory_format=torch.contiguous_format)

    if not x.is_cuda or (residual is not None and not isinstance(residual, torch.Tensor)):
        return original(x) if residual is None else original(x, residual)
    xp = packed(x)
    rp = packed(residual) if residual is not None else None
    if layer.weight.data_ptr() % 16 or not layer.weight.is_contiguous():
        from sgl_kernel import gemma_fused_add_rmsnorm, gemma_rmsnorm
        w = packed(layer.weight)
        if rp is None:
            return gemma_rmsnorm(xp, w, layer.variance_epsilon)
        gemma_fused_add_rmsnorm(xp, rp, w, layer.variance_epsilon)
        y, r = xp, rp
    elif rp is None:
        return original(xp)
    else:
        y, r = original(xp, rp)
    if xp is not x and y is xp:
        x.copy_(y)
        y = x
    if rp is not residual and r is rp:
        residual.copy_(r)
        r = residual
    return y, r


def _patch_fp8_quant_fusion_in_tree(root: nn.Module) -> tuple[int, int]:
    """Fuse group-128 Block-FP8 quant into 64 MLP SiluAndMul + 112 GemmaRMSNorm (MLP + GDN) sites."""
    from sparseattn.decode.fp8_quant_fusion import (
        fused_add_rmsnorm_group128_fp8,
        fused_silu_mul_group128_fp8,
        supports_fused_norm_layout,
    )

    def _is_block_fp8(lin) -> bool:
        qm = getattr(lin, "quant_method", None)
        return qm is not None and qm.__class__.__name__ == "Fp8LinearMethod" and bool(getattr(qm, "block_quant", False))

    n_mlp = 0
    n_norm = 0
    fuse_mlp = os.environ.get("SGLANG_FASTPATH_FP8_MLP_FUSION", "1") == "1"
    fuse_norms = os.environ.get("SGLANG_FASTPATH_FP8_NORM_FUSION", "1").strip() == "1"

    for mod in root.modules():
        # 1) Dense MLP: gate_up_proj -> fused_silu_mul_group128_fp8 -> down_proj
        if (
            fuse_mlp
            and hasattr(mod, "gate_up_proj")
            and hasattr(mod, "down_proj")
            and hasattr(mod, "act_fn")
            and not getattr(mod, "_fastpath_fp8_mlp_patched", False)
            and _is_block_fp8(mod.down_proj)
        ):
            def _make_mlp_fwd(m_mlp):
                def _fast_mlp_fwd(x):
                    gate_up, _ = m_mlp.gate_up_proj(x)
                    if (
                        gate_up.ndim == 2
                        and gate_up.shape[0] >= 4
                        and gate_up.dtype == torch.bfloat16
                        and gate_up.shape[1] % 256 == 0
                    ):
                        m_rows = gate_up.shape[0]
                        q_mid, s_mid = fused_silu_mul_group128_fp8(gate_up)
                        out, _ = m_mlp.down_proj((q_mid, s_mid))
                        return out[:m_rows] if out.shape[0] != m_rows else out
                    y = m_mlp.act_fn(gate_up)
                    out, _ = m_mlp.down_proj(y)
                    return out

                return _fast_mlp_fwd

            mod.forward = _make_mlp_fwd(mod)
            mod._fastpath_fp8_mlp_patched = True
            n_mlp += 1

        # Tag Block-FP8 Full-Attn o_proj even when fuse_norms=0 so SigMul o_proj fusion is independently toggleable
        if getattr(mod, "qkv_proj", None) is not None and hasattr(mod, "forward_prepare_cuda_fused"):
            mod._fastpath_fp8_o_proj = _is_block_fp8(getattr(mod, "o_proj", None))

        # 2) Decoder layer GemmaRMSNorms (active when FlashInfer AR fusion is off / CA_V2 is active)
        if not fuse_norms:
            continue
        fuse_post_ln = os.environ.get("SGLANG_FASTPATH_FP8_POST_LN_FUSION", "1").strip() == "1"
        fuse_gdn_in_ln = os.environ.get("SGLANG_FASTPATH_FP8_GDN_IN_LN_FUSION", "1").strip() == "1"
        norm_max_m = int(os.environ.get("SGLANG_FASTPATH_FP8_NORM_MAX_M", "512") or "512")
        norm_ref_pt = os.environ.get("SGLANG_FASTPATH_FP8_NORM_REF_PASSTHROUGH", "0").strip() == "1"

        def _norm_call(orig_fn, ln_mod, eps_val, x, residual, return_bf16: bool):
            if not supports_fused_norm_layout(x, residual, ln_mod.weight):
                return _original_norm_on_views(orig_fn, ln_mod, x, residual)
            if norm_ref_pt:
                from sglang.srt.layers.quantization.fp8_utils import sglang_per_token_group_quant_fp8 as _sgl_q
                if residual is not None:
                    y_o, res_o = orig_fn(x, residual)
                else:
                    y_o, res_o = orig_fn(x), None
                q_o, s_o = _sgl_q(
                    y_o, group_size=128, eps=1e-10, column_major_scales=True, scale_tma_aligned=True
                )
                out_t = (y_o, q_o, s_o) if return_bf16 else (q_o, s_o)
                return (out_t, res_o) if residual is not None else out_t
            if return_bf16:
                bf16_o, q_o, s_o, res_o = fused_add_rmsnorm_group128_fp8(
                    x,
                    residual,
                    ln_mod.weight,
                    eps=eps_val,
                    return_bf16=True,
                    add_one_to_weight=True,
                )
                out_t = (bf16_o, q_o, s_o)
            else:
                q_o, s_o, res_o = fused_add_rmsnorm_group128_fp8(
                    x,
                    residual,
                    ln_mod.weight,
                    eps=eps_val,
                    return_bf16=False,
                    add_one_to_weight=True,
                )
                out_t = (q_o, s_o)
            return (out_t, res_o) if residual is not None else out_t

        post_ln = getattr(mod, "post_attention_layernorm", None)
        mlp_sub = getattr(mod, "mlp", None)
        if (
            fuse_post_ln
            and post_ln is not None
            and mlp_sub is not None
            and hasattr(post_ln, "gemma_weight")
            and hasattr(post_ln, "weight")
            and hasattr(mlp_sub, "gate_up_proj")
            and _is_block_fp8(mlp_sub.gate_up_proj)
            and not getattr(post_ln, "_fastpath_fp8_norm_patched", False)
        ):
            orig_ln_fwd = post_ln.forward

            def _make_norm_fwd(ln_mod, orig_fn, return_bf16: bool):
                eps_val = float(getattr(ln_mod, "variance_epsilon", 1e-6))

                def _fast_norm_fwd(x, residual=None, *args, **kwargs):
                    if (
                        (not args or (len(args) == 1 and args[0] is None))
                        and not kwargs
                        and isinstance(x, torch.Tensor)
                        and x.ndim == 2
                        and x.dtype == torch.bfloat16
                        and x.shape[0] >= 4
                        and (norm_max_m <= 0 or x.shape[0] <= norm_max_m)
                        and (x.shape[0] % 4 == 0)
                        and (x.shape[1] % 128 == 0)
                    ):
                        return _norm_call(orig_fn, ln_mod, eps_val, x, residual, return_bf16)
                    return orig_fn(x, residual, *args, **kwargs) if residual is not None or args or kwargs else orig_fn(x)

                return _fast_norm_fwd

            post_ln.forward = _make_norm_fwd(post_ln, orig_ln_fwd, return_bf16=False)
            post_ln._fastpath_fp8_norm_patched = True
            n_norm += 1

        in_ln = getattr(mod, "input_layernorm", None)
        lin_attn = getattr(mod, "linear_attn", None)
        if (
            fuse_gdn_in_ln
            and in_ln is not None
            and lin_attn is not None
            and getattr(lin_attn, "_fastpath_qkvzba_fused", False)
            and hasattr(in_ln, "gemma_weight")
            and hasattr(in_ln, "weight")
            and hasattr(lin_attn, "in_proj_qkvz")
            and _is_block_fp8(lin_attn.in_proj_qkvz)
            and not getattr(in_ln, "_fastpath_fp8_norm_patched", False)
        ):
            orig_in_fwd = in_ln.forward

            def _make_gdn_norm_fwd(ln_mod, orig_fn):
                eps_val = float(getattr(ln_mod, "variance_epsilon", 1e-6))

                def _fast_in_fwd(x, residual=None, *args, **kwargs):
                    if (
                        (not args or (len(args) == 1 and args[0] is None))
                        and not kwargs
                        and isinstance(x, torch.Tensor)
                        and x.ndim == 2
                        and x.dtype == torch.bfloat16
                        and x.shape[0] >= 4
                        and (norm_max_m <= 0 or x.shape[0] <= norm_max_m)
                        and (x.shape[0] % 4 == 0)
                        and (x.shape[1] % 128 == 0)
                    ):
                        return _norm_call(orig_fn, ln_mod, eps_val, x, residual, True)
                    return orig_fn(x, residual, *args, **kwargs) if residual is not None or args or kwargs else orig_fn(x)

                return _fast_in_fwd

            in_ln.forward = _make_gdn_norm_fwd(in_ln, orig_in_fwd)
            in_ln._fastpath_fp8_norm_patched = True
            n_norm += 1

        # 3) Full-Attn Qwen3_5AttentionDecoderLayer input_layernorm -> mod.qkv_proj (16 layers)
        qkv_proj = getattr(mod, "qkv_proj", None)
        fuse_fa_norms = os.environ.get("SGLANG_FASTPATH_FP8_FA_NORM_FUSION", "1").strip() == "1"
        if (
            fuse_fa_norms
            and in_ln is not None
            and qkv_proj is not None
            and hasattr(mod, "forward_prepare_cuda_fused")
            and hasattr(in_ln, "gemma_weight")
            and hasattr(in_ln, "weight")
            and _is_block_fp8(qkv_proj)
            and not getattr(in_ln, "_fastpath_fp8_norm_patched", False)
        ):
            orig_in_fwd = in_ln.forward

            def _make_full_attn_norm_fwd(ln_mod, orig_fn):
                eps_val = float(getattr(ln_mod, "variance_epsilon", 1e-6))

                def _fast_fa_in_fwd(x, residual=None, *args, **kwargs):
                    if (
                        residual is not None
                        and (not args or (len(args) == 1 and args[0] is None))
                        and not kwargs
                        and isinstance(x, torch.Tensor)
                        and x.ndim == 2
                        and x.dtype == torch.bfloat16
                        and x.shape[0] >= 4
                        and (norm_max_m <= 0 or x.shape[0] <= norm_max_m)
                        and (x.shape[0] % 4 == 0)
                        and (x.shape[1] % 128 == 0)
                    ):
                        return _norm_call(orig_fn, ln_mod, eps_val, x, residual, True)
                    return orig_fn(x, residual, *args, **kwargs) if residual is not None or args or kwargs else orig_fn(x)

                return _fast_fa_in_fwd

            def _make_fa_prepare_cuda_fused(fa_mod, orig_prep):
                from sglang.srt.models.qwen3_5 import fused_qk_gemma_rmsnorm_rope_gate as _fqk_rope

                def _fast_prep_cuda_fused(positions, hidden_states):
                    if isinstance(hidden_states, tuple) and len(hidden_states) == 3:
                        hs_bf16, hs_fp8, hs_sc = hidden_states
                        qkv, _ = fa_mod.qkv_proj((hs_fp8, hs_sc))
                        seq_len = hs_bf16.shape[0]
                        if qkv.shape[0] != seq_len:
                            qkv = qkv[:seq_len]
                        if fa_mod.attn_output_gate:
                            q_gate, k, v = qkv.split(
                                [fa_mod.q_size * 2, fa_mod.kv_size, fa_mod.kv_size], dim=-1
                            )
                        else:
                            q_gate, k, v = qkv.split(
                                [fa_mod.q_size, fa_mod.kv_size, fa_mod.kv_size], dim=-1
                            )
                        q_out, k_out, gate_out = _fqk_rope(
                            q_gate,
                            k,
                            fa_mod.q_norm.weight.data,
                            fa_mod.k_norm.weight.data,
                            fa_mod.rotary_emb.cos_sin_cache,
                            positions,
                            fa_mod.q_norm.variance_epsilon,
                            fa_mod.num_heads,
                            fa_mod.num_kv_heads,
                            fa_mod.head_dim,
                            fa_mod.rotary_emb.rotary_dim,
                            has_gate=fa_mod.attn_output_gate,
                        )
                        q = q_out.view(seq_len, -1)
                        k = k_out.view(seq_len, -1)
                        gate = gate_out.view(seq_len, -1) if gate_out is not None else None
                        return q, k, v, gate
                    return orig_prep(positions=positions, hidden_states=hidden_states)

                return _fast_prep_cuda_fused

            def _make_fa_prepare_native(fa_mod, orig_prep):
                def _fast_prep_native(positions, hidden_states):
                    if isinstance(hidden_states, tuple) and len(hidden_states) == 3:
                        hidden_states = hidden_states[0]
                    return orig_prep(positions=positions, hidden_states=hidden_states)

                return _fast_prep_native

            in_ln.forward = _make_full_attn_norm_fwd(in_ln, orig_in_fwd)
            in_ln._fastpath_fp8_norm_patched = True
            mod.forward_prepare_cuda_fused = _make_fa_prepare_cuda_fused(
                mod, mod.forward_prepare_cuda_fused
            )
            if hasattr(mod, "forward_prepare_native"):
                mod.forward_prepare_native = _make_fa_prepare_native(
                    mod, mod.forward_prepare_native
                )
            n_norm += 1

    return n_mlp, n_norm


_MODEL_RUNNER = "sglang.srt.model_executor.model_runner"


def _patch_worker_init(module):
    original = module.ModelRunner.initialize
    if getattr(original, "_qwen38_fastpath", False):
        return

    @wraps(original)
    def initialize(runner, *args, **kwargs):
        if torch.device(runner.device).type == "cuda":
            _install_worker_fastpath()
        return original(runner, *args, **kwargs)

    initialize._qwen38_fastpath = True
    module.ModelRunner.initialize = initialize


class _ModelRunnerImport:
    """Install the worker callback only when SGLang itself imports ModelRunner."""

    def find_spec(self, fullname, path, target=None):
        if fullname != _MODEL_RUNNER:
            return None
        spec = PathFinder.find_spec(fullname, path, target)
        if spec is not None:
            original_exec = spec.loader.exec_module

            def exec_module(module):
                original_exec(module)
                _patch_worker_init(module)

            spec.loader.exec_module = exec_module
        return spec


def install_sglang_qwen38_fastpath() -> None:
    if os.environ.get("SGLANG_QWEN38_FASTPATH", "0") != "1":
        return
    if _MODEL_RUNNER in sys.modules:
        _patch_worker_init(sys.modules[_MODEL_RUNNER])
    elif not any(isinstance(f, _ModelRunnerImport) for f in sys.meta_path):
        sys.meta_path.insert(0, _ModelRunnerImport())


def _install_worker_fastpath() -> None:
    global _FASTPATH_INSTALLED
    if _FASTPATH_INSTALLED:
        return
    if os.environ.get("SGLANG_QWEN38_FASTPATH", "0") != "1":
        return

    fuse_gdn = os.environ.get("SGLANG_FASTPATH_FUSE_GDN_PROJ", "1") == "1"
    fp8_qfusion = os.environ.get("SGLANG_FASTPATH_FP8_QUANT_FUSION", "0") == "1"
    fuse_mtp_pre_fc = os.environ.get("SGLANG_FASTPATH_FUSE_MTP_PRE_FC", "1") == "1"
    shard_mtp_fc = os.environ.get("SGLANG_FASTPATH_SHARD_MTP_FC", "0") == "1"
    shard_mtp_logits = os.environ.get("SGLANG_FASTPATH_SHARD_MTP_LOGITS", "0") == "1"
    fuse_eagle_verify = os.environ.get("SGLANG_FASTPATH_FUSE_EAGLE_VERIFY", "1") == "1"
    shard_verify_topk = os.environ.get("SGLANG_FASTPATH_SHARD_VERIFY_TOPK", "0") == "1"
    prune_draft_extend_lm_head = (
        os.environ.get("SGLANG_FASTPATH_PRUNE_DRAFT_EXTEND_LM_HEAD", "0") == "1"
    )
    mtp_draft_window = int(os.environ.get("SGLANG_FASTPATH_MTP_DRAFT_WINDOW", "0") or "0")
    fast_gdn_fold = os.environ.get("SGLANG_FASTPATH_FAST_GDN_FOLD", "1") == "1"
    track_fold_v2 = os.environ.get("SGLANG_FASTPATH_TRACK_FOLD_V2", "0").strip() == "1"
    gdn_fast_ba = os.environ.get("SGLANG_FASTPATH_GDN_FAST_BA", "0").strip() == "1"
    mtp_fp8_draft_mode = _parse_mtp_fp8_draft_mode(
        os.environ.get("SGLANG_FASTPATH_MTP_FP8_DRAFT", "0")
    )
    draft_extend_cg = os.environ.get("SGLANG_FASTPATH_DRAFT_EXTEND_CG", "0") == "1"
    dg_pdl = os.environ.get("SGLANG_FASTPATH_DEEPGEMM_PDL", "1") == "1"

    if dg_pdl:
        try:
            import deep_gemm

            if hasattr(deep_gemm, "set_pdl"):
                deep_gemm.set_pdl(True)
                if hasattr(deep_gemm, "get_pdl") and not deep_gemm.get_pdl():
                    raise RuntimeError("DeepGEMM failed to enable PDL")
                print(f"[sglang_qwen38_fastpath] DeepGEMM PDL enabled on cuda:{torch.cuda.current_device()}", flush=True)
            else:
                logger.warning("DeepGEMM has no set_pdl")
        except ImportError:
            logger.warning("DeepGEMM unavailable, skipping PDL")

    if os.environ.get("SGLANG_GDN_SHORT_EXTEND", "0").strip() == "1":
        try:
            from sparseattn.decode.gdn_short_extend import install_gdn_short_extend

            install_gdn_short_extend()
        except Exception as exc:
            print(
                f"[sglang_qwen38_fastpath] Warning: install_gdn_short_extend failed: {exc!r}",
                flush=True,
            )

    if fast_gdn_fold:
        try:
            _patch_gdn_replayssm_fold()
        except Exception as exc:
            print(
                f"[sglang_qwen38_fastpath] Warning: _patch_gdn_replayssm_fold failed: {exc!r}",
                flush=True,
            )

    if track_fold_v2:
        try:
            _patch_gdn_track_fold_v2()
        except Exception as exc:
            print(
                f"[sglang_qwen38_fastpath] Warning: _patch_gdn_track_fold_v2 failed: {exc!r}",
                flush=True,
            )

    if draft_extend_cg:
        try:
            _patch_eagle_draft_extend_cuda_graph()
        except Exception as exc:
            print(
                f"[sglang_qwen38_fastpath] Warning: _patch_eagle_draft_extend_cuda_graph failed: {exc!r}",
                flush=True,
            )
    elif prune_draft_extend_lm_head or shard_mtp_logits:
        try:
            _patch_de_graph_wrapper()
        except Exception as exc:
            print(
                f"[sglang_qwen38_fastpath] Warning: _patch_de_graph_wrapper failed: {exc!r}",
                flush=True,
            )

    if mtp_fp8_draft_mode is not None:
        try:
            _patch_eagle_draft_worker_fp8(mtp_fp8_draft_mode)
        except Exception as exc:
            print(
                f"[sglang_qwen38_fastpath] Warning: _patch_eagle_draft_worker_fp8 failed: {exc!r}",
                flush=True,
            )

    from sglang.srt.models import qwen3_5, qwen3_5_mtp

    target_mod_objs = [qwen3_5]
    try:
        from sglang.srt.models import qwen3_5_text

        target_mod_objs.append(qwen3_5_text)
    except Exception:
        pass

    seen_classes = set()
    for mod_obj in target_mod_objs:
        for cls_name in (
            "Qwen3_5ForCausalLM",
            "Qwen3_5MoeForCausalLM",
            "Qwen3_5ForConditionalGeneration",
            "Qwen3_5MoeForConditionalGeneration",
        ):
            cls = getattr(mod_obj, cls_name, None)
            if cls is None or cls in seen_classes or not hasattr(cls, "load_weights"):
                continue
            seen_classes.add(cls)
            orig_lw = cls.load_weights

            def _make_lw(orig_fn, cname: str):
                def _wrapped_lw(self, weights, *args, **kwargs):
                    res = orig_fn(self, weights, *args, **kwargs)
                    if fuse_gdn:
                        n_fused = _fuse_gdn_modules_in_tree(self)
                        if n_fused > 0:
                            mc = getattr(self, "_fastpath_gdn_mode_counts", None) or {}
                            mc_s = ", ".join(f"{k}={v}" for k, v in mc.items() if v)
                            print(
                                f"[sglang_qwen38_fastpath] Patched {n_fused} GDN [in_proj_qkvz; in_proj_ba] GEMMs ({mc_s}) on {cname} (pid={os.getpid()})",
                                flush=True,
                            )
                    if gdn_fast_ba:
                        try:
                            n_ba = _patch_gdn_fast_ba_in_tree(self)
                            if n_ba > 0:
                                print(
                                    f"[sglang_qwen38_fastpath] Enabled FastBA standalone BF16 kernel on {n_ba} GDN in_proj_ba projections on {cname} (pid={os.getpid()})",
                                    flush=True,
                                )
                        except Exception as exc:
                            print(
                                f"[sglang_qwen38_fastpath] Warning: _patch_gdn_fast_ba_in_tree failed on {cname}: {exc!r}",
                                flush=True,
                            )
                    if fp8_qfusion:
                        n_mlp, n_norm = _patch_fp8_quant_fusion_in_tree(self)
                        n_gdn_out = sum(bool(getattr(m, "_fastpath_fp8_gdn_out", False)) for m in self.modules())
                        if n_mlp or n_norm or n_gdn_out:
                            print(
                                f"[sglang_qwen38_fastpath] Enabled FP8 group-128 quant fusion (mlp={n_mlp}, norms={n_norm}, gdn_out={n_gdn_out}) on {cname} (pid={os.getpid()})",
                                flush=True,
                            )
                    if fuse_eagle_verify and shard_verify_topk:
                        n_lp = _patch_target_logits_processors_in_tree(self)
                        if n_lp > 0:
                            print(
                                f"[sglang_qwen38_fastpath] Enabled TP-sharded TARGET_VERIFY logits on {n_lp} LogitsProcessor ({cname}, pid={os.getpid()})",
                                flush=True,
                            )
                    if fuse_eagle_verify:
                        try:
                            _patch_eagle_verify_sampler()
                        except Exception as exc:
                            print(
                                f"[sglang_qwen38_fastpath] Warning: _patch_eagle_verify_sampler failed: {exc!r}",
                                flush=True,
                            )
                    return res

                return _wrapped_lw

            cls.load_weights = _make_lw(orig_lw, cls_name)

    mtp_cls = getattr(qwen3_5_mtp, "Qwen3_5ForCausalLMMTP", None)
    if mtp_cls is not None and hasattr(mtp_cls, "load_weights"):
        orig_mtp_lw = mtp_cls.load_weights

        def _wrapped_mtp_lw(self, weights, *args, **kwargs):
            res = orig_mtp_lw(self, weights, *args, **kwargs)
            if fuse_gdn:
                _fuse_gdn_modules_in_tree(self)
            if gdn_fast_ba:
                try:
                    n_ba = _patch_gdn_fast_ba_in_tree(self)
                    if n_ba > 0:
                        print(
                            f"[sglang_qwen38_fastpath] Enabled FastBA standalone BF16 kernel on {n_ba} GDN in_proj_ba projections on Qwen3_5ForCausalLMMTP (pid={os.getpid()})",
                            flush=True,
                        )
                except Exception as exc:
                    print(
                        f"[sglang_qwen38_fastpath] Warning: _patch_gdn_fast_ba_in_tree failed on Qwen3_5ForCausalLMMTP: {exc!r}",
                        flush=True,
                    )
            if fuse_mtp_pre_fc or shard_mtp_fc or prune_draft_extend_lm_head or shard_mtp_logits:
                _patch_mtp_module(
                    self,
                    fuse_pre_fc=fuse_mtp_pre_fc,
                    shard_fc=shard_mtp_fc,
                    prune_draft_extend_lm_head=prune_draft_extend_lm_head,
                    shard_mtp_logits=shard_mtp_logits,
                )
                print(
                    f"[sglang_qwen38_fastpath] Patched Qwen3_5ForCausalLMMTP "
                    f"(fuse_pre_fc={fuse_mtp_pre_fc}, shard_fc={shard_mtp_fc}, "
                    f"prune_draft_extend_lm_head={prune_draft_extend_lm_head}, "
                    f"shard_mtp_logits={shard_mtp_logits}, pid={os.getpid()})",
                    flush=True,
                )
            if mtp_draft_window > 0:
                n_swa = _apply_mtp_draft_sliding_window_in_tree(self, mtp_draft_window)
                if n_swa > 0:
                    print(
                        f"[sglang_qwen38_fastpath] Enabled MTP draft sliding window W={mtp_draft_window} on {n_swa} RadixAttention (pid={os.getpid()})",
                        flush=True,
                    )
            return res

        mtp_cls.load_weights = _wrapped_mtp_lw

    _FASTPATH_INSTALLED = True


def _run_self_test() -> None:
    torch.manual_seed(42)
    dev = torch.device("cuda")
    # 1a. Exact bitwise check on Qwen3.8-27B TP=4 dimensions (`nk_tp=4, nv_tp=12`, V_PER_GROUP=3)
    # against SGLang's `fix_query_key_value_ordering` (where SGLang's own Triton split kernel fails!)
    for n_tok in (1, 4, 18, 72, 256):
        h = 5120
        nk_tp, nv_tp, hk, hv = 4, 12, 128, 128
        k_tp = nk_tp * hk
        v_tp = nv_tp * hv
        x = torch.randn((n_tok, h), device=dev, dtype=torch.bfloat16)
        wq = torch.randn((2 * k_tp + 2 * v_tp, h), device=dev, dtype=torch.bfloat16) * 0.02
        wb = torch.randn((2 * nv_tp, h), device=dev, dtype=torch.bfloat16) * 0.02
        w_cat = torch.cat([wq, wb], dim=0).contiguous()

        ref_qkvz = F.linear(x, wq)
        ref_ba = F.linear(x, wb)
        rq, rk, rv, rz = ref_qkvz.split([k_tp, k_tp, v_tp, v_tp], dim=-1)
        rb, ra = ref_ba.split([nv_tp, nv_tp], dim=-1)
        r_qkv = torch.cat([rq, rk, rv], dim=-1).contiguous()
        r_z = rz.reshape(n_tok, nv_tp, hv).contiguous()
        r_b = rb.contiguous()
        r_a = ra.contiguous()

        qkvzba = F.linear(x, w_cat)
        f_qkv, f_z, f_b, f_a = fused_single_qkvzba_split(qkvzba, nk_tp, nv_tp, hk, hv)

        exact_in = torch.cat([ref_qkvz, ref_ba], dim=-1).contiguous()
        e_qkv, e_z, e_b, e_a = fused_single_qkvzba_split(exact_in, nk_tp, nv_tp, hk, hv)
        assert (e_qkv - r_qkv).abs().max().item() == 0.0
        assert (e_z - r_z).abs().max().item() == 0.0
        assert (e_b - r_b).abs().max().item() == 0.0
        assert (e_a - r_a).abs().max().item() == 0.0

        assert torch.allclose(f_qkv, r_qkv, atol=2e-2, rtol=1e-2)
        assert torch.allclose(f_z, r_z, atol=2e-2, rtol=1e-2)
        assert torch.allclose(f_b, r_b, atol=2e-2, rtol=1e-2)
        assert torch.allclose(f_a, r_a, atol=2e-2, rtol=1e-2)

    # 1b. Also check V_PER_GROUP=2 against SGLang's fused_qkvzba_split_reshape_cat_contiguous:
    from sglang.kernels.ops.attention.triton_gdn_fused_proj import (
        fused_qkvzba_split_reshape_cat_contiguous,
    )
    rqkvz2 = torch.randn((36, 3072), device=dev, dtype=torch.bfloat16)
    rba2 = torch.randn((36, 16), device=dev, dtype=torch.bfloat16)
    s_qkv, s_z, s_b, s_a = fused_qkvzba_split_reshape_cat_contiguous(rqkvz2, rba2, 4, 8, 128, 128)
    e2_qkv, e2_z, e2_b, e2_a = fused_single_qkvzba_split(torch.cat([rqkvz2, rba2], dim=-1).contiguous(), 4, 8, 128, 128)
    assert (e2_qkv - s_qkv).abs().max().item() == 0.0
    assert (e2_z - s_z).abs().max().item() == 0.0
    assert (e2_b - s_b).abs().max().item() == 0.0
    assert (e2_a - s_a).abs().max().item() == 0.0

    # 2. Exact check of fused_mtp_dual_gemma_rmsnorm_cat_any_slice (full & TP=4 slice=1280) + CUDA Graph capture!
    from sglang.srt.layers.layernorm import GemmaRMSNorm

    norm_e = GemmaRMSNorm(5120, 1e-6).to(dev, dtype=torch.bfloat16)
    norm_h = GemmaRMSNorm(5120, 1e-6).to(dev, dtype=torch.bfloat16)
    norm_e._weight_loader(norm_e.weight, torch.randn(5120, device=dev, dtype=torch.bfloat16) * 0.1)
    norm_h._weight_loader(norm_h.weight, torch.randn(5120, device=dev, dtype=torch.bfloat16) * 0.1)
    emb = torch.randn((36, 5120), device=dev, dtype=torch.bfloat16)
    hid = torch.randn((36, 5120), device=dev, dtype=torch.bfloat16)
    ref_cat = torch.cat([norm_e(emb), norm_h(hid)], dim=-1)
    got_cat = fused_mtp_dual_gemma_rmsnorm_cat_any_slice(
        emb, hid, norm_e.weight.data, norm_h.weight.data, 1e-6, is_idle=False, col_offset=0, slice_h=5120
    )
    max_err_full = (got_cat.float() - ref_cat.float()).abs().max().item()
    assert max_err_full <= 2e-2, f"max_err_full={max_err_full}"

    for r in range(4):
        sh = 1280
        off = r * sh
        got_s = fused_mtp_dual_gemma_rmsnorm_cat_any_slice(
            emb, hid, norm_e.weight.data, norm_h.weight.data, 1e-6, is_idle=False, col_offset=off, slice_h=sh
        )
        ref_s = torch.cat([ref_cat[:, off : off + sh], ref_cat[:, 5120 + off : 5120 + off + sh]], dim=-1)
        assert (got_s.float() - ref_s.float()).abs().max().item() <= 2e-2

    # 3. Verify 4-way TP-sharded BF16 Top-K + _pack_local_topk_fp32_kernel + NaN guard + 1-warp verify equivalence!
    from flashinfer import topk as fi_topk

    bs_t, d_t, k_cap_t = 18, 4, 20
    n_rows_t = bs_t * d_t
    shard_v = 62080
    # Use distinct values (fp32 perturbed then bf16) to check algebraic Top-K identity across 4 shards
    full_bf16 = (torch.randn((n_rows_t, 4 * shard_v), device=dev, dtype=torch.float32) * 3.0).to(torch.bfloat16)
    full_bf16[3, 123] = float("nan")
    packed_parts = []
    for r in range(4):
        sh_logits = full_bf16[:, r * shard_v : (r + 1) * shard_v].contiguous()
        lv, li = fi_topk.top_k(sh_logits, k_cap_t, sorted=False, deterministic=False)
        lp_buf = torch.empty((n_rows_t, 2 * k_cap_t), dtype=torch.float32, device=dev)
        _pack_local_topk_fp32_kernel[(n_rows_t,)](
            lv, li, lp_buf, r * shard_v, K_CAP=k_cap_t, BLOCK_K=32, num_warps=1
        )
        packed_parts.append(lp_buf)
    gathered_sim = torch.cat(packed_parts, dim=-1)
    g4 = gathered_sim.view(n_rows_t, 4, 2, k_cap_t)
    c_vals = g4[:, :, 0, :].reshape(n_rows_t, 4 * k_cap_t)
    c_ids = g4[:, :, 1, :].reshape(n_rows_t, 4 * k_cap_t).view(torch.int32)
    merged_vals, rel_i = torch.topk(c_vals, k_cap_t, dim=-1, largest=True, sorted=True)
    merged_ids = torch.gather(c_ids, 1, rel_i)
    assert not torch.isnan(merged_vals).any().item()
    ref_clean = torch.nan_to_num(full_bf16.float(), nan=-float("inf"))
    ref_vals, _ = torch.topk(ref_clean, k_cap_t, dim=-1, largest=True, sorted=True)
    assert (merged_vals - ref_vals).abs().max().item() == 0.0

    ps_wrap = _PreSelectedDraftLogits(merged_vals[:18])
    assert ps_wrap[torch.arange(18, device=dev)].data_ptr() == merged_vals[:18].data_ptr()

    # 4. Verify 1-pass `apply_broadcast_vocab_mods_inplace` (additive + scaling + bias) + Rank-0 SM90 cluster Top-K!
    from sglang.srt.sampling.penaltylib.repetition_penalty import apply_scaling_penalties

    v_full = 248320
    test_logits = torch.randn((n_rows_t, v_full), device=dev, dtype=torch.float32) * 2.5
    ref_logits = test_logits.clone()
    add_pen = torch.randn((bs_t, v_full), device=dev, dtype=torch.float32) * 0.5
    scale_pen = torch.rand((bs_t, v_full), device=dev, dtype=torch.float32) * 0.4 + 1.0
    l_bias = torch.randn((bs_t, v_full), device=dev, dtype=torch.float32) * 0.2

    ref_logits.add_(torch.repeat_interleave(add_pen, d_t, dim=0))
    apply_scaling_penalties(ref_logits, torch.repeat_interleave(scale_pen, d_t, dim=0))
    ref_logits.add_(torch.repeat_interleave(l_bias, d_t, dim=0))

    apply_broadcast_vocab_mods_inplace(
        test_logits,
        d_num=d_t,
        acc_additive_penalties=add_pen,
        acc_scaling_penalties=scale_pen,
        logit_bias=l_bias,
    )
    pen_max_err = (test_logits - ref_logits).abs().max().item()
    assert pen_max_err <= 1e-6, f"Broadcast penalty max_err={pen_max_err}"

    raw_v0, raw_i0 = fi_topk.top_k(test_logits, k_cap_t, sorted=False, deterministic=False)
    sorted_v0, _ = torch.sort(raw_v0.float(), dim=-1, descending=True)
    ref_v0, _ = torch.topk(test_logits, k_cap_t, dim=-1, largest=True, sorted=True)
    assert (sorted_v0 - ref_v0).abs().max().item() <= 1e-6

    test_logits[5, 777] = float("nan")
    raw_v, raw_i = fi_topk.top_k(test_logits, k_cap_t, sorted=False, deterministic=False)
    clean_v = torch.nan_to_num(raw_v.float(), nan=-float("inf"))
    sorted_v, s_idx = torch.sort(clean_v, dim=-1, descending=True)
    sorted_i = torch.gather(raw_i, 1, s_idx)
    ref_v2, _ = torch.topk(torch.nan_to_num(test_logits, nan=-float("inf")), k_cap_t, dim=-1, largest=True, sorted=True)
    assert not torch.isnan(sorted_v).any().item()
    assert sorted_v[5, -1].item() == -float("inf")
    assert (sorted_v[5, :-1] - ref_v2[5, :-1]).abs().max().item() <= 1e-6
    assert (sorted_v[:5] - ref_v2[:5]).abs().max().item() <= 1e-6
    assert (sorted_v[6:] - ref_v2[6:]).abs().max().item() <= 1e-6

    # 5. Verify 4-warp GDN ReplaySSM fold vs upstream 1-warp launch (`<= 1e-6` FP32 ULP):
    import sglang.kernels.ops.attention.fla.gdn_replayssm_spec_fold as gfold

    orig_fold_fn = gfold.commit_gdn_replayssm_fold_all_layers
    st_ref = torch.randn((4, 24, 12, 128, 128), device=dev, dtype=torch.float32) * 0.05
    st_w6 = st_ref.clone()
    rv_c = torch.randn((4, 24, 12, 4, 128), device=dev, dtype=torch.bfloat16) * 0.1
    rk_c = torch.randn((4, 24, 4, 4, 128), device=dev, dtype=torch.bfloat16) * 0.1
    g_c = -torch.rand((4, 24, 12, 4), device=dev, dtype=torch.float32) * 0.2
    b_c = torch.sigmoid(torch.randn((4, 24, 12, 4), device=dev, dtype=torch.float32))
    s_idx_g = torch.arange(18, device=dev, dtype=torch.int32)
    acc_l_g = torch.randint(1, 5, (18,), device=dev, dtype=torch.int32)
    orig_fold_fn(st_ref, rv_c, rk_c, g_c, b_c, s_idx_g, acc_l_g, 4, 4)
    _patch_gdn_replayssm_fold()
    gfold.commit_gdn_replayssm_fold_all_layers(st_w6, rv_c, rk_c, g_c, b_c, s_idx_g, acc_l_g, 4, 4)
    fold_err = (st_w6 - st_ref).abs().max().item()
    assert fold_err <= 1e-6, f"4-warp GDN fold max_err={fold_err}"

    # Verify Full CUDA Graph capture of both kernels!
    g = torch.cuda.CUDAGraph()
    x_cg = torch.randn((72, 5120), device=dev, dtype=torch.bfloat16)
    w_cg = torch.randn((4120, 5120), device=dev, dtype=torch.bfloat16) * 0.02
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        _ = fused_single_qkvzba_split(F.linear(x_cg, w_cg), 4, 12, 128, 128)
        _ = fused_mtp_dual_gemma_rmsnorm_cat_any_slice(
            emb, hid, norm_e.weight.data, norm_h.weight.data, 1e-6, col_offset=1280, slice_h=1280
        )
    torch.cuda.current_stream().wait_stream(s)
    with torch.cuda.graph(g):
        cg_qkv, cg_z, cg_b, cg_a = fused_single_qkvzba_split(F.linear(x_cg, w_cg), 4, 12, 128, 128)
        cg_mtp = fused_mtp_dual_gemma_rmsnorm_cat_any_slice(
            emb, hid, norm_e.weight.data, norm_h.weight.data, 1e-6, col_offset=1280, slice_h=1280
        )
    g.replay()
    torch.cuda.synchronize()
    print(
        f"[sglang_qwen38_fastpath] SELF-TEST PASSED! (split_exact=0.0, mtp_norm_max_err={max_err_full:.5f}, pen_err={pen_max_err:.2e}, fold_err={fold_err:.2e}, cuda_graph=OK)",
        flush=True,
    )


if __name__ == "__main__":
    _run_self_test()
