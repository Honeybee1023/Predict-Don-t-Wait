"""Replay SGLang's chunked GDN prefill on singleton short extensions.

Recurrent decode and chunked prefill round different intermediates. A radix
checkpoint must use the chunk kernel's h (including its dtype) or final state
exactly as specified by the backend's tracking metadata.
"""

from __future__ import annotations

import os

import torch

from .gdn_short_extend_v3 import _capacity, _capture, _make_inputs, _replay

_INSTALLED = False


def _forward_extend(
    orig,
    graphs,
    short_max,
    graph_max,
    backend,
    layer,
    forward_batch,
    mixed_qkv,
    a,
    b,
    **kwargs,
):
    lens = getattr(forward_batch, "extend_seq_lens_cpu", None)
    if (
        not forward_batch.forward_mode.is_target_verify()
        and lens
        and len(lens) == 1
        and isinstance(mixed_qkv, torch.Tensor)
        and mixed_qkv.is_cuda
        and not torch.cuda.is_current_stream_capturing()
    ):
        length = int(lens[0])
        md = backend.forward_metadata
        if (
            0 < length == mixed_qkv.shape[0]
            and length <= max(short_max, graph_max)
            and md.mamba_cache_indices.numel() == 1
            and md.query_start_loc.numel() == 2
        ):
            cap = graphs.get((layer, _capacity(length)))
            if cap is not None:
                out = _replay(
                    cap, backend, layer, forward_batch, mixed_qkv, a, b, length
                )
                if out is not None:
                    label = "Path A" if length <= short_max else "Path B"
                    if label not in cap.inputs.logged:
                        cap.inputs.logged.add(label)
                        print(
                            f"[gdn_short_extend] {label} upstream graph replay T={length}",
                            flush=True,
                        )
                    return out
    return orig(backend, layer, forward_batch, mixed_qkv, a, b, **kwargs)


def _is_flashinfer_extend_kernel(kernel) -> bool:
    if kernel is None:
        return False
    return any(cls.__name__ == "FlashInferGDNKernel" for cls in type(kernel).__mro__)


def _is_supported_extend_kernel(
    kernel,
    triton_kernel_cls,
    *,
    allow_flashinfer: bool = True,
) -> bool:
    if kernel is None:
        return False
    if triton_kernel_cls is not None and isinstance(kernel, triton_kernel_cls):
        return True
    if any(cls.__name__ == "TritonGDNKernel" for cls in type(kernel).__mro__):
        return True
    if allow_flashinfer and _is_flashinfer_extend_kernel(kernel):
        return True
    return False


def install_gdn_short_extend() -> bool:
    global _INSTALLED
    if _INSTALLED:
        return True
    if os.environ.get("SGLANG_GDN_SHORT_EXTEND", "0") != "1":
        return False

    from sglang.srt.layers.attention.linear.gdn_backend import GDNAttnBackend
    try:
        from sglang.srt.layers.attention.linear.kernels.gdn_triton import (
            TritonGDNKernel,
        )
    except ImportError:
        TritonGDNKernel = None
    from sglang.srt.layers.radix_linear_attention import RadixLinearAttention
    from sglang.srt.model_executor.model_runner import ModelRunner

    orig = GDNAttnBackend.forward_extend
    init = ModelRunner.init_cuda_graphs
    short_max = int(os.environ.get("SGLANG_GDN_SHORT_EXTEND_RECURRENT_MAX_T", 128))
    graph_max = int(os.environ.get("SGLANG_GDN_SHORT_EXTEND_GRAPH_MAX_T", 2048))
    allow_flashinfer = os.environ.get(
        "SGLANG_GDN_SHORT_EXTEND_ALLOW_FLASHINFER", "1"
    ).strip().lower() not in ("0", "false", "no", "off")

    def init_graphs(runner, *args, **kwargs):
        result = init(runner, *args, **kwargs)
        backend = getattr(runner.attn_backend, "linear_attn_backend", None)
        extend_kernel = (
            getattr(getattr(backend, "kernel_dispatcher", None), "extend_kernel", None)
            if backend is not None
            else None
        )
        if (
            runner.is_draft_worker
            or not isinstance(backend, GDNAttnBackend)
            or not _is_supported_extend_kernel(
                extend_kernel,
                TritonGDNKernel,
                allow_flashinfer=allow_flashinfer,
            )
        ):
            return result
        layers = [
            layer
            for layer in runner.model.modules()
            if isinstance(layer, RadixLinearAttention) and layer.conv_weights.is_cuda
        ]
        pool = torch.cuda.graph_pool_handle()
        # Sizes between these common chunk counts use the native eager dispatcher.
        # A replay must have exactly the chunk schedule used at capture.
        graphs = {}
        with torch.inference_mode():
            for cap in (2048, 1024, 512, 256, 192, 128, 64, 32, 16):
                if cap > max(graph_max, short_max):
                    continue
                by_shape = {}
                for layer in layers:
                    cache = backend.req_to_token_pool.mamba2_layer_cache(layer.layer_id)
                    conv, ssm = cache.conv[0], cache.temporal
                    if (
                        not conv.is_contiguous()
                        or not ssm.is_contiguous()
                        or conv.shape[-1] != layer.conv_weights.shape[-1] - 1
                    ):
                        continue
                    key = (
                        layer.conv_weights.device,
                        layer.conv_weights.dtype,
                        conv.shape[-1],
                        layer.q_dim,
                        layer.k_dim,
                        layer.v_dim,
                        layer.num_v_heads,
                    )
                    if key not in by_shape:
                        by_shape[key] = _make_inputs(layer, cap)
                    graphs[layer, cap] = _capture(
                        orig, backend, layer, by_shape[key], pool
                    )
        backend._short_extend_graphs = graphs
        print(
            f"[gdn_short_extend] Captured {len(graphs)} upstream EXTEND graphs "
            f"(extend_kernel={type(extend_kernel).__name__})",
            flush=True,
        )
        return result

    def forward(backend, layer, forward_batch, mixed_qkv, a, b, **kwargs):
        return _forward_extend(
            orig,
            getattr(backend, "_short_extend_graphs", {}),
            short_max,
            graph_max,
            backend,
            layer,
            forward_batch,
            mixed_qkv,
            a,
            b,
            **kwargs,
        )

    ModelRunner.init_cuda_graphs = init_graphs
    GDNAttnBackend.forward_extend = forward
    _INSTALLED = True
    print(
        "[gdn_short_extend] Installed GDN Short-EXTEND upstream graph replay",
        flush=True,
    )
    return True
