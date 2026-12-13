"""Text backbone access without changing a model's native attention modules."""
import torch
from transformers import AutoConfig, AutoModelForCausalLM


def load_backbone(path):
    config = AutoConfig.from_pretrained(path, local_files_only=True)
    if config.model_type == 'qwen3_5':
        from transformers import Qwen3_5ForConditionalGeneration
        cls = Qwen3_5ForConditionalGeneration
    else:
        cls = AutoModelForCausalLM
    return cls.from_pretrained(path, local_files_only=True, dtype=torch.bfloat16,
                               attn_implementation='sdpa').cuda().eval()


def text_backbone(model):
    return getattr(model.model, 'language_model', model.model)


def attention_layers(model):
    """Preserve native layer indices; compact indexer indices follow this order."""
    return [(i, layer) for i, layer in enumerate(text_backbone(model).layers)
            if hasattr(layer, 'self_attn')]


def install_fla_conv(model):
    """Give each GatedDeltaNet layer fla's Triton causal convolution when the causal-conv1d package is missing.

    The native fallback (nn.Conv1d) ignores the seq_idx of a packed batch, so the first 3 tokens of every document
    would see the tail of the previous one; fla's kernel restarts at each cu_seqlens boundary. Returns the layer count.
    """
    from fla.modules.causal_conv1d import causal_conv1d

    def conv(x, weight, bias=None, activation=None, seq_idx=None):
        # x is [B, D, T] (a transposed view of the [B, T, D] projection); fla reads [B, T, D] through strides.
        cu = None
        if seq_idx is not None:
            assert x.shape[0] == 1, 'packed batches are one row'
            counts = torch.unique_consecutive(seq_idx[0], return_counts=True)[1]
            cu = torch.nn.functional.pad(counts.cumsum(0), (1, 0)).to(torch.int32)
        y, _ = causal_conv1d(x.transpose(1, 2), weight=weight, bias=bias, activation=activation, cu_seqlens=cu)
        return y.transpose(1, 2)

    n = 0
    for module in text_backbone(model).modules():
        if hasattr(module, 'causal_conv1d_fn') and module.causal_conv1d_fn is None:
            module.causal_conv1d_fn = conv
            n += 1

    # Prevent FLA's l2norm_fwd_kernel (~7.5s) and layer_norm_gated_fwd_kernel (~2.5s) from
    # re-autotuning on every distinct sequence-length bucket 'NB' across variable-length packed
    # batches (which otherwise causes ~10s DDP straggler stalls across ranks on 16K/64K runs).
    try:
        from fla.modules import fused_norm_gate, l2norm

        for root in (
            getattr(l2norm, 'l2norm_fwd_kernel', None),
            getattr(fused_norm_gate, 'layer_norm_gated_fwd_kernel', None),
        ):
            fn = root
            for _ in range(4):
                if fn is None:
                    break
                if hasattr(fn, 'keys') and isinstance(fn.keys, (list, tuple)) and 'NB' in fn.keys:
                    fn.keys = [k for k in fn.keys if k != 'NB']
                    break
                fn = getattr(fn, 'fn', None)
    except Exception:
        pass
    return n
