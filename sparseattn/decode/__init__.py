"""Decode path for Qwen3.8-27B: SGLang integration and Hopper (SM90) kernels.

The entry point is `sglang_qwen38_sparse.py`, which SGLang loads at import time through the generated
`sitecustomize.py` (see `_sitecustomize_boot.py` and `scripts/_tb21_common.py`).

- `hopper_d128_int4_cuda.py`: Hadamard-INT4 indexer keys (quantize-on-write) and the INT4 scorer.
- `fast_selector.py` + `fast_paged_topk.cu`: Hopper cluster top-k over the scored positions.
- `_native_fa3_gqa.py`: FlashAttention-3 over the gathered (selected) positions.
- `sglang_qwen38_fastpath.py` and the GDN/FP8/MTP modules: serving optimizations shared by the dense and
  sparse arms.
"""

from importlib import import_module

_EXPORTS = {
    "FastPagedSelector": ".fast_selector",
}
__all__ = list(_EXPORTS)


def __getattr__(name):
    # CPU tokenizer startup imports this package through sitecustomize, so keep imports lazy.
    if name not in _EXPORTS:
        raise AttributeError(name)
    value = getattr(import_module(_EXPORTS[name], __name__), name)
    globals()[name] = value
    return value
