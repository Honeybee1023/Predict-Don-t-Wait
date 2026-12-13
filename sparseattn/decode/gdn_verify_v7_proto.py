"""Backward-compatible re-export shim for `sparseattn.decode.gdn_verify_v7_cuda`.

`gdn_verify_v7_proto` has been promoted to `sparseattn.decode.gdn_verify_v7_cuda`
(compiled via `sparseattn.decode._cuda_jit` with `fcntl.flock` locking and loaded
via `ctypes.CDLL`, strictly without fast-math). Keep importing from
`sparseattn.decode.gdn_verify_v7_cuda` in new code.
"""

from __future__ import annotations

from sparseattn.decode.gdn_verify_v7_cuda import *  # noqa: F401,F403
from sparseattn.decode.gdn_verify_v7_cuda import (
    DEFAULT_TRACK_FOLD_CTAS,
    EXTRA_CUDA_CFLAGS,
    V7_CONFIGS,
    _GDN_V7_CUDA_SRC,
    _GDN_V7_KERNELS_CU,
    _GDN_V7_LIB,
    _LAST_PTXAS_LOG,
    _LAUNCH_TRACK_FOLD_V7_ARGTYPES,
    _LAUNCH_VERIFY_V7_ARGTYPES,
    _configure_lib_signatures,
    _nvcc_build_cmd,
    _validate_verify_tensors,
    audit_ptxas_spills,
    estimate_gdn_verify_bytes,
    get_cuda_source,
    get_extension_hash,
    get_last_ptxas_log,
    get_pure_kernels_source,
    launch_gdn_verify_v7_direct,
    load_gdn_v7_extension,
    load_gdn_v7_lib,
    parse_ptxas_log,
    run_gdn_track_fold_v7,
    run_gdn_verify_v7,
    select_v7_cfg,
)

__all__ = [
    "EXTRA_CUDA_CFLAGS",
    "V7_CONFIGS",
    "DEFAULT_TRACK_FOLD_CTAS",
    "select_v7_cfg",
    "get_cuda_source",
    "get_pure_kernels_source",
    "get_last_ptxas_log",
    "get_extension_hash",
    "load_gdn_v7_lib",
    "load_gdn_v7_extension",
    "parse_ptxas_log",
    "audit_ptxas_spills",
    "launch_gdn_verify_v7_direct",
    "run_gdn_verify_v7",
    "run_gdn_track_fold_v7",
    "estimate_gdn_verify_bytes",
]
