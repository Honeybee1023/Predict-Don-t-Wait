"""Pure-stdlib lazy `sitecustomize` boot hooks for SGLang GPU workers & schedulers.

Installs a lightweight `sys.meta_path` (`PathFinder`-backed) import hook with ZERO
top-level imports of `torch`, `triton`, `sglang`, or `sparseattn.decode.*` so CPU-only
subprocesses (`tokenizer_worker`, `detokenizer`, routers, CLI utilities) never import
GPU modules or trigger CUDA initialization.

Hook dispatch:
  - Importing `sglang.srt.model_executor.model_runner` runs (in order):
      1. `sparseattn.decode.sglang_qwen38_fastpath.install_sglang_qwen38_fastpath()`
         (only when `SGLANG_QWEN38_FASTPATH == "1"`)
      2. `sparseattn.decode.sglang_qwen38_sparse.install_sglang_qwen38_sparse_patch()`
         (only when `SGLANG_QWEN38_SPARSE_CKPT` is set and non-empty)
      3. `sparseattn.decode.gdn_deferred_commit.install_gdn_deferred_commit()`
         (only when `SGLANG_GDN_DEFERRED_COMMIT == "1"`)
      4. `sparseattn.decode.gdn_short_extend.install_gdn_short_extend()`
         (only when `SGLANG_GDN_SHORT_EXTEND == "1"`)
      5. `sparseattn.decode.sglang_breakable_pcg_fix.install_breakable_pcg_gdn_fix()`
         (only when `SGLANG_FIX_BREAKABLE_PCG_GDN == "1"`; tolerates `ImportError`)
      6. `scripts.run_slot1_sglang_tb21_x2.install_worker_hook_reporter()`
         (only when `TB21_REPORT_HOOKS == "1"`)
  - Importing `sglang.srt.mem_cache.unified_radix_cache` or
    `sglang.srt.managers.scheduler` runs unconditionally:
      - `sparseattn.decode.sglang_scheduler_patches.install_sglang_scheduler_patches()`
        (tolerates `ImportError` if optional module is absent)
"""

from __future__ import annotations

import os
import sys
from importlib.machinery import PathFinder
from typing import TYPE_CHECKING, Any, Callable, Optional, Sequence

if TYPE_CHECKING:
    from pathlib import Path

MODEL_RUNNER_MODULE = "sglang.srt.model_executor.model_runner"
SCHEDULER_MODULES = (
    "sglang.srt.mem_cache.unified_radix_cache",
    "sglang.srt.managers.scheduler",
)

_MODEL_RUNNER_HOOKS_RAN = False
_SCHEDULER_HOOKS_RAN = False
_IN_SCHEDULER_HOOK = False
_DEFERRED_MODEL_RUNNER_HOOK = False
_DEFERRED_MODEL_RUNNER_EXIT_ON_ERROR = False


def _run_hook(fn: Callable[[], Any], *, exit_on_error: bool) -> None:
    if not exit_on_error:
        fn()
        return
    try:
        fn()
    except Exception:
        import traceback

        traceback.print_exc()
        os._exit(1)


def _run_model_runner_hooks(*, exit_on_error: bool = False) -> bool:
    """Idempotently install GPU-worker SGLang hooks once `model_runner` is loaded."""
    global _MODEL_RUNNER_HOOKS_RAN, _DEFERRED_MODEL_RUNNER_HOOK, _DEFERRED_MODEL_RUNNER_EXIT_ON_ERROR
    if _MODEL_RUNNER_HOOKS_RAN:
        return False
    if _IN_SCHEDULER_HOOK:
        _DEFERRED_MODEL_RUNNER_HOOK = True
        _DEFERRED_MODEL_RUNNER_EXIT_ON_ERROR = (
            _DEFERRED_MODEL_RUNNER_EXIT_ON_ERROR or exit_on_error
        )
        return False
    _MODEL_RUNNER_HOOKS_RAN = True

    def _install_all() -> None:
        if os.environ.get("SGLANG_QWEN38_FASTPATH", "").strip() == "1":
            from sparseattn.decode.sglang_qwen38_fastpath import (
                install_sglang_qwen38_fastpath,
            )

            install_sglang_qwen38_fastpath()

        if os.environ.get("SGLANG_QWEN38_SPARSE_CKPT", "").strip():
            from sparseattn.decode.sglang_qwen38_sparse import (
                install_sglang_qwen38_sparse_patch,
            )

            install_sglang_qwen38_sparse_patch()

        if os.environ.get("SGLANG_GDN_DEFERRED_COMMIT", "").strip() == "1":
            from sparseattn.decode.gdn_deferred_commit import (
                install_gdn_deferred_commit,
            )

            install_gdn_deferred_commit()

        if os.environ.get("SGLANG_GDN_SHORT_EXTEND", "").strip() == "1":
            from sparseattn.decode.gdn_short_extend import (
                install_gdn_short_extend,
            )

            install_gdn_short_extend()

        if os.environ.get("SGLANG_FIX_BREAKABLE_PCG_GDN", "").strip() == "1":
            try:
                from sparseattn.decode.sglang_breakable_pcg_fix import (
                    install_breakable_pcg_gdn_fix,
                )
            except ImportError:
                pass
            else:
                install_breakable_pcg_gdn_fix()

        if os.environ.get("TB21_REPORT_HOOKS", "").strip() == "1":
            from scripts.run_slot1_sglang_tb21_x2 import (
                install_worker_hook_reporter,
            )

            install_worker_hook_reporter()

    _run_hook(_install_all, exit_on_error=exit_on_error)
    return True


def _run_scheduler_hooks(*, exit_on_error: bool = False) -> bool:
    """Idempotently install scheduler/radix-cache patches once a scheduler module loads."""
    global _SCHEDULER_HOOKS_RAN, _IN_SCHEDULER_HOOK, _DEFERRED_MODEL_RUNNER_HOOK
    if _SCHEDULER_HOOKS_RAN:
        return False
    _SCHEDULER_HOOKS_RAN = True

    def _install_scheduler() -> None:
        try:
            from sparseattn.decode.sglang_scheduler_patches import (
                install_sglang_scheduler_patches,
            )
        except ImportError:
            return
        install_sglang_scheduler_patches()

    _IN_SCHEDULER_HOOK = True
    try:
        _run_hook(_install_scheduler, exit_on_error=exit_on_error)
    finally:
        _IN_SCHEDULER_HOOK = False
    if _DEFERRED_MODEL_RUNNER_HOOK:
        _DEFERRED_MODEL_RUNNER_HOOK = False
        _run_model_runner_hooks(exit_on_error=_DEFERRED_MODEL_RUNNER_EXIT_ON_ERROR)
    return True


class _PostExecLoader:
    """Loader wrapper invoking a post-exec callback immediately after `exec_module`."""

    def __init__(self, wrapped: Any, callback: Callable[[], Any]) -> None:
        self._wrapped = wrapped
        self._callback = callback

    def create_module(self, spec: Any) -> Any:
        create_fn = getattr(self._wrapped, "create_module", None)
        if create_fn is not None:
            return create_fn(spec)
        return None

    def exec_module(self, module: Any) -> None:
        self._wrapped.exec_module(module)
        self._callback()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._wrapped, name)


class _LazySglangHookFinder:
    """Lightweight `sys.meta_path` finder that triggers hooks only on target SGLang imports."""

    def __init__(self, *, exit_on_error: bool = False) -> None:
        self.exit_on_error = bool(exit_on_error)
        self._in_find_spec: set[str] = set()

    def find_spec(
        self,
        fullname: str,
        path: Optional[Sequence[str]],
        target: Any = None,
    ) -> Any:
        if fullname != MODEL_RUNNER_MODULE and fullname not in SCHEDULER_MODULES:
            return None
        if fullname in self._in_find_spec:
            return None

        self._in_find_spec.add(fullname)
        try:
            spec = PathFinder.find_spec(fullname, path, target)
            if spec is None:
                try:
                    my_idx = sys.meta_path.index(self)
                except ValueError:
                    my_idx = -1
                for finder in sys.meta_path[my_idx + 1 :]:
                    find_spec_fn = getattr(finder, "find_spec", None)
                    if find_spec_fn is None:
                        continue
                    spec = find_spec_fn(fullname, path, target)
                    if spec is not None:
                        break
        finally:
            self._in_find_spec.discard(fullname)

        if spec is None or spec.loader is None or not hasattr(spec.loader, "exec_module"):
            return spec

        if fullname == MODEL_RUNNER_MODULE:
            callback = lambda: _run_model_runner_hooks(exit_on_error=self.exit_on_error)
        else:
            callback = lambda: _run_scheduler_hooks(exit_on_error=self.exit_on_error)

        spec.loader = _PostExecLoader(spec.loader, callback)
        return spec


def install_lazy_sglang_hooks(
    *,
    exit_on_error: bool = False,
    block_tilelang: bool = False,
) -> _LazySglangHookFinder:
    """Install idempotent pure-stdlib `sys.meta_path` hooks for SGLang workers & schedulers.

    Does NOT import `torch`, `triton`, `sglang`, or any `sparseattn.decode.*` module
    unless a target SGLang module is already loaded in `sys.modules` or is later imported.
    """
    if block_tilelang:
        sys.modules.setdefault("tilelang", None)

    existing: Optional[_LazySglangHookFinder] = None
    for finder in sys.meta_path:
        if isinstance(finder, _LazySglangHookFinder):
            existing = finder
            break

    if existing is None:
        existing = _LazySglangHookFinder(exit_on_error=exit_on_error)
        sys.meta_path.insert(0, existing)
    else:
        existing.exit_on_error = existing.exit_on_error or bool(exit_on_error)

    if sys.modules.get(MODEL_RUNNER_MODULE) is not None:
        _run_model_runner_hooks(exit_on_error=existing.exit_on_error)
    if any(sys.modules.get(mod_name) is not None for mod_name in SCHEDULER_MODULES):
        _run_scheduler_hooks(exit_on_error=existing.exit_on_error)

    return existing


def install_lazy_boot(
    *,
    exit_on_error: bool = True,
    block_tilelang: bool = True,
) -> _LazySglangHookFinder:
    """Top-level `sitecustomize.py` boot entrypoint (blocks `tilelang`, fails fast on hook error)."""
    return install_lazy_sglang_hooks(
        exit_on_error=exit_on_error,
        block_tilelang=block_tilelang,
    )


def sitecustomize_source(
    repo_dir: str | os.PathLike[str] | None = None,
) -> str:
    """Return a minimal (<15 lines) pure-stdlib `sitecustomize.py` delegating to `_sitecustomize_boot`."""
    lines = [
        '"""Lazy pure-stdlib SGLang boot shim (generated by sparseattn.decode._sitecustomize_boot)."""',
    ]
    if repo_dir is not None and str(repo_dir).strip():
        repo_str = os.fspath(repo_dir)
        lines.extend(
            [
                "import sys",
                f"_REPO_DIR = {repo_str!r}",
                "if _REPO_DIR not in sys.path:",
                "    sys.path.insert(0, _REPO_DIR)",
            ]
        )
    lines.extend(
        [
            "from sparseattn.decode._sitecustomize_boot import install_lazy_boot",
            "",
            "install_lazy_boot(exit_on_error=True, block_tilelang=True)",
            "",
        ]
    )
    return "\n".join(lines)


def write_sitecustomize(
    hook_dir: str | os.PathLike[str],
    *,
    repo_dir: str | os.PathLike[str] | None = None,
) -> Path:
    """Write the lazy pure-stdlib `sitecustomize.py` into `hook_dir` and return its file path."""
    from pathlib import Path as _Path

    target_dir = _Path(hook_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    site_path = target_dir / "sitecustomize.py"
    site_path.write_text(sitecustomize_source(repo_dir=repo_dir), encoding="utf-8")
    return site_path


def _reset_lazy_sglang_hooks_for_testing() -> None:
    """Remove installed `_LazySglangHookFinder` instances and reset one-shot flags."""
    global _MODEL_RUNNER_HOOKS_RAN, _SCHEDULER_HOOKS_RAN
    sys.meta_path[:] = [f for f in sys.meta_path if not isinstance(f, _LazySglangHookFinder)]
    _MODEL_RUNNER_HOOKS_RAN = False
    _SCHEDULER_HOOKS_RAN = False


__all__ = [
    "MODEL_RUNNER_MODULE",
    "SCHEDULER_MODULES",
    "install_lazy_boot",
    "install_lazy_sglang_hooks",
    "sitecustomize_source",
    "write_sitecustomize",
]
