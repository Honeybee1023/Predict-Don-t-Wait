# Standalone SGLang patches

The dense and sparse arms share the same serving optimizations. Besides the runtime form used in our runs
(`sparseattn/decode/sglang_scheduler_patches.py` and the fast-path modules), we packaged the ones that do not
depend on sparse attention as ordinary patches against stock SGLang.

- [`v0_5_17/`](v0_5_17/): 13 patches against the published SGLang 0.5.17 wheel (the version used in our runs).
  `verify_wheel.py` applies each one alone and all 13 stacked at zero fuzz, compiles every touched file, and checks
  that every pair of patches touching the same file commutes:

  ```bash
  pip download sglang==0.5.17 --no-deps -d /tmp/sglang-wheel       # on Linux x86-64, Python 3.12
  python3 docs/upstream_prs/v0_5_17/verify_wheel.py /tmp/sglang-wheel/sglang-0.5.17-*.whl
  ```

  Apply in exact order: `pr6 -> pr7 -> pr10 -> pr9 -> pr11 -> pr4 -> pr8 -> pr1 -> pr12 -> pr13 -> pr14 -> pr15 -> pr16`

  | Patch | Change |
  |---|---|
  | pr6 | Fill the missing speculative CUDA-graph batch sizes 34-38; skip redundant detokenizer flushes when not streaming |
  | pr7 | Sync-free paged eviction and batched frees in the unified radix cache |
  | pr10 | Keep CUDA out of the CPU-only tokenizer and detokenizer processes |
  | pr9 | Padding fixes for breakable prefill CUDA graphs with GDN layers and EAGLE (not enabled in our runs) |
  | pr11 | Fix a double miss in Mamba branching that recomputed prefill checkpoints |
  | pr4 | Optional FP8 draft (MTP) layer; prune draft-extend logits to one position |
  | pr8 | Correct virtual-to-physical Mamba slot translation; remove two device syncs per decode step |
  | pr1 | Coalesce bursts of short prefills in the prefill delayer |
  | pr12 | Remove blocking host-device syncs when building Mamba/GDN track indices |
  | pr13 | Avoid pageable host-to-device copies in EAGLE decode preparation and allocation |
  | pr14 | Faster draft-extend CUDA-graph replay and vectorized prefill input rotation |
  | pr15 | Precompute FLA chunk metadata once per batch; remove lazy-mode `.item()` syncs |
  | pr16 | Static tables for linear-chain EAGLE trees; skip writing an unread verify mask |

- [`v1_0_0/`](v1_0_0/): three of these ported to SGLang 1.0.0, with their CPU tests
  (`tests/test_sglang10_pr_patches.py`) and GPU A/B results.

`sglang_prefill_delayer_and_mamba_cache.patch` is the earlier single-file form of pr1, used by
`tests/test_sglang_scheduler_patches.py`.
