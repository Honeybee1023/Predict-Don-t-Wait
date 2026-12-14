# Serving settings used in the report

Qwen3.8-27B with block-128 FP8 weights on SGLang 0.5.17, H200 GPUs, TP=4 per replica. The settings below are the
ones in the code (`scripts/_tb21_common.py`, `ARM_SPECS` in `scripts/run_e2e_x5_master.py`) and are checked by
`tests/test_champion_recipe_guard.py`; change them together.

## Paths

| Item | Path |
|---|---|
| FP8 model | `/tmp/pdw/models/qwen3.8-27b-fp8-block128` (from `scripts/quantize_qwen38_block_fp8.py`) |
| Indexer checkpoint | `/tmp/pdw/checkpoints/l4_d128_polished_45M_64k.pt` |

## Both arms (`--preset v2_clean_tb21`)

- BF16 KV cache, FP32 GDN recurrent state (FP8 KV and a BF16 GDN state lost needle-in-a-haystack accuracy).
- Speculative decoding with SGLang's EAGLE on the model's MTP head: 3 draft steps, 4 positions verified per step.
- Page size 64, CUDA graphs, custom all-reduce (`--enforce-disable-flashinfer-allreduce-fusion`), prefill CUDA graphs off.
- The same fast-path bundle (`V2_FASTPATH_BUNDLE_ENV`): fused add + RMSNorm + FP8 quantization, CUDA GDN verify,
  FP8 MTP draft layer, sharded greedy/top-k/top-p verify, sync-free Mamba tracking, scheduler fixes.
- Terminal-Bench runs: two replicas (DP=2 x TP=4) behind a session-aware prefix router, 128 concurrent agents,
  frozen longest-processing-time task order (`configs/tb21_order_v2_fp8_lpt.json`), agent timeout 2.5x the task's
  default clamped to [2400 s, 4500 s].

## Sparse arm (`sglang_fp8_v2_sparse_d128_s4`, sparse architecture `d128_s4`)

| Setting | Value |
|---|---|
| Selected positions | k = 3072 per KV group: 4 sinks + 124 recent + learned top-k (`--sparse-k 3072 --sparse-sink 4 --sparse-local 124`), sparse at every length (`--sparse-dense-above-len 0`) |
| Lookahead | query from h<sub>L-4</sub> (`SGLANG_SPARSE_PREDICTIVE_SHIFT=4`) |
| Overlap schedule | `SGLANG_SPARSE_SYNC_MODE=s3_ar`: one step per all-reduce (query/key prep, 6 score slices, top-k); new key written during the o-proj all-reduce |
| Indexer keys | Hadamard-INT4 (`SGLANG_SPARSE_IK_INT4_HAD=1`), 66 B per token per group |
| Attention | FlashAttention-3 over the gathered positions (`SGLANG_SPARSE_NATIVE_FA3_GQA=1`); the 4 verified positions share one selection |
| Memory | `--mem-frac 0.78`, Mamba state ratio 0.22, up to 48 running requests per replica |

`d128_s1` is an older one-layer-lookahead variant of the same indexer that the launchers still accept.

## Dense arm (`sglang_fp8_v2_dense`)

Same stack without the indexer; full attention over the whole cache (FlashInfer decode backend in the
Terminal-Bench runs, FlashAttention-3 in the decode benchmark), `--mem-frac 0.80`, Mamba state ratio 0.30, up to 36 running requests per
replica.

## Settings that broke runs

- A larger fixed window (e.g. 1024 sinks + 512 recent) starves the learned top-k at k = 3072 and lowered pass rate;
  the launcher refuses `sink + local > k/4` for `d128_*` unless overridden.
- Dense fallback above 180K tokens was unnecessary and caused 36-67 ms decode-step spikes; keep it off.
- `--mem-frac 0.82` together with the short-EXTEND CUDA graphs ran the GPU out of memory under back-to-back 32K
  prefills; keep 0.78 and the short-EXTEND paths off.
- `SGLANG_EAGLE_ZEROALLOC_SAMPLE=1` desynchronized accept lengths across TP ranks at temperature 1; it stays 0.
- `--enable-mixed-chunk` breaks EAGLE/Mamba state tracking; `--use_fast_math` changes FP32 GDN/norm accumulation.
