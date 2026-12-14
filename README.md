# Predict, Don't Wait: Hiding Sparse-Attention Token Selection in Long-Context Agent Serving

Code, result files and reproduction scripts for our MIT 6.5940 (TinyML and Efficient Deep Learning) final project.

Learned sparse attention lets each decode step read only the top-k cached tokens, but the small *indexer*
that picks those tokens still scores every cached key, and it sits on the critical path of every sparse
layer. We take it off the critical path on a hybrid model (Qwen3.8-27B: a full-attention layer every four
layers, Gated DeltaNet in between):

1. **Lookahead query.** Layer L's indexer query is computed from the hidden state h<sub>L-4</sub> entering the
   previous full-attention layer, so scoring can start four layers early.
2. **Overlap schedule.** Scoring runs on a side CUDA stream in six slices during the tensor-parallel
   all-reduces of layers L-4 ... L-1; top-k finishes just before layer L needs it.
3. **Hadamard-INT4 indexer keys.** Keys are rotated with a Walsh-Hadamard matrix and stored as per-token
   symmetric INT4 (64 B + one FP16 scale per token), which makes scoring 4.28x faster with no retraining.

![Where token selection runs: DSA (a) vs ours (b)](docs/figures/method_overview.png)

**Results.** On Qwen3.8-27B-FP8 (4xH200, TP=4, speculative decoding), a decode step is up to **2.41x** faster
than FP8 dense attention, and the gain grows with context. On Terminal-Bench 2.1 (89 tasks x 5 trials per arm),
the pass rate matches dense attention (72.1% vs 70.8%, 95% CI of the difference [-2.5, +5.2] pp) while the
median task finishes **1.51x** sooner and the 8-GPU node uses **17.1%** less energy.

![Decode step latency and Terminal-Bench progress](docs/figures/results_overview.png)

## Quick start: rebuild every table and figure (no GPU, ~10 seconds)

```bash
git clone https://github.com/Honeybee1023/Predict-Don-t-Wait && cd Predict-Don-t-Wait
pip install matplotlib        # optional, only for the figures
./reproduce.sh                # same as: python3 reproduce/make_tables.py
```

This reads the raw result files in [`results/`](results/), recomputes every number in the report's tables
(bootstrap confidence intervals included), writes `outputs/tables.md` and `outputs/figure*.png`, and checks
each number against the report:

```
## Check against the report: 392/392 numbers match
```

## Reproducing the experiments

Everything goes through one script, [`reproduce.sh`](reproduce.sh). The GPU stages keep models, data and
checkpoints under `/tmp/pdw` (symlink it to a fast local disk).

| Stage | Command | Hardware | Produces |
|---|---|---|---|
| Tables and figures | `./reproduce.sh` | CPU | all tables, Figures 1 and 4, check against the report |
| Unit tests | `./reproduce.sh test` | CPU | tests of the serving patches, kernels' host code, launchers, trainer |
| Environments and model | `./reproduce.sh setup` | GPU node | SGLang and training venvs, Qwen3.8-27B, block-128 FP8 copy |
| Training data | `./reproduce.sh data` | CPU + network | ~190M-token corpus (Longmino, SWE-smith, OpenThoughts3) and held-out SWE-smith evaluation packs |
| Indexer training | `./reproduce.sh train` | 8 GPUs | the deployed indexer checkpoint (D=128, R=2, 4-layer lookahead) |
| Indexer ablations | `./reproduce.sh ablations` | 8 GPUs | controlled ablations, quantization audit, Figure 4 (Suites A, D, E, F, G) |
| Scorer microbenchmark | `./reproduce.sh scorer` | 1 H200 | INT4 vs FP8 scoring time per layer (97.4 vs 417.2 us) |
| Decode speed | `./reproduce.sh decode` | 4 H200 | decode-cycle latency and Nsight breakdowns, dense vs ours at 32x64K, 64x64K, 32x128K |
| Terminal-Bench 2.1 | `./reproduce.sh tbench` | 8 H200 | Terminal-Bench table and Figure 1b, 5 trials per arm |

**Software.** Serving: Python 3.12, CUDA 13.0, stock SGLang 0.5.17 ([`envs/requirements-serving.txt`](envs/requirements-serving.txt)).
We do not fork SGLang: our decode path is installed into it at import time through a generated
`sitecustomize.py` ([`sparseattn/decode/_sitecustomize_boot.py`](sparseattn/decode/_sitecustomize_boot.py)).
Training: PyTorch 2.13 + Triton ([`envs/requirements-training.txt`](envs/requirements-training.txt)).
The Hopper kernels are compiled on first use with `nvcc` (SM90).

**Model and checkpoint.** `./reproduce.sh setup` downloads `Qwen/Qwen3.8-27B` (pinned revision) and converts it
to block-128 FP8 ([`scripts/quantize_qwen38_block_fp8.py`](scripts/quantize_qwen38_block_fp8.py)). The serving
stages expect the trained indexer at `/tmp/pdw/checkpoints/l4_d128_polished_45M_64k.pt`; `./reproduce.sh train`
produces it.

**One replica with our method.** `scripts/run_slot1_sglang_tb21_x2.py` starts a single TP=4 SGLang replica with
the sparse decode path (4 H200) and runs Terminal-Bench 2.1 against it (2 trials per task by default):

```bash
$PDW_SGLANG_PY -u scripts/run_slot1_sglang_tb21_x2.py --slot 1 --arm-name sparse_d128_s4 --preset v2_clean_tb21 \
  --model-path /tmp/pdw/models/qwen3.8-27b-fp8-block128 \
  --sparse-ckpt /tmp/pdw/checkpoints/l4_d128_polished_45M_64k.pt --sparse-arch d128_s4 \
  --sparse-k 3072 --sparse-sink 4 --sparse-local 124 --sparse-dense-above-len 0 --page-size 64
```

The full set of serving settings for both arms is in [`docs/BEST_RECIPE.md`](docs/BEST_RECIPE.md).

## Where each part of the method lives

| Component | Code |
|---|---|
| Indexer (per-group keys, R query sub-heads, mix-LSE scoring, partial RoPE, input shift) | [`sparseattn/research/indexer_v2.py`](sparseattn/research/indexer_v2.py) (`IndexerV2Config`, `CleanGroupIndexer`) |
| Teacher (SVD) initialization from the backbone's Q/K projections | [`sparseattn/research/multi_student_trainer.py`](sparseattn/research/multi_student_trainer.py) (`init_teacher_exact_svd`) |
| Training with the 4-layer lookahead (KL to the frozen backbone's attention) | [`scripts/train_track1_r8_and_l4.py`](scripts/train_track1_r8_and_l4.py), [`scripts/train_track1a_v2_balancing.py`](scripts/train_track1a_v2_balancing.py) (ablation suites) |
| SGLang integration: indexer load, query from h<sub>L-4</sub>, sparse decode path | [`sparseattn/decode/sglang_qwen38_sparse.py`](sparseattn/decode/sglang_qwen38_sparse.py) (`install_sglang_qwen38_sparse_patch`) |
| Overlap schedule: which all-reduce launches which step (prep, 6 score slices, top-k) | `_build_sync_schedule_for_layer`, `run_w7_score_slice`, `run_sr3_topk_and_map` in the same file |
| Hadamard-INT4 keys: fused rotate + quantize + scatter on write, INT4 scorer | [`sparseattn/decode/hopper_d128_int4_cuda.py`](sparseattn/decode/hopper_d128_int4_cuda.py) (`fwht128_quant_k_int4_scatter`, `fwht128_transform_q`, `launch_d128_r2_int4_p64_score`) |
| Same decode path on stock SGLang 1.0.0 (staged layer-boundary API, `sgl_fa3`), no monkey patching | `sglang_qwen38_sparse.py` detects the 1.0.0 API; tested by [`tests/test_sglang10_sparse_compat.py`](tests/test_sglang10_sparse_compat.py) |
| Top-k over the scored positions (Hopper thread-block clusters) | [`sparseattn/decode/fast_selector.py`](sparseattn/decode/fast_selector.py), [`fast_paged_topk.cu`](sparseattn/decode/fast_paged_topk.cu) |
| Sparse attention over the selected positions (FlashAttention-3, gathered indices) | [`sparseattn/decode/_native_fa3_gqa.py`](sparseattn/decode/_native_fa3_gqa.py) |
| Serving optimizations shared by the dense and sparse arms (FP8 norm fusion, GDN verify, FP8 MTP draft, scheduler fixes) | [`sparseattn/decode/sglang_qwen38_fastpath.py`](sparseattn/decode/sglang_qwen38_fastpath.py), [`sglang_scheduler_patches.py`](sparseattn/decode/sglang_scheduler_patches.py), `gdn_*`, `fp8_*`, `mtp_*` |
| Exact serving settings of both arms (flags, memory, scheduling) | [`scripts/_tb21_common.py`](scripts/_tb21_common.py), `ARM_SPECS` in [`scripts/run_e2e_x5_master.py`](scripts/run_e2e_x5_master.py) |
| Standalone SGLang 1.0.0 patches (Appendix I) | [`docs/upstream_prs/v1_0_0/`](docs/upstream_prs/v1_0_0/), tested by [`tests/test_sglang10_pr_patches.py`](tests/test_sglang10_pr_patches.py) |

## Repository layout

```
reproduce.sh            one entry point for every experiment
reproduce/              make_tables.py (tables, figures, check vs report), run_decode_bench.py (decode benchmark)
sparseattn/decode/      SGLang integration and Hopper kernels (the method at serving time)
sparseattn/research/    indexer model, training objectives, Muon, corpus builder
sparseattn/dsa/         frozen-backbone helpers used by training
sparseattn/training_data/  Longmino sampling, tokenization and packing
scripts/                benchmark drivers, Terminal-Bench harness, trainers, offline evaluators, FP8 quantizer
configs/                indexer stage-1 spec, frozen Terminal-Bench task order
envs/                   pinned requirements for the serving and training environments
results/                raw result files behind every table (see results/README.md)
tests/                  unit tests
docs/                   figures and the SGLang 1.0.0 patches
```

## Notes on the result files

[`results/README.md`](results/README.md) maps every table and figure to its files. Four things are worth
knowing:

- **Terminal-Bench, sparse arm.** The full per-task summary was archived for the dense arm only. The sparse
  arm's numbers, and the node-level energy readings of both arms, are transcribed from the run report into
  [`results/terminal_bench/final_5x/sparse_d128_s4_reported.json`](results/terminal_bench/final_5x/sparse_d128_s4_reported.json),
  and `make_tables.py` says so when it uses them.
- **Decode benchmark `k`.** The archived sparse decode runs set `SGLANG_SPARSE_K=3072`, which the runtime does
  not read, so they ran at its default k=4,096 (the report says so). `run_decode_bench.py` reproduces that by
  default; add `--sparse-k 3072` to match the Terminal-Bench setting.
- **Decode-benchmark prompts.** The paper's decode benchmark fed 64 captured Terminal-Bench agent sessions as
  context. They are not public, so `run_decode_bench.py` falls back to public SWE-smith agent trajectories
  (set `PDW_DECODE_CORPUS` to use your own). Step time depends mainly on batch size and context length, but
  speculative-decoding acceptance, and so tokens/s, varies somewhat with the text.
- **Indexer training commands.** The ablation suites are fully specified in code and run as is. The
  launch commands of the deployed checkpoint's four training stages were not saved; `./reproduce.sh train`
  re-creates them from the recorded architecture, stage lengths and learning-rate schedule.

## License

Apache License 2.0 (see [LICENSE](LICENSE)). The decode path builds on SGLang (Apache 2.0).
