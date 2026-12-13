"""Canonical Ablation & Baseline Matrix Registry (`sparseattn.research.presets`).

Defines an orthogonal 9-arm ablation grid anchored at `A1_anchor_highfreq_floor`
(each arm varies exactly one design axis relative to `A1`, plus `A0` as the
clean-scratch legacy control), alongside the complete training-free & oracle
baseline panel.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict

from .indexer_v2 import IndexerV2Config


@dataclass(frozen=True)
class AblationPreset:
    name: str
    hypothesis: str
    indexer_cfg: IndexerV2Config
    objective_mode: str  # 'full_kl' | 'nonlocal_kl' | 'topm_nonlocal_kl'
    top_m: int = 1024
    lr: float = 1e-3

    def to_dict(self) -> Dict[str, object]:
        d = asdict(self)
        d["indexer_cfg"] = self.indexer_cfg.to_dict()
        return d


ABLATION_PRESETS: Dict[str, AblationPreset] = {
    "A0_legacy_control": AblationPreset(
        name="A0_legacy_control",
        hypothesis="Clean scratch 8-group Key64 architecture under legacy RoPE (theta=5e6, dim=16) and full causal KL without Sink+Local floor.",
        indexer_cfg=IndexerV2Config(
            rope_mode="legacy",
            rope_dim=16,
            rope_theta=5_000_000.0,
            sink_tokens=0,
            local_window=0,
            page_size=1,
            layer_share_stride=1,
        ),
        objective_mode="full_kl",
    ),
    "A1_anchor_highfreq_floor": AblationPreset(
        name="A1_anchor_highfreq_floor",
        hypothesis="Primary v2 baseline: bounded-wavelength Partial RoPE (lambda_max=2048 -> >=8 full cycles in 16K, zero 128K phase inversion) + deterministic Sink(4)+Local(124) floor + non-local conditional KL.",
        indexer_cfg=IndexerV2Config(
            rope_mode="high_freq",
            rope_dim=16,
            rope_max_wavelength=2048.0,
            sink_tokens=4,
            local_window=124,
            page_size=1,
            layer_share_stride=1,
        ),
        objective_mode="nonlocal_kl",
    ),
    "A1b_legacy_rope_with_floor": AblationPreset(
        name="A1b_legacy_rope_with_floor",
        hypothesis="Pure RoPE control vs A1/A3: keep legacy full-spectrum RoPE (theta=5e6, dim=16) while holding Sink(4)+Local(124) floor and non-local conditional KL identical.",
        indexer_cfg=IndexerV2Config(
            rope_mode="legacy",
            rope_dim=16,
            rope_theta=5_000_000.0,
            sink_tokens=4,
            local_window=124,
            page_size=1,
            layer_share_stride=1,
        ),
        objective_mode="nonlocal_kl",
    ),
    "A2_fullkl_with_floor": AblationPreset(
        name="A2_fullkl_with_floor",
        hypothesis="Objective ablation vs A1: train with full-history KL instead of non-local conditional KL while keeping Sink(4)+Local(124) at inference.",
        indexer_cfg=IndexerV2Config(
            rope_mode="high_freq",
            rope_dim=16,
            rope_max_wavelength=2048.0,
            sink_tokens=4,
            local_window=124,
            page_size=1,
            layer_share_stride=1,
        ),
        objective_mode="full_kl",
    ),
    "A3_nope_floor": AblationPreset(
        name="A3_nope_floor",
        hypothesis="RoPE ablation vs A1: completely remove RoPE (NoPE, rope_dim=0) so Q.K is 100% position-invariant semantic matching above the Sink(4)+Local(124) floor.",
        indexer_cfg=IndexerV2Config(
            rope_mode="none",
            rope_dim=0,
            sink_tokens=4,
            local_window=124,
            page_size=1,
            layer_share_stride=1,
        ),
        objective_mode="nonlocal_kl",
    ),
    "A4_pose_skip128k": AblationPreset(
        name="A4_pose_skip128k",
        hypothesis="RoPE ablation vs A1: keep full-spectrum theta=5e6 Partial RoPE (dim=16) but train with PoSE monotonic within-document position skips up to 131072.",
        indexer_cfg=IndexerV2Config(
            rope_mode="pose_full",
            rope_dim=16,
            rope_theta=5_000_000.0,
            pose_target_len=131072,
            pose_prob=0.75,
            sink_tokens=4,
            local_window=124,
            page_size=1,
            layer_share_stride=1,
        ),
        objective_mode="nonlocal_kl",
    ),
    "A5_log_distance": AblationPreset(
        name="A5_log_distance",
        hypothesis="Position ablation vs A1: decouple content and distance via NoPE Q.K + learnable per-group monotone `-softplus(alpha_g)*log(1 + delta/tau_g)` additive bias.",
        indexer_cfg=IndexerV2Config(
            rope_mode="log_distance",
            rope_dim=0,
            sink_tokens=4,
            local_window=124,
            page_size=1,
            layer_share_stride=1,
        ),
        objective_mode="nonlocal_kl",
    ),
    "A6_topm1024_kl": AblationPreset(
        name="A6_topm1024_kl",
        hypothesis="Objective ablation vs A1: truncate non-local teacher target to Top-M=1024 entries while normalizing student softmax over all non-local candidates.",
        indexer_cfg=IndexerV2Config(
            rope_mode="high_freq",
            rope_dim=16,
            rope_max_wavelength=2048.0,
            sink_tokens=4,
            local_window=124,
            page_size=1,
            layer_share_stride=1,
        ),
        objective_mode="topm_nonlocal_kl",
        top_m=1024,
    ),
    "A7_page16_block": AblationPreset(
        name="A7_page16_block",
        hypothesis="Granularity ablation vs A3/A1: 16-token learned sub-page summary keys (mean+max blend, 16x smaller Indexer cache & 16x faster decode Top-K, direct learned Quest counterpart).",
        indexer_cfg=IndexerV2Config(
            rope_mode="none",
            rope_dim=0,
            sink_tokens=4,
            local_window=124,
            page_size=16,
            page_pool="mean_max",
            layer_share_stride=1,
        ),
        objective_mode="nonlocal_kl",
    ),
    "A8_layer_share2": AblationPreset(
        name="A8_layer_share2",
        hypothesis="Systems-architecture co-design vs A1: share one CleanGroupIndexer across each adjacent layer pair (18 indexers for 36 layers -> 2x less Indexer cache & compute).",
        indexer_cfg=IndexerV2Config(
            rope_mode="high_freq",
            rope_dim=16,
            rope_max_wavelength=2048.0,
            sink_tokens=4,
            local_window=124,
            page_size=1,
            layer_share_stride=2,
        ),
        objective_mode="nonlocal_kl",
    ),
    "A9_fullkl_highfreq_share2": AblationPreset(
        name="A9_fullkl_highfreq_share2",
        hypothesis="Wave-3 synthesis: combine winning A2 recipe (bounded high-freq RoPE lambda_max=2048 + full_kl + 4+124 floor) with stride=2 cross-layer sharing (2x less Indexer cache, projections, and Top-K).",
        indexer_cfg=IndexerV2Config(
            rope_mode="high_freq",
            rope_dim=16,
            rope_max_wavelength=2048.0,
            sink_tokens=4,
            local_window=124,
            page_size=1,
            layer_share_stride=2,
        ),
        objective_mode="full_kl",
    ),
    "A10_fullkl_highfreq_key32_share2": AblationPreset(
        name="A10_fullkl_highfreq_key32_share2",
        hypothesis="Wave-3 extreme token-level compression: combine A9 (high-freq RoPE + full_kl + stride=2) with key_dim=32 (rope_dim=8) for 4x smaller Indexer cache (128x smaller than backbone KV) with zero page-pooling dilution.",
        indexer_cfg=IndexerV2Config(
            key_dim=32,
            rope_mode="high_freq",
            rope_dim=8,
            rope_max_wavelength=2048.0,
            sink_tokens=4,
            local_window=124,
            page_size=1,
            layer_share_stride=2,
        ),
        objective_mode="full_kl",
    ),
    "A11_nonlocal_highfreq_key32_share2": AblationPreset(
        name="A11_nonlocal_highfreq_key32_share2",
        hypothesis="Wave-4 Pareto synthesis: combine A8's nonlocal_kl (eliminating <124 inter-layer spike conflict under stride=2) with key_dim=32 (rope_dim=8, lambda_max=2048) for 5.05x H200 speed + 4x smaller Indexer cache + high 128K accuracy.",
        indexer_cfg=IndexerV2Config(
            key_dim=32,
            rope_mode="high_freq",
            rope_dim=8,
            rope_max_wavelength=2048.0,
            sink_tokens=4,
            local_window=124,
            page_size=1,
            layer_share_stride=2,
        ),
        objective_mode="nonlocal_kl",
    ),
    "C1_coarse16_highfreq_share2": AblationPreset(
        name="C1_coarse16_highfreq_share2",
        hypothesis="Hier-Share2-v2 Stage-1 Coarse Selector (16D): 16 Tensor-Core query heads x 16D shared key (rope_dim=4, lambda_max=2048) + nonlocal_kl + stride=2 -> 0.49 GiB cache @ B_local=7 (unlocks TP=8 B=56 >10.5K tok/s) + zero 128K RoPE aliasing.",
        indexer_cfg=IndexerV2Config(
            num_groups=1,
            heads_per_group=16,
            key_dim=16,
            rope_mode="high_freq",
            rope_dim=4,
            rope_max_wavelength=2048.0,
            sink_tokens=4,
            local_window=124,
            page_size=1,
            layer_share_stride=2,
        ),
        objective_mode="nonlocal_kl",
    ),
    "C2_coarse32_highfreq_share2": AblationPreset(
        name="C2_coarse32_highfreq_share2",
        hypothesis="Hier-Share2-v2 Stage-1 Coarse Selector (32D): 16 Tensor-Core query heads x 32D shared key (rope_dim=8, lambda_max=2048) + nonlocal_kl + stride=2 -> maximum 4096-candidate coarse recall ceiling.",
        indexer_cfg=IndexerV2Config(
            num_groups=1,
            heads_per_group=16,
            key_dim=32,
            rope_mode="high_freq",
            rope_dim=8,
            rope_max_wavelength=2048.0,
            sink_tokens=4,
            local_window=124,
            page_size=1,
            layer_share_stride=2,
        ),
        objective_mode="nonlocal_kl",
    ),
    "R1_inkling_e1024": AblationPreset(
        name="R1_inkling_e1024",
        hypothesis="Position ablation vs A1: Inkling-style relative bias. NoPE Q.K plus a query-dependent "
        "per-group bias r_t . P[:, d] for distances d < 1024 (Inkling's global-layer extent; 0 beyond), r_t = W_r h_t "
        "(16-dim), P zero-initialized. Same Sink(4)+Local(124) floor and non-local conditional KL as A1.",
        indexer_cfg=IndexerV2Config(
            rope_mode="inkling",
            rope_dim=0,
            rel_bias_extent=1024,
            rel_bias_rank=16,
            sink_tokens=4,
            local_window=124,
            page_size=1,
            layer_share_stride=1,
        ),
        objective_mode="nonlocal_kl",
    ),
}


# The 8-GPU Wave 2 matrix selects A0..A7 (8 GPUs in parallel), with A8 queued right after!
WAVE2_EIGHT_GPU_ARMS = [
    "A0_legacy_control",
    "A1_anchor_highfreq_floor",
    "A2_fullkl_with_floor",
    "A3_nope_floor",
    "A4_pose_skip128k",
    "A5_log_distance",
    "A6_topm1024_kl",
    "A7_page16_block",
]


# Stride-2 R1 (decode-throughput tradeoff): two consecutive layers share one indexer, as A8
# did; halves the indexer score/top-k work and the indexer key cache per decode step. Everything else as R1_inkling_e1024.
import dataclasses as _dc  # noqa: E402

ABLATION_PRESETS["R1s2_inkling_e1024"] = _dc.replace(
    ABLATION_PRESETS["R1_inkling_e1024"],
    name="R1s2_inkling_e1024",
    hypothesis="R1 with layer_share_stride=2 (A8-style sharing): how much quality does halving the indexer cost?",
    indexer_cfg=_dc.replace(ABLATION_PRESETS["R1_inkling_e1024"].indexer_cfg, layer_share_stride=2),
)
