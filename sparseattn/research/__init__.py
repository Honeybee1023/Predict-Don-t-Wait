"""Unified Sparse Attention Research Suite (`sparseattn.research`).

Consolidates clean baseline selectors, systematic RoPE/position modules,
budget-aligned distillation objectives, clean scratch GQA/Page-block indexers,
and fast Hopper decode frontends into first-class library modules rather than
per-stage file copies.
"""

from .rope import IndexerPositionEncoding, ROPE_MODES, analyze_rope_spectrum, sample_pose_positions
from .objectives import (
    OBJECTIVE_MODES,
    full_group_kl,
    nonlocal_group_kl,
    topm_nonlocal_group_kl,
    pool_teacher_to_pages,
    compute_group_distillation_loss,
)
from .indexer_v2 import IndexerV2Config, CleanGroupIndexer, LayerSharedIndexerStack
from .baselines import (
    BASELINE_METHODS,
    BaselineDecodeBinding,
    compute_quest_page_bounds,
    grouped_selected_attention,
    ranked_topk_ids,
    select_baseline_positions,
)
from .presets import ABLATION_PRESETS, WAVE2_EIGHT_GPU_ARMS, AblationPreset

__all__ = [
    "ROPE_MODES",
    "IndexerPositionEncoding",
    "analyze_rope_spectrum",
    "sample_pose_positions",
    "OBJECTIVE_MODES",
    "full_group_kl",
    "nonlocal_group_kl",
    "topm_nonlocal_group_kl",
    "pool_teacher_to_pages",
    "compute_group_distillation_loss",
    "IndexerV2Config",
    "CleanGroupIndexer",
    "LayerSharedIndexerStack",
    "BASELINE_METHODS",
    "BaselineDecodeBinding",
    "compute_quest_page_bounds",
    "grouped_selected_attention",
    "ranked_topk_ids",
    "select_baseline_positions",
    "ABLATION_PRESETS",
    "WAVE2_EIGHT_GPU_ARMS",
    "AblationPreset",
]
