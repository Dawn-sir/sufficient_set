"""Sufficient-region core package for ReX-style mmrotate analysis."""

from .config.suff_config import SufficientConfig
from .core.target import Target
from .core.types import (
    Block,
    DetectionRecord,
    MatchResult,
    MutantBatch,
    MutantRecord,
    PipelineArtifacts,
    PreprocessResult,
    ResponsibilityMap,
    SpatialTransform,
    SufficientSet,
    ThroughDecision,
)
from .core.window import WindowMeta
from .pipeline_core import run_dataset_analysis, run_image_multi_target, run_single_target

__all__ = [
    "Block",
    "DetectionRecord",
    "MatchResult",
    "MutantBatch",
    "MutantRecord",
    "PipelineArtifacts",
    "PreprocessResult",
    "ResponsibilityMap",
    "SpatialTransform",
    "SufficientConfig",
    "SufficientSet",
    "Target",
    "ThroughDecision",
    "WindowMeta",
    "run_dataset_analysis",
    "run_image_multi_target",
    "run_single_target",
]
