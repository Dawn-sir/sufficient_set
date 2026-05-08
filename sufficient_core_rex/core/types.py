from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

TensorLike = Any


@dataclass(frozen=True)
class SpatialTransform:
    """Affine transform from original image coordinates to tensor coordinates.

    Partitioning/window logic works in original image coordinates, but masking
    is applied on the detector input tensor. This object bridges those spaces.
    """

    scale_x: float = 1.0
    scale_y: float = 1.0
    offset_x: float = 0.0
    offset_y: float = 0.0

    def to_tensor_box(
        self,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        tensor_shape: tuple[int, int],
    ) -> tuple[int, int, int, int]:
        # Floor the start and ceil the end so partially covered pixels are kept
        # inside the masked region after the coordinate conversion.
        h, w = tensor_shape
        tx1 = max(0, min(w, int(np.floor(x1 * self.scale_x + self.offset_x))))
        ty1 = max(0, min(h, int(np.floor(y1 * self.scale_y + self.offset_y))))
        tx2 = max(0, min(w, int(np.ceil(x2 * self.scale_x + self.offset_x))))
        ty2 = max(0, min(h, int(np.ceil(y2 * self.scale_y + self.offset_y))))
        if tx2 < tx1:
            tx1, tx2 = tx2, tx1
        if ty2 < ty1:
            ty1, ty2 = ty2, ty1
        return tx1, ty1, tx2, ty2


@dataclass
class PreprocessResult:
    """Normalized output of preprocessing."""

    tensor: TensorLike
    original_shape: tuple[int, int]
    transform: SpatialTransform = field(default_factory=SpatialTransform)

    @property
    def tensor_shape(self) -> tuple[int, int]:
        # Support both CxHxW and BxCxHxW layouts so the masking code can stay
        # independent of the detector integration details.
        if self.tensor.ndim == 3:
            return int(self.tensor.shape[1]), int(self.tensor.shape[2])
        if self.tensor.ndim == 4:
            return int(self.tensor.shape[2]), int(self.tensor.shape[3])
        raise ValueError(f"Unsupported tensor ndim: {self.tensor.ndim}")


@dataclass(frozen=True)
class Block:
    """One partition cell in original image coordinates."""

    block_id: str
    level_id: int
    x1: int
    y1: int
    x2: int
    y2: int
    parent_id: str | None = None

    @property
    def width(self) -> int:
        return self.x2 - self.x1

    @property
    def height(self) -> int:
        return self.y2 - self.y1

    @property
    def area(self) -> int:
        return max(0, self.width) * max(0, self.height)


@dataclass(frozen=True)
class MutantRecord:
    """Bookkeeping for one masked sample.

    active_blocks are the regions kept from the original tensor; everything
    else is replaced by the baseline value.
    """

    mutant_id: str
    level_id: int
    active_blocks: tuple[str, ...]
    masked_blocks: tuple[str, ...]


@dataclass
class MutantBatch:
    """Tensor batch plus the semantic meaning of each batch row."""

    tensor_batch: TensorLike
    records: list[MutantRecord]


@dataclass(frozen=True)
class DetectionRecord:
    """Detector-agnostic representation of one detection."""

    class_id: int
    rbox: tuple[float, float, float, float, float]
    conf: float


@dataclass(frozen=True)
class MatchResult:
    """Best target-aware match recovered from one mutant output."""

    found: bool
    ambiguous: bool
    class_same: bool
    riou: float
    conf: float
    center_dist: float | None
    matched_det: DetectionRecord | None


@dataclass(frozen=True)
class ThroughDecision:
    """Binary decision used by the ReX-style sufficient-region logic."""

    through: bool
    reason: str
    riou: float | None
    conf: float | None


@dataclass
class ResponsibilityMap:
    """Image-shaped view plus block-level responsibility scores."""

    values: np.ndarray
    level_scores: dict[int, dict[str, float]]
    block_scores: dict[str, float] = field(default_factory=dict)
    block_index: dict[str, Block] = field(default_factory=dict)


@dataclass
class SufficientSet:
    """Final approximation of the sufficient evidence region."""

    sufficient_blocks: list[str]
    sufficient_mask: np.ndarray
    area_ratio: float
    through_after_rebuild: bool


@dataclass
class PipelineArtifacts:
    """Full debugging bundle produced for one target run."""

    target: Any
    preprocess_result: PreprocessResult
    window_meta: Any
    final_blocks: list[Block]
    mutant_records: list[MutantRecord]
    detections_by_mutant: dict[str, list[DetectionRecord]]
    match_results: dict[str, MatchResult]
    through_decisions: dict[str, ThroughDecision]
    responsibility_map: ResponsibilityMap
    sufficient_set: SufficientSet
    logs: list[dict[str, Any]]
    runtime_stats: dict[str, Any] = field(default_factory=dict)
