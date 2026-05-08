from __future__ import annotations

from dataclasses import dataclass


@dataclass
class SufficientConfig:
    """Configuration for the V1 sufficient-region pipeline.

    Most fields map directly to one decision in the docs:
    - tau_* defines the through/fail rule
    - margin_ratio defines the local search window around the target
    - baseline_value defines how masked-out regions are filled
    - responsibility_threshold/max_depth control coarse-to-fine refinement
    """

    # Target-preservation thresholds used by ThroughChecker.
    tau_iou: float = 0.5
    tau_conf: float = 0.3
    tau_center: float | None = None

    # Local window size around the target rbox.
    margin_ratio: float = 0.25

    # Value written into masked tensor regions.
    baseline_value: float = 0.0

    # Coarse-to-fine refinement controls.
    responsibility_threshold: float = 0.2
    max_depth: int = 2
    min_block_size: int = 4

    # Guard rails against combinatorial explosion.
    max_combinations: int = 256
    combination_chunk_size: int = 32
    include_empty_combination: bool = True

    # Ambiguity handling for same-class nearby detections.
    allow_ambiguous: bool = False
    ambiguous_riou_gap: float = 0.02
    ambiguous_center_gap: float = 8.0
