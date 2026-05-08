from __future__ import annotations

import numpy as np

from .config.suff_config import SufficientConfig
from .core.target import Target
from .core.types import (
    Block,
    DetectionRecord,
    MatchResult,
    PreprocessResult,
    SufficientSet,
    ThroughDecision,
)
from .matching import TargetMatcher, ThroughChecker
from .mutants import MutantBuilder


def rank_blocks(block_scores: dict[str, float]) -> list[str]:
    return [block_id for block_id, _ in sorted(block_scores.items(), key=lambda item: (-item[1], item[0]))]


class SufficientSetBuilder:
    """Rebuild a sufficient region from block responsibility scores."""

    def __init__(
        self,
        mutant_builder: MutantBuilder | None = None,
        matcher: TargetMatcher | None = None,
        through_checker: ThroughChecker | None = None,
    ) -> None:
        self.mutant_builder = mutant_builder or MutantBuilder()
        self.matcher = matcher or TargetMatcher()
        self.through_checker = through_checker or ThroughChecker()

    def build(
        self,
        preprocess_result: PreprocessResult,
        target: Target,
        blocks: list[Block],
        block_scores: dict[str, float],
        detector_runner,
        config: SufficientConfig,
    ) -> tuple[SufficientSet, list[DetectionRecord], MatchResult, ThroughDecision]:
        ranked_ids = rank_blocks(block_scores)
        block_index = {block.block_id: block for block in blocks}
        selected_ids: list[str] = []
        last_detections: list[DetectionRecord] = []
        last_match = MatchResult(False, False, False, 0.0, 0.0, None, None)
        last_decision = ThroughDecision(False, "not_started", None, None)

        for rank_idx, block_id in enumerate(ranked_ids, start=1):
            selected_ids.append(block_id)
            mutant_batch = self.mutant_builder.build_mutants(
                preprocess_result=preprocess_result,
                blocks=blocks,
                combinations=[tuple(selected_ids)],
                baseline_value=config.baseline_value,
                mutant_prefix=f"rebuild:{rank_idx}",
            )
            detections_by_mutant = detector_runner.run_batch(mutant_batch)
            record = mutant_batch.records[0]
            last_detections = detections_by_mutant[record.mutant_id]
            last_match = self.matcher.match_target(target, last_detections, config)
            last_decision = self.through_checker.check(last_match, config)
            if last_decision.through:
                break

        mask = np.zeros(preprocess_result.original_shape, dtype=np.uint8)
        for block_id in selected_ids:
            block = block_index[block_id]
            mask[block.y1 : block.y2, block.x1 : block.x2] = 1
        total_area = sum(block_index[block_id].area for block_id in selected_ids)
        full_area = max(1, preprocess_result.original_shape[0] * preprocess_result.original_shape[1])
        sufficient = SufficientSet(
            sufficient_blocks=selected_ids,
            sufficient_mask=mask,
            area_ratio=total_area / full_area,
            through_after_rebuild=last_decision.through,
        )
        return sufficient, last_detections, last_match, last_decision
