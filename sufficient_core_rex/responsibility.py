from __future__ import annotations

import numpy as np

from .core.types import Block, MutantRecord, ResponsibilityMap, ThroughDecision


class ResponsibilityCalculator:
    """Compute V1 block responsibility scores."""

    def compute(
        self,
        block_ids: list[str],
        mutant_records: list[MutantRecord],
        decisions: dict[str, ThroughDecision],
    ) -> dict[str, float]:
        scores = {block_id: 0.0 for block_id in block_ids}
        decision_by_set = {
            frozenset(record.active_blocks): decisions.get(record.mutant_id)
            for record in mutant_records
            if record.mutant_id in decisions
        }
        for record in mutant_records:
            decision = decisions.get(record.mutant_id)
            if decision is None or not decision.through:
                continue
            active = frozenset(record.active_blocks)
            if not active:
                continue
            candidate_value = 1.0 / len(active)
            for block_id in active:
                subset_decision = decision_by_set.get(active - {block_id})
                if subset_decision is None:
                    continue
                if subset_decision.reason == "ambiguous":
                    continue
                if not subset_decision.through:
                    scores[block_id] = max(scores[block_id], candidate_value)
        return scores


def build_responsibility_map(
    image_shape: tuple[int, int],
    block_scores: dict[str, float],
    block_index: dict[str, Block],
    level_scores: dict[int, dict[str, float]],
) -> ResponsibilityMap:
    values = np.zeros(image_shape, dtype=float)
    for block_id, score in block_scores.items():
        block = block_index[block_id]
        current = values[block.y1 : block.y2, block.x1 : block.x2]
        current[:] = np.maximum(current, score)
    return ResponsibilityMap(
        values=values,
        level_scores=level_scores,
        block_scores=dict(block_scores),
        block_index=dict(block_index),
    )
