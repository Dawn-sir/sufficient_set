from __future__ import annotations

from .config.suff_config import SufficientConfig
from .core.types import Block, MutantRecord, ThroughDecision


class RefineController:
    def select_blocks_to_refine(
        self,
        leaf_blocks: list[Block],
        block_scores: dict[str, float],
        mutant_records: list[MutantRecord],
        decisions: dict[str, ThroughDecision],
        config: SufficientConfig,
    ) -> list[str]:
        through_active: set[str] = set()
        for record in mutant_records:
            decision = decisions.get(record.mutant_id)
            if decision is not None and decision.through:
                through_active.update(record.active_blocks)
        selected: list[str] = []
        for block in leaf_blocks:
            if (
                block.block_id in through_active
                and block_scores.get(block.block_id, 0.0) >= config.responsibility_threshold
                and block.width >= config.min_block_size
                and block.height >= config.min_block_size
            ):
                selected.append(block.block_id)
        return selected
