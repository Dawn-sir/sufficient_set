from __future__ import annotations

from dataclasses import dataclass, field

from .core.types import Block
from .core.window import WindowMeta


class GridPartitioner:
    """Rule-based 2x2 recursive partitioner."""

    def split(self, window_meta: WindowMeta, parent_block: Block | None = None) -> list[Block]:
        if parent_block is None:
            level_id = 0
            parent_id = None
            x1, y1, x2, y2 = window_meta.x1, window_meta.y1, window_meta.x2, window_meta.y2
            prefix = "root"
        else:
            level_id = parent_block.level_id + 1
            parent_id = parent_block.block_id
            x1, y1, x2, y2 = parent_block.x1, parent_block.y1, parent_block.x2, parent_block.y2
            prefix = parent_block.block_id
        if x2 - x1 < 2 or y2 - y1 < 2:
            return []
        mid_x = x1 + (x2 - x1) // 2
        mid_y = y1 + (y2 - y1) // 2
        coords = [
            (x1, y1, mid_x, mid_y),
            (mid_x, y1, x2, mid_y),
            (x1, mid_y, mid_x, y2),
            (mid_x, mid_y, x2, y2),
        ]
        blocks: list[Block] = []
        for idx, (bx1, by1, bx2, by2) in enumerate(coords):
            if bx2 <= bx1 or by2 <= by1:
                continue
            blocks.append(
                Block(
                    block_id=f"{prefix}.{idx}",
                    level_id=level_id,
                    x1=bx1,
                    y1=by1,
                    x2=bx2,
                    y2=by2,
                    parent_id=parent_id,
                )
            )
        return blocks


@dataclass
class PartitionState:
    leaf_blocks: list[Block]
    block_index: dict[str, Block] = field(default_factory=dict)

    @classmethod
    def from_blocks(cls, blocks: list[Block]) -> "PartitionState":
        return cls(leaf_blocks=list(blocks), block_index={block.block_id: block for block in blocks})

    def replace(self, removed: list[str], added: list[Block]) -> "PartitionState":
        removed_set = set(removed)
        next_blocks = [block for block in self.leaf_blocks if block.block_id not in removed_set]
        next_blocks.extend(added)
        return PartitionState.from_blocks(next_blocks)
