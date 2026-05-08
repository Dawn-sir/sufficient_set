from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from dataclasses import replace
from itertools import combinations
import time
from typing import Any

import numpy as np

from .core.types import Block, DetectionRecord, MutantBatch, MutantRecord, PreprocessResult
from .preprocessing import apply_block_mask, build_torch_keep_mask


def _is_torch_tensor(value: Any) -> bool:
    return value.__class__.__module__.startswith("torch") and hasattr(value, "clone")


def enumerate_combinations(
    block_ids: Iterable[str],
    include_empty: bool = True,
    max_combinations: int | None = None,
) -> list[tuple[str, ...]]:
    """Enumerate the active-block subsets for the current partition level."""

    ordered = tuple(block_ids)
    start = 0 if include_empty else 1
    results: list[tuple[str, ...]] = []
    for size in range(start, len(ordered) + 1):
        for combo in combinations(ordered, size):
            results.append(combo)
            if max_combinations is not None and len(results) >= max_combinations:
                return results
    return results


def iter_combination_chunks(
    block_ids: Iterable[str],
    include_empty: bool = True,
    max_combinations: int | None = None,
    chunk_size: int = 32,
) -> Iterator[list[tuple[str, ...]]]:
    """Yield combination lists in small chunks to cap host-memory usage."""

    ordered = tuple(block_ids)
    start = 0 if include_empty else 1
    emitted = 0
    current_chunk: list[tuple[str, ...]] = []
    chunk_limit = max(1, int(chunk_size))

    for size in range(start, len(ordered) + 1):
        for combo in combinations(ordered, size):
            current_chunk.append(combo)
            emitted += 1

            if len(current_chunk) >= chunk_limit:
                yield current_chunk
                current_chunk = []

            if max_combinations is not None and emitted >= max_combinations:
                if current_chunk:
                    yield current_chunk
                return

    if current_chunk:
        yield current_chunk


class MutantBuilder:
    """Materialize masked detector inputs from block combinations."""

    def __init__(self, *, force_numpy: bool = False) -> None:
        self.force_numpy = force_numpy
        self.stats: dict[str, float | int | str] = {
            "build_calls": 0,
            "build_items": 0,
            "build_time_sec": 0.0,
            "tensor_backend": "numpy",
        }

    def build_mutants(
        self,
        preprocess_result: PreprocessResult,
        blocks: Iterable[Block],
        combinations: Iterable[tuple[str, ...]],
        baseline_value: float = 0.0,
        mutant_prefix: str = "mut",
        start_index: int = 0,
    ) -> MutantBatch:
        build_start = time.perf_counter()
        block_list = list(blocks)
        block_index = {block.block_id: block for block in block_list}
        combination_list = list(combinations)
        records: list[MutantRecord] = []
        max_level = max((block.level_id for block in block_list), default=0)
        for combo_idx, active_ids in enumerate(combination_list):
            active_set = tuple(sorted(active_ids))
            masked_ids = tuple(sorted(block_id for block_id in block_index if block_id not in active_set))
            records.append(
                MutantRecord(
                    mutant_id=f"{mutant_prefix}:{start_index + combo_idx}",
                    level_id=max_level,
                    active_blocks=active_set,
                    masked_blocks=masked_ids,
                )
            )

        if _is_torch_tensor(preprocess_result.tensor) and not self.force_numpy:
            batch = self._build_torch_batch(
                preprocess_result=preprocess_result,
                block_index=block_index,
                combination_list=combination_list,
                baseline_value=baseline_value,
                records=records,
            )
        else:
            batch = self._build_numpy_batch(
                preprocess_result=preprocess_result,
                block_index=block_index,
                combination_list=combination_list,
                baseline_value=baseline_value,
                records=records,
            )

        self.stats["build_calls"] = int(self.stats["build_calls"]) + 1
        self.stats["build_items"] = int(self.stats["build_items"]) + len(records)
        self.stats["build_time_sec"] = float(self.stats["build_time_sec"]) + (time.perf_counter() - build_start)
        self.stats["tensor_backend"] = tensor_backend(batch.tensor_batch)
        return batch

    def _build_numpy_batch(
        self,
        preprocess_result: PreprocessResult,
        block_index: dict[str, Block],
        combination_list: list[tuple[str, ...]],
        baseline_value: float,
        records: list[MutantRecord],
    ) -> MutantBatch:
        if _is_torch_tensor(preprocess_result.tensor):
            preprocess_result = replace(
                preprocess_result,
                tensor=preprocess_result.tensor.detach().cpu().numpy(),
            )
        tensor_list: list[np.ndarray] = []
        for active_ids in combination_list:
            active_set = tuple(sorted(active_ids))
            active_blocks = [block_index[block_id] for block_id in active_set]
            tensor_list.append(
                np.asarray(
                    apply_block_mask(
                        preprocess_result=preprocess_result,
                        active_blocks=active_blocks,
                        baseline_value=baseline_value,
                    )
                )
            )
        if not tensor_list:
            empty_shape = (0,) + tuple(preprocess_result.tensor.shape)
            return MutantBatch(
                tensor_batch=np.empty(empty_shape, dtype=np.asarray(preprocess_result.tensor).dtype),
                records=records,
            )
        return MutantBatch(tensor_batch=np.stack(tensor_list, axis=0), records=records)

    def _build_torch_batch(
        self,
        preprocess_result: PreprocessResult,
        block_index: dict[str, Block],
        combination_list: list[tuple[str, ...]],
        baseline_value: float,
        records: list[MutantRecord],
    ) -> MutantBatch:
        import torch

        source = preprocess_result.tensor
        if source.ndim == 4:
            if source.shape[0] != 1:
                raise ValueError("Torch mutant building expects a single preprocessed image.")
            source_3d = source[0]
        elif source.ndim == 3:
            source_3d = source
        else:
            raise ValueError(f"Unsupported tensor ndim: {source.ndim}")

        if not combination_list:
            empty_shape = (0,) + tuple(source_3d.shape)
            return MutantBatch(
                tensor_batch=torch.empty(empty_shape, dtype=source_3d.dtype, device=source_3d.device),
                records=records,
            )

        masks = []
        for active_ids in combination_list:
            active_blocks = [block_index[block_id] for block_id in tuple(sorted(active_ids))]
            masks.append(build_torch_keep_mask(preprocess_result, active_blocks, device=source_3d.device))
        keep_masks = torch.stack(masks, dim=0).unsqueeze(1)
        batch = source_3d.unsqueeze(0).expand(len(combination_list), -1, -1, -1).clone()
        fill_value = batch.new_tensor(baseline_value)
        batch = torch.where(keep_masks, batch, fill_value)
        return MutantBatch(tensor_batch=batch.contiguous(), records=records)


def tensor_backend(value: Any) -> str:
    if _is_torch_tensor(value):
        return "torch_cuda" if value.device.type == "cuda" else "torch_cpu"
    return "numpy"


@dataclass
class MutantCache:
    values: dict[str, list[DetectionRecord]] = field(default_factory=dict)

    def has(self, mutant_id: str) -> bool:
        return mutant_id in self.values

    def get(self, mutant_id: str) -> list[DetectionRecord] | None:
        return self.values.get(mutant_id)

    def set(self, mutant_id: str, detections: list[DetectionRecord]) -> None:
        self.values[mutant_id] = list(detections)
