from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
import time

import numpy as np

from .config.suff_config import SufficientConfig
from .core.target import Target
from .core.types import Block, PipelineArtifacts, PreprocessResult
from .core.window import build_window_meta
from .matching import TargetMatcher, ThroughChecker
from .mutants import MutantBuilder, iter_combination_chunks
from .partitioning import GridPartitioner, PartitionState
from .preprocessing import IdentityPreprocessor
from .refinement import RefineController
from .responsibility import ResponsibilityCalculator, build_responsibility_map
from .sufficient_set import SufficientSetBuilder


def _root_block(window_meta) -> Block:
    return Block(
        block_id="root",
        level_id=0,
        x1=window_meta.x1,
        y1=window_meta.y1,
        x2=window_meta.x2,
        y2=window_meta.y2,
        parent_id=None,
    )


def run_single_target(
    image: np.ndarray,
    target: Target,
    detector_runner,
    config: SufficientConfig | None = None,
    *,
    preprocess_result: PreprocessResult | None = None,
    preprocessor=None,
    partitioner=None,
    mutant_builder: MutantBuilder | None = None,
    matcher: TargetMatcher | None = None,
    through_checker: ThroughChecker | None = None,
    responsibility_calculator: ResponsibilityCalculator | None = None,
    refine_controller: RefineController | None = None,
    sufficient_set_builder: SufficientSetBuilder | None = None,
) -> PipelineArtifacts:
    config = config or SufficientConfig()
    preprocessor = preprocessor or IdentityPreprocessor()
    partitioner = partitioner or GridPartitioner()
    mutant_builder = mutant_builder or MutantBuilder()
    matcher = matcher or TargetMatcher()
    through_checker = through_checker or ThroughChecker()
    responsibility_calculator = responsibility_calculator or ResponsibilityCalculator()
    refine_controller = refine_controller or RefineController()
    sufficient_set_builder = sufficient_set_builder or SufficientSetBuilder(
        mutant_builder=mutant_builder,
        matcher=matcher,
        through_checker=through_checker,
    )

    preprocess_result = preprocess_result or preprocessor.preprocess(image)
    window_meta = build_window_meta(preprocess_result.original_shape, target, config.margin_ratio)

    initial_blocks = partitioner.split(window_meta)
    if not initial_blocks:
        initial_blocks = [_root_block(window_meta)]
    state = PartitionState.from_blocks(initial_blocks)

    all_mutant_records = []
    detections_by_mutant = {}
    match_results = {}
    through_decisions = {}
    logs: list[dict[str, object]] = []
    level_scores: dict[int, dict[str, float]] = {}
    current_scores: dict[str, float] = {}
    seen_mutant_ids: set[str] = set()
    timing_stats = {
        "mutant_build_time_sec": 0.0,
        "detector_run_time_sec": 0.0,
    }

    for iteration in range(config.max_depth + 1):
        level_records = []
        current_decisions = {}
        combo_offset = 0
        for combo_chunk in iter_combination_chunks(
            block_ids=[block.block_id for block in state.leaf_blocks],
            include_empty=config.include_empty_combination,
            max_combinations=config.max_combinations,
            chunk_size=config.combination_chunk_size,
        ):
            build_start = time.perf_counter()
            mutant_batch = mutant_builder.build_mutants(
                preprocess_result=preprocess_result,
                blocks=state.leaf_blocks,
                combinations=combo_chunk,
                baseline_value=config.baseline_value,
                mutant_prefix=f"{target.target_id}:level:{iteration}",
                start_index=combo_offset,
            )
            timing_stats["mutant_build_time_sec"] += time.perf_counter() - build_start
            combo_offset += len(combo_chunk)
            duplicate_ids = [record.mutant_id for record in mutant_batch.records if record.mutant_id in seen_mutant_ids]
            if duplicate_ids:
                raise RuntimeError(f"Duplicate mutant ids detected: {duplicate_ids[:5]}")
            seen_mutant_ids.update(record.mutant_id for record in mutant_batch.records)
            detector_start = time.perf_counter()
            current_detections = detector_runner.run_batch(mutant_batch)
            timing_stats["detector_run_time_sec"] += time.perf_counter() - detector_start
            detections_by_mutant.update(current_detections)
            all_mutant_records.extend(mutant_batch.records)
            level_records.extend(mutant_batch.records)

            for record in mutant_batch.records:
                detections = current_detections[record.mutant_id]
                match_result = matcher.match_target(target, detections, config)
                decision = through_checker.check(match_result, config)
                match_results[record.mutant_id] = match_result
                through_decisions[record.mutant_id] = decision
                current_decisions[record.mutant_id] = decision
                logs.append(
                    {
                        "mutant_id": record.mutant_id,
                        "through": decision.through,
                        "reason": decision.reason,
                        "riou": decision.riou,
                        "conf": decision.conf,
                        "active_blocks": "|".join(record.active_blocks),
                        "masked_blocks": "|".join(record.masked_blocks),
                    }
                )

        current_scores = responsibility_calculator.compute(
            block_ids=[block.block_id for block in state.leaf_blocks],
            mutant_records=level_records,
            decisions=current_decisions,
        )
        level_scores[iteration] = dict(current_scores)
        if iteration >= config.max_depth:
            break

        selected_block_ids = refine_controller.select_blocks_to_refine(
            leaf_blocks=state.leaf_blocks,
            block_scores=current_scores,
            mutant_records=mutant_batch.records,
            decisions=current_decisions,
            config=config,
        )
        if not selected_block_ids:
            break
        removed: list[str] = []
        children: list[Block] = []
        for block_id in selected_block_ids:
            block = state.block_index[block_id]
            child_blocks = partitioner.split(window_meta, block)
            if not child_blocks:
                continue
            removed.append(block_id)
            children.extend(child_blocks)
        if not children:
            break
        state = state.replace(removed=removed, added=children)

    responsibility_map = build_responsibility_map(
        image_shape=preprocess_result.original_shape,
        block_scores=current_scores,
        block_index={block.block_id: block for block in state.leaf_blocks},
        level_scores=level_scores,
    )
    rebuild_start = time.perf_counter()
    sufficient_set, _, _, _ = sufficient_set_builder.build(
        preprocess_result=preprocess_result,
        target=target,
        blocks=state.leaf_blocks,
        block_scores=current_scores,
        detector_runner=detector_runner,
        config=config,
    )
    timing_stats["sufficient_rebuild_time_sec"] = time.perf_counter() - rebuild_start

    runtime_stats = dict(timing_stats)
    runtime_stats["mutant_builder"] = dict(getattr(mutant_builder, "stats", {}))
    runtime_stats["detector_runner"] = dict(getattr(detector_runner, "stats", {}))

    return PipelineArtifacts(
        target=target,
        preprocess_result=preprocess_result,
        window_meta=window_meta,
        final_blocks=list(state.leaf_blocks),
        mutant_records=all_mutant_records,
        detections_by_mutant=detections_by_mutant,
        match_results=match_results,
        through_decisions=through_decisions,
        responsibility_map=responsibility_map,
        sufficient_set=sufficient_set,
        logs=logs,
        runtime_stats=runtime_stats,
    )


def run_image_multi_target(
    image: np.ndarray,
    targets: Sequence[Target],
    detector_runner,
    config: SufficientConfig | None = None,
    *,
    preprocessor=None,
) -> dict[str, object]:
    config = config or SufficientConfig()
    preprocessor = preprocessor or IdentityPreprocessor()
    preprocess_result = preprocessor.preprocess(image)
    return {
        target.target_id: run_single_target(
            image=image,
            target=target,
            detector_runner=detector_runner,
            config=config,
            preprocess_result=preprocess_result,
            preprocessor=preprocessor,
        )
        for target in targets
    }


def run_dataset_analysis(
    dataset: Iterable[tuple[str, object]],
    target_selector: Callable[[str, object], Sequence[Target]],
    detector_runner,
    config: SufficientConfig | None = None,
) -> dict[str, object]:
    config = config or SufficientConfig()
    dataset_results: dict[str, object] = {}
    for image_id, image in dataset:
        targets = target_selector(image_id, image)
        dataset_results[image_id] = run_image_multi_target(
            image=image,
            targets=targets,
            detector_runner=detector_runner,
            config=config,
        )
    return dataset_results
