from __future__ import annotations

from pathlib import Path
import time
from typing import Any, Mapping, Optional, Union

import numpy as np

from .geometry import rotated_iou
from .matcher import match_instance
from .perturb import TensorPerturber, build_blur_reference
from .regions import build_obb_regions
from .response import build_response_value
from .sampler import get_shared_sobol_samples
from .sobol import analyze_sobol, is_ranking_stable
from .vis import (
    render_image_overview,
    save_image,
    save_json,
    save_matrix_heatmap,
    save_region_heatmap,
    save_region_layout,
)


def _normalize_protocol(cfg: Mapping[str, Any]) -> str:
    protocol = str(cfg.get("protocol", "prediction_driven") or "prediction_driven").strip()
    return protocol or "prediction_driven"


def _build_region_schema_signature(region_names: list[str]) -> str:
    cleaned = [str(name) for name in region_names]
    return f"n={len(cleaned)}::" + "|".join(cleaned)


def _build_global_case_id(image_id: str, case_local_id: str) -> str:
    return f"{image_id}::{case_local_id}"


def select_candidate_instances(
    det_result: list[dict[str, Any]],
    score_thr: float,
    max_instances: int,
    *,
    image_id: str = "",
    image_path: str = "",
    allowed_det_indices: Union[set[int], None] = None,
    gt_metadata_by_det_index: Optional[Mapping[int, Mapping[str, Any]]] = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    filtered: list[tuple[int, dict[str, Any]]] = []
    seen_allowed_det_indices: list[int] = []
    score_filtered_det_indices: list[int] = []
    for det_index, record in enumerate(det_result):
        if allowed_det_indices is not None and det_index not in allowed_det_indices:
            continue
        seen_allowed_det_indices.append(int(det_index))
        score = float(record.get("score", 0.0))
        if score < score_thr:
            score_filtered_det_indices.append(int(det_index))
            continue
        filtered.append((det_index, record))

    filtered.sort(key=lambda item: float(item[1]["score"]), reverse=True)
    selected = filtered[:max_instances]
    truncated_det_indices = [int(det_index) for det_index, _ in filtered[max_instances:]]

    instances: list[dict[str, Any]] = []
    for det_index, record in selected:
        extra = dict(record.get("extra", {}))
        instance = {
            "image_id": str(extra.get("image_id", image_id)),
            "image_path": str(extra.get("image_path", image_path)),
            "category_id": int(record["label"]),
            "score": float(record["score"]),
            "obb": np.asarray(record["obb"], dtype=float),
            "det_index": int(det_index),
        }
        if gt_metadata_by_det_index is not None and int(det_index) in gt_metadata_by_det_index:
            instance.update(dict(gt_metadata_by_det_index[int(det_index)]))
        instances.append(instance)
    missing_allowed_det_indices = (
        sorted(int(det_index) for det_index in allowed_det_indices.difference(seen_allowed_det_indices))
        if allowed_det_indices is not None
        else []
    )
    stats = {
        "allowed_det_index_count": None if allowed_det_indices is None else int(len(allowed_det_indices)),
        "seen_allowed_det_index_count": int(len(seen_allowed_det_indices)),
        "missing_allowed_det_index_count": int(len(missing_allowed_det_indices)),
        "score_filtered_count": int(len(score_filtered_det_indices)),
        "truncated_by_max_instances_count": int(len(truncated_det_indices)),
        "selected_count": int(len(instances)),
        "score_threshold": float(score_thr),
        "max_instances": int(max_instances),
        "missing_allowed_det_indices": missing_allowed_det_indices,
        "score_filtered_det_indices": score_filtered_det_indices,
        "truncated_det_indices": truncated_det_indices,
    }
    return instances, stats


def quick_screen_instances(
    image: Any,
    instances: list[dict[str, Any]],
    detector: Any,
    cfg: Mapping[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if detector is None:
        raise ValueError("quick_screen_instances requires an initialized detector.")

    screening_enabled = bool(cfg.get("enable_screening", True))
    if not screening_enabled:
        return list(instances), {
            "enabled": False,
            "input_count": int(len(instances)),
            "kept_count": int(len(instances)),
            "dropped_count": 0,
            "screening_drop_thr": float(cfg.get("screening_drop_thr", 0.08)),
            "screening_samples": int(cfg.get("screening_samples", 24)),
            "kept_det_indices": [int(instance["det_index"]) for instance in instances],
            "dropped_det_indices": [],
            "dropped_details": [],
        }

    image_array = np.asarray(image)
    shared_reference_image, shared_blurred_reference, shared_reference_dtype = build_blur_reference(
        image_array,
        float(cfg.get("max_blur_sigma", 2.0)),
    )
    kept_instances: list[dict[str, Any]] = []
    dropped_details: list[dict[str, Any]] = []
    screening_limit = max(1, int(cfg.get("screening_samples", 24)))
    screening_thr = float(cfg.get("screening_drop_thr", 0.08))
    riou_thr = float(cfg.get("match_riou_thr", 0.1))
    response_type = str(cfg.get("response_type", "score_drop"))

    for instance in instances:
        regions = build_obb_regions(
            obb=instance["obb"],
            image_shape=image_array.shape,
            grid=tuple(cfg.get("region_grid", (4, 4))),
            context_expand=float(cfg.get("context_expand", 1.3)),
            use_context_ring=bool(cfg.get("use_context_ring", True)),
        )
        perturber = TensorPerturber(
            perturb_type=str(cfg.get("perturb_type", "blur")),
            max_sigma=float(cfg.get("max_blur_sigma", 2.0)),
        )
        perturber.prepare_case(
            image_array,
            regions,
            shared_reference_image=shared_reference_image,
            shared_blurred_reference=shared_blurred_reference,
            shared_reference_dtype=shared_reference_dtype,
        )

        strengths = _build_screening_strengths(len(regions), screening_limit)
        mutant_images = [perturber.apply_to_existing(image_array, strength) for strength in strengths]
        detections_batch = detector.infer_batch(mutant_images)

        responses = [
            build_response_value(response_type, instance, match_instance(instance, detections, riou_thr=riou_thr))
            for detections in detections_batch
        ]
        if not responses:
            continue

        max_drop = max(responses)
        mean_drop = float(np.mean(responses))
        if max(max_drop, mean_drop) >= screening_thr:
            kept_instances.append(
                {
                    **instance,
                    "screening_stats": {
                        "max_score_drop": float(max_drop),
                        "mean_score_drop": mean_drop,
                        "num_screening_samples": len(responses),
                    },
                }
            )
        else:
            dropped_details.append(
                {
                    "det_index": int(instance["det_index"]),
                    "max_score_drop": float(max_drop),
                    "mean_score_drop": mean_drop,
                    "num_screening_samples": int(len(responses)),
                }
            )

    return kept_instances, {
        "enabled": True,
        "input_count": int(len(instances)),
        "kept_count": int(len(kept_instances)),
        "dropped_count": int(len(instances) - len(kept_instances)),
        "screening_drop_thr": float(screening_thr),
        "screening_samples": int(screening_limit),
        "kept_det_indices": [int(instance["det_index"]) for instance in kept_instances],
        "dropped_det_indices": [int(item["det_index"]) for item in dropped_details],
        "dropped_details": dropped_details,
    }


def _build_screening_strengths(num_regions: int, max_samples: int) -> list[np.ndarray]:
    strengths: list[np.ndarray] = []
    for region_idx in range(num_regions):
        vector = np.zeros((num_regions,), dtype=float)
        vector[region_idx] = 0.7
        strengths.append(vector)
        if len(strengths) >= max_samples:
            return strengths

    if len(strengths) < max_samples:
        strengths.append(np.full((num_regions,), 0.35, dtype=float))
    return strengths[:max_samples]


def _expand_obb(obb: np.ndarray, expand_ratio: float) -> np.ndarray:
    expanded = np.asarray(obb, dtype=float).copy()
    expanded[2] *= float(expand_ratio)
    expanded[3] *= float(expand_ratio)
    return expanded


def _instances_overlap(first: dict[str, Any], second: dict[str, Any], expand_ratio: float) -> bool:
    overlap = rotated_iou(tuple(_expand_obb(first["obb"], expand_ratio)), tuple(_expand_obb(second["obb"], expand_ratio)))
    return overlap > 1e-8


def group_non_overlapping_instances(instances: list[dict[str, Any]], expand_ratio: float = 1.3) -> list[list[dict[str, Any]]]:
    groups: list[list[dict[str, Any]]] = []
    sorted_instances = sorted(instances, key=lambda item: float(item["score"]), reverse=True)
    for instance in sorted_instances:
        placed = False
        for group in groups:
            if all(not _instances_overlap(instance, existing, expand_ratio) for existing in group):
                group.append(instance)
                placed = True
                break
        if not placed:
            groups.append([instance])
    return groups


def run_adaptive_sobol_for_image(image: Any, instances: list[dict[str, Any]], detector: Any, cfg: Any) -> dict[str, Any]:
    if detector is None:
        raise ValueError("run_adaptive_sobol_for_image requires an initialized detector.")

    image_array = np.asarray(image)
    groups = group_non_overlapping_instances(instances, expand_ratio=float(cfg.get("context_expand", 1.3)))
    all_cases: list[dict[str, Any]] = []
    group_summaries: list[dict[str, Any]] = []
    case_index = 0

    for group_id, group in enumerate(groups):
        cases = _run_group_adaptive_sobol(image_array, group, detector, cfg, group_id=group_id, start_case_index=case_index)
        group_summaries.append(
            {
                "group_id": group_id,
                "case_ids": [case["case_id"] for case in cases],
                "det_indices": [int(case["instance"]["det_index"]) for case in cases],
            }
        )
        all_cases.extend(cases)
        case_index += len(cases)

    return {"groups": group_summaries, "cases": all_cases}


def _run_group_adaptive_sobol(
    image: np.ndarray,
    group: list[dict[str, Any]],
    detector: Any,
    cfg: Mapping[str, Any],
    *,
    group_id: int,
    start_case_index: int,
) -> list[dict[str, Any]]:
    shared_reference_image, shared_blurred_reference, shared_reference_dtype = build_blur_reference(
        image,
        float(cfg.get("max_blur_sigma", 2.0)),
    )
    case_states: list[dict[str, Any]] = []
    for offset, instance in enumerate(group):
        regions = build_obb_regions(
            obb=instance["obb"],
            image_shape=image.shape,
            grid=tuple(cfg.get("region_grid", (4, 4))),
            context_expand=float(cfg.get("context_expand", 1.3)),
            use_context_ring=bool(cfg.get("use_context_ring", True)),
        )
        perturber = TensorPerturber(
            perturb_type=str(cfg.get("perturb_type", "blur")),
            max_sigma=float(cfg.get("max_blur_sigma", 2.0)),
        )
        perturber.prepare_case(
            image,
            regions,
            shared_reference_image=shared_reference_image,
            shared_blurred_reference=shared_blurred_reference,
            shared_reference_dtype=shared_reference_dtype,
        )
        case_states.append(
            {
                "case_id": f"case_{start_case_index + offset:02d}",
                "group_id": group_id,
                "instance": instance,
                "regions": regions,
                "perturber": perturber,
                "prev_st": None,
                "stopped_early": False,
                "sample_history": [],
            }
        )

    num_regions = len(case_states[0]["regions"]) if case_states else 0
    calc_second_order = bool(cfg.get("calc_second_order", True))
    batch_size = max(1, int(cfg.get("batch_size", 8)))
    sample_cache_dir = cfg.get("sample_cache_dir")
    riou_thr = float(cfg.get("match_riou_thr", 0.1))
    base_samples = list(cfg.get("sobol_base_samples", [64, 128, 256, 512]))
    last_base_n = int(base_samples[-1]) if base_samples else 0
    response_type = str(cfg.get("response_type", "score_drop"))

    for base_n in base_samples:
        samples = get_shared_sobol_samples(
            num_regions=num_regions,
            base_n=int(base_n),
            calc_second_order=calc_second_order,
            cache_dir=str(sample_cache_dir) if sample_cache_dir else None,
        )
        design = np.asarray(samples["design"], dtype=float)
        responses_by_case = {case["case_id"]: [] for case in case_states}

        for start in range(0, len(design), batch_size):
            strength_chunk = design[start : start + batch_size]
            mutant_images = []
            for strengths in strength_chunk:
                group_keep_map = np.ones(image.shape[:2], dtype=np.float64)
                for case in case_states:
                    group_keep_map *= case["perturber"].build_keep_map(strengths)
                mutated = case_states[0]["perturber"].apply_keep_map(image, group_keep_map)
                mutant_images.append(mutated)
            detections_batch = detector.infer_batch(mutant_images)
            for detections in detections_batch:
                for case in case_states:
                    matched = match_instance(case["instance"], detections, riou_thr=riou_thr)
                    responses_by_case[case["case_id"]].append(
                        build_response_value(response_type, case["instance"], matched)
                    )

        stable_flags: list[bool] = []
        for case in case_states:
            response_values = np.asarray(responses_by_case[case["case_id"]], dtype=float)
            sobol_result = analyze_sobol(
                {"num_vars": num_regions, "base_n": int(base_n)},
                response_values,
                calc_second_order=calc_second_order,
            )
            stable = case["prev_st"] is not None and is_ranking_stable(
                case["prev_st"],
                sobol_result["ST"],
                topk=int(cfg.get("stable_topk", 5)),
                overlap_thr=float(cfg.get("stable_overlap_thr", 0.8)),
            )
            case["prev_st"] = np.asarray(sobol_result["ST"], dtype=float)
            case["sobol"] = sobol_result
            case["responses"] = response_values
            case["final_base_samples"] = int(base_n)
            case["stopped_early"] = bool(stable and int(base_n) != last_base_n)
            case["response_stats"] = _summarize_response_stats(response_values)
            case["sample_history"].append({"base_n": int(base_n), "stable": bool(stable)})
            stable_flags.append(bool(stable))

        if case_states and all(stable_flags):
            break

    for case in case_states:
        case.pop("perturber", None)
    return case_states


def _summarize_response_stats(responses: np.ndarray) -> dict[str, float]:
    return {
        "min": float(np.min(responses)),
        "max": float(np.max(responses)),
        "mean": float(np.mean(responses)),
        "std": float(np.std(responses)),
    }


def _load_image_rgb(image_path: Union[str, Path]) -> np.ndarray:
    try:
        from PIL import Image
    except ImportError as exc:  # pragma: no cover - optional dependency path
        raise RuntimeError("Pillow is required for loading images.") from exc

    with Image.open(image_path) as image:
        return np.asarray(image.convert("RGB"))


def run_image_disturbance_pipeline(
    image_path: Union[str, Path],
    detector: Any,
    cfg: Mapping[str, Any],
    out_dir: Union[str, Path],
) -> dict[str, Any]:
    total_start = time.perf_counter()
    image_path = Path(image_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    image_id = image_path.stem
    protocol = _normalize_protocol(cfg)

    summary = {
        "image_id": image_id,
        "image_path": str(image_path),
        "protocol": protocol,
        "status": "pending_detector",
        "num_raw_detections": 0,
        "num_candidate_instances": 0,
        "num_screened_instances": 0,
        "num_detected_instances": 0,
        "num_analyzed_instances": 0,
        "num_valid_cases": 0,
        "num_invalid_cases": 0,
        "case_ids": [],
        "case_local_ids": [],
        "case_result_paths": [],
        "group_summaries": [],
        "result_dir": str(out_dir),
        "candidate_selection": {},
        "screening": {},
        "timing": {
            "load_image_seconds": 0.0,
            "initial_detect_seconds": 0.0,
            "candidate_select_seconds": 0.0,
            "screening_seconds": 0.0,
            "sobol_seconds": 0.0,
            "visualization_seconds": 0.0,
            "summary_save_seconds": 0.0,
            "total_seconds": 0.0,
        },
    }

    if detector is None:
        save_start = time.perf_counter()
        save_json(summary, out_dir / "image_result.json")
        summary["timing"]["summary_save_seconds"] = float(time.perf_counter() - save_start)
        summary["timing"]["total_seconds"] = float(
            summary["timing"]["load_image_seconds"]
            + summary["timing"]["initial_detect_seconds"]
            + summary["timing"]["candidate_select_seconds"]
            + summary["timing"]["screening_seconds"]
            + summary["timing"]["sobol_seconds"]
            + summary["timing"]["visualization_seconds"]
            + summary["timing"]["summary_save_seconds"]
        )
        save_json(summary, out_dir / "image_result.json")
        return summary

    load_start = time.perf_counter()
    image = _load_image_rgb(image_path)
    summary["timing"]["load_image_seconds"] = float(time.perf_counter() - load_start)

    infer_start = time.perf_counter()
    detections = detector.infer_one(str(image_path))
    summary["timing"]["initial_detect_seconds"] = float(time.perf_counter() - infer_start)

    det_indices_cfg = cfg.get("candidate_det_indices")
    allowed_det_indices = None if det_indices_cfg in (None, "") else {int(idx) for idx in det_indices_cfg}
    gt_metadata_by_det_index = cfg.get("gt_metadata_by_det_index")

    select_start = time.perf_counter()
    candidate_instances, candidate_selection_stats = select_candidate_instances(
        detections,
        score_thr=float(cfg.get("instance_score_thr", 0.5)),
        max_instances=int(cfg.get("max_instances_per_image", 50)),
        image_id=image_path.stem,
        image_path=str(image_path),
        allowed_det_indices=allowed_det_indices,
        gt_metadata_by_det_index=gt_metadata_by_det_index if isinstance(gt_metadata_by_det_index, Mapping) else None,
    )
    summary["timing"]["candidate_select_seconds"] = float(time.perf_counter() - select_start)
    summary["candidate_selection"] = candidate_selection_stats

    screening_start = time.perf_counter()
    if candidate_instances:
        screened_instances, screening_stats = quick_screen_instances(image, candidate_instances, detector, cfg)
    else:
        screened_instances, screening_stats = [], {
            "enabled": bool(cfg.get("enable_screening", True)),
            "input_count": 0,
            "kept_count": 0,
            "dropped_count": 0,
            "screening_drop_thr": float(cfg.get("screening_drop_thr", 0.08)),
            "screening_samples": int(cfg.get("screening_samples", 24)),
            "kept_det_indices": [],
            "dropped_det_indices": [],
            "dropped_details": [],
        }
    summary["timing"]["screening_seconds"] = float(time.perf_counter() - screening_start)
    summary["screening"] = screening_stats

    summary["status"] = "screened_out" if candidate_instances and not screened_instances else "completed"
    summary["num_raw_detections"] = len(detections)
    summary["num_candidate_instances"] = len(candidate_instances)
    summary["num_screened_instances"] = len(screened_instances)
    summary["num_detected_instances"] = len(detections)
    summary["num_analyzed_instances"] = len(screened_instances)
    if protocol == "gt_matched":
        inferred_manifest_target_count = (
            len(gt_metadata_by_det_index) if isinstance(gt_metadata_by_det_index, Mapping) else 0
        )
        manifest_target_count = int(cfg.get("manifest_target_count", inferred_manifest_target_count))
        summary["gt_matched_flow"] = {
            "manifest_target_count": manifest_target_count,
            "allowed_det_index_count": candidate_selection_stats.get("allowed_det_index_count"),
            "missing_allowed_det_index_count": candidate_selection_stats.get("missing_allowed_det_index_count", 0),
            "score_filtered_count": candidate_selection_stats.get("score_filtered_count", 0),
            "truncated_by_max_instances_count": candidate_selection_stats.get("truncated_by_max_instances_count", 0),
            "candidate_count": int(len(candidate_instances)),
            "screening_enabled": bool(screening_stats.get("enabled", True)),
            "screened_out_count": int(screening_stats.get("dropped_count", 0)),
            "analyzed_count": int(len(screened_instances)),
            "missing_allowed_det_indices": candidate_selection_stats.get("missing_allowed_det_indices", []),
            "score_filtered_det_indices": candidate_selection_stats.get("score_filtered_det_indices", []),
            "screened_out_det_indices": screening_stats.get("dropped_det_indices", []),
        }

    if not screened_instances:
        visualization_start = time.perf_counter()
        overview = render_image_overview(image, detections, [])
        save_image(overview, out_dir / "image_overview.png")
        summary["timing"]["visualization_seconds"] = float(time.perf_counter() - visualization_start)
        save_start = time.perf_counter()
        save_json(summary, out_dir / "image_result.json")
        summary["timing"]["summary_save_seconds"] = float(time.perf_counter() - save_start)
        summary["timing"]["total_seconds"] = float(
            summary["timing"]["load_image_seconds"]
            + summary["timing"]["initial_detect_seconds"]
            + summary["timing"]["candidate_select_seconds"]
            + summary["timing"]["screening_seconds"]
            + summary["timing"]["sobol_seconds"]
            + summary["timing"]["visualization_seconds"]
            + summary["timing"]["summary_save_seconds"]
        )
        save_json(summary, out_dir / "image_result.json")
        return summary

    sobol_start = time.perf_counter()
    adaptive_result = run_adaptive_sobol_for_image(image, screened_instances, detector, cfg)
    summary["timing"]["sobol_seconds"] = float(time.perf_counter() - sobol_start)
    summary["group_summaries"] = adaptive_result["groups"]

    visualization_start = time.perf_counter()
    overview = render_image_overview(image, detections, [case["instance"] for case in adaptive_result["cases"]])
    save_image(overview, out_dir / "image_overview.png")

    case_result_paths: list[str] = []
    case_ids: list[str] = []
    case_local_ids: list[str] = []
    for case in adaptive_result["cases"]:
        case_local_id = str(case["case_id"])
        case_dir = out_dir / case_local_id
        case_dir.mkdir(parents=True, exist_ok=True)

        save_region_layout(image, case["instance"]["obb"], case["regions"], case_dir / "vis_layout.png")
        save_region_heatmap(image, case["regions"], case["sobol"]["S1"], case_dir / "vis_s1.png")
        save_region_heatmap(image, case["regions"], case["sobol"]["ST"], case_dir / "vis_st.png")
        save_region_heatmap(image, case["regions"], case["sobol"]["interaction_mass"], case_dir / "vis_interaction_mass.png")
        save_matrix_heatmap(case["sobol"]["S2"], case_dir / "vis_s2.png", title="S2 Interaction Matrix")

        region_names = [region["region_name"] for region in case["regions"]]
        global_case_id = _build_global_case_id(str(case["instance"]["image_id"]), case_local_id)
        stable = bool(case["sample_history"] and case["sample_history"][-1].get("stable", False))
        case_payload = {
            "case_id": global_case_id,
            "case_local_id": case_local_id,
            "case_global_id": global_case_id,
            "group_id": case["group_id"],
            "protocol": protocol,
            "image_id": str(case["instance"]["image_id"]),
            "image_path": str(case["instance"]["image_path"]),
            "category_id": int(case["instance"]["category_id"]),
            "category_name": case["instance"].get("category_name"),
            "base_score": float(case["instance"]["score"]),
            "obb": case["instance"]["obb"],
            "instance": case["instance"],
            "region_count": len(case["regions"]),
            "region_names": region_names,
            "schema_signature": _build_region_schema_signature(region_names),
            "sample_history": case["sample_history"],
            "response_stats": case["response_stats"],
            "response_mean": float(case["response_stats"]["mean"]),
            "response_std": float(case["response_stats"]["std"]),
            "stable": stable,
            "stopped_early": case["stopped_early"],
            "final_base_samples": case["final_base_samples"],
            "used_base_n": int(case["final_base_samples"]),
            "response_type": str(cfg.get("response_type", "score_drop")),
            "perturb_type": str(cfg.get("perturb_type", "blur")),
            "calc_second_order": bool(cfg.get("calc_second_order", True)),
            "S1": case["sobol"]["S1"],
            "ST": case["sobol"]["ST"],
            "S2": case["sobol"]["S2"],
            "interaction_mass": case["sobol"]["interaction_mass"],
        }
        for key in (
            "gt_id",
            "gt_obb",
            "gt_qbox",
            "gt_det_riou",
            "match_status",
            "match_reason",
            "difficult",
            "eligible_for_gt_matched",
            "det_score_from_match",
        ):
            if key in case["instance"]:
                case_payload[key] = case["instance"][key]
        save_json(case_payload, case_dir / "sobol_result.json")
        case_result_paths.append(str(case_dir / "sobol_result.json"))
        case_ids.append(global_case_id)
        case_local_ids.append(case_local_id)

    summary["case_result_paths"] = case_result_paths
    summary["case_ids"] = case_ids
    summary["case_local_ids"] = case_local_ids
    summary["num_valid_cases"] = len(case_result_paths)
    summary["num_invalid_cases"] = 0
    summary["timing"]["visualization_seconds"] = float(time.perf_counter() - visualization_start)
    save_start = time.perf_counter()
    save_json(summary, out_dir / "image_result.json")
    summary["timing"]["summary_save_seconds"] = float(time.perf_counter() - save_start)
    summary["timing"]["total_seconds"] = float(
        summary["timing"]["load_image_seconds"]
        + summary["timing"]["initial_detect_seconds"]
        + summary["timing"]["candidate_select_seconds"]
        + summary["timing"]["screening_seconds"]
        + summary["timing"]["sobol_seconds"]
        + summary["timing"]["visualization_seconds"]
        + summary["timing"]["summary_save_seconds"]
    )
    save_json(summary, out_dir / "image_result.json")
    return summary
