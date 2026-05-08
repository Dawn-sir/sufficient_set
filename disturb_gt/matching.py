from __future__ import annotations

from collections import Counter, defaultdict
import json
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence, Union

from disturb_core_sobol.detector import DetectorWrapper
from disturb_core_sobol.geometry import rotated_iou
from disturb_reporting.io_utils import write_csv_rows, write_json, write_jsonl


def load_jsonl_records(path: Union[str, Path]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped:
                continue
            records.append(json.loads(stripped))
    return records


def _safe_int(value: Any, default: int = -1) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return int(default)


def _same_class_candidates(gt_record: dict[str, Any], detections: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    category_id = _safe_int(gt_record.get("category_id"), default=-1)
    return [
        {
            "det_index": int(det_index),
            "det_obb": list(detection["obb"]),
            "det_score": float(detection["score"]),
            "riou": float(rotated_iou(gt_record["gt_obb"], detection["obb"])),
        }
        for det_index, detection in enumerate(detections)
        if _safe_int(detection.get("label"), default=-2) == category_id
    ]


def match_gt_to_detections(
    gt_records: Sequence[dict[str, Any]],
    detections: Sequence[dict[str, Any]],
    *,
    riou_thr: float = 0.3,
    ambiguous_gap: float = 0.03,
) -> list[dict[str, Any]]:
    candidates_by_gt: dict[str, list[dict[str, Any]]] = {}
    pair_pool: list[tuple[float, float, str, int]] = []
    riou_by_det: dict[int, list[tuple[str, float]]] = defaultdict(list)

    for gt_record in gt_records:
        candidates = sorted(
            _same_class_candidates(gt_record, detections),
            key=lambda item: (float(item["riou"]), float(item["det_score"])),
            reverse=True,
        )
        gt_id = str(gt_record["gt_id"])
        candidates_by_gt[gt_id] = candidates
        for candidate in candidates:
            riou_by_det[int(candidate["det_index"])].append((gt_id, float(candidate["riou"])))
            if float(candidate["riou"]) >= float(riou_thr):
                pair_pool.append(
                    (
                        float(candidate["riou"]),
                        float(candidate["det_score"]),
                        gt_id,
                        int(candidate["det_index"]),
                    )
                )

    pair_pool.sort(reverse=True)
    gt_assignments: dict[str, int] = {}
    det_assignments: dict[int, str] = {}
    for _, _, gt_id, det_index in pair_pool:
        if gt_id in gt_assignments or det_index in det_assignments:
            continue
        gt_assignments[gt_id] = det_index
        det_assignments[det_index] = gt_id

    results: list[dict[str, Any]] = []
    for gt_record in gt_records:
        gt_id = str(gt_record["gt_id"])
        candidates = candidates_by_gt.get(gt_id, [])
        best_candidate = candidates[0] if candidates else None
        second_candidate = candidates[1] if len(candidates) > 1 else None
        assigned_det_index = gt_assignments.get(gt_id)

        match_status = "unmatched"
        match_reason = "no_same_class_detection"
        matched_candidate = None

        if assigned_det_index is not None:
            matched_candidate = next(candidate for candidate in candidates if int(candidate["det_index"]) == assigned_det_index)
            det_rivals = sorted(riou_by_det.get(assigned_det_index, []), key=lambda item: item[1], reverse=True)
            rival_riou = float(det_rivals[1][1]) if len(det_rivals) > 1 else 0.0
            second_best_riou = float(second_candidate["riou"]) if second_candidate is not None else 0.0
            assigned_riou = float(matched_candidate["riou"])

            if second_best_riou >= assigned_riou - float(ambiguous_gap) or rival_riou >= assigned_riou - float(ambiguous_gap):
                match_status = "ambiguous"
                match_reason = "close_alternative_match"
            else:
                match_status = "matched"
                match_reason = "greedy_unique_max_riou"
        elif best_candidate is not None:
            best_riou = float(best_candidate["riou"])
            if best_riou >= float(riou_thr):
                match_status = "ambiguous"
                match_reason = "lost_conflict_on_shared_detection"
            else:
                match_status = "unmatched"
                match_reason = "best_riou_below_threshold"

        results.append(
            {
                **gt_record,
                "det_index": None if matched_candidate is None else int(matched_candidate["det_index"]),
                "det_obb": None if matched_candidate is None else list(matched_candidate["det_obb"]),
                "det_score": None if matched_candidate is None else float(matched_candidate["det_score"]),
                "gt_det_riou": 0.0 if matched_candidate is None else float(matched_candidate["riou"]),
                "best_riou": 0.0 if best_candidate is None else float(best_candidate["riou"]),
                "second_best_riou": 0.0 if second_candidate is None else float(second_candidate["riou"]),
                "candidate_count": len(candidates),
                "match_status": match_status,
                "match_reason": match_reason,
                "eligible_for_gt_matched": match_status == "matched",
            }
        )
    return results


def _group_by_image(records: Sequence[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        grouped[str(record["image_id"])].append(dict(record))
    return grouped


def _iter_image_batches(image_records: dict[str, list[dict[str, Any]]], batch_size: int) -> list[list[tuple[str, list[dict[str, Any]]]]]:
    items = sorted(image_records.items(), key=lambda item: item[0])
    return [items[start : start + batch_size] for start in range(0, len(items), batch_size)]


def _build_summary(
    match_records: Sequence[dict[str, Any]],
    *,
    manifest_path: Path,
    output_dir: Path,
    riou_thr: float,
    ambiguous_gap: float,
) -> dict[str, Any]:
    status_counts = Counter(str(record["match_status"]) for record in match_records)
    by_category: dict[str, dict[str, int]] = {}
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in match_records:
        grouped[str(record["category_name"])].append(record)
    for category_name, records in grouped.items():
        category_status = Counter(str(record["match_status"]) for record in records)
        by_category[category_name] = {status: int(count) for status, count in category_status.items()}

    matched_rious = [float(record["gt_det_riou"]) for record in match_records if record["match_status"] == "matched"]
    return {
        "manifest_path": str(manifest_path),
        "output_dir": str(output_dir),
        "riou_threshold": float(riou_thr),
        "ambiguous_gap": float(ambiguous_gap),
        "num_gt_records": len(match_records),
        "num_images": len({str(record["image_id"]) for record in match_records}),
        "status_counts": {status: int(count) for status, count in status_counts.items()},
        "category_status_counts": by_category,
        "matched_mean_riou": 0.0 if not matched_rious else float(sum(matched_rious) / len(matched_rious)),
    }


def match_manifest_with_detector(
    manifest_path: Union[str, Path],
    detector: DetectorWrapper,
    *,
    output_dir: Union[str, Path],
    riou_thr: float = 0.3,
    ambiguous_gap: float = 0.03,
    limit_images: Optional[int] = None,
) -> dict[str, Any]:
    manifest_records = load_jsonl_records(manifest_path)
    image_records = _group_by_image(manifest_records)
    image_items = sorted(image_records.items(), key=lambda item: item[0])
    if limit_images is not None:
        image_items = image_items[: int(limit_images)]
        image_records = dict(image_items)

    all_match_records: list[dict[str, Any]] = []
    batch_size = max(1, int(getattr(detector, "batch_size", 1)))
    for batch in _iter_image_batches(image_records, batch_size):
        image_paths = [records[0]["image_path"] for _, records in batch]
        detections_batch = detector.infer_batch(image_paths)
        for (image_id, gt_records), detections in zip(batch, detections_batch):
            all_match_records.extend(
                match_gt_to_detections(
                    gt_records,
                    detections,
                    riou_thr=riou_thr,
                    ambiguous_gap=ambiguous_gap,
                )
            )

    output_root = Path(output_dir)
    jsonl_path = write_jsonl(all_match_records, output_root / "dota_gt_det_match.jsonl")
    csv_path = write_csv_rows(all_match_records, output_root / "dota_gt_det_match.csv")
    summary = _build_summary(
        all_match_records,
        manifest_path=Path(manifest_path),
        output_dir=output_root,
        riou_thr=riou_thr,
        ambiguous_gap=ambiguous_gap,
    )
    summary_path = write_json(summary, output_root / "dota_gt_det_match_summary.json")
    return {
        "records": all_match_records,
        "jsonl_path": jsonl_path,
        "csv_path": csv_path,
        "summary_path": summary_path,
        "summary": summary,
        "output_dir": output_root,
    }
