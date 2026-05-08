from __future__ import annotations

from typing import Any

from .geometry import rotated_iou


def match_instance(base_instance: dict[str, Any], det_result: list[dict[str, Any]], riou_thr: float = 0.1) -> Any:
    category_id = int(base_instance["category_id"])
    best_match = None
    best_overlap = float("-inf")
    best_score = float("-inf")
    base_obb = tuple(base_instance["obb"])

    for det_index, candidate in enumerate(det_result):
        if int(candidate["label"]) != category_id:
            continue

        overlap = rotated_iou(base_obb, tuple(candidate["obb"]))
        score = float(candidate.get("score", 0.0))
        if overlap > best_overlap or (overlap == best_overlap and score > best_score):
            best_overlap = overlap
            best_score = score
            best_match = (det_index, candidate)

    if best_match is None or best_overlap < riou_thr:
        return None

    det_index, candidate = best_match

    return {
        "image_id": base_instance.get("image_id", ""),
        "image_path": base_instance.get("image_path", ""),
        "category_id": int(candidate["label"]),
        "score": float(candidate["score"]),
        "obb": candidate["obb"],
        "det_index": int(det_index),
        "riou": float(best_overlap),
    }
