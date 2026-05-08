from __future__ import annotations

from typing import Any, Callable, Mapping, Optional


ResponseBuilder = Callable[[Mapping[str, Any], Optional[Mapping[str, Any]]], float]


def build_score_drop(base_instance: Mapping[str, Any], matched_instance: Optional[Mapping[str, Any]]) -> float:
    base_score = float(base_instance["score"])
    if matched_instance is None:
        return base_score
    matched_score = float(matched_instance["score"])
    return max(0.0, base_score - matched_score)


def build_riou_drop(_base_instance: Mapping[str, Any], matched_instance: Optional[Mapping[str, Any]]) -> float:
    if matched_instance is None:
        return 1.0
    return max(0.0, 1.0 - float(matched_instance.get("riou", 0.0)))


def build_angle_error(base_instance: Mapping[str, Any], matched_instance: Optional[Mapping[str, Any]]) -> float:
    if matched_instance is None:
        return 180.0
    base_obb = list(base_instance.get("obb", []))
    matched_obb = list(matched_instance.get("obb", []))
    if len(base_obb) != 5 or len(matched_obb) != 5:
        return 180.0
    base_angle = float(base_obb[4])
    matched_angle = float(matched_obb[4])
    diff = abs(base_angle - matched_angle)
    return float(min(diff, abs(diff - 180.0), abs(diff + 180.0)))


def build_miss_flag(_base_instance: Mapping[str, Any], matched_instance: Optional[Mapping[str, Any]]) -> float:
    return 1.0 if matched_instance is None else 0.0


RESPONSE_SPECS: dict[str, dict[str, Any]] = {
    "score_drop": {
        "builder": build_score_drop,
        "description": "Primary response: detector score drop after perturbation.",
        "status": "formal",
    },
    "riou_drop": {
        "builder": build_riou_drop,
        "description": "Reserved response: 1 - matched rotated IoU; unmatched maps to 1.0.",
        "status": "reserved",
    },
    "angle_error": {
        "builder": build_angle_error,
        "description": "Reserved response: absolute angle deviation between base and matched OBB.",
        "status": "reserved",
    },
    "miss_flag": {
        "builder": build_miss_flag,
        "description": "Reserved response: 1.0 when the matched target disappears, else 0.0.",
        "status": "reserved",
    },
}


def list_response_types() -> tuple[str, ...]:
    return tuple(RESPONSE_SPECS.keys())


def get_response_builder(response_type: str) -> ResponseBuilder:
    normalized = str(response_type or "score_drop").strip() or "score_drop"
    if normalized not in RESPONSE_SPECS:
        available = ", ".join(list_response_types())
        raise KeyError(f"Unsupported response_type='{normalized}'. Available: {available}")
    return RESPONSE_SPECS[normalized]["builder"]


def get_response_spec(response_type: str) -> dict[str, Any]:
    normalized = str(response_type or "score_drop").strip() or "score_drop"
    if normalized not in RESPONSE_SPECS:
        available = ", ".join(list_response_types())
        raise KeyError(f"Unsupported response_type='{normalized}'. Available: {available}")
    return dict(RESPONSE_SPECS[normalized])


def build_response_value(
    response_type: str,
    base_instance: Mapping[str, Any],
    matched_instance: Optional[Mapping[str, Any]],
) -> float:
    builder = get_response_builder(response_type)
    return float(builder(base_instance, matched_instance))
