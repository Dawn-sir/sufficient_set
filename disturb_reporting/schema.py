from __future__ import annotations

import math
import re
from typing import Any, Optional, Sequence


DEFAULT_PROTOCOL = "prediction_driven"
GRID_REGION_RE = re.compile(r"^(?:grid|inner)_r(\d+)_c(\d+)$")
NON_ALNUM_RE = re.compile(r"[^0-9a-zA-Z]+")
CONTEXT_REGION_ALIASES = {
    "context_top": "top",
    "context_front": "top",
    "context_bottom": "bottom",
    "context_back": "bottom",
    "context_left": "left",
    "context_right": "right",
}
DOTA_V15_CLASS_NAMES = (
    "plane",
    "baseball_diamond",
    "bridge",
    "ground_track_field",
    "small_vehicle",
    "large_vehicle",
    "ship",
    "tennis_court",
    "basketball_court",
    "storage_tank",
    "soccer_ball_field",
    "roundabout",
    "harbor",
    "swimming_pool",
    "helicopter",
    "container_crane",
)


def coalesce(*values: Any) -> Any:
    for value in values:
        if value is None:
            continue
        if isinstance(value, str) and not value.strip():
            continue
        return value
    return None


def normalize_protocol(value: Any) -> str:
    protocol = str(value or DEFAULT_PROTOCOL).strip()
    return protocol or DEFAULT_PROTOCOL


def build_region_schema_signature(region_names: Sequence[str]) -> str:
    names = [str(name) for name in region_names]
    return f"n={len(names)}::" + "|".join(names)


def parse_region_schema(region_names: Sequence[str]) -> dict[str, Any]:
    names = [str(name) for name in region_names]
    max_row = -1
    max_col = -1
    context_regions: set[str] = set()
    for name in names:
        match = GRID_REGION_RE.match(name)
        if match:
            max_row = max(max_row, int(match.group(1)))
            max_col = max(max_col, int(match.group(2)))
            continue
        context_name = CONTEXT_REGION_ALIASES.get(name)
        if context_name is not None:
            context_regions.add(context_name)
    return {
        "grid_rows": max_row + 1 if max_row >= 0 else 0,
        "grid_cols": max_col + 1 if max_col >= 0 else 0,
        "context_regions": sorted(context_regions),
        "schema_signature": build_region_schema_signature(names),
    }


def make_global_case_id(image_id: str, case_local_id: str) -> str:
    return f"{image_id}::{case_local_id}"


def normalize_angle_deg(theta_rad: Any) -> Optional[float]:
    if theta_rad is None:
        return None
    try:
        degrees = math.degrees(float(theta_rad))
    except (TypeError, ValueError):
        return None
    return ((degrees + 180.0) % 360.0) - 180.0


def build_angle_bin(angle_deg: Any, bin_size: float = 15.0) -> str:
    if angle_deg is None:
        return ""
    try:
        normalized = ((float(angle_deg) + 180.0) % 360.0) - 180.0
    except (TypeError, ValueError):
        return ""
    if bin_size <= 0:
        return ""
    start = math.floor(normalized / bin_size) * bin_size
    end = start + bin_size
    return f"[{int(round(start))},{int(round(end))})"


def sanitize_region_name(region_name: str) -> str:
    sanitized = NON_ALNUM_RE.sub("_", str(region_name)).strip("_").lower()
    return sanitized or "region"


def infer_category_name(
    category_id: Any,
    *,
    explicit_name: Any = None,
    dataset_name: Any = None,
    image_path: Any = None,
) -> str:
    if explicit_name is not None and str(explicit_name).strip():
        return str(explicit_name)

    try:
        category_index = int(category_id)
    except (TypeError, ValueError):
        return ""

    dataset_hint = f"{dataset_name or ''} {image_path or ''}".lower()
    if "dota" in dataset_hint and 0 <= category_index < len(DOTA_V15_CLASS_NAMES):
        return DOTA_V15_CLASS_NAMES[category_index]
    return f"class_{category_index}"


def build_cohort_signature(record: dict[str, Any]) -> str:
    parts = [
        normalize_protocol(record.get("protocol")),
        str(record.get("schema_signature", "")),
        str(record.get("response_type", "score_drop")),
        str(record.get("perturb_type", "blur")),
        str(bool(record.get("calc_second_order", False))),
    ]
    return "||".join(parts)
