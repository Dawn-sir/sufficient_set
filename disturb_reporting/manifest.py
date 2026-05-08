from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any, Optional, Union

from .io_utils import find_nearest_ancestor_with_file, iter_case_result_paths, load_json, write_csv_rows, write_json, write_jsonl
from .schema import (
    build_angle_bin,
    build_cohort_signature,
    build_region_schema_signature,
    coalesce,
    infer_category_name,
    make_global_case_id,
    normalize_angle_deg,
    normalize_protocol,
    parse_region_schema,
)


def manifest_prefix_for_protocol(protocol: str) -> str:
    normalized = normalize_protocol(protocol)
    if normalized == "prediction_driven":
        return "prediction_case_manifest"
    if normalized == "gt_matched":
        return "gt_matched_case_manifest"
    return f"{normalized}_case_manifest"


def _safe_int(value: Any) -> Optional[int]:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _safe_float(value: Any) -> Optional[float]:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _safe_bool(value: Any, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"true", "1", "yes", "y"}:
            return True
        if lowered in {"false", "0", "no", "n"}:
            return False
    return bool(value)


def _float_list(value: Any) -> list[float]:
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        values = list(value)
    else:
        values = [value]
    normalized: list[float] = []
    for item in values:
        normalized.append(float(item))
    return normalized


def _matrix_list(value: Any) -> Optional[list[list[float]]]:
    if value is None:
        return None
    if not isinstance(value, (list, tuple)):
        return None
    matrix: list[list[float]] = []
    for row in value:
        if not isinstance(row, (list, tuple)):
            return None
        matrix.append([float(item) for item in row])
    return matrix


def _normalize_case_record(case_path: Path, input_root: Path) -> dict[str, Any]:
    case_payload = load_json(case_path)
    image_result_path = case_path.parent.parent / "image_result.json"
    image_payload = load_json(image_result_path) if image_result_path.is_file() else {}
    run_summary_path = find_nearest_ancestor_with_file(case_path.parent.parent, "run_summary.json", input_root)
    run_payload = load_json(run_summary_path) if run_summary_path is not None else {}

    runtime = run_payload.get("runtime", {}) if isinstance(run_payload, dict) else {}
    config_snapshot = runtime.get("config_snapshot", {}) if isinstance(runtime, dict) else {}
    instance = case_payload.get("instance", {}) if isinstance(case_payload, dict) else {}
    response_stats = case_payload.get("response_stats", {}) if isinstance(case_payload, dict) else {}
    sample_history = case_payload.get("sample_history", []) if isinstance(case_payload, dict) else []

    image_path = coalesce(
        case_payload.get("image_path"),
        instance.get("image_path"),
        image_payload.get("image_path"),
    )
    image_id = str(
        coalesce(
            case_payload.get("image_id"),
            instance.get("image_id"),
            image_payload.get("image_id"),
            Path(str(image_path)).stem if image_path else case_path.parent.parent.name,
        )
    )
    case_local_id = str(coalesce(case_payload.get("case_local_id"), case_path.parent.name))
    case_id = str(coalesce(case_payload.get("case_id"), make_global_case_id(image_id, case_local_id)))
    if "::" not in case_id:
        case_id = make_global_case_id(image_id, case_local_id)

    protocol = normalize_protocol(
        coalesce(
            case_payload.get("protocol"),
            image_payload.get("protocol"),
            runtime.get("protocol"),
            config_snapshot.get("protocol"),
        )
    )
    category_id = _safe_int(coalesce(case_payload.get("category_id"), instance.get("category_id")))
    category_name = infer_category_name(
        category_id,
        explicit_name=coalesce(case_payload.get("category_name"), instance.get("category_name")),
        dataset_name=config_snapshot.get("dataset_name"),
        image_path=image_path,
    )
    base_score = _safe_float(coalesce(case_payload.get("base_score"), instance.get("score")))
    obb = _float_list(coalesce(case_payload.get("obb"), instance.get("obb")))
    region_names = [str(name) for name in (case_payload.get("region_names") or [])]
    s1 = _float_list(case_payload.get("S1"))
    st = _float_list(case_payload.get("ST"))
    interaction_mass = _float_list(case_payload.get("interaction_mass"))
    s2 = _matrix_list(case_payload.get("S2"))
    response_mean = _safe_float(coalesce(case_payload.get("response_mean"), response_stats.get("mean")))
    response_std = _safe_float(coalesce(case_payload.get("response_std"), response_stats.get("std")))
    stable = _safe_bool(
        coalesce(case_payload.get("stable"), sample_history[-1].get("stable") if sample_history else None),
        default=False,
    )
    used_base_n = _safe_int(coalesce(case_payload.get("used_base_n"), case_payload.get("final_base_samples")))

    theta_rad = obb[4] if len(obb) == 5 else None
    angle_deg = normalize_angle_deg(theta_rad)
    area = None
    aspect_ratio = None
    if len(obb) == 5 and obb[2] > 0 and obb[3] > 0:
        area = float(obb[2] * obb[3])
        aspect_ratio = float(max(obb[2], obb[3]) / min(obb[2], obb[3]))

    schema_info = parse_region_schema(region_names)
    schema_signature = schema_info["schema_signature"] if region_names else ""

    errors: list[str] = []
    if not image_id:
        errors.append("missing_image_id")
    if not image_path:
        errors.append("missing_image_path")
    if category_id is None:
        errors.append("missing_category_id")
    if base_score is None:
        errors.append("missing_base_score")
    if len(obb) != 5:
        errors.append("invalid_obb")
    if not region_names:
        errors.append("missing_region_names")
    if not s1:
        errors.append("missing_s1")
    if not st:
        errors.append("missing_st")
    if not interaction_mass:
        errors.append("missing_interaction_mass")
    if region_names and s1 and len(s1) != len(region_names):
        errors.append("s1_region_length_mismatch")
    if region_names and st and len(st) != len(region_names):
        errors.append("st_region_length_mismatch")
    if region_names and interaction_mass and len(interaction_mass) != len(region_names):
        errors.append("interaction_region_length_mismatch")
    if s2 is not None and any(len(row) != len(s2) for row in s2):
        errors.append("invalid_s2_shape")
    if response_mean is None:
        errors.append("missing_response_mean")
    if response_std is None:
        errors.append("missing_response_std")
    if used_base_n is None:
        errors.append("missing_used_base_n")

    record = {
        "case_id": case_id,
        "case_local_id": case_local_id,
        "image_id": image_id,
        "image_path": image_path or "",
        "protocol": protocol,
        "category_id": category_id,
        "category_name": category_name,
        "base_score": base_score,
        "obb": obb,
        "region_names": region_names,
        "schema_signature": schema_signature,
        "grid_rows": int(schema_info["grid_rows"]),
        "grid_cols": int(schema_info["grid_cols"]),
        "context_regions": list(schema_info["context_regions"]),
        "S1": s1,
        "ST": st,
        "S2": s2,
        "interaction_mass": interaction_mass,
        "response_mean": response_mean,
        "response_std": response_std,
        "stable": stable,
        "used_base_n": used_base_n,
        "response_type": str(coalesce(case_payload.get("response_type"), config_snapshot.get("response_type"), "score_drop")),
        "perturb_type": str(coalesce(case_payload.get("perturb_type"), config_snapshot.get("perturb_type"), "blur")),
        "calc_second_order": _safe_bool(
            coalesce(case_payload.get("calc_second_order"), config_snapshot.get("calc_second_order")),
            default=bool(s2 is not None),
        ),
        "target_area": area,
        "aspect_ratio": aspect_ratio,
        "angle_deg": angle_deg,
        "angle_bin": build_angle_bin(angle_deg),
        "image_total_seconds": _safe_float(((image_payload.get("timing") or {}).get("total_seconds"))),
        "run_total_seconds": _safe_float((((runtime.get("timing") or {}).get("total_seconds")) if runtime else None)),
        "run_dir": str(run_summary_path.parent) if run_summary_path is not None else str(input_root),
        "source_case_path": str(case_path),
        "source_image_result_path": str(image_result_path) if image_result_path.is_file() else "",
        "source_run_summary_path": str(run_summary_path) if run_summary_path is not None else "",
        "case_status": "invalid" if errors else "valid",
        "invalid_reason": "; ".join(errors),
        "schema_status": "",
        "aggregable": False,
    }
    record["cohort_signature"] = build_cohort_signature(record)
    return record


def _annotate_schema_status(records: list[dict[str, Any]]) -> str:
    valid_schema_records = [record for record in records if record["case_status"] == "valid" and record["schema_signature"]]
    if not valid_schema_records:
        for record in records:
            record["schema_status"] = "invalid" if record["case_status"] != "valid" else "missing"
            record["aggregable"] = False
        return ""

    schema_counts = Counter(record["schema_signature"] for record in valid_schema_records)
    dominant_schema_signature = schema_counts.most_common(1)[0][0]
    for record in records:
        if record["case_status"] != "valid":
            record["schema_status"] = "invalid"
            record["aggregable"] = False
        elif not record["schema_signature"]:
            record["schema_status"] = "missing"
            record["aggregable"] = False
        elif record["schema_signature"] == dominant_schema_signature:
            record["schema_status"] = "selected"
            record["aggregable"] = True
        else:
            record["schema_status"] = "mismatch_dominant"
            record["aggregable"] = False
    return dominant_schema_signature


def _build_manifest_summary(
    all_records: list[dict[str, Any]],
    protocol_records: list[dict[str, Any]],
    protocol: str,
    dominant_schema_signature: str,
) -> dict[str, Any]:
    invalid_reason_counts = Counter(
        record["invalid_reason"] for record in protocol_records if record["case_status"] != "valid" and record["invalid_reason"]
    )
    schema_counts = Counter(
        record["schema_signature"] for record in protocol_records if record["case_status"] == "valid" and record["schema_signature"]
    )
    return {
        "protocol": protocol,
        "total_scanned_case_count": len(all_records),
        "protocol_case_count": len(protocol_records),
        "valid_case_count": sum(record["case_status"] == "valid" for record in protocol_records),
        "invalid_case_count": sum(record["case_status"] != "valid" for record in protocol_records),
        "aggregable_case_count": sum(bool(record["aggregable"]) for record in protocol_records),
        "schema_anomaly_case_count": sum(record["schema_status"] == "mismatch_dominant" for record in protocol_records),
        "dominant_schema_signature": dominant_schema_signature,
        "schema_signature_counts": dict(schema_counts),
        "invalid_reason_counts": dict(invalid_reason_counts),
    }


def build_case_manifest(
    input_root: Union[str, Path],
    output_dir: Optional[Union[str, Path]] = None,
    protocol: str = "prediction_driven",
) -> dict[str, Any]:
    input_root_path = Path(input_root)
    output_root = Path(output_dir) if output_dir is not None else input_root_path / "dataset_report" / normalize_protocol(protocol)
    prefix = manifest_prefix_for_protocol(protocol)

    all_records = [_normalize_case_record(case_path, input_root_path) for case_path in iter_case_result_paths(input_root_path)]
    normalized_protocol = normalize_protocol(protocol)
    protocol_records = [
        record for record in all_records if normalized_protocol == "all" or record["protocol"] == normalized_protocol
    ]
    dominant_schema_signature = _annotate_schema_status(protocol_records)
    summary = _build_manifest_summary(all_records, protocol_records, normalized_protocol, dominant_schema_signature)

    jsonl_path = write_jsonl(protocol_records, output_root / f"{prefix}.jsonl")
    csv_path = write_csv_rows(protocol_records, output_root / f"{prefix}.csv")
    summary_path = write_json(summary, output_root / f"{prefix}_summary.json")
    return {
        "protocol": normalized_protocol,
        "records": protocol_records,
        "all_records": all_records,
        "output_dir": output_root,
        "jsonl_path": jsonl_path,
        "csv_path": csv_path,
        "summary_path": summary_path,
        "summary": summary,
    }
