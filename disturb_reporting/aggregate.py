from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any, Optional

import numpy as np

from .bootstrap import build_bootstrap_outputs
from .schema import build_cohort_signature, sanitize_region_name


def _cohort_key(record: dict[str, Any]) -> tuple[str, str, str, bool]:
    return (
        str(record.get("schema_signature", "")),
        str(record.get("response_type", "score_drop")),
        str(record.get("perturb_type", "blur")),
        bool(record.get("calc_second_order", False)),
    )


def _select_cohort_key(
    records: list[dict[str, Any]],
    schema_signature: str = "auto",
) -> Optional[tuple[str, str, str, bool]]:
    candidate_records = [record for record in records if record.get("case_status") == "valid"]
    if schema_signature != "auto":
        candidate_records = [record for record in candidate_records if record.get("schema_signature") == schema_signature]
    if not candidate_records:
        return None
    counts = Counter(_cohort_key(record) for record in candidate_records)
    return counts.most_common(1)[0][0]


def _topk_frequency_rows(
    category_records: list[dict[str, Any]],
    region_names: list[str],
    *,
    category_id: int,
    category_name: str,
) -> list[dict[str, Any]]:
    frequency_rows: list[dict[str, Any]] = []
    if not category_records or not region_names:
        return frequency_rows

    st_matrix = np.asarray([record["ST"] for record in category_records], dtype=float)
    for topk in (1, 3, 5):
        effective_k = min(topk, len(region_names))
        counts = np.zeros((len(region_names),), dtype=int)
        for row in st_matrix:
            ranked = np.argsort(-row)[:effective_k]
            counts[ranked] += 1
        total = len(category_records)
        for region_name, count in zip(region_names, counts.tolist()):
            frequency_rows.append(
                {
                    "category_id": category_id,
                    "category_name": category_name,
                    "metric": "ST",
                    "topk": topk,
                    "effective_topk": effective_k,
                    "region_name": region_name,
                    "count": int(count),
                    "frequency": float(count / total) if total else 0.0,
                }
            )
    return frequency_rows


def aggregate_manifest(
    records: list[dict[str, Any]],
    *,
    schema_signature: str = "auto",
    bootstrap_repeats: int = 0,
    bootstrap_seed: int = 0,
    ci_alpha: float = 0.05,
) -> dict[str, Any]:
    protocol = str(records[0]["protocol"]) if records else "prediction_driven"
    selected_key = _select_cohort_key(records, schema_signature=schema_signature)

    selected_records: list[dict[str, Any]] = []
    filtered_records: list[dict[str, Any]] = []
    for record in records:
        if record.get("case_status") != "valid":
            filtered_record = dict(record)
            filtered_record["filter_reason"] = "invalid_case"
            filtered_records.append(filtered_record)
            continue
        if selected_key is None or _cohort_key(record) != selected_key:
            filtered_record = dict(record)
            filtered_record["filter_reason"] = "cohort_mismatch_selected"
            filtered_records.append(filtered_record)
            continue
        selected_records.append(record)

    region_names = list(selected_records[0]["region_names"]) if selected_records else []
    category_groups: dict[tuple[int, str], list[dict[str, Any]]] = defaultdict(list)
    for record in selected_records:
        category_key = (int(record["category_id"]), str(record["category_name"]))
        category_groups[category_key].append(record)

    category_stats: list[dict[str, Any]] = []
    category_rows: list[dict[str, Any]] = []
    topk_frequency_records: list[dict[str, Any]] = []

    for (category_id, category_name), category_records in sorted(category_groups.items(), key=lambda item: item[0][0]):
        s1_matrix = np.asarray([record["S1"] for record in category_records], dtype=float)
        st_matrix = np.asarray([record["ST"] for record in category_records], dtype=float)
        interaction_matrix = np.asarray([record["interaction_mass"] for record in category_records], dtype=float)
        response_values = np.asarray([record["response_mean"] for record in category_records], dtype=float)
        stable_flags = np.asarray([bool(record["stable"]) for record in category_records], dtype=bool)

        mean_s1 = np.mean(s1_matrix, axis=0)
        mean_st = np.mean(st_matrix, axis=0)
        median_st = np.median(st_matrix, axis=0)
        std_st = np.std(st_matrix, axis=0)
        mean_interaction = np.mean(interaction_matrix, axis=0)
        median_interaction = np.median(interaction_matrix, axis=0)
        std_interaction = np.std(interaction_matrix, axis=0)

        top_regions = np.argsort(-mean_st)[: min(3, len(region_names))]
        top1_region = region_names[int(top_regions[0])] if len(top_regions) >= 1 else ""
        top3_regions = [region_names[int(index)] for index in top_regions]

        category_stats.append(
            {
                "category_id": category_id,
                "category_name": category_name,
                "num_cases": len(category_records),
                "mean_s1": mean_s1.tolist(),
                "mean_st": mean_st.tolist(),
                "mean_interaction_mass": mean_interaction.tolist(),
                "region_names": list(region_names),
            }
        )

        row = {
            "category_id": category_id,
            "category_name": category_name,
            "num_cases": len(category_records),
            "num_valid_cases": len(category_records),
            "stable_case_count": int(np.sum(stable_flags)),
            "stable_case_ratio": float(np.mean(stable_flags)) if len(stable_flags) else 0.0,
            "mean_response": float(np.mean(response_values)) if len(response_values) else 0.0,
            "median_response": float(np.median(response_values)) if len(response_values) else 0.0,
            "std_response": float(np.std(response_values)) if len(response_values) else 0.0,
            "top1_region": top1_region,
            "top3_regions": top3_regions,
            "schema_signature": selected_key[0] if selected_key is not None else "",
            "response_type": selected_key[1] if selected_key is not None else "",
            "perturb_type": selected_key[2] if selected_key is not None else "",
            "calc_second_order": selected_key[3] if selected_key is not None else False,
        }
        for index, region_name in enumerate(region_names):
            region_token = sanitize_region_name(region_name)
            row[f"mean_s1__{region_token}"] = float(mean_s1[index])
            row[f"mean_st__{region_token}"] = float(mean_st[index])
            row[f"median_st__{region_token}"] = float(median_st[index])
            row[f"std_st__{region_token}"] = float(std_st[index])
            row[f"mean_interaction__{region_token}"] = float(mean_interaction[index])
            row[f"median_interaction__{region_token}"] = float(median_interaction[index])
            row[f"std_interaction__{region_token}"] = float(std_interaction[index])
        category_rows.append(row)
        topk_frequency_records.extend(
            _topk_frequency_rows(
                category_records,
                region_names,
                category_id=category_id,
                category_name=category_name,
            )
        )

    filter_reason_counts = Counter(record["filter_reason"] for record in filtered_records)
    invalid_reason_counts = Counter(
        record["invalid_reason"] for record in filtered_records if record.get("filter_reason") == "invalid_case" and record.get("invalid_reason")
    )
    image_total_seconds = [float(record["image_total_seconds"]) for record in selected_records if record.get("image_total_seconds") is not None]
    response_values = [float(record["response_mean"]) for record in selected_records if record.get("response_mean") is not None]

    dataset_summary = {
        "protocol": protocol,
        "total_case_count": len(records),
        "valid_case_count": sum(record.get("case_status") == "valid" for record in records),
        "invalid_case_count": sum(record.get("case_status") != "valid" for record in records),
        "selected_case_count": len(selected_records),
        "filtered_case_count": len(filtered_records),
        "stable_case_count": sum(bool(record.get("stable")) for record in selected_records),
        "stable_case_ratio": (
            float(np.mean([bool(record.get("stable")) for record in selected_records])) if selected_records else 0.0
        ),
        "num_images": len({record["image_id"] for record in selected_records}),
        "num_categories": len(category_groups),
        "selected_schema_signature": selected_key[0] if selected_key is not None else "",
        "selected_response_type": selected_key[1] if selected_key is not None else "",
        "selected_perturb_type": selected_key[2] if selected_key is not None else "",
        "selected_calc_second_order": selected_key[3] if selected_key is not None else False,
        "region_names": region_names,
        "mean_response": float(np.mean(response_values)) if response_values else 0.0,
        "median_response": float(np.median(response_values)) if response_values else 0.0,
        "std_response": float(np.std(response_values)) if response_values else 0.0,
        "mean_image_total_seconds": float(np.mean(image_total_seconds)) if image_total_seconds else 0.0,
        "category_case_counts": {
            str(category_id): len(category_records) for (category_id, _), category_records in category_groups.items()
        },
        "filter_reason_counts": dict(filter_reason_counts),
        "invalid_reason_counts": dict(invalid_reason_counts),
        "selected_cohort_signature": build_cohort_signature(selected_records[0]) if selected_records else "",
        "bootstrap_enabled": int(bootstrap_repeats) > 0,
        "bootstrap_repeats": int(bootstrap_repeats),
        "bootstrap_seed": int(bootstrap_seed),
        "ci_alpha": float(ci_alpha),
    }

    bootstrap_result = build_bootstrap_outputs(
        selected_records,
        category_rows,
        region_names,
        protocol=protocol,
        bootstrap_repeats=int(bootstrap_repeats),
        bootstrap_seed=int(bootstrap_seed),
        ci_alpha=float(ci_alpha),
    )

    return {
        "dataset_summary": dataset_summary,
        "category_rows": category_rows,
        "category_stats": category_stats,
        "topk_frequency_records": topk_frequency_records,
        "selected_records": selected_records,
        "filtered_records": filtered_records,
        "region_names": region_names,
        "bootstrap": bootstrap_result,
    }
