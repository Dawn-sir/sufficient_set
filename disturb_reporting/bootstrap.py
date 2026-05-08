from __future__ import annotations

from collections import defaultdict
from typing import Any, Mapping, Sequence

import numpy as np

from .schema import sanitize_region_name


def _percentile_interval(samples: np.ndarray, ci_alpha: float) -> tuple[float, float]:
    if samples.size == 0:
        return 0.0, 0.0
    lower_q = max(0.0, min(100.0, (float(ci_alpha) / 2.0) * 100.0))
    upper_q = max(0.0, min(100.0, (1.0 - float(ci_alpha) / 2.0) * 100.0))
    return float(np.percentile(samples, lower_q)), float(np.percentile(samples, upper_q))


def _topk_frequency_counts(st_matrix: np.ndarray, effective_topk: int) -> np.ndarray:
    if st_matrix.size == 0 or effective_topk <= 0:
        return np.zeros((st_matrix.shape[1] if st_matrix.ndim == 2 else 0,), dtype=int)
    ranked = np.argsort(-st_matrix, axis=1)[:, :effective_topk]
    return np.bincount(ranked.reshape(-1), minlength=st_matrix.shape[1])


def _bootstrap_dataset_stability(
    selected_records: Sequence[dict[str, Any]],
    *,
    bootstrap_repeats: int,
    ci_alpha: float,
    rng: np.random.Generator,
) -> dict[str, Any]:
    stable_flags = np.asarray([bool(record.get("stable")) for record in selected_records], dtype=float)
    selected_case_count = int(len(selected_records))
    stable_case_count = int(np.sum(stable_flags))
    stable_case_ratio = float(np.mean(stable_flags)) if selected_case_count else 0.0

    if bootstrap_repeats <= 0 or selected_case_count == 0:
        stable_ratio_low = stable_case_ratio
        stable_ratio_high = stable_case_ratio
    else:
        sampled_indices = rng.integers(0, selected_case_count, size=(bootstrap_repeats, selected_case_count))
        sampled_flags = stable_flags[sampled_indices]
        sampled_ratios = np.mean(sampled_flags, axis=1)
        stable_ratio_low, stable_ratio_high = _percentile_interval(sampled_ratios, ci_alpha)

    return {
        "selected_case_count": selected_case_count,
        "stable_case_count": stable_case_count,
        "unstable_case_count": int(selected_case_count - stable_case_count),
        "stable_case_ratio": stable_case_ratio,
        "stable_case_ratio_ci_low": stable_ratio_low,
        "stable_case_ratio_ci_high": stable_ratio_high,
    }


def build_bootstrap_outputs(
    selected_records: Sequence[dict[str, Any]],
    category_rows: Sequence[dict[str, Any]],
    region_names: Sequence[str],
    *,
    protocol: str,
    bootstrap_repeats: int,
    bootstrap_seed: int,
    ci_alpha: float,
    topk_values: Sequence[int] = (1, 3, 5),
) -> dict[str, Any]:
    enabled = int(bootstrap_repeats) > 0
    region_names_list = [str(name) for name in region_names]
    base_rows_by_category = {
        (int(row["category_id"]), str(row["category_name"])): dict(row) for row in category_rows
    }
    records_by_category: dict[tuple[int, str], list[dict[str, Any]]] = defaultdict(list)
    for record in selected_records:
        category_key = (int(record["category_id"]), str(record["category_name"]))
        records_by_category[category_key].append(record)

    rng = np.random.default_rng(int(bootstrap_seed))
    dataset_stability = _bootstrap_dataset_stability(
        selected_records,
        bootstrap_repeats=int(bootstrap_repeats),
        ci_alpha=float(ci_alpha),
        rng=rng,
    )

    category_ci_rows: list[dict[str, Any]] = []
    category_stability_rows: list[dict[str, Any]] = []
    topk_frequency_ci_records: list[dict[str, Any]] = []
    category_details: list[dict[str, Any]] = []

    for (category_id, category_name), category_records in sorted(records_by_category.items(), key=lambda item: item[0][0]):
        base_row = dict(base_rows_by_category[(category_id, category_name)])
        num_cases = len(category_records)
        stable_flags = np.asarray([bool(record.get("stable")) for record in category_records], dtype=float)
        st_matrix = np.asarray([record["ST"] for record in category_records], dtype=float)
        interaction_matrix = np.asarray([record["interaction_mass"] for record in category_records], dtype=float)

        observed_mean_st = np.mean(st_matrix, axis=0)
        observed_median_st = np.median(st_matrix, axis=0)
        observed_mean_interaction = np.mean(interaction_matrix, axis=0)
        observed_median_interaction = np.median(interaction_matrix, axis=0)
        observed_top1_index = int(np.argmax(observed_mean_st)) if len(region_names_list) else -1
        observed_top1_region = region_names_list[observed_top1_index] if observed_top1_index >= 0 else ""
        observed_top3_indices = np.argsort(-observed_mean_st)[: min(3, len(region_names_list))]
        observed_top3_regions = [region_names_list[int(index)] for index in observed_top3_indices]
        stable_case_count = int(np.sum(stable_flags))
        stable_case_ratio = float(np.mean(stable_flags)) if num_cases else 0.0

        if enabled and num_cases:
            sampled_indices = rng.integers(0, num_cases, size=(bootstrap_repeats, num_cases))
            sampled_st = st_matrix[sampled_indices]
            sampled_interaction = interaction_matrix[sampled_indices]
            sampled_stable_flags = stable_flags[sampled_indices]

            sampled_mean_st = np.mean(sampled_st, axis=1)
            sampled_median_st = np.median(sampled_st, axis=1)
            sampled_mean_interaction = np.mean(sampled_interaction, axis=1)
            sampled_median_interaction = np.median(sampled_interaction, axis=1)
            sampled_stable_ratio = np.mean(sampled_stable_flags, axis=1)
            stable_case_ratio_low, stable_case_ratio_high = _percentile_interval(sampled_stable_ratio, ci_alpha)

            sampled_top1_indices = np.argmax(sampled_mean_st, axis=1)
            top1_consensus_rate = float(np.mean(sampled_top1_indices == observed_top1_index))

            sampled_top3_overlap = []
            for sampled_mean_st_row in sampled_mean_st:
                sampled_top3_indices = set(
                    int(index) for index in np.argsort(-sampled_mean_st_row)[: min(3, len(region_names_list))]
                )
                overlap = (
                    len(sampled_top3_indices.intersection(int(index) for index in observed_top3_indices))
                    / max(1, len(observed_top3_indices))
                )
                sampled_top3_overlap.append(float(overlap))
            sampled_top3_overlap_array = np.asarray(sampled_top3_overlap, dtype=float)
            top3_overlap_mean = float(np.mean(sampled_top3_overlap_array))
            top3_overlap_low, top3_overlap_high = _percentile_interval(sampled_top3_overlap_array, ci_alpha)
        else:
            sampled_mean_st = observed_mean_st.reshape(1, -1) if len(region_names_list) else np.zeros((1, 0), dtype=float)
            sampled_median_st = observed_median_st.reshape(1, -1) if len(region_names_list) else np.zeros((1, 0), dtype=float)
            sampled_mean_interaction = (
                observed_mean_interaction.reshape(1, -1) if len(region_names_list) else np.zeros((1, 0), dtype=float)
            )
            sampled_median_interaction = (
                observed_median_interaction.reshape(1, -1) if len(region_names_list) else np.zeros((1, 0), dtype=float)
            )
            stable_case_ratio_low = stable_case_ratio
            stable_case_ratio_high = stable_case_ratio
            top1_consensus_rate = 1.0 if observed_top1_region else 0.0
            top3_overlap_mean = 1.0 if observed_top3_regions else 0.0
            top3_overlap_low = top3_overlap_mean
            top3_overlap_high = top3_overlap_mean

        ci_row = dict(base_row)
        ci_row["bootstrap_enabled"] = enabled
        ci_row["bootstrap_repeats"] = int(bootstrap_repeats)
        ci_row["bootstrap_seed"] = int(bootstrap_seed)
        ci_row["ci_alpha"] = float(ci_alpha)
        ci_row["stable_case_ratio_ci_low"] = stable_case_ratio_low
        ci_row["stable_case_ratio_ci_high"] = stable_case_ratio_high
        ci_row["top1_region_bootstrap_consensus_rate"] = top1_consensus_rate
        ci_row["top3_region_set_overlap_mean"] = top3_overlap_mean
        ci_row["top3_region_set_overlap_ci_low"] = top3_overlap_low
        ci_row["top3_region_set_overlap_ci_high"] = top3_overlap_high

        region_metric_rows: list[dict[str, Any]] = []
        for region_index, region_name in enumerate(region_names_list):
            region_token = sanitize_region_name(region_name)
            mean_st_low, mean_st_high = _percentile_interval(sampled_mean_st[:, region_index], ci_alpha)
            median_st_low, median_st_high = _percentile_interval(sampled_median_st[:, region_index], ci_alpha)
            mean_interaction_low, mean_interaction_high = _percentile_interval(
                sampled_mean_interaction[:, region_index],
                ci_alpha,
            )
            median_interaction_low, median_interaction_high = _percentile_interval(
                sampled_median_interaction[:, region_index],
                ci_alpha,
            )
            ci_row[f"mean_st_ci_low__{region_token}"] = mean_st_low
            ci_row[f"mean_st_ci_high__{region_token}"] = mean_st_high
            ci_row[f"median_st_ci_low__{region_token}"] = median_st_low
            ci_row[f"median_st_ci_high__{region_token}"] = median_st_high
            ci_row[f"mean_interaction_ci_low__{region_token}"] = mean_interaction_low
            ci_row[f"mean_interaction_ci_high__{region_token}"] = mean_interaction_high
            ci_row[f"median_interaction_ci_low__{region_token}"] = median_interaction_low
            ci_row[f"median_interaction_ci_high__{region_token}"] = median_interaction_high
            region_metric_rows.append(
                {
                    "region_name": region_name,
                    "mean_st": float(observed_mean_st[region_index]),
                    "mean_st_ci_low": mean_st_low,
                    "mean_st_ci_high": mean_st_high,
                    "median_st": float(observed_median_st[region_index]),
                    "median_st_ci_low": median_st_low,
                    "median_st_ci_high": median_st_high,
                    "mean_interaction": float(observed_mean_interaction[region_index]),
                    "mean_interaction_ci_low": mean_interaction_low,
                    "mean_interaction_ci_high": mean_interaction_high,
                    "median_interaction": float(observed_median_interaction[region_index]),
                    "median_interaction_ci_low": median_interaction_low,
                    "median_interaction_ci_high": median_interaction_high,
                }
            )
        category_ci_rows.append(ci_row)

        topk_frequency_rows: list[dict[str, Any]] = []
        for topk in topk_values:
            effective_topk = min(int(topk), len(region_names_list))
            observed_frequency = (
                _topk_frequency_counts(st_matrix, effective_topk) / max(1, num_cases)
                if effective_topk > 0
                else np.zeros((len(region_names_list),), dtype=float)
            )
            if enabled and num_cases and effective_topk > 0:
                sampled_frequency = np.zeros((bootstrap_repeats, len(region_names_list)), dtype=float)
                for sample_index in range(bootstrap_repeats):
                    sampled_frequency[sample_index] = (
                        _topk_frequency_counts(sampled_st[sample_index], effective_topk) / max(1, num_cases)
                    )
            else:
                sampled_frequency = observed_frequency.reshape(1, -1)

            for region_index, region_name in enumerate(region_names_list):
                frequency_low, frequency_high = _percentile_interval(sampled_frequency[:, region_index], ci_alpha)
                record = {
                    "category_id": category_id,
                    "category_name": category_name,
                    "topk": int(topk),
                    "effective_topk": int(effective_topk),
                    "region_name": region_name,
                    "frequency": float(observed_frequency[region_index]) if effective_topk > 0 else 0.0,
                    "frequency_ci_low": frequency_low,
                    "frequency_ci_high": frequency_high,
                }
                topk_frequency_rows.append(record)
                topk_frequency_ci_records.append(record)

        category_stability_row = {
            "category_id": category_id,
            "category_name": category_name,
            "num_cases": int(num_cases),
            "stable_case_count": stable_case_count,
            "unstable_case_count": int(num_cases - stable_case_count),
            "stable_case_ratio": stable_case_ratio,
            "stable_case_ratio_ci_low": stable_case_ratio_low,
            "stable_case_ratio_ci_high": stable_case_ratio_high,
            "top1_region": observed_top1_region,
            "top1_region_bootstrap_consensus_rate": top1_consensus_rate,
            "top3_regions": observed_top3_regions,
            "top3_region_set_overlap_mean": top3_overlap_mean,
            "top3_region_set_overlap_ci_low": top3_overlap_low,
            "top3_region_set_overlap_ci_high": top3_overlap_high,
        }
        category_stability_rows.append(category_stability_row)
        category_details.append(
            {
                **category_stability_row,
                "region_metrics": region_metric_rows,
                "topk_region_frequency": topk_frequency_rows,
            }
        )

    stability_report = {
        "protocol": protocol,
        "bootstrap_enabled": enabled,
        "bootstrap_repeats": int(bootstrap_repeats),
        "bootstrap_seed": int(bootstrap_seed),
        "ci_alpha": float(ci_alpha),
        "topk_values": [int(value) for value in topk_values],
        "dataset": dataset_stability,
        "category_stability_rows": category_stability_rows,
        "categories": category_details,
    }
    return {
        "enabled": enabled,
        "category_ci_rows": category_ci_rows,
        "topk_frequency_ci_records": topk_frequency_ci_records,
        "stability_report": stability_report,
    }
