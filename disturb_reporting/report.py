from __future__ import annotations

from pathlib import Path
from typing import Any, Optional, Union

from .aggregate import aggregate_manifest
from .io_utils import write_csv_rows, write_json, write_jsonl
from .manifest import build_case_manifest
from .plots import (
    save_category_mean_interaction_figure,
    save_category_mean_st_figure,
    save_category_overview_figure,
    save_topk_frequency_figure,
)


def generate_dataset_report(
    input_root: Union[str, Path],
    *,
    output_dir: Optional[Union[str, Path]] = None,
    protocol: str = "prediction_driven",
    schema_signature: str = "auto",
    include_plots: bool = True,
    bootstrap_repeats: int = 0,
    bootstrap_seed: int = 0,
    ci_alpha: float = 0.05,
) -> dict[str, Any]:
    manifest_result = build_case_manifest(input_root, output_dir=output_dir, protocol=protocol)
    aggregate_result = aggregate_manifest(
        manifest_result["records"],
        schema_signature=schema_signature,
        bootstrap_repeats=int(bootstrap_repeats),
        bootstrap_seed=int(bootstrap_seed),
        ci_alpha=float(ci_alpha),
    )
    output_root = Path(manifest_result["output_dir"])

    dataset_summary_path = write_json(aggregate_result["dataset_summary"], output_root / "dataset_summary.json")
    dataset_summary_csv_path = write_csv_rows([aggregate_result["dataset_summary"]], output_root / "dataset_summary.csv")
    category_summary_path = write_csv_rows(aggregate_result["category_rows"], output_root / "category_summary.csv")
    topk_frequency_path = write_csv_rows(
        aggregate_result["topk_frequency_records"],
        output_root / "category_topk_region_frequency.csv",
    )
    filtered_jsonl_path = write_jsonl(aggregate_result["filtered_records"], output_root / "filtered_cases.jsonl")
    filtered_csv_path = write_csv_rows(aggregate_result["filtered_records"], output_root / "filtered_cases.csv")
    selected_jsonl_path = write_jsonl(aggregate_result["selected_records"], output_root / "selected_case_manifest.jsonl")
    bootstrap_paths: dict[str, str] = {}
    bootstrap_result = aggregate_result["bootstrap"]
    if bootstrap_result["enabled"]:
        category_summary_with_ci_path = write_csv_rows(
            bootstrap_result["category_ci_rows"],
            output_root / "category_summary_with_ci.csv",
        )
        stability_report_path = write_json(bootstrap_result["stability_report"], output_root / "stability_report.json")
        topk_frequency_with_ci_path = write_csv_rows(
            bootstrap_result["topk_frequency_ci_records"],
            output_root / "category_topk_region_frequency_with_ci.csv",
        )
        bootstrap_paths = {
            "category_summary_with_ci_csv": str(category_summary_with_ci_path),
            "stability_report_json": str(stability_report_path),
            "category_topk_region_frequency_with_ci_csv": str(topk_frequency_with_ci_path),
        }

    plot_paths: dict[str, str] = {}
    if include_plots:
        region_names = aggregate_result["region_names"]
        category_stats = aggregate_result["category_stats"]
        figure_path = save_category_mean_st_figure(category_stats, region_names, output_root / "category_mean_st.png")
        if figure_path is not None:
            plot_paths["category_mean_st"] = str(figure_path)
        figure_path = save_category_mean_interaction_figure(
            category_stats,
            region_names,
            output_root / "category_mean_interaction.png",
        )
        if figure_path is not None:
            plot_paths["category_mean_interaction"] = str(figure_path)
        figure_path = save_topk_frequency_figure(
            aggregate_result["topk_frequency_records"],
            region_names,
            output_root / "category_topk_region_frequency.png",
        )
        if figure_path is not None:
            plot_paths["category_topk_region_frequency"] = str(figure_path)
        figure_path = save_category_overview_figure(category_stats, region_names, output_root / "category_overview.png")
        if figure_path is not None:
            plot_paths["category_overview"] = str(figure_path)

    report_summary = {
        "protocol": manifest_result["protocol"],
        "output_dir": str(output_root),
        "manifest_jsonl": str(manifest_result["jsonl_path"]),
        "manifest_csv": str(manifest_result["csv_path"]),
        "manifest_summary_json": str(manifest_result["summary_path"]),
        "dataset_summary_json": str(dataset_summary_path),
        "dataset_summary_csv": str(dataset_summary_csv_path),
        "category_summary_csv": str(category_summary_path),
        "category_topk_region_frequency_csv": str(topk_frequency_path),
        "filtered_cases_jsonl": str(filtered_jsonl_path),
        "filtered_cases_csv": str(filtered_csv_path),
        "selected_case_manifest_jsonl": str(selected_jsonl_path),
        "plot_paths": plot_paths,
        "bootstrap_paths": bootstrap_paths,
        "dataset_summary": aggregate_result["dataset_summary"],
    }
    write_json(report_summary, output_root / "report_summary.json")
    return report_summary
