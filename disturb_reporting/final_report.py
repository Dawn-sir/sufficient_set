from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable, Sequence, Union

import numpy as np

from .io_utils import load_csv_rows, load_json, write_csv_rows, write_json


def _coerce_csv_value(value: Any) -> Any:
    if value is None:
        return ""
    if not isinstance(value, str):
        return value
    stripped = value.strip()
    if stripped == "":
        return ""
    if stripped.startswith("{") or stripped.startswith("["):
        try:
            return json.loads(stripped)
        except json.JSONDecodeError:
            pass
    lowered = stripped.lower()
    if lowered == "true":
        return True
    if lowered == "false":
        return False
    try:
        if "." not in stripped and "e" not in lowered:
            return int(stripped)
        return float(stripped)
    except ValueError:
        return stripped


def _load_category_rows(path: Path) -> list[dict[str, Any]]:
    return [{key: _coerce_csv_value(value) for key, value in row.items()} for row in load_csv_rows(path)]


def _category_sort_key(row: dict[str, Any]) -> tuple[int, str]:
    try:
        category_id = int(row.get("category_id", 0))
    except (TypeError, ValueError):
        category_id = 0
    return category_id, str(row.get("category_name", ""))


def _save_figure_with_pdf(figure: Any, path_base: Path) -> dict[str, str]:
    path_base.parent.mkdir(parents=True, exist_ok=True)
    png_path = path_base.with_suffix(".png")
    pdf_path = path_base.with_suffix(".pdf")
    figure.savefig(png_path, dpi=180, bbox_inches="tight")
    figure.savefig(pdf_path, dpi=180, bbox_inches="tight")
    return {"png": str(png_path), "pdf": str(pdf_path)}


def _save_protocol_metric_figure(snapshot: dict[str, Any], *, metric: str, output_dir: Path) -> dict[str, str] | None:
    category_rows = snapshot["category_rows"]
    region_names = snapshot["region_names"]
    if not category_rows or not region_names:
        return None
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:  # pragma: no cover - optional dependency path
        raise RuntimeError("matplotlib is required for final report figures.") from exc

    protocol = snapshot["protocol"]
    ordered_rows = sorted(category_rows, key=_category_sort_key)
    figure, axes = plt.subplots(
        len(ordered_rows),
        1,
        figsize=(max(7.5, len(region_names) * 1.4), max(3.0, len(ordered_rows) * 2.6)),
        constrained_layout=True,
    )
    axes_array = np.atleast_1d(axes)
    metric_title = "Mean ST" if metric == "st" else "Mean Interaction Mass"
    field_prefix = "mean_st" if metric == "st" else "mean_interaction"
    ci_low_prefix = "mean_st_ci_low" if metric == "st" else "mean_interaction_ci_low"
    ci_high_prefix = "mean_st_ci_high" if metric == "st" else "mean_interaction_ci_high"
    colors = plt.cm.tab20(np.linspace(0, 1, len(region_names)))

    for axis, row in zip(axes_array, ordered_rows):
        values = []
        lower_errors = []
        upper_errors = []
        for region_name in region_names:
            token = str(region_name).lower()
            value = float(row.get(f"{field_prefix}__{token}", 0.0))
            ci_low = row.get(f"{ci_low_prefix}__{token}")
            ci_high = row.get(f"{ci_high_prefix}__{token}")
            values.append(value)
            lower_errors.append(max(0.0, value - float(ci_low))) if ci_low not in ("", None) else lower_errors.append(0.0)
            upper_errors.append(max(0.0, float(ci_high) - value)) if ci_high not in ("", None) else upper_errors.append(0.0)
        x = np.arange(len(region_names))
        axis.bar(
            x,
            values,
            color=colors,
            edgecolor="#222222",
            linewidth=0.8,
            yerr=np.asarray([lower_errors, upper_errors], dtype=float),
            capsize=3,
        )
        axis.set_xticks(x)
        axis.set_xticklabels(region_names, rotation=30, ha="right", fontsize=8)
        axis.set_ylabel(metric_title)
        if metric == "interaction":
            axis.axhline(0.0, color="#666666", linewidth=0.8)
        axis.set_title(
            f"{row['category_name']} (n={row.get('num_cases', 0)}, top1={row.get('top1_region', '')})",
            fontsize=10,
        )
    figure.suptitle(f"{protocol} {metric_title}", fontsize=13)
    artifact_name = f"final_{protocol}_{'mean_st' if metric == 'st' else 'mean_interaction'}"
    paths = _save_figure_with_pdf(figure, output_dir / artifact_name)
    plt.close(figure)
    return paths


def _save_protocol_topk_figure(snapshot: dict[str, Any], output_dir: Path) -> dict[str, str] | None:
    topk_rows = snapshot["topk_rows"]
    region_names = snapshot["region_names"]
    if not topk_rows or not region_names:
        return None
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:  # pragma: no cover - optional dependency path
        raise RuntimeError("matplotlib is required for final report figures.") from exc

    protocol = snapshot["protocol"]
    topk_values = sorted({int(row["topk"]) for row in topk_rows})
    category_order = sorted({(int(row["category_id"]), str(row["category_name"])) for row in topk_rows})
    figure, axes = plt.subplots(
        1,
        len(topk_values),
        figsize=(max(6.0, 4.8 * len(topk_values)), max(4.0, len(category_order) * 0.65 + 2.0)),
        constrained_layout=True,
    )
    axes_array = np.atleast_1d(axes)

    for axis, topk in zip(axes_array, topk_values):
        matrix = np.zeros((len(category_order), len(region_names)), dtype=float)
        for row_index, (category_id, category_name) in enumerate(category_order):
            for col_index, region_name in enumerate(region_names):
                for record in topk_rows:
                    if (
                        int(record["category_id"]) == category_id
                        and str(record["category_name"]) == category_name
                        and int(record["topk"]) == topk
                        and str(record["region_name"]) == region_name
                    ):
                        matrix[row_index, col_index] = float(record["frequency"])
                        break
        image = axis.imshow(matrix, cmap="Blues", vmin=0.0, vmax=1.0, aspect="auto")
        axis.set_title(f"{protocol} Top-{topk} Frequency")
        axis.set_xticks(range(len(region_names)))
        axis.set_xticklabels(region_names, rotation=45, ha="right", fontsize=8)
        axis.set_yticks(range(len(category_order)))
        axis.set_yticklabels([category_name for _, category_name in category_order], fontsize=8)
        figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)

    paths = _save_figure_with_pdf(figure, output_dir / f"final_{protocol}_topk_frequency")
    plt.close(figure)
    return paths


def _save_protocol_comparison_figure(snapshots: Sequence[dict[str, Any]], output_dir: Path) -> dict[str, str] | None:
    if len(snapshots) < 2:
        return None
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:  # pragma: no cover - optional dependency path
        raise RuntimeError("matplotlib is required for final report figures.") from exc

    categories = sorted(
        {
            (int(row["category_id"]), str(row["category_name"]))
            for snapshot in snapshots
            for row in snapshot["category_rows"]
        }
    )
    if not categories:
        return None

    protocols = [snapshot["protocol"] for snapshot in snapshots]
    colors = plt.cm.Set2(np.linspace(0, 1, len(protocols)))
    figure, axes = plt.subplots(2, 1, figsize=(max(8.0, len(categories) * 1.4), 8.0), constrained_layout=True)
    x = np.arange(len(categories))
    width = 0.8 / max(1, len(protocols))

    for protocol_index, snapshot in enumerate(snapshots):
        category_rows = {(_category_sort_key(row)): row for row in snapshot["category_rows"]}
        offsets = x - 0.4 + (protocol_index + 0.5) * width
        mean_responses = [float(category_rows.get(category, {}).get("mean_response", 0.0)) for category in categories]
        stable_ratios = [float(category_rows.get(category, {}).get("stable_case_ratio", 0.0)) for category in categories]
        stable_low = []
        stable_high = []
        for category in categories:
            row = category_rows.get(category, {})
            ratio = float(row.get("stable_case_ratio", 0.0))
            ci_low = row.get("stable_case_ratio_ci_low")
            ci_high = row.get("stable_case_ratio_ci_high")
            stable_low.append(max(0.0, ratio - float(ci_low))) if ci_low not in ("", None) else stable_low.append(0.0)
            stable_high.append(max(0.0, float(ci_high) - ratio)) if ci_high not in ("", None) else stable_high.append(0.0)

        axes[0].bar(offsets, mean_responses, width=width, color=colors[protocol_index], label=snapshot["protocol"])
        axes[1].bar(
            offsets,
            stable_ratios,
            width=width,
            color=colors[protocol_index],
            label=snapshot["protocol"],
            yerr=np.asarray([stable_low, stable_high], dtype=float),
            capsize=3,
        )

    category_labels = [category_name for _, category_name in categories]
    axes[0].set_title("Protocol Comparison: Mean Response")
    axes[0].set_ylabel("Mean Response")
    axes[1].set_title("Protocol Comparison: Stable Case Ratio")
    axes[1].set_ylabel("Stable Ratio")
    axes[1].set_ylim(0.0, 1.05)
    for axis in axes:
        axis.set_xticks(x)
        axis.set_xticklabels(category_labels, rotation=30, ha="right")
        axis.legend()

    paths = _save_figure_with_pdf(figure, output_dir / "final_protocol_comparison")
    plt.close(figure)
    return paths


def _load_report_snapshot(report_dir: Union[str, Path]) -> dict[str, Any]:
    report_path = Path(report_dir)
    dataset_summary = load_json(report_path / "dataset_summary.json")
    category_summary_path = (
        report_path / "category_summary_with_ci.csv"
        if (report_path / "category_summary_with_ci.csv").is_file()
        else report_path / "category_summary.csv"
    )
    topk_frequency_path = (
        report_path / "category_topk_region_frequency_with_ci.csv"
        if (report_path / "category_topk_region_frequency_with_ci.csv").is_file()
        else report_path / "category_topk_region_frequency.csv"
    )
    stability_report_path = report_path / "stability_report.json"
    category_rows = _load_category_rows(category_summary_path) if category_summary_path.is_file() else []
    topk_rows = _load_category_rows(topk_frequency_path) if topk_frequency_path.is_file() else []
    stability_report = load_json(stability_report_path) if stability_report_path.is_file() else {}
    protocol = str(dataset_summary.get("protocol", report_path.name))
    return {
        "protocol": protocol,
        "report_dir": str(report_path),
        "dataset_summary": dataset_summary,
        "category_rows": category_rows,
        "topk_rows": topk_rows,
        "stability_report": stability_report,
        "region_names": list(dataset_summary.get("region_names", [])),
    }


def _write_final_report_markdown(
    snapshots: Sequence[dict[str, Any]],
    *,
    output_dir: Path,
    plot_paths: Mapping[str, Any],
    merged_rows: Sequence[dict[str, Any]],
) -> Path:
    lines = ["# Final Disturb Report", ""]
    lines.append("## Input Report Dirs")
    for snapshot in snapshots:
        lines.append(f"- `{snapshot['protocol']}`: `{snapshot['report_dir']}`")
    lines.append("")

    lines.append("## Protocol Summary")
    lines.append("| protocol | selected_cases | stable_ratio | categories | schema | response | perturb |")
    lines.append("| --- | ---: | ---: | ---: | --- | --- | --- |")
    for snapshot in snapshots:
        summary = snapshot["dataset_summary"]
        lines.append(
            "| {protocol} | {selected_case_count} | {stable_case_ratio:.4f} | {num_categories} | {schema} | {response_type} | {perturb_type} |".format(
                protocol=snapshot["protocol"],
                selected_case_count=int(summary.get("selected_case_count", 0)),
                stable_case_ratio=float(summary.get("stable_case_ratio", 0.0)),
                num_categories=int(summary.get("num_categories", 0)),
                schema=str(summary.get("selected_schema_signature", "")),
                response_type=str(summary.get("selected_response_type", "")),
                perturb_type=str(summary.get("selected_perturb_type", "")),
            )
        )
    lines.append("")

    lines.append("## Category Highlights")
    lines.append("| protocol | category | num_cases | stable_ratio | top1_region | top1_consensus | mean_response |")
    lines.append("| --- | --- | ---: | ---: | --- | ---: | ---: |")
    for row in sorted(merged_rows, key=lambda item: (str(item.get("protocol", "")), _category_sort_key(item))):
        lines.append(
            "| {protocol} | {category_name} | {num_cases} | {stable_case_ratio:.4f} | {top1_region} | {top1_consensus:.4f} | {mean_response:.4f} |".format(
                protocol=str(row.get("protocol", "")),
                category_name=str(row.get("category_name", "")),
                num_cases=int(row.get("num_cases", 0)),
                stable_case_ratio=float(row.get("stable_case_ratio", 0.0)),
                top1_region=str(row.get("top1_region", "")),
                top1_consensus=float(row.get("top1_region_bootstrap_consensus_rate", 0.0))
                if row.get("top1_region_bootstrap_consensus_rate", "") not in ("", None)
                else 0.0,
                mean_response=float(row.get("mean_response", 0.0)),
            )
        )
    lines.append("")

    lines.append("## Generated Artifacts")
    for name, path_info in sorted(plot_paths.items()):
        if isinstance(path_info, dict):
            lines.append(f"- `{name}`: PNG `{path_info.get('png', '')}`, PDF `{path_info.get('pdf', '')}`")
        else:
            lines.append(f"- `{name}`: `{path_info}`")
    lines.append("- `final_report_tables.csv`: merged category-level table with protocol field")
    target = output_dir / "final_report_summary.md"
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return target


def generate_final_report(
    report_dirs: Iterable[Union[str, Path]],
    *,
    output_dir: Union[str, Path],
    include_plots: bool = True,
) -> dict[str, Any]:
    snapshots = [_load_report_snapshot(report_dir) for report_dir in report_dirs]
    if not snapshots:
        raise ValueError("At least one report directory is required.")

    output_root = Path(output_dir)
    output_root.mkdir(parents=True, exist_ok=True)

    merged_rows: list[dict[str, Any]] = []
    protocol_summary_rows: list[dict[str, Any]] = []
    plot_paths: dict[str, Any] = {}
    for snapshot in snapshots:
        summary = dict(snapshot["dataset_summary"])
        summary["protocol"] = snapshot["protocol"]
        summary["report_dir"] = snapshot["report_dir"]
        protocol_summary_rows.append(summary)
        for row in snapshot["category_rows"]:
            merged_rows.append({"protocol": snapshot["protocol"], "report_dir": snapshot["report_dir"], **dict(row)})

        if include_plots:
            st_paths = _save_protocol_metric_figure(snapshot, metric="st", output_dir=output_root)
            if st_paths is not None:
                plot_paths[f"{snapshot['protocol']}_mean_st"] = st_paths
            interaction_paths = _save_protocol_metric_figure(snapshot, metric="interaction", output_dir=output_root)
            if interaction_paths is not None:
                plot_paths[f"{snapshot['protocol']}_mean_interaction"] = interaction_paths
            topk_paths = _save_protocol_topk_figure(snapshot, output_dir=output_root)
            if topk_paths is not None:
                plot_paths[f"{snapshot['protocol']}_topk_frequency"] = topk_paths

    if include_plots:
        comparison_paths = _save_protocol_comparison_figure(snapshots, output_root)
        if comparison_paths is not None:
            plot_paths["protocol_comparison"] = comparison_paths

    final_tables_path = write_csv_rows(merged_rows, output_root / "final_report_tables.csv")
    protocol_summary_csv_path = write_csv_rows(protocol_summary_rows, output_root / "final_protocol_summary.csv")
    summary_markdown_path = _write_final_report_markdown(
        snapshots,
        output_dir=output_root,
        plot_paths=plot_paths,
        merged_rows=merged_rows,
    )

    summary = {
        "output_dir": str(output_root),
        "input_report_dirs": [snapshot["report_dir"] for snapshot in snapshots],
        "protocols": [snapshot["protocol"] for snapshot in snapshots],
        "final_report_summary_md": str(summary_markdown_path),
        "final_report_tables_csv": str(final_tables_path),
        "final_protocol_summary_csv": str(protocol_summary_csv_path),
        "plot_paths": plot_paths,
    }
    write_json(summary, output_root / "final_report_manifest.json")
    return summary
