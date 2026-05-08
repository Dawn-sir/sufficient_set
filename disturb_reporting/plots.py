from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Optional, Sequence, Union

import numpy as np

from .schema import CONTEXT_REGION_ALIASES, GRID_REGION_RE, parse_region_schema


def _build_template_rectangles(region_names: Sequence[str]) -> dict[str, tuple[float, float, float, float]]:
    schema = parse_region_schema(region_names)
    rows = max(1, int(schema["grid_rows"]))
    cols = max(1, int(schema["grid_cols"]))
    margin = 0.18
    cell_w = 1.0 / cols
    cell_h = 1.0 / rows

    rectangles: dict[str, tuple[float, float, float, float]] = {}
    for region_name in region_names:
        match = GRID_REGION_RE.match(region_name)
        if match:
            row = int(match.group(1))
            col = int(match.group(2))
            x = col * cell_w
            y = 1.0 - (row + 1) * cell_h
            rectangles[region_name] = (x, y, cell_w, cell_h)
            continue

        context_name = CONTEXT_REGION_ALIASES.get(region_name)
        if context_name == "top":
            rectangles[region_name] = (0.0, 1.0, 1.0, margin)
        elif context_name == "bottom":
            rectangles[region_name] = (0.0, -margin, 1.0, margin)
        elif context_name == "left":
            rectangles[region_name] = (-margin, 0.0, margin, 1.0)
        elif context_name == "right":
            rectangles[region_name] = (1.0, 0.0, margin, 1.0)
    return rectangles


def _render_template_axis(
    axis: Any,
    region_names: Sequence[str],
    values: Sequence[float],
    *,
    title: str,
    vmin: float,
    vmax: float,
) -> Any:
    try:
        from matplotlib import colormaps
        from matplotlib.patches import Rectangle
    except ImportError as exc:  # pragma: no cover - optional dependency path
        raise RuntimeError("matplotlib is required for category template plots.") from exc

    rectangles = _build_template_rectangles(region_names)
    values_array = np.asarray(values, dtype=float)
    colormap = colormaps.get_cmap("viridis")
    scale = vmax - vmin

    axis.add_patch(Rectangle((0.0, 0.0), 1.0, 1.0, facecolor="none", edgecolor="#333333", linewidth=1.5))
    for region_name, value in zip(region_names, values_array.tolist()):
        if region_name not in rectangles:
            continue
        x, y, width, height = rectangles[region_name]
        normalized = 0.0 if scale <= 1e-12 else (float(value) - vmin) / scale
        color = colormap(normalized)
        axis.add_patch(
            Rectangle((x, y), width, height, facecolor=color, edgecolor="#222222", linewidth=1.0)
        )

    axis.set_xlim(-0.22, 1.22)
    axis.set_ylim(-0.22, 1.22)
    axis.set_aspect("equal")
    axis.axis("off")
    axis.set_title(title, fontsize=10)
    return colormap


def _save_category_metric_figure(
    category_stats: Sequence[dict[str, Any]],
    region_names: Sequence[str],
    *,
    metric_key: str,
    path: Union[str, Path],
    title: str,
) -> Optional[Path]:
    if not category_stats or not region_names:
        return None
    try:
        import matplotlib.pyplot as plt
        from matplotlib.cm import ScalarMappable
        from matplotlib.colors import Normalize
    except ImportError as exc:  # pragma: no cover - optional dependency path
        raise RuntimeError("matplotlib is required for category template plots.") from exc

    metric_values = [np.asarray(stat[metric_key], dtype=float) for stat in category_stats]
    vmin = float(np.min([np.min(values) for values in metric_values]))
    vmax = float(np.max([np.max(values) for values in metric_values]))

    cols = min(4, max(1, int(math.ceil(math.sqrt(len(category_stats))))))
    rows = int(math.ceil(len(category_stats) / cols))
    figure, axes = plt.subplots(rows, cols, figsize=(cols * 3.4, rows * 3.2), constrained_layout=True)
    axes_array = np.atleast_1d(axes).reshape(rows, cols)

    for axis in axes_array.flat:
        axis.axis("off")

    for axis, stat in zip(axes_array.flat, category_stats):
        subtitle = f"{stat['category_name']} (n={stat['num_cases']})"
        _render_template_axis(axis, region_names, stat[metric_key], title=subtitle, vmin=vmin, vmax=vmax)

    scalar = ScalarMappable(norm=Normalize(vmin=vmin, vmax=vmax), cmap="viridis")
    scalar.set_array([])
    figure.colorbar(scalar, ax=axes_array.ravel().tolist(), fraction=0.025, pad=0.02)
    figure.suptitle(title)

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(target, dpi=180, bbox_inches="tight")
    plt.close(figure)
    return target


def save_category_mean_st_figure(
    category_stats: Sequence[dict[str, Any]],
    region_names: Sequence[str],
    path: Union[str, Path],
) -> Optional[Path]:
    return _save_category_metric_figure(
        category_stats,
        region_names,
        metric_key="mean_st",
        path=path,
        title="Category Mean ST",
    )


def save_category_mean_interaction_figure(
    category_stats: Sequence[dict[str, Any]],
    region_names: Sequence[str],
    path: Union[str, Path],
) -> Optional[Path]:
    return _save_category_metric_figure(
        category_stats,
        region_names,
        metric_key="mean_interaction_mass",
        path=path,
        title="Category Mean Interaction Mass",
    )


def save_category_overview_figure(
    category_stats: Sequence[dict[str, Any]],
    region_names: Sequence[str],
    path: Union[str, Path],
) -> Optional[Path]:
    if not category_stats or not region_names:
        return None
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:  # pragma: no cover - optional dependency path
        raise RuntimeError("matplotlib is required for category overview plots.") from exc

    figure, axes = plt.subplots(
        len(category_stats),
        2,
        figsize=(7.2, max(3.0, len(category_stats) * 2.6)),
        constrained_layout=True,
    )
    axes_array = np.atleast_2d(axes)
    st_min = float(np.min([np.min(np.asarray(stat["mean_st"], dtype=float)) for stat in category_stats]))
    st_max = float(np.max([np.max(np.asarray(stat["mean_st"], dtype=float)) for stat in category_stats]))
    inter_min = float(
        np.min([np.min(np.asarray(stat["mean_interaction_mass"], dtype=float)) for stat in category_stats])
    )
    inter_max = float(
        np.max([np.max(np.asarray(stat["mean_interaction_mass"], dtype=float)) for stat in category_stats])
    )

    for axis_pair, stat in zip(axes_array, category_stats):
        _render_template_axis(
            axis_pair[0],
            region_names,
            stat["mean_st"],
            title=f"{stat['category_name']} ST",
            vmin=st_min,
            vmax=st_max,
        )
        _render_template_axis(
            axis_pair[1],
            region_names,
            stat["mean_interaction_mass"],
            title=f"{stat['category_name']} Interaction",
            vmin=inter_min,
            vmax=inter_max,
        )

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(target, dpi=180, bbox_inches="tight")
    plt.close(figure)
    return target


def save_topk_frequency_figure(
    topk_frequency_records: Sequence[dict[str, Any]],
    region_names: Sequence[str],
    path: Union[str, Path],
) -> Optional[Path]:
    if not topk_frequency_records or not region_names:
        return None
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:  # pragma: no cover - optional dependency path
        raise RuntimeError("matplotlib is required for frequency plots.") from exc

    category_order = sorted({(int(row["category_id"]), str(row["category_name"])) for row in topk_frequency_records})
    topk_values = sorted({int(row["topk"]) for row in topk_frequency_records})

    figure, axes = plt.subplots(
        1,
        len(topk_values),
        figsize=(5.2 * len(topk_values), max(4.0, len(category_order) * 0.5)),
        constrained_layout=True,
    )
    axes_array = np.atleast_1d(axes)
    for axis, topk in zip(axes_array, topk_values):
        matrix = np.zeros((len(category_order), len(region_names)), dtype=float)
        for row_index, (category_id, category_name) in enumerate(category_order):
            for col_index, region_name in enumerate(region_names):
                for record in topk_frequency_records:
                    if (
                        int(record["category_id"]) == category_id
                        and str(record["category_name"]) == category_name
                        and int(record["topk"]) == topk
                        and str(record["region_name"]) == region_name
                    ):
                        matrix[row_index, col_index] = float(record["frequency"])
                        break
        image = axis.imshow(matrix, cmap="Blues", vmin=0.0, vmax=1.0, aspect="auto")
        axis.set_title(f"ST Top-{topk} Frequency")
        axis.set_xticks(range(len(region_names)))
        axis.set_xticklabels(region_names, rotation=45, ha="right", fontsize=8)
        axis.set_yticks(range(len(category_order)))
        axis.set_yticklabels([name for _, name in category_order], fontsize=8)
        figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(target, dpi=180, bbox_inches="tight")
    plt.close(figure)
    return target
