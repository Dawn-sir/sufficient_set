from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional, Sequence, Union

import numpy as np

from .regions import draw_region_debug_overlay


def to_serializable(payload: Any) -> Any:
    if isinstance(payload, dict):
        return {str(key): to_serializable(value) for key, value in payload.items()}
    if isinstance(payload, (list, tuple)):
        return [to_serializable(item) for item in payload]
    if isinstance(payload, Path):
        return str(payload)
    if isinstance(payload, np.ndarray):
        return payload.tolist()
    if isinstance(payload, np.generic):
        return payload.item()
    return payload


def save_json(payload: Any, path: Union[str, Path]) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as handle:
        json.dump(to_serializable(payload), handle, ensure_ascii=False, indent=2)
    return target


def save_image(array: np.ndarray, path: Union[str, Path]) -> Path:
    try:
        from PIL import Image
    except ImportError as exc:  # pragma: no cover - optional dependency path
        raise RuntimeError("Pillow is required for saving images.") from exc

    image_array = np.asarray(array)
    if image_array.ndim == 2:
        mode = "L"
    elif image_array.ndim == 3 and image_array.shape[2] == 3:
        mode = "RGB"
    else:
        raise ValueError(f"Unsupported image shape for save_image: {image_array.shape}.")
    if image_array.dtype != np.uint8:
        image_array = np.clip(image_array, 0, 255).astype(np.uint8)

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(image_array, mode=mode).save(target)
    return target


def _obb_polygon(obb: Sequence[float]) -> np.ndarray:
    cx, cy, width, height, theta = [float(value) for value in obb]
    rot = np.array(
        [
            [np.cos(theta), -np.sin(theta)],
            [np.sin(theta), np.cos(theta)],
        ],
        dtype=float,
    )
    corners = np.array(
        [
            [-width / 2.0, -height / 2.0],
            [width / 2.0, -height / 2.0],
            [width / 2.0, height / 2.0],
            [-width / 2.0, height / 2.0],
        ],
        dtype=float,
    )
    polygon = corners @ rot.T
    polygon[:, 0] += cx
    polygon[:, 1] += cy
    return polygon


def render_image_overview(
    image: np.ndarray,
    raw_detections: Sequence[dict[str, Any]],
    selected_instances: Sequence[dict[str, Any]],
) -> np.ndarray:
    try:
        from PIL import Image, ImageDraw
    except ImportError as exc:  # pragma: no cover - optional dependency path
        raise RuntimeError("Pillow is required for image overview visualization.") from exc

    image_array = np.asarray(image)
    if image_array.ndim == 2:
        image_array = np.stack([image_array] * 3, axis=-1)
    if image_array.dtype != np.uint8:
        image_array = np.clip(image_array, 0, 255).astype(np.uint8)

    canvas = Image.fromarray(image_array, mode="RGB")
    draw = ImageDraw.Draw(canvas, mode="RGBA")

    for detection in raw_detections:
        polygon = _obb_polygon(detection["obb"])
        draw.line([tuple(point.tolist()) for point in np.vstack([polygon, polygon[0]])], fill=(180, 180, 180, 180), width=1)

    palette = [(249, 65, 68), (67, 170, 139), (39, 125, 161), (248, 150, 30), (87, 117, 144)]
    for case_idx, instance in enumerate(selected_instances):
        color = palette[case_idx % len(palette)]
        polygon = _obb_polygon(instance["obb"])
        draw.line([tuple(point.tolist()) for point in np.vstack([polygon, polygon[0]])], fill=(*color, 255), width=3)
        anchor = tuple(np.mean(polygon, axis=0).tolist())
        draw.text(anchor, f"case_{case_idx:02d}", fill=(255, 255, 255, 255))

    return np.asarray(canvas)


def save_region_layout(
    image: np.ndarray,
    obb: Sequence[float],
    regions: list[dict[str, Any]],
    path: Union[str, Path],
) -> Path:
    return save_image(draw_region_debug_overlay(image, obb, regions), path)


def render_region_heatmap(image: np.ndarray, regions: list[dict[str, Any]], values: Sequence[float]) -> np.ndarray:
    try:
        from PIL import Image, ImageDraw
        from matplotlib import colormaps
    except ImportError as exc:  # pragma: no cover - optional dependency path
        raise RuntimeError("Pillow and matplotlib are required for heatmap visualization.") from exc

    image_array = np.asarray(image)
    if image_array.ndim == 2:
        image_array = np.stack([image_array] * 3, axis=-1)
    if image_array.dtype != np.uint8:
        image_array = np.clip(image_array, 0, 255).astype(np.uint8)

    canvas = Image.fromarray(image_array, mode="RGB")
    draw = ImageDraw.Draw(canvas, mode="RGBA")
    values_array = np.asarray(values, dtype=float).reshape(-1)
    if len(values_array) != len(regions):
        raise ValueError(f"Expected {len(regions)} values, got {len(values_array)}.")

    if len(values_array) == 0:
        return np.asarray(canvas)

    vmin = float(np.nanmin(values_array))
    vmax = float(np.nanmax(values_array))
    scale = vmax - vmin
    colormap = colormaps.get_cmap("viridis")
    for region, value in zip(regions, values_array):
        normalized = 0.0 if scale <= 1e-12 else (float(value) - vmin) / scale
        rgba = colormap(normalized)
        color = tuple(int(round(channel * 255)) for channel in rgba[:3])
        polygon = [tuple(point.tolist()) for point in np.asarray(region["polygon"], dtype=float)]
        draw.polygon(polygon, fill=(*color, 120), outline=(*color, 255))
    return np.asarray(canvas)


def save_region_heatmap(
    image: np.ndarray,
    regions: list[dict[str, Any]],
    values: Sequence[float],
    path: Union[str, Path],
) -> Path:
    return save_image(render_region_heatmap(image, regions, values), path)


def save_matrix_heatmap(matrix: Optional[np.ndarray], path: Union[str, Path], title: str) -> Optional[Path]:
    if matrix is None:
        return None
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:  # pragma: no cover - optional dependency path
        raise RuntimeError("matplotlib is required for matrix heatmaps.") from exc

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(5.5, 4.8))
    image = axis.imshow(np.asarray(matrix, dtype=float), cmap="magma")
    axis.set_title(title)
    axis.set_xlabel("Region ID")
    axis.set_ylabel("Region ID")
    figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    figure.tight_layout()
    figure.savefig(target, dpi=160)
    plt.close(figure)
    return target
