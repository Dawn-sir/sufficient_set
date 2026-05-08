from __future__ import annotations

from typing import Any, Tuple, Union

import numpy as np


def _rotation_matrix(theta_rad: float) -> np.ndarray:
    theta = float(theta_rad)
    return np.array(
        [
            [np.cos(theta), -np.sin(theta)],
            [np.sin(theta), np.cos(theta)],
        ],
        dtype=float,
    )


def _as_obb_array(obb: Any) -> np.ndarray:
    obb_array = np.asarray(obb, dtype=float)
    if obb_array.shape != (5,):
        raise ValueError(f"Expected obb shape (5,), got {obb_array.shape}.")
    return obb_array


def _rect_polygon_from_local_bounds(obb: np.ndarray, bounds: tuple[float, float, float, float]) -> np.ndarray:
    cx, cy, _, _, theta = obb
    x1, x2, y1, y2 = bounds
    local_corners = np.array(
        [
            [x1, y1],
            [x2, y1],
            [x2, y2],
            [x1, y2],
        ],
        dtype=float,
    )
    polygon = local_corners @ _rotation_matrix(theta).T
    polygon[:, 0] += cx
    polygon[:, 1] += cy
    return polygon


def _mask_for_local_bounds(
    obb: np.ndarray,
    bounds: tuple[float, float, float, float],
    image_shape: Union[Tuple[int, int], Tuple[int, int, int]],
    *,
    include_right: bool,
    include_bottom: bool,
) -> np.ndarray:
    image_h, image_w = int(image_shape[0]), int(image_shape[1])
    polygon = _rect_polygon_from_local_bounds(obb, bounds)
    min_x = max(0, int(np.floor(np.min(polygon[:, 0]))))
    max_x = min(image_w, int(np.ceil(np.max(polygon[:, 0]))))
    min_y = max(0, int(np.floor(np.min(polygon[:, 1]))))
    max_y = min(image_h, int(np.ceil(np.max(polygon[:, 1]))))

    mask = np.zeros((image_h, image_w), dtype=bool)
    if min_x >= max_x or min_y >= max_y:
        return mask

    cx, cy, _, _, theta = obb
    rot = _rotation_matrix(theta)
    xs = np.arange(min_x, max_x, dtype=float) + 0.5
    ys = np.arange(min_y, max_y, dtype=float) + 0.5
    grid_x, grid_y = np.meshgrid(xs, ys)
    dx = grid_x - cx
    dy = grid_y - cy
    local_x = dx * rot[0, 0] + dy * rot[1, 0]
    local_y = dx * rot[0, 1] + dy * rot[1, 1]

    left, right, top, bottom = bounds
    x_mask = local_x >= left
    y_mask = local_y >= top
    x_mask &= local_x <= right if include_right else local_x < right
    y_mask &= local_y <= bottom if include_bottom else local_y < bottom

    mask[min_y:max_y, min_x:max_x] = x_mask & y_mask
    return mask


def _build_region_record(
    *,
    region_id: int,
    region_name: str,
    obb: np.ndarray,
    bounds: tuple[float, float, float, float],
    image_shape: Union[Tuple[int, int], Tuple[int, int, int]],
    include_right: bool,
    include_bottom: bool,
) -> dict[str, Any]:
    return {
        "region_id": region_id,
        "region_name": region_name,
        "polygon": _rect_polygon_from_local_bounds(obb, bounds),
        "mask": _mask_for_local_bounds(
            obb,
            bounds,
            image_shape,
            include_right=include_right,
            include_bottom=include_bottom,
        ),
    }


def build_obb_regions(
    obb: Any,
    image_shape: Union[Tuple[int, int], Tuple[int, int, int]],
    grid: tuple[int, int] = (4, 4),
    context_expand: float = 1.3,
    use_context_ring: bool = True,
) -> list[dict[str, Any]]:
    """Build OBB-aligned regions for one instance.

    Regions are defined in the local rotated-box coordinate system and then
    projected back to image space as polygons and full-image masks.
    """
    if grid[0] <= 0 or grid[1] <= 0:
        raise ValueError(f"Grid sizes must be positive, got {grid}.")

    obb_array = _as_obb_array(obb)
    _, _, width, height, _ = obb_array
    if width <= 0 or height <= 0:
        raise ValueError(f"OBB width/height must be positive, got {obb_array}.")

    rows, cols = int(grid[0]), int(grid[1])
    x_edges = np.linspace(-width / 2.0, width / 2.0, cols + 1, dtype=float)
    y_edges = np.linspace(-height / 2.0, height / 2.0, rows + 1, dtype=float)

    regions: list[dict[str, Any]] = []
    assigned = np.zeros((int(image_shape[0]), int(image_shape[1])), dtype=bool)
    region_id = 0

    for row in range(rows):
        for col in range(cols):
            record = _build_region_record(
                region_id=region_id,
                region_name=f"grid_r{row}_c{col}",
                obb=obb_array,
                bounds=(x_edges[col], x_edges[col + 1], y_edges[row], y_edges[row + 1]),
                image_shape=image_shape,
                include_right=col == cols - 1,
                include_bottom=row == rows - 1,
            )
            record["mask"] &= ~assigned
            assigned |= record["mask"]
            regions.append(record)
            region_id += 1

    if use_context_ring and context_expand > 1.0:
        expanded_width = width * float(context_expand)
        expanded_height = height * float(context_expand)
        ring_specs = [
            ("context_top", (-expanded_width / 2.0, expanded_width / 2.0, -expanded_height / 2.0, -height / 2.0), True, False),
            ("context_bottom", (-expanded_width / 2.0, expanded_width / 2.0, height / 2.0, expanded_height / 2.0), True, True),
            ("context_left", (-expanded_width / 2.0, -width / 2.0, -height / 2.0, height / 2.0), False, True),
            ("context_right", (width / 2.0, expanded_width / 2.0, -height / 2.0, height / 2.0), True, True),
        ]
        for name, bounds, include_right, include_bottom in ring_specs:
            record = _build_region_record(
                region_id=region_id,
                region_name=name,
                obb=obb_array,
                bounds=bounds,
                image_shape=image_shape,
                include_right=include_right,
                include_bottom=include_bottom,
            )
            record["mask"] &= ~assigned
            assigned |= record["mask"]
            regions.append(record)
            region_id += 1

    return regions


def draw_region_debug_overlay(
    image: np.ndarray,
    obb: Any,
    regions: list[dict[str, Any]],
    alpha: float = 0.28,
) -> np.ndarray:
    try:
        from PIL import Image, ImageColor, ImageDraw
    except ImportError as exc:  # pragma: no cover - optional dependency path
        raise RuntimeError("Pillow is required for region debug visualization.") from exc

    image_array = np.asarray(image)
    if image_array.ndim == 2:
        image_array = np.stack([image_array] * 3, axis=-1)
    if image_array.ndim != 3 or image_array.shape[2] not in (3, 4):
        raise ValueError(f"Expected HxWx3/4 image, got {image_array.shape}.")
    if image_array.dtype != np.uint8:
        clipped = np.clip(image_array, 0, 255)
        image_array = clipped.astype(np.uint8)
    if image_array.shape[2] == 4:
        image_array = image_array[:, :, :3]
    obb_array = _as_obb_array(obb)

    canvas = Image.fromarray(image_array, mode="RGB")
    draw = ImageDraw.Draw(canvas, mode="RGBA")
    palette = ["#f94144", "#f3722c", "#f8961e", "#90be6d", "#43aa8b", "#577590", "#277da1", "#4d908e"]
    alpha_value = max(0, min(255, int(round(alpha * 255))))

    for idx, region in enumerate(regions):
        color = ImageColor.getrgb(palette[idx % len(palette)])
        polygon = [tuple(point.tolist()) for point in np.asarray(region["polygon"], dtype=float)]
        draw.polygon(polygon, fill=(*color, alpha_value), outline=(*color, 255))
        centroid = np.mean(np.asarray(region["polygon"], dtype=float), axis=0)
        draw.text((float(centroid[0]), float(centroid[1])), str(region["region_id"]), fill=(255, 255, 255, 255))

    obb_polygon = _rect_polygon_from_local_bounds(
        obb_array,
        (-obb_array[2] / 2, obb_array[2] / 2, -obb_array[3] / 2, obb_array[3] / 2),
    )
    draw.line([tuple(point.tolist()) for point in np.vstack([obb_polygon, obb_polygon[0]])], fill=(255, 255, 255, 255), width=2)
    return np.asarray(canvas)
