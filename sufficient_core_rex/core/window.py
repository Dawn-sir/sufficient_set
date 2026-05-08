from __future__ import annotations

from dataclasses import dataclass
from math import cos, radians, sin

import numpy as np

from .target import Target


@dataclass(frozen=True)
class WindowMeta:
    """Local crop around the target in original-image coordinates."""

    x1: int
    y1: int
    x2: int
    y2: int
    target_rbox_in_window: tuple[float, float, float, float, float]

    @property
    def width(self) -> int:
        return self.x2 - self.x1

    @property
    def height(self) -> int:
        return self.y2 - self.y1

    @property
    def area(self) -> int:
        return max(0, self.width) * max(0, self.height)


def _rbox_corners(rbox: tuple[float, float, float, float, float]) -> np.ndarray:
    # Convert the rotated box parameterization into four corner points so we
    # can derive an axis-aligned local window that fully covers the target.
    cx, cy, w, h, angle = rbox
    theta = radians(angle)
    rot = np.array([[cos(theta), -sin(theta)], [sin(theta), cos(theta)]], dtype=float)
    offsets = np.array(
        [
            [-w / 2, -h / 2],
            [w / 2, -h / 2],
            [w / 2, h / 2],
            [-w / 2, h / 2],
        ],
        dtype=float,
    )
    corners = offsets @ rot.T
    corners[:, 0] += cx
    corners[:, 1] += cy
    return corners


def build_window_meta(
    image_shape: tuple[int, int] | tuple[int, int, int],
    target: Target,
    margin_ratio: float,
) -> WindowMeta:
    # V1 searches only inside a target-centered local window. We first find the
    # axis-aligned extent of the rotated box and then expand it by margin_ratio.
    image_h, image_w = int(image_shape[0]), int(image_shape[1])
    corners = _rbox_corners(target.rbox)
    min_xy = corners.min(axis=0)
    max_xy = corners.max(axis=0)
    box_w = max_xy[0] - min_xy[0]
    box_h = max_xy[1] - min_xy[1]
    margin_x = box_w * margin_ratio
    margin_y = box_h * margin_ratio
    x1 = max(0, int(np.floor(min_xy[0] - margin_x)))
    y1 = max(0, int(np.floor(min_xy[1] - margin_y)))
    x2 = min(image_w, int(np.ceil(max_xy[0] + margin_x)))
    y2 = min(image_h, int(np.ceil(max_xy[1] + margin_y)))
    target_in_window = (
        # The box size/orientation stays the same; only the center is expressed
        # relative to the top-left corner of the local window.
        target.rbox[0] - x1,
        target.rbox[1] - y1,
        target.rbox[2],
        target.rbox[3],
        target.rbox[4],
    )
    return WindowMeta(x1=x1, y1=y1, x2=x2, y2=y2, target_rbox_in_window=target_in_window)


def extract_window_image(image: np.ndarray, window_meta: WindowMeta) -> np.ndarray:
    # Copy on extraction so downstream edits never alias the full source image.
    return np.asarray(image[window_meta.y1 : window_meta.y2, window_meta.x1 : window_meta.x2]).copy()
