from __future__ import annotations

from typing import Sequence, Union

import numpy as np


RBoxLike = Union[Sequence[float], np.ndarray]


def rbox_corners(rbox: RBoxLike) -> np.ndarray:
    cx, cy, width, height, angle = [float(value) for value in rbox]
    theta = angle
    rot = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]], dtype=float)
    offsets = np.array(
        [
            [-width / 2.0, -height / 2.0],
            [width / 2.0, -height / 2.0],
            [width / 2.0, height / 2.0],
            [-width / 2.0, height / 2.0],
        ],
        dtype=float,
    )
    corners = offsets @ rot.T
    corners[:, 0] += cx
    corners[:, 1] += cy
    return corners


def polygon_area(points: np.ndarray) -> float:
    if len(points) < 3:
        return 0.0
    x_coords = points[:, 0]
    y_coords = points[:, 1]
    return float(abs(np.dot(x_coords, np.roll(y_coords, -1)) - np.dot(y_coords, np.roll(x_coords, -1))) / 2.0)


def _inside(point: np.ndarray, edge_start: np.ndarray, edge_end: np.ndarray) -> bool:
    cross = (edge_end[0] - edge_start[0]) * (point[1] - edge_start[1]) - (edge_end[1] - edge_start[1]) * (
        point[0] - edge_start[0]
    )
    return float(cross) >= -1e-8


def _segment_intersection(p1: np.ndarray, p2: np.ndarray, q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    x1, y1 = p1
    x2, y2 = p2
    x3, y3 = q1
    x4, y4 = q2
    denom = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
    if abs(denom) < 1e-8:
        return p2
    px = ((x1 * y2 - y1 * x2) * (x3 - x4) - (x1 - x2) * (x3 * y4 - y3 * x4)) / denom
    py = ((x1 * y2 - y1 * x2) * (y3 - y4) - (y1 - y2) * (x3 * y4 - y3 * x4)) / denom
    return np.array([px, py], dtype=float)


def convex_clip(subject: np.ndarray, clipper: np.ndarray) -> np.ndarray:
    output = subject
    for idx in range(len(clipper)):
        if len(output) == 0:
            return output
        edge_start = clipper[idx]
        edge_end = clipper[(idx + 1) % len(clipper)]
        input_points = output
        clipped: list[np.ndarray] = []
        previous = input_points[-1]
        for current in input_points:
            current_inside = _inside(current, edge_start, edge_end)
            previous_inside = _inside(previous, edge_start, edge_end)
            if current_inside:
                if not previous_inside:
                    clipped.append(_segment_intersection(previous, current, edge_start, edge_end))
                clipped.append(current)
            elif previous_inside:
                clipped.append(_segment_intersection(previous, current, edge_start, edge_end))
            previous = current
        output = np.array(clipped, dtype=float)
    return output


def rotated_iou(first: RBoxLike, second: RBoxLike) -> float:
    poly_a = rbox_corners(first)
    poly_b = rbox_corners(second)
    area_a = polygon_area(poly_a)
    area_b = polygon_area(poly_b)
    inter_poly = convex_clip(poly_a, poly_b)
    inter_area = polygon_area(inter_poly)
    union = area_a + area_b - inter_area
    if union <= 0:
        return 0.0
    return inter_area / union
