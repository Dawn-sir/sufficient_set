from __future__ import annotations

import math
from typing import Iterable

import numpy as np


def normalize_angle_rad(theta_rad: float) -> float:
    return ((float(theta_rad) + math.pi) % (2.0 * math.pi)) - math.pi


def qbox_to_numpy(qbox: Iterable[float]) -> np.ndarray:
    points = np.asarray(list(qbox), dtype=float).reshape(-1)
    if points.shape != (8,):
        raise ValueError(f"Expected 8 qbox values, got shape {points.shape}.")
    return points.reshape(4, 2)


def canonicalize_qbox(points: Iterable[float]) -> np.ndarray:
    polygon = qbox_to_numpy(points)
    center = np.mean(polygon, axis=0)
    angles = np.arctan2(polygon[:, 1] - center[1], polygon[:, 0] - center[0])
    ordered = polygon[np.argsort(angles)]

    start_index = min(range(4), key=lambda idx: (ordered[idx, 1], ordered[idx, 0]))
    ordered = np.roll(ordered, -start_index, axis=0)
    return ordered.astype(float, copy=False)


def qbox_to_obb(points: Iterable[float]) -> list[float]:
    polygon = canonicalize_qbox(points)
    edges = np.roll(polygon, -1, axis=0) - polygon
    lengths = np.linalg.norm(edges, axis=1)

    first_pair = float(lengths[0] + lengths[2])
    second_pair = float(lengths[1] + lengths[3])
    if first_pair + 1e-8 < second_pair:
        polygon = np.roll(polygon, -1, axis=0)
        edges = np.roll(polygon, -1, axis=0) - polygon
        lengths = np.linalg.norm(edges, axis=1)

    center = np.mean(polygon, axis=0)
    width = float((lengths[0] + lengths[2]) / 2.0)
    height = float((lengths[1] + lengths[3]) / 2.0)
    theta = normalize_angle_rad(math.atan2(float(edges[0, 1]), float(edges[0, 0])))
    return [float(center[0]), float(center[1]), width, height, theta]


def polygon_area(points: Iterable[float]) -> float:
    polygon = canonicalize_qbox(points)
    x_coords = polygon[:, 0]
    y_coords = polygon[:, 1]
    return float(abs(np.dot(x_coords, np.roll(y_coords, -1)) - np.dot(y_coords, np.roll(x_coords, -1))) / 2.0)
