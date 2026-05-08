from __future__ import annotations

from math import hypot

import numpy as np

from .config.suff_config import SufficientConfig
from .core.target import Target
from .core.types import DetectionRecord, MatchResult, ThroughDecision


def _rbox_corners(rbox: tuple[float, float, float, float, float]) -> np.ndarray:
    cx, cy, w, h, angle = rbox
    theta = np.deg2rad(angle)
    rot = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]], dtype=float)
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


def _polygon_area(points: np.ndarray) -> float:
    if len(points) < 3:
        return 0.0
    x = points[:, 0]
    y = points[:, 1]
    return float(abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) / 2.0)


def _inside(point: np.ndarray, edge_start: np.ndarray, edge_end: np.ndarray) -> bool:
    return float(
        (edge_end[0] - edge_start[0]) * (point[1] - edge_start[1])
        - (edge_end[1] - edge_start[1]) * (point[0] - edge_start[0])
    ) >= -1e-8


def _segment_intersection(
    p1: np.ndarray,
    p2: np.ndarray,
    q1: np.ndarray,
    q2: np.ndarray,
) -> np.ndarray:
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


def _convex_clip(subject: np.ndarray, clipper: np.ndarray) -> np.ndarray:
    output = subject
    for idx in range(len(clipper)):
        if len(output) == 0:
            return output
        edge_start = clipper[idx]
        edge_end = clipper[(idx + 1) % len(clipper)]
        input_list = output
        output_list: list[np.ndarray] = []
        previous = input_list[-1]
        for current in input_list:
            current_inside = _inside(current, edge_start, edge_end)
            previous_inside = _inside(previous, edge_start, edge_end)
            if current_inside:
                if not previous_inside:
                    output_list.append(_segment_intersection(previous, current, edge_start, edge_end))
                output_list.append(current)
            elif previous_inside:
                output_list.append(_segment_intersection(previous, current, edge_start, edge_end))
            previous = current
        output = np.array(output_list, dtype=float)
    return output


def rotated_iou(
    first: tuple[float, float, float, float, float],
    second: tuple[float, float, float, float, float],
) -> float:
    poly_a = _rbox_corners(first)
    poly_b = _rbox_corners(second)
    area_a = _polygon_area(poly_a)
    area_b = _polygon_area(poly_b)
    inter_poly = _convex_clip(poly_a, poly_b)
    inter_area = _polygon_area(inter_poly)
    union = area_a + area_b - inter_area
    if union <= 0:
        return 0.0
    return inter_area / union


def center_distance(
    first: tuple[float, float, float, float, float],
    second: tuple[float, float, float, float, float],
) -> float:
    return hypot(first[0] - second[0], first[1] - second[1])


class TargetMatcher:
    """Choose the best detection for one target in one mutant output."""

    def match_target(
        self,
        target: Target,
        detections: list[DetectionRecord],
        config: SufficientConfig,
    ) -> MatchResult:
        same_class = [det for det in detections if det.class_id == target.class_id]
        if not same_class:
            return MatchResult(False, False, False, 0.0, 0.0, None, None)
        scored: list[tuple[float, float, DetectionRecord]] = []
        for det in same_class:
            dist = center_distance(target.rbox, det.rbox)
            if config.tau_center is not None and dist > config.tau_center:
                continue
            scored.append((rotated_iou(target.rbox, det.rbox), dist, det))
        if not scored:
            return MatchResult(False, False, True, 0.0, 0.0, None, None)
        scored.sort(key=lambda item: (item[0], -item[2].conf), reverse=True)
        best_riou, best_dist, best_det = scored[0]
        ambiguous = False
        if len(scored) > 1:
            second_riou, second_dist, _ = scored[1]
            ambiguous = (
                abs(best_riou - second_riou) <= config.ambiguous_riou_gap
                and abs(best_dist - second_dist) <= config.ambiguous_center_gap
            )
        return MatchResult(
            found=True,
            ambiguous=ambiguous,
            class_same=True,
            riou=best_riou,
            conf=best_det.conf,
            center_dist=best_dist,
            matched_det=best_det,
        )


class ThroughChecker:
    def check(self, match_result: MatchResult, config: SufficientConfig) -> ThroughDecision:
        if not match_result.found:
            return ThroughDecision(False, "not_found", None, None)
        if match_result.ambiguous and not config.allow_ambiguous:
            return ThroughDecision(False, "ambiguous", match_result.riou, match_result.conf)
        if not match_result.class_same:
            return ThroughDecision(False, "class_mismatch", match_result.riou, match_result.conf)
        if match_result.riou < config.tau_iou:
            return ThroughDecision(False, "low_riou", match_result.riou, match_result.conf)
        if match_result.conf < config.tau_conf:
            return ThroughDecision(False, "low_conf", match_result.riou, match_result.conf)
        return ThroughDecision(True, "through", match_result.riou, match_result.conf)
