from __future__ import annotations

from typing import Any, Optional, Tuple

import numpy as np


def _resolve_problem_shape(problem: dict[str, Any], calc_second_order: bool) -> tuple[int, int, int]:
    num_vars = int(problem.get("num_vars", problem.get("num_regions", 0)))
    base_n = int(problem.get("base_n", 0))
    if num_vars <= 0 or base_n <= 0:
        raise ValueError(f"Problem must define positive num_vars/num_regions and base_n, got {problem}.")
    expected = base_n * ((2 * num_vars + 2) if calc_second_order else (num_vars + 2))
    return num_vars, base_n, expected


def _split_saltelli_outputs(
    y: np.ndarray,
    num_vars: int,
    base_n: int,
    calc_second_order: bool,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray]]:
    cursor = 0
    matrix_a = y[cursor : cursor + base_n]
    cursor += base_n
    matrix_b = y[cursor : cursor + base_n]
    cursor += base_n

    ab = np.empty((num_vars, base_n), dtype=float)
    for var_idx in range(num_vars):
        ab[var_idx] = y[cursor : cursor + base_n]
        cursor += base_n

    ba: Optional[np.ndarray] = None
    if calc_second_order:
        ba = np.empty((num_vars, base_n), dtype=float)
        for var_idx in range(num_vars):
            ba[var_idx] = y[cursor : cursor + base_n]
            cursor += base_n

    return matrix_a, matrix_b, ab, ba


def analyze_sobol(problem: dict[str, Any], y: Any, calc_second_order: bool = True) -> dict[str, Any]:
    y_array = np.asarray(y, dtype=float).reshape(-1)
    num_vars, base_n, expected = _resolve_problem_shape(problem, calc_second_order)
    if len(y_array) != expected:
        raise ValueError(f"Expected {expected} response values, got {len(y_array)}.")

    matrix_a, matrix_b, ab, ba = _split_saltelli_outputs(y_array, num_vars, base_n, calc_second_order)
    mean_shift = float(np.mean(np.concatenate([matrix_a, matrix_b])))
    matrix_a = matrix_a - mean_shift
    matrix_b = matrix_b - mean_shift
    ab = ab - mean_shift
    if ba is not None:
        ba = ba - mean_shift

    variance = float(np.var(np.concatenate([matrix_a, matrix_b]), ddof=1))
    if variance <= 1e-12:
        zeros = np.zeros((num_vars,), dtype=float)
        s2 = np.zeros((num_vars, num_vars), dtype=float) if calc_second_order else None
        return {
            "S1": zeros,
            "ST": zeros.copy(),
            "S2": s2,
            "interaction_mass": zeros.copy(),
        }

    s1 = np.empty((num_vars,), dtype=float)
    st = np.empty((num_vars,), dtype=float)
    for var_idx in range(num_vars):
        # AB_i is built as "copy A, replace column i with B". Under that
        # convention, Saltelli's first-order estimator uses Y_B together with
        # (Y_AB_i - Y_A), and Jansen's total-order estimator uses Y_A - Y_AB_i.
        s1[var_idx] = np.mean(matrix_b * (ab[var_idx] - matrix_a)) / variance
        st[var_idx] = 0.5 * np.mean((matrix_a - ab[var_idx]) ** 2) / variance

    s2: Optional[np.ndarray] = None
    if calc_second_order:
        if ba is None:
            raise ValueError("Second-order analysis requires BA sample blocks.")
        s2 = np.full((num_vars, num_vars), np.nan, dtype=float)
        np.fill_diagonal(s2, 0.0)
        for first_idx in range(num_vars):
            for second_idx in range(first_idx + 1, num_vars):
                interaction = np.mean(ba[first_idx] * ab[second_idx] - matrix_a * matrix_b) / variance
                value = interaction - s1[first_idx] - s1[second_idx]
                s2[first_idx, second_idx] = value
                s2[second_idx, first_idx] = value

    return {
        "S1": s1,
        "ST": st,
        "S2": s2,
        "interaction_mass": st - s1,
    }


def is_ranking_stable(prev_st: Any, curr_st: Any, topk: int = 5, overlap_thr: float = 0.8) -> bool:
    prev_array = np.asarray(prev_st, dtype=float).reshape(-1)
    curr_array = np.asarray(curr_st, dtype=float).reshape(-1)
    if prev_array.shape != curr_array.shape:
        raise ValueError(f"prev_st and curr_st must have the same shape, got {prev_array.shape} and {curr_array.shape}.")
    if len(prev_array) == 0:
        return True

    effective_topk = max(1, min(int(topk), len(prev_array)))
    prev_top = set(np.argsort(-prev_array, kind="stable")[:effective_topk].tolist())
    curr_top = set(np.argsort(-curr_array, kind="stable")[:effective_topk].tolist())
    overlap = len(prev_top & curr_top) / float(effective_topk)
    return overlap >= float(overlap_thr)
