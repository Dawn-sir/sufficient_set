from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Optional, Union

import numpy as np


_SAMPLE_CACHE: dict[tuple[int, int, bool], dict[str, Any]] = {}
_CACHE_FORMAT_VERSION = 2


def _stable_seed(label: str, num_regions: int, base_n: int) -> int:
    payload = f"{label}:{num_regions}:{base_n}:{_CACHE_FORMAT_VERSION}".encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:8], byteorder="little", signed=False) % (2**31 - 1)


def _draw_base_matrix(size: int, dim: int, seed: int) -> tuple[str, np.ndarray]:
    try:
        import torch
    except ImportError:  # pragma: no cover - optional dependency path
        torch = None

    if torch is not None and hasattr(torch, "quasirandom") and hasattr(torch.quasirandom, "SobolEngine"):
        engine = torch.quasirandom.SobolEngine(dimension=dim, scramble=True, seed=int(seed))
        matrix = engine.draw(size).detach().cpu().numpy().astype(np.float64, copy=False)
        return "torch_sobol_scrambled", matrix

    rng = np.random.default_rng(int(seed))
    return "numpy_rng_fallback", rng.random((size, dim))


def _build_base_matrices(num_regions: int, base_n: int) -> tuple[str, np.ndarray, np.ndarray]:
    engine_a, matrix_a = _draw_base_matrix(base_n, num_regions, _stable_seed("A", num_regions, base_n))
    engine_b, matrix_b = _draw_base_matrix(base_n, num_regions, _stable_seed("B", num_regions, base_n))
    engine_name = engine_a if engine_a == engine_b else f"{engine_a}+{engine_b}"
    return engine_name, matrix_a, matrix_b


def _build_saltelli_design(num_regions: int, base_n: int, calc_second_order: bool) -> dict[str, Any]:
    engine_name, matrix_a, matrix_b = _build_base_matrices(num_regions, base_n)

    ab_matrices = np.repeat(matrix_a[None, :, :], num_regions, axis=0)
    for region_idx in range(num_regions):
        ab_matrices[region_idx, :, region_idx] = matrix_b[:, region_idx]

    block_order = ["A", "B", *[f"AB_{idx}" for idx in range(num_regions)]]
    flattened_blocks = [matrix_a, matrix_b, *list(ab_matrices)]

    ba_matrices: Optional[np.ndarray] = None
    if calc_second_order:
        ba_matrices = np.repeat(matrix_b[None, :, :], num_regions, axis=0)
        for region_idx in range(num_regions):
            ba_matrices[region_idx, :, region_idx] = matrix_a[:, region_idx]
        flattened_blocks.extend(list(ba_matrices))
        block_order.extend([f"BA_{idx}" for idx in range(num_regions)])

    design = np.vstack(flattened_blocks)
    return {
        "engine": engine_name,
        "num_regions": num_regions,
        "base_n": base_n,
        "calc_second_order": calc_second_order,
        "A": matrix_a,
        "B": matrix_b,
        "AB": ab_matrices,
        "BA": ba_matrices,
        "design": design,
        "block_order": block_order,
    }


def _cache_file(cache_dir: Union[str, Path], num_regions: int, base_n: int, calc_second_order: bool) -> Path:
    cache_root = Path(cache_dir)
    cache_root.mkdir(parents=True, exist_ok=True)
    return cache_root / f"sobol_v{_CACHE_FORMAT_VERSION}_k{num_regions}_n{base_n}_s2{int(calc_second_order)}.npz"


def _load_cached_samples(cache_path: Path) -> dict[str, Any]:
    payload = np.load(cache_path, allow_pickle=False)
    format_version = int(payload["format_version"][0]) if "format_version" in payload else 0
    if format_version != _CACHE_FORMAT_VERSION:
        raise ValueError(f"Unsupported Sobol cache version: {format_version}")
    ba = payload["BA"]
    return {
        "format_version": format_version,
        "engine": str(payload["engine"][0]),
        "num_regions": int(payload["num_regions"][0]),
        "base_n": int(payload["base_n"][0]),
        "calc_second_order": bool(payload["calc_second_order"][0]),
        "A": payload["A"],
        "B": payload["B"],
        "AB": payload["AB"],
        "BA": None if ba.size == 0 else ba,
        "design": payload["design"],
        "block_order": payload["block_order"].tolist(),
    }


def _save_cached_samples(cache_path: Path, samples: dict[str, Any]) -> None:
    ba_array = samples["BA"] if samples["BA"] is not None else np.empty((0,), dtype=float)
    np.savez_compressed(
        cache_path,
        format_version=np.asarray([_CACHE_FORMAT_VERSION], dtype=np.int32),
        engine=np.asarray([samples["engine"]]),
        num_regions=np.asarray([samples["num_regions"]], dtype=np.int32),
        base_n=np.asarray([samples["base_n"]], dtype=np.int32),
        calc_second_order=np.asarray([samples["calc_second_order"]], dtype=np.bool_),
        A=samples["A"],
        B=samples["B"],
        AB=samples["AB"],
        BA=ba_array,
        design=samples["design"],
        block_order=np.asarray(samples["block_order"]),
    )


def get_shared_sobol_samples(
    num_regions: int,
    base_n: int,
    calc_second_order: bool = True,
    cache_dir: Optional[str] = None,
) -> Any:
    if num_regions <= 0 or base_n <= 0:
        raise ValueError(f"num_regions and base_n must be positive, got {num_regions}, {base_n}.")

    cache_key = (int(num_regions), int(base_n), bool(calc_second_order))
    if cache_key in _SAMPLE_CACHE:
        return _SAMPLE_CACHE[cache_key]

    cache_path: Optional[Path] = None
    if cache_dir is not None:
        cache_path = _cache_file(cache_dir, *cache_key)
        if cache_path.exists():
            try:
                cached = _load_cached_samples(cache_path)
            except (IOError, KeyError, ValueError):
                cached = None
            if cached is not None:
                _SAMPLE_CACHE[cache_key] = cached
                return cached

    samples = _build_saltelli_design(cache_key[0], cache_key[1], cache_key[2])
    if cache_path is not None:
        _save_cached_samples(cache_path, samples)

    _SAMPLE_CACHE[cache_key] = samples
    return samples
