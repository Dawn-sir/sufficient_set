from __future__ import annotations

from copy import deepcopy
from typing import Mapping, Optional


CONFIG = dict(
    model_cfg="",
    checkpoint="",
    image_dir="",
    out_dir="outputs/disturb_eval",
    protocol="prediction_driven",
    manifest_path="",
    limit_images=None,
    dataset_name="",
    class_names=(),
    extra_python_paths=[],
    device="cuda:0",
    batch_size=8,
    instance_score_thr=0.5,
    max_instances_per_image=50,
    region_grid=(4, 4),
    context_expand=1.3,
    use_context_ring=True,
    enable_screening=True,
    perturb_type="blur",
    max_blur_sigma=2.0,
    screening_samples=24,
    screening_drop_thr=0.08,
    sobol_base_samples=[64, 128, 256, 512],
    stable_topk=5,
    stable_overlap_thr=0.8,
    calc_second_order=True,
    response_type="score_drop",
    match_riou_thr=0.1,
)


def get_config(overrides: Optional[Mapping[str, object]] = None) -> dict[str, object]:
    """Return a mutable runtime copy of the default ISOBOIR configuration."""

    runtime_config = deepcopy(CONFIG)
    if overrides:
        runtime_config.update(overrides)
    return runtime_config
