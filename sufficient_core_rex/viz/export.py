from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from ..core.types import PipelineArtifacts


def _write_mask_png(mask: np.ndarray, output_path: Path) -> None:
    try:
        from PIL import Image
    except ImportError:
        return
    image = Image.fromarray((mask > 0).astype(np.uint8) * 255)
    image.save(output_path)


def export_artifacts(
    artifacts: PipelineArtifacts,
    output_dir: str | Path,
    prefix: str = "sufficient",
) -> None:
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    np.save(out_dir / f"{prefix}_resp_map.npy", artifacts.responsibility_map.values)
    np.save(out_dir / f"{prefix}_mask.npy", artifacts.sufficient_set.sufficient_mask)
    _write_mask_png(artifacts.sufficient_set.sufficient_mask, out_dir / f"{prefix}_mask.png")

    with (out_dir / f"{prefix}_through_fail.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["mutant_id", "through", "reason", "riou", "conf", "active_blocks", "masked_blocks"],
        )
        writer.writeheader()
        for row in artifacts.logs:
            writer.writerow(row)

    summary = {
        "target_id": artifacts.target.target_id,
        "image_id": artifacts.target.image_id,
        "class_id": artifacts.target.class_id,
        "final_block_count": len(artifacts.final_blocks),
        "sufficient_blocks": artifacts.sufficient_set.sufficient_blocks,
        "area_ratio": artifacts.sufficient_set.area_ratio,
        "through_after_rebuild": artifacts.sufficient_set.through_after_rebuild,
    }
    with (out_dir / f"{prefix}_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
