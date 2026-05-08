from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Any, Mapping, Optional, Union

from disturb_config import get_config
from disturb_core_sobol.detector import DetectorDependencyError, DetectorWrapper
from disturb_core_sobol.pipeline import run_image_disturbance_pipeline
from disturb_core_sobol.vis import save_json
from disturb_gt.matching import load_jsonl_records


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
CONFIG_SNAPSHOT_KEYS = (
    "protocol",
    "manifest_path",
    "limit_images",
    "dataset_name",
    "class_names",
    "response_type",
    "perturb_type",
    "region_grid",
    "context_expand",
    "use_context_ring",
    "enable_screening",
    "screening_samples",
    "screening_drop_thr",
    "sobol_base_samples",
    "stable_topk",
    "stable_overlap_thr",
    "calc_second_order",
    "match_riou_thr",
    "instance_score_thr",
    "max_instances_per_image",
    "batch_size",
)


def discover_image_paths(image_dir: Union[str, Path]) -> list[Path]:
    """Collect supported images from a file path or directory."""

    if not image_dir:
        return []

    root = Path(image_dir)
    if not root.exists():
        raise FileNotFoundError(f"Image path does not exist: {root}")
    if root.is_file():
        if root.suffix.lower() not in IMAGE_SUFFIXES:
            raise ValueError(f"Unsupported image suffix: {root.suffix}")
        return [root]
    if (root / "images").is_dir():
        root = root / "images"
    return sorted(path for path in root.rglob("*") if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES)


def limit_image_paths(image_paths: list[Path], limit_images: Optional[object]) -> list[Path]:
    if limit_images is None:
        return image_paths
    limit = int(limit_images)
    if limit < 0:
        raise ValueError("limit_images must be >= 0")
    return image_paths[:limit]


def create_detector_from_config(config: Mapping[str, Any]) -> Optional[DetectorWrapper]:
    """Initialize the detector only when the required runtime config is present."""

    model_cfg = str(config.get("model_cfg", "")).strip()
    checkpoint = str(config.get("checkpoint", "")).strip()
    if not model_cfg or not checkpoint:
        return None
    return DetectorWrapper(
        cfg_path=model_cfg,
        checkpoint=checkpoint,
        device=str(config.get("device", "cuda:0")),
        batch_size=int(config.get("batch_size", 8)),
        extra_python_paths=list(config.get("extra_python_paths", [])),
    )


def prepare_output_root(config: Mapping[str, Any]) -> Path:
    out_dir = Path(str(config.get("out_dir", "outputs/disturb_eval")))
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


def build_config_snapshot(config: Mapping[str, Any]) -> dict[str, Any]:
    snapshot: dict[str, Any] = {}
    for key in CONFIG_SNAPSHOT_KEYS:
        if key in config:
            snapshot[key] = config[key]
    return snapshot


def build_runtime_summary(
    config: Mapping[str, Any],
    image_paths: list[Path],
    detector: Optional[DetectorWrapper],
    timing: Optional[Mapping[str, float]] = None,
) -> dict[str, Any]:
    return {
        "protocol": str(config.get("protocol", "prediction_driven") or "prediction_driven"),
        "image_dir": str(config.get("image_dir", "")),
        "out_dir": str(config.get("out_dir", "")),
        "num_images": len(image_paths),
        "detector_initialized": detector is not None,
        "detector_stats": detector.get_stats() if detector is not None and hasattr(detector, "get_stats") else {},
        "config_snapshot": build_config_snapshot(config),
        "timing": dict(timing or {}),
        "notes": (
            "ISOBOIR image-level pipeline is enabled. Run this script inside the openmmlab conda "
            "environment when you want to use the real mmrotate detector."
        ),
    }


def load_protocol_targets_from_manifest(config: Mapping[str, Any]) -> dict[str, list[dict[str, Any]]]:
    manifest_path = str(config.get("manifest_path", "")).strip()
    protocol = str(config.get("protocol", "prediction_driven") or "prediction_driven").strip()
    if not manifest_path:
        return {}

    records = load_jsonl_records(manifest_path)
    grouped: dict[str, list[dict[str, Any]]] = {}
    for record in records:
        if protocol == "gt_matched" and not bool(record.get("eligible_for_gt_matched", False)):
            continue
        image_path = str(record.get("image_path", "")).strip()
        if not image_path:
            continue
        resolved = str(Path(image_path).resolve())
        grouped.setdefault(resolved, []).append(dict(record))
    limit_images = config.get("limit_images")
    if limit_images is None:
        return grouped

    limit = int(limit_images)
    if limit < 0:
        raise ValueError("limit_images must be >= 0")
    limited_grouped: dict[str, list[dict[str, Any]]] = {}
    for image_path in sorted(grouped.keys())[:limit]:
        limited_grouped[image_path] = grouped[image_path]
    return limited_grouped


def _build_image_cfg_with_manifest_targets(
    config: Mapping[str, Any],
    image_path: Path,
    image_target_records: list[dict[str, Any]],
) -> dict[str, Any]:
    image_cfg = dict(config)
    det_indices = sorted(
        {
            int(record["det_index"])
            for record in image_target_records
            if record.get("det_index") is not None and str(record.get("match_status", "")) in {"matched", "ambiguous"}
        }
    )
    gt_metadata_by_det_index = {
        int(record["det_index"]): {
            "category_name": record.get("category_name"),
            "gt_id": record.get("gt_id"),
            "gt_obb": record.get("gt_obb"),
            "gt_qbox": record.get("gt_qbox"),
            "gt_det_riou": record.get("gt_det_riou"),
            "match_status": record.get("match_status"),
            "match_reason": record.get("match_reason"),
            "difficult": record.get("difficult"),
            "eligible_for_gt_matched": record.get("eligible_for_gt_matched"),
            "det_score_from_match": record.get("det_score"),
        }
        for record in image_target_records
        if record.get("det_index") is not None
    }
    image_cfg["candidate_det_indices"] = det_indices
    image_cfg["gt_metadata_by_det_index"] = gt_metadata_by_det_index
    image_cfg["manifest_target_count"] = int(len(image_target_records))
    image_cfg["image_dir"] = str(image_path)
    return image_cfg


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run disturb evaluation over images or a gt_matched manifest.",
    )
    parser.add_argument("--image-dir", default="", help="Single image path or image directory.")
    parser.add_argument("--out-dir", default="", help="Output directory override.")
    parser.add_argument(
        "--protocol",
        choices=["prediction_driven", "gt_matched"],
        default=None,
        help="Analysis protocol override.",
    )
    parser.add_argument("--manifest-path", default="", help="Matched GT manifest JSONL path.")
    parser.add_argument("--model-cfg", default="", help="Detector config path.")
    parser.add_argument("--checkpoint", default="", help="Detector checkpoint path.")
    parser.add_argument(
        "--repo-root",
        action="append",
        default=None,
        help="Extra Python path appended before detector initialization. Can be repeated.",
    )
    parser.add_argument("--device", default="", help="Detector device override, e.g. cuda:0.")
    parser.add_argument("--batch-size", type=int, default=None, help="Detector inference batch size.")
    parser.add_argument(
        "--instance-score-thr",
        type=float,
        default=None,
        help="Candidate instance score threshold.",
    )
    parser.add_argument(
        "--max-instances",
        type=int,
        default=None,
        help="Maximum instances per image before grouping.",
    )
    parser.add_argument(
        "--screening-samples",
        type=int,
        default=None,
        help="Quick screening sample count.",
    )
    parser.add_argument(
        "--screening-drop-thr",
        type=float,
        default=None,
        help="Quick screening threshold.",
    )
    parser.add_argument(
        "--disable-screening",
        action="store_true",
        help="Disable quick screening and analyze all selected candidates.",
    )
    parser.add_argument(
        "--limit-images",
        type=int,
        default=None,
        help="Optional image limit for smoke validation.",
    )
    return parser.parse_args()


def build_cli_overrides(args: argparse.Namespace) -> dict[str, object]:
    overrides: dict[str, object] = {}
    if args.image_dir:
        overrides["image_dir"] = args.image_dir
    if args.out_dir:
        overrides["out_dir"] = args.out_dir
    if args.protocol:
        overrides["protocol"] = args.protocol
    if args.manifest_path:
        overrides["manifest_path"] = args.manifest_path
    if args.model_cfg:
        overrides["model_cfg"] = args.model_cfg
    if args.checkpoint:
        overrides["checkpoint"] = args.checkpoint
    if args.repo_root:
        overrides["extra_python_paths"] = [str(Path(repo_root)) for repo_root in args.repo_root]
    if args.device:
        overrides["device"] = args.device
    if args.batch_size is not None:
        overrides["batch_size"] = int(args.batch_size)
    if args.instance_score_thr is not None:
        overrides["instance_score_thr"] = float(args.instance_score_thr)
    if args.max_instances is not None:
        overrides["max_instances_per_image"] = int(args.max_instances)
    if args.screening_samples is not None:
        overrides["screening_samples"] = int(args.screening_samples)
    if args.screening_drop_thr is not None:
        overrides["screening_drop_thr"] = float(args.screening_drop_thr)
    if args.disable_screening:
        overrides["enable_screening"] = False
    if args.limit_images is not None:
        overrides["limit_images"] = int(args.limit_images)
    return overrides


def run(config_overrides: Optional[Mapping[str, object]] = None) -> dict[str, Any]:
    """Run the current ISOBOIR scaffold over every discovered image."""

    run_start = time.perf_counter()
    config = get_config(config_overrides)
    output_root = prepare_output_root(config)
    has_manifest_input = bool(str(config.get("manifest_path", "")).strip())
    protocol_targets = load_protocol_targets_from_manifest(config)
    discovery_start = time.perf_counter()
    if protocol_targets or has_manifest_input:
        image_paths = [Path(path_str) for path_str in sorted(protocol_targets.keys())]
    else:
        image_paths = limit_image_paths(
            discover_image_paths(str(config.get("image_dir", ""))),
            config.get("limit_images"),
        )
    discovery_seconds = time.perf_counter() - discovery_start
    detector_start = time.perf_counter()
    detector = create_detector_from_config(config)
    detector_init_seconds = time.perf_counter() - detector_start

    image_runs: list[dict[str, Any]] = []
    image_loop_start = time.perf_counter()
    for image_path in image_paths:
        image_output_dir = output_root / image_path.stem
        image_output_dir.mkdir(parents=True, exist_ok=True)
        image_cfg = dict(config)
        image_target_records = protocol_targets.get(str(image_path.resolve()), [])
        if image_target_records:
            image_cfg = _build_image_cfg_with_manifest_targets(config, image_path, image_target_records)
        image_runs.append(
            run_image_disturbance_pipeline(
                image_path=image_path,
                detector=detector,
                cfg=image_cfg,
                out_dir=image_output_dir,
            )
        )
    image_loop_seconds = time.perf_counter() - image_loop_start
    total_seconds = time.perf_counter() - run_start

    summary = {
        "runtime": build_runtime_summary(
            config,
            image_paths,
            detector,
            timing={
                "discover_images_seconds": float(discovery_seconds),
                "detector_init_seconds": float(detector_init_seconds),
                "image_loop_seconds": float(image_loop_seconds),
                "total_seconds": float(total_seconds),
            },
        ),
        "images": image_runs,
    }
    save_json(summary, output_root / "run_summary.json")
    return summary


def main() -> int:
    args = parse_args()
    try:
        summary = run(build_cli_overrides(args))
    except DetectorDependencyError as exc:
        print(f"Detector dependency error: {exc}")
        return 1
    except Exception as exc:  # pragma: no cover - CLI guard path
        print(f"ISOBOIR bootstrap failed: {exc}")
        return 1

    print(json.dumps(summary["runtime"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
