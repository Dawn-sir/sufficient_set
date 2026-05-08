from __future__ import annotations

import argparse
import json
from pathlib import Path

from disturb_core_sobol.detector import DetectorWrapper
from disturb_gt.matching import match_manifest_with_detector


DEFAULT_MANIFEST = Path(r"./outputs/dota_gt_manifest/dota_gt_manifest.jsonl")
DEFAULT_CONFIG = Path(r"../mmrotate-v1.0.0rc1/configs/rotated_rtmdet/rotated_rtmdet_s_rotate_dataset_ship.py")
DEFAULT_CHECKPOINT = Path(r"../mmrotate-v1.0.0rc1/checkpoints/epoch_36_ship.pth")
DEFAULT_REPO_ROOT = Path(r"../mmrotate-1.x")
DEFAULT_OUTPUT_DIR = Path(r"./outputs/dota_gt_det_match")

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Match DOTA GT manifest records to detector predictions.")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST, help="GT manifest JSONL path.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="mmrotate config path.")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT, help="mmrotate checkpoint path.")
    parser.add_argument("--repo-root", type=Path, default=DEFAULT_REPO_ROOT, help="mmrotate repo root.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="Output directory.")
    parser.add_argument("--device", default="cuda:0", help="Detector device, e.g. cuda:0.")
    parser.add_argument("--batch-size", type=int, default=4, help="Image inference batch size.")
    parser.add_argument("--riou-thr", type=float, default=0.3, help="Minimum rIoU for eligible matching.")
    parser.add_argument(
        "--ambiguous-gap",
        type=float,
        default=0.03,
        help="If a rival match is within this rIoU gap, mark the GT as ambiguous.",
    )
    parser.add_argument(
        "--limit-images",
        type=int,
        default=None,
        help="Optional limit on the number of images for smoke validation.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not args.manifest.exists():
        raise FileNotFoundError(f"Manifest path does not exist: {args.manifest}")
    if not args.config.exists():
        raise FileNotFoundError(f"Config path does not exist: {args.config}")
    if not args.checkpoint.exists():
        raise FileNotFoundError(f"Checkpoint path does not exist: {args.checkpoint}")

    detector = DetectorWrapper(
        cfg_path=str(args.config),
        checkpoint=str(args.checkpoint),
        device=str(args.device),
        batch_size=int(args.batch_size),
        extra_python_paths=[str(args.repo_root)],
    )
    result = match_manifest_with_detector(
        args.manifest,
        detector,
        output_dir=args.output_dir,
        riou_thr=float(args.riou_thr),
        ambiguous_gap=float(args.ambiguous_gap),
        limit_images=args.limit_images,
    )
    print(json.dumps(result["summary"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
