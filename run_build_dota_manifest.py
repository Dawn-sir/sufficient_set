from __future__ import annotations

import argparse
import json
from pathlib import Path

from disturb_gt import build_dota_gt_manifest


DEFAULT_ANN_DIR = Path(r"D:\code\datasets\DOTAv1.5_1024\val\labelTxt")
DEFAULT_IMG_DIR = Path(r"D:\code\datasets\DOTAv1.5_1024\val\images")
DEFAULT_OUTPUT_DIR = Path(r"D:\code\ModelEvaluation\outputs\dota_gt_manifest")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a DOTA GT manifest from labelTxt annotations.")
    parser.add_argument("--ann-dir", type=Path, default=DEFAULT_ANN_DIR, help="DOTA labelTxt directory.")
    parser.add_argument("--img-dir", type=Path, default=DEFAULT_IMG_DIR, help="DOTA images directory.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="Manifest output directory.")
    parser.add_argument(
        "--limit-files",
        type=int,
        default=None,
        help="Optional limit on the number of label files to parse for smoke validation.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not args.ann_dir.exists():
        raise FileNotFoundError(f"Annotation directory does not exist: {args.ann_dir}")
    if not args.img_dir.exists():
        raise FileNotFoundError(f"Image directory does not exist: {args.img_dir}")

    result = build_dota_gt_manifest(
        args.ann_dir,
        args.img_dir,
        output_dir=args.output_dir,
        limit_files=args.limit_files,
    )
    print(json.dumps(result["summary"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
