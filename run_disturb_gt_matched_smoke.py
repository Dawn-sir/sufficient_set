from __future__ import annotations

import argparse
import json
from pathlib import Path

from disturb_reporting.schema import DOTA_V15_CLASS_NAMES
from main_disturb_eval import run


DEFAULT_MANIFEST = Path(r"./outputs/dota_gt_det_match/dota_gt_det_match.jsonl")
DEFAULT_CFG = Path(r"../mmrotate-v1.0.0rc1/configs/rotated_rtmdet/rotated_rtmdet_s_rotate_dataset_ship.py")
DEFAULT_CHECKPOINT = Path(r"../mmrotate-v1.0.0rc1/checkpoints/epoch_36_ship.pth")
DEFAULT_REPO_ROOT = Path(r"../mmrotate-1.x")
DEFAULT_OUT_DIR = Path(r"./outputs/disturb_eval_gt_matched_smoke")

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a smoke-friendly gt_matched disturb evaluation.")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST, help="Matched GT manifest JSONL path.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CFG, help="mmrotate config path.")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT, help="mmrotate checkpoint path.")
    parser.add_argument("--repo-root", type=Path, default=DEFAULT_REPO_ROOT, help="mmrotate repo root.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Output directory.")
    parser.add_argument("--device", default="cuda:0", help="Inference device.")
    parser.add_argument("--batch-size", type=int, default=4, help="Detector batch size.")
    parser.add_argument("--limit-images", type=int, default=1, help="Image limit for smoke validation.")
    parser.add_argument(
        "--instance-score-thr",
        type=float,
        default=0.5,
        help="Candidate detector score threshold applied after GT-det matching.",
    )
    parser.add_argument(
        "--max-instances",
        type=int,
        default=50,
        help="Maximum matched detections analyzed per image after score filtering.",
    )
    parser.add_argument("--grid-rows", type=int, default=2, help="Region grid rows.")
    parser.add_argument("--grid-cols", type=int, default=2, help="Region grid cols.")
    parser.add_argument("--context-expand", type=float, default=1.2, help="OBB context expansion ratio.")
    parser.add_argument("--screening-samples", type=int, default=4, help="Quick screening sample count.")
    parser.add_argument("--screening-drop-thr", type=float, default=0.02, help="Quick screening threshold.")
    parser.add_argument("--base-samples", nargs="+", type=int, default=[8, 16], help="Adaptive Sobol base samples.")
    parser.add_argument("--stable-topk", type=int, default=2, help="Stability top-k.")
    parser.add_argument("--stable-overlap-thr", type=float, default=1.0, help="Stability overlap threshold.")
    parser.add_argument("--match-riou-thr", type=float, default=0.1, help="Match rIoU threshold.")
    parser.add_argument(
        "--second-order",
        action="store_true",
        help="Enable second-order Sobol interactions. Default is off for smoke validation.",
    )
    parser.add_argument(
        "--use-context-ring",
        action="store_true",
        help="Enable outer context-ring regions. Default is off for smoke validation.",
    )
    parser.add_argument(
        "--disable-screening",
        action="store_true",
        help="Disable quick screening so all selected matched detections enter Sobol analysis.",
    )
    return parser.parse_args()


def build_config(args: argparse.Namespace) -> dict[str, object]:
    return {
        "model_cfg": str(args.config),
        "checkpoint": str(args.checkpoint),
        "image_dir": "",
        "out_dir": str(args.out_dir),
        "protocol": "gt_matched",
        "manifest_path": str(args.manifest),
        "limit_images": int(args.limit_images) if args.limit_images is not None else None,
        "dataset_name": "DOTAv1.5",
        "class_names": tuple(DOTA_V15_CLASS_NAMES),
        "extra_python_paths": [str(args.repo_root)],
        "device": args.device,
        "batch_size": int(args.batch_size),
        "instance_score_thr": float(args.instance_score_thr),
        "max_instances_per_image": int(args.max_instances),
        "region_grid": (int(args.grid_rows), int(args.grid_cols)),
        "context_expand": float(args.context_expand),
        "use_context_ring": bool(args.use_context_ring),
        "enable_screening": not bool(args.disable_screening),
        "perturb_type": "blur",
        "max_blur_sigma": 2.0,
        "screening_samples": int(args.screening_samples),
        "screening_drop_thr": float(args.screening_drop_thr),
        "sobol_base_samples": [int(value) for value in args.base_samples],
        "stable_topk": int(args.stable_topk),
        "stable_overlap_thr": float(args.stable_overlap_thr),
        "calc_second_order": bool(args.second_order),
        "response_type": "score_drop",
        "match_riou_thr": float(args.match_riou_thr),
    }


def main() -> int:
    args = parse_args()
    if not args.manifest.exists():
        raise FileNotFoundError(f"Manifest path does not exist: {args.manifest}")
    if not args.config.exists():
        raise FileNotFoundError(f"Config path does not exist: {args.config}")
    if not args.checkpoint.exists():
        raise FileNotFoundError(f"Checkpoint path does not exist: {args.checkpoint}")

    summary = run(build_config(args))
    runtime = summary["runtime"]
    first_image = summary["images"][0] if summary["images"] else {}

    print("=== Runtime Summary ===")
    print(json.dumps(runtime, ensure_ascii=False, indent=2))
    if runtime.get("timing"):
        print("=== Runtime Timing ===")
        print(json.dumps(runtime["timing"], ensure_ascii=False, indent=2))
    print("=== First Image Summary ===")
    print(json.dumps(first_image, ensure_ascii=False, indent=2))
    if first_image.get("timing"):
        print("=== First Image Timing ===")
        print(json.dumps(first_image["timing"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
