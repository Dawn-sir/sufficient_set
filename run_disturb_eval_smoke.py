from __future__ import annotations

import argparse
import json
from pathlib import Path

from main_disturb_eval import run


DEFAULT_CFG = r"../mmrotate-v1.0.0rc1/configs/rotated_rtmdet/rotated_rtmdet_s_rotate_dataset_ship.py"
DEFAULT_CHECKPOINT = r"../mmrotate-v1.0.0rc1/checkpoints/epoch_36_ship.pth"
DEFAULT_REPO_ROOT = r"../mmrotate-v1.0.0rc1"
DEFAULT_IMAGE = r"../dataset/val/images/1_6.jpg"
DEFAULT_OUT_DIR = r"outputs/disturb_eval_smoke"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run one-image ISOBOIR smoke evaluation.")
    parser.add_argument("--image", default=DEFAULT_IMAGE, help="Single input image path.")
    parser.add_argument("--out-dir", default=DEFAULT_OUT_DIR, help="Output directory.")
    parser.add_argument("--device", default="cuda:0", help="Inference device.")
    parser.add_argument("--batch-size", type=int, default=4, help="Detector batch size.")
    parser.add_argument("--max-instances", type=int, default=2, help="Maximum instances per image.")
    parser.add_argument("--score-thr", type=float, default=0.5, help="Candidate instance score threshold.")
    parser.add_argument("--screening-samples", type=int, default=4, help="Quick screening sample count.")
    parser.add_argument("--screening-drop-thr", type=float, default=0.02, help="Quick screening threshold.")
    parser.add_argument("--blur-sigma", type=float, default=2.0, help="Maximum blur sigma.")
    parser.add_argument("--context-expand", type=float, default=1.2, help="OBB context expansion ratio.")
    parser.add_argument("--grid-rows", type=int, default=2, help="Region grid rows.")
    parser.add_argument("--grid-cols", type=int, default=2, help="Region grid cols.")
    parser.add_argument(
        "--det-indices",
        nargs="+",
        type=int,
        default=None,
        help="Only evaluate the specified detector indices from the raw detection list.",
    )
    parser.add_argument("--base-samples", nargs="+", type=int, default=[8, 16], help="Adaptive Sobol base samples.")
    parser.add_argument("--stable-topk", type=int, default=2, help="Stability top-k.")
    parser.add_argument("--stable-overlap-thr", type=float, default=1.0, help="Stability overlap threshold.")
    parser.add_argument("--match-riou-thr", type=float, default=0.1, help="Match rIoU threshold.")
    parser.add_argument(
        "--second-order",
        action="store_true",
        help="Enable second-order Sobol interactions. Default is off for the smoke run.",
    )
    parser.add_argument(
        "--use-context-ring",
        action="store_true",
        help="Enable outer context-ring regions. Default is off for the smoke run.",
    )
    return parser.parse_args()


def build_config(args: argparse.Namespace) -> dict[str, object]:
    return {
        "model_cfg": DEFAULT_CFG,
        "checkpoint": DEFAULT_CHECKPOINT,
        "image_dir": args.image,
        "out_dir": args.out_dir,
        "extra_python_paths": [DEFAULT_REPO_ROOT],
        "device": args.device,
        "batch_size": args.batch_size,
        "instance_score_thr": args.score_thr,
        "max_instances_per_image": args.max_instances,
        "candidate_det_indices": args.det_indices,
        "region_grid": (args.grid_rows, args.grid_cols),
        "context_expand": args.context_expand,
        "use_context_ring": args.use_context_ring,
        "perturb_type": "blur",
        "max_blur_sigma": args.blur_sigma,
        "screening_samples": args.screening_samples,
        "screening_drop_thr": args.screening_drop_thr,
        "sobol_base_samples": args.base_samples,
        "stable_topk": args.stable_topk,
        "stable_overlap_thr": args.stable_overlap_thr,
        "calc_second_order": args.second_order,
        "response_type": "score_drop",
        "match_riou_thr": args.match_riou_thr,
    }


def main() -> int:
    args = parse_args()
    image_path = Path(args.image)
    if not image_path.exists():
        raise FileNotFoundError(f"Image path does not exist: {image_path}")

    summary = run(build_config(args))
    runtime = summary["runtime"]
    first_image = summary["images"][0] if summary["images"] else {}

    print("=== Runtime Summary ===")
    print(json.dumps(runtime, ensure_ascii=False, indent=2))
    if runtime.get("timing"):
        print("=== Runtime Timing ===")
        print(json.dumps(runtime["timing"], ensure_ascii=False, indent=2))
    print("=== Image Summary ===")
    print(json.dumps(first_image, ensure_ascii=False, indent=2))
    if first_image.get("timing"):
        print("=== Image Timing ===")
        print(json.dumps(first_image["timing"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
