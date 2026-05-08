from __future__ import annotations

import argparse
from pathlib import Path
import json
import time
from typing import Iterable

import numpy as np
import sys
from pathlib import Path
# 自动把项目根目录加入Python搜索路径
sys.path.insert(0, str(Path(__file__).parent.parent))

from sufficient_core_rex.runtime_mmrotate import (
    build_model_and_visualizer,
    run_initial_detection,
    select_target_from_result,
    visualize_prediction,
    draw_rbox,
    save_rgb,
    MMRotateSingleImagePreprocessor,
    MMRotateTensorBatchRunner,
    overlay_mask,
    export_artifacts,
)
from sufficient_core_rex.config.suff_config import SufficientConfig
from sufficient_core_rex.pipeline_core import run_single_target
from sufficient_core_rex.runtime_mmrotate import build_resp_overlay
from sufficient_core_rex.mutants import MutantBuilder


COMMON_SUFFIXES = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")


def find_image_for_stem(images_dir: Path, stem: str) -> Path | None:
    for s in COMMON_SUFFIXES:
        candidate = images_dir / f"{stem}{s}"
        if candidate.exists():
            return candidate
    return None


def iter_labeled_images(dataset_root: Path) -> Iterable[Path]:
    labels_dir = dataset_root / "labelTxt"
    images_dir = dataset_root / "images"
    for label_path in sorted(labels_dir.glob("*.txt")):
        stem = label_path.stem
        img = find_image_for_stem(images_dir, stem)
        if img is not None:
            yield img


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run sufficient-region analysis over a dataset.")
    parser.add_argument("--config", type=Path, required=True, help="mmrotate config file.")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Model checkpoint file.")
    parser.add_argument("--dataset-root", type=Path, required=True, help="DOTA val root with images/ and labelTxt/.")
    parser.add_argument("--device", default="cpu", help="Inference device, e.g. cpu or cuda:0.")
    parser.add_argument("--allow-cuda", action="store_true", help="Allow CUDA execution.")
    parser.add_argument("--score-thr", type=float, default=0.3, help="Detection score threshold for choosing the target.")
    parser.add_argument("--target-index", type=int, default=0, help="Index within detections sorted by descending score.")
    parser.add_argument("--output-root", type=Path, required=True, help="Directory to store dataset outputs.")
    parser.add_argument("--detect-only", action="store_true", help="Only run detection and save visuals, skip sufficient pipeline.")
    parser.add_argument("--max-depth", type=int, default=2, help="Sufficient max_depth (overrides config).")
    parser.add_argument("--min-block-size", type=int, default=4, help="Sufficient min_block_size (overrides config).")
    parser.add_argument("--max-combinations", type=int, default=256, help="Sufficient max_combinations (overrides config).")
    parser.add_argument("--batch-size", type=int, default=32, help="Mutant forward batch size.")
    parser.add_argument("--auto-batch", action=argparse.BooleanOptionalAction, default=True, help="Retry with smaller mutant batches after CUDA OOM.")
    parser.add_argument("--cpu-mutants", action="store_true", help="Force legacy NumPy/CPU mutant construction for debugging.")
    parser.add_argument("--skip-existing", action="store_true", help="Skip images that already have outputs in output-root.")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of images to process (for smoke runs).")
    parser.add_argument("--tau-iou", type=float, default=0.5, help="through/fail IoU threshold.")
    parser.add_argument("--tau-conf", type=float, default=0.3, help="through/fail confidence threshold.")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if str(args.device).lower().startswith("cuda") and not args.allow_cuda:
        raise RuntimeError("CUDA disabled by default. Rerun with --allow-cuda to enable GPU.")

    model, visualizer = build_model_and_visualizer(args.config, args.checkpoint, args.device, palette="dota")

    images = list(iter_labeled_images(args.dataset_root))
    if args.limit is not None:
        images = images[: args.limit]

    total_start = time.perf_counter()
    for idx, image_path in enumerate(images, start=1):
        image_path = image_path.resolve()
        out_dir = args.output_root / image_path.stem
        if args.skip_existing and (out_dir / "sufficient_demo_summary.json").exists():
            print(f"[{idx}/{len(images)}] Skipping existing: {image_path}")
            continue

        print(f"[{idx}/{len(images)}] Processing: {image_path}")
        img_start = time.perf_counter()
        result = run_initial_detection(model, image_path)
        detection_time = time.perf_counter() - img_start

        try:
            target = select_target_from_result(result, image_id=image_path.stem, score_thr=args.score_thr, target_index=args.target_index)
        except Exception as exc:
            print(f"  Skipping {image_path.stem}: failed to select target: {exc}")
            continue

        out_dir.mkdir(parents=True, exist_ok=True)
        visualize_prediction(visualizer, image_path, result, out_dir / "sufficient_prediction.jpg", args.score_thr)
        # draw and save target overlay
        from sufficient_core_rex.runtime_mmrotate import read_image_rgb

        image_rgb = read_image_rgb(image_path)
        target_overlay = draw_rbox(image_rgb, target.rbox, color=(0, 255, 0), thickness=2)
        save_rgb(target_overlay, out_dir / "sufficient_target_overlay.png")

        if args.detect_only:
            timing = {"initial_detection": detection_time}
            detect_only_summary = {
                "mode": "detect_only",
                "image_path": str(image_path),
                "target_id": target.target_id,
                "target_class_id": target.class_id,
                "target_class_name": str(target.class_id),
                "target_conf": target.conf,
                "target_rbox": list(target.rbox),
                "timing_sec": timing,
            }
            with (out_dir / "sufficient_demo_summary.json").open("w", encoding="utf-8") as handle:
                json.dump(detect_only_summary, handle, ensure_ascii=False, indent=2)
            print(f"  detect-only outputs written: {out_dir}")
            continue

        preprocessor = MMRotateSingleImagePreprocessor(model, image_path, force_numpy=args.cpu_mutants)
        batch_size = max(1, int(args.batch_size))
        mutant_builder = MutantBuilder(force_numpy=args.cpu_mutants)
        detector_runner = MMRotateTensorBatchRunner(
            model,
            preprocessor,
            chunk_size=batch_size,
            auto_batch=args.auto_batch,
        )
        config = SufficientConfig(max_depth=args.max_depth, min_block_size=args.min_block_size, max_combinations=args.max_combinations, tau_iou=args.tau_iou, tau_conf=args.tau_conf, combination_chunk_size=batch_size)

        pipeline_start = time.perf_counter()
        artifacts = run_single_target(image=image_rgb, target=target, detector_runner=detector_runner, config=config, preprocessor=preprocessor, mutant_builder=mutant_builder)
        pipeline_time = time.perf_counter() - pipeline_start

        export_artifacts(artifacts, out_dir, prefix="sufficient")

        sufficient_overlay = draw_rbox(overlay_mask(image_rgb, artifacts.sufficient_set.sufficient_mask, alpha=0.45), target.rbox, color=(0, 255, 0), thickness=2)
        save_rgb(sufficient_overlay, out_dir / "sufficient_overlay.png")

        resp_overlay = draw_rbox(
            build_resp_overlay(image_rgb, artifacts.responsibility_map.values, alpha=0.45),
            target.rbox,
            color=(0, 255, 0),
            thickness=2,
        )
        # responsibility overlay saved already via export? still save a visual
        save_rgb(resp_overlay, out_dir / "sufficient_resp_overlay.png")

        timing = {"initial_detection": detection_time, "sufficient_pipeline": pipeline_time}
        summary = {
            "image_path": str(image_path),
            "target_id": target.target_id,
            "target_class_id": target.class_id,
            "target_conf": target.conf,
            "mutant_count": len(artifacts.mutant_records),
            "sufficient_area_ratio": artifacts.sufficient_set.area_ratio,
            "through_after_rebuild": bool(artifacts.sufficient_set.through_after_rebuild),
            "timing_sec": timing,
            "runtime_stats": artifacts.runtime_stats,
        }
        with (out_dir / "sufficient_demo_summary.json").open("w", encoding="utf-8") as handle:
            json.dump(summary, handle, ensure_ascii=False, indent=2)

        print(f"  done: mutants={len(artifacts.mutant_records)} area_ratio={artifacts.sufficient_set.area_ratio:.4f} outputs={out_dir}")

        # 追加写入全局日志文件，方便后续跑脚本统一分析
        global_log_path = args.output_root / "dataset_eval_log.jsonl"
        with global_log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(summary, ensure_ascii=False) + "\n")

    # ==========================================
    # 数据集级聚合统计 (Dataset Aggregation)
    # ==========================================
    global_log_path = args.output_root / "dataset_eval_log.jsonl"
    if global_log_path.exists():
        total_evaluated = 0
        success_count = 0
        area_ratios = []
        pipeline_times = []

        # 读取全量日志以进行聚合（兼容了 --skip-existing 的情况）
        with open(global_log_path, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                record = json.loads(line)
                total_evaluated += 1
                
                # 记录耗时
                timing = record.get("timing_sec", {})
                pipeline_times.append(timing.get("sufficient_pipeline", 0.0))
                
                # 统计成功率和充分面积占比
                if record.get("through_after_rebuild", False):
                    success_count += 1
                    area_ratios.append(record.get("sufficient_area_ratio", 0.0))

        # 计算宏观指标
        success_rate = (success_count / total_evaluated) * 100 if total_evaluated > 0 else 0.0
        mean_area_ratio = float(np.mean(area_ratios)) if area_ratios else 0.0
        mean_time = float(np.mean(pipeline_times)) if pipeline_times else 0.0

        stats_summary = {
            "total_evaluated": total_evaluated,
            "success_count": success_count,
            "success_rate_percent": success_rate,
            "mean_sufficient_area_ratio_on_success": mean_area_ratio,
            "mean_pipeline_time_sec": mean_time
        }

        # 将宏观统计报告保存为单独的 JSON 文件
        stats_path = args.output_root / "dataset_summary_stats.json"
        with open(stats_path, "w", encoding="utf-8") as f:
            json.dump(stats_summary, f, ensure_ascii=False, indent=2)

        # 在终端打印数据看板
        print("\n" + "="*50)
        print(" 📊 DATASET EVALUATION REPORT (充分性宏观指标)")
        print("="*50)
        print(f"总计评估目标 (Total Targets): {total_evaluated}")
        print(f"成功解释数量 (Success Count): {success_count}")
        print(f"解释成功率   (Success Rate) : {success_rate:.2f}%")
        print(f"平均充分面积 (Mean Area Ratio): {mean_area_ratio:.4f} (仅统计成功目标)")
        print(f"平均单图耗时 (Mean Time/Img)  : {mean_time:.2f} s")
        print("="*50 + "\n")
        
    total_time = time.perf_counter() - total_start
    print(f"Finished {len(images)} images in {total_time:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
