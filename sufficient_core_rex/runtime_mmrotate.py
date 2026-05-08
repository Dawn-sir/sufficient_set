from __future__ import annotations

import argparse
import copy
import contextlib
import json
import math
import os
import time
from pathlib import Path
from typing import Any

import numpy as np

from .config.suff_config import SufficientConfig
from .core.target import Target
from .core.types import DetectionRecord, PreprocessResult, SpatialTransform
from .pipeline_core import run_single_target
from .viz.export import export_artifacts
from .viz.overlay import overlay_mask


DEFAULT_CONFIG = Path(r"../../mmrotate-v1.0.0rc1/configs/rotated_rtmdet/rotated_rtmdet_s_rotate_dataset_ship.py")
DEFAULT_CHECKPOINT = Path(r"../../mmrotate-v1.0.0rc1/checkpoints/epoch_36_ship.pth")
DEFAULT_DATASET_ROOT = Path(r"../../dataset/val")
DEFAULT_OUTPUT_ROOT = Path(r"ModelEvaluation/outputs/sufficient_region_single_image_demo")


def add_single_image_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="mmrotate config file.")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT, help="Model checkpoint file.")
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=DEFAULT_DATASET_ROOT,
        help="DOTA val root with images/ and labelTxt/.",
    )
    parser.add_argument(
        "--image",
        type=Path,
        default=None,
        help="Optional explicit image path. If omitted, the first labeled image is used.",
    )
    parser.add_argument("--device", default="cpu", help="Inference device, e.g. cpu or cuda:0.")
    parser.add_argument(
        "--allow-cuda",
        action="store_true",
        help="Explicitly allow CUDA execution. Disabled by default for safety.",
    )
    parser.add_argument(
        "--detect-only",
        action="store_true",
        help="Only run official single-image detection and visualization, skipping the sufficient-region pipeline.",
    )
    parser.add_argument("--palette", default="dota", help="Visualizer palette.")
    parser.add_argument(
        "--score-thr",
        type=float,
        default=0.3,
        help="Detection score threshold for choosing the target.",
    )
    parser.add_argument(
        "--target-index",
        type=int,
        default=0,
        help="Index within detections sorted by descending score after score filtering.",
    )
    parser.add_argument("--tau-iou", type=float, default=0.5, help="through/fail IoU threshold.")
    parser.add_argument("--tau-conf", type=float, default=0.3, help="through/fail confidence threshold.")
    parser.add_argument("--tau-center", type=float, default=None, help="Optional center-distance gate.")
    parser.add_argument("--margin-ratio", type=float, default=0.25, help="Target-local window expansion ratio.")
    parser.add_argument("--responsibility-threshold", type=float, default=0.2, help="Refinement threshold.")
    parser.add_argument("--max-depth", type=int, default=1, help="Maximum coarse-to-fine refinement depth.")
    parser.add_argument("--min-block-size", type=int, default=4, help="Stop refining blocks smaller than this size.")
    parser.add_argument("--max-combinations", type=int, default=256, help="Safety cap on block combinations per level.")
    parser.add_argument(
        "--combination-chunk-size",
        type=int,
        default=32,
        help="How many combinations to materialize into RAM at once before sending them through the detector.",
    )
    parser.add_argument(
        "--mutant-chunk-size",
        type=int,
        default=1,
        help="How many masked mutants to run per detector call. Default 1 is the safest setting.",
    )
    parser.add_argument("--auto-batch", action=argparse.BooleanOptionalAction, default=True, help="Retry with smaller mutant batches after CUDA OOM.")
    parser.add_argument("--cpu-mutants", action="store_true", help="Force the legacy NumPy/CPU mutant construction path.")
    parser.add_argument("--baseline-value", type=float, default=0.0, help="Baseline fill value for masked tensor regions.")
    parser.add_argument(
        "--output-root",
        type=Path,
        default=DEFAULT_OUTPUT_ROOT,
        help="Directory to store demo outputs.",
    )


def _valid_dota_lines(label_path: Path) -> list[str]:
    valid_lines: list[str] = []
    for raw_line in label_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("imagesource") or line.startswith("gsd"):
            continue
        if len(line.split()) >= 9:
            valid_lines.append(line)
    return valid_lines


def _find_image_for_stem(images_dir: Path, stem: str) -> Path | None:
    for suffix in (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"):
        candidate = images_dir / f"{stem}{suffix}"
        if candidate.exists():
            return candidate
    return None


def find_first_labeled_image(dataset_root: Path) -> Path:
    images_dir = dataset_root / "images"
    labels_dir = dataset_root / "labelTxt"
    for label_path in sorted(labels_dir.glob("*.txt")):
        if _valid_dota_lines(label_path):
            image_path = _find_image_for_stem(images_dir, label_path.stem)
            if image_path is not None:
                return image_path
    raise FileNotFoundError(f"No labeled image found under {dataset_root}")


def read_image_rgb(image_path: Path) -> np.ndarray:
    try:
        from PIL import Image
    except ImportError:
        import mmcv

        image = mmcv.imread(str(image_path))
        return mmcv.imconvert(image, "bgr", "rgb")
    return np.asarray(Image.open(image_path).convert("RGB"))


def save_rgb(image: np.ndarray, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        from PIL import Image
    except ImportError:
        import mmcv

        mmcv.imwrite(mmcv.imconvert(image, "rgb", "bgr"), str(output_path))
        return
    Image.fromarray(image).save(output_path)


# def _rbox_to_corners(rbox: tuple[float, float, float, float, float]) -> np.ndarray:
#     cx, cy, w, h, angle = rbox
#     theta = math.radians(angle)
#     rot = np.array([[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]], dtype=float)
#     offsets = np.array(
#         [
#             [-w / 2.0, -h / 2.0],
#             [w / 2.0, -h / 2.0],
#             [w / 2.0, h / 2.0],
#             [-w / 2.0, h / 2.0],
#         ],
#         dtype=float,
#     )
#     corners = offsets @ rot.T
#     corners[:, 0] += cx
#     corners[:, 1] += cy
#     return corners

def _rbox_to_corners(rbox: tuple[float, float, float, float, float]) -> np.ndarray:
    cx, cy, w, h, angle = rbox
    
    # 【核心修复】：MMRotate 1.x 模型的角度输出默认已经是弧度（radians）
    # 直接赋值给 theta 即可，千万不要再套一层 math.radians()
    theta = angle 
    
    rot = np.array([[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]], dtype=float)
    offsets = np.array(
        [
            [-w / 2.0, -h / 2.0],
            [w / 2.0, -h / 2.0],
            [w / 2.0, h / 2.0],
            [-w / 2.0, h / 2.0],
        ],
        dtype=float,
    )
    corners = offsets @ rot.T
    corners[:, 0] += cx
    corners[:, 1] += cy
    return corners


def draw_rbox(
    image: np.ndarray,
    rbox: tuple[float, float, float, float, float],
    color: tuple[int, int, int],
    thickness: int = 2,
) -> np.ndarray:
    output = np.asarray(image).copy()
    corners = np.round(_rbox_to_corners(rbox)).astype(np.int32)
    try:
        import cv2
    except ImportError:
        from PIL import Image, ImageDraw

        pil_image = Image.fromarray(output)
        draw = ImageDraw.Draw(pil_image)
        polygon = [(int(pt[0]), int(pt[1])) for pt in corners]
        draw.line(polygon + [polygon[0]], fill=tuple(int(v) for v in color), width=thickness)
        return np.asarray(pil_image)

    output_bgr = output[:, :, ::-1].copy()
    cv2.polylines(
        output_bgr,
        [corners.reshape((-1, 1, 2))],
        isClosed=True,
        color=(int(color[2]), int(color[1]), int(color[0])),
        thickness=thickness,
    )
    return output_bgr[:, :, ::-1]


def build_resp_overlay(image: np.ndarray, resp_map: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    image_float = np.asarray(image, dtype=float)
    normalized = np.asarray(resp_map, dtype=float)
    if normalized.size == 0 or float(normalized.max()) <= 0:
        return np.clip(image_float, 0, 255).astype(np.uint8)
    normalized = normalized / normalized.max()
    heat = np.zeros_like(image_float)
    heat[..., 0] = normalized * 255.0
    heat[..., 1] = normalized * 96.0
    blended = (1.0 - alpha) * image_float + alpha * heat
    return np.clip(blended, 0, 255).astype(np.uint8)


def _to_numpy(value: Any) -> np.ndarray:
    if hasattr(value, "tensor"):
        value = value.tensor
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        return value.numpy()
    return np.asarray(value)


def _get_field(container: Any, name: str) -> Any:
    if hasattr(container, name):
        return getattr(container, name)
    return container[name]


def _is_torch_tensor(value: Any) -> bool:
    return value.__class__.__module__.startswith("torch") and hasattr(value, "to")


def parse_detection_records_from_sample(data_sample: Any) -> list[DetectionRecord]:
    pred_instances = _get_field(data_sample, "pred_instances")
    bboxes = _to_numpy(_get_field(pred_instances, "bboxes"))
    scores = _to_numpy(_get_field(pred_instances, "scores"))
    labels = _to_numpy(_get_field(pred_instances, "labels"))
    records: list[DetectionRecord] = []
    for idx in range(len(scores)):
        rbox = tuple(float(v) for v in bboxes[idx][:5])
        records.append(
            DetectionRecord(
                class_id=int(labels[idx]),
                rbox=rbox,
                conf=float(scores[idx]),
            )
        )
    return records


class MMRotateSingleImagePreprocessor:
    """Build the exact detector input tensor for one image and remember its metadata."""

    def __init__(self, model: Any, image_path: Path, *, force_numpy: bool = False) -> None:
        self.model = model
        self.image_path = image_path
        self.force_numpy = force_numpy
        self.base_data_sample: Any | None = None
        self._pipeline = None

    def _ensure_pipeline(self) -> None:
        if self._pipeline is not None:
            return
        from mmengine.dataset import Compose
        from mmdet.utils import get_test_pipeline_cfg

        self._pipeline = Compose(get_test_pipeline_cfg(self.model.cfg))

    def preprocess(self, image: np.ndarray) -> PreprocessResult:
        del image
        self._ensure_pipeline()
        from mmengine.dataset import pseudo_collate

        sample = self._pipeline(dict(img_path=str(self.image_path), img_id=0))
        processed = self.model.data_preprocessor(pseudo_collate([sample]), False)
        inputs = processed["inputs"]
        input_tensor = inputs[0] if not isinstance(inputs, list) else inputs[0]
        data_sample = processed["data_samples"][0]
        self.base_data_sample = data_sample

        meta = data_sample.metainfo
        ori_shape = tuple(int(v) for v in meta["ori_shape"][:2])
        img_shape = tuple(int(v) for v in meta["img_shape"][:2])
        scale_factor = meta.get("scale_factor")
        if scale_factor is None:
            scale_x = img_shape[1] / max(1, ori_shape[1])
            scale_y = img_shape[0] / max(1, ori_shape[0])
        else:
            scale_array = np.asarray(scale_factor, dtype=float).reshape(-1)
            if len(scale_array) >= 2:
                scale_x = float(scale_array[0])
                scale_y = float(scale_array[1])
            else:
                scale_x = float(scale_array[0])
                scale_y = float(scale_array[0])

        tensor = input_tensor.detach()
        if self.force_numpy:
            tensor = tensor.cpu().numpy()

        return PreprocessResult(
            tensor=tensor,
            original_shape=ori_shape,
            transform=SpatialTransform(scale_x=scale_x, scale_y=scale_y),
        )

    # def clone_data_sample(self) -> Any:
    #     if self.base_data_sample is None:
    #         raise RuntimeError("Preprocessor must run before detector inference.")
    #     return copy.deepcopy(self.base_data_sample)
    def clone_data_sample(self) -> Any:
        if self.base_data_sample is None:
            raise RuntimeError("Preprocessor must run before detector inference.")
        # 不要深拷贝！直接创建一个新的空样本，只继承图像大小等关键元数据
        new_sample = self.base_data_sample.__class__()
        new_sample.set_metainfo(self.base_data_sample.metainfo)
        return new_sample


class MMRotateTensorBatchRunner:
    """Run the current pipeline's masked tensors through a real mmrotate model."""

    def __init__(
        self,
        model: Any,
        preprocessor: MMRotateSingleImagePreprocessor,
        chunk_size: int = 1,
        *,
        auto_batch: bool = True,
        min_chunk_size: int = 1,
        enable_amp: bool = False,
    ) -> None:
        self.model = model
        self.preprocessor = preprocessor
        self.chunk_size = max(1, int(chunk_size))
        self.auto_batch = bool(auto_batch)
        self.min_chunk_size = max(1, int(min_chunk_size))
        self.enable_amp = bool(enable_amp)
        self.stats: dict[str, float | int | str] = {
            "forward_calls": 0,
            "forward_items": 0,
            "forward_time_sec": 0.0,
            "oom_retries": 0,
            "effective_chunk_size": self.chunk_size,
            "tensor_backend": "numpy",
        }

    def run_batch(self, mutant_batch) -> dict[str, list[DetectionRecord]]:
        if not mutant_batch.records:
            return {}
        if self.preprocessor.base_data_sample is None:
            raise RuntimeError("Preprocessor must run before detector inference.")

        import torch

        device = next(self.model.parameters()).device
        result: dict[str, list[DetectionRecord]] = {}
        chunk_size = self.chunk_size
        start = 0
        total = len(mutant_batch.records)
        self.stats["tensor_backend"] = self._tensor_backend(mutant_batch.tensor_batch)

        while start < total:
            end = min(start + chunk_size, total)
            try:
                chunk_result = self._run_chunk(mutant_batch, start, end, device, torch)
            except torch.cuda.OutOfMemoryError:
                if not self.auto_batch or chunk_size <= self.min_chunk_size:
                    raise
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                chunk_size = max(self.min_chunk_size, chunk_size // 2)
                self.stats["oom_retries"] = int(self.stats["oom_retries"]) + 1
                self.stats["effective_chunk_size"] = chunk_size
                continue
            result.update(chunk_result)
            start = end

        return result

    def _run_chunk(self, mutant_batch: Any, start: int, end: int, device: Any, torch: Any) -> dict[str, list[DetectionRecord]]:
        chunk_records = mutant_batch.records[start:end]
        chunk_payload = mutant_batch.tensor_batch[start:end]
        if _is_torch_tensor(chunk_payload):
            chunk_tensor = chunk_payload.to(
                device=device,
                dtype=torch.float32,
                non_blocking=device.type == "cuda",
            )
        else:
            chunk_array = np.ascontiguousarray(chunk_payload)
            chunk_tensor = torch.from_numpy(chunk_array).to(
                device=device,
                dtype=torch.float32,
                non_blocking=device.type == "cuda",
            )
        data_samples = [self.preprocessor.clone_data_sample() for _ in range(chunk_tensor.shape[0])]

        autocast_context = (
            torch.autocast(device_type="cuda", enabled=True)
            if self.enable_amp and device.type == "cuda"
            else contextlib.nullcontext()
        )
        forward_start = time.perf_counter()
        with torch.inference_mode(), autocast_context:
            outputs = self.model._run_forward(
                {"inputs": chunk_tensor, "data_samples": data_samples},
                mode="predict",
            )
        self.stats["forward_calls"] = int(self.stats["forward_calls"]) + 1
        self.stats["forward_items"] = int(self.stats["forward_items"]) + len(chunk_records)
        self.stats["forward_time_sec"] = float(self.stats["forward_time_sec"]) + (time.perf_counter() - forward_start)
        self.stats["effective_chunk_size"] = max(int(self.stats["effective_chunk_size"]), len(chunk_records))

        return {
            record.mutant_id: parse_detection_records_from_sample(output)
            for record, output in zip(chunk_records, outputs)
        }

    def _tensor_backend(self, value: Any) -> str:
        if _is_torch_tensor(value):
            return "torch_cuda" if value.device.type == "cuda" else "torch_cpu"
        return "numpy"


def build_model_and_visualizer(
    config_path: Path,
    checkpoint_path: Path,
    device: str,
    palette: str,
) -> tuple[Any, Any]:
    from mmdet.apis import init_detector
    from mmrotate.registry import VISUALIZERS
    from mmrotate.utils import register_all_modules

    register_all_modules()
    model = init_detector(str(config_path), str(checkpoint_path), device=device, palette=palette)
    visualizer = VISUALIZERS.build(model.cfg.visualizer)
    visualizer.dataset_meta = model.dataset_meta
    return model, visualizer


def run_initial_detection(model: Any, image_path: Path) -> Any:
    from mmdet.apis import inference_detector

    return inference_detector(model, str(image_path))


def select_target_from_result(
    result: Any,
    image_id: str,
    score_thr: float,
    target_index: int,
) -> Target:
    pred_instances = _get_field(result, "pred_instances")
    bboxes = _to_numpy(_get_field(pred_instances, "bboxes"))
    scores = _to_numpy(_get_field(pred_instances, "scores"))
    labels = _to_numpy(_get_field(pred_instances, "labels"))

    keep = np.where(scores >= score_thr)[0]
    if len(keep) == 0:
        raise RuntimeError(f"No detections found above score threshold {score_thr:.3f}")

    sorted_keep = keep[np.argsort(scores[keep])[::-1]]
    if target_index < 0 or target_index >= len(sorted_keep):
        raise IndexError(f"target_index {target_index} is out of range for {len(sorted_keep)} filtered detections")

    chosen_idx = int(sorted_keep[target_index])
    chosen_rbox = tuple(float(v) for v in bboxes[chosen_idx][:5])
    return Target(
        target_id=f"{image_id}:pred:{chosen_idx}",
        image_id=image_id,
        class_id=int(labels[chosen_idx]),
        rbox=chosen_rbox,
        conf=float(scores[chosen_idx]),
    )


def visualize_prediction(visualizer: Any, image_path: Path, result: Any, output_path: Path, score_thr: float) -> None:
    import mmcv

    image = mmcv.imread(str(image_path))
    image = mmcv.imconvert(image, "bgr", "rgb")
    visualizer.add_datasample(
        "prediction",
        image,
        data_sample=result,
        draw_gt=False,
        show=False,
        wait_time=0,
        out_file=str(output_path),
        pred_score_thr=score_thr,
    )


def write_demo_summary(
    output_dir: Path,
    image_path: Path,
    target: Target,
    target_label: str,
    timing: dict[str, float],
    artifacts: Any,
) -> None:
    summary = {
        "image_path": str(image_path),
        "target_id": target.target_id,
        "target_class_id": target.class_id,
        "target_class_name": target_label,
        "target_conf": target.conf,
        "target_rbox": list(target.rbox),
        "mutant_count": len(artifacts.mutant_records),
        "final_block_count": len(artifacts.final_blocks),
        "sufficient_block_count": len(artifacts.sufficient_set.sufficient_blocks),
        "sufficient_area_ratio": artifacts.sufficient_set.area_ratio,
        "through_after_rebuild": artifacts.sufficient_set.through_after_rebuild,
        "timing_sec": timing,
        "runtime_stats": getattr(artifacts, "runtime_stats", {}),
    }
    with (output_dir / "sufficient_demo_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)


def validate_runtime_args(args: argparse.Namespace) -> None:
    if str(args.device).lower().startswith("cuda") and not args.allow_cuda:
        raise RuntimeError(
            "CUDA execution is disabled by default for safety. "
            "If you have already verified stable GPU inference with the official "
            "mmrotate demo on this machine, rerun with --allow-cuda."
        )


def run_single_image_command(args: argparse.Namespace) -> None:
    validate_runtime_args(args)
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    image_path = args.image if args.image is not None else find_first_labeled_image(args.dataset_root)
    image_path = image_path.resolve()
    image_rgb = read_image_rgb(image_path)
    output_dir = args.output_root / image_path.stem
    output_dir.mkdir(parents=True, exist_ok=True)

    init_start = time.perf_counter()
    model, visualizer = build_model_and_visualizer(args.config, args.checkpoint, args.device, args.palette)
    init_time = time.perf_counter() - init_start

    detect_start = time.perf_counter()
    result = run_initial_detection(model, image_path)
    detection_time = time.perf_counter() - detect_start

    target = select_target_from_result(
        result,
        image_id=image_path.stem,
        score_thr=args.score_thr,
        target_index=args.target_index,
    )
    classes = tuple(model.dataset_meta.get("classes", ()))
    target_label = classes[target.class_id] if target.class_id < len(classes) else str(target.class_id)

    visualize_prediction(visualizer, image_path, result, output_dir / "sufficient_prediction.jpg", args.score_thr)
    target_overlay = draw_rbox(image_rgb, target.rbox, color=(0, 255, 0), thickness=2)
    save_rgb(target_overlay, output_dir / "sufficient_target_overlay.png")

    if args.detect_only:
        timing = {
            "model_init": init_time,
            "initial_detection": detection_time,
            "sufficient_pipeline": 0.0,
            "total": init_time + detection_time,
        }
        detect_only_summary = {
            "mode": "detect_only",
            "image_path": str(image_path),
            "target_id": target.target_id,
            "target_class_id": target.class_id,
            "target_class_name": target_label,
            "target_conf": target.conf,
            "target_rbox": list(target.rbox),
            "timing_sec": timing,
        }
        with (output_dir / "sufficient_demo_summary.json").open("w", encoding="utf-8") as handle:
            json.dump(detect_only_summary, handle, ensure_ascii=False, indent=2)
        print(f"image: {image_path}")
        print(f"target: class={target_label} score={target.conf:.4f} rbox={target.rbox}")
        print(f"timing_sec: {json.dumps(timing, ensure_ascii=False)}")
        print(f"outputs: {output_dir}")
        return

    preprocessor = MMRotateSingleImagePreprocessor(model, image_path, force_numpy=args.cpu_mutants)
    detector_runner = MMRotateTensorBatchRunner(
        model,
        preprocessor,
        chunk_size=args.mutant_chunk_size,
        auto_batch=args.auto_batch,
    )
    config = SufficientConfig(
        tau_iou=args.tau_iou,
        tau_conf=args.tau_conf,
        tau_center=args.tau_center,
        margin_ratio=args.margin_ratio,
        baseline_value=args.baseline_value,
        responsibility_threshold=args.responsibility_threshold,
        max_depth=args.max_depth,
        min_block_size=args.min_block_size,
        max_combinations=args.max_combinations,
        combination_chunk_size=args.combination_chunk_size,
    )

    pipeline_start = time.perf_counter()
    artifacts = run_single_target(
        image=image_rgb,
        target=target,
        detector_runner=detector_runner,
        config=config,
        preprocessor=preprocessor,
    )
    pipeline_time = time.perf_counter() - pipeline_start

    export_artifacts(artifacts, output_dir, prefix="sufficient")
    sufficient_overlay = draw_rbox(
        overlay_mask(image_rgb, artifacts.sufficient_set.sufficient_mask, alpha=0.45),
        target.rbox,
        color=(0, 255, 0),
        thickness=2,
    )
    resp_overlay = draw_rbox(
        build_resp_overlay(image_rgb, artifacts.responsibility_map.values, alpha=0.45),
        target.rbox,
        color=(0, 255, 0),
        thickness=2,
    )

    save_rgb(target_overlay, output_dir / "sufficient_target_overlay.png")
    save_rgb(sufficient_overlay, output_dir / "sufficient_overlay.png")
    save_rgb(resp_overlay, output_dir / "sufficient_resp_overlay.png")

    timing = {
        "model_init": init_time,
        "initial_detection": detection_time,
        "sufficient_pipeline": pipeline_time,
        "total": init_time + detection_time + pipeline_time,
    }
    write_demo_summary(output_dir, image_path, target, target_label, timing, artifacts)

    print(f"image: {image_path}")
    print(f"target: class={target_label} score={target.conf:.4f} rbox={target.rbox}")
    print(f"mutants: {len(artifacts.mutant_records)}")
    print(f"sufficient area ratio: {artifacts.sufficient_set.area_ratio:.4f}")
    print(f"timing_sec: {json.dumps(timing, ensure_ascii=False)}")
    print(f"outputs: {output_dir}")
