from __future__ import annotations

import importlib.util
from copy import deepcopy
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Optional, Tuple

import numpy as np


class DetectorDependencyError(ImportError):
    """Raised when the runtime mmrotate stack is unavailable."""


def _to_numpy(value: Any) -> np.ndarray:
    if isinstance(value, np.ndarray):
        return value
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        return np.asarray(value.numpy())
    return np.asarray(value)


def _extract_field(container: Any, *names: str) -> Any:
    for name in names:
        if isinstance(container, dict) and name in container:
            return container[name]
        if hasattr(container, name):
            return getattr(container, name)
    return None


def _normalize_obb_array(bboxes: Any, scores: Optional[Any] = None) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    bbox_array = _to_numpy(bboxes)
    if bbox_array.size == 0:
        return bbox_array.reshape(0, 5), None if scores is None else _to_numpy(scores).reshape(0)
    if bbox_array.ndim != 2:
        raise ValueError(f"Expected 2D bbox array, got shape {bbox_array.shape}.")
    if bbox_array.shape[1] == 6 and scores is None:
        return bbox_array[:, :5], bbox_array[:, 5]
    if bbox_array.shape[1] != 5:
        raise ValueError(f"Expected 5 OBB columns, got shape {bbox_array.shape}.")
    return bbox_array, None if scores is None else _to_numpy(scores)


def _parse_pred_instances(pred_instances: Any) -> list[dict[str, Any]]:
    labels = _extract_field(pred_instances, "labels")
    scores = _extract_field(pred_instances, "scores")
    bboxes = _extract_field(pred_instances, "bboxes", "rboxes")

    if labels is None or bboxes is None:
        return []

    obb_array, implicit_scores = _normalize_obb_array(bboxes, scores)
    score_array = implicit_scores if scores is None else _to_numpy(scores)
    label_array = _to_numpy(labels)

    if len(label_array) != len(obb_array):
        raise ValueError("pred_instances labels and boxes have different lengths.")
    if score_array is None or len(score_array) != len(obb_array):
        raise ValueError("pred_instances scores and boxes have different lengths.")

    return [
        {
            "label": int(label_array[idx]),
            "score": float(score_array[idx]),
            "obb": obb_array[idx].astype(float, copy=False),
            "extra": {},
        }
        for idx in range(len(obb_array))
    ]


def _parse_classwise_results(raw_result: Sequence[Any]) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    for label, class_result in enumerate(raw_result):
        class_array = _to_numpy(class_result)
        if class_array.size == 0:
            continue
        if class_array.ndim != 2 or class_array.shape[1] < 6:
            raise ValueError(f"Unsupported class-wise detection shape: {class_array.shape}.")
        for row in class_array:
            results.append(
                {
                    "label": int(label),
                    "score": float(row[5]),
                    "obb": np.asarray(row[:5], dtype=float),
                    "extra": {},
                }
            )
    return results


def normalize_detection_result(raw_result: Any) -> list[dict[str, Any]]:
    """Convert different mmrotate output layouts into the project contract."""

    if raw_result is None:
        return []

    pred_instances = _extract_field(raw_result, "pred_instances")
    if pred_instances is not None:
        return _parse_pred_instances(pred_instances)

    if isinstance(raw_result, dict) and {"label", "score", "obb"} <= raw_result.keys():
        normalized = dict(raw_result)
        normalized.setdefault("extra", {})
        normalized["obb"] = np.asarray(normalized["obb"], dtype=float)
        return [normalized]

    if isinstance(raw_result, tuple) and raw_result:
        return normalize_detection_result(raw_result[0])

    if isinstance(raw_result, list):
        if not raw_result:
            return []
        if isinstance(raw_result[0], dict) and {"label", "score", "obb"} <= raw_result[0].keys():
            return [
                {
                    "label": int(item["label"]),
                    "score": float(item["score"]),
                    "obb": np.asarray(item["obb"], dtype=float),
                    "extra": dict(item.get("extra", {})),
                }
                for item in raw_result
            ]
        return _parse_classwise_results(raw_result)

    raise TypeError(f"Unsupported detector result type: {type(raw_result)!r}")


def _build_batch_inference_fn() -> Callable[[Any, Sequence[Any]], Any]:
    try:
        import torch
        from mmcv.ops import RoIPool
        from mmcv.transforms import Compose
        from mmengine.dataset import default_collate
        from mmdet.utils import get_test_pipeline_cfg
    except Exception as exc:  # pragma: no cover - depends on external stack
        raise DetectorDependencyError(f"Failed to import batch inference runtime pieces: {exc}") from exc

    def batch_inference_fn(model: Any, images: Sequence[Any]) -> Any:
        image_list = list(images)
        if not image_list:
            return []

        cfg = model.cfg.copy()
        # get_test_pipeline_cfg can return config nodes backed by model.cfg. Use a
        # deep copy before switching ndarray input to avoid polluting later
        # path-string inference calls.
        test_pipeline_cfg = deepcopy(get_test_pipeline_cfg(cfg))
        if isinstance(image_list[0], np.ndarray):
            test_pipeline_cfg[0].type = "mmdet.LoadImageFromNDArray"
        test_pipeline = Compose(test_pipeline_cfg)

        if model.data_preprocessor.device.type == "cpu":
            for module in model.modules():
                assert not isinstance(module, RoIPool), "CPU inference with RoIPool is not supported currently."

        batch_data = []
        for image in image_list:
            if isinstance(image, np.ndarray):
                data = dict(img=image, img_id=0)
            else:
                data = dict(img_path=image, img_id=0)
            batch_data.append(test_pipeline(data))

        collated = default_collate(batch_data)
        with torch.no_grad():
            return model.test_step(collated)

    return batch_inference_fn


class DetectorWrapper:
    """Black-box detector facade used by the ISOBOIR pipeline."""

    def __init__(
        self,
        cfg_path: str,
        checkpoint: str,
        device: str = "cuda:0",
        batch_size: int = 8,
        *,
        model: Optional[Any] = None,
        inference_fn: Optional[Callable[[Any, Any], Any]] = None,
        batch_inference_fn: Optional[Callable[[Any, Sequence[Any]], Any]] = None,
        extra_python_paths: Optional[Sequence[str]] = None,
    ) -> None:
        self.cfg_path = cfg_path
        self.checkpoint = checkpoint
        self.device = device
        self.batch_size = batch_size
        self.extra_python_paths = list(extra_python_paths or [])
        self._batch_inference_fn = batch_inference_fn
        self._stats = {
            "true_batch_calls": 0,
            "true_batch_items": 0,
            "true_batch_failures": 0,
            "api_list_calls": 0,
            "api_list_items": 0,
            "api_list_failures": 0,
            "single_calls": 0,
            "single_items": 0,
            "single_fallback_calls": 0,
        }

        if model is not None:
            self.model = model
            self._inference_fn = inference_fn or self._default_inference_fn
            return

        init_detector, runtime_inference_fn = self._load_mmrotate_apis(cfg_path, self.extra_python_paths)
        self.model = init_detector(cfg_path, checkpoint, device=device)
        self._inference_fn = inference_fn or runtime_inference_fn
        self._batch_inference_fn = self._batch_inference_fn or _build_batch_inference_fn()

    @staticmethod
    def _load_mmrotate_apis(
        cfg_path: str,
        extra_python_paths: Optional[Sequence[str]] = None,
    ) -> Tuple[Callable[..., Any], Callable[..., Any]]:
        DetectorWrapper._ensure_import_paths(cfg_path, extra_python_paths)
        missing = [name for name in ("mmdet", "mmrotate") if importlib.util.find_spec(name) is None]
        if missing:
            raise DetectorDependencyError(
                "Missing runtime dependencies for mmrotate detector loading: " + ", ".join(missing)
            )
        try:
            from mmdet.apis import inference_detector, init_detector
        except Exception as exc:  # pragma: no cover - depends on external stack
            raise DetectorDependencyError(f"Failed to import mmdet detector APIs: {exc}") from exc
        return init_detector, inference_detector

    @staticmethod
    def _ensure_import_paths(cfg_path: str, extra_python_paths: Optional[Sequence[str]] = None) -> None:
        candidate_paths: list[Path] = []
        for item in extra_python_paths or []:
            if str(item).strip():
                candidate_paths.append(Path(item).resolve())

        cfg_path_obj = Path(cfg_path).resolve()
        for parent in [cfg_path_obj.parent, *cfg_path_obj.parents]:
            if (parent / "mmrotate").exists() or (parent / "mmdet").exists():
                candidate_paths.append(parent)

        seen: set[str] = set()
        inserted = False
        for path in candidate_paths:
            if not path.exists():
                continue
            path_str = str(path)
            if path_str in seen:
                continue
            seen.add(path_str)
            if path_str not in sys.path:
                sys.path.insert(0, path_str)
                inserted = True
        if inserted:
            importlib.invalidate_caches()

    @staticmethod
    def _default_inference_fn(model: Any, image: Any) -> Any:
        raise RuntimeError("No inference function was provided for the detector wrapper.")

    def infer_one(self, image: Any) -> list[dict[str, Any]]:
        self._stats["single_calls"] += 1
        self._stats["single_items"] += 1
        raw_result = self._inference_fn(self.model, image)
        return normalize_detection_result(raw_result)

    def infer_batch(self, images: Sequence[Any]) -> list[list[dict[str, Any]]]:
        image_list = list(images)
        if not image_list:
            return []

        outputs: list[list[dict[str, Any]]] = []
        for start in range(0, len(image_list), self.batch_size):
            chunk = image_list[start : start + self.batch_size]
            outputs.extend(self._infer_chunk(chunk))
        return outputs

    def _infer_chunk(self, chunk: list[Any]) -> list[list[dict[str, Any]]]:
        if len(chunk) == 1:
            return [self.infer_one(chunk[0])]

        if self._batch_inference_fn is not None:
            try:
                raw_batch = self._batch_inference_fn(self.model, chunk)
                if isinstance(raw_batch, Sequence) and len(raw_batch) == len(chunk):
                    self._stats["true_batch_calls"] += 1
                    self._stats["true_batch_items"] += len(chunk)
                    return [normalize_detection_result(item) for item in raw_batch]
            except Exception:
                self._stats["true_batch_failures"] += 1
                pass

        try:
            raw_batch = self._inference_fn(self.model, chunk)
            if isinstance(raw_batch, Sequence) and len(raw_batch) == len(chunk):
                self._stats["api_list_calls"] += 1
                self._stats["api_list_items"] += len(chunk)
                return [normalize_detection_result(item) for item in raw_batch]
        except Exception:
            self._stats["api_list_failures"] += 1
            pass

        self._stats["single_fallback_calls"] += 1
        return [self.infer_one(image) for image in chunk]

    def get_stats(self) -> dict[str, int]:
        return dict(self._stats)
