from __future__ import annotations

from typing import Any, Optional

import numpy as np


def _require_cv2() -> Any:
    try:
        import cv2
    except ImportError as exc:  # pragma: no cover - optional dependency path
        raise RuntimeError("OpenCV is required for blur perturbations.") from exc
    return cv2


def _restore_dtype(image: np.ndarray, dtype: np.dtype) -> np.ndarray:
    if np.issubdtype(dtype, np.integer):
        return np.clip(np.rint(image), 0, 255).astype(dtype)
    return image.astype(dtype, copy=False)


def build_blur_reference(image: Any, max_sigma: float) -> tuple[np.ndarray, np.ndarray, np.dtype]:
    cv2 = _require_cv2()
    image_array = np.asarray(image)
    if image_array.ndim not in (2, 3):
        raise ValueError(f"Expected 2D/3D image array, got {image_array.shape}.")

    reference_dtype = image_array.dtype
    reference_image = image_array.astype(np.float32, copy=True)
    blurred_reference = cv2.GaussianBlur(
        reference_image,
        ksize=(0, 0),
        sigmaX=max(0.0, float(max_sigma)),
        sigmaY=max(0.0, float(max_sigma)),
        borderType=cv2.BORDER_REFLECT101,
    )
    return reference_image, blurred_reference, reference_dtype


class TensorPerturber:
    def __init__(self, perturb_type: str = "blur", max_sigma: float = 2.0) -> None:
        self.perturb_type = perturb_type
        self.max_sigma = max_sigma
        self._reference_image: Optional[np.ndarray] = None
        self._blurred_reference: Optional[np.ndarray] = None
        self._soft_masks: list[np.ndarray] = []
        self._reference_dtype: Optional[np.dtype] = None

    def prepare_case(
        self,
        image: Any,
        regions: list[dict[str, Any]],
        *,
        shared_reference_image: Optional[np.ndarray] = None,
        shared_blurred_reference: Optional[np.ndarray] = None,
        shared_reference_dtype: Optional[np.dtype] = None,
    ) -> None:
        if self.perturb_type != "blur":
            raise NotImplementedError(f"Unsupported perturbation type: {self.perturb_type}")

        cv2 = _require_cv2()
        image_array = np.asarray(image)
        if shared_reference_image is None or shared_blurred_reference is None or shared_reference_dtype is None:
            reference_image, blurred_reference, reference_dtype = build_blur_reference(image_array, self.max_sigma)
        else:
            reference_image = np.asarray(shared_reference_image)
            blurred_reference = np.asarray(shared_blurred_reference)
            reference_dtype = np.dtype(shared_reference_dtype)
            if reference_image.shape != image_array.shape or blurred_reference.shape != image_array.shape:
                raise ValueError(
                    "Shared reference/blur arrays must match the input image shape, "
                    f"got {reference_image.shape}, {blurred_reference.shape}, and {image_array.shape}."
                )

        self._reference_dtype = reference_dtype
        self._reference_image = reference_image
        self._blurred_reference = blurred_reference

        edge_sigma = max(0.8, float(self.max_sigma) * 0.5)
        self._soft_masks = []
        for region in regions:
            mask = np.asarray(region["mask"], dtype=np.float32)
            if mask.shape != self._reference_image.shape[:2]:
                raise ValueError(
                    f"Region mask shape {mask.shape} does not match image shape {self._reference_image.shape[:2]}."
                )
            soft_mask = cv2.GaussianBlur(
                mask,
                ksize=(0, 0),
                sigmaX=edge_sigma,
                sigmaY=edge_sigma,
                borderType=cv2.BORDER_REFLECT101,
            )
            max_value = float(soft_mask.max())
            if max_value > 0:
                soft_mask /= max_value
            self._soft_masks.append(np.clip(soft_mask, 0.0, 1.0))

    def build_keep_map(self, strengths: Any) -> np.ndarray:
        if self._reference_image is None:
            raise RuntimeError("prepare_case must be called before build_keep_map.")

        strengths_array = np.asarray(strengths, dtype=float).reshape(-1)
        if len(strengths_array) != len(self._soft_masks):
            raise ValueError(f"Expected {len(self._soft_masks)} strengths, got {len(strengths_array)}.")

        keep_map = np.ones(self._reference_image.shape[:2], dtype=np.float64)
        for strength, soft_mask in zip(strengths_array, self._soft_masks):
            alpha = np.clip(float(strength), 0.0, 1.0) * soft_mask
            if np.max(alpha) <= 0:
                continue
            keep_map *= 1.0 - alpha
        return keep_map

    def apply_keep_map(self, image: Any, keep_map: Any) -> Any:
        if self._reference_image is None or self._blurred_reference is None or self._reference_dtype is None:
            raise RuntimeError("prepare_case must be called before apply_keep_map.")

        current = np.asarray(image).astype(np.float32, copy=True)
        if current.shape != self._reference_image.shape:
            raise ValueError(f"Input image shape {current.shape} does not match prepared case {self._reference_image.shape}.")

        keep = np.asarray(keep_map, dtype=float)
        if keep.shape != self._reference_image.shape[:2]:
            raise ValueError(
                f"Keep-map shape {keep.shape} does not match image spatial shape {self._reference_image.shape[:2]}."
            )
        if current.ndim == 3:
            keep = keep[..., None]

        blended = current * keep + self._blurred_reference * (1.0 - keep)
        return _restore_dtype(blended, self._reference_dtype)

    def apply_to_existing(self, image: Any, strengths: Any) -> Any:
        if self._reference_image is None or self._blurred_reference is None or self._reference_dtype is None:
            raise RuntimeError("prepare_case must be called before apply_to_existing.")

        return self.apply_keep_map(image, self.build_keep_map(strengths))
