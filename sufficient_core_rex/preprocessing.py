from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Any

import numpy as np

from .core.types import Block, PreprocessResult


def _is_torch_tensor(value: Any) -> bool:
    return value.__class__.__module__.startswith("torch") and hasattr(value, "clone")


def build_keep_mask(
    preprocess_result: PreprocessResult,
    active_blocks: Iterable[Block],
) -> np.ndarray:
    """Build a boolean keep-mask in tensor coordinates."""

    tensor_h, tensor_w = preprocess_result.tensor_shape
    mask = np.zeros((tensor_h, tensor_w), dtype=bool)
    for block in active_blocks:
        x1, y1, x2, y2 = preprocess_result.transform.to_tensor_box(
            block.x1,
            block.y1,
            block.x2,
            block.y2,
            preprocess_result.tensor_shape,
        )
        mask[y1:y2, x1:x2] = True
    return mask


def build_torch_keep_mask(
    preprocess_result: PreprocessResult,
    active_blocks: Iterable[Block],
    *,
    device: Any | None = None,
) -> Any:
    """Build a torch boolean keep-mask on the requested device."""

    import torch

    tensor_h, tensor_w = preprocess_result.tensor_shape
    mask = torch.zeros((tensor_h, tensor_w), dtype=torch.bool, device=device)
    for block in active_blocks:
        x1, y1, x2, y2 = preprocess_result.transform.to_tensor_box(
            block.x1,
            block.y1,
            block.x2,
            block.y2,
            preprocess_result.tensor_shape,
        )
        mask[y1:y2, x1:x2] = True
    return mask


def apply_block_mask(
    preprocess_result: PreprocessResult,
    active_blocks: Iterable[Block],
    baseline_value: float = 0.0,
) -> Any:
    """Keep the active blocks and replace the rest with a baseline value."""

    if _is_torch_tensor(preprocess_result.tensor):
        tensor = preprocess_result.tensor.clone()
        keep_mask = build_torch_keep_mask(preprocess_result, active_blocks, device=tensor.device)
        fill_value = tensor.new_tensor(baseline_value).item()
        if tensor.ndim == 3:
            tensor.masked_fill_(~keep_mask.unsqueeze(0), fill_value)
            return tensor
        if tensor.ndim == 4:
            tensor.masked_fill_(~keep_mask.unsqueeze(0).unsqueeze(0), fill_value)
            return tensor
        raise ValueError(f"Unsupported tensor ndim: {tensor.ndim}")

    source = np.asarray(preprocess_result.tensor)
    tensor = source.copy()
    keep_mask = build_keep_mask(preprocess_result, active_blocks)
    fill_value = np.asarray(baseline_value, dtype=tensor.dtype).item()
    if tensor.ndim == 3:
        for channel_idx in range(tensor.shape[0]):
            tensor[channel_idx][~keep_mask] = fill_value
        return tensor
    if tensor.ndim == 4:
        for batch_idx in range(tensor.shape[0]):
            for channel_idx in range(tensor.shape[1]):
                tensor[batch_idx, channel_idx][~keep_mask] = fill_value
        return tensor
    raise ValueError(f"Unsupported tensor ndim: {tensor.ndim}")


class CallablePreprocessor:
    """Thin wrapper around an externally provided preprocessing callable."""

    def __init__(self, fn: Callable[[np.ndarray], PreprocessResult]) -> None:
        self._fn = fn

    def preprocess(self, image: np.ndarray) -> PreprocessResult:
        return self._fn(image)


class IdentityPreprocessor:
    """Fallback preprocessor for already prepared numpy images."""

    def preprocess(self, image: np.ndarray) -> PreprocessResult:
        if image.ndim == 2:
            tensor = image[np.newaxis, :, :]
        elif image.ndim == 3:
            tensor = np.moveaxis(image, -1, 0)
        else:
            raise ValueError(f"Unsupported image ndim: {image.ndim}")
        tensor_array = np.asarray(tensor)
        if tensor_array.dtype.kind not in {"f", "c"}:
            tensor_array = tensor_array.astype(np.float32)
        return PreprocessResult(
            tensor=tensor_array,
            original_shape=(int(image.shape[0]), int(image.shape[1])),
        )
