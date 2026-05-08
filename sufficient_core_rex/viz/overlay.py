from __future__ import annotations

import numpy as np


def overlay_mask(image: np.ndarray, mask: np.ndarray, alpha: float = 0.5) -> np.ndarray:
    image_array = np.asarray(image, dtype=float)
    if image_array.ndim == 2:
        image_array = np.stack([image_array] * 3, axis=-1)
    output = image_array.copy()
    output[..., 0] = np.where(mask > 0, (1 - alpha) * output[..., 0] + alpha * 255.0, output[..., 0])
    return np.clip(output, 0, 255).astype(np.uint8)
