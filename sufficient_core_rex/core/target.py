from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Target:
    target_id: str
    image_id: str
    class_id: int
    rbox: tuple[float, float, float, float, float]
    conf: float
