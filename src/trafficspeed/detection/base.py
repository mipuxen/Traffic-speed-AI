"""Detector interface. Any backend that returns Detections can be plugged in."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

# Vehicle classes we keep. Detector labels never include make or model.
VEHICLE_CLASSES = ("car", "motorcycle", "bus", "truck")


@dataclass(frozen=True)
class Detections:
    """Boxes for one frame in pixel coordinates.

    xyxy: (N, 4) float32 [x_min, y_min, x_max, y_max]
    confidence: (N,) float32 detector score in [0, 1]; not a physical uncertainty
    class_name: tuple of N labels from VEHICLE_CLASSES
    """

    xyxy: np.ndarray
    confidence: np.ndarray
    class_name: tuple[str, ...]

    def __post_init__(self) -> None:
        n = len(self.class_name)
        if self.xyxy.shape != (n, 4) or self.confidence.shape != (n,):
            raise ValueError("inconsistent detection array shapes")

    def __len__(self) -> int:
        return len(self.class_name)

    @staticmethod
    def empty() -> "Detections":
        return Detections(np.zeros((0, 4), np.float32), np.zeros((0,), np.float32), ())


class Detector(Protocol):
    def detect(self, image_bgr: np.ndarray) -> Detections: ...
