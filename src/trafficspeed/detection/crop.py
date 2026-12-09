"""Run a detector on a region around the gates instead of the whole frame.

A fixed-size detector input (YOLOX-s: 640x640) shrinks a 1920x1080 frame by 3x,
so distant vehicles become a few pixels tall. Cropping to the area that
contains the gates, plus a margin, keeps more of their pixels. Boxes are
shifted back to full-frame coordinates. Vehicles outside the region are not
detected, which is acceptable because only gate crossings are measured.
"""

from __future__ import annotations

import numpy as np

from ..config import SiteConfig
from .base import Detections

Region = tuple[int, int, int, int]  # x1, y1, x2, y2 (exclusive)


def gate_region(site: SiteConfig, margin_px: float, frame_w: int, frame_h: int) -> Region:
    """Bounding box of all gate endpoints grown by margin_px and clipped to the frame."""
    if margin_px < 0:
        raise ValueError("margin must be nonnegative")
    xs, ys = [], []
    for lane in site.lanes:
        for line in (lane.gate_a, lane.gate_b):
            xs += [line.p1[0], line.p2[0]]
            ys += [line.p1[1], line.p2[1]]
    x1 = max(0, int(np.floor(min(xs) - margin_px)))
    y1 = max(0, int(np.floor(min(ys) - margin_px)))
    x2 = min(frame_w, int(np.ceil(max(xs) + margin_px)))
    y2 = min(frame_h, int(np.ceil(max(ys) + margin_px)))
    if x2 <= x1 or y2 <= y1:
        raise ValueError("gate region lies outside the frame")
    return x1, y1, x2, y2


class CroppedDetector:
    def __init__(self, detector, site: SiteConfig, margin_px: float) -> None:
        self.detector = detector
        self.site = site
        self.margin_px = margin_px
        self.region: Region | None = None
        self._frame_size: tuple[int, int] | None = None

    def detect(self, image_bgr: np.ndarray) -> Detections:
        h, w = image_bgr.shape[:2]
        if self._frame_size != (w, h):
            self.region = gate_region(self.site, self.margin_px, w, h)
            self._frame_size = (w, h)
        x1, y1, x2, y2 = self.region
        dets = self.detector.detect(np.ascontiguousarray(image_bgr[y1:y2, x1:x2]))
        if not len(dets):
            return dets
        xyxy = dets.xyxy.astype(np.float32) + np.array([x1, y1, x1, y1], dtype=np.float32)
        return Detections(xyxy, dets.confidence, dets.class_name)


__all__ = ["CroppedDetector", "gate_region"]
