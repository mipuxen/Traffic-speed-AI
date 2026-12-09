"""Face and licence-plate masking before any frame is displayed or exported.

Policy (fail closed):
- Faces: detected with YuNet (OpenCV Zoo, MIT). If the face detector is not
  available, the frame is withheld (None) instead of shown unmasked.
- Plates: no plate detector with a suitable licence is bundled, so every
  vehicle's lower band, where front and rear plates sit, is pixelated
  irreversibly. This over-masks on purpose.
- Masking happens in memory; this module writes nothing. The only frame output
  is the opt-in CLI review video (video/overlay.py), which masks every frame first.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

PLATE_BAND = (0.0, 0.55, 1.0, 1.0)  # (x1, y1, x2, y2) fractions of the vehicle box
FACE_MARGIN = 0.25


def pixelate(image: np.ndarray, x1: int, y1: int, x2: int, y2: int, block: int = 16) -> None:
    """Irreversibly pixelate a region in place (mean colour per block)."""
    h, w = image.shape[:2]
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
    if x2 <= x1 or y2 <= y1:
        return
    roi = image[y1:y2, x1:x2]
    for by in range(0, roi.shape[0], block):
        for bx in range(0, roi.shape[1], block):
            cell = roi[by : by + block, bx : bx + block]
            cell[...] = cell.reshape(-1, cell.shape[-1]).mean(axis=0).astype(image.dtype)


def plate_regions(vehicle_boxes) -> list[tuple[int, int, int, int]]:
    regions = []
    fx1, fy1, fx2, fy2 = PLATE_BAND
    for x1, y1, x2, y2 in vehicle_boxes:
        w, h = x2 - x1, y2 - y1
        regions.append((int(x1 + fx1 * w), int(y1 + fy1 * h), int(np.ceil(x1 + fx2 * w)), int(np.ceil(y1 + fy2 * h))))
    return regions


@dataclass
class YuNetFaceDetector:
    model_path: Path
    score_threshold: float = 0.5

    def __post_init__(self) -> None:
        import cv2

        self._detector = cv2.FaceDetectorYN.create(str(self.model_path), "", (320, 320), self.score_threshold)

    def detect(self, image_bgr: np.ndarray) -> list[tuple[int, int, int, int]]:
        h, w = image_bgr.shape[:2]
        self._detector.setInputSize((w, h))
        _, faces = self._detector.detect(image_bgr)
        boxes = []
        if faces is not None:
            for fx, fy, fw, fh, *_ in faces:
                mx, my = FACE_MARGIN * fw, FACE_MARGIN * fh
                boxes.append((int(fx - mx), int(fy - my), int(np.ceil(fx + fw + mx)), int(np.ceil(fy + fh + my))))
        return boxes


def redact_frame(image_bgr: np.ndarray, vehicle_boxes, face_detector) -> np.ndarray | None:
    """Return a masked copy, or None when masking cannot be guaranteed."""
    if face_detector is None:
        return None
    out = image_bgr.copy()
    try:
        faces = face_detector.detect(out)
    except Exception:
        return None
    for region in plate_regions(vehicle_boxes):
        pixelate(out, *region)
    for region in faces:
        pixelate(out, *region)
    return out
