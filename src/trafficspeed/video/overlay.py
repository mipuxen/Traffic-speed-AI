"""Annotated review video, written locally and only on request.

Every frame is masked with ``privacy.masking.redact_frame`` before anything is
drawn or written. If masking cannot be guaranteed for a frame (no face
detector, detector error), writing stops with ``MaskingError`` and the partial
file is deleted: no unmasked frame is ever kept.

Drawn on each frame: the gate lines, every tracked vehicle box coloured by its
measured speed (grey until a speed is measured), a label with the temporary
track ID and speed +- sigma, and a colour legend.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..config import SiteConfig
from ..privacy.masking import pixelate, redact_frame
from ..tracking.bytetrack import TrackedBox

# BGR
GREEN = (60, 180, 75)
YELLOW = (0, 200, 255)
RED = (40, 40, 230)
GREY = (160, 160, 160)
GATE_A = (255, 200, 0)
GATE_B = (255, 0, 200)


class MaskingError(RuntimeError):
    """A frame could not be masked; nothing more is written."""


@dataclass(frozen=True)
class SpeedBands:
    """Colour thresholds in km/h: below ``low`` green, up to ``high`` yellow, above red."""

    low: float = 60.0
    high: float = 100.0

    def __post_init__(self) -> None:
        if not 0 < self.low <= self.high:
            raise ValueError("speed bands need 0 < low <= high")

    def color(self, kmh: float | None) -> tuple[int, int, int]:
        if kmh is None:
            return GREY
        if kmh < self.low:
            return GREEN
        if kmh <= self.high:
            return YELLOW
        return RED

    def legend(self) -> list[tuple[str, tuple[int, int, int]]]:
        return [
            (f"< {self.low:g} km/h", GREEN),
            (f"{self.low:g}-{self.high:g} km/h", YELLOW),
            (f"> {self.high:g} km/h", RED),
            ("not measured", GREY),
        ]


def parse_bands(text: str) -> SpeedBands:
    """'60,100' -> SpeedBands(60, 100)."""
    low, high = (float(v) for v in text.split(","))
    return SpeedBands(low, high)


def label_for(track_id: int, speed: tuple[float, float] | None) -> str:
    if speed is None:
        return f"#{track_id}"
    kmh, sigma = speed
    return f"#{track_id} {kmh:.1f}+-{sigma:.1f} km/h"


def draw_annotations(
    image: np.ndarray,
    site: SiteConfig,
    boxes: Iterable[TrackedBox],
    speeds: dict[int, tuple[float, float]],
    bands: SpeedBands,
) -> None:
    """Draw gates, boxes, labels and legend in place on an already masked frame."""
    import cv2

    for lane in site.lanes:
        for line, color, name in ((lane.gate_a, GATE_A, "A"), (lane.gate_b, GATE_B, "B")):
            p1 = (int(round(line.p1[0])), int(round(line.p1[1])))
            p2 = (int(round(line.p2[0])), int(round(line.p2[1])))
            cv2.line(image, p1, p2, color, 2, cv2.LINE_AA)
            cv2.putText(image, f"{lane.lane_id}:{name}", (p1[0] + 3, p1[1] - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1, cv2.LINE_AA)
    for box in boxes:
        speed = speeds.get(box.track_id)
        color = bands.color(speed[0] if speed else None)
        x1, y1, x2, y2 = (int(round(v)) for v in box.xyxy)
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
        text = label_for(box.track_id, speed)
        (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        ty = max(y1, th + base + 2)
        cv2.rectangle(image, (x1, ty - th - base - 2), (x1 + tw + 4, ty), color, -1)
        cv2.putText(image, text, (x1 + 2, ty - base), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    legend = bands.legend()
    cv2.rectangle(image, (2, 2), (150, 10 + 18 * len(legend)), (30, 30, 30), -1)
    y = 18
    for text, color in legend:
        cv2.rectangle(image, (8, y - 10), (20, y + 2), color, -1)
        cv2.putText(image, text, (26, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        y += 18


def mask_outside(image: np.ndarray, region: tuple[int, int, int, int], block: int = 24) -> None:
    """Pixelate everything outside region (x1, y1, x2, y2) in place."""
    h, w = image.shape[:2]
    x1, y1, x2, y2 = region
    pixelate(image, 0, 0, w, y1, block)
    pixelate(image, 0, y2, w, h, block)
    pixelate(image, 0, y1, x1, y2, block)
    pixelate(image, x2, y1, w, y2, block)


class OverlayWriter:
    def __init__(
        self,
        path: str | Path,
        fps: float,
        site: SiteConfig,
        face_detector,
        bands: SpeedBands = SpeedBands(),
        writer_factory=None,
    ) -> None:
        """writer_factory(path, fps, (w, h)) -> object with write(frame) and release(); defaults to cv2.VideoWriter."""
        self.path = Path(path)
        if self.path.exists():
            raise FileExistsError(f"{self.path} already exists; choose a new file name")
        if face_detector is None:
            raise MaskingError("a face detector is required to write an overlay video")
        self.fps = fps
        self.site = site
        self.face_detector = face_detector
        self.bands = bands
        self.speeds: dict[int, tuple[float, float]] = {}
        # When detection only runs inside a region, vehicles outside it are not
        # found, so their plates cannot be masked: pixelate everything outside.
        self.detection_region: tuple[int, int, int, int] | None = None
        self._factory = writer_factory or _cv2_writer
        self._writer = None
        self.frames_written = 0

    def record_speed(self, track_id: int, kmh: float, sigma_kmh: float) -> None:
        self.speeds[track_id] = (kmh, sigma_kmh)

    def forget(self, track_id: int) -> None:
        self.speeds.pop(track_id, None)

    def write(self, image_bgr: np.ndarray, tracked: list[TrackedBox], mask_boxes: Iterable) -> None:
        """Mask, annotate and append one frame.

        mask_boxes: every vehicle box whose plate band must be pixelated (all
        detections, not only confirmed tracks).
        """
        masked = redact_frame(image_bgr, list(mask_boxes), self.face_detector)
        if masked is None:
            self.abort()
            raise MaskingError("frame could not be masked; overlay video deleted")
        if self.detection_region is not None:
            mask_outside(masked, self.detection_region)
        draw_annotations(masked, self.site, tracked, self.speeds, self.bands)
        if self._writer is None:
            h, w = masked.shape[:2]
            self._writer = self._factory(self.path, self.fps, (w, h))
        self._writer.write(masked)
        self.frames_written += 1

    def close(self) -> None:
        if self._writer is not None:
            self._writer.release()
            self._writer = None

    def abort(self) -> None:
        self.close()
        self.path.unlink(missing_ok=True)


def _cv2_writer(path: Path, fps: float, size: tuple[int, int]):
    import cv2

    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    if not writer.isOpened():
        raise OSError(f"could not open {path} for writing")
    return writer


__all__ = ["MaskingError", "OverlayWriter", "SpeedBands", "draw_annotations", "label_for", "mask_outside", "parse_bands"]
