"""Vehicle body colour from pixel statistics, with multi-frame aggregation.

No learned model and no dataset: pixels from a body-panel region of the box
are converted to HSV and voted into named colours. Windows, wheels, road and
specular highlights are excluded as far as a box allows. When no colour wins a
clear share of the votes the answer is UNKNOWN rather than a guess.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

import numpy as np

UNKNOWN = "unknown"
COLORS = ("white", "silver", "gray", "black", "red", "orange", "yellow", "green", "blue", "brown")


@dataclass(frozen=True)
class ColorResult:
    color: str
    share: float  # winning fraction of voting pixels
    votes: int


def body_region(xyxy, image_shape) -> tuple[int, int, int, int] | None:
    """Middle band of the box: below most glass, above wheels and road.

    Valid as an approximation for front, rear and side views; very small boxes
    give too few pixels and return None.
    """
    x1, y1, x2, y2 = xyxy
    w, h = x2 - x1, y2 - y1
    if w < 20 or h < 20:
        return None
    rx1, rx2 = int(x1 + 0.15 * w), int(x2 - 0.15 * w)
    ry1, ry2 = int(y1 + 0.45 * h), int(y1 + 0.78 * h)
    ih, iw = image_shape[:2]
    rx1, rx2 = max(0, rx1), min(iw, rx2)
    ry1, ry2 = max(0, ry1), min(ih, ry2)
    if rx2 - rx1 < 5 or ry2 - ry1 < 5:
        return None
    return rx1, ry1, rx2, ry2


def classify_pixels(hsv: np.ndarray) -> np.ndarray:
    """Map OpenCV HSV pixels (H 0-179, S and V 0-255) to indices into COLORS, -1 = ignored."""
    h = hsv[..., 0].astype(np.int32) * 2  # degrees 0-358
    s = hsv[..., 1].astype(np.float32) / 255.0
    v = hsv[..., 2].astype(np.float32) / 255.0
    out = np.full(h.shape, -1, dtype=np.int32)

    achromatic = s < 0.22
    out[achromatic & (v >= 0.80)] = COLORS.index("white")
    out[achromatic & (v >= 0.55) & (v < 0.80)] = COLORS.index("silver")
    out[achromatic & (v >= 0.25) & (v < 0.55)] = COLORS.index("gray")
    out[(v < 0.25)] = COLORS.index("black")

    chroma = ~achromatic & (v >= 0.25)
    red = chroma & ((h < 15) | (h >= 340))
    orange = chroma & (h >= 15) & (h < 40)
    yellow = chroma & (h >= 40) & (h < 70)
    green = chroma & (h >= 70) & (h < 170)
    blue = chroma & (h >= 170) & (h < 260)
    out[red] = COLORS.index("red")
    out[orange & (v >= 0.6)] = COLORS.index("orange")
    out[orange & (v < 0.6)] = COLORS.index("brown")
    out[yellow] = COLORS.index("yellow")
    out[green] = COLORS.index("green")
    out[blue] = COLORS.index("blue")
    # Specular highlights (very bright, unsaturated, on a non-white body) are left as white;
    # the share threshold and multi-frame voting absorb them.
    return out


def color_votes(image_bgr: np.ndarray, xyxy) -> Counter:
    import cv2

    region = body_region(xyxy, image_bgr.shape)
    if region is None:
        return Counter()
    x1, y1, x2, y2 = region
    hsv = cv2.cvtColor(np.ascontiguousarray(image_bgr[y1:y2, x1:x2]), cv2.COLOR_BGR2HSV)
    labels = classify_pixels(hsv).ravel()
    labels = labels[labels >= 0]
    return Counter({COLORS[i]: int(c) for i, c in zip(*np.unique(labels, return_counts=True))})


def decide(votes: Counter, min_share: float = 0.45, min_votes: int = 200) -> ColorResult:
    total = sum(votes.values())
    if total < min_votes:
        return ColorResult(UNKNOWN, 0.0, total)
    color, count = votes.most_common(1)[0]
    share = count / total
    if share < min_share:
        return ColorResult(UNKNOWN, share, total)
    return ColorResult(color, share, total)


@dataclass
class TrackColorAggregator:
    """Accumulate votes over the frames of one temporary track (never persisted)."""

    votes: dict[int, Counter] = field(default_factory=dict)

    def add(self, track_id: int, image_bgr: np.ndarray, xyxy) -> None:
        self.votes.setdefault(track_id, Counter()).update(color_votes(image_bgr, xyxy))

    def result(self, track_id: int, **kw) -> ColorResult:
        return decide(self.votes.get(track_id, Counter()), **kw)

    def forget(self, track_id: int) -> None:
        self.votes.pop(track_id, None)
