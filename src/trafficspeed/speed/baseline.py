"""A deliberately naive speed estimate, kept only for comparison.

Many simple speed-camera projects estimate speed like this:

    pixels moved between two consecutive frames / pixels per metre * frames per second

with one pixels-per-metre value per lane and the nominal frame rate from the
file header. This module reproduces that idea (our own implementation) so its
error can be measured next to the two-gate result on the same clips:

- scale: pixels per metre = distance between the midpoints of gate A and gate B
  divided by the measured distance D, i.e. one constant for the whole lane;
- position: the box centre, not the road-contact point;
- time: 1 / nominal fps per processed frame, so dropped or duplicated frames and
  variable frame rate go unnoticed;
- no uncertainty is computed.

Only samples taken while the box centre is between the two gates of a lane are
used. The first sample is the "1-frame" estimate; the mean of all samples in the
traversal is the "mean" estimate. Both are reported for comparison only and
never replace the measured speed.
Pure Python: no numpy, camera or AI dependencies.
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Iterable
from dataclasses import dataclass, field

from ..config import LaneConfig, SiteConfig
from ..tracking.bytetrack import TrackedBox

Point = tuple[float, float]


def _midpoint(lane_gate) -> Point:
    return ((lane_gate.p1[0] + lane_gate.p2[0]) / 2.0, (lane_gate.p1[1] + lane_gate.p2[1]) / 2.0)


def lane_pixels_per_metre(lane: LaneConfig) -> float:
    a, b = _midpoint(lane.gate_a), _midpoint(lane.gate_b)
    return math.hypot(b[0] - a[0], b[1] - a[1]) / lane.distance_m


def _between(lane: LaneConfig, p: Point) -> bool:
    """True when p is strictly between the two gate lines and within their extent."""
    qa, qb = lane.gate_a.signed_distance(p), lane.gate_b.signed_distance(p)
    # Orient so that gate B's midpoint lies on the positive side of gate A, and vice versa.
    sa = 1.0 if lane.gate_a.signed_distance(_midpoint(lane.gate_b)) > 0 else -1.0
    sb = 1.0 if lane.gate_b.signed_distance(_midpoint(lane.gate_a)) > 0 else -1.0
    if not (qa * sa > 0 and qb * sb > 0):
        return False
    return 0.0 <= lane.gate_a.along(p) <= 1.0 or 0.0 <= lane.gate_b.along(p) <= 1.0


@dataclass
class _Samples:
    lane_id: str
    last_frame: int
    last_point: Point
    kmh: list[float] = field(default_factory=list)


class NaiveBaseline:
    def __init__(self, site: SiteConfig, nominal_fps: float) -> None:
        if not (math.isfinite(nominal_fps) and nominal_fps > 0):
            raise ValueError("nominal_fps must be positive")
        self.site = site
        self.nominal_fps = nominal_fps
        self.ppm = {lane.lane_id: lane_pixels_per_metre(lane) for lane in site.lanes}
        self._frame = -1
        self._tracks: dict[int, _Samples] = {}

    def _lane_of(self, p: Point) -> LaneConfig | None:
        for lane in self.site.lanes:
            if _between(lane, p):
                return lane
        return None

    def update(self, boxes: Iterable[TrackedBox]) -> None:
        """Feed one processed frame. Frame time is assumed to be 1 / nominal fps."""
        self._frame += 1
        for box in boxes:
            x1, y1, x2, y2 = box.xyxy
            p = ((x1 + x2) / 2.0, (y1 + y2) / 2.0)
            lane = self._lane_of(p)
            if lane is None:
                continue
            prev = self._tracks.get(box.track_id)
            if prev is None or prev.lane_id != lane.lane_id:
                self._tracks[box.track_id] = _Samples(lane.lane_id, self._frame, p)
                continue
            if prev.last_frame == self._frame - 1:
                px = math.hypot(p[0] - prev.last_point[0], p[1] - prev.last_point[1])
                prev.kmh.append(px / self.ppm[lane.lane_id] * self.nominal_fps * 3.6)
            prev.last_frame, prev.last_point = self._frame, p

    def result(self, track_id: int, lane_id: str) -> dict:
        """Baseline fields for an event, or {} when there were no usable samples."""
        samples = self._tracks.get(track_id)
        if samples is None or samples.lane_id != lane_id or not samples.kmh:
            return {}
        return {
            "baseline_1frame_kmh": round(samples.kmh[0], 2),
            "baseline_mean_kmh": round(statistics.fmean(samples.kmh), 2),
        }

    def forget(self, track_id: int) -> None:
        self._tracks.pop(track_id, None)

    def reset(self) -> None:
        self._tracks.clear()


__all__ = ["NaiveBaseline", "lane_pixels_per_metre"]
