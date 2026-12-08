"""Turns tracked boxes over time into speed events using the math core.

Detector- and tracker-agnostic: it consumes (t, discontinuity, boxes) per frame,
so it can be tested with synthetic tracks.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Iterator
from dataclasses import dataclass

from ..config import SiteConfig
from ..mathcore import (
    FailureReason,
    Point2D,
    TimedPoint,
    windowed_velocity,
    Gate,
    GateConfig,
    GateTracker,
    SpeedFailure,
    SpeedResult,
    interpolate_crossing,
)
from ..tracking.bytetrack import TrackedBox
from .image_gates import segment_crossing


@dataclass(frozen=True)
class SpeedEvent:
    t: float
    track_id: int
    lane_id: str
    status: str  # "OK", "FAILED" or "IMPLAUSIBLE"
    speed_kmh: float | None = None
    sigma_kmh: float | None = None
    direction: str | None = None
    method: str | None = None
    reason: str | None = None
    class_name: str | None = None
    class_confidence: float | None = None
    calibration_version: str | None = None
    crosscheck_kmh: float | None = None  # road-plane local fit over the same traversal
    crosscheck_sigma_kmh: float | None = None

    def to_dict(self) -> dict:
        return {k: v for k, v in self.__dict__.items() if v is not None}


@dataclass
class _TrackMemory:
    t: float
    point: tuple[float, float]
    class_name: str
    confidence: float


class SpeedPipeline:
    def __init__(self, site: SiteConfig, calibration=None, position_sigma_m: float = 0.1) -> None:
        """calibration: optional CalibrationRecord whose version must match the site config."""
        if calibration is not None and calibration.version != site.calibration_version:
            raise ValueError(
                f"calibration version {calibration.version!r} does not match site {site.calibration_version!r}"
            )
        self.site = site
        self.calibration = calibration
        self.position_sigma_m = position_sigma_m
        self._world: dict[int, list[TimedPoint]] = {}
        self._lane_trackers = {
            lane.lane_id: GateTracker(
                GateConfig(
                    lane_id=lane.lane_id,
                    distance_m=lane.distance_m,
                    calibration_version=site.calibration_version,
                    sigma_d_m=lane.sigma_d_m,
                    sigma_t_s=site.sigma_t_s,
                    max_gap_s=site.max_traversal_s,
                    hysteresis_s=site.hysteresis_s,
                )
            )
            for lane in site.lanes
        }
        self._memory: dict[int, _TrackMemory] = {}

    def _key(self, track_id: int) -> str:
        return str(track_id)

    def _reset_all(self) -> None:
        for track_id in list(self._memory):
            for tracker in self._lane_trackers.values():
                tracker.mark_discontinuity(self._key(track_id))
        self._memory.clear()
        self._world.clear()

    def _record_world(self, track_id: int, t: float, point) -> None:
        if self.calibration is None:
            return
        xy = self.calibration.image_to_world([point])[0]
        history = self._world.setdefault(track_id, [])
        if not (math.isfinite(xy[0]) and math.isfinite(xy[1])):
            return  # outside the validated region: no metric sample
        if history and t <= history[-1].t:
            return
        history.append(TimedPoint(t, Point2D(float(xy[0]), float(xy[1]))))
        cutoff = t - self.site.max_traversal_s
        while history and history[0].t < cutoff:
            history.pop(0)

    def _crosscheck(self, track_id: int, window_s: float) -> tuple[float | None, float | None]:
        samples = self._world.get(track_id)
        if not samples or window_s <= 0:
            return None, None
        result = windowed_velocity(samples, window_s, self.position_sigma_m)
        if isinstance(result, SpeedResult):
            return round(result.kmh, 2), round(result.sigma_kmh, 2)
        return None, None

    def _event(self, t: float, track_id: int, lane_id: str, outcome, mem: _TrackMemory) -> SpeedEvent:
        common = dict(
            t=t,
            track_id=track_id,
            lane_id=lane_id,
            class_name=mem.class_name,
            class_confidence=None if math.isnan(mem.confidence) else round(mem.confidence, 3),
            calibration_version=self.site.calibration_version,
        )
        if isinstance(outcome, SpeedFailure):
            return SpeedEvent(status="FAILED", reason=outcome.reason.value, **common)
        assert isinstance(outcome, SpeedResult)
        status = "OK"
        reason = None
        if not self.site.min_speed_kmh <= outcome.kmh <= self.site.max_speed_kmh:
            status, reason = "IMPLAUSIBLE", "OUT_OF_RANGE"
        return SpeedEvent(
            status=status,
            reason=reason,
            speed_kmh=round(outcome.kmh, 2),
            sigma_kmh=round(outcome.sigma_kmh, 2),
            direction=outcome.direction.value if outcome.direction else None,
            method=outcome.method.value,
            **common,
        )

    def step(self, t: float, boxes: Iterable[TrackedBox], discontinuity: bool = False) -> list[SpeedEvent]:
        events: list[SpeedEvent] = []
        if discontinuity:
            self._reset_all()
        seen = set()
        for box in boxes:
            seen.add(box.track_id)
            point = box.road_contact
            prev = self._memory.get(box.track_id)
            mem = _TrackMemory(t, point, box.class_name, box.confidence)
            self._memory[box.track_id] = mem
            if prev is None or t <= prev.t:
                self._record_world(box.track_id, t, point)
                continue
            jump = math.hypot(point[0] - prev.point[0], point[1] - prev.point[1])
            if jump > self.site.max_jump_px:
                for lane_id, tracker in self._lane_trackers.items():
                    failure = tracker.mark_discontinuity(self._key(box.track_id))
                    if failure is not None:
                        events.append(self._event(t, box.track_id, lane_id, failure, mem))
                self._world.pop(box.track_id, None)
                continue
            self._record_world(box.track_id, t, point)
            for lane in self.site.lanes:
                tracker = self._lane_trackers[lane.lane_id]
                for gate, line in ((Gate.A, lane.gate_a), (Gate.B, lane.gate_b)):
                    crossing = segment_crossing(line, prev.point, point)
                    if crossing is None:
                        continue
                    t_cross = interpolate_crossing(crossing[0], crossing[1], prev.t, t)
                    if isinstance(t_cross, SpeedFailure):
                        continue
                    outcome = tracker.observe(
                        self._key(box.track_id), gate, t_cross, lane.lane_id, self.site.calibration_version
                    )
                    if outcome is not None:
                        event = self._event(t_cross, box.track_id, lane.lane_id, outcome, mem)
                        if isinstance(outcome, SpeedResult):
                            traversal_s = lane.distance_m / outcome.speed_mps if outcome.speed_mps > 0 else 0.0
                            kmh, sigma = self._crosscheck(box.track_id, traversal_s)
                            if kmh is not None:
                                event = SpeedEvent(**{**event.__dict__, "crosscheck_kmh": kmh, "crosscheck_sigma_kmh": sigma})
                        events.append(event)
        # Lost tracks: forget their last position so a reused ID cannot bridge a gap.
        for track_id in list(self._memory):
            if track_id not in seen and t - self._memory[track_id].t > self.site.max_frame_gap_s:
                del self._memory[track_id]
                self._world.pop(track_id, None)
        for lane_id, tracker in self._lane_trackers.items():
            for key, failure in tracker.expire(t):
                mem = self._memory.get(int(key)) or _TrackMemory(t, (0.0, 0.0), "vehicle", float("nan"))
                events.append(self._event(t, int(key), lane_id, failure, mem))
        return events

    def run(self, frames: Iterable[tuple[float, bool, list[TrackedBox]]]) -> Iterator[SpeedEvent]:
        for t, discontinuity, boxes in frames:
            yield from self.step(t, boxes, discontinuity)


__all__ = ["FailureReason", "SpeedEvent", "SpeedPipeline"]
