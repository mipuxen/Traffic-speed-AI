"""Turns tracked boxes over time into speed events using the math core.

Detector- and tracker-agnostic: it consumes (t, discontinuity, boxes) per frame,
so it can be tested with synthetic tracks.

Gate crossings use spatial hysteresis. A track has a confirmed side of each
gate line. A crossing time is interpolated where the contact point crosses the
line, but it is only reported once the point is at least ``gate_margin_px``
past the line on the new side. Touching the line and retreating, or jitter
inside the margin band, never produces a crossing. All crossings found within
one frame interval (several gates, several lanes) are processed in time order.

A track is bound to the lane of its first crossing until that traversal ends.
Any loss of continuity (track gap, ID switch, stream discontinuity) drops all
per-track state, so a reused ID can never bridge two different vehicles.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field

from ..config import LaneConfig, SiteConfig
from ..mathcore import (
    FailureReason,
    Gate,
    GateConfig,
    GateTracker,
    Point2D,
    SpeedFailure,
    SpeedResult,
    TimedPoint,
    interpolate_crossing,
    windowed_velocity,
)
from ..tracking.bytetrack import TrackedBox
from .image_gates import GateLine

Point = tuple[float, float]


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
class _GateSide:
    side: int = 0  # +1 / -1 once confirmed, 0 while unknown
    candidate_t: float | None = None  # zero-crossing time awaiting confirmation


@dataclass
class _Track:
    t: float
    point: Point
    class_name: str
    confidence: float
    lane_id: str | None = None  # lane of the pending traversal
    sides: dict[tuple[str, Gate], _GateSide] = field(default_factory=dict)
    world: list[TimedPoint] = field(default_factory=list)


def _sign(v: float) -> int:
    return 1 if v > 0 else -1 if v < 0 else 0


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
        self._lane_trackers = {
            lane.lane_id: GateTracker(
                GateConfig(
                    lane_id=lane.lane_id,
                    distance_m=lane.distance_m,
                    calibration_version=site.calibration_version,
                    sigma_d_m=lane.sigma_d_m,
                    sigma_t_s=site.sigma_t_s,
                    max_gap_s=site.max_traversal_s,
                    hysteresis_s=0.0,  # jitter is handled spatially by gate_margin_px
                )
            )
            for lane in site.lanes
        }
        self._tracks: dict[int, _Track] = {}
        self.evicted: list[int] = []  # track IDs whose state was dropped in the last step()

    # ------------------------------------------------------------------ state

    @staticmethod
    def _key(track_id: int) -> str:
        return str(track_id)

    def _drop(self, t: float, track_id: int, reason: FailureReason, events: list[SpeedEvent]) -> None:
        """Forget everything about a track; report a failure for any pending traversal."""
        track = self._tracks.pop(track_id, None)
        for lane_id, tracker in self._lane_trackers.items():
            failure = tracker.forget(self._key(track_id), reason)
            if failure is not None:
                events.append(self._event(t, track_id, lane_id, failure, track))
        self.evicted.append(track_id)

    def reset(self, t: float, events: list[SpeedEvent]) -> None:
        """Stream discontinuity: no track may span it."""
        for track_id in list(self._tracks):
            self._drop(t, track_id, FailureReason.TRACK_LOST, events)

    # -------------------------------------------------------------- crossings

    def _gate_crossing(self, side: _GateSide, line: GateLine, p0: Point, t0: float, p1: Point, t1: float) -> float | None:
        """Update one gate's side state for motion p0 -> p1. Return a confirmed crossing time."""
        margin = self.site.gate_margin_px
        q0, q1 = line.signed_distance(p0), line.signed_distance(p1)
        s1 = _sign(q1)
        if side.side == 0:
            if abs(q1) >= margin and s1 != 0:
                side.side = s1
            return None
        s = side.side
        if s1 == s:
            side.candidate_t = None  # back on the confirmed side: any touch is void
            return None
        if s1 == -s and _sign(q0) != -s:
            # Moved from the confirmed side (or the line) to the other side in this interval.
            alpha = q0 / (q0 - q1)
            x = (p0[0] + alpha * (p1[0] - p0[0]), p0[1] + alpha * (p1[1] - p0[1]))
            if 0.0 <= line.along(x) <= 1.0:
                t_cross = interpolate_crossing(q0, q1, t0, t1)
                side.candidate_t = None if isinstance(t_cross, SpeedFailure) else t_cross
            else:
                side.candidate_t = None  # passed beside the gate, not through it
        if s1 == -s and abs(q1) >= margin:
            side.side = s1
            t_cross, side.candidate_t = side.candidate_t, None
            return t_cross
        return None

    def _crossings(self, track: _Track, p1: Point, t1: float) -> list[tuple[float, LaneConfig, Gate]]:
        found = []
        for lane in self.site.lanes:
            for gate, line in ((Gate.A, lane.gate_a), (Gate.B, lane.gate_b)):
                side = track.sides.setdefault((lane.lane_id, gate), _GateSide())
                t_cross = self._gate_crossing(side, line, track.point, track.t, p1, t1)
                if t_cross is not None:
                    found.append((t_cross, lane, gate))
        found.sort(key=lambda c: c[0])
        return found

    def _init_sides(self, track: _Track) -> None:
        for lane in self.site.lanes:
            for gate, line in ((Gate.A, lane.gate_a), (Gate.B, lane.gate_b)):
                side = _GateSide()
                q = line.signed_distance(track.point)
                if abs(q) >= self.site.gate_margin_px:
                    side.side = _sign(q)
                track.sides[(lane.lane_id, gate)] = side

    # ------------------------------------------------------------ world fit

    def _record_world(self, track: _Track, t: float, point: Point) -> None:
        if self.calibration is None:
            return
        xy = self.calibration.image_to_world([point])[0]
        if not (math.isfinite(xy[0]) and math.isfinite(xy[1])):
            track.world.clear()  # left the validated region: no continuous metric history
            return
        if track.world and t <= track.world[-1].t:
            return
        track.world.append(TimedPoint(t, Point2D(float(xy[0]), float(xy[1]))))
        cutoff = t - 2.0 * self.site.max_traversal_s
        while track.world and track.world[0].t < cutoff:
            track.world.pop(0)

    def _crosscheck(self, track: _Track, t_first: float, t_cross: float) -> tuple[float | None, float | None]:
        """Road-plane fit over the samples that bracket the traversal [t_first, t_cross]."""
        samples = track.world
        if len(samples) < 3 or not t_first < t_cross:
            return None, None
        lo = max((i for i, s in enumerate(samples) if s.t <= t_first), default=None)
        hi = min((i for i, s in enumerate(samples) if s.t >= t_cross), default=None)
        if lo is None or hi is None:
            return None, None  # metric history does not cover the whole traversal
        window = samples[lo : hi + 1]
        result = windowed_velocity(window, window[-1].t - window[0].t, self.position_sigma_m)
        if isinstance(result, SpeedResult):
            return round(result.kmh, 2), round(result.sigma_kmh, 2)
        return None, None

    # ---------------------------------------------------------------- events

    def _event(self, t: float, track_id: int, lane_id: str, outcome, track: _Track | None) -> SpeedEvent:
        confidence = track.confidence if track is not None else math.nan
        common = dict(
            t=t,
            track_id=track_id,
            lane_id=lane_id,
            class_name=track.class_name if track is not None else "vehicle",
            class_confidence=None if math.isnan(confidence) else round(confidence, 3),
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

    def _observe(self, track_id: int, track: _Track, t_cross: float, lane: LaneConfig, gate: Gate) -> SpeedEvent | None:
        key = self._key(track_id)
        if track.lane_id is not None and track.lane_id != lane.lane_id:
            # Lane change during a traversal: the measured distance no longer applies.
            bound = track.lane_id
            track.lane_id = None
            failure = self._lane_trackers[bound].forget(key, FailureReason.LANE_MISMATCH)
            if failure is not None:
                return self._event(t_cross, track_id, bound, failure, track)
            return None
        tracker = self._lane_trackers[lane.lane_id]
        outcome = tracker.observe(key, gate, t_cross, lane.lane_id, self.site.calibration_version)
        track.lane_id = lane.lane_id if tracker.is_pending(key) else None
        if outcome is None:
            return None
        event = self._event(t_cross, track_id, lane.lane_id, outcome, track)
        if isinstance(outcome, SpeedResult) and outcome.speed_mps > 0:
            t_first = t_cross - lane.distance_m / outcome.speed_mps
            kmh, sigma = self._crosscheck(track, t_first, t_cross)
            if kmh is not None:
                event = SpeedEvent(**{**event.__dict__, "crosscheck_kmh": kmh, "crosscheck_sigma_kmh": sigma})
        return event

    # ------------------------------------------------------------------ step

    def step(self, t: float, boxes: Iterable[TrackedBox], discontinuity: bool = False) -> list[SpeedEvent]:
        events: list[SpeedEvent] = []
        self.evicted = []
        if discontinuity:
            self.reset(t, events)
        seen = set()
        for box in boxes:
            seen.add(box.track_id)
            point = box.road_contact
            track = self._tracks.get(box.track_id)
            if track is not None:
                if t <= track.t:
                    continue  # duplicate or out-of-order frame for this track
                if t - track.t > self.site.max_frame_gap_s:
                    self._drop(t, box.track_id, FailureReason.TRACK_LOST, events)
                    track = None
                elif math.hypot(point[0] - track.point[0], point[1] - track.point[1]) > self.site.max_jump_px:
                    self._drop(t, box.track_id, FailureReason.ID_SWITCH, events)
                    track = None
            if track is None:
                track = _Track(t, point, box.class_name, box.confidence)
                self._init_sides(track)
                self._record_world(track, t, point)
                self._tracks[box.track_id] = track
                continue
            crossings = self._crossings(track, point, t)
            track.t, track.point = t, point
            track.class_name, track.confidence = box.class_name, box.confidence
            self._record_world(track, t, point)
            for t_cross, lane, gate in crossings:
                event = self._observe(box.track_id, track, t_cross, lane, gate)
                if event is not None:
                    events.append(event)
        # Tracks unseen for longer than the frame-gap limit are lost.
        for track_id, track in list(self._tracks.items()):
            if track_id not in seen and t - track.t > self.site.max_frame_gap_s:
                self._drop(t, track_id, FailureReason.TRACK_LOST, events)
        for lane_id, tracker in self._lane_trackers.items():
            for key, failure in tracker.expire(t):
                track = self._tracks.get(int(key))
                if track is not None and track.lane_id == lane_id:
                    track.lane_id = None
                events.append(self._event(t, int(key), lane_id, failure, track))
        return events

    def run(self, frames: Iterable[tuple[float, bool, list[TrackedBox]]]) -> Iterator[SpeedEvent]:
        for t, discontinuity, boxes in frames:
            yield from self.step(t, boxes, discontinuity)


__all__ = ["FailureReason", "SpeedEvent", "SpeedPipeline"]
