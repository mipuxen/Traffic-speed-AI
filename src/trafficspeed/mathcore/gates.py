"""Bidirectional two-gate state machine.

Each temporary track moves WAITING -> FIRST_GATE -> COMPLETE, or to INVALID.
Either gate may be crossed first. Track IDs are session-local and never persisted.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum

from .speed import gate_speed
from .types import Direction, FailureReason, Gate, SpeedFailure, SpeedResult


class TrackState(Enum):
    WAITING = "WAITING"
    FIRST_GATE = "FIRST_GATE"
    COMPLETE = "COMPLETE"
    INVALID = "INVALID"


@dataclass(frozen=True)
class GateConfig:
    """One lane's calibrated gate pair.

    distance_m: independently measured gate distance along the lane trajectory.
    sigma_d_m: 1-sigma error of that distance.
    sigma_t_s: 1-sigma timing error of each single crossing; for two independent
        crossings the interval error is sqrt(2) * sigma_t_s.
    max_gap_s: longest allowed time between the two crossings.
    hysteresis_s: re-crossings of the same gate within this window are jitter.
    """

    lane_id: str
    distance_m: float
    calibration_version: str
    sigma_d_m: float = 0.0
    sigma_t_s: float = 0.0
    max_gap_s: float = 10.0
    hysteresis_s: float = 0.2


@dataclass
class _Track:
    state: TrackState = TrackState.WAITING
    first_gate: Gate | None = None
    first_t: float = math.nan
    last_t: float = math.nan


class GateTracker:
    """Turns gate-crossing events into at most one speed per valid traversal."""

    def __init__(self, config: GateConfig) -> None:
        self.config = config
        self._tracks: dict[str, _Track] = {}

    def state(self, track_id: str) -> TrackState:
        track = self._tracks.get(track_id)
        return track.state if track else TrackState.WAITING

    def _invalidate(self, track_id: str, reason: FailureReason, detail: str = "") -> SpeedFailure:
        self._tracks[track_id] = _Track(state=TrackState.INVALID)
        return SpeedFailure(reason, detail)

    def is_pending(self, track_id: str) -> bool:
        track = self._tracks.get(track_id)
        return track is not None and track.state is TrackState.FIRST_GATE

    def forget(self, track_id: str, reason: FailureReason = FailureReason.TRACK_LOST) -> SpeedFailure | None:
        """Drop all state for a track. Returns a failure if a traversal was pending."""
        track = self._tracks.pop(track_id, None)
        if track is not None and track.state is TrackState.FIRST_GATE:
            return SpeedFailure(reason)
        return None

    def mark_discontinuity(self, track_id: str) -> SpeedFailure | None:
        """Call when the tracker reports an ID switch or the video has a gap."""
        track = self._tracks.get(track_id)
        if track and track.state is TrackState.FIRST_GATE:
            return self._invalidate(track_id, FailureReason.ID_SWITCH)
        self._tracks.pop(track_id, None)
        return None

    def observe(
        self,
        track_id: str,
        gate: Gate,
        t: float,
        lane_id: str,
        calibration_version: str,
    ) -> SpeedResult | SpeedFailure | None:
        """Record a crossing (time already interpolated). Returns a result, a failure, or None (still waiting)."""
        cfg = self.config
        if not math.isfinite(t):
            return SpeedFailure(FailureReason.NON_FINITE)
        if calibration_version != cfg.calibration_version:
            return self._invalidate(track_id, FailureReason.STALE_CALIBRATION, calibration_version)
        if lane_id != cfg.lane_id:
            return self._invalidate(track_id, FailureReason.LANE_MISMATCH, lane_id)

        track = self._tracks.get(track_id)
        if track is None or track.state in (TrackState.COMPLETE, TrackState.INVALID, TrackState.WAITING):
            # A new traversal starts; a completed or invalid track may legitimately cross again later.
            if track is not None and track.state is not TrackState.WAITING and t - track.last_t <= cfg.hysteresis_s:
                return None  # jitter on the gate just passed
            self._tracks[track_id] = _Track(TrackState.FIRST_GATE, gate, t, t)
            return None

        # FIRST_GATE
        if t <= track.last_t:
            return self._invalidate(track_id, FailureReason.NON_INCREASING_TIME)
        if gate is track.first_gate:
            if t - track.last_t <= cfg.hysteresis_s:
                track.last_t = t
                return None  # jitter: same gate re-crossed within hysteresis
            return self._invalidate(track_id, FailureReason.U_TURN)
        if t - track.first_t > cfg.max_gap_s:
            return self._invalidate(track_id, FailureReason.MISSING_GATE, "gap exceeds max_gap_s")

        direction = Direction.A_TO_B if track.first_gate is Gate.A else Direction.B_TO_A
        result = gate_speed(
            cfg.distance_m,
            track.first_t,
            t,
            sigma_d_m=cfg.sigma_d_m,
            sigma_dt_s=math.sqrt(2.0) * cfg.sigma_t_s,
            direction=direction,
        )
        self._tracks[track_id] = _Track(TrackState.COMPLETE, None, track.first_t, t)
        return result

    def expire(self, now: float) -> list[tuple[str, SpeedFailure]]:
        """Report and drop tracks that crossed one gate but never the other."""
        expired = []
        for track_id, track in list(self._tracks.items()):
            if track.state is TrackState.FIRST_GATE and now - track.first_t > self.config.max_gap_s:
                expired.append((track_id, SpeedFailure(FailureReason.MISSING_GATE)))
                del self._tracks[track_id]
        return expired
