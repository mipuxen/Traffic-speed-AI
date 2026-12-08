"""Immutable value types for the math core.

All internal quantities use SI units: meters, seconds, meters per second.
Conversion to km/h happens only at output via ``SpeedResult.kmh``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum

MPS_TO_KMH = 3.6


class Direction(Enum):
    """Travel direction between the two configured gates.

    A_TO_B / B_TO_A only map to "approaching" / "receding" when the camera
    geometry establishes that mapping; this module does not assume it.
    """

    A_TO_B = "A_TO_B"
    B_TO_A = "B_TO_A"


class Gate(Enum):
    A = "A"
    B = "B"


class FailureReason(Enum):
    NON_FINITE = "NON_FINITE"
    NON_INCREASING_TIME = "NON_INCREASING_TIME"
    INVALID_DISTANCE = "INVALID_DISTANCE"
    NEGATIVE_UNCERTAINTY = "NEGATIVE_UNCERTAINTY"
    NO_CROSSING = "NO_CROSSING"
    MISSING_GATE = "MISSING_GATE"
    U_TURN = "U_TURN"
    ID_SWITCH = "ID_SWITCH"
    LANE_MISMATCH = "LANE_MISMATCH"
    STALE_CALIBRATION = "STALE_CALIBRATION"
    TOO_FEW_POINTS = "TOO_FEW_POINTS"
    TRACK_LOST = "TRACK_LOST"


class Method(Enum):
    TWO_GATE = "TWO_GATE"
    PATH_LENGTH = "PATH_LENGTH"
    DISPLACEMENT = "DISPLACEMENT"
    LOCAL_FIT = "LOCAL_FIT"


def _require_finite(*values: float) -> None:
    for value in values:
        if not math.isfinite(value):
            raise ValueError(f"non-finite value: {value!r}")


@dataclass(frozen=True)
class Point2D:
    """A point on the calibrated road plane, in meters."""

    x: float
    y: float

    def __post_init__(self) -> None:
        _require_finite(self.x, self.y)


@dataclass(frozen=True)
class TimedPoint:
    """A road-plane point observed at time ``t`` seconds."""

    t: float
    point: Point2D

    def __post_init__(self) -> None:
        _require_finite(self.t)


@dataclass(frozen=True)
class SpeedResult:
    """A valid speed measurement. ``speed_mps`` is always nonnegative."""

    speed_mps: float
    sigma_mps: float
    method: Method
    direction: Direction | None = None
    window_s: float | None = None  # time span of the samples behind a LOCAL_FIT estimate

    @property
    def kmh(self) -> float:
        return self.speed_mps * MPS_TO_KMH

    @property
    def sigma_kmh(self) -> float:
        return self.sigma_mps * MPS_TO_KMH


@dataclass(frozen=True)
class SpeedFailure:
    """Why no speed could be produced. Never a fabricated zero."""

    reason: FailureReason
    detail: str = ""
