"""Pure-Python math core: no camera, AI, network or I/O dependencies."""

from .fit import windowed_velocity
from .gates import GateConfig, GateTracker, TrackState
from .speed import (
    displacement_speed,
    gate_speed,
    interpolate_crossing,
    kmh_to_mps,
    mps_to_kmh,
    path_length,
    path_speed,
    signed_longitudinal_velocity,
    speed_uncertainty,
)
from .types import (
    Direction,
    FailureReason,
    Gate,
    Method,
    Point2D,
    SpeedFailure,
    SpeedResult,
    TimedPoint,
)

__all__ = [
    "Direction", "FailureReason", "Gate", "GateConfig", "GateTracker", "Method", "Point2D",
    "SpeedFailure", "SpeedResult", "TimedPoint", "TrackState", "displacement_speed", "gate_speed",
    "interpolate_crossing", "kmh_to_mps", "mps_to_kmh", "path_length", "path_speed",
    "signed_longitudinal_velocity", "speed_uncertainty", "windowed_velocity",
]
