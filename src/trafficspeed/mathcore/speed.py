"""Pure speed formulas. No camera, AI, network or I/O dependencies."""

from __future__ import annotations

import math
from collections.abc import Sequence

from .types import (
    Direction,
    FailureReason,
    Method,
    SpeedFailure,
    SpeedResult,
    TimedPoint,
)


def mps_to_kmh(v_mps: float) -> float:
    return v_mps * 3.6


def kmh_to_mps(v_kmh: float) -> float:
    return v_kmh / 3.6


def speed_uncertainty(distance_m: float, dt_s: float, sigma_d_m: float, sigma_dt_s: float) -> float:
    """1-sigma speed uncertainty in m/s for v = D / dt, independent small errors.

    sigma_v = hypot(sigma_D / dt, D * sigma_dt / dt**2), evaluated as
    hypot(sigma_D, v * sigma_dt) / dt with v = D / dt so that dt**2 is never
    formed (it underflows to zero for very small dt).
    """
    v = distance_m / dt_s
    return math.hypot(sigma_d_m, v * sigma_dt_s) / dt_s


def gate_speed(
    distance_m: float,
    t_first: float,
    t_second: float,
    sigma_d_m: float = 0.0,
    sigma_dt_s: float = 0.0,
    direction: Direction | None = None,
) -> SpeedResult | SpeedFailure:
    """Average speed between two gates crossed at chronological times t_first < t_second."""
    if not all(math.isfinite(v) for v in (distance_m, t_first, t_second, sigma_d_m, sigma_dt_s)):
        return SpeedFailure(FailureReason.NON_FINITE)
    if distance_m <= 0.0:
        return SpeedFailure(FailureReason.INVALID_DISTANCE, f"distance_m={distance_m}")
    if sigma_d_m < 0.0 or sigma_dt_s < 0.0:
        return SpeedFailure(FailureReason.NEGATIVE_UNCERTAINTY)
    dt = t_second - t_first
    if dt <= 0.0:
        return SpeedFailure(FailureReason.NON_INCREASING_TIME, f"dt={dt}")
    speed = distance_m / dt
    sigma = speed_uncertainty(distance_m, dt, sigma_d_m, sigma_dt_s)
    if not (math.isfinite(speed) and math.isfinite(sigma)):
        return SpeedFailure(FailureReason.NON_FINITE, "speed overflow")
    return SpeedResult(
        speed_mps=speed,
        sigma_mps=sigma,
        method=Method.TWO_GATE,
        direction=direction,
    )


def interpolate_crossing(q0: float, q1: float, t0: float, t1: float) -> float | SpeedFailure:
    """Time at which signed gate distance q crosses zero, assuming linear motion over [t0, t1].

    alpha = q0 / (q0 - q1); t = t0 + alpha * (t1 - t0).
    A sample exactly on the line (q0 == 0) crosses at t0.
    """
    if not all(math.isfinite(v) for v in (q0, q1, t0, t1)):
        return SpeedFailure(FailureReason.NON_FINITE)
    if t1 <= t0:
        return SpeedFailure(FailureReason.NON_INCREASING_TIME)
    if q0 == q1:
        if q0 == 0.0:
            return t0
        return SpeedFailure(FailureReason.NO_CROSSING, "no motion across gate")
    alpha = q0 / (q0 - q1)
    if not 0.0 <= alpha <= 1.0:
        return SpeedFailure(FailureReason.NO_CROSSING, f"alpha={alpha}")
    return t0 + alpha * (t1 - t0)


def _validate_track(points: Sequence[TimedPoint]) -> SpeedFailure | None:
    if len(points) < 2:
        return SpeedFailure(FailureReason.TOO_FEW_POINTS)
    for prev, cur in zip(points, points[1:]):
        if cur.t <= prev.t:
            return SpeedFailure(FailureReason.NON_INCREASING_TIME)
    return None


def path_length(points: Sequence[TimedPoint]) -> float:
    """Sum of segment lengths in meters. Noise inflates this; smooth first."""
    return math.fsum(
        math.hypot(b.point.x - a.point.x, b.point.y - a.point.y) for a, b in zip(points, points[1:])
    )


def path_speed(points: Sequence[TimedPoint]) -> SpeedResult | SpeedFailure:
    """Average scalar speed = path length / elapsed time (relative timestamps)."""
    failure = _validate_track(points)
    if failure is not None:
        return failure
    elapsed = points[-1].t - points[0].t
    return SpeedResult(path_length(points) / elapsed, 0.0, Method.PATH_LENGTH)


def displacement_speed(points: Sequence[TimedPoint]) -> SpeedResult | SpeedFailure:
    """Displacement magnitude / elapsed time. Equals average speed only for straight, non-reversing travel."""
    failure = _validate_track(points)
    if failure is not None:
        return failure
    a, b = points[0].point, points[-1].point
    elapsed = points[-1].t - points[0].t
    return SpeedResult(math.hypot(b.x - a.x, b.y - a.y) / elapsed, 0.0, Method.DISPLACEMENT)


def signed_longitudinal_velocity(s1: float, s2: float, t1: float, t2: float) -> float | SpeedFailure:
    """(s2 - s1) / (t2 - t1) in m/s along a calibrated lane coordinate. Sign = configured direction."""
    if not all(math.isfinite(v) for v in (s1, s2, t1, t2)):
        return SpeedFailure(FailureReason.NON_FINITE)
    if t2 <= t1:
        return SpeedFailure(FailureReason.NON_INCREASING_TIME)
    return (s2 - s1) / (t2 - t1)
