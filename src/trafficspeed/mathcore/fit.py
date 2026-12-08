"""Local least-squares velocity on calibrated road-plane samples.

Fits X(t) = a_x + v_x t and Y(t) = a_y + v_y t over a recent time window.
Averaging over a window suppresses per-frame jitter, which would otherwise
inflate a summed path length. The window duration is reported with the result
because it sets both the smoothing and the latency of the estimate.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

from .types import FailureReason, Method, SpeedFailure, SpeedResult, TimedPoint


def _slope(ts: Sequence[float], vs: Sequence[float]) -> tuple[float, float]:
    """Return (slope, residual sum of squares) of an ordinary least-squares line."""
    n = len(ts)
    t_mean = math.fsum(ts) / n
    v_mean = math.fsum(vs) / n
    sxx = math.fsum((t - t_mean) ** 2 for t in ts)
    sxy = math.fsum((t - t_mean) * (v - v_mean) for t, v in zip(ts, vs))
    slope = sxy / sxx
    ssr = math.fsum((v - (v_mean + slope * (t - t_mean))) ** 2 for t, v in zip(ts, vs))
    return slope, ssr


def windowed_velocity(
    samples: Sequence[TimedPoint],
    window_s: float,
    sigma_pos_m: float = 0.0,
    min_samples: int = 3,
) -> SpeedResult | SpeedFailure:
    """Speed from the samples within the last ``window_s`` seconds.

    Uncertainty: per-axis slope variance is sigma^2 / Sxx, where sigma is the
    larger of the stated position noise and the residual estimate
    sqrt(SSR / (n - 2)). Speed variance follows by the delta method. Valid for
    approximately constant velocity inside the window.
    """
    if not (math.isfinite(window_s) and window_s > 0):
        return SpeedFailure(FailureReason.NON_FINITE, "window_s must be positive")
    if sigma_pos_m < 0 or not math.isfinite(sigma_pos_m):
        return SpeedFailure(FailureReason.NEGATIVE_UNCERTAINTY)
    if not samples:
        return SpeedFailure(FailureReason.TOO_FEW_POINTS)
    for prev, cur in zip(samples, samples[1:]):
        if cur.t <= prev.t:
            return SpeedFailure(FailureReason.NON_INCREASING_TIME)
    t_end = samples[-1].t
    window = [s for s in samples if t_end - s.t <= window_s]
    if len(window) < max(min_samples, 3):
        return SpeedFailure(FailureReason.TOO_FEW_POINTS, f"{len(window)} samples in window")
    t0 = window[0].t
    ts = [s.t - t0 for s in window]  # relative time reduces cancellation
    vx, ssr_x = _slope(ts, [s.point.x for s in window])
    vy, ssr_y = _slope(ts, [s.point.y for s in window])
    n = len(window)
    t_mean = math.fsum(ts) / n
    sxx = math.fsum((t - t_mean) ** 2 for t in ts)
    dof = n - 2
    sigma_x = max(sigma_pos_m, math.sqrt(ssr_x / dof)) if dof > 0 else sigma_pos_m
    sigma_y = max(sigma_pos_m, math.sqrt(ssr_y / dof)) if dof > 0 else sigma_pos_m
    var_vx, var_vy = sigma_x**2 / sxx, sigma_y**2 / sxx
    speed = math.hypot(vx, vy)
    if speed > 0:
        sigma_v = math.sqrt((vx * vx * var_vx + vy * vy * var_vy)) / speed
    else:
        sigma_v = math.sqrt(var_vx + var_vy)
    return SpeedResult(speed, sigma_v, Method.LOCAL_FIT, window_s=ts[-1] - ts[0])
