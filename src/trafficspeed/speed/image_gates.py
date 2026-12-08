"""Image-space gate lines for the two-gate method.

Each gate is a painted or marked line on the road whose real-world separation
D along the lane is measured independently (tape, survey). Because both gates
are physical lines, crossing times can be found in image space without a
homography; scale enters only through the measured D.
Pure Python: no numpy, camera or AI dependencies.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

Point = tuple[float, float]


@dataclass(frozen=True)
class GateLine:
    p1: Point
    p2: Point

    def __post_init__(self) -> None:
        if not all(math.isfinite(v) for v in (*self.p1, *self.p2)):
            raise ValueError("non-finite gate coordinate")
        if self.length() == 0.0:
            raise ValueError("gate endpoints must differ")

    def length(self) -> float:
        return math.hypot(self.p2[0] - self.p1[0], self.p2[1] - self.p1[1])

    def signed_distance(self, p: Point) -> float:
        """Signed perpendicular distance in pixels (positive on the left of p1 -> p2)."""
        dx, dy = self.p2[0] - self.p1[0], self.p2[1] - self.p1[1]
        return (dx * (p[1] - self.p1[1]) - dy * (p[0] - self.p1[0])) / self.length()

    def along(self, p: Point) -> float:
        """Projection parameter of p on the segment: 0 at p1, 1 at p2."""
        dx, dy = self.p2[0] - self.p1[0], self.p2[1] - self.p1[1]
        return ((p[0] - self.p1[0]) * dx + (p[1] - self.p1[1]) * dy) / (dx * dx + dy * dy)


def segment_crossing(gate: GateLine, a: Point, b: Point) -> tuple[float, float] | None:
    """If the motion segment a -> b crosses the gate segment, return (q0, q1).

    A crossing needs a sign change (or touching zero) of the signed distance
    and the intersection point must lie within the gate's extent. Motion that
    stays exactly on the line (q0 == q1 == 0) is not a crossing.
    """
    q0, q1 = gate.signed_distance(a), gate.signed_distance(b)
    if q0 == 0.0 and q1 == 0.0:
        return None
    if q0 * q1 > 0.0:
        return None
    if q0 == 0.0:
        return None  # crossing was counted when arriving on the line
    alpha = q0 / (q0 - q1)
    x = (a[0] + alpha * (b[0] - a[0]), a[1] + alpha * (b[1] - a[1]))
    if not 0.0 <= gate.along(x) <= 1.0:
        return None
    return q0, q1
