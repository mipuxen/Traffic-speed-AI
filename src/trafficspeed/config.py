"""Site configuration: gates, measured distances and timing assumptions.

Loaded from a local JSON file. Contains no location metadata by design.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

from .speed.image_gates import GateLine, segments_overlap


@dataclass(frozen=True)
class LaneConfig:
    lane_id: str
    distance_m: float  # independently measured distance between gate A and gate B along the lane
    gate_a: GateLine
    gate_b: GateLine
    sigma_d_m: float = 0.0


@dataclass(frozen=True)
class SiteConfig:
    calibration_version: str
    lanes: tuple[LaneConfig, ...]
    sigma_t_s: float = 0.02  # per-crossing timing error (detection jitter + interpolation)
    max_traversal_s: float = 10.0
    max_jump_px: float = 150.0  # contact-point jump treated as a track discontinuity
    gate_margin_px: float = 3.0  # a side change counts only once the point is this far past the line
    max_frame_gap_s: float = 0.5
    min_speed_kmh: float = 1.0
    max_speed_kmh: float = 250.0  # above this, report IMPLAUSIBLE instead of clipping
    extra: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.lanes:
            raise ValueError("at least one lane is required")
        ids = [lane.lane_id for lane in self.lanes]
        if len(set(ids)) != len(ids):
            raise ValueError("lane ids must be unique")
        for lane in self.lanes:
            if not (math.isfinite(lane.distance_m) and lane.distance_m > 0):
                raise ValueError(f"lane {lane.lane_id}: distance_m must be positive")
            if lane.sigma_d_m < 0:
                raise ValueError(f"lane {lane.lane_id}: sigma_d_m must be nonnegative")
        for i, a in enumerate(self.lanes):
            for b in self.lanes[i + 1 :]:
                for ga in (a.gate_a, a.gate_b):
                    for gb in (b.gate_a, b.gate_b):
                        if segments_overlap(ga, gb):
                            raise ValueError(
                                f"gates of lanes {a.lane_id!r} and {b.lane_id!r} intersect or overlap; "
                                "a vehicle could be measured in both lanes"
                            )
        for name in ("sigma_t_s", "max_traversal_s", "max_jump_px", "max_frame_gap_s", "gate_margin_px"):
            value = getattr(self, name)
            if not (math.isfinite(value) and value >= 0):
                raise ValueError(f"{name} must be finite and nonnegative")


def _gate(raw) -> GateLine:
    (x1, y1), (x2, y2) = raw
    return GateLine((float(x1), float(y1)), (float(x2), float(y2)))


def load_site_config(path: str | Path) -> SiteConfig:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    lanes = tuple(
        LaneConfig(
            lane_id=str(lane["lane_id"]),
            distance_m=float(lane["distance_m"]),
            gate_a=_gate(lane["gate_a"]),
            gate_b=_gate(lane["gate_b"]),
            sigma_d_m=float(lane.get("sigma_d_m", 0.0)),
        )
        for lane in data["lanes"]
    )
    known = {k for k in SiteConfig.__dataclass_fields__ if k not in ("lanes", "extra")}
    options = {k: data[k] for k in known if k in data}
    if "calibration_version" not in options:
        raise ValueError("calibration_version is required")
    return SiteConfig(lanes=lanes, **options)
