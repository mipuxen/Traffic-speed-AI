"""Tracker interface and a ByteTrack adapter (Roboflow trackers, Apache-2.0).

Track IDs are session-local temporary integers and are never persisted.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from ..detection.base import Detections


@dataclass(frozen=True)
class TrackedBox:
    track_id: int
    xyxy: tuple[float, float, float, float]
    confidence: float
    class_name: str

    @property
    def road_contact(self) -> tuple[float, float]:
        """Bottom-centre of the box: an approximation of the road-contact point.

        Its error depends on viewpoint (front, rear, side) and box quality.
        """
        x1, _, x2, y2 = self.xyxy
        return ((x1 + x2) / 2.0, y2)


class Tracker(Protocol):
    def update(self, detections: Detections, t: float) -> list[TrackedBox]: ...

    def reset(self) -> None: ...


class ByteTrackAdapter:
    def __init__(self, frame_rate: float = 30.0, lost_track_buffer: int = 30, **kwargs) -> None:
        from trackers import ByteTrackTracker

        self._kwargs = dict(frame_rate=frame_rate, lost_track_buffer=lost_track_buffer, **kwargs)
        self._tracker = ByteTrackTracker(**self._kwargs)

    def reset(self) -> None:
        self._tracker.reset()

    def update(self, detections: Detections, t: float) -> list[TrackedBox]:
        import supervision as sv

        if len(detections):
            names = sorted(set(detections.class_name))
            class_id = np.array([names.index(n) for n in detections.class_name], dtype=int)
            sv_dets = sv.Detections(
                xyxy=detections.xyxy.astype(np.float32),
                confidence=detections.confidence.astype(np.float32),
                class_id=class_id,
                data={"class_name": np.array(detections.class_name)},
            )
        else:
            sv_dets = sv.Detections.empty()
        tracked = self._tracker.update(sv_dets, timestamp=t)
        out = []
        if tracked.tracker_id is None:
            return out
        for i, tid in enumerate(tracked.tracker_id):
            if tid is None or int(tid) < 0:
                continue  # not yet confirmed
            name = str(tracked.data["class_name"][i]) if "class_name" in tracked.data else "vehicle"
            conf = float(tracked.confidence[i]) if tracked.confidence is not None else float("nan")
            out.append(TrackedBox(int(tid), tuple(float(v) for v in tracked.xyxy[i]), conf, name))
        return out
