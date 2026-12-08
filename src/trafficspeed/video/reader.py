"""Recorded-video reader that yields frames with decoded presentation timestamps.

Timestamps come from PTS * time_base, not from frame index / nominal FPS, so
variable-frame-rate files and dropped frames are handled correctly. Frames are
kept in memory only; nothing is written to disk.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np


class TimebaseError(RuntimeError):
    """Raised when a file has no usable presentation timestamps."""


@dataclass(frozen=True)
class VideoFrame:
    index: int
    t: float  # seconds since the first decoded frame
    image: np.ndarray  # H x W x 3, BGR, uint8
    discontinuity: bool  # True if the gap since the previous frame exceeded max_gap_s


@dataclass(frozen=True)
class VideoInfo:
    width: int
    height: int
    nominal_fps: float | None
    time_base: float
    codec: str


def probe(path: str | Path) -> VideoInfo:
    import av

    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        rate = stream.average_rate
        return VideoInfo(
            width=stream.codec_context.width,
            height=stream.codec_context.height,
            nominal_fps=float(rate) if rate else None,
            time_base=float(stream.time_base),
            codec=stream.codec_context.name,
        )


def read_frames(
    path: str | Path,
    max_gap_s: float = 0.5,
    max_frames: int | None = None,
) -> Iterator[VideoFrame]:
    """Decode frames in presentation order with relative PTS timestamps.

    Duplicate or non-increasing timestamps are dropped. A gap larger than
    ``max_gap_s`` marks the next frame as a discontinuity so callers can reset
    tracks. Frames without a PTS raise TimebaseError: speed would be unreliable.
    """
    import av

    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        time_base = stream.time_base
        if time_base is None:
            raise TimebaseError("video stream has no time base")
        t_origin = None
        t_prev = None
        index = 0
        for frame in container.decode(stream):
            pts = frame.pts
            if pts is None:
                raise TimebaseError(f"frame {index} has no PTS")
            t_abs = float(pts * time_base)
            if t_origin is None:
                t_origin = t_abs
            t = t_abs - t_origin
            if t_prev is not None and t <= t_prev:
                continue  # duplicate or reordered timestamp: never fabricate time
            gap = t - t_prev if t_prev is not None else 0.0
            yield VideoFrame(
                index=index,
                t=t,
                image=frame.to_ndarray(format="bgr24"),
                discontinuity=gap > max_gap_s,
            )
            t_prev = t
            index += 1
            if max_frames is not None and index >= max_frames:
                return
