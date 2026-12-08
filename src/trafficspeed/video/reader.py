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


class _Timeline:
    """Turns raw (pts, time_base) pairs into relative seconds, never fabricating time.

    - A missing PTS or time base raises TimebaseError (no nominal-FPS fallback).
    - A duplicate or slightly earlier timestamp (decoder reordering, repeated
      frame) is skipped: ``next`` returns None and the first observation wins.
    - A backward jump larger than ``max_gap_s`` is a clock reset. It raises
      TimebaseError, because no relative time can honestly span it.
    - A forward gap larger than ``max_gap_s`` marks a discontinuity.
    """

    def __init__(self, max_gap_s: float) -> None:
        self.max_gap_s = max_gap_s
        self.t_origin: float | None = None
        self.t_prev: float | None = None

    def next(self, pts, time_base, index: int) -> tuple[float, bool] | None:
        if pts is None:
            raise TimebaseError(f"frame {index} has no PTS")
        if time_base is None:
            raise TimebaseError(f"frame {index} has no time base")
        t_abs = float(pts * time_base)
        if self.t_origin is None:
            self.t_origin = t_abs
        t = t_abs - self.t_origin
        if self.t_prev is not None and t <= self.t_prev:
            if self.t_prev - t > self.max_gap_s:
                raise TimebaseError(f"frame {index}: timestamp went back {self.t_prev - t:.3f} s (clock reset)")
            return None
        gap = t - self.t_prev if self.t_prev is not None else 0.0
        self.t_prev = t
        return t, gap > self.max_gap_s


def _local_file(path: str | Path) -> str:
    """Return an FFmpeg ``file:`` URL for an existing regular local file.

    Without the ``file:`` prefix FFmpeg would interpret names such as
    ``rtsp://...``, ``http://...``, ``concat:`` or ``pipe:`` as protocols.
    """
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(p)
    return "file:" + str(p.resolve())


def probe(path: str | Path) -> VideoInfo:
    import av

    with av.open(_local_file(path)) as container:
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

    Each frame's own time base is used (falling back to the stream's), since
    decoded frames may carry a different time base than the container stream.
    See ``_Timeline`` for duplicate, gap and reset handling.
    """
    import av

    url = _local_file(path)
    with av.open(url) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        timeline = _Timeline(max_gap_s)
        index = 0
        for decoded, frame in enumerate(container.decode(stream)):
            time_base = frame.time_base if frame.time_base is not None else stream.time_base
            step = timeline.next(frame.pts, time_base, decoded)
            if step is None:
                continue
            t, discontinuity = step
            yield VideoFrame(index=index, t=t, image=frame.to_ndarray(format="bgr24"), discontinuity=discontinuity)
            index += 1
            if max_frames is not None and index >= max_frames:
                return
