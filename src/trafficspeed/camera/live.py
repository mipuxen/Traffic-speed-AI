"""Live camera source with capture timestamps and a bounded frame queue.

Timing: the timestamp is taken with a monotonic clock immediately after
``grab()`` returns, before decoding. It approximates capture time; network
and driver buffering add an unknown but roughly constant latency, which
cancels in a two-gate time difference but not in jitter. It is never the
time at which inference runs. Sources that report their own timestamps
should be preferred once validated.

Memory: frames live only in a bounded queue; when the consumer is slower
than the camera, the oldest frame is dropped and counted. Nothing is written
to disk.

Continuity: each frame carries the capture generation (incremented on every
reconnect). The consumer marks a discontinuity when the generation changes or
when the gap since the previously *delivered* frame exceeds ``max_gap_s``. This
survives queue overflow, which may drop the frame the producer had flagged.
"""

from __future__ import annotations

import queue
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field, replace

import numpy as np

from ..video.reader import VideoFrame
from .endpoints import CameraEndpoint


class CaptureLike:
    """Subset of cv2.VideoCapture used here (lets tests inject a fake)."""

    def isOpened(self) -> bool: ...  # noqa: N802
    def grab(self) -> bool: ...
    def retrieve(self) -> tuple[bool, np.ndarray | None]: ...
    def release(self) -> None: ...


@dataclass
class SourceStats:
    captured: int = 0
    dropped: int = 0
    reconnects: int = 0
    failures: int = 0
    stop_reason: str = ""
    intervals: list[float] = field(default_factory=list)

    def capture_fps(self) -> float | None:
        if len(self.intervals) < 2:
            return None
        mean = sum(self.intervals) / len(self.intervals)
        return 1.0 / mean if mean > 0 else None


def opencv_opener(target: int | CameraEndpoint) -> Callable[[], CaptureLike]:
    def open_capture() -> CaptureLike:
        import cv2

        source = target if isinstance(target, int) else target.url
        cap = cv2.VideoCapture(source)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # keep driver-side buffering small
        return cap

    return open_capture


class LiveSource:
    def __init__(
        self,
        open_capture: Callable[[], CaptureLike],
        queue_size: int = 4,
        max_gap_s: float = 0.5,
        max_reconnects: int = 5,
        reconnect_delay_s: float = 1.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if queue_size < 1:
            raise ValueError("queue_size must be >= 1")
        self._open = open_capture
        self._queue: queue.Queue = queue.Queue(maxsize=queue_size)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.max_gap_s = max_gap_s
        self.max_reconnects = max_reconnects
        self.reconnect_delay_s = reconnect_delay_s
        self.clock = clock
        self.stats = SourceStats()
        self._generation = 0

    def _put(self, item) -> None:
        while True:
            try:
                self._queue.put_nowait(item)
                return
            except queue.Full:
                try:
                    self._queue.get_nowait()
                    self.stats.dropped += 1
                except queue.Empty:
                    pass

    def _run(self) -> None:
        t0 = None
        t_prev = None
        index = 0
        reconnect_pending = False
        while not self._stop.is_set():
            cap = self._open()
            if not cap.isOpened():
                self.stats.failures += 1
                if self.stats.failures > self.max_reconnects:
                    self.stats.stop_reason = "could not open camera"
                    break
                self._stop.wait(self.reconnect_delay_s)
                continue
            try:
                while not self._stop.is_set():
                    if not cap.grab():
                        break
                    t_now = self.clock()
                    ok, image = cap.retrieve()
                    if not ok or image is None:
                        break
                    if t0 is None:
                        t0 = t_now
                    t = t_now - t0
                    if t_prev is not None and t <= t_prev:
                        continue
                    gap = (t - t_prev) if t_prev is not None else 0.0
                    if t_prev is not None and not reconnect_pending:
                        self.stats.intervals.append(gap)
                        del self.stats.intervals[:-300]
                    discontinuity = reconnect_pending or gap > self.max_gap_s
                    self._put((self._generation, VideoFrame(index, t, image, discontinuity)))
                    reconnect_pending = False
                    self.stats.captured += 1
                    t_prev = t
                    index += 1
            finally:
                cap.release()
            if self._stop.is_set():
                break
            self.stats.reconnects += 1
            if self.stats.reconnects > self.max_reconnects:
                self.stats.stop_reason = "too many reconnects"
                break
            reconnect_pending = True  # tracks must be reset after a reconnect
            self._generation += 1
            self._stop.wait(self.reconnect_delay_s)
        self._put(None)  # end-of-stream marker

    def start(self) -> "LiveSource":
        self._thread = threading.Thread(target=self._run, name="camera-capture", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=5)
        while not self._queue.empty():  # release frames from memory
            self._queue.get_nowait()

    def frames(self, timeout_s: float = 5.0) -> Iterator[VideoFrame]:
        last_generation = None
        last_t = None
        while True:
            try:
                item = self._queue.get(timeout=timeout_s)
            except queue.Empty:
                self.stats.stop_reason = self.stats.stop_reason or "no frames within timeout"
                return
            if item is None:
                return
            generation, frame = item
            discontinuity = (
                frame.discontinuity
                or (last_generation is not None and generation != last_generation)
                or (last_t is not None and frame.t - last_t > self.max_gap_s)
            )
            last_generation, last_t = generation, frame.t
            yield replace(frame, discontinuity=discontinuity) if discontinuity != frame.discontinuity else frame

    def __enter__(self) -> "LiveSource":
        return self.start()

    def __exit__(self, *exc) -> None:
        self.stop()
