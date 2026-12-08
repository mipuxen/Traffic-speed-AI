"""PTS-based timing on a synthetic variable-frame-rate video written to a temp dir."""

import tempfile
import unittest
from fractions import Fraction
from pathlib import Path

try:
    import av
    import numpy as np
except ImportError:  # pragma: no cover
    raise unittest.SkipTest("av/numpy not installed")

from trafficspeed.video.reader import TimebaseError, _local_file, _Timeline, probe, read_frames


def write_video(path, pts_ms):
    with av.open(str(path), "w") as out:
        stream = out.add_stream("mpeg4", rate=30)
        stream.width, stream.height, stream.pix_fmt = 64, 48, "yuv420p"
        stream.time_base = Fraction(1, 1000)
        stream.codec_context.time_base = Fraction(1, 1000)
        for i, pts in enumerate(pts_ms):
            frame = av.VideoFrame.from_ndarray(np.full((48, 64, 3), i % 255, np.uint8), format="rgb24")
            frame.pts = pts
            frame.time_base = Fraction(1, 1000)
            for packet in stream.encode(frame):
                out.mux(packet)
        for packet in stream.encode():
            out.mux(packet)


class VideoReaderTests(unittest.TestCase):
    def test_vfr_timestamps_and_gap(self):
        pts = [0, 33, 66, 133, 150, 1200, 1233]  # irregular, plus a 1.05 s gap
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "vfr.mp4"
            write_video(path, pts)
            frames = list(read_frames(path, max_gap_s=0.5))
        self.assertEqual([round(f.t * 1000) for f in frames], pts)
        self.assertEqual([f.discontinuity for f in frames], [False] * 5 + [True, False])
        self.assertEqual(frames[0].image.shape, (48, 64, 3))

    def test_missing_file(self):
        with self.assertRaises(FileNotFoundError):
            list(read_frames("/nonexistent/video.mp4"))


    def test_urls_and_protocols_are_not_opened(self):
        for name in ("rtsp://192.168.0.2/stream", "http://example.com/a.mp4", "concat:a.mp4|b.mp4", "pipe:0"):
            with self.assertRaises(FileNotFoundError):
                probe(name)
            with self.assertRaises(FileNotFoundError):
                list(read_frames(name))

    def test_local_file_is_forced_through_file_protocol(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "concat:x.mp4"  # a real file whose name looks like a protocol
            write_video(path, [0, 33, 66])
            self.assertTrue(_local_file(path).startswith("file:/"))
            self.assertEqual(len(list(read_frames(path))), 3)


def times(pts, time_base=Fraction(1, 1000), max_gap_s=0.5):
    timeline = _Timeline(max_gap_s)
    out = []
    for i, p in enumerate(pts):
        step = timeline.next(p, time_base, i)
        if step is not None:
            out.append((round(step[0], 6), step[1]))
    return out


class TimelineTests(unittest.TestCase):
    def test_frame_time_base_and_gap(self):
        # PTS in a 1/1000 time base must not be read with a 1/90000 stream time base.
        self.assertEqual(times([1000, 1033, 1066, 1666]),
                         [(0.0, False), (0.033, False), (0.066, False), (0.666, True)])

    def test_duplicate_keeps_first_observation(self):
        self.assertEqual(times([1000, 1040, 1040, 1080]), [(0.0, False), (0.04, False), (0.08, False)])

    def test_missing_pts_raises_instead_of_fabricating(self):
        timeline = _Timeline(0.5)
        timeline.next(1000, Fraction(1, 1000), 0)
        timeline.next(1040, Fraction(1, 1000), 1)
        with self.assertRaises(TimebaseError):
            timeline.next(None, Fraction(1, 1000), 2)

    def test_clock_reset_raises(self):
        timeline = _Timeline(0.5)
        for i, p in enumerate([1000, 1040, 1080]):
            timeline.next(p, Fraction(1, 1000), i)
        with self.assertRaises(TimebaseError):
            timeline.next(0, Fraction(1, 1000), 3)


if __name__ == "__main__":
    unittest.main()
