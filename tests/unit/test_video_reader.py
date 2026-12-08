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

from trafficspeed.video.reader import read_frames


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


if __name__ == "__main__":
    unittest.main()
