"""Live camera tests with a fake capture device (no hardware, no network)."""

import itertools
import unittest

try:
    import numpy as np
except ImportError:  # pragma: no cover
    raise unittest.SkipTest("numpy not installed")

from trafficspeed.camera.endpoints import EndpointError, redact, validate_endpoint
from trafficspeed.camera.live import LiveSource


class EndpointTests(unittest.TestCase):
    def test_private_addresses_allowed(self):
        for url in ("rtsp://192.168.0.20:8554/live", "http://10.0.0.5/video", "rtsp://[fd12::5]/s", "http://127.0.0.1:8080/"):
            with self.subTest(url=url):
                self.assertTrue(validate_endpoint(url).host)

    def test_public_metadata_and_bad_schemes_refused(self):
        for url in (
            "rtsp://8.8.8.8/live",
            "http://169.254.169.254/latest/meta-data",
            "http://metadata.google.internal/",
            "file:///etc/passwd",
            "ftp://192.168.0.2/x",
            "rtsp://camera.example.com/live",
            "http://0.0.0.0/",
            "http://192.168.0.2/?next=http://8.8.8.8/",
        ):
            with self.subTest(url=url):
                with self.assertRaises(EndpointError):
                    validate_endpoint(url)

    def test_hostname_needs_explicit_allowlist(self):
        self.assertEqual(validate_endpoint("rtsp://garage-cam.local/s", frozenset({"garage-cam.local"})).host, "garage-cam.local")

    def test_credentials_redacted(self):
        ep = validate_endpoint("rtsp://admin:secret@192.168.0.20:554/stream1")
        self.assertNotIn("secret", ep.redacted())
        self.assertNotIn("admin", ep.redacted())
        self.assertEqual(redact("rtsp://192.168.0.20/s"), "rtsp://192.168.0.20")

    def test_redaction_drops_path_and_query_secrets(self):
        self.assertEqual(redact("rtsp://192.168.0.2/live?token=SECRET"), "rtsp://192.168.0.2")
        self.assertEqual(redact("rtsp://u:p@192.168.0.2:8554/user/SECRETPATH"), "rtsp://192.168.0.2:8554")
        self.assertEqual(redact("rtsp://[fd00::5]:554/x?k=v"), "rtsp://[fd00::5]:554")
        self.assertNotIn("SECRET", redact("rtsp://192.168.0.2:notaport/SECRET"))


class FakeCapture:
    def __init__(self, n_frames, clock, dt=1 / 30, fail_open=False):
        self.n, self.clock, self.dt, self.fail_open = n_frames, clock, dt, fail_open
        self.i = 0
        self.released = False

    def isOpened(self):  # noqa: N802
        return not self.fail_open

    def grab(self):
        if self.i >= self.n:
            return False
        self.clock.advance(self.dt)
        self.i += 1
        return True

    def retrieve(self):
        return True, np.full((4, 4, 3), self.i, np.uint8)

    def release(self):
        self.released = True


class FakeClock:
    def __init__(self):
        self.t = 100.0

    def __call__(self):
        return self.t

    def advance(self, dt):
        self.t += dt


class LiveSourceTests(unittest.TestCase):
    def test_timestamps_from_clock_and_reconnect_flag(self):
        clock = FakeClock()
        caps = iter([FakeCapture(5, clock), FakeCapture(3, clock)])

        def opener():
            return next(caps, FakeCapture(0, clock, fail_open=True))

        src = LiveSource(opener, queue_size=100, max_reconnects=1, reconnect_delay_s=0, clock=clock)
        with src:
            frames = list(src.frames(timeout_s=2))
        self.assertEqual(len(frames), 8)
        ts = [f.t for f in frames]
        self.assertEqual(ts, sorted(ts))
        self.assertAlmostEqual(frames[1].t - frames[0].t, 1 / 30)
        self.assertEqual([f.discontinuity for f in frames], [False] * 5 + [True, False, False])
        self.assertEqual(src.stats.reconnects, 2)
        self.assertEqual(src.stats.stop_reason, "too many reconnects")
        self.assertAlmostEqual(src.stats.capture_fps(), 30.0, places=6)

    def test_bounded_queue_drops_oldest(self):
        clock = FakeClock()
        cap = FakeCapture(50, clock)
        opened = itertools.chain([cap], itertools.repeat(FakeCapture(0, clock, fail_open=True)))
        src = LiveSource(lambda: next(opened), queue_size=3, max_reconnects=0, reconnect_delay_s=0, clock=clock)
        src.start()
        src._thread.join(timeout=5)
        frames = list(src.frames(timeout_s=1))
        src.stop()
        self.assertLessEqual(len(frames), 3)
        self.assertGreaterEqual(src.stats.dropped, 47)
        self.assertEqual(frames[-1].index, 49)  # newest frames survive
        self.assertTrue(cap.released)

    def test_consumer_detects_generation_change_and_gap(self):
        # Queue overflow can drop the only producer-flagged frame after a reconnect, so the
        # consumer must detect the generation change itself.
        from trafficspeed.video.reader import VideoFrame

        src = LiveSource(lambda: None, queue_size=10, max_gap_s=0.5)
        img = np.zeros((2, 2, 3), np.uint8)
        for gen, t in ((1, 0.10), (2, 0.84), (2, 0.88), (2, 1.50)):
            src._put((gen, VideoFrame(0, t, img, False)))
        src._put(None)
        flags = [f.discontinuity for f in src.frames(timeout_s=1)]
        # 0.84: new generation; 0.88: same generation, small gap; 1.50: 0.62 s gap after the last delivered frame.
        self.assertEqual(flags, [False, True, False, True])

    def test_camera_that_never_opens(self):
        clock = FakeClock()
        src = LiveSource(lambda: FakeCapture(0, clock, fail_open=True), max_reconnects=2, reconnect_delay_s=0, clock=clock)
        with src:
            self.assertEqual(list(src.frames(timeout_s=2)), [])
        self.assertEqual(src.stats.stop_reason, "could not open camera")


class CliParserTests(unittest.TestCase):
    def test_video_must_be_local_file(self):
        import contextlib
        import io

        from trafficspeed.cli import main

        for value in ("rtsp://192.168.0.2/s", "/nonexistent/v.mp4"):
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(main(["--video", value, "--site", "x.json", "--model", "m.onnx"]), 2)

    def test_exactly_one_source(self):
        from trafficspeed.cli import build_parser

        parser = build_parser()
        args = parser.parse_args(["--webcam", "0", "--site", "s.json", "--model", "m.onnx"])
        self.assertEqual(args.webcam, 0)
        with self.assertRaises(SystemExit):
            import contextlib, io

            with contextlib.redirect_stderr(io.StringIO()):
                parser.parse_args(["--webcam", "0", "--video", "v.mp4", "--site", "s", "--model", "m"])


if __name__ == "__main__":
    unittest.main()
