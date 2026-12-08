"""End-to-end pipeline tests with synthetic tracks (no detector, no video)."""

import random
import unittest

try:
    import numpy  # noqa: F401
except ImportError:  # pragma: no cover
    raise unittest.SkipTest("numpy not installed")

from trafficspeed.config import LaneConfig, SiteConfig
from trafficspeed.speed.image_gates import GateLine
from trafficspeed.speed.pipeline import SpeedPipeline
from trafficspeed.tracking.bytetrack import TrackedBox

# Gate A at y=400, gate B at y=600, 20 m apart. 200 px/s vertical motion = 20 m/s = 72 km/h.
LANE = LaneConfig("lane-1", 20.0, GateLine((0, 400), (1000, 400)), GateLine((0, 600), (1000, 600)), 0.1)


def site(**kw):
    return SiteConfig(calibration_version="test-v1", lanes=(LANE,), sigma_t_s=0.01, **kw)


def box(track_id, x, y_bottom, name="car"):
    return TrackedBox(track_id, (x - 40, y_bottom - 60, x + 40, y_bottom), 0.9, name)


def frames_for(tracks, times):
    """tracks: {id: (y0, vy_px_per_s, x)}"""
    for t in times:
        yield t, False, [box(i, x, y0 + vy * t) for i, (y0, vy, x) in tracks.items()]


class PipelineTests(unittest.TestCase):
    def run_pipeline(self, frames, **kw):
        return [e for e in SpeedPipeline(site(**kw)).run(frames)]

    def test_constant_speed_down(self):
        times = [i / 30 for i in range(150)]
        events = self.run_pipeline(frames_for({1: (300, 200, 500)}, times))
        ok = [e for e in events if e.status == "OK"]
        self.assertEqual(len(ok), 1)
        self.assertAlmostEqual(ok[0].speed_kmh, 72.0, places=6)
        self.assertEqual(ok[0].direction, "A_TO_B")
        self.assertEqual(ok[0].lane_id, "lane-1")

    def test_opposite_direction_simultaneous(self):
        times = [i / 25 for i in range(150)]
        events = self.run_pipeline(frames_for({1: (300, 200, 300), 2: (700, -100, 700)}, times))
        ok = {e.track_id: e for e in events if e.status == "OK"}
        self.assertAlmostEqual(ok[1].speed_kmh, 72.0, places=6)
        self.assertAlmostEqual(ok[2].speed_kmh, 36.0, places=6)
        self.assertEqual(ok[2].direction, "B_TO_A")

    def test_variable_frame_rate_timestamps(self):
        rng = random.Random(7)
        t, times = 0.0, []
        while t < 3.0:
            times.append(t)
            t += rng.choice([1 / 30, 1 / 24, 1 / 60, 0.05])
        events = self.run_pipeline(frames_for({1: (350, 200, 500)}, times))
        ok = [e for e in events if e.status == "OK"]
        self.assertEqual(len(ok), 1)
        self.assertAlmostEqual(ok[0].speed_kmh, 72.0, places=6)

    def test_jump_invalidates_traversal(self):
        times = [i / 30 for i in range(120)]

        def gen():
            for t in times:
                y = 300 + 200 * t
                x = 500 if t < 1.0 else 900  # identity switch: box teleports
                yield t, False, [box(1, x, y)]

        events = self.run_pipeline(gen())
        self.assertFalse([e for e in events if e.status == "OK"])
        self.assertIn("ID_SWITCH", [e.reason for e in events])

    def test_frame_gap_discontinuity_resets(self):
        def gen():
            for i in range(60):
                t = i / 30
                yield t, i == 30, [box(1, 500, 300 + 200 * t)]

        events = self.run_pipeline(gen())
        self.assertFalse([e for e in events if e.status == "OK"])

    def test_stopped_vehicle_expires_missing_gate(self):
        def gen():
            for i in range(600):
                t = i / 30
                y = min(300 + 200 * t, 500)  # stops between gates
                yield t, False, [box(1, 500, y)]

        events = self.run_pipeline(gen(), max_traversal_s=5.0)
        self.assertEqual([e.reason for e in events], ["MISSING_GATE"])

    def test_implausible_speed_flagged_not_clipped(self):
        times = [i / 100 for i in range(100)]
        events = self.run_pipeline(frames_for({1: (380, 2000, 500)}, times), max_jump_px=1000)
        bad = [e for e in events if e.status == "IMPLAUSIBLE"]
        self.assertEqual(len(bad), 1)
        self.assertAlmostEqual(bad[0].speed_kmh, 720.0, places=6)

    def test_box_jitter_on_gate_counts_once(self):
        def gen():
            ys = [390, 398, 402, 399, 403, 410]
            for i, y in enumerate(ys):
                yield i * 0.03, False, [box(1, 500, y)]
            t0 = len(ys) * 0.03
            for i in range(60):
                yield t0 + i / 30, False, [box(1, 500, 410 + 200 * i / 30)]

        events = self.run_pipeline(gen())
        self.assertEqual(len([e for e in events if e.status == "OK"]), 1)


if __name__ == "__main__":
    unittest.main()
