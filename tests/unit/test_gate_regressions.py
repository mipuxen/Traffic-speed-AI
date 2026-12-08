"""Adversarial gate-pipeline cases from an independent review.

Shared fixture: lane L1 with gate A at y=400 and gate B at y=600, both spanning
x=0..1000, 20 m apart. Track 7 at x=500 unless stated. Expected values were
recomputed by hand; see the comment on each case.
"""

import math
import unittest

try:
    import numpy  # noqa: F401
except ImportError:  # pragma: no cover
    raise unittest.SkipTest("numpy not installed")

from trafficspeed.calibration.record import CalibrationRecord, ValidationReport
from trafficspeed.config import LaneConfig, SiteConfig
from trafficspeed.mathcore import interpolate_crossing
from trafficspeed.speed.image_gates import GateLine, segment_crossing, segments_overlap
from trafficspeed.speed.pipeline import SpeedPipeline
from trafficspeed.tracking.bytetrack import TrackedBox

GATE_A = GateLine((0, 400), (1000, 400))
GATE_B = GateLine((0, 600), (1000, 600))
L1 = LaneConfig("L1", 20.0, GATE_A, GATE_B)


def site(lanes=(L1,), **kw):
    options = dict(max_frame_gap_s=0.5, max_jump_px=300.0, max_traversal_s=10.0)
    options.update(kw)
    return SiteConfig(calibration_version="v1", lanes=lanes, **options)


def box(y, x=500.0, track_id=7):
    return TrackedBox(track_id, (x - 40, y - 60, x + 40, y), 0.9, "car")


def run(samples, lanes=(L1,), calibration=None, **kw):
    """samples: (t, y), (t, None) for an empty frame, (t, x, y), or (t, y, 'reset')."""
    pipeline = SpeedPipeline(site(lanes, **kw), calibration=calibration)
    events = []
    for sample in samples:
        t = sample[0]
        if len(sample) == 3 and sample[2] == "reset":
            events += pipeline.step(t, [box(sample[1])], discontinuity=True)
        elif len(sample) == 3:
            events += pipeline.step(t, [box(sample[2], x=sample[1])])
        elif sample[1] is None:
            events += pipeline.step(t, [])
        else:
            events += pipeline.step(t, [box(sample[1])])
    return pipeline, events


def speeds(events):
    return [e for e in events if e.status in ("OK", "IMPLAUSIBLE")]


class BothGatesInOneInterval(unittest.TestCase):
    # 550 px/s: A at 10/550 = 0.018182 s, B at 210/550 = 0.381818 s.
    # dt = 0.363636 s -> 20 m / dt = 55 m/s = 198 km/h.
    def test_a_to_b(self):
        _, events = run([(0.0, 390), (0.4, 610)])
        [e] = speeds(events)
        self.assertEqual(e.direction, "A_TO_B")
        self.assertAlmostEqual(e.t, 0.381818, places=6)
        self.assertAlmostEqual(e.speed_kmh, 198.0, places=6)

    def test_b_to_a(self):
        _, events = run([(0.0, 610), (0.4, 390)])
        self.assertEqual(len(events), 1)
        [e] = speeds(events)
        self.assertEqual(e.direction, "B_TO_A")
        self.assertAlmostEqual(e.t, 0.381818, places=6)
        self.assertAlmostEqual(e.speed_kmh, 198.0, places=6)


class TouchAndReversal(unittest.TestCase):
    def test_touch_then_retreat_is_ignored(self):
        # The sample exactly on A at t=0.1 never arms a traversal. A is crossed at 0.3, B at 0.9:
        # 20 m / 0.6 s = 120 km/h.
        _, events = run([(0.0, 390), (0.1, 400), (0.2, 390), (0.4, 410), (0.8, 590), (1.0, 610)])
        self.assertEqual(len(events), 1)
        self.assertAlmostEqual(events[0].speed_kmh, 120.0, places=6)

    def test_backing_out_cancels_stale_entry_time(self):
        # Enters A at 0.05, backs out at 0.15 (a real reversal, not jitter), re-enters at 0.3.
        # The speed must use the 0.3 s entry: 120 km/h, not 20 / 0.85 s = 84.7 km/h.
        _, events = run([(0.0, 390), (0.1, 410), (0.2, 390), (0.4, 410), (0.8, 590), (1.0, 610)])
        [e] = speeds(events)
        self.assertAlmostEqual(e.speed_kmh, 120.0, places=6)
        self.assertIn("U_TURN", [x.reason for x in events])

    def test_return_trip_is_a_second_traversal(self):
        # A_TO_B: A at 0.1, B at 0.7 -> 120 km/h.
        # B_TO_A: B at 1.0 (610 -> 590 over 0.8..1.2), A at 1.7 -> 20 / 0.7 = 102.857 km/h.
        # (The review expected 120 km/h for the return; its own samples give 0.7 s, not 0.6 s.)
        _, events = run([(0.0, 390), (0.2, 410), (0.6, 590), (0.8, 610), (1.2, 590), (1.6, 410), (1.8, 390)])
        out = speeds(events)
        self.assertEqual([e.direction for e in out], ["A_TO_B", "B_TO_A"])
        self.assertAlmostEqual(out[0].t, 0.7, places=9)
        self.assertAlmostEqual(out[0].speed_kmh, 120.0, places=6)
        self.assertAlmostEqual(out[1].t, 1.7, places=9)
        self.assertAlmostEqual(out[1].speed_kmh, 102.86, places=2)

    def test_jitter_inside_margin_counts_once(self):
        _, events = run([(0.0, 390), (0.03, 401), (0.06, 399), (0.09, 401), (0.12, 404)] +
                        [(0.12 + i / 30, 404 + 200 * i / 30) for i in range(1, 40)])
        self.assertEqual(len(speeds(events)), 1)
        self.assertEqual(len(events), 1)


class LostTracksAndReusedIds(unittest.TestCase):
    def test_reused_id_after_eviction_cannot_complete_old_traversal(self):
        _, events = run([(0.0, 390), (0.1, 410), (0.4, None), (0.7, None), (0.8, 590), (0.9, 610)])
        self.assertEqual(speeds(events), [])
        self.assertIn("TRACK_LOST", [e.reason for e in events])

    def test_per_track_gap_without_global_gap(self):
        # Track unseen for 0.6 s > 0.5 s while the frame cadence itself stays regular.
        _, events = run([(0.0, 390), (0.1, 410), (0.4, None), (0.6, None), (0.7, 590), (0.8, 610)])
        self.assertEqual(speeds(events), [])

    def test_stream_discontinuity_clears_gate_state(self):
        _, events = run([(0.0, 390), (0.1, 410), (0.2, 590, "reset"), (0.3, 610)])
        self.assertEqual(speeds(events), [])
        self.assertIn("TRACK_LOST", [e.reason for e in events])

    def test_evicted_ids_are_reported(self):
        pipeline, _ = run([(0.0, 390), (0.1, 410), (0.4, None), (0.7, None)])
        self.assertEqual(pipeline.evicted, [7])


class Lanes(unittest.TestCase):
    def test_identical_gates_in_two_lanes_rejected(self):
        with self.assertRaises(ValueError):
            site(lanes=(L1, LaneConfig("L2", 20.0, GATE_A, GATE_B)))

    def test_crossing_gates_rejected(self):
        diagonal = LaneConfig("L2", 20.0, GateLine((0, 300), (1000, 500)), GateLine((0, 700), (1000, 900)))
        with self.assertRaises(ValueError):
            site(lanes=(L1, diagonal))

    def test_separate_lanes_accepted(self):
        self.assertFalse(segments_overlap(GateLine((0, 400), (499, 400)), GateLine((501, 400), (1000, 400))))
        self.assertTrue(segments_overlap(GateLine((0, 400), (600, 400)), GateLine((500, 400), (1000, 400))))

    def test_lane_change_between_gates_gives_no_speed(self):
        left = LaneConfig("L1", 20.0, GateLine((0, 400), (499, 400)), GateLine((0, 600), (499, 600)))
        right = LaneConfig("L2", 20.0, GateLine((501, 400), (1000, 400)), GateLine((501, 600), (1000, 600)))
        samples = [(0.0, 300, 390), (0.2, 300, 410), (0.5, 500, 500), (0.8, 700, 590), (1.0, 700, 610)]
        _, events = run(samples, lanes=(left, right))
        self.assertEqual(speeds(events), [])
        self.assertEqual([(e.lane_id, e.reason) for e in events], [("L1", "LANE_MISMATCH")])


class GateSegmentBounds(unittest.TestCase):
    def test_gate_endpoint_is_inclusive(self):
        q = segment_crossing(GATE_A, (1000.0, 390.0), (1000.0, 410.0))
        self.assertIsNotNone(q)
        self.assertAlmostEqual(interpolate_crossing(q[0], q[1], 0.0, 0.2), 0.1, places=12)
        self.assertIsNone(segment_crossing(GATE_A, (1000.001, 390.0), (1000.001, 410.0)))


class VariableFrameRate(unittest.TestCase):
    TIMES = [0.0, 0.08, 0.17, 0.34, 0.58, 0.83, 1.07]

    def test_no_event_before_b_is_reached(self):
        # y = 380 + 200 t: the last sample is y = 594, short of B.
        _, events = run([(t, 380 + 200 * t) for t in self.TIMES])
        self.assertEqual(events, [])

    def test_event_once_b_is_crossed(self):
        # A at 0.1 s, B at 1.1 s (interpolated between 1.07 and 1.24): 72 km/h.
        _, events = run([(t, 380 + 200 * t) for t in self.TIMES + [1.24]])
        [e] = events
        self.assertAlmostEqual(e.t, 1.1, places=9)
        self.assertAlmostEqual(e.speed_kmh, 72.0, places=6)


class WorldHistory(unittest.TestCase):
    def test_out_of_roi_sample_breaks_metric_history(self):
        report = ValidationReport(4, 1, 0.0, 0.0, 0.0, 0.0, (), ())
        calibration = CalibrationRecord(
            version="v1",
            image_size=(1000, 1000),
            homography=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
            roi=((0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0)),
            report=report,
        )
        world = calibration.image_to_world([(9, 5), (11, 5)])
        self.assertTrue(math.isnan(world[1][0]))
        pipeline, _ = run([(0.0, 9, 5), (0.1, 11, 5), (0.2, 9, 5)], calibration=calibration)
        self.assertEqual([s.t for s in pipeline._tracks[7].world], [0.2])


if __name__ == "__main__":
    unittest.main()
