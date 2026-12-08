"""Stage 1A gate: required spec cases plus randomized invariants.

Tolerances: 1e-9 relative for exact arithmetic, 1e-3 km/h for the uncertainty case.
A passing synthetic test does not prove real-world accuracy.
"""

import math
import random
import unittest

from trafficspeed.mathcore import (
    Direction,
    FailureReason,
    Gate,
    GateConfig,
    GateTracker,
    Point2D,
    SpeedFailure,
    SpeedResult,
    TimedPoint,
    TrackState,
    displacement_speed,
    gate_speed,
    interpolate_crossing,
    kmh_to_mps,
    mps_to_kmh,
    path_length,
    path_speed,
    signed_longitudinal_velocity,
)

REL = 1e-9
SEED = 20261208


def ok(result) -> SpeedResult:
    assert isinstance(result, SpeedResult), result
    return result


class RequiredSpecCases(unittest.TestCase):
    def test_gate_speed_table(self):
        cases = [(20, 1, 72), (15, 0.75, 72), (30, 2, 54), (20, 1.2, 60)]
        for d, dt, expected in cases:
            with self.subTest(d=d, dt=dt):
                self.assertTrue(math.isclose(ok(gate_speed(d, 0.0, dt)).kmh, expected, rel_tol=REL))

    def test_both_directions_same_speed_opposite_direction(self):
        tracker = GateTracker(GateConfig("lane1", 20.0, "cal-v1"))
        self.assertIsNone(tracker.observe("car1", Gate.A, 10.0, "lane1", "cal-v1"))
        self.assertIsNone(tracker.observe("car2", Gate.B, 10.0, "lane1", "cal-v1"))
        r1 = ok(tracker.observe("car1", Gate.B, 11.0, "lane1", "cal-v1"))
        r2 = ok(tracker.observe("car2", Gate.A, 11.0, "lane1", "cal-v1"))
        self.assertAlmostEqual(r1.kmh, 72.0, places=9)
        self.assertAlmostEqual(r2.kmh, 72.0, places=9)
        self.assertEqual(r1.direction, Direction.A_TO_B)
        self.assertEqual(r2.direction, Direction.B_TO_A)

    def test_stationary_point_is_zero(self):
        p = Point2D(3.0, 4.0)
        self.assertEqual(ok(path_speed([TimedPoint(0.0, p), TimedPoint(2.0, p)])).kmh, 0.0)

    def test_invalid_time_and_values(self):
        self.assertEqual(gate_speed(20, 1.0, 1.0).reason, FailureReason.NON_INCREASING_TIME)
        self.assertEqual(gate_speed(20, 1.0, 0.5).reason, FailureReason.NON_INCREASING_TIME)
        self.assertEqual(gate_speed(math.nan, 0, 1).reason, FailureReason.NON_FINITE)
        self.assertEqual(gate_speed(20, 0, math.inf).reason, FailureReason.NON_FINITE)
        self.assertEqual(gate_speed(0, 0, 1).reason, FailureReason.INVALID_DISTANCE)
        self.assertEqual(gate_speed(-5, 0, 1).reason, FailureReason.INVALID_DISTANCE)
        self.assertEqual(gate_speed(20, 0, 1, sigma_d_m=-0.1).reason, FailureReason.NEGATIVE_UNCERTAINTY)
        with self.assertRaises(ValueError):
            Point2D(math.nan, 0.0)

    def test_crossing_interpolation(self):
        self.assertTrue(math.isclose(interpolate_crossing(-2, 2, 1, 2), 1.5, rel_tol=REL))

    def test_uncertainty(self):
        r = ok(gate_speed(20, 0.0, 1.0, sigma_d_m=0.1, sigma_dt_s=0.01))
        self.assertAlmostEqual(r.sigma_kmh, 0.805, delta=1e-3)

    def test_missing_gate(self):
        tracker = GateTracker(GateConfig("lane1", 20.0, "cal-v1", max_gap_s=5.0))
        tracker.observe("car1", Gate.A, 0.0, "lane1", "cal-v1")
        expired = tracker.expire(now=6.0)
        self.assertEqual(expired, [("car1", SpeedFailure(FailureReason.MISSING_GATE))])
        late = GateTracker(GateConfig("lane1", 20.0, "cal-v1", max_gap_s=5.0))
        late.observe("car1", Gate.A, 0.0, "lane1", "cal-v1")
        self.assertEqual(late.observe("car1", Gate.B, 6.0, "lane1", "cal-v1").reason, FailureReason.MISSING_GATE)

    def test_u_turn(self):
        tracker = GateTracker(GateConfig("lane1", 20.0, "cal-v1"))
        tracker.observe("car1", Gate.A, 0.0, "lane1", "cal-v1")
        self.assertEqual(tracker.observe("car1", Gate.A, 3.0, "lane1", "cal-v1").reason, FailureReason.U_TURN)
        self.assertIs(tracker.state("car1"), TrackState.INVALID)

    def test_id_switch(self):
        tracker = GateTracker(GateConfig("lane1", 20.0, "cal-v1"))
        tracker.observe("car1", Gate.A, 0.0, "lane1", "cal-v1")
        self.assertEqual(tracker.mark_discontinuity("car1").reason, FailureReason.ID_SWITCH)
        # After invalidation, a later B crossing starts a new traversal, not a speed.
        self.assertIsNone(tracker.observe("car1", Gate.B, 1.0, "lane1", "cal-v1"))

    def test_stale_calibration(self):
        tracker = GateTracker(GateConfig("lane1", 20.0, "cal-v1"))
        tracker.observe("car1", Gate.A, 0.0, "lane1", "cal-v1")
        r = tracker.observe("car1", Gate.B, 1.0, "lane1", "cal-v2")
        self.assertEqual(r.reason, FailureReason.STALE_CALIBRATION)


class StateMachineBehaviour(unittest.TestCase):
    def test_jitter_within_hysteresis_is_ignored(self):
        tracker = GateTracker(GateConfig("lane1", 20.0, "cal-v1", hysteresis_s=0.2))
        tracker.observe("car1", Gate.A, 0.0, "lane1", "cal-v1")
        self.assertIsNone(tracker.observe("car1", Gate.A, 0.1, "lane1", "cal-v1"))
        r = ok(tracker.observe("car1", Gate.B, 1.0, "lane1", "cal-v1"))
        # Timing starts at the first crossing, not the jitter.
        self.assertAlmostEqual(r.kmh, 72.0, places=9)

    def test_counted_once_then_new_traversal_allowed(self):
        tracker = GateTracker(GateConfig("lane1", 20.0, "cal-v1"))
        tracker.observe("car1", Gate.A, 0.0, "lane1", "cal-v1")
        ok(tracker.observe("car1", Gate.B, 1.0, "lane1", "cal-v1"))
        self.assertIsNone(tracker.observe("car1", Gate.B, 1.05, "lane1", "cal-v1"))  # jitter, no double count
        self.assertIsNone(tracker.observe("car1", Gate.B, 30.0, "lane1", "cal-v1"))  # new traversal back
        r = ok(tracker.observe("car1", Gate.A, 31.0, "lane1", "cal-v1"))
        self.assertEqual(r.direction, Direction.B_TO_A)

    def test_lane_mismatch(self):
        tracker = GateTracker(GateConfig("lane1", 20.0, "cal-v1"))
        tracker.observe("car1", Gate.A, 0.0, "lane1", "cal-v1")
        self.assertEqual(tracker.observe("car1", Gate.B, 1.0, "lane2", "cal-v1").reason, FailureReason.LANE_MISMATCH)


    def test_forget_reports_pending_traversal_only(self):
        tracker = GateTracker(GateConfig("lane1", 20.0, "cal-v1"))
        self.assertIsNone(tracker.forget("car1"))
        tracker.observe("car1", Gate.A, 0.0, "lane1", "cal-v1")
        self.assertTrue(tracker.is_pending("car1"))
        self.assertEqual(tracker.forget("car1").reason, FailureReason.TRACK_LOST)
        self.assertFalse(tracker.is_pending("car1"))
        # A reused ID after forget starts from scratch: B alone gives no speed.
        self.assertIsNone(tracker.observe("car1", Gate.B, 0.5, "lane1", "cal-v1"))


class OtherFormulas(unittest.TestCase):
    def test_unit_conversion_roundtrip(self):
        self.assertEqual(mps_to_kmh(20.0), 72.0)
        self.assertTrue(math.isclose(kmh_to_mps(mps_to_kmh(13.7)), 13.7, rel_tol=REL))

    def test_crossing_edges(self):
        self.assertEqual(interpolate_crossing(0.0, 2.0, 1.0, 2.0), 1.0)  # exactly on line at t0
        self.assertEqual(interpolate_crossing(-2.0, 0.0, 1.0, 2.0), 2.0)  # exactly on line at t1
        self.assertEqual(interpolate_crossing(1.0, 2.0, 1.0, 2.0).reason, FailureReason.NO_CROSSING)
        self.assertEqual(interpolate_crossing(-1.0, 1.0, 2.0, 2.0).reason, FailureReason.NON_INCREASING_TIME)

    def test_signed_velocity(self):
        self.assertEqual(signed_longitudinal_velocity(0.0, 20.0, 0.0, 1.0), 20.0)
        self.assertEqual(signed_longitudinal_velocity(20.0, 0.0, 0.0, 1.0), -20.0)

    def test_displacement_vs_path_for_reversing_track(self):
        pts = [TimedPoint(0, Point2D(0, 0)), TimedPoint(1, Point2D(10, 0)), TimedPoint(2, Point2D(0, 0))]
        self.assertEqual(ok(path_speed(pts)).speed_mps, 10.0)
        self.assertEqual(ok(displacement_speed(pts)).speed_mps, 0.0)

    def test_duplicate_timestamps_rejected(self):
        p = Point2D(0, 0)
        r = path_speed([TimedPoint(1.0, p), TimedPoint(1.0, Point2D(1, 0))])
        self.assertEqual(r.reason, FailureReason.NON_INCREASING_TIME)


class RandomizedInvariants(unittest.TestCase):
    def setUp(self):
        self.rng = random.Random(SEED)

    def _track(self, n=20):
        t, x, y, pts = 0.0, 0.0, 0.0, []
        for _ in range(n):
            pts.append(TimedPoint(t, Point2D(x, y)))
            t += self.rng.uniform(0.01, 0.1)
            x += self.rng.uniform(-2, 2)
            y += self.rng.uniform(-2, 2)
        return pts

    def test_rigid_motion_invariance(self):
        for _ in range(200):
            pts = self._track()
            theta = self.rng.uniform(0, 2 * math.pi)
            dx, dy = self.rng.uniform(-1e3, 1e3), self.rng.uniform(-1e3, 1e3)
            c, s = math.cos(theta), math.sin(theta)
            moved = [
                TimedPoint(p.t, Point2D(c * p.point.x - s * p.point.y + dx, s * p.point.x + c * p.point.y + dy))
                for p in pts
            ]
            self.assertTrue(math.isclose(path_length(pts), path_length(moved), rel_tol=1e-9))

    def test_time_origin_invariance(self):
        for _ in range(200):
            d, t1, dt = self.rng.uniform(1, 100), self.rng.uniform(-1e5, 1e5), self.rng.uniform(0.05, 10)
            offset = self.rng.uniform(-1e4, 1e4)
            a = ok(gate_speed(d, t1, t1 + dt)).speed_mps
            b = ok(gate_speed(d, t1 + offset, t1 + dt + offset)).speed_mps
            self.assertTrue(math.isclose(a, b, rel_tol=1e-6))

    def test_direction_reversal_same_speed(self):
        for _ in range(200):
            pts = self._track()
            t_end = pts[-1].t
            reversed_pts = [TimedPoint(t_end - p.t, p.point) for p in reversed(pts)]
            self.assertTrue(math.isclose(ok(path_speed(pts)).speed_mps, ok(path_speed(reversed_pts)).speed_mps, rel_tol=1e-9))

    def test_crossing_lies_in_interval(self):
        for _ in range(500):
            q0, q1 = -self.rng.uniform(0, 5), self.rng.uniform(0, 5)
            if q0 == q1:
                continue
            t0 = self.rng.uniform(0, 100)
            t1 = t0 + self.rng.uniform(1e-3, 1)
            tc = interpolate_crossing(q0, q1, t0, t1)
            self.assertTrue(t0 <= tc <= t1)

    def test_simultaneous_opposite_tracks_independent(self):
        tracker = GateTracker(GateConfig("lane1", 25.0, "cal-v1"))
        expected = {}
        for i in range(50):
            tid = f"car{i}"
            start = self.rng.uniform(0, 5)
            dt = self.rng.uniform(0.5, 3)
            first, second = (Gate.A, Gate.B) if i % 2 == 0 else (Gate.B, Gate.A)
            tracker.observe(tid, first, start, "lane1", "cal-v1")
            expected[tid] = (second, start + dt, 25.0 / dt)
        for tid, (gate, t, v) in expected.items():
            r = ok(tracker.observe(tid, gate, t, "lane1", "cal-v1"))
            self.assertTrue(math.isclose(r.speed_mps, v, rel_tol=REL))


if __name__ == "__main__":
    unittest.main()
