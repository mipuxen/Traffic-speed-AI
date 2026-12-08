"""Numerics and validation gates from an independent review (expected values recomputed by hand)."""

import contextlib
import io
import json
import math
import tempfile
import unittest
from pathlib import Path

try:
    import numpy as np
except ImportError:  # pragma: no cover
    raise unittest.SkipTest("numpy not installed")

from trafficspeed.calibration.homography import CalibrationError, apply_homography, estimate_homography
from trafficspeed.calibration.record import CalibrationRecord, DistanceCheck, ValidationReport, fit_calibration
from trafficspeed.mathcore import Point2D, SpeedResult, TimedPoint, gate_speed, windowed_velocity

from .test_calibration import SIZE, grid, world_to_image


class GateSpeedNumerics(unittest.TestCase):
    def test_uncertainty_combines_in_quadrature(self):
        # v = 20 / 1 = 20 m/s; sigma = hypot(0.3 / 1, 20 * 0.04 / 1) = hypot(0.3, 0.8) = 0.854400 m/s.
        r = gate_speed(20.0, 0.125, 1.125, sigma_d_m=0.30, sigma_dt_s=0.04)
        self.assertAlmostEqual(r.speed_mps, 20.0, places=12)
        self.assertAlmostEqual(r.kmh, 72.0, places=12)
        self.assertAlmostEqual(r.sigma_mps, math.hypot(0.3, 0.8), places=12)
        self.assertAlmostEqual(r.sigma_kmh, 3.075841, places=6)

    def test_tiny_interval_does_not_underflow(self):
        r = gate_speed(1.0, 0.0, 1e-200)
        self.assertIsInstance(r, SpeedResult)
        self.assertEqual(r.speed_mps, 1e200)
        self.assertEqual(r.sigma_mps, 0.0)

    def test_overflow_is_a_failure_not_inf(self):
        r = gate_speed(1e300, 0.0, 1e-200)
        self.assertEqual(r.reason.value, "NON_FINITE")


class HomographyNormalization(unittest.TestCase):
    def test_zero_h33_is_accepted(self):
        # X = y / x, Y = 1 / x  ->  H = [[0,1,0],[0,0,1],[1,0,0]], so H[2,2] = 0.
        img = [(1, 1), (2, 1), (2, 2), (1, 2)]
        wld = [(1, 1), (0.5, 0.5), (1, 0.5), (2, 1)]
        h = estimate_homography(img, wld)
        self.assertAlmostEqual(np.linalg.norm(h), 1.0, places=12)
        x, y = apply_homography(h, [(1.5, 1.5)])[0]
        self.assertAlmostEqual(x, 1.0, delta=1e-9)
        self.assertAlmostEqual(y, 2.0 / 3.0, delta=1e-9)

    def test_affine_mapping_and_fit(self):
        # Scale 1/20 m per px, origin at (100, 200): (200, 200) -> (5, 0) m.
        img = [(100, 200), (300, 200), (300, 600), (100, 600)]
        wld = [(0, 0), (10, 0), (10, 20), (0, 20)]
        h = estimate_homography(img, wld)
        world = apply_homography(h, [(100, 200), (200, 200), (300, 200)])
        np.testing.assert_allclose(world, [[0, 0], [5, 0], [10, 0]], atol=1e-9)
        samples = [TimedPoint(t, Point2D(*xy)) for t, xy in zip((0.0, 0.25, 0.5), world)]
        r = windowed_velocity(samples, 0.5)
        self.assertAlmostEqual(r.kmh, 72.0, places=6)

    def test_roi_across_horizon_rejected(self):
        fit_world = grid([-3.0, 3.0], [0.0, 30.0])
        with self.assertRaises(CalibrationError):
            fit_calibration("v", SIZE, world_to_image(fit_world), fit_world, [(0, 0), (1920, 0), (1920, 1080), (0, 1080)])


class ValidationGates(unittest.TestCase):
    def test_nan_control_error_fails(self):
        self.assertFalse(ValidationReport(4, 1, 0.0, 0.0, math.nan, math.nan, (), ()).passes(0.3, 0.02))

    def test_missing_control_error_fails(self):
        self.assertFalse(ValidationReport(4, 1, 0.0, 0.0, None, None, (), ()).passes(0.3, 0.02))

    def test_nan_distance_error_fails(self):
        self.assertFalse(ValidationReport(4, 0, 0.0, 0.0, None, None, (math.nan,), (math.nan,)).passes(0.3, 0.02))

    def test_nonpositive_measured_distance_rejected(self):
        for bad in (0.0, -1.0, math.nan, math.inf):
            with self.assertRaises(CalibrationError):
                DistanceCheck((0, 0), (1, 1), bad)


def _points_json(control_offset_m: float) -> dict:
    fit_world = grid([-3.0, 3.0], [0.0, 30.0])
    ctrl_world = np.array([[0.0, 15.0]])
    roi_world = np.array([[-4.0, -1.0], [4.0, -1.0], [4.0, 31.0], [-4.0, 31.0]])
    return {
        "version": "cli-v1",
        "image_size": list(SIZE),
        "roi": world_to_image(roi_world).tolist(),
        "fit": [{"image": i, "world": w} for i, w in zip(world_to_image(fit_world).tolist(), fit_world.tolist())],
        "control": [{"image": world_to_image(ctrl_world)[0].tolist(),
                     "world": [0.0, 15.0 + control_offset_m]}],
    }


class FailingCalibrationIsNotUsable(unittest.TestCase):
    def test_fit_cli_keeps_failing_record_out_of_place(self):
        from trafficspeed.calibration.fit_cli import main

        with tempfile.TemporaryDirectory() as tmp:
            src, out = Path(tmp) / "points.json", Path(tmp) / "cal.json"
            src.write_text(json.dumps(_points_json(control_offset_m=2.0)))
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(main([str(src), "--out", str(out)]), 1)
            self.assertFalse(out.exists())
            rejected = CalibrationRecord.load(Path(tmp) / "cal.rejected.json")
            with self.assertRaises(CalibrationError):
                rejected.require_validated()

    def test_passing_record_is_usable(self):
        from trafficspeed.calibration.fit_cli import main

        with tempfile.TemporaryDirectory() as tmp:
            src, out = Path(tmp) / "points.json", Path(tmp) / "cal.json"
            src.write_text(json.dumps(_points_json(control_offset_m=0.0)))
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(main([str(src), "--out", str(out)]), 0)
            CalibrationRecord.load(out).require_validated()


if __name__ == "__main__":
    unittest.main()
