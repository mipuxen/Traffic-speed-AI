"""Calibration tests with a synthetic pinhole camera viewing a flat road."""

import json
import math
import random
import tempfile
import unittest
from pathlib import Path

try:
    import numpy as np
except ImportError:  # pragma: no cover
    raise unittest.SkipTest("numpy not installed")

from trafficspeed.calibration.geometry import point_in_polygon
from trafficspeed.calibration.homography import (
    CalibrationError,
    apply_homography,
    estimate_homography,
)
from trafficspeed.calibration.record import CalibrationRecord, DistanceCheck, Intrinsics, fit_calibration
from trafficspeed.mathcore import Point2D, SpeedResult, TimedPoint, windowed_velocity

K = np.array([[1000.0, 0, 960], [0, 1000.0, 540], [0, 0, 1]])
SIZE = (1920, 1080)


def road_camera(center=(2.0, -12.0, 7.0), target=(0.0, 25.0, 0.0)):
    """World->image homography for plane Z=0 seen by a pinhole camera."""
    c = np.array(center)
    forward = np.array(target) - c
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0, 0, 1.0])
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    r = np.vstack([right, down, forward])  # rows: camera x, y, z axes in world
    t = -r @ c
    h_w2i = K @ np.column_stack([r[:, 0], r[:, 1], t])
    return h_w2i / h_w2i[2, 2]


H_W2I = road_camera()


def world_to_image(world):
    return apply_homography(H_W2I, world)


def grid(xs, ys):
    return np.array([(x, y) for x in xs for y in ys], dtype=float)


class HomographyTests(unittest.TestCase):
    def test_exact_recovery_four_points(self):
        world = np.array([[-3.0, 0.0], [3.0, 0.0], [3.0, 30.0], [-3.0, 30.0]])
        h = estimate_homography(world_to_image(world), world)
        probe = grid(np.linspace(-3, 3, 5), np.linspace(0, 30, 7))
        err = np.linalg.norm(apply_homography(h, world_to_image(probe)) - probe, axis=1)
        self.assertLess(err.max(), 1e-6)

    def test_noisy_overdetermined_fit(self):
        rng = np.random.default_rng(42)
        world = grid(np.linspace(-4, 4, 5), np.linspace(0, 40, 9))
        image = world_to_image(world) + rng.normal(0, 0.5, size=(len(world), 2))  # 0.5 px noise
        h = estimate_homography(image, world)
        probe = grid([-2.0, 0.0, 2.0], [5.0, 15.0, 25.0])
        err = np.linalg.norm(apply_homography(h, world_to_image(probe)) - probe, axis=1)
        self.assertLess(err.max(), 0.10)  # 10 cm within the fitted region

    def test_collinear_rejected(self):
        world = np.array([[0.0, 0.0], [0.0, 10.0], [0.0, 20.0], [5.0, 5.0]])
        with self.assertRaises(CalibrationError):
            estimate_homography(world_to_image(world), world)

    def test_too_few_and_nan_rejected(self):
        world = np.array([[0.0, 0.0], [5.0, 0.0], [5.0, 10.0]])
        with self.assertRaises(CalibrationError):
            estimate_homography(world_to_image(world), world)
        world4 = np.array([[0.0, 0.0], [5.0, 0.0], [5.0, 10.0], [math.nan, 10.0]])
        with self.assertRaises(CalibrationError):
            estimate_homography(world4, world4)

    def test_horizon_maps_to_nan(self):
        # A point on the vanishing line has w = 0 in the image->world mapping.
        h_i2w = np.linalg.inv(H_W2I)
        u = 960.0
        # Solve h_i2w[2] . (u, v, 1) = 0 for v.
        a, b, c = h_i2w[2]
        v = -(a * u + c) / b
        self.assertTrue(np.isnan(apply_homography(h_i2w, [[u, v]])).all())


class RecordTests(unittest.TestCase):
    def setUp(self):
        self.fit_world = grid([-3.0, 3.0], [0.0, 10.0, 20.0, 30.0])
        self.ctrl_world = np.array([[0.0, 5.0], [-1.5, 15.0], [1.5, 25.0]])
        roi_world = np.array([[-4.0, -1.0], [4.0, -1.0], [4.0, 31.0], [-4.0, 31.0]])
        self.roi = [tuple(p) for p in world_to_image(roi_world)]

    def make(self, **kw):
        return fit_calibration(
            version="test-v1",
            image_size=SIZE,
            fit_image=world_to_image(self.fit_world),
            fit_world=self.fit_world,
            roi=self.roi,
            control_image=world_to_image(self.ctrl_world),
            control_world=self.ctrl_world,
            distance_checks=(DistanceCheck(*map(tuple, world_to_image([[0, 0], [0, 20]])), 20.0),),
            **kw,
        )

    def test_validation_report_and_roundtrip(self):
        rec = self.make()
        self.assertLess(rec.report.control_max_m, 1e-6)
        self.assertLess(rec.report.distance_rel_errors[0], 1e-9)
        self.assertTrue(rec.report.passes(0.3, 0.02))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cal.json"
            rec.save(path)
            loaded = CalibrationRecord.load(path)
        self.assertEqual(loaded, rec)

    def test_outside_roi_is_nan(self):
        rec = self.make()
        out = rec.image_to_world(world_to_image([[0.0, 10.0], [0.0, 80.0]]))
        np.testing.assert_allclose(out[0], [0.0, 10.0], atol=1e-6)
        self.assertTrue(np.isnan(out[1]).all())  # 80 m is beyond the validated ROI

    def test_no_independent_evidence_fails(self):
        rec = fit_calibration("v", SIZE, world_to_image(self.fit_world), self.fit_world, self.roi)
        self.assertFalse(rec.report.passes(0.3, 0.02))

    def test_wrong_measured_distance_fails(self):
        rec = fit_calibration(
            "v", SIZE, world_to_image(self.fit_world), self.fit_world, self.roi,
            distance_checks=(DistanceCheck(*map(tuple, world_to_image([[0, 0], [0, 20]])), 21.0),),
        )
        self.assertFalse(rec.report.passes(0.3, 0.02))

    def test_frame_size_mismatch(self):
        with self.assertRaises(CalibrationError):
            self.make().check_frame(1280, 720)

    def test_lens_distortion_corrected(self):
        try:
            import cv2
        except ImportError:
            self.skipTest("opencv not installed")
        intr = Intrinsics(1000.0, 1000.0, 960.0, 540.0, (-0.25, 0.08, 0.0, 0.0, 0.0))

        def distort(pixels):
            norm = cv2.undistortPoints(np.asarray(pixels, float).reshape(-1, 1, 2), K, None).reshape(-1, 2)
            pts3 = np.c_[norm, np.ones(len(norm))]
            out, _ = cv2.projectPoints(pts3, np.zeros(3), np.zeros(3), K, np.asarray(intr.dist))
            return out.reshape(-1, 2)

        fit_img = distort(world_to_image(self.fit_world))
        rec = fit_calibration("v", SIZE, fit_img, self.fit_world, self.roi, intrinsics=intr)
        probe = np.array([[1.0, 12.0], [-2.0, 22.0]])
        roi_ok = [point_in_polygon(tuple(p), self.roi) for p in distort(world_to_image(probe))]
        self.assertTrue(all(roi_ok))
        corrected_err = np.abs(rec.image_to_world(distort(world_to_image(probe))) - probe).max()
        self.assertLess(corrected_err, 1e-3)
        # Ignoring distortion gives an error at least 10x larger (about 4 cm here).
        naive = fit_calibration("v", SIZE, fit_img, self.fit_world, self.roi)
        naive_err = np.abs(naive.image_to_world(distort(world_to_image(probe))) - probe).max()
        self.assertGreater(naive_err, 10 * corrected_err)
        self.assertGreater(naive_err, 0.02)


class WindowedVelocityTests(unittest.TestCase):
    def test_constant_velocity_recovered_with_noise(self):
        rng = random.Random(3)
        v = 20.0  # m/s = 72 km/h, diagonal direction
        samples = []
        for i in range(30):
            t = i / 30
            samples.append(
                TimedPoint(t, Point2D(0.6 * v * t + rng.gauss(0, 0.05), 0.8 * v * t + rng.gauss(0, 0.05)))
            )
        r = windowed_velocity(samples, window_s=1.0, sigma_pos_m=0.05)
        self.assertIsInstance(r, SpeedResult)
        self.assertLess(abs(r.kmh - 72.0), 3 * r.sigma_kmh + 1e-9)
        self.assertLess(r.sigma_kmh, 2.0)
        self.assertAlmostEqual(r.window_s, 29 / 30)

    def test_window_selects_recent_samples(self):
        slow = [TimedPoint(i / 10, Point2D(i / 10 * 5, 0)) for i in range(10)]
        fast = [TimedPoint(1 + i / 10, Point2D(5 * 0.9 + (i + 1) / 10 * 20, 0)) for i in range(10)]
        r = windowed_velocity(slow + fast, window_s=0.85)
        self.assertAlmostEqual(r.speed_mps, 20.0, places=6)

    def test_too_few_samples(self):
        r = windowed_velocity([TimedPoint(0, Point2D(0, 0)), TimedPoint(1, Point2D(1, 0))], 2.0)
        self.assertEqual(r.reason.value, "TOO_FEW_POINTS")


class FitCliTests(unittest.TestCase):
    def test_cli_writes_record(self):
        from trafficspeed.calibration.fit_cli import main

        fit_world = grid([-3.0, 3.0], [0.0, 30.0])
        ctrl_world = np.array([[0.0, 15.0]])
        roi_world = np.array([[-4.0, -1.0], [4.0, -1.0], [4.0, 31.0], [-4.0, 31.0]])
        data = {
            "version": "cli-v1",
            "image_size": list(SIZE),
            "roi": world_to_image(roi_world).tolist(),
            "fit": [{"image": i, "world": w} for i, w in zip(world_to_image(fit_world).tolist(), fit_world.tolist())],
            "control": [{"image": world_to_image(ctrl_world)[0].tolist(), "world": ctrl_world[0].tolist()}],
        }
        with tempfile.TemporaryDirectory() as tmp:
            src, out = Path(tmp) / "points.json", Path(tmp) / "cal.json"
            src.write_text(json.dumps(data))
            import contextlib, io

            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(main([str(src), "--out", str(out)]), 0)
            self.assertEqual(CalibrationRecord.load(out).version, "cli-v1")


if __name__ == "__main__":
    unittest.main()


class PipelineCrosscheckTests(unittest.TestCase):
    def test_two_gate_and_road_plane_agree(self):
        from trafficspeed.config import LaneConfig, SiteConfig
        from trafficspeed.speed.image_gates import GateLine
        from trafficspeed.speed.pipeline import SpeedPipeline
        from trafficspeed.tracking.bytetrack import TrackedBox

        fit_world = grid([-3.0, 3.0], [0.0, 10.0, 20.0, 30.0])
        roi_world = np.array([[-4.0, -1.0], [4.0, -1.0], [4.0, 31.0], [-4.0, 31.0]])
        rec = fit_calibration(
            "site-v1", SIZE, world_to_image(fit_world), fit_world, [tuple(p) for p in world_to_image(roi_world)]
        )
        ga = world_to_image([[-3.5, 5.0], [3.5, 5.0]])
        gb = world_to_image([[-3.5, 25.0], [3.5, 25.0]])
        lane = LaneConfig("lane-1", 20.0, GateLine(tuple(ga[0]), tuple(ga[1])), GateLine(tuple(gb[0]), tuple(gb[1])))
        site = SiteConfig(calibration_version="site-v1", lanes=(lane,), max_jump_px=400)
        pipeline = SpeedPipeline(site, calibration=rec, position_sigma_m=0.05)
        events = []
        for i in range(60):
            t = i / 30
            u, v = world_to_image([[0.5, 2.0 + 15.0 * t]])[0]  # 15 m/s = 54 km/h
            events += pipeline.step(t, [TrackedBox(1, (u - 30, v - 40, u + 30, v), 0.9, "car")])
        ok = [e for e in events if e.status == "OK"]
        self.assertEqual(len(ok), 1)
        self.assertAlmostEqual(ok[0].speed_kmh, 54.0, places=1)
        self.assertAlmostEqual(ok[0].crosscheck_kmh, 54.0, places=1)

    def test_version_mismatch_rejected(self):
        from trafficspeed.config import LaneConfig, SiteConfig
        from trafficspeed.speed.image_gates import GateLine
        from trafficspeed.speed.pipeline import SpeedPipeline

        fit_world = grid([-3.0, 3.0], [0.0, 30.0])
        rec = fit_calibration("old-v0", SIZE, world_to_image(fit_world), fit_world, [tuple(p) for p in world_to_image(fit_world)][:3])
        lane = LaneConfig("l", 20.0, GateLine((0, 0), (1, 0)), GateLine((0, 5), (1, 5)))
        with self.assertRaises(ValueError):
            SpeedPipeline(SiteConfig(calibration_version="site-v1", lanes=(lane,)), calibration=rec)
