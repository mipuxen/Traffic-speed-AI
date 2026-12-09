"""Gate picker logic (the click window itself needs a display and is not tested)."""

import json
import tempfile
import unittest
from pathlib import Path

from trafficspeed.calibration.pick_gates import build_site, extend_segment, write_site
from trafficspeed.config import load_site_config

LANE1 = [(300, 110), (300, 200), (660, 110), (660, 200)]
LANE2 = [(300, 205), (300, 295), (660, 205), (660, 295)]


class PickGatesTests(unittest.TestCase):
    def test_extend_segment_keeps_line(self):
        a, b = extend_segment((0, 0), (10, 20), 0.5)
        self.assertEqual((a, b), ((-5.0, -10.0), (15.0, 30.0)))
        self.assertEqual(extend_segment((1, 2), (3, 4), 0.0), ((1, 2), (3, 4)))
        with self.assertRaises(ValueError):
            extend_segment((0, 0), (1, 1), -0.1)

    def test_build_and_write_two_lanes(self):
        site = build_site([LANE1, LANE2], [15.0], 0.03, "v1")
        self.assertEqual([lane["distance_m"] for lane in site["lanes"]], [15.0, 15.0])
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "site.json"
            write_site(site, out)
            cfg = load_site_config(out)
        self.assertEqual(cfg.lanes[1].gate_b.p2, (660.0, 295.0))
        self.assertEqual(cfg.calibration_version, "v1")

    def test_overlapping_lanes_are_not_written(self):
        # Extending lane gates by 30 % makes lane 1 and lane 2 gates overlap on the same line.
        site = build_site([LANE1, LANE2], [15.0], 0.03, "v1", extend=0.3)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "site.json"
            with self.assertRaises(ValueError):
                write_site(site, out)
            self.assertFalse(out.exists())
            self.assertEqual(list(Path(tmp).iterdir()), [])

    def test_point_and_distance_counts_checked(self):
        with self.assertRaises(ValueError):
            build_site([LANE1[:3]], [15.0], 0.0, "v")
        with self.assertRaises(ValueError):
            build_site([LANE1, LANE2], [15.0, 15.0, 15.0], 0.0, "v")

    def test_output_is_plain_json(self):
        site = build_site([LANE1], [15.02], 0.03, "field-1", extend=0.2)
        self.assertEqual(json.loads(json.dumps(site))["lanes"][0]["gate_a"], [[300.0, 92.0], [300.0, 218.0]])


if __name__ == "__main__":
    unittest.main()


class ClickWindowTests(unittest.TestCase):
    def test_clicks_are_mapped_to_native_pixels(self):
        """Drive the click loop with a stand-in for the OpenCV window functions."""
        import sys
        import types

        import numpy as np

        from trafficspeed.calibration import pick_gates

        try:
            import cv2 as real_cv2
        except ImportError:  # pragma: no cover
            self.skipTest("opencv not installed")
        fake = types.SimpleNamespace(**{k: getattr(real_cv2, k) for k in ("resize", "circle", "putText", "line",
                                                                          "FONT_HERSHEY_SIMPLEX", "LINE_AA",
                                                                          "EVENT_LBUTTONDOWN", "WINDOW_AUTOSIZE")})
        clicks = [(150, 55), (150, 100), (330, 55), (330, 100)]  # in the half-size window
        state = {"callback": None, "step": 0}
        fake.namedWindow = lambda *a: None
        fake.destroyWindow = lambda *a: None
        fake.imshow = lambda *a: None
        fake.setMouseCallback = lambda _w, cb: state.update(callback=cb)

        def wait_key(_ms):
            if state["step"] < len(clicks):
                x, y = clicks[state["step"]]
                state["callback"](fake.EVENT_LBUTTONDOWN, x, y, 0, None)
                state["step"] += 1
                return 255
            return 13  # Enter

        fake.waitKey = wait_key
        sys.modules["cv2"] = fake
        try:
            image = np.zeros((360, 960, 3), np.uint8)
            lanes = pick_gates._click_points(image, 1, max_window=480)
        finally:
            sys.modules["cv2"] = real_cv2
        self.assertEqual(lanes, [[(300.0, 110.0), (300.0, 200.0), (660.0, 110.0), (660.0, 200.0)]])
