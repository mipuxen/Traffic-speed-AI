"""Colour, make/model aggregation and masking tests on synthetic images."""

import unittest
from pathlib import Path

try:
    import cv2
    import numpy as np
except ImportError:  # pragma: no cover
    raise unittest.SkipTest("opencv/numpy not installed")

from trafficspeed.privacy.masking import YuNetFaceDetector, pixelate, plate_regions, redact_frame
from trafficspeed.recognition.color import UNKNOWN, TrackColorAggregator, color_votes, decide
from trafficspeed.recognition.make_model import Label, Prediction, TrackLabelAggregator, UnknownClassifier

BGR = {
    "red": (30, 30, 200), "blue": (190, 90, 30), "white": (240, 240, 240), "black": (15, 15, 15),
    "silver": (175, 175, 175), "yellow": (30, 210, 230), "green": (40, 150, 40),
}


def synthetic_car(color_bgr, size=(240, 320)):
    """A body in one colour, dark windows on top, black wheels and grey road below."""
    img = np.full((*size, 3), 110, np.uint8)  # road
    x1, y1, x2, y2 = 40, 40, 280, 200
    cv2.rectangle(img, (x1, y1), (x2, y2), color_bgr, -1)
    cv2.rectangle(img, (x1 + 30, y1 + 5), (x2 - 30, y1 + 60), (40, 40, 40), -1)  # windows
    for cx in (x1 + 50, x2 - 50):
        cv2.circle(img, (cx, y2), 22, (10, 10, 10), -1)  # wheels
    return img, (x1, y1, x2, y2)


class ColorTests(unittest.TestCase):
    def test_solid_colours(self):
        for name, bgr in BGR.items():
            with self.subTest(color=name):
                img, box = synthetic_car(bgr)
                self.assertEqual(decide(color_votes(img, box)).color, name)

    def test_mixed_noise_is_unknown(self):
        rng = np.random.default_rng(1)
        img = rng.integers(0, 256, size=(240, 320, 3), dtype=np.uint8)
        self.assertEqual(decide(color_votes(img, (40, 40, 280, 200))).color, UNKNOWN)

    def test_tiny_box_is_unknown(self):
        img, _ = synthetic_car(BGR["red"])
        self.assertEqual(decide(color_votes(img, (10, 10, 20, 20))).color, UNKNOWN)

    def test_track_aggregation_outvotes_glare_frame(self):
        agg = TrackColorAggregator()
        red, box = synthetic_car(BGR["red"])
        glare, _ = synthetic_car(BGR["white"])  # one overexposed frame
        for img in (red, red, glare, red):
            agg.add(7, img, box)
        self.assertEqual(agg.result(7).color, "red")
        agg.forget(7)
        self.assertEqual(agg.result(7).color, UNKNOWN)


class MakeModelTests(unittest.TestCase):
    def test_placeholder_is_unknown(self):
        self.assertEqual(UnknownClassifier().predict(np.zeros((8, 8, 3), np.uint8)).best[0], Label())

    def test_aggregation_and_rejection(self):
        k5, sonata = Label("Kia", "K5", "2020-2023"), Label("Hyundai", "Sonata", "2019-2023")
        agg = TrackLabelAggregator(min_probability=0.6, min_frames=3)
        for _ in range(3):
            agg.add(1, Prediction(((k5, 0.8), (sonata, 0.15))))
            agg.add(2, Prediction(((k5, 0.45), (sonata, 0.40))))
        self.assertEqual(agg.result(1).best[0], k5)
        self.assertAlmostEqual(agg.result(1).best[1], 0.8)
        self.assertEqual(agg.result(2).best[0], Label())  # too uncertain -> unknown first
        self.assertEqual(agg.result(2).top_k[1][0], k5)  # alternatives still listed
        agg.add(3, Prediction(((k5, 0.99),)))
        self.assertEqual(agg.result(3).top_k, ())  # too few frames


class StubFaces:
    def __init__(self, boxes=(), fail=False):
        self.boxes, self.fail = list(boxes), fail

    def detect(self, image):
        if self.fail:
            raise RuntimeError("detector crashed")
        return self.boxes


class MaskingTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.img = rng.integers(0, 256, size=(240, 320, 3), dtype=np.uint8)

    def test_plate_band_and_faces_pixelated(self):
        out = redact_frame(self.img, [(40, 40, 280, 200)], StubFaces([(10, 10, 42, 42)]))
        (px1, py1, px2, py2), = plate_regions([(40, 40, 280, 200)])
        block = out[py1 : py1 + 16, px1 : px1 + 16].reshape(-1, 3)
        self.assertTrue((block == block[0]).all())  # one colour per block: detail destroyed
        self.assertTrue((out[10:26, 10:26].reshape(-1, 3) == out[10, 10]).all())
        np.testing.assert_array_equal(out[0:5, 300:320], self.img[0:5, 300:320])  # elsewhere untouched
        self.assertFalse(np.array_equal(out, self.img))
        self.assertIsNot(out, self.img)

    def test_fail_closed(self):
        self.assertIsNone(redact_frame(self.img, [], None))
        self.assertIsNone(redact_frame(self.img, [], StubFaces(fail=True)))

    def test_pixelate_clips_to_image(self):
        img = self.img.copy()
        pixelate(img, -50, -50, 10, 10)
        pixelate(img, 400, 400, 500, 500)  # fully outside: no error


MODEL = Path(__file__).resolve().parents[2] / "models" / "face_detection_yunet_2023mar.onnx"


@unittest.skipUnless(MODEL.exists(), "YuNet weights not downloaded")
class YuNetSmokeTest(unittest.TestCase):
    def test_no_faces_on_blank_image(self):
        det = YuNetFaceDetector(MODEL)
        self.assertEqual(det.detect(np.full((480, 640, 3), 127, np.uint8)), [])


if __name__ == "__main__":
    unittest.main()
