"""YOLOX decoding and NMS with hand-built tensors (no model file needed)."""

import math
import unittest
from pathlib import Path

try:
    import numpy as np
except ImportError:  # pragma: no cover
    raise unittest.SkipTest("numpy not installed")

from trafficspeed.detection.yolox_onnx import STRIDES, decode, nms, postprocess

SIZE = (640, 640)
N = sum((SIZE[0] // s) * (SIZE[1] // s) for s in STRIDES)


def raw_with(anchor_index, dx, dy, log_w, log_h, obj, cls_index, cls_score):
    raw = np.zeros((1, N, 85), np.float32)
    raw[0, anchor_index, :4] = (dx, dy, log_w, log_h)
    raw[0, anchor_index, 4] = obj
    raw[0, anchor_index, 5 + cls_index] = cls_score
    return raw


class YoloxTests(unittest.TestCase):
    def test_decode_first_stride8_cell(self):
        # Anchor (row 2, col 3) on the stride-8 grid (80 x 80).
        idx = 2 * 80 + 3
        out = decode(raw_with(idx, 0.5, 0.5, math.log(4), math.log(2), 1, 2, 1), SIZE)
        np.testing.assert_allclose(out[idx, :4], [(3 + 0.5) * 8, (2 + 0.5) * 8, 32, 16], rtol=1e-6)

    def test_decode_stride32_offset(self):
        idx = 80 * 80 + 40 * 40  # first stride-32 cell
        out = decode(raw_with(idx, 0, 0, 0, 0, 1, 2, 1), SIZE)
        np.testing.assert_allclose(out[idx, :4], [0, 0, 32, 32], atol=1e-6)

    def test_postprocess_keeps_vehicles_and_scales_back(self):
        idx = 10 * 80 + 10
        dec = decode(raw_with(idx, 0, 0, math.log(8), math.log(8), 0.9, 2, 0.8), SIZE)  # car
        dets = postprocess(dec, ratio=0.5, score_threshold=0.3, iou_threshold=0.45)
        self.assertEqual(dets.class_name, ("car",))
        self.assertAlmostEqual(float(dets.confidence[0]), 0.72, places=5)
        np.testing.assert_allclose(dets.xyxy[0], [(80 - 32) * 2, (80 - 32) * 2, (80 + 32) * 2, (80 + 32) * 2], rtol=1e-5)

    def test_postprocess_drops_non_vehicles(self):
        dec = decode(raw_with(5, 0, 0, 1, 1, 0.99, 0, 0.99), SIZE)  # person
        self.assertEqual(len(postprocess(dec, 1.0, 0.3, 0.45)), 0)

    def test_nms(self):
        boxes = np.array([[0, 0, 10, 10], [1, 1, 11, 11], [50, 50, 60, 60]], np.float32)
        scores = np.array([0.9, 0.8, 0.7], np.float32)
        self.assertEqual(nms(boxes, scores, 0.5).tolist(), [0, 2])


MODEL = Path(__file__).resolve().parents[2] / "models" / "yolox_s.onnx"


@unittest.skipUnless(MODEL.exists(), "YOLOX weights not downloaded")
class YoloxModelSmokeTest(unittest.TestCase):
    def test_blank_image_has_no_vehicles(self):
        try:
            from trafficspeed.detection.yolox_onnx import YoloxOnnxDetector
        except ImportError:
            self.skipTest("onnxruntime not installed")
        det = YoloxOnnxDetector(MODEL)
        self.assertEqual(len(det.detect(np.full((720, 1280, 3), 127, np.uint8))), 0)


if __name__ == "__main__":
    unittest.main()
