"""Naive baseline, overlay video (masking fails closed), gate crop, event CSV and input size."""

import contextlib
import csv
import io
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from trafficspeed.config import load_site_config
from trafficspeed.demo import FPS, default_site_path, frames
from trafficspeed.detection.base import Detections
from trafficspeed.detection.crop import CroppedDetector, gate_region
from trafficspeed.detection.yolox_onnx import resolve_input_size
from trafficspeed.evaluation.field_compare import PassResult, summarize
from trafficspeed.speed.baseline import NaiveBaseline, lane_pixels_per_metre
from trafficspeed.storage.events_csv import COLUMNS, EventCsvWriter
from trafficspeed.tracking.bytetrack import TrackedBox
from trafficspeed.video.overlay import (
    GREEN,
    GREY,
    RED,
    YELLOW,
    MaskingError,
    OverlayWriter,
    SpeedBands,
    label_for,
    mask_outside,
    parse_bands,
)

SITE = load_site_config(default_site_path())


class BaselineTests(unittest.TestCase):
    def test_pixels_per_metre_from_gate_midpoints(self):
        self.assertAlmostEqual(lane_pixels_per_metre(SITE.lanes[0]), 24.0)

    def test_dropped_frames_bias_the_naive_mean(self):
        baseline = NaiveBaseline(SITE, FPS)
        for _, _, boxes in frames():
            baseline.update(boxes)
        # The first consecutive pair is exact; the four missing frames make one step
        # look five times longer, which the mean absorbs.
        self.assertEqual(baseline.result(1, "lane-1"), {"baseline_1frame_kmh": 54.0, "baseline_mean_kmh": 64.8})
        self.assertEqual(baseline.result(2, "lane-2"), {"baseline_1frame_kmh": 36.0, "baseline_mean_kmh": 40.5})

    def test_only_samples_between_the_gates(self):
        baseline = NaiveBaseline(SITE, 25.0)
        for x in (100.0, 110.0, 120.0):  # left of gate A (x=300)
            baseline.update([TrackedBox(7, (x - 50, 130, x + 50, 180), 0.9, "car")])
        self.assertEqual(baseline.result(7, "lane-1"), {})

    def test_wrong_lane_forget_and_reset(self):
        baseline = NaiveBaseline(SITE, 25.0)
        for x in (400.0, 410.0):
            baseline.update([TrackedBox(3, (x - 50, 130, x + 50, 180), 0.9, "car")])
        self.assertEqual(baseline.result(3, "lane-1")["baseline_1frame_kmh"], 37.5)  # 10 px / 24 px/m * 25 fps * 3.6
        self.assertEqual(baseline.result(3, "lane-2"), {})
        baseline.forget(3)
        self.assertEqual(baseline.result(3, "lane-1"), {})
        with self.assertRaises(ValueError):
            NaiveBaseline(SITE, 0.0)

    def test_gap_in_track_is_not_a_sample(self):
        baseline = NaiveBaseline(SITE, 25.0)
        baseline.update([TrackedBox(4, (350, 130, 450, 180), 0.9, "car")])
        baseline.update([])  # track missing for a frame
        baseline.update([TrackedBox(4, (370, 130, 470, 180), 0.9, "car")])
        self.assertEqual(baseline.result(4, "lane-1"), {})


class FakeWriter:
    def __init__(self, path, fps, size):
        self.path, self.fps, self.size, self.frames, self.released = path, fps, size, [], False
        Path(path).write_bytes(b"partial")

    def write(self, frame):
        self.frames.append(frame.copy())

    def release(self):
        self.released = True


class NoFaces:
    def detect(self, image):
        return []


class BrokenFaces:
    def detect(self, image):
        raise RuntimeError("model failed")


def textured(h=360, w=960):
    rng = np.random.default_rng(0)
    return rng.integers(0, 255, size=(h, w, 3), dtype=np.uint8)


class OverlayTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "review.mp4"
        self.writers = []

    def tearDown(self):
        self.tmp.cleanup()

    def factory(self, path, fps, size):
        writer = FakeWriter(path, fps, size)
        self.writers.append(writer)
        return writer

    def test_bands(self):
        bands = SpeedBands()
        self.assertEqual(bands.color(None), GREY)
        self.assertEqual(bands.color(59.9), GREEN)
        self.assertEqual(bands.color(60.0), YELLOW)
        self.assertEqual(bands.color(100.0), YELLOW)
        self.assertEqual(bands.color(100.1), RED)
        self.assertEqual(parse_bands("30,50"), SpeedBands(30.0, 50.0))
        for bad in ("50,30", "0,10", "abc"):
            with self.assertRaises(ValueError):
                parse_bands(bad)
        self.assertEqual(label_for(5, None), "#5")
        self.assertEqual(label_for(5, (54.0, 0.77)), "#5 54.0+-0.8 km/h")

    def test_refuses_without_face_detector_or_existing_file(self):
        with self.assertRaises(MaskingError):
            OverlayWriter(self.path, 25.0, SITE, None, writer_factory=self.factory)
        self.path.write_bytes(b"x")
        with self.assertRaises(FileExistsError):
            OverlayWriter(self.path, 25.0, SITE, NoFaces(), writer_factory=self.factory)

    def test_writes_masked_annotated_frames(self):
        overlay = OverlayWriter(self.path, 25.0, SITE, NoFaces(), writer_factory=self.factory)
        image = textured()
        box = TrackedBox(1, (400.0, 100.0, 500.0, 180.0), 0.9, "car")
        overlay.record_speed(1, 54.0, 0.77)
        overlay.write(image, [box], [box.xyxy])
        overlay.close()
        writer = self.writers[0]
        self.assertEqual((writer.fps, writer.size, len(writer.frames), writer.released), (25.0, (960, 360), 1, True))
        out = writer.frames[0]
        # Plate band (y >= 144, lower 45 % of the box) is pixelated in 16 px blocks from its corner.
        block = out[160:176, 416:432]
        self.assertTrue((block == block[0, 0]).all())
        self.assertFalse((image[160:176, 416:432] == image[160, 416]).all())
        # The input frame is not modified.
        self.assertTrue((image == textured()).all())

    def test_masking_failure_stops_and_deletes(self):
        overlay = OverlayWriter(self.path, 25.0, SITE, NoFaces(), writer_factory=self.factory)
        overlay.write(textured(), [], [])
        self.assertTrue(self.path.exists())
        overlay.face_detector = BrokenFaces()
        with self.assertRaises(MaskingError):
            overlay.write(textured(), [], [])
        self.assertFalse(self.path.exists())
        self.assertEqual(len(self.writers[0].frames), 1)

    def test_outside_detection_region_is_pixelated(self):
        image = textured(64, 64)
        mask_outside(image, (16, 16, 48, 48), block=8)
        self.assertTrue((image[0:8, 0:8] == image[0, 0]).all())
        self.assertTrue((image[16:48, 16:48] == textured(64, 64)[16:48, 16:48]).all())


class StubDetector:
    def __init__(self):
        self.shapes = []

    def detect(self, image):
        self.shapes.append(image.shape)
        return Detections(np.array([[10, 20, 30, 40]], np.float32), np.array([0.8], np.float32), ("car",))


class CropAndInputSizeTests(unittest.TestCase):
    def test_gate_region(self):
        self.assertEqual(gate_region(SITE, 20, 960, 360), (280, 90, 680, 315))
        self.assertEqual(gate_region(SITE, 1000, 960, 360), (0, 0, 960, 360))
        with self.assertRaises(ValueError):
            gate_region(SITE, -1, 960, 360)

    def test_cropped_detector_shifts_boxes(self):
        stub = StubDetector()
        detector = CroppedDetector(stub, SITE, 20)
        dets = detector.detect(np.zeros((360, 960, 3), np.uint8))
        self.assertEqual(stub.shapes[0], (225, 400, 3))
        self.assertEqual(dets.xyxy.tolist(), [[290.0, 110.0, 310.0, 130.0]])
        self.assertEqual(detector.region, (280, 90, 680, 315))

    def test_resolve_input_size(self):
        self.assertEqual(resolve_input_size([1, 3, 640, 640], None), (640, 640))
        self.assertEqual(resolve_input_size([1, 3, 640, 640], (640, 640)), (640, 640))
        self.assertEqual(resolve_input_size([1, 3, "h", "w"], None), (640, 640))
        self.assertEqual(resolve_input_size([1, 3, "h", "w"], (960, 1280)), (960, 1280))
        with self.assertRaises(ValueError):
            resolve_input_size([1, 3, 640, 640], (960, 960))  # fixed-size model
        with self.assertRaises(ValueError):
            resolve_input_size([1, 3, "h", "w"], (650, 640))  # not a multiple of 32


class EventCsvTests(unittest.TestCase):
    def test_rows_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "events.csv"
            writer = EventCsvWriter(path)
            writer.write({"t": 1.5, "track_id": 1, "status": "OK", "speed_kmh": 54.0, "image": "never written"})
            writer.close()
            with path.open(newline="") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(tuple(rows[0]), COLUMNS)
            self.assertEqual((rows[0]["speed_kmh"], rows[0]["reason"]), ("54.0", ""))
            with self.assertRaises(FileExistsError):
                EventCsvWriter(path)


class FieldCompareBaselineTests(unittest.TestCase):
    def test_summary_scores_both_methods_on_the_same_passes(self):
        common = dict(direction="A_TO_B", target_kmh="30", ai_sigma_kmh=0.5, outcome="COMPARED")
        results = [
            PassResult("01", ref_kmh=30.0, ai_kmh=31.0, baseline_1frame_kmh=36.0, baseline_mean_kmh=33.0, **common),
            PassResult("02", ref_kmh=30.0, ai_kmh=29.0, baseline_1frame_kmh=24.0, baseline_mean_kmh=27.0, **common),
            PassResult("03", ref_kmh=30.0, ai_kmh=30.0, **common),  # run without --baseline
        ]
        overall = summarize(results)[-1]
        self.assertEqual(overall["baseline_1frame_compared"], 2)
        self.assertEqual(overall["baseline_1frame_mean_abs_diff_kmh"], 6.0)
        self.assertEqual(overall["baseline_mean_mean_abs_diff_kmh"], 3.0)
        self.assertEqual(overall["baseline_mean_two_gate_mean_abs_diff_kmh"], 1.0)


class CliOptionTests(unittest.TestCase):
    def run_cli(self, *argv):
        from trafficspeed.cli import main

        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            code = main(list(argv))
        return code, err.getvalue()

    def test_overlay_needs_face_model_and_new_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            video = Path(tmp) / "clip.mp4"
            video.write_bytes(b"")
            base = ["--video", str(video), "--site", str(default_site_path()), "--model", "m.onnx"]
            code, err = self.run_cli(*base, "--overlay", str(Path(tmp) / "o.mp4"))
            self.assertEqual(code, 2)
            self.assertIn("--face-model", err)
            existing = Path(tmp) / "events.csv"
            existing.write_text("keep me")
            code, err = self.run_cli(*base, "--csv", str(existing))
            self.assertEqual((code, existing.read_text()), (2, "keep me"))
            code, err = self.run_cli(*base, "--speed-bands", "100,60")
            self.assertEqual(code, 2)

    def test_parse_input_size(self):
        from trafficspeed.cli import parse_input_size

        self.assertIsNone(parse_input_size(None))
        self.assertEqual(parse_input_size("960"), (960, 960))
        self.assertEqual(parse_input_size("640x960"), (640, 960))
        with self.assertRaises(ValueError):
            parse_input_size("1x2x3")


if __name__ == "__main__":
    unittest.main()
