"""Command line: estimate speeds from a recorded video file.

Example:
    python -m trafficspeed.cli video.mp4 --site configs/example_site.json --model models/yolox_s.onnx

Prints one JSON object per speed event to stdout. No frames are written to disk
and no network access is made.
"""

from __future__ import annotations

import argparse
import json
import sys
import time

from .config import load_site_config


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="trafficspeed", description=__doc__.splitlines()[0])
    parser.add_argument("video", help="recorded video file (MP4/MOV)")
    parser.add_argument("--site", required=True, help="site configuration JSON")
    parser.add_argument("--model", required=True, help="YOLOX ONNX model path")
    parser.add_argument("--score-threshold", type=float, default=0.3)
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--threads", type=int, default=None)
    parser.add_argument("--calibration", default=None, help="calibration record JSON (enables road-plane cross-check)")
    args = parser.parse_args(argv)

    from .detection.yolox_onnx import YoloxOnnxDetector
    from .speed.pipeline import SpeedPipeline
    from .tracking.bytetrack import ByteTrackAdapter
    from .video.reader import probe, read_frames

    site = load_site_config(args.site)
    info = probe(args.video)
    detector = YoloxOnnxDetector(args.model, score_threshold=args.score_threshold, threads=args.threads)
    tracker = ByteTrackAdapter(frame_rate=info.nominal_fps or 30.0)
    calibration = None
    if args.calibration:
        from .calibration.record import CalibrationRecord

        calibration = CalibrationRecord.load(args.calibration)
        calibration.check_frame(info.width, info.height)
    pipeline = SpeedPipeline(site, calibration=calibration)

    frames = 0
    started = time.perf_counter()
    for frame in read_frames(args.video, max_gap_s=site.max_frame_gap_s, max_frames=args.max_frames):
        if frame.discontinuity:
            tracker.reset()
        boxes = tracker.update(detector.detect(frame.image), frame.t)
        for event in pipeline.step(frame.t, boxes, frame.discontinuity):
            print(json.dumps(event.to_dict()), flush=True)
        frames += 1
    elapsed = time.perf_counter() - started
    summary = {
        "summary": True,
        "frames": frames,
        "processing_fps": round(frames / elapsed, 2) if elapsed > 0 else None,
        "nominal_fps": info.nominal_fps,
        "resolution": [info.width, info.height],
    }
    print(json.dumps(summary), file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
