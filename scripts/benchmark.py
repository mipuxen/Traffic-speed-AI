"""Reproducible end-to-end timing of the recorded-video pipeline.

    python scripts/benchmark.py clip.mp4 --site site.json --model models/yolox_s.onnx \
        --provider CoreMLExecutionProvider --out bench.json

Times every stage per frame with time.perf_counter: decode (PyAV, including
conversion to BGR), detection (letterbox, ONNX Runtime, post-processing),
tracking (ByteTrack) and the speed pipeline. Reports the environment, the
execution providers ONNX Runtime actually used, the input and the per-stage
mean, median and p95 in milliseconds. Nothing is written except the JSON report.
The first ``--warmup`` frames are processed but excluded from the statistics.
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import sys
import time
from importlib import metadata
from pathlib import Path

PACKAGES = ("numpy", "onnxruntime", "av", "opencv-python", "trackers", "supervision")


def versions() -> dict:
    out = {"python": platform.python_version(), "platform": platform.platform(), "machine": platform.machine()}
    for name in PACKAGES:
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            out[name] = None
    return out


def stats_ms(values: list[float]) -> dict:
    if not values:
        return {"n": 0}
    ms = sorted(v * 1000 for v in values)
    p95 = ms[min(len(ms) - 1, int(round(0.95 * (len(ms) - 1))))]
    return {"n": len(ms), "mean": round(statistics.fmean(ms), 3), "median": round(statistics.median(ms), 3),
            "p95": round(p95, 3), "total_s": round(sum(ms) / 1000, 3)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("clip", type=Path)
    parser.add_argument("--site", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--provider", action="append", default=None,
                        help="ONNX Runtime provider, repeatable, in priority order (default: CPUExecutionProvider)")
    parser.add_argument("--threads", type=int, default=None)
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)

    from trafficspeed.config import load_site_config
    from trafficspeed.detection.yolox_onnx import YoloxOnnxDetector
    from trafficspeed.speed.pipeline import SpeedPipeline
    from trafficspeed.tracking.bytetrack import ByteTrackAdapter
    from trafficspeed.video.reader import probe, read_frames

    providers = tuple(args.provider or ["CPUExecutionProvider"])
    if "CPUExecutionProvider" not in providers:
        providers += ("CPUExecutionProvider",)
    info = probe(args.clip)
    site = load_site_config(args.site)
    detector = YoloxOnnxDetector(args.model, threads=args.threads, providers=providers)
    tracker = ByteTrackAdapter(frame_rate=info.nominal_fps or 30.0)
    pipeline = SpeedPipeline(site)

    timings = {"decode": [], "detect": [], "track": [], "speed": [], "total": []}
    n_frames = n_events = n_detections = 0
    clip_t = 0.0
    frames = read_frames(args.clip, max_gap_s=site.max_frame_gap_s, max_frames=args.max_frames)
    wall_start = time.perf_counter()
    while True:
        t0 = time.perf_counter()
        frame = next(frames, None)
        t1 = time.perf_counter()
        if frame is None:
            break
        if frame.discontinuity:
            tracker.reset()
        dets = detector.detect(frame.image)
        t2 = time.perf_counter()
        boxes = tracker.update(dets, frame.t)
        t3 = time.perf_counter()
        events = pipeline.step(frame.t, boxes, frame.discontinuity)
        t4 = time.perf_counter()
        if n_frames >= args.warmup:
            for key, dt in (("decode", t1 - t0), ("detect", t2 - t1), ("track", t3 - t2), ("speed", t4 - t3),
                            ("total", t4 - t0)):
                timings[key].append(dt)
        n_frames += 1
        n_events += sum(1 for e in events if e.status == "OK")
        n_detections += len(dets)
        clip_t = frame.t
    wall = time.perf_counter() - wall_start
    measured = len(timings["total"])
    report = {
        "command": " ".join([Path(sys.argv[0]).name, *(argv if argv is not None else sys.argv[1:])]),
        "environment": versions(),
        "onnxruntime_providers_used": detector.session.get_providers(),
        "model": args.model.name,
        "input": {"width": info.width, "height": info.height, "codec": info.codec, "nominal_fps": info.nominal_fps,
                  "frames": n_frames, "duration_s": round(clip_t, 3)},
        "warmup_frames_excluded": min(args.warmup, n_frames),
        "processing_fps": round(measured / sum(timings["total"]), 2) if measured else None,
        "realtime_factor": round(clip_t / wall, 3) if wall > 0 else None,
        "wall_time_s": round(wall, 3),
        "stages_ms": {k: stats_ms(v) for k, v in timings.items()},
        "detections_total": n_detections,
        "ok_events": n_events,
    }
    text = json.dumps(report, indent=2)
    print(text)
    if args.out:
        args.out.write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
