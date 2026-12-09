"""Command line: estimate speeds from a recorded video or a live local camera.

Examples:
    trafficspeed --video clip.mp4 --site site.json --model models/yolox_s.onnx
    trafficspeed --webcam 0 --site site.json --model models/yolox_s.onnx --max-seconds 60
    trafficspeed --stream rtsp://192.168.0.20:8554/live --site site.json --model models/yolox_s.onnx

Prints one JSON object per speed event to stdout and a summary to stderr.
No frames are written to disk unless --overlay is given; then every frame is
masked (faces, plate band of every detected vehicle) before it is drawn on and
written to a new local file, and the run stops if masking fails.
--csv writes the events to a new local CSV file. --baseline adds a naive
frame-count estimate to each event for comparison only.
Live streams must be local-network addresses
(or hostnames passed with --allow-host); public hosts are refused.
Credentials in a stream URL are never printed; prefer the TRAFFICSPEED_STREAM_URL
environment variable over the command line, which other local users may see.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
import time

from .config import load_site_config


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="trafficspeed", description=__doc__.splitlines()[0])
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--video", help="recorded video file (MP4/MOV)")
    source.add_argument("--webcam", type=int, help="local webcam index, e.g. 0")
    source.add_argument("--stream", help="local RTSP/HTTP stream URL ('env' reads TRAFFICSPEED_STREAM_URL)")
    parser.add_argument("--allow-host", action="append", default=[], help="trusted camera hostname")
    parser.add_argument("--site", required=True, help="site configuration JSON")
    parser.add_argument("--model", required=True, help="YOLOX ONNX model path")
    parser.add_argument("--calibration", default=None, help="calibration record JSON (road-plane cross-check)")
    parser.add_argument(
        "--allow-unvalidated-calibration",
        action="store_true",
        help="accept a calibration whose report fails the default thresholds (experiments only)",
    )
    parser.add_argument("--score-threshold", type=float, default=0.3)
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--max-seconds", type=float, default=None, help="stop a live source after this time")
    parser.add_argument("--threads", type=int, default=None)
    parser.add_argument(
        "--provider",
        action="append",
        default=None,
        help="ONNX Runtime execution provider, repeatable, e.g. CoreMLExecutionProvider (CPU is always the fallback)",
    )
    parser.add_argument("--db", default=None, help="add events to this aggregate statistics database")
    parser.add_argument(
        "--input-size",
        default=None,
        help="detector input as N or HxW, multiples of 32; must match a fixed-size model (default: the model's)",
    )
    parser.add_argument(
        "--crop-to-gates",
        type=float,
        default=None,
        metavar="MARGIN_PX",
        help="detect only in the gate area grown by MARGIN_PX (more pixels for distant vehicles)",
    )
    parser.add_argument(
        "--baseline",
        action="store_true",
        help="add a naive pixels-per-frame estimate to each event, for comparison only",
    )
    parser.add_argument("--csv", default=None, help="write events to this new CSV file")
    parser.add_argument("--overlay", default=None, help="write a masked, annotated review video to this new .mp4 file")
    parser.add_argument("--face-model", default=None, help="YuNet face model, required with --overlay")
    parser.add_argument(
        "--speed-bands",
        default="60,100",
        help="overlay colours: green below LOW, yellow up to HIGH, red above (km/h), default 60,100",
    )
    return parser


def parse_input_size(text: str | None) -> tuple[int, int] | None:
    if text is None:
        return None
    parts = text.lower().split("x")
    if len(parts) == 1:
        parts = parts * 2
    if len(parts) != 2:
        raise ValueError("input size must be N or HxW")
    return int(parts[0]), int(parts[1])


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.video and ("://" in args.video or not Path(args.video).is_file()):
        print("--video must be an existing local file; use --stream for cameras", file=sys.stderr)
        return 2
    if args.overlay and not args.face_model:
        print("--overlay needs --face-model: frames are never written without face masking", file=sys.stderr)
        return 2
    for out in (args.overlay, args.csv):
        if out and Path(out).exists():
            print(f"{out} already exists; choose a new file name", file=sys.stderr)
            return 2
    try:
        input_size = parse_input_size(args.input_size)
        from .video.overlay import parse_bands

        bands = parse_bands(args.speed_bands)
    except ValueError as exc:
        print(f"invalid option: {exc}", file=sys.stderr)
        return 2

    from .detection.yolox_onnx import YoloxOnnxDetector
    from .speed.pipeline import SpeedPipeline
    from .tracking.bytetrack import ByteTrackAdapter

    site = load_site_config(args.site)
    calibration = None
    if args.calibration:
        from .calibration.record import CalibrationRecord

        calibration = CalibrationRecord.load(args.calibration)
        if args.allow_unvalidated_calibration:
            print("warning: using a calibration that may not have passed validation", file=sys.stderr)
        else:
            calibration.require_validated()
    providers = tuple(dict.fromkeys([*(args.provider or []), "CPUExecutionProvider"]))
    try:
        detector = YoloxOnnxDetector(
            args.model,
            input_size=input_size,
            score_threshold=args.score_threshold,
            threads=args.threads,
            providers=providers,
        )
    except ValueError as exc:
        print(f"invalid option: {exc}", file=sys.stderr)
        return 2
    if args.crop_to_gates is not None:
        from .detection.crop import CroppedDetector

        detector = CroppedDetector(detector, site, args.crop_to_gates)
    pipeline = SpeedPipeline(site, calibration=calibration)

    live = None
    source_label = "video"
    if args.video:
        from .video.reader import probe, read_frames

        info = probe(args.video)
        if calibration:
            calibration.check_frame(info.width, info.height)
        nominal_fps = info.nominal_fps or 30.0
        frames = read_frames(args.video, max_gap_s=site.max_frame_gap_s, max_frames=args.max_frames)
    else:
        from .camera.endpoints import EndpointError, validate_endpoint
        from .camera.live import LiveSource, opencv_opener

        if args.webcam is not None:
            target, source_label = args.webcam, f"webcam:{args.webcam}"
        else:
            url = os.environ.get("TRAFFICSPEED_STREAM_URL", "") if args.stream == "env" else args.stream
            try:
                target = validate_endpoint(url, frozenset(h.lower() for h in args.allow_host))
            except EndpointError as exc:
                print(f"refused camera endpoint: {exc}", file=sys.stderr)
                return 2
            source_label = target.redacted()
        live = LiveSource(opencv_opener(target), max_gap_s=site.max_frame_gap_s).start()
        nominal_fps = 30.0
        frames = live.frames()

    from .recognition.color import TrackColorAggregator

    tracker = ByteTrackAdapter(frame_rate=nominal_fps)
    colors = TrackColorAggregator()
    store = None
    if args.db:
        from .storage.aggregates import AggregateStore

        store = AggregateStore(args.db)
    baseline = None
    if args.baseline:
        from .speed.baseline import NaiveBaseline

        baseline = NaiveBaseline(site, nominal_fps)
    csv_out = overlay = None
    if args.csv:
        from .storage.events_csv import EventCsvWriter

        csv_out = EventCsvWriter(args.csv)
    if args.overlay:
        from .privacy.masking import YuNetFaceDetector
        from .video.overlay import OverlayWriter

        overlay = OverlayWriter(args.overlay, nominal_fps, site, YuNetFaceDetector(Path(args.face_model)), bands)
    exit_code = 0
    count = 0
    started = time.perf_counter()
    checked_size = False
    try:
        for frame in frames:
            if calibration and not checked_size:
                h, w = frame.image.shape[:2]
                calibration.check_frame(w, h)
                checked_size = True
            if frame.discontinuity:
                tracker.reset()
                if baseline:
                    baseline.reset()
            detections = detector.detect(frame.image)
            if overlay and overlay.detection_region is None and args.crop_to_gates is not None:
                overlay.detection_region = detector.region
            boxes = tracker.update(detections, frame.t)
            if baseline:
                baseline.update(boxes)
            for event in pipeline.step(frame.t, boxes, frame.discontinuity):
                record = event.to_dict()
                record["color"] = colors.result(event.track_id).color
                if baseline and event.status == "OK":
                    record.update(baseline.result(event.track_id, event.lane_id))
                if overlay and event.status == "OK":
                    overlay.record_speed(event.track_id, event.speed_kmh, event.sigma_kmh)
                if store:
                    store.add(record)
                if csv_out:
                    csv_out.write(record)
                print(json.dumps(record), flush=True)
            if overlay:
                mask_boxes = [tuple(b) for b in detections.xyxy] + [b.xyxy for b in boxes]
                overlay.write(frame.image, boxes, mask_boxes)
            # Votes belong to one continuous track: a reused ID must not inherit another vehicle's colour.
            if frame.discontinuity:
                colors.votes.clear()
            for track_id in pipeline.evicted:
                colors.forget(track_id)
                if baseline:
                    baseline.forget(track_id)
                if overlay:
                    overlay.forget(track_id)
            for box in boxes:
                colors.add(box.track_id, frame.image, box.xyxy)
            count += 1
            if args.max_frames and count >= args.max_frames:
                break
            if args.max_seconds and time.perf_counter() - started >= args.max_seconds:
                break
    except KeyboardInterrupt:
        pass
    except Exception as exc:
        from .video.overlay import MaskingError

        if not isinstance(exc, MaskingError):
            if overlay:
                overlay.abort()
            raise
        print(f"stopped: {exc}", file=sys.stderr)
        exit_code = 3
    finally:
        if live:
            live.stop()
        if csv_out:
            csv_out.close()
        if overlay:
            overlay.close()
    elapsed = time.perf_counter() - started
    summary = {
        "summary": True,
        "source": source_label,
        "frames_processed": count,
        "processing_fps": round(count / elapsed, 2) if elapsed > 0 else None,
    }
    if live:
        summary.update(
            capture_fps=round(live.stats.capture_fps() or 0.0, 2) or None,
            frames_captured=live.stats.captured,
            frames_dropped=live.stats.dropped,
            reconnects=live.stats.reconnects,
            stop_reason=live.stats.stop_reason or None,
        )
    if overlay:
        summary["overlay_frames"] = overlay.frames_written
    if csv_out:
        summary["csv_rows"] = csv_out.rows
    print(json.dumps(summary), file=sys.stderr)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
