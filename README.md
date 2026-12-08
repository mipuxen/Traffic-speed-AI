# TrafficSpeed AI

Camera-based vehicle speed estimation with calibrated gates, uncertainty and privacy-first local processing. Research and educational project. Not an enforcement or surveillance tool.

## Status

- Stage 1A (done): pure-Python math core (`src/trafficspeed/mathcore`).
- Stage 1B (in progress): recorded-video MVP. Video file in, one JSON speed event per vehicle out. No live camera, no UI, no plate reading.

## Pipeline

```text
video file --PTS timestamps--> YOLOX detector --boxes--> ByteTrack --track IDs-->
road-contact point --> gate A / gate B crossing (sub-frame interpolation) --> math core --> speed +/- uncertainty
```

Two gates are physical lines on the road with an independently measured distance D between them.
Crossing times are interpolated between frames, so timing is not limited to whole frames.
Speeds outside a plausible range are reported as `IMPLAUSIBLE`, never clipped. ID switches,
frame gaps, U-turns and stale calibration produce a typed failure instead of a number.

## Setup (Stage 1B)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[video,dev]"
python scripts/download_weights.py      # YOLOX-s ONNX (Apache-2.0), SHA-256 verified
```

Edit `configs/example_site.json`: draw gate A and gate B in image pixels and enter the measured distance.

```bash
trafficspeed path/to/video.mp4 --site configs/example_site.json --model models/yolox_s.onnx
```

Example output line:

```json
{"t": 3.52, "track_id": 4, "lane_id": "lane-1", "status": "OK", "speed_kmh": 71.8, "sigma_kmh": 1.2, "direction": "A_TO_B", "method": "TWO_GATE", "class_name": "car", "class_confidence": 0.87, "calibration_version": "example-v1"}
```

## Dependencies and licences

| Package | Use | Licence |
| --- | --- | --- |
| YOLOX-s weights (Megvii) | vehicle detection | Apache-2.0 |
| onnxruntime | model inference on CPU | MIT |
| trackers (Roboflow) | ByteTrack multi-object tracking | Apache-2.0 |
| supervision | detection container for trackers | MIT |
| PyAV | decoding and presentation timestamps | BSD-3-Clause |
| numpy, opencv-python | arrays, resizing | BSD-3-Clause, Apache-2.0 |

Ultralytics YOLO (AGPL-3.0) and YOLOv6/YOLOv9 (GPL-3.0) are deliberately not used.

## Limitations

- Bottom-centre of the box approximates the road-contact point; error depends on viewpoint.
- Accuracy has only been tested on synthetic data. No real-world accuracy claim until validation against an independent reference (Stage 2).
- Not for enforcement. Use only recorded footage you are authorised to process.

## Run the tests

```bash
python -m pytest            # with pytest installed
PYTHONPATH=src python -m unittest discover -s tests -t .   # zero installs
```

Passing synthetic tests do not prove real-world accuracy.

## Core formulas

- Two-gate speed: `v = D / (t2 - t1)` in m/s; km/h = 3.6 × m/s.
- Gate-crossing time: `alpha = q0 / (q0 - q1)`, `t = t0 + alpha (t1 - t0)`.
- Uncertainty (independent errors): `sigma_v = hypot(sigma_D / dt, D sigma_dt / dt^2)`.
