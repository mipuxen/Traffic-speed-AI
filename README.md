<p align="center"><img src="assets/banner.png" width="100%" alt="TrafficSpeed AI banner: cars on a two-lane road passing gate lines A and B, one labelled 72 ± 1 km/h"></p>

# TrafficSpeed AI

Camera-based vehicle speed estimation with calibrated gates, uncertainty and privacy-first local processing. Research and educational project. Not an enforcement or surveillance tool.

## Status

- Stage 1A (done): pure-Python math core (`src/trafficspeed/mathcore`).
- Stage 1B (done): recorded-video MVP. Video file in, one JSON speed event per vehicle out.
- Stage 2 (done): calibration (lens undistortion, homography, independent validation, versioned records, road-plane cross-check) and live local cameras (webcam, phone or IP stream on the local network).
- Stage 4 (in progress): logo, diagrams, security and privacy policies, local dashboard with aggregate-only storage.
- Stage 3 (done, make/model model pending data): body colour per track, face and plate masking, and a make/model interface that answers `unknown` until a model trained on legally usable data exists.

## Pipeline

![Architecture: source, YOLOX detector, ByteTrack, gate crossing and math core, with road-plane check, colour and privacy masking](docs/architecture.svg)

Two gates are physical lines on the road with an independently measured distance D between them.
Crossing times are interpolated between frames, so timing is not limited to whole frames.
Speeds outside a plausible range are reported as `IMPLAUSIBLE`, never clipped. ID switches,
frame gaps, U-turns and stale calibration produce a typed failure instead of a number.

## Setup (Stage 1B)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[video,dev]"
python scripts/download_weights.py      # YOLOX-s (Apache-2.0) and YuNet (MIT) ONNX, SHA-256 verified
```

Edit `configs/example_site.json`: draw gate A and gate B in image pixels and enter the measured distance.

```bash
trafficspeed --video path/to/video.mp4 --site configs/example_site.json --model models/yolox_s.onnx
```

Example output line:

```json
{"t": 3.52, "track_id": 4, "lane_id": "lane-1", "status": "OK", "speed_kmh": 71.8, "sigma_kmh": 1.2, "direction": "A_TO_B", "method": "TWO_GATE", "class_name": "car", "class_confidence": 0.87, "calibration_version": "example-v1"}
```

## Calibration (Stage 2)

1. Fix the camera (tripod). Any change in pose, zoom, crop, resolution or stabilisation needs a new calibration.
2. On the flat road, mark at least 4 points with measured coordinates in meters (no three on one line), plus extra control points and tape-measured distances that are **not** used in the fit.
3. Read their pixel positions from one frame and fill a points file like `configs/example_points.json`.
4. Fit and validate:

```bash
trafficspeed-calibrate configs/example_points.json --out calibration.json
```

The command fails (exit 1) unless independent control points or distances confirm the fit
(defaults: control error <= 0.3 m, distance error <= 2 %). A failing fit is written to
`calibration.rejected.json` for inspection, never to `--out`, and `trafficspeed` refuses a record whose
report fails unless `--allow-unvalidated-calibration` is given. Points outside the validated region (ROI)
or beyond the road plane's horizon return no metric position rather than an extrapolated one.

5. Use the same `version` string as `calibration_version` in the site config and run:

```bash
trafficspeed --video video.mp4 --site site.json --model models/yolox_s.onnx --calibration calibration.json
```

Each OK event then also carries `crosscheck_kmh`: a road-plane least-squares speed over the same traversal.
A large disagreement between the two methods points to a calibration or tracking problem.

## Live cameras (Stage 2)

```bash
trafficspeed --webcam 0 --site site.json --model models/yolox_s.onnx --max-seconds 60
TRAFFICSPEED_STREAM_URL='rtsp://user:pass@192.168.0.20:8554/live' \
  trafficspeed --stream env --site site.json --model models/yolox_s.onnx
```

- A phone works through any local-network RTSP/HTTP camera app; keep it on a tripod, on a trusted Wi-Fi, with no cloud relay.
- Only private or loopback IP addresses are accepted; a hostname must be passed with `--allow-host`. Public hosts and cloud metadata addresses are refused. Credentials are never printed.
- Timestamps come from a monotonic clock right after each frame is grabbed, not from inference time. Frames sit in a small bounded queue; when processing is slower than the camera, the oldest frame is dropped and counted.
- A reconnect or a gap larger than `max_frame_gap_s` resets all tracks, so no speed spans a gap.
- The summary on stderr reports capture FPS, processing FPS, dropped frames and reconnects separately.

## Vehicle attributes and privacy (Stage 3)

- **Colour**: HSV votes from a body-panel band of each box (below the glass, above the wheels), summed over all frames of a track. If no colour wins at least 45 % of the votes, the answer is `unknown`. Every speed event carries `color`.
- **Make/model**: a classifier interface with hierarchical labels (make, model, year range), top-k alternatives, multi-frame averaging and rejection to `unknown` below 0.6 probability. No model ships yet: CompCars and Stanford Cars are research-only and mostly pre-2016, so they cannot recognise current Korean models such as the Avante, K5 or GV80.
- **Masking**: faces are found with YuNet and pixelated; every vehicle's lower band, where plates sit, is pixelated as well, because no plate detector with a suitable licence is bundled. If the face detector is missing or fails, the frame is withheld instead of shown unmasked.
- No plate text is read, stored or searched.

## Dependencies and licences

| Package | Use | Licence |
| --- | --- | --- |
| YOLOX-s weights (Megvii) | vehicle detection | Apache-2.0 |
| YuNet weights (OpenCV Zoo) | face detection for masking | MIT |
| onnxruntime | model inference on CPU | MIT |
| trackers (Roboflow) | ByteTrack multi-object tracking | Apache-2.0 |
| supervision | detection container for trackers | MIT |
| PyAV | decoding and presentation timestamps | BSD-3-Clause |
| numpy, opencv-python | arrays, resizing | BSD-3-Clause, Apache-2.0 |

Ultralytics YOLO (AGPL-3.0) and YOLOv6/YOLOv9 (GPL-3.0), including YOLOv9-based plate detectors, are deliberately not used.

## Local dashboard (Stage 4)

```bash
pip install -e ".[video,dashboard]"
trafficspeed --video clip.mp4 --site site.json --model models/yolox_s.onnx --db stats.sqlite
trafficspeed-dashboard --db stats.sqlite        # prints an access token; open http://127.0.0.1:8765/
```

![Dashboard with synthetic demo data](assets/screenshots/dashboard-synthetic.png)

*Screenshot of the running dashboard filled with synthetic demo data, not real traffic.*

- Binds to 127.0.0.1; a LAN address needs `--lan` and must be private. Every API call needs the token printed at start-up; repeated bad tokens are rate-limited.
- Host-header check, no CORS, strict Content Security Policy, no external fonts or scripts.
- The database holds only hourly counts and speed sums per lane, direction, class and colour. No track IDs, images, plates or locations. "Delete all statistics" on the Privacy page empties it.

## Security, privacy and legal

- [SECURITY.md](SECURITY.md): threat model, network behaviour, how to report a vulnerability.
- [PRIVACY.md](PRIVACY.md): what is processed and what is never done.
- [docs/legal-review.md](docs/legal-review.md): checklist before any public-road capture in South Korea.

## Asset provenance

- `assets/banner.png`: AI-generated illustration. The road, cars and the "72 ± 1 km/h" label are
  illustrative only, not a measurement from this software.
- `assets/logo.svg`, `assets/logo-light.svg`, `docs/architecture.svg`: hand-written SVG in this repository.
- `assets/screenshots/dashboard-synthetic.png`: screenshot of the real dashboard with synthetic data.

## Limitations

- Bottom-centre of the box approximates the road-contact point; error depends on viewpoint.
- The homography assumes a flat road inside the ROI; slopes and curves need separate planes or must be excluded.
- Accuracy has only been tested on synthetic data. No real-world accuracy claim until validation against an independent reference.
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
