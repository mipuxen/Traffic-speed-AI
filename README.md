<p align="center"><img src="assets/banner.png" width="100%" alt="TrafficSpeed AI banner: cars on a two-lane road passing gate lines A and B, one labelled 72 ± 1 km/h"></p>

# TrafficSpeed AI

Camera-based vehicle speed estimation with surveyed gates, timestamp-based timing and explicit uncertainty,
processed locally. Research and educational project. Not an enforcement or surveillance tool.

<p align="center"><img src="assets/demo-synthetic.gif" width="100%" alt="Synthetic demo: two generated boxes drive through gates A and B 15 m apart in opposite lanes; the pipeline reports 54.00 km/h A_TO_B and 36.00 km/h B_TO_A"></p>

*Synthetic demo: the road and boxes are generated, not filmed; the speed labels are the pipeline's real output
for those tracks. Real-footage validation has not been done yet (see [Validation status](#validation-status)).*

## What ships today

| Component | Status |
| --- | --- |
| Recorded-video CLI (`trafficspeed --video`) | Works: YOLOX-s detection, ByteTrack, two-gate speed per vehicle as JSON lines, with colour. |
| Live input (`--webcam`, `--stream`) | Works: local cameras only, capture timestamps, bounded queue, reconnect handling. |
| Calibration (`trafficspeed-calibrate`) | Works: undistortion, homography, independent validation, optional road-plane cross-check. |
| Local dashboard (`trafficspeed-dashboard`) | Works: hourly aggregates only, token auth, localhost by default. |
| Known-answer demo (`trafficspeed-demo`) | Works: synthetic tracks, no model or video needed. |
| Privacy masking | Library helper only. No command outputs frames, so nothing calls it yet; coverage is limited (see [PRIVACY.md](PRIVACY.md)). |
| Make/model recognition | Interface only; always answers `unknown` until a model trained on legally usable data exists. |

## Quickstart with a known answer

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[video,dev]"
trafficspeed-demo
```

Expected: exactly two events and exit code 0.

```json
{"t": 1.5555555555555556, "track_id": 1, "lane_id": "lane-1", "status": "OK", "speed_kmh": 54.0, "sigma_kmh": 0.77, "direction": "A_TO_B", "method": "TWO_GATE", "class_name": "car", "class_confidence": 0.9, "calibration_version": "demo-synthetic-v1"}
{"t": 2.5, "track_id": 2, "lane_id": "lane-2", "status": "OK", "speed_kmh": 36.0, "sigma_kmh": 0.35, "direction": "B_TO_A", "method": "TWO_GATE", "class_name": "car", "class_confidence": 0.9, "calibration_version": "demo-synthetic-v1"}
```

The demo ([src/trafficspeed/demo.py](src/trafficspeed/demo.py), site [configs/demo_site.json](configs/demo_site.json)) feeds
generated boxes straight into the speed pipeline, so it skips detection and tracking. It has gates 15 m apart
at 24 px/m, vehicles at 15 m/s and 10 m/s, 25 fps with four frames missing. It checks gates, timing and
uncertainty end to end. It says nothing about real-world accuracy.

## Your own recorded video

```bash
python scripts/download_weights.py      # YOLOX-s (Apache-2.0) and YuNet (MIT) ONNX, SHA-256 verified
trafficspeed-pick-gates clip.mp4 --distance 15.02 --sigma-d 0.03 --out site.json
```

The picker shows one frame: click two points on gate A and two on gate B, press Enter. Clicks are mapped to
native video pixels, and the config is validated before it is written. `--extend 0.3` lengthens the gates
along their own line when the marking stops short of the near-side wheels. Then run:

```bash
trafficspeed --video clip.mp4 --site site.json --model models/yolox_s.onnx
# on Apple silicon, optionally: --provider CoreMLExecutionProvider
```

Each line is one vehicle traversal: `OK` with speed and 1-sigma uncertainty, `IMPLAUSIBLE` (outside the
configured range, never clipped), or `FAILED` with a typed reason such as `TRACK_LOST`, `ID_SWITCH`,
`U_TURN`, `LANE_MISMATCH` or `MISSING_GATE`. For a camera setup and test procedure, see
[docs/field-test-protocol.md](docs/field-test-protocol.md).

## How it measures

![Architecture: source, YOLOX detector, ByteTrack, gate crossing and math core, with road-plane check, colour and privacy masking](docs/architecture.svg)

- Gates A and B are physical lines on the road with an independently measured distance D.
- Time comes from decoded presentation timestamps (files) or a monotonic clock at capture (live), never from frame counts.
- The crossing time is interpolated between frames where the box's bottom centre crosses the line. A crossing
  counts only once the point is `gate_margin_px` past the line, so touches and jitter are ignored.
- Every crossing in one frame interval is processed in time order. A track is bound to one lane, and loses
  all state on a gap, ID switch or stream discontinuity.
- Adversarial cases are pinned by [tests/unit/test_gate_regressions.py](tests/unit/test_gate_regressions.py):
  both gates in one frame, touch and retreat, reused IDs, lane changes, return trips and variable frame rate.

Core formulas:

- Two-gate speed: `v = D / (t2 - t1)` in m/s; km/h = 3.6 × m/s.
- Gate-crossing time: `alpha = q0 / (q0 - q1)`, `t = t0 + alpha (t1 - t0)`.
- Uncertainty (independent errors): `sigma_v = hypot(sigma_D, v sigma_dt) / dt`, where `sigma_dt = sqrt(2) sigma_t`.

## Validation status

- All tests use synthetic data. **No real-footage accuracy has been measured yet.**
- Next step: a closed-site test with a consenting driver, an independent reference, both directions, and every
  missed or rejected pass reported ([protocol](docs/field-test-protocol.md), comparison with
  `trafficspeed-field-compare`).
- Performance: `scripts/benchmark.py` reports environment, execution provider and per-stage timing (decode,
  detection, tracking, speed) for a given clip. No reference numbers are published yet.

## Calibration (optional road-plane cross-check)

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

5. Use the same `version` string as `calibration_version` in the site config and run with `--calibration calibration.json`.
   Each OK event then also carries `crosscheck_kmh`: a road-plane least-squares speed over the same traversal.
   A large disagreement between the two methods points to a calibration or tracking problem.

## Live cameras

```bash
trafficspeed --webcam 0 --site site.json --model models/yolox_s.onnx --max-seconds 60
TRAFFICSPEED_STREAM_URL='rtsp://user:pass@192.168.0.20:8554/live' \
  trafficspeed --stream env --site site.json --model models/yolox_s.onnx
```

- A phone works through any local-network RTSP/HTTP camera app; keep it on a tripod, on a trusted Wi-Fi, with no cloud relay.
- Only private or loopback IP addresses are accepted; a hostname must be passed with `--allow-host`. Public hosts and cloud metadata addresses are refused. Logs show only `scheme://host:port`.
- Timestamps come from a monotonic clock right after each frame is grabbed. Frames sit in a small bounded queue; when processing is slower than the camera, the oldest frame is dropped and counted.
- A reconnect or a gap larger than `max_frame_gap_s` resets all tracks, so no speed spans a gap.
- The summary on stderr reports capture FPS, processing FPS, dropped frames and reconnects separately.

## Review video, CSV and naive baseline

```bash
trafficspeed --video clip.mp4 --site site.json --model models/yolox_s.onnx \
  --overlay review.mp4 --face-model models/face_detection_yunet_2023mar.onnx \
  --csv events.csv --baseline --crop-to-gates 60
```

- `--overlay` writes a local review video: gates, each vehicle box coloured by its measured speed
  (green below 60, yellow 60 to 100, red above 100 km/h, grey until measured; change with
  `--speed-bands 30,50`), and a label with the temporary track number and speed +- sigma. Every frame is
  masked before drawing, and the run stops and deletes the file if masking fails. See [PRIVACY.md](PRIVACY.md).
- `--csv` writes the events to a new CSV file (never overwrites).
- `--baseline` adds `baseline_1frame_kmh` and `baseline_mean_kmh` to each measured event: the
  pixels-per-frame x nominal-fps estimate that many simple projects use, with one pixels-per-metre value per
  lane. It is there to show how much the two-gate method changes the answer, and
  `trafficspeed-field-compare` scores both against the field reference on the same passes.
  `trafficspeed-demo --baseline` shows the effect of four missing frames: 64.8 km/h instead of 54.0.
- `--crop-to-gates MARGIN_PX` runs the detector only on the gate area plus a margin, so distant vehicles
  keep more pixels in the fixed 640x640 model input. `--input-size` is available for models exported with
  a dynamic or larger input; the stock `yolox_s.onnx` only accepts 640.

## Local dashboard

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

## Vehicle attributes

- **Colour**: HSV votes from a body-panel band of each box, summed over all frames of a track. If no colour wins at least 45 % of the votes, the answer is `unknown`. Every speed event from the CLI carries `color`.
- **Make/model** (placeholder): a classifier interface with hierarchical labels, top-k alternatives, multi-frame averaging and rejection to `unknown`. No model ships: CompCars and Stanford Cars are research-only and mostly pre-2016.
- No plate text is read, stored or searched.

## Security, privacy and legal

- [SECURITY.md](SECURITY.md): threat model, network behaviour, how to report a vulnerability.
- [PRIVACY.md](PRIVACY.md): what is processed, what is never done, and the limits of the masking helper.
- [docs/legal-review.md](docs/legal-review.md): South Korean law research notes and checklist before any public-road capture.

## Dependencies and licences

| Package | Use | Licence |
| --- | --- | --- |
| YOLOX-s weights (Megvii) | vehicle detection | Apache-2.0 |
| YuNet weights (OpenCV Zoo) | face detection for masking | MIT |
| onnxruntime | model inference | MIT |
| trackers (Roboflow) | ByteTrack multi-object tracking | Apache-2.0 |
| supervision | detection container for trackers | MIT |
| PyAV | decoding and presentation timestamps | BSD-3-Clause (bundled FFmpeg and codecs: see [legal-review.md](docs/legal-review.md#dependencies-and-licences)) |
| numpy, opencv-python | arrays, resizing | BSD-3-Clause, Apache-2.0 |

Ultralytics YOLO (AGPL-3.0) and YOLOv6/YOLOv9 (GPL-3.0), including YOLOv9-based plate detectors, are deliberately not used.

## Asset provenance

- `assets/banner.png`: AI-generated illustration. The road, cars and the "72 ± 1 km/h" label are
  illustrative only, not a measurement from this software.
- `assets/demo-synthetic.gif`: rendered by `scripts/render_demo_gif.py` from the synthetic demo; the speed labels are the pipeline's output.
- `assets/logo.svg`, `assets/logo-light.svg`, `docs/architecture.svg`: hand-written SVG in this repository.
- `assets/screenshots/dashboard-synthetic.png`: screenshot of the real dashboard with synthetic data.

## Limitations

- Bottom-centre of the box approximates the road-contact point; error depends on viewpoint.
- Crossing times are interpolated in image space, which assumes constant image velocity between two frames.
- The homography assumes a flat road inside the ROI; slopes and curves need separate planes or must be excluded.
- Not for enforcement. Use only footage you are authorised to process.

## Run the tests

```bash
python -m pytest            # with pytest installed
PYTHONPATH=src python -m unittest discover -s tests -t .   # zero installs
```

Passing synthetic tests do not prove real-world accuracy.
