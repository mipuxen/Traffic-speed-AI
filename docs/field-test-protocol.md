# Field test protocol: closed site, side view, two gates

Goal: compare the two-gate speed from 20–60 s iPhone clips with an independent reference speed, on a
closed site with one consenting driver. This is the first real-footage check of the pipeline. It does not
establish accuracy for public roads or other camera setups.

## 1. Site, permission and roles

- Use a site with controlled access. Get the owner's or operator's permission to drive and film there, and
  the driver's consent to be filmed. A private car park that is open to the public is not a closed site (see
  [legal-review.md](legal-review.md)).
- Pick a flat, dry, straight run. No pedestrians, other vehicles or public road in frame. Abort the pass if
  anyone enters.
- The driver only drives. A helper runs the phones, stopwatch and log. Tripod and people stay well outside the
  driving line, with room to reach steady speed before the first gate and to stop safely after the second.

## 2. Mark the gates

1. Choose a straight path the car can repeat. Mark gate A at 90° to the direction of travel with tape or chalk,
   then measure **D** along the path with a tape held flat and taut, and mark gate B parallel to A.
2. Make both lines **long**: from beyond the far side of the car to at least 1 m past the near-side wheels, on
   the camera side. The pipeline uses the bottom centre of the vehicle box, which in a side view sits on the
   near-side wheel track. That point must cross the line you mark.
3. Measure D twice. Log both readings and an uncertainty `sigma_d_m` (line width, tape placement). Use the
   ground-measured D in the site config, never a distance estimated from the image.
4. Suggested D: **15 m** (see the field-of-view note below). Cones go next to the lines, outside the path.

## 3. Camera setup

Field of view decides the geometry. The iPhone 1× camera in video covers roughly **1.2–1.4 × the distance**
horizontally (model-dependent). The frame must hold A, B and at least one car length beyond each gate, so that
the box is complete and stable at both crossings:

| D | Frame width needed | Camera distance from the path |
| --- | --- | --- |
| 10 m | about 20 m | about 15 m |
| 15 m | about 25 m | about 18–20 m |
| 20 m | about 30 m | about 22–25 m |

Check on the screen before recording; move the tripod back rather than shortening the margins.

| Setting | Value |
| --- | --- |
| Height | As high as is safe, at least 1.5 m; 2–3 m (a raised spot outside the course) shows the gate lines much better. At 1.4 m and 20 m away, a 4 m wide strip of ground is only about 20 pixel rows tall in 1080p. |
| Aim | Perpendicular to travel, centred between A and B, horizon level. Phone in landscape. |
| Lens | Rear 1× only, no zoom. Turn on **Lock Camera** (Settings → Camera → Record Video) so the phone cannot switch lenses mid-clip. |
| Video format | 1080p at 60 fps for the main series (30 fps as a second configuration, never mixed in one series). Turn off **Auto FPS / Auto Low Light FPS** and **HDR Video**. Formats → **Most Compatible** (H.264) is the simplest to decode. |
| Focus and exposure | Long-press a point between A and B at the car's distance until **AE/AF LOCK** shows. |
| Stabilisation | Turn off **Action Mode** and **Enhanced Stabilization**. The standard Camera app always applies some stabilisation, which can shift the image slightly against the ground. Note this in the log. A camera app that can turn stabilisation off fully is better if available. |

If the tripod moves, the lens changes or the clip is cropped, re-mark the gate pixels and give the setup a new
ID.

## 4. Site config for the clip

1. Copy the **original** clip to the Mac (Photos → File → Export → Export Unmodified Original, or AirDrop).
   Turn off iCloud Photos and other auto-upload before the session if the clips must stay local.
2. Click the gates on one frame of the clip and write the site config:

   ```bash
   trafficspeed-pick-gates clip01.mov --at 1.0 --distance 15.02 --sigma-d 0.03 --version field-setup1 --out site.json
   ```

   Click two points far apart on gate A, then two on gate B, and press Enter. Clicks are mapped back to
   native video pixels (never read coordinates from a scaled player screenshot). If the marking ends before
   the near-side wheel track, add `--extend 0.3`: only the line through the two points matters, and the
   segment must span the path of the box bottom. Check that the frame is not rotated.
3. Add `--sigma-t 0.02` for 30 fps clips (default 0.01 for 60 fps). Without a display,
   `python scripts/extract_frame.py clip01.mov --at 1.0 --out frame.png` saves the frame for reading pixels
   by hand, and `configs/example_site.json` shows the format.
4. Use one config per setup ID; re-pick if the tripod moved.

   `sigma_t_s` 0.01 (60 fps) or 0.02 (30 fps) is a starting assumption, not a measured value. This test is
   how to estimate it. No road-plane calibration is needed for the two-gate speed. Skip `--calibration` in the
   first session: a side view from 1.5 m gives a poorly conditioned homography.

## 5. Independent reference

| Method | How | Uncertainty |
| --- | --- | --- |
| GPS speed app on a second phone fixed in the car | Log speed with timestamps. Hold a steady speed from well before A to after B, and average the samples of that steady stretch. At 30 km/h, 15 m takes 1.8 s, so a 1 Hz app gives only one or two samples inside A–B. | Log the app, sample rate and dropouts. Never use a single on-screen reading. |
| Stopwatch at the cones | The observer stands level with the gates, outside the path, and starts and stops on the same point of the car (for example the front wheel) at A and B. `v_ref = 3.6 × D / Δt`. Two observers timing independently show the repeatability. | With a per-press error σ_p, `σ_v ≈ v × hypot(σ_D / D, √2 σ_p / Δt)`. With σ_p = 0.07 s at 30 km/h over 15 m, that is about ±1.6 km/h. Write `unknown` if σ_p was not estimated. |

Keep the driver's target speed (20/30/40 km/h) and the measured reference in separate columns. The target
is not a reference.

## 6. Passes

1. One slow trial pass each way. Run the estimator on it and check that A, B and the bottom of the car are
   visible and that exactly one `OK` event appears.
2. Main series: **3 passes per speed per direction**, at 20 and 30 km/h (12 passes). Add 40 km/h only if the
   site rules, run-up length and stopping distance allow it (18 passes).
3. Start recording before the car reaches the first gate and stop a few seconds after the second. One car per
   clip.
4. Run each clip and keep its output:

   ```bash
   trafficspeed --video clip01.mov --site site.json --model models/yolox_s.onnx > results/01.jsonl
   ```

5. Repeat a pass (and log why) for camera movement, a missing reference or an intruder. Keep passes where
   the estimator produced no result. They count in the summary.

## 7. Log and comparison

Fill [field-test-log-template.csv](field-test-log-template.csv), one row per pass:

| Column | Content |
| --- | --- |
| `pass_id` | Matches `results/<pass_id>.jsonl` |
| `clip` | Clip file name |
| `direction` | `A_TO_B` or `B_TO_A`, as the pipeline reports it |
| `target_kmh` | The driver's target |
| `ref_method`, `ref_kmh`, `ref_sigma_kmh` | Reference method, value and uncertainty (empty if missing) |
| `status` | Empty for a valid pass; `excluded` with a `note` for a pass not to be compared |
| `note` | Camera moved, focus lost, intruder, and so on |

Also record once per session: setup ID, D and both readings, camera height, distance from the path, video
mode, phone model and iOS version, stabilisation settings, weather and light.

```bash
python -m trafficspeed.evaluation.field_compare field-log.csv --results results/
```

The command prints every pass with its outcome, then a summary by direction and target speed:

- `COMPARED`
- `NO_ESTIMATE`
- `NO_REFERENCE`
- `MULTIPLE_ESTIMATES`
- `DIRECTION_MISMATCH`
- `EXCLUDED`

The summary gives the mean, SD, mean absolute and maximum difference (estimate minus reference) and counts
of each failure. Report those counts together with the differences, so the result does not rest only on the
clips that worked.

## Privacy

The clips show the driver and the plate. Keep them on the Mac, never commit them to the repository, and
delete them (and any extracted frames) once the comparison is done, unless the driver agreed to longer
storage. Publish only the aggregate comparison table.
