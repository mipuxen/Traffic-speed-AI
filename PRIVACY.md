# Privacy

TrafficSpeed AI measures vehicle speed. It is designed to avoid identifying people.

## What is processed

- Video frames, in memory only, for detection and tracking. These frames are identifiable: faces and
  plates are present in memory while the detector and tracker run. Nothing downstream changes that.
- Per-vehicle results: time, temporary track number, lane, speed, uncertainty, direction, vehicle class, colour and calibration version.
- Only the video stream is opened. Audio is never decoded or captured.

## What is never done

- No raw (unmasked) video, frames, screenshots, plate crops or audio are written to disk.
- By default no frame is shown or exported: the CLI prints JSON results and the dashboard shows aggregate
  statistics only. The one exception is the opt-in `--overlay` review video described below.
- No licence plate text is read, stored or searched.
- No face recognition, owner lookup, cross-camera matching or movement history.
- Track numbers are temporary and restart every session.
- No data is sent to any external service.

## Masking and the opt-in review video

`trafficspeed.privacy.masking.redact_frame` pixelates faces (YuNet) and a fixed lower band of each
vehicle box where plates usually sit. It returns `None` instead of an unmasked frame when the face
detector is missing or fails.

`trafficspeed --overlay review.mp4 --face-model ...` is the only command that writes frames. It:

- refuses to start without a face model, and never overwrites an existing file;
- masks every frame before drawing on it: faces, and the plate band of every detected vehicle (all
  detections, not only confirmed tracks);
- with `--crop-to-gates`, also pixelates everything outside the detection region, because vehicles there
  are not detected and their plates could not be masked;
- stops and deletes the partial file the first time masking fails;
- writes only to the local path you give. Nothing is uploaded.

Limits:

- Face-detector recall on roadside footage has not been measured.
- The plate band (lower 45 % of the vehicle box) is a heuristic. A plate above that band, for example on
  a truck or with a loose box, is not covered, and a vehicle the detector misses inside the gate area is
  not masked at all. The code cannot know what it missed.

So treat a review video as possibly identifiable: watch it yourself before showing anyone, keep it local,
and delete it when the review is done. Do not publish review videos of public-road footage.

`--csv events.csv` writes the same per-vehicle fields as the JSON output (no images, plates or location)
to a new local file.

## Retention

The command line prints results to standard output; where that output goes is your decision. Keep only what you need, and delete it when the purpose is met. Results contain no location data unless you add it.

## Your responsibilities

Recording people or vehicles in public places is regulated. In South Korea, read [docs/legal-review.md](docs/legal-review.md) before any capture outside a closed, consented test site. This tool does not make any recording lawful by itself.
