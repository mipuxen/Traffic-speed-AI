# Privacy

TrafficSpeed AI measures vehicle speed. It is designed to avoid identifying people.

## What is processed

- Video frames, in memory only, for detection and tracking. These frames are identifiable: faces and
  plates are present in memory while the detector and tracker run. Nothing downstream changes that.
- Per-vehicle results: time, temporary track number, lane, speed, uncertainty, direction, vehicle class, colour and calibration version.
- Only the video stream is opened. Audio is never decoded or captured.

## What is never done

- No raw video, frames, screenshots, plate crops or audio are written to disk.
- No frame is shown or exported by any command in this repository: the CLI prints JSON results and the
  dashboard shows aggregate statistics only.
- No licence plate text is read, stored or searched.
- No face recognition, owner lookup, cross-camera matching or movement history.
- Track numbers are temporary and restart every session.
- No data is sent to any external service.

## Masking (library function, not yet wired to any output)

`trafficspeed.privacy.masking.redact_frame` pixelates faces (YuNet) and a fixed lower band of each
vehicle box where plates usually sit. It returns `None` instead of an unmasked frame when the face
detector is missing or fails. Limits that matter before it is ever used for a preview or export:

- No command currently calls it, because no command outputs frames.
- Face-detector recall on roadside footage has not been measured.
- The plate band (lower 45 % of the vehicle box) is a heuristic. A plate above that band, for example on
  a truck or with a loose box, is not covered, and the function cannot know that it missed it.

Any future frame output must treat masking as best effort and keep frames local.

## Retention

The command line prints results to standard output; where that output goes is your decision. Keep only what you need, and delete it when the purpose is met. Results contain no location data unless you add it.

## Your responsibilities

Recording people or vehicles in public places is regulated. In South Korea, read [docs/legal-review.md](docs/legal-review.md) before any capture outside a closed, consented test site. This tool does not make any recording lawful by itself.
