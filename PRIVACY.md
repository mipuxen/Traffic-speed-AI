# Privacy

TrafficSpeed AI measures vehicle speed. It is designed to avoid identifying people.

## What is processed

- Video frames, in memory only, for detection and tracking.
- Per-vehicle results: time, temporary track number, lane, speed, uncertainty, direction, vehicle class, colour and calibration version.

## What is never done

- No raw video, frames, screenshots, plate crops or audio are written to disk.
- No licence plate text is read, stored or searched.
- No face recognition, owner lookup, cross-camera matching or movement history.
- Track numbers are temporary and restart every session.
- No data is sent to any external service.

## Masking

Before any frame is shown or exported, faces (YuNet) and every vehicle's plate band are pixelated irreversibly. If masking cannot be guaranteed, for example because the face detector is missing or fails, the frame is withheld.

## Retention

The command line prints results to standard output; where that output goes is your decision. Keep only what you need, and delete it when the purpose is met. Results contain no location data unless you add it.

## Your responsibilities

Recording people or vehicles in public places is regulated. In South Korea, read [docs/legal-review.md](docs/legal-review.md) before any capture outside a closed, consented test site. This tool does not make any recording lawful by itself.
