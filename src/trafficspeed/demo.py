"""Known-answer demo of the measurement core on synthetic tracks.

    python -m trafficspeed.demo            # or: trafficspeed-demo

Two synthetic vehicles in a side view drive through ``configs/demo_site.json``.
Lane 1 goes A -> B at 15 m/s (54 km/h). Lane 2 goes B -> A at 10 m/s (36 km/h).
Scale: 24 px per metre, so the gates 360 px apart are 15 m apart. Frames are
25 fps with four frames missing, so timing must come from timestamps, not
frame counts.

This skips detection and tracking: the boxes are generated, not detected. It
checks the gate, timing and uncertainty logic end to end and needs no model,
video or network. It says nothing about real-world accuracy.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Iterator
from pathlib import Path

from .config import SiteConfig, load_site_config
from .speed.pipeline import SpeedEvent, SpeedPipeline
from .tracking.bytetrack import TrackedBox

FRAME_SIZE = (960, 360)  # width, height
FPS = 25.0
DURATION_S = 3.2
DROPPED_FRAMES = frozenset({30, 31, 32, 33})

# track_id: (lane bottom y, x at t=0, vx in px/s); 24 px = 1 m
VEHICLES = {
    1: (180.0, 100.0, 360.0),
    2: (270.0, 900.0, -240.0),
}
CAR_W, CAR_H = 100.0, 50.0

EXPECTED = [
    {"track_id": 1, "lane_id": "lane-1", "direction": "A_TO_B", "speed_kmh": 54.0, "t": 1.5556},
    {"track_id": 2, "lane_id": "lane-2", "direction": "B_TO_A", "speed_kmh": 36.0, "t": 2.5},
]


def default_site_path() -> Path:
    return Path(__file__).resolve().parents[2] / "configs" / "demo_site.json"


def boxes_at(t: float) -> list[TrackedBox]:
    out = []
    for track_id, (y_bottom, x0, vx) in VEHICLES.items():
        x = x0 + vx * t
        if 0.0 <= x <= FRAME_SIZE[0]:
            out.append(TrackedBox(track_id, (x - CAR_W / 2, y_bottom - CAR_H, x + CAR_W / 2, y_bottom), 0.9, "car"))
    return out


def frames() -> Iterator[tuple[float, bool, list[TrackedBox]]]:
    n = int(DURATION_S * FPS)
    for i in range(n + 1):
        if i in DROPPED_FRAMES:
            continue
        t = i / FPS
        yield t, False, boxes_at(t)


def run_demo(site: SiteConfig) -> list[SpeedEvent]:
    return list(SpeedPipeline(site).run(frames()))


def check(events: list[SpeedEvent]) -> list[str]:
    """Return a list of mismatches against EXPECTED (empty when the demo passes)."""
    problems = []
    measured = [e for e in events if e.status == "OK"]
    if len(measured) != len(EXPECTED):
        problems.append(f"expected {len(EXPECTED)} OK events, got {len(measured)}")
    for exp, got in zip(EXPECTED, measured):
        for key in ("track_id", "lane_id", "direction"):
            if getattr(got, key) != exp[key]:
                problems.append(f"track {exp['track_id']}: {key} {getattr(got, key)!r} != {exp[key]!r}")
        if abs(got.speed_kmh - exp["speed_kmh"]) > 0.01:
            problems.append(f"track {exp['track_id']}: speed {got.speed_kmh} != {exp['speed_kmh']}")
        if abs(got.t - exp["t"]) > 1e-3:
            problems.append(f"track {exp['track_id']}: t {got.t:.4f} != {exp['t']}")
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="trafficspeed-demo", description="Known-answer demo on synthetic tracks.")
    parser.add_argument("--site", type=Path, default=None, help="defaults to configs/demo_site.json")
    parser.add_argument(
        "--baseline",
        action="store_true",
        help="also show the naive frame-count estimate, which the four missing frames bias upwards",
    )
    args = parser.parse_args(argv)
    path = args.site or default_site_path()
    if not path.is_file():
        print(f"{path} not found; run from a source checkout or pass --site configs/demo_site.json", file=sys.stderr)
        return 2
    site = load_site_config(path)
    events = run_demo(site)
    baseline = None
    if args.baseline:
        from .speed.baseline import NaiveBaseline

        baseline = NaiveBaseline(site, FPS)
        for _, _, boxes in frames():
            baseline.update(boxes)
    for event in events:
        record = event.to_dict()
        if baseline and event.status == "OK":
            record.update(baseline.result(event.track_id, event.lane_id))
        print(json.dumps(record))
    problems = check(events)
    if problems:
        for p in problems:
            print(f"MISMATCH: {p}", file=sys.stderr)
        return 1
    print("demo OK: 2 events match the known answer (54.00 km/h A_TO_B, 36.00 km/h B_TO_A)", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
