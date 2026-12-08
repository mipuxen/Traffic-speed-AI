"""Fit and validate a calibration from measured correspondences.

Usage:
    python -m trafficspeed.calibration.fit_cli points.json --out calibration.json

points.json (all world coordinates in meters on the road plane):
{
  "version": "site-a-2026-12-08",
  "image_size": [1920, 1080],
  "roi": [[u, v], ...],                      # region where the flat-road model was validated
  "fit": [{"image": [u, v], "world": [x, y]}, ...],          # >= 4, no three collinear
  "control": [{"image": [u, v], "world": [x, y]}, ...],      # independent, not used in the fit
  "distance_checks": [{"image_a": [u, v], "image_b": [u, v], "measured_m": 10.0}],
  "intrinsics": {"fx": ..., "fy": ..., "cx": ..., "cy": ..., "dist": [k1, k2, p1, p2, k3]}   # optional
}
Exits with status 1 if validation fails the thresholds. A failing record is never
written to --out; it goes to <out>.rejected.json so the report can be inspected,
and the speed CLI refuses it.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .homography import CalibrationError
from .record import DistanceCheck, Intrinsics, fit_calibration


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="trafficspeed-calibrate")
    parser.add_argument("points", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-control-error-m", type=float, default=0.3)
    parser.add_argument("--max-distance-rel-error", type=float, default=0.02)
    args = parser.parse_args(argv)

    data = json.loads(args.points.read_text(encoding="utf-8"))
    intr = data.get("intrinsics")
    try:
        record = fit_calibration(
            version=data["version"],
            image_size=tuple(data["image_size"]),
            fit_image=[p["image"] for p in data["fit"]],
            fit_world=[p["world"] for p in data["fit"]],
            roi=data["roi"],
            control_image=[p["image"] for p in data.get("control", [])],
            control_world=[p["world"] for p in data.get("control", [])],
            distance_checks=tuple(
                DistanceCheck(tuple(d["image_a"]), tuple(d["image_b"]), float(d["measured_m"]))
                for d in data.get("distance_checks", [])
            ),
            intrinsics=Intrinsics(**{**intr, "dist": tuple(intr.get("dist", ()))}) if intr else None,
        )
    except (CalibrationError, KeyError, TypeError, ValueError) as exc:
        print(f"calibration failed: {exc}", file=sys.stderr)
        return 2
    passed = record.report.passes(args.max_control_error_m, args.max_distance_rel_error)
    target = args.out if passed else args.out.with_name(args.out.stem + ".rejected.json")
    record.save(target)
    if not passed:
        print(f"validation failed; report written to {target}, not to {args.out}", file=sys.stderr)
    print(json.dumps({"version": record.version, "passed": passed, "report": record.report.__dict__}, indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
