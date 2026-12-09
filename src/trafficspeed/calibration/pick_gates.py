"""Pick gate lines by clicking on one frame of a clip and write a site config.

    trafficspeed-pick-gates clip.mov --distance 15.02 --sigma-d 0.03 --out site.json

For each lane, click four points on the marked lines: two on gate A, then two
on gate B. Click points far apart on each line. Keys: u = undo, Enter = save,
Esc or q = cancel. The frame is shown scaled to fit the screen; clicks are
mapped back to native video pixels, which is what the speed pipeline uses.

``--extend 0.3`` lengthens each gate segment by 30 % of its length at both ends
along the same line, so a marking that ends short of the near-side wheel track
still covers the path of the box's bottom centre. Only the line through the two
points matters for timing; the extent only decides which motion counts.

The written config is validated by loading it, so overlapping lanes or a
zero-length gate are refused before anything is saved. The frame itself is
never written to disk.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

from ..config import load_site_config

Point = tuple[float, float]

DEFAULT_OPTIONS = {
    "sigma_t_s": 0.01,
    "max_traversal_s": 10.0,
    "gate_margin_px": 3.0,
    "max_jump_px": 150,
    "max_frame_gap_s": 0.5,
}


def extend_segment(p1: Point, p2: Point, fraction: float) -> tuple[Point, Point]:
    """Lengthen p1 -> p2 by ``fraction`` of its length at each end, along the same line."""
    if fraction < 0 or not math.isfinite(fraction):
        raise ValueError("fraction must be finite and nonnegative")
    dx, dy = p2[0] - p1[0], p2[1] - p1[1]
    return (p1[0] - fraction * dx, p1[1] - fraction * dy), (p2[0] + fraction * dx, p2[1] + fraction * dy)


def build_site(
    lanes_points: list[list[Point]],
    distances_m: list[float],
    sigma_d_m: float,
    version: str,
    extend: float = 0.0,
    options: dict | None = None,
) -> dict:
    """Site-config dict from four clicked points per lane (A1, A2, B1, B2)."""
    if len(distances_m) == 1 and len(lanes_points) > 1:
        distances_m = distances_m * len(lanes_points)
    if len(distances_m) != len(lanes_points):
        raise ValueError("give one distance, or one per lane")
    lanes = []
    for i, (points, distance) in enumerate(zip(lanes_points, distances_m), start=1):
        if len(points) != 4:
            raise ValueError(f"lane {i}: need 4 points (A1, A2, B1, B2), got {len(points)}")
        a = extend_segment(points[0], points[1], extend)
        b = extend_segment(points[2], points[3], extend)
        lanes.append(
            {
                "lane_id": f"lane-{i}",
                "distance_m": float(distance),
                "sigma_d_m": float(sigma_d_m),
                "gate_a": [[round(v, 1) for v in p] for p in a],
                "gate_b": [[round(v, 1) for v in p] for p in b],
            }
        )
    return {"calibration_version": version, **DEFAULT_OPTIONS, **(options or {}), "lanes": lanes}


def write_site(site: dict, out: Path) -> None:
    """Validate by loading, then write. Raises ValueError for an invalid config."""
    tmp = out.with_name(out.name + ".tmp")
    tmp.write_text(json.dumps(site, indent=2) + "\n", encoding="utf-8")
    try:
        load_site_config(tmp)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    tmp.replace(out)


def _read_frame(clip: Path, at: float):
    from ..video.reader import read_frames

    for frame in read_frames(clip):
        if frame.t >= at:
            return frame.image
    raise ValueError("clip ended before the requested time")


def _click_points(image, n_lanes: int, max_window: int = 1400) -> list[list[Point]] | None:
    import cv2

    h, w = image.shape[:2]
    scale = min(1.0, max_window / max(w, h))
    shown = cv2.resize(image, (round(w * scale), round(h * scale))) if scale < 1.0 else image.copy()
    points: list[Point] = []
    needed = 4 * n_lanes
    labels = ("A", "A", "B", "B")
    window = "pick gates"

    def on_mouse(event, x, y, _flags, _param):
        if event == cv2.EVENT_LBUTTONDOWN and len(points) < needed:
            points.append((x / scale, y / scale))

    cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(window, on_mouse)
    try:
        while True:
            canvas = shown.copy()
            for i, p in enumerate(points):
                q = (round(p[0] * scale), round(p[1] * scale))
                cv2.circle(canvas, q, 5, (0, 255, 255), -1)
                cv2.putText(canvas, f"{labels[i % 4]}{i // 4 + 1}", (q[0] + 6, q[1] - 6),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2, cv2.LINE_AA)
                if i % 2 == 1:
                    r = points[i - 1]
                    cv2.line(canvas, (round(r[0] * scale), round(r[1] * scale)), q, (255, 200, 0), 2)
            if len(points) < needed:
                k = len(points)
                hint = f"lane {k // 4 + 1}: click point {k % 2 + 1} of gate {labels[k % 4]}   (u undo, Esc cancel)"
            else:
                hint = "Enter = save, u = undo, Esc = cancel"
            cv2.putText(canvas, hint, (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.imshow(window, canvas)
            key = cv2.waitKey(20) & 0xFF
            if key in (27, ord("q")):
                return None
            if key == ord("u") and points:
                points.pop()
            if key in (13, 10) and len(points) == needed:
                return [points[i : i + 4] for i in range(0, needed, 4)]
    finally:
        cv2.destroyWindow(window)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="trafficspeed-pick-gates", description=__doc__.split("\n\n")[0])
    parser.add_argument("clip", type=Path)
    parser.add_argument("--at", type=float, default=1.0, help="frame time in seconds (PTS-based)")
    parser.add_argument("--lanes", type=int, default=1)
    parser.add_argument("--distance", type=float, action="append", required=True,
                        help="tape-measured A-B distance in metres; once, or once per lane")
    parser.add_argument("--sigma-d", type=float, default=0.0, help="1-sigma distance error in metres")
    parser.add_argument("--sigma-t", type=float, default=0.01,
                        help="per-crossing timing error in seconds (starting assumption: 0.01 at 60 fps, 0.02 at 30 fps)")
    parser.add_argument("--version", default=None, help="calibration_version (default: clip name)")
    parser.add_argument("--extend", type=float, default=0.0, help="lengthen each gate by this fraction at both ends")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    image = _read_frame(args.clip, args.at)
    lanes_points = _click_points(image, args.lanes)
    if lanes_points is None:
        print("cancelled; nothing written", file=sys.stderr)
        return 1
    site = build_site(lanes_points, args.distance, args.sigma_d, args.version or f"{args.clip.stem}-gates",
                      extend=args.extend, options={"sigma_t_s": args.sigma_t})
    try:
        write_site(site, args.out)
    except ValueError as exc:
        print(f"invalid gates: {exc}", file=sys.stderr)
        return 2
    print(f"wrote {args.out} ({args.lanes} lane(s), frame size {image.shape[1]}x{image.shape[0]})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
