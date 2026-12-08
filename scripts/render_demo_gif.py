"""Render assets/demo-synthetic.gif from the known-answer demo.

Everything in the animation is generated: the road, the boxes and their
motion. The speed labels are the pipeline's actual output for those tracks.

    python scripts/render_demo_gif.py --out assets/demo-synthetic.gif

Needs opencv-python and Pillow (not project dependencies).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from trafficspeed.config import load_site_config
from trafficspeed.demo import FRAME_SIZE, default_site_path, frames, run_demo

BG = (24, 17, 13)  # BGR, dark navy
ROAD = (48, 40, 36)
EDGE = (170, 170, 170)
GATE = (230, 200, 40)  # cyan-ish in BGR
CARS = {1: (110, 200, 60), 2: (230, 200, 90)}
WHITE = (240, 240, 240)
FONT = cv2.FONT_HERSHEY_SIMPLEX


def text(img, s, org, scale=0.6, color=WHITE, thickness=1):
    cv2.putText(img, s, org, FONT, scale, color, thickness, cv2.LINE_AA)


def draw_frame(t, boxes, site, events):
    w, h = FRAME_SIZE
    img = np.full((h, w, 3), BG, np.uint8)
    cv2.rectangle(img, (0, 110), (w, 295), ROAD, -1)
    cv2.line(img, (0, 110), (w, 110), EDGE, 2)
    cv2.line(img, (0, 295), (w, 295), EDGE, 2)
    for x in range(0, w, 40):
        cv2.line(img, (x, 203), (x + 20, 203), EDGE, 1)
    for lane in site.lanes:
        for name, gate in (("A", lane.gate_a), ("B", lane.gate_b)):
            p1 = tuple(int(v) for v in gate.p1)
            p2 = tuple(int(v) for v in gate.p2)
            cv2.line(img, p1, p2, GATE, 2)
    text(img, "A", (292, 100), 0.8, GATE, 2)
    text(img, "B", (652, 100), 0.8, GATE, 2)
    text(img, "15 m", (455, 100), 0.55, EDGE)
    for box in boxes:
        x1, y1, x2, y2 = (int(round(v)) for v in box.xyxy)
        cv2.rectangle(img, (x1, y1), (x2, y2), CARS[box.track_id], -1)
        cx, cy = (int(round(v)) for v in box.road_contact)
        cv2.circle(img, (cx, cy), 4, WHITE, -1)
    y = 330
    for e in events:
        if e.t <= t:
            label = f"track {e.track_id}  {e.direction}  {e.speed_kmh:.2f} +/- {e.sigma_kmh:.2f} km/h  (t={e.t:.2f} s)"
            text(img, label, (20 if e.track_id == 1 else 500, y), 0.5, CARS[e.track_id])
    text(img, "SYNTHETIC DEMO: generated tracks, not real footage", (20, 30), 0.6, WHITE, 1)
    text(img, f"t = {t:.2f} s (timestamps, 4 frames missing)", (20, 58), 0.5, EDGE)
    return img


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("assets/demo-synthetic.gif"))
    args = parser.parse_args(argv)
    site = load_site_config(default_site_path())
    events = [e for e in run_demo(site) if e.status == "OK"]
    images = []
    for t, _, boxes in frames():
        bgr = draw_frame(t, boxes, site, events)
        images.append(Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)).quantize(colors=32))
    hold = images[-1]
    images += [hold] * 25  # hold the final frame for one second
    images[0].save(args.out, save_all=True, append_images=images[1:], duration=40, loop=0, optimize=True)
    print(f"wrote {args.out} ({len(images)} frames)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
