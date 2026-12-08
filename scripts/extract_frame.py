"""Save one decoded frame of a local clip as PNG, at the video's native resolution.

Used to read gate-line pixel coordinates for a site config. Gate coordinates
must be in decoded-frame pixels, which is what the speed pipeline sees; a
screenshot of a player window is scaled and must not be used.

    python scripts/extract_frame.py clip.mov --at 1.0 --out frame.png

The PNG shows whatever the clip shows: keep it local and delete it after use.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("clip", type=Path)
    parser.add_argument("--at", type=float, default=0.0, help="seconds from the first frame (PTS-based)")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    import cv2

    from trafficspeed.video.reader import read_frames

    for frame in read_frames(args.clip):
        if frame.t >= args.at:
            h, w = frame.image.shape[:2]
            cv2.imwrite(str(args.out), frame.image)
            print(f"saved frame at t={frame.t:.3f} s, {w}x{h} px -> {args.out}")
            return 0
    print("clip ended before the requested time", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
