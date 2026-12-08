"""Download model weights and verify their SHA-256 hashes.

This is the only step that uses the network. Run it once, explicitly:
    python scripts/download_weights.py
Weights are saved under models/ which is git-ignored.

Models:
- YOLOX-s ONNX (Megvii, Apache-2.0): vehicle detection.
- YuNet 2023mar ONNX (OpenCV Zoo, MIT): face detection for privacy masking.
Hashes were recorded on first download (2026-12-08); the publishers do not list them.
"""

from __future__ import annotations

import hashlib
import sys
import urllib.request
from pathlib import Path

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
MODELS = {
    "yolox_s.onnx": (
        "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_s.onnx",
        "c5c2d13e59ae883e6af3b45daea64af4833a4951c92d116ec270d9ddbe998063",
    ),
    "face_detection_yunet_2023mar.onnx": (
        "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
        "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
    ),
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fetch(name: str, url: str, expected: str) -> bool:
    target = MODELS_DIR / name
    if target.exists() and sha256(target) == expected:
        print(f"already present: {target}")
        return True
    tmp = target.with_suffix(".part")
    print(f"downloading {url}")
    urllib.request.urlretrieve(url, tmp)
    actual = sha256(tmp)
    if actual != expected:
        tmp.unlink()
        print(f"SHA-256 mismatch for {name}: {actual}", file=sys.stderr)
        return False
    tmp.replace(target)
    print(f"saved {target}")
    return True


def main() -> int:
    MODELS_DIR.mkdir(exist_ok=True)
    ok = all([fetch(name, url, digest) for name, (url, digest) in MODELS.items()])
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
