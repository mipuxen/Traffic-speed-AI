"""Download YOLOX-s ONNX weights (Apache-2.0, Megvii) and verify the SHA-256.

This is the only step that uses the network. Run it once, explicitly:
    python scripts/download_weights.py
Weights are saved under models/ which is git-ignored.
"""

from __future__ import annotations

import hashlib
import sys
import urllib.request
from pathlib import Path

URL = "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_s.onnx"
# Hash recorded on first download (2026-12-08); Megvii does not publish one.
SHA256 = "c5c2d13e59ae883e6af3b45daea64af4833a4951c92d116ec270d9ddbe998063"
TARGET = Path(__file__).resolve().parent.parent / "models" / "yolox_s.onnx"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    TARGET.parent.mkdir(exist_ok=True)
    if TARGET.exists() and sha256(TARGET) == SHA256:
        print(f"already present: {TARGET}")
        return 0
    tmp = TARGET.with_suffix(".part")
    print(f"downloading {URL}")
    urllib.request.urlretrieve(URL, tmp)
    actual = sha256(tmp)
    if actual != SHA256:
        tmp.unlink()
        print(f"SHA-256 mismatch: {actual}", file=sys.stderr)
        return 1
    tmp.replace(TARGET)
    print(f"saved {TARGET}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
