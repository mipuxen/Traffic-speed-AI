"""Write speed events to a local CSV file, one row per event.

Rows hold only measurements and temporary per-run track IDs: no images, plate
text or location. The file is created new; an existing file is never
overwritten.
"""

from __future__ import annotations

import csv
from pathlib import Path

COLUMNS = (
    "t",
    "track_id",
    "lane_id",
    "status",
    "speed_kmh",
    "sigma_kmh",
    "direction",
    "reason",
    "class_name",
    "color",
    "crosscheck_kmh",
    "crosscheck_sigma_kmh",
    "baseline_1frame_kmh",
    "baseline_mean_kmh",
    "calibration_version",
)


class EventCsvWriter:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._file = self.path.open("x", newline="", encoding="utf-8")  # "x": fail if it exists
        self._writer = csv.DictWriter(self._file, fieldnames=COLUMNS, extrasaction="ignore")
        self._writer.writeheader()
        self.rows = 0

    def write(self, record: dict) -> None:
        self._writer.writerow({k: record.get(k, "") for k in COLUMNS})
        self._file.flush()
        self.rows += 1

    def close(self) -> None:
        self._file.close()


__all__ = ["COLUMNS", "EventCsvWriter"]
