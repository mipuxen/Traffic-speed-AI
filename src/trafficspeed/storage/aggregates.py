"""SQLite store of non-identifying aggregate statistics.

Only counts and sums per (hour, lane, direction, class, colour, status) are
kept. No track IDs, no per-vehicle timestamps, no images, no plates, no
location. Hour buckets use the local wall clock of the processing machine.
"""

from __future__ import annotations

import math
import sqlite3
import threading
import time
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS speed_stats (
    hour TEXT NOT NULL,
    lane_id TEXT NOT NULL,
    direction TEXT NOT NULL,
    vehicle_class TEXT NOT NULL,
    color TEXT NOT NULL,
    status TEXT NOT NULL,
    n INTEGER NOT NULL DEFAULT 0,
    sum_kmh REAL NOT NULL DEFAULT 0,
    sum_sq_kmh REAL NOT NULL DEFAULT 0,
    max_kmh REAL,
    PRIMARY KEY (hour, lane_id, direction, vehicle_class, color, status)
);
"""

ALLOWED_STATUS = {"OK", "FAILED", "IMPLAUSIBLE"}


def _sum_by_status(rows) -> dict[str, int]:
    out: dict[str, int] = {}
    for r in rows:
        if r[0] != "OK":
            out[r[0]] = out.get(r[0], 0) + r[4]
    return out


class AggregateStore:
    def __init__(self, path: str | Path = ":memory:") -> None:
        self._lock = threading.Lock()
        self._db = sqlite3.connect(str(path), check_same_thread=False)
        self._db.execute("PRAGMA journal_mode=WAL" if str(path) != ":memory:" else "PRAGMA journal_mode=MEMORY")
        self._db.executescript(SCHEMA)
        if str(path) != ":memory:":
            Path(path).chmod(0o600)

    def add(self, event: dict, now: float | None = None) -> None:
        """Fold one speed event into the hourly aggregates. Identifiers are discarded."""
        status = str(event.get("status", "FAILED"))
        if status not in ALLOWED_STATUS:
            return
        hour = time.strftime("%Y-%m-%dT%H:00", time.localtime(now if now is not None else time.time()))
        key = (
            hour,
            str(event.get("lane_id", "?"))[:32],
            str(event.get("direction") or "unknown")[:16],
            str(event.get("class_name") or "vehicle")[:16],
            str(event.get("color") or "unknown")[:16],
            status,
        )
        speed = event.get("speed_kmh") if status == "OK" else None
        valid = isinstance(speed, (int, float)) and math.isfinite(speed)
        with self._lock, self._db:
            self._db.execute(
                """INSERT INTO speed_stats VALUES (?,?,?,?,?,?,1,?,?,?)
                   ON CONFLICT DO UPDATE SET n = n + 1, sum_kmh = sum_kmh + excluded.sum_kmh,
                   sum_sq_kmh = sum_sq_kmh + excluded.sum_sq_kmh,
                   max_kmh = CASE WHEN excluded.max_kmh IS NULL THEN max_kmh
                                  ELSE max(coalesce(max_kmh, excluded.max_kmh), excluded.max_kmh) END""",
                (*key, speed if valid else 0.0, speed * speed if valid else 0.0, speed if valid else None),
            )

    def summary(self) -> dict:
        with self._lock:
            rows = self._db.execute(
                "SELECT status, direction, vehicle_class, color, sum(n), sum(sum_kmh), sum(sum_sq_kmh), max(max_kmh) "
                "FROM speed_stats GROUP BY status, direction, vehicle_class, color"
            ).fetchall()
            hourly = self._db.execute(
                "SELECT hour, sum(n), sum(sum_kmh) FROM speed_stats WHERE status = 'OK' GROUP BY hour ORDER BY hour"
            ).fetchall()
        total = sum(r[4] for r in rows)
        ok = [r for r in rows if r[0] == "OK"]
        n_ok = sum(r[4] for r in ok)
        s = sum(r[5] for r in ok)
        ss = sum(r[6] for r in ok)
        mean = s / n_ok if n_ok else None
        std = math.sqrt(max(ss / n_ok - mean * mean, 0.0)) if n_ok else None

        def group(index: int) -> dict:
            out: dict[str, int] = {}
            for r in ok:
                out[r[index]] = out.get(r[index], 0) + r[4]
            return dict(sorted(out.items(), key=lambda kv: -kv[1]))

        return {
            "events": total,
            "valid_speeds": n_ok,
            "valid_coverage": round(n_ok / total, 4) if total else None,
            "mean_kmh": round(mean, 2) if mean is not None else None,
            "std_kmh": round(std, 2) if std is not None else None,
            "max_kmh": max((r[7] for r in ok if r[7] is not None), default=None),
            "by_direction": group(1),
            "by_class": group(2),
            "by_color": group(3),
            "failures": _sum_by_status(rows),
            "hourly": [{"hour": h, "count": n, "mean_kmh": round(sk / n, 1)} for h, n, sk in hourly],
        }

    def clear(self) -> None:
        with self._lock, self._db:
            self._db.execute("DELETE FROM speed_stats")
        with self._lock:
            self._db.execute("VACUUM")

    def close(self) -> None:
        self._db.close()
