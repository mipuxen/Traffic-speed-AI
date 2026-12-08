"""Dashboard API and aggregate store tests (no network: in-process client)."""

import os
import stat
import tempfile
import unittest
from pathlib import Path

try:
    from fastapi.testclient import TestClient
except ImportError:  # pragma: no cover
    raise unittest.SkipTest("fastapi/httpx not installed")

from trafficspeed.api.app import create_app
from trafficspeed.storage.aggregates import AggregateStore

TOKEN = "t" * 40
AUTH = {"Authorization": f"Bearer {TOKEN}"}


def event(speed=72.0, status="OK", **kw):
    base = {"status": status, "speed_kmh": speed, "lane_id": "lane-1", "direction": "A_TO_B",
            "class_name": "car", "color": "red", "track_id": 17, "t": 3.2}
    base.update(kw)
    return base


class StoreTests(unittest.TestCase):
    def test_only_aggregates_are_stored(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "stats.sqlite"
            store = AggregateStore(path)
            store.add(event(72.0))
            store.add(event(60.0, direction="B_TO_A"))
            store.add(event(None, status="FAILED", reason="U_TURN"))
            s = store.summary()
            self.assertEqual(s["events"], 3)
            self.assertEqual(s["valid_speeds"], 2)
            self.assertEqual(s["mean_kmh"], 66.0)
            self.assertEqual(s["std_kmh"], 6.0)
            self.assertAlmostEqual(s["valid_coverage"], 2 / 3, places=3)
            self.assertEqual(s["by_direction"], {"A_TO_B": 1, "B_TO_A": 1})
            columns = [r[1] for r in store._db.execute("PRAGMA table_info(speed_stats)")]
            self.assertNotIn("track_id", columns)
            self.assertFalse(any("17" in str(row) for row in store._db.execute("SELECT * FROM speed_stats")))
            if os.name == "posix":
                self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600)
            store.clear()
            self.assertEqual(store.summary()["events"], 0)
            store.close()

    def test_failures_summed_across_groups(self):
        store = AggregateStore()
        for color in ("red", "blue", "white"):
            store.add(event(None, status="FAILED", color=color))
        store.add(event(None, status="IMPLAUSIBLE", direction="B_TO_A"))
        self.assertEqual(store.summary()["failures"], {"FAILED": 3, "IMPLAUSIBLE": 1})

    def test_invalid_values_ignored(self):
        store = AggregateStore()
        store.add(event(float("nan")))
        store.add({"status": "WHATEVER"})
        s = store.summary()
        self.assertEqual(s["events"], 1)
        self.assertIsNone(s["max_kmh"])


class ApiTests(unittest.TestCase):
    def setUp(self):
        self.store = AggregateStore()
        self.store.add(event())
        self.client = TestClient(create_app(self.store, TOKEN), base_url="http://127.0.0.1")

    def test_requires_token(self):
        self.assertEqual(self.client.get("/api/summary").status_code, 401)
        self.assertEqual(self.client.get("/api/summary", headers={"Authorization": "Bearer wrong"}).status_code, 401)
        r = self.client.get("/api/summary", headers=AUTH)
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["valid_speeds"], 1)

    def test_rate_limit_after_failures(self):
        for _ in range(10):
            self.client.get("/api/health", headers={"Authorization": "Bearer nope"})
        self.assertEqual(self.client.get("/api/health", headers=AUTH).status_code, 429)

    def test_foreign_host_rejected(self):
        evil = TestClient(create_app(self.store, TOKEN), base_url="http://attacker.example")
        self.assertEqual(evil.get("/api/health", headers=AUTH).status_code, 400)

    def test_security_headers_and_no_cors(self):
        r = self.client.get("/", headers={"Origin": "http://attacker.example"})
        self.assertEqual(r.status_code, 200)
        self.assertIn("default-src 'self'", r.headers["content-security-policy"])
        self.assertEqual(r.headers["x-frame-options"], "DENY")
        self.assertNotIn("access-control-allow-origin", r.headers)
        self.assertNotIn("http://", r.text.replace("http://www.w3.org", ""))  # no external assets

    def test_static_allowlist(self):
        self.assertEqual(self.client.get("/static/app.js").status_code, 200)
        self.assertEqual(self.client.get("/static/..%2Fapp.py").status_code, 404)
        self.assertEqual(self.client.get("/static/app.py").status_code, 404)

    def test_clear(self):
        self.assertEqual(self.client.post("/api/clear").status_code, 401)
        self.assertTrue(self.client.post("/api/clear", headers=AUTH).json()["cleared"])
        self.assertEqual(self.store.summary()["events"], 0)

    def test_docs_disabled_and_short_token_refused(self):
        self.assertEqual(self.client.get("/docs").status_code, 404)
        with self.assertRaises(ValueError):
            create_app(self.store, "short")


class ServeTests(unittest.TestCase):
    def test_refuses_public_or_unflagged_lan_bind(self):
        import contextlib, io
        from trafficspeed.api.serve import main

        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(main(["--host", "192.168.0.10"]), 2)
            self.assertEqual(main(["--host", "8.8.8.8", "--lan"]), 2)


if __name__ == "__main__":
    unittest.main()
