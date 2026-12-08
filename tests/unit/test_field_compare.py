"""Field-test comparison with synthetic logs and results (no video)."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from trafficspeed.evaluation.field_compare import main, run

LOG = """pass_id,clip,direction,target_kmh,ref_method,ref_kmh,ref_sigma_kmh,status,note
01,a.mov,A_TO_B,20,gps,20.0,0.5,,
02,b.mov,B_TO_A,20,gps,21.0,0.5,,
03,c.mov,A_TO_B,20,gps,19.0,0.5,,
04,d.mov,B_TO_A,20,gps,,,,reference app crashed
05,e.mov,A_TO_B,30,stopwatch,30.0,1.2,,
06,f.mov,B_TO_A,30,gps,30.0,0.5,excluded,person entered the site
"""


def event(kmh, direction):
    return {"t": 1.0, "track_id": 1, "lane_id": "lane-1", "status": "OK", "speed_kmh": kmh,
            "sigma_kmh": 0.4, "direction": direction}


class FieldCompareTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.log = root / "log.csv"
        self.log.write_text(LOG)
        self.results = root / "results"
        self.results.mkdir()
        files = {
            "01": [event(21.0, "A_TO_B")],
            "02": [event(20.0, "B_TO_A"), {"t": 2, "track_id": 2, "lane_id": "lane-1", "status": "FAILED",
                                           "reason": "TRACK_LOST"}],
            "03": [event(19.5, "B_TO_A")],
            "04": [event(22.0, "B_TO_A")],
            "05": [],
            "06": [event(30.0, "B_TO_A")],
        }
        for pass_id, events in files.items():
            lines = [json.dumps(e) for e in events] + ['{"summary": true, "frames_processed": 10}']
            (self.results / f"{pass_id}.jsonl").write_text("\n".join(lines) + "\n")

    def tearDown(self):
        self.tmp.cleanup()

    def test_every_pass_is_accounted_for(self):
        results, summary = run(self.log, self.results)
        outcomes = {r.pass_id: r.outcome for r in results}
        self.assertEqual(outcomes, {"01": "COMPARED", "02": "COMPARED", "03": "DIRECTION_MISMATCH",
                                    "04": "NO_REFERENCE", "05": "NO_ESTIMATE", "06": "EXCLUDED"})
        diffs = {r.pass_id: r.diff_kmh for r in results}
        self.assertAlmostEqual(diffs["01"], 1.0)
        self.assertAlmostEqual(diffs["02"], -1.0)
        total = summary[-1]
        self.assertEqual((total["direction"], total["passes"], total["compared"]), ("ALL", 6, 2))
        self.assertEqual(total["mean_diff_kmh"], 0.0)
        self.assertEqual(total["mean_abs_diff_kmh"], 1.0)
        self.assertEqual((total["no_estimate"], total["no_reference"], total["other_failures"], total["excluded"]),
                         (1, 1, 1, 1))

    def test_multiple_estimates_are_not_averaged(self):
        (self.results / "01.jsonl").write_text(json.dumps(event(21, "A_TO_B")) + "\n" + json.dumps(event(25, "A_TO_B")))
        results, _ = run(self.log, self.results)
        self.assertEqual(results[0].outcome, "MULTIPLE_ESTIMATES")

    def test_cli_prints_table_and_summary(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(main([str(self.log), "--results", str(self.results)]), 0)
        self.assertIn("pass_id,direction", out.getvalue())
        self.assertIn('"compared": 2', out.getvalue())


if __name__ == "__main__":
    unittest.main()
