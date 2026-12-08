"""The known-answer demo must keep producing its documented output."""

import contextlib
import io
import unittest

from trafficspeed.config import load_site_config
from trafficspeed.demo import EXPECTED, check, default_site_path, main, run_demo


class DemoTests(unittest.TestCase):
    def test_known_answer(self):
        events = run_demo(load_site_config(default_site_path()))
        self.assertEqual(check(events), [])
        self.assertEqual([e.status for e in events if e.status != "OK"], [])
        self.assertEqual(len(EXPECTED), 2)

    def test_cli_exit_code(self):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            self.assertEqual(main([]), 0)
        self.assertEqual(len(out.getvalue().strip().splitlines()), 2)
        self.assertIn("demo OK", err.getvalue())


if __name__ == "__main__":
    unittest.main()
