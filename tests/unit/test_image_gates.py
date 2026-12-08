import unittest

from trafficspeed.speed.image_gates import GateLine, segment_crossing


class ImageGateTests(unittest.TestCase):
    def setUp(self):
        self.gate = GateLine((0.0, 100.0), (200.0, 100.0))

    def test_signed_distance_sign_flips_across_line(self):
        self.assertLess(self.gate.signed_distance((50, 90)) * self.gate.signed_distance((50, 110)), 0)

    def test_crossing_inside_extent(self):
        q = segment_crossing(self.gate, (50, 90), (50, 110))
        self.assertIsNotNone(q)
        self.assertAlmostEqual(q[0] / (q[0] - q[1]), 0.5)

    def test_crossing_outside_extent_ignored(self):
        self.assertIsNone(segment_crossing(self.gate, (250, 90), (250, 110)))

    def test_no_crossing_same_side(self):
        self.assertIsNone(segment_crossing(self.gate, (50, 80), (50, 90)))

    def test_touching_counted_once(self):
        self.assertIsNotNone(segment_crossing(self.gate, (50, 90), (50, 100)))  # arrives on line
        self.assertIsNone(segment_crossing(self.gate, (50, 100), (50, 110)))  # leaves line
        self.assertIsNone(segment_crossing(self.gate, (40, 100), (60, 100)))  # moves along line

    def test_degenerate_gate_rejected(self):
        with self.assertRaises(ValueError):
            GateLine((1, 1), (1, 1))


if __name__ == "__main__":
    unittest.main()
