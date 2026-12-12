import unittest

import numpy as np

from reconstruct import Reader
from triage.bounds import frontier
from triage.replay import ASK, CUT, LATE, WAIT, Clock, allocate


class Regression(unittest.TestCase):
    def test_zero_duration_excluded(self):
        with self.assertRaisesRegex(ValueError, "positive"):
            frontier([(450000, 450000, 0)], 1, 130000)
        with self.assertRaisesRegex(ValueError, "positive"):
            frontier([(20000, 450000, 260000), (320000, 750000, 0)], 2, 260000)
        shape = (1, 1)
        time = np.zeros(shape, dtype=int)
        with self.assertRaisesRegex(ValueError, "positive"):
            allocate(Clock(time, time), time, time, time, "random", 1, 100, 1)

    def test_observable_exhaustion(self):
        x = np.zeros((1, 200), dtype=np.int64)
        times = {"F": x + 20000, "M": x + 650000}
        r = Reader((x, {"F": x, "M": x}, times, [{"random": 0}]), "r13", "steady")
        a = np.zeros(200, dtype=np.uint8)
        a[0] = ASK | LATE
        a[10] = ASK | CUT
        with self.assertRaisesRegex(ValueError, "observable exhaustion"):
            r.unpack("FM_random_5", a)
        # Row 5 releases at 395 us, before the first request retires at 670 us.
        a[10] = 0
        a[5] = ASK | CUT | WAIT
        result = r.unpack("FM_random_5", a)
        self.assertEqual(result["slow_ns"].sum(), 650000)
        self.assertEqual(result["requested"].sum(), 2)
