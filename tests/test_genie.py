"""Small exact joint distribution test, independent of the transfer matrices."""

import unittest
from collections import defaultdict
from itertools import product

import numpy as np
import stim

from triage.genie import Genie, reference, tables


class GenieBound(unittest.TestCase):
    def test_conditioning_on_crossing_faults(self):
        # Two internal layers and a final one. Checks 4 and 6 are hidden X.
        faults = [
            (0.13, [0], 1),
            (0.08, [0, 4], 0),
            (0.07, [4, 5], 1),
            (0.09, [5], 0),
            (0.11, [5, 12], 1),
            (0.19, [6, 12], 0),
            (0.05, [12], 0),
            (0.17, [6], 1),
            (0.04, [12], 1),
        ]
        lines = [
            f"error({p}) " + " ".join(f"D{j}" for j in ds) + (" L0" if b else "")
            for p, ds, b in faults
        ]
        dem = stim.DetectorErrorModel("\n".join(lines + ["detector D15"]))
        mass, signed, full, genie = [defaultdict(float) for _ in range(4)]
        for bits in product((0, 1), repeat=len(faults)):
            label, prob = 0, 1.0
            x = np.zeros(16, dtype=bool)
            for flag, (p, ds, b) in zip(bits, faults):
                prob *= p if flag else 1 - p
                if flag:
                    x[ds] ^= True
                    label ^= b
            z = x.copy()
            z[[4, 6]] = False
            key = tuple(z)
            mass[key] += prob
            delta = prob * (-1) ** label
            signed[key] += delta
            full[key, tuple(x)] += delta
            genie[key, tuple(x), bits[4:6]] += delta
        with self.assertRaisesRegex(ValueError, "positive visible mass"):
            Genie(dem)
        kernel = tables(dem)
        strict = 0
        for z in mass:
            y = np.array(z)
            den, base, upper = reference(kernel, y)
            actual = sum(abs(v) for k, v in full.items() if k[0] == z)
            revealed = sum(abs(v) for k, v in genie.items() if k[0] == z)
            np.testing.assert_allclose(
                [den, base, upper], [mass[z], signed[z], revealed], atol=1e-14
            )
            self.assertLessEqual(abs(base), actual + 1e-14)
            self.assertLessEqual(actual, upper + 1e-14)
            self.assertLessEqual(upper, den + 1e-14)
            strict += int(actual + 1e-10 < upper < den - 1e-10)
            y[[4, 6]] = True
            np.testing.assert_allclose(reference(kernel, y), [den, base, upper])
        self.assertGreater(strict, 0)
