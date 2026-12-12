import unittest

import numpy as np

from auc_intervals import auc_bootstrap


class BlockRank(unittest.TestCase):
    def test_brute_force_repeated_blocks_and_ties(self):
        score = np.array([4, 2, 1, 3, 4, 1, 1, 4, 1, 2, 4, 2])
        y = np.array([0, 1, 0, 1, 1, 0, 0, 1, 1, 0, 1, 0], dtype=bool)
        mask = np.arange(12) % 4 != 2
        weights = np.array([[1, 1, 1], [2, 1, 0], [0, 1, 2], [1, 0, 2]])
        estimate, draws = auc_bootstrap(score, y, mask, 4, weights)
        expected = []
        for counts in weights:
            ids = np.repeat(np.arange(12), np.repeat(counts, 4))
            positive = [score[i] for i in ids if mask[i] and y[i]]
            negative = [score[i] for i in ids if mask[i] and not y[i]]
            expected.append(
                np.mean(
                    [
                        float(p > n) + 0.5 * float(p == n)
                        for p in positive
                        for n in negative
                    ]
                )
            )
        self.assertAlmostEqual(estimate, expected[0])
        np.testing.assert_allclose(draws, expected)
