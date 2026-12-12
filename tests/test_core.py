import itertools
import random
import unittest

import numpy as np

from triage.bounds import cp_envelope, envelope, frontier
from triage.decoders import Lazy, kernel
from triage.pilot import exact_power, table
from triage.policy import Calibration, Router, Visible, score_vectors
from triage.replay import (
    ANSWER,
    ASK,
    LATE,
    MISS,
    USE,
    Clock,
    allocate,
    prefix,
    selected_bits,
    standalone,
)


def arr(*a):
    return np.array([a], dtype=np.int64)


class Workload(unittest.TestCase):
    def test_overturn_and_repair(self):
        x = table(np.array([1, 0, 1, 0]), np.array([0, 1, 1, 0]), np.zeros(4))
        self.assertEqual(
            x, {"both_right": 1, "both_wrong": 1, "fast_only": 1, "slow_only": 1}
        )
        self.assertAlmostEqual(exact_power(6, 1.0, 1.0), 1.0)
        self.assertAlmostEqual(exact_power(5, 1.0, 1.0), 0.0)

    def test_no_postselection(self):
        clock = Clock(arr(0, 10, 20, 30), arr(5, 15, 25, 35))
        front = prefix(clock, arr(2, 2, 6, 1), arr(1, 2, 0, 6))
        service = allocate(
            clock, front.release, arr(2, 4, 1, 1), arr(0, 0, 0, 0), "gain", 4, 100, 2
        )
        flags = selected_bits(arr(1, 1, 1, 1), arr(0, 0, 1, 0), clock, front, service)
        self.assertEqual(flags[0], ASK | USE)  # deadline equality
        self.assertEqual(flags[1], ASK | LATE | ANSWER)  # timely fallback
        self.assertTrue(flags[2] & MISS)
        self.assertFalse(flags[2] & ANSWER)  # zero even if that would be correct
        self.assertTrue(flags[3] & ANSWER)  # timely fast, late features
        self.assertFalse(flags[3] & (ASK | MISS))

    def test_no_duration_leak(self):
        clock = Clock(arr(0, 1, 2, 3), arr(11, 12, 13, 14))
        results = [
            allocate(
                clock,
                arr(1, 2, 3, 4),
                arr(p, 5, 1, 1),
                arr(0, 0, 0, 0),
                "queue",
                4,
                20,
                5,
            )
            for p in (10, 200)
        ]
        # Different future completion times, identical visible histories.
        np.testing.assert_array_equal(results[0].ask, results[1].ask)
        self.assertTrue(results[1].cut[0, 0])
        self.assertTrue(results[1].spent.sum() == 20)
        np.testing.assert_array_equal(results[1].ask, arr(1, 1, 0, 0))

    def test_spare_quota_never_forces_a_rejected_case(self):
        m = Calibration((), (), tuple([(0.0, 1.0, -0.01)] * 9))
        for policy in ("gain", "queue", "disagree"):
            run = Router(policy, m)
            self.assertFalse(run(Visible(3.0, False), 100, 1, 50, 0, 1, False))

    def test_ns_costs(self):
        clock = Clock(arr(0, 100), arr(110000, 110100))
        z = allocate(
            clock,
            arr(1, 101),
            arr(180000, 200000),
            arr(0, 0),
            "queue",
            2,
            200000,
            70000,
        )
        np.testing.assert_array_equal(z.ask, arr(1, 0))

    def test_two_workers(self):
        clock = Clock(arr(0, 0, 0, 0), arr(3, 3, 3, 3))
        start, end = standalone(clock, arr(10, 1, 2, 3))
        np.testing.assert_array_equal(start, arr(0, 0, 1, 3))
        np.testing.assert_array_equal(end, arr(10, 1, 3, 6))

    def test_online_decision_matches_vector(self):
        data = [(0.0, 1.0, 1.0)] * 9
        m = Calibration((1.0, 2.0, 3.0), tuple(data), tuple(data))
        ranks = score_vectors([0, 0, 1], [0, 1, 0], [1.0, 3.0, 4.0], m)
        for policy, r in ranks.items():
            router = Router(policy, m)
            for g, diff, score in zip([1.0, 3.0, 4.0], (False, True, True), r):
                got = router(Visible(g, diff), 1, 2, 3, 0, 2, False)
                self.assertEqual(got, score < 0.5)


class Bound(unittest.TestCase):
    def test_pareto_dp_vs_exhaustive(self):
        rng = random.Random(274)
        for _ in range(120):
            releases = sorted(rng.sample(range(15), 8))
            jobs = [(r, r + rng.randint(1, 14), rng.randint(1, 9)) for r in releases]
            budget = rng.randint(1, 30)
            truths = {0: 0}
            for k in range(1, 6):
                for subset in itertools.combinations(jobs, k):
                    end = cost = 0
                    for r, d, p in subset:
                        end = max(end, r) + p
                        cost += p
                        if end > d or cost > budget:
                            break
                    else:
                        truths[k] = min(cost, truths.get(k, budget + 1))
            self.assertEqual(
                frontier(jobs, 5, budget), [truths[i] for i in range(len(truths))]
            )

    def test_empty_and_identical_features(self):
        hist = np.array([[0, 0, 0, 0], [10000, 2300, 2100, 3500]])
        u, l = cp_envelope(hist)
        self.assertEqual((u[0], l[0]), (1.0, 0.0))
        r = envelope(arr(1, 1, 0), arr(0, 1, 12), arr(1, 2, 11), [1, 3], hist)
        self.assertAlmostEqual(r["gain_plugin"][0, 1], 0.04)
        self.assertLess(r["signed_upper"][0, 1], r["repair_upper"][0, 1])
        self.assertGreater(r["signed_upper"][0, 1], 0.04)

    def test_signed_xor(self):
        faults = [(1, 1, 0.2), (257, 0, 0.1), (256, 1, 0.4)]
        ref = np.zeros((256, 256))
        for take in itertools.product((0, 1), repeat=len(faults)):
            mask = bit = 0
            p = 1
            for t, (m, b, prob) in zip(take, faults):
                p *= prob if t else (1 - prob)
                if t:
                    mask ^= m
                    bit ^= b
            ref[mask % 256, mask // 256] += (-1) ** bit * p
        np.testing.assert_allclose(kernel(faults), ref)

    def test_lazy_ambiguity_uses_original_syndrome(self):
        class Graph:
            num_detectors = 4

            def edges(self):
                return [
                    (a, b, {"fault_ids": {0} if a == 2 else set()})
                    for a, b in [(0, 1), (0, 2), (1, 3), (2, None), (3, None)]
                ]

        decode = Lazy(Graph())
        self.assertEqual(decode([1, 1, 1, 0]), 1)
        self.assertEqual(decode([1, 1, 1, 1]), -1)
        self.assertEqual(decode([1, 0, 0, 0]), -1)
