"""Small end-to-end checks using real, fixed, fully traced records."""

import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np

from budget import report
from reconstruct import Reader, sources
from records import expand
from study import benchmark, dispatch, key_of, load_record, settings
from triage.policy import SEED, Router, Visible, score_vectors
from triage.replay import ANSWER, MISS, USE, schedule, selected_bits, services


class VisibleInformation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(__file__).resolve().parents[1] / "traces"
        cls.root = root
        cls.models, _, cls.prices = settings(root)
        raw, y = load_record(root / "r13.npz")
        cls.shots = {k: v[..., :400] for k, v in raw.items()}
        cls.truth = y[:400]

    def test_selected_case_matches_each_charged_stage_and_keeps_existing_exports(self):
        result = report(13, "steady", "20")
        chosen = result["selected"]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "rows.csv"
            expand(self.root, "r13", "steady", chosen["key"], path)
            work = loss = 0
            with path.open(newline="") as stream:
                for i, row in enumerate(csv.DictReader(stream), start=1):
                    self.assertEqual(row["case"], chosen["key"])
                    self.assertEqual(int(row["source_row"]), i - 1)
                    work += sum(
                        int(row[k]) for k in ("primary_ns", "feature_ns", "slow_ns")
                    )
                    loss += int(row["loss"])
            self.assertEqual(
                (i, work, loss), (chosen["n"], chosen["cpu_ns"], chosen["loss"])
            )
            before = path.read_bytes()
            with self.assertRaises(FileExistsError):
                expand(self.root, "r13", "steady", result["next"]["key"], path)
            self.assertEqual(path.read_bytes(), before)

    def test_forbidden_labels_and_scrambled_slow_predictions(self):
        d, models, fee = self.shots, self.models, self.prices
        run = dict(
            rounds=13, scenario="burst", pairs=("FM", "PC", "ZM"), tickets=(5, 20)
        )
        with self.assertRaisesRegex(ValueError, "Separate test labels"):
            benchmark({**d, "truth": self.truth}, models, fee, **run)
        orig = benchmark(d, models, fee, **run)
        placebo = benchmark(
            {**d, "marginal": 1 - d["marginal"], "correlated": 1 - d["correlated"]},
            models,
            fee,
            **run,
        )
        for key, a in orig.items():
            np.testing.assert_array_equal(
                a & (255 - ANSWER), placebo[key] & (255 - ANSWER)
            )
            if "_direct_" not in key:
                np.testing.assert_array_equal((a ^ placebo[key]) > 0, (a & USE) > 0)
                self.assertTrue(np.all((a[(a & MISS) > 0] & ANSWER) == 0))

    def test_grid_matches_single_cap_and_scalar_router(self):
        d, models, fee = self.shots, self.models, self.prices
        clock = schedule(400, "steady")
        work = services(d)
        ranks = score_vectors(d["match"], d["probe"], d["gap"], models[0])
        grid = benchmark(d, models, fee, 13, "steady", pairs=("FM",), tickets=(5, 20))
        for name in ranks:
            for k in (5, 20):
                f, j = dispatch(clock, work, fee[0], ranks, "FM", name, k, 13)
                flags = selected_bits(
                    d["match"].reshape(2, 200),
                    d["marginal"].reshape(2, 200),
                    clock,
                    f,
                    j,
                )
                np.testing.assert_array_equal(grid[key_of("FM", name, k)], flags)
                route = Router(name, models[0], SEED)
                for lane in range(2):
                    left = k
                    completed = []
                    for i in range(200):
                        index = 200 * lane + i
                        now = f.release[lane, i]
                        outstanding = sum(end > now for end, _ in completed)
                        spent = sum(cost for end, cost in completed if end <= now)
                        view = Visible(
                            float(d["gap"][index]),
                            d["match"][index] != d["probe"][index],
                        )
                        q = route(
                            view,
                            left,
                            200 - i,
                            int(clock.deadline[lane, i] - now),
                            min(2, outstanding),
                            91000,
                            spent == 130000 * k,
                        )
                        self.assertEqual(
                            bool(q), bool(j.ask[lane, i]), (name, k, index)
                        )
                        if q:
                            left -= 1
                            completed.append((j.end[lane, i], j.spent[lane, i]))

    def test_ledger_detects_changed_bit(self):
        reader = Reader(sources(self.root, "r13"), "r13", "steady")
        with np.load(self.root / "actions/r13_steady.npz") as d:
            x = d["FM_queue_20"]
        reader.summary("FM_queue_20", x)
        x[10] ^= ANSWER
        with self.assertRaisesRegex(ValueError, "answer"):
            reader.summary("FM_queue_20", x)
