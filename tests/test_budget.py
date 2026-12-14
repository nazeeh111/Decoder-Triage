"""Exercise the release lookup independently of NumPy, the scheduler and the fits."""

import csv
import tempfile
import unittest
from decimal import Decimal
from pathlib import Path

import budget


def total(point):
    return sum(int(point[k]) for k in ("primary_ns", "feature_ns", "slow_ns"))


class Budget(unittest.TestCase):
    def test_exact_cap_and_decimal_below_it(self):
        selected = budget.lookup(13, "loose", "4.63355694")
        self.assertEqual(budget.point_key(selected), "Z_direct_0")
        self.assertIsNone(budget.lookup(13, "loose", "4.6335569399999999999999"))
        result = budget.report(13, "loose", "6.582247")
        self.assertEqual(result["selected"]["key"], "ZC_gain_1")
        self.assertEqual(result["next"]["mean_us_exact"], "6.58224714")
        self.assertEqual(result["fewer_scored_errors"], 1)
        for bad in ("NaN", "inf", "-0.1", "1__0", "oops"):
            with self.subTest(cap=bad), self.assertRaises(ValueError):
                budget.parse_cap(bad)

    def test_all_frontier_events_against_integer_scan(self):
        with (budget.RESULTS / "frontier.csv").open(newline="") as f:
            archived = list(csv.DictReader(f))
        rebuilt = []
        for rounds in (13, 30):
            for schedule in ("loose", "steady", "burst"):
                points = budget.cohort(rounds, schedule)
                envelope = list(budget.frontier(points))
                rebuilt.extend(envelope)
                for row in envelope:
                    exact = Decimal(total(row)) / 50_000_000
                    for cap in (
                        exact,
                        exact - Decimal("1e-16"),
                        Decimal(row["mean_us"]),
                    ):
                        allowed = [r for r in points if total(r) <= cap * 50_000_000]
                        best = min(
                            allowed,
                            key=lambda r: (int(r["loss"]), total(r)),
                            default=None,
                        )
                        selected, following = budget.select(points, cap)
                        self.assertEqual(selected, best)
                        if following:
                            self.assertGreater(total(following), cap * 50_000_000)
                            if selected:
                                self.assertLess(
                                    int(following["loss"]), int(selected["loss"])
                                )
        self.assertEqual(rebuilt, archived)
        self.assertEqual(len(rebuilt), 129)

    def test_main_and_exploratory_scopes(self):
        combined = budget.report(13, "steady", 80)
        main = budget.report(13, "steady", 80, True)
        self.assertEqual(
            (combined["points"], combined["selected"]["family"]), (289, "value")
        )
        self.assertEqual((main["points"], main["selected"]["family"]), (245, "actions"))
        self.assertIsNone(combined["next"])
        self.assertIn("GM_queue_100", combined["selected"]["expand"])
        self.assertEqual(budget.report(13, "steady", "0")["next"]["key"], "Z_direct_0")

    def test_unrounded_order_precedes_loss_and_keys_break_ties(self):
        def row(name, ns, loss):
            return {
                "n": 50_000,
                "primary_ns": ns,
                "feature_ns": 0,
                "slow_ns": 0,
                "loss": loss,
                "mean_us": "10",
                "pair": name,
                "policy": "direct",
                "tickets": "0",
            }

        cheaper, better = row("B", 500_000_000, 10), row("A", 500_000_001, 9)
        tie = row("Z", 500_000_001, 9)
        self.assertEqual(
            list(budget.frontier([tie, better, cheaper])), [cheaper, better]
        )
        self.assertEqual(
            budget.select([better, cheaper], Decimal(10)), (cheaper, better)
        )

    def test_no_answer_from_incomplete_or_contradictory_tables(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            original = (budget.RESULTS / "curve.csv").read_text().splitlines()
            (root / "operating.csv").write_bytes(
                (budget.RESULTS / "operating.csv").read_bytes()
            )
            for change in ("lost", "duplicate", "cost", "identity"):
                lines = original.copy()
                if change == "lost":
                    lines.pop(1)
                elif change == "duplicate":
                    lines[1] = lines[2]
                elif change == "cost":
                    fields = lines[1].split(",")
                    fields[lines[0].split(",").index("primary_ns")] = "1"
                    lines[1] = ",".join(fields)
                else:
                    lines[1] = lines[1].replace(",direct,", ",altered,")
                (root / "curve.csv").write_text("\n".join(lines) + "\n")
                with self.subTest(change=change), self.assertRaises(ValueError):
                    budget.cohort(13, "loose", main_only=True, root=root)
