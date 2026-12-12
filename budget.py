"""Find evaluated choices whose measured mean CPU demand meets a cap."""

import argparse
import csv
from pathlib import Path


def lookup(rounds, schedule, cap):
    with (Path(__file__).parent / "results/frontier.csv").open() as f:
        rows = [
            r
            for r in csv.DictReader(f)
            if r["group"] == f"r{rounds}"
            and r["scenario"] == schedule
            and float(r["mean_us"]) <= cap
        ]
    return min(rows, key=lambda r: int(r["loss"]), default=None)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rounds", choices=[13, 30], type=int, required=True)
    p.add_argument("--schedule", choices=["loose", "steady", "burst"], required=True)
    p.add_argument("--cpu-us", type=float, required=True)
    a = p.parse_args()
    row = lookup(a.rounds, a.schedule, a.cpu_us)
    if row is None:
        p.exit(1, "No measured point meets the CPU cap.\n")
    print("Best observed in this replay (includes exploratory policies)")
    for k in (
        "family",
        "group",
        "scenario",
        "pair",
        "policy",
        "tickets",
        "n",
        "mean_us",
        "loss",
        "error_rate",
        "miss",
        "repair",
        "harm",
        "fallback",
    ):
        print(f"{k:>14}  {row[k]}")
