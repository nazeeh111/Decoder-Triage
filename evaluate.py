"""Join scored operating points, verify bounds, and compute paired diagnostics."""

import argparse
import csv
import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from crosscheck import audit
from diagnostics import paired_intervals
from reconstruct import write_csv
from triage.pilot import summarize
from triage.replay import ANSWER, MISS

GROUPS = ("r13", "r30")
SCENARIOS = ("loose", "steady", "burst")


def load(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def error_vector(flags, y):
    return ((((flags & ANSWER) != 0) != y) | ((flags & MISS) != 0)).astype(np.int8)


def paired_extras(root, group, scenario, front):
    with np.load(root / f"{group}.npz", allow_pickle=False) as raw:
        y = raw["truth"]

    @lru_cache(None)
    def errors(file, key):
        with np.load(
            root / file / f"{group}_{scenario}.npz", allow_pickle=False
        ) as led:
            return error_vector(led[key], y)

    for a, k1, b, k2 in [
        ("value", "GM_posterior_20", "value", "GM_value_20"),
        ("value", "GC_posterior_20", "value", "GC_value_20"),
        ("actions", "FM_queue_20", "protect", "FM_protect_20"),
        ("actions", "PC_queue_20", "protect", "PC_protect_20"),
        ("actions", "F_direct_0", "protect", "FM_protect_20"),
        ("actions", "C_direct_0", "actions", "ZM_queue_20"),
        ("actions", "F_direct_0", "actions", "ZM_queue_20"),
        ("actions", "C_direct_0", "actions", "PC_queue_20"),
        ("actions", "C_direct_0", "actions", "ZC_queue_20"),
        ("actions", "Z_direct_0", "actions", "ZC_queue_20"),
        ("actions", "M_direct_0", "actions", "ZM_queue_100"),
        ("actions", "M_direct_0", front["family"], point_key(front)),
    ]:
        diff = errors(a, k1) - errors(b, k2)
        yield dict(
            group=group,
            scenario=scenario,
            reference=k1,
            target=k2,
            saved=int((diff > 0).sum()),
            introduced=int((diff < 0).sum()),
            net=int(diff.sum()),
            **paired_intervals(diff),
        )


def point_key(row):
    return f"{row['pair']}_{row['policy']}_{row['tickets']}"


def frontier(points):
    best = float("inf")
    for row in sorted(
        points, key=lambda p: (float(p["mean_us"]), int(p["loss"]), point_key(p))
    ):
        if int(row["loss"]) < best:
            yield row
            best = int(row["loss"])


def validate_limits(rows, root):
    caps = {
        (r["group"], r["scenario"], r["pair"], r["prefix"], r["tickets"]): r
        for r in load(root / "actions/bounds.csv")
    }
    bound = {
        (r["group"], r["scenario"], r["pair"], r["tickets"]): r
        for r in load(root / "value/bounds.csv")
    }
    for row in rows:
        g, s, pair, k = (row[x] for x in ("group", "scenario", "pair", "tickets"))
        if int(row["n"]) != 50000 or int(row["loss"]) != int(row["miss"]) + int(
            row["timely_wrong"]
        ):
            raise ValueError("incomplete or inconsistent scoring")
        if row["policy"] == "direct":
            continue
        if row["family"] == "value":
            b = bound[g, s, pair, k]
            floor = int(b["prefix_loss"]) - int(b["oracle"])
            if float(b["revealed"]) > float(b["risk"]) + 0.0001:
                raise ValueError("Genie bound above model risk")
        else:
            b = caps[g, s, pair, "free", k]
            floor = int(b["min_errors"])
            if row["policy"] in ("risk", "gain", "queue"):
                paid = caps[g, s, pair, "priced", k]
                if int(paid["min_errors"]) < floor:
                    raise ValueError("Free prefix worsened oracle loss")
                b = paid
                floor = int(b["min_errors"])
                if int(b["prefix_errors"]) != int(row["loss"]) + int(
                    row["repair"]
                ) - int(row["harm"]):
                    raise ValueError("Fixed prefix mismatch")
        if int(row["loss"]) < floor or int(row["repair"]) > int(b["oracle"]):
            raise ValueError(f"Clairvoyant limit violated {row}")


def derive(root, results):
    columns = None
    all_points = []
    for family, file in [
        ("actions", "curve.csv"),
        ("value", "value.csv"),
        ("protect", "protection.csv"),
    ]:
        point_rows = load(results / file)
        if columns is None:
            columns = list(point_rows[0])
        all_points += [
            dict(family=family, **{k: r[k] for k in columns}) for r in point_rows
        ]
    validate_limits(all_points, root)
    if len(all_points) != 1734:
        raise ValueError("Expected 1,734 complete decision ledgers")
    write_csv(results / "operating.csv", all_points)
    pareto = []
    pairs = []
    for g in GROUPS:
        for s in SCENARIOS:
            subset = [p for p in all_points if p["group"] == g and p["scenario"] == s]
            envelope = list(frontier(subset))
            pareto += envelope
            pairs.extend(paired_extras(root, g, s, envelope[-1]))
    write_csv(results / "frontier.csv", pareto)
    write_csv(results / "additional_contrasts.csv", pairs)
    with np.load(root / "pilot.npz", allow_pickle=False) as pilot:
        (results / "pilot.json").write_text(
            json.dumps(summarize(pilot), indent=2, sort_keys=True) + "\n"
        )
    (results / "crosscheck.json").write_text(
        json.dumps(audit(root / "crosscheck", root), indent=2) + "\n"
    )
    variants = load(results / "sensitivity.csv")
    placebo = []
    for g in GROUPS:
        for pair in ("FM", "ZM"):
            scores = [
                int(r["loss"])
                for r in variants
                if r["group"] == g
                and r["variant"] == "median"
                and r["pair"] == pair
                and r["policy"] == "random"
            ]
            if len(scores) != 32:
                raise ValueError("Incomplete random sweep")
            placebo.append(
                dict(
                    group=g,
                    pair=pair,
                    n_seeds=len(scores),
                    minimum=min(scores),
                    maximum=max(scores),
                    mean=sum(scores) / len(scores),
                )
            )
    write_csv(results / "random_seeds.csv", placebo)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--traces", type=Path, default=Path("traces"))
    p.add_argument("--results", type=Path, default=Path("results"))
    a = p.parse_args()
    derive(a.traces, a.results)
