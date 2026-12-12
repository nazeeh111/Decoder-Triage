"""Post-scoring diagnostics. No function here is imported by the router."""

import argparse
from pathlib import Path

import numpy as np
from scipy.stats import binomtest, rankdata

from study import key_of, load_record, save_csv, settings
from triage.bounds import cp_envelope
from triage.calibration import cell_ids, contingency
from triage.pilot import table
from triage.policy import BLOCK, NAMES, PAIRS, TICKETS
from triage.replay import ANSWER, MISS, SCENARIOS


def auc(score, binary):
    """Pairwise probability with half credit for tied scores."""
    n1, n0 = int(binary.sum()), int((~binary).sum())
    if not n1 or not n0:
        return None
    return round(
        float((rankdata(score)[binary].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)), 7
    )


def paired_intervals(delta):
    """Paired resampling of non-overlapping adjacent episodes, fixed order within."""
    rng = np.random.default_rng(95545)
    out = {}
    for block in (200, 1000):
        cluster = delta.reshape(-1, block).sum(axis=1)
        b = len(cluster)
        draw = rng.integers(0, b, size=(5000, b))
        ci = np.quantile(
            cluster[draw].sum(axis=1), [0.025, 0.975], method="inverted_cdf"
        )
        out[f"low_{block}"] = int(ci[0])
        out[f"high_{block}"] = int(ci[1])
    return out


def paired_rows(g, record, y):
    for pair in PAIRS:
        a, b = [record[NAMES[i]] for i in pair]
        t = table(a, b, y)
        change = (a != y).astype(int) - (b != y)
        w, h = t["slow_only"], t["fast_only"]
        yield dict(
            group=g,
            pair=pair,
            n=len(y),
            fast_errors=int((a != y).sum()),
            slow_errors=int((b != y).sum()),
            **t,
            net=int(change.sum()),
            exact_iid_p=binomtest(w, w + h).pvalue if (w + h) else 1.0,
            **paired_intervals(change),
        )


def separation(g, record, y, fitted):
    """Separate rankability of errors, repairs and disagreement direction."""
    features, auc_rows, insight = [], [], []
    for pair in PAIRS:
        soft = pair[0] == "Z"
        idx = cell_ids(record, soft)
        a, b = [record[NAMES[i]] for i in pair]
        failed = a != y
        disagree = a != b
        repair = failed & disagree
        hist = fitted[soft]
        n, w, l, shared = hist.T
        upper, lower = cp_envelope(hist)
        test_hist = contingency(idx, a, b, y)
        for j, (count, wins, harms, both) in enumerate(test_hist):
            features.append(
                dict(
                    group=g,
                    pair=pair,
                    cell=j,
                    fit_n=n[j],
                    fit_repair=w[j],
                    fit_harm=l[j],
                    fit_both=shared[j],
                    n=count,
                    repair=wins,
                    harm=harms,
                    both=both,
                    cp_repair_upper=round(upper[j], 7),
                    cp_harm_lower=round(lower[j], 7),
                    delta_fit=round((w[j] - l[j]) / max(n[j], 1), 7),
                    delta_eval=round((wins - harms) / count, 7) if count else "",
                )
            )
        risk = ((w + shared) / np.maximum(n, 1))[idx]
        value = ((w - l) / np.maximum(n, 1))[idx]
        confidence = record["margin"] if soft else record["gap"]
        for name, score in (
            ("risk", risk),
            ("gain", value),
            ("uncertainty", -confidence),
        ):
            auc_rows.append(
                dict(
                    group=g,
                    pair=pair,
                    score=name,
                    fast_error_auc=auc(score, failed),
                    repair_auc=auc(score, repair),
                    direction_auc=auc(score[disagree], failed[disagree]),
                )
            )
        # Retrospective random marking in each cell. Not routed, nor an iid claim.
        cnt, wr, hr, _ = test_hist.T
        value_cell = np.maximum(0.0, (wr - hr) / np.maximum(1, cnt))[idx]
        mass = np.sort(value_cell.reshape(-1, BLOCK))[:, ::-1].cumsum(axis=1)
        errors = failed.reshape(-1, BLOCK).sum(axis=1)
        wins = repair.reshape(-1, BLOCK).sum(axis=1)
        for k in TICKETS:
            # Know fast correctness, break ties uniformly among errors.
            hard_only = wins * np.minimum(1.0, k / np.maximum(errors, 1))
            insight.append(
                dict(
                    group=g,
                    pair=pair,
                    tickets=k,
                    n=len(y),
                    omniscient_count_only=int(np.minimum(wins, k).sum()),
                    error_flag_expected=round(hard_only.sum(), 5),
                    random_within_cell_optimum=round(mass[:, k - 1].sum(), 5),
                )
            )
    return features, auc_rows, insight


def timing_rows(g, record):
    for name in (*NAMES.values(), "lazy", "gap"):
        row = dict(group=g, stage=name, n=len(record["row"]))
        for clock in ("cpu", "wall"):
            times = record[f"{name}_{clock}"]
            median = np.median(times, axis=0)
            for i, t in enumerate(times):
                row[f"{clock}_pass{i}_mean_ns"] = round(float(t.mean()), 4)
            row[clock + "_min_ns"] = int(times.min())
            row[clock + "_mean_ns"] = round(float(median.mean()), 4)
            row[clock + "_p50_ns"] = float(np.median(median))
            row[clock + "_p95_ns"] = round(float(np.quantile(median, 0.95)), 2)
            row[clock + "_p99_ns"] = round(float(np.quantile(median, 0.99)), 2)
        yield row


def comparisons(group, schedule, ledger, truth):
    """Conditional within-run paired counts, including deadline failures."""

    def loss(key):
        a = ledger[key]
        return (((a & MISS) > 0) | (((a & ANSWER) > 0) != truth)).astype(np.int8)

    for pair in PAIRS:
        for i, j in [
            ("risk", "gain"),
            ("gain", "queue"),
            ("random", "queue"),
            ("switch", "queue"),
            ("fast", "queue"),
            ("slow", "queue"),
        ]:
            ref = (
                key_of(pair[0 if i == "fast" else 1])
                if i in ("fast", "slow")
                else key_of(pair, i, 20)
            )
            target = key_of(pair, j, 20)
            delta = loss(ref) - loss(target)
            yield dict(
                group=group,
                scenario=schedule,
                pair=pair,
                tickets=20,
                reference=i,
                target=j,
                saved=int((delta > 0).sum()),
                introduced=int((delta < 0).sum()),
                net=int(delta.sum()),
                **paired_intervals(delta),
            )


def analyze(directory, actions, dest, groups=("r13", "r30")):
    _, hists, _ = settings(directory)
    logs = {
        k: []
        for k in ("paired", "cells", "ranking", "information", "timing", "contrasts")
    }
    for g in ("r10", *groups):
        d, y = load_record(directory / f"{g}.npz")
        logs["timing"].extend(timing_rows(g, d))
        logs["paired"].extend(paired_rows(g, d, y))
        if g == "r10":
            continue
        for label, data in zip(
            ("cells", "ranking", "information"), separation(g, d, y, hists)
        ):
            logs[label].extend(data)
        for schedule in SCENARIOS:
            with np.load(actions / f"{g}_{schedule}.npz", allow_pickle=False) as led:
                logs["contrasts"].extend(comparisons(g, schedule, led, y))
        print(g, "complete", flush=True)
    for name, rows in logs.items():
        save_csv(dest / (name + ".csv"), rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--traces", type=Path, default=Path("traces"))
    parser.add_argument("--actions", type=Path, default=Path("traces/actions"))
    parser.add_argument("--dest", type=Path, default=Path("work/diagnostics"))
    args = parser.parse_args()
    analyze(args.traces, args.actions, args.dest)
