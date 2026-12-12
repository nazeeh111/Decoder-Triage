"""Paired block-bootstrap intervals for the complementary gap ranking."""

import argparse
from pathlib import Path

import numpy as np

from reconstruct import write_csv


def auc_bootstrap(score, target, mask, block, multiplicities):
    """Exact weighted empirical AUC per resample, preserving ties and row pairs.

    A block can occur many times. Matrix entry (i,j) counts score wins plus
    half-ties of positives in block i against negatives in block j.
    """
    score = np.asarray(score)
    b = len(score) // block
    if len(score) != b * block or multiplicities.shape[1] != b:
        raise ValueError("Incomplete or misaligned episode")
    pos_idx = np.flatnonzero(target & mask)
    part = pos_idx // block
    positive = score[pos_idx]
    n_pos = np.bincount(part, minlength=b)
    n_neg = np.zeros(b, dtype=np.int64)
    matrix = np.zeros((b, b))
    negative = np.where(mask & ~target, score, np.nan).reshape(b, block)
    for j, values in enumerate(negative):
        ordered = np.sort(values[~np.isnan(values)])
        n_neg[j] = len(ordered)
        lo = np.searchsorted(ordered, positive, side="left")
        hi = np.searchsorted(ordered, positive, side="right")
        matrix[:, j] = np.bincount(part, weights=(lo + hi) * 0.5, minlength=b)
    w = multiplicities.astype(np.float64)
    denominator = (w @ n_pos) * (w @ n_neg)
    if np.any(denominator == 0):
        raise ValueError("Undefined AUC draw")
    estimate = matrix.sum() / (n_pos.sum() * n_neg.sum())
    draws = ((w @ matrix) * w).sum(axis=1) / denominator
    return float(estimate), draws


def compute(root, dest):
    results = []
    for group in ("r13", "r30"):
        with np.load(root / (group + ".npz"), allow_pickle=False) as data:
            score = -data["gap"]
            fast = data["match"]
            slow = data["marginal"]
            y = data["truth"]
        failed = fast != y
        changed = fast != slow
        all_rows = np.ones_like(changed)
        for block in (200, 1000):
            n = len(y) // block
            rng = np.random.default_rng(44111)
            weights = rng.multinomial(n, np.full(n, 1 / n), size=5000)
            for task, target, mask in [
                ("fast_error", failed, all_rows),
                ("repair", failed & changed, all_rows),
                ("direction", failed, changed),
            ]:
                estimate, boot = auc_bootstrap(score, target, mask, block, weights)
                lo, hi = np.quantile(boot, [0.025, 0.975], method="inverted_cdf")
                results.append(
                    dict(
                        group=group,
                        pair="FM",
                        score="uncertainty",
                        task=task,
                        n=int(mask.sum()),
                        block=block,
                        auc=round(estimate, 7),
                        low=round(float(lo), 7),
                        high=round(float(hi), 7),
                    )
                )
    write_csv(dest, results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--traces", type=Path, default=Path("traces"))
    p.add_argument("--out", type=Path, default=Path("work/auc_intervals.csv"))
    a = p.parse_args()
    compute(a.traces, a.out)
