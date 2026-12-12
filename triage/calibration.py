"""Training is restricted to the post-pilot part of r10."""

from pathlib import Path

import numpy as np

from .policy import MARGINS, NCELLS, Calibration, cell

FIT = slice(10000, 50000)


def cell_ids(data, soft=False):
    if soft:
        return np.searchsorted(MARGINS, data["margin"], side="right")
    return np.array(
        [
            cell(g, a != b)
            for g, a, b in zip(data["gap"], data["match"], data["probe"], strict=True)
        ]
    )


def contingency(ids, fast, slow, truth):
    """Order is count, repairs, reversals, shared wrongs."""

    def counts(mask):
        return np.bincount(ids[mask], minlength=NCELLS)

    f, s = fast != truth, slow != truth
    return np.stack(
        [counts(slice(None)), counts(f & ~s), counts(~f & s), counts(f & s)], axis=1
    )


def ranks(values, n):
    freq = n / n.sum()
    return tuple(
        (float(freq[values > v].sum()), float(freq[values == v].sum()), float(v))
        for v in values
    )


def fit(directory, soft=False):
    with np.load(Path(directory) / "r10.npz", allow_pickle=False) as d:
        if len(d["truth"]) != FIT.stop:
            raise ValueError("Need the complete development run")
        if soft:
            with np.load(Path(directory) / "r10_soft.npz", allow_pickle=False) as z:
                np.testing.assert_array_equal(z["row"], d["row"])
                np.testing.assert_array_equal(z["soft"], d["probe"])
                ids = cell_ids(z, True)[FIT]
                gaps = tuple(sorted(z["margin"][FIT].tolist()))
        else:
            ids = cell_ids(d)[FIT]
            gaps = tuple(sorted(d["gap"][FIT].tolist()))
        fast = d["probe" if soft else "match"]
        hist = contingency(ids, fast[FIT], d["marginal"][FIT], d["truth"][FIT])
    n, repairs, reversals, shared = hist.T
    den = np.maximum(1, n)
    model = Calibration(
        gaps,
        ranks((repairs + shared) / den, n),
        ranks((repairs - reversals) / den, n),
        soft,
    )
    return model, hist
