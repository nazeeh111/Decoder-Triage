"""Training is restricted to the post-pilot part of r10."""
from pathlib import Path

import numpy as np

from .policy import Calibration, NCELLS, cell

FIT = slice(10000, 50000)


def cell_ids(data):
    return np.array([cell(g, a != b) for g, a, b in
                     zip(data["gap"], data["match"], data["probe"], strict=True)])


def contingency(ids, fast, slow, truth):
    """Order is count, repairs, reversals, shared wrongs."""
    def counts(mask):
        return np.bincount(ids[mask], minlength=NCELLS)
    f, s = fast != truth, slow != truth
    return np.stack([counts(slice(None)), counts(f & ~s),
                     counts(~f & s), counts(f & s)], axis=1)


def ranks(values, n):
    freq = n/n.sum()
    return tuple((float(freq[values > v].sum()), float(freq[values == v].sum()), float(v))
                 for v in values)


def fit(directory):
    with np.load(Path(directory)/"r10.npz", allow_pickle=False) as d:
        if len(d['truth']) != FIT.stop:
            raise ValueError("Need the complete development run")
        ids = cell_ids(d)[FIT]
        hist = contingency(ids, d['match'][FIT], d['marginal'][FIT], d['truth'][FIT])
        gaps = tuple(sorted(d['gap'][FIT].tolist()))
    n, repairs, reversals, shared = hist.T
    den = np.maximum(1, n)
    model = Calibration(gaps, ranks((repairs+shared)/den, n),
                        ranks((repairs-reversals)/den, n))
    return model, hist
