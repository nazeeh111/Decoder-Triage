"""Positive-mass reference calculation and attacked edge cases on actual circuits."""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from triage.decoders import Marginal, Match, layers, noise_model
from triage.inputs import FILES, read


def positive_tables(dem):
    # Independent state dimension for L, no subtraction between classes.
    tables, memo = [], {}
    for layer in layers(dem):
        if layer not in memo:
            dist = np.zeros(131072, dtype=np.longdouble)
            dist[0] = 1
            ids = np.arange(len(dist))
            for m, b, prob in layer:
                p = np.longdouble(prob)
                dist = dist * (1 - p) + dist[ids ^ (m + 65536 * b)] * p
            memo[layer] = dist.reshape(2, 256, 256)
        tables.append(memo[layer])
    return tables


def positive(tables, row):
    # Different bit packing from the production path.
    active = np.zeros((2, 256), dtype=np.longdouble)
    active[0, 0] = 1
    for t, tab in enumerate(tables):
        mask = sum(
            1 << j
            for j in range(8)
            if 0 <= 8 * t + j - 4 < len(row) and row[8 * t + j - 4]
        )
        a, b = active[:, np.arange(256) ^ mask]
        active = np.stack((tab[0] @ a + tab[1] @ b, tab[0] @ b + tab[1] @ a))
    return active[:, 0]


def validate(root):
    out = {}
    for g in FILES:
        circuit, x, _ = read(root, g)
        d = noise_model(circuit).detector_error_model(decompose_errors=True)
        model, fast = Marginal(d), Match(d)
        tabs = positive_tables(d)
        errs, signs = [], []
        rng = np.random.default_rng(41004)
        for i in rng.choice(len(x), 128, replace=False):
            even, odd = positive(tabs, x[i])
            if even + odd <= 0:
                raise ValueError("Empty likelihood")
            delta = model.evidence(x[i])
            errs.append(float(abs(delta - (even - odd)) / (even + odd)))
            signs.append(int((delta < 0) != (even < odd)))
        zero = np.zeros(x.shape[1], dtype=bool)
        if model(zero) or fast(zero)[0] or max(errs) > 1e-10 or sum(signs):
            raise ValueError("Likelihood cross-check failed")
        faults = 0
        # Check the detector/observable convention with individual graphlike faults.
        for op in d.flattened():
            if op.type != "error":
                continue
            ts = op.targets_copy()
            if any(t.is_separator() for t in ts):
                continue
            row = zero.copy()
            bit = 0
            for t in ts:
                if t.is_relative_detector_id():
                    row[t.val] ^= True
                else:
                    bit ^= 1
            if fast(row)[0] != bit:
                raise ValueError(f"Uncorrected graph fault: {op}")
            faults += 1
        out[g] = dict(
            samples=len(signs),
            mismatch=sum(signs),
            max_normalized_error=max(errs),
            graph_faults=faults,
            distance=len(d.shortest_graphlike_error()),
        )
    return out


if __name__ == "__main__":
    print(json.dumps(validate(Path("work/raw")), indent=2))
