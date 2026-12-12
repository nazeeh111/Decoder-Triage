"""Deployment interface. No labels, slow answers, future durations or finish times."""

import random
from bisect import bisect_left, bisect_right
from dataclasses import dataclass

import numpy as np

EDGES = (0.25, 0.75, 1.5, 2.5, 4.0, 6.0)
NCELLS = len(EDGES) + 3
POLICIES = ("random", "switch", "disagree", "risk", "gain", "queue")
PAIRS = ("FM", "FC", "PM", "PC", "ZM", "ZC")
MARGINS = (0.1, 0.25, 0.5, 0.7, 0.85, 0.95, 0.99, 0.999)
NAMES = dict(F="match", M="marginal", C="correlated", P="probe", Z="soft")
TICKETS = (1, 5, 10, 20, 50, 100, 200)
BLOCK = 200
SEED = 137027


def cell(gap, disagree):
    if disagree:
        return len(EDGES) + 1 + int(gap >= 1.0)
    return bisect_right(EDGES, gap)


@dataclass(frozen=True)
class Visible:
    gap: float
    disagree: bool


@dataclass(frozen=True)
class Calibration:
    gaps: tuple
    # Per-cell (probability strictly above score, tied mass, score).
    risk: tuple
    gain: tuple
    soft: bool = False


def price(policy, view, u, model):
    """Return a lower-is-better percentile. No batch ranks or lookahead."""
    if policy == "random":
        return u
    if policy == "disagree":
        return 0.0 if view.disagree else 2.0
    if policy == "switch":
        lo = bisect_left(model.gaps, view.gap)
        hi = bisect_right(model.gaps, view.gap)
        return (lo + (hi - lo) * u) / len(model.gaps)
    ranks = model.risk if policy == "risk" else model.gain
    index = (
        bisect_right(MARGINS, view.gap) if model.soft else cell(view.gap, view.disagree)
    )
    above, tied, value = ranks[index]
    return above + u * tied if value > 0 else 2.0


def decide(policy, rank, left, remaining, slack, pending, estimate, exhausted):
    """Only observable queue count and slack. Used for scalar and vector replay."""
    want = (
        (rank <= 1.0) & (rank * remaining < left) & (slack > 0) & (exhausted == False)
    )
    if policy == "queue":
        want = want & (pending < 2) & (slack >= estimate * (pending + 1))
    return want


class Router:
    """One observable, causal admission decision per call."""

    def __init__(self, policy, model, seed=SEED):
        if policy not in POLICIES:
            raise ValueError(policy)
        self.policy, self.model = policy, model
        self.rng = random.Random(seed)

    def __call__(self, view, left, remaining, slack, pending, estimate, exhausted):
        rank = price(self.policy, view, self.rng.random(), self.model)
        return decide(
            self.policy, rank, left, remaining, slack, pending, estimate, exhausted
        )


def score_vectors(match, probe, gap, model, seed=SEED):
    """Offline vectorization of price. Same seeded draws as the scalar router."""
    rng = random.Random(seed)
    uniforms = [rng.random() for _ in match]
    visible = [
        Visible(float(g), bool(a != b))
        for a, b, g in zip(match, probe, gap, strict=True)
    ]
    out = {}
    for policy in POLICIES:
        out[policy] = np.array(
            [price(policy, v, u, model) for v, u in zip(visible, uniforms)]
        )
    return out
