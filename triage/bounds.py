"""Ex-post clairvoyance and pre-decision information envelopes, kept separate."""

import numpy as np
from scipy.stats import beta


def frontier(jobs, max_tickets, credit):
    """Minimum total service for each feasible number of on-time repairs.

    jobs are (release, deadline, service) in FIFO order. The empty schedule
    costs zero. Increasing finish and strictly decreasing cost form a frontier.
    """
    dp = [[(0, 0)]]
    for release, deadline, work in jobs:
        if work <= 0:
            raise ValueError("Strictly positive service required")
        if release + work > deadline or work > credit:
            continue
        for j in range(min(len(dp), max_tickets), 0, -1):
            additions = []
            for end, cost in dp[j - 1]:
                finish = max(end, release) + work
                if finish <= deadline and cost + work <= credit:
                    additions.append((finish, cost + work))
            if not additions:
                continue
            if len(dp) == j:
                dp.append([])
            best = credit + 1
            kept = []
            for end, cost in sorted(dp[j] + additions):
                if cost < best:
                    kept.append((end, cost))
                    best = cost
            dp[j] = kept
    return [states[-1][1] for states in dp]


def oracle(release, deadline, work, repairs, tickets, unit):
    """Return exact count per episode for all caps. Inputs include hindsight."""
    feasible = []
    for rel, due, demand, win in zip(release, deadline, work, repairs, strict=True):
        jobs = [
            (int(a), int(b), int(c))
            for a, b, c in zip(rel[win], due[win], demand[win], strict=True)
        ]
        need = frontier(jobs, max(tickets), max(tickets) * unit)
        feasible.append(
            [
                max(j for j, cost in enumerate(need[: k + 1]) if cost <= unit * k)
                for k in tickets
            ]
        )
    return np.array(feasible, dtype=np.int32)


def cp_envelope(histogram, alpha=0.05):
    """Simultaneous one-sided repair and reversal bounds on the fitting law."""
    n, w, l, _ = histogram.T
    tail = alpha / (2 * len(n))
    up = np.ones(len(n))
    low = np.zeros(len(n))
    take = w < n
    up[take] = beta.ppf(1 - tail, w[take] + 1, n[take] - w[take])
    take = l > 0
    low[take] = beta.ppf(tail, l[take], n[take] - l[take] + 1)
    return up, low


def envelope(cell_index, release, deadline, ticket_grid, fit_hist):
    """Only pre-decision features, prefix costs, deadlines and training counts.

    No test truth, slow outputs, slow runtimes or future worker state. Allowed
    to choose the best K visible features across the episode (a relaxation).
    The empirical plug-in and hardness series are *not* confidence limits.
    """
    n, wins, harms, shared = fit_hist.T
    upper, lower = cp_envelope(fit_hist)
    base = np.maximum(1, n)
    series = {
        "hard_plugin": (wins + shared) / base,
        "gain_plugin": (wins - harms) / base,
        "repair_upper": upper,
        "signed_upper": upper - lower,
        "signed_shift_1pp": np.minimum(1.0, upper - lower + 0.01),
    }
    eligible = release < deadline
    result = {}
    for name, values in series.items():
        scores = np.where(eligible, np.maximum(0.0, values[cell_index]), 0.0)
        ordered = np.sort(scores, axis=1)[:, ::-1]
        result[name] = np.cumsum(ordered, axis=1)[:, np.asarray(ticket_grid) - 1]
    return result
