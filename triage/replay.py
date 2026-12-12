"""Counterfactual FIFO resource model. Times are integer nanoseconds."""

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

from .policy import BLOCK, NAMES, decide

SCENARIOS = {
    # inter-burst spacing, burst size, relative deadline
    "loose": (2_000_000, 1, 10_000_000),
    "steady": (75_000, 1, 450_000),
    "burst": (600_000, 8, 450_000),
}
DIRECT = ("F", "P", "Z", "M", "C", "lazy_C", "lazy_M")
# One byte per record. The truth is used by the scorer only.
ASK, USE, MISS, ANSWER, LATE, CUT, WAIT, PREFIX_LATE = [1 << i for i in range(8)]


class Clock(NamedTuple):
    arrival: np.ndarray
    deadline: np.ndarray


class Prefix(NamedTuple):
    start: np.ndarray
    fast_end: np.ndarray
    release: np.ndarray
    feature: np.ndarray


@dataclass
class Service:
    ask: np.ndarray
    use: np.ndarray
    spent: np.ndarray
    start: np.ndarray
    end: np.ndarray
    cut: np.ndarray
    pending: np.ndarray


def schedule(n, name):
    if n % BLOCK:
        raise ValueError("Incomplete episode")
    period, burst, deadline = SCENARIOS[name]
    arrivals = np.tile(
        np.arange(BLOCK, dtype=np.int64) // burst * period, (n // BLOCK, 1)
    )
    return Clock(arrivals, arrivals + deadline)


def services(record, timer="cpu", rep=None, repeats=3):
    out = {}
    for name in (*NAMES.values(), "lazy", "gap"):
        a = record[name + "_" + timer]
        if a.shape != (repeats, len(record["row"])) or np.any(a <= 0):
            raise ValueError(f"Missing, incomplete or nonpositive timings for {name}")
        demand = np.median(a, axis=0).astype(np.int64) if rep is None else a[rep]
        out[name] = demand.reshape(-1, BLOCK)
    return out


def prefix(clock, fast, feature):
    # FCFS start_i = sum_{j<i} w_j + max_{h<=i}(arrival_h - sum_{j<h} w_j)
    total = fast + feature
    before = np.cumsum(total, axis=1) - total
    start = before + np.maximum.accumulate(clock.arrival - before, axis=1)
    return Prefix(start, start + fast, start + total, feature)


def feature_cost(work, pair, policy, dispatch_ns):
    fast = pair[0]
    cost = np.full_like(work["match"], dispatch_ns)
    # A single comparison consumes no unpriced third prediction.
    if policy != "random" and fast != "Z":
        if fast != "F":
            cost += work["match"]
        if policy != "disagree":
            cost += work["gap"]
        if policy != "switch" and fast != "P":
            cost += work["probe"]
    return cost


def standalone(clock, cost):
    """FCFS on two identical cores, dispatch next waiting job to first free."""
    avail0 = np.zeros(len(cost), dtype=np.int64)
    avail1 = avail0.copy()
    start = np.zeros_like(cost)
    for i in range(cost.shape[1]):
        start[:, i] = np.maximum(avail0, clock.arrival[:, i])
        end = start[:, i] + cost[:, i]
        avail0, avail1 = np.minimum(end, avail1), np.maximum(end, avail1)
    return start, start + cost


def direct_cost(work, name, lazy):
    if name.startswith("lazy_"):
        return work["lazy"] + (lazy < 0) * work[NAMES[name[-1]]]
    return work[NAMES[name]]


def allocate(clock, release, service, ranks, policy, k, budget, estimate):
    """Causal controller plus hidden worker.

    Only a count of unfinished admitted jobs (saturated at two), and observable
    exhaustion, cross the queue boundary. A new service time is applied after
    the request. All accepted jobs queue in order, including futile late jobs.
    """
    if np.any(service <= 0):
        raise ValueError("Strictly positive service required")
    if np.any(np.asarray(k) < 0) or np.any(np.asarray(budget) < 0):
        raise ValueError("Negative budget")
    shape = release.shape
    lanes, n = shape
    actual = np.zeros(shape, dtype=np.int64)
    begin, done = np.zeros_like(actual), np.zeros_like(actual)
    asked = np.zeros(shape, dtype=bool)
    used, cut = np.zeros_like(asked), np.zeros_like(asked)
    pending = np.zeros(shape, dtype=np.int8)
    left = np.full(lanes, k, dtype=np.int64)
    credit = np.full(lanes, budget, dtype=np.int64)
    last = np.zeros(lanes, dtype=np.int64)
    penult = last.copy()
    for i in range(n):
        now = release[:, i]
        outstanding = (penult > now).astype(np.int64) + (last > now)
        pending[:, i] = outstanding
        exhausted = (last <= now) & (credit == 0)
        q = decide(
            policy,
            ranks[:, i],
            left,
            n - i,
            clock.deadline[:, i] - now,
            outstanding,
            estimate,
            exhausted,
        )
        asked[:, i] = q
        left -= q
        begin[:, i] = np.where(q, np.maximum(now, last), 0)
        # Only the simulator sees this duration, including future queue work.
        actual[:, i] = np.where(q, np.minimum(service[:, i], credit), 0)
        credit -= actual[:, i]
        done[:, i] = begin[:, i] + actual[:, i]
        cut[:, i] = q & (actual[:, i] < service[:, i])
        used[:, i] = q & ~cut[:, i] & (done[:, i] <= clock.deadline[:, i])
        penult = np.where(q, last, penult)
        last = np.where(q, done[:, i], last)
    return Service(asked, used, actual, begin, done, cut, pending)


def pack(answer, miss, wait, prefix_late, service=None, deadline=None):
    flags = (
        answer.astype(np.uint8) * ANSWER
        | miss.astype(np.uint8) * MISS
        | wait.astype(np.uint8) * WAIT
        | prefix_late.astype(np.uint8) * PREFIX_LATE
    )
    if service is not None:
        flags |= service.ask.astype(np.uint8) * ASK
        flags |= service.use.astype(np.uint8) * USE
        flags |= service.cut.astype(np.uint8) * CUT
        flags |= (service.ask & (service.end > deadline)).astype(np.uint8) * LATE
    return flags.ravel()


def selected_bits(fast, slow, clock, front, service):
    # Result delivery only. The planner does not receive either answer here.
    missed = (front.fast_end > clock.deadline) & ~service.use
    answer = np.where(missed, 0, np.where(service.use, slow, fast))
    return pack(
        answer,
        missed,
        service.start > front.release,
        front.release > clock.deadline,
        service,
        clock.deadline,
    )


def direct_bits(clock, begin, end, prediction):
    missed = end > clock.deadline
    return pack(np.where(missed, 0, prediction), missed, begin > clock.arrival, missed)
