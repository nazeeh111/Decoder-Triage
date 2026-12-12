"""Exploratory front-end load-shedding check. Keep the trained rule fixed."""

import argparse
from pathlib import Path

import numpy as np

from reconstruct import Reader, sources, write_csv
from study import load_record, settings
from triage.policy import NAMES, score_vectors
from triage.replay import (
    SCENARIOS,
    Prefix,
    allocate,
    feature_cost,
    schedule,
    selected_bits,
)

PAIRS = ("FM", "PC")
K = 20


def guarded(clock, work, pair, price):
    """Pay for a slack check after every fast call, even when giving up early."""
    cost = work[NAMES[pair[0]]]
    all_features = feature_cost(work, pair, "queue", price)
    begin = np.empty_like(cost)
    billed = np.empty_like(cost)
    free = np.zeros(len(cost), dtype=np.int64)
    for i in range(cost.shape[1]):
        arrival = clock.arrival[:, i]
        begin[:, i] = np.maximum(arrival, free)
        end = begin[:, i] + cost[:, i]
        keep = 4 * (end - arrival) <= clock.deadline[:, i] - arrival
        billed[:, i] = price + keep * all_features[:, i]
        free = end + billed[:, i]
    fast_end = begin + cost
    return Prefix(begin, fast_end, fast_end + billed, billed)


class GuardReader(Reader):
    def front(self, fast, gate):
        primary = self.cost[fast]
        arrival = self.arr
        price = self.price[0]["queue"]
        bill = np.zeros_like(primary)
        start = np.zeros_like(primary)
        # Track remaining work on the primary queue at each arrival.
        lag = np.zeros(len(primary), dtype=np.int64)
        features = self.cost["gap"] + self.cost["P" if fast == "F" else "F"] + price
        for j in range(primary.shape[1]):
            start[:, j] = arrival[:, j] + lag
            self.do[:, j] = (lag + primary[:, j]) <= (self.d[:, j] - arrival[:, j]) // 4
            bill[:, j] = np.where(self.do[:, j], features[:, j] + price, price)
            if j + 1 < primary.shape[1]:
                step = arrival[:, j + 1] - arrival[:, j]
                lag = np.maximum(0, lag + primary[:, j] + bill[:, j] - step)
        finish = start + primary
        return start, primary, bill, finish, finish + bill

    def summary(self, key, flags):
        self.do = np.zeros_like(self.arr, dtype=bool)
        out = super().summary(key, flags)
        if np.any(((flags.reshape(self.do.shape) & 1) != 0) & ~self.do):
            raise ValueError("Unpaid features")
        out["bypassed"] = int((~self.do).sum())
        return out


def run(root, dest, groups=("r13", "r30"), check=None):
    dest.mkdir(exist_ok=True, parents=True)
    model = settings(root)[0][0]
    rows = []
    for group in groups:
        record, _ = load_record(root / f"{group}.npz")
        ranks = score_vectors(record["match"], record["probe"], record["gap"], model)[
            "queue"
        ]
        raw = sources(root, group)
        y, bits, costs, prices = raw
        work = {NAMES.get(k, k): v for k, v in costs.items()}
        price = prices[0]["queue"]
        for scenario in SCENARIOS:
            clock = schedule(y.size, scenario)
            reader = GuardReader(raw, group, scenario)
            bundle = {}
            for pair in PAIRS:
                f, s = pair
                front = guarded(clock, work, pair, price)
                # The offline mask is equivalent to evaluating the scorer only
                # on non-bypassed records, with one seeded draw per input.
                pct = np.where(front.feature > price, ranks.reshape(y.shape), 2.0)
                r = int(group[1:])
                estimate = (7000 if s == "M" else 1700) * r
                job = allocate(
                    clock,
                    front.release,
                    costs[s],
                    pct,
                    "queue",
                    K,
                    K * 10000 * r,
                    estimate,
                )
                key = f"{pair}_protect_{K}"
                flags = selected_bits(bits[f], bits[s], clock, front, job)
                rows.append(reader.summary(key, flags))
                bundle[key] = flags
            name = f"{group}_{scenario}.npz"
            if check:
                with np.load(check / name, allow_pickle=False) as old:
                    if set(old) != set(bundle):
                        raise ValueError("Missing ledger")
                    for k in old:
                        np.testing.assert_array_equal(old[k], bundle[k])
            np.savez_compressed(dest / name, **bundle)
    write_csv(dest / "protection.csv", rows)
    if (
        check
        and (check / "protection.csv").read_bytes()
        != (dest / "protection.csv").read_bytes()
    ):
        raise ValueError("Protection results changed")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--traces", type=Path, default=Path("traces"))
    p.add_argument("--dest", type=Path, default=Path("work/protection"))
    p.add_argument("--check", type=Path)
    args = p.parse_args()
    run(args.traces, args.dest, check=args.check)
