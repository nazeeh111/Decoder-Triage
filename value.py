"""Secondary label-free value-of-information experiment on Z checks."""

import argparse
import random
from bisect import bisect_left, bisect_right
from pathlib import Path
from time import perf_counter_ns as wall
from time import thread_time_ns as cpu

import numpy as np

from reconstruct import Reader, sources, write_csv
from study import save_csv
from triage.bounds import oracle
from triage.policy import SEED, TICKETS, decide
from triage.replay import SCENARIOS, allocate, prefix, schedule, selected_bits

POLICIES = ("posterior", "value", "queue")
CASES = {f"{pair}_{g}_{k}" for pair in ("GM", "GC") for g in POLICIES for k in TICKETS}


def rank(dev, x, u):
    lo = bisect_left(dev, x)
    hi = bisect_right(dev, x)
    return (lo + (hi - lo) * u) / len(dev)


def fit_ranks(root):
    with np.load(root / "r10_genie.npz", allow_pickle=False) as d:
        return (
            tuple(sorted(d["z_margin"][10000:].tolist())),
            tuple(sorted((-d["ceiling"][10000:]).tolist())),
        )


def measure_admission(root, output):
    # One conservative common price for the three scalar thresholds.
    _, dev = fit_ranks(root)
    rng = random.Random(SEED)
    log = np.zeros((40000, 2), dtype=np.int64)
    with np.load(root / "r10_genie.npz", allow_pickle=False) as d:
        for i, v in enumerate(d["ceiling"][10000:].tolist()):
            a = wall()
            b = cpu()
            q = rank(dev, -v, rng.random())
            decide("queue", q, 20, 200 - i % 200, (i % 5) * 100000, i % 3, 91000, False)
            duration = cpu() - b
            log[i] = duration, wall() - a
    np.savez_compressed(output, gate=log)


def inputs(root, group):
    with np.load(root / "genie_control.npz", allow_pickle=False) as data:
        price = int(np.quantile(data["gate"][:, 0], 0.95, method="higher"))
    with np.load(root / f"{group}_genie.npz", allow_pickle=False) as data:
        rec = dict(data)
    labels, bits, work, _ = sources(root, group)
    np.testing.assert_array_equal(rec["row"], np.arange(labels.size))
    np.testing.assert_array_equal(rec["genie"], bits["Z"].ravel())
    with np.load(root / f"{group}_soft.npz", allow_pickle=False) as soft:
        np.testing.assert_allclose(rec["z_margin"], soft["margin"], atol=5e-12, rtol=0)
    if rec["genie_cpu"].shape != (3, labels.size) or rec["genie_cpu"].min() <= 0:
        raise ValueError("Incomplete feature timing")
    if not np.all(np.isfinite([rec["ceiling"], rec["z_margin"]])):
        raise ValueError("Undefined conditional probability")
    if np.any(rec["ceiling"] < 0) or np.any(
        rec["ceiling"] > (1 - rec["z_margin"]) * 0.5 + 1e-11
    ):
        raise ValueError("Bound outside risk range")
    # Use the ledger reader's joint-output branch with the actual block timing.
    work["Z"] = np.sort(rec["genie_cpu"], axis=0)[1].reshape(labels.shape)
    prices = {p: price for p in POLICIES}
    return rec, (labels, bits, work, [prices, prices]), price


def replay(group, scenario, rec, bits, work, price, calibration):
    clock = schedule(len(rec["row"]), scenario)
    fast = work["Z"]
    front = prefix(clock, fast, np.full_like(fast, price))
    rng = random.Random(SEED)
    u = [rng.random() for _ in rec["row"]]
    pct = [
        np.array([rank(d, v, z) for v, z in zip(values.tolist(), u)]).reshape(
            fast.shape
        )
        for d, values in zip(calibration, (rec["z_margin"], -rec["ceiling"]))
    ]
    rows = {}
    r = int(group[1:])
    for pair in ("GM", "GC"):
        slow = pair[1]
        estimate = (7000 if slow == "M" else 1700) * r
        for name in POLICIES:
            for k in TICKETS:
                service = allocate(
                    clock,
                    front.release,
                    work[slow],
                    pct[name != "posterior"],
                    name,
                    k,
                    k * 10000 * r,
                    estimate,
                )
                rows[f"{pair}_{name}_{k}"] = selected_bits(
                    bits["Z"], bits[slow], clock, front, service
                )
    return rows, front, clock


def upper_rows(group, scenario, rec, data, clock, front):
    y, bits, work, _ = data
    fast = bits["Z"]
    valid = front.release < clock.deadline

    def envelope(values):
        weights = np.where(valid, values.reshape(y.shape), 0.0)
        return np.sort(weights, axis=1)[:, ::-1].cumsum(axis=1).sum(axis=0)

    risk = envelope((1 - rec["z_margin"]) / 2)
    bound = envelope(rec["ceiling"])
    for pair in ("GM", "GC"):
        s = pair[1]
        helpful = (fast != y) & (bits[s] == y)
        cap = oracle(
            front.release,
            clock.deadline,
            work[s],
            helpful,
            TICKETS,
            int(group[1:]) * 10000,
        ).sum(axis=0)
        for j, k in enumerate(TICKETS):
            yield dict(
                group=group,
                scenario=scenario,
                pair=pair,
                tickets=k,
                n=y.size,
                prefix_loss=int(
                    ((fast != y) | (front.fast_end > clock.deadline)).sum()
                ),
                oracle=int(cap[j]),
                risk=round(float(risk[k - 1]), 5),
                revealed=round(float(bound[k - 1]), 5),
            )


def execute(root, dest, groups=("r13", "r30"), check=None):
    dest.mkdir(exist_ok=True, parents=True)
    calibration = fit_ranks(root)
    bounds = []
    for group in groups:
        rec, data, price = inputs(root, group)
        for scenario in SCENARIOS:
            actions, front, clock = replay(
                group, scenario, rec, data[1], data[2], price, calibration
            )
            bounds.extend(upper_rows(group, scenario, rec, data, clock, front))
            file = f"{group}_{scenario}.npz"
            if check:
                with np.load(check / file, allow_pickle=False) as d:
                    if set(d.files) != CASES:
                        raise ValueError("Incomplete model-value cases")
                    for key in CASES:
                        np.testing.assert_array_equal(actions[key], d[key])
            np.savez_compressed(dest / file, **actions)
            print(group, scenario, "model bound", flush=True)
    save_csv(dest / "bounds.csv", bounds)
    if (
        check
        and (check / "bounds.csv").read_bytes() != (dest / "bounds.csv").read_bytes()
    ):
        raise ValueError("Model bound mismatch")


def rebuild(root, ledgers, out, groups=("r13", "r30")):
    rows = []
    for group in groups:
        _, data, _ = inputs(root, group)
        for scenario in SCENARIOS:
            reader = Reader(data, group, scenario)
            with np.load(ledgers / f"{group}_{scenario}.npz", allow_pickle=False) as d:
                if set(d.files) != CASES:
                    raise ValueError("Incomplete value ledger")
                for k in sorted(CASES):
                    row = reader.summary("Z" + k[1:], d[k])
                    row["pair"] = k[:2]
                    rows.append(row)
    write_csv(out, rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("traces"))
    p.add_argument("--dest", type=Path, default=Path("work/values"))
    p.add_argument("--measure", type=Path)
    p.add_argument("--rebuild", type=Path)
    p.add_argument("--check", type=Path)
    args = p.parse_args()
    if args.measure:
        measure_admission(args.root, args.measure)
    elif args.rebuild:
        rebuild(args.root, args.rebuild, args.dest / "curve.csv")
    else:
        execute(args.root, args.dest, check=args.check)
        rebuild(args.root, args.dest, args.dest / "curve.csv")
