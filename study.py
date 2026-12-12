"""Run Decoder Triage against the frozen timing records, without new clocks."""

import argparse
import csv
from pathlib import Path

import numpy as np

from control_timer import prices
from triage.bounds import envelope, oracle
from triage.calibration import cell_ids, fit
from triage.policy import NAMES, PAIRS, POLICIES, SEED, TICKETS, score_vectors
from triage.replay import (
    DIRECT,
    SCENARIOS,
    allocate,
    direct_bits,
    direct_cost,
    feature_cost,
    prefix,
    schedule,
    selected_bits,
    services,
    standalone,
)


def save_csv(path, rows):
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def key_of(pair, policy="direct", k=0):
    return f"{pair}_{policy}_{k}"


def dispatch(clock, work, prices_ns, views, pair, policy, k, rounds):
    f, s = (work[NAMES[c]] for c in pair)
    feat = feature_cost(work, pair, policy, prices_ns[policy])
    front = prefix(clock, f, feat)
    estimate = (7000 if pair[1] == "M" else 1700) * rounds
    budgets = k * 10000 * rounds
    service = allocate(
        clock,
        front.release,
        s,
        views[policy].reshape(f.shape),
        policy,
        k,
        budgets,
        estimate,
    )
    return front, service


def benchmark(
    record,
    model,
    prices_ns,
    rounds,
    scenario,
    *,
    timer="cpu",
    rep=None,
    pairs=PAIRS,
    tickets=TICKETS,
    policies=POLICIES,
    seed=SEED,
    repeats=3,
):
    """The truth array is intentionally absent from this interface."""
    if "truth" in record:
        raise ValueError("Separate test labels before replay")
    clock = schedule(len(record["row"]), scenario)
    shape = clock.arrival.shape
    work = services(record, timer, rep, repeats)
    ranks = score_vectors(
        record["match"], record["probe"], record["gap"], model[0], seed
    )
    z_ranks = score_vectors(
        record["soft"], record["soft"], record["margin"], model[1], seed
    )
    lazy = record["lazy"].reshape(shape)
    out = {}
    for name in DIRECT:
        cost = direct_cost(work, name, lazy)
        start, end = standalone(clock, cost)
        answer = record[NAMES[name[-1]]].reshape(shape)
        if name.startswith("lazy_"):
            answer = np.where(lazy < 0, answer, lazy)
        out[key_of(name)] = direct_bits(clock, start, end, answer)
    for pair in pairs:
        for policy in policies:
            z = pair[0] == "Z"
            if z and policy == "disagree":
                continue
            # Stack independent episodes for each cap to amortize Python overhead.
            f, s = (record[NAMES[c]].reshape(shape) for c in pair)

            def stacked(a):
                return np.tile(a, (len(tickets), 1))

            many = type(clock)(stacked(clock.arrival), stacked(clock.deadline))
            fw, sw = (work[NAMES[c]] for c in pair)
            feat = feature_cost(work, pair, policy, prices_ns[z][policy])
            front = prefix(clock, fw, feat)
            kvec = np.repeat(np.asarray(tickets, dtype=np.int64), len(fw))
            cost_est = (7000 if pair[1] == "M" else 1700) * rounds
            pct = (z_ranks if z else ranks)[policy].reshape(shape)
            service = allocate(
                many,
                stacked(front.release),
                stacked(sw),
                stacked(pct),
                policy,
                kvec,
                kvec * 10000 * rounds,
                cost_est,
            )
            for j, k in enumerate(tickets):
                sl = slice(j * len(fw), (j + 1) * len(fw))
                chosen = type(service)(
                    **{name: arr[sl] for name, arr in vars(service).items()}
                )
                out[key_of(pair, policy, k)] = selected_bits(f, s, clock, front, chosen)
    return out


def bounds(record, truth, hist, prices_ns, group, scenario, repeats=3):
    """Evaluate hindsight separately. None of this output feeds benchmark()."""
    clock = schedule(len(truth), scenario)
    rounds = int(group[1:])
    shape = clock.arrival.shape
    work = services(record, repeats=repeats)
    y = truth.reshape(shape)
    cells = [cell_ids(record, z).reshape(shape) for z in (False, True)]
    results = []
    for pair in PAIRS:
        f, s = (record[NAMES[c]].reshape(shape) for c in pair)
        fw, sw = (work[NAMES[c]] for c in pair)
        helpful = (f != y) & (s == y)
        z = pair[0] == "Z"
        for label in ["free", "priced"]:
            extra = (
                np.zeros_like(fw)
                if label == "free"
                else feature_cost(work, pair, "gain", prices_ns[z]["gain"])
            )
            front = prefix(clock, fw, extra)
            cap = oracle(
                front.release, clock.deadline, sw, helpful, TICKETS, 10000 * rounds
            )
            baseline = (f != y) | (front.fast_end > clock.deadline)
            # Transport estimates were fitted on FM and ZM only. Never apply their
            # interpretation to another pair or a different operation.
            if pair in ("FM", "ZM") and label == "priced":
                env = envelope(
                    cells[z], front.release, clock.deadline, TICKETS, hist[z]
                )
            else:
                env = {}
            for j, k in enumerate(TICKETS):
                row = dict(
                    group=group,
                    scenario=scenario,
                    pair=pair,
                    prefix=label,
                    tickets=k,
                    budget_us=k * 10 * rounds,
                    n=len(truth),
                    prefix_errors=int(baseline.sum()),
                    all_repairs=int(helpful.sum()),
                    count_only=int(np.minimum(k, helpful.sum(axis=1)).sum()),
                    oracle=int(cap[:, j].sum()),
                    min_errors=int(baseline.sum() - cap[:, j].sum()),
                )
                for name in (
                    "hard_plugin",
                    "gain_plugin",
                    "repair_upper",
                    "signed_upper",
                    "signed_shift_1pp",
                ):
                    row[name] = round(float(env[name][:, j].sum()), 5) if env else ""
                results.append(row)
    return results


def load_record(path):
    with np.load(path, allow_pickle=False) as data:
        raw = dict(data)
    with np.load(path.with_name(path.stem + "_soft.npz"), allow_pickle=False) as z:
        np.testing.assert_array_equal(raw["row"], z["row"])
        np.testing.assert_array_equal(raw["probe"], z["soft"])
        raw.update(dict(z))
    truth = raw.pop("truth")
    if len(truth) != 50000 or np.any(truth > 1):
        raise ValueError("Missing rows or invalid truth")
    np.testing.assert_array_equal(raw["row"], np.arange(50000))
    return raw, truth


def settings(directory, timer="cpu"):
    model, hist = zip(fit(directory), fit(directory, True))
    controls = [
        prices(directory / f, timer) for f in ("control.npz", "control_soft.npz")
    ]
    return model, hist, controls


def run(directory, dest, groups=("r13", "r30"), check=None):
    model, hist, controls = settings(directory)
    rows = []
    dest.mkdir(parents=True, exist_ok=True)
    for group in groups:
        record, truth = load_record(directory / (group + ".npz"))
        for scenario in SCENARIOS:
            data = benchmark(record, model, controls, int(group[1:]), scenario)
            path = group + "_" + scenario + ".npz"
            if check is not None:
                with np.load(check / path, allow_pickle=False) as known:
                    if set(known) != set(data):
                        raise ValueError(f"Ledger keys changed in {path}")
                    for k in data:
                        np.testing.assert_array_equal(known[k], data[k], err_msg=k)
            np.savez_compressed(dest / path, **data)
            rows += bounds(record, truth, hist, controls, group, scenario)
            print(group, scenario, len(data), "policies and budgets", flush=True)
    save_csv(dest / "bounds.csv", rows)
    if (
        check is not None
        and (dest / "bounds.csv").read_bytes() != (check / "bounds.csv").read_bytes()
    ):
        raise ValueError("Bound changed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--traces", type=Path, default=Path("traces"))
    parser.add_argument("--dest", type=Path, default=Path("work/recomputed"))
    parser.add_argument("--check", type=Path)
    args = parser.parse_args()
    run(args.traces, args.dest, check=args.check)
