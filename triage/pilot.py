"""Paired pilot and sensitivity calculations. No holdout reads."""

import argparse
import json
from pathlib import Path
from time import perf_counter_ns, thread_time_ns

import numpy as np
from scipy.stats import binom, binomtest, norm

from .decoders import Marginal, Match, noise_model
from .inputs import read

PILOT = 10_000
TARGET = 0.005


def table(fast, slow, y):
    a = np.asarray(fast) != y
    b = np.asarray(slow) != y
    return dict(
        fast_only=int((~a & b).sum()),
        slow_only=int((a & ~b).sum()),
        both_wrong=int((a & b).sum()),
        both_right=int((~a & ~b).sum()),
    )


def exact_power(n, discordance, target=TARGET, alpha=0.05):
    """Unconditional power of the two-sided exact conditional sign test.

    Integrate over the binomial number of disagreements, omitting at most
    2e-12 probability in the tails. Under the alternative q and delta imply
    P(slow wins | discordant)=(q+delta)/(2q).
    """
    if not 0 < target <= discordance <= 1:
        raise ValueError("Incompatible target and planning discordance")
    q = discordance
    lo, hi = binom.ppf([1e-12, 1 - 1e-12], n, q).astype(int)
    k = np.arange(lo, hi + 1)
    m = binom.ppf(alpha / 2, k, 0.5).astype(int)
    m -= binom.cdf(m, k, 0.5) > alpha / 2
    p = 0.5 + target / (2 * q)
    rejection = binom.cdf(m, k, p) + binom.sf(k - m - 1, k, p)
    return float(binom.pmf(k, n, q) @ rejection)


def sensitivity(counts):
    n = sum(counts.values())
    k = counts["fast_only"] + counts["slow_only"]
    q = k / n
    delta = (counts["slow_only"] - counts["fast_only"]) / n
    z = norm.ppf(0.975) + norm.ppf(0.8)
    return {
        "pilot_size": n,
        "planning_discordance": q,
        "target": TARGET,
        "net_per_shot": delta,
        "iid_mcnemar_two_sided": float(binomtest(counts["slow_only"], k).pvalue)
        if k
        else 1.0,
        "iid_mde_normal": float(z * np.sqrt(q / n)),
        "iid_required_normal": int(np.ceil(q * (z / TARGET) ** 2)),
        "power_by_effective_n": {
            str(size): exact_power(size, q) if q >= TARGET else None
            for size in (2500, 5000, 10000, 25000, 50000, 100000)
        },
    }


def measure(root, output):
    c, x, y = read(root, "r10")
    dem = noise_model(c).detector_error_model(decompose_errors=True)
    decoders = [Match(dem), Marginal(dem), Match(dem, True)]
    names = ["match", "marginal", "correlated"]
    data = {"truth": y[:PILOT]}
    for key in names:
        for field in ("bit", "cpu", "wall"):
            data[f"{key}_{field}"] = np.zeros(PILOT, dtype=np.int64)
    for decoder in decoders:
        for sample in x[:256]:
            decoder(sample)
    for i, row in enumerate(x[:PILOT]):
        for j in range(3):
            k = (i + j) % 3
            name, run = names[k], decoders[k]
            start = perf_counter_ns()
            tick = thread_time_ns()
            pred = run(row)
            cpu = thread_time_ns() - tick
            wall = perf_counter_ns() - start
            data[name + "_bit"][i] = pred if k == 1 else pred[0]
            data[name + "_cpu"][i] = cpu
            data[name + "_wall"][i] = wall
    np.savez_compressed(output, **data)


def summarize(data):
    stats = {}
    for name in ("marginal", "correlated"):
        tbl = table(data["match_bit"], data[name + "_bit"], data["truth"])
        stats[name] = dict(**tbl, **sensitivity(tbl))
        for kind in ("cpu", "wall"):
            a, b = (data[n + "_" + kind] for n in ("match", name))
            stats[name][kind + "_ns"] = dict(
                fast_mean=float(a.mean()),
                extra_mean=float(b.mean()),
                extra_median=float(np.median(b)),
                extra_p95=float(np.quantile(b, 0.95)),
                replacement_difference_mean=float((b - a).mean()),
            )
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=Path("work/raw"))
    parser.add_argument("--file", type=Path, default=Path("traces/pilot.npz"))
    parser.add_argument("--measure", action="store_true")
    args = parser.parse_args()
    if args.measure:
        measure(args.raw, args.file)
    with np.load(args.file, allow_pickle=False) as recorded:
        print(json.dumps(summarize(recorded), indent=2, sort_keys=True))
