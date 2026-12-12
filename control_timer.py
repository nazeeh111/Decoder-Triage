"""Price scalar admission on development inputs. Record raw control samples."""

import argparse
from pathlib import Path
from time import perf_counter_ns as elapsed
from time import thread_time_ns as cpu

import numpy as np

from triage.calibration import FIT, fit
from triage.policy import POLICIES, Router, Visible


def measure(directory, dest, soft=False):
    model, _ = fit(directory, soft)
    with np.load(directory / "r10.npz", allow_pickle=False) as d:
        views = [
            (float(g), int(f), int(p))
            for g, f, p in zip(
                d["gap"][FIT], d["match"][FIT], d["probe"][FIT], strict=True
            )
        ]
    if soft:
        with np.load(directory / "r10_soft.npz", allow_pickle=False) as d:
            views = [(float(v), 0, 0) for v in d["margin"][FIT]]
    log = {}
    for policy in POLICIES:
        run = Router(policy, model)
        times = np.empty((len(views), 2), dtype=np.int64)
        for i, (g, f, p) in enumerate(views):
            # No uncharged inference. Inputs here match the scalar interface.
            eligible = policy != "random"
            use_probe = policy not in ("switch", "random")
            a, b = (
                (g if eligible and policy != "disagree" else 0.0),
                (p if use_probe else f),
            )
            rem, left = 200 - i % 200, 20 - (i % 200) // 10
            pending, slack = i % 3, (i % 5) * 100000
            start = elapsed()
            tick = cpu()
            run(Visible(a, f != b), left, rem, slack, pending, 91000, False)
            duration = cpu() - tick
            wall = elapsed() - start
            times[i] = duration, wall
        log[policy] = times
    np.savez_compressed(dest, **log)


def prices(path, timer="cpu"):
    """Charge p95 as a fixed reservation, equalized across learned routers."""
    with np.load(path, allow_pickle=False) as d:
        rates = {
            k: int(np.quantile(d[k][:, int(timer == "wall")], 0.95, method="higher"))
            for k in POLICIES
        }
    common = max(rates[k] for k in ("risk", "gain", "queue"))
    return {**rates, "risk": common, "gain": common, "queue": common}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path("traces"))
    parser.add_argument("--dest", type=Path, default=Path("work/control.npz"))
    parser.add_argument("--soft", action="store_true")
    args = parser.parse_args()
    measure(args.directory, args.dest, args.soft)
    print(prices(args.dest))
