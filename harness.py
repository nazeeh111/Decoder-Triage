"""Standalone shot timer. Does not import any scheduler, bound or test metric."""

import argparse
import gc
import json
import os
import platform
from pathlib import Path
from time import get_clock_info
from time import perf_counter_ns as elapsed
from time import thread_time_ns as cpu

import numpy as np
import pymatching
import stim

from triage.decoders import Complement, Lazy, Marginal, Match, noise_model
from triage.inputs import FILES, read
from triage.probe import Probe, check_layout

STAGES = ("match", "correlated", "marginal", "probe", "lazy", "gap")
TIMERS = ("cpu", "wall")


def clocks():
    readings = []
    for _ in range(10000):
        a = elapsed()
        b = cpu()
        readings.append((cpu() - b, elapsed() - a))
    return dict(zip(TIMERS, np.median(readings, axis=0).tolist()))


def environment():
    return {
        "system": platform.system(),
        "release": platform.release(),
        "machine": platform.machine(),
        "logical_cpus": os.cpu_count(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pymatching": pymatching.__version__,
        "stim": stim.__version__,
        "timers": {
            k: get_clock_info(k).__dict__ for k in ("thread_time", "perf_counter")
        },
        "blank_median_ns": clocks(),
        "thread_limits": {
            k: os.getenv(k)
            for k in (
                "OPENBLAS_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS",
                "OMP_NUM_THREADS",
            )
        },
        "load_1_5_15": os.getloadavg() if hasattr(os, "getloadavg") else None,
    }


def make_stages(circuit):
    check_layout(circuit)
    dem = noise_model(circuit).detector_error_model(decompose_errors=True)
    baseline = Match(dem)
    return [
        baseline,
        Match(dem, True),
        Marginal(dem),
        Probe(dem),
        Lazy(baseline.graph),
        Complement(baseline.graph),
    ]


def verify_predictions(circuit, x, result):
    # The slow bit never supplies a feature. Check alternate paths outside clocks.
    plain, corr, full, probe, lazy, gap = make_stages(circuit)
    for key, solver in [("match", plain), ("correlated", corr)]:
        ref = solver.graph.decode_batch(x, enable_correlations=solver.correlated)
        np.testing.assert_array_equal(result[key], ref[:, 0])
    for i in np.linspace(0, len(x) - 1, min(256, len(x)), dtype=int):
        row = x[i]
        pred, weight = plain(row)
        np.testing.assert_allclose(gap.cost(row, pred), weight, rtol=1e-5, atol=3e-5)
        if gap.cost(row, 1 - pred) + 3e-5 < weight:
            raise ValueError("Inconsistent constrained matching")
        if probe.reference(row) != result["probe"][i]:
            raise ValueError("Projection implementation mismatch")
        if full(row) != result["marginal"][i] or lazy(row) != result["lazy"][i]:
            raise ValueError("Decoder mismatch")
    return True


def time_pass(x, solvers, rep):
    """One balanced pass. Warm up, rotate stage order, never batch a timed shot."""
    n = len(x)
    for row in x[:256]:
        match = solvers[0](row)
        for f in solvers[1:-1]:
            f(row)
        solvers[-1](row, match)
    d = {key: np.empty(n, dtype=np.int8) for key in STAGES[:-1]}
    d["gap"] = np.empty(n, dtype=np.float64)
    d["weight"] = np.empty(n, dtype=np.float64)
    times = np.empty((len(STAGES), 2, n), dtype=np.int64)
    # The gap runs immediately after matching, as in deployment.
    gc.disable()
    try:
        for i, row in enumerate(x):
            for step in range(5):
                j = (step + i + 2 * rep) % 5
                run = solvers[j]
                start = elapsed()
                tick = cpu()
                value = run(row)
                duration = cpu() - tick
                wall = elapsed() - start
                times[j, :, i] = duration, wall
                d[STAGES[j]][i] = value[0] if j <= 1 else value
                if j == 0:
                    d["weight"][i] = value[1]
                    run_gap = solvers[-1]
                    start = elapsed()
                    tick = cpu()
                    g = run_gap(row, value)
                    duration = cpu() - tick
                    wall = elapsed() - start
                    times[-1, :, i] = duration, wall
                    d["gap"][i] = g
            if (i + 1) % 10000 == 0:
                print("pass", rep, "rows", i + 1, flush=True)
    finally:
        gc.enable()
    if times.min() <= 0 or not np.isfinite(d["gap"]).all():
        raise ValueError("Timer or decoder failure")
    for j, name in enumerate(STAGES):
        for k, kind in enumerate(TIMERS):
            d[name + "_" + kind] = times[j, k].copy()
    return d


def run_group(group, raw, dest, repeats, count=None):
    c, x, y = read(raw, group)
    if count is not None:
        x, y = x[:count], y[:count]
    dest.mkdir(exist_ok=True, parents=True)
    print(group, len(x), flush=True)
    tick = cpu()
    solvers = make_stages(c)
    metadata = {
        "setup_cpu_ns": cpu() - tick,
        "environment": environment(),
        "passes": [],
    }
    runs = []
    for rep in range(repeats):
        tic = elapsed()
        trial = time_pass(x, solvers, rep)
        metadata["passes"].append(
            {
                "elapsed_ns": elapsed() - tic,
                "load": os.getloadavg() if hasattr(os, "getloadavg") else None,
            }
        )
        if rep == 0:
            verify_predictions(c, x, trial)
        else:
            for key in (*STAGES, "weight"):
                np.testing.assert_array_equal(trial[key], runs[0][key])
        runs.append(trial)
        result = {"truth": y, "row": np.arange(len(x), dtype=np.int32)}
        for key, value in trial.items():
            if key.endswith(("_cpu", "_wall")):
                result[key] = np.stack([r[key] for r in runs])
            else:
                result[key] = value
        # Atomic checkpoint. The replay checks the expected shot and pass counts.
        temp = dest / (group + ".partial.npz")
        np.savez_compressed(temp, **result)
        temp.replace(dest / (group + ".npz"))
        (dest / (group + ".json")).write_text(json.dumps(metadata, indent=2) + "\n")
        print("verified", group, "pass", rep, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=Path("work/raw"))
    parser.add_argument("--dest", type=Path, default=Path("work/retime"))
    parser.add_argument("--group", nargs="+", choices=FILES, default=list(FILES))
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument(
        "--count", type=int, help="Short harness check, not for the paper"
    )
    args = parser.parse_args()
    for group in args.group:
        run_group(group, args.raw, args.dest, args.repeats, args.count)
