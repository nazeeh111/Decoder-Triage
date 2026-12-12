"""Measure the full cost of the two-layer information bound as a live feature."""

import argparse
import json
from pathlib import Path
from time import perf_counter_ns as wall
from time import thread_time_ns as cpu

import numpy as np

from harness import environment
from triage.decoders import noise_model
from triage.genie import Genie, reference
from triage.inputs import FILES, read
from triage.probe import check_layout


def measure(raw, dest, g):
    c, x, _ = read(raw, g)
    check_layout(c)
    tick = cpu()
    run = Genie(noise_model(c).detector_error_model(decompose_errors=True))
    meta = {
        "setup_cpu_ns": cpu() - tick,
        "environment": environment(),
        "elapsed_ns": [],
    }
    for v in x[:256]:
        run(v)
    out = np.zeros((len(x), 3))
    durations = np.zeros((3, len(x), 2), dtype=np.int64)
    for rep in range(3):
        epoch = wall()
        for i, row in enumerate(x):
            a = wall()
            b = cpu()
            result = run(row)
            thread = cpu() - b
            elapsed = wall() - a
            durations[rep, i] = thread, elapsed
            if rep == 0:
                out[i] = result
            elif tuple(out[i]) != result:
                raise ValueError("Inconsistent repetitions")
        meta["elapsed_ns"].append(wall() - epoch)
        print(g, rep, flush=True)
    bits, margin, upper = out.T
    if (
        not np.all(np.isfinite(out))
        or np.any(upper > (1 - margin) / 2 + 1e-11)
        or durations.min() <= 0
    ):
        raise ValueError("Invalid bound or timer")
    for i in range(0, len(x), 197):
        mass, sign, full = reference(run.table, x[i])
        if mass <= 0 or full < abs(sign) - mass * 1e-11:
            raise ValueError("Invalid contraction")
        np.testing.assert_allclose(
            [sign / mass, (full - abs(sign)) / (2 * mass)],
            [(1 - 2 * bits[i]) * margin[i], upper[i]],
            atol=1e-12,
        )
    dest.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        dest / f"{g}_genie.npz",
        row=np.arange(len(x), dtype=np.int32),
        genie=bits.astype(np.int8),
        z_margin=margin,
        ceiling=upper,
        genie_cpu=durations[:, :, 0],
        genie_wall=durations[:, :, 1],
    )
    (dest / f"{g}_genie.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(
        g,
        "mean model risk, genie bound, mean CPU ns",
        ((1 - margin) / 2).mean(),
        upper.mean(),
        np.median(durations[:, :, 0], axis=0).mean(),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", type=Path, default=Path("work/raw"))
    p.add_argument("--dest", type=Path, default=Path("work/retime"))
    args = p.parse_args()
    for group in FILES:
        measure(args.raw, args.dest, group)
