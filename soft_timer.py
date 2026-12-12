"""Measure the native Z-only decoder with joint confidence in full."""

import argparse
import ctypes as ct
import json
from pathlib import Path
from time import perf_counter_ns as wall
from time import thread_time_ns as cpu

import numpy as np

from harness import environment
from triage.decoders import layers, noise_model
from triage.inputs import FILES, read
from triage.probe import check_layout, indices, projected_tables


def normalized_tables(dem):
    signed = projected_tables(dem)
    marginal = []
    for t, faults in enumerate(layers(dem)):
        r = len(signed) - 1
        positions = list(indices(t, r)) + [8 + i for i in indices(t + 1, r)]
        mass = np.zeros(256)
        mass[0] = 1.0
        for mask, _, p in faults:
            projected = sum(
                1 << j for j, index in enumerate(positions) if mask & (1 << index)
            )
            mass = mass * (1 - p) + mass[np.arange(256) ^ projected] * p
        marginal.append(mass.reshape(16, 16).T)
    return np.ascontiguousarray(np.stack((signed, marginal), axis=-1))


class Soft:
    def __init__(self, dem, path="work/soft.so"):
        self.table = normalized_tables(dem)
        self.ptr = self.table.ctypes.data
        self.rounds = len(self.table) - 1
        self.lib = ct.CDLL(str(Path(path).resolve())).posterior
        self.lib.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_int]
        self.lib.restype = ct.c_double

    def __call__(self, row):
        if (
            row.shape != (8 * self.rounds,)
            or row.dtype != np.bool_
            or not row.flags.c_contiguous
        ):
            raise ValueError("Expected one contiguous, unpacked Boolean row")
        v = self.lib(self.ptr, row.ctypes.data, self.rounds)
        return int(v < 0), abs(v)

    def reference(self, row):
        state = np.zeros((16, 2))
        state[0] = 1
        for t, table in enumerate(self.table):
            mask = sum(
                int(row[8 * t - 4 + k]) << j
                for j, k in enumerate(indices(t, self.rounds))
            )
            state = (state[np.arange(16) ^ mask, None, :] * table).sum(axis=0)
        return float(state[0, 0] / state[0, 1])


def time_group(raw, dest, g, repeats=3):
    c, x, _ = read(raw, g)
    check_layout(c)
    tick = cpu()
    model = Soft(noise_model(c).detector_error_model(decompose_errors=True))
    meta = {
        "setup_cpu_ns": cpu() - tick,
        "environment": environment(),
        "elapsed_ns": [],
    }
    bit = np.zeros(len(x), dtype=np.uint8)
    confidence = np.zeros(len(x))
    thread = np.empty((repeats, len(x)), dtype=np.int64)
    elapsed = np.empty_like(thread)
    for sample in x[:256]:
        model(sample)
    for j in range(repeats):
        epoch = wall()
        for i, row in enumerate(x):
            start = wall()
            tick = cpu()
            guess, score = model(row)
            took = cpu() - tick
            took_wall = wall() - start
            thread[j, i], elapsed[j, i] = took, took_wall
            if j and (guess != bit[i] or score != confidence[i]):
                raise ValueError("Unstable native decoder")
            bit[i], confidence[i] = guess, score
        meta["elapsed_ns"].append(wall() - epoch)
        print(g, j, "measured", flush=True)
    for i in range(0, len(x), 197):
        ref = model.reference(x[i])
        np.testing.assert_allclose(
            ref, (1 - 2 * int(bit[i])) * confidence[i], atol=1e-12
        )
    if not np.all(np.isfinite(confidence)) or confidence.max() > 1 + 1e-12:
        raise ValueError("Invalid posterior")
    dest.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(
        dest / f"{g}_soft.npz",
        soft=bit,
        margin=confidence,
        soft_cpu=thread,
        soft_wall=elapsed,
        row=np.arange(len(x), dtype=np.int32),
    )
    (dest / f"{g}_soft.json").write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", type=Path, default=Path("work/raw"))
    p.add_argument("--dest", type=Path, default=Path("work/retime"))
    args = p.parse_args()
    for key in FILES:
        time_group(args.raw, args.dest, key)
