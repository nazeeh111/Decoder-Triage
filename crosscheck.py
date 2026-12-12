"""Timing validation on experimental rows, independent of the scheduler.

Part A rotates direct implementations in the same tight loop. Part B runs F
and M separately and with another active process using the same rows. No clock
or performance number from this script is silently substituted into the grid.
"""

import argparse
import json
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter_ns, thread_time_ns

import numpy as np

from harness import environment
from soft_timer import Soft
from triage.decoders import Marginal, Match, noise_model
from triage.inputs import FILES, read
from triage.probe import Probe, check_layout

KEYS = ("match", "marginal", "probe", "soft", "correlated")


def timed(solver, row):
    start = perf_counter_ns()
    tick = thread_time_ns()
    result = solver(row)
    thread = thread_time_ns() - tick
    wall = perf_counter_ns() - start
    return thread, wall, result[0] if isinstance(result, tuple) else result


def rotate(raw, g, rows, passes=3):
    c, x, _ = read(raw, g)
    check_layout(c)
    d = noise_model(c).detector_error_model(decompose_errors=True)
    runs = [Match(d), Marginal(d), Probe(d), Soft(d), Match(d, True)]
    for run in runs:
        for v in x[:100]:
            run(v)
    m = len(runs)
    log = np.empty((m, passes, len(rows), 3), dtype=np.int64)
    for rep in range(passes):
        for i, row in enumerate(x[rows]):
            for step in range(m):
                k = (step + rep + i) % m
                log[k, rep, i] = timed(runs[k], row)
    np.testing.assert_array_equal(log[2, :, :, 2], log[3, :, :, 2])
    return log


def compete(raw, g, rows, key, barrier, directory):
    c, x, _ = read(raw, g)
    dem = noise_model(c).detector_error_model(decompose_errors=True)
    decoder = (Match if key == "match" else Marginal)(dem)
    x = x[rows]
    for row in x[:100]:
        decoder(row)
    data = {"rows": rows}
    # Reverse order for the second solo block. The shorter branch keeps
    # decoding until both timed sections have finished on the paired block.
    for label, who in (
        ("solo1", "match"),
        ("solo1", "marginal"),
        ("duo", "both"),
        ("solo2", "marginal"),
        ("solo2", "match"),
    ):
        barrier.wait(timeout=1200)
        if who in (key, "both"):
            begin = perf_counter_ns()
            data[label] = np.asarray([timed(decoder, row) for row in x], dtype=np.int64)
            data[label + "_span"] = [begin, perf_counter_ns()]
            if who == "both" and key == "match":
                # Predetermined auxiliary work to keep the short decoder busy.
                # Its duration is checked, never treated as a full overlap by fiat.
                for _ in range(24):
                    for row in x:
                        decoder(row)
                data["busy_end"] = perf_counter_ns()
        barrier.wait(timeout=1200)
    np.savez_compressed(directory / f"{g}_{key}.npz", **data)


def run(raw, dest):
    dest.mkdir(exist_ok=True, parents=True)
    rows = np.arange(0, 50000, 25)
    for g in FILES:
        meta = environment()
        times = rotate(raw, g, rows)
        np.savez_compressed(
            dest / f"{g}_rotate.npz", rows=rows, **dict(zip(KEYS, times))
        )
        (dest / f"{g}.json").write_text(json.dumps(meta, indent=2) + "\n")
        print(
            "Interleaved",
            g,
            np.median(times[:, :, :, 0], axis=1).mean(axis=1),
            flush=True,
        )
    ctx = get_context("spawn")
    group = "r13"
    sync = ctx.Barrier(2)
    processes = [
        ctx.Process(target=compete, args=(raw, group, rows[::4], key, sync, dest))
        for key in KEYS[:2]
    ]
    for p in processes:
        p.start()
    for p in processes:
        p.join()
        if p.exitcode:
            raise RuntimeError("Contended timing process failed")
    print("Contended", group, flush=True)


def audit(timing, directory):
    rows = []
    for g in FILES:
        with np.load(directory / f"{g}.npz", allow_pickle=False) as full:
            with np.load(timing / f"{g}_rotate.npz", allow_pickle=False) as data:
                for key in KEYS:
                    rep = data[key]
                    pred = full["probe" if key == "soft" else key][data["rows"]]
                    np.testing.assert_array_equal(
                        rep[:, :, 2], np.tile(pred, (len(rep), 1))
                    )
                    cpu = np.median(rep[:, :, 0], axis=0)
                    wall = np.median(rep[:, :, 1], axis=0)
                    rows.append(
                        dict(
                            group=g,
                            key=key,
                            mode="interleaved",
                            n=len(cpu),
                            cpu_ns=float(cpu.mean()),
                            wall_ns=float(wall.mean()),
                        )
                    )
    with np.load(directory / "r13.npz", allow_pickle=False) as full:
        for key in KEYS[:2]:
            with np.load(timing / f"r13_{key}.npz", allow_pickle=False) as data:
                for label in ("solo1", "duo", "solo2"):
                    cpu, wall, pred = data[label].T
                    np.testing.assert_array_equal(full[key][data["rows"]], pred)
                    rows.append(
                        dict(
                            group="r13",
                            key=key,
                            mode=label,
                            n=len(cpu),
                            cpu_ns=float(cpu.mean()),
                            wall_ns=float(wall.mean()),
                        )
                    )
                if key == "match":
                    a, _ = data["duo_span"]
                    b = data["busy_end"].item()
                else:
                    u, v = data["duo_span"]
    return dict(
        rows=rows, span_overlap_fraction=max(0, int(min(v, b) - max(u, a))) / int(v - u)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", type=Path, default=Path("work/raw"))
    p.add_argument("--dest", type=Path, default=Path("work/crosscheck"))
    p.add_argument("--verify-against", type=Path)
    a = p.parse_args()
    if a.verify_against:
        print(json.dumps(audit(a.dest, a.verify_against), indent=2))
    else:
        run(a.raw, a.dest)
