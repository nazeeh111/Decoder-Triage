"""Clock, admission-randomness and paired interleaving sensitivity checks."""

import argparse
import random
from pathlib import Path

import numpy as np

from reconstruct import Reader, sources, write_csv
from study import dispatch, key_of, load_record, settings
from triage.policy import BLOCK, NAMES, SEED, score_vectors
from triage.replay import direct_bits, schedule, selected_bits, standalone

VARIANTS = ("pass0", "pass1", "pass2", "wall", "interleaved", "median")


def draw(n, seed):
    rng = random.Random(seed)
    return np.fromiter((rng.random() for _ in range(n)), dtype=float, count=n)


def case_inputs(root, group, variant, cached):
    if variant == "interleaved":
        y, pred, _, price = cached
        with np.load(
            root / "crosscheck" / f"{group}_rotate.npz", allow_pickle=False
        ) as sample:
            idx = sample["rows"]
            labels = y.ravel()[idx].reshape(-1, BLOCK)
            answers, cost = {}, {}
            for token, stage in NAMES.items():
                seq = sample[stage]
                bits = pred[token].ravel()[idx].reshape(-1, BLOCK)
                np.testing.assert_array_equal(
                    seq[:, :, 2], np.tile(bits.ravel(), (len(seq), 1))
                )
                answers[token] = bits
                cost[token] = np.sort(seq[:, :, 0], axis=0)[1].reshape(-1, BLOCK)
        return (labels, answers, cost, price), idx
    if variant == "median":
        return cached, slice(None)
    rep = int(variant[-1]) if variant.startswith("pass") else None
    kind = "wall" if variant == "wall" else "cpu"
    return sources(root, group, kind, rep), slice(None)


def run(root, dest, groups=("r13", "r30"), check=None):
    dest.mkdir(exist_ok=True, parents=True)
    rows = []
    models = settings(root)[0]
    for group in groups:
        cached = sources(root, group)
        record, _ = load_record(root / f"{group}.npz")
        full = [
            score_vectors(record["match"], record["probe"], record["gap"], models[0]),
            score_vectors(record["soft"], record["soft"], record["margin"], models[1]),
        ]
        for variant in VARIANTS:
            data, idx = case_inputs(root, group, variant, cached)
            y, bits, work, price = data
            ranks = full
            if variant == "interleaved":
                ranks = [
                    None,
                    score_vectors(
                        record["soft"][idx],
                        record["soft"][idx],
                        record["margin"][idx],
                        models[1],
                    ),
                ]
            scenario = "steady"
            reader = Reader(data, group, scenario)
            clock = schedule(y.size, scenario)
            stage_cost = {NAMES.get(token, token): v for token, v in work.items()}
            archive = {}

            def add(key, flags, seed=SEED):
                archive[f"{seed}_{key}"] = flags
                scores = reader.summary(key, flags)
                rows.append(dict(variant=variant, seed=seed, **scores))

            for decoder in ("F", "Z", "M", "C"):
                b, e = standalone(clock, work[decoder])
                add(key_of(decoder), direct_bits(clock, b, e, bits[decoder]))
            pairs = (
                ["ZM", "ZC"] if variant == "interleaved" else ["FM", "PC", "ZM", "ZC"]
            )
            for pair in pairs:
                z = pair[0] == "Z"
                for policy in ("random", "switch", "risk", "gain", "queue"):
                    front, job = dispatch(
                        clock,
                        stage_cost,
                        price[z],
                        ranks[z],
                        pair,
                        policy,
                        20,
                        int(group[1:]),
                    )
                    flags = selected_bits(
                        bits[pair[0]], bits[pair[1]], clock, front, job
                    )
                    add(key_of(pair, policy, 20), flags)
                if variant == "median" and pair in ("FM", "ZM"):
                    for seed in range(SEED + 1, SEED + 32):
                        rank = {"random": draw(y.size, seed)}
                        front, job = dispatch(
                            clock,
                            stage_cost,
                            price[z],
                            rank,
                            pair,
                            "random",
                            20,
                            int(group[1:]),
                        )
                        add(
                            key_of(pair, "random", 20),
                            selected_bits(
                                bits[pair[0]], bits[pair[1]], clock, front, job
                            ),
                            seed,
                        )
            filename = f"{group}_{variant}.npz"
            if check:
                with np.load(check / filename, allow_pickle=False) as known:
                    if set(archive) != set(known.files):
                        raise ValueError("Missing case")
                    for key in archive:
                        np.testing.assert_array_equal(archive[key], known[key])
            np.savez_compressed(dest / filename, **archive)
            print(group, variant, "checked", len(archive), flush=True)
    write_csv(dest / "sensitivity.csv", rows)
    if (
        check
        and (dest / "sensitivity.csv").read_bytes()
        != (check / "sensitivity.csv").read_bytes()
    ):
        raise ValueError("Timing sensitivity changed")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--traces", type=Path, default=Path("traces"))
    p.add_argument("--dest", type=Path, default=Path("work/stress"))
    p.add_argument("--check", type=Path)
    a = p.parse_args()
    run(a.traces, a.dest, check=a.check)
