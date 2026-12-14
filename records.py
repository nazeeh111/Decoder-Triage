"""Expand any published case to one auditable CSV row per decision."""

import argparse
import csv
from pathlib import Path

import numpy as np

from reconstruct import SIZE, Reader, sources


def expand(root, group, schedule, key, dest, variant=None, seed=137027):
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)
    source_rows = np.arange(50_000)
    data = sources(root, group)
    family = "actions"
    reader_cls = Reader
    price_key = key
    file = f"{group}_{schedule}.npz"
    array = key
    if variant is not None:
        if schedule != "steady":
            raise ValueError("Stress variants use steady arrivals")
        from stress import case_inputs

        data, index = case_inputs(root, group, variant, data)
        source_rows = source_rows[index]
        family, file, array = "stress", f"{group}_{variant}.npz", f"{seed}_{key}"
    elif key.startswith(("GM_", "GC_")):
        from value import inputs

        _, data, _ = inputs(root, group)
        family, price_key = "value", "Z" + key[1:]
    elif "_protect_" in key:
        from protect import GuardReader

        reader_cls, family = GuardReader, "protect"
    reader = reader_cls(data, group, schedule)
    with np.load(root / family / file, allow_pickle=False) as archive:
        if array not in archive:
            raise ValueError(f"No {array} in {family}/{file}")
        flags = archive[array]
    # summary also enforces the cost and bypass checks for the protection policy.
    summary = reader.summary(price_key, flags)
    d = reader.unpack(price_key, flags)
    if family == "protect":
        d["bypassed"] = ~reader.do
    clock = "wall" if variant == "wall" else "cpu"
    pair = key.rsplit("_", 2)[0]
    if "_direct_" not in key:
        primary = data[1][pair[-1]]
        d["optional_prediction_ex_post"] = primary
        d["optional_demand_ns_ex_post"] = data[2][pair[-1]]
    dest.parent.mkdir(exist_ok=True, parents=True)
    with dest.open("x", newline="") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(
            [
                "group",
                "source_row",
                "episode",
                "position",
                "schedule",
                "clock",
                "family",
                "case",
                "variant",
                "seed",
                *d,
            ]
        )
        for i, row in enumerate(zip(*(v.flat for v in d.values()), strict=True)):
            out.writerow(
                [
                    group,
                    int(source_rows[i]),
                    i // SIZE,
                    i % SIZE,
                    schedule,
                    clock,
                    family,
                    key,
                    variant or "main",
                    seed if family == "stress" else "",
                    *map(int, row),
                ]
            )
    return {**summary, "pair": pair, "family": family}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("group", choices=["r13", "r30"])
    p.add_argument("schedule", choices=["steady", "loose", "burst"])
    p.add_argument(
        "key", help="Examples: FM_queue_20, C_direct_0, GM_value_20, FM_protect_20"
    )
    p.add_argument("--root", type=Path, default=Path("traces"))
    p.add_argument("--out", type=Path, default=Path("work/decisions.csv"))
    p.add_argument(
        "--variant",
        choices=["wall", "interleaved", "pass0", "pass1", "pass2", "median"],
    )
    p.add_argument("--seed", type=int, default=137027)
    a = p.parse_args()
    try:
        print(expand(a.root, a.group, a.schedule, a.key, a.out, a.variant, a.seed))
    except FileExistsError:
        p.error(f"{a.out} already exists. Choose a new --out file.")
    except (ValueError, OSError, KeyError) as exc:
        p.error(str(exc))
