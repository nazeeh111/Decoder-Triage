"""Compare observed mean thread demand with a decimal cap, using recorded nanoseconds."""

import argparse
import csv
import hashlib
import io
import json
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from pathlib import Path

RESULTS = Path(__file__).resolve().parent / "results"
FAMILIES = {
    "actions": ("curve", 245),
    "value": ("value", 42),
    "protect": ("protection", 2),
}
STAGES = ("primary_ns", "feature_ns", "slow_ns")

# Independent of the working tables. These are the three CSV blobs at
# 78cf6a79b45db0c334c9def86af743e8975a44b4, each reconstructed from the
# corresponding decision ledgers. A rebuild of operating.csv is not a check
# of its own inputs. Accept LF and CRLF checkouts of the same release.
RELEASE_SHA256 = {
    "curve.csv": "a7a989466f5199f02a5df34e05a7124ae8265fb20d1ab6f9af27ca4c4d6b6705",
    "value.csv": "949f67627b3c2f81490f21b7800409c7eb3289a1e707b453a4f8f5a72ba11641",
    "protection.csv": "20d1e203582973eda7e4f8cc4488fa27469653035d5f0884ae5d5426d0a6415d",
}


def point_key(row):
    return f"{row['pair']}_{row['policy']}_{row['tickets']}"


def cost(row):
    """Exact µs per arrival across both slots, including decision work."""
    return Fraction(sum(int(row[k]) for k in STAGES), 1000 * int(row["n"]))


def frontier(points):
    best = None
    for row in sorted(points, key=lambda r: (cost(r), int(r["loss"]), point_key(r))):
        if best is None or int(row["loss"]) < best:
            best = int(row["loss"])
            yield row


def _read(path, group, schedule):
    data = path.read_bytes().replace(b"\r\n", b"\n")
    if (
        path.name in RELEASE_SHA256
        and hashlib.sha256(data).hexdigest() != RELEASE_SHA256[path.name]
    ):
        raise ValueError(
            f"{path.name} differs from the recorded cases, counts or costs. "
            "Use the original tables at 78cf6a7 and verify the decision ledgers."
        )
    with io.StringIO(data.decode("utf-8"), newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        header = reader.fieldnames
        if not header or len(header) != len(set(header)):
            raise ValueError(f"Missing or duplicate columns in {path.name}")
        for row in reader:
            if None in row or None in row.values():
                raise ValueError(f"Incomplete row {reader.line_num} in {path.name}")
            if row["group"] == group and row["scenario"] == schedule:
                yield row


def cohort(rounds, schedule, main_only=False, root=RESULTS):
    """Reconcile the selected schedule with its component ledgers before ranking."""
    group = f"r{rounds}"
    points = []
    for family, (name, count) in FAMILIES.items():
        if main_only and family != "actions":
            continue
        rows = list(_read(root / f"{name}.csv", group, schedule))
        if len(rows) != count or len({point_key(r) for r in rows}) != count:
            raise ValueError(
                f"Expected {count} distinct {family} cases at {group} {schedule}"
            )
        for row in rows:
            row.pop(
                "bypassed", None
            )  # protection-only diagnostic outside the combined table
            n, loss = int(row["n"]), int(row["loss"])
            if (
                n != 50_000
                or min(int(row[k]) for k in STAGES) < 0
                or not 0 <= int(row["miss"]) <= loss <= n
                or loss != int(row["timely_wrong"]) + int(row["miss"])
                or Decimal(row["error_rate"]) != Fraction(loss, n)
                or float(row["mean_us"]) != round(float(cost(row)), 6)
            ):
                raise ValueError(f"Inconsistent accounting for {point_key(row)}")
            points.append(dict(family=family, **row))
    combined = [
        row
        for row in _read(root / "operating.csv", group, schedule)
        if not main_only or row["family"] == "actions"
    ]
    if points != combined:
        raise ValueError("The combined operating table disagrees with its source rows")
    return points


def parse_cap(value):
    if "_" in str(value):
        raise ValueError("Use a decimal CPU cap without separators")
    try:
        cap = Decimal(str(value))
    except InvalidOperation as exc:
        raise ValueError("Expected a decimal CPU cap in microseconds") from exc
    if not cap.is_finite() or cap < 0:
        raise ValueError("Expected a finite nonnegative CPU cap in microseconds")
    return cap


def select(points, cap):
    """Last affordable loss improvement and first strictly better alternative."""
    chosen = None
    for row in frontier(points):
        if cost(row) > cap:
            return chosen, row
        chosen = row
    return chosen, None


def lookup(rounds, schedule, cap, *, main_only=False):
    """Return the original selected CSV record, or None when no point fits."""
    limit = parse_cap(cap)
    return select(cohort(rounds, schedule, main_only), limit)[0]


def describe(row):
    if row is None:
        return None
    # The released denominator is 50,000 shots, so every mean terminates
    # within eight decimal places. Preserve those digits in JSON strings.
    demand = cost(row)
    exact = Decimal(demand.numerator) / demand.denominator
    group, schedule, key = row["group"], row["scenario"], point_key(row)
    return {
        "family": row["family"],
        "key": key,
        "cpu_ns": sum(int(row[k]) for k in STAGES),
        "mean_us_exact": str(exact),
        **{
            k: int(row[k])
            for k in ("n", "loss", "timely_wrong", "miss", "repair", "harm", "fallback")
        },
        "error_rate": row["error_rate"],
        "expand": f"python records.py {group} {schedule} {key} --out work/{group}-{schedule}-{key}.csv",
    }


def report(rounds, schedule, cap, main_only=False):
    limit = parse_cap(cap)
    points = cohort(rounds, schedule, main_only)
    selected, following = select(points, limit)
    return {
        "rounds": rounds,
        "schedule": schedule,
        "cap_us": str(limit),
        "scope": "main grid only" if main_only else "includes exploratory policies",
        "points": len(points),
        "selected": describe(selected),
        "next": describe(following),
        "fewer_scored_errors": int(selected["loss"]) - int(following["loss"])
        if selected and following
        else None,
    }


def render(result):
    title = (
        f"Observed replay · r{result['rounds']} {result['schedule']} · "
        f"{result['points']} points · {result['scope']}"
    )
    print(title)
    print(f"Mean thread CPU cap   {result['cap_us']} µs per arrival")
    choice, other = result["selected"], result["next"]
    if choice:
        print(f"Best observed         {choice['key']} ({choice['family']})")
        print(
            f"Recorded demand       {choice['cpu_ns']:,} ns / {choice['n']:,} = "
            f"{choice['mean_us_exact']} µs per arrival"
        )
        print(
            f"Scored errors         {choice['loss']:,} of {choice['n']:,} "
            f"({100 * Decimal(choice['error_rate']):.3f}%)"
        )
        print(
            f"                      {choice['timely_wrong']:,} timely wrong + "
            f"{choice['miss']:,} deadline misses"
        )
        print(
            f"Repairs / harms       {choice['repair']:,} / {choice['harm']:,} "
            f"· {choice['fallback']:,} fallbacks"
        )
    else:
        print("No measured point meets the CPU cap.")
    if other:
        label = "Next lower loss" if choice else "Lowest demand"
        print(
            f"{label:<22}{other['key']} at {other['mean_us_exact']} µs "
            f"({other['loss']:,} scored errors)"
        )
    else:
        print("No observed point has lower loss in this scope.")
    if choice:
        print("\nInspect these decisions from the repository root")
        print(choice["expand"])
    print("\nRecorded timings and artificial deadlines. No live performance guarantee.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rounds", choices=[13, 30], type=int, required=True)
    p.add_argument("--schedule", choices=["loose", "steady", "burst"], required=True)
    p.add_argument(
        "--cpu-us", required=True, help="maximum mean thread CPU microseconds per shot"
    )
    p.add_argument(
        "--main-only", action="store_true", help="exclude exploratory operating points"
    )
    p.add_argument(
        "--json", action="store_true", help="return exact decimal costs and case keys"
    )
    a = p.parse_args()
    try:
        result = report(a.rounds, a.schedule, a.cpu_us, a.main_only)
    except (OSError, ValueError, KeyError, csv.Error, InvalidOperation) as exc:
        p.error(str(exc))
    if a.json:
        print(json.dumps(result, indent=2))
    else:
        render(result)
    if result["selected"] is None:
        raise SystemExit(1)
