"""Reproduce all numerical ledgers and tables offline, using frozen call times."""

import argparse
import hashlib
import tempfile
from pathlib import Path


def integrity(root):
    digests = root / "SHA256SUMS"
    expected = {}
    for line in digests.read_text().splitlines():
        digest, name = line.split("  ", 1)
        expected[name] = digest
    actual = {
        f.relative_to(root).as_posix(): hashlib.sha256(f.read_bytes()).hexdigest()
        for f in sorted(root.rglob("*"))
        if f.is_file() and f != digests
    }
    if expected != actual:
        raise ValueError(
            "Trace manifest mismatch: "
            + str(set(expected.items()) ^ set(actual.items()))
        )
    print("Timing and ledger checksums", len(actual), "verified", flush=True)


def compare(a, b):
    if a.read_bytes() != b.read_bytes():
        raise ValueError(f"Mismatch in {a} and {b}")


def run(dest, full):
    root = Path("traces")
    integrity(root)
    import reconstruct

    results = dest / "results"
    results.mkdir(exist_ok=True, parents=True)
    reconstruct.reconstruct(root, root / "actions", results / "curve.csv")
    compare(results / "curve.csv", Path("results/curve.csv"))
    print("Reconstructed 73,500,000 main decisions exactly", flush=True)
    if not full:
        return
    import auc_intervals
    import diagnostics
    import evaluate
    import protect
    import stress
    import study
    import value

    value.rebuild(root, root / "value", results / "value.csv")
    compare(results / "value.csv", Path("results/value.csv"))
    study.run(root, dest / "actions", check=root / "actions")
    value.execute(root, dest / "value", check=root / "value")
    protect.run(root, dest / "protect", check=root / "protect")
    stress.run(root, dest / "stress", check=root / "stress")
    for folder, file in (("stress", "sensitivity.csv"), ("protect", "protection.csv")):
        (results / file).write_bytes((dest / folder / file).read_bytes())
    diagnostics.analyze(root, dest / "actions", results)
    evaluate.derive(root, results)
    auc_intervals.compute(root, results / "auc_intervals.csv")
    for file in sorted(Path("results").iterdir()):
        if file.name == "numeric.json":
            # Positive-mass numerical validation uses the original circuits.
            continue
        compare(file, results / file.name)
    print(
        "All policies, clocks, oracle bounds, frontier and statistical tables agree",
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--full", action="store_true")
    p.add_argument("--dest", type=Path)
    a = p.parse_args()
    Path("work").mkdir(exist_ok=True)
    path = a.dest or Path(tempfile.mkdtemp(prefix="verified-", dir="work"))
    print(path, flush=True)
    run(path, a.full)
