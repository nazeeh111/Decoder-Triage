"""Read three complete Willow experiments. No synthetic or partial fallback."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from urllib.request import Request, urlopen
from zipfile import ZipFile

import numpy as np
import stim

REPO = "yasu-a/Hem3FinetuningDem"
REF = "e0e729af07e27f550cd31372cd8aa3ada43babb0"
PREFIX = "d3_at_q6_7/Z"
ARCHIVE = "google_105Q_surface_code_d3_d5_d7"
FILES = json.loads(Path(__file__).with_name("inputs.json").read_text())
N = 50_000


def verify(data, group, file):
    if sha256(data).hexdigest() != FILES[group][file]:
        raise ValueError(f"Checksum mismatch for {group}/{file}")


def fetch(root, archive=None):
    """Prefer exact verified local bytes. Never extract untrusted ZIP paths."""
    for g, files in FILES.items():
        for f in files:
            target = root / g / f
            if target.exists():
                verify(target.read_bytes(), g, f)
                continue
            if archive is not None:
                member = "circuit_ideal.stim" if f == "circuit.stim" else f
                with ZipFile(archive) as z:
                    data = z.read(f"{ARCHIVE}/{PREFIX}/{g}/{member}")
            else:
                # GitHub's contents API returns exact bytes for this media type,
                # including the 1.5 MB detector file. No personal token needed.
                url = (
                    f"https://api.github.com/repos/{REPO}/contents/"
                    f"data/ler/{PREFIX}/{g}/{f}?ref={REF}"
                )
                request = Request(
                    url,
                    headers={
                        "Accept": "application/vnd.github.raw+json",
                        "User-Agent": "decoder-triage",
                    },
                )
                with urlopen(request, timeout=120) as response:
                    data = response.read(2_000_000)
            verify(data, g, f)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
        read(root, g)
        print(g, "verified")


def read(root, group):
    base = Path(root) / group
    for file in FILES[group]:
        verify((base / file).read_bytes(), group, file)
    circuit = stim.Circuit.from_file(base / "circuit.stim")
    width = 8 * int(group[1:])
    if (circuit.num_detectors, circuit.num_observables) != (width, 1):
        raise ValueError("Unexpected detector or observable dimensions")
    if circuit.detector_error_model().num_errors:
        raise ValueError("Expected ideal circuit")
    x = stim.read_shot_data_file(
        path=base / "detection_events.b8", format="b8", num_detectors=width
    )
    y = np.frombuffer((base / "obs_flips_actual.b8").read_bytes(), dtype=np.uint8)
    if x.shape != (N, width) or y.shape != (N,) or np.any(y > 1):
        raise ValueError("Expected 50,000 aligned records with one bit per outcome")
    packed = np.packbits(x, axis=1, bitorder="little")
    if packed.tobytes() != (base / "detection_events.b8").read_bytes():
        raise ValueError("b8 round-trip failed")
    return circuit, x, y


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="Original Google 105Q ZIP")
    parser.add_argument("--root", type=Path, default=Path("work/raw"))
    args = parser.parse_args()
    fetch(args.root, args.archive)
