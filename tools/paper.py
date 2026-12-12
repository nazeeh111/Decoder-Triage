"""Build the submitted source archive first. Compile only its extracted contents."""

import argparse
import gzip
import shutil
import subprocess
import tarfile
import tempfile
from pathlib import Path


def bundle(src, dest):
    members = sorted(
        [*src.glob("*.tex"), *src.glob("tables/*.tex"), *src.glob("figures/*.pdf")]
    )
    if not all(
        (src / f).is_file()
        for f in (
            "main.tex",
            "refs.tex",
            "figures/curve.pdf",
            "figures/full-range.pdf",
            "figures/cells.pdf",
            "tables/auc.tex",
            "tables/points.tex",
            "tables/times.tex",
        )
    ):
        raise ValueError("Incomplete paper source")
    dest.parent.mkdir(exist_ok=True, parents=True)
    with (
        dest.open("wb") as raw,
        gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as gz,
    ):
        with tarfile.open(mode="w", fileobj=gz, format=tarfile.USTAR_FORMAT) as tar:
            for path in members:
                if path.is_symlink() or not path.is_file():
                    raise ValueError(path)
                info = tar.gettarinfo(
                    str(path), arcname=path.relative_to(src).as_posix()
                )
                info.uid = info.gid = info.mtime = 0
                info.uname = info.gname = ""
                info.mode = 0o644
                with path.open("rb") as f:
                    tar.addfile(info, f)


def main(output, cached, render):
    output.mkdir(parents=True, exist_ok=True)
    archive = output / "decoder-triage-source.tar.gz"
    pdf = output / "pdf" / "decoder-triage.pdf"
    pdf.parent.mkdir(exist_ok=True)
    bundle(Path("paper"), archive)
    work = Path("work")
    work.mkdir(exist_ok=True)
    stage = Path(tempfile.mkdtemp(dir=work, prefix="latex-")).resolve()
    print(stage, flush=True)
    with tarfile.open(archive) as tar:
        tar.extractall(stage, filter="data")
    if shutil.which("tectonic"):
        cmd = ["tectonic", "--keep-logs", "-k"]
        if cached:
            cmd.append("--only-cached")
        subprocess.run(cmd + ["main.tex"], cwd=stage, check=True)
    else:
        for _ in range(3):
            subprocess.run(
                ["pdflatex", "-halt-on-error", "-interaction=nonstopmode", "main.tex"],
                cwd=stage,
                check=True,
            )
    log = (stage / "main.log").read_text(errors="replace")
    (work / "last-tex.log").write_text(log)
    errors = [
        ln
        for ln in log.splitlines()
        if any(
            x in ln
            for x in ["undefined", "Overfull", "Missing character:", "multiply defined"]
        )
    ]
    if errors:
        print("Inspect TeX log", errors, flush=True)
    shutil.copy2(stage / "main.pdf", pdf)
    if render:
        preview = work / "pdf-preview"
        preview.mkdir(exist_ok=True)
        subprocess.run(
            ["pdftoppm", "-scale-to", "1040", "-png", str(pdf), str(preview / "page")],
            check=True,
        )
        subprocess.run(["pdfinfo", str(pdf)], check=True)
    if errors:
        raise ValueError("Resolve TeX warnings before release")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("output"))
    parser.add_argument("--cached", action="store_true")
    parser.add_argument("--render", action="store_true")
    cmd = parser.parse_args()
    main(cmd.output, cmd.cached, cmd.render)
