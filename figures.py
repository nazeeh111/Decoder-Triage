"""Generate vector figures and tabular excerpts from the reconstructed CSV files."""

import argparse
import csv
import os
from pathlib import Path

os.environ.setdefault("MPL_IGNORE_SYSTEM_FONTS", "1")
import matplotlib as mpl

mpl.use("Agg")
import numpy as np
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, ScalarFormatter


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def choose(rows, **where):
    return [r for r in rows if all(r[k] == str(v) for k, v in where.items())]


def get(rows, **where):
    r = choose(rows, **where)
    if len(r) != 1:
        raise ValueError((where, len(r)))
    return r[0]


def style(ax):
    ax.grid(True, axis="y", color="#DFE3E8", linewidth=0.45)
    ax.set_axisbelow(True)
    ax.tick_params(axis="both", length=0, pad=4)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.spines["bottom"].set_visible(True)
    ax.spines["bottom"].set_color("#A3AAB2")
    ax.spines["bottom"].set_linewidth(0.65)


def coords(data):
    return (
        [float(r["mean_us"]) for r in data],
        [100 * float(r["error_rate"]) for r in data],
    )


def grid(pts, dest, full=False):
    # Main grid only. No post-hoc front-end or model-bound trials in this figure.
    cols = ["loose", "steady", "burst"] if full else ["steady", "burst"]
    fig, axes = plt.subplots(
        2, len(cols), figsize=(8.7, 5.55) if full else (7.25, 4.55), squeeze=False
    )
    fig.subplots_adjust(
        left=0.085 if full else 0.092,
        right=0.979,
        top=0.88 if full else 0.875,
        bottom=0.146,
        hspace=0.43,
        wspace=0.32 if full else 0.23,
    )
    for i, g in enumerate(["r13", "r30"]):
        for j, s in enumerate(cols):
            ax = axes[i, j]
            style(ax)
            data = choose(pts, group=g, scenario=s)
            ax.set_xscale("log", base=2)
            low, high = (3.75, 182.0) if i == 0 else (6.2, 418.0)
            maximum = max(float(r["mean_us"]) for r in data)
            ax.set_xlim(low, max(high, 1.08 * maximum))
            ax.set_xticks(
                ([5, 10, 20, 40, 80, 160] if i == 0 else [10, 20, 40, 80, 160, 320])
            )
            ax.xaxis.set_major_formatter(ScalarFormatter())
            ax.yaxis.set_major_locator(MaxNLocator(5))
            if not full:
                ax.set_ylim((9.78, 12.52) if i == 0 else (23.72, 25.68))
            x, y = coords(data)
            ax.scatter(
                x,
                y,
                s=9,
                alpha=0.68,
                c="#A5B0BE",
                edgecolors="none",
                zorder=2,
                clip_on=True,
            )
            e = []
            cur = 101
            for row in sorted(
                data, key=lambda r: (float(r["mean_us"]), float(r["error_rate"]))
            ):
                value = 100 * float(row["error_rate"])
                if value < cur:
                    cur = value
                    e.append(row)
            x, y = coords(e)
            ax.step(
                x + [ax.get_xlim()[1]],
                y + [y[-1]],
                where="post",
                color="#242E41",
                lw=1.0,
                zorder=3,
            )
            for pair, c, shape in [("ZM", "#007A70", "o"), ("ZC", "#245DA8", "s")]:
                d = choose(data, pair=pair, policy="queue")
                ax.scatter(
                    *coords(d),
                    s=22,
                    c=c,
                    marker=shape,
                    edgecolors="white",
                    linewidths=0.5,
                    zorder=4,
                )
            d = choose(data, policy="direct")
            ax.scatter(
                *coords(d), s=29, c="#B8461F", marker="x", linewidths=1.35, zorder=5
            )
            ax.set_title(
                f"{g[1:]} rounds, {s} arrivals",
                loc="left",
                pad=5,
                fontsize=9,
                fontweight="bold",
            )
            if j == 0:
                ax.set_ylabel("Errors and misses (%)", fontsize=8)
    key = [
        Line2D([], [], ls="", marker="o", ms=4, color="#A5B0BE", label="Other cases"),
        Line2D([], [], ls="", marker="x", color="#B8461F", label="Direct"),
        Line2D([], [], ls="", marker="o", ms=5, color="#007A70", label="ZM queue"),
        Line2D([], [], ls="", marker="s", ms=5, color="#245DA8", label="ZC queue"),
        Line2D([], [], color="#242E41", lw=1, label="Best at or below cost"),
    ]
    fig.legend(
        handles=key,
        loc="upper center",
        bbox_to_anchor=(0.52, 1.0),
        frameon=False,
        ncol=5,
        handletextpad=0.45,
        columnspacing=1.45,
        fontsize=8,
    )
    fig.text(
        0.53,
        0.03,
        "Mean thread CPU demand per record (µs, logarithmic scale)",
        ha="center",
        fontsize=8.5,
    )
    fig.savefig(
        dest.with_suffix(".pdf"),
        metadata={"CreationDate": None, "Creator": "Matplotlib"},
    )
    fig.savefig(dest.with_suffix(".png"), dpi=210)
    plt.close(fig)


def signed(results, dest):
    cells = read(results / "cells.csv")
    fig, axes = plt.subplots(1, 2, figsize=(7.25, 2.64), sharey=True)
    fig.subplots_adjust(left=0.083, right=0.98, bottom=0.23, top=0.75, wspace=0.12)
    for ax, g in zip(axes, ["r13", "r30"]):
        data = choose(cells, group=g, pair="FM")
        style(ax)
        count = np.array([int(r["n"]) for r in data])
        w, h, b = [
            np.array([int(r[k]) for r in data]) * 100 / np.maximum(1, count)
            for k in ("repair", "harm", "both")
        ]
        index = np.arange(len(data))
        ax.axhline(0, color="#748093", lw=0.7)
        ax.bar(index, w, color="#007A70", width=0.69, label="Repair")
        ax.bar(index, -h, color="#C65B37", width=0.69, label="Reversal")
        ax.scatter(
            index,
            w + b,
            color="#26344F",
            s=17,
            marker="D",
            label="Primary error",
            zorder=5,
        )
        ax.scatter(
            index,
            w - h,
            s=23,
            facecolor="white",
            edgecolors="#20282F",
            linewidths=0.9,
            label="Net",
            zorder=5,
        )
        ax.set_xticks(index, ["A1", "A2", "A3", "A4", "A5", "A6", "A7", "D1", "D2"])
        ax.axvline(6.5, ls="--", color="#8A919D", lw=0.6)
        ax.set_title(g[1:] + " rounds", loc="left", fontsize=9, fontweight="bold")
        ax.set_ylim(-42, 76)
    axes[0].set_ylabel("Share of cell (%)", fontsize=8.5)
    fig.text(
        0.53,
        0.045,
        "Agreement (A) and disagreement (D) cells by increasing gap",
        ha="center",
        fontsize=8.5,
    )
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        ncol=4,
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.51, 1.01),
        fontsize=8,
    )
    fig.savefig(dest.with_suffix(".pdf"), metadata={"CreationDate": None})
    plt.close(fig)


def fragment(path, rows):
    path.write_text(
        "".join(" & ".join(map(str, row)) + " " + chr(92) * 2 + "\n" for row in rows)
    )


def main(results, paper, output):
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8,
            "axes.labelcolor": "#253141",
            "xtick.color": "#323E4D",
            "ytick.color": "#323E4D",
            "pdf.fonttype": 42,
            "axes.titlecolor": "#182639",
            "axes.unicode_minus": False,
        }
    )
    figs = paper / "figures"
    tabs = paper / "tables"
    for path in (figs, tabs, output):
        path.mkdir(exist_ok=True, parents=True)
    pts = read(results / "curve.csv")
    grid(pts, figs / "curve")
    grid(pts, output / "full-range", True)
    (figs / "full-range.pdf").write_bytes((output / "full-range.pdf").read_bytes())
    signed(results, figs / "cells")
    timing = read(results / "timing.csv")
    items = []
    for name, desc in [
        ("match", "Matching F"),
        ("correlated", "Correlated C"),
        ("marginal", "Marginal M"),
        ("probe", "Projected P"),
        ("soft", "Soft Z"),
        ("gap", "Extra gap call"),
        ("lazy", "Lazy stage"),
    ]:
        items.append(
            [desc]
            + [
                f"{float(get(timing, group=g, stage=name)[k]) / 1000:.1f}"
                for g in ("r13", "r30")
                for k in ("cpu_mean_ns", "cpu_p95_ns", "wall_mean_ns")
            ]
        )
    fragment(tabs / "times.tex", items)
    items = []
    for pair, policy, name in [
        ("F", "direct", "Matching F"),
        ("M", "direct", "Marginal M"),
        ("C", "direct", "Correlated C"),
        ("Z", "direct", "Soft Z"),
        ("lazy_C", "direct", "Lazy then C"),
        ("lazy_M", "direct", "Lazy then M"),
        ("FM", "random", "FM random"),
        ("FM", "switch", "FM gap"),
        ("FM", "disagree", "FM disagreement"),
        ("FM", "risk", "FM risk"),
        ("FM", "gain", "FM gain"),
        ("FM", "queue", "FM queue"),
        ("ZM", "random", "ZM random"),
        ("ZM", "switch", "ZM margin"),
        ("ZM", "risk", "ZM risk"),
        ("ZM", "gain", "ZM gain"),
        ("ZM", "queue", "ZM queue"),
        ("ZC", "queue", "ZC queue"),
        ("PC", "queue", "PC queue"),
    ]:
        row = [name]
        for g in ("r13", "r30"):
            r = get(
                pts,
                group=g,
                scenario="steady",
                pair=pair,
                policy=policy,
                tickets=0 if policy == "direct" else 20,
            )
            row.extend(
                [
                    f"{float(r['mean_us']):.1f}",
                    r["miss"],
                    f"{float(r['error_rate']) * 100:.3f}",
                ]
            )
        items.append(row)
    fragment(tabs / "points.tex", items)
    curves = read(results / "ranking.csv")
    items = []
    for p in ("FM", "PC", "ZM", "ZC"):
        for rule in ("risk", "gain", "uncertainty"):
            items.append(
                [p, rule]
                + [
                    f"{float(get(curves, group=g, pair=p, score=rule)[k]):.3f}"
                    for g in ("r13", "r30")
                    for k in ("fast_error_auc", "repair_auc", "direction_auc")
                ]
            )
    fragment(tabs / "auc.tex", items)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, default=Path("results"))
    p.add_argument("--paper", type=Path, default=Path("paper"))
    p.add_argument("--out", type=Path, default=Path("output"))
    a = p.parse_args()
    main(a.results, a.paper, a.out)
