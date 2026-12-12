"""Independent ledger reader. No scheduler, fitted model, simulator or QEC library."""

import argparse
import csv
from pathlib import Path

import numpy as np

SIZE = 200
SCENARIOS = {
    "loose": (2000000, 1, 10000000),
    "steady": (75000, 1, 450000),
    "burst": (600000, 8, 450000),
}
STAGES = {"F": "match", "P": "probe", "C": "correlated", "M": "marginal", "Z": "soft"}
DIRECT = ["F", "M", "C", "P", "Z", "lazy_C", "lazy_M"]
GATES = ["random", "switch", "disagree", "risk", "gain", "queue"]
PAIRS = ["FM", "PM", "FC", "PC"]
BUDGETS = [1, 5, 10, 20, 50, 100, 200]
CASES = (
    {f"{d}_direct_0" for d in DIRECT}
    | {f"{a}_{g}_{k}" for a in PAIRS for g in GATES for k in BUDGETS}
    | {
        f"{a}_{g}_{k}"
        for a in ("ZM", "ZC")
        for g in GATES
        if g != "disagree"
        for k in BUDGETS
    }
)


def require(ok, msg):
    if not np.all(ok):
        raise ValueError(msg)


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def load_control(path, clock="cpu"):
    with np.load(path, allow_pickle=False) as x:
        p = {
            g: int(np.quantile(x[g][:, int(clock == "wall")], 0.95, method="higher"))
            for g in GATES
        }
    price = max(p["risk"], p["gain"], p["queue"])
    p.update(risk=price, gain=price, queue=price)
    return p


def sources(root, group, clock="cpu", rep=None):
    with np.load(root / f"{group}.npz", allow_pickle=False) as r:
        x = dict(r)
    with np.load(root / f"{group}_soft.npz", allow_pickle=False) as soft_data:
        require(soft_data["row"] == x["row"], "soft order")
        require(soft_data["soft"] == x["probe"], "soft answer mismatch")
        x.update(dict(soft_data))
        n = len(x["row"])
        require(n == 50000, "run size")
        require(x["row"] == np.arange(n), "row identity")
        labels = x["truth"].reshape(-1, SIZE)
        require(labels <= 1, "truth")
        answers, durations = {}, {}
        for name, k in {**STAGES, "lazy": "lazy", "gap": "gap"}.items():
            if k != "gap":
                answers[name] = x[k].reshape(-1, SIZE)
                require(
                    np.isin(answers[name], [-1, 0, 1] if k == "lazy" else [0, 1]), k
                )
            times = x[k + "_" + clock]
            require(times.shape == (3, n) and np.min(times) > 0, "service times")
            durations[name] = (
                np.sort(times, axis=0)[1] if rep is None else times[rep]
            ).reshape(-1, SIZE)
    prices = [
        load_control(root / file, clock) for file in ("control.npz", "control_soft.npz")
    ]
    return labels, answers, durations, prices


class Reader:
    def __init__(self, sources_, group, scenario):
        self.y, self.bits, self.cost, self.price = sources_
        self.group, self.scenario = group, scenario
        self.r = int(group[1:])
        self.shape = self.y.shape
        period, burst, due = SCENARIOS[scenario]
        self.arr = np.broadcast_to(np.arange(SIZE) // burst * period, self.shape)
        self.d = self.arr + due
        self.pre = {}

    def front(self, fast, gate):
        """Independent scalar-time recurrence, shared only across budget levels."""
        if (fast, gate) not in self.pre:
            work = self.cost[fast]
            extra = np.full_like(work, self.price[fast == "Z"][gate])
            if gate != "random" and fast != "Z":
                if fast == "P":
                    extra += self.cost["F"]
                elif gate != "switch":
                    extra += self.cost["P"]
                if gate != "disagree":
                    extra += self.cost["gap"]
            f = np.empty_like(work)
            start = np.empty_like(f)
            free = np.zeros(len(f), dtype=np.int64)
            for i in range(SIZE):
                start[:, i] = np.maximum(self.arr[:, i], free)
                f[:, i] = start[:, i] + work[:, i]
                free = f[:, i] + extra[:, i]
            self.pre[fast, gate] = start, work, extra, f, f + extra
        return self.pre[fast, gate]

    def direct(self, decoder):
        raw = self.bits[decoder[-1]]
        work = self.cost[decoder[-1]]
        if decoder.startswith("lazy"):
            fail = self.bits["lazy"] == -1
            work = self.cost["lazy"] + work * fail
            raw = np.where(fail, raw, self.bits["lazy"])
        two = np.zeros((2, len(work)), dtype=np.int64)
        start = np.empty_like(work)
        column = np.arange(len(work))
        for i in range(SIZE):
            next_slot = np.argmin(two, axis=0)
            start[:, i] = np.maximum(two[next_slot, column], self.arr[:, i])
            two[next_slot, column] = start[:, i] + work[:, i]
        return raw, work, start

    def unpack(self, key, flags):
        pair, gate, kstr = key.rsplit("_", 2)
        k = int(kstr)
        require(flags.shape == (self.y.size,) and flags.dtype == np.uint8, "bad ledger")
        a = flags.reshape(self.shape)
        ask, use, miss, bit, late, cut, wait, prelate = [
            (a & (1 << j)) != 0 for j in range(8)
        ]
        if gate == "direct":
            require(~(ask | use | late | cut), "impossible standalone request")
            primary, work, start = self.direct(pair)
            feature = extra = slow_start = slow_end = np.zeros_like(work)
            finish = release = start + work
            reply = np.minimum(finish, self.d)
            expected = np.where(miss, 0, primary)
            require(wait == (start > self.arr), "direct wait flag")
        else:
            f, s = pair
            primary = self.bits[f]
            start, work, feature, finish, release = self.front(f, gate)
            require(ask.sum(axis=1) <= k, "ticket cap")
            require(~ask | (release < self.d), "expired admission")
            requests = ask * self.cost[s]
            # Prefix-sum truncation of completed work, independent of routing.
            ledger = np.minimum(k * 10000 * self.r, np.cumsum(requests, axis=1))
            prior = np.zeros_like(ledger)
            prior[:, 1:] = ledger[:, :-1]
            extra = ledger - prior
            base = np.maximum.accumulate(np.where(ask, release - prior, 0), axis=1)
            slow_start = np.where(ask, base + prior, 0)
            slow_end = slow_start + extra
            # An exhausted balance is visible only when earlier work has ended.
            # For a zero-credit request the previous finish MUST exceed release.
            require(
                ~ask | (prior < k * 10000 * self.r) | (slow_start > release),
                "request after observable exhaustion",
            )
            expected = np.where(miss, 0, np.where(use, self.bits[s], primary))
            require(wait == (slow_start > release), "worker wait")
            require(cut == (requests > extra), "interruption")
            require(late == (ask & (slow_end > self.d)), "late work")
            require(use == (ask & ~late & ~cut), "selection")
            reply = np.minimum(self.d, np.where(ask, slow_end, release))
        require(prelate == (release > self.d), "release flag")
        require(miss == (finish > self.d), "miss flag")
        require(bit == expected, "answer or lost fallback")
        returned_wrong = bit != self.y
        loss = returned_wrong | miss
        repairs = use & (primary != self.y) & ~returned_wrong
        harms = use & (primary == self.y) & returned_wrong
        baseline = (primary != self.y) | miss
        require(
            loss.astype(int) == baseline.astype(int) + harms - repairs, "attribution"
        )
        return {
            "arrival_ns": self.arr,
            "deadline_ns": self.d,
            "front_start_ns": start,
            "primary_ns": work,
            "feature_ns": feature,
            "release_ns": release,
            "requested": ask,
            "slow_start_ns": slow_start,
            "slow_ns": extra,
            "slow_end_ns": slow_end,
            "wait": wait,
            "cut": cut,
            "late": late,
            "use": use,
            "fallback": ask & ~use,
            "primary": primary,
            "answer": bit,
            "truth": self.y,
            "miss": miss,
            "returned_wrong": returned_wrong,
            "loss": loss,
            "repair": repairs,
            "harm": harms,
            "response_ns": reply - self.arr,
            "prefix_late": prelate,
        }

    def summary(self, key, flags):
        pair, gate, kstr = key.rsplit("_", 2)
        d = self.unpack(key, flags)
        n = self.y.size
        wrong = d["returned_wrong"] & ~d["miss"]
        fallback = d["requested"] & ~d["use"]
        totals = {
            s: int(d[s].sum())
            for s in (
                "primary_ns",
                "feature_ns",
                "slow_ns",
                "requested",
                "use",
                "repair",
                "harm",
                "miss",
                "late",
                "cut",
                "wait",
                "prefix_late",
                "returned_wrong",
                "loss",
            )
        }
        total = totals["primary_ns"] + totals["feature_ns"] + totals["slow_ns"]
        return dict(
            group=self.group,
            scenario=self.scenario,
            pair=pair,
            policy=gate,
            tickets=int(kstr),
            n=n,
            mean_us=round(total / (1000 * n), 6),
            error_rate=round(totals["loss"] / n, 8),
            mean_latency_us=round(float(d["response_ns"].mean()) / 1000, 6),
            p99_latency_us=round(float(np.quantile(d["response_ns"], 0.99)) / 1000, 6),
            timely_wrong=int(wrong.sum()),
            fallback=int(fallback.sum()),
            front_wait=int((d["front_start_ns"] > self.arr).sum()),
            **totals,
        )

    def export(self, path, key, flags):
        d = self.unpack(key, flags)
        path.parent.mkdir(exist_ok=True, parents=True)
        with path.open("w", newline="") as f:
            out = csv.writer(f, lineterminator="\n")
            out.writerow(["group", "scenario", "case", "row", "episode", *d])
            for i, row in enumerate(zip(*(v.flat for v in d.values()), strict=True)):
                out.writerow(
                    [self.group, self.scenario, key, i, i // SIZE, *map(int, row)]
                )


def reconstruct(root, actions, dest, groups=("r13", "r30")):
    rows = []
    for group in groups:
        data = sources(root, group)
        for schedule in SCENARIOS:
            reader = Reader(data, group, schedule)
            with np.load(
                actions / f"{group}_{schedule}.npz", allow_pickle=False
            ) as ledger:
                require(
                    set(ledger.files) == CASES and len(ledger.files) == len(CASES),
                    "case coverage",
                )
                for key in sorted(CASES):
                    rows.append(reader.summary(key, ledger[key]))
            print(
                group,
                schedule,
                len(CASES) * reader.y.size,
                "decisions checked",
                flush=True,
            )
    write_csv(dest, rows)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--traces", type=Path, default=Path("traces"))
    parser.add_argument("--actions", type=Path, default=Path("traces/actions"))
    parser.add_argument("--out", type=Path, default=Path("work/curve.csv"))
    parser.add_argument("--check", type=Path, help="Compare after rebuilding")
    parser.add_argument("--expand", nargs=3, metavar=("GROUP", "SCHEDULE", "KEY"))
    args = parser.parse_args()
    if args.expand:
        group, scenario, key = args.expand
        reader = Reader(sources(args.traces, group), group, scenario)
        with np.load(
            args.actions / f"{group}_{scenario}.npz", allow_pickle=False
        ) as bundle:
            reader.export(args.out, key, bundle[key])
    else:
        reconstruct(args.traces, args.actions, args.out)
    if args.check and args.out.read_bytes() != args.check.read_bytes():
        raise ValueError("Reconstruction differs")
