# Decoder Triage

**Which surface-code records are worth decoding twice?** A second pass can repair
an error, reverse a correct answer, or keep the next shot waiting. Decoder Triage
prices all three on 150,000 experimental memory shots. Every shot gets a bit.

[Paper](output/pdf/decoder-triage.pdf) · [LaTeX source archive](output/decoder-triage-source.tar.gz) · [Operating points](results/operating.csv) · [Decision format](docs/traces.md) · [Data provenance](DATA.md)

![Error and deadline loss against thread CPU demand at 13 and 30 rounds under steady and burst arrivals](paper/figures/curve.png)

The line shows the best observed main-grid result at or below each mean cost.
The figure zooms in on the lower-error region. [See the full range, including
overload and loose timing](output/full-range.png). The service measurements
come from a shared arm64 Mac. All arrivals and deadlines are artificial.
No live quantum control was tested.

## What the records show

Under steady arrivals every 75 µs and a deadline of 450 µs, these policies
processed the same 50,000 records at each length. A miss counts as one error
even if the default bit happens to match. Times sum the CPU demand across
both slots and divide by the number of arrivals.

| Policy | 13 rounds, µs | Scored errors | 30 rounds, µs | Scored errors |
|---|---:|---:|---:|---:|
| Z-check projection, direct | 4.63 | 11.834% | 7.09 | 25.182% |
| Matching, direct | 18.39 | 11.802% | 43.61 | 25.434% |
| Correlated matching, direct | 22.09 | 11.148% | 58.85 | **24.038%** |
| Full marginal, direct | 112.66 | 12.234% | 281.09 | 98.350% |
| Z then marginal, queue, 20 tickets | 17.66 | 10.872% | 36.43 | 24.688% |
| Matching then marginal, queue, 20 tickets | 66.11 | 13.120% | 121.27 | 93.868% |

* **Difficulty and benefit differ.** Before deadlines on the 13-round run, the
  full marginal repaired 2,376 matching errors and reversed 1,323 correct
  answers. The complementary gap ranked repairs at 0.884 AUC overall, but
  ranked the correct decoder among disagreements at just 0.502. The
  [95% block intervals](results/auc_intervals.csv) were 0.878–0.889 and
  0.481–0.523 respectively.
* **The cost of deciding matters.** The 13-round matching-based queue rule saved
  523 net errors relative to its own prefix and missed 1,342 deadlines. The
  cheaper Z-based queue rule repaired 905, reversed 424 and missed none.
  Its difference from ranking by primary risk or margin was small.
* **Sometimes a single decoder suffices.** At 30 rounds, correlated matching
  had the lowest loss on the steady and burst schedules. With loose deadlines,
  direct full marginalization was within 27 and 1 errors of the best main-grid
  policy at 13 and 30 rounds. The paired intervals included zero.
* **Timing can change the ranking.** The primary replay uses per-shot median
  thread times over three passes. The 13-round Z queue advantage over direct
  correlated matching reversed with elapsed-time medians and in a separate
  interleaving test. See [clock and seed checks](results/sensitivity.csv)
  and [paired timing checks](results/crosscheck.json).

The 20-ticket cap permits up to 20 requests in each 200-shot episode.
Optional service is capped at 2.6 ms for 13 rounds and 6 ms for 30 rounds.
A late secondary answer leaves a timely primary bit intact. If neither
answer is timely, return bit zero and charge one regardless of its value.

The figure and table describe these records and this resource model.
A minimum selected after seeing the grid is not a deployment guarantee.

## Find a policy under a CPU cap

From a checkout, run a lookup with Python alone. The cap is the mean
thread time per arrival. Deadline misses still count as scored errors.

~~~sh
python3 budget.py --rounds 13 --schedule steady --cpu-us 20
python3 budget.py --rounds 13 --schedule steady --cpu-us 20 --main-only --json
~~~

At 20 µs the best observed case is **ZM_gain_20**. Its 50,000 decisions
cost 883,125,752 ns in total, or 17.66251504 µs per arrival. There were
5,433 scored errors and no missed deadlines. The next lower observed
loss is 5,401 for **GM_value_20** at 23.093573 µs. That second case is
exploratory and disappears with `--main-only`.

The lookup compares recorded integer costs to the cap. The six-decimal
times in the CSV are for display. The extra arithmetic digits do not
imply repeatable timing precision. This comparison uses outcomes already
known in the archive. It cannot select a policy prospectively.

## Reconstruct the curve

The main ledger reader only needs Python and NumPy. It checks the trace
manifest, reconstructs FIFO service and answer delivery from all **73,500,000**
main-grid decisions, and compares the resulting CSV byte for byte. The
1,470 cases reuse 100,000 held-out shots. No original downloads or fresh
timings are required.

~~~sh
git clone https://github.com/nazeeh111/Decoder-Triage.git
cd Decoder-Triage
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install numpy==2.5.5
make curve
python records.py r13 steady ZM_gain_20 --out work/r13-steady-ZM_gain_20.csv
~~~

The rebuilt curve is in `work/rebuilt/results/curve.csv`. The second
command expands the example above. Pick a new `--out` path for each export.
The [trace guide](docs/traces.md#look-up-a-recorded-cost) covers the
[observed frontier](results/frontier.csv) and machine-readable comparisons.

## Verify all policies and bounds

~~~sh
python -m pip install -r requirements.txt
make verify
python records.py r30 steady FM_protect_20 --out work/protected.csv
~~~

The full check reruns the causal policies without test truth, compares the
action bytes, re-solves the oracles and rebuilds the statistical tables.
It also checks the 252 model-based and 12 front-end safeguard cases. The
[combined table](results/operating.csv) separates these from the main grid.
The [trace guide](docs/traces.md) describes timing arrays, flag bits, and
exports for alternate passes and seeds.

| Question | Code | Evidence |
|---|---|---|
| How many records would detect a worthwhile effect? | [Paired pilot](triage/pilot.py) | [Power and cost](results/pilot.json) |
| What can the router observe? | [Admission rule](triage/policy.py) | [Cells](results/cells.csv) and [ranking](results/ranking.csv) |
| How is contention charged? | [FIFO replay](triage/replay.py) | [Main curve](results/curve.csv) |
| What could a clairvoyant selector recover? | [Exact dynamic program](triage/bounds.py) | [Free and priced prefixes](traces/actions/bounds.csv) |
| How much can the visible sector tell us? | [Two-layer bound](triage/genie.py) | [Model ceilings](traces/value/bounds.csv) |
| Did the benefit transfer? | [Fixed design](docs/design.md) | [Paired contrasts](results/contrasts.csv) |
| What if diagnostics are skipped under load? | [Safeguard](protect.py) | [Exploratory comparison](results/protection.csv) |

The exact oracle is specific to fixed service lanes and FIFO ordering.
For example, at 13 rounds and 20 tickets, the matching queue policy's
paid prefix left 2,225 repairs possible for a clairvoyant selector.
The signed statistical upper estimate was 930 in expectation. The policy
itself achieved 523 net repairs relative to that prefix.
The training-only envelope needs conditional transport, with an additional
completion assumption for its signed form. The model ceiling assumes a
specific noise law. None supplies a universal hardware bound.

## Run new measurements

Inputs are Google Quantum AI's distance-three Z-memory runs from
[Zenodo 13273331](https://doi.org/10.5281/zenodo.13273331), via a pinned
CC BY 4.0 mirror. The 10-round run supplies a 10,000-shot pilot and
40,000 calibration rows. Complete 13- and 30-round acquisitions are held out.
[Input hashes](triage/inputs.json) cover each circuit, detector file and
logical-flip file. We use a fixed approximate noise model. No published
Google decoder timings or predictions are used.

With a C++17 compiler and the full dependencies installed, the independent
[harness](harness.py) can run without the router. This short smoke check
does not replace any published timing.

~~~sh
make native fetch
python harness.py --group r10 --count 512 --repeats 2 --dest work/smoke
python tools/numeric_checks.py
~~~

Run **make retime** for full measurements and replays in work/retime.
This can take substantial time on a shared host. The clocks will differ.
The original archive is also supported. See [DATA.md](DATA.md).

## Build the manuscript

~~~sh
make figures
make paper
~~~

The paper target assembles a source-only archive, compiles an extracted copy
with Tectonic or pdfLaTeX, and renders the pages with Poppler. The source
uses standard LaTeX, vector figures, and an inline bibliography. Author
metadata is intentionally left unset.
