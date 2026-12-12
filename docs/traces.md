# Reading a decision

An ID combines acquisition group, zero-based row, synthetic schedule, decoder
pair, policy and ticket cap. Every case in the main grid has 50,000 positions
in original file order. All additions below are integer nanoseconds until the
summary conversion to microseconds. The interleaved stress test identifies
its 2,000 rows explicitly.

## Measured stages

* The three group names are r10, r13 and r30. Each root run NPZ has row,
  truth, match (F), marginal (M), correlated (C), probe (P), lazy,
  minimum weight and gap. A negative lazy prediction means fallback.
* For each stage the _cpu and _wall suffixes denote arrays shaped
  [3, 50000]. The median along the first dimension supplies the main costs.
  The soft file adds Z and its margin. The genie file adds G, its margin
  and the model upper value. Z, G and P must return identical bits.
  G and Z timings each cover their complete joint operation.
* JSON siblings hold version, platform, setup and clock information.
  pilot.npz is an earlier single-pass record of r10 rows 0 through 9999.
  control.npz and control_soft.npz contain 40,000 [CPU, elapsed] control
  timings for each rule. Use the higher order statistic at the 95th
  percentile. Risk, gain and queue share the largest such price. For G,
  genie_control.npz supplies one common reservation.
* crosscheck measures every 25th shot with direct implementations rotated
  in the same process. Timing rows are thread nanoseconds, wall nanoseconds,
  bit. The two extra r13 files capture synchronized separate-process work.
  Extra matching iterations keep the short branch occupied during the longer
  marginal measurement. Interval overlap does not imply CPU pinning.

## Actions

Files named GROUP_SCHEDULE.npz in actions, value and protect contain one
unsigned byte per input per case. Right-split a key on two underscores for
pair, rule and K. A direct case uses its decoder name and K zero. FM means
primary F followed by optional M. A direct lazy_C or lazy_M job pays for the
lazy call and, on rejection, the indicated decoder. The forecast experiment
labels the block-based Z implementation G. The stress directory additionally
prefixes each key with a random seed.

| Mask | Meaning when set |
|---:|---|
| 1 | Optional work requested |
| 2 | On-time optional prediction used |
| 4 | No timely answer, default zero and unit loss |
| 8 | Actual answer bit is one |
| 16 | Optional work ended late |
| 32 | Allowance interrupted optional work |
| 64 | Optional worker wait, or direct worker wait for a standalone job |
| 128 | Prefix release late, or direct result late |

The first two bits distinguish declined work from an attempted but unused
answer. A cut can also finish late. Front wait follows from arrivals and
prefix costs. No outcome participates in an admission. Raw timings are
normalized into separate files so that rejected calls do not acquire a
charge by virtue of being present in the timing experiment.

## Reconstructing without routing

The canonical score is count(miss OR answer differs from truth) divided by
the entire group size. The count of wrong bits alone uses only the second
predicate. Per episode the cumulative extra service is the smaller of the
allowance and the cumulative requested service. Successive differences
give the exact charged cost. The reader computes FIFO starts by a prefix
maximum of release minus prior service, checks the stored flags, and sums
primary, feature and optional service. A request after *observable*
exhaustion is illegal. A job already queued may be cut before it starts.

The ledger reader checks delivery and accounting. Replaying the original
router separately checks that each request came from the frozen policy.
For example, expand one full decision stream with

~~~sh
python reconstruct.py --expand r13 steady FM_queue_20 --out work/decisions.csv
~~~

Policies random, switch, disagree, risk, gain and queue are defined in the
paper. Only the latter three pay for both diagnostics when F or P is primary.
A joint Z implementation never buys F's gap. In the supplementary value
comparison the Z branch in the reader receives G's timing and its measured
control reservation. The extra front-end test charges two learned controller
reservations on records that acquire features and one on bypassed records.
Interleaved tests use the 2,000 timed rows as ten new 200-record episodes.

## Exporting any case

Use the plain NumPy reader above for main actions. The following export tool
also supports the supplementary ledgers and checks the relevant costs. For
each optional job it appends the recorded secondary prediction and service
demand for offline analysis, including rows where no job ran. These columns
end in _ex_post and are never input to the router.

~~~sh
python records.py r13 steady ZM_queue_20 --out work/zm.csv
python records.py r13 steady GM_value_20 --out work/model.csv
python records.py r30 steady FM_protect_20 --out work/guard.csv
python records.py r30 steady ZM_queue_20 --variant interleaved --out work/interleaved.csv
python records.py r13 steady FM_random_20 --variant median --seed 137028 --out work/seed.csv
~~~

Source row is zero-based within the acquisition. Episode and position refer
to the replay schedule. The wall variant uses elapsed service rather than CPU
demand throughout, including in the worker allowance. The cutoff concerns
only the optional lane.
