# Analysis contract

This is an exploratory offline benchmark. The 10-round pilot informed the design.
The contract below was written before scoring the two evaluation runs. It is not
a public preregistration.

* The unit is a complete, single-logical-bit memory experiment. Use all 50,000
  records in each of d3_at_q6_7/Z/r10, r13 and r30 in stored order. IDs are
  group and zero-based row. Use r10 rows 0 through 9999 as pilot (including the
  initial 1,000-shot smoke test) and 10000 through 49999 for fitting. Keep
  r13 and r30 separate throughout. Code distance, patch and basis do not change.
* A worthwhile planning effect is 0.005 fewer errors per shot, or one saved
  shot per 200. Use the pilot discordance for the two-sided 5% paired sign
  test, nominal 80% power and effective sample size sensitivity. Assess
  uncertainty with paired resampling of intact consecutive episodes. Inference
  is conditional on these runs. The records need not be independent.
* Primary pair FM uses plain matching and a logical marginal over all fault
  histories in a fixed approximate detector error model. Also use correlated
  matching C and a small projected marginal P that sees only Z checks.
  Transfer the same routing rule, thresholds, sign and estimates to FC and PC,
  even though agreement can have a different meaning. PM is an additional
  comparison. No held-out outcomes enter any decision. Use the r10 median
  service time scaled by rounds for queue planning (7 microseconds per round
  for M and 1.7 for C). The C service estimate is a timing-only substitution.
* Run 200-shot episodes with empty queues and no borrowing across episodes.
  Compare 1, 5, 10, 20, 50, 100 and 200 possible admissions and K times
  10 microseconds per round in optional CPU service. Fixed artificial arrivals
  use 2,000 microseconds spacing with a 10,000 microsecond deadline, 75 with
  450, and bursts of eight every 600 with 450. The principal comparison is
  20 tickets under steady 75/450 service on r13. r30 checks longer records.
  Costs use per-stage medians over three timing passes, with separate
  single-pass and elapsed-clock stress checks. No outlier deletion.
* Two identical modeled CPU slots. Standalone policies can use both slots
  in earliest-free order. A cascade dedicates one to the prefix and one to
  optional jobs. Jobs are FIFO. Charge full prefix work even when late.
  The simulated CPU allowance can interrupt an optional job on exhaustion.
  It is a scheduling assumption, not a measured preemption capability.
  A late optional answer never replaces a timely primary answer.
  Return bit zero if no answer is timely and charge one full error for
  every such record. Also report literal returned-bit errors.
* Compare clairvoyance with an envelope derived from training-only cell
  counts. Do not claim distribution-free identification from hidden labels.
  Score both reversals and repairs. Report the best direct alternative.

## Lower-cost extension

The development replay exposed substantial prefix delay. Before evaluating held-out
labels we added one alternative front end. Z predicts the same bit as P and
computes its scalar posterior margin in the same native pass. Time this joint
operation in full. The bit and margin become available together. Use pre-set
margin bins with edges .1, .25, .5, .7, .85, .95, .99 and .999. Fit a second
table on the same r10 training rows, for ZM, then freeze it for ZC. Keep all
existing policies, budgets, clocks, evaluands and both holdouts. This extension
is secondary. Time the original front ends independently and check every bit
for P/Z equivalence. No hardware calibration is inferred from the margin.

## Follow-up after the r13 scores

Treat two additional checks as exploratory. A learned policy paying for both
diagnostics delayed many subsequent r13 front ends. For a single safeguard
test at 20 tickets, skip both diagnostics when the first answer already took
over a quarter of its time allowance, counting queueing from arrival. Pay
a full learned-controller reservation on every record for this check, and
the original feature and gate charge when continuing. Keep the trained
scores and slow-worker queue rule fixed. This rule and threshold were
chosen before observing r30 scores and after seeing r13.

The two-layer model bound uses no outcomes for training. Rank by the bound
itself and compare with the posterior uncertainty of the same Z decision.
Both policies pay the complete joint time for all three contractions, and
a common calibrated dispatch reservation. This is a secondary test of the
bound's practical use. It was added during the r13 analysis. The timing and
paired results of these follow-ups are distinguished from the main grid.

## Further evaluation

Both r13 and r30 have now been evaluated. Reproduce the locked decisions on
these runs to check code changes. For an independent test of a router tuned
after seeing their scores, reserve an untouched acquisition before tuning.
