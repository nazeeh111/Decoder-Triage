# Decoder Triage

When should a second decoder get a shot? This benchmark scores every experimental
record, including reversals of correct answers and missed deadlines. It compares
matching, correlated matching, a projected likelihood decoder and a full logical
marginal on three distance-three Willow runs. All arrival schedules are artificial.

## Pilot

On the first 10,000 shots of the ten-round run, matching alone was correct on
210 disagreements and marginalization alone on 356. The extra pass cost
94.3 microseconds of thread CPU time on average. The remaining 40,000 shots
fit the router. Complete 13- and 30-round runs are held out.

See the [study contract](docs/design.md), [provenance](DATA.md), and
[paired planning calculation](results/pilot.json).

## Local use

Use Python 3.12 with the tested dependencies in requirements.txt. Replay is
independent of new timings. Re-timing also needs a C++17 compiler.

```sh
python -m pip install -r requirements.txt
python -m triage.pilot
python -m unittest discover -s tests -v
make work/project.so
python -m triage.inputs
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 python harness.py
python control_timer.py --directory work/retime --dest work/retime/control.npz
python study.py --traces work/retime --dest work/fresh
python reconstruct.py --traces work/retime --actions work/fresh --out work/fresh.csv
```

The harness runs without the scheduler. The ledger reader runs without the
scheduler, quantum libraries or raw source data. Neither path uses a private service.
