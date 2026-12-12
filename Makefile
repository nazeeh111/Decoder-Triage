PYTHON ?= python3
CXX ?= c++
export OPENBLAS_NUM_THREADS := 1
export VECLIB_MAXIMUM_THREADS := 1
export OMP_NUM_THREADS := 1
export MPLCONFIGDIR := $(CURDIR)/work/mpl
export MPL_IGNORE_SYSTEM_FONTS := 1

.PHONY: check verify curve native fetch test pilot figures paper measure retime
check: test curve
curve:
	$(PYTHON) verify.py --dest work/rebuilt
verify: test
	$(PYTHON) -u verify.py --full
native: work/project.so work/soft.so work/genie.so
work/%.so: triage/%.cc
	mkdir -p work
	$(CXX) -std=c++17 -O3 -fPIC -shared -o $@ $<
fetch:
	$(PYTHON) -m triage.inputs
test:
	$(PYTHON) -m unittest discover -s tests -v
pilot:
	$(PYTHON) -m triage.pilot
figures:
	$(PYTHON) figures.py
paper:
	$(PYTHON) tools/paper.py --render
measure: native fetch
	$(PYTHON) harness.py
	$(PYTHON) soft_timer.py
	$(PYTHON) bound_timer.py
	$(PYTHON) control_timer.py --directory work/retime --dest work/retime/control.npz
	$(PYTHON) control_timer.py --directory work/retime --soft --dest work/retime/control_soft.npz
	$(PYTHON) value.py --root work/retime --measure work/retime/genie_control.npz
	$(PYTHON) crosscheck.py --dest work/retime/crosscheck
retime: measure
	$(PYTHON) study.py --traces work/retime --dest work/retime/actions
	$(PYTHON) reconstruct.py --traces work/retime --actions work/retime/actions --out work/retime/curve.csv
	$(PYTHON) protect.py --traces work/retime --dest work/retime/protect
	$(PYTHON) stress.py --traces work/retime --dest work/retime/stress
	$(PYTHON) value.py --root work/retime --dest work/retime/value
