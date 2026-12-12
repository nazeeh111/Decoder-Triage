PYTHON ?= python3
CXX ?= c++
.PHONY: fetch test pilot
work/project.so: triage/project.cc
	mkdir -p work
	$(CXX) -std=c++17 -O3 -fPIC -shared -o $@ $<
fetch:
	$(PYTHON) -m triage.inputs
test: work/project.so
	$(PYTHON) -m unittest discover -s tests -v
pilot:
	$(PYTHON) -m triage.pilot
