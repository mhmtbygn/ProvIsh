#!/bin/bash
# Repeats every study in order.  The steps that take data set numbers can be split over more processes.
set -e
cd "$(dirname "$0")"
python test_completions.py
for step in theory_studies train robustness networks real_claims; do python $step.py; done
for step in repeats priors informed calibration; do
  python $step.py 0 5 & first=$!
  python $step.py 5 10 & second=$!
  wait $first; wait $second
  python $step.py join
done
for step in tuning extensions fidelity literature literature_coverage; do python $step.py; done
