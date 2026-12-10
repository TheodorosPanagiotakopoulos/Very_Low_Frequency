#!/bin/sh
# Reproduces every number and figure.  About 45 minutes on two CPU cores.
set -e
mkdir -p results figures
python3 validate_solver.py                      # checks of the wave solver
python3 compare_with_lwpc.py                    # solver against the stored LWPC outputs
python3 make_dataset.py 32768 4096              # training and test data from the solver
python3 surrogate.py --act sin --width 128 --epochs 600 --lbfgs 400 --tag feat128
python3 eval_surrogate.py feat128               # accuracy and speed of the neural copy
python3 make_truth.py                           # synthetic observations (fine grid)
python3 experiments.py main feat128 1000 100    # inversions, exact model
python3 experiments.py stress feat128           # inversions, wrong model
python3 analyze.py                              # tables -> results/summary.json
python3 oracle_check.py feat128 8               # posterior against the full solver
python3 flare.py feat128 10                     # flare tracking
python3 figures.py                              # all figures
python3 paper_figures.py                        # the eleven figures of the paper
python3 make_report.py                          # results/RESULTS.md
python3 check_against_reference.py               # compare with reference/
