"""Runs every step in order. Works on Windows, Mac and Linux:  python run_all.py
Add --keep-network to skip retraining and use the trained network in results/.
At the end the numbers are compared with the reference results in reference/."""
import os, subprocess, sys
import parallel  # one linear algebra thread per process, also for the steps started below

keep = "--keep-network" in sys.argv
steps = [
    ["validate_solver.py"],
    ["compare_with_lwpc.py"],
    ["make_dataset.py", "32768", "4096"],
    None if keep else ["surrogate.py", "--act", "sin", "--width", "128", "--epochs", "600", "--lbfgs", "400", "--tag", "feat128"],
    ["eval_surrogate.py", "feat128"],
    ["make_truth.py"],
    ["experiments.py", "main", "feat128", "1000", "100"],
    ["experiments.py", "stress", "feat128"],
    ["analyze.py"],
    ["oracle_check.py", "feat128", "8"],
    ["flare.py", "feat128", "10"],
    ["figures.py"],
    ["paper_figures.py"],
    ["make_report.py"],
]
os.makedirs("results", exist_ok=True)
os.makedirs("figures", exist_ok=True)
for s in steps:
    if s is None:
        continue
    print("\n=== python", " ".join(s), flush=True)
    subprocess.run([sys.executable] + s, check=True)
print("\nDone. The summary is in results/RESULTS.md.", flush=True)
if os.path.isdir("reference"):
    print("\n=== comparison with the reference results in reference/", flush=True)
    if not keep:
        print("(The network was trained again, so small differences are expected.)", flush=True)
    subprocess.run([sys.executable, "check_against_reference.py"])
