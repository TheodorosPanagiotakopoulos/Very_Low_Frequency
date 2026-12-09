"""Compares the results of a run on this machine with the reference results.

Usage:  python check_against_reference.py [results folder] [reference folder]

Every number in the result files is compared.  Timings are left out because
they depend on the machine.  Two numbers count as equal when they agree to five
digits.  Two files get a looser test.  The solver checks are differences between
two calculations and sit close to round-off, so they are compared to three
digits.  The flare file comes from training small networks, which is not
exactly repeatable between processors, so it is compared to two percent.
The comparison with LWPC holds differences between two codes and the results
of least squares fits, and is compared to three digits.
"""
import json
import math
import os
import sys

# file: (relative tolerance, absolute tolerance below which a difference is round-off)
FILES = {"summary.json": (1e-5, 1e-8), "surrogate_eval.json": (1e-5, 1e-8), "oracle_check.json": (1e-5, 1e-8),
         "solver_checks.json": (1e-3, 1e-6), "flare_summary.json": (2e-2, 1e-8),
         "lwpc_comparison.json": (1e-3, 1e-7)}
MACHINE = ("solver_ms", "copy_us", "speedup", "train_time_s")


def walk(a, b, path, tol, out):
    if isinstance(a, dict) and isinstance(b, dict):
        for k in a:
            if k in MACHINE:
                continue
            if k not in b:
                out["structure"].append(path + "/" + str(k) + " is missing")
            else:
                walk(a[k], b[k], path + "/" + str(k), tol, out)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out["structure"].append("%s has %d entries, reference has %d" % (path, len(a), len(b)))
        for i, (x, y) in enumerate(zip(a, b)):
            label = ""
            if isinstance(x, dict):       # name a table row by its text fields
                label = ", ".join(str(v) for v in x.values() if isinstance(v, str))
                label += "".join(", noise %s dB" % x[k] for k in ("noise_db",) if k in x)
            walk(x, y, "%s[%s]" % (path, label or i), tol, out)
    elif isinstance(a, (str, bool)) or a is None or isinstance(b, (str, bool)) or b is None:
        if a != b:
            out["structure"].append("%s: %r, reference %r" % (path, a, b))
    else:
        out["n"] += 1
        a_nan, b_nan = math.isnan(a), math.isnan(b)
        if a_nan or b_nan:
            if a_nan != b_nan:
                out["diff"].append((float("inf"), path, a, b))
            return
        rtol, atol = tol
        d = abs(a - b)
        out["max_rel"] = max(out["max_rel"], d / max(abs(a), abs(b), 1e-300) if d > atol else 0.0)
        if d > atol + rtol * max(abs(a), abs(b)):
            out["diff"].append((d / max(abs(a), abs(b), 1e-300), path, a, b))


def main():
    res = sys.argv[1] if len(sys.argv) > 1 else "results"
    ref = sys.argv[2] if len(sys.argv) > 2 else "reference"
    total = bad = missing = 0
    for name, tol in FILES.items():
        pa, pb = os.path.join(res, name), os.path.join(ref, name)
        if not (os.path.exists(pa) and os.path.exists(pb)):
            print("%-22s not compared (file missing)" % name)
            missing += 1
            continue
        out = dict(n=0, max_rel=0.0, diff=[], structure=[])
        with open(pa, encoding="utf-8") as fa, open(pb, encoding="utf-8") as fb:
            walk(json.load(fa), json.load(fb), "", tol, out)
        total += out["n"]
        bad += len(out["diff"]) + len(out["structure"])
        print("%-22s %5d numbers compared, %d differ (largest relative difference %.1e)"
              % (name, out["n"], len(out["diff"]), out["max_rel"]))
        for line in out["structure"][:10]:
            print("      " + line)
        for rel, path, a, b in sorted(out["diff"], reverse=True)[:25]:
            print("      %s: %.6g here, %.6g in the reference" % (path, a, b))
        if len(out["diff"]) > 25:
            print("      ... and %d more" % (len(out["diff"]) - 25))
    print()
    if bad == 0:
        print("RESULT: all %d numbers agree with the reference." % total)
    else:
        print("RESULT: %d differences in %d numbers. They are listed above." % (bad, total))
    if missing:
        print("        %d of %d files could not be compared." % (missing, len(FILES)))


if __name__ == "__main__":
    main()
