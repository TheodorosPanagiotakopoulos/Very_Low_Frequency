"""Check that the default day model of LWPC (LWPM) gives no change through the day on a path,
at the first, the reference and the last scored time of each transmitter of a data set.

Usage:  python3 check_default.py TAG [TAG ...]
Writes recorded_signals/out/default_check.json
"""
import paths  # folders of this repository
import json
import sys

import numpy as np

sys.path.insert(0, paths.CODE)
import lwpc_real as LR
import rd_multi as RM


def main():
    out = {}
    for tag in sys.argv[1:]:
        S = RM.load_series(tag)
        for tx in ("NAA", "NML", "NPM"):
            d = S[tx]
            g = np.where(d["good"].astype(bool) & (d["chi_max"] <= 78.0))[0]
            pick = sorted({int(g[0]), int(g[len(g) // 4]), int(d["iref"]), int(g[3 * len(g) // 4]), int(g[-1])})
            jobs = RM.lwpc_jobs(tag, tx, None, "sign", tx.lower() + "z", d["t"][pick])
            res = LR.run_many(jobs, workers=2)
            a = np.array([x.get("amp_db", np.nan) for x in res]); p = np.array([x.get("phase_deg", np.nan) for x in res])
            out["%s_%s" % (tag, tx)] = {"times_ut": [float(x) for x in d["t"][pick]], "chi_max": [float(x) for x in d["chi_max"][pick]],
                                        "amp_db": [float(x) for x in a], "phase_deg": [float(x) for x in p],
                                        "amp_spread_db": float(np.nanmax(a) - np.nanmin(a)), "phase_spread_deg": float(np.nanmax(p) - np.nanmin(p)),
                                        "failed": int(np.isnan(a).sum())}
            print("%s %s: default model at %s UT -> amplitude spread %.3f dB, phase spread %.3f deg, failed %d" % (
                tag, tx, ", ".join("%.2f" % x for x in d["t"][pick]), out["%s_%s" % (tag, tx)]["amp_spread_db"],
                out["%s_%s" % (tag, tx)]["phase_spread_deg"], out["%s_%s" % (tag, tx)]["failed"]), flush=True)
    json.dump(out, open(RM.RD + "default_check.json", "w"), indent=1)


if __name__ == "__main__":
    main()
