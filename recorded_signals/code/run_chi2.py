"""LWPC on a real path into Arecibo with a profile that follows the local solar zenith
angle, for any law stored as JSON ({"am": [chi, h', beta], "pm": [chi, h', beta]}).

Usage:  python3 run_chi2.py TX LAWFILE [LAWFILE ...]
Writes recorded_signals/out/chi2_<TX>_<law name>.npz for each law.
"""
import paths  # folders of this repository
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, paths.CODE)
import geo
import lwpc_real as LR
import run_chi as RC

RD = paths.OUT


def main():
    tx = sys.argv[1]
    S = np.load(RD + "day_series.npz", allow_pickle=True)
    t = S[tx + "__t"]
    lat, lon, f = geo.TX[tx]
    rlat, rlon = geo.AO
    dist, _ = geo.gc_distance_bearing(lat, lon, rlat, rlon)
    rmax = float(np.ceil((dist + 150.0) / 100.0) * 100.0)
    for lf in sys.argv[2:]:
        name = os.path.basename(lf).replace("law_", "").replace(".json", "")
        raw = json.load(open(lf))
        L = {("x", br): RC.branch_fun(raw[br]) for br in ("am", "pm")}
        jobs = []
        for i, tt in enumerate(t):
            hh, mm = int(tt), int(round((tt - int(tt)) * 60.0))
            if mm == 60:
                hh, mm = hh + 1, 0
            jobs.append(("d%s%s%03d" % (tx.lower(), name[-4:], i),
                         dict(f_khz=f, tlat=lat, tlon_w=-lon, rlat=rlat, rlon_w=-rlon, iono=("chi", RC.table("x", tx, tt, L)),
                              power_kw=1.0, lwtime=(2017, 8, 3, hh, mm), rmax=rmax, dinc=rmax, print_swg=0)))
        t0 = time.time()
        res = LR.run_many(jobs, workers=2)
        np.savez(RD + "chi2_%s_%s.npz" % (tx, name), t=t,
                 amp=np.array([x.get("amp_db", np.nan) for x in res]), phase=np.array([x.get("phase_deg", np.nan) for x in res]),
                 ok=np.array([bool(x.get("ok")) and "amp_db" in x for x in res]))
        print("%s %s: %d runs in %.0f s, failed %d" % (tx, name, len(jobs), time.time() - t0,
                                                         int(sum(not (x.get("ok") and "amp_db" in x) for x in res))))


if __name__ == "__main__":
    main()
