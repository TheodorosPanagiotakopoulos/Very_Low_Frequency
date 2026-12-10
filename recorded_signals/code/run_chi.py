"""LWPC on the real paths into Arecibo with a Wait profile that follows the local solar
zenith angle (control string IONOSPHERE CHI EXPONENTIAL), at every five minute step
of the day series of 3 August 2017.

Two laws of h' and beta against zenith angle are run:
    pub   read from Figure 7 of Thomson, Clilverd and Rodger (2014), NAU to St. John's
    ret   retrieved here from the NAA record at Arecibo (uniform profile inversion)
Each law has a morning and an afternoon branch.  On the paths from the west (NML, NPM)
LWPC gives the zenith angle a sign (negative before local noon), so one table holds
both branches.  On the path from the north (NAA) all points have the same local time,
and the branch is chosen from the time of the run.

Usage:  python3 run_chi.py NAA|NML|NPM [step]
Writes recorded_signals/out/chi_<TX>.npz
"""
import paths  # folders of this repository
import json
import sys
import time

import numpy as np

sys.path.insert(0, paths.CODE)
import geo
import lwpc_real as LR

RD = paths.OUT
NOON_NAA = 16.56


def branch_fun(tab):
    """tab = (chi, h', beta) arrays.  Constant below the first point, straight line beyond the last."""
    c, h, b = [np.asarray(x, float) for x in tab]
    sh = np.clip(np.polyfit(c[-3:], h[-3:], 1)[0], 0.0, 0.30)
    sb = np.clip(np.polyfit(c[-3:], b[-3:], 1)[0], -0.006, 0.0)

    def f(x):
        x = abs(float(x))
        if x <= c[-1]:
            return float(np.interp(x, c, h)), float(np.interp(x, c, b))
        return float(min(h[-1] + sh * (x - c[-1]), 86.0)), float(max(b[-1] + sb * (x - c[-1]), 0.22))
    return f


def laws():
    pub = json.load(open(RD + "law_published_T2014_fig7.json"))
    ret = json.load(open(RD + "law_retrieved_NAA.json"))
    out = {}
    for br in ("am", "pm"):
        p = np.array(pub[br])
        out["pub", br] = branch_fun((p[:, 0], p[:, 1], p[:, 2]))
        out["ret", br] = branch_fun(ret[br])
    return out


def table(law, tx, t_ut, L):
    # LWPC reads at most 181 lines of such a table, so the rows cover -100 to 100 deg in steps of 1.25 deg
    rows = []
    edges = [-180.0] + list(np.arange(-100.0, 100.0 + 1e-9, 1.25))
    for k, c in enumerate(edges):
        cc = (c + 0.625) if k > 0 else -140.0
        if tx == "NAA":
            br = "am" if t_ut < NOON_NAA else "pm"
        else:
            br = "am" if cc < 0 else "pm"
        h, b = L[law, br](cc)
        rows.append((float(c), b, h))
    return rows


def main():
    tx = sys.argv[1]
    step = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    S = np.load(RD + "day_series.npz", allow_pickle=True)
    t = S[tx + "__t"][::step]
    lat, lon, f = geo.TX[tx]
    rlat, rlon = geo.AO
    dist, _ = geo.gc_distance_bearing(lat, lon, rlat, rlon)
    rmax = float(np.ceil((dist + 150.0) / 100.0) * 100.0)
    L = laws()
    jobs = []
    for law in ("pub", "ret"):
        for i, tt in enumerate(t):
            hh, mm = int(tt), int(round((tt - int(tt)) * 60.0))
            if mm == 60:
                hh, mm = hh + 1, 0
            jobs.append(("c%s%s%03d" % (tx.lower(), law[0], i),
                         dict(f_khz=f, tlat=lat, tlon_w=-lon, rlat=rlat, rlon_w=-rlon, iono=("chi", table(law, tx, tt, L)),
                              power_kw=1.0, lwtime=(2017, 8, 3, hh, mm), rmax=rmax, dinc=rmax, print_swg=1)))
    t0 = time.time()
    res = LR.run_many(jobs, workers=2)
    n = len(t)
    out = {"t": t}
    for k, law in enumerate(("pub", "ret")):
        r = res[k * n:(k + 1) * n]
        out[law + "_amp"] = np.array([x.get("amp_db", np.nan) for x in r])
        out[law + "_phase"] = np.array([x.get("phase_deg", np.nan) for x in r])
        out[law + "_nseg"] = np.array([len(x.get("segments", [])) for x in r])
        out[law + "_nwarn"] = np.array([x.get("n_warn", -1) for x in r])
        out[law + "_ok"] = np.array([bool(x.get("ok")) and "amp_db" in x for x in r])
    # the path summary of the first run of the day, for the record
    seg = res[0].get("segments", [])
    out["segments_first"] = np.array(seg) if seg else np.zeros((0, 9))
    np.savez(RD + "chi_%s.npz" % tx, **out)
    print("%s: %d runs in %.0f s, failed %d, segments per run %d to %d" % (
        tx, len(jobs), time.time() - t0, int(sum(not (x.get("ok") and "amp_db" in x) for x in res)),
        int(min(len(x.get("segments", [])) for x in res)), int(max(len(x.get("segments", [])) for x in res))))


if __name__ == "__main__":
    main()
