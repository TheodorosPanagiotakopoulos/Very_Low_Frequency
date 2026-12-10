"""LWPC on the real path from a transmitter to Arecibo for a grid of uniform Wait
profiles (one h' and one beta along the whole path).

Usage:  python3 run_grid.py NAA [hp_min hp_max hp_step beta_min beta_max beta_step]
Writes recorded_signals/out/grid_<TX>.npz with
    hp, beta          the grid axes
    amp_db, phase_deg arrays of shape (len(hp), len(beta)); amplitude in dB above 1 uV/m for 1 kW
    ok, n_warn, n_lost
"""
import paths  # folders of this repository
import sys
import time

import numpy as np

sys.path.insert(0, paths.CODE)
import geo
import lwpc_real as LR


def main():
    tx = sys.argv[1]
    a = [float(x) for x in sys.argv[2:8]] if len(sys.argv) >= 8 else [64.0, 86.0, 0.25, 0.20, 0.62, 0.01]
    hp = np.round(np.arange(a[0], a[1] + 1e-9, a[2]), 4)
    be = np.round(np.arange(a[3], a[4] + 1e-9, a[5]), 4)
    lat, lon, f = geo.TX[tx]
    rlat, rlon = geo.AO
    dist, _ = geo.gc_distance_bearing(lat, lon, rlat, rlon)
    rmax = float(np.ceil((dist + 150.0) / 100.0) * 100.0)
    jobs = []
    for i, h in enumerate(hp):
        for j, b in enumerate(be):
            jobs.append(("g%s_%03d_%03d" % (tx.lower(), i, j),
                         dict(f_khz=f, tlat=lat, tlon_w=-lon, rlat=rlat, rlon_w=-rlon, iono=("hom", float(b), float(h)),
                              power_kw=1.0, rmax=rmax, dinc=rmax, print_swg=0)))
    t0 = time.time()
    res = LR.run_many(jobs, workers=2)
    shape = (len(hp), len(be))
    amp = np.full(shape, np.nan); ph = np.full(shape, np.nan)
    ok = np.zeros(shape, bool); nw = np.zeros(shape, int); nl = np.zeros(shape, int)
    k = 0
    for i in range(len(hp)):
        for j in range(len(be)):
            r = res[k]; k += 1
            if r.get("ok") and "amp_db" in r:
                amp[i, j], ph[i, j], ok[i, j] = r["amp_db"], r["phase_deg"], True
                nw[i, j], nl[i, j] = r["n_warn"], r["n_lost"]
    np.savez(paths.OUT + "grid_%s.npz" % tx, hp=hp, beta=be, amp_db=amp, phase_deg=ph, ok=ok,
             n_warn=nw, n_lost=nl, rho=np.array([r.get("rho", np.nan) for r in res[:1]]), f_khz=f)
    print("%s: %d runs in %.0f s, %d failed, receiver at %.0f km" % (tx, len(jobs), time.time() - t0, int((~ok).sum()), res[0].get("rho", float("nan"))))


if __name__ == "__main__":
    main()
