"""LWPC on the real path from a transmitter to a receiver for a grid of uniform Wait profiles.

Usage:  python3 run_grid2.py TX RX     (RX is the station code, AO or PA)
Writes recorded_signals/out/grid_<TX>_<RX>.npz
"""
import paths  # folders of this repository
import sys
import time

import numpy as np

sys.path.insert(0, paths.CODE)
import geo
import lwpc_real as LR
import rd_multi as RM


def main():
    tx, rx = sys.argv[1], sys.argv[2]
    hp = np.round(np.arange(64.0, 88.0 + 1e-9, 0.25), 4)
    be = np.round(np.arange(0.20, 0.62 + 1e-9, 0.01), 4)
    lat, lon, f = geo.TX[tx]
    rlat, rlon = RM.RX[rx]
    dist, _ = geo.gc_distance_bearing(lat, lon, rlat, rlon)
    rmax = float(np.ceil((dist + 150.0) / 100.0) * 100.0)
    jobs = [("h%s%s_%03d_%03d" % (tx.lower(), rx.lower(), i, j),
             dict(f_khz=f, tlat=lat, tlon_w=-lon, rlat=rlat, rlon_w=-rlon, iono=("hom", float(b), float(h)),
                  power_kw=1.0, rmax=rmax, dinc=rmax, print_swg=0)) for i, h in enumerate(hp) for j, b in enumerate(be)]
    t0 = time.time()
    res = LR.run_many(jobs, workers=2)
    shape = (len(hp), len(be))
    amp = np.array([r.get("amp_db", np.nan) for r in res]).reshape(shape)
    ph = np.array([r.get("phase_deg", np.nan) for r in res]).reshape(shape)
    ok = np.array([bool(r.get("ok")) and "amp_db" in r for r in res]).reshape(shape)
    np.savez(paths.OUT + "grid_%s_%s.npz" % (tx, rx), hp=hp, beta=be, amp_db=amp, phase_deg=ph, ok=ok, f_khz=f,
             rho=np.array([res[0].get("rho", np.nan)]))
    print("%s to %s: %d runs in %.0f s, %d failed, receiver at %.0f km" % (tx, rx, len(jobs), time.time() - t0, int((~ok).sum()), res[0].get("rho", float("nan"))))


if __name__ == "__main__":
    main()
