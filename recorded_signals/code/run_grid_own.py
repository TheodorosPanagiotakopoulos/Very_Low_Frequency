"""Our own mode solver (exact Earth curvature, no magnetic field, sea water ground)
on a uniform path of the length of NAA to Arecibo, for a grid of Wait profiles.

Usage:  python3 run_grid_own.py
Writes recorded_signals/out/grid_own_NAA.npz with the complex field in
the phase convention of LWPC (phase grows when the wave arrives earlier).
"""
import paths  # folders of this repository
import sys
import time
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, paths.SYNTH)
import lwpc_compare as LC

F, D = 24.0e3, 2922.0          # Hz and km
HP = np.round(np.arange(66.0, 82.0 + 1e-9, 0.25), 4)
BE = np.round(np.arange(0.22, 0.52 + 1e-9, 0.01), 4)


def job(args):
    h, b = args
    try:
        s, exc, _ = LC.our_modes(F, float(h), float(b), form="exact", dz=0.05, max_atten=200.0)
        e = LC.field_uv_per_m(D, F, s, exc)[0]
        return np.conj(e), len(s)
    except Exception:
        return np.nan + 0j, 0


def main():
    t0 = time.time()
    jobs = [(h, b) for h in HP for b in BE]
    with Pool(2) as pool:
        res = pool.map(job, jobs, chunksize=8)
    E = np.array([r[0] for r in res]).reshape(len(HP), len(BE))
    nm = np.array([r[1] for r in res]).reshape(len(HP), len(BE))
    np.savez(paths.OUT + "grid_own_NAA.npz", hp=HP, beta=BE, E=E, n_modes=nm)
    print("own solver: %d profiles in %.0f s (%.0f ms per profile and core), failed %d, modes kept %d to %d" % (
        len(jobs), time.time() - t0, 2e3 * (time.time() - t0) / len(jobs), int(np.isnan(E).sum()), nm.min(), nm.max()))


if __name__ == "__main__":
    main()
