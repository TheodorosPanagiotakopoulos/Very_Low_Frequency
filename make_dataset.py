"""Training and test data for the neural copy of the wave solver.

Each sample is (h', beta, f).  The targets are the first N_MODES mode
constants: S_n^2 (complex) and the excitation factor e_n (complex, km^-1).
The complex field at the reference distances, computed from all modes, is
stored as well so that the neural copy can be tested on fields.
"""
import parallel  # one linear algebra thread per process; keep this before numpy
import sys
import time
import multiprocessing as mp
import numpy as np
from scipy.stats import qmc

from profiles import wait_density, collision_frequency, ground_impedance
from solver import make_grid, solve_modes, select_modes, clean_modes, field

BOX_LO = np.array([58.0, 0.25, 16.0e3])      # h' (km), beta (1/km), f (Hz)
BOX_HI = np.array([90.0, 0.70, 28.0e3])
N_MODES = 10
D_REF = np.array([1000.0, 1500.0, 2100.0, 2800.0, 3600.0])
DZ = 0.1


def solve_one(theta, dz=DZ):
    hp, beta, f = theta
    z, eps = make_grid(lambda zz: wait_density(zz, hp, beta), collision_frequency, f, dz=dz)
    s, e = solve_modes(z, eps, f, delta=ground_impedance(f))
    sf, ef = select_modes(s, e, f)
    efield = field(D_REF, f, sf, ef)
    sc, ec = clean_modes(s, e, N_MODES)
    lam = sc**2
    return np.concatenate([lam.real, lam.imag, ec.real, ec.imag, efield.real, efield.imag])


def build(n, seed, sobol):
    if sobol:
        u = qmc.Sobol(d=3, scramble=True, seed=seed).random(n)
    else:
        u = np.random.default_rng(seed).random((n, 3))
    theta = BOX_LO + u * (BOX_HI - BOX_LO)
    t0 = time.time()
    with mp.Pool(parallel.n_workers()) as pool:
        rows = pool.map(solve_one, list(theta), chunksize=64)
    y = np.array(rows)
    print("  %d solves in %.0f s" % (n, time.time() - t0), flush=True)
    return theta, y


if __name__ == "__main__":
    n_train = int(sys.argv[1]) if len(sys.argv) > 1 else 32768
    n_test = int(sys.argv[2]) if len(sys.argv) > 2 else 4096
    th_tr, y_tr = build(n_train, 1, True)
    th_te, y_te = build(n_test, 2, False)
    np.savez("results/dataset.npz", theta_train=th_tr, y_train=y_tr,
             theta_test=th_te, y_test=y_te, d_ref=D_REF, n_modes=N_MODES,
             box_lo=BOX_LO, box_hi=BOX_HI)
    print("saved results/dataset.npz", y_tr.shape, y_te.shape)
