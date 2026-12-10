"""Independent check of the inversion.

For a few cases the posterior over (h', beta) is recomputed with the full
solver on a local grid, with no neural network involved, and compared with
the posterior from the neural copy (alone, and after the one-run check).
"""
import parallel  # one linear algebra thread per process; keep this before numpy
import json
import multiprocessing as mp
import sys
import numpy as np

import experiments as ex
from inversion import Inverter, add_noise

F_IDX, D_IDX = [0, 1, 2], [0, 1, 2, 3, 4]


def solve_point(p):
    return ex.solver_at(p[0], p[1])


def main():
    tag = sys.argv[1] if len(sys.argv) > 1 else "feat128"
    n_each = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    sig_a = 0.2
    sig_p = ex.PHASE_PER_DB * sig_a
    cases = list(np.load("results/truth_main_cases.npy", allow_pickle=True))
    obs_all = np.load("results/truth_main_obs.npy")
    idx = ex.balanced_subset(cases, n_each)
    ex.init(tag)
    rows = []
    with mp.Pool(parallel.n_workers()) as pool:
        for i in idx:
            rng = np.random.default_rng(7000 + int(i))
            obs = add_noise(obs_all[i], sig_a, sig_p, rng)
            r1, cache = ex.INV.invert(obs, F_IDX, D_IDX, sig_a, sig_p)
            e_sol = ex.solver_at(r1["hp_map"], r1["beta_map"])
            e_sur = ex.INV.model(np.array([r1["hp_map"]]), np.array([r1["beta_map"]]), np.array(F_IDX))[0]
            r2 = ex.INV.reinvert(cache, obs / (e_sol / e_sur), F_IDX, D_IDX, sig_a, sig_p)
            n = 25
            hp = np.linspace(r2["hp_mean"] - 4.5 * r2["hp_std"], r2["hp_mean"] + 4.5 * r2["hp_std"], n)
            be = np.linspace(r2["beta_mean"] - 4.5 * r2["beta_std"], r2["beta_mean"] + 4.5 * r2["beta_std"], n)
            hh, bb = np.meshgrid(hp, be, indexing="ij")
            mod = np.array(pool.map(solve_point, list(zip(hh.ravel(), bb.ravel())), chunksize=16))
            ll = Inverter.loglike(mod, obs, sig_a, sig_p).reshape(n, n)
            r3 = Inverter.summarize(hp, be, ll)
            row = dict(case=int(i), regime=cases[i]["regime"], hp_true=cases[i]["hp"], beta_true=cases[i]["beta"])
            for name, r in (("neural", r1), ("checked", r2), ("solver", r3)):
                for k in ("hp_mean", "hp_std", "beta_mean", "beta_std", "lnN65_mean", "lnN85_mean"):
                    row[name + "_" + k] = float(r[k])
            rows.append(row)
            print("%4d %-5s  h' mean: neural %.4f checked %.4f solver %.4f (std %.4f)   beta: %.5f %.5f %.5f (std %.5f)"
                  % (i, row["regime"], r1["hp_mean"], r2["hp_mean"], r3["hp_mean"], r3["hp_std"],
                     r1["beta_mean"], r2["beta_mean"], r3["beta_mean"], r3["beta_std"]), flush=True)
    a = lambda k: np.array([r[k] for r in rows])
    summ = {}
    for name in ("neural", "checked"):
        summ[name] = dict(
            max_shift_hp_in_sigma=float(np.max(np.abs(a(name + "_hp_mean") - a("solver_hp_mean")) / a("solver_hp_std"))),
            median_shift_hp_in_sigma=float(np.median(np.abs(a(name + "_hp_mean") - a("solver_hp_mean")) / a("solver_hp_std"))),
            max_shift_beta_in_sigma=float(np.max(np.abs(a(name + "_beta_mean") - a("solver_beta_mean")) / a("solver_beta_std"))),
            median_shift_beta_in_sigma=float(np.median(np.abs(a(name + "_beta_mean") - a("solver_beta_mean")) / a("solver_beta_std"))),
            width_ratio_hp=[float(np.min(a(name + "_hp_std") / a("solver_hp_std"))), float(np.max(a(name + "_hp_std") / a("solver_hp_std")))],
            width_ratio_beta=[float(np.min(a(name + "_beta_std") / a("solver_beta_std"))), float(np.max(a(name + "_beta_std") / a("solver_beta_std")))],
            max_diff_density65_pct=float(100 * np.max(np.abs(np.exp(a(name + "_lnN65_mean") - a("solver_lnN65_mean")) - 1))),
            max_diff_density85_pct=float(100 * np.max(np.abs(np.exp(a(name + "_lnN85_mean") - a("solver_lnN85_mean")) - 1))))
        print(name, summ[name])
    json.dump(dict(rows=rows, summary=summ, noise_db=sig_a), open("results/oracle_check.json", "w"), indent=1)
    print("saved results/oracle_check.json")


if __name__ == "__main__":
    main()
