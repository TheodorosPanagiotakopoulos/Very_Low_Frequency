"""Inversion experiments on synthetic observations.

Usage:  python3 experiments.py main|stress [surrogate tag]

For every case the observations come from the full solver on a fine grid,
with Gaussian noise on amplitude (dB) and phase (6.6 degrees per dB, which is
equal relative noise on both).  Two inversions are run:

  neural    posterior from the neural copy alone
  checked   the same, after one run of the full solver at the best estimate
            is used to measure and remove the local error of the neural copy
"""
import parallel  # one linear algebra thread per process; keep this before numpy
import multiprocessing as mp
import sys
import time
import numpy as np
import torch

from inversion import Inverter, add_noise, profile_estimate, ln_density
from make_truth import FREQS, DISTS, Z_BAND, density_fun, collision_fun
from profiles import wait_density, collision_frequency
from solver import forward
from surrogate import Surrogate

PHASE_PER_DB = 6.6
CONFIGS = {
    "1 receiver, 1 frequency": ([2], [2]),
    "1 receiver, 3 frequencies": ([0, 1, 2], [2]),
    "3 receivers, 1 frequency": ([2], [0, 2, 4]),
    "3 receivers, 3 frequencies": ([0, 1, 2], [0, 2, 4]),
    "5 receivers, 3 frequencies": ([0, 1, 2], [0, 1, 2, 3, 4]),
}
NOISE_DB = [0.1, 0.2, 0.5, 1.0]
FIELDS = ["hp_err", "beta_err", "band60", "band80", "c65_err", "c85_err",
          "pit_hp", "pit_beta", "pit_lnN65", "pit_lnN85", "hp_std", "beta_std",
          "lnN65_width", "lnN85_width", "chi2_min", "zooms", "resolved",
          "sur_err_db", "sur_err_deg", "hp_mean", "beta_mean", "e_beta_hp"]
INV = None


def init(tag):
    global INV
    torch.set_num_threads(1)
    INV = Inverter(Surrogate.load("results/surrogate_%s.pt" % tag), FREQS, DISTS)


def solver_at(hp, beta):
    ne = lambda z: wait_density(z, hp, beta)
    return np.array([forward(ne, collision_frequency, f, DISTS, dz=0.1) for f in FREQS])


def metrics(res, case):
    ne = density_fun(case)
    out = {}
    if case["kind"] in ("wait", "collision"):
        out["hp_err"] = res["hp_mean"] - case["hp"]
        out["beta_err"] = res["beta_mean"] - case["beta"]
    for key, z in Z_BAND.items():
        rel = np.exp(profile_estimate(z, res) - np.log(ne(z))) - 1.0
        out["band" + key[:2]] = np.mean(np.abs(rel))
    for zc in (65.0, 85.0):
        name = "lnN%d" % zc
        out["c%d_err" % zc] = np.exp(res[name + "_mean"] - np.log(ne(zc))) - 1.0
        out[name + "_width"] = res[name + "_q95"] - res[name + "_q05"]
        out["pit_" + name] = res.get(name + "_pit", np.nan)
    out["pit_hp"] = res.get("hp_pit", np.nan)
    out["pit_beta"] = res.get("beta_pit", np.nan)
    for k in ("hp_std", "beta_std", "chi2_min", "zooms", "resolved", "hp_mean", "beta_mean", "e_beta_hp"):
        out[k] = float(res[k])
    return out


def trial(args):
    case, obs_clean, f_idx, d_idx, sig_a, seed, amp_only = args
    rng = np.random.default_rng(seed)
    sig_p = PHASE_PER_DB * sig_a
    obs = add_noise(obs_clean[np.ix_(f_idx, d_idx)], sig_a, sig_p, rng)
    ne = density_fun(case)
    truth = {"lnN65": np.log(ne(65.0)), "lnN85": np.log(ne(85.0))}
    if case["kind"] in ("wait", "collision"):
        truth.update(hp=case["hp"], beta=case["beta"])
    r1, cache = INV.invert(obs, f_idx, d_idx, sig_a, sig_p, amp_only, truth=truth)
    m1 = metrics(r1, case)
    # one run of the full solver at the best estimate checks the neural copy there
    hp0, be0 = r1["hp_map"], r1["beta_map"]
    e_sol = solver_at(hp0, be0)[np.ix_(f_idx, d_idx)]
    e_sur = INV.model(np.array([hp0]), np.array([be0]), np.asarray(f_idx))[0][:, d_idx]
    corr = e_sol / e_sur
    r2 = INV.reinvert(cache, obs / corr, f_idx, d_idx, sig_a, sig_p, amp_only, truth=truth)
    m2 = metrics(r2, case)
    lc = np.log(corr)
    for m in (m1, m2):
        m["sur_err_db"] = float(np.abs(lc.real).max() * 20.0 / np.log(10.0))
        m["sur_err_deg"] = float(np.abs(np.degrees(lc.imag)).max())
    return [m1.get(k, np.nan) for k in FIELDS], [m2.get(k, np.nan) for k in FIELDS]


def run_set(pool, cases, obs, configs, noises, idx=None, amp_only=False, label=""):
    out = {}
    idx = np.arange(len(cases)) if idx is None else np.asarray(idx)
    for cname, (f_idx, d_idx) in configs.items():
        for sig_a in noises:
            t0 = time.time()
            jobs = [(cases[i], obs[i], f_idx, d_idx, sig_a, 1000 * int(i) + int(sig_a * 100), amp_only)
                    for i in idx]
            res = pool.map(trial, jobs, chunksize=10)
            a = np.array(res, float)                    # (n, 2, n_fields)
            key = "%s|%s|%.1f" % (label, cname, sig_a)
            out[key] = a
            out["idx|" + key] = idx
            med = np.nanmedian(np.abs(a[:, :, 2:4]), axis=0) * 100
            print("%-46s n=%4d  band 60-70 / 80-90 median error %%: neural %5.1f %5.1f  checked %5.1f %5.1f  (%.0fs)"
                  % (key, len(idx), med[0, 0], med[0, 1], med[1, 0], med[1, 1], time.time() - t0), flush=True)
    return out


def balanced_subset(cases, n_each):
    """The first n_each cases of each regime (or kind, for the stress set)."""
    idx = []
    for name in ("day", "night", "flare"):
        idx += [i for i, c in enumerate(cases) if c["regime"] == name][:n_each]
    return np.array(sorted(idx))


if __name__ == "__main__":
    which = sys.argv[1]
    tag = sys.argv[2] if len(sys.argv) > 2 else "feat128"
    n_main = int(sys.argv[3]) if len(sys.argv) > 3 else 10**9
    n_each = int(sys.argv[4]) if len(sys.argv) > 4 else 100
    cases = list(np.load("results/truth_%s_cases.npy" % which, allow_pickle=True))
    obs = np.load("results/truth_%s_obs.npy" % which)
    best = "5 receivers, 3 frequencies"
    with mp.Pool(parallel.n_workers(), initializer=init, initargs=(tag,)) as pool:
        if which == "main":
            sub = balanced_subset(cases, n_each)
            out = run_set(pool, cases, obs, {best: CONFIGS[best]}, NOISE_DB,
                          idx=np.arange(min(n_main, len(cases))), label="amp+phase")
            others = {k: v for k, v in CONFIGS.items() if k != best}
            out.update(run_set(pool, cases, obs, others, NOISE_DB, idx=sub, label="amp+phase"))
            out.update(run_set(pool, cases, obs, {best: CONFIGS[best]}, NOISE_DB, idx=sub,
                               amp_only=True, label="amp only"))
        else:
            out = run_set(pool, cases, obs, {best: CONFIGS[best]}, [0.2, 0.5],
                          idx=np.arange(min(n_main, len(cases))), label="stress")
    np.savez("results/exp_%s.npz" % which, fields=np.array(FIELDS), **out)
    print("saved results/exp_%s.npz" % which)
