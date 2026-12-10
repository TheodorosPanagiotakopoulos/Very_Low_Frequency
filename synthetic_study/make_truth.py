"""Synthetic observations from the full solver on a fine grid (dz = 0.05 km).

Three sets:
  main    1,000 Wait profiles for day, night and flare conditions
  stress  profiles that are NOT of the Wait form, or a wrong collision frequency
  flare   a time series through a solar flare (written by flare.py)
"""
import parallel  # one linear algebra thread per process; keep this before numpy
import multiprocessing as mp
import time
import numpy as np

from profiles import (wait_density, two_slope_density, bump_density, collision_frequency)
from solver import forward

FREQS = np.array([19.8e3, 21.4e3, 24.0e3])          # NWC, NPM and NAA transmitters
DISTS = np.array([1000.0, 1400.0, 1900.0, 2500.0, 3200.0])
REGIMES = {"day": ((68.0, 76.0), (0.30, 0.45)),
           "night": ((82.0, 88.0), (0.45, 0.65)),
           "flare": ((60.0, 68.0), (0.40, 0.55))}
Z_BAND = {"60-70": np.linspace(60.0, 70.0, 11), "80-90": np.linspace(80.0, 90.0, 11)}


def density_fun(case):
    kind = case["kind"]
    if kind == "wait" or kind == "collision":
        return lambda z: wait_density(z, case["hp"], case["beta"])
    if kind == "two_slope":
        return lambda z: two_slope_density(z, case["hp"], case["beta_low"], case["beta_high"])
    if kind == "bump":
        return lambda z: bump_density(z, case["hp"], case["beta"], case["amp"], case["z0"], case["width"])
    raise ValueError(kind)


def collision_fun(case):
    k = case.get("nu_scale", 1.0)
    return lambda z: collision_frequency(z, k)


def observe(case):
    ne, nu = density_fun(case), collision_fun(case)
    return np.array([forward(ne, nu, f, DISTS, dz=0.05) for f in FREQS])


def draw_regime(rng, name):
    (h0, h1), (b0, b1) = REGIMES[name]
    return rng.uniform(h0, h1), rng.uniform(b0, b1)


def main_cases(rng, n=1000):
    names = ["day"] * 400 + ["night"] * 300 + ["flare"] * 300
    cases = []
    for name in names[:n]:
        hp, beta = draw_regime(rng, name)
        cases.append(dict(kind="wait", regime=name, hp=hp, beta=beta))
    return cases


def stress_cases(rng, n_each=200):
    cases = []
    names = ["day", "night", "flare"]
    for i in range(n_each):
        reg = names[i % 3]
        hp, beta = draw_regime(rng, reg)
        ratio = np.exp(rng.uniform(np.log(0.7), np.log(1.5)))
        cases.append(dict(kind="two_slope", regime=reg, hp=hp, beta=beta,
                          beta_low=beta, beta_high=beta * ratio))
    for i in range(n_each):
        reg = names[i % 3]
        hp, beta = draw_regime(rng, reg)
        cases.append(dict(kind="bump", regime=reg, hp=hp, beta=beta, amp=rng.uniform(-0.5, 1.0),
                          z0=hp + rng.uniform(-8.0, 4.0), width=rng.uniform(2.0, 4.0)))
    for i in range(n_each):
        reg = names[i % 3]
        hp, beta = draw_regime(rng, reg)
        cases.append(dict(kind="collision", regime=reg, hp=hp, beta=beta,
                          nu_scale=np.exp(rng.uniform(np.log(0.7), np.log(1.4)))))
    return cases


def true_band_density(case):
    ne = density_fun(case)
    return {k: ne(z) for k, z in Z_BAND.items()}


def run(cases, tag):
    t0 = time.time()
    with mp.Pool(parallel.n_workers()) as pool:
        obs = np.array(pool.map(observe, cases, chunksize=8))
    np.save("results/truth_%s_obs.npy" % tag, obs)
    np.save("results/truth_%s_cases.npy" % tag, np.array(cases, dtype=object), allow_pickle=True)
    print("%s: %d cases in %.0f s" % (tag, len(cases), time.time() - t0), flush=True)


if __name__ == "__main__":
    run(main_cases(np.random.default_rng(11)), "main")
    run(stress_cases(np.random.default_rng(12)), "stress")
