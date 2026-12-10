"""Accuracy and speed of the neural copy against the full solver.

Writes results/surrogate_eval.json and results/curves.npz (signal against
distance for day, night and flare, solver and neural copy).
"""
import parallel  # one linear algebra thread per process; keep this before numpy
import json
import sys
import time
import numpy as np
import torch

from make_dataset import solve_one
from profiles import wait_density, collision_frequency
from solver import forward
from surrogate import Surrogate, field_errors, summarize, unpack, mode_sum, envelope

torch.set_num_threads(1)
tag = sys.argv[1] if len(sys.argv) > 1 else "feat128"
sur = Surrogate.load("results/surrogate_%s.pt" % tag)
ds = np.load("results/dataset.npz")
n = int(ds["n_modes"])
th, y, d_ref = ds["theta_test"], ds["y_test"], ds["d_ref"]

da, dp, rel = field_errors(sur, th, y[:, 4 * n:], d_ref)
# error relative to the sum of mode magnitudes, which has no interference nulls
yt = torch.as_tensor(y[:, :4 * n])
s_t, lam_t = unpack(yt, n)
f = torch.as_tensor(th[:, 2])
env = envelope(s_t, lam_t, f, torch.as_tensor(d_ref)).numpy()
e_true = y[:, 4 * n:4 * n + len(d_ref)] + 1j * y[:, 4 * n + len(d_ref):]
e_pred = sur.field_np(th, d_ref)
rel_env = np.abs(e_pred - e_true) / env
deep = np.abs(e_true) / env < 0.1            # deep interference nulls
out = {"tag": tag, "n_test": int(len(th)), "distances_km": d_ref.tolist(),
       "amplitude_db": summarize("amplitude error (dB)", da),
       "phase_deg": summarize("phase error (deg)", dp),
       "relative": summarize("relative field error", rel),
       "relative_to_envelope": summarize("error relative to mode envelope", rel_env),
       "fraction_in_deep_null": float(deep.mean()),
       "amplitude_db_outside_nulls": summarize("amplitude error (dB), outside nulls", da[~deep]),
       "phase_deg_outside_nulls": summarize("phase error (deg), outside nulls", dp[~deep])}

# speed on one CPU core
t0 = time.time()
for i in range(200):
    solve_one(th[i])
t_solver = (time.time() - t0) / 200
big = np.repeat(th, 25, axis=0)[:100000]
t0 = time.time()
sur.field_np(big, d_ref)
t_copy = (time.time() - t0) / len(big)
out.update(solver_ms=1e3 * t_solver, copy_us=1e6 * t_copy, speedup=t_solver / t_copy,
           train_time_s=json.load(open("results/surrogate_%s.json" % tag))["train_time_s"])
json.dump(out, open("results/surrogate_eval.json", "w"), indent=1)
for k, v in out.items():
    print(k, v)

# curves for the figure
dist = np.arange(500.0, 4001.0, 10.0)
cases = {"day": (71.0, 0.39), "night": (85.0, 0.63), "flare": (62.0, 0.50)}
curves = {"dist": dist}
for name, (hp, beta) in cases.items():
    for fk in (19.8e3, 24.0e3):
        e_s = forward(lambda z: wait_density(z, hp, beta), collision_frequency, fk, dist, dz=0.05)
        e_n = sur.field_np(np.array([[hp, beta, fk]]), dist)[0]
        curves["%s_%.1f_solver" % (name, fk / 1e3)] = e_s
        curves["%s_%.1f_copy" % (name, fk / 1e3)] = e_n
np.savez("results/curves.npz", **curves)
print("saved")
