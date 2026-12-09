"""Stretch case: tracking the D-region through a solar flare (synthetic).

Truth.  The X-ray flux F(t) of an M5 flare drives the two profile numbers
toward flux-dependent equilibrium values with a response time tau:

    tau dh'/dt = h'_eq(F) - h',    h'_eq = b_h + a_h log10(F / 1e-6)

and the same for beta.  This is the linearized electron continuity equation
(production against recombination).  The equilibrium law follows McRae and
Thomson (2004): h' falls in proportion to log10 of the X-ray flux, from about
71 km to about 58 km for an X5 flare, and beta rises from 0.39 toward 0.52.
tau = 1.5 min gives a delay of about 2 minutes between the X-ray peak and the
lowest h'.  Observed delays are of the order of minutes (Zigman et al. 2007).

Step 1.  Each minute is inverted on its own (5 receivers, 3 frequencies).
Step 2.  A small physics-informed network for h'(t) and beta(t) is fitted to
         those estimates with the relaxation law as a soft constraint; tau
         and the equilibrium law are unknowns that the training recovers.
Step 3.  Only the first 30 minutes are used, and the learned law predicts
         the next hour from the X-ray flux.
Reference.  The three constants of the law for h' are also fitted directly by
         least squares, without a network.  The truth follows the law exactly,
         so this is the best that any fit can do here.
"""
import parallel  # one linear algebra thread per process; keep this before numpy
import json
import sys
import numpy as np
import torch

import experiments as ex
from inversion import add_noise
from make_truth import FREQS, DISTS
from profiles import wait_density, collision_frequency
from solver import forward

torch.set_default_dtype(torch.float64)
T = np.arange(0.0, 91.0, 1.0)                       # minutes
TAU, A_H, B_H, A_B, B_B = 1.5, -4.8, 71.0, 0.065, 0.39
SIG_A = 0.2


def xray_flux(t, fb=1e-6, fp=5e-5, tp=20.0):
    t = np.asarray(t, float)
    rise = np.exp(-((t - tp) / 4.0) ** 2)
    decay = np.exp(-(t - tp) / 18.0)
    return fb + (fp - fb) * np.where(t < tp, rise, decay)


def logflux(t):
    return np.log10(xray_flux(t) / 1e-6)


def integrate(t_out, tau, a, b, y0, dt=0.02):
    """Relaxation law integrated with small exact-exponential steps."""
    tt = np.arange(0.0, t_out[-1] + dt, dt)
    y = np.empty_like(tt)
    y[0] = y0
    decay = np.exp(-dt / tau)
    eq = b + a * logflux(tt + 0.5 * dt)
    for i in range(len(tt) - 1):
        y[i + 1] = eq[i] + (y[i] - eq[i]) * decay
    return np.interp(t_out, tt, y)


def truth():
    hp = integrate(T, TAU, A_H, B_H, B_H + A_H * logflux(0.0))
    be = integrate(T, TAU, A_B, B_B, B_B + A_B * logflux(0.0))
    return hp, be


def observe(hp, be):
    out = []
    for h, b in zip(hp, be):
        ne = lambda z: wait_density(z, h, b)
        out.append([forward(ne, collision_frequency, f, DISTS, dz=0.05) for f in FREQS])
    return np.array(out)


def frame_inversions(obs_clean, seed):
    rng = np.random.default_rng(seed)
    f_idx, d_idx = [0, 1, 2], [0, 1, 2, 3, 4]
    sig_p = ex.PHASE_PER_DB * SIG_A
    est = []
    for k in range(len(T)):
        obs = add_noise(obs_clean[k], SIG_A, sig_p, rng)
        r1, cache = ex.INV.invert(obs, f_idx, d_idx, SIG_A, sig_p)
        e_sol = ex.solver_at(r1["hp_map"], r1["beta_map"])
        e_sur = ex.INV.model(np.array([r1["hp_map"]]), np.array([r1["beta_map"]]), np.array(f_idx))[0]
        r2 = ex.INV.reinvert(cache, obs / (e_sol / e_sur), f_idx, d_idx, SIG_A, sig_p)
        est.append([r2["hp_mean"], r2["hp_std"], r2["beta_mean"], r2["beta_std"]])
    return np.array(est)


class TimeNet(torch.nn.Module):
    def __init__(self, width=32):
        super().__init__()
        self.l1, self.l2, self.l3 = torch.nn.Linear(1, width), torch.nn.Linear(width, width), torch.nn.Linear(width, 2)

    def forward(self, t):
        x = torch.tanh(self.l1(t / 45.0 - 1.0))
        return self.l3(torch.tanh(self.l2(x)))


def pinn_fit(est, t_max, seed=0, iters=4000, weight=30.0):
    """Fit h'(t), beta(t) and the law's parameters to frames with t <= t_max."""
    torch.manual_seed(seed)
    use = T <= t_max
    t_d = torch.as_tensor(T[use])[:, None]
    y_d = torch.as_tensor(est[use][:, [0, 2]])
    s_d = torch.as_tensor(est[use][:, [1, 3]])
    t_c = torch.linspace(0.0, float(t_max), 4 * int(t_max) + 1)[:, None].requires_grad_(True)
    lf_c = torch.as_tensor(logflux(t_c.detach().numpy()))
    net = TimeNet()
    scale = torch.tensor([70.0, 0.45])
    spread = torch.tensor([5.0, 0.08])
    log_tau = torch.nn.Parameter(torch.tensor(np.log(8.0)))
    law = torch.nn.Parameter(torch.tensor([[-2.0, 70.0], [0.03, 0.40]]))    # rows: (a, b) for h' and beta
    params = list(net.parameters()) + [log_tau, law]
    opt = torch.optim.Adam(params, lr=3e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, iters, eta_min=1e-4)
    for it in range(iters):
        opt.zero_grad()
        y = scale + spread * net(t_d)
        l_data = (((y - y_d) / s_d) ** 2).mean()
        yc = scale + spread * net(t_c)
        res = []
        for j in range(2):
            dy = torch.autograd.grad(yc[:, j].sum(), t_c, create_graph=True)[0]
            eq = law[j, 1] + law[j, 0] * lf_c
            res.append((torch.exp(log_tau) * dy - (eq - yc[:, j:j + 1])) / spread[j])
        l_phys = (res[0] ** 2).mean() + (res[1] ** 2).mean()
        (l_data + weight * l_phys).backward()
        opt.step()
        sched.step()
    with torch.no_grad():
        y_all = (scale + spread * net(torch.as_tensor(T)[:, None])).numpy()
    law = law.detach()
    return dict(tau=float(torch.exp(log_tau.detach())), a_h=float(law[0, 0]), b_h=float(law[0, 1]),
                a_b=float(law[1, 0]), b_b=float(law[1, 1]), hp=y_all[:, 0], beta=y_all[:, 1],
                l_data=float(l_data.detach()), l_phys=float(l_phys.detach()))


def law_fit(est, t_max):
    """Reference without a network: least squares fit of the three constants
    of the law for h' (tau, a, b) to the frames with t <= t_max."""
    from scipy.optimize import least_squares
    use = T <= t_max

    def curve(p):
        return integrate(T, p[0], p[1], p[2], p[2] + p[1] * logflux(0.0))

    sol = least_squares(lambda p: ((curve(p) - est[:, 0]) / est[:, 1])[use], x0=[3.0, -3.0, 70.0],
                        bounds=([0.2, -15.0, 60.0], [20.0, 0.0, 80.0]))
    return dict(tau=float(sol.x[0]), a_h=float(sol.x[1]), b_h=float(sol.x[2]), hp=curve(sol.x))


def main():
    tag = sys.argv[1] if len(sys.argv) > 1 else "sin"
    n_seeds = int(sys.argv[2]) if len(sys.argv) > 2 else 10
    ex.init(tag)
    hp_t, be_t = truth()
    obs = observe(hp_t, be_t)
    out = dict(t=T.tolist(), flux=xray_flux(T).tolist(), hp_true=hp_t.tolist(), beta_true=be_t.tolist(),
               tau_true=TAU, runs=[])
    for seed in range(n_seeds):
        est = frame_inversions(obs, 500 + seed)
        full = pinn_fit(est, 90.0, seed)
        part = pinn_fit(est, 30.0, seed)
        # prediction after minute 30 from the learned law and the X-ray flux
        hp_pred = integrate(T, part["tau"], part["a_h"], part["b_h"], part["b_h"] + part["a_h"] * logflux(0.0))
        be_pred = integrate(T, part["tau"], part["a_b"], part["b_b"], part["b_b"] + part["a_b"] * logflux(0.0))
        run = dict(seed=seed, est=est.tolist(),
                   full={k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in full.items()},
                   part={k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in part.items()},
                   hp_pred=hp_pred.tolist(), beta_pred=be_pred.tolist(),
                   rms_frames_hp=float(np.sqrt(np.mean((est[:, 0] - hp_t) ** 2))),
                   rms_pinn_hp=float(np.sqrt(np.mean((full["hp"] - hp_t) ** 2))),
                   rms_frames_beta=float(np.sqrt(np.mean((est[:, 2] - be_t) ** 2))),
                   rms_pinn_beta=float(np.sqrt(np.mean((full["beta"] - be_t) ** 2))),
                   rms_forecast_hp=float(np.sqrt(np.mean((hp_pred[T > 30] - hp_t[T > 30]) ** 2))),
                   rms_forecast_beta=float(np.sqrt(np.mean((be_pred[T > 30] - be_t[T > 30]) ** 2))))
        out["runs"].append(run)
        print("seed %d  tau %.2f (fit to 90 min) %.2f (fit to 30 min)   rms h': frames %.3f  pinn %.3f  forecast %.3f km"
              % (seed, full["tau"], part["tau"], run["rms_frames_hp"], run["rms_pinn_hp"], run["rms_forecast_hp"]), flush=True)
    json.dump(out, open("results/flare.json", "w"))
    print("saved results/flare.json")
    summarize(out)


def summarize(out):
    """Means over the noise realizations -> results/flare_summary.json."""
    runs = out["runs"]
    g = lambda k: np.array([r[k] for r in runs])
    tf = np.array([r["full"]["tau"] for r in runs])
    tp = np.array([r["part"]["tau"] for r in runs])
    hp = np.array(out["hp_true"])
    summ = dict(tau_true=out["tau_true"], tau_full_mean=float(tf.mean()), tau_full_std=float(tf.std(ddof=1)),
                tau_part_mean=float(tp.mean()), tau_part_std=float(tp.std(ddof=1)),
                rms_hp_frames=float(g("rms_frames_hp").mean()), rms_hp_pinn=float(g("rms_pinn_hp").mean()),
                rms_hp_forecast=float(g("rms_forecast_hp").mean()),
                rms_beta_frames=float(g("rms_frames_beta").mean()), rms_beta_pinn=float(g("rms_pinn_beta").mean()),
                rms_beta_forecast=float(g("rms_forecast_beta").mean()),
                hp_start=float(hp[0]), hp_min=float(hp.min()), n_seeds=len(runs))
    # the equilibrium law returned by the network fit to all 90 minutes
    ah = np.array([r["full"]["a_h"] for r in runs])
    bh = np.array([r["full"]["b_h"] for r in runs])
    summ.update(a_h_true=A_H, b_h_true=B_H, a_h_full_mean=float(ah.mean()), a_h_full_std=float(ah.std(ddof=1)),
                b_h_full_mean=float(bh.mean()), b_h_full_std=float(bh.std(ddof=1)))
    # the same network fit on frames without noise: shows what the network itself costs
    be = np.array(out["beta_true"])
    est0 = np.array(runs[0]["est"])
    clean = np.column_stack([hp, np.full(len(hp), np.median(est0[:, 1])), be, np.full(len(hp), np.median(est0[:, 3]))])
    c = pinn_fit(clean, 90.0, 0)
    summ.update(clean_tau=c["tau"], clean_a_h=c["a_h"], clean_b_h=c["b_h"],
                clean_rms_hp=float(np.sqrt(np.mean((c["hp"] - hp) ** 2))))
    # reference without a network: least squares fit of the three constants of the law
    full = [law_fit(np.array(r["est"]), 90.0) for r in runs]
    part = [law_fit(np.array(r["est"]), 30.0) for r in runs]
    late = T > 30
    lt, lp = np.array([f["tau"] for f in full]), np.array([f["tau"] for f in part])
    la = np.array([f["a_h"] for f in full])
    summ.update(lsq_tau_full_mean=float(lt.mean()), lsq_tau_full_std=float(lt.std(ddof=1)),
                lsq_a_h_full_mean=float(la.mean()), lsq_a_h_full_std=float(la.std(ddof=1)),
                lsq_rms_hp=float(np.mean([np.sqrt(np.mean((f["hp"] - hp) ** 2)) for f in full])),
                lsq_tau_part_mean=float(lp.mean()), lsq_tau_part_std=float(lp.std(ddof=1)),
                lsq_rms_hp_forecast=float(np.mean([np.sqrt(np.mean((f["hp"][late] - hp[late]) ** 2)) for f in part])))
    json.dump(summ, open("results/flare_summary.json", "w"), indent=1)
    print("saved results/flare_summary.json", summ)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--summary":
        summarize(json.load(open("results/flare.json")))
    else:
        main()
