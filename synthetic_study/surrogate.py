"""Neural copy of the wave solver.

The network maps (h', beta, f) to the constants of the first waveguide modes:
S_n^2 and the excitation factor e_n.  The field at any distance then follows
from the exact mode sum, which is built into the model as its last step.
Training has two stages: a regression on the mode constants, weighted by how
strongly each constant affects the field, and then a polish on the field
itself at random distances.
"""
import argparse
import json
import time
import numpy as np
import torch

from profiles import C_KM, A_EARTH

torch.set_default_dtype(torch.float64)


N_IN = 6


def features(theta, lo, hi):
    """Inputs of the network, each scaled to about [-1, 1].  Besides h', beta
    and f, three combinations suggested by waveguide theory are given:
    xi = (pi / (k0 h'))^2, which sets the eigenvalues of an ideal waveguide
    of height h'; 1 / beta, the thickness of the reflecting layer; and
    k0 h'^2 / a, which measures the effect of Earth curvature."""
    x = 2.0 * (theta - lo) / (hi - lo) - 1.0
    k0 = 2.0 * np.pi * theta[:, 2] / C_KM
    hp, beta = theta[:, 0], theta[:, 1]
    xi = (np.pi / (k0 * hp)) ** 2
    extra = torch.stack([(xi - 0.012) / 0.011, (1.0 / beta - 2.7) / 1.3,
                         (k0**2 * hp**3 / A_EARTH - 21.0) / 19.0], dim=1)
    return torch.cat([x, extra], dim=1)


class Net(torch.nn.Module):
    def __init__(self, n_out, width=128, depth=4, act="tanh", w0=3.0):
        super().__init__()
        self.act, self.w0 = act, w0
        dims = [N_IN] + [width] * depth
        self.layers = torch.nn.ModuleList(torch.nn.Linear(a, b) for a, b in zip(dims[:-1], dims[1:]))
        self.out = torch.nn.Linear(width, n_out)
        if act == "sin":
            with torch.no_grad():
                for i, lay in enumerate(self.layers):
                    bound = 1.0 / lay.in_features if i == 0 else np.sqrt(6.0 / lay.in_features)
                    lay.weight.uniform_(-bound, bound)

    def features(self, x):
        for i, lay in enumerate(self.layers):
            x = lay(x)
            if self.act == "sin":
                x = torch.sin(self.w0 * x) if i == 0 else torch.sin(x)
            else:
                x = torch.tanh(x)
        return x

    def forward(self, x):
        return self.out(self.features(x))


class Surrogate:
    """Trained network plus the scalings and the mode sum."""

    def __init__(self, net, lo, hi, mean, std, n_modes):
        self.net, self.n = net, n_modes
        self.lo, self.hi = torch.as_tensor(lo), torch.as_tensor(hi)
        self.mean, self.std = torch.as_tensor(mean), torch.as_tensor(std)

    def constants(self, theta):
        """theta (B,3) -> complex S (B,M) and mode strength S^1.5 e (B,M)."""
        y = self.net(features(theta, self.lo, self.hi)) * self.std + self.mean
        return unpack(y, self.n)

    def field(self, theta, d):
        """theta (B,3), d (D,) or (B,D) in km -> complex field (B,D)."""
        s, lam = self.constants(theta)
        return mode_sum(s, lam, theta[:, 2], d)

    @torch.no_grad()
    def field_np(self, theta, d, chunk=65536):
        theta = torch.as_tensor(np.atleast_2d(theta))
        d = torch.as_tensor(np.asarray(d, float))
        out = [self.field(theta[i:i + chunk], d) for i in range(0, len(theta), chunk)]
        return torch.cat(out).numpy()

    def save(self, path, meta):
        torch.save(dict(state=self.net.state_dict(), lo=self.lo, hi=self.hi, mean=self.mean,
                        std=self.std, n_modes=self.n, meta=meta), path)

    @staticmethod
    def load(path):
        ck = torch.load(path, weights_only=False)
        m = ck["meta"]
        net = Net(4 * ck["n_modes"], m["width"], m["depth"], m["act"])
        net.load_state_dict(ck["state"])
        net.eval()
        return Surrogate(net, ck["lo"], ck["hi"], ck["mean"], ck["std"], ck["n_modes"])


def unpack(y, n):
    """Network output -> S_n and mode strength S_n^1.5 e_n.  The principal
    square root keeps Re(S) >= 0, and Im(S) is kept non-negative so that a
    mode can never grow with distance, whatever the network predicts."""
    lam = torch.complex(y[:, :n], y[:, n:2 * n])
    exc = torch.complex(y[:, 2 * n:3 * n], y[:, 3 * n:4 * n])
    s = torch.sqrt(lam)
    s = torch.complex(s.real, torch.relu(s.imag))
    return s, s**1.5 * exc


def mode_sum(s, strength, f, d):
    k0 = (2.0 * np.pi * f / C_KM)[:, None, None]
    d = d if d.ndim == 2 else d[None, :].expand(len(s), -1)
    ph = torch.exp(1j * k0 * (s[:, None, :] - 1.0) * d[:, :, None])
    return (strength[:, None, :] * ph).sum(-1) / torch.sqrt(A_EARTH * torch.sin(d / A_EARTH))


def envelope(s, strength, f, d):
    """Sum of mode magnitudes: a smooth scale for the field, free of nulls."""
    k0 = (2.0 * np.pi * f / C_KM)[:, None, None]
    d = d if d.ndim == 2 else d[None, :].expand(len(s), -1)
    a = torch.exp(-k0 * s.imag[:, None, :] * d[:, :, None])
    return (strength.abs()[:, None, :] * a).sum(-1) / torch.sqrt(A_EARTH * torch.sin(d / A_EARTH))


def sensitivity_weights(y, theta, std, n, d_amp=1000.0, d_phase=2500.0):
    """Weights that turn errors of the standardized network outputs into the
    relative field error they cause (to first order).  For mode n with share
    A_n of the field at d_amp, an error dS^2 shifts the phase by
    k0 d dS^2 / (2 S), and an error de changes the field by de / e."""
    lam = torch.complex(y[:, :n], y[:, n:2 * n])
    exc = torch.complex(y[:, 2 * n:3 * n], y[:, 3 * n:4 * n])
    s = torch.sqrt(lam)
    k0 = (2.0 * np.pi * theta[:, 2] / C_KM)[:, None]
    amp = (s**1.5 * exc).abs() * torch.exp(-k0 * s.imag * d_amp)
    share2 = (amp / amp.sum(1, keepdim=True)) ** 2
    w_lam = share2 * (k0 * d_phase / (2.0 * s.abs())) ** 2
    w_exc = share2 / exc.abs() ** 2
    w = torch.cat([w_lam, w_lam, w_exc, w_exc], dim=1) * std[None, :] ** 2
    return w.clamp(min=1e-6)


def field_errors(sur, theta, y_field, d_ref):
    """Amplitude (dB) and phase (deg) error of the neural copy on stored fields."""
    nd = len(d_ref)
    e_true = y_field[:, :nd] + 1j * y_field[:, nd:]
    e_pred = sur.field_np(theta, d_ref)
    da = 20.0 * np.log10(np.abs(e_pred) / np.abs(e_true))
    dp = np.degrees(np.angle(e_pred / e_true))
    rel = np.abs(e_pred - e_true) / np.abs(e_true)
    return da, dp, rel


def summarize(name, a):
    a = np.abs(a).ravel()
    return {"quantity": name, "median": float(np.median(a)), "p95": float(np.percentile(a, 95)),
            "p99": float(np.percentile(a, 99)), "max": float(a.max())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--act", default="tanh")
    ap.add_argument("--width", type=int, default=128)
    ap.add_argument("--depth", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=600)
    ap.add_argument("--lbfgs", type=int, default=1500)
    ap.add_argument("--n_train", type=int, default=32768)
    ap.add_argument("--mu", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--tag", default="tanh")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)

    ds = np.load("results/dataset.npz")
    n = int(ds["n_modes"])
    d_ref = ds["d_ref"]
    th = torch.as_tensor(ds["theta_train"][:args.n_train])
    y = torch.as_tensor(ds["y_train"][:args.n_train, :4 * n])
    lo, hi = torch.as_tensor(ds["box_lo"]), torch.as_tensor(ds["box_hi"])
    mean, std = y.mean(0), y.std(0)
    x = features(th, lo, hi)
    yn = (y - mean) / std
    w = sensitivity_weights(y, th, std, n)
    s_t, lam_t = unpack(y, n)

    net = Net(4 * n, args.width, args.depth, args.act)
    sur = Surrogate(net, lo, hi, mean, std, n)
    gen = torch.Generator().manual_seed(args.seed)
    log = []
    t0 = time.time()

    # stage 1: regression on the mode constants, weighted by field sensitivity
    opt = torch.optim.Adam(net.parameters(), lr=2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs, eta_min=1e-5)
    bs = args.batch
    for ep in range(args.epochs):
        perm = torch.randperm(len(x), generator=gen)
        tot = 0.0
        for i in range(0, len(x), bs):
            idx = perm[i:i + bs]
            opt.zero_grad()
            loss = (w[idx] * (net(x[idx]) - yn[idx]) ** 2).sum(1).mean()
            loss.backward()
            opt.step()
            tot += loss.item() * len(idx)
        sched.step()
        if ep % 25 == 0 or ep == args.epochs - 1:
            print("adam %4d  const %.3e  %.0fs" % (ep, tot / len(x), time.time() - t0), flush=True)
            log.append(("adam", ep, tot / len(x), time.time() - t0))

    # stage 2: full-batch polish on the field itself at fixed random distances
    d_fix = 800.0 + 3200.0 * torch.rand(len(x), 12, generator=gen)
    with torch.no_grad():
        e_fix = mode_sum(s_t, lam_t, th[:, 2], d_fix)
        env_fix = envelope(s_t, lam_t, th[:, 2], d_fix)

    def loss_full():
        out = net(x)
        l_const = (w * (out - yn) ** 2).sum(1).mean()
        s_p, lam_p = unpack(out * std + mean, n)
        e_p = mode_sum(s_p, lam_p, th[:, 2], d_fix)
        l_field = ((e_p - e_fix).abs() ** 2 / env_fix**2).mean()
        return l_field + args.mu * l_const, l_field, l_const

    opt = torch.optim.LBFGS(net.parameters(), lr=1.0, max_iter=25, history_size=50,
                            line_search_fn="strong_wolfe", tolerance_grad=1e-14, tolerance_change=1e-16)
    for it in range(args.lbfgs // 25):
        def closure():
            opt.zero_grad()
            loss, _, _ = loss_full()
            loss.backward()
            return loss
        opt.step(closure)
        with torch.no_grad():
            loss, lf, lc = loss_full()
        print("lbfgs %5d  field %.3e  const %.3e  %.0fs" % ((it + 1) * 25, lf.item(), lc.item(), time.time() - t0), flush=True)
        log.append(("lbfgs", (it + 1) * 25, lf.item(), lc.item(), time.time() - t0))
        if (it + 1) % 4 == 0:
            sur.save("results/surrogate_%s.pt" % args.tag, vars(args))

    net.eval()
    sur.save("results/surrogate_%s.pt" % args.tag, vars(args))
    da, dp, rel = field_errors(sur, ds["theta_test"], ds["y_test"][:, 4 * n:], d_ref)
    res = dict(args=vars(args), train_time_s=time.time() - t0, log=log,
               test=[summarize("amplitude error (dB)", da), summarize("phase error (deg)", dp),
                     summarize("relative field error", rel)])
    json.dump(res, open("results/surrogate_%s.json" % args.tag, "w"), indent=1)
    for r in res["test"]:
        print(r)


if __name__ == "__main__":
    main()
