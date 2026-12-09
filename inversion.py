"""Inversion of VLF amplitude and phase for the two profile numbers h' and beta.

The posterior over (h', beta) is computed on a grid with a uniform prior over
the range of the neural copy.  A coarse grid finds where the probability is,
then the grid zooms in until the peak is resolved.  With two unknowns this is
exact up to grid resolution and it handles several peaks, so the error bars
do not rest on a Gaussian approximation.
"""
import numpy as np

DB = 20.0 / np.log(10.0)
LN_N0 = np.log(1.43e13)

HP_LO, HP_HI = 58.0, 90.0
BETA_LO, BETA_HI = 0.25, 0.70


def ln_density(z, hp, beta):
    """Natural log of the Wait electron density (m^-3)."""
    return LN_N0 - 0.15 * hp + (beta - 0.15) * (z - hp)


class Inverter:
    def __init__(self, sur, freqs, dists, coarse=(0.1, 0.005)):
        self.sur = sur
        self.freqs = np.asarray(freqs, float)
        self.dists = np.asarray(dists, float)
        self.hp_c = np.arange(HP_LO, HP_HI + 1e-9, coarse[0])
        self.be_c = np.arange(BETA_LO, BETA_HI + 1e-9, coarse[1])
        hh, bb = np.meshgrid(self.hp_c, self.be_c, indexing="ij")
        self.model_c = self.model(hh.ravel(), bb.ravel(), np.arange(len(self.freqs)))
        self.hh_c, self.bb_c = hh.ravel(), bb.ravel()

    def model(self, hp, beta, f_idx):
        """Field of the neural copy, shape (n, len(f_idx), n_dist)."""
        n = len(hp)
        out = np.empty((n, len(f_idx), len(self.dists)), complex)
        for j, fi in enumerate(f_idx):
            th = np.column_stack([hp, beta, np.full(n, self.freqs[fi])])
            out[:, j, :] = self.sur.field_np(th, self.dists)
        return out

    @staticmethod
    def loglike(model, obs, sig_a, sig_p, amp_only=False):
        r = np.log(model / obs[None])
        chi2 = ((r.real * DB / sig_a) ** 2).sum(axis=(1, 2))
        if not amp_only:
            chi2 = chi2 + ((np.degrees(r.imag) / sig_p) ** 2).sum(axis=(1, 2))
        return -0.5 * chi2

    def invert(self, obs, f_idx, d_idx, sig_a, sig_p, amp_only=False, n_fine=49,
               max_zoom=4, truth=None):
        """obs: complex (F, R) for the selected frequencies and receivers.
        Returns the posterior summary and the final grid with its model values."""
        f_idx, d_idx = np.asarray(f_idx), np.asarray(d_idx)
        hp, be = self.hp_c, self.be_c
        mod = self.model_c[:, f_idx][:, :, d_idx]
        ll = self.loglike(mod, obs, sig_a, sig_p, amp_only).reshape(len(hp), len(be))
        zooms = 0
        while True:
            ii, jj = self._significant(ll)
            resolved = (ii[-1] - ii[0] >= 16) and (jj[-1] - jj[0] >= 16)
            if resolved or zooms >= max_zoom:
                break
            dh, db = hp[1] - hp[0], be[1] - be[0]
            h0, h1 = max(HP_LO, hp[ii[0]] - dh), min(HP_HI, hp[ii[-1]] + dh)
            b0, b1 = max(BETA_LO, be[jj[0]] - db), min(BETA_HI, be[jj[-1]] + db)
            hp, be = np.linspace(h0, h1, n_fine), np.linspace(b0, b1, n_fine)
            hh, bb = np.meshgrid(hp, be, indexing="ij")
            mod = self.model(hh.ravel(), bb.ravel(), f_idx)[:, :, d_idx]
            ll = self.loglike(mod, obs, sig_a, sig_p, amp_only).reshape(n_fine, n_fine)
            zooms += 1
        res = self.summarize(hp, be, ll, truth)
        res.update(zooms=zooms, resolved=bool(resolved))
        return res, dict(hp=hp, be=be, mod=mod)

    @staticmethod
    def _significant(ll):
        sig = ll > ll.max() - 12.5
        return np.nonzero(sig.any(axis=1))[0], np.nonzero(sig.any(axis=0))[0]

    def reinvert(self, cache, obs, f_idx, d_idx, sig_a, sig_p, amp_only=False, truth=None):
        """Posterior for slightly changed observations on the grid of a previous
        inversion.  Falls back to a full inversion if the peak left the grid."""
        hp, be = cache["hp"], cache["be"]
        ll = self.loglike(cache["mod"], obs, sig_a, sig_p, amp_only).reshape(len(hp), len(be))
        ii, jj = self._significant(ll)
        inside = ((ii[0] > 0 or hp[0] <= HP_LO) and (ii[-1] < len(hp) - 1 or hp[-1] >= HP_HI)
                  and (jj[0] > 0 or be[0] <= BETA_LO) and (jj[-1] < len(be) - 1 or be[-1] >= BETA_HI))
        if not inside or (ii[-1] - ii[0] < 8) or (jj[-1] - jj[0] < 8):
            return self.invert(obs, f_idx, d_idx, sig_a, sig_p, amp_only, truth=truth)[0]
        res = self.summarize(hp, be, ll, truth)
        res.update(zooms=-1, resolved=True)
        return res

    @staticmethod
    def summarize(hp, be, ll, truth=None):
        hh, bb = np.meshgrid(hp, be, indexing="ij")
        w = np.exp(ll - ll.max()).ravel()
        w /= w.sum()
        hh, bb = hh.ravel(), bb.ravel()
        k = np.argmax(w)
        res = dict(hp_mean=np.sum(w * hh), beta_mean=np.sum(w * bb), hp_map=hh[k], beta_map=bb[k],
                   e_beta_hp=np.sum(w * bb * hh), chi2_min=-2.0 * ll.max())
        res["hp_std"] = np.sqrt(np.sum(w * (hh - res["hp_mean"]) ** 2))
        res["beta_std"] = np.sqrt(np.sum(w * (bb - res["beta_mean"]) ** 2))
        quantities = {"hp": hh, "beta": bb, "lnN65": ln_density(65.0, hh, bb),
                      "lnN85": ln_density(85.0, hh, bb)}
        for name, g in quantities.items():
            v, cw = Inverter.cdf(g, w)
            res[name + "_q05"], res[name + "_q50"], res[name + "_q95"] = np.interp([0.05, 0.5, 0.95], cw, v)
            if name.startswith("lnN"):
                res[name + "_mean"] = np.sum(w * g)
            if truth is not None and name in truth:
                res[name + "_pit"] = float(np.interp(truth[name], v, cw, left=0.0, right=1.0))
        return res

    @staticmethod
    def cdf(values, weights):
        """Cumulative distribution of weighted values, taken at the middle of each
        weight.  Equal values are merged first.  For h' and beta, where every grid
        value occurs many times, this gives the exact marginal distribution, and
        the result does not depend on the order in which a sort leaves equal values
        (that order differs between processors)."""
        v, inv = np.unique(values, return_inverse=True)
        wv = np.bincount(inv.ravel(), weights=weights, minlength=len(v))
        return v, np.cumsum(wv) - 0.5 * wv


def profile_estimate(z, res):
    """Posterior mean of ln N(z) for the Wait model: it is linear in z."""
    return LN_N0 + (res["beta_mean"] - 0.15) * z - res["e_beta_hp"]


def add_noise(e, sig_a, sig_p, rng):
    """Gaussian noise on amplitude (dB) and phase (deg)."""
    da = rng.normal(0.0, sig_a, e.shape)
    dp = rng.normal(0.0, sig_p, e.shape)
    return e * 10.0 ** (da / 20.0) * np.exp(1j * np.radians(dp))
