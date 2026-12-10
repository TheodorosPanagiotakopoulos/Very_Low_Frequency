"""Shared tools for the first test on recorded signals (Arecibo, 3 August 2017)."""
import paths  # folders of this repository
import json

import numpy as np
from scipy.interpolate import RegularGridInterpolator

RD = paths.OUT
SIG_A, SIG_P = 0.2, 1.3            # dB and degrees, the noise level of the simulations
GAP = (14.47, 14.71)               # five minute bins that touch the data gap are dropped

# Published path averaged values, read from Figure 7 of Thomson, Clilverd and Rodger (2014),
# NAU (Puerto Rico) to St. John's (Canada), June 2013: zenith angle, h' (km), beta (1/km).
PUB_PM = np.array([[0, 70.4, 0.435], [9, 70.5, 0.430], [12.5, 70.6, 0.430], [25, 71.1, 0.420], [38, 71.9, 0.405],
                   [51.5, 73.1, 0.370], [58, 74.3, 0.345], [64.5, 75.3, 0.320], [71, 77.0, 0.287], [77, 78.5, 0.265],
                   [83.5, 79.9, 0.237]])
PUB_AM = np.array([[0, 70.4, 0.435], [9, 70.5, 0.430], [19, 70.5, 0.430], [31.5, 71.4, 0.415], [44.5, 72.7, 0.383],
                   [58, 74.7, 0.329], [64.5, 76.0, 0.296], [71, 77.2, 0.270]])


def pub(chi, morning):
    t = PUB_AM if morning else PUB_PM
    return float(np.interp(chi, t[:, 0], t[:, 1])), float(np.interp(chi, t[:, 0], t[:, 2]))


def wrap(x):
    return (np.asarray(x) + 180.0) % 360.0 - 180.0


def series(k):
    S = np.load(RD + "day_series.npz", allow_pickle=True)
    return {q.split("__")[1]: S[q] for q in S.files if q.startswith(k + "__")}


class FieldGrid:
    """Complex field at the receiver on a grid of uniform profiles (LWPC phase convention)."""

    def __init__(self, hp, be, E):
        self.hp, self.be = hp, be
        E = np.array(E, dtype=complex)
        bad = ~np.isfinite(E)
        for i, j in zip(*np.where(bad)):
            nb = [E[ii, j] for ii in (i - 1, i + 1) if 0 <= ii < len(hp) and np.isfinite(E[ii, j])]
            E[i, j] = np.mean(nb) if nb else np.nan
        self.fr = RegularGridInterpolator((hp, be), E.real, method="linear", bounds_error=False, fill_value=np.nan)
        self.fi = RegularGridInterpolator((hp, be), E.imag, method="linear", bounds_error=False, fill_value=np.nan)

    @classmethod
    def lwpc(cls, tx):
        g = np.load(RD + "grid_%s.npz" % tx)
        return cls(g["hp"], g["beta"], 10 ** (g["amp_db"] / 20.0) * np.exp(1j * np.deg2rad(g["phase_deg"])))

    @classmethod
    def own(cls):
        g = np.load(RD + "grid_own_NAA.npz")
        return cls(g["hp"], g["beta"], g["E"])

    def field(self, h, b):
        pts = np.stack(np.broadcast_arrays(np.asarray(h, float), np.asarray(b, float)), axis=-1)
        return self.fr(pts) + 1j * self.fi(pts)

    def at(self, h, b):
        return complex(np.asarray(self.field(h, b)).ravel()[0])


def invert(grid, t, dA, dP, ok, iref, anchor, hf, bf, sig_a=SIG_A, sig_p=SIG_P, win=(1.5, 0.06)):
    """Grid posterior of (h', beta) at each time from the change of amplitude and phase since the
    reference time.  The solution is followed outward from the reference time inside a window
    around the previous step.  Columns: best h', best beta, 5% and 95% of h', 5% and 95% of beta, chi2."""
    HH, BB = np.meshgrid(hf, bf, indexing="ij")
    Rm = grid.field(HH, BB) / grid.at(*anchor)
    mA = 20 * np.log10(np.abs(Rm)); mP = np.rad2deg(np.angle(Rm))
    n = len(t); res = np.full((n, 7), np.nan)

    def q(x, ww, p):
        cdf = np.cumsum(ww) / ww.sum()
        return float(np.interp(p, cdf, x))
    for order in (range(iref, n), range(iref, -1, -1)):
        prev = anchor
        for i in order:
            if not ok[i]:
                continue
            chi2 = ((mA - dA[i]) / sig_a) ** 2 + (wrap(mP - dP[i]) / sig_p) ** 2
            box = (np.abs(HH - prev[0]) <= win[0]) & (np.abs(BB - prev[1]) <= win[1]) & np.isfinite(chi2)
            c = np.where(box, chi2, np.inf)
            k = np.unravel_index(np.argmin(c), c.shape)
            w = np.exp(-0.5 * (c - c[k]))
            wh, wb = w.sum(axis=1), w.sum(axis=0)
            res[i] = [hf[k[0]], bf[k[1]], q(hf, wh, 0.05), q(hf, wh, 0.95), q(bf, wb, 0.05), q(bf, wb, 0.95), c[k]]
            prev = (hf[k[0]], bf[k[1]])
    return res


def law_from(res, chi, sel):
    """Mean h' and beta in bins of 3 degrees of the path mean zenith angle."""
    s = sel & (chi <= 78.0) & np.isfinite(res[:, 0])
    o = np.argsort(chi[s]); c = chi[s][o]; h = res[s, 0][o]; b = res[s, 1][o]
    edges = np.arange(12.0, 81.0, 3.0); cc, hh, bb = [], [], []
    for e0, e1 in zip(edges[:-1], edges[1:]):
        k = (c >= e0) & (c < e1)
        if k.sum():
            cc.append(c[k].mean()); hh.append(h[k].mean()); bb.append(b[k].mean())
    return np.array(cc), np.array(hh), np.array(bb)


def model_change(amp_db, phase_deg, iref):
    E = 10 ** (np.asarray(amp_db) / 20.0) * np.exp(1j * np.deg2rad(phase_deg))
    R = E / E[iref]
    mP = np.rad2deg(np.unwrap(np.angle(R)))
    return 20 * np.log10(np.abs(R)), mP - mP[iref]


def day_mask(tx, d, chimax=78.0):
    C = np.load(RD + "chi_paths.npz")
    cmx = np.array([C[tx][np.argmin(np.abs(C["T"] - x))].max() for x in d["t"]])
    good = np.isfinite(d["dA_both"]) & np.isfinite(d["dP_both"]) & ~((d["t"] > GAP[0]) & (d["t"] < GAP[1])) & (cmx <= chimax)
    return good, cmx


def rms(x):
    return float(np.sqrt(np.mean(np.asarray(x) ** 2)))


def dump(obj, name):
    with open(RD + name, "w") as fh:
        json.dump(obj, fh, indent=1)
