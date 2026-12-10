"""Figure with three panels, version with three days at Arecibo and one day at PARI.

Usage:  python3 make_fig4_days.py [output.png]
Reads the files written by summary_numbers2.py and run_chi3.py and the day series.
Plain matplotlib, no other tools needed.
"""
import paths  # folders of this repository
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, paths.CODE)
import rd_multi as RM
import rd_tools as R

STYLE = {
    "font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "TeX Gyre Termes", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 9, "axes.linewidth": 0.8,
    "xtick.direction": "out", "ytick.direction": "out", "xtick.major.width": 0.8, "ytick.major.width": 0.8,
    "xtick.major.size": 3.5, "ytick.major.size": 3.5, "legend.frameon": False,
    "savefig.dpi": 600, "savefig.bbox": "standard",
}
BLUE, VERM, GREEN, BLACK, GREY = "#0072B2", "#D55E00", "#009E73", "#000000", "0.45"
DARK, PURPLE = "0.22", "#AA4499"
HFIG = 2.25
LAB, TICK, LEG = 9, 8.5, 7.5
ADJ = dict(left=0.078, right=0.988, bottom=0.195, top=0.955, wspace=0.40)
DAYS = (("AO_20170801", "1 August", BLUE, "-"), ("AO_20170802", "2 August", GREEN, "-."), ("AO_20170803", "3 August", VERM, "--"))
PARI = "PA_20170803"
# signals held out of the inversion: (data set, transmitter, law used for the prediction)
HELD_TX = [(tag, tx, tag) for tag, _, _, _ in DAYS for tx in ("NML", "NPM")]
HELD_RX = [(PARI, tx, "AO_20170803") for tx in ("NAA", "NML", "NPM")]


def prediction(tag, tx, law):
    """Measured and predicted change since the reference time, at the scored five minute values."""
    d = RM.load_series(tag)[tx]
    c = np.load(RM.RD + "chi3_%s_%s_%s.npz" % (tag, tx, law))
    mA, mP = RM.model_change(c["amp"], c["phase"], int(d["iref"]))
    g = d["good"].astype(bool) & (d["chi_max"] <= 78.0) & np.isfinite(mA) & np.isfinite(mP)
    return d["t"], d["dA"], RM.wrap(d["dP"]), mA, RM.wrap(mP), g


def pooled(cases):
    X = {"A": [], "P": []}; Y = {"A": [], "P": []}
    for tag, tx, law in cases:
        t, dA, dP, mA, mP, g = prediction(tag, tx, law)
        X["A"].append(dA[g]); Y["A"].append(mA[g]); X["P"].append(dP[g]); Y["P"].append(mP[g])
    return {k: np.concatenate(v) for k, v in X.items()}, {k: np.concatenate(v) for k, v in Y.items()}


def draw(path, close=True):
    plt.rcParams.update(STYLE)
    F = np.load(RM.RD + "inv_days_final.npz")
    fig, axs = plt.subplots(1, 3, figsize=(6.5, HFIG))
    fig.subplots_adjust(**ADJ)

    ax = axs[0]                                           # (a) height on three days against the zenith angle
    for tag, lab, col, ls in DAYS:
        chi, ok, am, res = F[tag + "__chi"], F[tag + "__ok"].astype(bool), F[tag + "__morning"].astype(bool), F[tag + "__res"]
        s = ok & (chi <= 76.0) & np.isfinite(res[:, 0])
        x = np.where(am, -chi, chi)
        o = np.argsort(x[s])
        ax.fill_between(x[s][o], res[s, 2][o], res[s, 3][o], color=col, alpha=0.18, lw=0)
        ax.plot(x[s][o], res[s, 0][o], ls, color=col, lw=1.15, label=lab)
    pa, pp = R.PUB_AM[1:], R.PUB_PM[1:]
    pa, pp = pa[pa[:, 0] <= 78], pp[pp[:, 0] <= 78]
    ax.plot(np.r_[-pa[::-1, 0], pp[:, 0]], np.r_[pa[::-1, 1], pp[:, 1]], "o", ms=3.3, mfc="white", mec=BLACK, mew=0.8, label="published", zorder=5)
    ax.legend(loc="upper center", fontsize=LEG, handlelength=2.0, handletextpad=0.4, borderaxespad=0.3, labelspacing=0.22)
    ax.set_xlim(-82, 82); ax.set_xticks([-60, -30, 0, 30, 60]); ax.set_xticklabels(["60", "30", "0", "30", "60"])
    ax.set_ylim(69.8, 79.6); ax.set_yticks([70, 72, 74, 76, 78])
    ax.text(0.03, 0.035, "morning", transform=ax.transAxes, fontsize=LEG, ha="left", va="bottom", color="0.25")
    ax.text(0.97, 0.035, "afternoon", transform=ax.transAxes, fontsize=LEG, ha="right", va="bottom", color="0.25")
    ax.set_xlabel("solar zenith angle (deg)", fontsize=LAB, labelpad=1.5)
    ax.set_ylabel(r"$h'$ (km)", fontsize=LAB, labelpad=2)

    Xt, Yt = pooled(HELD_TX); Xr, Yr = pooled(HELD_RX)
    for ax, q, lim, ticks, unit in ((axs[1], "A", (-4.4, 1.0), [-4, -3, -2, -1, 0, 1], "dB"), (axs[2], "P", (-24.0, 7.0), [-20, -10, 0], "deg")):
        l1, = ax.plot(lim, lim, "-", color=GREY, lw=0.8, zorder=1)       # (b), (c) everything held out
        l0 = ax.axhline(0.0, color=GREY, lw=0.9, ls=":", zorder=1)
        m1, = ax.plot(Xt[q], Yt[q], "o", ms=2.5, mfc="none", mec=DARK, mew=0.55, zorder=3)
        m2, = ax.plot(Xr[q], Yr[q], "D", ms=2.3, mfc="none", mec=PURPLE, mew=0.6, zorder=4)
        ax.set_xlim(*lim); ax.set_ylim(*lim); ax.set_xticks(ticks); ax.set_yticks(ticks)
        ax.set_xlabel("measured %s change (%s)" % ("amplitude" if q == "A" else "phase", unit), fontsize=LAB, labelpad=1.5)
        ax.set_ylabel("predicted (%s)" % unit, fontsize=LAB, labelpad=2)
    axs[1].legend([m1, m2], ["transmitter held out", "receiver held out"], loc="upper left", fontsize=LEG, handlelength=0.9, handletextpad=0.3,
                  borderaxespad=0.25, labelspacing=0.22)
    axs[2].legend([l1, l0], ["exact", "LWPC default"], loc="upper left", fontsize=LEG, handlelength=1.7, handletextpad=0.4,
                  borderaxespad=0.25, labelspacing=0.22)

    for ax, letter in zip(axs, "abc"):
        ax.tick_params(labelsize=TICK, pad=2)
        ax.text(-0.27, 0.94, letter, transform=ax.transAxes, fontsize=10, fontweight="bold", ha="left", va="bottom")
    fig.savefig(path)
    if close:
        plt.close(fig)
        return path
    return fig


if __name__ == "__main__":
    print(draw(sys.argv[1] if len(sys.argv) > 1 else "fig4_realdata_days.png"))
