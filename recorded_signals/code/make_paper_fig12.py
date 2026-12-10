"""Figure 12 of the paper: first test on recorded signals (full page width, three panels).

Usage:  python3 make_paper_fig12.py [output.png]
Reads the files written by summary_numbers2.py, surrogate_naa.py and run_chi3.py and the day series.
Plain matplotlib, no other tools needed.  The size is 7.16 x 2.6 inches at 600 dpi (text width of the paper).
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
from make_fig4_days import HELD_RX, HELD_TX, pooled

# the look of the other figures of the paper (paper_figures.py)
STYLE = {
    "font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 10, "xtick.labelsize": 10, "ytick.labelsize": 10,
    "legend.fontsize": 8.5, "legend.frameon": False, "savefig.bbox": "standard", "savefig.dpi": 600,
    "axes.linewidth": 0.8, "lines.linewidth": 1.5, "patch.linewidth": 0.6,
    "xtick.direction": "out", "ytick.direction": "out",
    "xtick.major.size": 3.0, "ytick.major.size": 3.0, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
}
BLUE, VERM, GREEN, BLACK, GREY = "#0072B2", "#D55E00", "#009E73", "#000000", "#777777"
DARK, PURPLE = "0.22", "#AA4499"
WFIG, HFIG = 7.16, 2.6
LAB = 11
ADJ = dict(left=0.068, right=0.992, bottom=0.178, top=0.965, wspace=0.34)
DAYS = (("AO_20170801", "1 August", BLUE, "-"), ("AO_20170802", "2 August", GREEN, "-."), ("AO_20170803", "3 August", VERM, "--"))
SUR_DAY = "AO_20170802"


def draw(path, close=True):
    plt.rcParams.update(STYLE)
    F = np.load(RM.RD + "inv_days_final.npz")
    S = np.load(RM.RD + "inv_surrogate_naa.npz")
    fig, axs = plt.subplots(1, 3, figsize=(WFIG, HFIG))
    fig.subplots_adjust(**ADJ)

    ax = axs[0]                                           # (a) height on three days against the zenith angle
    for tag, lab, col, ls in DAYS:
        chi, ok, am, res = F[tag + "__chi"], F[tag + "__ok"].astype(bool), F[tag + "__morning"].astype(bool), F[tag + "__res"]
        s = ok & (chi <= 76.0) & np.isfinite(res[:, 0])
        x = np.where(am, -chi, chi)
        o = np.argsort(x[s])
        ax.fill_between(x[s][o], res[s, 2][o], res[s, 3][o], color=col, alpha=0.18, lw=0)
        ax.plot(x[s][o], res[s, 0][o], ls, color=col, lw=1.3, label=lab)
    chi, am = F[SUR_DAY + "__chi"], F[SUR_DAY + "__morning"].astype(bool)
    rs, ss = S[SUR_DAY + "__res"], S[SUR_DAY + "__sel"].astype(bool)
    x = np.where(am, -chi, chi)
    o = np.argsort(x[ss])
    ax.plot(x[ss][o], rs[ss, 0][o], "-", color=BLACK, lw=0.8, label="surrogate, 2 August", zorder=4)
    pa, pp = R.PUB_AM[1:], R.PUB_PM[1:]
    pa, pp = pa[pa[:, 0] <= 78], pp[pp[:, 0] <= 78]
    ax.plot(np.r_[-pa[::-1, 0], pp[:, 0]], np.r_[pa[::-1, 1], pp[:, 1]], "o", ms=3.6, mfc="white", mec=BLACK, mew=0.8, label="published", zorder=5)
    ax.legend(loc="upper center", handlelength=2.2, handletextpad=0.5, borderaxespad=0.3, labelspacing=0.22)
    ax.set_xlim(-82, 82); ax.set_xticks([-60, -30, 0, 30, 60]); ax.set_xticklabels(["60", "30", "0", "30", "60"])
    ax.set_ylim(69.8, 80.4); ax.set_yticks([70, 72, 74, 76, 78, 80])
    ax.text(0.03, 0.035, "morning", transform=ax.transAxes, fontsize=9, ha="left", va="bottom", color="0.25")
    ax.text(0.97, 0.035, "afternoon", transform=ax.transAxes, fontsize=9, ha="right", va="bottom", color="0.25")
    ax.set_xlabel("solar zenith angle (deg)", fontsize=LAB, labelpad=1.5)
    ax.set_ylabel(r"$h'$ (km)", fontsize=LAB, labelpad=2)

    Xt, Yt = pooled(HELD_TX); Xr, Yr = pooled(HELD_RX)
    for ax, q, lim, ticks, unit, name in ((axs[1], "A", (-4.4, 1.0), [-4, -3, -2, -1, 0, 1], "dB", "amplitude"),
                                          (axs[2], "P", (-24.0, 7.0), [-20, -10, 0], "deg", "phase")):
        l1, = ax.plot(lim, lim, "-", color=GREY, lw=0.8, zorder=1)       # (b), (c) every signal held out
        l0 = ax.axhline(0.0, color=GREY, lw=0.9, ls=":", zorder=1)
        m1, = ax.plot(Xt[q], Yt[q], "o", ms=2.7, mfc="none", mec=DARK, mew=0.55, zorder=3)
        m2, = ax.plot(Xr[q], Yr[q], "D", ms=2.5, mfc="none", mec=PURPLE, mew=0.6, zorder=4)
        ax.set_xlim(*lim); ax.set_ylim(*lim); ax.set_xticks(ticks); ax.set_yticks(ticks)
        ax.set_xlabel("measured change (%s)" % unit, fontsize=LAB, labelpad=1.5)
        ax.set_ylabel("predicted change (%s)" % unit, fontsize=LAB, labelpad=2)
        ax.text(0.97, 0.035, name, transform=ax.transAxes, fontsize=9, ha="right", va="bottom", color="0.25")
    axs[1].legend([m1, m2], ["transmitter held out", "receiver held out"], loc="upper left", handlelength=0.9, handletextpad=0.3,
                  borderaxespad=0.25, labelspacing=0.22)
    axs[2].legend([l1, l0], ["exact", "LWPC default"], loc="upper left", handlelength=1.9, handletextpad=0.5,
                  borderaxespad=0.25, labelspacing=0.22)

    for ax, letter in zip(axs, "abc"):
        ax.tick_params(pad=2)
        ax.text(-0.25, 0.945, letter, transform=ax.transAxes, fontsize=11, fontweight="bold", ha="left", va="bottom")
    fig.savefig(path)
    if close:
        plt.close(fig)
        return path
    return fig


if __name__ == "__main__":
    print(draw(sys.argv[1] if len(sys.argv) > 1 else "fig12_recorded.png"))
