"""Figure of the first test on recorded signals (Arecibo, 3 August 2017).

Usage:  python3 make_fig4.py [output.png]
Reads the files written by summary_numbers.py, run_chi.py and the day series.
Plain matplotlib, no other tools needed.
"""
import paths  # folders of this repository
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, paths.CODE)
import rd_tools as R

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "TeX Gyre Termes", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 9, "axes.linewidth": 0.8,
    "xtick.direction": "out", "ytick.direction": "out", "xtick.major.width": 0.8, "ytick.major.width": 0.8,
    "xtick.major.size": 3.5, "ytick.major.size": 3.5, "legend.frameon": False,
    "savefig.dpi": 600, "savefig.bbox": "standard",
})
BLUE, VERM, GREEN, BLACK = "#0072B2", "#D55E00", "#009E73", "#000000"
HFIG = 2.25
LAB, TICK, LEG = 9, 8.5, 7.5
ADJ = dict(left=0.078, right=0.988, bottom=0.195, top=0.955, wspace=0.40)


def draw(path):
    F = np.load(R.RD + "inv_NAA_final.npz")
    tN, chiN, okN, amN, RL = F["t"], F["chi"], F["ok"], F["morning"], F["RL"]
    D = {k: R.series(k) for k in ("NAA", "NML", "NPM")}
    C = {k: np.load(R.RD + "chi_%s.npz" % k) for k in ("NAA", "NML", "NPM")}
    GOOD = {k: R.day_mask(k, D[k])[0] for k in D}

    fig, axs = plt.subplots(1, 3, figsize=(6.5, HFIG))
    fig.subplots_adjust(**ADJ)
    ax = axs[0]                                           # (a) NAA record and the forward test
    g = GOOD["NAA"]; d = D["NAA"]
    ax.axhline(0.0, color="0.45", lw=0.9, ls=":", label="LWPC default")
    ax.plot(d["t"], np.where(g, d["dA_both"], np.nan), "-", color=BLACK, lw=1.1, label="measured")
    mA, _ = R.model_change(C["NAA"]["pub_amp"], C["NAA"]["pub_phase"], int(d["iref"]))
    k = np.where(g)[0][::7]
    ax.plot(d["t"][k], mA[k], "o", ms=3.2, mfc="white", mec=VERM, mew=0.8, label="published profiles")
    h, l = ax.get_legend_handles_labels()
    ax.legend([h[i] for i in (1, 2, 0)], [l[i] for i in (1, 2, 0)], loc="lower center", fontsize=LEG, handlelength=1.8,
              handletextpad=0.4, borderaxespad=0.3, labelspacing=0.25)
    ax.set_xlim(10.6, 22.5); ax.set_xticks([12, 14, 16, 18, 20, 22])
    ax.set_ylim(-7.6, 0.9); ax.set_yticks([-6, -4, -2, 0])
    ax.set_xlabel("time (h UT)", fontsize=LAB, labelpad=1.5)
    ax.set_ylabel("amplitude change (dB)", fontsize=LAB, labelpad=2)

    ax = axs[1]                                           # (b) retrieved height against published values
    for sel, col, ls, lab in ((amN, BLUE, "-", "inversion, morning"), (~amN, GREEN, "-.", "inversion, afternoon")):
        s = okN & sel & (chiN <= 76.0); o = np.argsort(chiN[s])
        ax.fill_between(chiN[s][o], RL[s, 2][o], RL[s, 3][o], color=col, alpha=0.22, lw=0)
        ax.plot(chiN[s][o], RL[s, 0][o], ls, color=col, lw=1.2, label=lab)
    pa, pp = R.PUB_AM[1:], R.PUB_PM[1:]
    pp = pp[pp[:, 0] <= 78]
    ax.plot(pa[:, 0], pa[:, 1], "D", ms=3.2, mfc="white", mec=BLUE, mew=0.8, label="published, morning")
    ax.plot(pp[:, 0], pp[:, 1], "o", ms=3.4, mfc="white", mec=GREEN, mew=0.8, label="published, afternoon")
    ax.legend(loc="upper left", fontsize=LEG, handlelength=1.9, handletextpad=0.4, borderaxespad=0.3, labelspacing=0.22)
    ax.set_xlim(5, 80); ax.set_xticks([10, 30, 50, 70])
    ax.set_ylim(69.8, 79.2); ax.set_yticks([70, 72, 74, 76, 78])
    ax.set_xlabel("solar zenith angle (deg)", fontsize=LAB, labelpad=1.5)
    ax.set_ylabel(r"$h'$ (km)", fontsize=LAB, labelpad=2)

    ax = axs[2]                                           # (c) two transmitters held out
    ax.axhline(0.0, color="0.45", lw=0.9, ls=":")
    for k_, col, mk in (("NML", BLUE, "o"), ("NPM", VERM, "D")):
        d = D[k_]; g = GOOD[k_]
        ax.plot(d["t"], np.where(g, d["dA_both"], np.nan), "-", color=col, lw=1.1, label=k_ + " measured")
        mA, _ = R.model_change(C[k_]["ret_amp"], C[k_]["ret_phase"], int(d["iref"]))
        kk = np.where(g)[0][::5]
        ax.plot(d["t"][kk], mA[kk], mk, ms=3.2, mfc="white", mec=col, mew=0.8, label=k_ + " predicted")
    ax.legend(loc="lower center", fontsize=LEG, handlelength=1.8, handletextpad=0.4, borderaxespad=0.3, labelspacing=0.22,
              bbox_to_anchor=(0.47, 0.0))
    ax.set_xlim(14.4, 22.4); ax.set_xticks([15, 17, 19, 21])
    ax.set_ylim(-4.6, 0.6); ax.set_yticks([-4, -3, -2, -1, 0])
    ax.set_xlabel("time (h UT)", fontsize=LAB, labelpad=1.5)
    ax.set_ylabel("amplitude change (dB)", fontsize=LAB, labelpad=2)

    for ax, letter in zip(axs, "abc"):
        ax.tick_params(labelsize=TICK, pad=2)
        ax.text(-0.27, 0.94, letter, transform=ax.transAxes, fontsize=10, fontweight="bold", ha="left", va="bottom")

    # Methods: fig4_realdata.png
    # 1. Data. Public narrowband records of the Arecibo receiver on 3 August 2017 (two loop antennas, 1 s values). One minute medians, the two antennas combined with one fixed complex weight, five minute medians, change relative to midday. Only times when the whole path is sunlit with a solar zenith angle below 78 degrees.
    # 2. Panel a. NAA at 24.0 kHz. Line, measured change of amplitude. Circles, LWPC on the real path (its ground map and magnetic field) with the published profiles of Thomson, Clilverd and Rodger (2014, Figure 7) following the local solar zenith angle. Dotted line, the default day model of LWPC, which does not change through the day.
    # 3. Panel b. Height h' retrieved from the NAA record at each five minute step (grid posterior over h' and beta from the change of amplitude and phase since midday, LWPC as forward model, one profile along the path, midday fixed at the published value). Bands are the 5 to 95 percent range for a noise of 0.2 dB and 1.3 degrees. Markers are the published values.
    # 4. Panel c. NML at 25.2 kHz and NPM at 21.4 kHz, which were not used in the inversion. Lines, measured. Markers, LWPC with the profile law retrieved from NAA following the local solar zenith angle. Dotted line, the default day model of LWPC.
    fig.savefig(path)
    plt.close(fig)
    return path


if __name__ == "__main__":
    print(draw(sys.argv[1] if len(sys.argv) > 1 else "fig4_realdata.png"))
