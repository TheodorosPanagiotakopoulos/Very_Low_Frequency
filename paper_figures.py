"""The eleven figures of the paper, drawn from the files in results/.

Run after run_all.py:      python paper_figures.py
Add --show to see each figure on the screen as well.
The files go to paper_figures/ (3.5 x 2.5 inches at 600 dpi, as used in the paper).

Every figure follows the same plotting template, written out in full so that
each one can be changed on its own.
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import parallel  # one linear algebra thread per process; keep this before numpy
import numpy as np
import matplotlib
if "--show" not in sys.argv:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullFormatter

import flare as FL
from inversion import LN_N0
from make_truth import density_fun
from profiles import wait_density
from solver import wavenumber

R = os.path.join(HERE, "results")
OUT = os.path.join(HERE, "paper_figures")
os.makedirs(OUT, exist_ok=True)
SHOW = "--show" in sys.argv
BEST = "5 receivers, 3 frequencies"

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 10, "xtick.labelsize": 10, "ytick.labelsize": 10,
    "legend.fontsize": 9, "legend.frameon": False, "savefig.bbox": "standard",
    "axes.linewidth": 0.8, "lines.linewidth": 1.5, "patch.linewidth": 0.6,
    "xtick.major.size": 3.0, "ytick.major.size": 3.0, "xtick.major.width": 0.6, "ytick.major.width": 0.6})

state_l = 0.9
state_h = 3
m_left = 0.18
m_right = 0.98
m_bottom = 0.17
m_top = 0.99
plt_h = 2.5
plt_w = 3.5

BLUE, VERM, GREEN, BLACK, GREY = "#0072B2", "#D55E00", "#009E73", "#000000", "#777777"
CASES = (("day", (71.0, 0.39), BLUE, "-"), ("night", (85.0, 0.63), VERM, "--"), ("flare", (62.0, 0.50), GREEN, "-."))


def done(fig):
    """Show the figure when --show is given, then close it."""
    if SHOW:
        plt.show()
    plt.close(fig)


def recovered_ln_density(a, fields, z):
    """Posterior mean of ln N at the heights z (one row per case) from the saved inversion results."""
    beta_mean = a[:, fields.index("beta_mean")][:, None]
    e_beta_hp = a[:, fields.index("e_beta_hp")][:, None]
    return LN_N0 + (beta_mean - 0.15) * z - e_beta_hp


def altitude_errors():
    """Median density error (percent) against altitude for the inversions at 0.2 dB with the one run check.

    Returns the error against absolute altitude for day, night and flare (1,000 profiles of the assumed
    form), the error against altitude measured from the true h' for the assumed form and for the three
    kinds of stress profiles, and the error predicted for the profiles with a change of slope."""
    out = {}
    d = np.load(os.path.join(R, "exp_main.npz"), allow_pickle=True)
    fields = list(d["fields"])
    cases = list(np.load(os.path.join(R, "truth_main_cases.npy"), allow_pickle=True))
    key = "amp+phase|%s|0.2" % BEST
    a, idx = d[key][:, 1, :], d["idx|" + key]
    hp = np.array([cases[i]["hp"] for i in idx])
    be = np.array([cases[i]["beta"] for i in idx])
    reg = np.array([cases[i]["regime"] for i in idx])
    z_abs = np.arange(55.0, 95.01, 0.5)
    zz = np.tile(z_abs, (len(idx), 1))
    true = np.log(wait_density(zz, hp[:, None], be[:, None]))
    err = 100.0 * np.abs(np.exp(recovered_ln_density(a, fields, zz) - true) - 1.0)
    out["z_abs"] = z_abs
    for name in ("day", "night", "flare"):
        out["abs_" + name] = np.median(err[reg == name], axis=0)
    u = np.arange(-15.0, 15.01, 0.5)
    zz = hp[:, None] + u[None, :]
    true = np.log(wait_density(zz, hp[:, None], be[:, None]))
    out["u_rel"] = u
    out["rel_assumed"] = np.median(100.0 * np.abs(np.exp(recovered_ln_density(a, fields, zz) - true) - 1.0), axis=0)

    d = np.load(os.path.join(R, "exp_stress.npz"), allow_pickle=True)
    fields = list(d["fields"])
    cases = list(np.load(os.path.join(R, "truth_stress_cases.npy"), allow_pickle=True))
    key = "stress|%s|0.2" % BEST
    a, idx = d[key][:, 1, :], d["idx|" + key]
    hp = np.array([cases[i]["hp"] for i in idx])
    kind = np.array([cases[i]["kind"] for i in idx])
    zz = hp[:, None] + u[None, :]
    true = np.array([np.log(density_fun(cases[i])(zz[k])) for k, i in enumerate(idx)])
    err = 100.0 * np.abs(np.exp(recovered_ln_density(a, fields, zz) - true) - 1.0)
    for name in ("two_slope", "bump", "collision"):
        out["rel_" + name] = np.median(err[kind == name], axis=0)
    # change of slope: the lower branch of the profile continued upward with its own slope
    b = 2.0
    two = [cases[i] for i in idx if cases[i]["kind"] == "two_slope"]
    step = np.array([c["beta_high"] - c["beta_low"] for c in two])[:, None]
    ramp = 0.5 * (u + b * (np.abs(u / b) + np.log1p(np.exp(-2.0 * np.abs(u / b))) - np.log(2.0)))
    out["rel_two_slope_predicted"] = np.median(100.0 * np.abs(np.exp(-step * (ramp[None, :] + 0.5 * b * np.log(2.0))) - 1.0), axis=0)
    return out


ALT = altitude_errors()

# ---------------------------------------------------------------------------------------------
# Methods: fig1_profiles.png
# 1. The electron density of the two parameter Wait profile is computed from its formula for three example conditions.
# 2. Day uses h' = 71 km and beta = 0.39 per km, night 85 km and 0.63, flare 62 km and 0.50, values taken from the cited VLF papers.
# 3. Each curve is drawn only inside the plotted range. A dot marks the height h' on each curve.
# 4. Grey bands mark 60 to 70 km and 80 to 90 km, the two bands in which the density error is measured.
# 5. The density axis is logarithmic.
fig = plt.figure(figsize=(plt_w, plt_h))
ax2 = fig.add_subplot(1, 1, 1)
xmax = 1.0e5
xmin = 0.3
ymin = 52
ymax = 98
ax2.axhspan(60, 70, color="0.90", lw=0)
ax2.axhspan(80, 90, color="0.90", lw=0)
z = np.linspace(ymin, ymax, 461)
for (name, (hp, be), col, ls), (tx, ty) in zip(CASES, ((14, 74.5), (0.9, 84.5), (2500, 56.5))):
    n = wait_density(z, hp, be) / 1e6
    ok = (n >= xmin * 1.05) & (n <= xmax / 1.05)
    ax2.plot(n[ok], z[ok], ls, color=col)
    ax2.plot([wait_density(hp, hp, be) / 1e6], [hp], "o", markersize=4, color=col)
    ax2.text(tx, ty, name, color=col, fontsize=10, ha="left", va="center")
ax2.set_xscale("log")
ax2.xaxis.set_minor_formatter(NullFormatter())
ax2.set_xlabel(r'electron density (cm$^{-3}$)', fontsize=12, labelpad=0.5)
ax2.set_ylabel('altitude (km)', fontsize=12, labelpad=2)
ax2.set_ylim(ymin, ymax)
yticks = [60, 70, 80, 90]
ax2.set_yticks(yticks)
ax2.set_yticklabels([str(x) for x in yticks])
ax2.set_xlim(xmin, xmax)
xticks = [1, 10, 100, 1000, 10000]
ax2.set_xticks(xticks)
ax2.set_xticklabels([str(x) for x in xticks])
plt.subplots_adjust(left=m_left, right=m_right, top=m_top, bottom=m_bottom, wspace=0.00, hspace=0.0)
plt.savefig(os.path.join(OUT, 'fig1_profiles.png'), dpi=600)
done(fig)

# ---------------------------------------------------------------------------------------------
# Methods: fig2_convergence.png
# 1. The mode solver is run on an ideal waveguide (vacuum, height 70 km, 20 kHz, perfectly conducting ground, no curvature) at four grid spacings.
# 2. Two top walls are used, an electric wall and a magnetic wall, for which the eigenvalues are known in closed form.
# 3. Markers show the largest error of the squared eigenvalue among the first five modes, in units of one millionth.
# 4. Lines show the same error from the exact eigenvalue formula of the finite volume scheme, evaluated for the fifth mode.
# 5. Both axes are logarithmic.
ideal = json.load(open(os.path.join(R, "solver_checks.json")))["ideal_waveguide"]
k0 = wavenumber(20e3)
H0 = 70.0
dzs = np.array([r["dz"] for r in ideal])
fine = np.geomspace(0.042, 0.47, 120)
fig = plt.figure(figsize=(plt_w, plt_h))
ax2 = fig.add_subplot(1, 1, 1)
for wall, n_eff, col, mk, ls, lab in (("electric", 4.0, BLUE, "o", "-", "solver, electric wall"),
                                      ("magnetic", 4.5, VERM, "s", "--", "solver, magnetic wall")):
    exact = 1 - (n_eff * np.pi / (k0 * H0)) ** 2
    scheme = 1.0 - 4.0 / (k0 * fine) ** 2 * np.sin(n_eff * np.pi * fine / (2 * H0)) ** 2
    ax2.plot(fine, 1e6 * (scheme - exact), ls, color=col, lw=1.2)
    ax2.plot(dzs, 1e6 * np.array([r["err_S2_%s_wall" % wall] for r in ideal]), mk, markersize=4, color=col, label=lab)
handles, labels = ax2.get_legend_handles_labels()
handles.append(Line2D([], [], color=GREY, lw=1.2))
labels.append("formula of the scheme")
ax2.legend(handles, labels, loc="upper left")
xmax = 0.5
xmin = 0.04
ax2.set_xscale("log")
ax2.xaxis.set_minor_formatter(NullFormatter())
ax2.set_yscale("log")
ax2.yaxis.set_minor_formatter(NullFormatter())
ax2.set_xlabel('grid spacing (km)', fontsize=12, labelpad=0.5)
ax2.set_ylabel(r'error of $S^2$ ($10^{-6}$)', fontsize=12, labelpad=2)
ymin = 0.8
ymax = 400
ax2.set_ylim(ymin, ymax)
yticks = [1, 10, 100]
ax2.set_yticks(yticks)
ax2.set_yticklabels([str(x) for x in yticks])
ax2.set_xlim(xmin, xmax)
xticks = [0.05, 0.1, 0.2, 0.4]
ax2.set_xticks(xticks)
ax2.set_xticklabels([str(x) for x in xticks])
plt.subplots_adjust(left=m_left, right=m_right, top=m_top, bottom=m_bottom, wspace=0.00, hspace=0.0)
plt.savefig(os.path.join(OUT, 'fig2_convergence.png'), dpi=600)
done(fig)

# ---------------------------------------------------------------------------------------------
# Methods: fig3_lwpc.png
# 1. LWPC version 2.1 is run on a uniform path over sea water at 24.0 kHz with the geomagnetic field nearly off (0.001 gauss), for the day, night and flare example profiles (stored outputs, see compare_with_lwpc.py).
# 2. The mode solver is run for the same profiles with the profile constants and the Earth radius of LWPC.
# 3. Lines show the amplitude of LWPC in decibels above 1 microvolt per meter for 1 kW of radiated power.
# 4. Open circles show the solver every 200 km, as absolute values from the mode sum with the constant of a short vertical dipole.
if os.path.exists(os.path.join(R, "lwpc_curves.npz")):
    lw = np.load(os.path.join(R, "lwpc_curves.npz"))
    fig = plt.figure(figsize=(plt_w, plt_h))
    ax2 = fig.add_subplot(1, 1, 1)
    for name, _, col, ls in CASES:
        d = lw[name + "_dist"]
        ax2.plot(d, lw[name + "_lwpc_amp"], ls, color=col, lw=1.2, label=name)
        m = np.round(d).astype(int) % 200 == 0
        ax2.plot(d[m], 20 * np.log10(np.abs(lw[name + "_exact"][m])), "o", markersize=4, mfc="white", mec=col, mew=1.0)
    handles, labels = ax2.get_legend_handles_labels()
    handles.append(Line2D([], [], marker="o", markersize=4, mfc="white", mec=GREY, mew=1.0, ls="none"))
    labels.append("our solver")
    ax2.legend(handles, labels, loc="upper right", ncol=2, columnspacing=1.0, handlelength=2.4)
    xmax = 4200
    xmin = 400
    ax2.set_xlabel('distance (km)', fontsize=12, labelpad=0.5)
    ax2.set_ylabel(r'amplitude (dB$\mu$V/m)', fontsize=12, labelpad=2)
    ymin = 28
    ymax = 68
    ax2.set_ylim(ymin, ymax)
    yticks = [30, 40, 50, 60]
    ax2.set_yticks(yticks)
    ax2.set_yticklabels([str(x) for x in yticks])
    ax2.set_xlim(xmin, xmax)
    xticks = [1000, 2000, 3000, 4000]
    ax2.set_xticks(xticks)
    ax2.set_xticklabels([str(x) for x in xticks])
    plt.subplots_adjust(left=m_left, right=m_right, top=m_top, bottom=m_bottom, wspace=0.00, hspace=0.0)
    plt.savefig(os.path.join(OUT, 'fig3_lwpc.png'), dpi=600)
    done(fig)
else:
    print("fig3_lwpc.png skipped: run compare_with_lwpc.py first")

# ---------------------------------------------------------------------------------------------
# Methods: fig4_signal.png
# 1. The field amplitude at 24.0 kHz is computed against distance for the day, night and flare example profiles.
# 2. Lines come from the full mode solver, open circles from the neural surrogate every 200 km from 800 km on.
# 3. Amplitudes are in decibels relative to the solver value of the day profile at 1000 km.
c = np.load(os.path.join(R, "curves.npz"))
d = c["dist"]
ref = 20 * np.log10(np.abs(c["day_24.0_solver"][np.argmin(np.abs(d - 1000))]))
fig = plt.figure(figsize=(plt_w, plt_h))
ax2 = fig.add_subplot(1, 1, 1)
for name, _, col, ls in CASES:
    es, en = c["%s_24.0_solver" % name], c["%s_24.0_copy" % name]
    ax2.plot(d, 20 * np.log10(np.abs(es)) - ref, ls, color=col, lw=1.2, label=name)
    m = (d >= 800) & (np.round(d).astype(int) % 200 == 0)
    ax2.plot(d[m], 20 * np.log10(np.abs(en[m])) - ref, "o", markersize=4, mfc="white", mec=col, mew=1.0)
handles, labels = ax2.get_legend_handles_labels()
handles.append(Line2D([], [], marker="o", markersize=4, mfc="white", mec=GREY, mew=1.0, ls="none"))
labels.append("surrogate")
ax2.legend(handles, labels, loc="upper right", ncol=2, columnspacing=1.0, handlelength=2.4)
xmax = 4200
xmin = 400
ax2.set_xlabel('distance (km)', fontsize=12, labelpad=0.5)
ax2.set_ylabel('amplitude (dB)', fontsize=12, labelpad=2)
ymin = -17
ymax = 19
ax2.set_ylim(ymin, ymax)
yticks = [-10, 0, 10]
ax2.set_yticks(yticks)
ax2.set_yticklabels([str(x) for x in yticks])
ax2.set_xlim(xmin, xmax)
xticks = [1000, 2000, 3000, 4000]
ax2.set_xticks(xticks)
ax2.set_xticklabels([str(x) for x in xticks])
plt.subplots_adjust(left=m_left, right=m_right, top=m_top, bottom=m_bottom, wspace=0.00, hspace=0.0)
plt.savefig(os.path.join(OUT, 'fig4_signal.png'), dpi=600)
done(fig)

# ---------------------------------------------------------------------------------------------
# Methods: fig5_error_noise.png
# 1. 1,000 synthetic Wait profiles (400 day, 300 night, 300 flare) are observed with the full solver at five distances and three frequencies.
# 2. Gaussian noise is added to amplitude and phase at four levels, and each case is inverted with the surrogate and the one run check.
# 3. For each case the density error is the mean absolute relative error over the altitude band.
# 4. Markers show the median of that error over the 1,000 cases for each band. The dotted line marks 10 percent.
# 5. Both axes are logarithmic.
S = json.load(open(os.path.join(R, "summary.json")))
rows = sorted([r for r in S["main"] if r["data"] == "amp+phase" and r["config"] == BEST and r["method"] == "checked" and r["group"] == "all"],
              key=lambda r: r["noise_db"])
noise = [r["noise_db"] for r in rows]
fig = plt.figure(figsize=(plt_w, plt_h))
ax2 = fig.add_subplot(1, 1, 1)
ax2.plot(noise, [r["median_band60_pct"] for r in rows], "o-", markersize=4, color=BLUE, label="60 to 70 km")
ax2.plot(noise, [r["median_band80_pct"] for r in rows], "s--", markersize=4, color=VERM, label="80 to 90 km")
ax2.axhline(10.0, color=GREY, lw=0.9, ls=":")
ax2.legend(loc="upper left")
xmax = 1.3
xmin = 0.08
ax2.set_xscale("log")
ax2.xaxis.set_minor_formatter(NullFormatter())
ax2.set_yscale("log")
ax2.yaxis.set_minor_formatter(NullFormatter())
ax2.set_xlabel('amplitude noise (dB)', fontsize=12, labelpad=0.5)
ax2.set_ylabel('median density error (%)', fontsize=12, labelpad=2)
ymin = 0.7
ymax = 40
ax2.set_ylim(ymin, ymax)
yticks = [1, 2, 5, 10, 20]
ax2.set_yticks(yticks)
ax2.set_yticklabels([str(x) for x in yticks])
ax2.set_xlim(xmin, xmax)
xticks = [0.1, 0.2, 0.5, 1.0]
ax2.set_xticks(xticks)
ax2.set_xticklabels([str(x) for x in xticks])
plt.subplots_adjust(left=m_left, right=m_right, top=m_top, bottom=m_bottom, wspace=0.00, hspace=0.0)
plt.savefig(os.path.join(OUT, 'fig5_error_noise.png'), dpi=600)
done(fig)

# ---------------------------------------------------------------------------------------------
# Methods: fig6_error_altitude.png
# 1. The same 1,000 inversions at 0.2 dB noise are used.
# 2. At each altitude the recovered density is compared with the true density of each case.
# 3. Lines show the median absolute relative error over the cases of each condition (day, night, flare).
# 4. Grey bands mark 60 to 70 km and 80 to 90 km. The dotted line marks 10 percent. The error axis is logarithmic.
fig = plt.figure(figsize=(plt_w, plt_h))
ax2 = fig.add_subplot(1, 1, 1)
ax2.axvspan(60, 70, color="0.90", lw=0)
ax2.axvspan(80, 90, color="0.90", lw=0)
for name, _, col, ls in CASES:
    ax2.plot(ALT["z_abs"], ALT["abs_" + name], ls, color=col, label=name)
ax2.axhline(10.0, color=GREY, lw=0.9, ls=":")
ax2.legend(loc="upper center", ncol=3, columnspacing=1.0, handlelength=2.4)
xmax = 96
xmin = 54
ax2.set_yscale("log")
ax2.yaxis.set_minor_formatter(NullFormatter())
ax2.set_xlabel('altitude (km)', fontsize=12, labelpad=0.5)
ax2.set_ylabel('median density error (%)', fontsize=12, labelpad=2)
ymin = 0.5
ymax = 60
ax2.set_ylim(ymin, ymax)
yticks = [1, 2, 5, 10, 20]
ax2.set_yticks(yticks)
ax2.set_yticklabels([str(x) for x in yticks])
ax2.set_xlim(xmin, xmax)
xticks = [60, 70, 80, 90]
ax2.set_xticks(xticks)
ax2.set_xticklabels([str(x) for x in xticks])
plt.subplots_adjust(left=m_left, right=m_right, top=m_top, bottom=m_bottom, wspace=0.00, hspace=0.0)
plt.savefig(os.path.join(OUT, 'fig6_error_altitude.png'), dpi=600)
done(fig)

# ---------------------------------------------------------------------------------------------
# Methods: fig7_calibration.png
# 1. The same 1,000 inversions at 0.2 dB noise are used.
# 2. For each case and each quantity the posterior probability below the true value is computed.
# 3. For a stated probability q the curve gives the fraction of cases whose central interval of probability q holds the truth.
# 4. The grey diagonal is the ideal. Curves are shown for h', beta and the density at 65 km and at 85 km.
dm = np.load(os.path.join(R, "exp_main.npz"), allow_pickle=True)
fm = list(dm["fields"])
arr = dm["amp+phase|%s|0.2" % BEST][:, 1, :]
q = np.linspace(0.02, 0.98, 49)
fig = plt.figure(figsize=(plt_w, plt_h))
ax2 = fig.add_subplot(1, 1, 1)
ax2.plot([0, 1], [0, 1], color=GREY, lw=0.9)
for k, lab, col, ls in (("pit_hp", r"$h'$", BLUE, "-"), ("pit_beta", r"$\beta$", VERM, "--"),
                        ("pit_lnN65", "density at 65 km", GREEN, "-."), ("pit_lnN85", "density at 85 km", BLACK, ":")):
    u = arr[:, fm.index(k)]
    u = u[np.isfinite(u)]
    ax2.plot(q, [np.mean(np.abs(2 * u - 1) <= x) for x in q], ls, color=col, label=lab)
ax2.legend(loc="upper left", handlelength=2.6)
xmax = 1
xmin = 0
ax2.set_xlabel('stated probability', fontsize=12, labelpad=0.5)
ax2.set_ylabel('fraction with truth inside', fontsize=12, labelpad=2)
ymin = 0
ymax = 1
ax2.set_ylim(ymin, ymax)
yticks = [0.0, 0.2, 0.4, 0.6, 0.8]
ax2.set_yticks(yticks)
ax2.set_yticklabels([str(x) for x in yticks])
ax2.set_xlim(xmin, xmax)
xticks = [0.0, 0.2, 0.4, 0.6, 0.8]
ax2.set_xticks(xticks)
ax2.set_xticklabels([str(x) for x in xticks])
plt.subplots_adjust(left=m_left, right=m_right, top=m_top, bottom=m_bottom, wspace=0.00, hspace=0.0)
plt.savefig(os.path.join(OUT, 'fig7_calibration.png'), dpi=600)
done(fig)

# ---------------------------------------------------------------------------------------------
# Methods: fig8_stress_altitude.png
# 1. 600 profiles that are not of the assumed form are observed with the full solver and inverted with the two parameter model at 0.2 dB noise.
# 2. Three kinds are used, 200 each. A slope that changes at h', a ledge or bite out, and a collision frequency scaled by a constant factor.
# 3. Lines show the median absolute relative density error against altitude measured from the true h', with the 1,000 exact cases for comparison.
# 4. Circles show the error predicted for the two slope kind when the lower branch of the profile is continued upward with its own slope.
# 5. The dotted line marks 10 percent. The error axis is logarithmic.
u = ALT["u_rel"]
fig = plt.figure(figsize=(plt_w, plt_h))
ax2 = fig.add_subplot(1, 1, 1)
ax2.plot(u, ALT["rel_assumed"], "-", color=BLACK, lw=1.2, label="assumed form")
ax2.plot(u, ALT["rel_two_slope"], "--", color=BLUE, label="two slopes")
ax2.plot(u, ALT["rel_bump"], "-.", color=VERM, label="ledge or bite out")
ax2.plot(u, ALT["rel_collision"], ":", color=GREEN, lw=1.9, label="collision frequency")
mk = (u >= -2) & (np.arange(len(u)) % 5 == 0)
ax2.plot(u[mk], np.maximum(ALT["rel_two_slope_predicted"][mk], 1e-9), "o", markersize=4, mfc="white", mec=BLUE, mew=1.0,
         label="two slopes, predicted")
ax2.axhline(10.0, color=GREY, lw=0.9, ls=":")
ax2.legend(loc="upper left", handlelength=2.6, labelspacing=0.25, borderaxespad=0.3)
xmax = 16
xmin = -16
ax2.set_yscale("log")
ax2.yaxis.set_minor_formatter(NullFormatter())
ax2.set_xlabel(r"altitude relative to $h'$ (km)", fontsize=12, labelpad=0.5)
ax2.set_ylabel('median density error (%)', fontsize=12, labelpad=2)
ymin = 0.5
ymax = 3000
ax2.set_ylim(ymin, ymax)
yticks = [1, 10, 100]
ax2.set_yticks(yticks)
ax2.set_yticklabels([str(x) for x in yticks])
ax2.set_xlim(xmin, xmax)
xticks = [-10, 0, 10]
ax2.set_xticks(xticks)
ax2.set_xticklabels([str(x) for x in xticks])
plt.subplots_adjust(left=m_left, right=m_right, top=m_top, bottom=m_bottom, wspace=0.00, hspace=0.0)
plt.savefig(os.path.join(OUT, 'fig8_stress_altitude.png'), dpi=600)
done(fig)

# ---------------------------------------------------------------------------------------------
# Methods: fig9_collision.png
# 1. The 200 stress cases with a scaled collision frequency are used (scale factor s between 0.7 and 1.4, noise 0.2 dB).
# 2. For each case the recovered density is divided by the true density at 3 km below the true h'.
# 3. Circles show that ratio against s. The line is the prediction 1/s from the conductivity parameter.
ds = np.load(os.path.join(R, "exp_stress.npz"), allow_pickle=True)
fs = list(ds["fields"])
cs = list(np.load(os.path.join(R, "truth_stress_cases.npy"), allow_pickle=True))
key = "stress|%s|0.2" % BEST
a, idx = ds[key][:, 1, :], ds["idx|" + key]
sel = np.array([cs[i]["kind"] == "collision" for i in idx])
scale = np.array([cs[i]["nu_scale"] for i in idx[sel]])
hp_true = np.array([cs[i]["hp"] for i in idx[sel]])
be_true = np.array([cs[i]["beta"] for i in idx[sel]])
zz = hp_true - 3.0
ratio = np.exp(LN_N0 + (a[sel][:, fs.index("beta_mean")] - 0.15) * zz - a[sel][:, fs.index("e_beta_hp")]
               - np.log(wait_density(zz, hp_true, be_true)))
ss = np.linspace(0.68, 1.42, 100)
fig = plt.figure(figsize=(plt_w, plt_h))
ax2 = fig.add_subplot(1, 1, 1)
ax2.plot(scale, ratio, "o", markersize=4, mfc="white", mec=BLUE, mew=0.9, label="inversions")
ax2.plot(ss, 1 / ss, "-", color=BLACK, lw=1.2, label=r"$1/s$")
ax2.legend(loc="upper right")
xmax = 1.45
xmin = 0.65
ax2.set_xlabel(r'collision frequency factor $s$', fontsize=12, labelpad=0.5)
ax2.set_ylabel('recovered / true density', fontsize=12, labelpad=2)
ymin = 0.62
ymax = 1.58
ax2.set_ylim(ymin, ymax)
yticks = [0.7, 0.9, 1.1, 1.3, 1.5]
ax2.set_yticks(yticks)
ax2.set_yticklabels([str(x) for x in yticks])
ax2.set_xlim(xmin, xmax)
xticks = [0.7, 0.9, 1.1, 1.3]
ax2.set_xticks(xticks)
ax2.set_xticklabels([str(x) for x in xticks])
plt.subplots_adjust(left=m_left, right=m_right, top=m_top, bottom=m_bottom, wspace=0.00, hspace=0.0)
plt.savefig(os.path.join(OUT, 'fig9_collision.png'), dpi=600)
done(fig)

# ---------------------------------------------------------------------------------------------
# Methods: fig10_flare.png
# 1. A synthetic M5 flare drives h' through a relaxation law with a response time of 1.5 minutes. The solver gives the signals each minute.
# 2. Noise of 0.2 dB is added and each minute is inverted on its own (five receivers, three frequencies).
# 3. Circles show the recovered h' of each minute for one noise realization. The line is the true h'.
fl = json.load(open(os.path.join(R, "flare.json")))
t = np.array(fl["t"])
hp_flare = np.array(fl["hp_true"])
run = fl["runs"][0]
est = np.array(run["est"])
fig = plt.figure(figsize=(plt_w, plt_h))
ax2 = fig.add_subplot(1, 1, 1)
ax2.plot(t, est[:, 0], "o", markersize=4, mfc="white", mec=BLUE, mew=0.9, label="each minute inverted alone")
ax2.plot(t, hp_flare, "-", color=BLACK, lw=1.2, label="truth")
ax2.legend(loc="upper right")
xmax = 93
xmin = -3
ax2.set_xlabel('time (min)', fontsize=12, labelpad=0.5)
ax2.set_ylabel(r"$h'$ (km)", fontsize=12, labelpad=2)
ymin = 62
ymax = 73.2
ax2.set_ylim(ymin, ymax)
yticks = [64, 66, 68, 70, 72]
ax2.set_yticks(yticks)
ax2.set_yticklabels([str(x) for x in yticks])
ax2.set_xlim(xmin, xmax)
xticks = [0, 20, 40, 60, 80]
ax2.set_xticks(xticks)
ax2.set_xticklabels([str(x) for x in xticks])
plt.subplots_adjust(left=m_left, right=m_right, top=m_top, bottom=m_bottom, wspace=0.00, hspace=0.0)
plt.savefig(os.path.join(OUT, 'fig10_flare.png'), dpi=600)
done(fig)

# ---------------------------------------------------------------------------------------------
# Methods: fig11_flare_error.png
# 1. The same flare frames are used (one noise realization).
# 2. Circles show the recovered h' of each minute minus the true h'.
# 3. The solid line is the physics informed network fit to all 90 minutes minus the truth.
# 4. The dashed line is the least squares fit of the three constants of the relaxation law minus the truth.
lsq = FL.law_fit(est, 90.0)
fig = plt.figure(figsize=(plt_w, plt_h))
ax2 = fig.add_subplot(1, 1, 1)
ax2.axhline(0.0, color=GREY, lw=0.8)
ax2.plot(t, est[:, 0] - hp_flare, "o", markersize=4, mfc="white", mec=BLUE, mew=0.9, label="each minute alone")
ax2.plot(t, np.array(run["full"]["hp"]) - hp_flare, "-", color=VERM, label="network fit")
ax2.plot(t, lsq["hp"] - hp_flare, "--", color=GREEN, label="least squares fit")
ax2.legend(loc="upper right", ncol=1, labelspacing=0.25)
xmax = 93
xmin = -3
ax2.set_xlabel('time (min)', fontsize=12, labelpad=0.5)
ax2.set_ylabel(r"error of $h'$ (km)", fontsize=12, labelpad=2)
ymin = -0.27
ymax = 0.42
ax2.set_ylim(ymin, ymax)
yticks = [-0.2, 0.0, 0.2, 0.4]
ax2.set_yticks(yticks)
ax2.set_yticklabels([str(x) for x in yticks])
ax2.set_xlim(xmin, xmax)
xticks = [0, 20, 40, 60, 80]
ax2.set_xticks(xticks)
ax2.set_xticklabels([str(x) for x in xticks])
plt.subplots_adjust(left=m_left, right=m_right, top=m_top, bottom=m_bottom, wspace=0.00, hspace=0.0)
plt.savefig(os.path.join(OUT, 'fig11_flare_error.png'), dpi=600)
done(fig)

print("saved the figures of the paper in", OUT)
