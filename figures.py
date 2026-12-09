"""Figures.  Usage: python3 figures.py [fig1 fig2 ...]   (no argument: all)

Colors follow one fixed assignment: day blue, night orange, flare aqua.
"""
import parallel  # one linear algebra thread per process; keep this before numpy
import json
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import matplotlib.lines

from profiles import wait_density, collision_frequency, permittivity

INK, INK2, GRID, AXIS = "#0b0b0b", "#52514e", "#e1e0d9", "#c3c2b7"
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
COL = {"day": BLUE, "night": ORANGE, "flare": AQUA}
RAMP = ["#9ec5f4", "#6da7ec", "#3987e5", "#1c5cab", "#0d366b"]       # one hue, light to dark
CASES = {"day": (71.0, 0.39), "night": (85.0, 0.63), "flare": (62.0, 0.50)}
BEST = "5 receivers, 3 frequencies"

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"], "mathtext.fontset": "stix", "font.size": 9.5,
    "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
    "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.titlesize": 9.5, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "lines.linewidth": 1.6, "lines.markersize": 5, "legend.frameon": False, "legend.fontsize": 8.5,
    "figure.dpi": 150, "savefig.dpi": 300, "savefig.bbox": "tight", "axes.axisbelow": True,
})


def save(fig, name):
    fig.savefig("figures/%s.png" % name)
    plt.close(fig)
    print("wrote figures/%s.png" % name)


def fig1():
    z = np.linspace(50.0, 100.0, 501)
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 3.3), sharey=True)
    for a in ax:
        for lo, hi in ((60, 70), (80, 90)):
            a.axhspan(lo, hi, color="#f1f0eb", lw=0)
    for name, (hp, b) in CASES.items():
        lab = "%s ($h'$ = %.0f km, $\\beta$ = %.2f km$^{-1}$)" % (name, hp, b)
        ax[0].semilogx(wait_density(z, hp, b) / 1e6, z, color=COL[name], label=lab)
        eps = permittivity(wait_density(z, hp, b), collision_frequency(z), 24.0e3)
        ax[1].semilogx(np.abs(eps - 1.0), z, color=COL[name])
    ax[0].set_xlim(1e-1, 1e5)
    ax[0].set_ylim(50, 100)
    ax[0].set_xlabel("electron density (cm$^{-3}$)")
    ax[0].set_ylabel("altitude (km)")
    ax[0].set_title("(a) Electron density profiles")
    ax[0].text(0.13, 68.2, "60 to 70 km", ha="left", va="center", color=INK2, fontsize=8.5)
    ax[0].text(0.13, 88.2, "80 to 90 km", ha="left", va="center", color=INK2, fontsize=8.5)
    ax[1].set_xlim(1e-4, 1e2)
    ax[1].axvline(1.0, color=AXIS, lw=0.8)
    ax[1].set_xlabel("$|\\varepsilon - 1|$ at 24 kHz")
    ax[1].set_title("(b) Departure of the permittivity from free space")
    fig.legend(loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.07), fontsize=8.5, handlelength=1.6)
    save(fig, "fig1_profiles")


def fig2():
    c = json.load(open("results/solver_checks.json"))
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 3.1))
    dz = [r["dz"] for r in c["ideal_waveguide"]]
    ax[0].loglog(dz, [r["err_S2_electric_wall"] for r in c["ideal_waveguide"]], "o-", color=INK2,
                 label="ideal waveguide, exact solution")
    for name in CASES:
        rows = [r for r in c["grid_refinement"] if r["case"] == name and r["f_khz"] == 24.0]
        ax[0].loglog([r["dz"] for r in rows], [r["max_dS"] for r in rows], "s-", color=COL[name],
                     label="%s profile, against finest grid" % name)
    xx = np.array([0.025, 0.4])
    ax[0].loglog(xx, 2e-4 * (xx / 0.4) ** 2, "--", color=AXIS, lw=1.0)
    ax[0].text(0.4, 3.0e-4, "slope 2", color=INK2, fontsize=8.5, ha="right")
    ax[0].set_xticks([0.025, 0.05, 0.1, 0.2, 0.4])
    ax[0].set_xticklabels(["0.025", "0.05", "0.1", "0.2", "0.4"])
    ax[0].xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax[0].set_ylim(2e-8, 3e-3)
    ax[0].set_xlabel("grid spacing $\\Delta z$ (km)")
    ax[0].set_ylabel("error of the mode eigenvalue")
    ax[0].set_title("(a) Second-order convergence")
    ax[0].legend(loc="upper left", fontsize=7.8)
    for r in c["wavenumber_integration"]:
        ax[1].semilogy(r["x_km"], r["rel_diff_selected_modes"], "o-", color=COL[r["case"]], label=r["case"])
    ax[1].set_xlabel("distance (km)")
    ax[1].set_ylabel("relative difference")
    ax[1].set_title("(b) Mode sum against wavenumber integration")
    ax[1].legend(loc="upper right")
    save(fig, "fig2_solver_checks")


def fig3():
    c = np.load("results/curves.npz")
    d = c["dist"]
    fig, ax = plt.subplots(2, 1, figsize=(7.0, 5.0), sharex=True)
    ref = 20 * np.log10(np.abs(c["day_24.0_solver"][np.argmin(np.abs(d - 1000))]))
    for name in CASES:
        es, en = c["%s_24.0_solver" % name], c["%s_24.0_copy" % name]
        ax[0].plot(d, 20 * np.log10(np.abs(es)) - ref, color=COL[name], label="%s, full solver" % name)
        m = (d >= 800) & (np.arange(len(d)) % 10 == 0)
        ax[0].plot(d[m], 20 * np.log10(np.abs(en[m])) - ref, "o", color=COL[name], mfc="white", mew=1.2,
                   label="%s, neural copy" % name)
        ph_s = np.degrees(np.unwrap(np.angle(es)))
        k = np.round((ph_s[m] - np.degrees(np.angle(en[m]))) / 360.0)
        ax[1].plot(d, ph_s, color=COL[name])
        ax[1].plot(d[m], np.degrees(np.angle(en[m])) + 360.0 * k, "o", color=COL[name], mfc="white", mew=1.2)
    ax[0].set_ylabel("amplitude (dB, relative)")
    ax[0].set_title("(a) Amplitude at 24.0 kHz")
    ax[0].set_ylim(-27, 15)
    ax[0].legend(ncol=3, loc="lower left", fontsize=8, columnspacing=1.2, handlelength=1.6)
    ax[0].text(815, 13.5, "neural copy is used from 800 km", color=INK2, fontsize=8, va="top")
    ax[1].set_ylabel("phase relative to free space (deg)")
    ax[1].set_xlabel("distance from the transmitter (km)")
    ax[1].set_title("(b) Phase at 24.0 kHz")
    ax[0].axvline(800, color=AXIS, lw=0.8, ls=":")
    ax[1].axvline(800, color=AXIS, lw=0.8, ls=":")
    save(fig, "fig3_signal_distance")


def fig4():
    import torch
    from surrogate import Surrogate, field_errors
    torch.set_num_threads(1)
    ds = np.load("results/dataset.npz")
    n = int(ds["n_modes"])
    sur = Surrogate.load("results/surrogate_feat128.pt")
    da, dp, rel = field_errors(sur, ds["theta_test"], ds["y_test"][:, 4 * n:], ds["d_ref"])
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 3.0), sharey=True)
    for a, v, unit, title in ((ax[0], np.abs(da).ravel(), "dB", "(a) Amplitude error of the neural copy"),
                              (ax[1], np.abs(dp).ravel(), "deg", "(b) Phase error of the neural copy")):
        v = np.sort(v)
        a.semilogx(v, np.arange(1, len(v) + 1) / len(v), color=BLUE)
        for q, lab in ((0.5, "median"), (0.95, "95th percentile")):
            x = np.quantile(v, q)
            a.plot([x], [q], "o", color=BLUE)
            a.annotate("%s  %.2g %s" % (lab, x, unit), (x, q), xytext=(8, -4), textcoords="offset points",
                       fontsize=8.5, va="top")
        a.set_xlabel("absolute error (%s)" % unit)
        a.set_title(title)
        a.set_xlim(np.quantile(v, 0.002), v.max() * 8)
    ax[0].set_ylabel("fraction of test evaluations below")
    save(fig, "fig4_copy_accuracy")


def _exp(which="main"):
    d = np.load("results/exp_%s.npz" % which, allow_pickle=True)
    cases = list(np.load("results/truth_%s_cases.npy" % which, allow_pickle=True))
    return d, list(d["fields"]), cases


def fig5(noise=0.2):
    d, fields, cases = _exp()
    key = "amp+phase|%s|%.1f" % (BEST, noise)
    a, idx = d[key][:, 1, :], d["idx|" + key]
    col = lambda k: a[:, fields.index(k)]
    hp = np.array([cases[i]["hp"] for i in idx])
    be = np.array([cases[i]["beta"] for i in idx])
    reg = np.array([cases[i]["regime"] for i in idx])
    n65, n85 = wait_density(65.0, hp, be) / 1e6, wait_density(85.0, hp, be) / 1e6
    panels = [(hp, hp + col("hp_err"), "$h'$ (km)", False, "(a) Reference height $h'$"),
              (be, be + col("beta_err"), "$\\beta$ (km$^{-1}$)", False, "(b) Sharpness $\\beta$"),
              (n65, n65 * (1 + col("c65_err")), "density at 65 km (cm$^{-3}$)", True, "(c) Electron density at 65 km"),
              (n85, n85 * (1 + col("c85_err")), "density at 85 km (cm$^{-3}$)", True, "(d) Electron density at 85 km")]
    fig, axs = plt.subplots(2, 2, figsize=(7.0, 6.4))
    for ax, (x, y, lab, log, title) in zip(axs.ravel(), panels):
        lo, hi = min(x.min(), y.min()), max(x.max(), y.max())
        if log:
            ax.set_xscale("log"); ax.set_yscale("log")
            lo, hi = lo / 1.5, hi * 1.5
        else:
            pad = 0.04 * (hi - lo); lo, hi = lo - pad, hi + pad
        ax.plot([lo, hi], [lo, hi], color=AXIS, lw=0.9)
        for name in ("day", "night", "flare"):
            m = reg == name
            ax.plot(x[m], y[m], "o", ms=2.6, color=COL[name], alpha=0.55, mew=0, label=name)
        ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
        ax.set_xlabel("true " + lab); ax.set_ylabel("recovered " + lab)
        ax.set_title(title)
    leg = axs[0, 0].legend(loc="upper left", markerscale=2.2)
    for h in leg.legend_handles:
        h.set_alpha(1.0)
    fig.tight_layout()
    save(fig, "fig5_recovered")


def _rows(set_name="main"):
    return json.load(open("results/summary.json"))[set_name]


def _noise_axes(ax, ylabel, yticks):
    """Shared look of the error-against-noise panels."""
    for a in ax:
        a.axhline(10.0, color=INK2, lw=0.9, ls=":")
        a.set_xticks([0.1, 0.2, 0.5, 1.0])
        a.set_xticklabels(["0.1", "0.2", "0.5", "1.0"])
        a.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        a.set_yticks(yticks)
        a.set_yticklabels([("%g" % t) for t in yticks])
        a.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        a.set_xlabel("amplitude noise (dB)")
    ax[0].set_ylabel(ylabel)
    return matplotlib.lines.Line2D([], [], color=INK2, lw=0.9, ls=":", label="10 percent target")


def fig6():
    rows = [r for r in _rows() if r["method"] == "checked" and r["group"] == "all"]
    configs = ["1 receiver, 3 frequencies", "3 receivers, 1 frequency", "3 receivers, 3 frequencies", BEST]
    marks = ["v", "s", "D", "o"]
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 3.3), sharey=True)
    for a, band, title in ((ax[0], "band60", "(a) Density error, 60 to 70 km"),
                           (ax[1], "band80", "(b) Density error, 80 to 90 km")):
        for cfg, color, mk in zip(configs, RAMP[1:], marks):
            rr = sorted([r for r in rows if r["config"] == cfg and r["data"] == "amp+phase"], key=lambda r: r["noise_db"])
            a.loglog([r["noise_db"] for r in rr], [r["median_%s_pct" % band] for r in rr], mk + "-", color=color, label=cfg)
        rr = sorted([r for r in rows if r["config"] == BEST and r["data"] == "amp only"], key=lambda r: r["noise_db"])
        a.loglog([r["noise_db"] for r in rr], [r["median_%s_pct" % band] for r in rr], "o--", color=ORANGE,
                 mfc="white", label=BEST + ", amplitude only")
        a.set_title(title)
    target = _noise_axes(ax, "median error (percent)", [1, 2, 5, 10, 20, 50])
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h + [target], l + [target.get_label()], loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.17),
               fontsize=8, columnspacing=1.4)
    save(fig, "fig6_error_vs_noise")


def fig6b():
    rows = [r for r in _rows() if r["method"] == "checked" and r["config"] == BEST and r["data"] == "amp+phase"]
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 3.2), sharey=True)
    for a, band, title in ((ax[0], "band60", "(a) Density error, 60 to 70 km"),
                           (ax[1], "band80", "(b) Density error, 80 to 90 km")):
        for name, mk in zip(("day", "night", "flare"), ("o", "s", "D")):
            rr = sorted([r for r in rows if r["group"] == name], key=lambda r: r["noise_db"])
            x = [r["noise_db"] for r in rr]
            a.loglog(x, [r["median_%s_pct" % band] for r in rr], mk + "-", color=COL[name], label=name + ", median")
            a.loglog(x, [r["p90_%s_pct" % band] for r in rr], mk + ":", color=COL[name], mfc="white", lw=1.1,
                     label=name + ", 90th percentile")
        a.set_title(title)
    target = _noise_axes(ax, "error (percent)", [0.5, 1, 2, 5, 10, 20, 50, 100, 200])
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h + [target], l + [target.get_label()], loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.17),
               fontsize=8, columnspacing=1.4)
    save(fig, "fig6b_error_by_condition")


def fig7():
    d, fields, cases = _exp()
    p = np.linspace(0.02, 0.98, 49)
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 3.3), sharey=True)
    names = [("pit_hp", "$h'$", BLUE, "-"), ("pit_beta", "$\\beta$", ORANGE, "--"),
             ("pit_lnN65", "density at 65 km", AQUA, "-."), ("pit_lnN85", "density at 85 km", YELLOW, ":")]
    for a, noise in zip(ax, (0.2, 1.0)):
        key = "amp+phase|%s|%.1f" % (BEST, noise)
        arr = d[key][:, 1, :]
        a.plot([0, 1], [0, 1], color=AXIS, lw=0.9)
        for k, lab, color, ls in names:
            u = arr[:, fields.index(k)]
            u = u[np.isfinite(u)]
            emp = [np.mean(np.abs(2 * u - 1) <= q) for q in p]
            a.plot(p, emp, ls, color=color, label=lab, lw=1.8)
        a.set_xlabel("stated probability of the error bar")
        a.set_title("(%s) Noise %.1f dB" % ("a" if noise == 0.2 else "b", noise))
        a.set_xlim(0, 1); a.set_ylim(0, 1); a.set_aspect("equal")
    ax[0].set_ylabel("fraction of cases with the truth inside")
    ax[0].legend(loc="upper left")
    save(fig, "fig7_error_bar_check")


def fig8():
    rows = [r for r in _rows("stress") if r["method"] == "checked" and r["noise_db"] == 0.2]
    base = [r for r in _rows() if r["method"] == "checked" and r["config"] == BEST and r["data"] == "amp+phase"
            and r["noise_db"] == 0.2 and r["group"] == "all"][0]
    kinds = [("Wait profile\n(model is exact)", base), ("two slopes", None), ("ledge or\nbite-out", None),
             ("collision frequency\noff by up to 40%", None)]
    for i, k in enumerate(("two_slope", "bump", "collision")):
        kinds[i + 1] = (kinds[i + 1][0], [r for r in rows if r["group"] == k][0])
    fig, ax = plt.subplots(figsize=(7.0, 3.3))
    x = np.arange(len(kinds))
    for j, (band, color, lab) in enumerate((("band60", BLUE, "60 to 70 km"), ("band80", ORANGE, "80 to 90 km"))):
        med = [r["median_%s_pct" % band] for _, r in kinds]
        p90 = [r["p90_%s_pct" % band] for _, r in kinds]
        xs = x + (j - 0.5) * 0.36
        ax.bar(xs, med, width=0.32, color=color, label=lab + ", median")
        ax.plot(xs, p90, "_", color=INK, ms=12, mew=1.4, label="90th percentile" if j == 0 else None)
        for xi, m in zip(xs, med):
            ax.text(xi, m * 1.12, "%.0f" % m if m >= 10 else "%.1f" % m, ha="center", va="bottom", fontsize=8)
    ax.axhline(10.0, color=INK2, lw=0.9, ls=":")
    ax.text(-0.45, 11.5, "10 percent target", color=INK2, fontsize=8.5)
    ax.set_yscale("log")
    ax.set_ylim(1.2, 3000)
    ax.set_yticks([2, 5, 10, 20, 50, 100, 200, 500])
    ax.set_yticklabels(["2", "5", "10", "20", "50", "100", "200", "500"])
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xticks(x); ax.set_xticklabels([k for k, _ in kinds])
    ax.set_ylabel("density error (percent)")
    ax.set_title("Density error when the true profile is not the assumed one (noise 0.2 dB)")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left", ncol=3, fontsize=8)
    save(fig, "fig8_stress_test")


def _altitude_errors(which, noise, z, relative):
    """Median density error against altitude (absolute, or relative to h')."""
    from inversion import LN_N0
    from make_truth import density_fun
    d, fields, cases = _exp(which)
    label = "amp+phase" if which == "main" else "stress"
    key = "%s|%s|%.1f" % (label, BEST, noise)
    a, idx = d[key][:, 1, :], d["idx|" + key]
    out = {}
    for row, i in zip(a, idx):
        c = cases[i]
        if "hp_mean" in fields:
            bm, ebh = row[fields.index("beta_mean")], row[fields.index("e_beta_hp")]
        else:
            hm = c["hp"] + row[fields.index("hp_err")]
            bm = c["beta"] + row[fields.index("beta_err")]
            ebh = bm * hm
        zz = z + c["hp"] if relative else z
        est = LN_N0 + (bm - 0.15) * zz - ebh
        err = np.abs(np.exp(est - np.log(density_fun(c)(zz))) - 1.0)
        out.setdefault(c["regime"] if which == "main" else c["kind"], []).append(err)
        out.setdefault("all", []).append(err)
    return {k: 100 * np.median(np.array(v), axis=0) for k, v in out.items()}


def fig8b(noise=0.2):
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 3.4), sharey=True)
    z = np.linspace(55.0, 95.0, 81)
    e = _altitude_errors("main", noise, z, False)
    for lo, hi in ((60, 70), (80, 90)):
        ax[0].axvspan(lo, hi, color="#f1f0eb", lw=0)
    for name, ls in (("day", "-"), ("night", "--"), ("flare", "-.")):
        ax[0].semilogy(z, e[name], ls, color=COL[name], label=name)
    ax[0].axhline(10.0, color=INK2, lw=0.9, ls=":", label="10 percent target")
    ax[0].set_xlabel("altitude (km)")
    ax[0].set_ylabel("median density error (percent)")
    ax[0].set_title("(a) Profile of the assumed form")
    ax[0].legend(loc="upper right", fontsize=8)
    dz = np.linspace(-15.0, 15.0, 61)
    e0 = _altitude_errors("main", noise, dz, True)["all"]
    es = _altitude_errors("stress", noise, dz, True)
    ax[1].semilogy(dz, e0, "-", color=INK2, label="assumed form (model exact)")
    for kind, lab, color, ls in (("two_slope", "two slopes", BLUE, "--"), ("bump", "ledge or bite-out", ORANGE, "-."),
                                 ("collision", "collision frequency off by up to 40%", AQUA, ":")):
        ax[1].semilogy(dz, es[kind], ls, color=color, label=lab, lw=1.8)
    ax[1].axhline(10.0, color=INK2, lw=0.9, ls=":")
    ax[1].set_xlabel("altitude relative to the true $h'$ (km)")
    ax[1].set_title("(b) Profile not of the assumed form")
    ax[1].legend(loc="upper left", fontsize=7.8)
    ax[0].set_ylim(0.5, 400)
    ax[0].set_yticks([1, 10, 100])
    ax[0].set_yticklabels(["1", "10", "100"])
    save(fig, "fig8b_error_vs_altitude")


def fig9():
    f = json.load(open("results/flare.json"))
    t = np.array(f["t"])
    run = f["runs"][0]
    est = np.array(run["est"])
    fig, ax = plt.subplots(3, 1, figsize=(7.0, 7.0), sharex=True, gridspec_kw={"height_ratios": [1, 1.6, 1.6]})
    ax[0].semilogy(t, f["flux"], color=INK2)
    ax[0].set_ylabel("X-ray flux (W m$^{-2}$)")
    ax[0].set_title("(a) Solar X-ray flux of a synthetic M5 flare")
    for a, j, true, key, pred, lab in ((ax[1], 0, f["hp_true"], "hp", run["hp_pred"], "$h'$ (km)"),
                                       (ax[2], 2, f["beta_true"], "beta", run["beta_pred"], "$\\beta$ (km$^{-1}$)")):
        a.errorbar(t, est[:, j], yerr=1.645 * est[:, j + 1], fmt="o", ms=2.8, color=BLUE, ecolor="#9ec5f4",
                   elinewidth=0.9, label="each minute inverted alone, with 90% error bar", zorder=2)
        a.plot(t, true, color=INK, lw=1.3, label="truth", zorder=3)
        a.plot(t, run["full"][key], color=ORANGE, lw=1.6, label="physics-informed fit to all 90 minutes", zorder=4)
        m = t >= 30
        a.plot(t[m], np.array(pred)[m], "--", color=AQUA, lw=1.8,
               label="predicted from the flux, law learned in the first 30 minutes", zorder=5)
        a.axvline(30, color=AXIS, lw=0.8, ls=":")
        a.set_ylabel(lab)
    ax[1].set_title("(b) Reference height through the flare")
    ax[2].set_title("(c) Sharpness through the flare")
    h, l = ax[1].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.075), fontsize=8.5, columnspacing=1.4)
    ax[2].set_xlabel("time (minutes)")
    save(fig, "fig9_flare")


if __name__ == "__main__":
    import os
    os.makedirs("figures", exist_ok=True)
    todo = sys.argv[1:] or ["fig1", "fig2", "fig3", "fig4", "fig5", "fig6", "fig6b", "fig7", "fig8", "fig8b", "fig9"]
    for name in todo:
        globals()[name]()
