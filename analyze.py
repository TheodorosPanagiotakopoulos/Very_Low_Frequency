"""Turn the raw experiment files into the tables of the paper.

Writes results/summary.json and prints the main numbers.
"""
import json
import numpy as np

METHODS = ("neural", "checked")


def load(which):
    d = np.load("results/exp_%s.npz" % which, allow_pickle=True)
    fields = list(d["fields"])
    cases = list(np.load("results/truth_%s_cases.npy" % which, allow_pickle=True))
    return d, fields, cases


def stats(a, fields, mask=None):
    """a: (n, n_fields) for one method."""
    if mask is not None:
        a = a[mask]
    col = lambda k: a[:, fields.index(k)]
    out = {"n": int(len(a)), "resolved": float(np.mean(col("resolved")))}
    for k in ("hp_err", "beta_err"):
        v = np.abs(col(k))
        out["median_abs_" + k] = float(np.nanmedian(v))
        out["p90_abs_" + k] = float(np.nanpercentile(v, 90)) if np.isfinite(v).any() else float("nan")
    for k in ("band60", "band80"):
        v = col(k)
        out["median_" + k + "_pct"] = float(100 * np.median(v))
        out["p90_" + k + "_pct"] = float(100 * np.percentile(v, 90))
        out["within10_" + k] = float(np.mean(v < 0.10))
    for k in ("pit_hp", "pit_beta", "pit_lnN65", "pit_lnN85"):
        v = col(k)
        v = v[np.isfinite(v)]
        out["cover90_" + k[4:]] = float(np.mean((v >= 0.05) & (v <= 0.95))) if len(v) else float("nan")
    out["median_hp_std"] = float(np.median(col("hp_std")))
    out["median_beta_std"] = float(np.median(col("beta_std")))
    out["median_check_db"] = float(np.median(col("sur_err_db")))
    out["p95_check_db"] = float(np.percentile(col("sur_err_db"), 95))
    out["median_check_deg"] = float(np.median(col("sur_err_deg")))
    out["p95_check_deg"] = float(np.percentile(col("sur_err_deg"), 95))
    return out


def summarize(which, group_key):
    d, fields, cases = load(which)
    rows = []
    for key in d.files:
        if key == "fields" or key.startswith("idx|"):
            continue
        label, config, noise = key.split("|")
        idx = d["idx|" + key]
        groups = np.array([cases[i][group_key] for i in idx])
        a = d[key]
        for m, method in enumerate(METHODS):
            for g in ["all"] + sorted(set(groups)):
                mask = None if g == "all" else groups == g
                r = dict(set=which, data=label, config=config, noise_db=float(noise), method=method, group=g)
                r.update(stats(a[:, m, :], fields, mask))
                rows.append(r)
    return rows


def show(rows, data, config, method="checked", groups=("all", "day", "night", "flare")):
    print("\n%s, %s, %s inversion" % (data, config, method))
    print("  noise  group    n   |dh'| km  |dbeta|   err 60-70 %% (med, p90, <10%%)   err 80-90 %% (med, p90, <10%%)   cover90 h' beta N65 N85")
    for r in rows:
        if r["data"] == data and r["config"] == config and r["method"] == method and r["group"] in groups:
            print("  %4.1f  %-9s %4d  %7.3f  %7.4f   %6.1f %6.1f %5.2f           %6.1f %6.1f %5.2f            %.2f %.2f %.2f %.2f"
                  % (r["noise_db"], r["group"], r["n"], r["median_abs_hp_err"], r["median_abs_beta_err"],
                     r["median_band60_pct"], r["p90_band60_pct"], r["within10_band60"],
                     r["median_band80_pct"], r["p90_band80_pct"], r["within10_band80"],
                     r["cover90_hp"], r["cover90_beta"], r["cover90_lnN65"], r["cover90_lnN85"]))


def adequacy(dof=28, level=0.99):
    """Does the misfit reveal a wrong model?  A case is flagged when the best
    chi-square exceeds the 99 percent point for 30 data and 2 unknowns."""
    from scipy.stats import chi2
    thr = float(chi2.ppf(level, dof))
    rows = []
    print("\nmisfit test (flag if chi2_min > %.1f)" % thr)
    for which, gkey in (("main", "regime"), ("stress", "kind")):
        d, fields, cases = load(which)
        for key in d.files:
            if key == "fields" or key.startswith("idx|") or "5 receivers" not in key or key.startswith("amp only"):
                continue
            noise = float(key.split("|")[2])
            if noise not in (0.2, 0.5):
                continue
            a = d[key][:, 1, :]
            idx = d["idx|" + key]
            c2 = a[:, fields.index("chi2_min")]
            b60, b80 = a[:, fields.index("band60")], a[:, fields.index("band80")]
            kinds = np.array([cases[i][gkey] for i in idx])
            regs = np.array([cases[i]["regime"] for i in idx])
            groups = [("all", np.ones(len(idx), bool))] + [(k, kinds == k) for k in sorted(set(kinds))]
            if which == "stress":
                groups += [("collision, " + r, (kinds == "collision") & (regs == r)) for r in ("day", "night", "flare")]
            for g, m in groups:
                flag = c2[m] > thr
                ok = ~flag
                r = dict(set=which, group=g, noise_db=noise, n=int(m.sum()), mean_chi2=float(c2[m].mean()),
                         median_chi2=float(np.median(c2[m])), flagged=float(flag.mean()),
                         median_band60_unflagged_pct=float(100 * np.median(b60[m][ok])) if ok.any() else float("nan"),
                         median_band80_unflagged_pct=float(100 * np.median(b80[m][ok])) if ok.any() else float("nan"))
                rows.append(r)
                print("  %-6s %-18s noise %.1f  n=%4d  median chi2 %7.1f  flagged %.2f  unflagged median error %5.1f / %5.1f %%"
                      % (which, g, noise, r["n"], r["median_chi2"], r["flagged"],
                         r["median_band60_unflagged_pct"], r["median_band80_unflagged_pct"]))
    return rows


if __name__ == "__main__":
    out = {}
    rows = summarize("main", "regime")
    out["main"] = rows
    best = "5 receivers, 3 frequencies"
    show(rows, "amp+phase", best, "checked")
    show(rows, "amp+phase", best, "neural", groups=("all",))
    for cfg in ("1 receiver, 1 frequency", "1 receiver, 3 frequencies", "3 receivers, 1 frequency",
                "3 receivers, 3 frequencies"):
        show(rows, "amp+phase", cfg, "checked", groups=("all",))
    show(rows, "amp only", best, "checked", groups=("all",))
    r0 = [r for r in rows if r["config"] == best and r["data"] == "amp+phase" and r["method"] == "checked" and r["group"] == "all"]
    print("\ncheck of the neural copy at the solution (largest difference over the data of a case):")
    for r in r0:
        print("  noise %.1f dB: median %.3f dB / %.2f deg, 95th pct %.3f dB / %.2f deg"
              % (r["noise_db"], r["median_check_db"], r["median_check_deg"], r["p95_check_db"], r["p95_check_deg"]))
    try:
        srows = summarize("stress", "kind")
        out["stress"] = srows
        show(srows, "stress", best, "checked", groups=("all", "two_slope", "bump", "collision"))
    except FileNotFoundError:
        pass
    out["adequacy"] = adequacy()
    json.dump(out, open("results/summary.json", "w"), indent=1)
    print("\nsaved results/summary.json")
