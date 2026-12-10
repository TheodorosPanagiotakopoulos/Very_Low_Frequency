"""Comparison of the mode solver with LWPC version 2.1.
Writes results/lwpc_comparison.json and results/lwpc_curves.npz.

    python compare_with_lwpc.py              uses the LWPC outputs stored in lwpc_reference/
    python compare_with_lwpc.py --run-lwpc   runs LWPC again and stores its outputs
                                             (needs LWPC_BIN, LWPC_LIB and LWPC_RUN, see lwpc_compare.py;
                                             the runs of part 3 also need LWPC_BIN_STEP, LWPC_LIB_STEP and
                                             LWPC_RUN_STEP, see lwpc_reference/README.md)

Parts
  1. The tools against solver.py itself (same equations, constants of the paper).
  2. Nine cases (day, night, flare at 19.8, 21.4 and 24.0 kHz, sea water, 1000 to 3200 km):
     LWPC with the geomagnetic field nearly off against our solver in three curvature forms.
  3. Where the remaining difference comes from: our solver with the equations of LWPC against
     LWPC, the step of the numerical derivative in LWPC, the lower limit of its integration.
  4. How weak the field must be in LWPC.
  5. What the differences mean for a fit of h' and beta.
  6. LWPC with a real geomagnetic field against LWPC with the field nearly off.
"""
import parallel  # one linear algebra thread per process; keep this before numpy
import json
import os
import sys
import numpy as np

import lwpc_compare as LC
import profiles as P
import solver as SV

CASES = (("day", 71.0, 0.39), ("night", 85.0, 0.63), ("flare", 62.0, 0.50))
FREQS = (19.8, 21.4, 24.0)
WEAK_FIELDS = (1.0e-4, 3.0e-4, 3.0e-3, 1.0e-2)        # gauss, compared with LC.B_WEAK
REAL_FIELD, REAL_DIP, AZIMUTHS = 0.5, 60.0, (90.0, 270.0, 0.0)
STEP_LWPC = 2.0                                       # LWPC: derivative step = 2 x its tolerance
STEP_FACTORS = (1.0, 0.5, 0.1)                        # smaller steps, test copy of LWPC
LOW_LIMITS = (("lowa", "select_hgts=1.e2,1.e-6"), ("lowb", "select_hgts=1.e2,1.e-8"))
STORE = os.path.join("lwpc_reference", "lwpc_runs.json")
STORE_STEP = os.path.join("lwpc_reference", "lwpc_step_runs.json")
D_LO, D_HI = 1000.0, 3200.0
DB = 20.0 / np.log(10.0)


def plan():
    """The LWPC runs of the comparison: key -> arguments of lwpc_compare.run_lwpc."""
    runs = {}
    for name, hp, be in CASES:
        for f in FREQS:
            runs["%s_%.1f_weak" % (name, f)] = dict(f_khz=f, hp=hp, beta=be)
            for az in AZIMUTHS:
                runs["%s_%.1f_real_az%d" % (name, f, az)] = dict(f_khz=f, hp=hp, beta=be, bfield=REAL_FIELD, azim=az, dip=REAL_DIP)
        for b in WEAK_FIELDS:
            runs["%s_24.0_B%g" % (name, b)] = dict(f_khz=24.0, hp=hp, beta=be, bfield=b)
    runs["day_24.0_low"] = dict(f_khz=24.0, hp=71.0, beta=0.39, namelist=LOW_LIMITS[1][1])
    return runs


def step_plan():
    """Runs of the test copy of LWPC: key -> (arguments, factor of the derivative step)."""
    runs = {}
    for name, hp, be in CASES:
        for f in FREQS:
            for fac in STEP_FACTORS:
                runs["%s_%.1f_step%g" % (name, f, fac)] = (dict(f_khz=f, hp=hp, beta=be, dmax=3300.0), fac)
    for lab, nml in LOW_LIMITS:
        runs["day_24.0_%s_step%g" % (lab, STEP_FACTORS[-1])] = (dict(f_khz=24.0, hp=71.0, beta=0.39, dmax=3300.0, namelist=nml), STEP_FACTORS[-1])
    return runs


def get_runs(run_lwpc):
    if run_lwpc:
        meta = json.load(open(STORE)).get("meta", {}) if os.path.exists(STORE) else {}
        runs = {}
        for i, (key, kw) in enumerate(plan().items()):
            runs[key] = LC.run_lwpc("c%02d" % i, **kw)
        meta.update({"weak_field_gauss": LC.B_WEAK, "ground": {"sigma": 4.0, "epsr": 81.0}, "power_kw": 1.0,
                     "note": "LWPC 2.1 outputs for a uniform path (PRESEG). Angles in degrees at the reference height of 50 km, "
                             "amplitude in dB above 1 uV/m, phase in degrees with the sign convention of LWPC."})
        os.makedirs(os.path.dirname(STORE), exist_ok=True)
        json.dump({"meta": meta, "runs": LC.runs_to_json(runs)}, open(STORE, "w"))
        print("ran LWPC %d times and stored the outputs in %s" % (len(runs), STORE))
        if os.environ.get("LWPC_BIN_STEP"):
            setup = {"bin": os.environ["LWPC_BIN_STEP"], "lib": os.environ.get("LWPC_LIB_STEP", ""), "run": os.environ["LWPC_RUN_STEP"]}
            # the test copy with the step of LWPC must return the outputs of LWPC itself
            ref = runs["day_24.0_weak"]
            chk = LC.run_lwpc("s00", 24.0, 71.0, 0.39, setup=dict(setup, env={"LWPC_DSTEP": "%g" % STEP_LWPC}))
            same = float(max(np.abs(chk["amp_db"] - ref["amp_db"]).max(), np.abs(chk["phase_deg"] - ref["phase_deg"]).max()))
            if same > 1.0e-3:
                raise RuntimeError("the test copy of LWPC does not reproduce LWPC (%.2e)" % same)
            sruns = {}
            for i, (key, (kw, fac)) in enumerate(step_plan().items()):
                sruns[key] = LC.run_lwpc("s%02d" % (i + 1), setup=dict(setup, env={"LWPC_DSTEP": "%g" % fac}), **kw)
            smeta = {"note": "Outputs of a test copy of LWPC 2.1 in which the step of the numerical derivative of the mode function "
                             "is multiplied by the factor in the key (LWPC itself: 2). See lwpc_reference/README.md.",
                     "test_copy_against_lwpc_at_factor_2": same}
            json.dump({"meta": smeta, "runs": LC.runs_to_json(sruns)}, open(STORE_STEP, "w"))
            print("ran the test copy of LWPC %d times and stored the outputs in %s" % (len(sruns), STORE_STEP))
    obj = json.load(open(STORE))
    step = LC.runs_from_json(json.load(open(STORE_STEP))["runs"]) if os.path.exists(STORE_STEP) else None
    return obj.get("meta", {}), LC.runs_from_json(obj["runs"]), step


def spread(rows, key):
    v = [r[key] for r in rows]
    return [float(min(v)), float(max(v))]


def tm_modes(L):
    """Modes that a vertical dipole excites (with the weak field LWPC also lists the other polarization)."""
    return L["exc_db"] > -20.0


def window(L):
    return (L["dist"] >= D_LO) & (L["dist"] <= D_HI)


def main():
    meta, runs, step = get_runs("--run-lwpc" in sys.argv)
    R = {"meta": meta, "settings": {"cases": [list(c) for c in CASES], "freqs_khz": list(FREQS), "range_km": [D_LO, D_HI],
                                    "weak_field_gauss": LC.B_WEAK, "n0_lwpc_m3": LC.N0_LWPC, "nu0_lwpc": LC.NU0_LWPC, "earth_radius_lwpc_km": LC.RE_LWPC}}

    # ------------------------------------------------------------------ 1
    worst = 0.0
    for name, hp, be in CASES:
        f = 24.0e3
        z, eps = SV.make_grid(lambda zz: P.wait_density(zz, hp, be), P.collision_frequency, f, dz=0.05)
        s0, e0 = SV.select_modes(*SV.solve_modes(z, eps, f, delta=P.ground_impedance(f)), f, 50.0)
        s1, e1, _ = LC.our_modes(f, hp, be, form="exact", a=P.A_EARTH, n0=1.43e13, nu0=1.816e11, max_atten=50.0)
        worst = max(worst, float(np.abs(s1 - s0).max()), float(np.abs(e1 / e0 - 1).max()))
    f = 24.0e3
    const = 1.0e-3 * 0.25 * np.sqrt(6.0e3 * LC.ETA0 / SV.wavenumber(f)) * 1.0e6 / np.sqrt(LC.RE_LWPC) * SV.wavenumber(f)
    R["tool_check"] = {"exact_form_against_solver_py": worst, "field_constant_db": float(20 * np.log10(const / (682.2408 * np.sqrt(24.0))))}
    print("1. tools against solver.py: largest difference %.1e; field constant against LWPC's: %+.3f dB" % (worst, R["tool_check"]["field_constant_db"]))

    # ------------------------------------------------------------------ 2
    print("2. LWPC (field %.0e gauss) against our solver, %d to %d km" % (LC.B_WEAK, D_LO, D_HI))
    R["cases"] = {}
    curves, sols_all = {}, {}
    for name, hp, be in CASES:
        for f_khz in FREQS:
            L = runs["%s_%.1f_weak" % (name, f_khz)]
            f = f_khz * 1e3
            tm, m, d = tm_modes(L), window(L), L["dist"]
            row = {"lwpc_heights": list(L["heights"]), "lwpc_modes_summed": int(len(L["s"])), "lwpc_tm_modes": int(tm.sum()),
                   "lwpc_atten": L["atten"][tm].tolist(), "lwpc_v_over_c": L["v_over_c"][tm].tolist()}
            sols = {}
            for form, cut in (("exact", None), ("first_order", None), ("lwpc_as_coded", L["heights"][2])):
                s, exc, _ = LC.our_modes(f, hp, be, form=form, max_atten=50.0, cut_below=cut)
                sols[form] = (s, exc)
                j = LC.match_modes(L["s"][tm], s)
                low = (L["atten"][tm] < 20.0) & (j >= 0)
                st = {"max_dS": float(np.abs(s[j[low]] - L["s"][tm][low]).max()), "atten": SV.attenuation_db_per_mm(s[j[j >= 0]], f).tolist(),
                      "v_over_c": (1.0 / s[j[j >= 0]].real).tolist()}
                if form != "lwpc_as_coded":            # its field is compared in part 3
                    st.update(LC.difference(LC.field_uv_per_m(d[m], f, s, exc), L, m))
                row[form] = st
            se, ee = sols["exact"]
            j = LC.match_modes(L["s"][tm], se)
            row["lwpc_S_our_excitation"] = LC.difference(LC.field_uv_per_m(d[m], f, L["s"][tm], ee[j]), L, m)
            r = LC.field_uv_per_m(d[m], f, *sols["first_order"]) / LC.field_uv_per_m(d[m], f, se, ee)
            row["first_order_against_exact"] = {"amp_rms": float(np.sqrt(np.mean((DB * np.log(np.abs(r)))**2))), "amp_max": float(np.abs(DB * np.log(np.abs(r))).max()),
                                                "ph_rms": float(np.sqrt(np.mean(np.degrees(np.angle(r))**2))), "ph_max": float(np.abs(np.degrees(np.angle(r))).max())}
            R["cases"]["%s_%.1f" % (name, f_khz)] = row
            sols_all[(name, f_khz)] = sols
            print("   %-5s %.1f kHz: exact form: amp rms %.3f, largest %.3f dB, phase rms about mean %.2f deg | first order form: %.3f, %.3f dB, %.2f deg | LWPC's equations: largest |dS| %.1e"
                  % (name, f_khz, row["exact"]["amp_rms"], row["exact"]["amp_max"], row["exact"]["ph_rms_about_mean"],
                     row["first_order"]["amp_rms"], row["first_order"]["amp_max"], row["first_order"]["ph_rms_about_mean"], row["lwpc_as_coded"]["max_dS"]))
            if f_khz == 24.0:
                mm = (d >= 600.0) & (d <= 4000.0)
                curves[name + "_dist"], curves[name + "_lwpc_amp"], curves[name + "_lwpc_phase"] = d[mm], L["amp_db"][mm], L["phase_deg"][mm]
                for form in sols:
                    curves[name + "_" + form] = LC.field_uv_per_m(d[mm], f, *sols[form])
    rows = list(R["cases"].values())
    keys = ("amp_rms", "amp_max", "ph_rms", "ph_rms_about_mean", "ph_max_dev", "ph_mean", "max_dS")
    R["summary"] = {form: {k: spread([r[form] for r in rows], k) for k in keys} for form in ("exact", "first_order")}
    R["summary"]["lwpc_as_coded"] = {"max_dS": spread([r["lwpc_as_coded"] for r in rows], "max_dS")}
    R["summary"]["lwpc_S_our_excitation"] = {k: spread([r["lwpc_S_our_excitation"] for r in rows], k) for k in ("amp_rms", "amp_max", "ph_rms_about_mean", "ph_mean")}
    R["summary"]["first_order_against_exact"] = {k: spread([r["first_order_against_exact"] for r in rows], k) for k in ("amp_rms", "amp_max", "ph_rms", "ph_max")}
    for form in ("exact", "first_order"):
        q = R["summary"][form]
        print("   nine cases, %-11s form: amp rms %.2f to %.2f dB, largest %.2f to %.2f dB; phase rms %.1f to %.1f deg (about its mean %.1f to %.1f deg, mean %+.1f to %+.1f deg); largest |dS| %.1e to %.1e"
              % ((form,) + tuple(q["amp_rms"]) + tuple(q["amp_max"]) + tuple(q["ph_rms"]) + tuple(q["ph_rms_about_mean"]) + tuple(q["ph_mean"]) + tuple(q["max_dS"])))
    # by profile, the largest value among the three frequencies (the table of the paper)
    R["by_profile"] = {}
    for name, _, _ in CASES:
        rr = [R["cases"]["%s_%.1f" % (name, fk)] for fk in FREQS]
        R["by_profile"][name] = {form: {k: float(max(r[form][k] for r in rr)) for k in ("amp_rms", "amp_max", "ph_rms")} for form in ("exact", "first_order")}
        R["by_profile"][name]["lwpc_as_coded_max_dS"] = float(max(r["lwpc_as_coded"]["max_dS"] for r in rr))
        b = R["by_profile"][name]
        print("   %-5s largest of the three frequencies: exact form %.2f dB, %.1f deg (largest single difference %.2f dB) | first order form %.2f dB, %.1f deg (%.2f dB) | equations of LWPC |dS| %.1e"
              % (name, b["exact"]["amp_rms"], b["exact"]["ph_rms"], b["exact"]["amp_max"], b["first_order"]["amp_rms"], b["first_order"]["ph_rms"], b["first_order"]["amp_max"], b["lwpc_as_coded_max_dS"]))
    print("   nine cases, our solver with the equations of LWPC: largest |dS| %.1e to %.1e" % tuple(R["summary"]["lwpc_as_coded"]["max_dS"]))
    q = R["summary"]["lwpc_S_our_excitation"]
    print("   nine cases, LWPC eigenvalues with our excitation factors: amp rms %.3f to %.3f dB; phase rms about mean %.2f to %.2f deg; constant offset %+.2f to %+.2f deg"
          % (tuple(q["amp_rms"]) + tuple(q["ph_rms_about_mean"]) + tuple(q["ph_mean"])))
    os.makedirs("results", exist_ok=True)
    np.savez(os.path.join("results", "lwpc_curves.npz"), **curves)

    # ------------------------------------------------------------------ 3
    if step is not None:
        print("3. inside LWPC: test copy of LWPC with a smaller step of its numerical derivative (LWPC: factor %g)" % STEP_LWPC)
        facs = (STEP_LWPC,) + STEP_FACTORS
        I = {"step_factors": list(facs), "cases": {}}
        zb, off = [], []
        for name, hp, be in CASES:
            for f_khz in FREQS:
                f = f_khz * 1e3
                se, ee = sols_all[(name, f_khz)]["exact"]
                sc, ec = sols_all[(name, f_khz)]["lwpc_as_coded"]
                row = {"offset_deg": [], "as_coded": {}}
                for fac in facs:
                    L = runs["%s_%.1f_weak" % (name, f_khz)] if fac == STEP_LWPC else step["%s_%.1f_step%g" % (name, f_khz, fac)]
                    tm, m, d = tm_modes(L), window(L), L["dist"]
                    j = LC.match_modes(L["s"][tm], se)
                    row["offset_deg"].append(LC.difference(LC.field_uv_per_m(d[m], f, L["s"][tm], ee[j]), L, m)["ph_mean"])
                    st = LC.difference(LC.field_uv_per_m(d[m], f, sc, ec), L, m)
                    row["as_coded"]["%g" % fac] = {k: st[k] for k in ("amp_mean", "amp_rms_about_mean", "ph_mean", "ph_rms", "ph_rms_about_mean")}
                c = np.polyfit(facs, row["offset_deg"], 1)
                row["offset_at_zero_step_deg"], row["offset_slope_deg"] = float(c[1]), float(c[0])
                I["cases"]["%s_%.1f" % (name, f_khz)] = row
                zb.append(runs["%s_%.1f_weak" % (name, f_khz)]["heights"][2])
                off.append(row["as_coded"]["%g" % STEP_FACTORS[-1]]["amp_mean"])
        # the same for two lower limits of LWPC's integration (day, 24 kHz)
        for lab, _ in LOW_LIMITS:
            L = step["day_24.0_%s_step%g" % (lab, STEP_FACTORS[-1])]
            tm, m, d = tm_modes(L), window(L), L["dist"]
            s, e, _ = LC.our_modes(24.0e3, 71.0, 0.39, form="lwpc_as_coded", max_atten=50.0, cut_below=L["heights"][2])
            j = LC.match_modes(L["s"][tm], s)
            low = (L["atten"][tm] < 20.0) & (j >= 0)
            st = LC.difference(LC.field_uv_per_m(d[m], 24.0e3, s, e), L, m)
            I["cases"]["day_24.0_" + lab] = {"lower_limit_km": L["heights"][2], "max_dS": float(np.abs(s[j[low]] - L["s"][tm][low]).max()),
                                            "as_coded": {"%g" % STEP_FACTORS[-1]: {k: st[k] for k in ("amp_mean", "amp_rms_about_mean", "ph_mean", "ph_rms", "ph_rms_about_mean")}}}
            zb.append(L["heights"][2])
            off.append(st["amp_mean"])
        zb, off = np.array(zb), np.array(off)
        # constant amplitude factor of LWPC against the lower limit z_b of its integration: exp(alpha (z_b - z0))
        z0 = float(np.mean(zb + off / (DB * LC.ALPHA_LWPC)))
        res = off + DB * LC.ALPHA_LWPC * (zb - z0)
        nine = [I["cases"]["%s_%.1f" % (n, fk)] for n, _, _ in CASES for fk in FREQS]
        small = "%g" % STEP_FACTORS[-1]
        I["summary"] = {"offset_deg": {"%g" % fac: [float(min(r["offset_deg"][i] for r in nine)), float(max(r["offset_deg"][i] for r in nine))] for i, fac in enumerate(facs)},
                        "offset_at_zero_step_deg": spread(nine, "offset_at_zero_step_deg"),
                        "as_coded_small_step": {k: spread([r["as_coded"][small] for r in nine], k) for k in ("amp_mean", "amp_rms_about_mean", "ph_mean", "ph_rms", "ph_rms_about_mean")},
                        "as_coded_lwpc_step": {k: spread([r["as_coded"]["%g" % STEP_LWPC] for r in nine], k) for k in ("amp_mean", "amp_rms_about_mean", "ph_mean", "ph_rms", "ph_rms_about_mean")},
                        "lower_limits_km": [float(zb.min()), float(zb.max())], "amp_constant_z0_km": z0,
                        "amp_constant_residual_db": float(np.abs(res).max()), "n_runs_amp_constant": int(len(zb))}
        R["inside_lwpc"] = I
        q = I["summary"]
        print("   constant phase offset of LWPC against our mode sum with its own eigenvalues: "
              + "; ".join("factor %g: %+.2f to %+.2f deg" % (fac, q["offset_deg"]["%g" % fac][0], q["offset_deg"]["%g" % fac][1]) for fac in facs)
              + "; straight line to zero step: %+.2f to %+.2f deg" % tuple(q["offset_at_zero_step_deg"]))
        a = q["as_coded_small_step"]
        print("   our solver with the equations of LWPC against LWPC at factor %s: amplitude rms about its mean %.3f to %.3f dB, phase rms %.2f to %.2f deg (mean %+.2f to %+.2f deg, about its mean %.2f to %.2f deg)"
              % ((small,) + tuple(a["amp_rms_about_mean"]) + tuple(a["ph_rms"]) + tuple(a["ph_mean"]) + tuple(a["ph_rms_about_mean"])))
        print("   constant amplitude difference %.3f to %.3f dB; it follows exp(alpha (z_b - %.1f km)) within %.3f dB in %d runs with the lower limit z_b of LWPC's integration from %.1f to %.1f km"
              % (off.min(), off.max(), z0, q["amp_constant_residual_db"], len(zb), zb.min(), zb.max()))
    else:
        print("3. skipped: %s is missing" % STORE_STEP)

    # ------------------------------------------------------------------ 4
    R["weak_field"] = {}
    for name, hp, be in CASES:
        ref = runs["%s_24.0_weak" % name]
        m = window(ref)
        R["weak_field"][name] = {}
        for b in WEAK_FIELDS:
            L = runs["%s_24.0_B%g" % (name, b)]
            R["weak_field"][name]["%g" % b] = [float(np.abs(L["amp_db"][m] - ref["amp_db"][m]).max()),
                                               float(np.abs(LC.unwrap_deg(L["phase_deg"][m]) - LC.unwrap_deg(ref["phase_deg"][m])).max())]
    print("4. LWPC at 24 kHz, change against %.0e gauss (largest dB, deg): " % LC.B_WEAK
          + "; ".join("%s " % n + ", ".join("%s G: %.4f, %.3f" % (k, v[0], v[1]) for k, v in R["weak_field"][n].items()) for n in R["weak_field"]))
    L1, L2 = runs["day_24.0_weak"], runs["day_24.0_low"]
    t1, t2 = tm_modes(L1), tm_modes(L2)
    s_low, _, _ = LC.our_modes(24.0e3, 71.0, 0.39, form="lwpc_as_coded", max_atten=50.0, cut_below=L2["heights"][2])
    R["lower_limit"] = {"default_km": L1["heights"][2], "low_km": L2["heights"][2], "lwpc_default_atten": L1["atten"][t1][:3].tolist(),
                        "lwpc_low_atten": L2["atten"][t2][:3].tolist(), "ours_low_atten": SV.attenuation_db_per_mm(s_low[:3], 24.0e3).tolist()}
    print("   lower limit of LWPC's integration, day at 24 kHz, attenuation of modes 1 to 3: default (%.1f km) %s, moved to %.1f km %s, ours with that limit %s dB/Mm"
          % (L1["heights"][2], np.round(L1["atten"][t1][:3], 3), L2["heights"][2], np.round(L2["atten"][t2][:3], 3), np.round(R["lower_limit"]["ours_low_atten"], 3)))

    # ------------------------------------------------------------------ 5
    print("5. shift of the fitted profile when noise free signals of one model are fitted with another (15 data points)")
    R["fit"] = {}
    idx_of = lambda L: [int(np.argmin(np.abs(L["dist"] - x))) for x in LC.FIT_DIST]
    for name, hp, be in CASES:
        d_exact = LC.model_fields(hp, be, "exact", dz=0.05)
        d_lwpc = np.concatenate([LC.lwpc_field(runs["%s_%.1f_weak" % (name, f)], idx_of(runs["%s_%.1f_weak" % (name, f)])) for f in LC.FIT_FREQS])
        R["fit"][name] = {}
        for key, data, form in (("exact_data_first_order_model", d_exact, "first_order"), ("lwpc_data_first_order_model", d_lwpc, "first_order"),
                                ("lwpc_data_exact_model", d_lwpc, "exact")):
            x, chi2 = LC.fit(data, [hp, be], form)
            R["fit"][name][key] = {"dhp": float(x[0] - hp), "dbeta": float(x[1] - be), "chi2": chi2,
                                   "dens65_pct": LC.density_shift_pct(hp, be, x[0], x[1], 65.0), "dens85_pct": LC.density_shift_pct(hp, be, x[0], x[1], 85.0)}
            print("   %-5s %-28s: h' %+.3f km, beta %+.4f per km, density at 65 km %+.1f%%, at 85 km %+.1f%%, chi2 left %.1f"
                  % (name, key, x[0] - hp, x[1] - be, R["fit"][name][key]["dens65_pct"], R["fit"][name][key]["dens85_pct"], chi2))

    # ------------------------------------------------------------------ 6
    print("6. LWPC with a real field (%.1f gauss, dip %.0f deg) against LWPC with the field nearly off, worst of the three frequencies" % (REAL_FIELD, REAL_DIP))
    R["real_field"] = {}
    for name, hp, be in CASES:
        R["real_field"][name] = {}
        for az in AZIMUTHS:
            rows, data = [], []
            for f_khz in FREQS:
                ref, L = runs["%s_%.1f_weak" % (name, f_khz)], runs["%s_%.1f_real_az%d" % (name, f_khz, az)]
                m = window(ref)
                da = L["amp_db"][m] - ref["amp_db"][m]
                dp = LC.unwrap_deg(L["phase_deg"][m]) - LC.unwrap_deg(ref["phase_deg"][m])
                dp -= np.round(np.median(dp) / 360) * 360
                rows.append((np.sqrt(np.mean(da**2)), np.abs(da).max(), np.sqrt(np.mean(dp**2)), np.abs(dp).max()))
                data.append(LC.lwpc_field(L, idx_of(L)))
            rows = np.array(rows)
            x, chi2 = LC.fit(np.concatenate(data), [hp, be], "exact")
            L24 = runs["%s_24.0_real_az%d" % (name, az)]
            R["real_field"][name]["azimuth_%d" % az] = {"amp_rms": float(rows[:, 0].max()), "amp_max": float(rows[:, 1].max()), "ph_rms": float(rows[:, 2].max()),
                                                         "ph_max": float(rows[:, 3].max()), "dhp": float(x[0] - hp), "dbeta": float(x[1] - be), "chi2": chi2,
                                                         "lowest_attenuation_24khz": float(np.min(L24["atten"][L24["exc_db"] > -10]))}
            q = R["real_field"][name]["azimuth_%d" % az]
            print("   %-5s azimuth %3d: amplitude change rms %.2f, largest %.2f dB; phase change rms %.1f deg | isotropic fit: h' %+.2f km, beta %+.3f, chi2 left %.0f"
                  % (name, az, q["amp_rms"], q["amp_max"], q["ph_rms"], q["dhp"], q["dbeta"], q["chi2"]))

    json.dump(R, open(os.path.join("results", "lwpc_comparison.json"), "w"), indent=1)
    print("saved results/lwpc_comparison.json and results/lwpc_curves.npz")


if __name__ == "__main__":
    main()
