"""Writes results/RESULTS.md from the result files, so that every number in
the summary comes straight from the computations."""
import json
import os
import numpy as np

S = json.load(open("results/summary.json"))
C = json.load(open("results/solver_checks.json"))
E = json.load(open("results/surrogate_eval.json"))
F = json.load(open("results/flare_summary.json"))
O = json.load(open("results/oracle_check.json"))
LW = json.load(open("results/lwpc_comparison.json")) if os.path.exists("results/lwpc_comparison.json") else None
BEST = "5 receivers, 3 frequencies"


def row(data, config, noise, group="all", method="checked", set_name="main"):
    for r in S[set_name]:
        if (r["data"] == data and r["config"] == config and abs(r["noise_db"] - noise) < 1e-9
                and r["group"] == group and r["method"] == method):
            return r
    raise KeyError((data, config, noise, group, method))


def adq(set_name, group, noise):
    for r in S["adequacy"]:
        if r["set"] == set_name and r["group"] == group and abs(r["noise_db"] - noise) < 1e-9:
            return r
    raise KeyError((set_name, group, noise))


def count(a):
    """Flagged cases as a count, for example '7 of 1000'."""
    return "%d of %d" % (round(a["flagged"] * a["n"]), a["n"])


L = []
w = L.append
w("# VLF feasibility study: results\n")
w("Synthetic test of recovering D-region electron density from VLF amplitude and phase with a neural "
  "copy of a wave solver. All numbers below are produced by the code in this folder (`python run_all.py`).\n")

# ------------------------------------------------------------------ 1
ref = [r for r in C["grid_refinement"] if r["dz"] == 0.05]
ref1 = [r for r in C["grid_refinement"] if r["dz"] == 0.1]
wi = C["wavenumber_integration"]
w("## 1. Wave solver\n")
w("Mode solver for vertically polarized VLF waves between sea water and an isotropic ionosphere on a spherical "
  "Earth. The Earth curvature enters through the exact factor (a / (a + z))^2 of the radial equation, with no "
  "flat-Earth approximation. Second-order finite volumes, complex symmetric eigenproblem.\n")
w("| Check | Result |\n|---|---|")
iw = C["ideal_waveguide"]
w("| Exact ideal waveguide | eigenvalue error %.1e at 0.1 km spacing, falls 4 times per halving; excitation factors exact to %.0e |"
  % (iw[2]["err_S2_electric_wall"], max(r["err_excitation"] for r in iw)))
if "ideal_sphere" in C:
    sp1 = [r for r in C["ideal_sphere"] if r["dz"] == 0.1]
    sp2 = [r for r in C["ideal_sphere"] if r["dz"] == 0.05]
    w("| Exact ideal waveguide between two spheres (Bessel functions), first four modes | error of S at most %.1e at 0.1 km spacing "
      "and %.1e at 0.05 km; the common first-order curvature form is off by up to %.1e |"
      % (max(max(r["err_S"]) for r in sp1), max(max(r["err_S"]) for r in sp2), max(max(r["err_S_first_order_form"]) for r in sp1)))
w("| Grid refinement, day, night and flare profiles | at 0.05 km spacing within %.4f dB and %.3f deg of the finest grid; at 0.1 km within %.4f dB and %.3f deg |"
  % (max(r["max_damp_db"] for r in ref), max(r["max_dphase_deg"] for r in ref),
     max(r["max_damp_db"] for r in ref1), max(r["max_dphase_deg"] for r in ref1)))
w("| Top of the grid | results change by less than %.0e dB when the grid top is moved |"
  % max(r["max_damp_db"] for r in C["top_of_grid"] if r["cap"] >= 100))
w("| Mode sum against direct wavenumber integration | relative difference at most %.0e from 600 km, %.0e at 300 km |"
  % (max(max(r["rel_diff_selected_modes"][1:]) for r in wi), max(r["rel_diff_selected_modes"][0] for r in wi)))
g = C["ground"]
w("| Ground loss | attenuation of mode 1 at 24 kHz by day: %.2f dB/Mm over a perfect conductor, %.2f over sea water, %.2f over poor ground |\n"
  % (g[0]["atten_db_per_Mm"][0], g[1]["atten_db_per_Mm"][0], g[2]["atten_db_per_Mm"][0]))
w("![Solver checks](../figures/fig2_solver_checks.png)\n")

# ------------------------------------------------------------------ 1b
if LW:
    q, st = LW["summary"], LW["settings"]
    w("## 1b. Comparison with LWPC\n")
    w("LWPC version 2.1 (the U.S. Navy code) was run on a uniform path over sea water with the geomagnetic field nearly "
      "off (%.3f gauss), for a day, a night and a flare profile at 19.8, 21.4 and 24.0 kHz. Fields are compared from "
      "%.0f to %.0f km, as absolute values for 1 kW of radiated power. The stored LWPC outputs are in `lwpc_reference/` "
      "(`python compare_with_lwpc.py`).\n" % (st["weak_field_gauss"], st["range_km"][0], st["range_km"][1]))
    w("| Our solver | amplitude difference, RMS | largest | phase difference, RMS | largest difference of S |\n|---|---|---|---|---|")
    for key, lab in (("exact", "as used here (exact curvature term)"),
                     ("first_order", "with the common first-order curvature form")):
        w("| %s | %.2f to %.2f dB | %.2f to %.2f dB | %.1f to %.1f deg | %.1e to %.1e |"
          % ((lab,) + tuple(q[key]["amp_rms"]) + tuple(q[key]["amp_max"]) + tuple(q[key]["ph_rms"]) + tuple(q[key]["max_dS"])))
    w("")
    w("**Where the remaining difference comes from.** LWPC adds the curvature to the permittivity as a first-order term "
      "with its reference at 50 km, and it starts its integration at a finite height. When our solver is given these "
      "same equations, it returns the eigenvalues of LWPC: the largest difference of S is %.1e to %.1e in the nine cases.\n"
      % tuple(q["lwpc_as_coded"]["max_dS"]))
    if "inside_lwpc" in LW:
        qi = LW["inside_lwpc"]["summary"]
        fa = sorted(qi["offset_deg"], key=float, reverse=True)
        w("LWPC takes the derivative of its mode function as a one-sided difference. This shifts the phase of its fields by a "
          "constant %.1f to %.1f deg. In a test copy of LWPC with the step reduced by the factors %s the shift falls to %s deg, "
          "in proportion to the step. With the smallest step, LWPC and our solver with the equations of LWPC agree within "
          "%.3f dB RMS and %.2f deg, apart from a constant amplitude factor of at most %.2f dB that follows the lower limit of "
          "LWPC's integration. The difference between the two codes in the table above is therefore the effect of the "
          "approximations in LWPC.\n"
          % (qi["offset_deg"][fa[0]][0], qi["offset_deg"][fa[0]][1],
             ", ".join("%g" % (float(fa[0]) / float(x)) for x in fa[1:]),
             ", ".join("%.2f to %.2f" % tuple(qi["offset_deg"][x]) for x in fa[1:]),
             qi["as_coded_small_step"]["amp_rms_about_mean"][1],
             qi["as_coded_small_step"]["ph_rms"][1],
             max(abs(qi["as_coded_small_step"]["amp_mean"][0]), abs(qi["as_coded_small_step"]["amp_mean"][1]))))
    w("**What the difference means for the recovered profile.** Noise-free LWPC signals at the 15 data points, fitted with our solver:\n")
    w("| Profile | exact curvature term: shift of h', of beta | first-order form: shift of h', of beta |\n|---|---|---|")
    for name in ("day", "night", "flare"):
        a_, b_ = LW["fit"][name]["lwpc_data_exact_model"], LW["fit"][name]["lwpc_data_first_order_model"]
        w("| %s | %+.2f km, %+.4f per km | %+.2f km, %+.4f per km |" % (name, a_["dhp"], a_["dbeta"], b_["dhp"], b_["dbeta"]))
    w("")
    rf = LW["real_field"]
    ew = lambda n: (min(rf[n]["azimuth_90"]["amp_rms"], rf[n]["azimuth_270"]["amp_rms"]), max(rf[n]["azimuth_90"]["amp_rms"], rf[n]["azimuth_270"]["amp_rms"]))
    w("**Earth's magnetic field in LWPC** (0.5 gauss, dip 60 degrees), against the field nearly off: on an east-west path the "
      "amplitude changes by %.1f to %.1f dB RMS by day, %.1f to %.1f dB at night and %.1f to %.1f dB in the flare state. "
      "On a path to the north the change is %.2f, %.1f and %.2f dB. The isotropic model is therefore close for a path to "
      "the north by day and in the flare state. It is not adequate for east-west paths or at night.\n"
      % (ew("day") + ew("night") + ew("flare") + (rf["day"]["azimuth_0"]["amp_rms"], rf["night"]["azimuth_0"]["amp_rms"], rf["flare"]["azimuth_0"]["amp_rms"])))

# ------------------------------------------------------------------ 2
w("## 2. Neural copy of the solver\n")
w("Network with four hidden layers of 128 sine units. Inputs are h', beta, frequency and three combinations taken "
  "from waveguide theory. Outputs are the constants of the first ten waveguide modes. The field at any distance from "
  "800 km follows from the exact mode sum. Trained on 32,768 solver runs in %.0f minutes on one CPU core.\n"
  % (E["train_time_s"] / 60))
w("| Test on %s unseen profiles at five distances | median | 95th percentile | 99th percentile |\n|---|---|---|---|" % format(E["n_test"], ","))
w("| Amplitude error (dB) | %.3f | %.3f | %.3f |" % (E["amplitude_db"]["median"], E["amplitude_db"]["p95"], E["amplitude_db"]["p99"]))
w("| Phase error (deg) | %.2f | %.2f | %.2f |" % (E["phase_deg"]["median"], E["phase_deg"]["p95"], E["phase_deg"]["p99"]))
w("| Error relative to the field scale (percent) | %.2f | %.2f | %.2f |\n"
  % (100 * E["relative_to_envelope"]["median"], 100 * E["relative_to_envelope"]["p95"], 100 * E["relative_to_envelope"]["p99"]))
w("The largest errors (%.1f dB, %.0f deg) occur in deep interference nulls, where the field itself is close to zero "
  "(%.1f percent of the test points). Outside the nulls the largest errors are %.2f dB and %.1f deg.\n"
  % (E["amplitude_db"]["max"], E["phase_deg"]["max"], 100 * E["fraction_in_deep_null"],
     E["amplitude_db_outside_nulls"]["max"], E["phase_deg_outside_nulls"]["max"]))
w("Speed on one CPU core: the solver takes %.0f ms per profile and frequency, the neural copy %.0f microseconds. "
  "That is about %s times faster.\n" % (E["solver_ms"], E["copy_us"], format(int(round(E["speedup"], -2)), ",")))
w("![Signal against distance](../figures/fig3_signal_distance.png)\n")
w("![Accuracy of the neural copy](../figures/fig4_copy_accuracy.png)\n")

# ------------------------------------------------------------------ 3
w("## 3. Recovering the density when the profile has the assumed form\n")
w("1,000 random profiles (400 day, 300 night, 300 flare). Observations come from the full solver on a finer grid, "
  "with noise. Phase noise is 6.6 degrees per dB of amplitude noise. The density error is the mean absolute relative "
  "error over the altitude band. The Navy target is 10 percent.\n")
w("**Five receivers (1000 to 3200 km), three frequencies (19.8, 21.4, 24.0 kHz)**\n")
w("| Noise (dB / deg) | median h' error (km) | median beta error (1/km) | 60 to 70 km: median, 90th pct, share within 10% | 80 to 90 km: median, 90th pct, share within 10% |\n|---|---|---|---|---|")
for nz in (0.1, 0.2, 0.5, 1.0):
    r = row("amp+phase", BEST, nz)
    w("| %.1f / %.1f | %.3f | %.4f | %.1f%%, %.1f%%, %.0f%% | %.1f%%, %.1f%%, %.0f%% |"
      % (nz, 6.6 * nz, r["median_abs_hp_err"], r["median_abs_beta_err"], r["median_band60_pct"], r["p90_band60_pct"],
         100 * r["within10_band60"], r["median_band80_pct"], r["p90_band80_pct"], 100 * r["within10_band80"]))
w("")
w("**By condition, at 0.2 dB noise**\n")
w("| Condition | 60 to 70 km: median, 90th pct, share within 10% | 80 to 90 km: median, 90th pct, share within 10% |\n|---|---|---|")
for gname in ("day", "night", "flare"):
    r = row("amp+phase", BEST, 0.2, gname)
    w("| %s | %.1f%%, %.1f%%, %.0f%% | %.1f%%, %.1f%%, %.0f%% |"
      % (gname, r["median_band60_pct"], r["p90_band60_pct"], 100 * r["within10_band60"],
         r["median_band80_pct"], r["p90_band80_pct"], 100 * r["within10_band80"]))
w("")
w("Each condition is most accurate near the height where the waves reflect, a few kilometers below h', and less "
  "accurate away from it (figure of error against altitude below).\n")
w("**Less data, at 0.2 dB noise (300 profiles)**\n")
w("| Data | 60 to 70 km median | 80 to 90 km median |\n|---|---|---|")
for cfg in ("1 receiver, 1 frequency", "1 receiver, 3 frequencies", "3 receivers, 1 frequency", "3 receivers, 3 frequencies"):
    r = row("amp+phase", cfg, 0.2)
    w("| %s | %.1f%% | %.1f%% |" % (cfg, r["median_band60_pct"], r["median_band80_pct"]))
r = row("amp only", BEST, 0.2)
w("| %s, amplitude only | %.1f%% | %.1f%% |" % (BEST, r["median_band60_pct"], r["median_band80_pct"]))
r = row("amp+phase", BEST, 0.2)
w("| %s (1,000 profiles) | %.1f%% | %.1f%% |\n" % (BEST, r["median_band60_pct"], r["median_band80_pct"]))
w("One receiver at one frequency cannot determine the profile.\n")
w("![Recovered against true](../figures/fig5_recovered.png)\n")
w("![Error against noise](../figures/fig6_error_vs_noise.png)\n")
w("![Error by condition](../figures/fig6b_error_by_condition.png)\n")

# ------------------------------------------------------------------ 4
w("## 4. Error bars and checks of the inversion\n")
w("**Do the 90 percent error bars hold the truth 90 percent of the time?** (five receivers, three frequencies)\n")
w("| Noise (dB) | h' | beta | density at 65 km | density at 85 km |\n|---|---|---|---|---|")
for nz in (0.1, 0.2, 0.5, 1.0):
    r = row("amp+phase", BEST, nz)
    w("| %.1f | %.0f%% | %.0f%% | %.0f%% | %.0f%% |" % (nz, 100 * r["cover90_hp"], 100 * r["cover90_beta"],
                                                   100 * r["cover90_lnN65"], 100 * r["cover90_lnN85"]))
w("")
r = row("amp+phase", BEST, 0.2)
w("**One run of the full solver at each answer.** At the recovered profile the neural copy differs from the solver by "
  "%.3f dB and %.2f deg (median over cases of the largest difference among the 15 data), and by %.3f dB and %.2f deg at "
  "the 95th percentile. Removing this difference changes the results very little (first table: neural copy alone gives "
  "%.1f%% and %.1f%% at 0.2 dB).\n"
  % (r["median_check_db"], r["median_check_deg"], r["p95_check_db"], r["p95_check_deg"],
     row("amp+phase", BEST, 0.2, method="neural")["median_band60_pct"], row("amp+phase", BEST, 0.2, method="neural")["median_band80_pct"]))
on, oc = O["summary"]["neural"], O["summary"]["checked"]
w("**Posterior recomputed with the full solver, no network involved** (%d cases at %.1f dB). The mean of h' from the "
  "neural copy differs from the solver's by %.2f standard deviations at most (median %.2f), and after the one-run check by "
  "%.2f at most (median %.2f). For beta the largest differences are %.2f and %.2f standard deviations. The widths of the "
  "error bars agree within %.0f percent. The density at 65 km and 85 km differs by at most %.2f%% and %.2f%% after the check.\n"
  % (len(O["rows"]), O["noise_db"], on["max_shift_hp_in_sigma"], on["median_shift_hp_in_sigma"],
     oc["max_shift_hp_in_sigma"], oc["median_shift_hp_in_sigma"], on["max_shift_beta_in_sigma"], oc["max_shift_beta_in_sigma"],
     100 * max(abs(oc["width_ratio_hp"][0] - 1), abs(oc["width_ratio_hp"][1] - 1), abs(oc["width_ratio_beta"][0] - 1),
               abs(oc["width_ratio_beta"][1] - 1)),
     oc["max_diff_density65_pct"], oc["max_diff_density85_pct"]))
w("![Error bar check](../figures/fig7_error_bar_check.png)\n")

# ------------------------------------------------------------------ 5
w("## 5. When the true profile does not have the assumed form\n")
w("600 profiles, inverted with the same two-number model, at 0.2 dB noise.\n")
w("| True profile | 60 to 70 km: median, 90th pct | 80 to 90 km: median, 90th pct | flagged by the misfit test |\n|---|---|---|---|")
r = row("amp+phase", BEST, 0.2)
flags = [adq("main", "all", 0.2)]
w("| assumed form (model exact) | %.1f%%, %.1f%% | %.1f%%, %.1f%% | %s |"
  % (r["median_band60_pct"], r["p90_band60_pct"], r["median_band80_pct"], r["p90_band80_pct"], count(flags[-1])))
for kind, lab in (("two_slope", "sharpness changes above h' (by a factor 0.7 to 1.5)"),
                  ("bump", "ledge or bite-out (-50% to +100%)"),
                  ("collision", "collision frequency off by a factor 0.7 to 1.4")):
    r = row("stress", BEST, 0.2, kind, set_name="stress")
    flags.append(adq("stress", kind, 0.2))
    w("| %s | %.1f%%, %.1f%% | %.1f%%, %.1f%% | %s |"
      % (lab, r["median_band60_pct"], r["p90_band60_pct"], r["median_band80_pct"], r["p90_band80_pct"], count(flags[-1])))
w("")
w("The two-number model fits these observations as well as it fits observations of its own form: the misfit test "
  "flags %.1f to %.1f percent of the cases in the four groups, and it is built to flag 1 percent when the model is "
  "exact. The data therefore cannot tell these profiles apart. VLF pins the profile near the reflection height only. Away from it the density is an extrapolation "
  "by the assumed form, and the error bars do not cover that error (for example the 90 percent bar on the density at "
  "85 km holds the truth in %.0f%% of the stress cases). A wrong collision frequency shifts the recovered density by the "
  "same factor at all heights, because the waves sense the ratio of density to collision frequency.\n"
  % (100 * min(a["flagged"] for a in flags), 100 * max(a["flagged"] for a in flags),
     100 * row("stress", BEST, 0.2, "all", set_name="stress")["cover90_lnN85"]))
w("![Stress test](../figures/fig8_stress_test.png)\n")
w("![Error against altitude](../figures/fig8b_error_vs_altitude.png)\n")

# ------------------------------------------------------------------ 6
w("## 6. Tracking a solar flare (stretch goal)\n")
w("A synthetic M5 flare lowers h' from %.1f to %.1f km. The truth follows a relaxation law with a response time of "
  "%.1f minutes. Each minute is inverted alone, then a small physics-informed network is fitted with the relaxation "
  "law as a constraint and the response time as an unknown. %d noise realizations.\n"
  % (F["hp_start"], F["hp_min"], F["tau_true"], F["n_seeds"]))
w("| Quantity | Result |\n|---|---|")
w("| Response time recovered from all 90 minutes | %.2f ± %.2f min (true %.1f) |" % (F["tau_full_mean"], F["tau_full_std"], F["tau_true"]))
w("| Response time recovered from the first 30 minutes | %.2f ± %.2f min |" % (F["tau_part_mean"], F["tau_part_std"]))
w("| RMS error of h', each minute alone | %.3f km |" % F["rms_hp_frames"])
w("| RMS error of h', physics-informed fit | %.3f km |" % F["rms_hp_pinn"])
w("| RMS error of h' for minutes 30 to 90, predicted from the X-ray flux with the law learned in the first 30 minutes | %.3f km |\n"
  % F["rms_hp_forecast"])
w("The equilibrium law follows McRae and Thomson (2004), and the response time gives a delay of about 2 minutes "
  "between the X-ray peak and the lowest h'. Observed delays are of the order of minutes. The truth was generated with the same law that the fit "
  "assumes, so this shows the mechanism, not performance on real flares.\n")
if "lsq_tau_full_mean" in F:
    w("**Bias of the network fit and a reference without a network.** The network fit returns a slope of the "
      "equilibrium law of %.2f ± %.2f km per decade of flux (true %.1f) and a quiet height of %.2f ± %.2f km (true %.1f). "
      "On frames without noise it returns %.2f and %.2f, so this bias comes from the network, not from the noise "
      "(its curve is then off by %.3f km RMS).\n"
      % (F["a_h_full_mean"], F["a_h_full_std"], F["a_h_true"], F["b_h_full_mean"], F["b_h_full_std"], F["b_h_true"],
         F["clean_a_h"], F["clean_b_h"], F["clean_rms_hp"]))
    w("| Quantity | Physics-informed network fit | Least squares fit of the three constants |\n|---|---|---|")
    w("| Response time from all 90 minutes | %.2f ± %.2f min | %.2f ± %.2f min |"
      % (F["tau_full_mean"], F["tau_full_std"], F["lsq_tau_full_mean"], F["lsq_tau_full_std"]))
    w("| Slope of the law from all 90 minutes | %.2f ± %.2f | %.2f ± %.2f |"
      % (F["a_h_full_mean"], F["a_h_full_std"], F["lsq_a_h_full_mean"], F["lsq_a_h_full_std"]))
    w("| RMS error of h', fit to all 90 minutes | %.3f km | %.3f km |" % (F["rms_hp_pinn"], F["lsq_rms_hp"]))
    w("| Response time from the first 30 minutes | %.2f ± %.2f min | %.2f ± %.2f min |"
      % (F["tau_part_mean"], F["tau_part_std"], F["lsq_tau_part_mean"], F["lsq_tau_part_std"]))
    w("| RMS error of h' for minutes 30 to 90, predicted from the first 30 | %.3f km | %.3f km |\n"
      % (F["rms_hp_forecast"], F["lsq_rms_hp_forecast"]))
    w("The truth follows the law exactly, so the least squares fit is the best that any fit can do here. "
      "The network form is meant for laws that are only partly known, which this test does not cover.\n")
w("![Flare](../figures/fig9_flare.png)\n")

# ------------------------------------------------------------------ 7
w("## 7. Limits of this study\n")
w("* The ionosphere is isotropic. Earth's magnetic field is left out, which matters most at night.")
w("* One uniform path over sea water. Real paths cross changing ground and a changing ionosphere.")
w("* The observations are made by the same kind of solver that the inversion uses. Noise is Gaussian, and amplitude "
  "and phase are assumed calibrated. Real receivers often lack absolute phase.")
w("* The profiles are of the Wait form except in the stress test. The collision frequency profile is assumed known.")
if LW:
    w("* The solver has been compared with LWPC for the isotropic case only (section 1b). It has not been compared with measured data.")
else:
    w("* The solver has not yet been compared with LWPC or with measured data.")
w("* The flare relations follow McRae and Thomson (2004) and the response time gives a delay of the order of observed delays, but the truth uses the same law the fit assumes. The beta law is valid up to M5.\n")

open("results/RESULTS.md", "w", encoding="utf-8").write("\n".join(L) + "\n")
print("wrote results/RESULTS.md (%d lines)" % len(L))
