"""Check of the numbers of the new section (first test on recorded signals) against the result files.

Each line builds a piece of text from the result files and looks for it in main.tex, as verify_paper.py does
for the rest of the paper.
Usage:  python3 verify_recorded.py [main.tex]
Reads   recorded_signals/out/results_realdata2.json     three days and two receivers, LWPC as forward model
        recorded_signals/out/results_surrogate_naa.json  the surrogate in place of LWPC on NAA to Arecibo
        recorded_signals/out/lwpc_run_times.json         run times of the LWPC steps
"""
import paths  # folders of this repository
import inspect
import io
import json
import sys

import numpy as np

sys.path.insert(0, paths.CODE)
import rd_tools

RD = paths.OUT
TEX = sys.argv[1] if len(sys.argv) > 1 else "main.tex"
T = io.open(TEX, encoding="utf-8").read()
r = json.load(open(RD + "results_realdata2.json"))
s = json.load(open(RD + "results_surrogate_naa.json"))
times = json.load(open(RD + "lwpc_run_times.json"))
n_ok = n_bad = 0
D = ["AO_20170801", "AO_20170802", "AO_20170803"]


def has(text, what, cond=True):
    """The text must be in the paper, and the extra condition (a check on the files) must hold."""
    global n_ok, n_bad
    if T.count(text) >= 1 and cond:
        n_ok += 1
    else:
        n_bad += 1
        print("%s  %-44s  %s" % ("MISSING" if T.count(text) < 1 else "FALSE  ", what, text))


def cfg_first():
    """The 15 values of NML on 1 August are referred to the first of them."""
    c = json.load(open(RD + "config_series.json"))["AO_20170801"]["NML"]
    z = np.load(RD + "AO_20170801_day_series.npz", allow_pickle=True)
    return c["tref"] == c["t0"] and int(z["NML__iref"]) == 0


def km(x):
    return "{:,}".format(int(round(x)))


def sec(a, b):
    """Text between two markers of main.tex."""
    return T.split(a, 1)[1].split(b, 1)[0]


g = r["geometry"]
has("Their paths to Arecibo are %s, %s and %s km long, and their paths to PARI are %s, %s and %s km long" % (
    km(g["NAA"]["to_AO_km"]), km(g["NML"]["to_AO_km"]), km(g["NPM"]["to_AO_km"]), km(g["NAA"]["to_PA_km"]), km(g["NML"]["to_PA_km"]), km(g["NPM"]["to_PA_km"])), "path lengths")
has("PARI lies %s km from Arecibo" % km(g["AO_to_PA_km"]), "distance between the receivers")
has("That path is only %s km long" % km(g["NAA"]["to_PA_km"]), "NAA to PARI")
ant = [r["data"][t]["antennas"]["NAA"] for t in r["data"]]
has("is steady to %.2f dB and %.1f degrees through the day" % (max(a["ratio_db_std"] for a in ant), max(a["ratio_ang_std"] for a in ant)), "antenna ratio on NAA")
o = r["data"]["AO_20170801"]["antennas"]["NML"]["outages"][0]
has("NML was off the air from %.1f to %.1f UT on 1 August, which leaves %d values" % (o[0], o[1], r["hold_out_transmitters"]["cases"]["AO_20170801_NML"]["n"]), "NML outage on 1 August")
has("Their reference is the first of them", "reference of the short NML record", cfg_first())
pg = json.load(open(RD + "paths_ground_lwpc.json"))
has("All of these paths but one cross land", "ground along the six paths in LWPC",
    pg["NAA_to_AO"]["km_over_land"] / pg["NAA_to_AO"]["rho_km"] < 0.02 and all(v["km_over_land"] / v["rho_km"] > 0.2 for k, v in pg.items() if k != "NAA_to_AO") and len(pg) == 6)
has("Their calibration factor is 1 at both receivers", "no calibration", all(r["data"][t]["cal_factor"] == [1.0] for t in r["data"]) and len(r["data"]) == 4)
ms = {t: r["data"][t]["missing_seconds"] for t in r["data"]}
has("restarted once on 2 August and once on 3 August", "recorder restarts", ms["AO_20170801"] == 0 and ms["AO_20170802"] > 0 and ms["AO_20170803"] > 0 and ms["PA_20170803"] == 0)
cfg = json.load(open(RD + "config_series.json"))
steps = [(t, k, st) for t in cfg for k in cfg[t] for st in cfg[t][k].get("steps", [])]
has("We removed the two jumps", "phase steps removed", len(steps) == 2 and all(abs(abs(st[1]) - 90.0) < 1e-9 for _, _, st in steps))

c = r["conditions"]
has("was of class %s" % c["largest_flare_in_hours_used"]["class"], "largest flare", all(x[0] in "AB" for x in c["flares_in_hours_used"]))
has("stayed at or below %.1f on the first two days" % c["kp_max_first_two_days"], "Kp on the first two days")
has("the second is among the five quietest days of its month", "quiet day", c["day2_rank_among_quietest"] <= 5)
has("Kp was at most %.1f until 15 UT and %.1f from then until midnight" % (c["kp_max_day3_before_15ut"], c["kp_day3_from_15ut"][0]), "Kp on the third day",
    len(set(c["kp_day3_from_15ut"])) == 1 and len(c["kp_day3_from_15ut"]) == 3)

gr = np.load(RD + "grid_NAA.npz")
has("We ran LWPC for %s profiles, in steps of %.2f km and %.2f" % (km(gr["amp_db"].size), gr["hp"][1] - gr["hp"][0], gr["beta"][1] - gr["beta"][0]), "LWPC grid",
    int((~np.isfinite(gr["amp_db"])).sum()) == 0)
sig = inspect.signature(rd_tools.invert)
has("with $\\sigma_A = %.1f$ dB and $\\sigma_\\varphi = %.1f^\\circ$" % (rd_tools.SIG_A, rd_tools.SIG_P), "noise of the inversion")
win = sig.parameters["win"].default
has("let each step move by at most %.1f km and %.2f" % win, "window of the tracking")
inv = r["inversion_NAA_by_day"]
anchor_h = float(np.mean([inv[t]["anchor_hp"] for t in D])); anchor_b = float(np.mean([inv[t]["anchor_beta"] for t in D]))      # mean of the three days
has("which is %.0f degrees, they give $h' = %.1f$ km and $\\beta = %.2f" % (np.mean([inv[t]["chi_ref"] for t in D]), anchor_h, anchor_b), "profile at midday",
    all(abs(inv[t]["anchor_hp"] - 70.7) < 0.06 and abs(inv[t]["anchor_beta"] - 0.43) < 0.005 and abs(inv[t]["chi_ref"] - 14.0) < 0.5 for t in D))
dm = r["default_model_check"]
has("We confirmed this on all %d combinations of path and day" % dm["n_paths"], "default model of LWPC", dm["max_amp_spread_db"] < 1e-3 and dm["max_phase_spread_deg"] < 1e-3 and dm["failed"] == 0)

f = r["forward_NAA_published_law"]
has("to %.2f to %.2f dB and %.1f to %.1f degrees on the three days. The default is off by %.1f to %.1f dB and %.1f to %.1f degrees" % (
    *f["amp_rms_range"], *f["phase_rms_range"], *f["amp_default_range"], *f["phase_default_range"]), "published values, nothing fitted")

ends = [inv[t][e] for t in D[:2] for e in ("end_am", "end_pm")]
has("it rises from %.1f km at midday to about 77 km at a zenith angle of 71 degrees" % anchor_h, "rise of the height",
    all(abs(e["hp"] - 77.0) <= 0.5 and abs(e["chi"] - 71.0) < 0.5 for e in ends))
has("is %.2f, %.2f and %.2f km on the three days, over %d values" % (*[inv[t]["hp_rms_km"] for t in D], sum(inv[t]["n"] for t in D)), "height against published values")
has("For $\\beta$ it is %.3f, %.3f and %.3f" % tuple(inv[t]["beta_rms"] for t in D), "sharpness against published values")
a40 = [inv[t]["above_40_deg"] for t in D]
has("Above 40 degrees, over %d values, the differences are %.2f, %.2f and %.2f km and %.3f, %.3f and %.3f" % (
    sum(a["n"] for a in a40), *[a["hp_rms_km"] for a in a40], *[a["beta_rms"] for a in a40]), "published values above 40 degrees")
has("Near $t_0$ the agreement is by construction", "fixed profile at the reference time", all(inv[t]["below_40_deg"]["hp_rms_km"] < inv[t]["above_40_deg"]["hp_rms_km"] for t in D))
has("from the assumed noise is $\\pm 0.3$ km", "error bar of the height", all(abs(inv[t]["half_width_hp_km"] - 0.3) < 0.05 for t in D))
d2 = r["day_to_day"]
has("agree with each other within %.2f km at every zenith angle" % max(d2["am"]["spread_quiet_days_max_km"], d2["pm"]["spread_quiet_days_max_km"]), "first two days")
x = d2["pm"]["day3_minus_quiet_at"]
has("by %.1f km at 60 degrees and by %.1f km at 72 degrees" % (-x["60"]["dhp_km"], -x["72"]["dhp_km"]), "afternoon of the third day")
rw = d2["raw_differences"]
has("by %.1f dB and %.1f degrees. The first two days differ there by %.1f dB and %.1f degrees" % (
    abs(rw["NAA_0803_minus_0802"]["late_dA_db"]), abs(rw["NAA_0803_minus_0802"]["late_dP_deg"]), abs(rw["NAA_0802_minus_0801"]["late_dA_db"]), abs(rw["NAA_0802_minus_0801"]["late_dP_deg"])),
    "raw records late in the day")

sd = s["days"]
has("by %.2f, %.2f and %.2f km RMS on the three days and by %.2f km at most" % (*[sd[t]["against_lwpc"]["hp_rms_km"] for t in D], s["all_days"]["hp_worst_against_lwpc_km"]), "surrogate against LWPC")
sz = [r["surrogate_against_lwpc_by_zenith"][t] for t in D]
same_sel = all(abs(z["hp_rms_km"] - sd[t]["against_lwpc"]["hp_rms_km"]) < 1e-9 for z, t in zip(sz, D))            # same values as in the result file of the surrogate
has("There the difference is %.2f, %.2f and %.2f km RMS, and the surrogate gives the lower height by 0.1 to 0.2 km on average" % tuple(z["above_40_deg"]["hp_rms_km"] for z in sz),
    "surrogate against LWPC above 40 degrees", same_sel and all(z["above_40_deg"]["hp_mean_km"] < 0 and round(-z["above_40_deg"]["hp_mean_km"], 1) in (0.1, 0.2) for z in sz))
has("The sharpness $\\beta$ differs there by 0.005 $\\mathrm{km^{-1}}$ RMS or less", "surrogate, sharpness above 40 degrees",
    all(round(z["above_40_deg"]["beta_rms"], 3) <= 0.005 for z in sz))
has("Both inversions start from the same profile at $t_0$", "surrogate, same start", all(z["below_40_deg"]["hp_rms_km"] < 0.05 for z in sz))
has("Over all values the density at 65 km differs by about 1 percent in the median and by %.0f percent at most" % s["all_days"]["density_65_worst_pct"], "surrogate, density at 65 km",
    all(0.5 <= sd[t]["against_lwpc"]["density_65_median_abs_pct"] < 1.5 for t in D))
has("the surrogate gives %.2f, %.2f and %.2f km above 40 degrees" % tuple(z["above_40_deg"]["against_published_hp_rms_km"] for z in sz), "surrogate against published values")
has("by at most %.2f dB and %.2f degrees" % (s["all_days"]["solver_check_amp_db_max"], s["all_days"]["solver_check_phase_deg_max"]), "surrogate against solver at the answers")
has("Its fields for all %s profiles of the grid take less than one second" % km(s["grid"]["points"]), "time of the surrogate", s["seconds_for_three_surrogate_grids"] / 3.0 < 1.0)
has("A path length changed by %.0f km, the difference between a sphere and the ellipsoid, moves $h'$ by %.2f km at most" % (
    s["distance_km"]["sphere_6371"] - s["distance_km"]["wgs84_ellipsoid"], s["all_days"]["path_length_worst_change_km"]), "path length")
has("runs almost due south", "direction of the path", abs(s["bearing_from_naa_deg"] - 180.0) < 3.0)
fp = json.load(open(RD + "results_field_on_path.json")); pt = fp["path_NAA_to_Arecibo"]; cf = fp["change_with_field"]
has("it lies over the sea for %s of its %s km" % (km(pt["km_over_sea"]), km(pt["rho_receiver_km"])), "ground along the path in LWPC")
has("Its direction is %.0f to %.0f degrees off the magnetic meridian" % (pt["azimuth_range_deg"][0] - 180.0, pt["azimuth_range_deg"][1] - 180.0), "magnetic azimuth in LWPC")
az = cf["azimuth_of_path_%d" % fp["azimuth_of_path_deg"]]["amp_rms_db_worst_frequency"]
has("amplitude change of %.1f dB by day" % az, "field test at the azimuth of the path", abs(fp["azimuth_of_path_deg"] - pt["azimuth_mean_deg"]) <= 0.5)
has("between the %.2f dB of the meridian and the %.1f to %.1f dB of the paths toward the east and the west" % (
    cf["azimuth_0"]["amp_rms_db_worst_frequency"], cf["azimuth_90"]["amp_rms_db_worst_frequency"], cf["azimuth_270"]["amp_rms_db_worst_frequency"]), "field test, other directions",
    abs(cf["azimuth_0"]["amp_rms_db_worst_frequency"] - cf["azimuth_180"]["amp_rms_db_worst_frequency"]) < 0.01
    and all(abs(cf[k]["amp_rms_db_worst_frequency"] - fp["paper_values_day"][k]) < 1e-3 for k in ("azimuth_0", "azimuth_90", "azimuth_270")))

ho, hr = r["hold_out_transmitters"], r["hold_out_receiver_PARI_same_day_law"]
has("to %.2f to %.2f dB and %.1f to %.1f degrees on the five records that cover a full day. The default is off by %.2f to %.2f dB and %.1f to %.1f degrees" % (
    *ho["amp_rms_range"], *ho["phase_rms_range"], *ho["amp_default_range"], *ho["phase_default_range"]), "transmitters held out", ho["n_cases_full"] == 5)
has("to %.2f to %.2f dB and %.1f to %.1f degrees. The default is off there by %.2f to %.2f dB and %.1f to %.1f degrees" % (
    *hr["amp_rms_range"], *hr["phase_rms_range"], *hr["amp_default_range"], *hr["phase_default_range"]), "receiver held out")
nb = ho["all_six_cases"]["better_in_amp_and_phase"] + hr["better_in_amp_and_phase"]
has("In all nine cases the prediction beats the default in amplitude and in phase", "better in all cases", nb == 9)
lo = min(ho["all_six_cases"]["share_closer_range"][0], hr["share_closer_range"][0]); hi = max(ho["all_six_cases"]["share_closer_range"][1], hr["share_closer_range"][1])
has("It is the closer one in %.0f to %.0f percent of the five minute values" % (100 * lo, 100 * hi), "share closer than the default")
rows = []
for tag, day in zip(D, ("1 August", "2 August", "3 August")):
    for tx in ("NML", "NPM"):
        v = ho["cases"]["%s_%s" % (tag, tx)]
        rows.append(v)
        has("\\quad %s, %s & %d & %.2f dB, $%.1f^\\circ$ & %.2f dB, $%.1f^\\circ$ & %.0f\\%% \\\\" % (
            tx, day, v["n"], v["amp_rms"], v["phase_rms"], v["amp_rms_default"], v["phase_rms_default"], 100 * v["share_closer"]), "table row %s %s" % (tx, day))
for tx in ("NAA", "NML", "NPM"):
    v = hr["cases"][tx]
    rows.append(v)
    has("\\quad %s & %d & %.2f dB, $%.1f^\\circ$ & %.2f dB, $%.1f^\\circ$ & %.0f\\%% \\\\" % (
        tx, v["n"], v["amp_rms"], v["phase_rms"], v["amp_rms_default"], v["phase_rms_default"], 100 * v["share_closer"]), "table row %s at PARI" % tx)
has("for the nine signals held out of the inversion", "nine signals", len(rows) == 9)

b = r["published_law_baseline"]
has("They are the closer one in %.0f to %.0f percent of the values" % (100 * b["published_share_range"][0], 100 * b["published_share_range"][1]), "published values as a law")
has("raises this share in eight of the nine cases and equals it in the ninth", "law of the day against published law",
    b["day_share_higher"] == 8 and b["day_share_equal"] == 1 and b["day_share_lower"] == 0 and b["n_cases"] == 9)
has("where the law of the day is the better one in eight cases. In amplitude it is the better one in six", "law of the day, phase and amplitude",
    b["day_phase_lower"] == 8 and b["day_amp_lower"] == 6)
od = r["other_day_predictions"]
a1, a2 = od["NAA_on_0801_with_law_of_0802"], od["NAA_on_0802_with_law_of_0801"]
has("on 1 August to %.2f dB and %.1f degrees, and the reverse gives %.2f dB and %.1f degrees" % (a1["amp_rms"], a1["phase_rms"], a2["amp_rms"], a2["phase_rms"]), "one quiet day from the other")
has("No change would be off by %.1f dB and %.0f degrees" % (a1["amp_rms_default"], a1["phase_rms_default"]), "no change, quiet days",
    round(a1["amp_rms_default"], 1) == round(a2["amp_rms_default"], 1) and round(a1["phase_rms_default"]) == round(a2["phase_rms_default"]))

an = r["other_midday_profiles"]
full = [k for k in an["cases"] if k != "AO_20170801_NML"]
sh = [x["share_closer"] for k in full for x in an["cases"][k]]; am = [x["amp_rms"] for k in full for x in an["cases"][k]]
has("then ranges from %.0f to %.0f percent, and the worst amplitude error is %.2f dB" % (100 * min(sh), 100 * max(sh), max(am)), "other profiles at midday",
    an["n_cases"] == 9 and an["failed_runs"] == 0 and len(full) == 8)
pn = r["hold_out_receiver_PARI"]["NAA"]
has("NAA at PARI changes by only %.2f dB RMS through the day" % hr["cases"]["NAA"]["amp_rms_default"], "NAA at PARI")
oth = [pn["AO_20170801"]["amp_rms"], pn["AO_20170802"]["amp_rms"]]
has("its amplitude error is %.2f to %.2f dB, no better than the default" % (min(oth), max(oth)), "NAA at PARI, laws of the other days",
    min(oth) > 0.85 * hr["cases"]["NAA"]["amp_rms_default"])
de = r["details"]["NML_0802_before_13p5_UT"]
has("the prediction for NML is %.1f dB too low before 13.5 UT, and its error over the day is the largest of the table" % (-de["amp_mean_err"]), "NML on 2 August",
    max(v["amp_rms"] for v in rows) == ho["cases"]["AO_20170802_NML"]["amp_rms"])
ip = r["inversion_NAA_at_PARI"]
has("The 90 percent error bar of $h'$ is $\\pm %.1f$ km there, and $h'$ differs from the published values by %.2f km RMS" % (ip["half_width_hp_km"], ip["hp_rms_km"]), "NAA at PARI on its own")

# abstract, discussion and conclusion
lo, hi = min(a["hp_rms_km"] for a in a40), max(a["hp_rms_km"] for a in a40)
sur_ok = round(max(z["above_40_deg"]["hp_rms_km"] for z in sz), 1) == 0.3
for where, a, bnd in (("abstract", "\\begin{abstract}", "\\end{abstract}"), ("conclusion", "\\section*{Conclusion and Future Work}", "\\section*{Acknowledgment}")):
    part = sec(a, bnd)
    for text, what in (("published values to %.1f to %.1f km" % (lo, hi), "height against published values"), ("LWPC to 0.3 km", "surrogate against LWPC")):
        ok = text in part and sur_ok
        n_ok += ok; n_bad += (not ok)
        if not ok:
            print("MISSING  %s, %s  %s" % (where, what, text))
has("the surrogate gives the same height as LWPC to 0.3 km", "discussion", sur_ok)
has("at solar zenith angles above 40 degrees", "abstract, range of the comparison")
has("Away from midday it agreed with published values", "conclusion, range of the comparison")
has("All nine signals held out of the inversion are predicted better than by the default day model of LWPC", "abstract, nine signals", nb == 9)

# time of the LWPC runs
tot = sum(times["seconds"].values())
has("take about %d minutes on two cores" % (5 * round(tot / 60.0 / 5.0)), "time of the LWPC runs (%.0f s)" % tot)
print("recorded signals: found %d pieces of text, missing or false %d" % (n_ok, n_bad))
sys.exit(1 if n_bad else 0)
