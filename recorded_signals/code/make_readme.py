"""Write the README of the package from results_realdata2.json, so that every number in it comes from the result file.

Usage:  python3 make_readme.py OUTPUT_FILE
"""
import paths  # folders of this repository
import json
import sys

RD = paths.OUT
r = json.load(open(RD + "results_realdata2.json"))
inv, d2d, hot = r["inversion_NAA_by_day"], r["day_to_day"], r["hold_out_transmitters"]
hor, oth, pari = r["hold_out_receiver_PARI_same_day_law"], r["other_day_predictions"], r["hold_out_receiver_PARI"]
anc = r.get("other_midday_profiles")
D = ["AO_20170801", "AO_20170802", "AO_20170803"]
NAME = {"AO_20170801": "1 August", "AO_20170802": "2 August", "AO_20170803": "3 August"}
L = []
w = L.append

w("TEST ON RECORDED SIGNALS, THREE DAYS AND TWO RECEIVERS")
w("Arecibo (Puerto Rico) on 1, 2 and 3 August 2017 and PARI (North Carolina) on 3 August 2017")
w("Transmitters NAA, NML and NPM")
w("Made on 9 December 2026")
w("Section IX of the paper (version 3). The additions made for the paper are in section 7 of this file.")
w("This package holds the first test (3 August at Arecibo) and its extension. The numbers of the extension")
w("are in out/results_realdata2.json. The numbers of the first test are in out/results_realdata.json.")
w("")
w("")
w("1. WHAT THIS IS")
w("")
w("A test of the inversion on real VLF recordings. The recordings are the public narrowband files of")
w("the WALDO archive (waldo.world, Browse Data, NarrowbandFull_2017). Each file holds one day of one second")
w("values of amplitude or phase for one transmitter and one of two loop antennas.")
w("")
w("The files are NOT calibrated (the field cal_factor is 1 in every file of both receivers). So the test uses")
w("only the CHANGE of amplitude and phase through the day, relative to midday. The midday profile is fixed at")
w("published values. One receiver cannot give the absolute height without calibration.")
w("")
w("Three questions:")
w("  a  Does the inversion give the same answer on different days, and does it agree with published values?")
w("  b  Does the law found on one transmitter predict the other transmitters (transmitters held out)?")
w("  c  Does the law found at one receiver predict the signals at another receiver (receiver held out)?")
w("")
w("")
w("2. DATA")
w("")
for tag in D + ["PA_20170803"]:
    v = r["data"][tag]
    w("  %s  %d files, %d s missing, receiver at %.4f N, %.4f W, cal_factor %s" % (
        tag, v["n_files"], v["missing_seconds"], v["receiver_lat"], -v["receiver_lon"], v["cal_factor"]))
w("")
w("  1 August, Arecibo    NML was off the air from 13.0 to 20.6 UT. Only one hour of NML is usable (15 values).")
w("  2 August, Arecibo    The recorder restarted near 13.6 UT. The phase of NML stepped by a quarter turn there,")
w("                       which is corrected. NPM was off from 16.98 to 17.32 UT, its window starts after that.")
w("  3 August, Arecibo    As in the first test (restart near 14.6 UT, quarter turn step of NAA corrected).")
w("  3 August, PARI       No gaps. NML was off from 13.3 to 14.6 UT, its window starts after that.")
w("                       NLK has many quarter turn steps and was not used.")
w("  Distances            NAA to Arecibo %.0f km, NML %.0f km, NPM %.0f km." % (r["geometry"]["NAA"]["to_AO_km"], r["geometry"]["NML"]["to_AO_km"], r["geometry"]["NPM"]["to_AO_km"]))
w("                       NAA to PARI %.0f km, NML %.0f km, NPM %.0f km. Arecibo to PARI %.0f km." % (
    r["geometry"]["NAA"]["to_PA_km"], r["geometry"]["NML"]["to_PA_km"], r["geometry"]["NPM"]["to_PA_km"], r["geometry"]["AO_to_PA_km"]))
w("  Sun and field        No flare above class B in the hours used on any of the three days.")
dc = json.load(open(RD + "day_conditions.json"))
w("                       Definitive Kp by three hour interval (GFZ, out/day_conditions.json):")
for day in ("2017-08-01", "2017-08-02", "2017-08-03"):
    w("                         %s   %s" % (day, "  ".join("%.2f" % x for x in dc["kp"][day])))
w("                       So the geomagnetic field became more active from 15 UT on 3 August.")
w("")
w("")
w("3. WHAT WAS FOUND")
w("")
w("a. Inversion of the NAA record at Arecibo, day by day (path mean solar zenith angle up to 72 deg)")
w("                 values   h' against published (rms, worst)   beta (rms)   h' at 71 deg, morning and afternoon")
for t in D:
    v = inv[t]
    w("  %-10s      %3d      %.2f km, %.2f km                      %.3f        %.2f km and %.2f km" % (
        NAME[t], v["n"], v["hp_rms_km"], v["hp_worst_km"], v["beta_rms"], v["end_am"]["hp"], v["end_pm"]["hp"]))
w("  Midday value fixed at %.2f to %.2f km and %.3f per km. 90%% half width from noise alone (0.2 dB, 1.3 deg):" % (
    min(inv[t]["anchor_hp"] for t in D), max(inv[t]["anchor_hp"] for t in D), inv[D[0]]["anchor_beta"]))
w("  %.2f km. Our own solver without the magnetic field in place of LWPC: h' differs by %.2f, %.2f and %.2f km rms." % (
    d2d["band_half_width_km"], inv[D[0]]["own_solver"]["hp_rms_km"], inv[D[1]]["own_solver"]["hp_rms_km"], inv[D[2]]["own_solver"]["hp_rms_km"]))
w("")
w("   Day to day")
w("  1 and 2 August agree with each other: largest difference of h' at the same zenith angle %.2f km (morning)" % d2d["am"]["spread_quiet_days_max_km"])
w("  and %.2f km (afternoon)." % d2d["pm"]["spread_quiet_days_max_km"])
x = d2d["pm"]["day3_minus_quiet_at"]
w("  The afternoon of 3 August is lower than the mean of the two days before: %.2f km at 60 deg, %.2f km at 66 deg," % (-x["60"]["dhp_km"], -x["66"]["dhp_km"]))
w("  %.2f km at 72 deg. That is %.0f times the 90%% half width. In the morning the three days agree (%.2f km at most)." % (
    -x["72"]["dhp_km"], d2d["pm_change_at_72_over_band"], d2d["am"]["spread_three_days_max_km"]))
rw = d2d["raw_differences"]
w("  The raw records show it too, before any inversion. From 21.0 to 22.3 UT, 3 August minus 2 August:")
w("    NAA %+.1f dB and %+.1f deg, NML %+.1f dB and %+.1f deg, NPM (low latitude path) %+.1f dB and %+.1f deg." % (
    rw["NAA_0803_minus_0802"]["late_dA_db"], rw["NAA_0803_minus_0802"]["late_dP_deg"], rw["NML_0803_minus_0802"]["late_dA_db"],
    rw["NML_0803_minus_0802"]["late_dP_deg"], rw["NPM_0803_minus_0802"]["late_dA_db"], rw["NPM_0803_minus_0802"]["late_dP_deg"]))
w("    For comparison 2 August minus 1 August on NAA: %+.1f dB and %+.1f deg." % (rw["NAA_0802_minus_0801"]["late_dA_db"], rw["NAA_0802_minus_0801"]["late_dP_deg"]))
w("  This fits a real change of the D region while the field became active, but one event does not show the cause.")
w("")
w("   A law of one day used on another day (NAA at Arecibo)")
for k in ("NAA_on_0801_with_law_of_0802", "NAA_on_0802_with_law_of_0801"):
    v = oth[k]
    w("  %s: %.2f dB and %.1f deg (no change: %.2f dB and %.1f deg, %d values)" % (
        k.replace("_", " ").replace("0801", "1 August").replace("0802", "2 August"), v["amp_rms"], v["phase_rms"], v["amp_rms_default"], v["phase_rms_default"], v["n"]))
w("")
w("b. Transmitters held out at Arecibo (law of NAA on the same day)")
w("                       values   prediction          LWPC default        closer than default")
for k, v in hot["cases"].items():
    tag, tx = k[:11], k[12:]
    w("  %-10s %s      %3d      %.2f dB  %.1f deg    %.2f dB  %.1f deg    %.0f%%" % (
        NAME[tag], tx, v["n"], v["amp_rms"], v["phase_rms"], v["amp_rms_default"], v["phase_rms_default"], 100 * v["share_closer"]))
w("  Over the five cases with a full window: %.2f to %.2f dB and %.1f to %.1f deg. Default %.2f to %.2f dB and %.1f to %.1f deg." % (
    *hot["amp_rms_range"], *hot["phase_rms_range"], *hot["amp_default_range"], *hot["phase_default_range"]))
w("  Closer than the default in %.0f to %.0f%% of the five minute values (%.0f%% of all %d values together)." % (
    100 * hot["share_closer_range"][0], 100 * hot["share_closer_range"][1], 100 * hot["all_six_cases"]["share_closer_pooled"], hot["all_six_cases"]["n_values"]))
w("")
w("c. Receiver held out: PARI on 3 August (law of NAA at Arecibo on the same day)")
w("                       values   prediction          LWPC default        closer than default")
for tx, v in hor["cases"].items():
    w("  %s at PARI            %3d      %.2f dB  %.1f deg    %.2f dB  %.1f deg    %.0f%%" % (
        tx, v["n"], v["amp_rms"], v["phase_rms"], v["amp_rms_default"], v["phase_rms_default"], 100 * v["share_closer"]))
w("  With the laws of the other days or the published law: %.2f to %.2f dB, %.1f to %.1f deg, closer in %.0f to %.0f%%." % (
    *hor["all_four_laws"]["amp_rms_range"], *hor["all_four_laws"]["phase_rms_range"], 100 * hor["all_four_laws"]["share_closer_range"][0], 100 * hor["all_four_laws"]["share_closer_range"][1]))
w("  All nine held out cases are better than the default in amplitude and in phase (%d of 9)." % (hot["all_six_cases"]["better_in_amp_and_phase"] + hor["better_in_amp_and_phase"]))
if anc:
    w("")
    w("   Other assumed midday profiles (h' moved by 1 km, beta by 0.03 per km, %d cases times 4 profiles)" % anc["n_cases"])
    w("  Transmitters held out (five full cases): %.2f to %.2f dB, %.1f to %.1f deg, closer in %.0f to %.0f%%." % (
        *anc["transmitters_full_cases"]["amp_rms"], *anc["transmitters_full_cases"]["phase_rms"],
        100 * anc["transmitters_full_cases"]["share_closer"][0], 100 * anc["transmitters_full_cases"]["share_closer"][1]))
    if anc["receiver"]:
        w("  Receiver held out: %.2f to %.2f dB, %.1f to %.1f deg, closer in %.0f to %.0f%%." % (
            *anc["receiver"]["amp_rms"], *anc["receiver"]["phase_rms"], 100 * anc["receiver"]["share_closer"][0], 100 * anc["receiver"]["share_closer"][1]))
w("")
w("   The default day model of LWPC")
dm = r["default_model_check"]
w("  It was run at five times of day on each of the %d paths. The largest change through the day is %.3f dB and" % (dm["n_paths"], dm["max_amp_spread_db"]))
w("  %.3f deg. So the default predicts no change, and the dotted line at zero in the figure is exact." % dm["max_phase_spread_deg"])
w("")
w("")
w("4. LESS CLEAN, AND LIMITS")
w("")
ip = r["inversion_NAA_at_PARI"]
w("  Inversion of NAA at PARI on its own. The path is short (%.0f km) and constrains the profile less. The 90%% half" % ip["path_km"])
w("  width is %.2f km (Arecibo %.2f km). Against the published values h' differs by %.2f km rms (worst %.2f km)," % (
    ip["half_width_hp_km"], d2d["band_half_width_km"], ip["hp_rms_km"], ip["hp_worst_km"]))
w("  and it comes out lower than at Arecibo at large zenith angles. We do not use this inversion.")
w("  PARI is used as a held out receiver only.")
w("  NAA at PARI changes little in amplitude through the day (%.2f dB rms). There the gain over the default is" % hor["cases"]["NAA"]["amp_rms_default"])
w("  mostly in the phase. With the laws of the other days the amplitude error is %.2f to %.2f dB, no better than" % (
    min(pari["NAA"][k]["amp_rms"] for k in pari["NAA"] if k != "AO_20170803"), max(pari["NAA"][k]["amp_rms"] for k in pari["NAA"] if k != "AO_20170803")))
w("  the default. With the law of the same day it is %.2f dB." % hor["cases"]["NAA"]["amp_rms"])
dt = r["details"]; a_, b_ = dt["NML_0802_before_13p5_UT"], dt["NML_0802_after_13p5_UT"]
w("  NML on 2 August in the morning: before 13.5 UT the prediction is %.1f dB too low in the mean (%.2f dB rms, %d values)." % (-a_["amp_mean_err"], a_["amp_rms"], a_["n"]))
w("  After 13.5 UT the error is %.2f dB rms (%d values)." % (b_["amp_rms"], b_["n"]))
pl = dt["PARI_NAA_after_21p5_UT"]; q_ = [pl[k] for k in ("AO_20170801", "AO_20170802")]
w("  The afternoon change of 3 August is seen on NAA and NML at Arecibo. At PARI after 21.5 UT the law of the same day")
w("  fits the amplitude of NAA better (%.2f dB against %.2f to %.2f dB with the laws of 1 and 2 August) and its phase" % (
    pl["AO_20170803"]["amp_rms"], min(x["amp_rms"] for x in q_), max(x["amp_rms"] for x in q_)))
w("  worse (%.1f deg against %.1f to %.1f deg). So PARI does not settle whether the change is real along that path." % (
    pl["AO_20170803"]["phase_rms"], min(x["phase_rms"] for x in q_), max(x["phase_rms"] for x in q_)))
w("")
w("  No calibration. The midday profile is assumed (published values for a path next to ours, from June 2013).")
w("  The test is on the change through the day, not on the absolute electron density.")
w("  The inversion has two data (amplitude and phase change) and two unknowns at each time, so the fit itself is")
w("  no test. The held out transmitters, the held out receiver and the other day are the tests.")
w("  Three days in one week and two receivers. No night, no flare, no high latitude path.")
w("  LWPC 2.1 was the forward model. The surrogate network was tried on one path only (section 7).")
w("")
w("")
w("5. PUBLISHED VALUES USED")
w("")
w("  N. R. Thomson, M. A. Clilverd, C. J. Rodger, Low latitude ionospheric D region dependence on solar zenith")
w("  angle, J. Geophys. Res. Space Phys. 119, 6865 (2014), doi 10.1002/2014JA020299. Figure 7 of that paper,")
w("  path NAU (Puerto Rico) to St. John's (Canada), June 2013, values averaged along the path.")
w("  Midday: h' = 70.5 km, beta = 0.43 per km. The table is in code/rd_tools.py.")
w("")
w("")
w("6. HOW TO RUN IT AGAIN")
w("")
w("  Needs: Python 3 with numpy, scipy and matplotlib. LWPC version 2.1 built with gfortran")
w("  (github.com/space-physics/LWPC) for steps 3 and 5. The scripts find the folders of this")
w("  repository by themselves (code/paths.py). Run them from recorded_signals. TAG is a data set such as AO_20170801.")
w("")
w("  1  python3 -I code/read_waldo.py ../data/waldo/TAG out TAG   raw .mat files to arrays")
w("  2  python3 code/prepare_days.py                           one minute series, zenith angles and five minute")
w("                                                            series of every day (settings in out/config_series.json)")
w("  3  python3 code/run_grid.py NAA 64 88 0.25 0.20 0.62 0.01   LWPC on the path to Arecibo, grid of uniform profiles")
w("     python3 code/run_grid2.py NAA PA                       the same for the path to PARI")
w("     python3 code/run_grid_own.py                           our own solver on the same grid")
w("  4  python3 code/invert_days.py                            inversion of NAA on each day, laws of h' and beta")
w("  5  python3 code/run_chi3.py TAG TX MODE LAW ...           LWPC with the profile following the Sun")
w("     python3 code/make_anchor_laws.py                       laws for other midday profiles")
w("     python3 code/check_default.py TAG ...                  the default day model of LWPC on each path")
w("     The calls used here are listed in code/run_all_predictions.sh.")
w("  6  python3 code/summary_numbers2.py                       every quoted number, to out/results_realdata2.json")
w("  7  python3 code/make_fig4_days.py figures/fig4_realdata_days.png")
w("     python3 code/make_readme.py README.txt                 this file, from the result file")
w("  8  python3 code/independent_check.py                      the scores once more, without the scoring functions")
w("     python3 code/prepare_days.py --check                   steps 2 and 4 again, compared with the stored files")
w("     python3 code/invert_days.py --check")
w("")
w("  Steps 4, 6, 7 and 8 run from the stored files in the folder out without LWPC.")
w("  Step 2 needs the arrays of step 1 (the files *_narrowband.npz in out).")
w("  The raw .mat files are in data/waldo. They are the files downloaded from WALDO.")
w("")
w("")
w("7. ADDED FOR THE PAPER (VERSION 3)")
w("")
sn = json.load(open(RD + "results_surrogate_naa.json")); fp = json.load(open(RD + "results_field_on_path.json"))
sz = r["surrogate_against_lwpc_by_zenith"]; pb = r["published_law_baseline"]; fw = r["forward_NAA_published_law"]; pt = fp["path_NAA_to_Arecibo"]; cf = fp["change_with_field"]
w("a. Away from midday. The midday profile is fixed, so near midday the agreement with the published values is by")
w("   construction. The same comparison for a path mean zenith angle above 40 deg (%d values):" % sum(inv[t]["above_40_deg"]["n"] for t in D))
w("     h' against published      %.2f, %.2f and %.2f km rms    (all values: %.2f, %.2f and %.2f km)" % (
    *[inv[t]["above_40_deg"]["hp_rms_km"] for t in D], *[inv[t]["hp_rms_km"] for t in D]))
w("     beta against published    %.3f, %.3f and %.3f per km   (all values: %.3f, %.3f and %.3f)" % (
    *[inv[t]["above_40_deg"]["beta_rms"] for t in D], *[inv[t]["beta_rms"] for t in D]))
w("     own solver against LWPC   %.2f, %.2f and %.2f km rms    (all values: %.2f, %.2f and %.2f km)" % (
    *[inv[t]["own_solver"]["above_40_deg"]["hp_rms_km"] for t in D], *[inv[t]["own_solver"]["hp_rms_km"] for t in D]))
w("")
w("b. The neural surrogate of the paper in place of LWPC, NAA to Arecibo (code/surrogate_naa.py)")
w("     h' against the LWPC inversion   %.2f, %.2f and %.2f km rms, %.2f km at most" % (*[sz[t]["hp_rms_km"] for t in D], sn["all_days"]["hp_worst_against_lwpc_km"]))
w("     the same above 40 deg           %.2f, %.2f and %.2f km rms, mean %+.2f, %+.2f and %+.2f km" % (
    *[sz[t]["above_40_deg"]["hp_rms_km"] for t in D], *[sz[t]["above_40_deg"]["hp_mean_km"] for t in D]))
w("     h' against published, above 40  %.2f, %.2f and %.2f km rms" % tuple(sz[t]["above_40_deg"]["against_published_hp_rms_km"] for t in D))
w("     surrogate against the mode solver at the answers: at most %.3f dB and %.3f deg" % (sn["all_days"]["solver_check_amp_db_max"], sn["all_days"]["solver_check_phase_deg_max"]))
w("     %d profiles of the grid in less than one second for each day. Path length: sphere %.1f km, ellipsoid %.1f km," % (
    sn["grid"]["points"], sn["distance_km"]["sphere_6371"], sn["distance_km"]["wgs84_ellipsoid"]))
w("     LWPC %.1f km. The other lengths move h' by %.2f km at most." % (sn["distance_km"]["lwpc"], sn["all_days"]["path_length_worst_change_km"]))
w("")
w("c. The path NAA to Arecibo as LWPC sees it (code/field_on_path.py)")
w("     %.0f of %.0f km over sea. Magnetic azimuth of the direction of propagation %.1f to %.1f deg, dip %.1f to %.1f deg." % (
    pt["km_over_sea"], pt["rho_receiver_km"], *pt["azimuth_range_deg"], *pt["dip_range_deg"]))
w("     Magnetic field test of the paper (uniform sea path, 0.5 gauss, dip 60 deg, day profile, rms change of the amplitude")
w("     from 1000 to 3200 km against the field nearly off):")
w("       azimuth 0 deg %.2f dB, 180 deg %.2f dB, %d deg (this path) %.2f dB, 90 deg %.2f dB, 270 deg %.2f dB." % (
    cf["azimuth_0"]["amp_rms_db_worst_frequency"], cf["azimuth_180"]["amp_rms_db_worst_frequency"], fp["azimuth_of_path_deg"],
    cf["azimuth_of_path_%d" % fp["azimuth_of_path_deg"]]["amp_rms_db_worst_frequency"], cf["azimuth_90"]["amp_rms_db_worst_frequency"], cf["azimuth_270"]["amp_rms_db_worst_frequency"]))
w("       With the mean dip of this path (%.0f deg) in place of 60 deg: %.2f dB." % (fp["dip_of_path_deg"], cf["azimuth_and_dip_of_path"]["amp_rms_db_worst_frequency"]))
w("     So this path is close to the assumptions of our own models, but it is not a path along the magnetic meridian.")
w("")
w("d. The published values used as the law, with no inversion of these records")
w("     LWPC with the published law against the NAA record at Arecibo: %.2f to %.2f dB and %.1f to %.1f deg" % (*fw["amp_rms_range"], *fw["phase_rms_range"]))
w("     (default day model: %.2f to %.2f dB and %.1f to %.1f deg)." % (*fw["amp_default_range"], *fw["phase_default_range"]))
w("     On the nine held out signals the published law is closer than the default in %.0f to %.0f%% of the values." % (100 * pb["published_share_range"][0], 100 * pb["published_share_range"][1]))
w("     The law of the day has the higher share in %d of %d cases and the same in %d. It is better in phase in %d cases" % (
    pb["day_share_higher"], pb["n_cases"], pb["day_share_equal"], pb["day_phase_lower"]))
w("     and in amplitude in %d." % pb["day_amp_lower"])
w("")
w("e. Sun and field on the three days: out/day_conditions.json (definitive Kp of GFZ, GOES flares, sources).")
w("   Largest flare in the hours used: class %s." % r["conditions"]["largest_flare_in_hours_used"]["class"])
rr = json.load(open(RD + "grid_NAA_rerun.json")); tm = json.load(open(RD + "lwpc_run_times.json"))
w("f. The central LWPC grid (%d runs) was run again in %d s. It is identical to the stored grid." % (rr["runs"], rr["seconds"]))
w("   All LWPC runs of the test take %.0f minutes on two cores (out/lwpc_run_times.json)." % (sum(tm["seconds"].values()) / 60.0))
w("")
w("   To run these again")
w("     python3 code/surrogate_naa.py                  uses synthetic_study (solver, surrogate and its trained file)")
w("     LWPC_RUN=... python3 code/field_on_path.py     needs LWPC, uses lwpc_compare.py of synthetic_study")
w("     python3 code/summary_numbers2.py               reads the files of both and writes results_realdata2.json")
w("     python3 code/make_paper_fig12.py               Fig. 12 of the paper")
w("     python3 code/verify_recorded.py MAIN_TEX       builds the numbers of the new section from the result files and finds each in the paper")
w("")
w("")
w("8. FILES")
w("")
w("  code/      rd_multi.py (any receiver and day: series, zenith angles, laws, LWPC jobs, scores),")
w("             rd_tools.py (published table, grid inversion), geo.py, lwpc_real.py, read_waldo.py and the run scripts.")
w("             The scripts of the first test are kept (prepare_series.py, invert_naa.py, run_chi.py, run_chi2.py,")
w("             summary_numbers.py, make_fig4.py).")
w("             Added for the paper: surrogate_naa.py, field_on_path.py, make_paper_fig12.py, print_headers.py, verify_recorded.py.")
w("  out/       results_realdata2.json and the arrays behind it (day series, grids, laws, LWPC predictions).")
w("             Added for the paper: results_surrogate_naa.json, inv_surrogate_naa.npz, results_field_on_path.json,")
w("             day_conditions.json, grid_NAA_rerun.json, lwpc_run_times.json, paths_ground_lwpc.json (sea and land along the six paths).")
w("  figures/   fig12_recorded.png (Fig. 12 of the paper),")
w("             quick looks at the raw days and at every held out signal.")

open(sys.argv[1], "w").write("\n".join(L) + "\n")
print("written", sys.argv[1], len(L), "lines")
