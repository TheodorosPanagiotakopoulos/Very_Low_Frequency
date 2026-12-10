"""Recompute every number quoted for the extended test on recorded signals
(Arecibo on 1, 2 and 3 August 2017, PARI on 3 August 2017) from the stored files,
in one run, and write them to results_realdata2.json.

Usage:  python3 summary_numbers2.py
"""
import paths  # folders of this repository
import json
import os
import sys

import numpy as np

sys.path.insert(0, paths.CODE)
import geo
import rd_multi as RM
import rd_tools as R

RD = RM.RD
DAYS = ["AO_20170801", "AO_20170802", "AO_20170803"]
QUIET = ["AO_20170801", "AO_20170802"]
PARI = "PA_20170803"
LAWS = ["published", "AO_20170801", "AO_20170802", "AO_20170803"]
out = {}

SER = {t: RM.load_series(t) for t in DAYS + [PARI]}
CFG = json.load(open(RD + "config_series.json"))
DIAG = json.load(open(RD + "diagnose_all.json"))

# ---------------------------------------------------------------- data
dat = {}
for tag in DAYS + [PARI]:
    meta = json.load(open(RD + tag + "_meta.json"))
    first = meta[sorted(meta)[0]]
    dat[tag] = {"n_files": len(meta), "cal_factor": sorted({meta[k]["cal_factor"] for k in meta}), "missing_seconds": first["n_nan"],
                "receiver_lat": first["latitude"], "receiver_lon": first["longitude"],
                "antennas": {k: {"ratio_db_std": DIAG[tag][k]["ratio_db_std"], "ratio_ang_std": DIAG[tag][k]["ratio_ang_std"],
                                 "outages": DIAG[tag][k]["low_runs"][:4], "phase_steps": [s[:2] for s in DIAG[tag][k]["steps"]][:4]}
                             for k in CFG[tag]}}
out["data"] = dat
geom = {}
for k in ("NAA", "NML", "NPM", "NLK"):
    lat, lon, f = geo.TX[k]
    geom[k] = {"to_AO_km": float(geo.gc_distance_bearing(lat, lon, *RM.RX["AO"])[0]), "to_PA_km": float(geo.gc_distance_bearing(lat, lon, *RM.RX["PA"])[0])}
out["geometry"] = geom

# ---------------------------------------------------------------- inversion of NAA at Arecibo, day by day
GL = R.FieldGrid.lwpc("NAA"); GO = R.FieldGrid.own()
hf = np.arange(66.0, 84.0001, 0.05); bf = np.arange(0.21, 0.60001, 0.002)
hf2 = np.arange(66.5, 81.5001, 0.05); bf2 = np.arange(0.23, 0.51001, 0.002)


def lnN(z, h, b):
    return -0.15 * h + (b - 0.15) * (z - h)


INV, inv = {}, {}
for tag in DAYS:
    d = SER[tag]["NAA"]; t, chi = d["t"], d["chi_mean"]; iref = int(d["iref"]); morning = t < t[iref]
    ok = d["good"].astype(bool)
    anchor = R.pub(chi[iref], False)
    res = R.invert(GL, t, d["dA"], d["dP"], ok, iref, anchor, hf, bf)
    hpub = np.array([R.pub(c, m)[0] for c, m in zip(chi, morning)]); bpub = np.array([R.pub(c, m)[1] for c, m in zip(chi, morning)])
    sel = ok & (chi <= 72.0)
    dh, db = res[sel, 0] - hpub[sel], res[sel, 1] - bpub[sel]
    law = {"am": [list(map(float, x)) for x in R.law_from(res, chi, ok & morning)], "pm": [list(map(float, x)) for x in R.law_from(res, chi, ok & ~morning)]}
    stored = json.load(open(RD + "law_%s.json" % tag))
    same = max(float(np.max(np.abs(np.array(stored[b]) - np.array(law[b])))) for b in ("am", "pm"))
    ro = R.invert(GO, t, d["dA"], d["dP"], ok, iref, anchor, hf2, bf2)
    s3 = sel & np.isfinite(ro[:, 0])
    rr = np.exp(lnN(65.0, ro[s3, 0], ro[s3, 1]) - lnN(65.0, res[s3, 0], res[s3, 1])) - 1.0
    iam = np.where(sel & morning)[0][np.argmax(chi[sel & morning])]; ipm = np.where(sel & ~morning)[0][np.argmax(chi[sel & ~morning])]
    INV[tag] = dict(t=t, chi=chi, ok=ok, morning=morning, res=res, hpub=hpub, bpub=bpub, sel=sel, law=law, iref=iref, own=ro)
    inv[tag] = {"n": int(sel.sum()), "anchor_hp": anchor[0], "anchor_beta": anchor[1], "chi_ref": float(chi[iref]),
                "hp_rms_km": R.rms(dh), "hp_mean_km": float(dh.mean()), "hp_worst_km": float(np.abs(dh).max()),
                "beta_rms": R.rms(db), "beta_worst": float(np.abs(db).max()),
                "hp_rms_morning": R.rms(dh[morning[sel]]), "hp_rms_afternoon": R.rms(dh[~morning[sel]]),
                # away from the reference time, where the profile is fixed and the agreement is by construction
                "above_40_deg": {"n": int((chi[sel] > 40.0).sum()), "hp_rms_km": R.rms(dh[chi[sel] > 40.0]), "beta_rms": R.rms(db[chi[sel] > 40.0]),
                                 "hp_mean_km": float(dh[chi[sel] > 40.0].mean())},
                "below_40_deg": {"n": int((chi[sel] <= 40.0).sum()), "hp_rms_km": R.rms(dh[chi[sel] <= 40.0])},
                "share_within_0p5km": float(np.mean(np.abs(dh) <= 0.5)), "share_within_1km": float(np.mean(np.abs(dh) <= 1.0)),
                "half_width_hp_km": float(np.nanmedian((res[sel, 3] - res[sel, 2]) / 2)), "half_width_beta": float(np.nanmedian((res[sel, 5] - res[sel, 4]) / 2)),
                "end_am": {"chi": float(chi[iam]), "hp": float(res[iam, 0]), "beta": float(res[iam, 1])},
                "end_pm": {"chi": float(chi[ipm]), "hp": float(res[ipm, 0]), "beta": float(res[ipm, 1])},
                "law_matches_stored_file": same,
                "own_solver": {"n": int(s3.sum()), "hp_rms_km": R.rms(ro[s3, 0] - res[s3, 0]), "hp_worst_km": float(np.abs(ro[s3, 0] - res[s3, 0]).max()),
                               "above_40_deg": {"n": int((s3 & (chi > 40.0)).sum()), "hp_rms_km": R.rms((ro[:, 0] - res[:, 0])[s3 & (chi > 40.0)])},
                               "beta_rms": R.rms(ro[s3, 1] - res[s3, 1]), "density_65_median_abs_pct": float(100 * np.median(np.abs(rr))),
                               "density_65_worst_pct": float(100 * np.abs(rr).max())}}
out["inversion_NAA_by_day"] = inv

# The surrogate in place of LWPC on NAA to Arecibo (surrogate_naa.py), split at 40 degrees like the comparison above.
# Both inversions start from the same profile at the reference time, so near that time they agree by construction.
import os
if os.path.exists(RD + "inv_surrogate_naa.npz"):
    ZS = np.load(RD + "inv_surrogate_naa.npz"); sur = {}
    for tag in DAYS:
        I = INV[tag]; rs = ZS[tag + "__res"]; s = ZS[tag + "__sel"].astype(bool)
        hi, lo = s & (I["chi"] > 40.0), s & (I["chi"] <= 40.0)
        dh_, db_ = rs[:, 0] - I["res"][:, 0], rs[:, 1] - I["res"][:, 1]
        sur[tag] = {"n": int(s.sum()), "hp_rms_km": R.rms(dh_[s]), "hp_worst_km": float(np.abs(dh_[s]).max()),
                    "above_40_deg": {"n": int(hi.sum()), "hp_rms_km": R.rms(dh_[hi]), "hp_mean_km": float(dh_[hi].mean()), "hp_worst_km": float(np.abs(dh_[hi]).max()),
                                     "beta_rms": R.rms(db_[hi]), "against_published_hp_rms_km": R.rms(rs[hi, 0] - I["hpub"][hi])},
                    "below_40_deg": {"n": int(lo.sum()), "hp_rms_km": R.rms(dh_[lo])}}
    out["surrogate_against_lwpc_by_zenith"] = sur


# ---------------------------------------------------------------- day to day
def at(tag, br, q, x):
    c, h, b = [np.array(v) for v in INV[tag]["law"][br]]
    return np.interp(x, c, h if q == "h" else b)


grid = np.arange(18.0, 73.0, 3.0)
d2d = {}
for br in ("am", "pm"):
    H = np.array([at(t, br, "h", grid) for t in DAYS])
    Hq = np.array([at(t, br, "h", grid) for t in QUIET])
    d2d[br] = {"spread_three_days_mean_km": float(np.mean(np.ptp(H, axis=0))), "spread_three_days_max_km": float(np.max(np.ptp(H, axis=0))),
               "spread_quiet_days_mean_km": float(np.mean(np.ptp(Hq, axis=0))), "spread_quiet_days_max_km": float(np.max(np.ptp(Hq, axis=0))),
               "day3_minus_quiet_at": {}}
    for c0 in (60.0, 66.0, 72.0):
        h3, b3 = float(at(DAYS[2], br, "h", c0)), float(at(DAYS[2], br, "b", c0))
        hq = float(np.mean([at(t, br, "h", c0) for t in QUIET])); bq = float(np.mean([at(t, br, "b", c0) for t in QUIET]))
        d2d[br]["day3_minus_quiet_at"]["%d" % c0] = {"hp_day3": h3, "hp_quiet": hq, "dhp_km": h3 - hq, "beta_day3": b3, "beta_quiet": bq, "dbeta": b3 - bq,
                                                     "density_ratio_70km": float(np.exp(lnN(70, h3, b3) - lnN(70, hq, bq))),
                                                     "density_ratio_75km": float(np.exp(lnN(75, h3, b3) - lnN(75, hq, bq))),
                                                     "density_ratio_80km": float(np.exp(lnN(80, h3, b3) - lnN(80, hq, bq)))}
d2d["band_half_width_km"] = float(np.mean([inv[t]["half_width_hp_km"] for t in DAYS]))
d2d["pm_change_at_72_over_band"] = abs(d2d["pm"]["day3_minus_quiet_at"]["72"]["dhp_km"]) / d2d["band_half_width_km"]


def diff_series(a, b):
    ga, gb = a["good"].astype(bool), b["good"].astype(bool)
    t = a["t"][ga]
    inside = (t >= b["t"][gb].min()) & (t <= b["t"][gb].max())
    t = t[inside]
    return t, a["dA"][ga][inside] - np.interp(t, b["t"][gb], b["dA"][gb]), RM.wrap(a["dP"][ga][inside] - np.interp(t, b["t"][gb], b["dP"][gb]))


raw = {}
for k in ("NAA", "NML", "NPM"):
    for a_tag, b_tag in (("AO_20170802", "AO_20170801"), ("AO_20170803", "AO_20170801"), ("AO_20170803", "AO_20170802")):
        if k == "NML" and "0801" in a_tag + b_tag:
            continue                                  # NML was off the air most of 1 August
        t, dA, dP = diff_series(SER[a_tag][k], SER[b_tag][k])
        m = (t >= 21.0) & (t < 22.3); m0 = (t >= 15.0) & (t < 19.0) if k != "NPM" else (t >= 17.5) & (t < 20.0)
        raw["%s_%s_minus_%s" % (k, a_tag[-4:], b_tag[-4:])] = {"late_dA_db": float(np.mean(dA[m])), "late_dP_deg": float(np.mean(dP[m])),
                                                               "midday_dA_db": float(np.mean(dA[m0])), "midday_dP_deg": float(np.mean(dP[m0])),
                                                               "all_abs_max_dA_db": float(np.max(np.abs(dA))), "all_abs_max_dP_deg": float(np.max(np.abs(dP)))}
d2d["raw_differences"] = raw
out["day_to_day"] = d2d


# ---------------------------------------------------------------- predictions: held out transmitters, other days, held out receiver
def scores_for(tag, tx):
    d = SER[tag][tx]; res = {}
    for law in LAWS:
        p = RD + "chi3_%s_%s_%s.npz" % (tag, tx, law)
        if not os.path.exists(p):
            continue
        c = np.load(p)
        mA, mP = RM.model_change(c["amp"], c["phase"], int(d["iref"]))
        res[law] = RM.score(d, mA, mP); res[law]["failed_runs"] = int((~c["ok"]).sum())
    return res


pred = {}
for tag in DAYS + [PARI]:
    pred[tag] = {tx: scores_for(tag, tx) for tx in CFG[tag]}
out["predictions"] = pred

# held out transmitters with the law of the same day
ho = {}
for tag in DAYS:
    for tx in ("NML", "NPM"):
        s = pred[tag][tx].get(tag)
        if s:
            ho["%s_%s" % (tag, tx)] = {k: s[k] for k in ("n", "amp_rms", "phase_rms", "amp_rms_default", "phase_rms_default", "share_closer", "share_closer_big", "n_big")}
full = [v for k, v in ho.items() if v["n"] >= 40]            # NML on 1 August has only 15 values
out["hold_out_transmitters"] = {"cases": ho,
                                "amp_rms_range": [min(v["amp_rms"] for v in full), max(v["amp_rms"] for v in full)],
                                "phase_rms_range": [min(v["phase_rms"] for v in full), max(v["phase_rms"] for v in full)],
                                "amp_default_range": [min(v["amp_rms_default"] for v in full), max(v["amp_rms_default"] for v in full)],
                                "phase_default_range": [min(v["phase_rms_default"] for v in full), max(v["phase_rms_default"] for v in full)],
                                "share_closer_range": [min(v["share_closer"] for v in full), max(v["share_closer"] for v in full)],
                                "n_cases_full": len(full), "n_values_full": int(sum(v["n"] for v in full)),
                                "share_closer_pooled": float(sum(v["share_closer"] * (v["n"] - 1) for v in full) / sum(v["n"] - 1 for v in full))}

# the law of one quiet day predicts the other quiet day (NAA, NPM), and the law of a quiet day on 3 August
cross = {}
for a, b in (("AO_20170801", "AO_20170802"), ("AO_20170802", "AO_20170801")):
    for tx in ("NAA", "NPM", "NML"):
        s = pred[a][tx].get(b)
        if s and s["n"] >= 40:
            cross["%s_on_%s_with_law_of_%s" % (tx, a[-4:], b[-4:])] = {k: s[k] for k in ("n", "amp_rms", "phase_rms", "amp_rms_default", "phase_rms_default", "share_closer")}
out["other_day_predictions"] = cross

# held out receiver
pa = {}
for tx in CFG[PARI]:
    pa[tx] = {law: {k: s[k] for k in ("n", "amp_rms", "phase_rms", "amp_rms_default", "phase_rms_default", "share_closer", "share_closer_big", "n_big")}
              for law, s in pred[PARI][tx].items()}
out["hold_out_receiver_PARI"] = pa

# pooled share over every held out value, and the count of values
def pooled(cases):
    num = sum(v["share_closer"] * (v["n"] - 1) for v in cases); den = sum(v["n"] - 1 for v in cases)
    return float(num / den), int(sum(v["n"] for v in cases))


allc = list(ho.values())
out["hold_out_transmitters"]["all_six_cases"] = {
    "amp_rms_range": [min(v["amp_rms"] for v in allc), max(v["amp_rms"] for v in allc)],
    "phase_rms_range": [min(v["phase_rms"] for v in allc), max(v["phase_rms"] for v in allc)],
    "amp_default_range": [min(v["amp_rms_default"] for v in allc), max(v["amp_rms_default"] for v in allc)],
    "phase_default_range": [min(v["phase_rms_default"] for v in allc), max(v["phase_rms_default"] for v in allc)],
    "share_closer_range": [min(v["share_closer"] for v in allc), max(v["share_closer"] for v in allc)],
    "share_closer_pooled": pooled(allc)[0], "n_values": pooled(allc)[1],
    "better_in_amp_and_phase": int(sum(v["amp_rms"] < v["amp_rms_default"] and v["phase_rms"] < v["phase_rms_default"] for v in allc))}
prim = {tx: pa[tx]["AO_20170803"] for tx in pa}
out["hold_out_receiver_PARI_same_day_law"] = {
    "cases": prim,
    "amp_rms_range": [min(v["amp_rms"] for v in prim.values()), max(v["amp_rms"] for v in prim.values())],
    "phase_rms_range": [min(v["phase_rms"] for v in prim.values()), max(v["phase_rms"] for v in prim.values())],
    "amp_default_range": [min(v["amp_rms_default"] for v in prim.values()), max(v["amp_rms_default"] for v in prim.values())],
    "phase_default_range": [min(v["phase_rms_default"] for v in prim.values()), max(v["phase_rms_default"] for v in prim.values())],
    "share_closer_range": [min(v["share_closer"] for v in prim.values()), max(v["share_closer"] for v in prim.values())],
    "share_closer_pooled": pooled(list(prim.values()))[0], "n_values": pooled(list(prim.values()))[1],
    "better_in_amp_and_phase": int(sum(v["amp_rms"] < v["amp_rms_default"] and v["phase_rms"] < v["phase_rms_default"] for v in prim.values())),
    "all_four_laws": {"amp_rms_range": [min(s["amp_rms"] for tx in pa for s in pa[tx].values()), max(s["amp_rms"] for tx in pa for s in pa[tx].values())],
                      "phase_rms_range": [min(s["phase_rms"] for tx in pa for s in pa[tx].values()), max(s["phase_rms"] for tx in pa for s in pa[tx].values())],
                      "share_closer_range": [min(s["share_closer"] for tx in pa for s in pa[tx].values()), max(s["share_closer"] for tx in pa for s in pa[tx].values())]}}


# other assumed midday profiles (h' moved by 1 km, beta by 0.03 per km), every held out case
def anchor_scores(tag, tx, law_tag):
    d = SER[tag][tx]; res = []
    for a in ("ancha", "anchb", "anchc", "anchd"):
        p = RD + "chi3_%s_%s_%s_%s.npz" % (tag, tx, law_tag, a)
        if not os.path.exists(p):
            return None
        c = np.load(p)
        mA, mP = RM.model_change(c["amp"], c["phase"], int(d["iref"]))
        s = RM.score(d, mA, mP); s["failed_runs"] = int((~c["ok"]).sum())
        res.append(s)
    return res


anc = {}
for tag in DAYS:
    for tx in ("NML", "NPM"):
        r_ = anchor_scores(tag, tx, tag)
        if r_:
            anc["%s_%s" % (tag, tx)] = r_
for tx in CFG[PARI]:
    r_ = anchor_scores(PARI, tx, "AO_20170803")
    if r_:
        anc["%s_%s" % (PARI, tx)] = r_
if anc:
    def rng(keys, q):
        v = [s[q] for k in keys for s in anc[k]]
        return [float(min(v)), float(max(v))]
    k_tx_full = [k for k in anc if k.startswith("AO") and anc[k][0]["n"] >= 40]
    k_tx_all = [k for k in anc if k.startswith("AO")]
    k_rx = [k for k in anc if k.startswith("PA")]
    out["other_midday_profiles"] = {
        "cases": {k: [{q: s[q] for q in ("n", "amp_rms", "phase_rms", "share_closer", "failed_runs")} for s in v] for k, v in anc.items()},
        "transmitters_full_cases": {q: rng(k_tx_full, q) for q in ("amp_rms", "phase_rms", "share_closer")},
        "transmitters_all_cases": {q: rng(k_tx_all, q) for q in ("amp_rms", "phase_rms", "share_closer")},
        "receiver": {q: rng(k_rx, q) for q in ("amp_rms", "phase_rms", "share_closer")} if k_rx else None,
        "n_cases": len(anc), "failed_runs": int(sum(s["failed_runs"] for v in anc.values() for s in v))}

# inversion of the NAA record at PARI on its own (short path, 1,689 km)
if os.path.exists(RD + "grid_NAA_PA.npz"):
    g_ = np.load(RD + "grid_NAA_PA.npz")
    GP = R.FieldGrid(g_["hp"], g_["beta"], 10 ** (g_["amp_db"] / 20.0) * np.exp(1j * np.deg2rad(g_["phase_deg"])))
    d = SER[PARI]["NAA"]; t, chi = d["t"], d["chi_mean"]; iref = int(d["iref"]); morning = t < t[iref]
    ok = d["good"].astype(bool) & (d["chi_max"] <= 80.0)
    anchor = R.pub(chi[iref], False)
    resP = R.invert(GP, t, d["dA"], d["dP"], ok, iref, anchor, hf, bf)
    hpubP = np.array([R.pub(c, m)[0] for c, m in zip(chi, morning)]); bpubP = np.array([R.pub(c, m)[1] for c, m in zip(chi, morning)])
    selP = ok & (chi <= 72.0) & np.isfinite(resP[:, 0])
    dh, db = resP[selP, 0] - hpubP[selP], resP[selP, 1] - bpubP[selP]
    out["inversion_NAA_at_PARI"] = {"n": int(selP.sum()), "path_km": geom["NAA"]["to_PA_km"], "anchor_hp": anchor[0], "anchor_beta": anchor[1],
                                    "hp_rms_km": R.rms(dh), "hp_mean_km": float(dh.mean()), "hp_worst_km": float(np.abs(dh).max()), "beta_rms": R.rms(db),
                                    "half_width_hp_km": float(np.nanmedian((resP[selP, 3] - resP[selP, 2]) / 2)),
                                    "half_width_beta": float(np.nanmedian((resP[selP, 5] - resP[selP, 4]) / 2)),
                                    "grid_failed_runs": int(np.isnan(g_["amp_db"]).sum())}

# the default day model of LWPC gives no change through the day on every path (check_default.py)
if os.path.exists(RD + "default_check.json"):
    dc = json.load(open(RD + "default_check.json"))
    out["default_model_check"] = {"n_paths": len(dc), "max_amp_spread_db": float(max(v["amp_spread_db"] for v in dc.values())),
                                  "max_phase_spread_deg": float(max(v["phase_spread_deg"] for v in dc.values())),
                                  "failed": int(sum(v["failed"] for v in dc.values()))}

# two details quoted in the README
def errs(tag, tx, law, lo, hi):
    d = SER[tag][tx]; c = np.load(RD + "chi3_%s_%s_%s.npz" % (tag, tx, law))
    mA, mP = RM.model_change(c["amp"], c["phase"], int(d["iref"]))
    g = d["good"].astype(bool) & (d["chi_max"] <= 78.0) & np.isfinite(mA) & (d["t"] >= lo) & (d["t"] < hi)
    return {"n": int(g.sum()), "amp_rms": R.rms((mA - d["dA"])[g]), "amp_mean_err": float(np.mean((mA - d["dA"])[g])),
            "phase_rms": R.rms(RM.wrap(mP - d["dP"])[g]), "amp_rms_default": R.rms(d["dA"][g]), "phase_rms_default": R.rms(d["dP"][g])}


out["details"] = {"NML_0802_before_13p5_UT": errs("AO_20170802", "NML", "AO_20170802", 0.0, 13.5),
                  "NML_0802_after_13p5_UT": errs("AO_20170802", "NML", "AO_20170802", 13.5, 24.0),
                  "PARI_NAA_after_21p5_UT": {law: errs(PARI, "NAA", law, 21.5, 24.0) for law in LAWS}}

# what the law of the day adds over the published law taken as it stands (no inversion of these records)
KEYS = ("n", "amp_rms", "phase_rms", "amp_rms_default", "phase_rms_default", "share_closer")
base = {}
for tag in DAYS:
    for tx in ("NML", "NPM"):
        if tag in pred[tag][tx] and "published" in pred[tag][tx]:
            base["%s_%s" % (tag, tx)] = (pred[tag][tx][tag], pred[tag][tx]["published"])
for tx in CFG[PARI]:
    base["%s_%s" % (PARI, tx)] = (pred[PARI][tx]["AO_20170803"], pred[PARI][tx]["published"])
pubs = [b for a, b in base.values()]
out["published_law_baseline"] = {
    "cases": {k: {"day_law": {q: a[q] for q in KEYS}, "published_law": {q: b[q] for q in KEYS}} for k, (a, b) in base.items()},
    "published_amp_rms_range": [min(b["amp_rms"] for b in pubs), max(b["amp_rms"] for b in pubs)],
    "published_phase_rms_range": [min(b["phase_rms"] for b in pubs), max(b["phase_rms"] for b in pubs)],
    "published_share_range": [min(b["share_closer"] for b in pubs), max(b["share_closer"] for b in pubs)],
    "day_share_higher": int(sum(a["share_closer"] > b["share_closer"] + 1e-12 for a, b in base.values())),
    "day_share_equal": int(sum(abs(a["share_closer"] - b["share_closer"]) <= 1e-12 for a, b in base.values())),
    "day_share_lower": int(sum(a["share_closer"] < b["share_closer"] - 1e-12 for a, b in base.values())),
    "day_amp_lower": int(sum(a["amp_rms"] < b["amp_rms"] for a, b in base.values())),
    "day_phase_lower": int(sum(a["phase_rms"] < b["phase_rms"] for a, b in base.values())),
    "published_better_than_default_in_both": int(sum(b["amp_rms"] < b["amp_rms_default"] and b["phase_rms"] < b["phase_rms_default"] for b in pubs)),
    "n_cases": len(base)}

# forward test: LWPC with the published law on NAA to Arecibo, nothing fitted
fwd = {tag: {q: pred[tag]["NAA"]["published"][q] for q in KEYS} for tag in DAYS}
out["forward_NAA_published_law"] = {
    "days": fwd,
    "amp_rms_range": [min(v["amp_rms"] for v in fwd.values()), max(v["amp_rms"] for v in fwd.values())],
    "phase_rms_range": [min(v["phase_rms"] for v in fwd.values()), max(v["phase_rms"] for v in fwd.values())],
    "amp_default_range": [min(v["amp_rms_default"] for v in fwd.values()), max(v["amp_rms_default"] for v in fwd.values())],
    "phase_default_range": [min(v["phase_rms_default"] for v in fwd.values()), max(v["phase_rms_default"] for v in fwd.values())]}

# solar and geomagnetic conditions (values copied from the sources named in day_conditions.json)
if os.path.exists(RD + "day_conditions.json"):
    dc_ = json.load(open(RD + "day_conditions.json"))

    def hours(s):
        return int(s[:2]) + int(s[3:]) / 60.0

    def flux(cls):
        return {"A": 1e-8, "B": 1e-7, "C": 1e-6, "M": 1e-5, "X": 1e-4}[cls[0]] * float(cls[1:])

    inside = []
    for day, hh in dc_["hours_used_ut"].items():
        if day == "note":
            continue
        h0, h1 = hh
        for b, m, e, cls in dc_["flares"][day]:
            hb, he = hours(b), hours(e)
            if he < hb:
                he += 24.0
            if he >= h0 and hb <= h1:
                inside.append((flux(cls), cls, day, b))
    inside.sort()
    kp = dc_["kp"]
    out["conditions"] = {
        "largest_flare_in_hours_used": {"class": inside[-1][1], "day": inside[-1][2], "begin_ut": inside[-1][3]},
        "flares_in_hours_used": [x[1] for x in inside],
        "kp_max_first_two_days": float(max(kp["2017-08-01"] + kp["2017-08-02"])),
        "kp_max_day3_before_15ut": float(max(kp["2017-08-03"][:5])),
        "kp_day3_from_15ut": [float(x) for x in kp["2017-08-03"][5:]],
        "day2_rank_among_quietest": int(dc_["quiet_days_august_2017"]["quietest_ten_in_order"].index(2) + 1)}

out["geometry"]["AO_to_PA_km"] =float(geo.gc_distance_bearing(*RM.RX["AO"], *RM.RX["PA"])[0])
out["counts"] = {"inversion_values_three_days": int(sum(inv[t]["n"] for t in DAYS)),
                 "held_out_values_transmitters": pooled(allc)[1], "held_out_values_receiver": pooled(list(prim.values()))[1]}

R.dump(out, "results_realdata2.json")
np.savez(RD + "inv_days_final.npz", **{"%s__%s" % (t, k): np.asarray(v) for t in DAYS for k, v in INV[t].items() if k != "law"})
print(json.dumps(out, indent=1)[:200])
print("written results_realdata2.json")
