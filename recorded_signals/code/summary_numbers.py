"""Recompute every number quoted for the first test on recorded signals from the
stored files, in one run, and write them to results_realdata.json.

Usage:  python3 summary_numbers.py
"""
import paths  # folders of this repository
import json
import sys

import numpy as np

sys.path.insert(0, paths.CODE)
import geo
import rd_tools as R

RD = R.RD
out = {}

# ---------------------------------------------------------------- data
M = np.load(RD + "AO_20170803_minute.npz"); T = M["T"]
meta = json.load(open(RD + "AO_20170803_meta.json"))
out["files"] = {"n_files": len(meta), "cal_factor": sorted({meta[k]["cal_factor"] for k in meta}),
                "receiver_lat": meta["NAA_000A"]["latitude"], "receiver_lon": meta["NAA_000A"]["longitude"],
                "missing_seconds": meta["NAA_000A"]["n_nan"]}
q = {}
for k, (t0, t1) in {"NAA": (10.9, 22.2), "NML": (14.8, 22.2), "NPM": (16.95, 22.2)}.items():
    z0 = M[k + "_000_amp"] * np.exp(1j * np.deg2rad(M[k + "_000_phase"])); z1 = M[k + "_001_amp"] * np.exp(1j * np.deg2rad(M[k + "_001_phase"]))
    w = (T >= t0) & (T <= t1) & np.isfinite(z0) & np.isfinite(z1)
    r = (z1 / z0)[w]
    q[k] = {"ratio_std_db": float(np.std(20 * np.log10(np.abs(r)))), "ratio_angle_std_deg": float(np.std(np.rad2deg(np.angle(r * np.exp(-1j * np.angle(r.mean()))))))}
a = 20 * np.log10(M["NAU_000_amp"]); w = (T >= 11.0) & (T <= 18.5)
a5 = np.nanmedian(a[w][: (w.sum() // 5) * 5].reshape(-1, 5), axis=1)
q["NAU_amp_range_db_11_to_18p5"] = float(np.nanmax(a5) - np.nanmin(a5)); q["NAU_amp_std_db_11_to_18p5"] = float(np.nanstd(a5))
out["quality"] = q

# ---------------------------------------------------------------- geometry
g = {}
for k in ("NAA", "NML", "NPM", "NLK", "NAU"):
    lat, lon, f = geo.TX[k]
    d, _ = geo.gc_distance_bearing(lat, lon, *geo.AO)
    g[k] = {"f_khz": f, "distance_km": float(d)}
out["geometry"] = g

# ---------------------------------------------------------------- NAA: inversion with LWPC and with our own solver
NAA = R.series("NAA")
t, chi = NAA["t"], NAA["chi_mean"]; iref = int(NAA["iref"]); morning = t < t[iref]
dA, dP = NAA["dA_both"], NAA["dP_both"]
ok = ~((t > R.GAP[0]) & (t < R.GAP[1])) & np.isfinite(dA) & np.isfinite(dP)
hpub = np.array([R.pub(c, m)[0] for c, m in zip(chi, morning)]); bpub = np.array([R.pub(c, m)[1] for c, m in zip(chi, morning)])
anchor = R.pub(chi[iref], False)
GL = R.FieldGrid.lwpc("NAA"); GO = R.FieldGrid.own()
hf = np.arange(66.0, 84.0001, 0.05); bf = np.arange(0.21, 0.60001, 0.002)
RL = R.invert(GL, t, dA, dP, ok, iref, anchor, hf, bf)
sel = ok & (chi <= 72.0)
dh, db = RL[sel, 0] - hpub[sel], RL[sel, 1] - bpub[sel]
inv = {"n": int(sel.sum()), "t_first": float(t[sel][0]), "t_last": float(t[sel][-1]), "t_ref": float(t[iref]), "chi_ref": float(chi[iref]),
       "anchor_hp": anchor[0], "anchor_beta": anchor[1],
       "hp_rms_km": R.rms(dh), "hp_mean_km": float(dh.mean()), "hp_worst_km": float(np.abs(dh).max()), "chi_at_worst": float(chi[sel][np.argmax(np.abs(dh))]),
       "beta_rms": R.rms(db), "beta_mean": float(db.mean()), "beta_worst": float(np.abs(db).max()),
       "hp_rms_morning": R.rms(dh[morning[sel]]), "hp_rms_afternoon": R.rms(dh[~morning[sel]]),
       "half_width_hp_km": float(np.nanmedian((RL[sel, 3] - RL[sel, 2]) / 2)), "half_width_beta": float(np.nanmedian((RL[sel, 5] - RL[sel, 4]) / 2)),
       "chi2_max": float(np.nanmax(RL[sel, 6])),
       "share_within_band_hp": float(np.mean((hpub[sel] >= RL[sel, 2]) & (hpub[sel] <= RL[sel, 3]))),
       "share_within_0p5km": float(np.mean(np.abs(dh) <= 0.5)), "share_within_1km": float(np.mean(np.abs(dh) <= 1.0))}
# values at the ends of the range
for name, cond in (("am", morning), ("pm", ~morning)):
    s2 = sel & cond
    i = np.where(s2)[0][np.argmax(chi[s2])]
    inv["end_" + name] = {"t": float(t[i]), "chi": float(chi[i]), "hp": float(RL[i, 0]), "beta": float(RL[i, 1]), "hp_pub": float(hpub[i]), "beta_pub": float(bpub[i])}
inv["midday"] = {"hp": float(RL[iref, 0]), "beta": float(RL[iref, 1])}
out["inversion_NAA"] = inv

# other midday anchors
anch = {}
for a in ((69.67, 0.429), (71.67, 0.429), (70.67, 0.399), (70.67, 0.459)):
    r = R.invert(GL, t, dA, dP, ok, iref, a, hf, bf)
    d1 = (r[sel, 0] - a[0]) - (hpub[sel] - hpub[iref]); d2 = (r[sel, 1] - a[1]) - (bpub[sel] - bpub[iref])
    anch["%.2f_%.3f" % a] = {"change_hp_rms_km": R.rms(d1), "change_beta_rms": R.rms(d2)}
d1 = (RL[sel, 0] - anchor[0]) - (hpub[sel] - hpub[iref]); d2 = (RL[sel, 1] - anchor[1]) - (bpub[sel] - bpub[iref])
anch["published_anchor"] = {"change_hp_rms_km": R.rms(d1), "change_beta_rms": R.rms(d2)}
out["anchor_test"] = anch

# our own solver in place of LWPC
hf2 = np.arange(66.5, 81.5001, 0.05); bf2 = np.arange(0.23, 0.51001, 0.002)
RO = R.invert(GO, t, dA, dP, ok, iref, anchor, hf2, bf2)
s3 = sel & np.isfinite(RO[:, 0])
dh, db = RO[s3, 0] - RL[s3, 0], RO[s3, 1] - RL[s3, 1]


def lnN(z, h, b):
    return -0.15 * h + (b - 0.15) * (z - h)


own = {"n": int(s3.sum()), "hp_rms_km": R.rms(dh), "hp_worst_km": float(np.abs(dh).max()), "beta_rms": R.rms(db), "beta_worst": float(np.abs(db).max())}
for z in (65.0, 70.0):
    rr = np.exp(lnN(z, RO[s3, 0], RO[s3, 1]) - lnN(z, RL[s3, 0], RL[s3, 1])) - 1.0
    own["density_%d_median_abs_pct" % z] = float(100 * np.median(np.abs(rr))); own["density_%d_worst_pct" % z] = float(100 * np.abs(rr).max())
    own["density_%d_share_within_5pct" % z] = float(np.mean(np.abs(rr) <= 0.05))
out["own_solver_NAA"] = own

# ---------------------------------------------------------------- forward test and hold out test
fw = {}
for tx in ("NAA", "NML", "NPM"):
    d = R.series(tx); c = np.load(RD + "chi_%s.npz" % tx); ir = int(d["iref"])
    good, cmx = R.day_mask(tx, d)
    e = {"n": int(good.sum()), "t_first": float(d["t"][good][0]), "t_last": float(d["t"][good][-1]),
         "default_amp_rms_db": R.rms(d["dA_both"][good]), "default_phase_rms_deg": R.rms(d["dP_both"][good]),
         "failed_runs": int((~c["pub_ok"]).sum() + (~c["ret_ok"]).sum())}
    g2 = good.copy(); g2[ir] = False
    e0 = np.hypot(d["dA_both"][g2] / R.SIG_A, d["dP_both"][g2] / R.SIG_P)
    for law in ("pub", "ret"):
        mA, mP = R.model_change(c[law + "_amp"], c[law + "_phase"], ir)
        e[law + "_amp_rms_db"] = R.rms(mA[good] - d["dA_both"][good]); e[law + "_phase_rms_deg"] = R.rms(R.wrap(mP[good] - d["dP_both"][good]))
        e1 = np.hypot((mA - d["dA_both"])[g2] / R.SIG_A, R.wrap(mP - d["dP_both"])[g2] / R.SIG_P)
        e[law + "_share_closer_than_default"] = float(np.mean(e1 < e0))
        big = e0 > 2.0
        e[law + "_share_closer_when_change_exceeds_2_sigma"] = float(np.mean(e1[big] < e0[big])); e["n_change_exceeds_2_sigma"] = int(big.sum())
    if tx != "NAA":
        rng = {"amp": [], "phase": [], "share": []}
        for nm in ("anchor_h_minus1", "anchor_h_plus1", "anchor_b_minus03", "anchor_b_plus03"):
            cc = np.load(RD + "chi2_%s_%s.npz" % (tx, nm))
            mA, mP = R.model_change(cc["amp"], cc["phase"], ir)
            rng["amp"].append(R.rms(mA[good] - d["dA_both"][good])); rng["phase"].append(R.rms(R.wrap(mP[good] - d["dP_both"][good])))
            e1 = np.hypot((mA - d["dA_both"])[g2] / R.SIG_A, R.wrap(mP - d["dP_both"])[g2] / R.SIG_P)
            rng["share"].append(float(np.mean(e1 < e0)))
        e["other_anchors_amp_rms_db"] = [min(rng["amp"]), max(rng["amp"])]; e["other_anchors_phase_rms_deg"] = [min(rng["phase"]), max(rng["phase"])]
        e["other_anchors_share_closer"] = [min(rng["share"]), max(rng["share"])]
    fw[tx] = e
out["forward_and_hold_out"] = fw

# the largest change measured on NAA in the day window
good, _ = R.day_mask("NAA", NAA)
out["NAA_measured_change"] = {"amp_min_db": float(np.nanmin(dA[good])), "phase_min_deg": float(np.nanmin(dP[good]))}

R.dump(out, "results_realdata.json")
np.savez(RD + "inv_NAA_final.npz", t=t, chi=chi, ok=ok, morning=morning, RL=RL, RO=RO, hpub=hpub, bpub=bpub, dA=dA, dP=dP, iref=iref)
print(json.dumps(out, indent=1))
