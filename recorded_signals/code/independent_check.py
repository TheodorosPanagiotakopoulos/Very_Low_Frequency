"""Recompute the hold out scores a second way, without the scoring functions of rd_multi,
and compare them with results_realdata2.json.  Only numpy and the stored arrays are used.

Usage:  python3 independent_check.py
"""
import paths  # folders of this repository
import json

import numpy as np

RD = paths.OUT
r = json.load(open(RD + "results_realdata2.json"))
worst = 0.0
n_cases = 0


def one(tag, tx, law):
    z = np.load(RD + tag + "_day_series.npz", allow_pickle=True)
    t, dA, dP = z[tx + "__t"], z[tx + "__dA"], z[tx + "__dP"]
    good, cmax, iref = z[tx + "__good"].astype(bool), z[tx + "__chi_max"], int(z[tx + "__iref"])
    c = np.load(RD + "chi3_%s_%s_%s.npz" % (tag, tx, law))
    assert np.allclose(c["t"], t)
    E = 10.0 ** (c["amp"] / 20.0) * np.exp(1j * np.radians(c["phase"]))
    ratio = E / E[iref]
    mA = 20.0 * np.log10(np.abs(ratio))
    mP = np.degrees(np.angle(ratio))                      # wrapped, no unwrapping needed for a difference
    sel = good & (cmax <= 78.0) & np.isfinite(mA)
    eA = mA[sel] - dA[sel]
    eP = (mP[sel] - dP[sel] + 180.0) % 360.0 - 180.0
    amp, ph = float(np.sqrt(np.mean(eA ** 2))), float(np.sqrt(np.mean(eP ** 2)))
    amp0, ph0 = float(np.sqrt(np.mean(dA[sel] ** 2))), float(np.sqrt(np.mean(dP[sel] ** 2)))
    keep = sel.copy(); keep[iref] = False
    e1 = np.sqrt(((mA - dA)[keep] / 0.2) ** 2 + ((((mP - dP)[keep] + 180.0) % 360.0 - 180.0) / 1.3) ** 2)
    e0 = np.sqrt((dA[keep] / 0.2) ** 2 + (dP[keep] / 1.3) ** 2)
    return int(sel.sum()), amp, ph, amp0, ph0, float(np.mean(e1 < e0))


for tag, cases in r["predictions"].items():
    for tx, laws in cases.items():
        for law, s in laws.items():
            n, amp, ph, amp0, ph0, share = one(tag, tx, law)
            diff = max(abs(amp - s["amp_rms"]), abs(ph - s["phase_rms"]), abs(amp0 - s["amp_rms_default"]),
                       abs(ph0 - s["phase_rms_default"]), abs(share - s["share_closer"]), abs(n - s["n"]))
            worst = max(worst, diff); n_cases += 1
print("%d predictions recomputed, largest difference to the result file %.2e" % (n_cases, worst))

# the published table against the retrieved law, read straight from the stored inversion arrays
F = np.load(RD + "inv_days_final.npz")
for tag in ("AO_20170801", "AO_20170802", "AO_20170803"):
    res, hpub, sel = F[tag + "__res"], F[tag + "__hpub"], F[tag + "__sel"].astype(bool)
    rms = float(np.sqrt(np.mean((res[sel, 0] - hpub[sel]) ** 2)))
    print("%s: h' against published %.3f km rms over %d values (result file %.3f, %d)" % (
        tag, rms, sel.sum(), r["inversion_NAA_by_day"][tag]["hp_rms_km"], r["inversion_NAA_by_day"][tag]["n"]))
