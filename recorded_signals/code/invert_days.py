"""Inversion of the NAA record on each day, and the laws of h' and beta against zenith angle.

Writes  law_published.json     the published table (Thomson, Clilverd and Rodger 2014, Figure 7) as a law
        law_<TAG>.json         law retrieved from NAA at Arecibo on 1, 2 and 3 August 2017
        law_PA_20170803.json   law retrieved from NAA at PARI (short path, not used)
        inv_PA_20170803.npz    the PARI inversion at every five minute step
A law is {"am": [chi list, h' list, beta list], "pm": [...]} with three degree bins of the path mean zenith angle.

Usage:  python3 invert_days.py            write the files
        python3 invert_days.py --check    recompute and compare with the stored files, write nothing
"""
import paths  # folders of this repository
import json
import os
import sys

import numpy as np

sys.path.insert(0, paths.CODE)
import rd_multi as RM
import rd_tools as R

HF = np.arange(66.0, 84.0001, 0.05)
BF = np.arange(0.21, 0.60001, 0.002)


def law_of(grid, d, chimax=None):
    t, chi = d["t"], d["chi_mean"]; iref = int(d["iref"]); morning = t < t[iref]
    ok = d["good"].astype(bool)
    if chimax is not None:
        ok = ok & (d["chi_max"] <= chimax)
    res = R.invert(grid, t, d["dA"], d["dP"], ok, iref, R.pub(chi[iref], False), HF, BF)
    law = {"am": [list(map(float, x)) for x in R.law_from(res, chi, ok & morning)],
           "pm": [list(map(float, x)) for x in R.law_from(res, chi, ok & ~morning)]}
    return law, res, ok, morning


def put(name, law, check):
    p = RM.RD + name
    if check:
        old = json.load(open(p))
        diff = max(float(np.max(np.abs(np.array(old[b]) - np.array(law[b])))) for b in ("am", "pm"))
        print("%s: largest difference to the stored file %.1e" % (name, diff))
    else:
        json.dump(law, open(p, "w"))
        print("wrote", name)


def main():
    check = "--check" in sys.argv
    pub = {"am": [list(map(float, R.PUB_AM[:, k])) for k in range(3)], "pm": [list(map(float, R.PUB_PM[:, k])) for k in range(3)]}
    put("law_published.json", pub, check)
    GL = R.FieldGrid.lwpc("NAA")
    for tag in ("AO_20170801", "AO_20170802", "AO_20170803"):
        law, res, ok, morning = law_of(GL, RM.load_series(tag)["NAA"])
        put("law_%s.json" % tag, law, check)
    if os.path.exists(RM.RD + "grid_NAA_PA.npz"):
        g = np.load(RM.RD + "grid_NAA_PA.npz")
        GP = R.FieldGrid(g["hp"], g["beta"], 10 ** (g["amp_db"] / 20.0) * np.exp(1j * np.deg2rad(g["phase_deg"])))
        d = RM.load_series("PA_20170803")["NAA"]
        law, res, ok, morning = law_of(GP, d, chimax=80.0)
        put("law_PA_20170803.json", law, check)
        if not check:
            chi = d["chi_mean"]
            np.savez(RM.RD + "inv_PA_20170803.npz", t=d["t"], chi=chi, ok=ok, morning=morning, res=res, iref=int(d["iref"]),
                     hpub=np.array([R.pub(c, m)[0] for c, m in zip(chi, morning)]), bpub=np.array([R.pub(c, m)[1] for c, m in zip(chi, morning)]))


if __name__ == "__main__":
    main()
