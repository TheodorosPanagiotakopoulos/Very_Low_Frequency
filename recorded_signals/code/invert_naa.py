"""Invert the NAA record at Arecibo for h' and beta through the day (one profile along
the path, LWPC grid as forward model, midday fixed) and store the law of h' and beta
against the path mean solar zenith angle, for the morning and for the afternoon.

Usage:  python3 invert_naa.py [OUT_FOLDER]
Writes  law_retrieved_NAA.json            midday anchor at the published value
        law_anchor_*.json                 the same for four other midday anchors
        law_published_T2014_fig7.json     the published values used as reference
"""
import paths  # folders of this repository
import json
import sys

import numpy as np

sys.path.insert(0, paths.CODE)
import rd_tools as R

OUT = (sys.argv[1].rstrip("/") + "/") if len(sys.argv) > 1 else R.RD


def main():
    d = R.series("NAA")
    t, chi = d["t"], d["chi_mean"]; iref = int(d["iref"]); morning = t < t[iref]
    dA, dP = d["dA_both"], d["dP_both"]
    ok = ~((t > R.GAP[0]) & (t < R.GAP[1])) & np.isfinite(dA) & np.isfinite(dP)
    G = R.FieldGrid.lwpc("NAA")
    hf = np.arange(66.0, 84.0001, 0.05); bf = np.arange(0.21, 0.60001, 0.002)
    anchor = R.pub(chi[iref], False)
    anchors = {"retrieved_NAA": anchor, "anchor_h_minus1": (69.67, 0.429), "anchor_h_plus1": (71.67, 0.429),
               "anchor_b_minus03": (70.67, 0.399), "anchor_b_plus03": (70.67, 0.459)}
    for name, a in anchors.items():
        res = R.invert(G, t, dA, dP, ok, iref, a, hf, bf)
        law = {"am": [list(map(float, x)) for x in R.law_from(res, chi, ok & morning)],
               "pm": [list(map(float, x)) for x in R.law_from(res, chi, ok & ~morning)]}
        json.dump(law, open(OUT + "law_%s.json" % name, "w"))
        print("%-18s anchor h' %.2f beta %.3f | h' at 60 deg: morning %.2f, afternoon %.2f" % (
            name, a[0], a[1], np.interp(60, law["am"][0], law["am"][1]), np.interp(60, law["pm"][0], law["pm"][1])))
    json.dump({"pm": R.PUB_PM.tolist(), "am": R.PUB_AM.tolist()}, open(OUT + "law_published_T2014_fig7.json", "w"))


if __name__ == "__main__":
    main()
