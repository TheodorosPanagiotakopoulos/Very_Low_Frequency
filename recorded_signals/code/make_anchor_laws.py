"""Laws of h' and beta against zenith angle for other assumed midday profiles, one set for each day at Arecibo.

The inversion of the NAA record is repeated with the midday profile moved by 1 km in h' or by 0.03 per km in beta.
Usage:  python3 make_anchor_laws.py
Writes  law_<TAG>_ancha.json (h' minus 1 km), _anchb (h' plus 1 km), _anchc (beta minus 0.03), _anchd (beta plus 0.03)
"""
import paths  # folders of this repository
import json
import sys

import numpy as np

sys.path.insert(0, paths.CODE)
import rd_multi as RM
import rd_tools as R

SHIFT = {"ancha": (-1.0, 0.0), "anchb": (1.0, 0.0), "anchc": (0.0, -0.03), "anchd": (0.0, 0.03)}


def main():
    GL = R.FieldGrid.lwpc("NAA")
    hf = np.arange(66.0, 84.0001, 0.05); bf = np.arange(0.21, 0.60001, 0.002)
    for tag in ("AO_20170801", "AO_20170802", "AO_20170803"):
        d = RM.load_series(tag)["NAA"]; t, chi = d["t"], d["chi_mean"]; iref = int(d["iref"]); morning = t < t[iref]
        ok = d["good"].astype(bool)
        base = R.pub(chi[iref], False)
        for name, (dh, db) in SHIFT.items():
            a = (base[0] + dh, base[1] + db)
            res = R.invert(GL, t, d["dA"], d["dP"], ok, iref, a, hf, bf)
            law = {"am": [list(map(float, x)) for x in R.law_from(res, chi, ok & morning)],
                   "pm": [list(map(float, x)) for x in R.law_from(res, chi, ok & ~morning)]}
            json.dump(law, open(RM.RD + "law_%s_%s.json" % (tag, name), "w"))
            c, h, b = [np.array(x) for x in law["pm"]]
            print("%s %s: midday h' %.2f beta %.3f | afternoon h' at 60 deg %.2f km, beta %.3f | values without a solution %d" % (
                tag, name, a[0], a[1], np.interp(60.0, c, h), np.interp(60.0, c, b), int(np.isnan(res[ok, 0]).sum())))


if __name__ == "__main__":
    main()
