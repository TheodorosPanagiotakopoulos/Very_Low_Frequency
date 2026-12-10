"""What the missing magnetic field costs on the path NAA to Arecibo, by the test of the paper (comparison with LWPC).

1. LWPC is run once on the real path.  Its path table gives the magnetic azimuth of the direction of
   propagation, the dip angle and the ground conductivity of each segment.
2. The test of the paper is repeated for this direction: LWPC on a uniform path over sea water with a
   field of 0.5 gauss and a dip of 60 degrees against the field nearly off (0.001 gauss), day profile
   h' = 71 km and beta = 0.39 per km, at 19.8, 21.4 and 24.0 kHz.  The number is the rms change of the
   amplitude from 1000 to 3200 km, at the frequency where it is largest.  Azimuth 0 repeats the number of
   the paper, azimuth 180 is the opposite direction, and the last azimuth is the mean of the real path.

Usage:  LWPC_BIN=... LWPC_LIB=... LWPC_RUN=recorded_signals/lwpc/run python3 field_on_path.py
Writes  out/results_field_on_path.json
"""
import paths  # folders of this repository
import json
import os
import sys

import numpy as np

sys.path.insert(0, paths.CODE)
sys.path.insert(0, paths.SYNTH)
import geo as G
import lwpc_compare as LC
import lwpc_real as LR
import rd_multi as RM

RD = paths.OUT
DAY = (71.0, 0.39)                       # the day profile of the comparison with LWPC in the paper
FREQS = (19.8, 21.4, 24.0)
FIELD, DIP = 0.5, 60.0                   # gauss and degrees, as in the paper
D_LO, D_HI = 1000.0, 3200.0


def path_table():
    lat, lon, f = G.TX["NAA"]
    rlat, rlon = RM.RX["AO"]
    r = LR.run_real("fldpath", f, lat, -lon, rlat, -rlon, ("hom", 0.43, 70.7), rmax=3100.0, dinc=3100.0, print_swg=1)
    assert r["ok"], r
    seg = np.array(r["segments"])        # rho lat lon azim dip sigma chi beta h'
    rho_rx = r["rho"]
    edges = np.append(seg[:, 0], 1.0e9)
    length = np.clip(np.minimum(edges[1:], rho_rx) - seg[:, 0], 0.0, None)      # part of each segment before the receiver
    w = length / length.sum()
    sea = float(length[seg[:, 5] >= 1.0].sum())
    return {"rho_receiver_km": rho_rx, "bearing_deg": r["bearing"],
            "segments": [{"from_km": float(s[0]), "lat": float(s[1]), "lon_west": float(s[2]), "magnetic_azimuth_deg": float(s[3]),
                          "dip_deg": float(s[4]), "sigma_S_per_m": float(s[5])} for s, L in zip(seg, length) if L > 0],
            "azimuth_range_deg": [float(seg[length > 0, 3].min()), float(seg[length > 0, 3].max())],
            "dip_range_deg": [float(seg[length > 0, 4].min()), float(seg[length > 0, 4].max())],
            "azimuth_mean_deg": float((w * seg[:, 3]).sum()), "dip_mean_deg": float((w * seg[:, 4]).sum()),
            "km_over_sea": sea, "km_over_land": float(length.sum() - sea)}


def change(az, dip=DIP, field=FIELD, profile=DAY):
    """rms and largest change of the amplitude (dB) and rms change of the phase (deg), 1000 to 3200 km, for each frequency."""
    out = {}
    for f in FREQS:
        ref = LC.run_lwpc("fldw", f, profile[0], profile[1])
        L = LC.run_lwpc("fldr", f, profile[0], profile[1], bfield=field, azim=az, dip=dip)
        m = (ref["dist"] >= D_LO) & (ref["dist"] <= D_HI)
        da = L["amp_db"][m] - ref["amp_db"][m]
        dp = LC.unwrap_deg(L["phase_deg"][m]) - LC.unwrap_deg(ref["phase_deg"][m])
        dp -= np.round(np.median(dp) / 360) * 360
        out["%.1f" % f] = {"amp_rms_db": float(np.sqrt(np.mean(da ** 2))), "amp_max_db": float(np.abs(da).max()), "phase_rms_deg": float(np.sqrt(np.mean(dp ** 2)))}
    worst = max(out.values(), key=lambda v: v["amp_rms_db"])
    return {"by_frequency_khz": out, "amp_rms_db_worst_frequency": worst["amp_rms_db"], "phase_rms_deg_worst_frequency": max(v["phase_rms_deg"] for v in out.values())}


def main():
    P = path_table()
    az_path = float(round(P["azimuth_mean_deg"]))
    R = {"path_NAA_to_Arecibo": P, "settings": {"field_gauss": FIELD, "dip_deg": DIP, "weak_field_gauss": LC.B_WEAK, "day_profile": list(DAY),
                                               "freqs_khz": list(FREQS), "range_km": [D_LO, D_HI], "ground": "sea water, 4 S/m"},
         "change_with_field": {"azimuth_0": change(0.0), "azimuth_180": change(180.0), "azimuth_of_path_%d" % az_path: change(az_path),
                               "azimuth_90": change(90.0), "azimuth_270": change(270.0)},
         "azimuth_of_path_deg": az_path}
    # the same with the mean dip of the real path instead of 60 degrees
    R["change_with_field"]["azimuth_and_dip_of_path"] = change(az_path, dip=float(round(P["dip_mean_deg"])))
    R["dip_of_path_deg"] = float(round(P["dip_mean_deg"]))
    stored = json.load(open(paths.SYNTH + "/results/lwpc_comparison.json"))["real_field"]["day"]
    R["paper_values_day"] = {k: v["amp_rms"] for k, v in stored.items()}
    json.dump(R, open(RD + "results_field_on_path.json", "w"), indent=1)
    print("path table of LWPC, NAA to Arecibo (receiver at %.0f km, bearing %.1f deg):" % (P["rho_receiver_km"], P["bearing_deg"]))
    for s in P["segments"]:
        print("   from %6.0f km: magnetic azimuth %.1f deg, dip %.1f deg, ground %.0e S/m" % (s["from_km"], s["magnetic_azimuth_deg"], s["dip_deg"], s["sigma_S_per_m"]))
    print("   mean azimuth %.1f deg, mean dip %.1f deg, %.0f km over sea and %.0f km over land" % (P["azimuth_mean_deg"], P["dip_mean_deg"], P["km_over_sea"], P["km_over_land"]))
    for k, v in R["change_with_field"].items():
        print("%-26s amplitude change rms %.3f dB at the worst frequency (24.0 kHz: %.3f dB), phase %.2f deg" % (
            k, v["amp_rms_db_worst_frequency"], v["by_frequency_khz"]["24.0"]["amp_rms_db"], v["phase_rms_deg_worst_frequency"]))
    print("paper, day:", {k: round(v, 3) for k, v in R["paper_values_day"].items()})


if __name__ == "__main__":
    main()
