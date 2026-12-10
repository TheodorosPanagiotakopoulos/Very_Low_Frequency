"""The NAA records at Arecibo inverted with the neural surrogate of the paper in place of LWPC.

The surrogate knows a uniform path over sea water without the magnetic field of the Earth.
The path from NAA to Arecibo runs almost due south over the sea, so it is the one path of
this test where that model can be tried.  The inversion is the same as with LWPC: change of
amplitude and phase since midday, midday profile fixed at the published value, grid posterior,
solution followed outward from midday.

Checks made here
    surrogate against the LWPC inversion (h', beta, density at 65 km) on each day
    surrogate against the published values
    surrogate against the mode solver of the paper at every answer (the one run check of the paper)
    the same inversion for two other path lengths (LWPC's own value and the value on the ellipsoid)

Usage:  python3 surrogate_naa.py
Writes  out/results_surrogate_naa.json and out/inv_surrogate_naa.npz
"""
import paths  # folders of this repository
import json
import sys
import time

sys.path.insert(0, paths.SYNTH)
sys.path.insert(0, paths.CODE)
import parallel  # one linear algebra thread per process, before numpy
import numpy as np

import geo
import profiles as PR
import rd_multi as RM
import rd_tools as R
import solver as SV
from surrogate import Surrogate

F_HZ = 24.0e3
DAYS = ["AO_20170801", "AO_20170802", "AO_20170803"]
HF = np.arange(66.0, 84.0001, 0.05)
BF = np.arange(0.25, 0.60001, 0.002)          # the surrogate was trained for beta from 0.25 to 0.70


def vincenty_km(lat1, lon1, lat2, lon2):
    """Distance on the WGS84 ellipsoid (Vincenty's inverse formula)."""
    a, f = 6378.137, 1.0 / 298.257223563
    b = (1 - f) * a
    U1, U2 = np.arctan((1 - f) * np.tan(np.radians(lat1))), np.arctan((1 - f) * np.tan(np.radians(lat2)))
    L = np.radians(lon2 - lon1); lam = L
    for _ in range(200):
        sl, cl = np.sin(lam), np.cos(lam)
        ss = np.hypot(np.cos(U2) * sl, np.cos(U1) * np.sin(U2) - np.sin(U1) * np.cos(U2) * cl)
        cs = np.sin(U1) * np.sin(U2) + np.cos(U1) * np.cos(U2) * cl
        sig = np.arctan2(ss, cs)
        sa = np.cos(U1) * np.cos(U2) * sl / ss
        c2a = 1 - sa ** 2
        c2m = cs - 2 * np.sin(U1) * np.sin(U2) / c2a
        C = f / 16 * c2a * (4 + f * (4 - 3 * c2a))
        new = L + (1 - C) * f * sa * (sig + C * ss * (c2m + C * cs * (-1 + 2 * c2m ** 2)))
        if abs(new - lam) < 1e-13:
            lam = new
            break
        lam = new
    u2 = c2a * (a ** 2 - b ** 2) / b ** 2
    A = 1 + u2 / 16384 * (4096 + u2 * (-768 + u2 * (320 - 175 * u2)))
    B = u2 / 1024 * (256 + u2 * (-128 + u2 * (74 - 47 * u2)))
    ds = B * ss * (c2m + B / 4 * (cs * (-1 + 2 * c2m ** 2) - B / 6 * c2m * (-3 + 4 * ss ** 2) * (-3 + 4 * c2m ** 2)))
    return float(b * A * (sig - ds))


def surrogate_grid(sur, d_km):
    """Field of the surrogate on the fine grid, in the phase convention of LWPC (complex conjugate of ours)."""
    hh, bb = np.meshgrid(HF, BF, indexing="ij")
    th = np.column_stack([hh.ravel(), bb.ravel(), np.full(hh.size, F_HZ)])
    e = sur.field_np(th, np.array([d_km]))[:, 0]
    return R.FieldGrid(HF, BF, np.conj(e).reshape(hh.shape))


def solver_field(h, b, d_km, dz=0.1):
    e = SV.forward(lambda z: PR.wait_density(z, h, b), PR.collision_frequency, F_HZ, [d_km], dz=dz)[0]
    return np.conj(e)


def ln_n(z, h, b):
    return -0.15 * h + (b - 0.15) * (z - h)


def main():
    t00 = time.time()
    sur = Surrogate.load(paths.SYNTH + "/results/surrogate_feat128.pt")
    lat, lon, _ = geo.TX["NAA"]
    d_sphere = float(geo.gc_distance_bearing(lat, lon, *RM.RX["AO"])[0])
    bearing = float(geo.gc_distance_bearing(lat, lon, *RM.RX["AO"])[1])
    d_ell = vincenty_km(lat, lon, *RM.RX["AO"])
    d_lwpc = 2922.0                                   # the path length printed by LWPC for this path
    out = {"distance_km": {"sphere_6371": d_sphere, "wgs84_ellipsoid": d_ell, "lwpc": d_lwpc}, "bearing_from_naa_deg": bearing,
           "grid": {"hp": [float(HF[0]), float(HF[-1]), 0.05], "beta": [float(BF[0]), float(BF[-1]), 0.002], "points": int(HF.size * BF.size)}}
    t0 = time.time()
    G = {name: surrogate_grid(sur, d) for name, d in (("sphere", d_sphere), ("ellipsoid", d_ell), ("lwpc", d_lwpc))}
    out["seconds_for_three_surrogate_grids"] = time.time() - t0
    Z = np.load(RM.RD + "inv_days_final.npz")
    keep = {}
    days = {}
    for tag in DAYS:
        d = RM.load_series(tag)["NAA"]
        t, chi = d["t"], d["chi_mean"]; iref = int(d["iref"]); morning = t < t[iref]
        ok = d["good"].astype(bool)
        anchor = R.pub(chi[iref], False)
        res = R.invert(G["sphere"], t, d["dA"], d["dP"], ok, iref, anchor, HF, BF)
        lw = Z[tag + "__res"]; own = Z[tag + "__own"]
        sel = Z[tag + "__sel"].astype(bool) & np.isfinite(res[:, 0])
        hpub, bpub = Z[tag + "__hpub"], Z[tag + "__bpub"]
        dh, db = res[sel, 0] - lw[sel, 0], res[sel, 1] - lw[sel, 1]
        rr = np.exp(ln_n(65.0, res[sel, 0], res[sel, 1]) - ln_n(65.0, lw[sel, 0], lw[sel, 1])) - 1.0
        dhp, dbp = res[sel, 0] - hpub[sel], res[sel, 1] - bpub[sel]
        so = sel & np.isfinite(own[:, 0])
        # how close the answers come to the lower edge of the training range of beta
        edge = int((res[sel, 1] <= BF[0] + 1e-9).sum()); edge5 = int((res[sel, 4] <= BF[0] + 1e-9).sum())
        # the mode solver of the paper at every answer: change since midday, surrogate against solver
        e0_sol = solver_field(anchor[0], anchor[1], d_sphere)
        e0_sur = G["sphere"].at(*anchor)
        da, dp = [], []
        for i in np.where(sel)[0]:
            r_sol = solver_field(res[i, 0], res[i, 1], d_sphere) / e0_sol
            r_sur = G["sphere"].at(res[i, 0], res[i, 1]) / e0_sur
            q = r_sur / r_sol
            da.append(20 * np.log10(abs(q))); dp.append(np.degrees(np.angle(q)))
        da, dp = np.abs(np.array(da)), np.abs(np.array(dp))
        e = {"n": int(sel.sum()), "anchor": [float(anchor[0]), float(anchor[1])],
             "against_lwpc": {"hp_rms_km": R.rms(dh), "hp_mean_km": float(dh.mean()), "hp_worst_km": float(np.abs(dh).max()),
                              "beta_rms": R.rms(db), "beta_worst": float(np.abs(db).max()),
                              "density_65_median_abs_pct": float(100 * np.median(np.abs(rr))), "density_65_worst_pct": float(100 * np.abs(rr).max())},
             "against_published": {"hp_rms_km": R.rms(dhp), "hp_mean_km": float(dhp.mean()), "hp_worst_km": float(np.abs(dhp).max()),
                                   "beta_rms": R.rms(dbp)},
             "against_solver_grid_inversion": {"n": int(so.sum()), "hp_rms_km": R.rms(res[so, 0] - own[so, 0]), "hp_worst_km": float(np.abs(res[so, 0] - own[so, 0]).max()),
                                               "beta_rms": R.rms(res[so, 1] - own[so, 1])},
             "half_width_hp_km": float(np.nanmedian((res[sel, 3] - res[sel, 2]) / 2)), "half_width_beta": float(np.nanmedian((res[sel, 5] - res[sel, 4]) / 2)),
             "answers_at_lower_beta_edge": edge, "bands_touching_lower_beta_edge": edge5,
             "beta_min": float(res[sel, 1].min()), "beta_max": float(res[sel, 1].max()), "hp_min": float(res[sel, 0].min()), "hp_max": float(res[sel, 0].max()),
             "chi2_max": float(np.nanmax(res[sel, 6])),
             "surrogate_against_solver_at_answers": {"amp_db_median": float(np.median(da)), "amp_db_max": float(da.max()),
                                                     "phase_deg_median": float(np.median(dp)), "phase_deg_max": float(dp.max())}}
        # other path lengths
        for name in ("ellipsoid", "lwpc"):
            r2 = R.invert(G[name], t, d["dA"], d["dP"], ok, iref, anchor, HF, BF)
            s2 = sel & np.isfinite(r2[:, 0])
            e["path_length_" + name] = {"hp_rms_change_km": R.rms(r2[s2, 0] - res[s2, 0]), "hp_worst_change_km": float(np.abs(r2[s2, 0] - res[s2, 0]).max()),
                                        "beta_rms_change": R.rms(r2[s2, 1] - res[s2, 1])}
        days[tag] = e
        keep[tag + "__res"] = res; keep[tag + "__sel"] = sel
    out["days"] = days
    allv = list(days.values())
    out["all_days"] = {"n": int(sum(v["n"] for v in allv)),
                       "hp_rms_against_lwpc_range_km": [min(v["against_lwpc"]["hp_rms_km"] for v in allv), max(v["against_lwpc"]["hp_rms_km"] for v in allv)],
                       "hp_worst_against_lwpc_km": max(v["against_lwpc"]["hp_worst_km"] for v in allv),
                       "beta_rms_against_lwpc_range": [min(v["against_lwpc"]["beta_rms"] for v in allv), max(v["against_lwpc"]["beta_rms"] for v in allv)],
                       "density_65_median_range_pct": [min(v["against_lwpc"]["density_65_median_abs_pct"] for v in allv), max(v["against_lwpc"]["density_65_median_abs_pct"] for v in allv)],
                       "density_65_worst_pct": max(v["against_lwpc"]["density_65_worst_pct"] for v in allv),
                       "hp_rms_against_published_km": [v["against_published"]["hp_rms_km"] for v in allv],
                       "solver_check_amp_db_max": max(v["surrogate_against_solver_at_answers"]["amp_db_max"] for v in allv),
                       "solver_check_phase_deg_max": max(v["surrogate_against_solver_at_answers"]["phase_deg_max"] for v in allv),
                       "solver_check_amp_db_median": float(np.median([v["surrogate_against_solver_at_answers"]["amp_db_median"] for v in allv])),
                       "solver_check_phase_deg_median": float(np.median([v["surrogate_against_solver_at_answers"]["phase_deg_median"] for v in allv])),
                       "path_length_worst_change_km": max(max(v["path_length_ellipsoid"]["hp_worst_change_km"], v["path_length_lwpc"]["hp_worst_change_km"]) for v in allv),
                       "path_length_rms_change_km": max(max(v["path_length_ellipsoid"]["hp_rms_change_km"], v["path_length_lwpc"]["hp_rms_change_km"]) for v in allv)}
    out["seconds_total"] = time.time() - t00
    R.dump(out, "results_surrogate_naa.json")
    np.savez(RM.RD + "inv_surrogate_naa.npz", **keep)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
