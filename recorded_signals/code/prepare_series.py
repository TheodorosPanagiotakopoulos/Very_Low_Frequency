"""From the one second values of the Arecibo records to the cleaned day series.

Usage:  python3 prepare_series.py [OUT_FOLDER]
Reads   AO_20170803_narrowband.npz (written by read_waldo.py)
Writes  AO_20170803_minute.npz   one minute medians of amplitude, one minute circular means of phase
        chi_paths.npz            solar zenith angle at 61 points of each path, every minute
        day_series.npz           five minute series of NAA, NML and NPM in full daylight,
                                 both antennas combined, change relative to the reference time
"""
import paths  # folders of this repository
import sys

import numpy as np

sys.path.insert(0, paths.CODE)
import geo

RD = paths.OUT
OUT = (sys.argv[1].rstrip("/") + "/") if len(sys.argv) > 1 else RD
Y, MO, D = 2017, 8, 3
GAP = (14.54, 14.64)                 # hours UT, 193 s without data (the recorder restarted)
STEP_AT_GAP = {"NAA": -90.0}         # quadrant step of the MSK phase at the restart (measured -88.1 and -89.0 deg on the two antennas)
WIN = {"NAA": (10.9, 22.2, 16.56), "NML": (14.8, 22.2, 17.18), "NPM": (16.95, 22.2, 19.52)}   # start, end, reference time (hours UT)
TXS = ["NAA", "NML", "NLK", "NPM", "NAU"]


def unwrap_deg(p):
    out = np.full(p.shape, np.nan); ok = np.isfinite(p)
    out[ok] = np.rad2deg(np.unwrap(np.deg2rad(p[ok])))
    return out


def minute_series(raw, key_amp, key_ph):
    a = raw[key_amp].astype(float).reshape(1440, 60); p = np.deg2rad(raw[key_ph].astype(float)).reshape(1440, 60)
    with np.errstate(all="ignore"):
        am = np.nanmedian(a, axis=1)
        z = np.nanmean(np.exp(1j * p), axis=1)
        nok = np.isfinite(a).sum(axis=1)
    return am, np.rad2deg(np.angle(z)), np.abs(z), nok


def main():
    import warnings
    warnings.simplefilter("ignore", RuntimeWarning)
    raw = np.load(RD + "AO_20170803_narrowband.npz")
    T = (np.arange(1440) + 0.5) / 60.0
    M = {"T": T}
    for t in TXS:
        for ch in ("000", "001"):
            s = minute_series(raw, "%s_%sA" % (t, ch), "%s_%sB" % (t, ch))
            for j, q in enumerate(("amp", "phase", "coh", "nok")):
                M["%s_%s_%s" % (t, ch, q)] = s[j]
    np.savez(OUT + "AO_20170803_minute.npz", **M)

    CH = {}
    for k in ("NAA", "NML", "NPM"):
        lat, lon, f = geo.TX[k]
        la, lo, s = geo.gc_points(lat, lon, *geo.AO, 61)
        CH[k] = geo.zenith(la[None, :], lo[None, :], Y, MO, D, T[:, None])
    np.savez(OUT + "chi_paths.npz", T=T, **{k: v.astype(np.float32) for k, v in CH.items()})
    CH = {k: v.astype(np.float32) for k, v in CH.items()}

    def clean(k, t0, t1, tref):
        z0 = M[k + "_000_amp"] * np.exp(1j * np.deg2rad(M[k + "_000_phase"]))
        z1 = M[k + "_001_amp"] * np.exp(1j * np.deg2rad(M[k + "_001_phase"]))
        w = (T >= t0) & (T <= t1) & np.isfinite(z0) & np.isfinite(z1)
        r = np.nanmedian((z1 / z0)[w].real) + 1j * np.nanmedian((z1 / z0)[w].imag)
        z = (z0 + np.conj(r) * z1) / (1 + abs(r) ** 2)            # both antennas with one fixed complex weight
        out = {}
        for name, zz in (("both", z), ("ns", z0), ("ew", z1)):
            amp = 20 * np.log10(np.abs(zz)); ph = unwrap_deg(np.rad2deg(np.angle(zz)))
            if k in STEP_AT_GAP:
                ph = ph - np.where(T > GAP[1], STEP_AT_GAP[k], 0.0)
                ph = unwrap_deg(((ph + 180) % 360) - 180)
            out[name] = (amp, ph)
        idx = np.where((T >= t0) & (T <= t1))[0]
        nb = len(idx) // 5
        idx = idx[: nb * 5].reshape(nb, 5)
        t5 = T[idx].mean(axis=1)
        chi = CH[k]
        res = {"t": t5, "chi_mean": chi[idx].mean(axis=(1, 2)), "chi_tx": chi[idx][:, :, 0].mean(axis=1), "chi_rx": chi[idx][:, :, -1].mean(axis=1), "ratio": r}
        for name in out:
            amp, ph = out[name]
            res["amp_" + name] = np.nanmedian(amp[idx], axis=1); res["ph_" + name] = np.nanmedian(ph[idx], axis=1)
            res["amp_sd_" + name] = np.nanstd(amp[idx], axis=1); res["ph_sd_" + name] = np.nanstd(ph[idx], axis=1)
        iref = int(np.argmin(np.abs(t5 - tref)))
        for name in out:
            res["dA_" + name] = res["amp_" + name] - res["amp_" + name][iref]
            res["dP_" + name] = res["ph_" + name] - res["ph_" + name][iref]
        res["iref"] = iref
        return res

    DAT = {k: clean(k, *WIN[k]) for k in WIN}
    np.savez(OUT + "day_series.npz", **{"%s__%s" % (k, q): np.asarray(v) for k in DAT for q, v in DAT[k].items()})
    for k in WIN:
        d = DAT[k]
        keep = ~((d["t"] > 14.47) & (d["t"] < 14.71))          # the bins that touch the data gap are not used later
        print("%s: %d five minute values, reference %.2f UT, largest change %.2f dB and %.1f deg" % (
            k, len(d["t"]), d["t"][d["iref"]], np.nanmin(d["dA_both"][keep]), np.nanmin(d["dP_both"][keep])))


if __name__ == "__main__":
    main()
