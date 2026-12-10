"""The first test on recorded signals, extended to more days and to a second receiver.

A data set is one receiver on one day, named by a tag such as AO_20170801
(station code of the WALDO file names, then the date).  Everything here works on
the change of amplitude and phase since a reference time near midday, because
the public files are not calibrated.

Steps for one data set
    minute_series(tag)          one minute medians (amplitude) and circular means (phase)
    path_zenith(tag)            solar zenith angle at 61 points of each path, every minute
    diagnose(tag)               gaps, phase steps, outages, agreement of the two antennas
    day_series(tag, cfg)        five minute series in full daylight, both antennas combined
"""
import paths  # folders of this repository
import json

import numpy as np

import geo

RD = paths.OUT
RX = {"AO": (18.3485, -66.7502), "PA": (35.1996, -82.8718)}       # from the file headers
RX_NAME = {"AO": "Arecibo", "PA": "PARI"}


def tag_info(tag):
    st, d = tag.split("_")
    return st, (int(d[:4]), int(d[4:6]), int(d[6:8]))


def transmitters(tag):
    """Transmitters with all four files (amplitude and phase of both antennas)."""
    meta = json.load(open(RD + tag + "_meta.json"))
    names = sorted({k.split("_")[0] for k in meta})
    return [t for t in names if all(("%s_%s" % (t, e)) in meta for e in ("000A", "000B", "001A", "001B"))]


def unwrap_deg(p):
    out = np.full(p.shape, np.nan); ok = np.isfinite(p)
    out[ok] = np.rad2deg(np.unwrap(np.deg2rad(p[ok])))
    return out


def minute_series(tag):
    """Write <tag>_minute.npz and return it as a dict."""
    import warnings
    raw = np.load(RD + tag + "_narrowband.npz")
    T = (np.arange(1440) + 0.5) / 60.0
    M = {"T": T}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for t in transmitters(tag):
            for ch in ("000", "001"):
                a = raw["%s_%sA" % (t, ch)].astype(float).reshape(1440, 60)
                p = np.deg2rad(raw["%s_%sB" % (t, ch)].astype(float)).reshape(1440, 60)
                z = np.nanmean(np.exp(1j * p), axis=1)
                M["%s_%s_amp" % (t, ch)] = np.nanmedian(a, axis=1)
                M["%s_%s_phase" % (t, ch)] = np.rad2deg(np.angle(z))
                M["%s_%s_coh" % (t, ch)] = np.abs(z)
                M["%s_%s_nok" % (t, ch)] = np.isfinite(a).sum(axis=1)
    np.savez(RD + tag + "_minute.npz", **M)
    return M


def path_zenith(tag, txs=None):
    """Solar zenith angle along each path (61 points from transmitter to receiver), every minute."""
    st, (y, mo, d) = tag_info(tag)
    T = (np.arange(1440) + 0.5) / 60.0
    out = {"T": T}
    for k in (txs or [t for t in transmitters(tag) if t in geo.TX and t != "NAU"]):
        lat, lon, f = geo.TX[k]
        la, lo, s = geo.gc_points(lat, lon, *RX[st], 61)
        out[k] = geo.zenith(la[None, :], lo[None, :], y, mo, d, T[:, None]).astype(np.float32)
    np.savez(RD + tag + "_chi.npz", **out)
    return out


def diagnose(tag, M, CH, chimax=80.0):
    """Print what the day windows hold: missing minutes, sudden phase steps, outages and the
    agreement of the two antennas.  Returns a dict of findings for each transmitter."""
    T = M["T"]; res = {}
    for k in [t for t in transmitters(tag) if t in CH]:
        day = np.where(CH[k].max(axis=1) < chimax)[0]
        t0, t1 = T[day[0]], T[day[-1]]
        z0 = M[k + "_000_amp"] * np.exp(1j * np.deg2rad(M[k + "_000_phase"]))
        z1 = M[k + "_001_amp"] * np.exp(1j * np.deg2rad(M[k + "_001_phase"]))
        w = (T >= t0) & (T <= t1)
        strong = "000" if np.nanmedian(np.abs(z0[w])) >= np.nanmedian(np.abs(z1[w])) else "001"
        zs = z0 if strong == "000" else z1
        a = 20 * np.log10(np.abs(zs)); coh = M["%s_%s_coh" % (k, strong)]
        med = np.nanmedian(a[w])
        low = w & ((a < med - 8.0) | (coh < 0.9) | ~np.isfinite(a))
        # sudden phase steps between neighbouring valid minutes, on the stronger antenna
        idx = np.where(w & np.isfinite(zs) & ~low)[0]
        ph = unwrap_deg(np.rad2deg(np.angle(zs)))
        steps = []
        for i0, i1 in zip(idx[:-1], idx[1:]):
            dph = (ph[i1] - ph[i0] + 180.0) % 360.0 - 180.0
            if abs(dph) > 30.0:
                steps.append((float(T[i1]), float(dph), int(i1 - i0)))
        r = (z1 / z0)[w & ~low]
        r = r[np.isfinite(r)]
        res[k] = {"window": (float(t0), float(t1)), "strong": strong, "n_low": int(low.sum()),
                  "low_times": [float(x) for x in T[low]][:400], "steps": steps,
                  "ratio_db_std": float(np.std(20 * np.log10(np.abs(r)))) if r.size else np.nan,
                  "ratio_ang_std": float(np.std(np.rad2deg(np.angle(r * np.exp(-1j * np.angle(r.mean())))))) if r.size else np.nan,
                  "ratio_abs": float(np.median(np.abs(r))) if r.size else np.nan,
                  "amp_median_db": float(med)}
        lt = T[low]
        runs = []
        if lt.size:
            start = prev = lt[0]
            for x in lt[1:]:
                if x - prev > 1.5 / 60.0:
                    runs.append((start, prev)); start = x
                prev = x
            runs.append((start, prev))
        res[k]["low_runs"] = [(float(a_), float(b_)) for a_, b_ in runs]
        print("%s %s: day window %.2f to %.2f UT | stronger antenna %s | weak or missing minutes %d %s | phase steps %s | antennas: ratio %.2f, std %.2f dB and %.1f deg" % (
            tag, k, t0, t1, "N/S" if strong == "000" else "E/W", low.sum(), ["%.2f to %.2f" % x for x in runs][:6],
            ["%.2f UT %+.0f deg" % (s[0], s[1]) for s in steps][:8], res[k]["ratio_abs"], res[k]["ratio_db_std"], res[k]["ratio_ang_std"]))
    return res


def day_series(tag, M, CH, cfg):
    """Five minute series of each transmitter in its day window.

    cfg[tx] = dict(t0, t1, tref, steps=[(time, degrees to remove after that time)],
                   bad=[(t_a, t_b), ...]    minutes left out before the five minute medians,
                   drop=[(t_a, t_b), ...])  five minute values left out afterwards
    Both antennas are combined with one fixed complex weight (their ratio is constant through the day).
    Returns {tx: dict} with t, chi_mean, chi_max, dA, dP (change since the reference), iref, good."""
    T = M["T"]; out = {}
    for k, c in cfg.items():
        z0 = M[k + "_000_amp"] * np.exp(1j * np.deg2rad(M[k + "_000_phase"]))
        z1 = M[k + "_001_amp"] * np.exp(1j * np.deg2rad(M[k + "_001_phase"]))
        bad = np.zeros(T.size, bool)
        for a_, b_ in c.get("bad", []):
            bad |= (T >= a_) & (T <= b_)
        w = (T >= c["t0"]) & (T <= c["t1"]) & np.isfinite(z0) & np.isfinite(z1) & ~bad
        with np.errstate(all="ignore"):
            r = np.nanmedian((z1 / z0)[w].real) + 1j * np.nanmedian((z1 / z0)[w].imag)
        z = (z0 + np.conj(r) * z1) / (1 + abs(r) ** 2)
        z = np.where(bad, np.nan, z)
        amp = 20 * np.log10(np.abs(z)); ph = unwrap_deg(np.rad2deg(np.angle(z)))
        for ts, deg in c.get("steps", []):
            ph = ph - np.where(T > ts, deg, 0.0)
        ph = unwrap_deg(((ph + 180) % 360) - 180)
        idx = np.where((T >= c["t0"]) & (T <= c["t1"]))[0]
        nb = len(idx) // 5
        idx = idx[: nb * 5].reshape(nb, 5)
        t5 = T[idx].mean(axis=1)
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            a5 = np.nanmedian(amp[idx], axis=1); p5 = np.nanmedian(ph[idx], axis=1)
            nval = np.isfinite(amp[idx]).sum(axis=1)
        chi = CH[k]
        iref = int(np.argmin(np.abs(t5 - c["tref"])))
        good = np.isfinite(a5) & np.isfinite(p5) & (nval >= 3)
        for a_, b_ in c.get("drop", []):                  # for example the bins around a phase step
            good &= ~((t5 > a_) & (t5 < b_))
        out[k] = {"t": t5, "chi_mean": chi[idx].mean(axis=(1, 2)), "chi_max": chi[idx].max(axis=(1, 2)),
                  "chi_tx": chi[idx][:, :, 0].mean(axis=1), "chi_rx": chi[idx][:, :, -1].mean(axis=1),
                  "dA": a5 - a5[iref], "dP": p5 - p5[iref], "iref": iref, "good": good, "ratio": r}
    return out


def save_series(tag, S):
    np.savez(RD + tag + "_day_series.npz", **{"%s__%s" % (k, q): np.asarray(v) for k in S for q, v in S[k].items()})


def load_series(tag):
    Z = np.load(RD + tag + "_day_series.npz", allow_pickle=True)
    out = {}
    for q in Z.files:
        k, name = q.split("__")
        out.setdefault(k, {})[name] = Z[q]
    return out


# ------------------------------------------------------------------ laws, LWPC runs and scores
def load_law(path):
    """A law is {"am": [chi list, h' list, beta list], "pm": [...]}.  The published table is stored
    as rows of (chi, h', beta) and is turned into the same form."""
    raw = json.load(open(path))
    out = {}
    for br in ("am", "pm"):
        a = np.array(raw[br], dtype=float)
        if a.shape[0] != 3 or a.shape[1] == 3 and a[0, 0] == 0.0 and a[1, 0] > 1.0:
            a = a.T                                   # rows of (chi, h', beta)
        out[br] = (a[0], a[1], a[2])
    return out


def chi_table(law, mode, t_ut, noon):
    """Rows (chi, beta, h') for LWPC, from -100 to 100 deg in steps of 1.25 deg (LWPC reads at most 181 lines).
    mode "sign": LWPC gives the zenith angle a sign (negative before local noon), one table holds both branches.
    mode "time": the path runs north to south, all points share one local time, the branch follows t_ut."""
    import run_chi as RC
    f = {br: RC.branch_fun(law[br]) for br in ("am", "pm")}
    rows = []
    edges = [-180.0] + list(np.arange(-100.0, 100.0 + 1e-9, 1.25))
    for k, c in enumerate(edges):
        cc = (c + 0.625) if k > 0 else -140.0
        if mode == "time":
            br = "am" if t_ut < noon else "pm"
        else:
            br = "am" if cc < 0 else "pm"
        h, b = f[br](cc)
        rows.append((float(c), b, h))
    return rows


def lwpc_jobs(tag, tx, law, mode, name, times, noon=16.56):
    import geo as G
    st, (y, mo, d) = tag_info(tag)
    lat, lon, f = G.TX[tx]
    rlat, rlon = RX[st]
    dist, _ = G.gc_distance_bearing(lat, lon, rlat, rlon)
    rmax = float(np.ceil((dist + 150.0) / 100.0) * 100.0)
    jobs = []
    for i, tt in enumerate(times):
        hh, mm = int(tt), int(round((tt - int(tt)) * 60.0))
        if mm == 60:
            hh, mm = hh + 1, 0
        iono = ("lwpm", None) if law is None else ("chi", chi_table(law, mode, tt, noon))
        jobs.append(("e%s%s%s%03d" % (st.lower(), tag[-2:], name, i),
                     dict(f_khz=f, tlat=lat, tlon_w=-lon, rlat=rlat, rlon_w=-rlon, iono=iono, power_kw=1.0,
                          lwtime=(y, mo, d, hh, mm), rmax=rmax, dinc=rmax, print_swg=0)))
    return jobs


def model_change(amp_db, phase_deg, iref):
    E = 10 ** (np.asarray(amp_db) / 20.0) * np.exp(1j * np.deg2rad(phase_deg))
    R = E / E[iref]
    mP = np.rad2deg(np.unwrap(np.angle(R)))
    return 20 * np.log10(np.abs(R)), mP - mP[iref]


def wrap(x):
    return (np.asarray(x) + 180.0) % 360.0 - 180.0


def score(d, mA, mP, chimax=78.0, sig=(0.2, 1.3)):
    """rms of the prediction error in amplitude and phase, the same for a model without change,
    and the share of five minute values where the prediction is closer than that model."""
    g = d["good"] & (d["chi_max"] <= chimax) & np.isfinite(mA) & np.isfinite(mP)
    ra = mA[g] - d["dA"][g]; rp = wrap(mP[g] - d["dP"][g])
    g2 = g.copy(); g2[int(d["iref"])] = False
    e1 = np.hypot((mA - d["dA"])[g2] / sig[0], wrap(mP - d["dP"])[g2] / sig[1])
    e0 = np.hypot(d["dA"][g2] / sig[0], d["dP"][g2] / sig[1])
    big = e0 > 2.0
    return {"n": int(g.sum()), "amp_rms": float(np.sqrt(np.mean(ra ** 2))), "phase_rms": float(np.sqrt(np.mean(rp ** 2))),
            "amp_rms_default": float(np.sqrt(np.mean(d["dA"][g] ** 2))), "phase_rms_default": float(np.sqrt(np.mean(d["dP"][g] ** 2))),
            "share_closer": float(np.mean(e1 < e0)) if g2.sum() else float("nan"),
            "share_closer_big": float(np.mean(e1[big] < e0[big])) if big.sum() else float("nan"), "n_big": int(big.sum()),
            "t_first": float(d["t"][g][0]), "t_last": float(d["t"][g][-1])}
