"""Five minute series of every data set, from the arrays written by read_waldo.py.

For each data set (a receiver on a day, for example AO_20170801) this makes the one minute series,
the solar zenith angle along each path, a report on gaps, outages and phase steps, and the five
minute series in full daylight with the settings in out/config_series.json.

Usage:  python3 prepare_days.py            write the files
        python3 prepare_days.py --check    recompute and compare with the stored files, write nothing
"""
import paths  # folders of this repository
import json
import sys

import numpy as np

sys.path.insert(0, paths.CODE)
import rd_multi as RM


def main():
    check = "--check" in sys.argv
    cfg_all = json.load(open(RM.RD + "config_series.json"))
    diag = {}
    for tag, cfg in cfg_all.items():
        if check:
            M = dict(np.load(RM.RD + tag + "_minute.npz"))
            M2 = _minute(tag)
            dm = max(float(np.nanmax(np.abs(M[k] - M2[k]))) for k in M2 if k != "T")
            CH = dict(np.load(RM.RD + tag + "_chi.npz"))
            S = RM.day_series(tag, M2, CH, _cfg(cfg))
            old = RM.load_series(tag)
            ds = 0.0
            for tx in S:
                for q in ("t", "chi_mean", "chi_max", "dA", "dP"):
                    a, b = np.asarray(S[tx][q], float), np.asarray(old[tx][q], float)
                    m = np.isfinite(a) & np.isfinite(b)
                    assert a.shape == b.shape and (np.isfinite(a) == np.isfinite(b)).all()
                    ds = max(ds, float(np.abs(a[m] - b[m]).max()))
                assert (np.asarray(S[tx]["good"]) == np.asarray(old[tx]["good"])).all() and int(S[tx]["iref"]) == int(old[tx]["iref"])
            print("%s: minute series differ by at most %.1e, five minute series by at most %.1e" % (tag, dm, ds))
            continue
        M = RM.minute_series(tag)
        CH = RM.path_zenith(tag)
        diag[tag] = RM.diagnose(tag, M, CH)
        S = RM.day_series(tag, M, CH, _cfg(cfg))
        RM.save_series(tag, S)
        print("%s: wrote the minute series, the zenith angles and the five minute series of %s" % (tag, ", ".join(S)))
    if not check:
        json.dump(diag, open(RM.RD + "diagnose_all.json", "w"), indent=1)


def _cfg(cfg):
    out = {}
    for tx, c in cfg.items():
        d = dict(c)
        for k in ("steps", "bad", "drop"):
            if k in d:
                d[k] = [tuple(x) for x in d[k]]
        out[tx] = d
    return out


def _minute(tag):
    """The one minute series as minute_series makes them, without writing the file."""
    import warnings
    raw = np.load(RM.RD + tag + "_narrowband.npz")
    T = (np.arange(1440) + 0.5) / 60.0
    M = {"T": T}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for t in RM.transmitters(tag):
            for ch in ("000", "001"):
                a = raw["%s_%sA" % (t, ch)].astype(float).reshape(1440, 60)
                p = np.deg2rad(raw["%s_%sB" % (t, ch)].astype(float)).reshape(1440, 60)
                z = np.nanmean(np.exp(1j * p), axis=1)
                M["%s_%s_amp" % (t, ch)] = np.nanmedian(a, axis=1)
                M["%s_%s_phase" % (t, ch)] = np.rad2deg(np.angle(z))
                M["%s_%s_coh" % (t, ch)] = np.abs(z)
                M["%s_%s_nok" % (t, ch)] = np.isfinite(a).sum(axis=1)
    return M


if __name__ == "__main__":
    main()
