"""Run LWPC 2.1 on a real path: its own map of ground conductivity, its own model
of the geomagnetic field, a given transmitter and a given receiver.

The ionosphere is one of
    ("hom", beta, hprime)          one Wait profile along the whole path
    ("chi", table)                 Wait profile as a function of the signed solar zenith angle,
                                   table = list of (chi_deg, beta, hprime), with lwtime
    ("lwpm", "day")                the default day model of LWPC
    ("lwpm", None)                 the default model of LWPC at the date and time lwtime
LWPC longitudes are positive to the west.  LWPC output is the vertical electric
field at the ground in dB above 1 uV/m and a phase in degrees.

Environment: LWPC_BIN, LWPC_LIB.  The run folder is recorded_signals/lwpc/run.
"""
import paths  # folders of this repository
import os
import re
import subprocess

import numpy as np

BASE = paths.LWPC_WORK
RUN = BASE + "run/"
OUT = BASE + "output/"
NDX = BASE + "ndx/"
LWPC_BIN = os.environ.get("LWPC_BIN", "")
LWPC_LIB = os.environ.get("LWPC_LIB", "")
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def chi_table_lines(table):
    """LWPC picks the row n with chi_n <= chi < chi_(n+1); chi is signed
    (negative from midnight to noon, positive from noon to midnight)."""
    rows = sorted(table)
    assert len(rows) <= 180, "LWPC reads at most 181 lines of a chi table"
    return "\n".join(["%8.3f %7.4f %8.3f" % r for r in rows]) + "\n"


def lwpc_input(tag, f_khz, tlat, tlon_w, rlat, rlon_w, iono, power_kw, lwtime, rmax, dinc, print_swg):
    lines = ["file-mds    ../output/", "file-lwf    ../output/", "file-ndx    ../ndx/",
             "case-id     %s" % tag, "tx          %s" % tag,
             # a name that is not in the transmitter list of LWPC, so that all values come from this line
             "tx-data     tx%s %.4f %.4f %.4f %.3f 0 0 0" % (tag[:6], f_khz, tlat, tlon_w, power_kw)]
    if lwtime is not None:
        y, mo, d, hh, mm = lwtime
        lines.append("lwtime      %s/%02d/%04d %02d:%02d" % (MONTHS[mo - 1], d, y, hh, mm))
    kind = iono[0]
    if kind == "hom":
        lines.append("ionosphere  homogeneous exponential %.5f %.4f" % (iono[1], iono[2]))
    elif kind == "chi":
        with open(NDX + tag + ".ndx", "w") as fh:
            fh.write(chi_table_lines(iono[1]))
        lines.append("ionosphere  chi exponential %s" % tag)
    elif kind == "lwpm":
        if iono[1] == "day":
            lines.append("ionosphere  lwpm day")
        else:
            y, mo, d, hh, mm = lwtime
            lines.append("ionosphere  lwpm %s/%02d/%04d %02d:%02d" % (MONTHS[mo - 1], d, y, hh, mm))
    else:
        raise ValueError(kind)
    lines += ["receivers   %.4f %.4f" % (rlat, rlon_w), "range-max   %.0f" % rmax,
              "print-swg   %d" % print_swg, "lwf-vs-dist %.0f %.0f" % (rmax, dinc), "print-lwf   1",
              "lwflds", "start", "quit", ""]
    return "\n".join(lines)


def run_real(tag, f_khz, tlat, tlon_w, rlat, rlon_w, iono, power_kw=1.0, lwtime=None, rmax=None,
             dinc=100.0, print_swg=1, keep=False):
    """Return a dict with amp_db and phase_deg at the receiver, rho (km), the path
    summary (list of rows) and the number of warnings in the log."""
    for ext in (".mds", ".lwf"):
        p = OUT + tag + ext
        if os.path.exists(p):
            os.remove(p)
    if rmax is None:
        rmax = 20000.0
    with open(RUN + tag + ".inp", "w") as fh:
        fh.write(lwpc_input(tag, f_khz, tlat, tlon_w, rlat, rlon_w, iono, power_kw, lwtime, rmax, dinc, print_swg))
    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = LWPC_LIB + ":" + env.get("LD_LIBRARY_PATH", "")
    r = subprocess.run([LWPC_BIN, tag], cwd=RUN, env=env, capture_output=True, text=True, timeout=600)
    ok = r.returncode == 0 and "Normal run complete" in (r.stdout + r.stderr)
    log_path = RUN + tag + ".log"
    log = open(log_path).read() if os.path.exists(log_path) else ""
    res = {"ok": bool(ok), "tag": tag}
    if ok:
        res.update(parse(log))
    else:
        res["error"] = (r.stdout + r.stderr).strip().splitlines()[-3:]
    if not keep:
        for p in (RUN + tag + ".inp", log_path, OUT + tag + ".mds", OUT + tag + ".lwf", NDX + tag + ".ndx"):
            if os.path.exists(p):
                os.remove(p)
    return res


def parse(log):
    lines = log.splitlines()
    out = {"n_warn": sum(1 for ln in lines if "WARNING" in ln), "n_lost": sum(1 for ln in lines if "LOSTM=" in ln and "LOSTM=0" not in ln)}
    # path summary
    seg = []
    for i, ln in enumerate(lines):
        if ln.strip().startswith("nr    rho    lat"):
            for l2 in lines[i + 1:]:
                t = l2.split()
                if len(t) != 10 or not t[0].isdigit():
                    break
                seg.append([float(x) for x in t[1:]])     # rho lat lon azim dip sigma chi beta h'
            break
    out["segments"] = seg
    # receiver distance
    rrho = None
    for i, ln in enumerate(lines):
        if ln.strip().startswith("nc nrpt bearng"):
            t = lines[i + 1].split()
            out["bearing"], rrho = float(t[2]), float(t[6])
    idx = [i for i, ln in enumerate(lines) if ln.strip().startswith("dist   amplitude  phase")]
    trip = []
    if idx:
        for ln in lines[idx[-1] + 1:]:
            t = re.findall(r"[-+]?\d+\.\d*(?:[eE][-+]?\d+)?", ln)
            if len(t) < 3 or len(t) % 3 != 0:
                break
            v = [float(x) for x in t]
            trip += [v[k:k + 3] for k in range(0, len(v), 3)]
    if not trip or rrho is None:
        out["ok"] = False
        out["error"] = "no field table in the log"
        return out
    trip = np.array(trip)
    # the receiver point is printed last, after the regular grid of distances
    k = int(np.argmin(np.abs(trip[:, 0] - rrho) + 1.0e-3 * (np.arange(len(trip))[::-1])))
    out["rho"], out["amp_db"], out["phase_deg"] = float(trip[k, 0]), float(trip[k, 1]), float(trip[k, 2])
    return out


def _job(args):
    tag, kw = args
    try:
        return run_real(tag, **kw)
    except Exception as e:                                   # one failed run must not stop a grid
        return {"ok": False, "tag": tag, "error": repr(e)}


def run_many(jobs, workers=2):
    """jobs = list of (tag, kwargs of run_real).  Results in the same order."""
    from multiprocessing import Pool
    with Pool(workers) as pool:
        return pool.map(_job, jobs, chunksize=4)
