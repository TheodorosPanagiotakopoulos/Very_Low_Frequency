"""Tools to compare the mode solver with LWPC version 2.1 (the U.S. Navy Long
Wavelength Propagation Capability, Ferguson 1998; source used here:
github.com/space-physics/LWPC, built with gfortran).

LWPC is run as an external program on a horizontally uniform path (control
string PRESEG): one Wait profile, one ground, and a geomagnetic field that can
be made as weak as wanted.  Its log file is parsed for the mode constants and
for amplitude and phase against distance.  The parsed outputs are stored in
the folder lwpc_reference, so the comparison can be repeated without LWPC.

Our solver is run in three forms of the Earth curvature term:

  "exact"          eps - S^2 (a / (a + z))^2      exact radial equation on a sphere
                                                  (the form used by solver.py)
  "first_order"    eps + 2 z / a - S^2            common flat-Earth form, S^2 = 1 in
                                                  the small term, reference at the ground
  "lwpc_as_coded"  eps + 2 (z - h) / a - S_h^2    the form coded in LWPC (routines MF_TMTRX,
                   S = S_h / sqrt(1 - 2 h / a)    SW_RBARS and SW_WVGD), reference height h = 50 km.
                                                  The curvature term is added to the permittivity
                                                  at all heights, free space included.

All three are linear eigenvalue problems for S^2 on the same grid.

Time convention: ours is exp(-i w t), LWPC uses exp(+i w t).  LWPC values are
converted to our convention when they are read.  To run LWPC, set the
environment variables LWPC_BIN (the program), LWPC_LIB (folder of liblwpc)
and LWPC_RUN (a run folder; ../LWPCv21/lwpcDAT.loc next to it must hold the
path of the LWPC data folder, and ../output must exist).
"""
import json
import os
import re
import subprocess

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.optimize import least_squares

import profiles as P
import solver as SV

# ---------------------------------------------------------------------------
# constants taken from the LWPC source
RE_LWPC = 6369.427                    # km, Earth radius in MF_TMTRX
ALPHA_LWPC = 3.14e-4                  # 1/km, curvature 2/a as stored in LWPM
H_REF = 50.0                          # km, reference height h of LWPM
NU0_LWPC = float(np.exp(25.925))      # s^-1, collision frequency at the ground (PRFL_EXP)
N0_LWPC = float(np.exp(25.925 - 9.4517306)) * 1.0e6   # m^-3, density constant (PRFL_EXP)
ETA0 = 376.730313668                  # ohm
B_WEAK = 1.0e-3                       # gauss, the weak field used in place of zero

LWPC_BIN = os.environ.get("LWPC_BIN", "")
LWPC_LIB = os.environ.get("LWPC_LIB", "")
LWPC_RUN = os.environ.get("LWPC_RUN", "")


# ---------------------------------------------------------------------------
# LWPC
def lwpc_input(tag, f_khz, hp, beta, bfield, azim, dip, sigma, epsr, dmax, dinc, namelist):
    lines = [
        "file-mds    ../output/",
        "file-lwf    ../output/",
        "case-id     %s" % tag,
        "tx          %s" % tag,
        # the name "dummy" keeps LWPC from checking the transmitter against its list
        "tx-data     dummy %.4f 0.0 0.0 1.0 0.0 0.0 0.0" % f_khz,
        "ionosphere  homogeneous exponential %.5f %.4f" % (beta, hp),
        "bearings    90",
        "range-max   %.0f" % (dmax + 500.0),
        "preseg",
        # distance, azimuth, dip, field (gauss), ground code, sigma, eps_r, profile code, beta, h'
        "     0.  %.2f  %.2f  %.6g  10  %.6g  %.6g  1  %.5f  %.4f" % (azim, dip, bfield, sigma, epsr, beta, hp),
        " 40000.",
    ]
    if namelist:
        lines += ["namelist", " &datum %s /" % namelist]
    lines += ["print-swg   2", "lwf-vs-dist %.0f %.0f" % (dmax, dinc), "print-lwf   2", "start", "quit", ""]
    return "\n".join(lines)


def run_lwpc(tag, f_khz, hp, beta, bfield=B_WEAK, azim=90.0, dip=90.0, sigma=4.0, epsr=81.0,
             dmax=4200.0, dinc=10.0, namelist=None, setup=None):
    """Run LWPC for one uniform path and return its results in our conventions.

    bfield is in gauss.  setup can name another copy of LWPC: a dict with the keys
    bin, lib, run and env (extra environment variables).  Returns a dict with
      theta_h   eigenangles at the reference height (degrees, LWPC convention)
      s         S referenced to the ground, our convention (Im S > 0)
      atten     dB per 1000 km,  v_over_c
      exc_db    relative excitation of the vertical electric field, dB (LWPC mode table)
      dist, amp_db (dB above 1 uV/m for 1 kW), phase_deg (LWPC sign)
      heights   the three heights printed by PRFL_HGTS (top, reference, bottom of the integration)
    """
    setup = setup or {}
    lw_bin, lw_lib, lw_run = setup.get("bin", LWPC_BIN), setup.get("lib", LWPC_LIB), setup.get("run", LWPC_RUN)
    if not (lw_bin and lw_run):
        raise RuntimeError("set LWPC_BIN, LWPC_LIB and LWPC_RUN to run LWPC")
    out_dir = os.path.join(os.path.dirname(lw_run.rstrip("/")), "output")
    for ext in (".mds", ".lwf"):
        p = os.path.join(out_dir, tag + ext)
        if os.path.exists(p):
            os.remove(p)                       # LWPC would otherwise reuse an old mode file
    with open(os.path.join(lw_run, tag + ".inp"), "w") as fh:
        fh.write(lwpc_input(tag, f_khz, hp, beta, bfield, azim, dip, sigma, epsr, dmax, dinc, namelist))
    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = lw_lib + ":" + env.get("LD_LIBRARY_PATH", "")
    env.update(setup.get("env", {}))
    r = subprocess.run([lw_bin, tag], cwd=lw_run, env=env, capture_output=True, text=True)
    if r.returncode != 0 or "Normal run complete" not in (r.stdout + r.stderr):
        raise RuntimeError("LWPC failed for %s: %s" % (tag, (r.stdout + r.stderr).strip().splitlines()[:3]))
    with open(os.path.join(lw_run, tag + ".log")) as fh:
        return parse_log(fh.read(), f_khz)


def parse_log(log, f_khz):
    lines = log.splitlines()
    res = {"f_khz": float(f_khz)}
    hts = []
    for i, ln in enumerate(lines):
        if ln.strip().startswith("ht     ne"):
            hts = [float(lines[i + k].split()[0]) for k in (1, 2, 3)]
    res["heights"] = hts
    idx = [i for i, ln in enumerate(lines) if ln.startswith("Output from SW_WVGD")]
    if not idx:
        raise RuntimeError("no mode output in the LWPC log")
    vals = []
    for ln in lines[idx[-1] + 1:]:
        if not ln.strip():
            break
        vals += [float(x) for x in ln.split()]
    th = np.array(vals[0::2]) + 1j * np.array(vals[1::2])
    res["lostm"] = int(lines[idx[-1]].split("=")[-1])
    idx = [i for i, ln in enumerate(lines) if ln.strip().startswith("mode  atten")]
    tab = []
    if idx:
        for ln in lines[idx[-1] + 1:]:
            t = ln.split()
            if len(t) < 5 or not t[0].isdigit():
                break
            tab.append([float(x) for x in t[1:5]])
    tab = np.array(tab) if tab else np.zeros((0, 4))
    res["exc_db"], res["exc_angle"] = tab[:, 2], tab[:, 3]
    res["n_found"] = len(th)
    res["theta_h"] = th[:len(tab)]             # LWPC sums only the modes below its attenuation limit
    idx = [i for i, ln in enumerate(lines) if ln.strip().startswith("dist   amplitude  phase")]
    trip = []
    if idx:
        for ln in lines[idx[-1] + 1:]:
            t = re.findall(r"[-+]?\d+\.\d*(?:[eE][-+]?\d+)?", ln)
            if len(t) < 3 or len(t) % 3 != 0:
                break
            v = [float(x) for x in t]
            trip += [v[k:k + 3] for k in range(0, len(v), 3)]
    trip = np.array(sorted(trip)) if trip else np.zeros((0, 3))
    res["dist"], res["amp_db"], res["phase_deg"] = trip[:, 0], trip[:, 1], trip[:, 2]
    return finish(res)


def finish(res):
    """Derived quantities of an LWPC run (also used when a stored run is loaded)."""
    th = np.asarray(res["theta_h"], complex)
    s_h = np.sin(th * np.pi / 180.0)
    res["s"] = np.conj(s_h / np.sqrt(1.0 - ALPHA_LWPC * H_REF))
    k0 = 2.0958426e-2 * res["f_khz"]
    res["atten"] = 8685.8896 * k0 * res["s"].imag
    res["v_over_c"] = 1.0 / res["s"].real
    return res


def runs_to_json(runs):
    out = {}
    for key, r in runs.items():
        out[key] = {"f_khz": r["f_khz"], "heights": list(r["heights"]), "lostm": int(r["lostm"]), "n_found": int(r["n_found"]),
                    "theta_h_re": np.round(np.real(r["theta_h"]), 4).tolist(), "theta_h_im": np.round(np.imag(r["theta_h"]), 4).tolist(),
                    "exc_db": np.round(r["exc_db"], 3).tolist(), "exc_angle": np.round(r["exc_angle"], 3).tolist(),
                    "dist": np.round(r["dist"], 1).tolist(), "amp_db": np.round(r["amp_db"], 4).tolist(),
                    "phase_deg": np.round(r["phase_deg"], 4).tolist()}
    return out


def runs_from_json(obj):
    runs = {}
    for key, r in obj.items():
        runs[key] = finish({"f_khz": r["f_khz"], "heights": r["heights"], "lostm": r["lostm"], "n_found": r["n_found"],
                            "theta_h": np.array(r["theta_h_re"]) + 1j * np.array(r["theta_h_im"]),
                            "exc_db": np.array(r["exc_db"]), "exc_angle": np.array(r["exc_angle"]),
                            "dist": np.array(r["dist"]), "amp_db": np.array(r["amp_db"]), "phase_deg": np.array(r["phase_deg"])})
    return runs


def lwpc_field(run, idx=None):
    """LWPC field as a complex number in our time convention (microvolts per meter)."""
    sl = slice(None) if idx is None else idx
    return 10 ** (run["amp_db"][sl] / 20.0) * np.exp(1j * np.radians(90.0 - run["phase_deg"][sl]))


# ---------------------------------------------------------------------------
# our solver, three forms of the curvature term
def profile_functions(hp, beta, n0=N0_LWPC, nu0=NU0_LWPC, cut_below=None):
    """Wait profile, by default with the constants of LWPC.  cut_below sets the
    electron density to zero below that height (LWPC does not integrate below
    the height where the conductivity parameter falls under a threshold)."""
    def ne(z):
        z = np.asarray(z, float)
        n = n0 * np.exp(-0.15 * hp) * np.exp((beta - 0.15) * (z - hp))
        if cut_below is not None:
            n = np.where(z < cut_below, 0.0, n)
        return n

    def nu(z):
        return nu0 * np.exp(-0.15 * np.asarray(z, float))
    return ne, nu


def assemble_form(z, eps, f, delta, form, a, h_ref=H_REF):
    """Tridiagonal A and diagonal B of A psi = lambda B psi for one curvature form.
    Returns (off, diag, b, scale): S_ground^2 = lambda * scale."""
    k0 = SV.wavenumber(f)
    dz = z[1] - z[0]
    w = 1.0 / eps
    p = 0.5 * (w[:-1] + w[1:])
    v = np.full(len(z), dz)
    v[0] = v[-1] = 0.5 * dz
    scale = 1.0
    if form == "exact":
        g, bw = np.ones_like(w), w * (a / (a + z)) ** 2
    elif form == "first_order":
        g, bw = 1.0 + (2.0 * z / a) * w, w
    elif form == "lwpc_as_coded":
        # LWPC treats the curvature as a gradient of the permittivity, eps_m = eps + 2 (z - h) / a,
        # at all heights:  d/dz( (1/eps_m) dH/dz ) + k0^2 H = S_h^2 k0^2 (1/eps_m) H.
        # In free space this is the equation behind its modified Hankel functions and its
        # ground condition (the term alpha / (2 k) in SW_RBARS).
        w = 1.0 / (eps + 2.0 * (z - h_ref) / a)
        p = 0.5 * (w[:-1] + w[1:])
        g, bw = np.ones_like(w), w
        scale = 1.0 / (1.0 - 2.0 * h_ref / a)
    else:
        raise ValueError(form)
    diag = (k0**2 * g * v).astype(complex)
    diag[:-1] -= p / dz
    diag[1:] -= p / dz
    diag[0] += 1j * k0 * delta
    diag[-1] += 1j * k0 * np.sqrt(eps[-1] - 1.0 + 0j) / eps[-1]
    return p / dz, diag, k0**2 * v * bw, scale


def our_modes(f, hp, beta, form="exact", dz=0.05, n_modes=24, a=RE_LWPC, n0=N0_LWPC, nu0=NU0_LWPC,
              cut_below=None, cap=300.0, max_atten=None):
    """Ground referenced S_n (Im S > 0) and excitation factors (1/km) over sea water, sorted by Re S."""
    ne, nu = profile_functions(hp, beta, n0, nu0, cut_below)
    z, eps = SV.make_grid(ne, nu, f, dz=dz, cap=cap)
    off, diag, b, scale = assemble_form(z, eps, f, P.ground_impedance(f), form, a)
    bs = np.sqrt(b)
    t = sp.diags([off / (bs[:-1] * bs[1:]), diag / b, off / (bs[:-1] * bs[1:])], [-1, 0, 1], format="csc")
    lam, u = spla.eigs(t, k=n_modes, sigma=0.97 / scale, which="LM", tol=1e-13, ncv=2 * n_modes + 12, maxiter=20000)
    k0 = SV.wavenumber(f)
    # the excitation factor is the residue in S_ground^2 = lambda * scale, hence the factor scale
    exc = scale * k0**2 * (u[0, :] / bs[0]) ** 2 / np.sum(u * u, axis=0)
    s = np.sqrt((lam * scale).astype(complex))
    s = np.where(s.imag < 0, -s, s)
    order = np.argsort(-lam.real)
    s, exc = s[order], exc[order]
    if max_atten is not None:
        keep = SV.attenuation_db_per_mm(s, f) < max_atten
        s, exc = s[keep], exc[keep]
    return s, exc, z[-1]


def field_uv_per_m(d, f, s, exc, power_kw=1.0, a=RE_LWPC):
    """Vertical electric field on the ground in microvolts per meter (rms) for a short
    vertical dipole that would radiate power_kw over a perfectly conducting plane.

    E = (1/4) sqrt(6 P eta0 / k0) [a sin(d/a)]^(-1/2) sum S^(3/2) Lambda exp(i k0 (S - 1) d).
    This follows from the mode sum of a vertical dipole of moment I dl, with
    P = eta0 (k0 I dl)^2 / (3 pi) for rms values.  Lengths are in km here, so the
    result carries a factor 1e-3 to volts per meter."""
    d = np.atleast_1d(np.asarray(d, float))
    k0 = SV.wavenumber(f)
    const = 1.0e-3 * 0.25 * np.sqrt(6.0 * power_kw * 1.0e3 * ETA0 / k0) * 1.0e6
    ph = np.exp(1j * k0 * (s[None, :] - 1.0) * d[:, None])
    return const * ((s**1.5 * exc)[None, :] * ph).sum(axis=1) / np.sqrt(a * np.sin(d / a))


def match_modes(s_ref, s_other, tol=3.0e-3):
    """For each mode of s_ref the index of the nearest mode in s_other (or -1)."""
    out = []
    for s in s_ref:
        j = int(np.argmin(np.abs(s_other - s)))
        out.append(j if abs(s_other[j] - s) < tol else -1)
    return np.array(out)


def unwrap_deg(p):
    return np.degrees(np.unwrap(np.radians(p)))


def difference(e, run, m):
    """Our field e against an LWPC run at the points m: amplitude and phase statistics.
    LWPC uses the time factor exp(+i w t) and its phase carries a fixed 90 degrees, so its
    phase p corresponds to 90 - p degrees in our convention.  ph_rms is the RMS of the phase
    difference in that convention, ph_rms_about_mean leaves out its mean."""
    da = 20 * np.log10(np.abs(e)) - run["amp_db"][m]
    dp = unwrap_deg(np.degrees(np.angle(e))) - (90.0 - unwrap_deg(run["phase_deg"][m]))
    dp = dp - np.round(np.median(dp) / 360) * 360
    return {"amp_mean": float(da.mean()), "amp_rms": float(np.sqrt(np.mean(da**2))), "amp_max": float(np.abs(da).max()),
            "amp_rms_about_mean": float(da.std()),
            "ph_mean": float(dp.mean()), "ph_rms": float(np.sqrt(np.mean(dp**2))), "ph_rms_about_mean": float(dp.std()),
            "ph_max_dev": float(np.abs(dp - dp.mean()).max()),
            "ph_max": float(np.abs(dp).max())}


# ---------------------------------------------------------------------------
# what a difference between two forward models means for the fitted profile
FIT_DIST = np.array([1000.0, 1400.0, 1900.0, 2500.0, 3200.0])
FIT_FREQS = (19.8, 21.4, 24.0)
SIG_A = 0.2                                   # dB
SIG_P = np.log(10.0) / 20.0 * SIG_A           # rad


def model_fields(hp, beta, form, dz=0.1):
    out = []
    for f_khz in FIT_FREQS:
        s, exc, _ = our_modes(f_khz * 1e3, hp, beta, form=form, dz=dz, max_atten=200.0)
        out.append(field_uv_per_m(FIT_DIST, f_khz * 1e3, s, exc))
    return np.concatenate(out)


def fit_residuals(theta, data, form):
    r = np.log(model_fields(theta[0], theta[1], form) / data)
    return np.concatenate([r.real * (20.0 / np.log(10.0)) / SIG_A, r.imag / SIG_P])


def fit(data, start, form):
    """Least squares fit of (h', beta) to the 15 complex data points of the paper
    (5 distances, 3 frequencies), weighted for 0.2 dB of noise.  Returns the
    fitted values and the remaining chi square."""
    sol = least_squares(fit_residuals, x0=np.array(start, float), args=(data, form), x_scale=[1.0, 0.01],
                        diff_step=[1e-5, 1e-4], xtol=1e-10, ftol=1e-12)
    return sol.x, float(np.sum(sol.fun**2))


def density_shift_pct(hp, beta, hp_fit, beta_fit, z):
    """Change of the Wait density at height z (percent) when (h', beta) become the fitted values."""
    dln = (beta_fit - 0.15) * z - beta_fit * hp_fit - ((beta - 0.15) * z - beta * hp)
    return float(100.0 * (np.exp(dln) - 1.0))
