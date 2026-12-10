"""Checks of the wave solver.  Writes results/solver_checks.json.

1. Exact ideal waveguide (two wall types): eigenvalues and excitation factors.
1b. Exact ideal waveguide between two spheres (Bessel functions): the
    Earth curvature term.
2. Grid refinement for day, night and flare profiles.
3. Sensitivity to the top of the grid.
4. Independent check of the mode sum by wavenumber integration.
5. Physical sanity: a lossier ground must raise the attenuation.
"""
import parallel  # one linear algebra thread per process; keep this before numpy
import json
import os
import numpy as np
from scipy.optimize import brentq
from scipy.special import jv, yv, jvp, yvp

from profiles import wait_density, collision_frequency, ground_impedance, A_EARTH
from solver import (wavenumber, make_grid, solve_modes, select_modes, field,
                    attenuation_db_per_mm, amp_db, phase_deg,
                    green_wavenumber, green_modes)

CASES = {"day": (71.0, 0.39), "night": (85.0, 0.63), "flare": (62.0, 0.50)}
FREQS = (19.8e3, 24.0e3)
DIST = np.array([600.0, 1100.0, 1700.0, 2400.0, 3200.0])
out = {}

# ---------------------------------------------------------------- 1
f = 20e3
k0 = wavenumber(f)
H = 70.0
rows = []
for dz in (0.4, 0.2, 0.1, 0.05):
    z = np.linspace(0, H, int(round(H / dz)) + 1)
    eps = np.ones_like(z, complex)
    s, e = solve_modes(z, eps, f, dense=True, curvature=False, top="neumann")
    lam = np.sort((s**2).real)[::-1][:5]
    exact = 1 - (np.arange(0, 5) * np.pi / (k0 * H)) ** 2
    err_e = np.abs(lam - exact).max()
    exc_e = np.abs(np.r_[e[0] * H - 1, e[1:5] * H - 2]).max()
    s, e = solve_modes(z, eps, f, dense=True, curvature=False, top="dirichlet")
    lam = np.sort((s**2).real)[::-1][:5]
    exact = 1 - ((np.arange(1, 6) - 0.5) * np.pi / (k0 * H)) ** 2
    err_m = np.abs(lam - exact).max()
    rows.append(dict(dz=dz, err_S2_electric_wall=float(err_e),
                     err_S2_magnetic_wall=float(err_m), err_excitation=float(exc_e)))
    print("ideal guide dz=%.3f  err S^2 %.2e / %.2e   err exc %.1e" % (dz, err_e, err_m, exc_e))
out["ideal_waveguide"] = rows


# ---------------------------------------------------------------- 1b
# Vacuum between a perfectly conducting sphere of radius a and a wall at
# radius a + H.  For the TM field, Phi = r H_phi obeys
#     Phi'' + [k0^2 - nu (nu + 1) / r^2] Phi = 0,
# so Phi = sqrt(x) [A J_mu(x) + B Y_mu(x)] with x = k0 r and mu = nu + 1/2.
# Ground: Phi' = 0.  Wall: Phi' = 0 (electric) or Phi = 0 (magnetic).
# The roots mu of the determinant give S^2 = (mu^2 - 1/4) / (k0 a)^2 exactly.
def sphere_det(mu, x1, x2, wall):
    pj1 = jvp(mu, x1) + jv(mu, x1) / (2 * x1)
    py1 = yvp(mu, x1) + yv(mu, x1) / (2 * x1)
    if wall == "electric":
        pj2 = jvp(mu, x2) + jv(mu, x2) / (2 * x2)
        py2 = yvp(mu, x2) + yv(mu, x2) / (2 * x2)
        return pj1 * py2 - pj2 * py1
    return pj1 * yv(mu, x2) - jv(mu, x2) * py1


def sphere_exact_s(f, H, wall, n_roots=4):
    """Exact S of the first modes of the ideal spherical waveguide, largest first."""
    x1, x2 = wavenumber(f) * A_EARTH, wavenumber(f) * (A_EARTH + H)
    mus = np.linspace(1.02 * x1, 0.80 * x1, 40000)
    d = sphere_det(mus, x1, x2, wall)
    roots = []
    for i in np.nonzero(np.sign(d[:-1]) * np.sign(d[1:]) < 0)[0][:n_roots]:
        mu = brentq(sphere_det, mus[i + 1], mus[i], args=(x1, x2, wall), xtol=1e-13, rtol=1e-15)
        roots.append(np.sqrt(mu**2 - 0.25) / x1)
    return np.array(roots)


rows = []
for wall, top in (("electric", "neumann"), ("magnetic", "dirichlet")):
    exact = sphere_exact_s(f, H, wall)
    for dz in (0.2, 0.1, 0.05):
        z = np.linspace(0, H, int(round(H / dz)) + 1)
        eps = np.ones_like(z, complex)
        s, e = solve_modes(z, eps, f, dense=True, curvature=True, top=top)
        err = np.abs(s[:4].real - exact)
        s1, e1 = solve_modes(z, eps, f, dense=True, curvature="first_order", top=top)
        err1 = np.abs(s1[:4].real - exact)
        rows.append(dict(wall=wall, dz=dz, exact_S=exact.tolist(), err_S=err.tolist(),
                         err_S_first_order_form=err1.tolist()))
        print("ideal sphere, %s wall, dz=%.3f  err S of modes 1-4: %s   (first order form: %s)"
              % (wall, dz, " ".join("%.1e" % x for x in err), " ".join("%.1e" % x for x in err1)))
out["ideal_sphere"] = rows


# ---------------------------------------------------------------- 2
def run(hp, beta, f, dz, cap=300.0):
    z, eps = make_grid(lambda zz: wait_density(zz, hp, beta), collision_frequency, f, dz=dz, cap=cap)
    s, e = solve_modes(z, eps, f, n_modes=16, delta=ground_impedance(f))
    s, e = select_modes(s, e, f)
    return s, e, field(DIST, f, s, e)


ref_rows = []
for name, (hp, beta) in CASES.items():
    for f in FREQS:
        sref, eref, Eref = run(hp, beta, f, 0.0125)
        for dz in (0.2, 0.1, 0.05, 0.025):
            s, e, E = run(hp, beta, f, dz)
            n = min(4, len(s), len(sref))
            ds = np.abs(s[:n] - sref[:n]).max()
            da = np.abs(amp_db(E) - amp_db(Eref)).max()
            dp = np.abs(np.degrees(np.angle(E / Eref))).max()
            ref_rows.append(dict(case=name, f_khz=f / 1e3, dz=dz, max_dS=float(ds),
                                 max_damp_db=float(da), max_dphase_deg=float(dp)))
            print("%-5s %.1f kHz dz=%.4f  max|dS|=%.2e  max dA=%.4f dB  max dphase=%.3f deg"
                  % (name, f / 1e3, dz, ds, da, dp))
out["grid_refinement"] = ref_rows

# ---------------------------------------------------------------- 3
cap_rows = []
for name, (hp, beta) in CASES.items():
    f = 24e3
    s0, e0, E0 = run(hp, beta, f, 0.05, cap=1000.0)
    for cap in (30.0, 100.0, 300.0):
        s, e, E = run(hp, beta, f, 0.05, cap=cap)
        n = min(4, len(s), len(s0))
        cap_rows.append(dict(case=name, cap=cap, max_dS=float(np.abs(s[:n] - s0[:n]).max()),
                             max_damp_db=float(np.abs(amp_db(E) - amp_db(E0)).max()),
                             max_dphase_deg=float(np.abs(np.degrees(np.angle(E / E0))).max())))
        print("top of grid: %-5s cap=%6.0f  max|dS|=%.1e  dA=%.1e dB  dphase=%.1e deg"
              % (name, cap, cap_rows[-1]["max_dS"], cap_rows[-1]["max_damp_db"], cap_rows[-1]["max_dphase_deg"]))
out["top_of_grid"] = cap_rows

# ---------------------------------------------------------------- 4
wi_rows = []
xs = np.array([300.0, 600.0, 1100.0, 1700.0, 2400.0, 3200.0])
for name, (hp, beta) in CASES.items():
    f = 24e3
    z, eps = make_grid(lambda zz: wait_density(zz, hp, beta), collision_frequency, f, dz=0.1)
    delta = ground_impedance(f)
    s, e = solve_modes(z, eps, f, n_modes=40, delta=delta)
    keep = s.real > 0.0
    gm = green_modes(f, xs, s[keep], e[keep])
    gw = green_wavenumber(z, eps, f, xs, delta=delta, dk=4e-6)
    rel = np.abs(gm - gw) / np.abs(gw)
    s6, e6 = select_modes(s, e, f)
    gm6 = green_modes(f, xs, s6, e6)
    rel6 = np.abs(gm6 - gw) / np.abs(gw)
    wi_rows.append(dict(case=name, x_km=xs.tolist(), rel_diff_all_modes=rel.tolist(),
                        rel_diff_selected_modes=rel6.tolist(), n_selected=int(len(s6))))
    print("wavenumber integration vs mode sum (%s): rel diff" % name,
          np.array2string(rel, precision=1), " selected modes (%d):" % len(s6),
          np.array2string(rel6, precision=1))
out["wavenumber_integration"] = wi_rows

# ---------------------------------------------------------------- 5
g_rows = []
hp, beta = CASES["day"]
f = 24e3
z, eps = make_grid(lambda zz: wait_density(zz, hp, beta), collision_frequency, f, dz=0.05)
for label, delta in (("perfect conductor", 0.0), ("sea water", ground_impedance(f)),
                     ("poor ground 1 mS/m", ground_impedance(f, sigma=1e-3, epsr=15.0))):
    s, e = solve_modes(z, eps, f, delta=delta)
    a = attenuation_db_per_mm(s[:3], f)
    g_rows.append(dict(ground=label, atten_db_per_Mm=a.tolist(), v_over_c=(1 / s[:3].real).tolist()))
    print("%-20s attenuation of modes 1-3: %s dB/Mm   v/c: %s"
          % (label, np.array2string(a, precision=2), np.array2string(1 / s[:3].real, precision=5)))
out["ground"] = g_rows

os.makedirs("results", exist_ok=True)
json.dump(out, open("results/solver_checks.json", "w"), indent=1)
print("saved results/solver_checks.json")
