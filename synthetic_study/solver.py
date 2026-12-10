"""Mode solver for VLF waves in the Earth-ionosphere waveguide.

Model
-----
Vertically polarized (TM) waves, time dependence exp(-i w t), an isotropic
ionosphere with relative permittivity eps(z) that depends on height only,
and a spherical Earth of radius a.  For a mode that travels along the ground
as exp(i k0 S d), the height function h(z) = r H_phi (r = a + z) obeys the
exact radial equation

    d/dz( (1/eps) dh/dz ) + k0^2 h = S^2 k0^2 (1/eps) (a / (a + z))^2 h

with an impedance condition at the ground and an outgoing-wave condition at
the top of the grid, where the field is already negligible.  The curvature
enters only through the factor (a / (a + z))^2 and no flat-Earth
approximation is made.  A conservative second-order finite-volume
discretization gives a complex symmetric tridiagonal eigenproblem for S^2.
The vertical electric field on the ground at distance d from a vertical
dipole on the ground is, up to a constant,

    E(d) = [a sin(d/a)]^(-1/2) * sum_n S_n^(3/2) e_n exp(i k0 S_n d),
    e_n  = h_n(0)^2 / int (1/eps) (a / (a + z))^2 h_n^2 dz.

The option curvature="first_order" gives the common flat-Earth form with the
modified index eps + 2 z / a (S^2 set to 1 in the small term).  It is kept
only for comparison.  curvature=False gives a flat Earth.
"""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from profiles import C_KM, A_EARTH, permittivity, ground_impedance


def wavenumber(f):
    return 2.0 * np.pi * f / C_KM          # rad per km


def make_grid(ne_fun, nu_fun, f, dz=0.1, cap=300.0, zmax=150.0):
    """Uniform grid from the ground to the height where |eps - 1| reaches cap."""
    zz = np.arange(0.0, zmax + 0.5, 0.5)
    e = permittivity(ne_fun(zz), nu_fun(zz), f)
    big = np.nonzero(np.abs(e - 1.0) >= cap)[0]
    ztop = zz[big[0]] if len(big) else zmax
    n = int(round(ztop / dz))
    z = np.linspace(0.0, n * dz, n + 1)
    return z, permittivity(ne_fun(z), nu_fun(z), f)


def assemble(z, eps, f, delta=0.0, curvature=True, top="radiation"):
    """Return (off, diag, b): symmetric tridiagonal A and diagonal B of
    A h = S^2 B h, already multiplied by the cell volumes.

    curvature: True or "exact" (spherical Earth, exact), "first_order"
    (modified index eps + 2 z / a, kept for comparison), False (flat Earth)."""
    k0 = wavenumber(f)
    dz = z[1] - z[0]
    w = 1.0 / np.asarray(eps, complex)
    p = 0.5 * (w[:-1] + w[1:])
    v = np.full(len(z), dz)
    v[0] = v[-1] = 0.5 * dz
    if curvature is True or curvature == "exact":
        g = np.ones_like(w)
        bw = w * (A_EARTH / (A_EARTH + z)) ** 2
    elif curvature == "first_order":
        g = 1.0 + (2.0 * z / A_EARTH) * w
        bw = w
    elif curvature is False or curvature == "flat":
        g = np.ones_like(w)
        bw = w
    else:
        raise ValueError(curvature)
    diag = k0**2 * g * v
    diag[:-1] -= p / dz
    diag[1:] -= p / dz
    diag[0] += 1j * k0 * delta                       # ground impedance
    b = k0**2 * v * bw
    off = p / dz
    if top == "radiation":
        diag[-1] += 1j * k0 * np.sqrt(eps[-1] - 1.0 + 0j) / eps[-1]
    elif top == "dirichlet":                          # h = 0 (magnetic wall)
        diag, b, off = diag[:-1], b[:-1], off[:-1]
    elif top != "neumann":                            # neumann = electric wall
        raise ValueError(top)
    return off, diag, b


def solve_modes(z, eps, f, n_modes=24, sigma=0.97, delta=0.0, curvature=True,
                top="radiation", dense=False):
    """Eigenvalues S_n and excitation factors e_n (km^-1), sorted by Re(S)."""
    k0 = wavenumber(f)
    off, diag, b = assemble(z, eps, f, delta, curvature, top)
    bs = np.sqrt(b)
    t_off = off / (bs[:-1] * bs[1:])
    t_diag = diag / b
    if dense:
        t = np.diag(t_diag) + np.diag(t_off, 1) + np.diag(t_off, -1)
        lam, u = np.linalg.eig(t)
    else:
        t = sp.diags([t_off, t_diag, t_off], [-1, 0, 1], format="csc")
        lam, u = spla.eigs(t, k=n_modes, sigma=sigma, which="LM", tol=1e-13,
                           ncv=2 * n_modes + 12, maxiter=20000)
    s = np.sqrt(lam.astype(complex))
    s = np.where(s.imag < 0, -s, s)
    s = np.where((np.abs(s.imag) < 1e-14) & (s.real < 0), -s, s)
    h0 = u[0, :] / bs[0]
    exc = k0**2 * h0**2 / np.sum(u * u, axis=0)
    order = np.argsort(-lam.real)                    # by Re(S^2), largest first
    return s[order], exc[order]


def select_modes(s, exc, f, max_atten=200.0):
    """Keep modes whose attenuation is below max_atten (dB per 1000 km)."""
    keep = attenuation_db_per_mm(s, f) < max_atten
    return s[keep], exc[keep]


def clean_modes(s, exc, n_keep, h_ref=70.0):
    """First n_keep waveguide modes in a fixed order, for the neural copy.
    One strongly damped mode that lives inside the ionosphere and is not
    excited from the ground is removed so that the order stays regular."""
    lam = s**2
    odd = (np.abs(exc) * h_ref < 0.2) & (lam.imag > 0.1)
    return s[~odd][:n_keep], exc[~odd][:n_keep]


def attenuation_db_per_mm(s, f):
    return 8.685889638 * wavenumber(f) * np.imag(s) * 1000.0


def field(d, f, s, exc):
    """Complex vertical electric field on the ground at distances d (km),
    arbitrary constant units.  The free-space phase k0 d is removed."""
    d = np.atleast_1d(np.asarray(d, float))
    k0 = wavenumber(f)
    lam = s**1.5 * exc
    ph = np.exp(1j * k0 * (s[None, :] - 1.0) * d[:, None])
    return (lam[None, :] * ph).sum(axis=1) / np.sqrt(A_EARTH * np.sin(d / A_EARTH))


def forward(ne_fun, nu_fun, f, d, dz=0.05, cap=300.0, n_modes=24, sea=True,
            max_atten=200.0, curvature=True):
    """Full forward model: profile functions -> complex field at distances d."""
    z, eps = make_grid(ne_fun, nu_fun, f, dz=dz, cap=cap)
    delta = ground_impedance(f) if sea else 0.0
    s, exc = solve_modes(z, eps, f, n_modes=n_modes, delta=delta, curvature=curvature)
    s, exc = select_modes(s, exc, f, max_atten=max_atten)
    return field(d, f, s, exc)


def amp_db(e):
    return 20.0 * np.log10(np.abs(e))


def phase_deg(e):
    return np.degrees(np.angle(e))


def green_wavenumber(z, eps, f, x, delta=0.0, curvature=True, dk=1.0e-5, kmax_factor=6.0):
    """Independent check in two dimensions: ground-to-ground Green's function
    of the same operator by direct integration over horizontal wavenumber.
    Compare with green_modes()."""
    k0 = wavenumber(f)
    off, diag, b = assemble(z, eps, f, delta, curvature, "radiation")
    kx = np.arange(0.0, kmax_factor * k0, dk)
    lam = (kx / k0) ** 2
    c = diag[-1] - lam * b[-1]
    for j in range(len(diag) - 2, -1, -1):
        c = diag[j] - lam * b[j] - off[j] ** 2 / c
    ghat = -1.0 / c                                   # transform of H at the ground
    taper = np.ones_like(kx)
    m = kx > 0.6 * kx[-1]
    taper[m] = 0.5 * (1.0 + np.cos(np.pi * (kx[m] - 0.6 * kx[-1]) / (0.4 * kx[-1])))
    wts = np.full_like(kx, dk)
    wts[0] = 0.5 * dk
    x = np.atleast_1d(np.asarray(x, float))
    out = np.empty(len(x), complex)
    for i, xi in enumerate(x):
        out[i] = np.sum(ghat * taper * wts * np.cos(kx * xi)) / np.pi
    return out


def green_modes(f, x, s, exc):
    """Two-dimensional ground-to-ground Green's function as a mode sum."""
    k0 = wavenumber(f)
    x = np.atleast_1d(np.asarray(x, float))
    return (1j / (2.0 * k0 * s[None, :]) * exc[None, :]
            * np.exp(1j * k0 * s[None, :] * x[:, None])).sum(axis=1)
