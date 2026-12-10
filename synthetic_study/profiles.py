"""D-region electron density, collision frequency and permittivity.

Units: heights in km, frequencies in Hz, densities in m^-3.
Time convention exp(-i w t), so a lossy medium has Im(eps) > 0.
"""
import numpy as np

C_KM = 299792.458            # speed of light, km/s
A_EARTH = 6371.0             # Earth radius, km
EPS0 = 8.8541878128e-12      # F/m
QE = 1.602176634e-19         # C
ME = 9.1093837015e-31        # kg
WP2_PER_NE = QE**2 / (EPS0 * ME)   # plasma frequency squared per unit density


def collision_frequency(z, scale=1.0):
    """Electron-neutral collision frequency of Wait and Spies (1964), s^-1."""
    return scale * 1.816e11 * np.exp(-0.15 * np.asarray(z, float))


def wait_density(z, hp, beta):
    """Two-parameter Wait profile, m^-3.  hp is h' in km, beta in km^-1."""
    z = np.asarray(z, float)
    return 1.43e13 * np.exp(-0.15 * hp) * np.exp((beta - 0.15) * (z - hp))


def _logcosh(x):
    ax = np.abs(x)
    return ax + np.log1p(np.exp(-2.0 * ax)) - np.log(2.0)


def two_slope_density(z, hp, beta_low, beta_high, width=2.0):
    """Profile whose sharpness changes smoothly from beta_low (below hp)
    to beta_high (above hp).  Equals the Wait value at z = hp."""
    z = np.asarray(z, float)
    u = z - hp
    ramp = 0.5 * (u + width * _logcosh(u / width))      # integral of 0.5(1+tanh)
    lnn = (beta_low - 0.15) * u + (beta_high - beta_low) * ramp
    return 1.43e13 * np.exp(-0.15 * hp) * np.exp(lnn)


def bump_density(z, hp, beta, amp, z0, width):
    """Wait profile with a Gaussian ledge (amp > 0) or bite-out (amp < 0)."""
    z = np.asarray(z, float)
    return wait_density(z, hp, beta) * (1.0 + amp * np.exp(-0.5 * ((z - z0) / width) ** 2))


def permittivity(ne, nu, f):
    """Relative permittivity of a cold collisional plasma without magnetic field."""
    w = 2.0 * np.pi * f
    x = WP2_PER_NE * np.asarray(ne, float) / w**2
    zc = np.asarray(nu, float) / w
    return 1.0 - x / (1.0 + 1j * zc)


def ground_impedance(f, sigma=4.0, epsr=81.0):
    """Normalized surface impedance of the ground (default: sea water)."""
    w = 2.0 * np.pi * f
    eg = epsr + 1j * sigma / (w * EPS0)
    return np.sqrt(eg - 1.0) / eg
