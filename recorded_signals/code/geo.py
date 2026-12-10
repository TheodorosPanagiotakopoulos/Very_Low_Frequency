"""Great circle paths and the solar zenith angle (low precision almanac formulas,
good to about 0.01 degree in the position of the Sun)."""
import numpy as np

R_EARTH = 6371.0          # km, mean radius, for distances along the ground
D2R = np.pi / 180.0

# transmitter, latitude (deg N), longitude (deg E), frequency (kHz)
TX = {
    "NAA": (44.646, -67.281, 24.0),
    "NML": (46.366, -98.335, 25.2),
    "NPM": (21.420, -158.151, 21.4),
    "NLK": (48.203, -121.917, 24.8),
    "NAU": (18.399, -67.178, 40.75),
}
AO = (18.3485, -66.7502)   # Arecibo receiver, from the file headers


def gc_distance_bearing(lat1, lon1, lat2, lon2):
    p1, p2, dl = lat1 * D2R, lat2 * D2R, (lon2 - lon1) * D2R
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    d = 2 * np.arcsin(np.sqrt(a))
    brg = np.arctan2(np.sin(dl) * np.cos(p2), np.cos(p1) * np.sin(p2) - np.sin(p1) * np.cos(p2) * np.cos(dl))
    return d * R_EARTH, (brg / D2R) % 360.0


def gc_points(lat1, lon1, lat2, lon2, n):
    """n points from point 1 to point 2 along the great circle, ends included."""
    p1, l1, p2, l2 = lat1 * D2R, lon1 * D2R, lat2 * D2R, lon2 * D2R
    v1 = np.array([np.cos(p1) * np.cos(l1), np.cos(p1) * np.sin(l1), np.sin(p1)])
    v2 = np.array([np.cos(p2) * np.cos(l2), np.cos(p2) * np.sin(l2), np.sin(p2)])
    om = np.arccos(np.clip(v1 @ v2, -1, 1))
    f = np.linspace(0.0, 1.0, n)
    v = (np.sin((1 - f) * om)[:, None] * v1 + np.sin(f * om)[:, None] * v2) / np.sin(om)
    return np.arcsin(v[:, 2]) / D2R, np.arctan2(v[:, 1], v[:, 0]) / D2R, f * om * R_EARTH


def julian_day(y, mo, d, hours_ut):
    a = (14 - mo) // 12
    yy, mm = y + 4800 - a, mo + 12 * a - 3
    jdn = d + (153 * mm + 2) // 5 + 365 * yy + yy // 4 - yy // 100 + yy // 400 - 32045
    return jdn - 0.5 + np.asarray(hours_ut, dtype=float) / 24.0


def subsolar(y, mo, d, hours_ut):
    """Latitude and east longitude of the subsolar point (degrees)."""
    n = julian_day(y, mo, d, hours_ut) - 2451545.0
    L = (280.460 + 0.9856474 * n) % 360.0
    g = ((357.528 + 0.9856003 * n) % 360.0) * D2R
    lam = (L + 1.915 * np.sin(g) + 0.020 * np.sin(2 * g)) * D2R
    eps = (23.439 - 0.0000004 * n) * D2R
    ra = np.arctan2(np.cos(eps) * np.sin(lam), np.cos(lam)) / D2R
    dec = np.arcsin(np.sin(eps) * np.sin(lam)) / D2R
    gmst = (18.697374558 + 24.06570982441908 * n) % 24.0
    lon = (ra - 15.0 * gmst + 180.0) % 360.0 - 180.0
    return dec, lon


def zenith(lat, lon, y, mo, d, hours_ut):
    """Solar zenith angle in degrees.  lat, lon and hours_ut broadcast."""
    dec, slon = subsolar(y, mo, d, hours_ut)
    lat, lon = np.asarray(lat, dtype=float), np.asarray(lon, dtype=float)
    c = np.sin(lat * D2R) * np.sin(dec * D2R) + np.cos(lat * D2R) * np.cos(dec * D2R) * np.cos((lon - slon) * D2R)
    return np.arccos(np.clip(c, -1, 1)) / D2R
