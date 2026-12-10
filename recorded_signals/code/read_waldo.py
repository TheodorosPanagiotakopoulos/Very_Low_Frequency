"""Read WALDO narrowband files (Matlab v4 style) and store them as plain arrays.

Usage:  python3 -I read_waldo.py RAW_FOLDER OUT_FOLDER [TAG]
        TAG names the output files, for example AO_20170803 (the default).

The raw files are downloaded data, so they are only parsed here (no code in them
is run) and every text field is treated as data.  The reader is a small parser of
the Matlab level 4 layout written out by hand, so that nothing but numbers and
short strings can come out of a file:

    int32 type, int32 mrows, int32 ncols, int32 imagf, int32 namlen,
    name (namlen bytes), real data (mrows * ncols values), imaginary data if imagf

type = 1000 M + 100 O + 10 P + T, with M = 0 for little endian, P the number
format (0 float64, 1 float32, 2 int32, 3 int16, 4 uint16, 5 uint8) and T = 1
for text.
"""
import io
import json
import os
import struct
import sys

import numpy as np

FORMATS = {0: "<f8", 1: "<f4", 2: "<i4", 3: "<i2", 4: "<u2", 5: "<u1"}
MAX_ELEMENTS = 20_000_000


def read_v4(path):
    out, order = {}, []
    with io.open(path, "rb") as fh:
        raw = fh.read()
    pos, n = 0, len(raw)
    while pos + 20 <= n:
        mopt, mrows, ncols, imagf, namlen = struct.unpack_from("<5i", raw, pos)
        pos += 20
        if not (0 <= mopt < 5000 and 0 <= mrows and 0 <= ncols and 0 < namlen < 128):
            raise ValueError("unexpected header at byte %d in %s: %r" % (pos - 20, os.path.basename(path),
                                                                         (mopt, mrows, ncols, imagf, namlen)))
        m, rest = divmod(mopt, 1000)
        o, rest = divmod(rest, 100)
        p, t = divmod(rest, 10)
        if m != 0 or p not in FORMATS:
            raise ValueError("unsupported number format %d in %s" % (mopt, os.path.basename(path)))
        name = raw[pos:pos + namlen].split(b"\x00")[0].decode("ascii", "replace")
        pos += namlen
        count = mrows * ncols
        if count > MAX_ELEMENTS:
            raise ValueError("variable %s too large" % name)
        dt = np.dtype(FORMATS[p])
        nbytes = count * dt.itemsize
        if pos + nbytes > n:
            raise ValueError("file %s ends inside variable %s" % (os.path.basename(path), name))
        arr = np.frombuffer(raw, dtype=dt, count=count, offset=pos).reshape((ncols, mrows)).T
        pos += nbytes
        if imagf:
            pos += nbytes                      # imaginary part is not used by this format
        if t == 1:
            chars = [int(c) for c in np.asarray(arr).ravel(order="F")]
            val = "".join(chr(c) if 32 <= c < 127 else "?" for c in chars).strip()
        else:
            val = np.array(arr, dtype=float)
        out[name] = val
        order.append(name)
    return out, order


def scalar(v):
    if isinstance(v, str):
        return v[:200]
    a = np.asarray(v).ravel()
    if a.size == 1:
        return float(a[0])
    if a.size <= 8:
        return [float(x) for x in a]
    return "array of %d values" % a.size


def main():
    raw_dir, out_dir = sys.argv[1], sys.argv[2]
    tag = sys.argv[3] if len(sys.argv) > 3 else "AO_20170803"
    os.makedirs(out_dir, exist_ok=True)
    files = sorted(f for f in os.listdir(raw_dir) if f.lower().endswith(".mat"))
    meta, arrays = {}, {}
    for f in files:
        d, order = read_v4(os.path.join(raw_dir, f))
        key = f[14:-4]                           # for example NAA_000A
        data = np.asarray(d["data"], dtype=float).ravel()
        info = {k: scalar(v) for k, v in d.items() if k != "data"}
        info["file"] = f
        info["variables"] = order
        info["n"] = int(data.size)
        info["n_nan"] = int(np.isnan(data).sum())
        fin = data[np.isfinite(data)]
        info["min"], info["median"], info["max"] = (float(np.min(fin)), float(np.median(fin)), float(np.max(fin))) if fin.size else (None, None, None)
        meta[key] = info
        arrays[key] = data.astype(np.float32)
    np.savez_compressed(os.path.join(out_dir, tag + "_narrowband.npz"), **arrays)
    with io.open(os.path.join(out_dir, tag + "_meta.json"), "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=1)
    first = meta[sorted(meta)[0]]
    print("files read:", len(files))
    print("variables in a file:", ", ".join(first["variables"]))
    print("header of the first file (%s):" % first["file"])
    for k, v in first.items():
        if k not in ("variables", "file"):
            print("   %-24s %s" % (k, v))
    print()
    print("%-9s %8s %4s %5s %5s %8s %7s %12s %12s %12s  %s" % ("key", "Fc", "Fs", "amp", "msk", "n", "nan", "min", "median", "max", "cal_factor / adc channel"))
    for k in sorted(meta):
        i = meta[k]
        print("%-9s %8.1f %4.0f %5.0f %5.0f %8d %7d %12.5g %12.5g %12.5g  %s / %s" % (
            k, i.get("Fc", float("nan")), i.get("Fs", float("nan")), i.get("is_amp", float("nan")), i.get("is_msk", float("nan")),
            i["n"], i["n_nan"], i["min"], i["median"], i["max"], i.get("cal_factor"), i.get("adc_channel_number")))


if __name__ == "__main__":
    main()
