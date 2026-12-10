"""Print the text fields of the header of one recording (station name, hardware, version).
Usage:  python3 -I print_headers.py FILE [FILE ...]
The file content is treated as data only: numbers are turned into characters and printed."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import read_waldo as RW

for path in sys.argv[1:]:
    v, _ = RW.read_v4(path)
    out = {}
    for k in ("station_name", "hardware_description", "VERSION", "station_description", "antenna_description", "call_sign"):
        if k in v:
            if isinstance(v[k], str):
                out[k] = v[k][:60]
            else:
                a = np.asarray(v[k]).ravel()
                out[k] = "".join(chr(int(x)) if 32 <= int(x) < 127 else "?" for x in a[:60])
    print(path.split("/")[-1], out, "| Fs", float(np.asarray(v["Fs"]).ravel()[0]), "| cal_factor", float(np.asarray(v["cal_factor"]).ravel()[0]),
          "| antenna_bearings", np.asarray(v.get("antenna_bearings", [])).ravel()[:4])
