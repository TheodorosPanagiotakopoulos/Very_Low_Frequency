"""LWPC on a real path with a profile that follows the local solar zenith angle, at every five
minute step of the day series of one data set.

Usage:  python3 run_chi3.py TAG TX MODE LAW [LAW ...]
        TAG   data set, for example AO_20170801 or PA_20170803
        MODE  "time" for the north to south path NAA to Arecibo, "sign" otherwise
        LAW   a law file (JSON) or the word default for the default model of LWPC
Writes recorded_signals/out/chi3_<TAG>_<TX>_<law name>.npz
"""
import paths  # folders of this repository
import os
import sys
import time

import numpy as np

sys.path.insert(0, paths.CODE)
import lwpc_real as LR
import rd_multi as RM


def main():
    tag, tx, mode = sys.argv[1], sys.argv[2], sys.argv[3]
    S = RM.load_series(tag)[tx]
    t = S["t"]
    for lf in sys.argv[4:]:
        if lf == "default":
            name, law = "default", None
        else:
            name = os.path.basename(lf).replace("law_", "").replace(".json", "")
            law = RM.load_law(lf)
        short = {"default": "d", "published": "p"}.get(name, name[-1])
        jobs = RM.lwpc_jobs(tag, tx, law, mode, tx.lower() + short, t)
        t0 = time.time()
        res = LR.run_many(jobs, workers=2)
        np.savez(RM.RD + "chi3_%s_%s_%s.npz" % (tag, tx, name), t=t,
                 amp=np.array([x.get("amp_db", np.nan) for x in res]), phase=np.array([x.get("phase_deg", np.nan) for x in res]),
                 ok=np.array([bool(x.get("ok")) and "amp_db" in x for x in res]))
        print("%s %s %s: %d runs in %.0f s, failed %d" % (tag, tx, name, len(jobs), time.time() - t0,
                                                            int(sum(not (x.get("ok") and "amp_db" in x) for x in res))), flush=True)


if __name__ == "__main__":
    main()
