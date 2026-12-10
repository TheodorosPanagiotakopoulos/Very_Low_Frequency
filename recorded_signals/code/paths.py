"""Folders of this repository, found from the place of this file.

Each can be set by an environment variable instead:
    DRIVE_OUT    result files of the test on recorded signals   (default recorded_signals/out)
    DRIVE_SYNTH  code of the synthetic study                    (default synthetic_study)
    LWPC_WORK    work folder for LWPC with run/, output/ and ndx/ (default recorded_signals/lwpc)
"""
import os

CODE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(CODE)
REPO = os.path.dirname(ROOT)
OUT = os.environ.get("DRIVE_OUT", os.path.join(ROOT, "out")).rstrip("/\\") + "/"
SYNTH = os.environ.get("DRIVE_SYNTH", os.path.join(REPO, "synthetic_study"))
LWPC_WORK = os.environ.get("LWPC_WORK", os.path.join(ROOT, "lwpc")).rstrip("/\\") + "/"
