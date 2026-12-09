"""Settings for the parallel steps.  Import this module before numpy.

It keeps the linear algebra library to one thread per process.  The matrices
here are small and the long steps already run several processes side by side,
so extra threads only get in each other's way (several times slower in tests).
"""
import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")


def n_workers(limit=8):
    """Processes for the parallel steps: one per CPU core, at most `limit`.
    The results do not depend on this number."""
    return max(1, min(os.cpu_count() or 2, limit))
