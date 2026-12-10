# Neural inversion of VLF signals for D-region electron density: feasibility code

> **This repository holds the code only.** The folders `results/` (with the trained network), `reference/`,
> `figures/` and `paper_figures/` and the stored LWPC outputs in `lwpc_reference/` are not included.
> A full run makes them again. It needs LWPC once, for the stored outputs:
>
>     python compare_with_lwpc.py --run-lwpc     # with LWPC_BIN, LWPC_LIB and LWPC_RUN set
>     python run_all.py                          # every step, trains the network again
>
> `--keep-network` and `check_against_reference.py` below need the files that are left out.
> The one test that uses a changed copy of LWPC is skipped unless that copy is set up (`lwpc_reference/README.md`).

Synthetic study. A wave solver for the Earth-ionosphere waveguide makes
"observations" of VLF amplitude and phase. A neural copy of the solver is
trained, and the two numbers of the Wait profile (h', beta) are recovered from
noisy observations, with error bars.

## Run

    python -m pip install numpy scipy matplotlib torch
    python run_all.py --keep-network        # uses the trained network in results/
    python check_against_reference.py       # compares your numbers with reference/
    python paper_figures.py                 # draws the eleven figures of the paper again

On Windows type `py` instead of `python`. Leave out `--keep-network` to train the
network again. The numbers then change slightly, because training is not exactly
repeatable between processors.

Everything is seeded. `run_all.py` lists the steps in order and works on Windows,
Mac and Linux (`run_all.sh` is the same list for a Unix shell). The folder
`reference/` holds the results of the same run on the authors' machine.

## Files

| File | What it does |
|---|---|
| `profiles.py` | Wait density profile, collision frequency, permittivity, two non-Wait test profiles |
| `solver.py` | Mode solver (finite volumes, complex symmetric eigenproblem), mode sum, wavenumber-integration check |
| `validate_solver.py` | Solver checks: exact ideal waveguide (flat and between two spheres), grid refinement, top of grid, wavenumber integration, ground loss |
| `compare_with_lwpc.py` | Solver against LWPC 2.1 for the isotropic case, what the difference means for a fit, and the effect of Earth's magnetic field in LWPC |
| `lwpc_compare.py` | Tools for that comparison: runs LWPC, reads its log, our solver in three curvature forms, absolute field, fits |
| `lwpc_reference/lwpc_runs.json` | Stored outputs of the 49 LWPC runs, so the comparison works without LWPC |
| `make_dataset.py` | Training and test sets of mode constants from the solver |
| `surrogate.py` | The neural copy: network, physics-based input features, two-stage training |
| `eval_surrogate.py` | Accuracy and speed of the neural copy |
| `make_truth.py` | Synthetic observations on a finer grid: main set and stress set |
| `inversion.py` | Grid posterior over (h', beta) with zoom; error bars; one-run solver check |
| `experiments.py` | All inversion runs |
| `analyze.py` | Tables and the misfit test |
| `oracle_check.py` | Posterior recomputed with the full solver for a few cases |
| `flare.py` | Flare tracking with a physics-informed fit of the relaxation law, and a least squares fit of the same law as reference |
| `figures.py` | Overview figures of all results (folder `figures/`) |
| `paper_figures.py` | The eleven figures of the paper (folder `paper_figures/`), each written out in the same plotting template |
| `make_report.py` | Writes `results/RESULTS.md`, the summary of all numbers |
| `run_all.py` | Runs every step in order |
| `check_against_reference.py` | Compares every number of a run with `reference/` |
| `parallel.py` | One linear algebra thread per process, and the number of worker processes |

## Model and its limits

* Isotropic ionosphere: Earth's magnetic field is left out. `compare_with_lwpc.py` shows with LWPC how much the field changes the signals.
* One uniform path over sea water. Earth curvature is included exactly, through the factor (a / (a + z))^2 of the radial equation on a sphere.
* Collision frequency of Wait and Spies (1964), density of the two-parameter Wait form.
* Receivers at 1000 to 3200 km, frequencies 19.8, 21.4 and 24.0 kHz.
* Noise is Gaussian in amplitude (dB) and phase (6.6 degrees per dB). Amplitude and phase are assumed calibrated.
* The flare relations follow McRae and Thomson (2004) and the response time gives a delay of about 2 minutes, of the order of observed delays, but the synthetic truth uses the same law that the fit assumes.
* Compared with LWPC 2.1 for the isotropic case (`compare_with_lwpc.py`). No comparison with measured data yet.
