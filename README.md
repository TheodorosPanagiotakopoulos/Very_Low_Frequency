# Recovering the D region electron density from VLF signals

Code of the paper *Recovering the D Region Electron Density from VLF Signals with a
Physics Based Neural Surrogate. A Feasibility Study* by Patrick Corzo, Bryan Taylan,
Theodoros Panagiotakopoulos and Chris Velissaris (University of Central Florida).

**This repository holds the code only.** The recordings, the result files, the trained network and
the stored LWPC outputs are not included.

## What is here

| Folder | What it holds | Part of the paper |
|---|---|---|
| `synthetic_study/` | Mode solver, neural surrogate, Bayesian inversion, stress tests, flare test, comparison with LWPC. | Sections II to VIII |
| `recorded_signals/` | First test on recorded signals. | Section IX |

Each folder has its own README.

## What you need

    python -m pip install -r requirements.txt

* **LWPC 2.1**, built from github.com/space-physics/LWPC. The comparison in `synthetic_study` and the
  forward model in `recorded_signals` use it. Set `LWPC_BIN` (the program) and `LWPC_LIB` (the folder of `liblwpc`), and
  * `LWPC_RUN` for `synthetic_study` (a run folder, see `synthetic_study/lwpc_reference/README.md`),
  * `LWPC_WORK` for `recorded_signals`: a folder with the sub folders `run`, `output` and `ndx`, and next to
    them `LWPCv21/lwpcDAT.loc` with the path of the LWPC data folder. The default is `recorded_signals/lwpc`.
* **The recordings**, for `recorded_signals` only. They are narrowband files of the WALDO archive
  (http://waldo.world, Browse Data, NarrowbandFull_2017): receiver Arecibo (station code AO) on 1, 2 and 3 August 2017
  and receiver PARI (PA) on 3 August 2017, transmitters NAA, NML and NPM, both antennas, amplitude and phase.

## Run it

Synthetic study, about 45 minutes on two cores:

    cd synthetic_study
    python compare_with_lwpc.py --run-lwpc     # once: runs LWPC and stores its outputs
    python run_all.py                          # every step, trains the network

Recorded signals: the steps are in `recorded_signals/README.md`.

## Sources of the data

* **Recordings.** VLF data are provided by the WALDO database (http://waldo.world), operated jointly by the
  Georgia Institute of Technology, and the University of Colorado Denver, using data collected from those
  institutions as well as Stanford University, and has been supported by various US government grants from
  the NSF, NASA, and the Department of Defense.
* **Published values of h' and beta.** N. R. Thomson, M. A. Clilverd and C. J. Rodger, Low-latitude ionospheric
  D region dependence on solar zenith angle, J. Geophys. Res. Space Physics 119, 6865 (2014),
  doi 10.1002/2014JA020299. The values read from that paper are in `recorded_signals/code/rd_tools.py`.
* **Kp index.** GFZ Helmholtz Centre for Geosciences. J. Matzka and others, Space Weather 19, e2020SW002641
  (2021), doi 10.1029/2020SW002641.
* **Solar flares.** GOES X ray flares from the edited event lists of the NOAA Space Weather Prediction Center,
  as given in the LYRA flare list of the PROBA2 Science Center.

## Tested with

Python 3.13, numpy 2.5, scipy 1.18, matplotlib 3.11, torch 2.15, on Linux.

## License

No license has been chosen yet.
