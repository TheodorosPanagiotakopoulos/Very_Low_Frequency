# First test on recorded signals

The code behind Section IX of the paper. It reads public recordings of Navy VLF transmitters, follows the
D region through the day with LWPC as the forward model, and predicts signals that were held out.

**The recordings and the result files are not in this repository.** One file is kept in `out/`:
`out/config_series.json`. It holds the settings of each day: the day window and the reference time of each
transmitter, and the two phase steps that were removed.

## Steps

Run everything from this folder. The scripts find their folders by themselves (`code/paths.py`).
TAG names one receiver on one day, for example `AO_20170801` (station code, then the date).
Put the downloaded files of each TAG in a folder of their own.

| Step | Call | What it does | Needs |
|---|---|---|---|
| 1 | `python -I code/read_waldo.py RAW_FOLDER out TAG` | Raw `.mat` files to arrays. One call for each TAG. | recordings |
| 2 | `python code/prepare_days.py` | One minute and five minute series, solar zenith angle along each path. | |
| 3 | `python code/run_grid.py NAA 64 88 0.25 0.20 0.62 0.01` | LWPC for a grid of uniform profiles, NAA to Arecibo. | LWPC |
| | `python code/run_grid2.py NAA PA` | The same for NAA to PARI. | LWPC |
| | `python code/run_grid_own.py` | Our own solver on a grid, NAA to Arecibo. | `synthetic_study` |
| 4 | `python code/invert_days.py` | Inversion of NAA at Arecibo on each day, and the laws of h' and beta. | |
| 5 | `bash code/run_all_predictions.sh` | LWPC with the profile following the Sun, for every held out signal. Other midday profiles. The default day model. | LWPC |
| 6 | `python code/summary_numbers2.py` | Every quoted number, to `out/results_realdata2.json`. | |
| 7 | `python code/surrogate_naa.py` | The neural surrogate in place of LWPC on NAA to Arecibo. | step 6, trained network of `synthetic_study` |
| | `python code/field_on_path.py` | The path as LWPC sees it, and the magnetic field test for its direction. | LWPC, results of `synthetic_study` |
| | `python code/summary_numbers2.py` | Once more, to add the comparison with the surrogate. | |
| 8 | `python code/make_paper_fig12.py fig12_recorded.png` | Fig. 12 of the paper. | |
| | `python code/make_readme.py README.txt` | A summary of all results as text. | |

Checks:

    python code/independent_check.py           # the scores once more, a second way
    python code/verify_recorded.py main.tex    # every number of Section IX in the LaTeX source against the result files

## Scripts

| File | What it holds |
|---|---|
| `paths.py` | The folders of the repository. |
| `read_waldo.py`, `print_headers.py` | Readers of the WALDO files. Run them with `python -I`. |
| `geo.py` | Transmitters, great circle paths, solar zenith angle. |
| `rd_multi.py` | Series of any receiver and day, laws, LWPC jobs, scores. |
| `rd_tools.py` | The published values, the field grid, the inversion on a grid. |
| `lwpc_real.py` | Runs LWPC on a real path with its ground map and its magnetic field. |
| `run_grid.py`, `run_grid2.py`, `run_grid_own.py`, `run_chi3.py`, `make_anchor_laws.py`, `check_default.py` | The runs of steps 3 and 5. |
| `prepare_days.py`, `invert_days.py`, `summary_numbers2.py`, `independent_check.py` | Steps 2, 4 and 6 and the second scoring. |
| `surrogate_naa.py`, `field_on_path.py` | Step 7. |
| `make_paper_fig12.py`, `make_fig4_days.py`, `make_readme.py`, `verify_recorded.py` | Figures, summary and the check of the paper text. |
| `prepare_series.py`, `invert_naa.py`, `run_chi.py`, `run_chi2.py`, `summary_numbers.py`, `make_fig4.py` | The first version of the test (3 August at Arecibo only), kept for the record. |

## What to know

* The WALDO files are not calibrated. The test uses only the change of amplitude and phase since midday,
  and the profile at midday is fixed at published values.
* Three small files of the results are written by no script, so a run from the start does not have them:
  `out/day_conditions.json` (the Kp index and the flare list of the three days, copied by hand from the sources
  named in the main README), `out/lwpc_run_times.json` (the times of the LWPC runs, from their logs) and
  `out/grid_NAA_rerun.json` (the grid of step 3 run a second time). The summary of step 6 works without them.
  `make_readme.py` and `verify_recorded.py` need them.
* Steps 3 and 5 take about 30 minutes on two cores.
