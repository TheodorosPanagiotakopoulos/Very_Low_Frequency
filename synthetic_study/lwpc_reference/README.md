# Stored LWPC outputs

`lwpc_runs.json` holds the outputs of 49 runs of LWPC version 2.1 and
`lwpc_step_runs.json` the outputs of 29 runs of a test copy of LWPC.
`compare_with_lwpc.py` reads both, so the comparison works without LWPC.

## How the runs were made

* Source: github.com/space-physics/LWPC, commit 9ad387c7b37747f83111d2684b05103260fb189f
  (LWPC 2.1 of the Space and Naval Warfare Systems Center, MIT license).
* Build: `cmake -S . -B build -DCMAKE_BUILD_TYPE=Release` and `cmake --build build`, with gfortran 13.3 on Linux.
* Check of the build: the sample case `bearings` of the distribution (three paths, 243 points)
  agrees with the output shipped with LWPC to 0.0008 dB and 0.006 degrees.
* Each run is a horizontally uniform path (control string `preseg`) with one Wait profile
  (`ionosphere homogeneous exponential beta hprime`), sea water (4 S/m, relative permittivity 81)
  and 1 kW of radiated power. `lwpc_compare.lwpc_input` writes the input file.
* LWPC stops when the geomagnetic field is exactly zero. The runs marked `weak` use 0.001 gauss.
  Part 4 of the comparison shows that the results do not depend on this value.
* The transmitter is named `dummy`, so that LWPC does not check it against its transmitter list.
* To repeat the runs: set `LWPC_BIN` (the program), `LWPC_LIB` (the folder of `liblwpc`) and `LWPC_RUN`
  (a run folder; `../LWPCv21/lwpcDAT.loc` next to it must hold the path of the LWPC data folder and
  `../output` must exist), then `python compare_with_lwpc.py --run-lwpc`.

## Keys of `lwpc_runs.json`

| Key | Run |
|---|---|
| `day_24.0_weak` and the like | day (h' 71 km, beta 0.39), night (85, 0.63) or flare (62, 0.50) profile at 19.8, 21.4 or 24.0 kHz, field 0.001 gauss |
| `..._real_az90`, `az270`, `az0` | the same with a field of 0.5 gauss, dip 60 degrees, and the magnetic azimuth of the path |
| `..._B0.0001` and the like | 24 kHz with other weak fields |
| `day_24.0_low` | 24 kHz, day, lower limit of the integration moved down (`select_hgts=1.e2,1.e-8`) |

Each run holds the eigenangles at the reference height of 50 km (degrees, sign convention of LWPC),
the relative excitation of the mode table, and amplitude (dB above 1 microvolt per meter) and
phase (degrees) every 10 km.

## The test copy

LWPC takes the derivative of its mode function as a one-sided difference. The step is twice the
tolerance of the iteration (`dtheta(1)=tol(1)*2.` and `dtheta(2)=tol(2)*2.` in `lwp_driver.for`).
The excitation factors are proportional to the inverse of this derivative. In the test copy the
factor 2 is read from the environment variable `LWPC_DSTEP`:

```fortran
      character* 20 dstep_str
      real     *  4 dstep_fac
      ...
               dstep_str=' '
               call GET_ENVIRONMENT_VARIABLE('LWPC_DSTEP',dstep_str)
               dstep_fac=2.
               if (dstep_str .ne. ' ') read(dstep_str,*) dstep_fac
               dtheta(1)=tol(1)*dstep_fac
               dtheta(2)=tol(2)*dstep_fac
```

Nothing else is changed. With the factor 2 the test copy returns the outputs of LWPC itself.
The keys of `lwpc_step_runs.json` end in `_step1`, `_step0.5` or `_step0.1`. The keys with `lowa`
and `lowb` are the day profile at 24 kHz with the lower limit of the integration moved down.
To repeat these runs set `LWPC_BIN_STEP`, `LWPC_LIB_STEP` and `LWPC_RUN_STEP` to the test copy as well.
