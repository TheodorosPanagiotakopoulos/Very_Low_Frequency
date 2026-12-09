# VLF feasibility study: results

Synthetic test of recovering D-region electron density from VLF amplitude and phase with a neural copy of a wave solver. All numbers below are produced by the code in this folder (`python run_all.py`).

## 1. Wave solver

Mode solver for vertically polarized VLF waves between sea water and an isotropic ionosphere on a spherical Earth. The Earth curvature enters through the exact factor (a / (a + z))^2 of the radial equation, with no flat-Earth approximation. Second-order finite volumes, complex symmetric eigenproblem.

| Check | Result |
|---|---|
| Exact ideal waveguide | eigenvalue error 4.9e-06 at 0.1 km spacing, falls 4 times per halving; excitation factors exact to 8e-10 |
| Exact ideal waveguide between two spheres (Bessel functions), first four modes | error of S at most 1.6e-06 at 0.1 km spacing and 3.9e-07 at 0.05 km; the common first-order curvature form is off by up to 8.1e-04 |
| Grid refinement, day, night and flare profiles | at 0.05 km spacing within 0.0026 dB and 0.004 deg of the finest grid; at 0.1 km within 0.0109 dB and 0.019 deg |
| Top of the grid | results change by less than 2e-10 dB when the grid top is moved |
| Mode sum against direct wavenumber integration | relative difference at most 2e-06 from 600 km, 1e-03 at 300 km |
| Ground loss | attenuation of mode 1 at 24 kHz by day: 2.10 dB/Mm over a perfect conductor, 2.12 over sea water, 4.41 over poor ground |

![Solver checks](../figures/fig2_solver_checks.png)

## 1b. Comparison with LWPC

LWPC version 2.1 (the U.S. Navy code) was run on a uniform path over sea water with the geomagnetic field nearly off (0.001 gauss), for a day, a night and a flare profile at 19.8, 21.4 and 24.0 kHz. Fields are compared from 1000 to 3200 km, as absolute values for 1 kW of radiated power. The stored LWPC outputs are in `lwpc_reference/` (`python compare_with_lwpc.py`).

| Our solver | amplitude difference, RMS | largest | phase difference, RMS | largest difference of S |
|---|---|---|---|---|
| as used here (exact curvature term) | 0.11 to 0.23 dB | 0.24 to 0.50 dB | 1.3 to 2.8 deg | 4.5e-05 to 1.2e-04 |
| with the common first-order curvature form | 0.29 to 0.68 dB | 0.62 to 1.67 dB | 1.9 to 6.5 deg | 1.3e-04 to 8.5e-04 |

**Where the remaining difference comes from.** LWPC adds the curvature to the permittivity as a first-order term with its reference at 50 km, and it starts its integration at a finite height. When our solver is given these same equations, it returns the eigenvalues of LWPC: the largest difference of S is 2.9e-07 to 3.2e-06 in the nine cases.

LWPC takes the derivative of its mode function as a one-sided difference. This shifts the phase of its fields by a constant 1.2 to 1.7 deg. In a test copy of LWPC with the step reduced by the factors 2, 4, 20 the shift falls to 0.60 to 0.88, 0.31 to 0.46, -0.02 to 0.12 deg, in proportion to the step. With the smallest step, LWPC and our solver with the equations of LWPC agree within 0.013 dB RMS and 0.13 deg, apart from a constant amplitude factor of at most 0.09 dB that follows the lower limit of LWPC's integration. The difference between the two codes in the table above is therefore the effect of the approximations in LWPC.

**What the difference means for the recovered profile.** Noise-free LWPC signals at the 15 data points, fitted with our solver:

| Profile | exact curvature term: shift of h', of beta | first-order form: shift of h', of beta |
|---|---|---|
| day | -0.11 km, +0.0053 per km | -0.47 km, +0.0114 per km |
| night | -0.01 km, +0.0121 per km | -0.53 km, +0.0429 per km |
| flare | -0.09 km, +0.0065 per km | -0.37 km, +0.0155 per km |

**Earth's magnetic field in LWPC** (0.5 gauss, dip 60 degrees), against the field nearly off: on an east-west path the amplitude changes by 1.3 to 1.8 dB RMS by day, 5.9 to 6.8 dB at night and 0.5 to 0.5 dB in the flare state. On a path to the north the change is 0.12, 1.9 and 0.02 dB. The isotropic model is therefore close for a path to the north by day and in the flare state. It is not adequate for east-west paths or at night.

## 2. Neural copy of the solver

Network with four hidden layers of 128 sine units. Inputs are h', beta, frequency and three combinations taken from waveguide theory. Outputs are the constants of the first ten waveguide modes. The field at any distance from 800 km follows from the exact mode sum. Trained on 32,768 solver runs in 12 minutes on one CPU core.

| Test on 4,096 unseen profiles at five distances | median | 95th percentile | 99th percentile |
|---|---|---|---|
| Amplitude error (dB) | 0.009 | 0.038 | 0.076 |
| Phase error (deg) | 0.05 | 0.25 | 0.55 |
| Error relative to the field scale (percent) | 0.11 | 0.33 | 0.53 |

The largest errors (0.7 dB, 9 deg) occur in deep interference nulls, where the field itself is close to zero (0.3 percent of the test points). Outside the nulls the largest errors are 0.24 dB and 2.5 deg.

Speed on one CPU core: the solver takes 14 ms per profile and frequency, the neural copy 11 microseconds. That is about 1,200 times faster.

![Signal against distance](../figures/fig3_signal_distance.png)

![Accuracy of the neural copy](../figures/fig4_copy_accuracy.png)

## 3. Recovering the density when the profile has the assumed form

1,000 random profiles (400 day, 300 night, 300 flare). Observations come from the full solver on a finer grid, with noise. Phase noise is 6.6 degrees per dB of amplitude noise. The density error is the mean absolute relative error over the altitude band. The Navy target is 10 percent.

**Five receivers (1000 to 3200 km), three frequencies (19.8, 21.4, 24.0 kHz)**

| Noise (dB / deg) | median h' error (km) | median beta error (1/km) | 60 to 70 km: median, 90th pct, share within 10% | 80 to 90 km: median, 90th pct, share within 10% |
|---|---|---|---|---|
| 0.1 / 0.7 | 0.022 | 0.0013 | 1.0%, 5.1%, 97% | 2.0%, 7.2%, 95% |
| 0.2 / 1.3 | 0.044 | 0.0025 | 2.0%, 9.9%, 90% | 3.6%, 15.2%, 80% |
| 0.5 / 3.3 | 0.100 | 0.0063 | 4.6%, 23.5%, 72% | 9.1%, 36.2%, 53% |
| 1.0 / 6.6 | 0.219 | 0.0141 | 10.0%, 43.8%, 50% | 20.1%, 82.4%, 26% |

**By condition, at 0.2 dB noise**

| Condition | 60 to 70 km: median, 90th pct, share within 10% | 80 to 90 km: median, 90th pct, share within 10% |
|---|---|---|
| day | 1.0%, 2.5%, 100% | 3.5%, 9.9%, 90% |
| night | 5.9%, 17.0%, 72% | 2.1%, 5.3%, 99% |
| flare | 2.7%, 7.9%, 95% | 11.0%, 25.5%, 47% |

Each condition is most accurate near the height where the waves reflect, a few kilometers below h', and less accurate away from it (figure of error against altitude below).

**Less data, at 0.2 dB noise (300 profiles)**

| Data | 60 to 70 km median | 80 to 90 km median |
|---|---|---|
| 1 receiver, 1 frequency | 30.8% | 29.1% |
| 1 receiver, 3 frequencies | 5.4% | 9.9% |
| 3 receivers, 1 frequency | 4.4% | 8.1% |
| 3 receivers, 3 frequencies | 2.7% | 4.4% |
| 5 receivers, 3 frequencies, amplitude only | 2.7% | 5.7% |
| 5 receivers, 3 frequencies (1,000 profiles) | 2.0% | 3.6% |

One receiver at one frequency cannot determine the profile.

![Recovered against true](../figures/fig5_recovered.png)

![Error against noise](../figures/fig6_error_vs_noise.png)

![Error by condition](../figures/fig6b_error_by_condition.png)

## 4. Error bars and checks of the inversion

**Do the 90 percent error bars hold the truth 90 percent of the time?** (five receivers, three frequencies)

| Noise (dB) | h' | beta | density at 65 km | density at 85 km |
|---|---|---|---|---|
| 0.1 | 90% | 91% | 89% | 90% |
| 0.2 | 91% | 91% | 90% | 92% |
| 0.5 | 91% | 91% | 91% | 90% |
| 1.0 | 91% | 92% | 90% | 90% |

**One run of the full solver at each answer.** At the recovered profile the neural copy differs from the solver by 0.026 dB and 0.14 deg (median over cases of the largest difference among the 15 data), and by 0.057 dB and 0.27 deg at the 95th percentile. Removing this difference changes the results very little (first table: neural copy alone gives 1.9% and 3.7% at 0.2 dB).

**Posterior recomputed with the full solver, no network involved** (24 cases at 0.2 dB). The mean of h' from the neural copy differs from the solver's by 0.12 standard deviations at most (median 0.07), and after the one-run check by 0.09 at most (median 0.01). For beta the largest differences are 0.18 and 0.10 standard deviations. The widths of the error bars agree within 3 percent. The density at 65 km and 85 km differs by at most 1.33% and 0.28% after the check.

![Error bar check](../figures/fig7_error_bar_check.png)

## 5. When the true profile does not have the assumed form

600 profiles, inverted with the same two-number model, at 0.2 dB noise.

| True profile | 60 to 70 km: median, 90th pct | 80 to 90 km: median, 90th pct | flagged by the misfit test |
|---|---|---|---|
| assumed form (model exact) | 2.0%, 9.9% | 3.6%, 15.2% | 7 of 1000 |
| sharpness changes above h' (by a factor 0.7 to 1.5) | 5.0%, 34.9% | 57.3%, 326.9% | 1 of 200 |
| ledge or bite-out (-50% to +100%) | 12.1%, 51.3% | 31.5%, 246.4% | 1 of 200 |
| collision frequency off by a factor 0.7 to 1.4 | 13.0%, 31.8% | 19.5%, 41.8% | 2 of 200 |

The two-number model fits these observations as well as it fits observations of its own form: the misfit test flags 0.5 to 1.0 percent of the cases in the four groups, and it is built to flag 1 percent when the model is exact. The data therefore cannot tell these profiles apart. VLF pins the profile near the reflection height only. Away from it the density is an extrapolation by the assumed form, and the error bars do not cover that error (for example the 90 percent bar on the density at 85 km holds the truth in 24% of the stress cases). A wrong collision frequency shifts the recovered density by the same factor at all heights, because the waves sense the ratio of density to collision frequency.

![Stress test](../figures/fig8_stress_test.png)

![Error against altitude](../figures/fig8b_error_vs_altitude.png)

## 6. Tracking a solar flare (stretch goal)

A synthetic M5 flare lowers h' from 71.0 to 63.1 km. The truth follows a relaxation law with a response time of 1.5 minutes. Each minute is inverted alone, then a small physics-informed network is fitted with the relaxation law as a constraint and the response time as an unknown. 10 noise realizations.

| Quantity | Result |
|---|---|
| Response time recovered from all 90 minutes | 1.47 ± 0.07 min (true 1.5) |
| Response time recovered from the first 30 minutes | 1.56 ± 0.09 min |
| RMS error of h', each minute alone | 0.072 km |
| RMS error of h', physics-informed fit | 0.034 km |
| RMS error of h' for minutes 30 to 90, predicted from the X-ray flux with the law learned in the first 30 minutes | 0.148 km |

The equilibrium law follows McRae and Thomson (2004), and the response time gives a delay of about 2 minutes between the X-ray peak and the lowest h'. Observed delays are of the order of minutes. The truth was generated with the same law that the fit assumes, so this shows the mechanism, not performance on real flares.

**Bias of the network fit and a reference without a network.** The network fit returns a slope of the equilibrium law of -4.62 ± 0.02 km per decade of flux (true -4.8) and a quiet height of 70.82 ± 0.02 km (true 71.0). On frames without noise it returns -4.62 and 70.83, so this bias comes from the network, not from the noise (its curve is then off by 0.031 km RMS).

| Quantity | Physics-informed network fit | Least squares fit of the three constants |
|---|---|---|
| Response time from all 90 minutes | 1.47 ± 0.07 min | 1.50 ± 0.03 min |
| Slope of the law from all 90 minutes | -4.62 ± 0.02 | -4.80 ± 0.02 |
| RMS error of h', fit to all 90 minutes | 0.034 km | 0.012 km |
| Response time from the first 30 minutes | 1.56 ± 0.09 min | 1.49 ± 0.04 min |
| RMS error of h' for minutes 30 to 90, predicted from the first 30 | 0.148 km | 0.015 km |

The truth follows the law exactly, so the least squares fit is the best that any fit can do here. The network form is meant for laws that are only partly known, which this test does not cover.

![Flare](../figures/fig9_flare.png)

## 7. Limits of this study

* The ionosphere is isotropic. Earth's magnetic field is left out, which matters most at night.
* One uniform path over sea water. Real paths cross changing ground and a changing ionosphere.
* The observations are made by the same kind of solver that the inversion uses. Noise is Gaussian, and amplitude and phase are assumed calibrated. Real receivers often lack absolute phase.
* The profiles are of the Wait form except in the stress test. The collision frequency profile is assumed known.
* The solver has been compared with LWPC for the isotropic case only (section 1b). It has not been compared with measured data.
* The flare relations follow McRae and Thomson (2004) and the response time gives a delay of the order of observed delays, but the truth uses the same law the fit assumes. The beta law is valid up to M5.

