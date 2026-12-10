# Where every physical number in the code comes from

Checked on 8 December 2026 against the sources below.

| Quantity in the code | Value used | Source | Status |
|---|---|---|---|
| Electron density profile (`profiles.wait_density`) | N(z) = 1.43e13 exp(-0.15 h') exp((beta - 0.15)(z - h')) m^-3 | Wait and Spies (1964), NBS Technical Note 300; written in this form by Thomson (1993) and later papers | Correct |
| Collision frequency (`profiles.collision_frequency`) | nu(z) = 1.816e11 exp(-0.15 z) s^-1 | Wait and Spies (1964); the standard profile of the US Navy codes (Morfitt and Shellman 1976; LWPC, Ferguson 1998) | Correct. Check in code: with this nu, omega_r = omega_p^2 / nu = 2.5e5 rad/s exactly at z = h', which is Wait's definition of h' |
| Daytime example | h' = 71 km, beta = 0.39 per km | McRae and Thomson (2000, 2004): typical midday unperturbed values | Correct |
| Nighttime example | h' = 85 km, beta = 0.63 per km | Thomson, Clilverd and McRae (2007): 85.1 ± 0.4 km and 0.63 ± 0.04 per km | Changed from 0.60 to 0.63 |
| Day range in the tests | h' 68 to 76 km, beta 0.30 to 0.45 | Thomson and Clilverd (2001); Thomson et al. (2011, 2017, 2018): h' 70 to 74 km, beta 0.32 to 0.43 at mid and high latitude | Consistent. Low-latitude noon beta can reach 0.49 (Thomson and Clilverd 2016), slightly above this range |
| Night range in the tests | h' 82 to 88 km, beta 0.45 to 0.65 | Han and Cummer (2010): h' 82.0 to 87.2 km; Thomson et al. (2007) | Consistent |
| Flare: h' against X-ray flux | h' = 71 - 4.8 log10(F / 1e-6 W m^-2) | McRae and Thomson (2004): h' falls in proportion to log10 of the flux, from about 71 km to about 58 km for an X5 flare | Changed from slope 3.7 to 4.8 km per decade |
| Flare: beta against X-ray flux | beta = 0.39 + 0.065 log10(F / 1e-6) | McRae and Thomson (2004): beta rises from 0.39 toward a saturation near 0.52 per km | Consistent up to M5 (beta = 0.50). Does not saturate, so not valid for X-class flares |
| Flare response time | tau = 1.5 min, giving a 2.1 min delay between X-ray peak and lowest h' | Zigman et al. (2007), Grubor et al.: delays of 1 to 2 minutes; Hayes et al. (2021) | Changed from 3 min (which gave a 5 min delay) |
| Flare size | M5, peak 5e-5 W m^-2 | GOES class definition | Correct |
| Transmitter frequencies | 19.8, 21.4, 24.0 kHz | NWC (Australia), NPM (Hawaii), NAA (Maine) | Correct |
| Sea water ground | conductivity 4 S/m, relative permittivity 81 | Standard values used in LWPC | Correct |
| Constants in the LWPC comparison (`lwpc_compare.py`) | N0 = exp(25.925 - 9.4517306) cm^-3 = 1.4264e13 m^-3, nu0 = exp(25.925) = 1.8159e11 s^-1, Earth radius 6369.427 km, curvature 3.14e-4 per km, reference height 50 km | LWPC 2.1 source code (routines PRFL_EXP, MF_TMTRX and LWPM) | Used only in the comparison, so that both codes solve the same profile. N0 differs from the value above by 0.25 percent |

## References

- Ferguson, J. A. (1998). Computer programs for assessment of long-wavelength radio communications, version 2.0. Space and Naval Warfare Systems Center, San Diego, Tech. Doc. 3030.
- Grubor, D. P., Šulić, D. M., and Žigman, V. (2008). Classification of X-ray solar flares regarding their effects on the lower ionosphere electron density profile. Ann. Geophys. 26, 1731–1740.
- Han, F., and Cummer, S. A. (2010). Midlatitude nighttime D region ionosphere variability on hourly to monthly time scales. J. Geophys. Res. 115, A09323.
- Hayes, L. A., O'Hara, O. S. D., Murray, S. A., and Gallagher, P. T. (2021). Solar flare effects on the Earth's lower ionosphere. Solar Phys. 296, 157. arXiv:2109.06558.
- McRae, W. M., and Thomson, N. R. (2000). VLF phase and amplitude: daytime ionospheric parameters. J. Atmos. Sol.-Terr. Phys. 62, 609–618.
- McRae, W. M., and Thomson, N. R. (2004). Solar flare induced ionospheric D-region enhancements from VLF phase and amplitude observations. J. Atmos. Sol.-Terr. Phys. 66, 77–87.
- Morfitt, D. G., and Shellman, C. H. (1976). MODESRCH, an improved computer program for obtaining ELF/VLF/LF mode constants in an Earth-ionosphere waveguide. Naval Electronics Laboratory Center, Interim Report 77T.
- Thomson, N. R. (1993). Experimental daytime VLF ionospheric parameters. J. Atmos. Terr. Phys. 55, 173–184.
- Thomson, N. R., and Clilverd, M. A. (2001). Solar flare induced ionospheric D-region enhancements from VLF amplitude observations. J. Atmos. Sol.-Terr. Phys. 63, 1729–1737.
- Thomson, N. R., Clilverd, M. A., and McRae, W. M. (2007). Nighttime ionospheric D region parameters from VLF phase and amplitude. J. Geophys. Res. 112, A07304.
- Thomson, N. R., Rodger, C. J., and Clilverd, M. A. (2005). Large solar flares and their ionospheric D region enhancements. J. Geophys. Res. 110, A06306.
- Thomson, N. R., Rodger, C. J., and Clilverd, M. A. (2011). Daytime D region parameters from long-path VLF phase and amplitude. J. Geophys. Res. 116, A11305.
- Thomson, N. R., and Clilverd, M. A. (2016). Low-latitude ionospheric D region dependence on solar zenith angle. J. Geophys. Res. Space Phys. 121.
- Thomson, N. R., et al. (2017). Midlatitude ionospheric D region: height, sharpness, and solar zenith angle. J. Geophys. Res. Space Phys. 122, 8933–8946.
- Thomson, N. R., Clilverd, M. A., and Rodger, C. J. (2018). Quiet daytime Arctic ionospheric D region. J. Geophys. Res. Space Phys. 123, 9726–9742.
- Wait, J. R., and Spies, K. P. (1964). Characteristics of the Earth-ionosphere waveguide for VLF radio waves. NBS Technical Note 300.
- Žigman, V., Grubor, D., and Šulić, D. (2007). D-region electron density evaluated from VLF amplitude time delay during X-ray solar flares. J. Atmos. Sol.-Terr. Phys. 69, 775–792.

Volume and page numbers of the 2016 and 2017 Thomson papers, and the Morfitt and Shellman report number, should be confirmed when the paper is written.
