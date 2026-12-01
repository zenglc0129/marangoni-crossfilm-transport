# Shear profile replay and planar parcel audit

The 11 matched shear and plug comparisons were replayed from the original initial conditions. Shared reference runs were reused across pairs. The only instrumentation change was to save the existing layer concentrations at the original output times. No frozen HDF5 or CSV was overwritten.

Across 19 archived run files, the largest absolute difference in the checked histories was 1.039e-11. The maximum relative liquid-mass and surfactant-mass errors were 7.640e-11 and 1.479e-12. The minimum stored concentration was 0.000e+00.

The profile range includes the stored layer values and interfacial concentration, divided by the thickness-weighted mean concentration. The RMS uses the finite-volume thickness weights. The original velocity and trajectory criteria were recomputed and verified against the archived flags.

| Region | States | Endpoint passes | Full-profile passes | Endpoint false passes | Joint passes using full profile |
| --- | ---: | ---: | ---: | ---: | ---: |
| All | 165 | 77 | 76 | 1 | 32 |
| Core_0p25rf | 55 | 38 | 38 | 0 | 15 |
| Mid_0p55rf | 55 | 32 | 32 | 0 | 14 |
| Rim_1p00rf | 55 | 7 | 6 | 1 | 3 |

## Planar outer parcel

The planar Pe = 100 case has zero radial diffusivity in the archived configuration. The archived 21.61% error at the primary threshold was reproduced. Re-evaluating the one-dimensional problem with 97 instead of 65 Chebyshev points changed the recovery time by less than 3 × 10⁻⁹. The two-dimensional radial refinements retain the original normal grid, time horizon, and output schedule.

| Radial cells | Finite-volume recovery time | Conditional spectral recovery time | Signed relative error |
| ---: | ---: | ---: | ---: |
| 256 | 3.85622 | 4.68938 | +21.61% |
| 512 | 3.89039 | 4.84776 | +24.61% |
| 1024 | 3.89597 | 4.80120 | +23.24% |

The original 69/72 count is retained. The refined runs are a separate sensitivity check. This test does not isolate errors from the normal finite-volume mesh, trajectory sampling, or the coupled discretisation.
