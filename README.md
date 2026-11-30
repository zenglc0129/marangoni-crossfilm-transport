# Marangoni cross-film transport

Research code and reproducibility evidence for *Thinning-induced recovery of cross-film transport in inertial Marangoni-driven liquid sheets*, by Liangcai Zeng and Guozhu Jia.

## Installation and verification

Use Python 3.11 and run these commands from the repository root.

```sh
python -m venv .venv
# Activate the virtual environment for your operating system.
python -m pip install numpy scipy pandas h5py numba sympy matplotlib pillow pyyaml
python tests/verify_evidence.py
python tests/verify_symbolic.py
python tests/run_spectral_checks.py
python scripts/run_paired_baseline.py --out-json _reproduced_outputs/paired.json
```

The integrity check reads the 42 archived benchmark records and verifies the SHA-256 manifest. Reproducibility reports document which results were regenerated from archived fields and which PDE cases were solved from initial conditions. Full historical campaign recovery requires additional external files listed in `docs/external_hdf5_inventory.csv`.

- `src/` contains the transport and hydrodynamic solvers.
- `scripts/` contains the paired baseline and plotting entry points.
- `tests/` contains the 42-case spectral suite, symbolic checks and the 42-case spectral suite, symbolic checks and the evidence and integrity checker.
- `configs/` contains the 27 frozen configurations.
- `data/` contains derived summaries and selected benchmark fields. Original experimental videos and trajectory archives are excluded.
- `figures/` contains the final Word-edition SVG figures. The archived plotting scripts regenerate scientific plots using the archived layout.
- `docs/` and `reproduction_reports/` describe provenance and the scope of the V5.1 and V5.1.1 checks.

The four-case L6 holdout is exploratory. The paired median recovery-time error is 3.82%, compared with 16.01% for L4 and 2.20% for conditional L5. The maximum L6 outer-parcel error is 28.44%.

## Submission tables and figure 6

- [Table 4](data/derived/manuscript_table4.csv) records the submission values alongside the unrounded inputs. The two last-digit display differences are the S14S lens threshold-front prefactor (1.310, raw 1.3094953425) and the S8S bare-bulk plug gradient-front prefactor (3.434, raw 3.4334979080).
- [Table S7(a)](data/derived/manuscript_table_s7a.csv) reports three matched similarity comparisons and a separate near-zero-Péclet check. The original H01 audit CSV remains a historical record. The submission CSV records the actual Péclet number (0.001), and the same-parameter depth-averaged terminal errors (0.018% for minimum thickness and 0.051% for front radius). Blank BVP entries indicate unmatched configurations.
- The Figure 6 SVG is the asset embedded in the Word submission. The [plotting code](scripts/plot/build_jfm_figures.py) generates PDF and SVG versions using the high-resolution PDE and history-based estimate in panel (b). Table S4 reports the same-grid L6 comparison.

Licence terms are pending author confirmation. See `CITATION.cff` for citation metadata.
