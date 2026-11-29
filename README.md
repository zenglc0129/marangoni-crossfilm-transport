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

Licence terms are pending author confirmation. See `CITATION.cff` for citation metadata.
