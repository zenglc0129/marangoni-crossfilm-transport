# Figure and data guide

Run `python scripts/rebuild_figures.py` from the repository root. The corresponding finished files use the same figure numbering under [figures/reference](../figures/reference) and [figures/editable](../figures/editable). Each plotting function below lives in [scripts/figures](../scripts/figures).

The table gives basenames for the principal source files. They are unique within the indicated data folders or are documented copies of the same reference. The plot functions specify filters, normalization, interpolation and panel lettering.

| Figure | What is plotted | Plot function or script | Main inputs under `data/` |
| --- | --- | --- | --- |
| 1 | Sheet simulation, core and front profiles, model checks and published front trajectories | `sheet_roadmap.py`, `mainline_panels.extract` | B03 high-resolution HDF5 field at dimensionless time 50. The [archived values](../data/figure1_source.csv) for the `a/t50`, `b/core` and `b/front` series supply the two plotted panels. The 165 checked states are in `shear_full_profile_replay_165states.csv`, and the counts of published records and conditions are in `bootstrap_630.json`. |
| 2 | Liquid-sheet geometry and coordinates | `plot_schematics.geometry` | Construction in plotting code |
| 3 | Eshima benchmark, convergence and rim diagnostic | `plot_main.figure3` | `h01_eshima_benchmark.csv`, H01 and S1 fields in `hdf5_key_benchmarks/figure_references/`, `grid_time_convergence.csv`, `h07_h08_rim_asym_audit.csv` |
| 4 | Transport tests and memory truncation | `plot_main.figure4` | Independent spectral solver, `t01_t03_t07_metrics.csv`, `t04_memory_truncation.csv` |
| 5 | General thinning exponent and kinetic response | `plot_main.figure5` | `t02_general_beta.csv`, `t05_t06_bi_phi_audit.csv` |
| 6 | Recovery-time scaling and interaction dependence | `plot_main.figure6` | `pe_scaling.csv`, `pe_scaling_slopes.csv`, `af_phi_check.csv` |
| 7 | High-resolution field and local scales | `plot_main.figure7` | B03 field in `hdf5_key_benchmarks/figure_references/`, `grid_time_convergence.csv`, `h04_local_scales.csv` |
| 8 | Thinning and closure errors on paired cases | `plot_main.figure8` | `hdf5_key_benchmarks/l6_references/`, `l6_outputs/` in the same folder, `g4_level_comparison_detail.csv`, `l6_holdout_results.csv`, [paired results](../reproduction_reports/V5.1.1_paired_L4_L5_L6.csv) |
| 9 | Flux imbalance, shear intensity and tier pass rates | `plot_main.figure9` | `c_error_budget_and_regime_map.csv` |
| 10 | Experimental spreading exponents and predictive comparisons | `plot_main.figure10` | `bootstrap_630.json`, `e02_paired_bootstrap_summary.csv`, `e02_paired_bootstrap_loco.json` |
| 11 | Front trajectories, conserved inventory and virtual thickness | `plot_main.figure11` | `e03_front_trajectories.csv`, `e01_e03_conserved_2x2_and_traces.csv`, `e04_dual_path_virtual_thickness.csv` |
| S1 | Truncation of transport memory and forcing asymmetry | `plot_supplement.memory` | `t04_memory_truncation.csv`, `asymmetry.csv` |
| S2 | Local scales and spatial refinement | `plot_supplement.shallow_scales` | `h04_local_scales.csv`, `fig4_panel_a_grid_refinement.csv` |
| S3 | Four-layer development and holdout results | `plot_supplement.reduced_order` | `l6_dev_results.csv`, `l6_holdout_results.csv` |
| S4 | Front definitions, trajectories and experimental comparison | `plot_supplement.fronts` | `e03_front_trajectories.csv`, `e04_dual_path_virtual_thickness.csv`, `exp_21cases_summary.csv`, `e01_e03_conserved_2x2_and_traces.csv` |
| S5 | Thick and thinned parcel schematic | `plot_supplement.mixing` | Construction in plotting code |
| S6 | Full-profile test and rim counterexample | `plot_supplement.profile` | `shear_full_profile_replay_165states.csv`, `rim_false_pass_profile.csv`. Regenerate both tables with `scripts/replay_profiles.py`. |
| Graphical abstract | Axisymmetric sheet cutaway with interface-to-depth-mean concentration ratios at the core (1.00) and front (0.41) | `graphical_abstract.py` | Re-samples the B03 field at the radii listed in the [surface-section data](../data/figure1_surface_section.csv). Thickness is magnified in the perspective view. |
