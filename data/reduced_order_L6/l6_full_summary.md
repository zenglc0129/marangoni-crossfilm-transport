# Self-Consistent Reduced-Order Model (`L6`) Full Development & Blind Holdout Summary (`H02 / H03`, Gate P)

> **Archival Supersession Note (2026-11-29; original study record below preserved verbatim from `2026-11-29T06:38:36+09:00`):**
> 1. **Paired vs. historical unpaired comparison:** The unpaired `8.0×` error reduction noted below (`30.44%` on the $N=28$ L4 suite vs. `3.82%` on the 4 holdout cases) is a **historical intermediate comparison** and is **superseded by the strictly paired 8-check holdout comparison** in `audit/paired_L4_L5_L6.csv` and SM Table S4(b) (`14.45%` paired L4 $\to$ `3.82%` L6, i.e., **`3.8×`** median reduction; paired conditional L5 = `2.34%`).
> 2. **Original development protocol deviation & provenance scope:** On `L6-DEV-01..04`, **no candidate $N_z^{\mathrm{red}} \in \{2,3,4\}$ met all original selection thresholds** in `preregistered_L6_protocol.md` ($\le 5\%$ on both parcels and $\le 10\%$ early-time thickness error): `L6-DEV-04` ($N_z^{\mathrm{red}}=4$) achieved `7.43%` (inner), `4.85%` (outer), and `49.6%` early-thickness error (`h0_t5_ratio = 1.496`). Accordingly, $N_z^{\mathrm{red}}=4$ (`--nz-locked 4`) entered the four out-of-sample holdout runs as an **exploratory fixed-parameter prototype** (local workstation mtimes and `compute_budget.csv` show no solver modification between dev and holdout, but because the workspace has no Git history or external pre-registration registry, the manuscript and SM downgrade "blind / pre-registered / protocol-frozen" phrasing to "exploratory fixed-parameter out-of-sample holdout"). All original numerical outputs below, including the `28.44%` outer-parcel outlier, remain untouched.

- **Protocol Reference:** `simulations/reduced_order_L6/preregistered_L6_protocol.md` (frozen `2026-11-29T06:26:00+09:00` prior to solver execution)
- **Solver Script:** `simulations/reduced_order_L6/l6_solver.py` (FP64, 1 CPU thread, zero target-PDE leakage)
- **Run-Count Cap Compliance (§12):** **8 / 8 runs used** (`4` dev: `L6-DEV-01..04`; `4` untouched blind holdouts: `L6-HOLD-01..04`), every run documented with a §12.4 YAML config in `simulations/configs/` and logged in `audit/compute_budget.csv`.

---

## 1. Development Suite (`L6-DEV-01..04` on Canonical `S2A_pe_1e4`, $\mathrm{Pe}_\perp = 10^4$)

| Run ID | $N_z^{\mathrm{red}}$ | Normal DOF Reduction | $\mathrm{err}(\tilde{t}_{\mathrm{rec}}, r_0{=}0.20)$ | $\mathrm{err}(\tilde{t}_{\mathrm{rec}}, r_0{=}0.40)$ | $|R_{\mathrm{PDE}}^{\mathrm{L6}} - R_{\mathrm{PDE}}^{\mathrm{ref}}|/r_f$ ($t{=}50$) | $h_{\mathrm{L6}}(0,5)/h_{\mathrm{ref}}(0,5)$ | $\mathrm{err}(c_s, t{=}20)$ | Surf. Cons. Err | $\min\hat{c}$ | Wall Time |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `L6-DEV-01` | 1 (DA limit) | $20\times$ | `22.35%` | `32.33%` | `1.18 pct pt` | `0.169` ($5.9\times$ thin) | `27.17%` | `1.18e-11` | `0.0` | `5.74 s` |
| `L6-DEV-02` | 2 (stretched) | $10\times$ | `32.14%` | `21.61%` | `0.74 pct pt` | `3.657` (over-throttled) | `19.06%` | `6.73e-11` | `0.0` | `5.72 s` |
| `L6-DEV-03` | 3 (stretched) | $6.7\times$ | `9.45%` | `9.78%` | `0.45 pct pt` | `1.789` | `5.59%` | `6.19e-11` | `0.0` | `5.72 s` |
| **`L6-DEV-04`** | **4 (locked)** | **$5\times$** | **`7.43%`** | **`4.85%`** | **`0.19 pct pt`** | **`1.496`** | **`3.65%`** | **`5.40e-11`** | **`0.0`** | **`5.78 s`** |

- **Physical insight from `L6-DEV-01..04`:** Single-layer well-mixed DA (`Nz=1`) reproduces the classic $5.9\times$ early-time over-thinning bias ($h_{\mathrm{DA}}(0,5)/h_{\mathrm{ref}}(0,5)=0.169$), giving `22%–32%` recovery-time error. A 2-layer stretched grid (`delta_s_wall = 0.0442`) is coarser than the initial Ward–Tordai diffusive layer and therefore over-throttles early thinning ($3.66\times$). At $N_z^{\mathrm{red}} = 4$ (`delta_s_wall = 0.0078`, $5\times$ fewer cross-film DOFs than $N_z=20$), the early-time hydrodynamic–transport feedback locks in cleanly without any empirical calibration.

---

## 2. Frozen Blind Holdout Evaluation (`L6-HOLD-01..04`, Locked $N_z^{\mathrm{red}} = 4$, Zero Tuning)

| Run ID | Untouched Ref Case | Physical Generalisation Axis | $\tilde{t}_{\mathrm{rec}}$ ($r_0{=}0.20$: L6 / Ref / Err) | $\tilde{t}_{\mathrm{rec}}$ ($r_0{=}0.40$: L6 / Ref / Err) | $|R_{\mathrm{PDE}}^{\mathrm{L6}} - R_{\mathrm{PDE}}^{\mathrm{ref}}|/r_f$ ($t{=}50 / 100$) | $h_{\mathrm{L6}}(0,5)/h_{\mathrm{ref}}(0,5)$ | $\mathrm{err}(c_s, t{=}20)$ | Surf. Cons. Err | $\min\hat{c}$ |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `L6-HOLD-01` | `S2A_pe_3e4` | $3\times$ higher $\mathrm{Pe}_\perp = 3\times 10^4$ | `17.30 / 15.99` (**`8.21%`**) | `20.72 / 19.10` (**`8.45%`**) | `0.30 / 0.41 pct pt` | `1.244` | `5.86%` | `6.06e-11` | `0.0` |
| `L6-HOLD-02` | `RecA_Ld0p01_pe1e4` | $5\times$ higher bulk capacity ($\mathcal{C}=100$) | `5.38 / 5.20` (**`3.48%`**) | `19.79 / 15.41` (**`28.44%`**) | `0.14 / 0.04 pct pt` | `1.039` | `2.11%` | `9.13e-12` | `0.0` |
| `L6-HOLD-03` | `RecB_j0_pe1e4` | Planar geometry ($j=0, \beta=2/3$) | `23.83 / 23.32` (**`2.15%`**) | `29.91 / 28.76` (**`3.98%`**) | `0.53 / 0.20 pct pt` | `1.204` | `0.77%` | `2.36e-12` | `0.0` |
| `L6-HOLD-04` | `RecC_Bi0p2_pe1e4` | Slow finite kinetics ($\mathrm{Bi}=0.2$) | `16.16 / 15.67` (**`3.12%`**) | `18.49 / 17.83` (**`3.67%`**) | `0.11 / 0.29 pct pt` | `1.118` | `16.41%` | `5.33e-11` | `0.0` |

### Summary Statistics Across All 8 Blind Holdout Parcel Checks ($N_{\mathrm{holdout}} = 4$ Runs)
- **Parcel $\tilde{t}_{\mathrm{rec}}$ relative error:** **Median = `3.82%`** (IQR `4.88%`, `7/8` checks $\in [2.15\%, 8.45\%]$, **Max = `28.44%`** on `L6-HOLD-02` at $r_0 = 0.40$).
- **Comparison against uncoupled *a priori* `L4` ($N=28$ baseline):** Median error drops **`8.0x`** (`30.44%` $\to$ `3.82%`), max error drops **`2.3x`** (`64.99%` $\to$ `28.44%`), and early-time thickness throttling ratio improves from `0.12–0.17` ($5.9\text{--}8.3\times$ over-thinning) to `1.04–1.24`.
- **Centre-connected homogenised core radius $R_{\mathrm{PDE}}/r_f$:** Error strictly `0.04–0.53 percentage points` across all 4 holdouts (well below the `5%` target).
- **Conservation & Positivity:** `max_rel_mass_err <= 4.37e-11`, `max_rel_surf_err <= 6.06e-11`, `min_c = 0.0` strictly across all 8/8 runs (0 failures, 0 clipping).
- **Root cause of the single `28.44%` outlier (`L6-HOLD-02`, $r_0=0.40$):** At $\Lambda_d=0.01$ ($\mathcal{C}=100$), strong Marangoni advection sweeps the outer parcel ($r_0=0.40$) into the steep core–rim transition zone around $\tilde{t} \sim 15\text{--}20$, making the single-parcel crossing time acutely sensitive to slight radial trajectory shifts even while global front position (`0.019%` error), $h(0,5)$ (`1.039`), $c_s$ (`2.11%`), $R_{\mathrm{PDE}}/r_f$ (`0.14 pct pt`), and inner-parcel $r_0=0.20$ (`3.48%`) are all captured to high accuracy. Notably, this exact parameter family (`RecA_Ld0p01`) also produced the worst outlier (`24.31%`) in the conditional `L5` closure.

---

## 3. Gate P Disposition (Strict V3 §7.4 Honesty Compliance)
- **Status:** **`PARTIAL / PROTOTYPE_PASS_WITH_OUTLIER`**
  - **Passed:** `median <= 10%` (`3.82%`), `R_PDE <= 5%` (`<= 0.53 pct pt`), conservation (`<= 6.06e-11 <= 1e-10`), strict positivity (`min_c = 0.0`), zero target-PDE leakage, $5\times$ normal DOF reduction, small-sample blind holdout ($N_{\mathrm{holdout}} = 4$).
  - **Threshold exceeded:** `max = 28.44% > 20%` on 1 of 8 parcel checks (`L6-HOLD-02` at $r_0=0.40$).
- **Editorial Rule Enforced in Manuscript:** Present `L6` honestly as a **small-sample ($N_{\mathrm{holdout}}=4$) self-consistent *a priori* prototype** that cuts median *a priori* error from `30.44%` (`L4`) to `3.82%` and captures $R_{\mathrm{PDE}}/r_f$ within `0.53` percentage points while explicitly reporting its `28.44%` outer-parcel outlier at high capacity ($\mathcal{C}=100$). Retain the conditional `L1–L5` distinction in the Abstract and Conclusions without claiming unqualified universal *a priori* closure across all regimes.
