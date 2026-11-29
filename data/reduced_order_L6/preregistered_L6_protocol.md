# Pre-Registered Self-Consistent Reduced-Order Model (`L6`) Protocol (FROZEN BEFORE EXECUTION)

- **Freeze Timestamp:** `2026-11-29T06:26:00+09:00` (STRICTLY PRIOR to writing or executing `l6_solver.py`)
- **Work Package:** `H02 / H03` (`D3-B` dev + `D4-B` blind holdout)
- **Hard V3 Run-Count Cap (§12):** **Total new simulation runs `<= 8` (4 dev + 4 blind holdout, including any failures)**.

---

## 1. Mathematical Formulation of `L6` (Zero Target-PDE Leakage)

Unlike `L1–L4` (which use uncoupled $\mathrm{Pe}_\perp = 0$ depth-averaged thickness $h_{\mathrm{DA}}(t)$, incurring `30.44%–46.80%` error) and `L5` (which conditions on the target 2D PDE thickness history $h_p(t)$), **`L6` is a fully self-consistent *a priori* coupled transport–hydrodynamics reduced-order model**:
- It evolves the radial shallow-sheet hydrodynamics $(\tilde{h}(r,t), \bar{u}(r,t), \theta(r,t))$ coupled **live** to a **low-dimensional conservative boundary-layer-stretched cross-film representation** of $N_z^{\mathrm{red}} \in \{2, 3, 4\}$ layers on $s \in [0, 1/2]$ (as explicitly permitted by V3 §7.2: *"可选择直接使用少量保守厚度离散单元作为替代闭合，不必为了形式上的 Fourier 模态而牺牲正性或稳定性"*).
- By using Backward Euler $M$-matrix cross-film steps on $N_z^{\mathrm{red}}$ stretched layers coupled to the conservative radial FV/BDF hydrodynamics, `L6` guarantees:
  1. **Zero target-PDE input:** Only initial/boundary conditions and dimensionless parameters $(j, \mathcal{M}_0, \mathrm{Re}_0, \mathrm{Bi}, \Lambda_d, \mathrm{La}, A_F, \mathrm{Pe}_\perp)$ are supplied; $h_p(t), q_w(t), \theta(t)$ are computed purely *a priori*.
  2. **Unconditional positivity ($\min\hat{c} \ge 0$) and machine-precision conservation ($\le 10^{-10}$)** without clipping.
  3. **Reduced normal DOFs ($5\times\text{--}10\times$ fewer cross-film state variables than $N_z=20$)**, with radial bulk advection cost scaling linearly in $N_z^{\mathrm{red}}$.

---

## 2. Frozen Development vs Blind Holdout Design (`4 + 4 = 8` Runs Total)

### Development Set (`L6-DEV-01..04`, `D3-B`, 4 runs on canonical `S2A_pe_1e4`)
All 4 dev runs match exact archived reference `data/simulations/omega_runs/S2A_pe_1e4.h5` (`j=1, M=1, Re=20, Bi=10, Lambda_d=0.05, La=2, A_F=1.787, Pe_perp=10000, Nr=256, R_max=220, t_end=200, Nz_ref=20`):
- `L6-DEV-01`: $N_z^{\mathrm{red}} = 1$ (coupled single-layer/DA sanity limit — expected to reproduce L4 early-thinning bias)
- `L6-DEV-02`: $N_z^{\mathrm{red}} = 2$ (2-layer conservative stretched boundary-layer closure)
- `L6-DEV-03`: $N_z^{\mathrm{red}} = 3$ (3-layer conservative stretched closure)
- `L6-DEV-04`: $N_z^{\mathrm{red}} = 4$ (4-layer conservative stretched closure)

**Frozen Selection Rule (locked before running dev):** Select the **smallest** $N_z^{\mathrm{red}} \in \{2, 3, 4\}$ that achieves (i) $|\Delta\tilde{t}_{\mathrm{rec}}|/\tilde{t}_{\mathrm{rec}} \le 5\%$ on `S2A_pe_1e4` at $r_0=0.20$ and $r_0=0.40$ ($\varepsilon=0.05$), (ii) early-time thickness error $|h_{\mathrm{L6}}(0,5) - h_{\mathrm{ref}}(0,5)|/h_{\mathrm{ref}}(0,5) \le 10\%$ (versus $7.2\text{--}8.3\times$ DA error), (iii) $\min\hat{c} \ge 0$ and mass/surfactant error $\le 10^{-10}$. Freeze that single $N_z^{\mathrm{red}}$ for all 4 holdout runs with **zero tuning**.

### Blind Holdout Set (`L6-HOLD-01..04`, `D4-B`, 4 untouched archived high-res `.h5` references)

| Run ID | Reference `.h5` Archive | $j$ | $\mathrm{Pe}_\perp$ | $\Lambda_d$ | $\mathrm{Bi}$ | $R_{\max}$ | Physical Generalisation Axis |
|---|---|---:|---:|---:|---:|---:|---|
| `L6-HOLD-01` | `data/simulations/omega_runs/S2A_pe_3e4.h5` | 1 | $3\times 10^4$ | 0.05 | 10.0 | 220 | Higher $\mathrm{Pe}_\perp$ ($3\times$, experimental regime) |
| `L6-HOLD-02` | `research_omega_iv/results/recovery_runs/RecA_Ld0p01_pe1e4.h5` | 1 | $10^4$ | 0.01 | 10.0 | 240 | $5\times$ higher bulk capacity ($\mathcal{C}=100$) |
| `L6-HOLD-03` | `research_omega_iv/results/recovery_runs/RecB_j0_pe1e4.h5` | 0 | $10^4$ | 0.05 | 10.0 | 150 | **Planar geometry** ($j=0$, $\beta=2/3$) |
| `L6-HOLD-04` | `research_omega_iv/results/recovery_runs/RecC_Bi0p2_pe1e4.h5` | 1 | $10^4$ | 0.05 | 0.2 | 180 | **Slow finite-rate kinetics** ($\mathrm{Bi}=0.2$) |

---

## 3. Pre-Registered Acceptance Metrics (§7.4) & Fallback Rule

For every holdout run, compute (no outlier exclusions):
1. Relative error in parcel recovery time $|\tilde{t}_{\mathrm{rec}}^{\mathrm{L6}} - \tilde{t}_{\mathrm{rec}}^{\mathrm{ref}}|/\tilde{t}_{\mathrm{rec}}^{\mathrm{ref}}$ at $r_0=0.20$ and $r_0=0.40$ ($\varepsilon=0.05$; target: median $\le 10\%$, max $\le 20\%$);
2. Centre-connected homogenised core boundary error $|R_{\mathrm{PDE}}^{\mathrm{L6}}/r_f - R_{\mathrm{PDE}}^{\mathrm{ref}}/r_f|$ (target: median $\le 5\%$);
3. Early-time thickness throttling ratio $h_{\mathrm{L6}}(0,5)/h_{\mathrm{ref}}(0,5)$ (comparing against the $7.2\text{--}8.3\times$ uncoupled DA failure);
4. Interfacial flux / subsurface concentration $c_s$ & surface tension gradient error;
5. Mass & surfactant conservation ($\le 10^{-10}$), strict positivity ($\min\hat{c} \ge 0$), and wall-clock runtime / DOF savings vs $N_z = 20$.

**Honest Fallback Rule:** If any holdout run fails positivity/conservation or if holdout median recovery error exceeds `10%`, do **not** claim L6 passes Gate P; report all errors transparently and retain conditional L1–L5 framing in the Abstract and Conclusions.
