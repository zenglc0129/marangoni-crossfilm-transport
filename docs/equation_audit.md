# Mathematical & Governing-Equation Audit (`equation_audit.md`)

- **Audit ID:** `D2-A` (symbolic verification `simulations/verification/sympy_operator_audit.json`, SymPy `1.14.0`, NumPy `2.4.6`, wall clock `3.40 s`, `OMP_NUM_THREADS=1`)
- **Code Audited:** `src/solver/imce_solver.py`, `src/solver/imce_transmembrane_2d.py`, `src/solver/transmembrane_1d.py`, `research_omega_v/src/shear_coupled_2d.py`, `runs/PRL_120h_20261127/pde/s8s_s14s_2x2_shear_ic.py`, `runs/PRL_120h_20261127/reference/independent_solver.py`
- **Coverage:** Audit items **A01–A05, A10, A13, A14, A17, A19, A21**.

---

## 1. Unified Scales, Factors of 2/4 & Governing Equations (`A01`) — `PASS`

All governing equations use **full sheet thickness** $h(r,t)$ between symmetric free surfaces $z=\pm h/2$, stretched normal coordinate $s = z/h \in [-1/2, 1/2]$ (symmetric computational half-domain $s \in [0, 1/2]$), and geometry index $j\in\{0\text{ (planar)}, 1\text{ (axisymmetric)}\}$:

1. **Characteristic Scales:**
   $$\mathcal{L} = \sqrt{\frac{4 r_d^3}{3 h_i}}, \qquad \mathcal{T} = \sqrt{\frac{\rho h_i \mathcal{L}^2}{\Delta\Sigma_0}}, \qquad \epsilon_0 = \frac{h_i}{\mathcal{L}}.$$
   - Full-thickness vs half-thickness diffusion timescale ratio: $\tau_{D,\mathrm{full}}/\tau_{D,1/2} = h_i^2/(h_i/2)^2 = 4$ (verified identically; lowest symmetric Neumann eigenvalue on $[-1/2, 1/2]$ is $4\pi^2$ vs asymmetric $\pi^2$, exact ratio `4`).
   - Dimensionless parameter identities (all algebraically verified with zero residual):
     $$\mathrm{Pe}_{\nu,\perp} = \mathrm{Re}_0\,\epsilon_0^2 = \frac{\mathrm{Pe}_\perp}{\mathrm{Sc}}, \qquad \mathrm{Pe}_b = \frac{\mathrm{Pe}_\perp}{\epsilon_0^2}, \qquad \mathcal{C} = \frac{h_i c_0}{2\Gamma_\infty} = \frac{\mathrm{La}}{2\Lambda_d}, \qquad \mathcal{I}^{(1)} = \frac{h_i c_0}{2\Gamma_0} = \frac{\mathcal{C}}{\theta_0}.$$
2. **Hydrodynamics Implemented in `imce_transmembrane_2d.py` & `shear_coupled_2d.py`:**
   - Mass conservation: $\partial_{\tilde{t}}\tilde{h} + \tilde{r}^{-j}\partial_{\tilde{r}}(\tilde{r}^j \tilde{h}\bar{u}) = 0$.
   - Depth-averaged momentum (including capillary pressure, Trouton extensional viscosity, two-interface Marangoni stress factor of `-2` since $\Pi = \Sigma_c - \sigma$, and $U_2$ Reynolds stress $\overline{u^2} = \bar{u}^2 + U_2^2/180$, verified residual `0` for both $j=0$ and $j=1$):
     $$\partial_{\tilde{t}}(\tilde{h}\bar{u}) + \tilde{r}^{-j}\partial_{\tilde{r}}\!\left[\tilde{r}^j \tilde{h}\!\left(\bar{u}^2 + \tfrac{1}{180}U_2^2\right)\right] = -2\,\partial_{\tilde{r}}\hat{\Pi} + \frac{\tilde{h}}{2\mathcal{M}_0}\partial_{\tilde{r}}\kappa + \frac{4}{\mathrm{Re}_0}\!\left[\partial_{\tilde{r}}\!\left(\tilde{h}\tilde{r}^{-j}\partial_{\tilde{r}}(\tilde{r}^j\bar{u})\right) - \frac{j}{2}\frac{\bar{u}}{\tilde{r}}\partial_{\tilde{r}}\tilde{h}\right],$$
     where $\kappa = \tilde{r}^{-j}\partial_{\tilde{r}}(\tilde{r}^j \partial_{\tilde{r}}\tilde{h})$, $\hat{\Pi}(\theta) = [-\ln(1-\theta) - \tfrac{1}{2}A_F\theta^2]/\mathrm{Ma}_{\mathrm{scale}}$ ($A_F < 4$).
   - Symmetric quadratic shear mode $u = \bar{u} + U_2(s^2 - 1/12)$: surface slip $u_s = \bar{u} + U_2/6$; exact continuity vertical velocity $\tilde{h}\dot{s} = \tilde{r}^{-j}\partial_{\tilde{r}}(\tilde{r}^j\tilde{h}U_2)\,s(\tfrac{1}{12} - \tfrac{1}{3}s^2)$ (residual `0`); Galerkin projection with $\partial_s u|_{1/2} = -\mathrm{Pe}_{\nu,\perp}\tilde{h}\partial_{\tilde{r}}\hat{\Pi}$ yields viscous relaxation rate $60/(\mathrm{Pe}_{\nu,\perp}\tilde{h}^2)$ (ratio $60/(4\pi^2) = 1.5198$ vs exact lowest Neumann mode $4\pi^2 = 39.4784$; two-mode $U_2+U_4$ eigenvalues are $39.7649$ and $380.2351$, reducing first-mode rate error to $0.73\%$).
3. **Interfacial Sorption Sign & Factor-of-2 Matching:**
   - Dimensional flux $J = k_d\Gamma_\infty[(c_s/c_{1/2})(1-\theta) - \theta e^{-A_F\theta}] > 0$ denotes **bulk-to-interface** adsorption.
   - Surface advection-sorption: $\partial_{\tilde{t}}\theta + \tilde{r}^{-j}\partial_{\tilde{r}}(\tilde{r}^j u_s \theta) = \mathrm{Bi}[\mathrm{La}\,\hat{c}_s(1-\theta) - \theta e^{-A_F\theta}]$.
   - Half-domain diffusive wall flux $q_w := -\partial_s \hat{c}|_{1/2} = \frac{\mathrm{Pe}_\perp \tilde{h}\,\mathrm{Bi}}{2\mathcal{C}}[\mathrm{La}\,\hat{c}_s(1-\theta) - \theta e^{-A_F\theta}]$ satisfies $\mathrm{d}\bar{c}/\mathrm{d}\tau_\perp = -2 q_w$, matching the two interfaces $\pm h/2$ with zero residual.

---

## 2. Full Stretched-Coordinate Laplacian & Tilted Normal Boundary Flux (`A02`, `A13`) — `PASS`

With $\mathcal{D}_r = \partial_{\tilde{r}}|_s - s(\tilde{h}_{\tilde{r}}/\tilde{h})\partial_s$, SymPy verifies (residual `0` in both non-conservative and conservative divergence forms) that the full Fickian Laplacian in $(\tilde{r}, s)$ is:
$$\frac{1}{\mathrm{Pe}_\perp}\left[\frac{1 + \epsilon_0^2 s^2 \tilde{h}_{\tilde{r}}^2}{\tilde{h}^2}\partial_{ss}\hat{c} + \epsilon_0^2\!\left(\partial_{\tilde{r}\tilde{r}}\hat{c} + \frac{j}{\tilde{r}}\partial_{\tilde{r}}\hat{c}\right) - 2\epsilon_0^2 s\frac{\tilde{h}_{\tilde{r}}}{\tilde{h}}\partial_{\tilde{r}s}\hat{c} + \epsilon_0^2 s\!\left(\frac{2\tilde{h}_{\tilde{r}}^2}{\tilde{h}^2} - \frac{\tilde{h}_{\tilde{r}\tilde{r}} + (j/\tilde{r})\tilde{h}_{\tilde{r}}}{\tilde{h}}\right)\partial_s\hat{c}\right].$$
- **Audit Finding (`A13`):** The PRL SM statement attributing all neglected metric terms solely to $\mathcal{O}(\epsilon_0^2\tilde{h}_{\tilde{r}}^2)$ is incomplete. Four additional interior $\mathcal{O}(\epsilon_0^2)$ terms appear: pure radial diffusion, the mixed cross-derivative $-2\epsilon_0^2 s(\tilde{h}_{\tilde{r}}/\tilde{h})\partial_{\tilde{r}s}\hat{c}$, the nonlinear slope-advection term $+2\epsilon_0^2 s(\tilde{h}_{\tilde{r}}/\tilde{h})^2\partial_s\hat{c}$, and the radial thickness curvature term $-\epsilon_0^2 (s/\tilde{h})(\tilde{h}_{\tilde{r}\tilde{r}} + \frac{j}{\tilde{r}}\tilde{h}_{\tilde{r}})\partial_s\hat{c}$.
- **Exact Tilted Normal Boundary Condition at $s = \pm 1/2$:**
  $$\mathbf{n}_\pm \cdot \nabla\hat{c} = \frac{1}{\sqrt{1 + \frac{1}{4}\epsilon_0^2 \tilde{h}_{\tilde{r}}^2}}\left[\pm\frac{1}{\tilde{h}}\partial_s\hat{c} - \frac{1}{2}\epsilon_0^2 \tilde{h}_{\tilde{r}}\mathcal{D}_r\hat{c}\right]_{s=\pm 1/2} = -\frac{\mathrm{Pe}_\perp \mathrm{Bi}}{2\mathcal{C}}\!\left[\mathrm{La}\,\hat{c}_s(1-\theta) - \theta e^{-A_F\theta}\right],$$
  showing that keeping non-small $\epsilon_0\tilde{h}_{\tilde{r}}$ in the interior operator without the tangential gradient $-\tfrac{1}{2}\epsilon_0^2\tilde{h}_{\tilde{r}}\partial_{\tilde{r}}\hat{c}$ and arclength Jacobian $\sqrt{1+\tfrac{1}{4}\epsilon_0^2\tilde{h}_{\tilde{r}}^2}$ is boundary-inconsistent. Quantitative magnitudes of every omitted term are audited in `H04` (`h04_local_scales.csv`).

---

## 3. Fourier–Duhamel Memory Integral, Bounds & Capacity Factor (`A03`, `A04`, `A05`) — `PASS`

1. **Exact Memory Kernel & Bound Clarification (`A03`):**
   $$\bar{c}(\tau_\perp)\,\delta(\tau_\perp) = 2\sum_{n\text{ odd}} a_n(0)e^{-4n^2\pi^2\tau_\perp} + \int_0^{\tau_\perp} K(\tau_\perp - \xi)\,q_w(\xi)\,\mathrm{d}\xi, \qquad K(v) = 8\sum_{n\text{ odd}} e^{-4n^2\pi^2 v}.$$
   Since $\int_0^\infty K(v)\,\mathrm{d}v = 1/4$, for $\bar{c}(\tau_\perp) > 0$:
   $$|\delta(\tau_\perp)| \le \frac{2\|a(0)\|_{\ell^1}}{\bar{c}(\tau_\perp)}e^{-4\pi^2\tau_\perp} + \frac{1}{4\bar{c}(\tau_\perp)}\sup_{0\le\xi\le\tau_\perp}|q_w(\xi)|.$$
   - **Clarification:** This bounds the mid-to-surface difference $|\delta| = |\hat{c}_{\mathrm{mid}}-\hat{c}_s|/\bar{c}$, **not** the full-profile $L^\infty$ deviation $\|\hat{c}-\bar{c}\|_\infty/\bar{c}$ (for the quasi-steady parabola, $|\hat{c}_s - \bar{c}| = q_w/6$ while $|\hat{c}_{\mathrm{mid}} - \bar{c}| = q_w/12$, summing to $q_w/4$).
   - **Slow-Forcing Moments (SymPy exact):** $M_0 = 1/4$, $M_1 = -1/192$, $M_2 = +1/7680$, $M_3 = -17/5160960$, giving $\delta = q_w/(4\bar{c}) - q_w'/(192\bar{c}) + q_w''/(7680\bar{c}) + \cdots$.
2. **Equilibrium vs Dynamic Capacity Factor (`A04`):**
   - Under local parcel conservation $M_p = \bar{c} + \theta/(\mathcal{C}\tilde{h}) = \mathrm{const}$ and Frumkin equilibrium $\mathrm{La}\,\bar{c} = F(\theta) = \frac{\theta}{1-\theta}e^{-A_F\theta}$, differentiating gives $-\mathrm{d}\ln\bar{c}/\mathrm{d}\tilde{t} = e\,\Phi_{\mathrm{eq}}$ with
     $$\Phi_{\mathrm{eq}}(\theta,\tilde{h}) = \frac{1 - A_F\theta(1-\theta)}{(1-\theta)\!\left[1 + \frac{\tilde{h}}{2\Lambda_d}F'(\theta)\right]} \quad (\text{SymPy residual } 0).$$
   - For finite $\mathrm{Bi}$ or strong stratification, define the diagnostic $\Phi_{\mathrm{dyn}} := -(e\bar{c})^{-1}\mathrm{d}\bar{c}/\mathrm{d}\tilde{t}$ (valid when $e,\bar{c}$ are bounded away from zero). $\Phi_{\mathrm{dyn}}$ requires the evolving solution and is strictly distinguished from the equilibrium prediction $\Phi_{\mathrm{eq}}$.
3. **General Power-Law Recovery Conditions (`A05`):**
   - For $\tilde{h}_p \sim H\tilde{t}^{-\beta}$, $\tau_\perp \sim \tilde{t}^{2\beta+1}/[(2\beta+1)\mathrm{Pe}_\perp H^2]$, giving kinematic invariant $K_{\mathrm{kin}} = \mathrm{Pe}_\perp \tilde{h}_p^2 e \tau_\perp = \beta/(2\beta+1)$ and conditional law $\delta/\Phi \sim \beta/[8(2\beta+1)\tau_\perp]$, yielding $\tilde{t}_{\mathrm{rec}} \sim [\beta\Phi H^2 \mathrm{Pe}_\perp/(8\varepsilon)]^{1/(2\beta+1)}$.
   - Strictly conditional on: (i) plug-like core with negligible shear/radial leakage; (ii) slow forcing ($\tau_\perp \gg (4\pi^2)^{-1}$); (iii) weak $\mathrm{Pe}_\perp$-variation of $H, \beta, \Phi_{\mathrm{rec}}$; and (iv) parcel remaining inside the thinning core (no rim capture).

---

## 4. Local Parcel Inventory Conservation (`A17`) — `PASS`

Integrating the full bulk transport equation over $s\in[-1/2, 1/2]$ and adding the two surface equations divided by $\mathcal{C}$ yields the exact local inventory balance (SymPy residual `0`):
$$\partial_{\tilde{t}}(\tilde{h}M_p) + \frac{1}{\tilde{r}^j}\partial_{\tilde{r}}(\tilde{r}^j\tilde{h}\bar{u}M_p) = -\frac{1}{\tilde{r}^j}\partial_{\tilde{r}}\!\left[\tilde{r}^j\!\left(\tilde{h}\overline{u'\hat{c}'} + \frac{u_s - \bar{u}}{\mathcal{C}}\theta - \frac{\tilde{h}}{\mathrm{Pe}_b}\overline{\mathcal{D}_r\hat{c}} - \frac{1}{\mathcal{C}\mathrm{Pe}_s}\partial_{\tilde{r}}\theta\right)\right].$$
- For the quadratic shear mode $U_2$ and quasi-steady concentration profile: $\overline{u'\hat{c}'} = -U_2 q_w / 180$ and $(u_s - \bar{u})\theta/\mathcal{C} = +U_2\theta/(6\mathcal{C})$.
- **Conclusion:** Global surfactant conservation does **not** guarantee local Lagrangian parcel conservation $M_p = \mathrm{const}$; local conservation holds only where shear-concentration covariance, interfacial slip flux, and radial diffusion are all negligible (satisfied in the homogenised core, violated in the sheared outer rim).

---

## 5. Forensics of `A10` (Biot-Number Contradiction), `A14` (Asymmetric Stress) & `A19` ($M$-Matrix Positivity)

1. **`A10` Root Cause — `BUG_IDENTIFIED_AND_RESOLVED`:**
   - Under bare-interface initial conditions ($\hat{c}(s,0)=1$, $\theta(0)=0$), small $\mathrm{Bi}$ throttles early adsorption flux $q_w \propto \mathrm{Bi}[\cdots]$. Consequently, in `independent_scaling.csv` ($\beta=1$, $\mathrm{Pe}_\perp=10^4$), peak stratification **decreases** monotonically as $\mathrm{Bi}$ decreases: $\delta_{\max} = 0.9383$ ($\mathrm{Bi}=50$) $\to 0.9105$ ($\mathrm{Bi}=10$) $\to 0.7538$ ($\mathrm{Bi}=1$) $\to 0.5496$ ($\mathrm{Bi}=0.2$).
   - The previous SM S1.3 sentence (*"At small Biot number ($\mathrm{Bi}\ll 1$), kinetic surface lag elevates peak $\delta$"*) was **inverted**. Small $\mathrm{Bi}$ instead prolongs surface kinetic disequilibrium and elevates the coupled recovery clock ($\tau_{\mathrm{PDE}} = 1.516$ at $\mathrm{Bi}=0.2$ vs $0.696$ at $\mathrm{Bi}=50$ in 2D PDE). Additionally, old `Fig. S1(c)` plotted the low-$\mathcal{C}$ mean concentration $\bar{c}_{\mathrm{rec}} \approx 1.17\times 10^{-3}$ on the same linear axis as $\delta_{\max}$; both errors are eliminated in JFM §5 and Fig. 5.
2. **`A14` Asymmetric Stress & `conserved_lens_top` Symmetry — `PASS (SCOPED)`:**
   - Even quadratic mode $U_2(s^2-1/12)$ satisfies $\partial_s u|_{+1/2} = -\partial_s u|_{-1/2}$, requiring $\partial_r\hat{\Pi}_+ = \partial_r\hat{\Pi}_-$. Unequal top/bottom stresses require an odd shear mode $U_1 s$ with $U_1 = -(h/2\mu)(\partial_r\Pi_+ - \partial_r\Pi_-)$ plus mid-surface deflection $\zeta(r,t)$ (cf. Eshima, Deike & Stone 2024).
   - Code audit of `s8s_s14s_2x2_shear_ic.py` confirms the 2D `conserved_lens_top` run solves on $s \in [0, 1/2]$ with $\partial_s\hat{c}|_0 = 0$; it is therefore a **symmetric near-surface-enriched lens** (symmetric at $z=\pm h/2$), NOT one-sided asymmetric deposition. True one-sided calculations in this manuscript are restricted to the 1D fixed-flux and 1D free-thinning cross-film analyses (Appendix C).
3. **`A19` Discrete $M$-Matrix Positivity — `PASS`:**
   - For the backward-Euler cell-centred FV discretisation with Robin wall flux ($\mathrm{Pe}_\perp=10^6, \mathrm{Bi}=10^3, \tilde{h}=0.01, N_z=20$), the matrix $I - \Delta t L$ has strictly positive diagonal, non-positive off-diagonals, and strict column/row diagonal dominance ($M$-matrix), guaranteeing $(I-\Delta t L)^{-1} \ge 0$ unconditionally (minimum entry $1.10\times 10^{-4} > 0$ at $\Delta t = 0.5$).
   - By contrast, Crank–Nicolson and TR-BDF2 Stage 1 violate non-negativity when $\Delta t$ exceeds the Bolley–Crouzeix step limits ($\Delta t_{\mathrm{CN}} = 0.0417$, $\Delta t_{\mathrm{TRBDF2}} = 0.0711$; minimum TR-BDF2 propagator entry $-0.706$ at $\Delta t = 0.5$, returning to $+1.31\times 10^{-13} > 0$ at $0.99\,\Delta t_{\mathrm{TRBDF2}}$). This statement is strictly scoped to these specific discretisations and stiff step regimes.

---

## 6. V4 Forensic Addendum: `P0-01` Stretched-Coordinate Operator & `P0-02` Positivity / Time-Splitting (`2026-11-29`, `PASS`)

Verified deterministically by `jfm_revision/scripts/postprocess/run_v4_frozen_audit.py` (`audit/v4_frozen_audit_report.json`) on the frozen Stage 1 revised LaTeX sources:

1. **`P0-01` Stretched-Coordinate Diffusion Operator Classification (`Class A — LaTeX transcription error only`):**
   - **Manufactured-solution test** ($j = 0$, $\tilde{h}(\tilde{r}) = 1 + \tilde{r}$, $\hat{c}(\tilde{r}, s) = s^2 \iff \hat{c}_{\mathrm{phys}}(\tilde{r}, z) = z^2/(1+\tilde{r})^2$): exact physical radial second derivative is $\partial_{\tilde{r}\tilde{r}}\hat{c}_{\mathrm{phys}} = 6 s^2/(1+\tilde{r})^2$.
   - **Prior V3 printed Eq. (3.3)** erroneously factored $(1+\epsilon_0^2 s^2\tilde{h}_{\tilde{r}}^2)$ outside $\partial_s$, omitting $+2\epsilon_0^2 s \tilde{h}_{\tilde{r}}^2 \partial_s\hat{c}/(\mathrm{Pe}_\perp \tilde{h}^2)$ and producing $2s^2/(1+\tilde{r})^2$ (error $4s^2/(1+\tilde{r})^2$).
   - **Independent check of Eq. (A1), SymPy script, diagnostics, and 2D solvers:** Appendix Eq. (A1) had exact residual `0` (yielded $6s^2/(1+\tilde{r})^2$); `sympy_operator_audit.json` tested the exact conservative divergence form `d_r(F_r) + d_s(F_s)` keeping $(1+\epsilon_0^2 s^2\tilde{h}_{\tilde{r}}^2)$ inside $\partial_s$; `run_hydro_audits.py` L252 already included `- 2.0*(dh_dr**2)/h`; and production 2D solvers (`imce_transmembrane_2d.py`, `shear_coupled_2d.py`, `l6_solver.py`) implement leading-order normal diffusion plus optional radial Fickian $\mathrm{Pe}_b^{-1}$ (never the $\mathcal{O}(\epsilon_0^2\tilde{h}_{\tilde{r}}^2)$ cross-metric operator). **Verdict:** Strictly **Class A**; zero numerical data corrupted.
   - **Fix verified:** Revised Eq. (3.3) in `sections/sec03_theory.tex` keeps $(1+\epsilon_0^2 s^2\tilde{h}_{\tilde{r}}^2)\partial_s\hat{c}$ inside $\partial_s$ (SymPy residual `0`, manufactured-solution residual `0`).
2. **`P0-01` Appendix A.3 Centreline-Deflection Operator ($z = \zeta + s h$, Eq. A5):**
   - While $(\tilde{\zeta}_{\tilde{t}}, \tilde{\zeta}_{\tilde{r}})$ cancel from kinematic $\dot{s}$ and leading-order $\tilde{h}^{-2}\partial_{ss}\hat{c}$, they **do** enter the $\mathcal{O}(\epsilon_0^2)$ Fickian diffusion operator via $\mathcal{D}_r^{\mathrm{asym}} = \partial_{\tilde{r}}|_s - [(\tilde{\zeta}_{\tilde{r}} + s\tilde{h}_{\tilde{r}})/\tilde{h}]\partial_s$ (introducing explicit $\tilde{\zeta}_{\tilde{r}}$ and $\tilde{\zeta}_{\tilde{r}\tilde{r}}$ terms). Exact conservative divergence form added as Eq. (A5) in `appendices/appA_operators.tex` (SymPy residual `0`).
3. **`P0-02` Discrete Robin Matrix Reconciliation (`§4.2` Eq. 4.1 vs `App. D` Eq. D2 vs `transmembrane_1d.py`):**
   - Prior V3 `§4.2` had $\tilde{h}$ in the numerator, omitted $\tilde{h}$ from desorption, and dropped the boundary half-cell elimination factor $[1+\alpha_{\mathrm{half}}\mathrm{La}(1-\theta)e^{-A_a\theta}]^{-1}$ ($\alpha_{\mathrm{half}} = \mathrm{Pe}_\perp\mathrm{Bi}\tilde{h}\delta_{s,w}/(2\mathcal{C})$). Both `§4.2` Eq. (4.1) and `App. D` Eq. (D2) now match `src/solver/transmembrane_1d.py` identically with exact $1/\tilde{h}$ scaling and verified SymPy column-conservation residual `0` in the sub-CMC regime ($\hat{c}_s \le \hat{c}_{\mathrm{CMC}}$).
   - **Surface coverage $\theta^{n+1} \in [0, 1)$:** Proven unconditionally in `App. D` via Intermediate Value Theorem in $q_{\mathrm{chem}}$-space ($\mathcal{R}_q(0) \le 0$, $\mathcal{R}_q(1^-) > 0$).
   - **Positivity scope narrowed rigorously:** Unconditional $M$-matrix positivity ($\forall\,\Delta\tilde{t}>0$) applies strictly to the **1D implicit Backward Euler cross-film sorption–diffusion substep** (sub-CMC regime). Positivity of the **full coupled 2D solver** is **CFL-constrained** (SSP-RK2 TVD bulk advection with adaptive sub-stepping `CFL <= 0.35`, stiff BDF tolerances `rtol=1e-6, atol=1e-9`, and defensive guards $\tilde{h}\ge 10^{-12}$, $\theta\in[0,1-10^{-14}]$).
4. **`P0-02` Strang Splitting + Backward Euler Temporal Convergence Order:**
   - Because both Strang half-steps call first-order Backward Euler, composite temporal accuracy is **formally first-order ($\mathcal{O}(\Delta\tilde{t}_{\mathrm{split}})$)**, not globally second-order.
   - Directly verified against the unsplit monolithic sparse-BDF reference (`src/solver/monolithic_transmembrane_ref.py`, $N_r=64, N_z=16, \tilde{t}_{\mathrm{end}}=10$, $\mathrm{Pe}_\perp = 3\times 10^4$): empirical temporal orders $p_{\tilde{r}_f} = 0.93\text{--}0.98$, $p_{\tilde{h}_{\min}} = 0.99\text{--}1.01$, $p_{\tilde{h}} = 0.94\text{--}0.98$, $p_\theta = 0.89\text{--}0.97$, $p_{\hat{c}} = 0.96\text{--}1.19$; archived `h07_h08_rim_asym_audit.csv` (`Pe3e4_dt_conv_PeB_inf`) confirms $p_t = 1.05\text{--}1.23$ for $R_{\mathrm{hist}}/\tilde{r}_f$ and $\tilde{t}_{\mathrm{rec}}$. Revised `§4.1` and `Table D1` report formal first-order accuracy transparently.

---

## 7. V4.1 Final Submission Gate Addendum (`2026-11-29`, `PASS`)

Verified deterministically by `jfm_revision/scripts/postprocess/run_v4_frozen_audit.py` (`7/7` gates `PASS`):

1. **Code & Diagnostic Consistency (`V4.1 P0-01`):**
   - Verified `scripts/postprocess/run_hydro_audits.py` L249–255 implements the exact Eq. (3.3)/(A1) coefficient structure (including `- 2.0 * (dh_dr ** 2) / h` in `rem_curv_s`, L252) and production 2D solvers (`imce_transmembrane_2d.py`, `shear_coupled_2d.py`, `l6_solver.py`) never evaluate $\mathcal{O}(\epsilon_0^2)$ cross-metric diffusion. Confirmed prior V3 Eq. (3.3) omission was strictly LaTeX-only (Class A).
   - Resolved §3.1 vs Appendix A.3 contradiction: `sec03_theory.tex` L19 now matches Appendix A.3 Eq. (A4)–(A5) identically (centreline derivatives $(\tilde{\zeta}_{\tilde{t}}, \tilde{\zeta}_{\tilde{r}})$ cancel identically from kinematic $\dot{s}$ and enter through the $\mathcal{O}(\epsilon_0^2)$ Fickian operator Eq. A5 and rotated normals).
   - Removed legacy prose summarizing all mixed metric terms solely as $\mathcal{O}(\epsilon_0^2\tilde{h}_{\tilde{r}}^2)$ (`sec02_governing.tex` L110; `sec03_theory.tex` L29, L44).
   - Fixed §4.2 stiffness factor (`sec04_numerics.tex` L18): replaced inverted $\mathrm{Pe}_\perp\tilde{h}^{-2}\gg 1$ with exact effective cross-film diffusivity $(\mathrm{Pe}_\perp\tilde{h}^2)^{-1}\gg 1$ and Robin wall stiffness $\mathrm{Bi}/(\mathcal{C}\tilde{h}\Delta s_{N_z})\gg 1$.
2. **Signed-$\delta$ Non-Monotone Counterexample (`V4.1 P0-02`):**
   - SymPy verified $\hat{c}(s) = 1 + 0.2\sin^2(2\pi s)$ on $s \in [0, 1/2]$ gives $\bar{c} = 11/10$, $\hat{c}(0) = \hat{c}(1/2) = 1 \implies \delta = 0$ identically (zero sign reversals), yet full-profile range $\delta_{\mathrm{range}} = 2/11 = 0.181818\dots$ (`sec07_hydro_feedback.tex` §7.2 & SM §S3).
3. **Fixed-Concentration Linearised Relaxation Rate (`V4.1 P0-03`):**
   - SymPy verified that at fixed local $\hat{c}_s$ and $A_a = 0$, linearising $\partial_{\tilde{t}}\theta = \mathrm{Bi}[\mathrm{La}\,\hat{c}_s(1-\theta) - \theta e^{-A_F\theta}]$ near a stable Frumkin equilibrium ($A_F < 4$) yields $\lambda_{\mathrm{kin}} = \mathrm{Bi}[\mathrm{La}\,\hat{c}_s + e^{-A_F\theta}(1 - A_F\theta)]$ (residual `0`), explicitly scoped in §3.4 as a fixed-concentration local scale rather than a general coupled-system eigenvalue.
4. **Marangoni Driving Force Sign Forensic Check (`2026-11-29`, `PASS — AUDIT-DOC TYPO ONLY`):**
   - Verified directly across all production solvers (`src/solver/imce_solver.py` L342, `src/solver/imce_transmembrane_2d.py` L211, `src/solver/monolithic_transmembrane_ref.py` L234, `research_omega_v/src/shear_coupled_2d.py` L281, and `l6_solver.py` via `imce_transmembrane_2d`) that every solver implements `f_mar = -(2.0 / hi) * dpi_dr` (conservative form $-2\,\partial_{\tilde{r}}\hat{\Pi}$ for $\Pi = \Sigma_c - \sigma$), matching manuscript Eq. (2.5b) (`sec02_governing.tex` L48). Fixed the sign typo (`+2 -> -2`) in §1 above.
