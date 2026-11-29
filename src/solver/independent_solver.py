"""Independent Full-Thickness 1D Cross-Film Chebyshev-Lobatto Solver.

Completely standalone FP64 implementation on s in [-1/2, +1/2] using:
- Chebyshev-Lobatto nodes s_k = -0.5 * cos(pi * k / (N_s - 1))
- Exact Chebyshev differentiation matrices D1 and D2 = D1 @ D1
- Exact Clenshaw-Curtis quadrature weights w_cc on [-1/2, +1/2] summing to 1.0
- Weak-form Simultaneous Approximation Term (SAT) boundary enforcement (default,
  preserving discrete mass conservation to machine precision) as well as optional
  algebraic boundary-eliminated (DAE) mode
- Implicit Radau integration (scipy.integrate.solve_ivp(..., method='Radau'))
  with analytical Jacobians.

Supports:
1. Arbitrary time-varying film thickness h(t) > 0 (or warped-time tau domain)
2. Arbitrary prescribed two-sided fluxes q_+(t), q_-(t)
3. Fully coupled two-sided nonlinear Frumkin-Langmuir Robin adsorption
   (theta_+, theta_-) at s = +1/2 and s = -1/2, including symmetric (q_+ = q_-),
   one-sided (q_- = 0), and general asymmetric (alpha) kinetics, plus optional
   CMC monomer clamping and parcel stretching dilution.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Literal

import numpy as np
from scipy.integrate import solve_ivp


ArrayLike = np.ndarray | float
ScalarOrCallable = float | Callable[[float], float]
InitConcSpec = float | np.ndarray | Callable[[np.ndarray], np.ndarray]


@dataclass(frozen=True)
class ChebyshevOperators:
    """Chebyshev-Lobatto grid, differentiation matrices, and quadrature weights."""

    N_s: int
    s: np.ndarray
    D1: np.ndarray
    D2: np.ndarray
    w_cc: np.ndarray
    bary_weights: np.ndarray


@dataclass(frozen=True)
class FrumkinParams:
    """Dimensionless parameters for two-sided Frumkin-Langmuir Robin kinetics."""

    Pe_perp: float
    C: float
    La: float
    Bi: float
    A_a: float = 0.0
    A_d: float = 0.0
    c_cmc_ratio: float = np.inf
    alpha_plus: float = 1.0
    alpha_minus: float = 1.0
    La_minus: float | None = None
    Bi_minus: float | None = None
    A_a_minus: float | None = None
    A_d_minus: float | None = None
    stretching_dilution: bool = True

    def wall_params(self, side: Literal["plus", "minus"]) -> tuple[float, float, float, float]:
        """Return (Bi_eff, La_eff, A_a_eff, A_d_eff) for top ('plus') or bottom ('minus')."""
        if side == "plus":
            return (
                float(self.alpha_plus * self.Bi),
                float(self.La),
                float(self.A_a),
                float(self.A_d),
            )
        bi_base = self.Bi if self.Bi_minus is None else self.Bi_minus
        la_eff = self.La if self.La_minus is None else self.La_minus
        aa_eff = self.A_a if self.A_a_minus is None else self.A_a_minus
        ad_eff = self.A_d if self.A_d_minus is None else self.A_d_minus
        return (
            float(self.alpha_minus * bi_base),
            float(la_eff),
            float(aa_eff),
            float(ad_eff),
        )


@dataclass
class SolverResult:
    """Container for 1D cross-film solver outputs and conservation diagnostics."""

    t: np.ndarray
    tau: np.ndarray
    h: np.ndarray
    s: np.ndarray
    w_cc: np.ndarray
    c: np.ndarray
    c_bar: np.ndarray
    c_mid: np.ndarray
    c_plus: np.ndarray
    c_minus: np.ndarray
    theta_plus: np.ndarray
    theta_minus: np.ndarray
    q_plus: np.ndarray
    q_minus: np.ndarray
    mass_total: np.ndarray
    mass_rel_err: float
    min_c: float
    nfev: int
    njev: int
    nlu: int
    success: bool
    message: str


def chebyshev_lobatto_operators(N_s: int) -> ChebyshevOperators:
    """Build exact Chebyshev-Lobatto operators on s in [-1/2, +1/2].

    Nodes are ordered monotonically from s[0] = -1/2 to s[-1] = +1/2.
    """
    if N_s < 3:
        raise ValueError(f"N_s must be >= 3, got {N_s}")

    M = N_s - 1
    k = np.arange(N_s, dtype=np.float64)
    x = -np.cos(np.pi * k / M)
    x[0] = -1.0
    x[-1] = 1.0
    if M % 2 == 0:
        x[M // 2] = 0.0

    # Barycentric weights on [-1, 1] (and identical up to scaling on [-1/2, 1/2])
    c_bary = np.ones(N_s, dtype=np.float64)
    c_bary[0] = 2.0
    c_bary[-1] = 2.0
    bary_raw = np.where(k % 2 == 0, 1.0, -1.0)
    bary_raw[0] *= 0.5
    bary_raw[-1] *= 0.5

    c_mat = c_bary * np.where(k % 2 == 0, 1.0, -1.0)
    dX = x[:, None] - x[None, :]
    D_x = (c_mat[:, None] / c_mat[None, :]) / (dX + np.eye(N_s, dtype=np.float64))
    D_x -= np.diag(np.sum(D_x, axis=1))

    s = 0.5 * x
    D1 = 2.0 * D_x
    D2 = D1 @ D1

    # Exact Clenshaw-Curtis weights on [-1, 1], then * 0.5 for [-1/2, 1/2]
    theta = np.pi * k / M
    w_x = np.zeros(N_s, dtype=np.float64)
    ii = np.arange(1, M)
    v = np.ones(M - 1, dtype=np.float64)
    if M % 2 == 0:
        w_x[0] = 1.0 / (M * M - 1)
        w_x[-1] = w_x[0]
        for j in range(1, M // 2):
            v -= 2.0 * np.cos(2.0 * j * theta[ii]) / (4.0 * j * j - 1.0)
        v -= np.cos(M * theta[ii]) / (M * M - 1.0)
    else:
        w_x[0] = 1.0 / (M * M)
        w_x[-1] = w_x[0]
        for j in range(1, (M - 1) // 2 + 1):
            v -= 2.0 * np.cos(2.0 * j * theta[ii]) / (4.0 * j * j - 1.0)
    w_x[ii] = 2.0 * v / M
    w_cc = 0.5 * w_x
    # Enforce exact unit sum at floating-point level
    w_cc = w_cc / np.sum(w_cc)

    return ChebyshevOperators(
        N_s=N_s,
        s=s,
        D1=D1,
        D2=D2,
        w_cc=w_cc,
        bary_weights=bary_raw,
    )


def barycentric_eval(ops: ChebyshevOperators, values: np.ndarray, s_target: float | np.ndarray) -> np.ndarray | float:
    """Evaluate the Chebyshev interpolant at arbitrary s_target in [-1/2, 1/2]."""
    scalar = np.ndim(s_target) == 0
    st = np.atleast_1d(np.asarray(s_target, dtype=np.float64))
    out = np.empty(st.shape, dtype=np.float64)
    for idx, sval in enumerate(st):
        diff = sval - ops.s
        hit = np.argmin(np.abs(diff))
        if abs(diff[hit]) <= 1e-15:
            out[idx] = float(values[hit])
        else:
            terms = ops.bary_weights / diff
            out[idx] = float(np.dot(terms, values) / np.sum(terms))
    return float(out[0]) if scalar else out


def _as_callable(val: ScalarOrCallable) -> Callable[[float], float]:
    if callable(val):
        return lambda t: float(val(float(t)))
    cval = float(val)
    return lambda t: cval


def _make_dh_dt(h_val: ScalarOrCallable, dh_dt: ScalarOrCallable | None) -> Callable[[float], float]:
    if dh_dt is not None:
        return _as_callable(dh_dt)
    if not callable(h_val):
        return lambda t: 0.0

    def _fd_dh(t: float) -> float:
        eps = 1e-7 * max(1.0, abs(t))
        if t <= eps:
            return float((h_val(t + eps) - h_val(t)) / eps)
        return float((h_val(t + eps) - h_val(t - eps)) / (2.0 * eps))

    return _fd_dh


def _init_profile(c0: InitConcSpec, s: np.ndarray) -> np.ndarray:
    if callable(c0):
        arr = np.asarray(c0(s), dtype=np.float64)
    elif np.ndim(c0) == 0:
        arr = np.full(s.shape, float(c0), dtype=np.float64)
    else:
        arr = np.asarray(c0, dtype=np.float64)
    if arr.shape != s.shape:
        raise ValueError(f"Initial concentration shape {arr.shape} != s shape {s.shape}")
    return arr


def _frumkin_flux_and_derivs(
    c_s: float,
    theta: float,
    Bi_eff: float,
    La_eff: float,
    A_a: float,
    A_d: float,
    c_cmc_ratio: float,
) -> tuple[float, float, float]:
    """Compute J = Bi*(La*c_mon*(1-theta)*exp(-A_a*theta) - theta*exp(-A_d*theta)) and partials."""
    if Bi_eff == 0.0:
        return 0.0, 0.0, 0.0
    below_cmc = c_s <= c_cmc_ratio
    c_mon = c_s if below_cmc else c_cmc_ratio
    exp_a = np.exp(-A_a * theta)
    exp_d = np.exp(-A_d * theta)
    ads = La_eff * c_mon * (1.0 - theta) * exp_a
    des = theta * exp_d
    J = Bi_eff * (ads - des)
    dJ_dc = Bi_eff * La_eff * (1.0 - theta) * exp_a if below_cmc else 0.0
    d_ads_dth = La_eff * c_mon * exp_a * (-1.0 - A_a * (1.0 - theta))
    d_des_dth = exp_d * (1.0 - A_d * theta)
    dJ_dth = Bi_eff * (d_ads_dth - d_des_dth)
    return float(J), float(dJ_dc), float(dJ_dth)


def _eval_mid_series(ops: ChebyshevOperators, c_traj: np.ndarray) -> np.ndarray:
    if ops.N_s % 2 == 1:
        return c_traj[ops.N_s // 2, :].copy()
    return np.array([barycentric_eval(ops, c_traj[:, j], 0.0) for j in range(c_traj.shape[1])], dtype=np.float64)


def solve_prescribed_flux(
    t_span: tuple[float, float],
    c0: InitConcSpec,
    q_plus: ScalarOrCallable = 0.0,
    q_minus: ScalarOrCallable = 0.0,
    *,
    domain: Literal["t", "tau"] = "tau",
    Pe_perp: float = 1.0,
    h: ScalarOrCallable = 1.0,
    N_s: int = 33,
    t_eval: np.ndarray | None = None,
    rtol: float = 1e-10,
    atol: float = 1e-12,
    bc_mode: Literal["sat", "dae"] = "sat",
) -> SolverResult:
    """Solve 1D cross-film diffusion with arbitrary prescribed two-sided fluxes.

    Flux sign convention (outward from bulk):
      dc/ds|_{+1/2} = -q_+,   dc/ds|_{-1/2} = +q_-.
    """
    ops = chebyshev_lobatto_operators(N_s)
    c_init = _init_profile(c0, ops.s)
    qp_fn = _as_callable(q_plus)
    qm_fn = _as_callable(q_minus)
    h_fn = (lambda t: 1.0) if domain == "tau" else _as_callable(h)
    pe = 1.0 if domain == "tau" else float(Pe_perp)

    t0, t1 = float(t_span[0]), float(t_span[1])

    if bc_mode == "sat":
        L_sat = ops.D2.copy()
        L_sat[0, :] += ops.D1[0, :] / ops.w_cc[0]
        L_sat[-1, :] -= ops.D1[-1, :] / ops.w_cc[-1]
        # Remove ~1e-11 FP64 matmul roundoff from w_cc @ L_sat across boundary rows
        for _ in range(2):
            r_div = ops.w_cc @ L_sat
            L_sat[0, :] -= 0.5 * r_div / ops.w_cc[0]
            L_sat[-1, :] -= 0.5 * r_div / ops.w_cc[-1]
        e0_w = 1.0 / ops.w_cc[0]
        em_w = 1.0 / ops.w_cc[-1]

        # State: [c_0..c_{N_s-1}, tau_int, flux_int]
        def rhs(t: float, y: np.ndarray) -> np.ndarray:
            c = y[:N_s]
            hv = h_fn(t)
            inv_scale = 1.0 / (pe * hv * hv)
            qp = qp_fn(t)
            qm = qm_fn(t)
            dc = L_sat @ c
            dc[0] -= qm * e0_w
            dc[-1] -= qp * em_w
            dc *= inv_scale
            dtau = inv_scale
            dflux = (qp + qm) * inv_scale
            return np.concatenate([dc, [dtau, dflux]])

        def jac(t: float, y: np.ndarray) -> np.ndarray:
            hv = h_fn(t)
            inv_scale = 1.0 / (pe * hv * hv)
            J = np.zeros((N_s + 2, N_s + 2), dtype=np.float64)
            J[:N_s, :N_s] = L_sat * inv_scale
            return J

        y0 = np.concatenate([c_init, [0.0 if domain == "t" else t0, 0.0]])
        sol = solve_ivp(rhs, (t0, t1), y0, method="Radau", t_eval=t_eval, jac=jac, rtol=rtol, atol=atol)
        c_traj = sol.y[:N_s, :]
        tau_traj = sol.y[N_s, :]
        flux_int = sol.y[N_s + 1, :]
    elif bc_mode == "dae":
        B = np.array(
            [[ops.D1[0, 0], ops.D1[0, -1]], [ops.D1[-1, 0], ops.D1[-1, -1]]],
            dtype=np.float64,
        )
        B_inv = np.linalg.inv(B)
        D1_IB = np.vstack([ops.D1[0, 1:-1], ops.D1[-1, 1:-1]])
        D2_II = ops.D2[1:-1, 1:-1]
        D2_IB = ops.D2[1:-1, [0, -1]]
        L_dae = D2_II - D2_IB @ (B_inv @ D1_IB)
        G_dae = D2_IB @ B_inv  # maps [qm, -qp] -> interior contribution

        def _recon_b(c_I: np.ndarray, qm: float, qp: float) -> np.ndarray:
            rhs_b = np.array([qm, -qp], dtype=np.float64) - D1_IB @ c_I
            return B_inv @ rhs_b

        def rhs(t: float, y: np.ndarray) -> np.ndarray:
            c_I = y[: N_s - 2]
            hv = h_fn(t)
            inv_scale = 1.0 / (pe * hv * hv)
            qp = qp_fn(t)
            qm = qm_fn(t)
            dc_I = (L_dae @ c_I + G_dae @ np.array([qm, -qp], dtype=np.float64)) * inv_scale
            dtau = inv_scale
            dflux = (qp + qm) * inv_scale
            return np.concatenate([dc_I, [dtau, dflux]])

        def jac(t: float, y: np.ndarray) -> np.ndarray:
            hv = h_fn(t)
            inv_scale = 1.0 / (pe * hv * hv)
            J = np.zeros((N_s, N_s), dtype=np.float64)
            J[: N_s - 2, : N_s - 2] = L_dae * inv_scale
            return J

        y0 = np.concatenate([c_init[1:-1], [0.0 if domain == "t" else t0, 0.0]])
        sol = solve_ivp(rhs, (t0, t1), y0, method="Radau", t_eval=t_eval, jac=jac, rtol=rtol, atol=atol)
        nt = sol.t.size
        c_traj = np.empty((N_s, nt), dtype=np.float64)
        c_traj[1:-1, :] = sol.y[: N_s - 2, :]
        for j in range(nt):
            tj = float(sol.t[j])
            cb = _recon_b(c_traj[1:-1, j], qm_fn(tj), qp_fn(tj))
            c_traj[0, j] = cb[0]
            c_traj[-1, j] = cb[1]
        tau_traj = sol.y[N_s - 2, :]
        flux_int = sol.y[N_s - 1, :]
    else:
        raise ValueError(f"Unknown bc_mode={bc_mode!r}")

    t_out = sol.t
    h_out = np.array([h_fn(float(tj)) for tj in t_out], dtype=np.float64)
    qp_out = np.array([qp_fn(float(tj)) for tj in t_out], dtype=np.float64)
    qm_out = np.array([qm_fn(float(tj)) for tj in t_out], dtype=np.float64)
    c_bar = ops.w_cc @ c_traj
    c_mid = _eval_mid_series(ops, c_traj)
    mass_total = c_bar + flux_int
    m0 = abs(float(mass_total[0])) if abs(float(mass_total[0])) > 1e-30 else 1.0
    mass_rel_err = float(np.max(np.abs(mass_total - mass_total[0])) / m0)

    return SolverResult(
        t=t_out,
        tau=tau_traj,
        h=h_out,
        s=ops.s,
        w_cc=ops.w_cc,
        c=c_traj,
        c_bar=c_bar,
        c_mid=c_mid,
        c_plus=c_traj[-1, :].copy(),
        c_minus=c_traj[0, :].copy(),
        theta_plus=np.zeros_like(t_out),
        theta_minus=np.zeros_like(t_out),
        q_plus=qp_out,
        q_minus=qm_out,
        mass_total=mass_total,
        mass_rel_err=mass_rel_err,
        min_c=float(np.min(c_traj)),
        nfev=int(sol.nfev),
        njev=int(sol.njev),
        nlu=int(sol.nlu),
        success=bool(sol.success),
        message=str(sol.message),
    )


def solve_robin(
    t_span: tuple[float, float],
    params: FrumkinParams,
    c0: InitConcSpec = 1.0,
    theta_plus0: float = 0.0,
    theta_minus0: float = 0.0,
    *,
    h: ScalarOrCallable = 1.0,
    dh_dt: ScalarOrCallable | None = None,
    N_s: int = 33,
    t_eval: np.ndarray | None = None,
    rtol: float = 1e-10,
    atol: float = 1e-12,
    bc_mode: Literal["sat", "dae"] = "sat",
) -> SolverResult:
    """Solve coupled 1D cross-film diffusion + two-sided Frumkin-Langmuir Robin adsorption.

    State variables evolve bulk c(s, t) together with surface coverages theta_+(t) at s=+1/2
    and theta_-(t) at s=-1/2, plus warped time tau_perp(t).
    """
    ops = chebyshev_lobatto_operators(N_s)
    c_init = _init_profile(c0, ops.s)
    h_fn = _as_callable(h)
    dh_fn = _make_dh_dt(h, dh_dt)

    bi_p, la_p, aa_p, ad_p = params.wall_params("plus")
    bi_m, la_m, aa_m, ad_m = params.wall_params("minus")
    pe = float(params.Pe_perp)
    cap_C = float(params.C)
    c_cmc = float(params.c_cmc_ratio)
    dilute_flag = 1.0 if params.stretching_dilution else 0.0

    t0, t1 = float(t_span[0]), float(t_span[1])

    if bc_mode == "sat":
        L_sat = ops.D2.copy()
        L_sat[0, :] += ops.D1[0, :] / ops.w_cc[0]
        L_sat[-1, :] -= ops.D1[-1, :] / ops.w_cc[-1]
        # Remove ~1e-11 FP64 matmul roundoff from w_cc @ L_sat across boundary rows
        for _ in range(2):
            r_div = ops.w_cc @ L_sat
            L_sat[0, :] -= 0.5 * r_div / ops.w_cc[0]
            L_sat[-1, :] -= 0.5 * r_div / ops.w_cc[-1]
        e0_w = 1.0 / ops.w_cc[0]
        em_w = 1.0 / ops.w_cc[-1]

        # State: [c_0..c_{N_s-1}, theta_plus, theta_minus, tau_perp]
        def rhs(t: float, y: np.ndarray) -> np.ndarray:
            c = y[:N_s]
            thp = float(y[N_s])
            thm = float(y[N_s + 1])
            hv = h_fn(t)
            dhv = dh_fn(t)
            inv_pe_h2 = 1.0 / (pe * hv * hv)
            flux_pref = (pe * hv) / (2.0 * cap_C)

            Jp, _, _ = _frumkin_flux_and_derivs(float(c[-1]), thp, bi_p, la_p, aa_p, ad_p, c_cmc)
            Jm, _, _ = _frumkin_flux_and_derivs(float(c[0]), thm, bi_m, la_m, aa_m, ad_m, c_cmc)
            qp = flux_pref * Jp
            qm = flux_pref * Jm

            dc = L_sat @ c
            dc[0] -= qm * e0_w
            dc[-1] -= qp * em_w
            dc *= inv_pe_h2

            dthp = dilute_flag * (dhv / hv) * thp + Jp
            dthm = dilute_flag * (dhv / hv) * thm + Jm
            dtau = inv_pe_h2
            return np.concatenate([dc, [dthp, dthm, dtau]])

        def jac(t: float, y: np.ndarray) -> np.ndarray:
            c = y[:N_s]
            thp = float(y[N_s])
            thm = float(y[N_s + 1])
            hv = h_fn(t)
            dhv = dh_fn(t)
            inv_pe_h2 = 1.0 / (pe * hv * hv)
            # Note: flux_pref * inv_pe_h2 = 1 / (2 * C * h)
            bc_pref = 1.0 / (2.0 * cap_C * hv)

            _, dJp_dcp, dJp_dthp = _frumkin_flux_and_derivs(float(c[-1]), thp, bi_p, la_p, aa_p, ad_p, c_cmc)
            _, dJm_dcm, dJm_dthm = _frumkin_flux_and_derivs(float(c[0]), thm, bi_m, la_m, aa_m, ad_m, c_cmc)

            dim = N_s + 3
            J = np.zeros((dim, dim), dtype=np.float64)
            J[:N_s, :N_s] = L_sat * inv_pe_h2

            # Bottom wall coupling (node 0, theta_minus at N_s+1)
            J[0, 0] -= e0_w * bc_pref * dJm_dcm
            J[0, N_s + 1] -= e0_w * bc_pref * dJm_dthm
            # Top wall coupling (node N_s-1, theta_plus at N_s)
            J[N_s - 1, N_s - 1] -= em_w * bc_pref * dJp_dcp
            J[N_s - 1, N_s] -= em_w * bc_pref * dJp_dthp

            # theta_plus equation
            J[N_s, N_s - 1] = dJp_dcp
            J[N_s, N_s] = dilute_flag * (dhv / hv) + dJp_dthp
            # theta_minus equation
            J[N_s + 1, 0] = dJm_dcm
            J[N_s + 1, N_s + 1] = dilute_flag * (dhv / hv) + dJm_dthm
            return J

        y0 = np.concatenate([c_init, [float(theta_plus0), float(theta_minus0), 0.0]])
        sol = solve_ivp(rhs, (t0, t1), y0, method="Radau", t_eval=t_eval, jac=jac, rtol=rtol, atol=atol)
        c_traj = sol.y[:N_s, :]
        thp_traj = sol.y[N_s, :]
        thm_traj = sol.y[N_s + 1, :]
        tau_traj = sol.y[N_s + 2, :]

    elif bc_mode == "dae":
        B_d1 = np.array(
            [[ops.D1[0, 0], ops.D1[0, -1]], [ops.D1[-1, 0], ops.D1[-1, -1]]],
            dtype=np.float64,
        )
        D1_IB = np.vstack([ops.D1[0, 1:-1], ops.D1[-1, 1:-1]])
        D2_II = ops.D2[1:-1, 1:-1]
        D2_IB = ops.D2[1:-1, [0, -1]]

        def _solve_boundary(c_I: np.ndarray, thp: float, thm: float, hv: float) -> tuple[float, float, float, float]:
            flux_pref = (pe * hv) / (2.0 * cap_C)
            rhs_lin = -(D1_IB @ c_I)
            # Try solving with current CMC branch via up to 4 active-set iterations
            below_p = True
            below_m = True
            for _ in range(4):
                cp_probe = 0.0 if below_p else c_cmc + 1.0
                cm_probe = 0.0 if below_m else c_cmc + 1.0
                Jp0, ap, _ = _frumkin_flux_and_derivs(cp_probe, thp, bi_p, la_p, aa_p, ad_p, c_cmc)
                Jm0, am, _ = _frumkin_flux_and_derivs(cm_probe, thm, bi_m, la_m, aa_m, ad_m, c_cmc)
                # At c=0 (if below CMC), J = J0 + a*c; if above CMC, J = J0 (a=0)
                if not below_p:
                    # Jp0 was evaluated at c_cmc+1, which uses c_mon=c_cmc cleanly
                    ap = 0.0
                if not below_m:
                    am = 0.0
                M_b = B_d1.copy()
                # Row 0: D1[0,0]*cm + D1[0,-1]*cp + (D1_IB@c_I)[0] = +flux_pref*(Jm0 + am*cm)
                # Row 1: D1[-1,0]*cm + D1[-1,-1]*cp + (D1_IB@c_I)[-1] = -flux_pref*(Jp0 + ap*cp)
                M_b[0, 0] -= flux_pref * am
                M_b[1, 1] += flux_pref * ap
                r_b = np.array([rhs_lin[0] + flux_pref * Jm0, rhs_lin[1] - flux_pref * Jp0], dtype=np.float64)
                cm_val, cp_val = np.linalg.solve(M_b, r_b)
                new_bp = cp_val <= c_cmc
                new_bm = cm_val <= c_cmc
                if new_bp == below_p and new_bm == below_m:
                    Jp, _, _ = _frumkin_flux_and_derivs(float(cp_val), thp, bi_p, la_p, aa_p, ad_p, c_cmc)
                    Jm, _, _ = _frumkin_flux_and_derivs(float(cm_val), thm, bi_m, la_m, aa_m, ad_m, c_cmc)
                    return float(cm_val), float(cp_val), Jm, Jp
                below_p, below_m = new_bp, new_bm
            Jp, _, _ = _frumkin_flux_and_derivs(float(cp_val), thp, bi_p, la_p, aa_p, ad_p, c_cmc)
            Jm, _, _ = _frumkin_flux_and_derivs(float(cm_val), thm, bi_m, la_m, aa_m, ad_m, c_cmc)
            return float(cm_val), float(cp_val), Jm, Jp

        n_int = N_s - 2

        def rhs(t: float, y: np.ndarray) -> np.ndarray:
            c_I = y[:n_int]
            thp = float(y[n_int])
            thm = float(y[n_int + 1])
            hv = h_fn(t)
            dhv = dh_fn(t)
            inv_pe_h2 = 1.0 / (pe * hv * hv)
            cm_val, cp_val, Jm, Jp = _solve_boundary(c_I, thp, thm, hv)
            dc_I = (D2_II @ c_I + D2_IB @ np.array([cm_val, cp_val], dtype=np.float64)) * inv_pe_h2
            dthp = dilute_flag * (dhv / hv) * thp + Jp
            dthm = dilute_flag * (dhv / hv) * thm + Jm
            dtau = inv_pe_h2
            return np.concatenate([dc_I, [dthp, dthm, dtau]])

        y0 = np.concatenate([c_init[1:-1], [float(theta_plus0), float(theta_minus0), 0.0]])
        sol = solve_ivp(rhs, (t0, t1), y0, method="Radau", t_eval=t_eval, rtol=rtol, atol=atol)
        nt = sol.t.size
        c_traj = np.empty((N_s, nt), dtype=np.float64)
        c_traj[1:-1, :] = sol.y[:n_int, :]
        thp_traj = sol.y[n_int, :]
        thm_traj = sol.y[n_int + 1, :]
        tau_traj = sol.y[n_int + 2, :]
        for j in range(nt):
            cm_val, cp_val, _, _ = _solve_boundary(c_traj[1:-1, j], float(thp_traj[j]), float(thm_traj[j]), h_fn(float(sol.t[j])))
            c_traj[0, j] = cm_val
            c_traj[-1, j] = cp_val
    else:
        raise ValueError(f"Unknown bc_mode={bc_mode!r}")

    t_out = sol.t
    h_out = np.array([h_fn(float(tj)) for tj in t_out], dtype=np.float64)
    qp_out = np.empty_like(t_out)
    qm_out = np.empty_like(t_out)
    for j in range(t_out.size):
        flux_pref = (pe * h_out[j]) / (2.0 * cap_C)
        Jp, _, _ = _frumkin_flux_and_derivs(float(c_traj[-1, j]), float(thp_traj[j]), bi_p, la_p, aa_p, ad_p, c_cmc)
        Jm, _, _ = _frumkin_flux_and_derivs(float(c_traj[0, j]), float(thm_traj[j]), bi_m, la_m, aa_m, ad_m, c_cmc)
        qp_out[j] = flux_pref * Jp
        qm_out[j] = flux_pref * Jm

    c_bar = ops.w_cc @ c_traj
    c_mid = _eval_mid_series(ops, c_traj)
    if params.stretching_dilution:
        mass_total = c_bar + (thp_traj + thm_traj) / (2.0 * cap_C * h_out)
    else:
        # Without stretching dilution at fixed h(t)=const, mass is h*c_bar + (thp+thm)/(2*C)
        mass_total = h_out * c_bar + (thp_traj + thm_traj) / (2.0 * cap_C)
    m0 = abs(float(mass_total[0])) if abs(float(mass_total[0])) > 1e-30 else 1.0
    mass_rel_err = float(np.max(np.abs(mass_total - mass_total[0])) / m0)

    return SolverResult(
        t=t_out,
        tau=tau_traj,
        h=h_out,
        s=ops.s,
        w_cc=ops.w_cc,
        c=c_traj,
        c_bar=c_bar,
        c_mid=c_mid,
        c_plus=c_traj[-1, :].copy(),
        c_minus=c_traj[0, :].copy(),
        theta_plus=thp_traj,
        theta_minus=thm_traj,
        q_plus=qp_out,
        q_minus=qm_out,
        mass_total=mass_total,
        mass_rel_err=mass_rel_err,
        min_c=float(np.min(c_traj)),
        nfev=int(sol.nfev),
        njev=int(sol.njev),
        nlu=int(sol.nlu),
        success=bool(sol.success),
        message=str(sol.message),
    )
