"""Standalone 1D cross-film Lagrangian (s_z = z/h in [0, 1/2]) mass-transfer solver.

Solves 1D cross-film diffusion in Lagrangian coordinate s_z in [0, 1/2] coupled to
nonlinear Frumkin-Langmuir interfacial sorption (in q = -ln(1 - theta) space) with:
- Boundary-layer stretched FV grid clustered near s_z = 1/2:
    s_z(zeta) = 0.5 * (1 - (1 - zeta)^beta)
- Exact positivity-preserving outer-half-cell Robin closure for c_s = c(s_z = 1/2)
- CMC monomer clamping (instantaneous micelle equilibrium) OR explicit two-species
  (monomer c_1 + micellar excess c_m) finite-rate micelle dissociation kinetics
- Numba-accelerated implicit Newton + Thomas tridiagonal kernel (machine-precision
  conservation < 1e-14, strict c >= 0, 0 <= theta < 1).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numba as nb
import numpy as np


@dataclass
class Grid1DZ:
    """1D cell-centered finite-volume grid on s_z in [0, 0.5]."""

    Nz: int
    beta: float
    s_edges: np.ndarray    # (Nz+1,) in [0, 0.5]
    s_centers: np.ndarray  # (Nz,)
    ds: np.ndarray         # (Nz,) cell widths
    dsc: np.ndarray        # (Nz-1,) center-to-center spacing
    delta_s_wall: float    # 0.5 - s_centers[-1]


def make_sz_grid(Nz: int = 16, beta: float = 2.5) -> Grid1DZ:
    """Create stretched cross-film FV grid on s_z in [0, 0.5] clustered near s_z=0.5."""
    if Nz < 2:
        raise ValueError(f"Nz must be >= 2, got {Nz}")
    zeta = np.linspace(0.0, 1.0, Nz + 1)
    s_edges = 0.5 * (1.0 - (1.0 - zeta) ** beta)
    s_edges[0] = 0.0
    s_edges[-1] = 0.5
    ds = np.diff(s_edges)
    s_centers = 0.5 * (s_edges[:-1] + s_edges[1:])
    dsc = np.diff(s_centers)
    delta_s_wall = 0.5 - float(s_centers[-1])
    return Grid1DZ(
        Nz=Nz,
        beta=float(beta),
        s_edges=s_edges,
        s_centers=s_centers,
        ds=ds,
        dsc=dsc,
        delta_s_wall=delta_s_wall,
    )


@nb.njit(cache=True)
def _solve_tridiag_thomas(a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray, n: int) -> np.ndarray:
    """Thomas algorithm for strictly diagonally dominant tridiagonal system."""
    cp = np.empty(n)
    dp = np.empty(n)
    x = np.empty(n)
    cp[0] = c[0] / b[0]
    dp[0] = d[0] / b[0]
    for k in range(1, n):
        denom = b[k] - a[k] * cp[k - 1]
        cp[k] = (c[k] / denom) if k < n - 1 else 0.0
        dp[k] = (d[k] - a[k] * dp[k - 1]) / denom
    x[n - 1] = dp[n - 1]
    for k in range(n - 2, -1, -1):
        x[k] = dp[k] - cp[k] * x[k + 1]
    return x


@nb.njit(cache=True)
def _eval_robin_flux_and_derivs(
    c_last: float,
    q: float,
    h: float,
    Pe_perp: float,
    Bi: float,
    C: float,
    La: float,
    A_a: float,
    A_d: float,
    c_cmc_hat: float,
    delta_s_wall: float,
) -> tuple[float, float, float, float]:
    """Evaluate J_tilde(c_s, theta), dJ/dc_last, dJ/dq, and subsurface c_s.

    Uses exact positivity-preserving outer-half-cell Robin closure:
      c_s - c_last = -alpha_half * J_tilde(c_s_mon, theta)
    where alpha_half = Pe_perp * Bi * h * delta_s_wall / (2 * C).
    """
    qs = min(max(q, -0.5), 60.0)
    th = -math.expm1(-qs)
    dth_dq = math.exp(-qs)
    exp_aa = math.exp(-A_a * th) if A_a != 0.0 else 1.0
    exp_ad = math.exp(-A_d * th) if A_d != 0.0 else 1.0

    k_ads = La * (1.0 - th) * exp_aa
    k_des = th * exp_ad
    alpha_half = (Pe_perp * Bi * h * delta_s_wall) / (2.0 * C)

    # Unclamped Robin subsurface concentration
    denom = 1.0 + alpha_half * k_ads
    c_s_unclamped = (c_last + alpha_half * k_des) / denom

    if c_s_unclamped <= c_cmc_hat:
        c_s = c_s_unclamped
        J = (k_ads * c_last - k_des) / denom
        dJ_dc = k_ads / denom

        dk_ads_dth = La * exp_aa * (-1.0 - A_a * (1.0 - th))
        dk_des_dth = exp_ad * (1.0 - A_d * th)
        num = k_ads * c_last - k_des
        dnum_dth = dk_ads_dth * c_last - dk_des_dth
        dden_dth = alpha_half * dk_ads_dth
        dJ_dth = (dnum_dth * denom - num * dden_dth) / (denom * denom)
        dJ_dq = dJ_dth * dth_dq
    else:
        # Above CMC: c_s_mon = c_cmc_hat (clamped)
        J = k_ads * c_cmc_hat - k_des
        c_s = c_last - alpha_half * J
        dJ_dc = 0.0
        dk_ads_dth = La * exp_aa * (-1.0 - A_a * (1.0 - th))
        dk_des_dth = exp_ad * (1.0 - A_d * th)
        dJ_dq = (dk_ads_dth * c_cmc_hat - dk_des_dth) * dth_dq

    return J, dJ_dc, dJ_dq, c_s


@nb.njit(cache=True)
def step_1d_cell_implicit(
    c: np.ndarray,
    q: float,
    h: float,
    dt: float,
    ds: np.ndarray,
    dsc: np.ndarray,
    delta_s_wall: float,
    Pe_perp: float,
    Bi: float,
    C: float,
    La: float,
    A_a: float,
    A_d: float,
    c_cmc_hat: float,
    gamma_s: float = 0.0,
) -> tuple[np.ndarray, float, float]:
    """Advance 1D cross-film concentration c[0..Nz-1] and q over dt using damped Newton
    on Backward Euler with Schur-complement elimination of the tridiagonal bulk block.

    Conserves theta/C + 2*h*sum(ds*c) to machine precision (~1e-15) when gamma_s = 0.
    Returns (c_new, q_new, c_s).
    """
    Nz = len(c)
    if dt <= 0.0 or (Bi <= 0.0 and Pe_perp > 1e20):
        return c.copy(), q, float(c[-1])

    inv_Pe_h2 = min(1.0 / max(Pe_perp * h * h, 1e-30), 1.0e7)
    surf_fac = dt * Bi
    bulk_fac = (dt * Bi) / (2.0 * C * h)

    # Tridiagonal coefficients for (I - dt * L_diff) on bulk cells
    # L_diff(c)_k = inv_Pe_h2 / ds_k * ( (c_{k+1}-c_k)/dsc_k - (c_k-c_{k-1})/dsc_{k-1} )
    a_tri = np.zeros(Nz)
    b_tri = np.ones(Nz)
    c_tri = np.zeros(Nz)
    for k in range(Nz):
        if k > 0:
            coeff_l = (dt * inv_Pe_h2) / (ds[k] * dsc[k - 1])
            a_tri[k] = -coeff_l
            b_tri[k] += coeff_l
        if k < Nz - 1:
            coeff_r = (dt * inv_Pe_h2) / (ds[k] * dsc[k])
            c_tri[k] = -coeff_r
            b_tri[k] += coeff_r

    # Fixed initial values
    c_old = c.copy()
    th_old = -math.expm1(-min(max(q, -0.5), 60.0))

    c_cur = c.copy()
    q_cur = q
    c_s = float(c_cur[-1])

    # Damped Newton loop (usually converges in 2-5 iterations)
    for _it in range(25):
        J, dJ_dc, dJ_dq, c_s = _eval_robin_flux_and_derivs(
            c_cur[Nz - 1], q_cur, h, Pe_perp, Bi, C, La, A_a, A_d, c_cmc_hat, delta_s_wall
        )

        # Residual R_c for bulk cells: (I - dt*L_diff) c_cur - c_old + (bulk_fac/ds_{Nz-1})*J*e_{Nz-1}
        R_c = np.empty(Nz)
        for k in range(Nz):
            val = b_tri[k] * c_cur[k] - c_old[k]
            if k > 0:
                val += a_tri[k] * c_cur[k - 1]
            if k < Nz - 1:
                val += c_tri[k] * c_cur[k + 1]
            R_c[k] = val
        R_c[Nz - 1] += (bulk_fac / ds[Nz - 1]) * J

        qs = min(max(q_cur, -0.5), 60.0)
        th_cur = -math.expm1(-qs)
        dth_dq = math.exp(-qs)
        R_q = (th_cur - th_old) - surf_fac * J + dt * gamma_s * th_cur

        max_res = abs(R_q)
        for k in range(Nz):
            if abs(R_c[k]) > max_res:
                max_res = abs(R_c[k])
        if max_res < 1e-13:
            break

        # Linearize Jacobian:
        # Bulk block M = T + beta_c * e_{N-1} e_{N-1}^T, where beta_c = (bulk_fac/ds_{N-1}) * dJ_dc
        beta_c = (bulk_fac / ds[Nz - 1]) * dJ_dc
        b_mod = b_tri.copy()
        b_mod[Nz - 1] += beta_c

        # Solve M * u = -R_c and M * v = e_{N-1} (for Schur complement of dq)
        rhs_u = -R_c
        rhs_v = np.zeros(Nz)
        rhs_v[Nz - 1] = 1.0
        u_vec = _solve_tridiag_thomas(a_tri, b_mod, c_tri, rhs_u, Nz)
        v_vec = _solve_tridiag_thomas(a_tri, b_mod, c_tri, rhs_v, Nz)

        # Surface equation: dR_q/dq * dq + dR_q/dc_last * dc_last = -R_q
        # With M * dc + col_q * dq = -R_c, col_q = (bulk_fac/ds_{N-1}) * dJ_dq * e_{N-1}
        # => dc = u_vec - alpha_q * dq * v_vec
        alpha_q = (bulk_fac / ds[Nz - 1]) * dJ_dq
        dRq_dq = (1.0 + dt * gamma_s) * dth_dq - surf_fac * dJ_dq
        dRq_dclast = -surf_fac * dJ_dc

        denom_q = dRq_dq - dRq_dclast * alpha_q * v_vec[Nz - 1]
        if abs(denom_q) < 1e-30:
            denom_q = 1e-30 if denom_q >= 0.0 else -1e-30
        dq_step = (-R_q - dRq_dclast * u_vec[Nz - 1]) / denom_q
        dc_step = u_vec - alpha_q * dq_step * v_vec

        # Positivity & q-step damping
        omega = 1.0
        if dq_step < -4.0:
            omega = min(omega, 4.0 / (-dq_step))
        elif dq_step > 4.0:
            omega = min(omega, 4.0 / dq_step)
        for k in range(Nz):
            if c_cur[k] + omega * dc_step[k] < 0.0:
                if dc_step[k] < -1e-30:
                    omega = min(omega, 0.95 * c_cur[k] / (-dc_step[k]))
        if q_cur + omega * dq_step < 0.0:
            if dq_step < -1e-30:
                omega = min(omega, 0.95 * q_cur / (-dq_step))

        q_cur += omega * dq_step
        for k in range(Nz):
            c_cur[k] = max(0.0, c_cur[k] + omega * dc_step[k])

        if omega == 1.0 and abs(dq_step) < 1e-13 and np.max(np.abs(dc_step)) < 1e-13:
            break

    # Final consistent c_s
    _, _, _, c_s = _eval_robin_flux_and_derivs(
        c_cur[Nz - 1], q_cur, h, Pe_perp, Bi, C, La, A_a, A_d, c_cmc_hat, delta_s_wall
    )
    return c_cur, q_cur, c_s


@nb.njit(cache=True)
def step_1d_cell_two_species_implicit(
    c1: np.ndarray,
    cm: np.ndarray,
    q: float,
    h: float,
    dt: float,
    ds: np.ndarray,
    dsc: np.ndarray,
    delta_s_wall: float,
    Pe_perp: float,
    rho_D: float,
    Bi: float,
    C: float,
    La: float,
    A_a: float,
    A_d: float,
    c_cmc_hat: float,
    tau_mic: float,
    gamma_s: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Two-species finite-rate micelle dissociation step:
    - Monomer c1 diffuses with Pe_perp and adsorbs at s_z = 1/2 (coupled to c1_s <= c_cmc_hat).
    - Micellar excess cm diffuses with Pe_perp / rho_D (zero surface flux).
    - Local Aniansson-Wall relaxation exchanges (c1, cm) conserving c1 + cm.
    """
    Nz = len(c1)
    # 1. Half-step micelle exchange (exact exponential relaxation per cell conserving c1+cm)
    c1_w = c1.copy()
    cm_w = cm.copy()
    if tau_mic <= 1e-12:
        for k in range(Nz):
            ctot = c1_w[k] + cm_w[k]
            c1_w[k] = min(ctot, c_cmc_hat)
            cm_w[k] = ctot - c1_w[k]
    else:
        fac = -math.expm1(-0.5 * dt / tau_mic)
        for k in range(Nz):
            ctot = c1_w[k] + cm_w[k]
            c1_eq = min(ctot, c_cmc_hat)
            dc1 = fac * (c1_eq - c1_w[k])
            if dc1 > cm_w[k]:
                dc1 = cm_w[k]
            elif dc1 < -c1_w[k]:
                dc1 = -c1_w[k]
            c1_w[k] += dc1
            cm_w[k] -= dc1

    # 2. Monomer diffusion + surface sorption (no CMC clamp needed if c1 <= c_cmc, keep c_cmc_hat=1e30 or clamp)
    c1_w, q_new, c1_s = step_1d_cell_implicit(
        c1_w, q, h, dt, ds, dsc, delta_s_wall,
        Pe_perp, Bi, C, La, A_a, A_d, 1e30, gamma_s
    )

    # 3. Micelle diffusion with zero-flux BCs
    if rho_D > 0.0:
        inv_Pe_m_h2 = rho_D / max(Pe_perp * h * h, 1e-30)
        a_m = np.zeros(Nz)
        b_m = np.ones(Nz)
        c_m = np.zeros(Nz)
        for k in range(Nz):
            if k > 0:
                cl = (dt * inv_Pe_m_h2) / (ds[k] * dsc[k - 1])
                a_m[k] = -cl
                b_m[k] += cl
            if k < Nz - 1:
                cr = (dt * inv_Pe_m_h2) / (ds[k] * dsc[k])
                c_m[k] = -cr
                b_m[k] += cr
        cm_w = _solve_tridiag_thomas(a_m, b_m, c_m, cm_w, Nz)
        for k in range(Nz):
            if cm_w[k] < 0.0:
                cm_w[k] = 0.0

    # 4. Second half-step micelle exchange
    if tau_mic <= 1e-12:
        for k in range(Nz):
            ctot = c1_w[k] + cm_w[k]
            c1_w[k] = min(ctot, c_cmc_hat)
            cm_w[k] = ctot - c1_w[k]
    else:
        fac = -math.expm1(-0.5 * dt / tau_mic)
        for k in range(Nz):
            ctot = c1_w[k] + cm_w[k]
            c1_eq = min(ctot, c_cmc_hat)
            dc1 = fac * (c1_eq - c1_w[k])
            if dc1 > cm_w[k]:
                dc1 = cm_w[k]
            elif dc1 < -c1_w[k]:
                dc1 = -c1_w[k]
            c1_w[k] += dc1
            cm_w[k] -= dc1

    return c1_w, cm_w, q_new, c1_s


def solve_transmembrane_1d(
    Pe_perp: float = 100.0,
    Bi: float = 1.0,
    C: float = 1.0,
    La: float = 0.1,
    A_F: float = 0.0,
    A_a: float = 0.0,
    La_cmc: float = math.inf,
    Nz: int = 32,
    beta: float = 2.5,
    t_end: float = 10.0,
    n_steps: int = 500,
    ic_mode: str = "bulk_only",
    h_func=None,
    gamma_func=None,
    two_species: bool = False,
    tau_mic: float = 0.0,
    rho_D: float = 0.2,
    t_eval: np.ndarray | None = None,
) -> dict:
    """Solve standalone 1D Lagrangian cross-film diffusion + nonlinear sorption."""
    grid = make_sz_grid(Nz=Nz, beta=beta)
    A_d = A_F + A_a
    c_cmc_hat = (La_cmc / La) if math.isfinite(La_cmc) else 1e30

    if ic_mode == "bulk_only":
        if two_species and math.isfinite(La_cmc) and La > La_cmc:
            c = np.full(Nz, c_cmc_hat, dtype=float)
            cm = np.full(Nz, max(0.0, 1.0 - c_cmc_hat), dtype=float)
        else:
            c = np.ones(Nz, dtype=float)
            cm = np.zeros(Nz, dtype=float)
        q = 0.0
    elif ic_mode == "all_surface":
        c = np.zeros(Nz, dtype=float)
        cm = np.zeros(Nz, dtype=float)
        # Match total inventory C * 1.0 + 0 on surface -> theta_init = min(C, 0.999)
        th_init = min(0.999, C)
        q = -math.log1p(-th_init)
    else:
        raise ValueError(f"Unknown ic_mode: {ic_mode}")

    # Time grid (stretched near t=0 if t_eval not given, or uniform n_steps)
    if n_steps < 10:
        n_steps = 10
    t_nodes = np.linspace(0.0, t_end, n_steps + 1)
    dt_arr = np.diff(t_nodes)

    # Initial total mass (accounting for parcel area A(t) = 1/h(t) when h varies)
    h0 = 1.0 if h_func is None else float(h_func(0.0))
    th0 = -math.expm1(-q)
    c_bar0 = float(2.0 * np.sum(grid.ds * (c + cm)))
    # In a stretching parcel A(t)*h(t) = h0: parcel surfactant = A(t)*(theta/C + h*c_bar) = (h0/h)*(theta/C) + h0*c_bar
    mass0 = (th0 / C) + h0 * c_bar0

    t_out = [0.0]
    th_out = [th0]
    c_bar_out = [c_bar0]
    c_s_out = [float(c[-1])]
    c_mid_out = [float(c[0])]
    h_out = [h0]
    mass_err_out = [0.0]
    c_min_out = [float(np.min(c))]

    for step_idx in range(n_steps):
        t_mid = 0.5 * (t_nodes[step_idx] + t_nodes[step_idx + 1])
        dt = dt_arr[step_idx]
        h_mid = 1.0 if h_func is None else float(h_func(t_mid))
        h_new = 1.0 if h_func is None else float(h_func(t_nodes[step_idx + 1]))
        # Exact parcel stretching rate gamma_s = (A_new - A_old)/(A_mid*dt) or provided gamma_func
        if gamma_func is not None:
            gamma_s = float(gamma_func(t_mid))
        elif h_func is not None:
            h_old = float(h_func(t_nodes[step_idx]))
            gamma_s = ((h0 / h_new) - (h0 / h_old)) / ((h0 / h_mid) * dt)
        else:
            gamma_s = 0.0

        if two_species:
            c, cm, q, c_s = step_1d_cell_two_species_implicit(
                c, cm, q, h_mid, dt, grid.ds, grid.dsc, grid.delta_s_wall,
                Pe_perp, rho_D, Bi, C, La, A_a, A_d, c_cmc_hat, tau_mic, gamma_s
            )
        else:
            c, q, c_s = step_1d_cell_implicit(
                c, q, h_mid, dt, grid.ds, grid.dsc, grid.delta_s_wall,
                Pe_perp, Bi, C, La, A_a, A_d, c_cmc_hat, gamma_s
            )

        th = -math.expm1(-q)
        c_bar = float(2.0 * np.sum(grid.ds * (c + cm)))
        mass_cur = (h0 / h_new) * (th / C) + h0 * c_bar
        rel_err = abs(mass_cur - mass0) / max(mass0, 1e-30)

        t_out.append(float(t_nodes[step_idx + 1]))
        th_out.append(th)
        c_bar_out.append(c_bar)
        c_s_out.append(float(c_s))
        c_mid_out.append(float(c[0]))
        h_out.append(h_new)
        mass_err_out.append(rel_err)
        c_min_out.append(float(np.min(c)))

    t_arr = np.array(t_out)
    th_arr = np.array(th_out)
    cbar_arr = np.array(c_bar_out)
    cs_arr = np.array(c_s_out)
    cmid_arr = np.array(c_mid_out)

    if t_eval is not None:
        th_arr = np.interp(t_eval, t_arr, th_arr)
        cbar_arr = np.interp(t_eval, t_arr, cbar_arr)
        cs_arr = np.interp(t_eval, t_arr, cs_arr)
        cmid_arr = np.interp(t_eval, t_arr, cmid_arr)
        t_arr = np.asarray(t_eval, dtype=float)

    return {
        "t": t_arr,
        "theta": th_arr,
        "c_bar": cbar_arr,
        "c_s": cs_arr,
        "c_mid": cmid_arr,
        "c_final_profile": (c + cm),
        "s_centers": grid.s_centers,
        "max_rel_mass_err": float(np.max(mass_err_out)),
        "min_c": float(np.min(c_min_out)),
        "max_theta": float(np.max(th_out)),
    }
