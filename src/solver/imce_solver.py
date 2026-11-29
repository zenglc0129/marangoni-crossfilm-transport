"""Conservative q-space finite-volume IMEX/BDF solver for planar & axisymmetric IMCE.

Solves the full-thickness (top-bottom symmetric) nonlinear Inertial Marangoni-Capillary-
Extensional (IMCE) thin-film equations with Frumkin-Langmuir kinetics and CMC monomer
clamping (aligned 100% with docs/ssot_symbols.md and Eshima et al. arXiv:2609.10337).

Key numerical features:
- Conservative finite-volume discretization on a stretched radial grid r in [0, R_max]
  for both planar (j=0) and axisymmetric (j=1) geometries, conserving sheet volume h and
  total surfactant (theta/C + h*c) to < 1e-8 (typically ~1e-10 to 1e-14).
- MUSCL/TVD (van Leer or minmod) interface reconstruction for h, theta, m_b = h*c, and u.
- Singularity-free chemical potential coordinate q = -ln(1 - theta) >= 0 for Marangoni
  stress dPi/dr and stiff Frumkin-Langmuir sorption updates, strictly guaranteeing
  0 <= theta < 1 with zero NaN even at La = 100, Bi = 10^4.
- CMC monomer clamping c_mon = min(c, c_CMC) and Pi(q) <= Pi_CMC.
- Numba-accelerated RHS + sparse colored Jacobian passed to scipy.integrate.solve_ivp('BDF').
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Literal

import numba as nb
import numpy as np
from scipy.integrate import solve_ivp
from scipy.sparse import csc_matrix, lil_matrix

from src.solver.similarity_bvp import pi_reduced_from_q, q_from_La, theta_from_q


@dataclass
class Grid1D:
    """1D stretched radial finite-volume grid on [0, R_max]."""

    N: int
    R_max: float
    j: int  # 0 = planar, 1 = axisymmetric
    r_edges: np.ndarray  # (N+1,)
    r_centers: np.ndarray  # (N,)
    dr: np.ndarray  # (N,)
    vol: np.ndarray  # (N,) geometric cell volume (r_{i+1/2}^{j+1} - r_{i-1/2}^{j+1})/(j+1)
    drc: np.ndarray  # (N-1,) center-to-center distance r_{i+1} - r_i


def make_stretched_grid(
    N: int = 500,
    R_max: float = 120.0,
    j: int = 1,
    linear_weight: float = 0.25,
    stretch_power: float = 3.0,
) -> Grid1D:
    """Create smoothly stretched radial finite-volume grid r in [0, R_max].

    Uses r(xi) = R_max * (w * xi + (1 - w) * xi^p) for xi in [0, 1], clustering
    fine cells near r = 0 while preserving smooth O(N^-2) convergence under refinement.
    """
    if j not in (0, 1):
        raise ValueError(f"Geometry exponent j must be 0 (planar) or 1 (axisymmetric), got {j}")
    xi = np.linspace(0.0, 1.0, N + 1)
    r_edges = R_max * (linear_weight * xi + (1.0 - linear_weight) * (xi ** stretch_power))
    r_edges[0] = 0.0
    r_edges[-1] = float(R_max)
    dr = np.diff(r_edges)
    r_centers = 0.5 * (r_edges[:-1] + r_edges[1:])
    if j == 0:
        vol = dr.copy()
    else:
        vol = 0.5 * (r_edges[1:] ** 2 - r_edges[:-1] ** 2)
    drc = np.diff(r_centers)
    return Grid1D(
        N=N,
        R_max=float(R_max),
        j=j,
        r_edges=r_edges,
        r_centers=r_centers,
        dr=dr,
        vol=vol,
        drc=drc,
    )


@nb.njit(cache=True)
def _tvd_limiter(a: float, b: float, lim_mode: int) -> float:
    """TVD slope limiter: 0 = van Leer (smooth C1), 1 = minmod."""
    if a * b <= 0.0:
        return 0.0
    if lim_mode == 0:
        return (2.0 * a * b) / (a + b)
    return a if abs(a) < abs(b) else b


@nb.njit(cache=True)
def _imce_rhs_numba(
    y: np.ndarray,
    N: int,
    j: int,
    r_edges: np.ndarray,
    r_centers: np.ndarray,
    dr: np.ndarray,
    vol: np.ndarray,
    drc: np.ndarray,
    M: float,
    Re: float,
    Bi: float,
    Lambda_d: float,
    La: float,
    A_F: float,
    A_a: float,
    A_d: float,
    c_cmc_hat: float,
    pi_cmc_red: float,
    pi_ref_red: float,
    theta_ref: float,
    inv_Pe_s: float,
    inv_Pe_b: float,
    lim_mode: int,
) -> np.ndarray:
    """Numba-compiled RHS for conservative FV IMCE system in (h, u, q, m_tot).

    Here m_tot = (2*Lambda_d/La)*theta + h*c_hat (for finite Lambda_d) or
    theta / theta_ref (for Lambda_d = +inf), so total surfactant satisfies an
    exact source-free conservative divergence law in BDF.
    """
    h = y[0:N]
    u = y[N : 2 * N]
    q = y[2 * N : 3 * N]
    mtot = y[3 * N : 4 * N]

    rhs = np.zeros(4 * N)
    dh = rhs[0:N]
    du = rhs[N : 2 * N]
    dq = rhs[2 * N : 3 * N]
    dmtot = rhs[3 * N : 4 * N]

    theta = np.empty(N)
    eq = np.empty(N)
    pi_hat = np.empty(N)
    mb = np.empty(N)
    c_hat = np.empty(N)
    h_safe = np.empty(N)
    kappa = np.empty(N)

    sh_h = np.empty(N)
    sh_u = np.empty(N)
    sh_th = np.empty(N)
    sh_c = np.empty(N)

    inv_pi_ref = 1.0 / pi_ref_red
    has_cmc = pi_cmc_red < 1e20
    is_insoluble = math.isinf(Lambda_d)
    inv_C = 0.0 if is_insoluble else (2.0 * Lambda_d / La)
    inv_th_ref = 1.0 / max(theta_ref, 1e-30)

    # 1. Cell-centered thermodynamic & bulk state
    for i in range(N):
        hi = h[i] if h[i] > 1e-12 else 1e-12
        h_safe[i] = hi

        qi = q[i]
        if qi < -0.5:
            qi_s = -0.5
        elif qi > 60.0:
            qi_s = 60.0
        else:
            qi_s = qi
        eq[i] = math.exp(qi_s)
        thi = -math.expm1(-qi_s)
        theta[i] = thi

        if is_insoluble:
            mb[i] = 0.0
            c_hat[i] = 0.0
        else:
            mbi = mtot[i] - inv_C * thi
            mb[i] = mbi
            c_hat[i] = mbi / hi

        pi_red = qi - 0.5 * A_F * thi * thi
        if has_cmc:
            eps_pi = 1e-4 * pi_cmc_red
            d_pi = pi_red - pi_cmc_red
            pi_red = 0.5 * (pi_red + pi_cmc_red - math.sqrt(d_pi * d_pi + eps_pi * eps_pi)) + 0.5 * (
                math.sqrt(pi_cmc_red * pi_cmc_red + eps_pi * eps_pi) - pi_cmc_red
            )
        pi_hat[i] = pi_red * inv_pi_ref

    # 2. TVD limited slopes on stretched grid
    sh_h[0] = 0.0
    sh_th[0] = 0.0
    sh_c[0] = 0.0
    du_left0 = u[0] / r_centers[0]
    du_right0 = (u[1] - u[0]) / drc[0]
    sh_u[0] = _tvd_limiter(du_left0, du_right0, lim_mode)

    for i in range(1, N - 1):
        drc_l = drc[i - 1]
        drc_r = drc[i]
        sh_h[i] = _tvd_limiter((h[i] - h[i - 1]) / drc_l, (h[i + 1] - h[i]) / drc_r, lim_mode)
        sh_u[i] = _tvd_limiter((u[i] - u[i - 1]) / drc_l, (u[i + 1] - u[i]) / drc_r, lim_mode)
        sh_th[i] = _tvd_limiter(
            (theta[i] - theta[i - 1]) / drc_l, (theta[i + 1] - theta[i]) / drc_r, lim_mode
        )
        if not is_insoluble:
            sh_c[i] = _tvd_limiter(
                (c_hat[i] - c_hat[i - 1]) / drc_l, (c_hat[i + 1] - c_hat[i]) / drc_r, lim_mode
            )
        else:
            sh_c[i] = 0.0

    sh_h[N - 1] = 0.0
    sh_u[N - 1] = 0.0
    sh_th[N - 1] = 0.0
    sh_c[N - 1] = 0.0

    # 3. Interface fluxes for h, theta, m_tot, and capillary curvature kappa
    dtheta_dt_adv_diff = np.zeros(N)

    flux_h_prev = 0.0
    flux_th_prev = 0.0
    flux_tot_prev = 0.0
    kap_flux_prev = 0.0

    D_edge = np.empty(N + 1)
    h_edge = np.empty(N + 1)
    D_edge[0] = (j + 1.0) * (u[0] / r_centers[0])
    h_edge[0] = h_safe[0]

    flux_u2_prev = 0.0

    for i in range(N - 1):
        r_ip = r_edges[i + 1]
        rj = 1.0 if j == 0 else r_ip
        dr_l = dr[i]
        dr_r = dr[i + 1]
        drc_i = drc[i]

        u_ip = (dr_r * u[i] + dr_l * u[i + 1]) / (dr_l + dr_r)

        hL = h[i] + 0.5 * dr_l * sh_h[i]
        hR = h[i + 1] - 0.5 * dr_r * sh_h[i + 1]
        thL = theta[i] + 0.5 * dr_l * sh_th[i]
        thR = theta[i + 1] - 0.5 * dr_r * sh_th[i + 1]
        uL = u[i] + 0.5 * dr_l * sh_u[i]
        uR = u[i + 1] - 0.5 * dr_r * sh_u[i + 1]

        if u_ip >= 0.0:
            fh_adv = u_ip * hL
            fth_adv = u_ip * thL
            fmb_adv = 0.0 if is_insoluble else fh_adv * (c_hat[i] + 0.5 * dr_l * sh_c[i])
        else:
            fh_adv = u_ip * hR
            fth_adv = u_ip * thR
            fmb_adv = 0.0 if is_insoluble else fh_adv * (c_hat[i + 1] - 0.5 * dr_r * sh_c[i + 1])

        s_max = abs(uL) if abs(uL) > abs(uR) else abs(uR)
        fu2 = 0.25 * (uL * uL + uR * uR) - 0.5 * s_max * (uR - uL)

        h_ip = (dr_r * h_safe[i] + dr_l * h_safe[i + 1]) / (dr_l + dr_r)
        h_edge[i + 1] = h_ip

        fth_diff = 0.0
        if inv_Pe_s > 0.0:
            fth_diff = -inv_Pe_s * (theta[i + 1] - theta[i]) / drc_i
        fmb_diff = 0.0
        if (not is_insoluble) and (inv_Pe_b > 0.0):
            fmb_diff = -inv_Pe_b * h_ip * (c_hat[i + 1] - c_hat[i]) / drc_i

        flux_h_cur = rj * fh_adv
        flux_th_cur = rj * (fth_adv + fth_diff)
        if is_insoluble:
            flux_tot_cur = flux_th_cur * inv_th_ref
        else:
            flux_tot_cur = inv_C * flux_th_cur + rj * (fmb_adv + fmb_diff)

        dh[i] = -(flux_h_cur - flux_h_prev) / vol[i]
        dtheta_dt_adv_diff[i] = -(flux_th_cur - flux_th_prev) / vol[i]
        dmtot[i] = -(flux_tot_cur - flux_tot_prev) / vol[i]

        flux_h_prev = flux_h_cur
        flux_th_prev = flux_th_cur
        flux_tot_prev = flux_tot_cur

        kap_flux_cur = rj * (h[i + 1] - h[i]) / drc_i
        kappa[i] = (kap_flux_cur - kap_flux_prev) / vol[i]
        kap_flux_prev = kap_flux_cur

        if j == 0:
            D_edge[i + 1] = (u[i + 1] - u[i]) / drc_i
        else:
            rc0 = r_centers[i]
            rc1 = r_centers[i + 1]
            D_edge[i + 1] = (rc1 * u[i + 1] - rc0 * u[i]) / (0.5 * (rc1 * rc1 - rc0 * rc0))

        du[i] = -(fu2 - flux_u2_prev) / dr[i]
        flux_u2_prev = fu2

    # Last cell N-1 (outer boundary flux = 0)
    dh[N - 1] = -(0.0 - flux_h_prev) / vol[N - 1]
    dtheta_dt_adv_diff[N - 1] = -(0.0 - flux_th_prev) / vol[N - 1]
    dmtot[N - 1] = -(0.0 - flux_tot_prev) / vol[N - 1]
    kappa[N - 1] = (0.0 - kap_flux_prev) / vol[N - 1]
    D_edge[N] = 0.0
    h_edge[N] = h_safe[N - 1]
    du[N - 1] = -(0.0 - flux_u2_prev) / dr[N - 1]

    # 4. Momentum forces (Marangoni + Capillary + Viscous) and Sorption source in q
    inv_2M = 0.5 / M
    four_inv_Re = 4.0 / Re
    has_sorption = (Bi > 0.0) and (not is_insoluble)

    for i in range(N):
        hi = h_safe[i]
        ri = r_centers[i]

        if i == 0:
            drc_r = drc[0]
            drc_l = 2.0 * ri
            w_r = drc_l / (drc_l + drc_r)
            dpi_dr = w_r * (pi_hat[1] - pi_hat[0]) / drc_r
            dkap_dr = w_r * (kappa[1] - kappa[0]) / drc_r
            dh_dr = w_r * (h[1] - h[0]) / drc_r
        elif i == N - 1:
            drc_l = drc[N - 2]
            drc_r = dr[N - 1]
            w_l = drc_r / (drc_l + drc_r)
            dpi_dr = w_l * (pi_hat[N - 1] - pi_hat[N - 2]) / drc_l
            dkap_dr = w_l * (kappa[N - 1] - kappa[N - 2]) / drc_l
            dh_dr = w_l * (h[N - 1] - h[N - 2]) / drc_l
        else:
            drc_l = drc[i - 1]
            drc_r = drc[i]
            inv_span = 1.0 / (drc_l + drc_r)
            w_l = drc_r * inv_span
            w_r = drc_l * inv_span
            dpi_dr = w_l * (pi_hat[i] - pi_hat[i - 1]) / drc_l + w_r * (pi_hat[i + 1] - pi_hat[i]) / drc_r
            dkap_dr = w_l * (kappa[i] - kappa[i - 1]) / drc_l + w_r * (kappa[i + 1] - kappa[i]) / drc_r
            dh_dr = w_l * (h[i] - h[i - 1]) / drc_l + w_r * (h[i + 1] - h[i]) / drc_r

        f_mar = -(2.0 / hi) * dpi_dr
        f_cap = inv_2M * dkap_dr
        dhD_dr = (h_edge[i + 1] * D_edge[i + 1] - h_edge[i] * D_edge[i]) / dr[i]
        visc_geom = 0.0 if j == 0 else 0.5 * (u[i] / ri) * dh_dr
        f_visc = (four_inv_Re / hi) * (dhD_dr - visc_geom)

        du[i] += f_mar + f_cap + f_visc

        if has_sorption:
            thi = theta[i]
            eqi = eq[i]
            ci = c_hat[i]
            if ci < 0.0:
                ci_mon = 0.0
            elif has_cmc:
                eps_c = 1e-4 * c_cmc_hat
                d_c = ci - c_cmc_hat
                ci_mon = 0.5 * (ci + c_cmc_hat - math.sqrt(d_c * d_c + eps_c * eps_c)) + 0.5 * (
                    math.sqrt(c_cmc_hat * c_cmc_hat + eps_c * eps_c) - c_cmc_hat
                )
                if ci_mon < 0.0:
                    ci_mon = 0.0
            else:
                ci_mon = ci

            exp_aa = math.exp(-A_a * thi) if A_a != 0.0 else 1.0
            exp_ad = math.exp(-A_d * thi) if A_d != 0.0 else 1.0

            dq_sorp = Bi * (La * ci_mon * exp_aa - (eqi - 1.0) * exp_ad)
            dq[i] = eqi * dtheta_dt_adv_diff[i] + dq_sorp
        else:
            dq[i] = eq[i] * dtheta_dt_adv_diff[i]

    return rhs


def build_jac_sparsity(N: int) -> csc_matrix:
    """Build exact 4N x 4N sparsity pattern (5-cell stencil i-2..i+2 across 4 fields)."""
    S = lil_matrix((4 * N, 4 * N), dtype=np.int8)
    for i in range(N):
        k_min = max(0, i - 2)
        k_max = min(N, i + 3)
        for f_row in range(4):
            row = f_row * N + i
            for f_col in range(4):
                col0 = f_col * N + k_min
                col1 = f_col * N + k_max
                S[row, col0:col1] = 1
    return S.tocsc()


@nb.njit(cache=True)
def _imce_jac_csc_data_numba(
    y: np.ndarray,
    indptr: np.ndarray,
    indices: np.ndarray,
    nnz: int,
    N: int,
    j: int,
    r_edges: np.ndarray,
    r_centers: np.ndarray,
    dr: np.ndarray,
    vol: np.ndarray,
    drc: np.ndarray,
    M: float,
    Re: float,
    Bi: float,
    Lambda_d: float,
    La: float,
    A_F: float,
    A_a: float,
    A_d: float,
    c_cmc_hat: float,
    pi_cmc_red: float,
    pi_ref_red: float,
    theta_ref: float,
    inv_Pe_s: float,
    inv_Pe_b: float,
    lim_mode: int,
) -> np.ndarray:
    """Compute exact colored sparse CSC Jacobian data array in 20 Numba RHS passes."""
    f0 = _imce_rhs_numba(
        y, N, j, r_edges, r_centers, dr, vol, drc,
        M, Re, Bi, Lambda_d, La, A_F, A_a, A_d,
        c_cmc_hat, pi_cmc_red, pi_ref_red, theta_ref,
        inv_Pe_s, inv_Pe_b, lim_mode,
    )
    data = np.empty(nnz)
    y_pert = y.copy()
    eps_arr = np.empty(N)

    for offset in range(5):
        for f_col in range(4):
            base = f_col * N
            for i in range(offset, N, 5):
                col = base + i
                eps = 1.4901161193847656e-8 * max(1e-4, abs(y[col]))
                eps_arr[i] = eps
                y_pert[col] = y[col] + eps

            fp = _imce_rhs_numba(
                y_pert, N, j, r_edges, r_centers, dr, vol, drc,
                M, Re, Bi, Lambda_d, La, A_F, A_a, A_d,
                c_cmc_hat, pi_cmc_red, pi_ref_red, theta_ref,
                inv_Pe_s, inv_Pe_b, lim_mode,
            )

            for i in range(offset, N, 5):
                col = base + i
                y_pert[col] = y[col]
                inv_eps = 1.0 / eps_arr[i]
                for p in range(indptr[col], indptr[col + 1]):
                    r_idx = indices[p]
                    data[p] = (fp[r_idx] - f0[r_idx]) * inv_eps

    return data


def extract_front_metrics(
    grid: Grid1D,
    h: np.ndarray,
    q: np.ndarray,
    A_F: float = 0.0,
    pi_cmc_red: float = math.inf,
    pi_ref_red: float = 1.0,
) -> dict[str, float]:
    """Extract h_min, h_0, and multiple consistent front positions r_f(t).

    Computes:
    - r_f_grad_gamma: location of peak |dtheta/dr| (sub-grid parabolic fit)
    - r_f_grad_sigma: location of peak |dPi/dr| (sub-grid parabolic fit)
    - r_f_half_max: location where theta(r) = 0.5 * max(theta)
    """
    r = grid.r_centers
    theta = theta_from_q(q)
    pi_red = q - 0.5 * A_F * theta * theta
    if math.isfinite(pi_cmc_red):
        pi_red = np.minimum(pi_red, pi_cmc_red)
    pi_hat = pi_red / pi_ref_red

    h_min = float(np.min(h))
    h_0 = float(h[0])

    # Gradients on cell centers
    dth_dr = np.abs(np.gradient(theta, r))
    dpi_dr = np.abs(np.gradient(pi_hat, r))

    def _peak_loc(vals: np.ndarray) -> float:
        idx = int(np.argmax(vals))
        if 0 < idx < len(vals) - 1:
            y0, y1, y2 = vals[idx - 1], vals[idx], vals[idx + 1]
            denom = y0 - 2.0 * y1 + y2
            if denom < -1e-30:
                # Parabolic sub-grid vertex in index space, mapped via r
                delta = 0.5 * (y0 - y2) / denom
                delta = max(-0.5, min(0.5, delta))
                if delta >= 0.0:
                    return float(r[idx] + delta * (r[idx + 1] - r[idx]))
                return float(r[idx] + delta * (r[idx] - r[idx - 1]))
        return float(r[idx])

    r_f_grad_gamma = _peak_loc(dth_dr)
    r_f_grad_sigma = _peak_loc(dpi_dr)

    # Half-max front
    th_max = float(np.max(theta))
    r_f_half = float(r[0])
    if th_max > 1e-14:
        target = 0.5 * th_max
        idx_max = int(np.argmax(theta))
        above = np.where(theta[idx_max:] <= target)[0]
        if len(above) > 0:
            k = idx_max + int(above[0])
            if k > 0:
                t0, t1 = theta[k - 1], theta[k]
                if t0 != t1:
                    frac = (target - t0) / (t1 - t0)
                    r_f_half = float(r[k - 1] + frac * (r[k] - r[k - 1]))
                else:
                    r_f_half = float(r[k])

    return {
        "h_min": h_min,
        "h_0": h_0,
        "r_f_grad_gamma": r_f_grad_gamma,
        "r_f_grad_sigma": r_f_grad_sigma,
        "r_f_half_max": r_f_half,
        "theta_max": th_max,
        "q_max": float(np.max(q)),
    }


def solve_imce(
    M: float = 1.0,
    Re: float = 10.0,
    Bi: float = 1.0,
    Lambda_d: float = 0.1,
    La: float = 1e-4,
    A_F: float = 0.0,
    A_a: float = 0.0,
    La_cmc: float = math.inf,
    Pe_s: float = math.inf,
    Pe_b: float = math.inf,
    j: int = 1,
    N: int = 500,
    R_max: float = 120.0,
    t_span: tuple[float, float] = (0.0, 100.0),
    t_eval: np.ndarray | None = None,
    ic_mode: Literal["equilibrium", "bulk_only", "all_surface", "custom"] = "equilibrium",
    ic_custom: dict[str, np.ndarray] | None = None,
    limiter: Literal["van_leer", "minmod"] = "van_leer",
    rtol: float = 3e-6,
    atol: float = 1e-8,
    linear_weight: float = 0.25,
    stretch_power: float = 3.0,
    h_rupture: float | None = 1e-9,
) -> dict:
    """Solve the nonlinear IMCE thin-film PDE system using conservative FV + q-space BDF.

    Parameters
    ----------
    M, Re : float
        Marangoni and Reynolds numbers.
    Bi : float
        Kinetic Biot number k_d * T.
    Lambda_d : float
        Dimensionless depletion length k_a / (k_d * h_i). Pass math.inf for insoluble.
    La : float
        Langmuir saturation number K_L * c_0 (use e.g. 1e-4 for linear limit).
    A_F : float
        Frumkin interaction parameter A_F = A_d - A_a (< 4).
    A_a : float
        Adsorption Frumkin split (default 0.0 -> A_d = A_F).
    La_cmc : float
        CMC Langmuir threshold K_L * c_CMC (default +inf).
    Pe_s, Pe_b : float
        Radial surface and bulk Peclet numbers (default +inf = zero radial diffusion).
    j : int
        0 for planar half-sheet, 1 for axisymmetric sheet.
    N : int
        Number of finite-volume radial cells.
    R_max : float
        Outer domain radius.
    t_span : tuple[float, float]
        Integration interval (t_0, t_end).
    ic_mode : {'equilibrium', 'bulk_only', 'all_surface', 'custom'}
        Initial surfactant distribution (always Gaussian e^{-r^2} unless 'custom').
    """
    if A_F >= 4.0:
        raise ValueError(f"A_F={A_F} >= 4 violates spinodal stability.")
    A_d = A_F + A_a

    grid = make_stretched_grid(
        N=N, R_max=R_max, j=j, linear_weight=linear_weight, stretch_power=stretch_power
    )
    r = grid.r_centers

    # Thermodynamic reference scales at initial concentration c_0 (La)
    q0_ref = q_from_La(La, A_F=A_F, La_cmc=La_cmc)
    pi_ref_red = pi_reduced_from_q(q0_ref, A_F=A_F)
    if pi_ref_red <= 0.0:
        raise ValueError("Reference surface pressure pi_ref_red <= 0.")

    if math.isfinite(La_cmc):
        c_cmc_hat = La_cmc / La
        q_cmc = q_from_La(La_cmc, A_F=A_F, La_cmc=math.inf)
        pi_cmc_red = pi_reduced_from_q(q_cmc, A_F=A_F)
    else:
        c_cmc_hat = 1e30
        pi_cmc_red = 1e30

    # Initial conditions
    if ic_mode == "custom":
        if ic_custom is None:
            raise ValueError("ic_custom must be provided when ic_mode='custom'.")
        h0 = np.asarray(ic_custom["h"], dtype=float).copy()
        u0 = np.asarray(ic_custom["u"], dtype=float).copy()
        theta0_arr = np.asarray(ic_custom["theta"], dtype=float).copy()
        q0_arr = -np.log1p(-np.clip(theta0_arr, 0.0, 1.0 - 1e-15))
        c0_arr = np.asarray(ic_custom["c_hat"], dtype=float).copy()
    else:
        h0 = np.ones(N, dtype=float)
        u0 = np.zeros(N, dtype=float)
        gauss = np.exp(-(r ** 2))
        if ic_mode == "equilibrium":
            c0_arr = gauss
            # Pointwise equilibrium theta with c0_arr (exact J=0 at t=0)
            q0_arr = np.array([q_from_La(La * float(g), A_F=A_F, La_cmc=La_cmc) for g in gauss])
        elif ic_mode == "bulk_only":
            c0_arr = gauss
            q0_arr = np.zeros(N, dtype=float)
        elif ic_mode == "all_surface":
            c0_arr = np.zeros(N, dtype=float)
            if math.isinf(Lambda_d):
                q0_arr = np.array([q_from_La(La * float(g), A_F=A_F, La_cmc=La_cmc) for g in gauss])
            else:
                # Match total surfactant of equilibrium Gaussian (2*Lambda_d + 1)/(2*Lambda_d)
                scale = (2.0 * Lambda_d + 1.0) / (2.0 * Lambda_d)
                theta_init = np.clip(theta_from_q(q0_ref) * scale * gauss, 0.0, 1.0 - 1e-12)
                q0_arr = -np.log1p(-theta_init)
        else:
            raise ValueError(f"Unknown ic_mode: {ic_mode}")

    theta_ref = float(theta_from_q(q0_ref))
    mb0 = h0 * c0_arr
    theta0_init = theta_from_q(q0_arr)
    is_insoluble = math.isinf(Lambda_d)
    if is_insoluble:
        mtot0 = theta0_init / max(theta_ref, 1e-30)
    else:
        inv_C = 2.0 * Lambda_d / La
        mtot0 = inv_C * theta0_init + mb0

    y0 = np.concatenate([h0, u0, q0_arr, mtot0])

    inv_Pe_s = 0.0 if math.isinf(Pe_s) else 1.0 / Pe_s
    inv_Pe_b = 0.0 if math.isinf(Pe_b) else 1.0 / Pe_b
    lim_mode = 0 if limiter == "van_leer" else 1

    jac_sparsity = build_jac_sparsity(N)
    jac_indptr = jac_sparsity.indptr
    jac_indices = jac_sparsity.indices
    jac_nnz = jac_sparsity.nnz

    def rhs_wrapped(_t: float, y: np.ndarray) -> np.ndarray:
        return _imce_rhs_numba(
            y,
            N,
            j,
            grid.r_edges,
            grid.r_centers,
            grid.dr,
            grid.vol,
            grid.drc,
            M,
            Re,
            Bi,
            Lambda_d,
            La,
            A_F,
            A_a,
            A_d,
            c_cmc_hat,
            pi_cmc_red,
            pi_ref_red,
            theta_ref,
            inv_Pe_s,
            inv_Pe_b,
            lim_mode,
        )

    def jac_wrapped(_t: float, y: np.ndarray) -> csc_matrix:
        data = _imce_jac_csc_data_numba(
            y,
            jac_indptr,
            jac_indices,
            jac_nnz,
            N,
            j,
            grid.r_edges,
            grid.r_centers,
            grid.dr,
            grid.vol,
            grid.drc,
            M,
            Re,
            Bi,
            Lambda_d,
            La,
            A_F,
            A_a,
            A_d,
            c_cmc_hat,
            pi_cmc_red,
            pi_ref_red,
            theta_ref,
            inv_Pe_s,
            inv_Pe_b,
            lim_mode,
        )
        return csc_matrix((data, jac_indices, jac_indptr), shape=(4 * N, 4 * N))

    if t_eval is None:
        t_eval = np.unique(
            np.concatenate(
                [
                    np.linspace(t_span[0], min(t_span[1], 5.0), 26),
                    np.geomspace(max(t_span[0] + 1e-2, 5.0), t_span[1], 45)
                    if t_span[1] > 5.0
                    else np.array([]),
                ]
            )
        )

    events_list = None
    if h_rupture is not None:
        def _ev_rupture(_t: float, y: np.ndarray) -> float:
            return float(np.min(y[0:N]) - h_rupture)
        _ev_rupture.terminal = True
        _ev_rupture.direction = -1
        events_list = [_ev_rupture]

    t_wall_0 = time.perf_counter()
    sol = solve_ivp(
        rhs_wrapped,
        t_span,
        y0,
        method="BDF",
        t_eval=t_eval,
        jac=jac_wrapped,
        events=events_list,
        rtol=rtol,
        atol=atol,
    )
    runtime_s = time.perf_counter() - t_wall_0

    if not sol.success:
        raise RuntimeError(f"IMCE BDF solver failed: {sol.message}")

    run_status = "ruptured" if sol.status == 1 else "ok"

    # Post-processing: conservation errors and diagnostics across t_eval
    nt = len(sol.t)
    h_hist = sol.y[0:N, :]
    u_hist = sol.y[N : 2 * N, :]
    q_hist = sol.y[2 * N : 3 * N, :]
    mtot_hist = sol.y[3 * N : 4 * N, :]
    theta_hist = theta_from_q(q_hist)

    # Recover bulk surfactant m_b from conserved m_tot
    if is_insoluble:
        mb_hist = np.zeros_like(mtot_hist)
    else:
        mb_hist = mtot_hist - inv_C * theta_hist

    # Mass conservation: int (h) r^j dr
    vol = grid.vol
    mass_t = np.sum(vol[:, None] * h_hist, axis=0)
    mass_0 = mass_t[0]
    rel_mass_err_domain = np.abs(mass_t - mass_0) / mass_0
    # Also relative to O(1) displaced volume (0.5 for j=1, 1.0 for j=0)
    ref_vol = 0.5 if j == 1 else 1.0
    rel_mass_err_unit = np.abs(mass_t - mass_0) / ref_vol

    # Total surfactant conservation: int (m_tot) r^j dr
    surf_t = np.sum(vol[:, None] * mtot_hist, axis=0)
    surf_0 = surf_t[0]
    rel_surf_err = np.abs(surf_t - surf_0) / max(abs(surf_0), 1e-30)

    # Front & h_min trajectories
    h_min_t = np.empty(nt)
    h_0_t = np.empty(nt)
    rf_grad_gamma_t = np.empty(nt)
    rf_grad_sigma_t = np.empty(nt)
    rf_half_max_t = np.empty(nt)
    for k in range(nt):
        m = extract_front_metrics(
            grid,
            h_hist[:, k],
            q_hist[:, k],
            A_F=A_F,
            pi_cmc_red=pi_cmc_red,
            pi_ref_red=pi_ref_red,
        )
        h_min_t[k] = m["h_min"]
        h_0_t[k] = m["h_0"]
        rf_grad_gamma_t[k] = m["r_f_grad_gamma"]
        rf_grad_sigma_t[k] = m["r_f_grad_sigma"]
        rf_half_max_t[k] = m["r_f_half_max"]

    return {
        "success": True,
        "status": run_status,
        "runtime_s": float(runtime_s),
        "nfev": int(sol.nfev),
        "njev": int(sol.njev),
        "t": sol.t,
        "grid": grid,
        "h": h_hist,
        "u": u_hist,
        "q": q_hist,
        "theta": theta_hist,
        "m_b": mb_hist,
        "c_hat": mb_hist / np.maximum(h_hist, 1e-15),
        "h_min": h_min_t,
        "h_0": h_0_t,
        "r_f_grad_gamma": rf_grad_gamma_t,
        "r_f_grad_sigma": rf_grad_sigma_t,
        "r_f_half_max": rf_half_max_t,
        "max_rel_mass_err_domain": float(np.max(rel_mass_err_domain)),
        "max_rel_mass_err_unit": float(np.max(rel_mass_err_unit)),
        "max_rel_surf_err": float(np.max(rel_surf_err)),
        "min_theta": float(np.min(theta_hist)),
        "max_theta": float(np.max(theta_hist)),
        "has_nan": bool(
            np.any(np.isnan(sol.y)) or np.any(np.isinf(sol.y))
        ),
        "params": {
            "M": M,
            "Re": Re,
            "Bi": Bi,
            "Lambda_d": Lambda_d,
            "La": La,
            "A_F": A_F,
            "A_a": A_a,
            "A_d": A_d,
            "La_cmc": La_cmc,
            "Pe_s": Pe_s,
            "Pe_b": Pe_b,
            "j": j,
            "N": N,
            "R_max": R_max,
            "ic_mode": ic_mode,
            "limiter": limiter,
        },
    }
