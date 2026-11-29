"""Coupled 2D (r, s_z) Transmembrane-IMCE Solver via Second-Order Strang Splitting.

Evolves full-thickness h(r,t), velocity u(r,t), surface chemical potential q(r,t),
and cross-film bulk concentrations c(r, s_z, t) on a stretched radial grid r in [0, R_max]
and boundary-layer-stretched Lagrangian normal grid s_z = z/h(r,t) in [0, 1/2].

Architecture (per Strang macro-step dt_split):
  1. Half-step (dt/2): Numba 1D cross-film diffusion + nonlinear Frumkin-Langmuir sorption
     (with outer-half-cell Robin closure & optional two-species finite-rate micelles)
     at fixed h_i, conserving theta_i/C + 2*h_i*sum(ds_k * c_{i,k}) to < 1e-14.
  2. Full-step (dt): Closed 3*Nr conservative FV + q-space BDF hydrodynamic step for (h, u, q)
     with Bi=0 (15-color sparse Jacobian), followed by free-stream-preserving SSP-RK2 TVD
     advection-diffusion of bulk layers m_{b,i,k} = h_i * c_{i,k} using the exact discrete
     mass flux F_h = -sum_{m<=i} vol_m (h_m^{n+1} - h_m^n) / dt.
     Preserves uniform c == 1 to machine precision (~1e-14) and guarantees c >= 0, 0 <= theta < 1.
  3. Half-step (dt/2): Numba 1D cross-film diffusion + sorption.
"""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Literal

import h5py
import numba as nb
import numpy as np
from scipy.integrate import solve_ivp
from scipy.sparse import csc_matrix, lil_matrix

from src.solver.imce_solver import Grid1D, _tvd_limiter, extract_front_metrics, make_stretched_grid
from src.solver.similarity_bvp import pi_reduced_from_q, q_from_La, theta_from_q
from src.solver.transmembrane_1d import (
    Grid1DZ,
    make_sz_grid,
    step_1d_cell_implicit,
    step_1d_cell_two_species_implicit,
)


@nb.njit(cache=True)
def _hydro_3field_rhs_numba(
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
    A_F: float,
    pi_cmc_red: float,
    pi_ref_red: float,
    inv_Pe_s: float,
    lim_mode: int,
) -> np.ndarray:
    """Closed 3*N conservative RHS for (h, u, theta) without bulk sorption (Strang Step B)."""
    h = y[0:N]
    u = y[N : 2 * N]
    th_in = y[2 * N : 3 * N]

    rhs = np.zeros(3 * N)
    dh = rhs[0:N]
    du = rhs[N : 2 * N]
    dtheta_out = rhs[2 * N : 3 * N]

    theta = np.empty(N)
    pi_hat = np.empty(N)
    h_safe = np.empty(N)
    kappa = np.empty(N)
    sh_h = np.empty(N)
    sh_u = np.empty(N)
    sh_th = np.empty(N)

    inv_pi_ref = 1.0 / pi_ref_red
    has_cmc = pi_cmc_red < 1e20

    for i in range(N):
        hi = h[i] if h[i] > 1e-12 else 1e-12
        h_safe[i] = hi
        thi = th_in[i]
        if thi < 0.0:
            thi = 0.0
        elif thi > 1.0 - 1e-14:
            thi = 1.0 - 1e-14
        theta[i] = thi
        qi = -math.log1p(-thi)
        pi_red = qi - 0.5 * A_F * thi * thi
        if has_cmc:
            eps_pi = 1e-4 * pi_cmc_red
            d_pi = pi_red - pi_cmc_red
            pi_red = 0.5 * (pi_red + pi_cmc_red - math.sqrt(d_pi * d_pi + eps_pi * eps_pi)) + 0.5 * (
                math.sqrt(pi_cmc_red * pi_cmc_red + eps_pi * eps_pi) - pi_cmc_red
            )
        pi_hat[i] = pi_red * inv_pi_ref

    sh_h[0] = 0.0
    sh_th[0] = 0.0
    sh_u[0] = _tvd_limiter(u[0] / r_centers[0], (u[1] - u[0]) / drc[0], lim_mode)
    for i in range(1, N - 1):
        dl = drc[i - 1]
        dr_ = drc[i]
        sh_h[i] = _tvd_limiter((h[i] - h[i - 1]) / dl, (h[i + 1] - h[i]) / dr_, lim_mode)
        sh_u[i] = _tvd_limiter((u[i] - u[i - 1]) / dl, (u[i + 1] - u[i]) / dr_, lim_mode)
        sh_th[i] = _tvd_limiter((theta[i] - theta[i - 1]) / dl, (theta[i + 1] - theta[i]) / dr_, lim_mode)
    sh_h[N - 1] = 0.0
    sh_u[N - 1] = 0.0
    sh_th[N - 1] = 0.0

    dtheta_dt = np.zeros(N)
    flux_h_prev = 0.0
    flux_th_prev = 0.0
    kap_flux_prev = 0.0
    flux_u2_prev = 0.0

    D_edge = np.empty(N + 1)
    h_edge = np.empty(N + 1)
    D_edge[0] = (j + 1.0) * (u[0] / r_centers[0])
    h_edge[0] = h_safe[0]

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
        else:
            fh_adv = u_ip * hR
            fth_adv = u_ip * thR

        s_max = abs(uL) if abs(uL) > abs(uR) else abs(uR)
        fu2 = 0.25 * (uL * uL + uR * uR) - 0.5 * s_max * (uR - uL)

        h_ip = (dr_r * h_safe[i] + dr_l * h_safe[i + 1]) / (dr_l + dr_r)
        h_edge[i + 1] = h_ip

        fth_diff = (-inv_Pe_s * (theta[i + 1] - theta[i]) / drc_i) if inv_Pe_s > 0.0 else 0.0
        flux_h_cur = rj * fh_adv
        flux_th_cur = rj * (fth_adv + fth_diff)

        dh[i] = -(flux_h_cur - flux_h_prev) / vol[i]
        dtheta_dt[i] = -(flux_th_cur - flux_th_prev) / vol[i]
        flux_h_prev = flux_h_cur
        flux_th_prev = flux_th_cur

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

    dh[N - 1] = -(0.0 - flux_h_prev) / vol[N - 1]
    dtheta_dt[N - 1] = -(0.0 - flux_th_prev) / vol[N - 1]
    kappa[N - 1] = (0.0 - kap_flux_prev) / vol[N - 1]
    D_edge[N] = 0.0
    h_edge[N] = h_safe[N - 1]
    du[N - 1] = -(0.0 - flux_u2_prev) / dr[N - 1]

    inv_2M = 0.5 / M
    four_inv_Re = 4.0 / Re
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
        du[i] += f_mar + f_cap + (four_inv_Re / hi) * (dhD_dr - visc_geom)
        dtheta_out[i] = dtheta_dt[i]

    return rhs


def build_hydro_3field_sparsity(N: int) -> csc_matrix:
    """5-cell stencil across 3 fields (h, u, q) -> 15-color sparse pattern."""
    S = lil_matrix((3 * N, 3 * N), dtype=np.int8)
    for i in range(N):
        k_min = max(0, i - 2)
        k_max = min(N, i + 3)
        for fr in range(3):
            row = fr * N + i
            for fc in range(3):
                S[row, fc * N + k_min : fc * N + k_max] = 1
    return S.tocsc()


@nb.njit(cache=True)
def _hydro_3field_jac_csc_numba(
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
    A_F: float,
    pi_cmc_red: float,
    pi_ref_red: float,
    inv_Pe_s: float,
    lim_mode: int,
) -> np.ndarray:
    f0 = _hydro_3field_rhs_numba(
        y, N, j, r_edges, r_centers, dr, vol, drc, M, Re, A_F, pi_cmc_red, pi_ref_red, inv_Pe_s, lim_mode
    )
    data = np.empty(nnz)
    y_pert = y.copy()
    eps_arr = np.empty(N)
    for offset in range(5):
        for f_col in range(3):
            base = f_col * N
            for i in range(offset, N, 5):
                col = base + i
                eps = 1.4901161193847656e-8 * max(1e-4, abs(y[col]))
                eps_arr[i] = eps
                y_pert[col] = y[col] + eps
            fp = _hydro_3field_rhs_numba(
                y_pert, N, j, r_edges, r_centers, dr, vol, drc, M, Re, A_F, pi_cmc_red, pi_ref_red, inv_Pe_s, lim_mode
            )
            for i in range(offset, N, 5):
                col = base + i
                y_pert[col] = y[col]
                inv_eps = 1.0 / eps_arr[i]
                for p in range(indptr[col], indptr[col + 1]):
                    data[p] = (fp[indices[p]] - f0[indices[p]]) * inv_eps
    return data


@nb.njit(cache=True)
def _advect_bulk_layers_ssprk2(
    c: np.ndarray,
    h_old: np.ndarray,
    h_new: np.ndarray,
    dt: float,
    j: int,
    r_edges: np.ndarray,
    dr: np.ndarray,
    vol: np.ndarray,
    drc: np.ndarray,
    inv_Pe_b: float,
    lim_mode: int,
) -> np.ndarray:
    """Free-stream-preserving conservative SSP-RK2 TVD advection-diffusion of c[Nr, Nz]
    synchronized to the exact discrete mass flux F_h = -sum_{m<=i} vol_m (h_m^{new} - h_m^{old})/dt.
    """
    Nr, Nz = c.shape
    # Compute exact discrete mass fluxes on interior faces i=0..Nr-2 (face Nr-1 is zero flux)
    Fh = np.zeros(Nr - 1)
    cum = 0.0
    for i in range(Nr - 1):
        cum += vol[i] * (h_new[i] - h_old[i])
        Fh[i] = -cum / dt

    # Determine safe sub-step count from CFL
    max_rate = 0.0
    for i in range(Nr):
        hi_min = min(h_old[i], h_new[i])
        if hi_min < 1e-12:
            hi_min = 1e-12
        outflow = 0.0
        if i > 0 and Fh[i - 1] < 0.0:
            outflow += -Fh[i - 1]
        if i < Nr - 1 and Fh[i] > 0.0:
            outflow += Fh[i]
        rate = outflow / (vol[i] * hi_min)
        if inv_Pe_b > 0.0:
            dl = drc[i - 1] if i > 0 else drc[0]
            dr_ = drc[i] if i < Nr - 1 else drc[Nr - 2]
            rate += 2.0 * inv_Pe_b / (min(dl, dr_) ** 2)
        if rate > max_rate:
            max_rate = rate

    n_sub = int(math.ceil(max_rate * dt / 0.35))
    if n_sub < 1:
        n_sub = 1
    dt_sub = dt / n_sub

    # Initialize m_b = h_old * c
    mb = np.empty((Nr, Nz))
    for i in range(Nr):
        for k in range(Nz):
            mb[i, k] = h_old[i] * c[i, k]

    c_work = c.copy()
    mb_stage = np.empty((Nr, Nz))
    c_stage = np.empty((Nr, Nz))
    sh = np.empty(Nr)

    for s in range(n_sub):
        frac0 = s / n_sub
        frac1 = (s + 1) / n_sub
        h0_s = h_old + frac0 * (h_new - h_old)
        h1_s = h_old + frac1 * (h_new - h_old)

        # Stage 1: mb_stage = mb + dt_sub * L(c_work, h0_s)
        for k in range(Nz):
            sh[0] = 0.0
            for i in range(1, Nr - 1):
                sh[i] = _tvd_limiter(
                    (c_work[i, k] - c_work[i - 1, k]) / drc[i - 1],
                    (c_work[i + 1, k] - c_work[i, k]) / drc[i],
                    lim_mode,
                )
            sh[Nr - 1] = 0.0

            flux_prev = 0.0
            for i in range(Nr - 1):
                fh = Fh[i]
                if fh >= 0.0:
                    c_face = c_work[i, k] + 0.5 * dr[i] * sh[i]
                else:
                    c_face = c_work[i + 1, k] - 0.5 * dr[i + 1] * sh[i + 1]
                f_diff = 0.0
                if inv_Pe_b > 0.0:
                    rj = 1.0 if j == 0 else r_edges[i + 1]
                    h_ip = (dr[i + 1] * h0_s[i] + dr[i] * h0_s[i + 1]) / (dr[i] + dr[i + 1])
                    f_diff = -inv_Pe_b * rj * h_ip * (c_work[i + 1, k] - c_work[i, k]) / drc[i]
                flux_cur = fh * c_face + f_diff
                mb_stage[i, k] = mb[i, k] - (dt_sub / vol[i]) * (flux_cur - flux_prev)
                flux_prev = flux_cur
            mb_stage[Nr - 1, k] = mb[Nr - 1, k] - (dt_sub / vol[Nr - 1]) * (0.0 - flux_prev)

        for i in range(Nr):
            inv_h1 = 1.0 / max(h1_s[i], 1e-12)
            for k in range(Nz):
                val = mb_stage[i, k] * inv_h1
                c_stage[i, k] = val if val > 0.0 else 0.0

        # Stage 2: mb_new = 0.5 * mb + 0.5 * (mb_stage + dt_sub * L(c_stage, h1_s))
        for k in range(Nz):
            sh[0] = 0.0
            for i in range(1, Nr - 1):
                sh[i] = _tvd_limiter(
                    (c_stage[i, k] - c_stage[i - 1, k]) / drc[i - 1],
                    (c_stage[i + 1, k] - c_stage[i, k]) / drc[i],
                    lim_mode,
                )
            sh[Nr - 1] = 0.0

            flux_prev = 0.0
            for i in range(Nr - 1):
                fh = Fh[i]
                if fh >= 0.0:
                    c_face = c_stage[i, k] + 0.5 * dr[i] * sh[i]
                else:
                    c_face = c_stage[i + 1, k] - 0.5 * dr[i + 1] * sh[i + 1]
                f_diff = 0.0
                if inv_Pe_b > 0.0:
                    rj = 1.0 if j == 0 else r_edges[i + 1]
                    h_ip = (dr[i + 1] * h1_s[i] + dr[i] * h1_s[i + 1]) / (dr[i] + dr[i + 1])
                    f_diff = -inv_Pe_b * rj * h_ip * (c_stage[i + 1, k] - c_stage[i, k]) / drc[i]
                flux_cur = fh * c_face + f_diff
                mb_euler = mb_stage[i, k] - (dt_sub / vol[i]) * (flux_cur - flux_prev)
                mb[i, k] = 0.5 * (mb[i, k] + mb_euler)
                flux_prev = flux_cur
            mb_euler_last = mb_stage[Nr - 1, k] - (dt_sub / vol[Nr - 1]) * (0.0 - flux_prev)
            mb[Nr - 1, k] = 0.5 * (mb[Nr - 1, k] + mb_euler_last)

        for i in range(Nr):
            inv_h1 = 1.0 / max(h1_s[i], 1e-12)
            for k in range(Nz):
                val = mb[i, k] * inv_h1
                c_work[i, k] = val if val > 0.0 else 0.0

    return c_work


@nb.njit(cache=True)
def _transmembrane_half_step_all_r(
    c: np.ndarray,
    q: np.ndarray,
    h: np.ndarray,
    dt_half: float,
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
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Apply 1D implicit cross-film diffusion + sorption over dt_half across all r cells."""
    Nr, Nz = c.shape
    c_out = np.empty_like(c)
    q_out = np.empty(Nr)
    cs_out = np.empty(Nr)
    for i in range(Nr):
        c_new, q_new, cs = step_1d_cell_implicit(
            c[i, :], float(q[i]), float(h[i]), dt_half, ds, dsc, delta_s_wall,
            Pe_perp, Bi, C, La, A_a, A_d, c_cmc_hat, 0.0
        )
        c_out[i, :] = c_new
        q_out[i] = q_new
        cs_out[i] = cs
    return c_out, q_out, cs_out


@nb.njit(cache=True)
def _transmembrane_half_step_two_species(
    c1: np.ndarray,
    cm: np.ndarray,
    q: np.ndarray,
    h: np.ndarray,
    dt_half: float,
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
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    Nr, Nz = c1.shape
    c1_out = np.empty_like(c1)
    cm_out = np.empty_like(cm)
    q_out = np.empty(Nr)
    cs_out = np.empty(Nr)
    for i in range(Nr):
        c1_n, cm_n, q_n, cs = step_1d_cell_two_species_implicit(
            c1[i, :], cm[i, :], float(q[i]), float(h[i]), dt_half, ds, dsc, delta_s_wall,
            Pe_perp, rho_D, Bi, C, La, A_a, A_d, c_cmc_hat, tau_mic, 0.0
        )
        c1_out[i, :] = c1_n
        cm_out[i, :] = cm_n
        q_out[i] = q_n
        cs_out[i] = cs
    return c1_out, cm_out, q_out, cs_out


def solve_imce_transmembrane_2d(
    M: float = 1.0,
    Re: float = 10.0,
    Bi: float = 1.0,
    Lambda_d: float = 0.1,
    La: float = 1.0,
    Pe_perp: float = 100.0,
    A_F: float = 0.0,
    A_a: float = 0.0,
    La_cmc: float = math.inf,
    Pe_s: float = math.inf,
    Pe_b: float = math.inf,
    j: int = 1,
    Nr: int = 256,
    Nz: int = 16,
    R_max: float = 150.0,
    t_end: float = 100.0,
    ic_mode: Literal["bulk_only", "equilibrium", "all_surface", "custom"] = "bulk_only",
    ic_custom: dict | None = None,
    limiter: Literal["van_leer", "minmod"] = "van_leer",
    linear_weight: float = 0.35,
    stretch_power: float = 2.5,
    beta_z: float = 2.5,
    dt_split_max: float = 0.25,
    dt_split_fixed: float | None = None,
    two_species: bool = False,
    tau_mic: float = 0.0,
    rho_D: float = 0.2,
    rtol: float = 3e-6,
    atol: float = 1e-8,
    save_times: np.ndarray | None = None,
    save_2d_times: np.ndarray | None = None,
    checkpoint_h5: Path | None = None,
) -> dict:
    """Solve coupled 2D (r, s_z) transmembrane IMCE system with Strang splitting."""
    if A_F >= 4.0:
        raise ValueError(f"A_F={A_F} >= 4 violates spinodal stability.")
    A_d = A_F + A_a
    C_cap = La / (2.0 * Lambda_d)

    grid_r = make_stretched_grid(N=Nr, R_max=R_max, j=j, linear_weight=linear_weight, stretch_power=stretch_power)
    grid_z = make_sz_grid(Nz=Nz, beta=beta_z)
    r = grid_r.r_centers

    q0_ref = q_from_La(La, A_F=A_F, La_cmc=La_cmc)
    pi_ref_red = pi_reduced_from_q(q0_ref, A_F=A_F)
    if math.isfinite(La_cmc):
        c_cmc_hat = La_cmc / La
        q_cmc = q_from_La(La_cmc, A_F=A_F, La_cmc=math.inf)
        pi_cmc_red = pi_reduced_from_q(q_cmc, A_F=A_F)
    else:
        c_cmc_hat = 1e30
        pi_cmc_red = 1e30

    # Initial conditions
    if ic_mode == "custom" and ic_custom is not None:
        h = np.asarray(ic_custom["h"], dtype=float).copy()
        u = np.asarray(ic_custom["u"], dtype=float).copy()
        th_init = np.asarray(ic_custom["theta"], dtype=float).copy()
        q = -np.log1p(-np.clip(th_init, 0.0, 1.0 - 1e-15))
        c_init_r = np.asarray(ic_custom["c_hat"], dtype=float).copy()
        if c_init_r.ndim == 1:
            c = np.repeat(c_init_r[:, None], Nz, axis=1)
        else:
            c = c_init_r.copy()
        cm = np.zeros_like(c)
    else:
        h = np.ones(Nr, dtype=float)
        u = np.zeros(Nr, dtype=float)
        gauss = np.exp(-(r ** 2))
        if ic_mode == "bulk_only":
            q = np.zeros(Nr, dtype=float)
            if two_species and math.isfinite(La_cmc) and La > La_cmc:
                c = np.repeat(np.minimum(gauss, c_cmc_hat)[:, None], Nz, axis=1)
                cm = np.repeat(np.maximum(0.0, gauss - c_cmc_hat)[:, None], Nz, axis=1)
            else:
                c = np.repeat(gauss[:, None], Nz, axis=1)
                cm = np.zeros_like(c)
        elif ic_mode == "equilibrium":
            q = np.array([q_from_La(La * float(g), A_F=A_F, La_cmc=La_cmc) for g in gauss])
            if two_species and math.isfinite(La_cmc) and La > La_cmc:
                c = np.repeat(np.minimum(gauss, c_cmc_hat)[:, None], Nz, axis=1)
                cm = np.repeat(np.maximum(0.0, gauss - c_cmc_hat)[:, None], Nz, axis=1)
            else:
                c = np.repeat(gauss[:, None], Nz, axis=1)
                cm = np.zeros_like(c)
        elif ic_mode == "all_surface":
            c = np.zeros((Nr, Nz), dtype=float)
            cm = np.zeros((Nr, Nz), dtype=float)
            scale = (2.0 * Lambda_d + 1.0) / (2.0 * Lambda_d)
            th_init = np.clip(theta_from_q(q0_ref) * scale * gauss, 0.0, 1.0 - 1e-12)
            q = -np.log1p(-th_init)
        else:
            raise ValueError(f"Unknown ic_mode: {ic_mode}")

    inv_Pe_s = 0.0 if math.isinf(Pe_s) else 1.0 / Pe_s
    inv_Pe_b = 0.0 if math.isinf(Pe_b) else 1.0 / Pe_b
    lim_mode = 0 if limiter == "van_leer" else 1

    jac_sparsity = build_hydro_3field_sparsity(Nr)
    jac_indptr = jac_sparsity.indptr
    jac_indices = jac_sparsity.indices
    jac_nnz = jac_sparsity.nnz

    def rhs_hydro(_t: float, y: np.ndarray) -> np.ndarray:
        return _hydro_3field_rhs_numba(
            y, Nr, j, grid_r.r_edges, grid_r.r_centers, grid_r.dr, grid_r.vol, grid_r.drc,
            M, Re, A_F, pi_cmc_red, pi_ref_red, inv_Pe_s, lim_mode
        )

    def jac_hydro(_t: float, y: np.ndarray) -> csc_matrix:
        data = _hydro_3field_jac_csc_numba(
            y, jac_indptr, jac_indices, jac_nnz, Nr, j,
            grid_r.r_edges, grid_r.r_centers, grid_r.dr, grid_r.vol, grid_r.drc,
            M, Re, A_F, pi_cmc_red, pi_ref_red, inv_Pe_s, lim_mode
        )
        return csc_matrix((data, jac_indices, jac_indptr), shape=(3 * Nr, 3 * Nr))

    if save_times is None:
        save_times = np.unique(np.concatenate([
            np.linspace(0.0, min(t_end, 5.0), 21),
            np.geomspace(max(0.5, min(t_end, 5.0)), t_end, 45) if t_end > 5.0 else np.array([]),
        ]))
    if save_2d_times is None:
        save_2d_times = np.array([0.0, min(1.0, t_end), min(5.0, t_end), min(20.0, t_end), min(50.0, t_end), t_end])
        save_2d_times = np.unique(save_2d_times)

    # Build macro-step schedule (must hit all save_times)
    t_cur = 0.0
    t_schedule = [0.0]
    while t_cur < t_end - 1e-12:
        if dt_split_fixed is not None:
            dt = dt_split_fixed
        else:
            if t_cur < 1.0:
                dt = 0.025
            elif t_cur < 5.0:
                dt = 0.05
            elif t_cur < 25.0:
                dt = 0.1
            elif t_cur < 100.0:
                dt = 0.2
            else:
                dt = dt_split_max
            dt = min(dt, dt_split_max)
        t_next = min(t_end, t_cur + dt)
        t_schedule.append(t_next)
        t_cur = t_next
    # Merge requested save_times cleanly
    all_nodes = np.unique(np.concatenate([np.array(t_schedule), save_times, save_2d_times]))
    all_nodes = all_nodes[(all_nodes >= 0.0) & (all_nodes <= t_end + 1e-12)]

    # Diagnostic storage
    ref_vol = 0.5 if j == 1 else 1.0
    mass0 = float(np.sum(grid_r.vol * h))
    th0 = theta_from_q(q)
    cbar0 = 2.0 * np.sum((c + cm) * grid_z.ds[None, :], axis=1)
    surf0 = float(np.sum(grid_r.vol * (th0 / C_cap + h * cbar0)))

    save_set = set(np.round(save_times, 12))
    save2d_set = set(np.round(save_2d_times, 12))

    rec_t, rec_hmin, rec_rf_sig, rec_rf_gam, rec_mass_err, rec_surf_err = [], [], [], [], [], []
    rec_strat_I, rec_strat_II, rec_cs_I, rec_h_strat_II, rec_rrf_strat_II = [], [], [], [], []
    snap_1d_t, snap_h, snap_u, snap_th, snap_cbar, snap_cs, snap_cmid = [], [], [], [], [], [], []
    snap_2d_t, snap_2d_c = [], []

    def _record_state(t_val: float, cs_arr: np.ndarray) -> None:
        key = round(float(t_val), 12)
        th = theta_from_q(q)
        c_tot = c + cm
        cbar = 2.0 * np.sum(c_tot * grid_z.ds[None, :], axis=1)
        cmid = c_tot[:, 0]
        mass_cur = float(np.sum(grid_r.vol * h))
        surf_cur = float(np.sum(grid_r.vol * (th / C_cap + h * cbar)))
        m_err = abs(mass_cur - mass0) / ref_vol
        s_err = abs(surf_cur - surf0) / max(abs(surf0), 1e-30)

        fm = extract_front_metrics(grid_r, h, q, A_F=A_F, pi_cmc_red=pi_cmc_red, pi_ref_red=pi_ref_red)
        rf_s = fm["r_f_grad_sigma"]
        max_cbar = max(float(np.max(cbar)), 1e-12)
        strat_arr = np.abs(cmid - cs_arr) / np.maximum(cbar, 1e-8)

        # Region I stratification (interior 0.05*rf <= r <= 0.65*rf)
        m_I = (r >= 0.05 * rf_s) & (r <= 0.65 * rf_s)
        s_I = float(np.mean(strat_arr[m_I])) if np.any(m_I) else float(strat_arr[0])
        cs_I = float(np.mean(cs_arr[m_I] / np.maximum(cbar[m_I], 1e-8))) if np.any(m_I) else 1.0

        # Region II surfactant-active front/rim transition zone (0.75*rf <= r <= 1.35*rf with cbar >= 1% peak)
        m_II = (r >= 0.75 * rf_s) & (r <= 1.35 * rf_s) & (cbar >= 0.01 * max_cbar)
        if not np.any(m_II):
            active = np.where(cbar >= 0.01 * max_cbar)[0]
            if len(active) > 0:
                m_II_idxs = active[len(active) // 2 :]
                m_II = np.zeros(Nr, dtype=bool)
                m_II[m_II_idxs] = True
        if np.any(m_II):
            ii_indices = np.where(m_II)[0]
            best_ii = ii_indices[int(np.argmax(strat_arr[ii_indices]))]
            s_II = float(strat_arr[best_ii])
            h_sII = float(h[best_ii])
            rrf_sII = float(r[best_ii] / max(rf_s, 1e-12))
        else:
            s_II = float(strat_arr[0])
            h_sII = float(h[0])
            rrf_sII = 0.0

        if key in save_set or abs(t_val - t_end) < 1e-11:
            rec_t.append(float(t_val))
            rec_hmin.append(fm["h_min"])
            rec_rf_sig.append(rf_s)
            rec_rf_gam.append(fm["r_f_grad_gamma"])
            rec_mass_err.append(m_err)
            rec_surf_err.append(s_err)
            rec_strat_I.append(s_I)
            rec_strat_II.append(s_II)
            rec_cs_I.append(cs_I)
            rec_h_strat_II.append(h_sII)
            rec_rrf_strat_II.append(rrf_sII)

            snap_1d_t.append(float(t_val))
            snap_h.append(h.copy())
            snap_u.append(u.copy())
            snap_th.append(th.copy())
            snap_cbar.append(cbar.copy())
            snap_cs.append(cs_arr.copy())
            snap_cmid.append(cmid.copy())

        if key in save2d_set or abs(t_val - t_end) < 1e-11:
            snap_2d_t.append(float(t_val))
            snap_2d_c.append(c_tot.copy())

    t0_wall = time.perf_counter()
    cs_cur = c[:, -1].copy()
    _record_state(0.0, cs_cur)

    min_c_seen = float(np.min(c))
    max_theta_seen = float(np.max(th0))
    n_bdf_evals = 0

    for step_idx in range(len(all_nodes) - 1):
        t_a = float(all_nodes[step_idx])
        t_b = float(all_nodes[step_idx + 1])
        dt = t_b - t_a
        if dt <= 1e-14:
            continue

        # 1. Half-step cross-film diffusion + sorption (dt/2)
        if two_species:
            c, cm, q, cs_cur = _transmembrane_half_step_two_species(
                c, cm, q, h, 0.5 * dt, grid_z.ds, grid_z.dsc, grid_z.delta_s_wall,
                Pe_perp, rho_D, Bi, C_cap, La, A_a, A_d, c_cmc_hat, tau_mic
            )
        else:
            c, q, cs_cur = _transmembrane_half_step_all_r(
                c, q, h, 0.5 * dt, grid_z.ds, grid_z.dsc, grid_z.delta_s_wall,
                Pe_perp, Bi, C_cap, La, A_a, A_d, c_cmc_hat
            )

        # 2. Full-step radial hydrodynamics (h, u, theta) via conservative BDF + bulk layer advection
        h_old = h.copy()
        th_cur = theta_from_q(q)
        y0 = np.concatenate([h, u, th_cur])
        sol = solve_ivp(
            rhs_hydro,
            (t_a, t_b),
            y0,
            method="BDF",
            jac=jac_hydro,
            rtol=rtol,
            atol=atol,
        )
        if not sol.success:
            raise RuntimeError(f"2D Strang Hydro BDF failed at t={t_a}: {sol.message}")
        n_bdf_evals += sol.nfev

        y_end = sol.y[:, -1]
        h = np.maximum(y_end[0:Nr], 1e-12)
        u = y_end[Nr : 2 * Nr]
        th_new = np.clip(y_end[2 * Nr : 3 * Nr], 0.0, 1.0 - 1e-14)
        q = -np.log1p(-th_new)

        c = _advect_bulk_layers_ssprk2(
            c, h_old, h, dt, j, grid_r.r_edges, grid_r.dr, grid_r.vol, grid_r.drc, inv_Pe_b, lim_mode
        )
        if two_species:
            cm = _advect_bulk_layers_ssprk2(
                cm, h_old, h, dt, j, grid_r.r_edges, grid_r.dr, grid_r.vol, grid_r.drc, inv_Pe_b, lim_mode
            )

        # 3. Second half-step cross-film diffusion + sorption (dt/2)
        if two_species:
            c, cm, q, cs_cur = _transmembrane_half_step_two_species(
                c, cm, q, h, 0.5 * dt, grid_z.ds, grid_z.dsc, grid_z.delta_s_wall,
                Pe_perp, rho_D, Bi, C_cap, La, A_a, A_d, c_cmc_hat, tau_mic
            )
        else:
            c, q, cs_cur = _transmembrane_half_step_all_r(
                c, q, h, 0.5 * dt, grid_z.ds, grid_z.dsc, grid_z.delta_s_wall,
                Pe_perp, Bi, C_cap, La, A_a, A_d, c_cmc_hat
            )

        min_c_seen = min(min_c_seen, float(np.min(c)))
        max_theta_seen = max(max_theta_seen, float(np.max(theta_from_q(q))))
        _record_state(t_b, cs_cur)

    wall_s = time.perf_counter() - t0_wall
    out = {
        "status": "ok",
        "runtime_s": float(wall_s),
        "Nr": Nr,
        "Nz": Nz,
        "j": j,
        "n_macro_steps": len(all_nodes) - 1,
        "n_bdf_evals": n_bdf_evals,
        "r_centers": grid_r.r_centers,
        "s_centers": grid_z.s_centers,
        "t": np.array(rec_t),
        "h_min": np.array(rec_hmin),
        "r_f_grad_sigma": np.array(rec_rf_sig),
        "r_f_grad_gamma": np.array(rec_rf_gam),
        "rel_mass_err": np.array(rec_mass_err),
        "rel_surf_err": np.array(rec_surf_err),
        "max_rel_mass_err": float(np.max(rec_mass_err)),
        "max_rel_surf_err": float(np.max(rec_surf_err)),
        "strat_RegionI": np.array(rec_strat_I),
        "strat_RegionII": np.array(rec_strat_II),
        "h_at_strat_II": np.array(rec_h_strat_II),
        "r_over_rf_at_strat_II": np.array(rec_rrf_strat_II),
        "cs_over_cbar_RegionI": np.array(rec_cs_I),
        "min_c": float(min_c_seen),
        "max_theta": float(max_theta_seen),
        "has_nan": bool(np.any(~np.isfinite(h)) or np.any(~np.isfinite(c)) or np.any(~np.isfinite(q))),
        "snap_1d_t": np.array(snap_1d_t),
        "h_hist": np.column_stack(snap_h),
        "u_hist": np.column_stack(snap_u),
        "theta_hist": np.column_stack(snap_th),
        "cbar_hist": np.column_stack(snap_cbar),
        "cs_hist": np.column_stack(snap_cs),
        "cmid_hist": np.column_stack(snap_cmid),
        "snap_2d_t": np.array(snap_2d_t),
        "c_2d_snaps": np.stack(snap_2d_c, axis=0),
    }

    if checkpoint_h5 is not None:
        checkpoint_h5.parent.mkdir(parents=True, exist_ok=True)
        with h5py.File(checkpoint_h5, "w") as hf:
            for k in (
                "r_centers", "s_centers", "t", "h_min", "r_f_grad_sigma", "r_f_grad_gamma",
                "rel_mass_err", "rel_surf_err", "strat_RegionI", "strat_RegionII", "h_at_strat_II",
                "r_over_rf_at_strat_II", "cs_over_cbar_RegionI",
                "snap_1d_t", "h_hist", "u_hist", "theta_hist", "cbar_hist", "cs_hist", "cmid_hist",
                "snap_2d_t", "c_2d_snaps",
            ):
                hf.create_dataset(k, data=out[k], compression="gzip", compression_opts=4)
            for ak in ("status", "runtime_s", "Nr", "Nz", "j", "max_rel_mass_err", "max_rel_surf_err", "min_c", "max_theta", "has_nan"):
                hf.attrs[ak] = out[ak]

    return out
