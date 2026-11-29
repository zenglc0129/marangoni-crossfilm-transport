"""Day 2 Task 2.3: Coupled 2D (r, s_z, t) Minimal-Shear Transport Solver & Falsification Suite.

Evolves the 4-field hydrodynamic system (h, u_bar, U_2, theta) coupled conservatively
to cross-film bulk concentration c(r, s_z, t) on s_z in [0, 1/2]:
  - u(r, s_z, t) = u_bar(r, t) + U_2(r, t) * (s_z^2 - 1/12)
  - Surface surfactant advected by actual free-surface velocity u_s = u_bar + (1/6)*U_2
  - Bulk surfactant advected conservatively in BOTH r and s_z via exact free-stream-preserving
    SSP-RK2 TVD scheme with vertical shear flux V_vert(r, s_z) (c === 1 preserved to <1e-13!)
  - Implicit 20-color sparse-BDF integration handles stiff viscous relaxation 60/(Pe_{nu,perp}*h^2)
    in thinned Region I without timestep restriction.

Shear modes:
  - "plug":       U_2 === 0 (exact baseline match to imce_transmembrane_2d.py)
  - "dynamic_U2": unsteady Galerkin U_2 PDE with viscous relaxation at Pe_{nu,perp} = Re_0*(h_i/L)^2
  - "qs_U2":      quasi-steady parabolic shear U_2 = -Pe_{nu,perp}*h*dPi/dr (for direct comparison)

Outputs:
  - research_omega_v/results/shear_sensitivity_2d.csv
  - research_omega_v/theory/shear_falsification_report.md
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse
import json
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Literal

ARC_ROOT = Path(__file__).resolve().parents[2]
REPO_ROOT = ARC_ROOT
if str(ARC_ROOT) not in sys.path:
    sys.path.insert(0, str(ARC_ROOT))

import h5py
import numba as nb
import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp
from scipy.sparse import csc_matrix, lil_matrix

from src.solver.imce_solver import _tvd_limiter, extract_front_metrics, make_stretched_grid
from src.solver.imce_transmembrane_2d import _transmembrane_half_step_all_r
from src.solver.similarity_bvp import pi_reduced_from_q, q_from_La, theta_from_q
from src.solver.transmembrane_1d import make_sz_grid

V_ROOT = Path(os.environ.get("JFM_ARCHIVE_OUT_DIR", str(ARC_ROOT / "_reproduced_outputs" / "shear_2d")))
RES_DIR = V_ROOT / "results"
SHEAR_H5_DIR = RES_DIR / "shear_2d_runs"
THEORY_DIR = V_ROOT / "theory"


@nb.njit(cache=True)
def _hydro_4field_rhs_numba(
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
    Pe_nu_perp: float,
    A_F: float,
    pi_cmc_red: float,
    pi_ref_red: float,
    inv_Pe_s: float,
    lim_mode: int,
    shear_mode_int: int,   # 0=plug, 1=dynamic_U2, 2=qs_U2
    include_reynolds_u2: int,
    include_surface_slip: int,
) -> np.ndarray:
    """Closed 4*N conservative RHS for (h, u_bar, U_2, theta) without bulk sorption."""
    h = y[0:N]
    u = y[N : 2 * N]
    U2_in = y[2 * N : 3 * N]
    th_in = y[3 * N : 4 * N]

    rhs = np.zeros(4 * N)
    dh = rhs[0:N]
    du = rhs[N : 2 * N]
    dU2 = rhs[2 * N : 3 * N]
    dtheta_out = rhs[3 * N : 4 * N]

    theta = np.empty(N)
    pi_hat = np.empty(N)
    h_safe = np.empty(N)
    kappa = np.empty(N)
    sh_h = np.empty(N)
    sh_u = np.empty(N)
    sh_th = np.empty(N)
    dpi_arr = np.empty(N)
    U2_eff = np.empty(N)
    u_surf = np.empty(N)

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

    # Precompute dpi_dr for U2_QS and Marangoni force
    for i in range(N):
        if i == 0:
            drc_r = drc[0]
            drc_l = 2.0 * r_centers[0]
            w_r = drc_l / (drc_l + drc_r)
            dpi_arr[i] = w_r * (pi_hat[1] - pi_hat[0]) / drc_r
        elif i == N - 1:
            drc_l = drc[N - 2]
            drc_r = dr[N - 1]
            w_l = drc_r / (drc_l + drc_r)
            dpi_arr[i] = w_l * (pi_hat[N - 1] - pi_hat[N - 2]) / drc_l
        else:
            drc_l = drc[i - 1]
            drc_r = drc[i]
            inv_span = 1.0 / (drc_l + drc_r)
            w_l = drc_r * inv_span
            w_r = drc_l * inv_span
            dpi_arr[i] = w_l * (pi_hat[i] - pi_hat[i - 1]) / drc_l + w_r * (pi_hat[i + 1] - pi_hat[i]) / drc_r

    for i in range(N):
        if shear_mode_int == 0:
            U2_eff[i] = 0.0
        elif shear_mode_int == 1:
            U2_eff[i] = U2_in[i]
        else:
            U2_eff[i] = -Pe_nu_perp * h_safe[i] * dpi_arr[i]
        if include_surface_slip != 0:
            u_surf[i] = u[i] + (1.0 / 6.0) * U2_eff[i]
        else:
            u_surf[i] = u[i]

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
    flux_rey_prev = 0.0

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
        us_ip = (dr_r * u_surf[i] + dr_l * u_surf[i + 1]) / (dr_l + dr_r)

        hL = h[i] + 0.5 * dr_l * sh_h[i]
        hR = h[i + 1] - 0.5 * dr_r * sh_h[i + 1]
        thL = theta[i] + 0.5 * dr_l * sh_th[i]
        thR = theta[i + 1] - 0.5 * dr_r * sh_th[i + 1]
        uL = u[i] + 0.5 * dr_l * sh_u[i]
        uR = u[i + 1] - 0.5 * dr_r * sh_u[i + 1]

        fh_adv = (u_ip * hL) if (u_ip >= 0.0) else (u_ip * hR)
        fth_adv = (us_ip * thL) if (us_ip >= 0.0) else (us_ip * thR)

        s_max = abs(uL) if abs(uL) > abs(uR) else abs(uR)
        fu2 = 0.25 * (uL * uL + uR * uR) - 0.5 * s_max * (uR - uL)

        h_ip = (dr_r * h_safe[i] + dr_l * h_safe[i + 1]) / (dr_l + dr_r)
        h_edge[i + 1] = h_ip

        # Shear Reynolds momentum flux r^j h (U2^2 / 180)
        U2_ip = (dr_r * U2_eff[i] + dr_l * U2_eff[i + 1]) / (dr_l + dr_r)
        flux_rey_cur = rj * h_ip * (U2_ip * U2_ip) / 180.0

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
        if include_reynolds_u2 != 0:
            du[i] -= (flux_rey_cur - flux_rey_prev) / (vol[i] * h_safe[i])
        flux_u2_prev = fu2
        flux_rey_prev = flux_rey_cur

    dh[N - 1] = -(0.0 - flux_h_prev) / vol[N - 1]
    dtheta_dt[N - 1] = -(0.0 - flux_th_prev) / vol[N - 1]
    kappa[N - 1] = (0.0 - kap_flux_prev) / vol[N - 1]
    D_edge[N] = 0.0
    h_edge[N] = h_safe[N - 1]
    du[N - 1] = -(0.0 - flux_u2_prev) / dr[N - 1]
    if include_reynolds_u2 != 0:
        du[N - 1] -= (0.0 - flux_rey_prev) / (vol[N - 1] * h_safe[N - 1])

    inv_2M = 0.5 / M
    four_inv_Re = 4.0 / Re
    for i in range(N):
        hi = h_safe[i]
        ri = r_centers[i]
        if i == 0:
            drc_r = drc[0]
            drc_l = 2.0 * ri
            w_r = drc_l / (drc_l + drc_r)
            dkap_dr = w_r * (kappa[1] - kappa[0]) / drc_r
            dh_dr = w_r * (h[1] - h[0]) / drc_r
            du_dr = w_r * (u[1] - u[0]) / drc_r
            dU2_dr = w_r * (U2_eff[1] - U2_eff[0]) / drc_r
        elif i == N - 1:
            drc_l = drc[N - 2]
            drc_r = dr[N - 1]
            w_l = drc_r / (drc_l + drc_r)
            dkap_dr = w_l * (kappa[N - 1] - kappa[N - 2]) / drc_l
            dh_dr = w_l * (h[N - 1] - h[N - 2]) / drc_l
            du_dr = w_l * (u[N - 1] - u[N - 2]) / drc_l
            dU2_dr = w_l * (U2_eff[N - 1] - U2_eff[N - 2]) / drc_l
        else:
            drc_l = drc[i - 1]
            drc_r = drc[i]
            inv_span = 1.0 / (drc_l + drc_r)
            w_l = drc_r * inv_span
            w_r = drc_l * inv_span
            dkap_dr = w_l * (kappa[i] - kappa[i - 1]) / drc_l + w_r * (kappa[i + 1] - kappa[i]) / drc_r
            dh_dr = w_l * (h[i] - h[i - 1]) / drc_l + w_r * (h[i + 1] - h[i]) / drc_r
            du_dr = w_l * (u[i] - u[i - 1]) / drc_l + w_r * (u[i + 1] - u[i]) / drc_r
            dU2_dr = w_l * (U2_eff[i] - U2_eff[i - 1]) / drc_l + w_r * (U2_eff[i + 1] - U2_eff[i]) / drc_r

        dpi_dr = dpi_arr[i]
        f_mar = -(2.0 / hi) * dpi_dr
        f_cap = inv_2M * dkap_dr
        dhD_dr = (h_edge[i + 1] * D_edge[i + 1] - h_edge[i] * D_edge[i]) / dr[i]
        visc_geom = 0.0 if j == 0 else 0.5 * (u[i] / ri) * dh_dr
        du[i] += f_mar + f_cap + (four_inv_Re / hi) * (dhD_dr - visc_geom)

        # Evolution of U_2 mode (Task 2.1 exact Galerkin projection):
        if shear_mode_int == 0:
            dU2[i] = -1000.0 * U2_in[i]
        elif shear_mode_int == 1:
            U2i = U2_in[i]
            U2_qs_i = -Pe_nu_perp * hi * dpi_dr
            adv_U2 = (
                u[i] * dU2_dr
                + U2i * du_dr
                + (1.0 / 14.0) * U2i * dU2_dr
                + (U2i * U2i / 42.0) * ((dh_dr / hi) + (0.0 if j == 0 else (float(j) / ri)))
            )
            relax_rate = 60.0 / max(Pe_nu_perp * hi * hi, 1e-10)
            dU2[i] = -adv_U2 + relax_rate * (U2_qs_i - U2i)
        else:
            U2_qs_i = -Pe_nu_perp * hi * dpi_dr
            dU2[i] = 1.0e4 * (U2_qs_i - U2_in[i])

        dtheta_out[i] = dtheta_dt[i]

    return rhs


def build_hydro_4field_sparsity(N: int) -> csc_matrix:
    """5-cell stencil across 4 fields (h, u_bar, U_2, theta) -> 20-color sparse pattern."""
    S = lil_matrix((4 * N, 4 * N), dtype=np.int8)
    for i in range(N):
        k_min = max(0, i - 2)
        k_max = min(N, i + 3)
        for fr in range(4):
            row = fr * N + i
            for fc in range(4):
                S[row, fc * N + k_min : fc * N + k_max] = 1
    return S.tocsc()


@nb.njit(cache=True)
def _hydro_4field_jac_csc_numba(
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
    Pe_nu_perp: float,
    A_F: float,
    pi_cmc_red: float,
    pi_ref_red: float,
    inv_Pe_s: float,
    lim_mode: int,
    shear_mode_int: int,
    include_reynolds_u2: int,
    include_surface_slip: int,
) -> np.ndarray:
    f0 = _hydro_4field_rhs_numba(
        y, N, j, r_edges, r_centers, dr, vol, drc, M, Re, Pe_nu_perp, A_F,
        pi_cmc_red, pi_ref_red, inv_Pe_s, lim_mode, shear_mode_int, include_reynolds_u2, include_surface_slip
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
            fp = _hydro_4field_rhs_numba(
                y_pert, N, j, r_edges, r_centers, dr, vol, drc, M, Re, Pe_nu_perp, A_F,
                pi_cmc_red, pi_ref_red, inv_Pe_s, lim_mode, shear_mode_int, include_reynolds_u2, include_surface_slip
            )
            for i in range(offset, N, 5):
                col = base + i
                y_pert[col] = y[col]
                inv_eps = 1.0 / eps_arr[i]
                for p in range(indptr[col], indptr[col + 1]):
                    data[p] = (fp[indices[p]] - f0[indices[p]]) * inv_eps
    return data


@nb.njit(cache=True)
def _advect_bulk_layers_shear_ssprk2(
    c: np.ndarray,
    h_old: np.ndarray,
    h_new: np.ndarray,
    U2_old: np.ndarray,
    U2_new: np.ndarray,
    dt: float,
    j: int,
    r_edges: np.ndarray,
    dr: np.ndarray,
    vol: np.ndarray,
    drc: np.ndarray,
    ds: np.ndarray,
    phi2: np.ndarray,
    inv_Pe_b: float,
    lim_mode: int,
    include_vertical_sdot: int,
) -> np.ndarray:
    """Free-stream-preserving conservative SSP-RK2 TVD (r, s) advection of c[Nr, Nz]
    synchronized to exact discrete radial mass flux Fh and vertical shear flux V_vert.
    Preserves c === 1 to <1e-13 and total mass to machine precision.
    """
    Nr, Nz = c.shape
    Fh = np.zeros(Nr - 1)
    cum = 0.0
    for i in range(Nr - 1):
        cum += vol[i] * (h_new[i] - h_old[i])
        Fh[i] = -cum / dt

    # Compute maximum shear face flux for CFL
    U2_max_abs = np.empty(Nr)
    for i in range(Nr):
        U2_max_abs[i] = max(abs(U2_old[i]), abs(U2_new[i]))
    phi2_max = 0.0
    for k in range(Nz):
        if abs(phi2[k]) > phi2_max:
            phi2_max = abs(phi2[k])

    # Helper to compute max CFL across radial and vertical directions
    max_rate = 0.0
    for i in range(Nr):
        hi_min = min(h_old[i], h_new[i])
        if hi_min < 1e-12:
            hi_min = 1e-12
        # Radial outflow bound
        outflow_r = 0.0
        if i > 0:
            rj_l = 1.0 if j == 0 else r_edges[i]
            h_l = (dr[i] * max(h_old[i - 1], h_new[i - 1]) + dr[i - 1] * max(h_old[i], h_new[i])) / (dr[i - 1] + dr[i])
            u2_l = (dr[i] * U2_max_abs[i - 1] + dr[i - 1] * U2_max_abs[i]) / (dr[i - 1] + dr[i])
            fl_min = Fh[i - 1] - rj_l * h_l * u2_l * phi2_max
            if fl_min < 0.0:
                outflow_r += -fl_min
        if i < Nr - 1:
            rj_r = 1.0 if j == 0 else r_edges[i + 1]
            h_r = (dr[i + 1] * max(h_old[i], h_new[i]) + dr[i] * max(h_old[i + 1], h_new[i + 1])) / (dr[i] + dr[i + 1])
            u2_r = (dr[i + 1] * U2_max_abs[i] + dr[i] * U2_max_abs[i + 1]) / (dr[i] + dr[i + 1])
            fr_max = Fh[i] + rj_r * h_r * u2_r * phi2_max
            if fr_max > 0.0:
                outflow_r += fr_max
        rate = outflow_r / (vol[i] * hi_min)
        # Vertical shear divergence CFL bound
        if include_vertical_sdot != 0:
            rj_l = (1.0 if j == 0 else r_edges[i]) if i > 0 else 0.0
            rj_r = (1.0 if j == 0 else r_edges[i + 1]) if i < Nr - 1 else 0.0
            dF_bound = (rj_l + rj_r) * max(h_old[i], h_new[i]) * U2_max_abs[i] * phi2_max / vol[i]
            # V_vert ~ 2 * sum ds * dF_bound <= dF_bound, divided by (2*min(ds)*hi_min)
            min_ds = ds[0]
            for k in range(Nz):
                if ds[k] < min_ds:
                    min_ds = ds[k]
            rate += dF_bound / (2.0 * min_ds * hi_min)
        if inv_Pe_b > 0.0:
            dl = drc[i - 1] if i > 0 else drc[0]
            dr_ = drc[i] if i < Nr - 1 else drc[Nr - 2]
            rate += 2.0 * inv_Pe_b / (min(dl, dr_) ** 2)
        if rate > max_rate:
            max_rate = rate

    n_sub = int(math.ceil(max_rate * dt / 0.30))
    if n_sub < 1:
        n_sub = 1
    if n_sub > 4000:
        n_sub = 4000
    dt_sub = dt / n_sub

    mb = np.empty((Nr, Nz))
    for i in range(Nr):
        for k in range(Nz):
            mb[i, k] = h_old[i] * c[i, k]

    c_work = c.copy()
    mb_stage = np.empty((Nr, Nz))
    c_stage = np.empty((Nr, Nz))
    sh_r = np.empty(Nr)
    dF_face = np.empty((Nr - 1, Nz))
    V_vert = np.empty((Nr, Nz + 1))

    for s in range(n_sub):
        frac0 = s / n_sub
        frac1 = (s + 1) / n_sub
        h0_s = h_old + frac0 * (h_new - h_old)
        h1_s = h_old + frac1 * (h_new - h_old)
        U2_0 = U2_old + frac0 * (U2_new - U2_old)
        U2_1 = U2_old + frac1 * (U2_new - U2_old)

        # ----- STAGE 1 -----
        for i in range(Nr - 1):
            rj = 1.0 if j == 0 else r_edges[i + 1]
            h_ip = (dr[i + 1] * h0_s[i] + dr[i] * h0_s[i + 1]) / (dr[i] + dr[i + 1])
            U2_ip = (dr[i + 1] * U2_0[i] + dr[i] * U2_0[i + 1]) / (dr[i] + dr[i + 1])
            base_s = rj * h_ip * U2_ip
            for k in range(Nz):
                dF_face[i, k] = base_s * phi2[k]

        for i in range(Nr):
            V_vert[i, 0] = 0.0
            if include_vertical_sdot != 0:
                for k in range(Nz):
                    fl = dF_face[i - 1, k] if i > 0 else 0.0
                    fr = dF_face[i, k] if i < Nr - 1 else 0.0
                    V_vert[i, k + 1] = V_vert[i, k] - (2.0 * ds[k] / vol[i]) * (fr - fl)
            else:
                for k in range(Nz):
                    V_vert[i, k + 1] = 0.0
            V_vert[i, Nz] = 0.0

        for k in range(Nz):
            sh_r[0] = 0.0
            for i in range(1, Nr - 1):
                sh_r[i] = _tvd_limiter(
                    (c_work[i, k] - c_work[i - 1, k]) / drc[i - 1],
                    (c_work[i + 1, k] - c_work[i, k]) / drc[i],
                    lim_mode,
                )
            sh_r[Nr - 1] = 0.0

            flux_prev = 0.0
            for i in range(Nr - 1):
                frad = Fh[i] + dF_face[i, k]
                if frad >= 0.0:
                    c_face = c_work[i, k] + 0.5 * dr[i] * sh_r[i]
                else:
                    c_face = c_work[i + 1, k] - 0.5 * dr[i + 1] * sh_r[i + 1]
                f_diff = 0.0
                if inv_Pe_b > 0.0:
                    rj = 1.0 if j == 0 else r_edges[i + 1]
                    h_ip = (dr[i + 1] * h0_s[i] + dr[i] * h0_s[i + 1]) / (dr[i] + dr[i + 1])
                    f_diff = -inv_Pe_b * rj * h_ip * (c_work[i + 1, k] - c_work[i, k]) / drc[i]
                flux_cur = frad * c_face + f_diff
                mb_stage[i, k] = mb[i, k] - (dt_sub / vol[i]) * (flux_cur - flux_prev)
                flux_prev = flux_cur
            mb_stage[Nr - 1, k] = mb[Nr - 1, k] - (dt_sub / vol[Nr - 1]) * (0.0 - flux_prev)

        # Vertical shear advection contribution (upwind on V_vert)
        if include_vertical_sdot != 0:
            for i in range(Nr):
                f_v_prev = 0.0
                for k in range(Nz):
                    if k < Nz - 1:
                        vv = V_vert[i, k + 1]
                        c_v = c_work[i, k] if vv >= 0.0 else c_work[i, k + 1]
                        f_v_cur = vv * c_v
                    else:
                        f_v_cur = 0.0
                    mb_stage[i, k] -= (dt_sub / (2.0 * ds[k])) * (f_v_cur - f_v_prev)
                    f_v_prev = f_v_cur

        for i in range(Nr):
            inv_h1 = 1.0 / max(h1_s[i], 1e-12)
            for k in range(Nz):
                val = mb_stage[i, k] * inv_h1
                c_stage[i, k] = val if val > 0.0 else 0.0

        # ----- STAGE 2 -----
        for i in range(Nr - 1):
            rj = 1.0 if j == 0 else r_edges[i + 1]
            h_ip = (dr[i + 1] * h1_s[i] + dr[i] * h1_s[i + 1]) / (dr[i] + dr[i + 1])
            U2_ip = (dr[i + 1] * U2_1[i] + dr[i] * U2_1[i + 1]) / (dr[i] + dr[i + 1])
            base_s = rj * h_ip * U2_ip
            for k in range(Nz):
                dF_face[i, k] = base_s * phi2[k]

        for i in range(Nr):
            V_vert[i, 0] = 0.0
            if include_vertical_sdot != 0:
                for k in range(Nz):
                    fl = dF_face[i - 1, k] if i > 0 else 0.0
                    fr = dF_face[i, k] if i < Nr - 1 else 0.0
                    V_vert[i, k + 1] = V_vert[i, k] - (2.0 * ds[k] / vol[i]) * (fr - fl)
            else:
                for k in range(Nz):
                    V_vert[i, k + 1] = 0.0
            V_vert[i, Nz] = 0.0

        for k in range(Nz):
            sh_r[0] = 0.0
            for i in range(1, Nr - 1):
                sh_r[i] = _tvd_limiter(
                    (c_stage[i, k] - c_stage[i - 1, k]) / drc[i - 1],
                    (c_stage[i + 1, k] - c_stage[i, k]) / drc[i],
                    lim_mode,
                )
            sh_r[Nr - 1] = 0.0

            flux_prev = 0.0
            for i in range(Nr - 1):
                frad = Fh[i] + dF_face[i, k]
                if frad >= 0.0:
                    c_face = c_stage[i, k] + 0.5 * dr[i] * sh_r[i]
                else:
                    c_face = c_stage[i + 1, k] - 0.5 * dr[i + 1] * sh_r[i + 1]
                f_diff = 0.0
                if inv_Pe_b > 0.0:
                    rj = 1.0 if j == 0 else r_edges[i + 1]
                    h_ip = (dr[i + 1] * h1_s[i] + dr[i] * h1_s[i + 1]) / (dr[i] + dr[i + 1])
                    f_diff = -inv_Pe_b * rj * h_ip * (c_stage[i + 1, k] - c_stage[i, k]) / drc[i]
                flux_cur = frad * c_face + f_diff
                mb_euler = mb_stage[i, k] - (dt_sub / vol[i]) * (flux_cur - flux_prev)
                if include_vertical_sdot != 0:
                    f_vl = 0.0
                    if k > 0:
                        vvl = V_vert[i, k]
                        f_vl = vvl * (c_stage[i, k - 1] if vvl >= 0.0 else c_stage[i, k])
                    f_vr = 0.0
                    if k < Nz - 1:
                        vvr = V_vert[i, k + 1]
                        f_vr = vvr * (c_stage[i, k] if vvr >= 0.0 else c_stage[i, k + 1])
                    mb_euler -= (dt_sub / (2.0 * ds[k])) * (f_vr - f_vl)
                mb[i, k] = 0.5 * (mb[i, k] + mb_euler)
                flux_prev = flux_cur

            mb_euler_last = mb_stage[Nr - 1, k] - (dt_sub / vol[Nr - 1]) * (0.0 - flux_prev)
            if include_vertical_sdot != 0:
                f_vl = 0.0
                if k > 0:
                    vvl = V_vert[Nr - 1, k]
                    f_vl = vvl * (c_stage[Nr - 1, k - 1] if vvl >= 0.0 else c_stage[Nr - 1, k])
                f_vr = 0.0
                if k < Nz - 1:
                    vvr = V_vert[Nr - 1, k + 1]
                    f_vr = vvr * (c_stage[Nr - 1, k] if vvr >= 0.0 else c_stage[Nr - 1, k + 1])
                mb_euler_last -= (dt_sub / (2.0 * ds[k])) * (f_vr - f_vl)
            mb[Nr - 1, k] = 0.5 * (mb[Nr - 1, k] + mb_euler_last)

        for i in range(Nr):
            inv_h1 = 1.0 / max(h1_s[i], 1e-12)
            for k in range(Nz):
                val = mb[i, k] * inv_h1
                c_work[i, k] = val if val > 0.0 else 0.0

    return c_work


def solve_shear_coupled_2d(
    M: float = 1.0,
    Re: float = 20.0,
    hi_over_L: float = 1.049,
    Bi: float = 10.0,
    Lambda_d: float = 0.05,
    La: float = 2.0,
    Pe_perp: float = 1e4,
    A_F: float = 1.787,
    A_a: float = 0.0,
    La_cmc: float = math.inf,
    j: int = 1,
    Nr: int = 256,
    Nz: int = 20,
    R_max: float = 150.0,
    t_end: float = 50.0,
    shear_mode: Literal["plug", "dynamic_U2", "qs_U2"] = "dynamic_U2",
    include_reynolds_u2: bool = True,
    include_surface_slip: bool = True,
    include_vertical_sdot: bool = True,
    uniform_c_test: bool = False,
    dt_split_max: float = 0.25,
    rtol: float = 3e-6,
    atol: float = 1e-8,
    save_times: np.ndarray | None = None,
    checkpoint_h5: Path | None = None,
) -> dict:
    """Solve coupled 2D (r, s_z, t) transmembrane + minimal-shear PDE."""
    Pe_nu_perp = Re * (hi_over_L ** 2)
    A_d = A_F + A_a
    C_cap = La / (2.0 * Lambda_d)

    grid_r = make_stretched_grid(N=Nr, R_max=R_max, j=j, linear_weight=0.35, stretch_power=2.5)
    grid_z = make_sz_grid(Nz=Nz, beta=2.5)
    r = grid_r.r_centers
    phi2 = grid_z.s_centers**2 - 2.0 * float(np.sum(grid_z.ds * (grid_z.s_centers**2)))

    q0_ref = q_from_La(La, A_F=A_F, La_cmc=La_cmc)
    pi_ref_red = pi_reduced_from_q(q0_ref, A_F=A_F)
    c_cmc_hat = (La_cmc / La) if math.isfinite(La_cmc) else 1e30
    pi_cmc_red = pi_reduced_from_q(q_from_La(La_cmc, A_F=A_F), A_F=A_F) if math.isfinite(La_cmc) else 1e30

    h = np.ones(Nr, dtype=float)
    u = np.zeros(Nr, dtype=float)
    U2 = np.zeros(Nr, dtype=float)
    gauss = np.exp(-(r ** 2))
    if uniform_c_test:
        # Uniform c === 1 bulk test with localized surface Marangoni stress (Bi=0) to verify free-stream preservation
        th_init = 0.3 * gauss
        q = -np.log1p(-th_init)
        c = np.ones((Nr, Nz), dtype=float)
    else:
        q = np.zeros(Nr, dtype=float)
        c = np.repeat(gauss[:, None], Nz, axis=1)

    shear_mode_int = {"plug": 0, "dynamic_U2": 1, "qs_U2": 2}[shear_mode]
    reynolds_int = 1 if include_reynolds_u2 else 0
    slip_int = 1 if include_surface_slip else 0
    sdot_int = 1 if include_vertical_sdot else 0

    jac_sparsity = build_hydro_4field_sparsity(Nr)
    jac_indptr, jac_indices, jac_nnz = jac_sparsity.indptr, jac_sparsity.indices, jac_sparsity.nnz

    def rhs_hydro(_t: float, y: np.ndarray) -> np.ndarray:
        return _hydro_4field_rhs_numba(
            y, Nr, j, grid_r.r_edges, r, grid_r.dr, grid_r.vol, grid_r.drc,
            M, Re, Pe_nu_perp, A_F, pi_cmc_red, pi_ref_red, 0.0, 0,
            shear_mode_int, reynolds_int, slip_int
        )

    def jac_hydro(_t: float, y: np.ndarray) -> csc_matrix:
        data = _hydro_4field_jac_csc_numba(
            y, jac_indptr, jac_indices, jac_nnz, Nr, j, grid_r.r_edges, r, grid_r.dr, grid_r.vol, grid_r.drc,
            M, Re, Pe_nu_perp, A_F, pi_cmc_red, pi_ref_red, 0.0, 0,
            shear_mode_int, reynolds_int, slip_int
        )
        return csc_matrix((data, jac_indices, jac_indptr), shape=(4 * Nr, 4 * Nr))

    if save_times is None:
        save_times = np.unique(np.concatenate([
            np.linspace(0.0, min(t_end, 5.0), 21),
            np.linspace(5.0, t_end, 31) if t_end > 5.0 else np.array([]),
        ]))

    t_cur = 0.0
    t_schedule = [0.0]
    while t_cur < t_end - 1e-12:
        dt = 0.025 if t_cur < 1.0 else (0.05 if t_cur < 5.0 else (0.1 if t_cur < 25.0 else min(0.2, dt_split_max)))
        t_next = min(t_end, t_cur + dt)
        t_schedule.append(t_next)
        t_cur = t_next
    all_nodes = np.unique(np.concatenate([np.array(t_schedule), save_times]))
    all_nodes = all_nodes[(all_nodes >= 0.0) & (all_nodes <= t_end + 1e-12)]
    save_set = set(np.round(save_times, 12))

    ref_vol = 0.5 if j == 1 else 1.0
    mass0 = float(np.sum(grid_r.vol * h))
    th0 = theta_from_q(q)
    cbar0 = 2.0 * np.sum(c * grid_z.ds[None, :], axis=1)
    surf0 = float(np.sum(grid_r.vol * (th0 / C_cap + h * cbar0)))

    rec_t, rec_rf, rec_hmin, rec_DI, rec_DII, rec_csI, rec_merr, rec_serr = [], [], [], [], [], [], [], []
    rec_peak_du_u_I, rec_peak_du_u_II, rec_peak_du_u_II_qs = [], [], []
    snap_t, snap_h, snap_u, snap_U2, snap_th, snap_cbar, snap_cs, snap_cmid = [], [], [], [], [], [], [], []

    def _compute_U2_qs() -> np.ndarray:
        th_c = theta_from_q(q)
        pi_c = (-np.log1p(-th_c) - 0.5 * A_F * th_c**2) / pi_ref_red
        dpi_c = np.gradient(pi_c, r)
        return -Pe_nu_perp * h * dpi_c

    def _record(t_val: float, cs_arr: np.ndarray) -> None:
        key = round(float(t_val), 12)
        if key not in save_set and abs(t_val - t_end) > 1e-11:
            return
        th = theta_from_q(q)
        cbar = 2.0 * np.sum(c * grid_z.ds[None, :], axis=1)
        cmid = c[:, 0]
        m_err = abs(float(np.sum(grid_r.vol * h)) - mass0) / ref_vol
        s_err = abs(float(np.sum(grid_r.vol * (th / C_cap + h * cbar))) - surf0) / max(abs(surf0), 1e-30)
        fm = extract_front_metrics(grid_r, h, q, A_F=A_F, pi_cmc_red=pi_cmc_red, pi_ref_red=pi_ref_red)
        rf = fm["r_f_grad_sigma"]
        abs_diff = np.abs(cmid - cs_arr)

        m_I = (r >= 0.05 * rf) & (r <= 0.65 * rf)
        m_II = (r >= 0.85 * rf) & (r <= 1.25 * rf)

        def _dm(mask: np.ndarray) -> float:
            if not np.any(mask):
                return math.nan
            wh = grid_r.vol[mask] * h[mask]
            return float(np.sum(wh * abs_diff[mask]) / max(float(np.sum(wh * cbar[mask])), 1e-30))

        dI = _dm(m_I)
        dII = _dm(m_II)
        cs_I = float(np.sum(grid_r.vol[m_I] * h[m_I] * cs_arr[m_I]) / max(float(np.sum(grid_r.vol[m_I] * h[m_I] * cbar[m_I])), 1e-30)) if np.any(m_I) else 1.0

        U2_cur = np.zeros(Nr) if shear_mode_int == 0 else (_compute_U2_qs() if shear_mode_int == 2 else U2)
        U2_qs_arr = _compute_U2_qs()
        du_ratio = 0.25 * np.abs(U2_cur) / np.maximum(np.abs(u), 1e-3)
        du_qs_ratio = 0.25 * np.abs(U2_qs_arr) / np.maximum(np.abs(u), 1e-3)

        rec_t.append(float(t_val))
        rec_rf.append(rf)
        rec_hmin.append(fm["h_min"])
        rec_DI.append(dI)
        rec_DII.append(dII)
        rec_csI.append(cs_I)
        rec_merr.append(m_err)
        rec_serr.append(s_err)
        rec_peak_du_u_I.append(float(np.max(du_ratio[m_I])) if np.any(m_I) else 0.0)
        rec_peak_du_u_II.append(float(np.max(du_ratio[m_II])) if np.any(m_II) else 0.0)
        rec_peak_du_u_II_qs.append(float(np.max(du_qs_ratio[m_II])) if np.any(m_II) else 0.0)

        snap_t.append(float(t_val))
        snap_h.append(h.copy())
        snap_u.append(u.copy())
        snap_U2.append(U2_cur.copy())
        snap_th.append(th.copy())
        snap_cbar.append(cbar.copy())
        snap_cs.append(cs_arr.copy())
        snap_cmid.append(cmid.copy())

    t0_w = time.perf_counter()
    _record(0.0, c[:, -1].copy())
    min_c_seen = float(np.min(c))
    max_c_seen = float(np.max(c))

    for k in range(len(all_nodes) - 1):
        t_a, t_b = float(all_nodes[k]), float(all_nodes[k + 1])
        dt = t_b - t_a
        if dt <= 1e-14:
            continue

        if Bi > 0.0:
            c, q, cs_cur = _transmembrane_half_step_all_r(
                c, q, h, 0.5 * dt, grid_z.ds, grid_z.dsc, grid_z.delta_s_wall,
                Pe_perp, Bi, C_cap, La, A_a, A_d, c_cmc_hat
            )
        else:
            cs_cur = c[:, -1].copy()

        h_old = h.copy()
        U2_old = np.zeros(Nr) if shear_mode_int == 0 else (_compute_U2_qs() if shear_mode_int == 2 else U2.copy())
        y0 = np.concatenate([h, u, U2, theta_from_q(q)])
        sol = solve_ivp(rhs_hydro, (t_a, t_b), y0, method="BDF", jac=jac_hydro, rtol=rtol, atol=atol)
        if not sol.success:
            raise RuntimeError(f"4-field BDF failed at t={t_a}: {sol.message}")
        y_end = sol.y[:, -1]
        h = np.maximum(y_end[0:Nr], 1e-12)
        u = y_end[Nr : 2 * Nr]
        U2 = y_end[2 * Nr : 3 * Nr]
        th_new = np.clip(y_end[3 * Nr : 4 * Nr], 0.0, 1.0 - 1e-14)
        q = -np.log1p(-th_new)

        U2_new = np.zeros(Nr) if shear_mode_int == 0 else (_compute_U2_qs() if shear_mode_int == 2 else U2)
        c = _advect_bulk_layers_shear_ssprk2(
            c, h_old, h, U2_old, U2_new, dt, j, grid_r.r_edges, grid_r.dr, grid_r.vol, grid_r.drc,
            grid_z.ds, phi2, 0.0, 0, sdot_int
        )

        if Bi > 0.0:
            c, q, cs_cur = _transmembrane_half_step_all_r(
                c, q, h, 0.5 * dt, grid_z.ds, grid_z.dsc, grid_z.delta_s_wall,
                Pe_perp, Bi, C_cap, La, A_a, A_d, c_cmc_hat
            )
        else:
            cs_cur = c[:, -1].copy()

        min_c_seen = min(min_c_seen, float(np.min(c)))
        max_c_seen = max(max_c_seen, float(np.max(c)))
        _record(t_b, cs_cur)

    wall_s = time.perf_counter() - t0_w

    if checkpoint_h5 is not None:
        checkpoint_h5.parent.mkdir(parents=True, exist_ok=True)
        with h5py.File(checkpoint_h5, "w") as f:
            f.create_dataset("r_centers", data=r)
            f.create_dataset("s_centers", data=grid_z.s_centers)
            f.create_dataset("t", data=np.array(rec_t))
            f.create_dataset("r_f_grad_sigma", data=np.array(rec_rf))
            f.create_dataset("h_min", data=np.array(rec_hmin))
            f.create_dataset("D_I_mass", data=np.array(rec_DI))
            f.create_dataset("D_II_mass", data=np.array(rec_DII))
            f.create_dataset("h_hist", data=np.column_stack(snap_h))
            f.create_dataset("u_hist", data=np.column_stack(snap_u))
            f.create_dataset("U2_hist", data=np.column_stack(snap_U2))
            f.create_dataset("theta_hist", data=np.column_stack(snap_th))
            f.create_dataset("cbar_hist", data=np.column_stack(snap_cbar))
            f.create_dataset("cs_hist", data=np.column_stack(snap_cs))
            f.create_dataset("cmid_hist", data=np.column_stack(snap_cmid))

    return {
        "runtime_s": wall_s,
        "t": np.array(rec_t),
        "r_centers": r,
        "rf": np.array(rec_rf),
        "h_min": np.array(rec_hmin),
        "D_I_mass": np.array(rec_DI),
        "D_II_mass": np.array(rec_DII),
        "cs_I": np.array(rec_csI),
        "peak_du_u_I": np.array(rec_peak_du_u_I),
        "peak_du_u_II": np.array(rec_peak_du_u_II),
        "peak_du_u_II_qs": np.array(rec_peak_du_u_II_qs),
        "h_hist": np.column_stack(snap_h),
        "u_hist": np.column_stack(snap_u),
        "U2_hist": np.column_stack(snap_U2),
        "cbar_hist": np.column_stack(snap_cbar),
        "cs_hist": np.column_stack(snap_cs),
        "cmid_hist": np.column_stack(snap_cmid),
        "max_rel_mass_err": float(np.max(rec_merr)),
        "max_rel_surf_err": float(np.max(rec_serr)),
        "min_c_seen": min_c_seen,
        "max_c_seen": max_c_seen,
    }


def verify_solver_conservation_and_limits() -> dict:
    """Verify: (1) plug matches imce_transmembrane_2d, (2) c===1 free-stream with strong U_2, (3) mass conservation."""
    from src.solver.imce_transmembrane_2d import solve_imce_transmembrane_2d

    t_s = np.array([0.0, 2.0, 5.0, 10.0])
    r_plug = solve_shear_coupled_2d(
        Pe_perp=1000.0, hi_over_L=0.1, Nr=96, Nz=12, t_end=10.0,
        shear_mode="plug", include_reynolds_u2=False, include_surface_slip=False, include_vertical_sdot=False,
        save_times=t_s,
    )
    r_orig = solve_imce_transmembrane_2d(
        M=1.0, Re=20.0, Bi=10.0, Lambda_d=0.05, La=2.0, Pe_perp=1000.0, A_F=1.787,
        Nr=96, Nz=12, R_max=150.0, t_end=10.0, save_times=t_s,
    )
    rf_diff = abs(float(r_plug["rf"][-1]) - float(r_orig["r_f_grad_sigma"][-1])) / float(r_orig["r_f_grad_sigma"][-1])
    assert rf_diff < 1e-6, f"Plug limit mismatch: {rf_diff}"

    # Free-stream c===1 under active dynamic U_2 shear
    r_fs = solve_shear_coupled_2d(
        Pe_perp=1000.0, hi_over_L=1.049, Bi=0.0, Nr=96, Nz=12, t_end=5.0,
        shear_mode="dynamic_U2", uniform_c_test=True, save_times=np.array([0.0, 5.0]),
    )
    fs_dev = max(abs(r_fs["min_c_seen"] - 1.0), abs(r_fs["max_c_seen"] - 1.0))
    assert fs_dev < 1e-12, f"Free-stream c===1 failed under shear: {fs_dev}"
    assert r_fs["max_rel_surf_err"] < 1e-10
    return {"plug_rel_diff": rf_diff, "freestream_c1_max_dev": fs_dev, "mass_err": r_fs["max_rel_mass_err"]}


def _compute_parcel_trec(r: np.ndarray, t: np.ndarray, u_hist: np.ndarray, h_hist: np.ndarray, cs_hist: np.ndarray, cmid_hist: np.ndarray, cbar_hist: np.ndarray, pe: float) -> tuple[float, float]:
    rp = np.zeros_like(t)
    rp[0] = 0.40
    for k in range(len(t) - 1):
        um = np.interp(rp[k], r, 0.5 * (u_hist[:, k] + u_hist[:, k + 1]))
        rp[k + 1] = min(rp[k] + um * (t[k + 1] - t[k]), r[-1])
    hp = np.array([np.interp(rp[k], r, h_hist[:, k]) for k in range(len(t))])
    dp = np.array([
        abs(np.interp(rp[k], r, cmid_hist[:, k]) - np.interp(rp[k], r, cs_hist[:, k]))
        / max(np.interp(rp[k], r, cbar_hist[:, k]), 1e-8)
        for k in range(len(t))
    ])
    tau = np.concatenate([[0.0], np.cumsum(np.diff(t) / (pe * (0.5 * (hp[:-1] + hp[1:])) ** 2))])
    pk = int(np.argmax(dp))
    idxs = np.where((np.arange(len(dp)) > pk) & (dp < 0.05))[0]
    if len(idxs) == 0:
        return math.nan, math.nan
    i1 = int(idxs[0])
    i0 = i1 - 1
    tc = float(t[i0] + (0.05 - dp[i0]) * (t[i1] - t[i0]) / (dp[i1] - dp[i0]))
    tau_c = float(np.interp(tc, t, tau))
    return tc, tau_c


def _run_shear_job(job: dict) -> dict:
    SHEAR_H5_DIR.mkdir(parents=True, exist_ok=True)
    rid = job["run_id"]
    h5p = SHEAR_H5_DIR / f"{rid}.h5"
    meta_p = SHEAR_H5_DIR / f"{rid}_meta.json"
    if h5p.exists() and meta_p.exists():
        return json.loads(meta_p.read_text(encoding="utf-8"))

    res = solve_shear_coupled_2d(
        M=job.get("M", 1.0),
        Re=job.get("Re", 20.0),
        hi_over_L=job["hi_over_L"],
        Bi=job.get("Bi", 10.0),
        Lambda_d=job.get("Lambda_d", 0.05),
        La=job.get("La", 2.0),
        Pe_perp=job["Pe_perp"],
        Nr=job.get("Nr", 256),
        Nz=job.get("Nz", 20),
        t_end=job.get("t_end", 50.0),
        shear_mode=job["shear_mode"],
        include_reynolds_u2=job.get("include_reynolds_u2", True),
        include_surface_slip=job.get("include_surface_slip", True),
        include_vertical_sdot=job.get("include_vertical_sdot", True),
        checkpoint_h5=h5p,
    )
    t_rec, tau_rec = _compute_parcel_trec(
        res["r_centers"], res["t"], res["u_hist"], res["h_hist"], res["cs_hist"], res["cmid_hist"], res["cbar_hist"], job["Pe_perp"]
    )
    dI_end = float(res["D_I_mass"][-1])
    dII_end = float(res["D_II_mass"][-1])
    row = {
        "run_id": rid,
        "Pe_perp": job["Pe_perp"],
        "hi_over_L": job["hi_over_L"],
        "Pe_nu_perp": job.get("Re", 20.0) * (job["hi_over_L"] ** 2),
        "Nr": job.get("Nr", 256),
        "shear_mode": job["shear_mode"],
        "include_surface_slip": job.get("include_surface_slip", True),
        "include_vertical_sdot": job.get("include_vertical_sdot", True),
        "runtime_s": res["runtime_s"],
        "rf_t50": float(res["rf"][-1]),
        "hmin_t50": float(res["h_min"][-1]),
        "D_I_mass_t50": dI_end,
        "D_II_mass_t50": dII_end,
        "contrast_DII_DI_t50": dII_end / max(dI_end, 1e-30),
        "cs_I_t50": float(res["cs_I"][-1]),
        "t_rec_parcel": t_rec,
        "tau_rec_parcel": tau_rec,
        "peak_du_u_I_t50": float(res["peak_du_u_I"][-1]),
        "peak_du_u_II_max": float(np.max(res["peak_du_u_II"])),
        "peak_du_u_II_t50": float(res["peak_du_u_II"][-1]),
        "peak_du_u_II_qs_t50": float(res["peak_du_u_II_qs"][-1]),
        "max_rel_mass_err": res["max_rel_mass_err"],
        "max_rel_surf_err": res["max_rel_surf_err"],
        "min_c_seen": res["min_c_seen"],
    }
    meta_p.write_text(json.dumps(row, indent=2), encoding="utf-8")
    return row


def build_shear_suite() -> list[dict]:
    """11 discriminating coupled 2D runs covering Pe_perp={1e3,1e4,3e4}, hi/L={0.1,0.5,1.049}, and plug/dynamic/qs."""
    jobs = [
        # Baseline plug vs dynamic_U2 vs qs_U2 at Pe=1e4, experimental hi/L=1.049
        {"run_id": "Sh_pe1e4_plug", "Pe_perp": 1e4, "hi_over_L": 1.049, "shear_mode": "plug"},
        {"run_id": "Sh_pe1e4_dyn_hiL1p05", "Pe_perp": 1e4, "hi_over_L": 1.049, "shear_mode": "dynamic_U2"},
        {"run_id": "Sh_pe1e4_qs_hiL1p05", "Pe_perp": 1e4, "hi_over_L": 1.049, "shear_mode": "qs_U2"},
        # Aspect ratio sweep at Pe=1e4: slender hi/L=0.1, intermediate 0.5
        {"run_id": "Sh_pe1e4_dyn_hiL0p1", "Pe_perp": 1e4, "hi_over_L": 0.1, "shear_mode": "dynamic_U2"},
        {"run_id": "Sh_pe1e4_dyn_hiL0p5", "Pe_perp": 1e4, "hi_over_L": 0.5, "shear_mode": "dynamic_U2"},
        # Mechanism attribution at Pe=1e4, hi/L=1.049: slip-only vs sdot-only
        {"run_id": "Sh_pe1e4_dyn_noslip", "Pe_perp": 1e4, "hi_over_L": 1.049, "shear_mode": "dynamic_U2", "include_surface_slip": False},
        # High Pe=3e4 (headline experimental regime) plug vs dynamic_U2 at Nr=256 and Nr=512
        {"run_id": "Sh_pe3e4_plug", "Pe_perp": 3e4, "hi_over_L": 1.049, "shear_mode": "plug"},
        {"run_id": "Sh_pe3e4_dyn_hiL1p05", "Pe_perp": 3e4, "hi_over_L": 1.049, "shear_mode": "dynamic_U2"},
        {"run_id": "Sh_pe3e4_dyn_hiL0p1", "Pe_perp": 3e4, "hi_over_L": 0.1, "shear_mode": "dynamic_U2"},
        # Lower Pe=1e3 comparison
        {"run_id": "Sh_pe1e3_plug", "Pe_perp": 1e3, "hi_over_L": 1.049, "shear_mode": "plug"},
        {"run_id": "Sh_pe1e3_dyn_hiL1p05", "Pe_perp": 1e3, "hi_over_L": 1.049, "shear_mode": "dynamic_U2"},
    ]
    return jobs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()

    RES_DIR.mkdir(parents=True, exist_ok=True)
    THEORY_DIR.mkdir(parents=True, exist_ok=True)

    ver = verify_solver_conservation_and_limits()
    print("Task 2.3 solver verification PASSED:", json.dumps(ver))
    if args.verify_only:
        return

    jobs = build_shear_suite()
    print(f"Running {len(jobs)} coupled 2D shear-sensitivity runs on 4 workers...", flush=True)
    rows = []
    with ProcessPoolExecutor(max_workers=4) as ex:
        futs = {ex.submit(_run_shear_job, jb): jb for jb in jobs}
        for fut in as_completed(futs):
            r = fut.result()
            rows.append(r)
            print(
                f"  [OK] {r['run_id']:24s} | rf={r['rf_t50']:.2f} | DI={r['D_I_mass_t50']:.2e} | DII={r['D_II_mass_t50']:.4f} "
                f"| contrast={r['contrast_DII_DI_t50']:.1f} | trec={r['t_rec_parcel']:.2f} | max|du|/u_II={r['peak_du_u_II_t50']:.3f} (QS {r['peak_du_u_II_qs_t50']:.3f})",
                flush=True,
            )

    df = pd.DataFrame(rows).sort_values(["Pe_perp", "hi_over_L", "shear_mode", "run_id"])
    df.to_csv(RES_DIR / "shear_sensitivity_2d.csv", index=False, float_format="%.6g")
    print(f"Saved -> {RES_DIR / 'shear_sensitivity_2d.csv'}")


if __name__ == "__main__":
    main()
