"""Independent Monolithic Coupled Sparse-BDF Reference Solver for 2D (r, s_z) Transmembrane IMCE.

Used in Stage 1 cross-method verification to audit operator-splitting error of
imce_transmembrane_2d.py without ANY Strang splitting.
Solves all (3 + Nz) * Nr fields [h, u, q, mb_0, ..., mb_{Nz-1}] simultaneously in
scipy.integrate.solve_ivp(method='BDF') using colored sparse Jacobian.
"""

from __future__ import annotations

import math
import time

import numba as nb
import numpy as np
from scipy.integrate import solve_ivp
from scipy.sparse import csc_matrix, lil_matrix

from src.solver.imce_solver import _tvd_limiter, extract_front_metrics, make_stretched_grid
from src.solver.similarity_bvp import pi_reduced_from_q, q_from_La, theta_from_q
from src.solver.transmembrane_1d import _eval_robin_flux_and_derivs, make_sz_grid


@nb.njit(cache=True)
def _monolithic_rhs_numba(
    y: np.ndarray,
    Nr: int,
    Nz: int,
    j: int,
    r_edges: np.ndarray,
    r_centers: np.ndarray,
    dr: np.ndarray,
    vol: np.ndarray,
    drc: np.ndarray,
    ds: np.ndarray,
    dsc: np.ndarray,
    delta_s_wall: float,
    M: float,
    Re: float,
    Bi: float,
    C: float,
    La: float,
    Pe_perp: float,
    A_F: float,
    A_a: float,
    A_d: float,
    c_cmc_hat: float,
    pi_cmc_red: float,
    pi_ref_red: float,
    inv_Pe_s: float,
    inv_Pe_b: float,
    lim_mode: int,
) -> np.ndarray:
    """Simultaneous coupled RHS for [h, u, q, mb_0..mb_{Nz-1}]."""
    h = y[0:Nr]
    u = y[Nr : 2 * Nr]
    q = y[2 * Nr : 3 * Nr]

    n_tot = (3 + Nz) * Nr
    rhs = np.zeros(n_tot)
    dh = rhs[0:Nr]
    du = rhs[Nr : 2 * Nr]
    dq = rhs[2 * Nr : 3 * Nr]

    theta = np.empty(Nr)
    eq = np.empty(Nr)
    pi_hat = np.empty(Nr)
    h_safe = np.empty(Nr)
    c_layers = np.empty((Nr, Nz))
    kappa = np.empty(Nr)

    sh_h = np.empty(Nr)
    sh_u = np.empty(Nr)
    sh_th = np.empty(Nr)
    sh_c = np.empty((Nr, Nz))

    inv_pi_ref = 1.0 / pi_ref_red
    has_cmc = pi_cmc_red < 1e20

    for i in range(Nr):
        hi = h[i] if h[i] > 1e-12 else 1e-12
        h_safe[i] = hi
        qi = q[i]
        qi_s = -0.5 if qi < -0.5 else (60.0 if qi > 60.0 else qi)
        eq[i] = math.exp(qi_s)
        thi = -math.expm1(-qi_s)
        theta[i] = thi

        pi_red = qi - 0.5 * A_F * thi * thi
        if has_cmc:
            eps_pi = 1e-4 * pi_cmc_red
            d_pi = pi_red - pi_cmc_red
            pi_red = 0.5 * (pi_red + pi_cmc_red - math.sqrt(d_pi * d_pi + eps_pi * eps_pi)) + 0.5 * (
                math.sqrt(pi_cmc_red * pi_cmc_red + eps_pi * eps_pi) - pi_cmc_red
            )
        pi_hat[i] = pi_red * inv_pi_ref

        for k in range(Nz):
            mb_ik = y[(3 + k) * Nr + i]
            c_layers[i, k] = mb_ik / hi

    # TVD slopes
    sh_h[0] = 0.0
    sh_th[0] = 0.0
    sh_u[0] = _tvd_limiter(u[0] / r_centers[0], (u[1] - u[0]) / drc[0], lim_mode)
    for k in range(Nz):
        sh_c[0, k] = 0.0
        sh_c[Nr - 1, k] = 0.0

    for i in range(1, Nr - 1):
        dl = drc[i - 1]
        dr_ = drc[i]
        sh_h[i] = _tvd_limiter((h[i] - h[i - 1]) / dl, (h[i + 1] - h[i]) / dr_, lim_mode)
        sh_u[i] = _tvd_limiter((u[i] - u[i - 1]) / dl, (u[i + 1] - u[i]) / dr_, lim_mode)
        sh_th[i] = _tvd_limiter((theta[i] - theta[i - 1]) / dl, (theta[i + 1] - theta[i]) / dr_, lim_mode)
        for k in range(Nz):
            sh_c[i, k] = _tvd_limiter((c_layers[i, k] - c_layers[i - 1, k]) / dl, (c_layers[i + 1, k] - c_layers[i, k]) / dr_, lim_mode)
    sh_h[Nr - 1] = 0.0
    sh_u[Nr - 1] = 0.0
    sh_th[Nr - 1] = 0.0

    dtheta_dt = np.zeros(Nr)
    flux_h_prev = 0.0
    flux_th_prev = 0.0
    kap_flux_prev = 0.0
    flux_u2_prev = 0.0
    flux_mb_prev = np.zeros(Nz)

    D_edge = np.empty(Nr + 1)
    h_edge = np.empty(Nr + 1)
    D_edge[0] = (j + 1.0) * (u[0] / r_centers[0])
    h_edge[0] = h_safe[0]

    for i in range(Nr - 1):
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

        # Layer bulk advection-diffusion
        for k in range(Nz):
            if u_ip >= 0.0:
                c_face = c_layers[i, k] + 0.5 * dr_l * sh_c[i, k]
            else:
                c_face = c_layers[i + 1, k] - 0.5 * dr_r * sh_c[i + 1, k]
            f_diff_b = (-inv_Pe_b * h_ip * (c_layers[i + 1, k] - c_layers[i, k]) / drc_i) if inv_Pe_b > 0.0 else 0.0
            flux_mb_cur = rj * (fh_adv * c_face + f_diff_b)
            rhs[(3 + k) * Nr + i] = -(flux_mb_cur - flux_mb_prev[k]) / vol[i]
            flux_mb_prev[k] = flux_mb_cur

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

    dh[Nr - 1] = -(0.0 - flux_h_prev) / vol[Nr - 1]
    dtheta_dt[Nr - 1] = -(0.0 - flux_th_prev) / vol[Nr - 1]
    for k in range(Nz):
        rhs[(3 + k) * Nr + (Nr - 1)] = -(0.0 - flux_mb_prev[k]) / vol[Nr - 1]
    kappa[Nr - 1] = (0.0 - kap_flux_prev) / vol[Nr - 1]
    D_edge[Nr] = 0.0
    h_edge[Nr] = h_safe[Nr - 1]
    du[Nr - 1] = -(0.0 - flux_u2_prev) / dr[Nr - 1]

    inv_2M = 0.5 / M
    four_inv_Re = 4.0 / Re
    for i in range(Nr):
        hi = h_safe[i]
        ri = r_centers[i]
        if i == 0:
            drc_r = drc[0]
            drc_l = 2.0 * ri
            w_r = drc_l / (drc_l + drc_r)
            dpi_dr = w_r * (pi_hat[1] - pi_hat[0]) / drc_r
            dkap_dr = w_r * (kappa[1] - kappa[0]) / drc_r
            dh_dr = w_r * (h[1] - h[0]) / drc_r
        elif i == Nr - 1:
            drc_l = drc[Nr - 2]
            drc_r = dr[Nr - 1]
            w_l = drc_r / (drc_l + drc_r)
            dpi_dr = w_l * (pi_hat[Nr - 1] - pi_hat[Nr - 2]) / drc_l
            dkap_dr = w_l * (kappa[Nr - 1] - kappa[Nr - 2]) / drc_l
            dh_dr = w_l * (h[Nr - 1] - h[Nr - 2]) / drc_l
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

        # Cross-film diffusion + Robin sorption source
        inv_Pe_h = 1.0 / max(Pe_perp * hi, 1e-30)
        for k in range(Nz):
            diff_z = 0.0
            if k > 0:
                diff_z -= (c_layers[i, k] - c_layers[i, k - 1]) / dsc[k - 1]
            if k < Nz - 1:
                diff_z += (c_layers[i, k + 1] - c_layers[i, k]) / dsc[k]
            rhs[(3 + k) * Nr + i] += inv_Pe_h * diff_z / ds[k]

        J, _, _, _ = _eval_robin_flux_and_derivs(
            c_layers[i, Nz - 1], q[i], hi, Pe_perp, Bi, C, La, A_a, A_d, c_cmc_hat, delta_s_wall
        )
        rhs[(3 + Nz - 1) * Nr + i] -= (Bi / (2.0 * C * ds[Nz - 1])) * J
        dq[i] = eq[i] * (dtheta_dt[i] + Bi * J)

    return rhs


def build_monolithic_sparsity(Nr: int, Nz: int) -> csc_matrix:
    n_fields = 3 + Nz
    S = lil_matrix((n_tot := n_fields * Nr, n_tot), dtype=np.int8)
    for i in range(Nr):
        k_min = max(0, i - 2)
        k_max = min(Nr, i + 3)
        for fr in range(n_fields):
            row = fr * Nr + i
            for fc in range(n_fields):
                # Keep radial stencil i-2..i+2 across coupled fields
                S[row, fc * Nr + k_min : fc * Nr + k_max] = 1
    return S.tocsc()


@nb.njit(cache=True)
def _monolithic_jac_csc_numba(
    y: np.ndarray,
    indptr: np.ndarray,
    indices: np.ndarray,
    nnz: int,
    Nr: int,
    Nz: int,
    j: int,
    r_edges: np.ndarray,
    r_centers: np.ndarray,
    dr: np.ndarray,
    vol: np.ndarray,
    drc: np.ndarray,
    ds: np.ndarray,
    dsc: np.ndarray,
    delta_s_wall: float,
    M: float,
    Re: float,
    Bi: float,
    C: float,
    La: float,
    Pe_perp: float,
    A_F: float,
    A_a: float,
    A_d: float,
    c_cmc_hat: float,
    pi_cmc_red: float,
    pi_ref_red: float,
    inv_Pe_s: float,
    inv_Pe_b: float,
    lim_mode: int,
) -> np.ndarray:
    f0 = _monolithic_rhs_numba(
        y, Nr, Nz, j, r_edges, r_centers, dr, vol, drc, ds, dsc, delta_s_wall,
        M, Re, Bi, C, La, Pe_perp, A_F, A_a, A_d, c_cmc_hat, pi_cmc_red, pi_ref_red,
        inv_Pe_s, inv_Pe_b, lim_mode
    )
    data = np.empty(nnz)
    y_pert = y.copy()
    eps_arr = np.empty(Nr)
    n_fields = 3 + Nz
    for offset in range(5):
        for f_col in range(n_fields):
            base = f_col * Nr
            for i in range(offset, Nr, 5):
                col = base + i
                eps = 1.4901161193847656e-8 * max(1e-4, abs(y[col]))
                eps_arr[i] = eps
                y_pert[col] = y[col] + eps
            fp = _monolithic_rhs_numba(
                y_pert, Nr, Nz, j, r_edges, r_centers, dr, vol, drc, ds, dsc, delta_s_wall,
                M, Re, Bi, C, La, Pe_perp, A_F, A_a, A_d, c_cmc_hat, pi_cmc_red, pi_ref_red,
                inv_Pe_s, inv_Pe_b, lim_mode
            )
            for i in range(offset, Nr, 5):
                col = base + i
                y_pert[col] = y[col]
                inv_eps = 1.0 / eps_arr[i]
                for p in range(indptr[col], indptr[col + 1]):
                    data[p] = (fp[indices[p]] - f0[indices[p]]) * inv_eps
    return data


def solve_monolithic_transmembrane_ref(
    M: float = 1.0,
    Re: float = 20.0,
    Bi: float = 10.0,
    Lambda_d: float = 0.1,
    La: float = 2.0,
    Pe_perp: float = 10.0,
    A_F: float = 1.787,
    A_a: float = 0.0,
    La_cmc: float = math.inf,
    j: int = 1,
    Nr: int = 128,
    Nz: int = 8,
    R_max: float = 100.0,
    t_end: float = 30.0,
    t_eval: np.ndarray | None = None,
    linear_weight: float = 0.35,
    stretch_power: float = 2.5,
    beta_z: float = 2.5,
    rtol: float = 1e-6,
    atol: float = 1e-8,
) -> dict:
    """Monolithic coupled sparse-BDF solver for independent cross-verification."""
    A_d = A_F + A_a
    C_cap = La / (2.0 * Lambda_d)
    grid_r = make_stretched_grid(N=Nr, R_max=R_max, j=j, linear_weight=linear_weight, stretch_power=stretch_power)
    grid_z = make_sz_grid(Nz=Nz, beta=beta_z)
    r = grid_r.r_centers

    q0_ref = q_from_La(La, A_F=A_F, La_cmc=La_cmc)
    pi_ref_red = pi_reduced_from_q(q0_ref, A_F=A_F)
    c_cmc_hat = (La_cmc / La) if math.isfinite(La_cmc) else 1e30
    pi_cmc_red = pi_reduced_from_q(q_from_La(La_cmc, A_F=A_F), A_F=A_F) if math.isfinite(La_cmc) else 1e30

    h0 = np.ones(Nr)
    u0 = np.zeros(Nr)
    q0 = np.zeros(Nr)
    gauss = np.exp(-(r ** 2))
    mb_blocks = [h0 * gauss for _ in range(Nz)]
    y0 = np.concatenate([h0, u0, q0] + mb_blocks)

    jac_sp = build_monolithic_sparsity(Nr, Nz)
    indptr = jac_sp.indptr
    indices = jac_sp.indices
    nnz = jac_sp.nnz

    def rhs_w(_t: float, y: np.ndarray) -> np.ndarray:
        return _monolithic_rhs_numba(
            y, Nr, Nz, j, grid_r.r_edges, grid_r.r_centers, grid_r.dr, grid_r.vol, grid_r.drc,
            grid_z.ds, grid_z.dsc, grid_z.delta_s_wall,
            M, Re, Bi, C_cap, La, Pe_perp, A_F, A_a, A_d, c_cmc_hat, pi_cmc_red, pi_ref_red,
            0.0, 0.0, 0
        )

    def jac_w(_t: float, y: np.ndarray) -> csc_matrix:
        data = _monolithic_jac_csc_numba(
            y, indptr, indices, nnz, Nr, Nz, j,
            grid_r.r_edges, grid_r.r_centers, grid_r.dr, grid_r.vol, grid_r.drc,
            grid_z.ds, grid_z.dsc, grid_z.delta_s_wall,
            M, Re, Bi, C_cap, La, Pe_perp, A_F, A_a, A_d, c_cmc_hat, pi_cmc_red, pi_ref_red,
            0.0, 0.0, 0
        )
        return csc_matrix((data, indices, indptr), shape=((3 + Nz) * Nr, (3 + Nz) * Nr))

    if t_eval is None:
        t_eval = np.linspace(0.0, t_end, 31)

    t0_w = time.perf_counter()
    sol = solve_ivp(rhs_w, (0.0, t_end), y0, method="BDF", t_eval=t_eval, jac=jac_w, rtol=rtol, atol=atol)
    if not sol.success:
        raise RuntimeError(f"Monolithic BDF failed: {sol.message}")
    wall_s = time.perf_counter() - t0_w

    nt = len(sol.t)
    h_hist = sol.y[0:Nr, :]
    q_hist = sol.y[2 * Nr : 3 * Nr, :]
    h_min_t = np.min(h_hist, axis=0)
    rf_sig_t = np.array([
        extract_front_metrics(grid_r, h_hist[:, m], q_hist[:, m], A_F=A_F, pi_cmc_red=pi_cmc_red, pi_ref_red=pi_ref_red)["r_f_grad_sigma"]
        for m in range(nt)
    ])
    return {
        "status": "ok",
        "runtime_s": float(wall_s),
        "t": sol.t,
        "h_min": h_min_t,
        "r_f_grad_sigma": rf_sig_t,
        "h_end": h_hist[:, -1],
        "theta_end": theta_from_q(q_hist[:, -1]),
    }
