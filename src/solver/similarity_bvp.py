"""Similarity BVP/shooting solver and nonlinear thermodynamic rescaling for IMCE.

Implements:
1. Eshima et al. (2025 JFM, 2026 PRL, arXiv:2609.10337) shooting ODE solver for
   the late-time insoluble surfactant similarity prefactor eta_f^{insol}(M, Re).
2. Exact linear soluble mapping eta_f(M, Re, Lambda_d) in both PRL 2026 and
   arXiv:2609.10337 normalizations.
3. Singularity-free Frumkin/Langmuir thermodynamics in q = -ln(1 - theta) space
   with CMC monomer clamping, thermodynamic amplification factor R(La, A_F),
   and nonlinear rescaling prediction eta_{f,infty}^{NL}.
"""

from __future__ import annotations

import math
from typing import Literal

import numba as nb
import numpy as np
from scipy.optimize import brentq


# ---------------------------------------------------------------------------
# Thermodynamics in q = -ln(1 - theta) space (SSOT aligned)
# ---------------------------------------------------------------------------

def q_from_theta(theta: float | np.ndarray) -> float | np.ndarray:
    """Convert fractional coverage theta in [0, 1) to q = -ln(1 - theta)."""
    return -np.log1p(-np.clip(theta, 0.0, 1.0 - 1e-15))


def theta_from_q(q: float | np.ndarray) -> float | np.ndarray:
    """Convert chemical-potential variable q >= 0 to theta = 1 - exp(-q)."""
    return -np.expm1(-np.maximum(q, 0.0))


def q_from_La(La: float, A_F: float = 0.0, La_cmc: float = math.inf) -> float:
    """Solve La_mon = theta/(1-theta) * exp(-A_F * theta) for q = -ln(1-theta).

    Parameters
    ----------
    La : float
        Langmuir saturation number K_L * c_0 >= 0.
    A_F : float
        Frumkin interaction parameter A_F = A_d - A_a < 4 (spinodal limit).
    La_cmc : float
        CMC threshold K_L * c_CMC (default +inf, no CMC cap).
    """
    if A_F >= 4.0:
        raise ValueError(f"Frumkin parameter A_F={A_F} >= 4 violates spinodal stability.")
    La_eff = min(float(La), float(La_cmc))
    if La_eff <= 0.0:
        return 0.0
    if A_F == 0.0:
        return math.log1p(La_eff)

    # Solve g(q) = ln(e^q - 1) - A_F * (1 - e^-q) - ln(La_eff) = 0
    # g'(q) = e^q/(e^q - 1) - A_F * e^-q > 0 for all q > 0 when A_F < 4.
    log_la = math.log(La_eff)

    def g(q: float) -> float:
        if q < 1e-8:
            # ln(q + q^2/2) - A_F * q
            return math.log(q * (1.0 + 0.5 * q)) - A_F * q - log_la
        if q > 40.0:
            return q - A_F - log_la
        return math.log(math.expm1(q)) - A_F * (-math.expm1(-q)) - log_la

    # Bracket [q_lo, q_hi]
    q_lo = max(1e-14, math.log1p(La_eff * math.exp(min(A_F, 0.0)))) * 0.5
    while g(q_lo) > 0.0:
        q_lo *= 0.1
    q_hi = max(1.0, math.log1p(La_eff) + max(A_F, 0.0) + 2.0)
    while g(q_hi) < 0.0:
        q_hi *= 2.0

    # Hybrid Newton-bisection for machine precision
    q = 0.5 * (q_lo + q_hi)
    for _ in range(80):
        val = g(q)
        if abs(val) < 1e-14:
            return q
        if val < 0.0:
            q_lo = q
        else:
            q_hi = q
        if q < 1e-8:
            deriv = 1.0 / q + 0.5 - A_F
        elif q > 40.0:
            deriv = 1.0
        else:
            em = math.expm1(-q)
            theta = -em
            deriv = 1.0 / theta - A_F * (1.0 - theta)
        q_new = q - val / deriv
        if q_lo < q_new < q_hi:
            q = q_new
        else:
            q = 0.5 * (q_lo + q_hi)
        if abs(q_hi - q_lo) < 1e-14 * max(1.0, q):
            return q
    return q


def theta_from_La(La: float, A_F: float = 0.0, La_cmc: float = math.inf) -> float:
    """Equilibrium fractional coverage theta_0(La, A_F) with CMC monomer clamping."""
    q = q_from_La(La, A_F=A_F, La_cmc=La_cmc)
    return float(theta_from_q(q))


def pi_reduced_from_q(q: float, A_F: float = 0.0) -> float:
    """Dimensionless surface pressure Pi / (n R T Gamma_infty) = q - 0.5*A_F*theta^2."""
    theta = -math.expm1(-max(q, 0.0))
    return q - 0.5 * A_F * theta * theta


def R_thermodynamic(La: float, A_F: float = 0.0, La_cmc: float = math.inf) -> float:
    """Thermodynamic amplification factor R(La, A_F) = La / Pi_reduced(theta_0).

    Equals 1 in the linear limit La -> 0, A_F -> 0.
    For Langmuir (A_F = 0, no CMC), R(La, 0) = La / ln(1 + La) > 1.
    For La > La_cmc, Pi_reduced is capped at Pi_reduced(theta_CMC) while numerator
    retains total bulk La = K_L * c_0 (since micelles release monomers upon dilution).
    """
    if La <= 0.0:
        return 1.0
    q0 = q_from_La(La, A_F=A_F, La_cmc=La_cmc)
    pi0 = pi_reduced_from_q(q0, A_F=A_F)
    if pi0 <= 0.0:
        return 1.0
    return float(La / pi0)


# ---------------------------------------------------------------------------
# Numba-accelerated Similarity ODE Integrators
# ---------------------------------------------------------------------------

@nb.njit(cache=True)
def _solve_ode_eshima_euler(
    q: float, eta_f: float, Ma: float, Re: float, L: float, N: int, delta_0: float
) -> tuple[float, float, int]:
    """Exact replica of Eshima's semi-implicit Euler integrator (findqeta_f_adjustable.m).

    Returns (Ims_end, H_end, blew_up_flag).
    """
    U_old = 0.5
    log_d0 = math.log(delta_0)
    visc_pref = (eta_f * eta_f * Ma) / Re
    sq8M = math.sqrt(8.0 * Ma)

    H_old = q * delta_0 * delta_0 + sq8M * delta_0 - visc_pref * delta_0 * delta_0 * log_d0
    J_old = 2.0 * q * delta_0 + sq8M - 2.0 * visc_pref * delta_0 * log_d0 - visc_pref * delta_0
    K_old = 2.0 * q - 2.0 * visc_pref * log_d0 - 3.0 * visc_pref
    Ims_old = 0.0

    if H_old <= 0.0:
        return 0.0, 0.0, 1

    first_max_passed = False
    c_inert = 2.0 * (eta_f ** 4) * Ma
    c_visc = 8.0 * visc_pref

    # Zone 1: linspace(1 + delta_0, 1.1 + delta_0, N) -> N-1 steps of size 0.1/(N-1)
    # Zone 2: linspace(1.1 + delta_0 + (L - delta_0)/N, 1 + L, N) -> step across junction then N-1 steps
    eta_prev = 1.0 + delta_0
    d1 = 0.1 / (N - 1)
    z2_start = 1.1 + delta_0 + (L - delta_0) / N
    d2 = (1.0 + L - z2_start) / (N - 1)

    H_new = H_old
    Ims_new = Ims_old

    total_steps = 2 * N - 1
    for i in range(total_steps):
        if i < N - 1:
            eta_ip1 = 1.0 + delta_0 + (i + 1) * d1
        elif i == N - 1:
            eta_ip1 = z2_start
        else:
            eta_ip1 = z2_start + (i - N + 1) * d2

        Delta = eta_ip1 - eta_prev
        eta_prev = eta_ip1

        H_new = H_old + Delta * J_old
        if H_new <= 0.0 or math.isnan(H_new):
            return Ims_old, 0.0, 1

        J_new = J_old + Delta * K_old
        JH = J_new / H_new
        U_new = U_old + Delta * (-U_old / eta_ip1 - U_old * JH + 0.5 * eta_ip1 * JH)
        dU = (U_new - U_old) / Delta
        K_new = K_old + Delta * (
            -K_old / eta_ip1
            + J_new / (eta_ip1 * eta_ip1)
            + c_inert * (-0.5 * U_new - 0.5 * eta_ip1 * dU + U_new * dU)
            - c_visc * (
                (0.5 - dU - U_new / (2.0 * eta_ip1)) * JH
                + (0.5 * eta_ip1 - U_new) * (K_old / H_new)
            )
        )
        Ims_new = Ims_old + Delta * (H_new - 1.0) * eta_ip1

        if not first_max_passed:
            if H_new < H_old:
                first_max_passed = True
        else:
            if H_new < 0.2:
                return Ims_new, 0.0, 1

        if H_new > 1e6 or math.isnan(K_new):
            return Ims_new, 1e6, 1

        H_old = H_new
        J_old = J_new
        U_old = U_new
        K_old = K_new
        Ims_old = Ims_new

    return Ims_new, H_new, 0


@nb.njit(cache=True)
def _rhs_similarity(
    eta: float,
    U: float,
    H: float,
    J: float,
    K: float,
    c_inert: float,
    c_visc: float,
) -> tuple[float, float, float, float, float]:
    """Exact continuous RHS of similarity ODE system (Eqs. 4.10a-d of arXiv:2609.10337)."""
    JH = J / H
    dU = (0.5 * eta - U) * JH - U / eta
    dH = J
    dJ = K
    dK = (
        -K / eta
        + J / (eta * eta)
        + c_inert * (-0.5 * U + (U - 0.5 * eta) * dU)
        - c_visc * (
            (0.5 + 0.5 * U / eta - (0.5 * eta - U) * JH) * JH
            + (0.5 * eta - U) * (K / H)
        )
    )
    dIms = (H - 1.0) * eta
    return dU, dH, dJ, dK, dIms


@nb.njit(cache=True)
def _solve_4x4_inplace(M: np.ndarray, rhs: np.ndarray, x: np.ndarray) -> bool:
    """Solve 4x4 linear system M x = rhs in-place without heap allocation."""
    for col in range(4):
        piv = col
        maxv = abs(M[col, col])
        for r in range(col + 1, 4):
            v = abs(M[r, col])
            if v > maxv:
                maxv = v
                piv = r
        if maxv < 1e-18:
            return False
        if piv != col:
            for c in range(col, 4):
                tmp = M[col, c]
                M[col, c] = M[piv, c]
                M[piv, c] = tmp
            tmp_r = rhs[col]
            rhs[col] = rhs[piv]
            rhs[piv] = tmp_r
        inv_diag = 1.0 / M[col, col]
        for r in range(col + 1, 4):
            fac = M[r, col] * inv_diag
            for c in range(col + 1, 4):
                M[r, c] -= fac * M[col, c]
            rhs[r] -= fac * rhs[col]
    for r in range(3, -1, -1):
        s = rhs[r]
        for c in range(r + 1, 4):
            s -= M[r, c] * x[c]
        x[r] = s / M[r, r]
    return True


@nb.njit(cache=True)
def _eval_f4_inplace(
    eta: float,
    U: float,
    H: float,
    J: float,
    K: float,
    c_inert: float,
    c_visc: float,
    out: np.ndarray,
) -> None:
    """Evaluate 4-component similarity RHS into pre-allocated out[4]."""
    JH = J / H
    dU = (0.5 * eta - U) * JH - U / eta
    out[0] = dU
    out[1] = J
    out[2] = K
    out[3] = (
        -K / eta
        + J / (eta * eta)
        + c_inert * (-0.5 * U + (U - 0.5 * eta) * dU)
        - c_visc * (
            (0.5 + 0.5 * U / eta - (0.5 * eta - U) * JH) * JH
            + (0.5 * eta - U) * (K / H)
        )
    )


@nb.njit(cache=True)
def _sdirk_stage_inplace(
    eta_stg: float,
    y_base: np.ndarray,
    a_step: float,
    c_inert: float,
    c_visc: float,
    Y: np.ndarray,
    fY: np.ndarray,
    fp: np.ndarray,
    G: np.ndarray,
    delta: np.ndarray,
    Jmat: np.ndarray,
) -> bool:
    """Solve Y = y_base + a_step * f(eta_stg, Y) without heap allocations."""
    for k in range(4):
        Y[k] = y_base[k]
    _eval_f4_inplace(eta_stg, Y[0], Y[1], Y[2], Y[3], c_inert, c_visc, fY)
    if Y[1] + a_step * fY[1] > 1e-6:
        for k in range(4):
            Y[k] = y_base[k] + a_step * fY[k]

    for _ in range(8):
        if Y[1] <= 1e-12 or math.isnan(Y[1]):
            return False
        _eval_f4_inplace(eta_stg, Y[0], Y[1], Y[2], Y[3], c_inert, c_visc, fY)
        for k in range(4):
            G[k] = Y[k] - y_base[k] - a_step * fY[k]
        res_norm = (
            abs(G[0])
            + abs(G[1]) / max(1.0, abs(Y[1]))
            + abs(G[2]) / max(1.0, abs(Y[2]))
            + abs(G[3]) / max(1.0, abs(Y[3]))
        )
        if res_norm < 1e-11:
            return True

        for col in range(4):
            eps = 1e-7 * max(1.0, abs(Y[col]))
            orig = Y[col]
            Y[col] = orig + eps
            _eval_f4_inplace(eta_stg, Y[0], Y[1], Y[2], Y[3], c_inert, c_visc, fp)
            Y[col] = orig
            for row in range(4):
                Jmat[row, col] = (1.0 if row == col else 0.0) - a_step * (fp[row] - fY[row]) / eps

        for k in range(4):
            G[k] = -G[k]
        if not _solve_4x4_inplace(Jmat, G, delta):
            return False
        alpha_d = 1.0
        while Y[1] + alpha_d * delta[1] <= 1e-12 and alpha_d > 1e-4:
            alpha_d *= 0.5
        for k in range(4):
            Y[k] += alpha_d * delta[k]
        if Y[1] <= 1e-12 or math.isnan(Y[1]):
            return False

    return True


@nb.njit(cache=True)
def _solve_ode_sdirk2_stretched(
    q: float,
    eta_f: float,
    Ma: float,
    Re: float,
    L: float,
    n_steps: int,
    delta_0: float,
) -> tuple[float, float, int]:
    """L-stable 2nd-order SDIRK2 integrator on a geometrically stretched grid."""
    log_d0 = math.log(delta_0)
    visc_pref = (eta_f * eta_f * Ma) / Re
    sq8M = math.sqrt(8.0 * Ma)

    y = np.empty(4)
    y[0] = 0.5
    y[1] = q * delta_0 * delta_0 + sq8M * delta_0 - visc_pref * delta_0 * delta_0 * log_d0
    y[2] = 2.0 * q * delta_0 + sq8M - 2.0 * visc_pref * delta_0 * log_d0 - visc_pref * delta_0
    y[3] = 2.0 * q - 2.0 * visc_pref * log_d0 - 3.0 * visc_pref
    Ims = 0.0

    if y[1] <= 0.0:
        return 0.0, 0.0, 1

    # Pre-allocate work buffers once
    Y1 = np.empty(4)
    Y2 = np.empty(4)
    y_base2 = np.empty(4)
    fY1 = np.empty(4)
    f_tmp = np.empty(4)
    fp_tmp = np.empty(4)
    G_tmp = np.empty(4)
    d_tmp = np.empty(4)
    Jmat = np.empty((4, 4))

    c_inert = 2.0 * (eta_f ** 4) * Ma
    c_visc = 8.0 * visc_pref
    gamma = 1.0 - 1.0 / math.sqrt(2.0)

    s_start = log_d0
    s_end = math.log(L)
    ds = (s_end - s_start) / n_steps

    first_max_passed = False
    H_prev = y[1]

    for i in range(n_steps):
        s0 = s_start + i * ds
        delta = math.exp(s0)
        eta0 = 1.0 + delta
        delta_end = math.exp(s0 + ds)
        eta_end = 1.0 + delta_end
        h_step = delta_end - delta
        a_step = gamma * h_step
        eta_stg1 = eta0 + a_step

        if not _sdirk_stage_inplace(
            eta_stg1, y, a_step, c_inert, c_visc, Y1, f_tmp, fp_tmp, G_tmp, d_tmp, Jmat
        ) or Y1[1] <= 0.0:
            return Ims, 0.0, 1

        _eval_f4_inplace(eta_stg1, Y1[0], Y1[1], Y1[2], Y1[3], c_inert, c_visc, fY1)
        for k in range(4):
            y_base2[k] = y[k] + (1.0 - gamma) * h_step * fY1[k]
        if not _sdirk_stage_inplace(
            eta_end, y_base2, a_step, c_inert, c_visc, Y2, f_tmp, fp_tmp, G_tmp, d_tmp, Jmat
        ) or Y2[1] <= 0.0:
            return Ims, 0.0, 1

        Ims += 0.5 * h_step * ((y[1] - 1.0) * eta0 + (Y2[1] - 1.0) * eta_end)
        for k in range(4):
            y[k] = Y2[k]

        if math.isnan(y[1]) or math.isnan(y[3]) or y[1] <= 0.0:
            return Ims, 0.0, 1
        if y[1] > 1e6:
            return Ims, 1e6, 1

        if not first_max_passed:
            if y[1] < H_prev:
                first_max_passed = True
        else:
            if y[1] < 0.2:
                return Ims, 0.0, 1
        H_prev = y[1]

    return Ims, y[1], 0


@nb.njit(cache=True)
def _solve_ode_sdirk2_profile(
    q: float,
    eta_f: float,
    Ma: float,
    Re: float,
    L: float,
    n_steps: int,
    delta_0: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return full radial profile (eta, U, H, J, K) from stretched SDIRK2."""
    log_d0 = math.log(delta_0)
    visc_pref = (eta_f * eta_f * Ma) / Re
    sq8M = math.sqrt(8.0 * Ma)

    eta_arr = np.empty(n_steps + 1)
    U_arr = np.empty(n_steps + 1)
    H_arr = np.empty(n_steps + 1)
    J_arr = np.empty(n_steps + 1)
    K_arr = np.empty(n_steps + 1)

    y = np.empty(4)
    y[0] = 0.5
    y[1] = q * delta_0 * delta_0 + sq8M * delta_0 - visc_pref * delta_0 * delta_0 * log_d0
    y[2] = 2.0 * q * delta_0 + sq8M - 2.0 * visc_pref * delta_0 * log_d0 - visc_pref * delta_0
    y[3] = 2.0 * q - 2.0 * visc_pref * log_d0 - 3.0 * visc_pref

    eta_arr[0] = 1.0 + delta_0
    U_arr[0] = y[0]
    H_arr[0] = y[1]
    J_arr[0] = y[2]
    K_arr[0] = y[3]

    Y1 = np.empty(4)
    Y2 = np.empty(4)
    y_base2 = np.empty(4)
    fY1 = np.empty(4)
    f_tmp = np.empty(4)
    fp_tmp = np.empty(4)
    G_tmp = np.empty(4)
    d_tmp = np.empty(4)
    Jmat = np.empty((4, 4))

    c_inert = 2.0 * (eta_f ** 4) * Ma
    c_visc = 8.0 * visc_pref
    gamma = 1.0 - 1.0 / math.sqrt(2.0)

    s_start = log_d0
    s_end = math.log(L)
    ds = (s_end - s_start) / n_steps

    for i in range(n_steps):
        s0 = s_start + i * ds
        delta = math.exp(s0)
        eta0 = 1.0 + delta
        delta_end = math.exp(s0 + ds)
        eta_end = 1.0 + delta_end
        h_step = delta_end - delta
        a_step = gamma * h_step
        eta_stg1 = eta0 + a_step

        _sdirk_stage_inplace(
            eta_stg1, y, a_step, c_inert, c_visc, Y1, f_tmp, fp_tmp, G_tmp, d_tmp, Jmat
        )
        _eval_f4_inplace(eta_stg1, Y1[0], Y1[1], Y1[2], Y1[3], c_inert, c_visc, fY1)
        for k in range(4):
            y_base2[k] = y[k] + (1.0 - gamma) * h_step * fY1[k]
        _sdirk_stage_inplace(
            eta_end, y_base2, a_step, c_inert, c_visc, Y2, f_tmp, fp_tmp, G_tmp, d_tmp, Jmat
        )
        for k in range(4):
            y[k] = Y2[k]

        eta_arr[i + 1] = eta_end
        U_arr[i + 1] = y[0]
        H_arr[i + 1] = y[1]
        J_arr[i + 1] = y[2]
        K_arr[i + 1] = y[3]

    return eta_arr, U_arr, H_arr, J_arr, K_arr


# ---------------------------------------------------------------------------
# Shooting Solver
# ---------------------------------------------------------------------------

def _eval_ode(
    q: float,
    eta_f: float,
    Ma: float,
    Re: float,
    L: float,
    delta_0: float,
    method: str,
    n_steps: int,
) -> tuple[float, float, int]:
    if method == "eshima_euler":
        return _solve_ode_eshima_euler(q, eta_f, Ma, Re, L, n_steps, delta_0)
    elif method == "sdirk2_stretched":
        return _solve_ode_sdirk2_stretched(q, eta_f, Ma, Re, L, n_steps, delta_0)
    else:
        raise ValueError(f"Unknown similarity ODE method: {method}")


def find_q_for_etaf(
    eta_f: float,
    Ma: float,
    Re: float,
    L: float = 100.0,
    delta_0: float = 1e-4,
    method: str = "sdirk2_stretched",
    n_steps: int = 2500,
    n_bisect: int = 55,
) -> tuple[float, float, float]:
    """Find shooting parameter q such that H(1 + L) = 1 for given eta_f.

    Returns (q_found, Ims_end, H_end).
    """
    q_right = 0.0
    _, H_right, _ = _eval_ode(q_right, eta_f, Ma, Re, L, delta_0, method, n_steps)
    # Ensure H_right >= 1 (if not, push q_right positive)
    step_up = 1.0
    while H_right < 1.0:
        q_right += step_up
        step_up *= 2.0
        _, H_right, _ = _eval_ode(q_right, eta_f, Ma, Re, L, delta_0, method, n_steps)
        if q_right > 1e6:
            raise RuntimeError(f"Failed to bracket upper q for Ma={Ma}, Re={Re}, eta_f={eta_f}")

    q_left = -max(100.0 * Ma, 50.0)
    _, H_left, _ = _eval_ode(q_left, eta_f, Ma, Re, L, delta_0, method, n_steps)
    while H_left >= 1.0:
        q_left *= 2.0
        _, H_left, _ = _eval_ode(q_left, eta_f, Ma, Re, L, delta_0, method, n_steps)
        if abs(q_left) > 1e9:
            raise RuntimeError(f"Failed to bracket lower q for Ma={Ma}, Re={Re}, eta_f={eta_f}")

    # Bisection first until bracket is tight (handles step discontinuity at H < 0.2 cutoff)
    q_mid = 0.5 * (q_left + q_right)
    Ims_mid, H_mid = 0.0, H_left
    for _ in range(n_bisect):
        q_mid = 0.5 * (q_left + q_right)
        Ims_mid, H_mid, _ = _eval_ode(q_mid, eta_f, Ma, Re, L, delta_0, method, n_steps)
        if H_mid > 1.0:
            q_right = q_mid
        else:
            q_left = q_mid
        if abs(q_right - q_left) <= 1e-14 * max(1.0, abs(q_mid)):
            break

    # Evaluate slightly on the >1 side or midpoint for clean Ims
    Ims_end, H_end, _ = _eval_ode(q_right, eta_f, Ma, Re, L, delta_0, method, n_steps)
    return q_right, Ims_end, H_end


def eta_f_insoluble(
    Ma: float,
    Re: float,
    L: float = 100.0,
    delta_0: float = 1e-4,
    method: Literal["sdirk2_stretched", "eshima_euler"] = "sdirk2_stretched",
    n_steps: int | None = None,
    n_bisect_etaf: int = 32,
    n_bisect_q: int = 52,
    return_profile: bool = False,
) -> dict:
    """Solve Eshima's similarity BVP for insoluble surfactant (M, Re).

    Parameters
    ----------
    Ma, Re : float
        Marangoni and Reynolds numbers.
    L : float
        Far-field cutoff (eta_max = 1 + L), default 100.0 matching Eshima.
    delta_0 : float
        Inner matching offset at eta = 1 + delta_0, default 1e-4 matching Eshima.
    method : {'sdirk2_stretched', 'eshima_euler'}
        'sdirk2_stretched' (default, L-stable 2nd-order implicit on stretched grid) or
        'eshima_euler' (exact replica of MATLAB script with n_steps=1_000_000).
    """
    if n_steps is None:
        n_steps = 2500 if method == "sdirk2_stretched" else 1_000_000

    # Bracket eta_f in (0, 2): note upper theoretical limit is 2.0
    eta_left = 0.35
    eta_right = 1.999

    q_l, Ims_l, _ = find_q_for_etaf(eta_left, Ma, Re, L, delta_0, method, n_steps, n_bisect_q)
    while Ims_l < 0.5:
        eta_left *= 0.5
        q_l, Ims_l, _ = find_q_for_etaf(eta_left, Ma, Re, L, delta_0, method, n_steps, n_bisect_q)
        if eta_left < 1e-4:
            raise RuntimeError(f"Could not bracket lower eta_f for Ma={Ma}, Re={Re}")

    q_r, Ims_r, _ = find_q_for_etaf(eta_right, Ma, Re, L, delta_0, method, n_steps, n_bisect_q)
    while Ims_r > 0.5:
        eta_right = 0.5 * (eta_right + 2.0)
        q_r, Ims_r, _ = find_q_for_etaf(eta_right, Ma, Re, L, delta_0, method, n_steps, n_bisect_q)
        if 2.0 - eta_right < 1e-9:
            break

    # Outer bisection for Ims(eta_f) = 0.5
    q_sol = q_l
    Ims_sol = Ims_l
    H_sol = 1.0
    for _ in range(n_bisect_etaf):
        eta_mid = 0.5 * (eta_left + eta_right)
        q_mid, Ims_mid, H_mid = find_q_for_etaf(
            eta_mid, Ma, Re, L, delta_0, method, n_steps, n_bisect_q
        )
        if Ims_mid > 0.5:
            eta_left = eta_mid
            q_l, Ims_l = q_mid, Ims_mid
        else:
            eta_right = eta_mid
            q_r, Ims_r = q_mid, Ims_mid
        q_sol = q_mid
        Ims_sol = Ims_mid
        H_sol = H_mid
        if abs(eta_right - eta_left) < 1e-9:
            break

    eta_f_sol = 0.5 * (eta_left + eta_right)
    q_sol, Ims_sol, H_sol = find_q_for_etaf(
        eta_f_sol, Ma, Re, L, delta_0, method, n_steps, n_bisect_q
    )

    out = {
        "eta_f_insol": float(eta_f_sol),
        "q": float(q_sol),
        "Ims_end": float(Ims_sol),
        "H_end": float(H_sol),
        "Ma": float(Ma),
        "Re": float(Re),
    }

    if return_profile:
        eta_arr, U_arr, H_arr, J_arr, K_arr = _solve_ode_sdirk2_profile(
            q_sol, eta_f_sol, Ma, Re, L, max(n_steps, 2500), delta_0
        )
        out["profile"] = {
            "eta": eta_arr,
            "U": U_arr,
            "H": H_arr,
            "J": J_arr,
            "K": K_arr,
        }

    return out


# ---------------------------------------------------------------------------
# Linear & Nonlinear Soluble Rescaling Predictions
# ---------------------------------------------------------------------------

def eta_f_soluble_linear(
    M: float,
    Re: float,
    Lambda_d: float,
    convention: Literal["prl", "arxiv"] = "prl",
    **solver_kwargs,
) -> dict:
    """Compute exact linear soluble similarity prefactor eta_f(M, Re, Lambda_d).

    Parameters
    ----------
    M, Re : float
        In 'prl' convention: (M_0, Re_0) defined with static deficit Delta Sigma_0.
        In 'arxiv' convention: (M_c, Re_c) defined with Delta Sigma_c = Delta Sigma_0/(1+2*Lambda_d).
    Lambda_d : float
        Dimensionless depletion length k_a / (k_d * h_i). Pass math.inf for insoluble.
    convention : {'prl', 'arxiv'}
        'prl' (default): alpha = 1 / (2 * Lambda_d), valid when initial bulk surfactant
            drives spreading relative to Delta Sigma_0 (PRL 2026 Fig. 3).
        'arxiv': alpha = (2 * Lambda_d + 1) / (2 * Lambda_d), valid for arXiv:2609.10337
            Eq. (4.10) with equilibrium initial condition Gamma_i = c_i.
    """
    if math.isinf(Lambda_d):
        if convention == "prl":
            raise ValueError("PRL convention requires finite Lambda_d (Delta Sigma_0 -> 0/inf).")
        res = eta_f_insoluble(M, Re, **solver_kwargs)
        return {
            "eta_f": res["eta_f_insol"],
            "eta_f_insol_eff": res["eta_f_insol"],
            "q": res["q"],
            "alpha": 1.0,
            "M_eff": float(M),
            "Re_eff": float(Re),
            "Lambda_d": math.inf,
            "convention": convention,
        }

    if Lambda_d <= 0.0:
        raise ValueError(f"Lambda_d must be positive, got {Lambda_d}")

    if convention == "prl":
        alpha = 1.0 / (2.0 * Lambda_d)
    elif convention == "arxiv":
        alpha = (2.0 * Lambda_d + 1.0) / (2.0 * Lambda_d)
    else:
        raise ValueError(f"Unknown convention: {convention}")

    M_eff = alpha * M
    Re_eff = math.sqrt(alpha) * Re
    res = eta_f_insoluble(M_eff, Re_eff, **solver_kwargs)
    eta_f = (alpha ** 0.25) * res["eta_f_insol"]

    return {
        "eta_f": float(eta_f),
        "eta_f_insol_eff": float(res["eta_f_insol"]),
        "q": float(res["q"]),
        "alpha": float(alpha),
        "M_eff": float(M_eff),
        "Re_eff": float(Re_eff),
        "Lambda_d": float(Lambda_d),
        "convention": convention,
    }


def eta_f_nonlinear_rescaling(
    M0: float,
    Re0: float,
    Lambda_d: float,
    La: float,
    A_F: float = 0.0,
    La_cmc: float = math.inf,
    ic_mode: Literal["bulk_only", "equilibrium"] = "bulk_only",
    **solver_kwargs,
) -> dict:
    """Predict late-time front prefactor eta_{f,infty}^{NL} via thermodynamic rescaling.

    Uses the exact thermodynamic amplification factor:
        R(La, A_F) = La / Pi_reduced(theta_0)
    where theta_0 satisfies min(La, La_cmc) = theta_0/(1 - theta_0) * exp(-A_F * theta_0)
    and Pi_reduced(theta_0) = -ln(1 - theta_0) - 0.5 * A_F * theta_0^2.

    At late times (h -> 0, theta -> 0), all bulk & micellar surfactant dilutes into the
    Henry linear regime where Pi ~ n R T Gamma. Thus the effective driving scales by:
        alpha_NL = R(La, A_F) / (2 * Lambda_d)                   [ic_mode='bulk_only']
        alpha_NL = R(La, A_F) * (1/(2*Lambda_d) + theta_0/La)    [ic_mode='equilibrium']
    and
        eta_{f,infty}^{NL} = alpha_NL^{1/4} * eta_f^{insol}(alpha_NL * M0, alpha_NL^{1/2} * Re0).
    """
    if Lambda_d <= 0.0:
        raise ValueError(f"Lambda_d must be > 0, got {Lambda_d}")

    q0 = q_from_La(La, A_F=A_F, La_cmc=La_cmc)
    theta0 = float(theta_from_q(q0))
    R_val = R_thermodynamic(La, A_F=A_F, La_cmc=La_cmc)

    if ic_mode == "bulk_only":
        alpha_nl = R_val / (2.0 * Lambda_d)
    elif ic_mode == "equilibrium":
        surf_to_bulk = (theta0 / La) if La > 0.0 else 1.0
        alpha_nl = R_val * (1.0 / (2.0 * Lambda_d) + surf_to_bulk)
    else:
        raise ValueError(f"Unknown ic_mode: {ic_mode}")

    M_eff = alpha_nl * M0
    Re_eff = math.sqrt(alpha_nl) * Re0
    res = eta_f_insoluble(M_eff, Re_eff, **solver_kwargs)
    eta_f_nl = (alpha_nl ** 0.25) * res["eta_f_insol"]
    eta_f_asymptote = (2.0 ** 0.75) * (R_val ** 0.25) * (Lambda_d ** -0.25)

    return {
        "eta_f_nl": float(eta_f_nl),
        "eta_f_asymptote": float(eta_f_asymptote),
        "eta_f_insol_eff": float(res["eta_f_insol"]),
        "R": float(R_val),
        "theta_0": float(theta0),
        "q_0": float(q0),
        "alpha_nl": float(alpha_nl),
        "M_eff": float(M_eff),
        "Re_eff": float(Re_eff),
        "Lambda_d": float(Lambda_d),
        "La": float(La),
        "A_F": float(A_F),
        "La_cmc": float(La_cmc),
        "ic_mode": ic_mode,
    }
