"""Independent Closed-Form Fourier Spectral Reference Solver on s in [-1/2, +1/2].

Completely standalone FP64 implementation retaining both:
- Symmetric cosine eigenmodes: cos(2*n*pi*s), lambda_n = (2*n*pi)^2 = 4*n^2*pi^2
- Antisymmetric sine eigenmodes: sin((2*m-1)*pi*s), mu_m = ((2*m-1)*pi)^2
- Mean mode: 1, lambda_0 = 0

Provides:
1. Closed-form Duhamel spectral integration for unforced decay and prescribed
   two-sided fluxes q_+(tau), q_-(tau) (analytical closed form for constant &
   polynomial fluxes; adaptive Gauss-Kronrod quadrature for arbitrary callables).
2. Coupled nonlinear Frumkin-Langmuir two-sided Robin integration via
   scipy.integrate.solve_ivp(..., method='Radau') with exact analytical Jacobian
   and optional analytical quasi-steady boundary-tail acceleration.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Sequence

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.integrate import quad, solve_ivp


ScalarOrCallable = float | Callable[[float], float]
InitConcSpec = float | np.ndarray | Callable[[np.ndarray], np.ndarray]


@dataclass
class FourierResult:
    """Container for Fourier spectral reference solver outputs."""

    t: np.ndarray
    tau: np.ndarray
    h: np.ndarray
    s: np.ndarray
    c: np.ndarray
    c_bar: np.ndarray
    c_mid: np.ndarray
    c_plus: np.ndarray
    c_minus: np.ndarray
    theta_plus: np.ndarray
    theta_minus: np.ndarray
    q_plus: np.ndarray
    q_minus: np.ndarray
    a_modes: np.ndarray
    b_modes: np.ndarray
    mass_total: np.ndarray
    mass_rel_err: float
    min_c: float
    nfev: int
    njev: int
    success: bool
    message: str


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


def project_initial_condition(
    c0: float | Callable[[np.ndarray], np.ndarray],
    N_c: int,
    N_odd: int,
    n_quad: int | None = None,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Project c0(s) onto {1, cos(2*n*pi*s), sin((2*m-1)*pi*s)} on [-1/2, +1/2]."""
    if np.ndim(c0) == 0 and not callable(c0):
        return (
            float(c0),
            np.zeros(N_c, dtype=np.float64),
            np.zeros(N_odd, dtype=np.float64),
        )
    if not callable(c0):
        raise TypeError("c0 must be a scalar float or a vectorized callable c0(s)")

    nq = max(256, 4 * max(N_c, N_odd, 1)) if n_quad is None else int(n_quad)
    xg, wg = leggauss(nq)
    sg = 0.5 * xg
    w_s = 0.5 * wg
    f_vals = np.asarray(c0(sg), dtype=np.float64)

    cbar0 = float(np.dot(w_s, f_vals))
    n = np.arange(1, N_c + 1, dtype=np.float64)
    m = np.arange(1, N_odd + 1, dtype=np.float64)
    a0 = 2.0 * (np.cos(2.0 * np.pi * n[:, None] * sg[None, :]) @ (w_s * f_vals)) if N_c > 0 else np.zeros(0)
    b0 = 2.0 * (np.sin((2.0 * m[:, None] - 1.0) * np.pi * sg[None, :]) @ (w_s * f_vals)) if N_odd > 0 else np.zeros(0)
    return cbar0, a0, b0


def evaluate_modes(
    s: np.ndarray,
    c_bar: np.ndarray,
    a_modes: np.ndarray,
    b_modes: np.ndarray,
) -> np.ndarray:
    """Reconstruct c(s, t) from modal arrays shape (nt,), (N_c, nt), (N_odd, nt)."""
    s_arr = np.asarray(s, dtype=np.float64)
    nt = c_bar.size
    out = np.broadcast_to(c_bar[None, :], (s_arr.size, nt)).copy()
    N_c = a_modes.shape[0]
    N_odd = b_modes.shape[0]
    if N_c > 0:
        n = np.arange(1, N_c + 1, dtype=np.float64)
        cos_mat = np.cos(2.0 * np.pi * s_arr[:, None] * n[None, :])
        out += cos_mat @ a_modes
    if N_odd > 0:
        m = np.arange(1, N_odd + 1, dtype=np.float64)
        sin_mat = np.sin((2.0 * m[None, :] - 1.0) * np.pi * s_arr[:, None])
        out += sin_mat @ b_modes
    return out


def _duhamel_poly_integral(lam: np.ndarray, tau: float, coeffs: Sequence[float]) -> np.ndarray:
    """Compute int_0^tau exp(-lam*(tau - u)) * sum_k coeffs[k]*u^k du exactly."""
    if tau == 0.0:
        return np.zeros_like(lam)
    deg = len(coeffs) - 1
    lt = lam * tau
    # Exact I_0 = (1 - exp(-lt)) / lam with Taylor series for tiny lt
    I_prev = np.where(lt < 1e-7, tau * (1.0 - 0.5 * lt + lt * lt / 6.0 - lt**3 / 24.0), -np.expm1(-lt) / lam)
    res = coeffs[0] * I_prev
    for k in range(1, deg + 1):
        # I_k = (tau^k - k * I_{k-1}) / lam, with stable Taylor fallback for small lt
        I_k_direct = (tau**k - k * I_prev) / lam
        # Taylor: tau^(k+1) * sum_{j=0}^4 (-lt)^j * k! / (k+1+j)!
        denom = float(k + 1)
        t_series = (
            1.0 / denom
            - lt / ((k + 1) * (k + 2))
            + (lt * lt) / ((k + 1) * (k + 2) * (k + 3))
            - (lt**3) / ((k + 1) * (k + 2) * (k + 3) * (k + 4))
        ) * (tau ** (k + 1))
        I_k = np.where(lt < 1e-4, t_series, I_k_direct)
        res = res + coeffs[k] * I_k
        I_prev = I_k
    return res


def solve_duhamel_prescribed(
    tau_eval: np.ndarray,
    c0: float | Callable[[np.ndarray], np.ndarray] = 1.0,
    q_plus: ScalarOrCallable = 0.0,
    q_minus: ScalarOrCallable = 0.0,
    *,
    N_c: int = 512,
    N_odd: int = 512,
    s_eval: np.ndarray | None = None,
    poly_coeffs_plus: Sequence[float] | None = None,
    poly_coeffs_minus: Sequence[float] | None = None,
) -> FourierResult:
    """Exact closed-form Duhamel Fourier spectral solution in tau-domain.

    Sign convention: dc/ds|_{+1/2} = -q_+, dc/ds|_{-1/2} = +q_-.
    If poly_coeffs_plus / poly_coeffs_minus are given (q(tau) = sum_k c_k tau^k),
    or if q_plus / q_minus are constant floats, all Duhamel integrals are
    evaluated analytically without numerical quadrature.
    """
    tau_arr = np.atleast_1d(np.asarray(tau_eval, dtype=np.float64))
    nt = tau_arr.size
    if s_eval is None:
        s_grid = np.linspace(-0.5, 0.5, 65, dtype=np.float64)
    else:
        s_grid = np.asarray(s_eval, dtype=np.float64)

    cbar0, a0, b0 = project_initial_condition(c0, N_c, N_odd)
    n = np.arange(1, N_c + 1, dtype=np.float64)
    m = np.arange(1, N_odd + 1, dtype=np.float64)
    lam_c = (2.0 * n * np.pi) ** 2
    lam_s = ((2.0 * m - 1.0) * np.pi) ** 2
    sgn_c = (-1.0) ** n
    sgn_s = (-1.0) ** (m - 1.0)

    if poly_coeffs_plus is None and not callable(q_plus):
        poly_coeffs_plus = [float(q_plus)]
    if poly_coeffs_minus is None and not callable(q_minus):
        poly_coeffs_minus = [float(q_minus)]

    c_bar = np.empty(nt, dtype=np.float64)
    a_modes = np.empty((N_c, nt), dtype=np.float64)
    b_modes = np.empty((N_odd, nt), dtype=np.float64)
    qp_out = np.empty(nt, dtype=np.float64)
    qm_out = np.empty(nt, dtype=np.float64)
    flux_int = np.empty(nt, dtype=np.float64)

    use_poly = (poly_coeffs_plus is not None) and (poly_coeffs_minus is not None)
    if use_poly:
        deg = max(len(poly_coeffs_plus), len(poly_coeffs_minus))
        cp_pad = np.zeros(deg, dtype=np.float64)
        cm_pad = np.zeros(deg, dtype=np.float64)
        cp_pad[: len(poly_coeffs_plus)] = poly_coeffs_plus
        cm_pad[: len(poly_coeffs_minus)] = poly_coeffs_minus
        c_sum = cp_pad + cm_pad
        c_dif = cp_pad - cm_pad

        for j, tau in enumerate(tau_arr):
            t_pows = np.array([tau**k for k in range(deg)], dtype=np.float64)
            qp_out[j] = float(np.dot(cp_pad, t_pows))
            qm_out[j] = float(np.dot(cm_pad, t_pows))
            f_int = float(sum(c_sum[k] * (tau ** (k + 1)) / (k + 1) for k in range(deg)))
            flux_int[j] = f_int
            c_bar[j] = cbar0 - f_int
            if N_c > 0:
                a_modes[:, j] = a0 * np.exp(-lam_c * tau) - 2.0 * sgn_c * _duhamel_poly_integral(lam_c, tau, c_sum)
            if N_odd > 0:
                b_modes[:, j] = b0 * np.exp(-lam_s * tau) - 2.0 * sgn_s * _duhamel_poly_integral(lam_s, tau, c_dif)
    else:
        qp_fn = _as_callable(q_plus)
        qm_fn = _as_callable(q_minus)
        for j, tau in enumerate(tau_arr):
            qp_out[j] = qp_fn(float(tau))
            qm_out[j] = qm_fn(float(tau))
            if tau == 0.0:
                flux_int[j] = 0.0
                c_bar[j] = cbar0
                if N_c > 0:
                    a_modes[:, j] = a0
                if N_odd > 0:
                    b_modes[:, j] = b0
                continue
            f_int, _ = quad(lambda u: qp_fn(u) + qm_fn(u), 0.0, float(tau), epsabs=1e-13, epsrel=1e-11, limit=200)
            flux_int[j] = f_int
            c_bar[j] = cbar0 - f_int
            # High-order Gauss-Legendre on [0, tau] for vector modal integrals
            nq = 256
            xg, wg = leggauss(nq)
            ug = 0.5 * tau * (xg + 1.0)
            w_u = 0.5 * tau * wg
            qsum_g = np.array([qp_fn(float(u)) + qm_fn(float(u)) for u in ug], dtype=np.float64)
            qdif_g = np.array([qp_fn(float(u)) - qm_fn(float(u)) for u in ug], dtype=np.float64)
            if N_c > 0:
                K_c = np.exp(-lam_c[:, None] * (tau - ug[None, :]))
                a_modes[:, j] = a0 * np.exp(-lam_c * tau) - 2.0 * sgn_c * (K_c @ (w_u * qsum_g))
            if N_odd > 0:
                K_s = np.exp(-lam_s[:, None] * (tau - ug[None, :]))
                b_modes[:, j] = b0 * np.exp(-lam_s * tau) - 2.0 * sgn_s * (K_s @ (w_u * qdif_g))

    c_mat = evaluate_modes(s_grid, c_bar, a_modes, b_modes)
    c_mid = evaluate_modes(np.array([0.0]), c_bar, a_modes, b_modes)[0, :]
    c_plus = evaluate_modes(np.array([0.5]), c_bar, a_modes, b_modes)[0, :]
    c_minus = evaluate_modes(np.array([-0.5]), c_bar, a_modes, b_modes)[0, :]
    mass_total = c_bar + flux_int
    m0 = abs(float(mass_total[0])) if abs(float(mass_total[0])) > 1e-30 else 1.0
    mass_rel_err = float(np.max(np.abs(mass_total - mass_total[0])) / m0)

    return FourierResult(
        t=tau_arr.copy(),
        tau=tau_arr.copy(),
        h=np.ones_like(tau_arr),
        s=s_grid,
        c=c_mat,
        c_bar=c_bar,
        c_mid=c_mid,
        c_plus=c_plus,
        c_minus=c_minus,
        theta_plus=np.zeros_like(tau_arr),
        theta_minus=np.zeros_like(tau_arr),
        q_plus=qp_out,
        q_minus=qm_out,
        a_modes=a_modes,
        b_modes=b_modes,
        mass_total=mass_total,
        mass_rel_err=mass_rel_err,
        min_c=float(np.min(c_mat)),
        nfev=0,
        njev=0,
        success=True,
        message="Closed-form Duhamel evaluation succeeded.",
    )


def _wall_params(params: Any, side: str) -> tuple[float, float, float, float]:
    if hasattr(params, "wall_params"):
        return params.wall_params(side)
    if side == "plus":
        return (
            float(getattr(params, "alpha_plus", 1.0) * params.Bi),
            float(params.La),
            float(getattr(params, "A_a", 0.0)),
            float(getattr(params, "A_d", 0.0)),
        )
    bi_m = getattr(params, "Bi_minus", None)
    la_m = getattr(params, "La_minus", None)
    aa_m = getattr(params, "A_a_minus", None)
    ad_m = getattr(params, "A_d_minus", None)
    return (
        float(getattr(params, "alpha_minus", 1.0) * (params.Bi if bi_m is None else bi_m)),
        float(params.La if la_m is None else la_m),
        float(getattr(params, "A_a", 0.0) if aa_m is None else aa_m),
        float(getattr(params, "A_d", 0.0) if ad_m is None else ad_m),
    )


def _frumkin_flux_and_derivs(
    c_s: float,
    theta: float,
    Bi_eff: float,
    La_eff: float,
    A_a: float,
    A_d: float,
    c_cmc: float,
) -> tuple[float, float, float]:
    if Bi_eff == 0.0:
        return 0.0, 0.0, 0.0
    below = c_s <= c_cmc
    c_mon = c_s if below else c_cmc
    exp_a = np.exp(-A_a * theta)
    exp_d = np.exp(-A_d * theta)
    J = Bi_eff * (La_eff * c_mon * (1.0 - theta) * exp_a - theta * exp_d)
    dJ_dc = Bi_eff * La_eff * (1.0 - theta) * exp_a if below else 0.0
    dJ_dth = Bi_eff * (
        La_eff * c_mon * exp_a * (-1.0 - A_a * (1.0 - theta))
        - exp_d * (1.0 - A_d * theta)
    )
    return float(J), float(dJ_dc), float(dJ_dth)


def solve_fourier_robin(
    t_span: tuple[float, float],
    params: Any,
    c0: float | Callable[[np.ndarray], np.ndarray] = 1.0,
    theta_plus0: float = 0.0,
    theta_minus0: float = 0.0,
    *,
    h: ScalarOrCallable = 1.0,
    dh_dt: ScalarOrCallable | None = None,
    N_c: int = 128,
    N_odd: int = 128,
    s_eval: np.ndarray | None = None,
    t_eval: np.ndarray | None = None,
    rtol: float = 1e-10,
    atol: float = 1e-12,
    tail_correction: bool = True,
) -> FourierResult:
    """Coupled two-sided nonlinear Frumkin-Langmuir Robin Fourier spectral solver.

    Integrates modal amplitudes (c_bar, a_n, b_m), coverages (theta_+, theta_-),
    and warped clock tau_perp via Radau with exact analytical Jacobian.
    """
    h_fn = _as_callable(h)
    dh_fn = _make_dh_dt(h, dh_dt)
    pe = float(params.Pe_perp)
    cap_C = float(params.C)
    c_cmc = float(getattr(params, "c_cmc_ratio", np.inf))
    dilute_flag = 1.0 if getattr(params, "stretching_dilution", True) else 0.0

    bi_p, la_p, aa_p, ad_p = _wall_params(params, "plus")
    bi_m, la_m, aa_m, ad_m = _wall_params(params, "minus")

    cbar0, a0, b0 = project_initial_condition(c0, N_c, N_odd)
    n = np.arange(1, N_c + 1, dtype=np.float64)
    m = np.arange(1, N_odd + 1, dtype=np.float64)
    lam_c = (2.0 * n * np.pi) ** 2
    lam_s = ((2.0 * m - 1.0) * np.pi) ** 2
    sgn_c = (-1.0) ** n
    sgn_s = (-1.0) ** (m - 1.0)

    if tail_correction:
        tail_even = (np.pi**2 / 6.0) - (np.sum(1.0 / (n * n)) if N_c > 0 else 0.0)
        tail_odd = (np.pi**2 / 8.0) - (np.sum(1.0 / ((2.0 * m - 1.0) ** 2)) if N_odd > 0 else 0.0)
        k_even = tail_even / (2.0 * np.pi**2)
        k_odd = 2.0 * tail_odd / (np.pi**2)
    else:
        k_even = 0.0
        k_odd = 0.0
    k1 = k_even + k_odd
    k2 = k_even - k_odd

    n_modes = 1 + N_c + N_odd
    dim = n_modes + 3  # [cbar, a_1..N_c, b_1..N_odd, thp, thm, tau]
    idx_thp = n_modes
    idx_thm = n_modes + 1
    idx_tau = n_modes + 2

    w_p = np.zeros(dim, dtype=np.float64)
    w_p[0] = 1.0
    if N_c > 0:
        w_p[1 : 1 + N_c] = sgn_c
    if N_odd > 0:
        w_p[1 + N_c : n_modes] = sgn_s

    w_m = np.zeros(dim, dtype=np.float64)
    w_m[0] = 1.0
    if N_c > 0:
        w_m[1 : 1 + N_c] = sgn_c
    if N_odd > 0:
        w_m[1 + N_c : n_modes] = -sgn_s

    u_sum = np.zeros(dim, dtype=np.float64)
    u_sum[0] = -1.0
    if N_c > 0:
        u_sum[1 : 1 + N_c] = -2.0 * sgn_c
    u_dif = np.zeros(dim, dtype=np.float64)
    if N_odd > 0:
        u_dif[1 + N_c : n_modes] = -2.0 * sgn_s
    u_qp = u_sum + u_dif
    u_qm = u_sum - u_dif

    diag_base = np.zeros(dim, dtype=np.float64)
    if N_c > 0:
        diag_base[1 : 1 + N_c] = -lam_c
    if N_odd > 0:
        diag_base[1 + N_c : n_modes] = -lam_s

    def _resolve_surfaces(y: np.ndarray, hv: float) -> tuple[float, float, float, float, float, float, float, float, np.ndarray]:
        cp_t = float(np.dot(w_p, y))
        cm_t = float(np.dot(w_m, y))
        thp = float(y[idx_thp])
        thm = float(y[idx_thm])
        fac = pe * hv / (2.0 * cap_C)

        if not tail_correction:
            Jp, dJp_dcp, dJp_dthp = _frumkin_flux_and_derivs(cp_t, thp, bi_p, la_p, aa_p, ad_p, c_cmc)
            Jm, dJm_dcm, dJm_dthm = _frumkin_flux_and_derivs(cm_t, thm, bi_m, la_m, aa_m, ad_m, c_cmc)
            return cp_t, cm_t, Jp, Jm, dJp_dcp, dJp_dthp, dJm_dcm, dJm_dthm, np.eye(2, dtype=np.float64)

        below_p = True
        below_m = True
        cp = cp_t
        cm = cm_t
        M_eff = np.eye(2, dtype=np.float64)
        for _ in range(4):
            cp_probe = 0.0 if below_p else c_cmc + 1.0
            cm_probe = 0.0 if below_m else c_cmc + 1.0
            Jp0, ap, _ = _frumkin_flux_and_derivs(cp_probe, thp, bi_p, la_p, aa_p, ad_p, c_cmc)
            Jm0, am, _ = _frumkin_flux_and_derivs(cm_probe, thm, bi_m, la_m, aa_m, ad_m, c_cmc)
            if not below_p:
                ap = 0.0
            if not below_m:
                am = 0.0
            M_eff = np.array(
                [[1.0 + k1 * fac * ap, k2 * fac * am], [k2 * fac * ap, 1.0 + k1 * fac * am]],
                dtype=np.float64,
            )
            r = np.array(
                [cp_t - fac * (k1 * Jp0 + k2 * Jm0), cm_t - fac * (k2 * Jp0 + k1 * Jm0)],
                dtype=np.float64,
            )
            cp, cm = np.linalg.solve(M_eff, r)
            new_bp = cp <= c_cmc
            new_bm = cm <= c_cmc
            if new_bp == below_p and new_bm == below_m:
                break
            below_p, below_m = new_bp, new_bm

        Jp, dJp_dcp, dJp_dthp = _frumkin_flux_and_derivs(float(cp), thp, bi_p, la_p, aa_p, ad_p, c_cmc)
        Jm, dJm_dcm, dJm_dthm = _frumkin_flux_and_derivs(float(cm), thm, bi_m, la_m, aa_m, ad_m, c_cmc)
        return float(cp), float(cm), Jp, Jm, dJp_dcp, dJp_dthp, dJm_dcm, dJm_dthm, M_eff

    def rhs(t: float, y: np.ndarray) -> np.ndarray:
        hv = h_fn(t)
        dhv = dh_fn(t)
        inv_pe_h2 = 1.0 / (pe * hv * hv)
        fac = pe * hv / (2.0 * cap_C)
        _, _, Jp, Jm, _, _, _, _, _ = _resolve_surfaces(y, hv)
        qp = fac * Jp
        qm = fac * Jm
        dy = (diag_base * y + qp * u_qp + qm * u_qm) * inv_pe_h2
        dy[idx_thp] = dilute_flag * (dhv / hv) * y[idx_thp] + Jp
        dy[idx_thm] = dilute_flag * (dhv / hv) * y[idx_thm] + Jm
        dy[idx_tau] = inv_pe_h2
        return dy

    def jac(t: float, y: np.ndarray) -> np.ndarray:
        hv = h_fn(t)
        dhv = dh_fn(t)
        inv_pe_h2 = 1.0 / (pe * hv * hv)
        fac = pe * hv / (2.0 * cap_C)
        bc_pref = 1.0 / (2.0 * cap_C * hv)
        _, _, _, _, dJp_dcp, dJp_dthp, dJm_dcm, dJm_dthm, M_eff = _resolve_surfaces(y, hv)

        # Gradients of [r_+, r_-] w.r.t. y
        R_grad = np.vstack([w_p, w_m])
        if tail_correction:
            R_grad[0, idx_thp] -= k1 * fac * dJp_dthp
            R_grad[0, idx_thm] -= k2 * fac * dJm_dthm
            R_grad[1, idx_thp] -= k2 * fac * dJp_dthp
            R_grad[1, idx_thm] -= k1 * fac * dJm_dthm
        C_grad = np.linalg.solve(M_eff, R_grad)
        grad_cp = C_grad[0, :]
        grad_cm = C_grad[1, :]

        grad_Jp = dJp_dcp * grad_cp
        grad_Jp[idx_thp] += dJp_dthp
        grad_Jm = dJm_dcm * grad_cm
        grad_Jm[idx_thm] += dJm_dthm

        J = np.diag(diag_base * inv_pe_h2)
        J += bc_pref * (np.outer(u_qp, grad_Jp) + np.outer(u_qm, grad_Jm))
        J[idx_thp, :] = grad_Jp
        J[idx_thp, idx_thp] += dilute_flag * (dhv / hv)
        J[idx_thm, :] = grad_Jm
        J[idx_thm, idx_thm] += dilute_flag * (dhv / hv)
        return J

    y0 = np.zeros(dim, dtype=np.float64)
    y0[0] = cbar0
    if N_c > 0:
        y0[1 : 1 + N_c] = a0
    if N_odd > 0:
        y0[1 + N_c : n_modes] = b0
    y0[idx_thp] = float(theta_plus0)
    y0[idx_thm] = float(theta_minus0)
    y0[idx_tau] = 0.0

    t0, t1 = float(t_span[0]), float(t_span[1])
    sol = solve_ivp(rhs, (t0, t1), y0, method="Radau", t_eval=t_eval, jac=jac, rtol=rtol, atol=atol)

    t_out = sol.t
    nt = t_out.size
    h_out = np.array([h_fn(float(tj)) for tj in t_out], dtype=np.float64)
    c_bar = sol.y[0, :].copy()
    a_modes = sol.y[1 : 1 + N_c, :].copy()
    b_modes = sol.y[1 + N_c : n_modes, :].copy()
    thp_traj = sol.y[idx_thp, :].copy()
    thm_traj = sol.y[idx_thm, :].copy()
    tau_traj = sol.y[idx_tau, :].copy()

    cp_out = np.empty(nt, dtype=np.float64)
    cm_out = np.empty(nt, dtype=np.float64)
    qp_out = np.empty(nt, dtype=np.float64)
    qm_out = np.empty(nt, dtype=np.float64)
    for j in range(nt):
        cp_j, cm_j, Jp_j, Jm_j, _, _, _, _, _ = _resolve_surfaces(sol.y[:, j], float(h_out[j]))
        cp_out[j] = cp_j
        cm_out[j] = cm_j
        fac = pe * float(h_out[j]) / (2.0 * cap_C)
        qp_out[j] = fac * Jp_j
        qm_out[j] = fac * Jm_j

    if s_eval is None:
        s_grid = np.linspace(-0.5, 0.5, 65, dtype=np.float64)
    else:
        s_grid = np.asarray(s_eval, dtype=np.float64)
    c_mat = evaluate_modes(s_grid, c_bar, a_modes, b_modes)
    c_mid = evaluate_modes(np.array([0.0]), c_bar, a_modes, b_modes)[0, :]

    if getattr(params, "stretching_dilution", True):
        mass_total = c_bar + (thp_traj + thm_traj) / (2.0 * cap_C * h_out)
    else:
        mass_total = h_out * c_bar + (thp_traj + thm_traj) / (2.0 * cap_C)
    m0 = abs(float(mass_total[0])) if abs(float(mass_total[0])) > 1e-30 else 1.0
    mass_rel_err = float(np.max(np.abs(mass_total - mass_total[0])) / m0)

    return FourierResult(
        t=t_out,
        tau=tau_traj,
        h=h_out,
        s=s_grid,
        c=c_mat,
        c_bar=c_bar,
        c_mid=c_mid,
        c_plus=cp_out,
        c_minus=cm_out,
        theta_plus=thp_traj,
        theta_minus=thm_traj,
        q_plus=qp_out,
        q_minus=qm_out,
        a_modes=a_modes,
        b_modes=b_modes,
        mass_total=mass_total,
        mass_rel_err=mass_rel_err,
        min_c=float(np.min(c_mat)),
        nfev=int(sol.nfev),
        njev=int(sol.njev),
        success=bool(sol.success),
        message=str(sol.message),
    )
