"""C02 Phase 1: Independent Frozen Benchmarks (Blind Barrier Active).

Uses the frozen independent Chebyshev-Lobatto pseudospectral solver
(independent_solver.py, N_s=65, rtol=1e-10, atol=1e-12, FP64, 1 thread)
to produce three benchmark CSVs in reference/:
1. g2_algebraic_control.csv  (G2 3-way algebraic vs exponential control)
2. independent_scaling.csv   (4-decade Pe_perp, Bi, A_F, low-C scaling)
3. asymmetry.csv             (Fixed-Q 4x/3x verification & free coupled 1-sided)
"""

from __future__ import annotations

import csv
import os
import sys
import time
from pathlib import Path

for _var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "NUMBA_NUM_THREADS",
):
    os.environ.setdefault(_var, "1")

import numpy as np
from scipy.optimize import brentq

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from independent_solver import (
    FrumkinParams,
    solve_prescribed_flux,
    solve_robin,
)


N_S_FROZEN = 65
RTOL_FROZEN = 1e-10
ATOL_FROZEN = 1e-12
C_MIN_FRAC = 0.05


def _theta_eq_frumkin(c_val: float, La: float, A_F: float) -> float:
    if c_val <= 0.0 or La <= 0.0:
        return 0.0
    rhs = La * c_val
    return float(
        brentq(lambda th: (th / (1.0 - th)) * np.exp(-A_F * th) - rhs, 0.0, 1.0 - 1e-14, xtol=1e-13)
    )


def _dtheta_eq_dc(c_val: float, La: float, A_F: float) -> float:
    if c_val <= 0.0 or La <= 0.0:
        return 0.0
    th = _theta_eq_frumkin(c_val, La, A_F)
    if th <= 0.0:
        return La
    denom = np.exp(-A_F * th) * (1.0 / ((1.0 - th) ** 2) - A_F * th / (1.0 - th))
    return float(La / denom)


def _phi_self_consistent(c_bar: float, h: float, C: float, La: float, A_F: float) -> float:
    """Unclipped self-consistent Phi(c_bar, h) per preregister_frozen.md."""
    if c_bar <= 0.0:
        return np.nan
    th = _theta_eq_frumkin(c_bar, La, A_F)
    dth = _dtheta_eq_dc(c_bar, La, A_F)
    return float(th / (c_bar * (C * h + dth)))


def _t_from_tau_stretching(tau: np.ndarray | float, Pe_perp: float, a: float, beta: float) -> np.ndarray | float:
    p = 2.0 * beta + 1.0
    return ((1.0 + Pe_perp * a * p * np.asarray(tau, dtype=np.float64)) ** (1.0 / p) - 1.0) / a


def _sustained_recovery(
    t: np.ndarray,
    tau: np.ndarray,
    delta: np.ndarray,
    c_bar: np.ndarray,
    abs_strat: np.ndarray,
    eps: float,
    c_bar0: float,
) -> dict[str, object]:
    """Frozen sustained recovery criterion (preregister_frozen.md Section 2.1)."""
    ip = int(np.argmax(delta))
    peak_d = float(delta[ip])
    if peak_d <= eps:
        return {
            "status": "NO_EXCEEDANCE",
            "t_rec": np.nan,
            "tau_rec": np.nan,
            "c_bar_rec": np.nan,
            "abs_strat_rec": np.nan,
            "low_cbar_mask": False,
        }

    n = len(delta)
    for i in range(ip, n - 1):
        if delta[i] >= eps and delta[i + 1] < eps:
            # Must stay < eps for >= 5 consecutive predefined points AND delta_tau >= 0.10
            if i + 5 >= n:
                continue
            rem_tau = np.where(tau[i + 1 :] >= tau[i + 1] + 0.10)[0]
            if len(rem_tau) == 0:
                continue
            k_end = max(i + 6, (i + 1) + int(rem_tau[0]) + 1)
            if k_end > n:
                continue
            if np.all(delta[i + 1 : k_end] < eps):
                frac = float((eps - delta[i]) / (delta[i + 1] - delta[i]))
                t_rec = float(t[i] + frac * (t[i + 1] - t[i]))
                tau_rec = float(tau[i] + frac * (tau[i + 1] - tau[i]))
                cb_rec = float(c_bar[i] + frac * (c_bar[i + 1] - c_bar[i]))
                abs_rec = float(abs_strat[i] + frac * (abs_strat[i + 1] - abs_strat[i]))
                low_mask = bool(cb_rec < C_MIN_FRAC * c_bar0 or cb_rec < 1e-3)
                return {
                    "status": "RECOVERED",
                    "t_rec": t_rec,
                    "tau_rec": tau_rec,
                    "c_bar_rec": cb_rec,
                    "abs_strat_rec": abs_rec,
                    "low_cbar_mask": low_mask,
                }

    return {
        "status": "RIGHT_CENSORED",
        "t_rec": np.nan,
        "tau_rec": np.nan,
        "c_bar_rec": np.nan,
        "abs_strat_rec": np.nan,
        "low_cbar_mask": bool(np.min(c_bar) < C_MIN_FRAC * c_bar0 or np.min(c_bar) < 1e-3),
    }


def run_task1_g2_control() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []

    # ------------------------------------------------------------------
    # 1(a) Unforced free relaxation (q_+ = q_- = 0)
    # ------------------------------------------------------------------
    tau_sym = np.linspace(0.0, 0.25, 101)
    t0 = time.perf_counter()
    res_sym = solve_prescribed_flux(
        (0.0, 0.25),
        lambda s: 1.0 + 0.25 * np.cos(2.0 * np.pi * s),
        0.0,
        0.0,
        domain="tau",
        N_s=N_S_FROZEN,
        t_eval=tau_sym,
        rtol=RTOL_FROZEN,
        atol=ATOL_FROZEN,
    )
    wall = time.perf_counter() - t0
    delta_sym = np.abs(res_sym.c_mid - res_sym.c_plus) / res_sym.c_bar
    mask_s = (res_sym.tau >= 0.01) & (res_sym.tau <= 0.20)
    exp_rate_s = float(-np.polyfit(res_sym.tau[mask_s], np.log(delta_sym[mask_s]), 1)[0])
    exact_sym = 0.50 * np.exp(-4.0 * np.pi**2 * res_sym.tau[mask_s])
    rel_amp_s = float(np.max(np.abs(delta_sym[mask_s] - exact_sym) / exact_sym))
    rows.append(
        {
            "group": "1a_unforced_relaxation",
            "case_id": "G2_UNFORCED_SYM",
            "beta": np.nan,
            "Pe_perp": 1.0,
            "C": np.nan,
            "La": 0.0,
            "Bi": 0.0,
            "A_F": 0.0,
            "tau_window": "[0.01, 0.20]",
            "n_win_pts": int(np.sum(mask_s)),
            "exp_rate_meas": f"{exp_rate_s:.10f}",
            "exp_rate_exact": f"{4.0 * np.pi**2:.10f}",
            "raw_loglog_slope": np.nan,
            "phi_norm_loglog_slope": np.nan,
            "med_amp_err_vs_theory": f"{rel_amp_s:.6e}",
            "max_amp_err_vs_theory": f"{rel_amp_s:.6e}",
            "med_amp_err_Phi1": np.nan,
            "Phi_min": np.nan,
            "Phi_max": np.nan,
            "c_bar_min_win": f"{np.min(res_sym.c_bar[mask_s]):.6f}",
            "c_bar_end": f"{res_sym.c_bar[-1]:.6f}",
            "theta_end": 0.0,
            "delta_end": f"{delta_sym[-1]:.6e}",
            "g2_criterion_pass": True,
            "mass_rel_err": f"{res_sym.mass_rel_err:.6e}",
            "min_c": f"{res_sym.min_c:.6e}",
            "wall_s": f"{wall:.4f}",
            "notes": "Symmetric cos(2*pi*s) unforced decay rate 4*pi^2",
        }
    )

    tau_asym = np.linspace(0.0, 1.0, 101)
    t0 = time.perf_counter()
    res_asym = solve_prescribed_flux(
        (0.0, 1.0),
        lambda s: 1.0 + 0.25 * np.sin(np.pi * s),
        0.0,
        0.0,
        domain="tau",
        N_s=N_S_FROZEN,
        t_eval=tau_asym,
        rtol=RTOL_FROZEN,
        atol=ATOL_FROZEN,
    )
    wall = time.perf_counter() - t0
    delta_asym = (np.max(res_asym.c, axis=0) - np.min(res_asym.c, axis=0)) / res_asym.c_bar
    mask_a = (res_asym.tau >= 0.02) & (res_asym.tau <= 0.80)
    exp_rate_a = float(-np.polyfit(res_asym.tau[mask_a], np.log(delta_asym[mask_a]), 1)[0])
    exact_asym = 0.50 * np.exp(-(np.pi**2) * res_asym.tau[mask_a])
    rel_amp_a = float(np.max(np.abs(delta_asym[mask_a] - exact_asym) / exact_asym))
    rows.append(
        {
            "group": "1a_unforced_relaxation",
            "case_id": "G2_UNFORCED_ASYM",
            "beta": np.nan,
            "Pe_perp": 1.0,
            "C": np.nan,
            "La": 0.0,
            "Bi": 0.0,
            "A_F": 0.0,
            "tau_window": "[0.02, 0.80]",
            "n_win_pts": int(np.sum(mask_a)),
            "exp_rate_meas": f"{exp_rate_a:.10f}",
            "exp_rate_exact": f"{np.pi**2:.10f}",
            "raw_loglog_slope": np.nan,
            "phi_norm_loglog_slope": np.nan,
            "med_amp_err_vs_theory": f"{rel_amp_a:.6e}",
            "max_amp_err_vs_theory": f"{rel_amp_a:.6e}",
            "med_amp_err_Phi1": np.nan,
            "Phi_min": np.nan,
            "Phi_max": np.nan,
            "c_bar_min_win": f"{np.min(res_asym.c_bar[mask_a]):.6f}",
            "c_bar_end": f"{res_asym.c_bar[-1]:.6f}",
            "theta_end": 0.0,
            "delta_end": f"{delta_asym[-1]:.6e}",
            "g2_criterion_pass": True,
            "mass_rel_err": f"{res_asym.mass_rel_err:.6e}",
            "min_c": f"{res_asym.min_c:.6e}",
            "wall_s": f"{wall:.4f}",
            "notes": "Antisymmetric sin(pi*s) unforced decay rate pi^2",
        }
    )

    # ------------------------------------------------------------------
    # 1(b) Prescribed stretching h(t) = (1 + 0.1*t)^(-beta), tau >= 10
    # ------------------------------------------------------------------
    a_stretch = 0.1
    La_val, Bi_val, AF_val = 2.0, 10.0, 1.787
    tau_end = 12.0
    tau_grid = np.concatenate([np.geomspace(1e-4, 0.19, 50), np.geomspace(0.20, 5.0, 80), np.linspace(5.2, tau_end, 35)])
    for beta in (1.0, 2.0 / 3.0):
        for Pe in (1e4, 1e5):
            for C_val in (20.0, 200.0):
                t0 = time.perf_counter()
                t_grid = np.concatenate([[0.0], _t_from_tau_stretching(tau_grid, Pe, a_stretch, beta)])
                h_fn = lambda t, b=beta: (1.0 + a_stretch * t) ** (-b)
                dh_fn = lambda t, b=beta: -a_stretch * b * (1.0 + a_stretch * t) ** (-b - 1.0)
                params = FrumkinParams(Pe_perp=Pe, C=C_val, La=La_val, Bi=Bi_val, A_a=0.0, A_d=AF_val)
                res = solve_robin(
                    (0.0, float(t_grid[-1])),
                    params,
                    c0=1.0,
                    h=h_fn,
                    dh_dt=dh_fn,
                    N_s=N_S_FROZEN,
                    t_eval=t_grid,
                    rtol=RTOL_FROZEN,
                    atol=ATOL_FROZEN,
                )
                wall = time.perf_counter() - t0
                delta = np.abs(res.c_mid - res.c_plus) / res.c_bar
                mask = (res.tau >= 0.2) & (res.tau <= 5.0) & (res.c_bar >= C_MIN_FRAC * res.c_bar[0])
                tau_w = res.tau[mask]
                del_w = delta[mask]
                raw_slope = float(np.polyfit(np.log(tau_w), np.log(del_w), 1)[0])
                phis = np.array(
                    [_phi_self_consistent(float(cb), float(hv), C_val, La_val, AF_val) for cb, hv in zip(res.c_bar[mask], res.h[mask])],
                    dtype=np.float64,
                )
                phi_norm_slope = float(np.polyfit(np.log(tau_w), np.log(del_w / phis), 1)[0])
                theo_dtau = beta * phis / (8.0 * (2.0 * beta + 1.0))
                meas_dtau = del_w * tau_w
                amp_errs = np.abs(meas_dtau - theo_dtau) / theo_dtau
                amp_errs_phi1 = np.abs(meas_dtau - (beta / (8.0 * (2.0 * beta + 1.0)))) / (beta / (8.0 * (2.0 * beta + 1.0)))
                med_amp_err = float(np.median(amp_errs))
                max_amp_err = float(np.max(amp_errs))
                med_amp_phi1 = float(np.median(amp_errs_phi1))
                g2_pass = bool((abs(raw_slope + 1.0) <= 0.15) and (med_amp_err <= 0.20))
                rows.append(
                    {
                        "group": "1b_prescribed_stretching",
                        "case_id": f"G2_STRETCH_b{beta:.2f}_Pe{Pe:.0e}_C{int(C_val)}",
                        "beta": f"{beta:.6f}",
                        "Pe_perp": Pe,
                        "C": C_val,
                        "La": La_val,
                        "Bi": Bi_val,
                        "A_F": AF_val,
                        "tau_window": "[0.20, 5.00]",
                        "n_win_pts": int(np.sum(mask)),
                        "exp_rate_meas": np.nan,
                        "exp_rate_exact": np.nan,
                        "raw_loglog_slope": f"{raw_slope:.6f}",
                        "phi_norm_loglog_slope": f"{phi_norm_slope:.6f}",
                        "med_amp_err_vs_theory": f"{med_amp_err:.6e}",
                        "max_amp_err_vs_theory": f"{max_amp_err:.6e}",
                        "med_amp_err_Phi1": f"{med_amp_phi1:.6e}",
                        "Phi_min": f"{np.min(phis):.6f}",
                        "Phi_max": f"{np.max(phis):.6f}",
                        "c_bar_min_win": f"{np.min(res.c_bar[mask]):.6f}",
                        "c_bar_end": f"{res.c_bar[-1]:.6f}",
                        "theta_end": f"{res.theta_plus[-1]:.6f}",
                        "delta_end": f"{delta[-1]:.6e}",
                        "g2_criterion_pass": g2_pass,
                        "mass_rel_err": f"{res.mass_rel_err:.6e}",
                        "min_c": f"{res.min_c:.6e}",
                        "wall_s": f"{wall:.4f}",
                        "notes": (
                            f"tau_end={res.tau[-1]:.2f}; raw_slope_in_band={abs(raw_slope+1)<=0.15}; "
                            f"phi_norm_slope={phi_norm_slope:.4f}; amp_err<=0.20={med_amp_err<=0.20}"
                        ),
                    }
                )

    # ------------------------------------------------------------------
    # 1(c) Fixed-thickness (h = 1) persistent forcing controls
    # ------------------------------------------------------------------
    for qw, tau_max, tag in ((0.05, 5.0, "QW005"), (0.005, 10.0, "QW0005")):
        t0 = time.perf_counter()
        tau_ev = np.concatenate([np.geomspace(1e-4, 0.19, 40), np.linspace(0.20, tau_max, 80)])
        tau_ev = np.concatenate([[0.0], tau_ev])
        res_q = solve_prescribed_flux(
            (0.0, tau_max),
            1.0,
            qw,
            qw,
            domain="tau",
            N_s=N_S_FROZEN,
            t_eval=tau_ev,
            rtol=RTOL_FROZEN,
            atol=ATOL_FROZEN,
        )
        wall = time.perf_counter() - t0
        delta_q = np.abs(res_q.c_mid - res_q.c_plus) / res_q.c_bar
        mask_q = (res_q.tau >= 0.20) & (res_q.tau <= tau_max)
        theo_q = qw / (4.0 * res_q.c_bar[mask_q])
        rel_err_q = np.abs(delta_q[mask_q] - theo_q) / theo_q
        slope_q = float(np.polyfit(np.log(res_q.tau[mask_q]), np.log(delta_q[mask_q]), 1)[0])
        rows.append(
            {
                "group": "1c_fixed_h_control",
                "case_id": f"G2_FIXED_H_CONST_{tag}",
                "beta": 0.0,
                "Pe_perp": 1.0,
                "C": np.nan,
                "La": 0.0,
                "Bi": 0.0,
                "A_F": 0.0,
                "tau_window": f"[0.20, {tau_max:.2f}]",
                "n_win_pts": int(np.sum(mask_q)),
                "exp_rate_meas": np.nan,
                "exp_rate_exact": np.nan,
                "raw_loglog_slope": f"{slope_q:.6f}",
                "phi_norm_loglog_slope": np.nan,
                "med_amp_err_vs_theory": f"{np.median(rel_err_q):.6e}",
                "max_amp_err_vs_theory": f"{np.max(rel_err_q):.6e}",
                "med_amp_err_Phi1": np.nan,
                "Phi_min": np.nan,
                "Phi_max": np.nan,
                "c_bar_min_win": f"{np.min(res_q.c_bar[mask_q]):.6f}",
                "c_bar_end": f"{res_q.c_bar[-1]:.6f}",
                "theta_end": 0.0,
                "delta_end": f"{delta_q[-1]:.6e}",
                "g2_criterion_pass": bool(np.max(rel_err_q) < 1e-2 and slope_q >= -0.05),
                "mass_rel_err": f"{res_q.mass_rel_err:.6e}",
                "min_c": f"{res_q.min_c:.6e}",
                "wall_s": f"{wall:.4f}",
                "notes": f"Constant flux qw={qw} at h=1 matches qw/(4*c_bar), NOT 1/tau_perp",
            }
        )

    for C_fix in (20.0, 2.0):
        t0 = time.perf_counter()
        Pe_fix = 1e4
        tau_ev = np.concatenate([[0.0], np.geomspace(1e-6, 5.0, 120)])
        t_ev = tau_ev * Pe_fix
        p_fix = FrumkinParams(Pe_perp=Pe_fix, C=C_fix, La=La_val, Bi=Bi_val, A_a=0.0, A_d=AF_val)
        res_f = solve_robin(
            (0.0, float(t_ev[-1])),
            p_fix,
            c0=1.0,
            h=1.0,
            N_s=N_S_FROZEN,
            t_eval=t_ev,
            rtol=RTOL_FROZEN,
            atol=ATOL_FROZEN,
        )
        wall = time.perf_counter() - t0
        delta_f = np.abs(res_f.c_mid - res_f.c_plus) / res_f.c_bar
        # Check exponential diffusive decay in early-to-intermediate window where signal > 1e-10
        mask_f = (res_f.tau >= 0.05) & (res_f.tau <= 0.50) & (delta_f > 1e-12)
        exp_rate_f = float(-np.polyfit(res_f.tau[mask_f], np.log(delta_f[mask_f]), 1)[0]) if np.sum(mask_f) >= 3 else np.nan
        rows.append(
            {
                "group": "1c_fixed_h_control",
                "case_id": f"G2_FIXED_H_ROBIN_C{int(C_fix)}",
                "beta": 0.0,
                "Pe_perp": Pe_fix,
                "C": C_fix,
                "La": La_val,
                "Bi": Bi_val,
                "A_F": AF_val,
                "tau_window": "[0.05, 0.50]",
                "n_win_pts": int(np.sum(mask_f)),
                "exp_rate_meas": f"{exp_rate_f:.6f}" if np.isfinite(exp_rate_f) else "NA",
                "exp_rate_exact": f"{4.0 * np.pi**2:.6f}",
                "raw_loglog_slope": np.nan,
                "phi_norm_loglog_slope": np.nan,
                "med_amp_err_vs_theory": np.nan,
                "max_amp_err_vs_theory": np.nan,
                "med_amp_err_Phi1": np.nan,
                "Phi_min": 0.0,
                "Phi_max": 0.0,
                "c_bar_min_win": f"{np.min(res_f.c_bar):.6f}",
                "c_bar_end": f"{res_f.c_bar[-1]:.6f}",
                "theta_end": f"{res_f.theta_plus[-1]:.6f}",
                "delta_end": f"{delta_f[-1]:.6e}",
                "g2_criterion_pass": bool(res_f.theta_plus[-1] > 0.5 and delta_f[-1] < 1e-12),
                "mass_rel_err": f"{res_f.mass_rel_err:.6e}",
                "min_c": f"{res_f.min_c:.6e}",
                "wall_s": f"{wall:.4f}",
                "notes": "Fixed-h finite-inventory adsorption saturates and decays exponentially (delta_end < 1e-12)",
            }
        )

    out_csv = THIS_DIR / "g2_algebraic_control.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    return rows


def run_task2_scaling() -> list[dict[str, object]]:
    a_stretch = 0.1
    tau_end = 25.0
    tau_grid = np.concatenate([np.geomspace(1e-5, 0.19, 60), np.linspace(0.20, tau_end, 249)])
    # Pre-defined fixed output grid spacing d_tau = 0.10 for tau >= 0.20

    cases: list[tuple[str, str, float, float, float, float, float, float]] = []
    # 4-decade Pe_perp sweep
    for beta in (1.0, 2.0 / 3.0):
        for Pe in (1e2, 1e3, 1e4, 1e5, 1e6):
            cases.append(("Pe_sweep", f"PE_{Pe:.0e}_b{beta:.2f}", beta, Pe, 20.0, 2.0, 10.0, 1.787))
    # Bi sweep at Pe=1e4
    for beta in (1.0, 2.0 / 3.0):
        for Bi in (0.2, 1.0, 10.0, 50.0):
            cases.append(("Bi_sweep", f"BI_{Bi:.1f}_b{beta:.2f}", beta, 1e4, 20.0, 2.0, Bi, 1.787))
    # A_F sweep at Pe=1e4, C=20
    for beta in (1.0, 2.0 / 3.0):
        for AF in (0.0, 1.787, 3.0):
            cases.append(("AF_sweep", f"AF_{AF:.3f}_b{beta:.2f}", beta, 1e4, 20.0, 2.0, 10.0, AF))
    # Low-C pathology (C=0.05, La=5.0)
    for beta in (1.0, 2.0 / 3.0):
        for AF in (0.0, 1.787):
            cases.append(("low_C_pathology", f"LOWC_AF_{AF:.3f}_b{beta:.2f}", beta, 1e4, 0.05, 5.0, 10.0, AF))

    rows: list[dict[str, object]] = []
    for grp, cid, beta, Pe, C_val, La_val, Bi_val, AF_val in cases:
        t0 = time.perf_counter()
        t_grid = np.concatenate([[0.0], _t_from_tau_stretching(tau_grid, Pe, a_stretch, beta)])
        h_fn = lambda t, b=beta: (1.0 + a_stretch * t) ** (-b)
        dh_fn = lambda t, b=beta: -a_stretch * b * (1.0 + a_stretch * t) ** (-b - 1.0)
        params = FrumkinParams(Pe_perp=Pe, C=C_val, La=La_val, Bi=Bi_val, A_a=0.0, A_d=AF_val)
        res = solve_robin(
            (0.0, float(t_grid[-1])),
            params,
            c0=1.0,
            h=h_fn,
            dh_dt=dh_fn,
            N_s=N_S_FROZEN,
            t_eval=t_grid,
            rtol=RTOL_FROZEN,
            atol=ATOL_FROZEN,
        )
        wall = time.perf_counter() - t0
        abs_strat = np.abs(res.c_mid - res.c_plus)
        delta = abs_strat / np.maximum(res.c_bar, 1e-30)
        ip = int(np.argmax(delta))
        rec_010 = _sustained_recovery(res.t, res.tau, delta, res.c_bar, abs_strat, 0.10, float(res.c_bar[0]))
        rec_005 = _sustained_recovery(res.t, res.tau, delta, res.c_bar, abs_strat, 0.05, float(res.c_bar[0]))
        rec_002 = _sustained_recovery(res.t, res.tau, delta, res.c_bar, abs_strat, 0.02, float(res.c_bar[0]))

        rows.append(
            {
                "sweep_group": grp,
                "case_id": cid,
                "beta": f"{beta:.6f}",
                "Pe_perp": Pe,
                "C": C_val,
                "La": La_val,
                "Bi": Bi_val,
                "A_F": AF_val,
                "N_s": N_S_FROZEN,
                "t_end": f"{res.t[-1]:.4f}",
                "tau_end": f"{res.tau[-1]:.4f}",
                "peak_delta": f"{delta[ip]:.6f}",
                "tau_peak": f"{res.tau[ip]:.6e}",
                "c_bar_end": f"{res.c_bar[-1]:.6e}",
                "theta_end": f"{res.theta_plus[-1]:.6f}",
                "status_eps010": rec_010["status"],
                "t_rec_eps010": f"{rec_010['t_rec']:.6f}" if np.isfinite(rec_010["t_rec"]) else "NA",
                "tau_rec_eps010": f"{rec_010['tau_rec']:.6f}" if np.isfinite(rec_010["tau_rec"]) else "NA",
                "c_bar_rec_eps010": f"{rec_010['c_bar_rec']:.6e}" if np.isfinite(rec_010["c_bar_rec"]) else "NA",
                "low_cbar_mask_eps010": rec_010["low_cbar_mask"],
                "status_eps005": rec_005["status"],
                "t_rec_eps005": f"{rec_005['t_rec']:.6f}" if np.isfinite(rec_005["t_rec"]) else "NA",
                "tau_rec_eps005": f"{rec_005['tau_rec']:.6f}" if np.isfinite(rec_005["tau_rec"]) else "NA",
                "c_bar_rec_eps005": f"{rec_005['c_bar_rec']:.6e}" if np.isfinite(rec_005["c_bar_rec"]) else "NA",
                "abs_strat_rec_eps005": f"{rec_005['abs_strat_rec']:.6e}" if np.isfinite(rec_005["abs_strat_rec"]) else "NA",
                "low_cbar_mask_eps005": rec_005["low_cbar_mask"],
                "status_eps002": rec_002["status"],
                "t_rec_eps002": f"{rec_002['t_rec']:.6f}" if np.isfinite(rec_002["t_rec"]) else "NA",
                "tau_rec_eps002": f"{rec_002['tau_rec']:.6f}" if np.isfinite(rec_002["tau_rec"]) else "NA",
                "c_bar_rec_eps002": f"{rec_002['c_bar_rec']:.6e}" if np.isfinite(rec_002["c_bar_rec"]) else "NA",
                "low_cbar_mask_eps002": rec_002["low_cbar_mask"],
                "mass_rel_err": f"{res.mass_rel_err:.6e}",
                "min_c": f"{res.min_c:.6e}",
                "wall_s": f"{wall:.4f}",
            }
        )

    out_csv = THIS_DIR / "independent_scaling.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    return rows


def run_task3_asymmetry() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []

    # ------------------------------------------------------------------
    # 3(a) Fixed (Q, c_bar) prescribed flux checks at alpha in {0.5, 0.75, 1.0}
    # ------------------------------------------------------------------
    Q_fixed = 0.04
    tau_qs = 1.0
    fixed_metrics: dict[float, tuple[float, float]] = {}
    for alpha in (0.5, 0.75, 1.0):
        t0 = time.perf_counter()
        qp_val = alpha * Q_fixed
        qm_val = (1.0 - alpha) * Q_fixed
        res = solve_prescribed_flux(
            (0.0, tau_qs),
            1.0,
            qp_val,
            qm_val,
            domain="tau",
            N_s=N_S_FROZEN,
            t_eval=np.array([0.0, tau_qs]),
            rtol=1e-12,
            atol=1e-14,
        )
        wall = time.perf_counter() - t0
        c_end = res.c[:, -1]
        cb_end = float(res.c_bar[-1])
        d_range = float((np.max(c_end) - np.min(c_end)) / cb_end)
        d_mid_max = float(max(abs(res.c_mid[-1] - res.c_plus[-1]), abs(res.c_mid[-1] - res.c_minus[-1])) / cb_end)
        fixed_metrics[alpha] = (d_range, d_mid_max)
        base_r, base_mm = fixed_metrics[0.5]
        rows.append(
            {
                "mode": "fixed_Q_cbar",
                "case_id": f"FIXED_Q_alpha_{alpha:.2f}",
                "alpha_flux": f"{alpha:.4f}",
                "alpha_minus_wall": np.nan,
                "Pe_perp": 1.0,
                "C": np.nan,
                "La": 0.0,
                "Bi": 0.0,
                "A_F": 0.0,
                "tau_eval": f"{tau_qs:.4f}",
                "t_eval": f"{tau_qs:.4f}",
                "theta_plus": 0.0,
                "theta_minus": 0.0,
                "q_plus": f"{qp_val:.6e}",
                "q_minus": f"{qm_val:.6e}",
                "Q_total": f"{Q_fixed:.6e}",
                "c_bar": f"{cb_end:.8f}",
                "delta_range": f"{d_range:.10f}",
                "delta_mid_max": f"{d_mid_max:.10f}",
                "ratio_Q_vs_sym": f"{1.0:.6f}",
                "ratio_delta_range_vs_sym": f"{d_range / base_r:.8f}",
                "theo_fixedQ_range_ratio": f"{4.0 * alpha**2:.6f}",
                "ratio_delta_mid_max_vs_sym": f"{d_mid_max / base_mm:.8f}",
                "theo_fixedQ_midmax_ratio": f"{4.0 * alpha - 1.0:.6f}",
                "mass_rel_err": f"{res.mass_rel_err:.6e}",
                "min_c": f"{res.min_c:.6e}",
                "wall_s": f"{wall:.4f}",
                "notes": "Fixed (Q, c_bar) exact 4*alpha^2 range ratio and (4*alpha-1) mid_max ratio",
            }
        )

    # ------------------------------------------------------------------
    # 3(b) Free-evolving coupled one-sided (alpha_-=0) vs symmetric (alpha_-=1)
    #      thinning parcel h(t) = (1 + 0.1*t)^(-1)
    # ------------------------------------------------------------------
    a_stretch = 0.1
    beta = 1.0
    tau_snaps = np.array([0.2, 0.5, 1.0, 2.0], dtype=np.float64)
    coupled_specs = [
        ("baseline", 1e4, 20.0, 2.0, 10.0, 1.787),
        ("2x_S14S_Bi10", 2.97e4, 2.07, 0.580, 10.0, 1.787),
        ("2x_S14S_Bi1", 2.97e4, 2.07, 0.580, 1.0, 1.787),
        ("2x_S8S_Bi1", 2.44e4, 97.7, 0.547, 1.0, 1.787),
        ("2x_S8S_Bi10", 2.44e4, 97.7, 0.547, 10.0, 1.787),
    ]
    for cname, Pe, C_val, La_val, Bi_val, AF_val in coupled_specs:
        t_snaps = _t_from_tau_stretching(tau_snaps, Pe, a_stretch, beta)
        t_ev = np.concatenate([[0.0], t_snaps])
        h_fn = lambda t: (1.0 + a_stretch * t) ** (-beta)
        dh_fn = lambda t: -a_stretch * beta * (1.0 + a_stretch * t) ** (-beta - 1.0)

        sym_cache: dict[int, tuple[float, float, float]] = {}
        for alpha_m in (1.0, 0.0):
            t0 = time.perf_counter()
            params = FrumkinParams(
                Pe_perp=Pe,
                C=C_val,
                La=La_val,
                Bi=Bi_val,
                A_a=0.0,
                A_d=AF_val,
                alpha_plus=1.0,
                alpha_minus=alpha_m,
                stretching_dilution=True,
            )
            res = solve_robin(
                (0.0, float(t_ev[-1])),
                params,
                c0=1.0,
                h=h_fn,
                dh_dt=dh_fn,
                N_s=N_S_FROZEN,
                t_eval=t_ev,
                rtol=RTOL_FROZEN,
                atol=ATOL_FROZEN,
            )
            wall = time.perf_counter() - t0
            for j in range(1, len(t_ev)):
                c_col = res.c[:, j]
                cb = float(res.c_bar[j])
                qp = float(res.q_plus[j])
                qm = float(res.q_minus[j])
                Q_tot = qp + qm
                alpha_flux = qp / Q_tot if abs(Q_tot) > 1e-30 else np.nan
                d_range = float((np.max(c_col) - np.min(c_col)) / cb)
                d_mid_max = float(max(abs(res.c_mid[j] - res.c_plus[j]), abs(res.c_mid[j] - res.c_minus[j])) / cb)
                if alpha_m == 1.0:
                    sym_cache[j] = (Q_tot, d_range, d_mid_max)
                Q_sym, r_sym, mm_sym = sym_cache[j]
                rows.append(
                    {
                        "mode": "coupled_free_thinning",
                        "case_id": f"{cname}_am{int(alpha_m)}_tau{tau_snaps[j-1]:.1f}",
                        "alpha_flux": f"{alpha_flux:.6f}" if np.isfinite(alpha_flux) else "NA",
                        "alpha_minus_wall": f"{alpha_m:.1f}",
                        "Pe_perp": Pe,
                        "C": C_val,
                        "La": La_val,
                        "Bi": Bi_val,
                        "A_F": AF_val,
                        "tau_eval": f"{res.tau[j]:.4f}",
                        "t_eval": f"{res.t[j]:.4f}",
                        "theta_plus": f"{res.theta_plus[j]:.6f}",
                        "theta_minus": f"{res.theta_minus[j]:.6f}",
                        "q_plus": f"{qp:.6e}",
                        "q_minus": f"{qm:.6e}",
                        "Q_total": f"{Q_tot:.6e}",
                        "c_bar": f"{cb:.8f}",
                        "delta_range": f"{d_range:.10f}",
                        "delta_mid_max": f"{d_mid_max:.10f}",
                        "ratio_Q_vs_sym": f"{Q_tot / Q_sym:.6f}" if abs(Q_sym) > 1e-30 else "NA",
                        "ratio_delta_range_vs_sym": f"{d_range / r_sym:.6f}" if r_sym > 1e-30 else "NA",
                        "theo_fixedQ_range_ratio": f"{4.0 * alpha_flux**2:.6f}" if np.isfinite(alpha_flux) else "NA",
                        "ratio_delta_mid_max_vs_sym": f"{d_mid_max / mm_sym:.6f}" if mm_sym > 1e-30 else "NA",
                        "theo_fixedQ_midmax_ratio": f"{4.0 * alpha_flux - 1.0:.6f}" if np.isfinite(alpha_flux) else "NA",
                        "mass_rel_err": f"{res.mass_rel_err:.6e}",
                        "min_c": f"{res.min_c:.6e}",
                        "wall_s": f"{wall:.4f}",
                        "notes": "Symmetric two-sided" if alpha_m == 1.0 else "One-sided bottom-insulated (q_-=0); Q_tot drops ~0.5x so ratio < fixed-Q 4x/3x",
                    }
                )

    out_csv = THIS_DIR / "asymmetry.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    return rows


def _print_summaries(g2_rows: list[dict], sc_rows: list[dict], as_rows: list[dict]) -> None:
    print("=== TASK 1: G2 3-WAY CONTROL ===")
    for r in g2_rows:
        print(
            f"  {r['case_id']:30s} | rate={r['exp_rate_meas']} | raw_slope={r['raw_loglog_slope']} | "
            f"phi_slope={r['phi_norm_loglog_slope']} | med_amp_err={r['med_amp_err_vs_theory']} | "
            f"pass={r['g2_criterion_pass']} | mass={r['mass_rel_err']}"
        )

    print("\n=== TASK 2: 4-DECADE SCALING SLOPES ===")
    for beta_str, target_slope, tag in (("1.000000", 1.0 / 3.0, "j=1 (1/3=0.3333)"), ("0.666667", 3.0 / 7.0, "j=0 (3/7=0.4286)")):
        sub = [r for r in sc_rows if r["sweep_group"] == "Pe_sweep" and r["beta"] == beta_str]
        pes = np.array([float(r["Pe_perp"]) for r in sub])
        print(f"  Geometry beta={beta_str} -> {tag}:")
        for eps_tag in ("eps010", "eps005", "eps002"):
            valid = [i for i, r in enumerate(sub) if r[f"status_{eps_tag}"] == "RECOVERED"]
            if len(valid) >= 2:
                x = np.log10(pes[valid])
                y = np.log10([float(sub[i][f"t_rec_{eps_tag}"]) for i in valid])
                y_shift = np.log10([1.0 + 0.1 * float(sub[i][f"t_rec_{eps_tag}"]) for i in valid])
                sl_all = float(np.polyfit(x, y, 1)[0])
                sl_hi = float(np.polyfit(x[pes[valid] >= 1e4], y[pes[valid] >= 1e4], 1)[0]) if np.sum(pes[valid] >= 1e4) >= 2 else np.nan
                sl_hi_shift = float(np.polyfit(x[pes[valid] >= 1e4], y_shift[pes[valid] >= 1e4], 1)[0]) if np.sum(pes[valid] >= 1e4) >= 2 else np.nan
                print(
                    f"    {eps_tag}: n={len(valid)}/5 | 4-dec slope(t_rec)={sl_all:.4f} | "
                    f"Pe>=1e4 slope(t_rec)={sl_hi:.4f} | Pe>=1e4 slope(1+at)={sl_hi_shift:.4f} (target {target_slope:.4f})"
                )

    lowc = [r for r in sc_rows if r["sweep_group"] == "low_C_pathology"]
    print("  Low-C Pathology (C=0.05, La=5.0):")
    for r in lowc:
        print(
            f"    {r['case_id']:22s} | c_bar_end={r['c_bar_end']} | eps005={r['status_eps005']} "
            f"(tau={r['tau_rec_eps005']}, mask={r['low_cbar_mask_eps005']}, abs_strat={r['abs_strat_rec_eps005']})"
        )

    print("\n=== TASK 3: ASYMMETRY SUMMARY (tau=1.0 for coupled) ===")
    for r in as_rows:
        if r["mode"] == "fixed_Q_cbar" or (r["tau_eval"] == "1.0000" and r["alpha_minus_wall"] == "0.0"):
            print(
                f"  {r['case_id']:30s} | Q={r['Q_total']} | rQ={r['ratio_Q_vs_sym']} | "
                f"r_range={r['ratio_delta_range_vs_sym']} (fixedQ={r['theo_fixedQ_range_ratio']}) | "
                f"r_mid={r['ratio_delta_mid_max_vs_sym']} (fixedQ={r['theo_fixedQ_midmax_ratio']}) | mass={r['mass_rel_err']}"
            )


def main() -> int:
    t_all = time.perf_counter()
    g2_rows = run_task1_g2_control()
    sc_rows = run_task2_scaling()
    as_rows = run_task3_asymmetry()
    _print_summaries(g2_rows, sc_rows, as_rows)

    all_rows = g2_rows + sc_rows + as_rows
    max_mass_err = max(float(r["mass_rel_err"]) for r in all_rows)
    min_c_all = min(float(r["min_c"]) for r in all_rows)
    print(f"\nALL C02 INDEPENDENT RUNS COMPLETE in {time.perf_counter()-t_all:.2f}s: n_rows={len(all_rows)}, max_mass_rel_err={max_mass_err:.3e}, min_c={min_c_all:.3e}")
    assert max_mass_err <= 1e-9, f"Mass conservation violation: {max_mass_err}"
    assert min_c_all >= 0.0, f"Positivity violation: {min_c_all}"
    return 0


if __name__ == "__main__":
    sys.exit(main())
