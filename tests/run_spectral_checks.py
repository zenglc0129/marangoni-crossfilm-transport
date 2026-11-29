"""C01 Independent Verification & Refinement Suite.

Executes analytical, spatial/temporal refinement, conservation/positivity,
and Chebyshev-vs-Fourier cross-check tests, writing results to:
  _reproduced_outputs/smoke_tests.csv
"""

from __future__ import annotations

import csv
import os
import sys
import time
from pathlib import Path

# Enforce single-thread BLAS/OMP before importing NumPy/SciPy
for _var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "NUMBA_NUM_THREADS",
):
    os.environ.setdefault(_var, "1")

import numpy as np
from scipy.special import erfcx

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR.parent / "src" / "solver"))

from fourier_spectral_ref import solve_duhamel_prescribed, solve_fourier_robin
from independent_solver import (
    FrumkinParams,
    barycentric_eval,
    chebyshev_lobatto_operators,
    solve_prescribed_flux,
    solve_robin,
)


def _record(
    rows: list[dict[str, object]],
    test_id: str,
    category: str,
    solver_name: str,
    N_s: int,
    rtol: float,
    atol: float,
    metric_name: str,
    measured_val: float,
    reference_val: float,
    abs_err: float,
    rel_err: float,
    tol: float,
    mass_rel_err: float,
    min_c: float,
    wall_s: float,
    extra_passed: bool = True,
    mass_tol: float = 1e-12,
    notes: str = "",
) -> None:
    passed = (
        bool(extra_passed)
        and np.isfinite(abs_err)
        and (abs_err <= tol or rel_err <= tol)
        and (mass_rel_err <= mass_tol)
        and (min_c >= 0.0)
    )
    rows.append(
        {
            "test_id": test_id,
            "category": category,
            "solver": solver_name,
            "N_s": N_s,
            "rtol": f"{rtol:.1e}",
            "atol": f"{atol:.1e}",
            "metric_name": metric_name,
            "measured_val": f"{measured_val:.16e}",
            "reference_val": f"{reference_val:.16e}",
            "abs_err": f"{abs_err:.6e}",
            "rel_err": f"{rel_err:.6e}",
            "tol": f"{tol:.2e}",
            "mass_rel_err": f"{mass_rel_err:.6e}",
            "min_c": f"{min_c:.6e}",
            "wall_s": f"{wall_s:.4f}",
            "status": "PASS" if passed else "FAIL",
            "notes": notes,
        }
    )


def run_all() -> int:
    rows: list[dict[str, object]] = []

    # ------------------------------------------------------------------
    # 1. Chebyshev-Lobatto operator & Clenshaw-Curtis quadrature identities
    # ------------------------------------------------------------------
    for N_s in (17, 33, 65):
        t0 = time.perf_counter()
        ops = chebyshev_lobatto_operators(N_s)
        w_sum_err = abs(float(np.sum(ops.w_cc)) - 1.0)
        div_err = float(np.max(np.abs(ops.w_cc @ ops.D2 - (ops.D1[-1, :] - ops.D1[0, :]))))
        poly_errs = []
        for m in range(N_s):
            exact_int = (0.5 ** (m + 1) - (-0.5) ** (m + 1)) / (m + 1)
            quad_int = float(np.dot(ops.w_cc, ops.s**m))
            poly_errs.append(abs(quad_int - exact_int))
        max_poly_err = max(poly_errs)
        wall = time.perf_counter() - t0
        _record(
            rows,
            f"OP_CC_SUM_N{N_s}",
            "operators",
            "cheb_ops",
            N_s,
            0.0,
            0.0,
            "sum(w_cc)-1",
            float(np.sum(ops.w_cc)),
            1.0,
            w_sum_err,
            w_sum_err,
            1e-14,
            0.0,
            1.0,
            wall,
            extra_passed=(w_sum_err <= 1e-14 and max_poly_err <= 1e-14 and div_err <= 1e-10),
            notes=f"max_poly_err={max_poly_err:.2e}; div_id_err={div_err:.2e}",
        )

    # ------------------------------------------------------------------
    # 2. Unforced symmetric decay rate 4*pi^2 (< 1e-8)
    # ------------------------------------------------------------------
    lam_sym_exact = 4.0 * np.pi**2
    c0_sym = lambda s: 1.0 + 0.25 * np.cos(2.0 * np.pi * s)
    tau1_s, tau2_s = 0.02, 0.10
    for N_s in (17, 33, 65):
        t0 = time.perf_counter()
        res = solve_prescribed_flux(
            (0.0, tau2_s),
            c0_sym,
            0.0,
            0.0,
            domain="tau",
            N_s=N_s,
            t_eval=np.array([0.0, tau1_s, tau2_s]),
            rtol=1e-12,
            atol=1e-14,
        )
        wall = time.perf_counter() - t0
        dc1 = res.c_mid[1] - res.c_plus[1]
        dc2 = res.c_mid[2] - res.c_plus[2]
        lam_meas = -np.log(dc2 / dc1) / (tau2_s - tau1_s)
        abs_e = abs(lam_meas - lam_sym_exact)
        rel_e = abs_e / lam_sym_exact
        # Cross-check vs Fourier Duhamel
        f_ref = solve_duhamel_prescribed(np.array([0.0, tau1_s, tau2_s]), c0_sym, 0.0, 0.0, N_c=32, N_odd=32, s_eval=res.s)
        prof_diff = float(np.max(np.abs(res.c[:, -1] - f_ref.c[:, -1])))
        _record(
            rows,
            f"DECAY_SYM_N{N_s}",
            "unforced_decay",
            "cheb_sat",
            N_s,
            1e-12,
            1e-14,
            "decay_rate_sym",
            float(lam_meas),
            lam_sym_exact,
            float(abs_e),
            float(rel_e),
            1e-8,
            res.mass_rel_err,
            res.min_c,
            wall,
            extra_passed=(abs_e < 1e-8 and prof_diff < 1e-10),
            notes=f"fourier_Linf_diff={prof_diff:.2e}",
        )

    # ------------------------------------------------------------------
    # 3. Unforced asymmetric decay rate pi^2 (< 1e-8)
    # ------------------------------------------------------------------
    lam_asym_exact = np.pi**2
    c0_asym = lambda s: 1.0 + 0.25 * np.sin(np.pi * s)
    tau1_a, tau2_a = 0.05, 0.50
    for N_s in (17, 33, 65):
        t0 = time.perf_counter()
        res = solve_prescribed_flux(
            (0.0, tau2_a),
            c0_asym,
            0.0,
            0.0,
            domain="tau",
            N_s=N_s,
            t_eval=np.array([0.0, tau1_a, tau2_a]),
            rtol=1e-12,
            atol=1e-14,
        )
        wall = time.perf_counter() - t0
        da1 = res.c_plus[1] - res.c_minus[1]
        da2 = res.c_plus[2] - res.c_minus[2]
        lam_meas = -np.log(da2 / da1) / (tau2_a - tau1_a)
        abs_e = abs(lam_meas - lam_asym_exact)
        rel_e = abs_e / lam_asym_exact
        f_ref = solve_duhamel_prescribed(np.array([0.0, tau1_a, tau2_a]), c0_asym, 0.0, 0.0, N_c=32, N_odd=32, s_eval=res.s)
        prof_diff = float(np.max(np.abs(res.c[:, -1] - f_ref.c[:, -1])))
        _record(
            rows,
            f"DECAY_ASYM_N{N_s}",
            "unforced_decay",
            "cheb_sat",
            N_s,
            1e-12,
            1e-14,
            "decay_rate_asym",
            float(lam_meas),
            lam_asym_exact,
            float(abs_e),
            float(rel_e),
            1e-8,
            res.mass_rel_err,
            res.min_c,
            wall,
            extra_passed=(abs_e < 1e-8 and prof_diff < 1e-10),
            notes=f"fourier_Linf_diff={prof_diff:.2e}",
        )

    # ------------------------------------------------------------------
    # 4. Constant-flux forced quasisteady coefficient 1/4
    # ------------------------------------------------------------------
    q0_const = 0.05
    tau_qs = 1.0
    for N_s in (17, 33, 65):
        t0 = time.perf_counter()
        res = solve_prescribed_flux(
            (0.0, tau_qs),
            1.0,
            q0_const,
            q0_const,
            domain="tau",
            N_s=N_s,
            t_eval=np.array([0.0, tau_qs]),
            rtol=1e-12,
            atol=1e-14,
        )
        wall = time.perf_counter() - t0
        coeff_meas = (res.c_mid[-1] - res.c_plus[-1]) / q0_const
        abs_e = abs(coeff_meas - 0.25)
        rel_e = abs_e / 0.25
        _record(
            rows,
            f"QS_CONST_FLUX_N{N_s}",
            "quasisteady_forcing",
            "cheb_sat",
            N_s,
            1e-12,
            1e-14,
            "qs_coeff_1_over_4",
            float(coeff_meas),
            0.25,
            float(abs_e),
            float(rel_e),
            1e-10,
            res.mass_rel_err,
            res.min_c,
            wall,
        )

    t0 = time.perf_counter()
    f_const = solve_duhamel_prescribed(
        np.array([0.0, tau_qs]), 1.0, q0_const, q0_const, N_c=2000, N_odd=16
    )
    wall = time.perf_counter() - t0
    c_f0 = (f_const.c_mid[-1] - f_const.c_plus[-1]) / q0_const
    _record(
        rows,
        "QS_CONST_FLUX_FOURIER_2000",
        "quasisteady_forcing",
        "fourier_duhamel",
        2000,
        0.0,
        0.0,
        "qs_coeff_1_over_4",
        float(c_f0),
        0.25,
        float(abs(c_f0 - 0.25)),
        float(abs(c_f0 - 0.25) / 0.25),
        1e-4,
        f_const.mass_rel_err,
        f_const.min_c,
        wall,
        notes="Pure Fourier truncation O(1/N_c) at wall without tail correction",
    )

    # ------------------------------------------------------------------
    # 5. Linear-ramp forced quasisteady coefficient -1/192
    # ------------------------------------------------------------------
    q0_r, q1_r = 0.02, 0.05
    exact_c1 = -1.0 / 192.0
    for N_s in (17, 33, 65):
        t0 = time.perf_counter()
        res = solve_prescribed_flux(
            (0.0, tau_qs),
            1.0,
            lambda tau: q0_r + q1_r * tau,
            lambda tau: q0_r + q1_r * tau,
            domain="tau",
            N_s=N_s,
            t_eval=np.array([0.0, tau_qs]),
            rtol=1e-12,
            atol=1e-14,
        )
        wall = time.perf_counter() - t0
        qw_end = q0_r + q1_r * tau_qs
        coeff1_meas = ((res.c_mid[-1] - res.c_plus[-1]) - 0.25 * qw_end) / q1_r
        abs_e = abs(coeff1_meas - exact_c1)
        rel_e = abs_e / abs(exact_c1)
        _record(
            rows,
            f"QS_RAMP_FLUX_N{N_s}",
            "quasisteady_forcing",
            "cheb_sat",
            N_s,
            1e-12,
            1e-14,
            "qs_coeff_minus_1_over_192",
            float(coeff1_meas),
            exact_c1,
            float(abs_e),
            float(rel_e),
            1e-10,
            res.mass_rel_err,
            res.min_c,
            wall,
        )

    # Also verify Chebyshev DAE mode on linear ramp at N_s=33 (compatible IC at tau=0)
    t0 = time.perf_counter()
    res_dae = solve_prescribed_flux(
        (0.0, tau_qs),
        lambda s: 1.0 - q0_r * (s**2 - 1.0 / 12.0),
        lambda tau: q0_r + q1_r * tau,
        lambda tau: q0_r + q1_r * tau,
        domain="tau",
        N_s=33,
        t_eval=np.array([0.0, tau_qs]),
        rtol=1e-12,
        atol=1e-14,
        bc_mode="dae",
    )
    wall = time.perf_counter() - t0
    qw_end = q0_r + q1_r * tau_qs
    c1_dae = ((res_dae.c_mid[-1] - res_dae.c_plus[-1]) - 0.25 * qw_end) / q1_r
    _record(
        rows,
        "QS_RAMP_FLUX_DAE_N33",
        "quasisteady_forcing",
        "cheb_dae",
        33,
        1e-12,
        1e-14,
        "qs_coeff_minus_1_over_192",
        float(c1_dae),
        exact_c1,
        float(abs(c1_dae - exact_c1)),
        float(abs(c1_dae - exact_c1) / abs(exact_c1)),
        1e-10,
        res_dae.mass_rel_err,
        res_dae.min_c,
        wall,
    )

    # ------------------------------------------------------------------
    # 6. Constant-thickness Ward-Tordai analytical uptake (early Henry + erfcx)
    # ------------------------------------------------------------------
    wt_params = FrumkinParams(Pe_perp=1e4, C=0.01, La=1.0, Bi=1e3, A_a=0.0, A_d=0.0)
    t_wt = 1.0
    theta_wt_early = 4.0 * wt_params.C * np.sqrt(t_wt / (np.pi * wt_params.Pe_perp))
    tau_D_wt = wt_params.Pe_perp * (wt_params.La / (2.0 * wt_params.C)) ** 2
    theta_wt_erfcx = wt_params.La * (1.0 - erfcx(np.sqrt(t_wt / tau_D_wt)))
    for N_s in (17, 33, 65, 129):
        t0 = time.perf_counter()
        res = solve_robin(
            (0.0, t_wt),
            wt_params,
            c0=1.0,
            h=1.0,
            N_s=N_s,
            rtol=1e-10,
            atol=1e-12,
        )
        wall = time.perf_counter() - t0
        th_meas = float(res.theta_plus[-1])
        rel_early = abs(th_meas - theta_wt_early) / theta_wt_early
        rel_erfcx = abs(th_meas - theta_wt_erfcx) / theta_wt_erfcx
        tol_early = 5e-3 if N_s == 17 else 3e-4
        _record(
            rows,
            f"WARD_TORDAI_HENRY_N{N_s}",
            "ward_tordai",
            "cheb_sat",
            N_s,
            1e-10,
            1e-12,
            "theta_plus_vs_4Csqrt(t/piPe)",
            th_meas,
            float(theta_wt_early),
            float(abs(th_meas - theta_wt_early)),
            float(rel_early),
            tol_early,
            res.mass_rel_err,
            res.min_c,
            wall,
            notes=f"rel_err_vs_erfcx={rel_erfcx:.3e}",
        )

    # Finite-tau_D Henry erfcx benchmark
    wt2_params = FrumkinParams(Pe_perp=1e4, C=0.25, La=0.2, Bi=2e3, A_a=0.0, A_d=0.0)
    t_wt2 = 5.0
    tau_D2 = wt2_params.Pe_perp * (wt2_params.La / (2.0 * wt2_params.C)) ** 2
    theta_wt2_erfcx = wt2_params.La * (1.0 - erfcx(np.sqrt(t_wt2 / tau_D2)))
    for N_s in (17, 33, 65):
        t0 = time.perf_counter()
        res = solve_robin(
            (0.0, t_wt2), wt2_params, c0=1.0, h=1.0, N_s=N_s, rtol=1e-10, atol=1e-12
        )
        wall = time.perf_counter() - t0
        th_meas = float(res.theta_plus[-1])
        abs_e = abs(th_meas - theta_wt2_erfcx)
        rel_e = abs_e / theta_wt2_erfcx
        tol_wt2 = 5e-3 if N_s == 17 else 2e-3
        _record(
            rows,
            f"WARD_TORDAI_ERFCX_N{N_s}",
            "ward_tordai",
            "cheb_sat",
            N_s,
            1e-10,
            1e-12,
            "theta_plus_vs_erfcx",
            th_meas,
            float(theta_wt2_erfcx),
            float(abs_e),
            float(rel_e),
            tol_wt2,
            res.mass_rel_err,
            res.min_c,
            wall,
        )

    # ------------------------------------------------------------------
    # 7. Coupled Two-Sided Nonlinear Frumkin-Langmuir Robin + Thinning h(t)
    #    Spatial refinement (17, 33, 65 vs 129), Temporal refinement,
    #    Asymmetry (alpha=1.0, 0.3, 0.0), and Fourier cross-check
    # ------------------------------------------------------------------
    h_thin = lambda t: 1.0 / (1.0 + 0.5 * t)
    dh_thin = lambda t: -0.5 / (1.0 + 0.5 * t) ** 2
    t_end_nl = 10.0

    for label, alpha_m in (("SYM_A1", 1.0), ("ASYM_A03", 0.3), ("ONESIDED_A0", 0.0)):
        nl_params = FrumkinParams(
            Pe_perp=1e4,
            C=0.5,
            La=2.0,
            Bi=10.0,
            A_a=0.0,
            A_d=2.0,
            alpha_plus=1.0,
            alpha_minus=alpha_m,
            stretching_dilution=True,
        )
        # High-resolution Chebyshev N_s=129 reference
        t0 = time.perf_counter()
        ref_cheb = solve_robin(
            (0.0, t_end_nl),
            nl_params,
            c0=1.0,
            h=h_thin,
            dh_dt=dh_thin,
            N_s=129,
            rtol=1e-12,
            atol=1e-14,
        )
        wall_ref = time.perf_counter() - t0

        # Independent Fourier spectral cross-check (N_c=N_odd=128)
        t0 = time.perf_counter()
        ref_four = solve_fourier_robin(
            (0.0, t_end_nl),
            nl_params,
            c0=1.0,
            h=h_thin,
            dh_dt=dh_thin,
            N_c=128,
            N_odd=128,
            s_eval=ref_cheb.s,
            rtol=1e-10,
            atol=1e-12,
            tail_correction=True,
        )
        wall_four = time.perf_counter() - t0
        four_th_err = abs(float(ref_four.theta_plus[-1] - ref_cheb.theta_plus[-1]))
        four_cb_err = abs(float(ref_four.c_bar[-1] - ref_cheb.c_bar[-1]))
        _record(
            rows,
            f"NL_FOURIER_XCHECK_{label}",
            "nonlinear_robin_thinning",
            "fourier_robin_128",
            128,
            1e-10,
            1e-12,
            "theta_plus_vs_cheb129",
            float(ref_four.theta_plus[-1]),
            float(ref_cheb.theta_plus[-1]),
            four_th_err,
            four_th_err / max(float(ref_cheb.theta_plus[-1]), 1e-30),
            1e-6,
            ref_four.mass_rel_err,
            ref_four.min_c,
            wall_four,
            extra_passed=(four_cb_err < 1e-6 and (alpha_m != 0.0 or np.max(np.abs(ref_four.q_minus)) == 0.0)),
            notes=f"c_bar_diff={four_cb_err:.3e}; max|q-|={np.max(np.abs(ref_four.q_minus)):.2e}",
        )

        # Spatial refinement N_s in {17, 33, 65}
        for N_s in (17, 33, 65):
            t0 = time.perf_counter()
            res = solve_robin(
                (0.0, t_end_nl),
                nl_params,
                c0=1.0,
                h=h_thin,
                dh_dt=dh_thin,
                N_s=N_s,
                rtol=1e-10,
                atol=1e-12,
            )
            wall = time.perf_counter() - t0
            th_err = abs(float(res.theta_plus[-1] - ref_cheb.theta_plus[-1]))
            cb_err = abs(float(res.c_bar[-1] - ref_cheb.c_bar[-1]))
            # Interpolate Chebyshev N_s=129 onto N_s nodes to measure full profile L_inf
            prof_ref = barycentric_eval(chebyshev_lobatto_operators(129), ref_cheb.c[:, -1], res.s)
            prof_err = float(np.max(np.abs(res.c[:, -1] - prof_ref)))
            tol_sp = 1e-4 if N_s == 17 else (1e-7 if N_s == 33 else 1e-9)
            _record(
                rows,
                f"NL_SPATIAL_{label}_N{N_s}",
                "spatial_refinement",
                "cheb_sat",
                N_s,
                1e-10,
                1e-12,
                "theta_plus_vs_N129",
                float(res.theta_plus[-1]),
                float(ref_cheb.theta_plus[-1]),
                th_err,
                th_err / max(float(ref_cheb.theta_plus[-1]), 1e-30),
                tol_sp,
                res.mass_rel_err,
                res.min_c,
                wall,
                extra_passed=(prof_err <= tol_sp and cb_err <= tol_sp),
                notes=f"c_bar_err={cb_err:.2e}; prof_Linf={prof_err:.2e}; ref_wall={wall_ref:.2f}s",
            )

        # Temporal refinement on ASYM_A03 at N_s = 65
        if label == "ASYM_A03":
            for rt, at in ((1e-6, 1e-8), (1e-8, 1e-10), (1e-10, 1e-12), (1e-12, 1e-14)):
                t0 = time.perf_counter()
                res_t = solve_robin(
                    (0.0, t_end_nl),
                    nl_params,
                    c0=1.0,
                    h=h_thin,
                    dh_dt=dh_thin,
                    N_s=65,
                    rtol=rt,
                    atol=at,
                )
                wall = time.perf_counter() - t0
                th_err = abs(float(res_t.theta_plus[-1] - ref_cheb.theta_plus[-1]))
                _record(
                    rows,
                    f"NL_TEMPORAL_{label}_rt{rt:.0e}",
                    "temporal_refinement",
                    "cheb_sat",
                    65,
                    rt,
                    at,
                    "theta_plus_vs_N129_tight",
                    float(res_t.theta_plus[-1]),
                    float(ref_cheb.theta_plus[-1]),
                    th_err,
                    th_err / max(float(ref_cheb.theta_plus[-1]), 1e-30),
                    max(rt * 100.0, 1e-9),
                    res_t.mass_rel_err,
                    res_t.min_c,
                    wall,
                    mass_tol=max(1e-12, rt * 1e-2),
                    notes=f"nfev={res_t.nfev}; njev={res_t.njev}",
                )

    # ------------------------------------------------------------------
    # 8. Stiff supra-CMC monomer-clamping + high-Pe_perp stress test
    # ------------------------------------------------------------------
    cmc_params = FrumkinParams(
        Pe_perp=3e4,
        C=0.05,
        La=5.0,
        Bi=20.0,
        A_a=0.0,
        A_d=1.5,
        c_cmc_ratio=0.5,
        alpha_plus=1.0,
        alpha_minus=0.5,
        stretching_dilution=True,
    )
    t0 = time.perf_counter()
    res_cmc_ref = solve_robin(
        (0.0, 10.0),
        cmc_params,
        c0=1.0,
        h=lambda t: 1.0 / (1.0 + t),
        dh_dt=lambda t: -1.0 / (1.0 + t) ** 2,
        N_s=129,
        rtol=1e-11,
        atol=1e-13,
    )
    _ = time.perf_counter() - t0
    for N_s in (33, 65):
        t0 = time.perf_counter()
        res_cmc = solve_robin(
            (0.0, 10.0),
            cmc_params,
            c0=1.0,
            h=lambda t: 1.0 / (1.0 + t),
            dh_dt=lambda t: -1.0 / (1.0 + t) ** 2,
            N_s=N_s,
            rtol=1e-10,
            atol=1e-12,
        )
        wall = time.perf_counter() - t0
        th_err = abs(float(res_cmc.theta_plus[-1] - res_cmc_ref.theta_plus[-1]))
        _record(
            rows,
            f"STIFF_CMC_Pe3e4_N{N_s}",
            "stiff_cmc_positivity",
            "cheb_sat",
            N_s,
            1e-10,
            1e-12,
            "theta_plus_vs_N129",
            float(res_cmc.theta_plus[-1]),
            float(res_cmc_ref.theta_plus[-1]),
            th_err,
            th_err / max(float(res_cmc_ref.theta_plus[-1]), 1e-30),
            1e-5 if N_s == 33 else 1e-7,
            res_cmc.mass_rel_err,
            res_cmc.min_c,
            wall,
            notes=f"c_plus_end={res_cmc.c_plus[-1]:.4f}; tau_end={res_cmc.tau[-1]:.4f}",
        )

    out_csv = THIS_DIR.parent / "_reproduced_outputs" / "smoke_tests.csv"
    out_csv.parent.mkdir(exist_ok=True)
    fieldnames = list(rows[0].keys())
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)

    n_total = len(rows)
    n_pass = sum(1 for r in rows if r["status"] == "PASS")
    n_fail = n_total - n_pass
    print(f"C01 Smoke Suite: {n_pass}/{n_total} PASS, {n_fail} FAIL -> {out_csv}")
    for r in rows:
        print(
            f"  [{r['status']}] {r['test_id']:30s} | meas={r['measured_val']} | "
            f"ref={r['reference_val']} | abs={r['abs_err']} | rel={r['rel_err']} | "
            f"mass={r['mass_rel_err']} | min_c={r['min_c']}"
        )
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    sys.exit(run_all())
