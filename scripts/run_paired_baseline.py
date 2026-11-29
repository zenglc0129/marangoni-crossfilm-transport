"""Canonical Paired L4 / L5 / L6 Baseline Pipeline (V5.1.1 Reconciled — Plan B).

Standalone, relative-path executable using ONLY archived solver modules, YAML/parameter
definitions, and reference 20-layer HDF5 thickness histories (never reads precomputed target tables).

Canonical L4 / L5 method (identical to archived `run_a02_predictions.py`):
  - L4 (a priori DA): solves Pe_perp=0 depth-averaged IMCE (`solve_imce`) from initial conditions,
    tracks Lagrangian parcel r_p(0) in {0.20, 0.40} via midpoint u, extracts h_DA(t),
    uniformly samples onto N_t = 2001 points over [0, t_end], and integrates closed 2-ODE +
    Fourier-Duhamel (`n_modes=80`, `n_sub=5`) to linear crossing delta(t_rec) = eps (0.05).
  - L5 (conditional on h_p): tracks r_p(0) in {0.20, 0.40} on the reference 20-layer PDE HDF5,
    extracts h_p(t), uniformly samples onto N_t = 2001 points over [0, t_end], and integrates the
    identical closed 2-ODE + Fourier-Duhamel (`n_modes=80`, `n_sub=5`) to linear crossing eps = 0.05.
  - L6 (a priori Nz_red=4, --nz-locked 4): evaluates `L6-DEV-04` and `L6-HOLD-01..04` either from
    freshly executed from-IC 4-layer simulations (`--recompute-l6`) or archived L6 HDF5 fields.
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse
import json
import math
import sys
import tempfile
import time
from pathlib import Path

import h5py
import numpy as np
import pandas as pd


def _setup_imports(bundle_root: Path):
    """Support either full repo root (with src.solver.*) or archive bundle (with code/solvers/*)."""
    if (bundle_root / "src" / "solver" / "imce_solver.py").exists():
        if str(bundle_root) not in sys.path:
            sys.path.insert(0, str(bundle_root))
        from src.solver.imce_solver import solve_imce
        import src.solver.similarity_bvp  # noqa: F401
        l6_dir = bundle_root / "src" / "solver"
        if str(l6_dir) not in sys.path:
            sys.path.insert(0, str(l6_dir))
        import l6_solver
        return solve_imce, l6_solver
    solvers_dir = bundle_root / "code" / "solvers"
    if solvers_dir.exists():
        # Create a thin in-memory shim package `src.solver` so archived modules using `from src.solver...` resolve cleanly offline.
        import types
        pkg_src = sys.modules.setdefault("src", types.ModuleType("src"))
        pkg_solver = sys.modules.setdefault("src.solver", types.ModuleType("src.solver"))
        pkg_src.solver = pkg_solver
        pkg_solver.__path__ = [str(solvers_dir)]
        if str(solvers_dir) not in sys.path:
            sys.path.insert(0, str(solvers_dir))
        from src.solver.imce_solver import solve_imce
        import l6_solver
        return solve_imce, l6_solver
    raise FileNotFoundError(f"Cannot locate solvers under bundle_root={bundle_root}")


def run_closed_2ode_duhamel(
    t_grid: np.ndarray,
    h_arr: np.ndarray,
    pe_perp: float,
    bi: float,
    cap_c: float,
    la: float,
    af: float = 1.787,
    aa: float = 0.0,
    ic_c0: float = 1.0,
    ic_theta0: float = 0.0,
    n_modes: int = 80,
) -> dict:
    """Closed 2-ODE (c_bar, theta) + Robin subsurface closure + Fourier-Duhamel modal solver (verbatim from run_a02_predictions.py)."""
    ad = af + aa
    nt = len(t_grid)
    cbar = np.empty(nt, dtype=np.float64)
    theta = np.empty(nt, dtype=np.float64)
    delta_pred = np.empty(nt, dtype=np.float64)

    cbar[0] = ic_c0
    theta[0] = ic_theta0
    delta_pred[0] = 0.0

    n_arr = np.arange(1, n_modes + 1, dtype=np.float64)
    lam_n = 4.0 * (np.pi * n_arr) ** 2
    sgn_n = (-1.0) ** n_arr
    w_diff = 1.0 - sgn_n
    a_n = np.zeros(n_modes, dtype=np.float64)

    def _solve_qs_flux(cb: float, th: float, hv: float) -> float:
        k_ads = la * (1.0 - th) * math.exp(-aa * th)
        k_des = th * math.exp(-ad * th)
        alp = (pe_perp * bi * hv) / (12.0 * cap_c)
        cs = max(0.0, (cb + alp * k_des) / (1.0 + alp * k_ads))
        return (pe_perp * bi * hv / (2.0 * cap_c)) * (k_ads * cs - k_des)

    for k in range(nt - 1):
        dt = float(t_grid[k + 1] - t_grid[k])
        ha = max(float(h_arr[k]), 1e-10)
        hb = max(float(h_arr[k + 1]), 1e-10)
        h_mid = 0.5 * (ha + hb)
        gamma_s = ((1.0 / hb) - (1.0 / ha)) / ((1.0 / h_mid) * dt)

        n_sub = 5
        dt_s = dt / n_sub
        cb_w, th_w = float(cbar[k]), float(theta[k])
        for s_i in range(n_sub):
            hs = ha + ((s_i + 0.5) / n_sub) * (hb - ha)
            k_ads = la * (1.0 - th_w) * math.exp(-aa * th_w)
            k_des = th_w * math.exp(-ad * th_w)
            alp = (pe_perp * bi * hs) / (12.0 * cap_c)
            rate_cb = (bi / (cap_c * hs)) * (k_ads / (1.0 + alp * k_ads))
            src_cb = (bi / (cap_c * hs)) * (k_des / (1.0 + alp * k_ads))
            cb_new = (cb_w + dt_s * src_cb) / (1.0 + dt_s * rate_cb)

            qw_mid = _solve_qs_flux(0.5 * (cb_w + cb_new), th_w, hs)
            cs_mid = max(0.0, (0.5 * (cb_w + cb_new) + alp * k_des) / (1.0 + alp * k_ads))
            k_ads_f = la * math.exp(-aa * th_w) * cs_mid
            k_des_f = math.exp(-ad * th_w)
            th_new = (th_w + dt_s * bi * k_ads_f) / (1.0 + dt_s * (gamma_s + bi * (k_ads_f + k_des_f)))
            th_new = min(max(th_new, 0.0), 1.0 - 1e-14)
            cb_w, th_w = cb_new, th_new

            dtau_s = dt_s / (pe_perp * hs * hs)
            a_n = a_n * np.exp(-lam_n * dtau_s) - (4.0 * sgn_n * qw_mid / lam_n) * (-np.expm1(-lam_n * dtau_s))

        cbar[k + 1] = cb_w
        theta[k + 1] = th_w
        delta_pred[k + 1] = abs(float(np.dot(a_n, w_diff))) / max(cb_w, 1e-12)

    return {"t": t_grid, "c_bar": cbar, "theta": theta, "delta": delta_pred}


def _interp_crossing_linear(t: np.ndarray, val: np.ndarray, eps: float = 0.05) -> float:
    pk = int(np.argmax(val))
    if float(val[pk]) <= eps:
        return 0.0
    idxs = np.where((np.arange(len(val)) > pk) & (val < eps))[0]
    if len(idxs) == 0:
        return math.nan
    i1 = int(idxs[0])
    i0 = i1 - 1
    return float(t[i0] + (eps - val[i0]) * (t[i1] - t[i0]) / (val[i1] - val[i0]))


def _extract_h5_parcel(h5_path: Path, r0: float) -> dict:
    with h5py.File(h5_path, "r") as f:
        r = f["r_centers"][:]
        t1d = f["snap_1d_t"][:] if "snap_1d_t" in f else f["t"][:]
        h_h = f["h_hist"][:]
        u_h = f["u_hist"][:]
        cb_h = f["cbar_hist"][:]
        th_h = f["theta_hist"][:]
        cs_h = f["cs_hist"][:]
        cm_h = f["cmid_hist"][:]
        wall_s = float(f.attrs.get("runtime_s", math.nan))
    rp = np.zeros_like(t1d)
    rp[0] = r0
    for k in range(len(t1d) - 1):
        um = np.interp(rp[k], r, 0.5 * (u_h[:, k] + u_h[:, k + 1]))
        rp[k + 1] = min(rp[k] + um * (t1d[k + 1] - t1d[k]), r[-1])
    hp = np.array([np.interp(rp[k], r, h_h[:, k]) for k in range(len(t1d))])
    cbp = np.array([np.interp(rp[k], r, cb_h[:, k]) for k in range(len(t1d))])
    thp = np.array([np.interp(rp[k], r, th_h[:, k]) for k in range(len(t1d))])
    csp = np.array([np.interp(rp[k], r, cs_h[:, k]) for k in range(len(t1d))])
    cmp = np.array([np.interp(rp[k], r, cm_h[:, k]) for k in range(len(t1d))])
    delta_p = np.abs(cmp - csp) / np.maximum(cbp, 1e-12)
    return {"t": t1d, "hp": hp, "cbp": cbp, "thp": thp, "delta": delta_p, "runtime_s": wall_s}


def run_paired_pipeline(
    bundle_root: Path,
    ref_h5_map: dict[str, Path],
    l6_h5_map: dict[str, Path] | None = None,
    recompute_l6: bool = False,
    work_dir: Path | None = None,
) -> tuple[pd.DataFrame, dict]:
    t0 = time.perf_counter()
    solve_imce, l6_solver = _setup_imports(bundle_root)

    # 1. Solve the 4 canonical depth-averaged (Pe_perp=0) IMCE simulations matching run_a02_predictions.py
    t_eval_200 = np.unique(np.concatenate([
        np.linspace(0.0, 2.0, 41),
        np.linspace(2.0, 20.0, 73),
        np.linspace(20.0, 60.0, 41),
        np.linspace(60.0, 200.0, 35),
    ]))
    t_eval_300 = np.unique(np.concatenate([t_eval_200, np.linspace(200.0, 300.0, 21)]))

    da_specs = {
        "DA_j1_base": dict(j=1, M=1.0, Re=20.0, Bi=10.0, Lambda_d=0.05, La=2.0, A_F=1.787, N=400, R_max=180.0, t_end=200.0, ic_mode="bulk_only"),
        "DA_j1_Ld0p01": dict(j=1, M=1.0, Re=20.0, Bi=10.0, Lambda_d=0.01, La=2.0, A_F=1.787, N=450, R_max=240.0, t_end=200.0, ic_mode="bulk_only"),
        "DA_j0_base": dict(j=0, M=1.0, Re=20.0, Bi=10.0, Lambda_d=0.05, La=2.0, A_F=1.787, N=500, R_max=260.0, t_end=300.0, ic_mode="bulk_only"),
        "DA_j1_Bi0p2": dict(j=1, M=1.0, Re=20.0, Bi=0.2, Lambda_d=0.05, La=2.0, A_F=1.787, N=400, R_max=180.0, t_end=200.0, ic_mode="bulk_only"),
    }
    da_res = {}
    for key, spc in da_specs.items():
        t_ev = t_eval_300 if spc["t_end"] > 200.0 else t_eval_200
        res = solve_imce(
            M=spc["M"], Re=spc["Re"], Bi=spc["Bi"], Lambda_d=spc["Lambda_d"], La=spc["La"],
            A_F=spc["A_F"], j=spc["j"], N=spc["N"], R_max=spc["R_max"],
            t_span=(0.0, spc["t_end"]), t_eval=t_ev, ic_mode=spc["ic_mode"],
        )
        assert res["status"] == "ok" and not res["has_nan"]
        assert res["max_rel_mass_err_domain"] < 1e-10 and res["max_rel_surf_err"] < 1e-10
        da_res[key] = res

    # 2. Paired cases (1 dev + 4 holdout cases x 2 parcels = 10 rows; holdout = 8 checks)
    paired_cases = [
        ("L6-DEV-04", "dev", "S2A_pe_1e4", "DA_j1_base", 1, 1e4, 0.05, 10.0, 220.0),
        ("L6-HOLD-01", "holdout", "S2A_pe_3e4", "DA_j1_base", 1, 3e4, 0.05, 10.0, 220.0),
        ("L6-HOLD-02", "holdout", "RecA_Ld0p01_pe1e4", "DA_j1_Ld0p01", 1, 1e4, 0.01, 10.0, 240.0),
        ("L6-HOLD-03", "holdout", "RecB_j0_pe1e4", "DA_j0_base", 0, 1e4, 0.05, 10.0, 150.0),
        ("L6-HOLD-04", "holdout", "RecC_Bi0p2_pe1e4", "DA_j1_Bi0p2", 1, 1e4, 0.05, 0.2, 180.0),
    ]

    # Redirect l6_solver cleanly into isolated temp/work directory if recomputing L6 from ICs
    tmp_ctx = None
    if recompute_l6:
        if work_dir is None:
            tmp_ctx = tempfile.TemporaryDirectory()
            wroot = Path(tmp_ctx.name)
        else:
            wroot = work_dir
        (wroot / "l6").mkdir(parents=True, exist_ok=True)
        (wroot / "cfg").mkdir(parents=True, exist_ok=True)
        (wroot / "audit").mkdir(parents=True, exist_ok=True)
        (wroot / "audit" / "compute_budget.csv").write_text("run_id\n", encoding="utf-8")
        l6_solver.L6_DIR = wroot / "l6"
        l6_solver.CFG_DIR = wroot / "cfg"
        l6_solver.AUDIT_DIR = wroot / "audit"

    rows = []
    try:
        for l6_id, stg, ref_id, da_key, jv, pe, ld, bi, rmax_l6 in paired_cases:
            h5_ref = ref_h5_map[ref_id]
            cap_c = 2.0 / (2.0 * ld)
            if recompute_l6:
                params = dict(M=1.0, Re=20.0, Bi=bi, Lambda_d=ld, La=2.0, A_F=1.787, Pe_perp=pe, j=jv, Nr=256, Nz=20, R_max=rmax_l6, t_end=200.0)
                l6_meta = l6_solver.run_single_l6(l6_id, stg, 4, params, h5_ref)
                h5_l6 = l6_solver.L6_DIR / f"{l6_id}_Nz4.h5"
                wall_l6 = float(l6_meta["wall_s_L6"])
            else:
                assert l6_h5_map is not None
                h5_l6 = l6_h5_map[l6_id]
                wall_l6 = float(_extract_h5_parcel(h5_l6, 0.20)["runtime_s"])

            r_da = da_res[da_key]["grid"].r_centers
            t_da = da_res[da_key]["t"]
            h_da_m = da_res[da_key]["h"]
            u_da_m = da_res[da_key]["u"]
            cb_da_m = da_res[da_key]["c_hat"]
            th_da_m = da_res[da_key]["theta"]

            for r0 in (0.20, 0.40):
                par_r = _extract_h5_parcel(h5_ref, r0)
                t_ref = _interp_crossing_linear(par_r["t"], par_r["delta"], 0.05)

                # L4: closed 2-ODE + Duhamel on DA thickness history h_DA(t)
                rp_d = np.zeros_like(t_da)
                rp_d[0] = r0
                for k in range(len(t_da) - 1):
                    um = np.interp(rp_d[k], r_da, 0.5 * (u_da_m[:, k] + u_da_m[:, k + 1]))
                    rp_d[k + 1] = min(rp_d[k] + um * (t_da[k + 1] - t_da[k]), r_da[-1])
                hp_d = np.array([np.interp(rp_d[k], r_da, h_da_m[:, k]) for k in range(len(t_da))])
                tf_da = np.linspace(0.0, float(t_da[-1]), 2001)
                ode4 = run_closed_2ode_duhamel(
                    tf_da, np.interp(tf_da, t_da, hp_d), pe_perp=pe, bi=bi, cap_c=cap_c, la=2.0, af=1.787,
                    ic_c0=float(np.interp(r0, r_da, cb_da_m[:, 0])), ic_theta0=float(np.interp(r0, r_da, th_da_m[:, 0])), n_modes=80,
                )
                t_l4 = _interp_crossing_linear(ode4["t"], ode4["delta"], 0.05)

                # L5: identical closed 2-ODE + Duhamel on conditional reference PDE thickness history h_p(t)
                tf_r = np.linspace(0.0, float(par_r["t"][-1]), 2001)
                ode5 = run_closed_2ode_duhamel(
                    tf_r, np.interp(tf_r, par_r["t"], par_r["hp"]), pe_perp=pe, bi=bi, cap_c=cap_c, la=2.0, af=1.787,
                    ic_c0=float(par_r["cbp"][0]), ic_theta0=float(par_r["thp"][0]), n_modes=80,
                )
                t_l5 = _interp_crossing_linear(ode5["t"], ode5["delta"], 0.05)

                # L6: from-IC Nz_red=4 fields
                par_6 = _extract_h5_parcel(h5_l6, r0)
                t_l6 = _interp_crossing_linear(par_6["t"], par_6["delta"], 0.05)

                wall_ref = float(par_r["runtime_s"])
                rows.append({
                    "l6_run_id": l6_id,
                    "stage": stg,
                    "ref_case": ref_id,
                    "j": jv,
                    "Pe_perp": float(pe),
                    "Lambda_d": float(ld),
                    "C_cap": float(cap_c),
                    "Bi": float(bi),
                    "r0": float(r0),
                    "eps": 0.05,
                    "t_rec_ref_PDE": t_ref,
                    "t_rec_L4_apriori_DA": t_l4,
                    "t_rec_L5_cond_hp": t_l5,
                    "t_rec_L6_apriori_Nz4": t_l6,
                    "err_L4_pct": 100.0 * abs(t_l4 - t_ref) / t_ref,
                    "err_L5_pct": 100.0 * abs(t_l5 - t_ref) / t_ref,
                    "err_L6_pct": 100.0 * abs(t_l6 - t_ref) / t_ref,
                    "criterion_diff_ref_pct": 0.0,
                    "criterion_diff_L6_pct": 0.0,
                    "wall_s_L6": wall_l6,
                    "wall_s_ref_Nz20": wall_ref,
                    "wall_speedup_x": (wall_ref / wall_l6) if (math.isfinite(wall_ref) and wall_l6 > 0) else math.nan,
                    "normal_dof_reduction_x": 5.0,
                })
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()

    df = pd.DataFrame(rows)
    h = df[df["stage"] == "holdout"]
    hi = h[h["r0"] == 0.20]
    ho = h[h["r0"] == 0.40]

    def _stats(arr: np.ndarray) -> dict:
        return {
            "median": float(np.median(arr)),
            "iqr": float(np.percentile(arr, 75) - np.percentile(arr, 25)),
            "max": float(np.max(arr)),
            "min": float(np.min(arr)),
            "n_le_5pct": int(np.sum(arr <= 5.0)),
            "n_le_10pct": int(np.sum(arr <= 10.0)),
        }

    s_l4 = _stats(h["err_L4_pct"].to_numpy())
    s_l5 = _stats(h["err_L5_pct"].to_numpy())
    s_l6 = _stats(h["err_L6_pct"].to_numpy())
    summary = {
        "method": "Plan_B_archived_closed_loop_run_a02_predictions_exact",
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "n_rows": len(df),
        "n_holdout_checks": len(h),
        "L4": s_l4,
        "L5": s_l5,
        "L6": {
            **s_l6,
            "inner_median": float(np.median(hi["err_L6_pct"])),
            "outer_median": float(np.median(ho["err_L6_pct"])),
        },
        "L4_inner_median": float(np.median(hi["err_L4_pct"])),
        "L4_outer_median": float(np.median(ho["err_L4_pct"])),
        "L5_inner_median": float(np.median(hi["err_L5_pct"])),
        "L5_outer_median": float(np.median(ho["err_L5_pct"])),
        "L4_over_L6_ratio": float(s_l4["median"] / s_l6["median"]),
    }
    return df, summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle-root", type=Path, default=Path(__file__).resolve().parents[1])
    ap.add_argument("--out-csv", type=Path, default=None)
    ap.add_argument("--out-json", type=Path, default=None)
    ap.add_argument("--recompute-l6", action="store_true")
    args = ap.parse_args()

    root = args.bundle_root.resolve()
    if (root / "data" / "hdf5_key_benchmarks" / "l6_references").exists():
        # Archive bundle layout
        ref_dir = root / "data" / "hdf5_key_benchmarks" / "l6_references"
        l6_dir = root / "data" / "hdf5_key_benchmarks" / "l6_outputs"
        ref_map = {
            "S2A_pe_1e4": ref_dir / "S2A_pe_1e4.h5",
            "S2A_pe_3e4": ref_dir / "S2A_pe_3e4.h5",
            "RecA_Ld0p01_pe1e4": ref_dir / "RecA_Ld0p01_pe1e4.h5",
            "RecB_j0_pe1e4": ref_dir / "RecB_j0_pe1e4.h5",
            "RecC_Bi0p2_pe1e4": ref_dir / "RecC_Bi0p2_pe1e4.h5",
        }
        l6_map = {
            "L6-DEV-04": l6_dir / "L6-DEV-04_Nz4.h5",
            "L6-HOLD-01": l6_dir / "L6-HOLD-01_Nz4.h5",
            "L6-HOLD-02": l6_dir / "L6-HOLD-02_Nz4.h5",
            "L6-HOLD-03": l6_dir / "L6-HOLD-03_Nz4.h5",
            "L6-HOLD-04": l6_dir / "L6-HOLD-04_Nz4.h5",
        }
    else:
        # Full repo layout
        ref_map = {
            "S2A_pe_1e4": root / "data/simulations/omega_runs/S2A_pe_1e4.h5",
            "S2A_pe_3e4": root / "data/simulations/omega_runs/S2A_pe_3e4.h5",
            "RecA_Ld0p01_pe1e4": root / "research_omega_iv/results/recovery_runs/RecA_Ld0p01_pe1e4.h5",
            "RecB_j0_pe1e4": root / "research_omega_iv/results/recovery_runs/RecB_j0_pe1e4.h5",
            "RecC_Bi0p2_pe1e4": root / "research_omega_iv/results/recovery_runs/RecC_Bi0p2_pe1e4.h5",
        }
        l6_dir = root / "jfm_revision/simulations/reduced_order_L6"
        l6_map = {
            "L6-DEV-04": l6_dir / "L6-DEV-04_Nz4.h5",
            "L6-HOLD-01": l6_dir / "L6-HOLD-01_Nz4.h5",
            "L6-HOLD-02": l6_dir / "L6-HOLD-02_Nz4.h5",
            "L6-HOLD-03": l6_dir / "L6-HOLD-03_Nz4.h5",
            "L6-HOLD-04": l6_dir / "L6-HOLD-04_Nz4.h5",
        }

    df, summary = run_paired_pipeline(root, ref_map, l6_h5_map=l6_map, recompute_l6=args.recompute_l6)
    if args.out_csv is not None:
        args.out_csv.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(args.out_csv, index=False, float_format="%.6f")
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

