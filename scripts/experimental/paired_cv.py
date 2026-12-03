"""Paired five-fold video cross-validation and chain-length holdouts for Figure 10b,c."""
import json
import math

from reanalyse_630 import parse_archive, RAW_ZIP, SNS_JSON, REF_21_CSV, OUT_DIR
import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from src.solver.similarity_bvp import eta_f_soluble_linear


def run():
    constants = json.loads(SNS_JSON.read_text(encoding="utf-8"))
    cases, points, counts = parse_archive(RAW_ZIP, constants)
    assert counts["n_videos"] == 630 and counts["n_points"] == 12690
    case_ids = (points.conc_level + "/" + points.surfactant).to_numpy(dtype=str)
    vid_ids = points.video_number.to_numpy(dtype=int)
    t_ms = points.time_ms.to_numpy(dtype=float)
    r_mm = points.radius_mm.to_numpy(dtype=float)
    OUT_DIR.mkdir(exist_ok=True, parents=True)

    def fit_and_eval_window(t_min: float) -> dict:
        per_vid_sqerr = {"A_sqrt_t": [], "A_t_alpha": [], "r0_A_sqrt_t": [], "A_sqrt_t_minus_t0": []}
        per_vid_n = []
        per_vid_case = []
        unique_cases = np.unique(case_ids)
        for cid in unique_cases:
            cmask = (case_ids == cid) & (t_ms >= t_min)
            vids = np.sort(np.unique(vid_ids[cmask]))
            folds = np.array_split(vids, 5)
            for fold_vids in folds:
                test_set = set(int(v) for v in fold_vids)
                tr_mask = cmask & (~np.isin(vid_ids, list(test_set)))
                t_tr, r_tr = t_ms[tr_mask], r_mm[tr_mask]
                if len(t_tr) < 10:
                    continue
                sq_tr = np.sqrt(t_tr)
                A0 = float(np.dot(sq_tr, r_tr) / max(np.dot(sq_tr, sq_tr), 1e-12))
                X1 = np.column_stack([np.ones_like(sq_tr), sq_tr])
                c1, *_ = np.linalg.lstsq(X1, r_tr, rcond=None)
                res_al = least_squares(
                    lambda p: p[0] * (t_tr ** p[1]) - r_tr,
                    x0=[A0, 0.5], bounds=([0.0, 0.05], [50.0, 1.5]),
                )
                A_al, al = float(res_al.x[0]), float(res_al.x[1])
                t0_hi = max(float(np.min(t_tr)) - 1e-3, -2.0)
                res_t0 = least_squares(
                    lambda p: p[0] * np.sqrt(np.maximum(t_tr - p[1], 1e-6)) - r_tr,
                    x0=[A0, min(0.0, t0_hi - 0.05)],
                    bounds=([0.0, -3.0], [50.0, min(t_min - 1e-3, t0_hi)]),
                )
                A_t0, t0_fit = float(res_t0.x[0]), float(res_t0.x[1])

                for v in fold_vids:
                    vm = cmask & (vid_ids == v)
                    tv, rv = t_ms[vm], r_mm[vm]
                    if len(tv) == 0:
                        continue
                    per_vid_n.append(len(tv))
                    per_vid_case.append(cid)
                    per_vid_sqerr["A_sqrt_t"].append(float(np.sum((A0 * np.sqrt(tv) - rv) ** 2)))
                    per_vid_sqerr["r0_A_sqrt_t"].append(float(np.sum((c1[0] + c1[1] * np.sqrt(tv) - rv) ** 2)))
                    per_vid_sqerr["A_t_alpha"].append(float(np.sum((A_al * (tv ** al) - rv) ** 2)))
                    per_vid_sqerr["A_sqrt_t_minus_t0"].append(float(np.sum((A_t0 * np.sqrt(np.maximum(tv - t0_fit, 1e-6)) - rv) ** 2)))

        n_arr = np.array(per_vid_n, dtype=np.float64)
        N_vid = len(n_arr)
        sq = {k: np.array(v, dtype=np.float64) for k, v in per_vid_sqerr.items()}
        rmses = {k: float(np.sqrt(np.sum(v) / np.sum(n_arr))) for k, v in sq.items()}

        rng = np.random.default_rng(20261127)
        idx_boot = rng.integers(0, N_vid, size=(2000, N_vid))
        denom = np.sum(n_arr[idx_boot], axis=1)
        b_rmse = {k: np.sqrt(np.sum(v[idx_boot], axis=1) / denom) for k, v in sq.items()}
        pairs = [
            ("A_sqrt_t_minus_t0_minus_A_t_alpha", "A_sqrt_t_minus_t0", "A_t_alpha"),
            ("r0_A_sqrt_t_minus_A_t_alpha", "r0_A_sqrt_t", "A_t_alpha"),
            ("A_sqrt_t_minus_t0_minus_r0_A_sqrt_t", "A_sqrt_t_minus_t0", "r0_A_sqrt_t"),
            ("A_sqrt_t_minus_t0_minus_A_sqrt_t", "A_sqrt_t_minus_t0", "A_sqrt_t"),
        ]
        paired_ci = {}
        for pname, m1, m2 in pairs:
            diff = b_rmse[m1] - b_rmse[m2]
            paired_ci[pname] = {
                "point_diff_mm": rmses[m1] - rmses[m2],
                "ci95_lo_mm": float(np.percentile(diff, 2.5)),
                "ci95_hi_mm": float(np.percentile(diff, 97.5)),
                "p_m1_better": float(np.mean(diff < 0.0)),
            }

        # Stratified breakdown by surfactant chain length
        case_arr = np.array(per_vid_case)
        by_surf = {}
        for sname in ("S8S", "S9S", "S10S", "S11S", "S12S", "S13S", "S14S"):
            sm = np.array([c.endswith("/" + sname) for c in case_arr])
            if np.any(sm):
                by_surf[sname] = {
                    k: float(np.sqrt(np.sum(sq[k][sm]) / np.sum(n_arr[sm])))
                    for k in sq
                }
        return {
            "t_min_ms": t_min,
            "n_videos": N_vid,
            "n_points": int(np.sum(n_arr)),
            "cv_rmse_mm": rmses,
            "paired_bootstrap_ci": paired_ci,
            "by_surfactant_rmse_mm": by_surf,
        }

    win_results = [fit_and_eval_window(tm) for tm in (0.5, 1.0, 1.5)]

    static = pd.read_csv(REF_21_CSV, usecols=["conc_level","surfactant","Lambda_d"])
    merged = cases.merge(static, on=["conc_level","surfactant"], validate="one_to_one")
    gc = constants["global_constants"]
    hi, rd = float(gc["hi_m"]), float(gc["rd_m"])
    length = (hi * rd * rd) ** (1.0 / 3.0)
    rows = []
    for case in merged.itertuples(index=False):
        ds = case.delta_sigma_0_meas_mNm * 1e-3
        speed = math.sqrt(max(ds,1e-6)/(997.0*hi))
        reynolds = 997.0*speed*length/9.0e-4
        predicted = eta_f_soluble_linear(M=1.0, Re=reynolds, Lambda_d=case.Lambda_d, convention="prl")
        rows.append(dict(conc_level=case.conc_level, surfactant=case.surfactant,
                         n_carbon=case.n_carbon, Lambda_d=case.Lambda_d, Re_0=reynolds,
                         eta_exp=case.eta_f_exp_measured, eta_bvp=float(predicted["eta_f"])))
    case_rows_21 = rows
    df21 = pd.DataFrame(case_rows_21)
    y = df21["eta_exp"].to_numpy(dtype=np.float64)
    y_bvp = df21["eta_bvp"].to_numpy(dtype=np.float64)
    log_ld = np.log(np.maximum(df21["Lambda_d"].to_numpy(dtype=np.float64), 1e-12))
    nc_arr = df21["n_carbon"].to_numpy(dtype=int)
    cl_arr = df21["conc_level"].astype(str).to_numpy()

    def eval_split(groups: np.ndarray) -> dict:
        pred = {
            "M0_BVP_zero_param": y_bvp.copy(),
            "M1_scale_BVP": np.zeros_like(y),
            "M2_logLd_BVP": np.zeros_like(y),
            "M3_powerlaw_Ld": np.zeros_like(y),
        }
        for g in np.unique(groups):
            te = (groups == g)
            tr = ~te
            c0 = float(np.dot(y_bvp[tr], y[tr]) / max(np.dot(y_bvp[tr], y_bvp[tr]), 1e-12))
            pred["M1_scale_BVP"][te] = c0 * y_bvp[te]
            Xtr = np.column_stack([y_bvp[tr], y_bvp[tr] * log_ld[tr]])
            beta, *_ = np.linalg.lstsq(Xtr, y[tr], rcond=None)
            Xte = np.column_stack([y_bvp[te], y_bvp[te] * log_ld[te]])
            pred["M2_logLd_BVP"][te] = Xte @ beta
            # Log-linear regression on log(eta) vs log(Lambda_d)
            Xtr3 = np.column_stack([np.ones(np.sum(tr)), log_ld[tr]])
            b3, *_ = np.linalg.lstsq(Xtr3, np.log(y[tr]), rcond=None)
            Xte3 = np.column_stack([np.ones(np.sum(te)), log_ld[te]])
            pred["M3_powerlaw_Ld"][te] = np.exp(Xte3 @ b3)
        res_map = {}
        for mname, yp in pred.items():
            err = yp - y
            rel = np.abs(err) / np.maximum(y, 1e-12)
            res_map[mname] = {
                "rmse_eta": float(np.sqrt(np.mean(err ** 2))),
                "mae_eta": float(np.mean(np.abs(err))),
                "median_rel_err_pct": float(100.0 * np.median(rel)),
                "max_rel_err_pct": float(100.0 * np.max(rel)),
                "by_surfactant_mean_rel_pct": {
                    f"S{c}S": float(100.0 * np.mean(rel[nc_arr == c])) for c in sorted(np.unique(nc_arr))
                },
                "by_surfactant_mean_signed_err": {
                    f"S{c}S": float(np.mean(err[nc_arr == c])) for c in sorted(np.unique(nc_arr))
                },
            }
        return res_map

    loco_direct = {
        "n_cases": len(df21),
        "LOCO_by_chain_length": eval_split(nc_arr),
        "LCCO_by_concentration": eval_split(cl_arr),
        "cases": case_rows_21,
    }

    out = {
        "seed": 20261127,
        "n_bootstrap": 2000,
        "resampling_unit": "video_trajectory",
        "window_paired_cv": win_results,
        "direct_loco_lcco_21cases": loco_direct,
    }
    (OUT_DIR / "e02_paired_bootstrap_loco.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    rows_e02 = []
    for wr in win_results:
        for pname, ci in wr["paired_bootstrap_ci"].items():
            rows_e02.append({
                "t_min_ms": wr["t_min_ms"],
                "n_videos": wr["n_videos"],
                "n_points": wr["n_points"],
                "rmse_A_sqrt_t_mm": wr["cv_rmse_mm"]["A_sqrt_t"],
                "rmse_A_t_alpha_mm": wr["cv_rmse_mm"]["A_t_alpha"],
                "rmse_r0_A_sqrt_t_mm": wr["cv_rmse_mm"]["r0_A_sqrt_t"],
                "rmse_A_sqrt_t_minus_t0_mm": wr["cv_rmse_mm"]["A_sqrt_t_minus_t0"],
                "comparison": pname,
                "diff_mm": ci["point_diff_mm"],
                "ci95_lo_mm": ci["ci95_lo_mm"],
                "ci95_hi_mm": ci["ci95_hi_mm"],
                "p_m1_better": ci["p_m1_better"],
            })
    pd.DataFrame(rows_e02).to_csv(OUT_DIR / "e02_paired_bootstrap_summary.csv", index=False)
    return out



if __name__ == "__main__":
    run()
    print(f"Paired cross-validation and holdout results written to {OUT_DIR}.")
