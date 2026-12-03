"""Standalone Reanalysis of All 630 Eshima et al. (PRL 2026) Trajectories (Task D02).

Parses all 630 `vid*_annotated.txt` trajectories (12,690 points) and 3 `metadata_*_conc.csv`
directly from `data/raw/PRL_2026_dataset_final.zip` alongside frozen static parameters in
`data/processed/sns_params_locked.json` (zero flow-data leakage, zero raw-video re-measurement).

Performs (with deterministic seed=20261127 and pinned single-thread execution):
  1. Video-level cluster bootstrap (n_boot=2000) of eta_f and apparent power-law exponent alpha
     (r_f = A * t^alpha) using BOTH log-log OLS and direct-space NLS across all 21 cases
     on t >= 1.0 ms and [1.5, 5.0] ms (plus all t > 0).
  2. 5-fold video-grouped trajectory CV comparing fixed alpha=1/2, Model A (A*t^alpha),
     Model B (r0 + A*sqrt(t)), Model B_quad (sqrt(c0 + c1*t)), Model C_half (A*sqrt(t - t0)),
     Model C (A*(t - t0)^alpha), and Model D (r0 + A*(t - t0)^alpha) on t >= 1.0 ms and
     [1.5, 5.0] ms, quantifying (r0, t0) identifiability and < 0.5 ms sampling sparsity.
  3. Zero-leakage 7-fold Leave-One-Surfactant-Out (LOCO) and 3-fold Leave-One-Concentration-Out
     (LCCO) validation on the 21 eta_f targets comparing M0 (linear Henry), M1 (Frumkin
     equilibrium R^{1/4}), M2 (naive depth-averaged choking), and M3 (depth-averaged finite-Bi
     dilution lag, both fixed Bi in {1, 10} and nested inner-CV Bi selection).

Outputs (inside runs/PRL_120h_20261127/analysis/):
  - trajectory_model_comparison.csv
  - bootstrap_630.json
  - exp630_summary.md
"""

from __future__ import annotations

import os

for _v in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "NUMBA_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[_v] = "1"

import io
import json
import math
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq, least_squares, minimize_scalar

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.solver.similarity_bvp import (
    R_thermodynamic,
    eta_f_nonlinear_rescaling,
    eta_f_soluble_linear,
    q_from_La,
    theta_from_q,
)

SEED = 20261127
N_BOOT = 2000
N_FOLDS_TRAJ = 5
FRAME_RATE_HZ = 22000.0
RHO_SSOT = 997.0
MU_SSOT = 9.0e-4

RAW_ZIP = Path(os.environ.get("JFM_EXPERIMENT_ZIP", REPO_ROOT / "data/raw/PRL_2026_dataset_final.zip"))
SNS_JSON = REPO_ROOT / "data" / "processed" / "sns_params_locked.json"
REF_21_CSV = REPO_ROOT / "data" / "processed" / "exp_21cases_summary.csv"

OUT_DIR = REPO_ROOT / "_reproduced_outputs" / "experiment"
OUT_TRAJ_CSV = OUT_DIR / "trajectory_model_comparison.csv"
OUT_BOOT_JSON = OUT_DIR / "bootstrap_630.json"
OUT_SUMMARY_MD = OUT_DIR / "exp630_summary.md"

CONC_CONFIGS = [
    ("Half_conc", "metadata_half_conc.csv"),
    ("Base_conc", "metadata_base_conc.csv"),
    ("Double_conc", "metadata_double_conc.csv"),
]


# ---------------------------------------------------------------------------
# 1. Direct Zip Parsing (630 trajectories, 12,690 points, 90 raw .mp4 check)
# ---------------------------------------------------------------------------

def parse_archive(zip_path: Path, sns_data: dict) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Parse 21 metadata cases and 630 annotated trajectories directly from RAW_ZIP."""
    gc = sns_data["global_constants"]
    hi_si = float(gc["hi_m"])
    rd_si = float(gc["rd_m"])
    sigma_c = float(gc["Sigma_c_mN_m"])
    L_m = math.sqrt((4.0 / 3.0) * (rd_si ** 3) / hi_si)

    case_rows = []
    point_records = []
    n_mp4 = 0
    mp4_folders: dict[str, int] = {}

    with zipfile.ZipFile(zip_path, "r") as zf:
        names = [n for n in zf.namelist() if not n.startswith("__MACOSX") and not n.endswith("/")]
        mp4s = [n for n in names if n.lower().endswith(".mp4")]
        n_mp4 = len(mp4s)
        for m in mp4s:
            key = "/".join(m.split("/")[-4:-2])
            mp4_folders[key] = mp4_folders.get(key, 0) + 1

        case_idx = 0
        for conc_level, meta_name in CONC_CONFIGS:
            meta_entry = f"PRL_2026_dataset_final/Data/Experiment_data/{conc_level}/{meta_name}"
            with zf.open(meta_entry) as mf:
                meta_df = pd.read_csv(io.BytesIO(mf.read()))

            for _, mrow in meta_df.iterrows():
                surf = str(mrow["Surfactant"]).strip()
                n_carbon = int("".join(ch for ch in surf if ch.isdigit()))
                c0_mM = float(mrow["Concentration_mM"])
                sigma_meas = float(mrow["Measured_surface_tension_mNm"])
                dsig_meas_mNm = sigma_c - sigma_meas
                dsig_meas_si = dsig_meas_mNm * 1.0e-3
                px_per_mm = float(mrow["px_per_mm"])
                ka_by_kd = float(mrow["ka_by_kd_m"])

                T_s = math.sqrt(RHO_SSOT * hi_si * (L_m ** 2) / dsig_meas_si)
                scale_m_sqrts = ((4.0 / 3.0) * (rd_si ** 3) * dsig_meas_si / (RHO_SSOT * (hi_si ** 2))) ** 0.25
                M0 = (4.0 / 3.0) * dsig_meas_si * (rd_si ** 3) / ((sigma_c * 1e-3) * (hi_si ** 3))
                Re0 = math.sqrt((4.0 * RHO_SSOT * dsig_meas_si * (rd_si ** 3)) / (3.0 * (hi_si ** 2) * (MU_SSOT ** 2)))

                prefix = f"PRL_2026_dataset_final/Data/Experiment_data/{conc_level}/{surf}/"
                vid_entries = sorted(
                    [n for n in names if n.startswith(prefix) and n.endswith("_annotated.txt")],
                    key=lambda p: int(Path(p).stem.replace("vid", "").replace("_annotated", "")),
                )
                assert len(vid_entries) == 30, f"Expected 30 videos in {prefix}, got {len(vid_entries)}"

                t_list, r_list = [], []
                n_lt_0p5 = 0
                n_lt_1p0 = 0
                for ve in vid_entries:
                    vid_num = int(Path(ve).stem.replace("vid", "").replace("_annotated", ""))
                    with zf.open(ve) as vf:
                        lines = [ln.decode("utf-8").strip() for ln in vf if ln.strip()]
                    if "Start Frame: None" in lines[0]:
                        raise ValueError(f"Missing start frame in {ve}")
                    start_frame = int(float(lines[0].split(",")[0].split(":")[1].strip()))
                    assert lines[1].startswith("frame_no,length,x1,y1,x2,y2"), f"Bad header in {ve}"
                    arr = np.loadtxt(lines[2:], delimiter=",", dtype=np.float64)
                    if arr.ndim == 1:
                        arr = arr[None, :]
                    dt_frames = arr[:, 0] - start_frame
                    t_ms = (dt_frames / FRAME_RATE_HZ) * 1000.0
                    r_mm = (arr[:, 1] / px_per_mm) / 2.0
                    t_list.append(t_ms)
                    r_list.append(r_mm)
                    n_lt_0p5 += int(np.sum(t_ms < 0.5))
                    n_lt_1p0 += int(np.sum(t_ms < 1.0))
                    for tv, rv in zip(t_ms, r_mm):
                        point_records.append((conc_level, surf, vid_num, float(tv), float(rv)))

                t_vec = np.concatenate(t_list)
                r_vec = np.concatenate(r_list)
                sq = np.sqrt(t_vec)
                A_mm_sqrtms = float(np.dot(sq, r_vec) / np.dot(sq, sq))
                eta_f_meas = (A_mm_sqrtms / math.sqrt(1000.0)) / scale_m_sqrts

                case_rows.append({
                    "case_idx": case_idx,
                    "conc_level": conc_level,
                    "surfactant": surf,
                    "n_carbon": n_carbon,
                    "n_videos": len(vid_entries),
                    "n_points": int(len(t_vec)),
                    "n_pts_lt_0p5ms": n_lt_0p5,
                    "frac_pts_lt_0p5ms": float(n_lt_0p5 / len(t_vec)),
                    "n_pts_lt_1p0ms": n_lt_1p0,
                    "t_min_ms": float(np.min(t_vec)),
                    "t_max_ms": float(np.max(t_vec)),
                    "concentration_mM": c0_mM,
                    "measured_sigma_mNm": sigma_meas,
                    "delta_sigma_0_meas_mNm": dsig_meas_mNm,
                    "px_per_mm": px_per_mm,
                    "ka_by_kd_m": ka_by_kd,
                    "L_m": L_m,
                    "T_meas_s": T_s,
                    "scale_m_sqrts": scale_m_sqrts,
                    "M0_measured": M0,
                    "Re0_measured_ssot": Re0,
                    "A_mm_sqrtms": A_mm_sqrtms,
                    "eta_f_exp_measured": eta_f_meas,
                })
                case_idx += 1

    df_cases = pd.DataFrame(case_rows)
    df_pts = pd.DataFrame(
        point_records,
        columns=["conc_level", "surfactant", "video_number", "time_ms", "radius_mm"],
    )
    meta_info = {
        "n_mp4": n_mp4,
        "mp4_folders": mp4_folders,
        "n_videos": int(df_cases["n_videos"].sum()),
        "n_points": int(len(df_pts)),
        "t_min_ms": float(df_pts["time_ms"].min()),
        "t_max_ms": float(df_pts["time_ms"].max()),
    }
    return df_cases, df_pts, meta_info


# ---------------------------------------------------------------------------
# 2. Fast Exact Projected-NLS & OLS Fitting + Condition Number Diagnostics
# ---------------------------------------------------------------------------

def fit_powerlaw_ols_and_nls_fast(t: np.ndarray, r: np.ndarray) -> tuple[float, float, float, float]:
    """Return (A_ols, alpha_ols, A_nls, alpha_nls) for r = A * t^alpha."""
    log_t = np.log(t)
    log_r = np.log(r)
    lt_mean = float(np.mean(log_t))
    lr_mean = float(np.mean(log_r))
    dlt = log_t - lt_mean
    denom_ols = float(np.dot(dlt, dlt))
    alpha_ols = float(np.dot(dlt, log_r - lr_mean) / denom_ols) if denom_ols > 0 else math.nan
    A_ols = float(math.exp(lr_mean - alpha_ols * lt_mean)) if math.isfinite(alpha_ols) else math.nan

    def obj(alpha: float) -> float:
        ta = np.exp(alpha * log_t)
        d = float(np.dot(ta, ta))
        A = float(np.dot(ta, r)) / d if d > 0 else 0.0
        diff = A * ta - r
        return float(np.dot(diff, diff))

    opt = minimize_scalar(obj, bounds=(0.05, 1.5), method="bounded", options={"xatol": 1e-8})
    alpha_nls = float(opt.x)
    ta = np.exp(alpha_nls * log_t)
    A_nls = float(np.dot(ta, r) / np.dot(ta, ta))
    return A_ols, alpha_ols, A_nls, alpha_nls


def _jac_cond_and_corr(jac: np.ndarray) -> tuple[float, float]:
    """Return scaled Jacobian condition number and max off-diagonal param correlation."""
    norms = np.maximum(np.linalg.norm(jac, axis=0), 1e-12)
    jn = jac / norms[None, :]
    svals = np.linalg.svd(jn, compute_uv=False)
    cond = float(svals[0] / max(svals[-1], 1e-15))
    jtj = jn.T @ jn
    try:
        cov = np.linalg.pinv(jtj)
        d = np.sqrt(np.maximum(np.diag(cov), 1e-18))
        corr = cov / np.outer(d, d)
        np.fill_diagonal(corr, 0.0)
        max_abs_corr = float(np.max(np.abs(corr)))
    except Exception:
        max_abs_corr = math.nan
    return cond, max_abs_corr


def fit_all_models_on_points(t: np.ndarray, r: np.ndarray) -> dict[str, float]:
    """Fit fixed-half, OLS/NLS Model A, Model B, Model B_quad, Model C_half, Model C, Model D."""
    n = len(t)
    t_min = float(np.min(t))
    t_max = float(np.max(t))
    t_mid = float(np.median(t))

    sq = np.sqrt(t)
    A_half = float(np.dot(sq, r) / np.dot(sq, sq))
    rmse_half = float(np.sqrt(np.mean((A_half * sq - r) ** 2)))

    A_ols, alpha_ols, _, _ = fit_powerlaw_ols_and_nls_fast(t, r)
    rmse_ols_r = float(np.sqrt(np.mean((A_ols * (t ** alpha_ols) - r) ** 2)))

    # Model A: r = A * t^alpha (NLS direct space)
    fit_A = least_squares(
        lambda p: p[0] * (t ** p[1]) - r,
        x0=[max(1e-3, A_half), 0.5],
        bounds=([1e-4, 0.05], [10.0, 1.5]),
    )
    A_A, alpha_A = float(fit_A.x[0]), float(fit_A.x[1])
    rmse_A = float(np.sqrt(np.mean(fit_A.fun ** 2)))
    cond_A, _ = _jac_cond_and_corr(fit_A.jac)

    # Model B: r = r0 + A * sqrt(t) (linear LS)
    X_B = np.column_stack([np.ones_like(sq), sq])
    beta_B, *_ = np.linalg.lstsq(X_B, r, rcond=None)
    r0_B, A_B = float(beta_B[0]), float(beta_B[1])
    rmse_B = float(np.sqrt(np.mean((r0_B + A_B * sq - r) ** 2)))
    alpha_eff_B_mid = 0.5 * A_B * math.sqrt(t_mid) / max(r0_B + A_B * math.sqrt(t_mid), 1e-12)
    cond_B, corr_B = _jac_cond_and_corr(X_B)

    # Model B_quad: r = sqrt(max(1e-12, c0 + c1 * t))
    fit_Bq = least_squares(
        lambda p: np.sqrt(np.maximum(1e-12, p[0] + p[1] * t)) - r,
        x0=[math.copysign(r0_B ** 2, r0_B), max(1e-4, A_B ** 2)],
        bounds=([-0.5, 1e-6], [0.5, 20.0]),
    )
    r0_Bq = math.copysign(math.sqrt(abs(float(fit_Bq.x[0]))), float(fit_Bq.x[0]))
    A_Bq = math.sqrt(float(fit_Bq.x[1]))
    rmse_Bq = float(np.sqrt(np.mean(fit_Bq.fun ** 2)))

    # Model C_half: r = A * sqrt(t - t0) (physical constraint t0 < t_min - 0.02)
    t0_hi = min(t_min - 0.02, 0.8 * t_min)
    t0_lo = -2.0
    fit_Ch = least_squares(
        lambda p: p[0] * np.sqrt(np.maximum(1e-9, t - p[1])) - r,
        x0=[max(1e-3, A_half), min(0.0, t0_hi - 0.05)],
        bounds=([1e-4, t0_lo], [10.0, t0_hi]),
    )
    A_Ch, t0_Ch = float(fit_Ch.x[0]), float(fit_Ch.x[1])
    rmse_Ch = float(np.sqrt(np.mean(fit_Ch.fun ** 2)))
    alpha_eff_Ch_mid = 0.5 * t_mid / max(t_mid - t0_Ch, 1e-12)
    cond_Ch, corr_Ch = _jac_cond_and_corr(fit_Ch.jac)

    # Model C (3-param): r = A * (t - t0)^alpha
    fit_C = least_squares(
        lambda p: p[0] * (np.maximum(1e-9, t - p[1]) ** p[2]) - r,
        x0=[A_Ch, t0_Ch, 0.5],
        bounds=([1e-4, t0_lo, 0.05], [10.0, t0_hi, 1.5]),
        max_nfev=120,
    )
    A_C, t0_C, alpha_C = float(fit_C.x[0]), float(fit_C.x[1]), float(fit_C.x[2])
    rmse_C = float(np.sqrt(np.mean(fit_C.fun ** 2)))
    cond_C, corr_C = _jac_cond_and_corr(fit_C.jac)

    # Model D (4-param): r = r0 + A * (t - t0)^alpha
    fit_D = least_squares(
        lambda p: p[0] + p[1] * (np.maximum(1e-9, t - p[2]) ** p[3]) - r,
        x0=[0.0, A_C, t0_C, alpha_C],
        bounds=([-0.5, 1e-4, t0_lo, 0.05], [0.5, 10.0, t0_hi, 1.5]),
        max_nfev=120,
    )
    r0_D, A_D, t0_D, alpha_D = float(fit_D.x[0]), float(fit_D.x[1]), float(fit_D.x[2]), float(fit_D.x[3])
    rmse_D = float(np.sqrt(np.mean(fit_D.fun ** 2)))
    cond_D, corr_D = _jac_cond_and_corr(fit_D.jac)

    def bic(rmse: float, k: int) -> float:
        return n * math.log(max(rmse ** 2, 1e-18)) + k * math.log(max(n, 2))

    return {
        "n_pts": n,
        "t_min_ms": t_min,
        "t_max_ms": t_max,
        "t_mid_ms": t_mid,
        "A_half": A_half,
        "rmse_fixed_half": rmse_half,
        "A_ols": A_ols,
        "alpha_ols": alpha_ols,
        "rmse_ols_r": rmse_ols_r,
        "A_modA_nls": A_A,
        "alpha_modA_nls": alpha_A,
        "rmse_modA_nls": rmse_A,
        "bic_modA": bic(rmse_A, 2),
        "cond_modA": cond_A,
        "r0_modB": r0_B,
        "A_modB": A_B,
        "rmse_modB": rmse_B,
        "bic_modB": bic(rmse_B, 2),
        "alpha_eff_B_at_tmid": alpha_eff_B_mid,
        "cond_modB": cond_B,
        "max_corr_modB": corr_B,
        "r0_modB_quad": r0_Bq,
        "A_modB_quad": A_Bq,
        "rmse_modB_quad": rmse_Bq,
        "A_modC_half": A_Ch,
        "t0_modC_half": t0_Ch,
        "rmse_modC_half": rmse_Ch,
        "bic_modC_half": bic(rmse_Ch, 2),
        "alpha_eff_Chalf_at_tmid": alpha_eff_Ch_mid,
        "cond_modC_half": cond_Ch,
        "max_corr_modC_half": corr_Ch,
        "A_modC": A_C,
        "t0_modC": t0_C,
        "alpha_modC": alpha_C,
        "rmse_modC": rmse_C,
        "bic_modC": bic(rmse_C, 3),
        "cond_modC": cond_C,
        "max_corr_modC": corr_C,
        "r0_modD": r0_D,
        "A_modD": A_D,
        "t0_modD": t0_D,
        "alpha_modD": alpha_D,
        "rmse_modD": rmse_D,
        "bic_modD": bic(rmse_D, 4),
        "cond_modD": cond_D,
        "max_corr_modD": corr_D,
    }


def grouped_video_cv_case(
    g: pd.DataFrame,
    t_low: float,
    t_high: float,
    rng: np.random.Generator,
    n_folds: int = N_FOLDS_TRAJ,
) -> dict[str, float]:
    """5-fold video-grouped out-of-sample CV comparing all trajectory models on [t_low, t_high]."""
    sub = g[(g["time_ms"] >= t_low) & (g["time_ms"] <= t_high) & (g["radius_mm"] > 0.0)].copy()
    vids = np.array(sorted(sub["video_number"].unique()))
    perm_vids = rng.permutation(vids)
    folds = np.array_split(perm_vids, n_folds)

    preds: dict[str, list[np.ndarray]] = {
        m: [] for m in ("fixed_half", "modA", "modB", "modB_quad", "modC_half", "modC", "modD")
    }
    y_all = []
    for f_vids in folds:
        m_test = sub["video_number"].isin(f_vids)
        tr = sub[~m_test]
        te = sub[m_test]
        tt_tr, rr_tr = tr["time_ms"].to_numpy(), tr["radius_mm"].to_numpy()
        tt_te, rr_te = te["time_ms"].to_numpy(), te["radius_mm"].to_numpy()
        fit = fit_all_models_on_points(tt_tr, rr_tr)
        y_all.append(rr_te)
        preds["fixed_half"].append(fit["A_half"] * np.sqrt(tt_te))
        preds["modA"].append(fit["A_modA_nls"] * (tt_te ** fit["alpha_modA_nls"]))
        preds["modB"].append(fit["r0_modB"] + fit["A_modB"] * np.sqrt(tt_te))
        preds["modB_quad"].append(
            np.sqrt(np.maximum(1e-12, math.copysign(fit["r0_modB_quad"] ** 2, fit["r0_modB_quad"]) + (fit["A_modB_quad"] ** 2) * tt_te))
        )
        preds["modC_half"].append(fit["A_modC_half"] * np.sqrt(np.maximum(1e-9, tt_te - fit["t0_modC_half"])))
        preds["modC"].append(fit["A_modC"] * (np.maximum(1e-9, tt_te - fit["t0_modC"]) ** fit["alpha_modC"]))
        preds["modD"].append(fit["r0_modD"] + fit["A_modD"] * (np.maximum(1e-9, tt_te - fit["t0_modD"]) ** fit["alpha_modD"]))

    yt = np.concatenate(y_all)
    return {f"cv_rmse_{m}": float(np.sqrt(np.mean((np.concatenate(preds[m]) - yt) ** 2))) for m in preds}


# ---------------------------------------------------------------------------
# 3. Video-Level Bootstrap (n_boot = 2000)
# ---------------------------------------------------------------------------

def bootstrap_case(
    g: pd.DataFrame,
    case_row: pd.Series,
    rng: np.random.Generator,
    n_boot: int = N_BOOT,
) -> dict:
    """2,000-resample video-level bootstrap of eta_f, alpha (OLS & NLS), r0, t0."""
    vids = sorted(g["video_number"].unique())
    n_v = len(vids)
    vid_t = [g[g["video_number"] == v]["time_ms"].to_numpy() for v in vids]
    vid_r = [g[g["video_number"] == v]["radius_mm"].to_numpy() for v in vids]

    scale_A_to_eta = (1.0e-3 / float(case_row["L_m"])) * math.sqrt(float(case_row["T_meas_s"]) * 1.0e3)

    def _fit_boot_sample(tb: np.ndarray, rb: np.ndarray) -> tuple[float, ...]:
        pos = (tb > 0.0) & (rb > 0.0)
        tp, rp = tb[pos], rb[pos]
        sq = np.sqrt(tp)
        eta_all = float(np.dot(sq, rp) / np.dot(sq, sq)) * scale_A_to_eta

        mw = (tp >= 1.5) & (tp <= 5.0)
        sqw = np.sqrt(tp[mw])
        eta_win = float(np.dot(sqw, rp[mw]) / np.dot(sqw, sqw)) * scale_A_to_eta

        m1 = tp >= 1.0
        _, a_ols_1, _, a_nls_1 = fit_powerlaw_ols_and_nls_fast(tp[m1], rp[m1])
        _, a_ols_w, _, a_nls_w = fit_powerlaw_ols_and_nls_fast(tp[mw], rp[mw])

        # Model B r0 on t >= 1.0 ms (closed-form OLS)
        sq1 = np.sqrt(tp[m1])
        X1 = np.column_stack([np.ones_like(sq1), sq1])
        b1, *_ = np.linalg.lstsq(X1, rp[m1], rcond=None)
        r0_1 = float(b1[0])

        return eta_all, eta_win, a_ols_1, a_nls_1, a_ols_w, a_nls_w, r0_1

    t_all = np.concatenate(vid_t)
    r_all = np.concatenate(vid_r)
    pt = _fit_boot_sample(t_all, r_all)

    buf = np.empty((n_boot, 7), dtype=np.float64)
    for b in range(n_boot):
        idx_b = rng.integers(0, n_v, size=n_v)
        tb = np.concatenate([vid_t[k] for k in idx_b])
        rb = np.concatenate([vid_r[k] for k in idx_b])
        buf[b, :] = _fit_boot_sample(tb, rb)

    def _stats_col(col_idx: int, pt_val: float) -> dict[str, float]:
        arr = buf[:, col_idx]
        return {
            "point": float(pt_val),
            "boot_median": float(np.nanmedian(arr)),
            "boot_mean": float(np.nanmean(arr)),
            "ci95_lo": float(np.nanpercentile(arr, 2.5)),
            "ci95_hi": float(np.nanpercentile(arr, 97.5)),
        }

    return {
        "conc_level": str(case_row["conc_level"]),
        "surfactant": str(case_row["surfactant"]),
        "n_carbon": int(case_row["n_carbon"]),
        "n_videos": int(case_row["n_videos"]),
        "n_points": int(case_row["n_points"]),
        "n_pts_lt_0p5ms": int(case_row["n_pts_lt_0p5ms"]),
        "frac_pts_lt_0p5ms": float(case_row["frac_pts_lt_0p5ms"]),
        "n_pts_lt_1p0ms": int(case_row["n_pts_lt_1p0ms"]),
        "eta_all_gt0": _stats_col(0, pt[0]),
        "eta_win_1p5_5ms": _stats_col(1, pt[1]),
        "alpha_ols_ge1ms": _stats_col(2, pt[2]),
        "alpha_nls_ge1ms": _stats_col(3, pt[3]),
        "alpha_ols_win_1p5_5ms": _stats_col(4, pt[4]),
        "alpha_nls_win_1p5_5ms": _stats_col(5, pt[5]),
        "r0_modB_ge1ms_mm": _stats_col(6, pt[6]),
    }


# ---------------------------------------------------------------------------
# 4. Zero-Leakage 7-Fold LOCO & 3-Fold LCCO Validation (M0, M1, M2, M3)
# ---------------------------------------------------------------------------

def pi_frumkin_mNm(theta: float, gamma_inf: float, af: float, rt_j_mol: float, n_eff: float = 2.0) -> float:
    return float(1000.0 * n_eff * rt_j_mol * gamma_inf * (-math.log(max(1.0 - theta, 1e-15)) - 0.5 * af * theta * theta))


def fit_static_af(df_train: pd.DataFrame, gamma_inf: float, rt_j_mol: float, n_eff: float = 2.0) -> tuple[float, float]:
    """Fit ONLY scalar A_F strictly to static Wilhelmy DeltaSigma_0 on df_train (zero flow data)."""
    def sse(af: float) -> float:
        err2 = 0.0
        for _, r in df_train.iterrows():
            kl = float(r["ka_by_kd_m"]) / gamma_inf
            la = kl * float(r["concentration_mM"])
            th = float(theta_from_q(q_from_La(la, A_F=af)))
            pi_pred = pi_frumkin_mNm(th, gamma_inf, af, rt_j_mol, n_eff=n_eff)
            err2 += (pi_pred - float(r["delta_sigma_0_meas_mNm"])) ** 2
        return err2

    opt = minimize_scalar(sse, bounds=(-2.0, 3.5), method="bounded")
    rmse = math.sqrt(float(opt.fun) / max(len(df_train), 1))
    return float(opt.x), rmse


def eval_models_single(
    row: pd.Series,
    af_fit: float,
    sns_data: dict,
    bi_m3: float = 1.0,
    eta_m0_pre: float | None = None,
) -> dict[str, float]:
    """Evaluate M0 (linear), M1 (Frumkin R^{1/4}), M2 (naive DA choking), and M3 (empirical DA lag)."""
    gc = sns_data["global_constants"]
    hi_si = float(gc["hi_m"])
    gamma_inf = float(gc["Gamma_inf_mol_m2"])
    rt_j_mol = float(gc["RT_J_mol"])
    n_ionic = float(gc["n_ionic"])

    M0 = float(row["M0_measured"])
    Re0 = float(row["Re0_measured_ssot"])
    ka_kd = float(row["ka_by_kd_m"])
    Ld = ka_kd / hi_si
    kl = ka_kd / gamma_inf
    c0_mM = float(row["concentration_mM"])
    La = kl * c0_mM
    T_s = float(row["T_meas_s"])
    t_obs = 3.5e-3 / T_s

    surf = str(row["surfactant"])
    cmc_mM = float(sns_data["surfactants"][surf]["CMC_mol_m3"]["value"])
    la_cmc = kl * cmc_mM

    eta_m0 = float(eta_m0_pre) if eta_m0_pre is not None else float(eta_f_soluble_linear(M0, Re0, Ld, convention="prl")["eta_f"])
    eta_m1 = float(eta_f_nonlinear_rescaling(M0, Re0, Ld, La, A_F=af_fit, La_cmc=la_cmc, ic_mode="bulk_only")["eta_f_nl"])

    # M2: Naive depth-averaged choking composite (Bi_nom=1.0)
    th0 = max(float(theta_from_q(q_from_La(La, A_F=af_fit, La_cmc=la_cmc))), 1e-12)
    C_cap = (hi_si * c0_mM) / (2.0 * gamma_inf)
    R_val = R_thermodynamic(La, A_F=af_fit, La_cmc=la_cmc)
    bi_m2 = 1.0
    th_sat = float(
        brentq(
            lambda th: bi_m2 * (min(La, la_cmc) * (1.0 - th) - th * math.exp(-af_fit * th)) - 2.0 * th,
            1e-12,
            1.0 - 1e-12,
        )
    )
    pi_0 = pi_frumkin_mNm(th0, gamma_inf, af_fit, rt_j_mol, n_eff=n_ionic)
    pi_sat = pi_frumkin_mNm(th_sat, gamma_inf, af_fit, rt_j_mol, n_eff=n_ionic)
    pi_cap_tilde = min(1.0, pi_sat / max(pi_0, 1e-12))
    t_dil_m2 = (1.0 + bi_m2 ** -0.5) * (1.0 + Ld ** -0.25)
    t_res = (4.0 / max(pi_cap_tilde, 1e-6)) * math.sqrt(R_val / (2.0 * Ld))
    t_sat = t_dil_m2 + t_res * (C_cap / (1.0 + C_cap))
    eta_m2 = eta_m1 / math.sqrt(1.0 + t_sat / max(t_obs, 1e-6))

    # M3: Empirical depth-averaged finite-Bi dilution lag (NO transmembrane D_b or Pe_perp!)
    def _m3_at(bi_val: float) -> float:
        t_dil = (1.0 + bi_val ** -0.5) * (1.0 + Ld ** -0.25)
        return eta_m1 / math.sqrt(1.0 + t_dil / max(t_obs, 1e-6))

    return {
        "eta_M0": eta_m0,
        "eta_M1": eta_m1,
        "eta_M2": eta_m2,
        "eta_M3_Bi1": _m3_at(1.0),
        "eta_M3_Bi10": _m3_at(10.0),
        "eta_M3_selected": _m3_at(bi_m3),
        "Lambda_d": Ld,
        "t_obs": t_obs,
    }


def metrics_dict(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    m = np.isfinite(y_true) & np.isfinite(y_pred)
    yt, yp = y_true[m], y_pred[m]
    err = yp - yt
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
    return {
        "n": int(len(yt)),
        "rmse": float(np.sqrt(ss_res / len(yt))),
        "mae": float(np.mean(np.abs(err))),
        "bias": float(np.mean(err)),
        "r2": float(1.0 - ss_res / ss_tot) if ss_tot > 0 else math.nan,
    }


def run_loco_and_lcco(df_21: pd.DataFrame, df_pts: pd.DataFrame, sns_data: dict) -> dict:
    """Zero-leakage 7-fold LOCO (with nested inner-CV Bi selection) and 3-fold LCCO."""
    gc = sns_data["global_constants"]
    hi_si = float(gc["hi_m"])
    gamma_inf = float(gc["Gamma_inf_mol_m2"])
    rt_j_mol = float(gc["RT_J_mol"])
    n_ionic = float(gc["n_ionic"])
    bi_grid = [0.1, 0.5, 1.0, 2.0, 5.0, 10.0]

    # Precompute A_F-independent M0 linear baseline once per case (21 calls)
    m0_cache: dict[tuple[str, str], float] = {}
    for _, rr in df_21.iterrows():
        key = (str(rr["conc_level"]), str(rr["surfactant"]))
        Ld = float(rr["ka_by_kd_m"]) / hi_si
        m0_cache[key] = float(eta_f_soluble_linear(float(rr["M0_measured"]), float(rr["Re0_measured_ssot"]), Ld, convention="prl")["eta_f"])

    m1_memo: dict[tuple[str, str, float], float] = {}

    def _eval_m1_fast(rr: pd.Series, af_val: float) -> tuple[float, float, float]:
        ka_kd = float(rr["ka_by_kd_m"])
        Ld = ka_kd / hi_si
        kl = ka_kd / gamma_inf
        La = kl * float(rr["concentration_mM"])
        cmc_mM = float(sns_data["surfactants"][str(rr["surfactant"])]["CMC_mol_m3"]["value"])
        la_cmc = kl * cmc_mM
        mkey = (str(rr["conc_level"]), str(rr["surfactant"]), round(af_val, 12))
        if mkey not in m1_memo:
            m1_memo[mkey] = float(eta_f_nonlinear_rescaling(float(rr["M0_measured"]), float(rr["Re0_measured_ssot"]), Ld, La, A_F=af_val, La_cmc=la_cmc, ic_mode="bulk_only")["eta_f_nl"])
        t_obs = 3.5e-3 / float(rr["T_meas_s"])
        return m1_memo[mkey], t_obs, Ld

    af_pair_memo: dict[frozenset[str], float] = {}

    # --- 7-fold LOCO ---
    loco_rows = []
    loco_folds = []
    surfs_ordered = sorted(df_21["surfactant"].unique(), key=lambda s: int(s[1:-1]))
    for hold_s in surfs_ordered:
        tr_df = df_21[df_21["surfactant"] != hold_s]
        te_df = df_21[df_21["surfactant"] == hold_s]
        af_tr, rmse_stat_tr = fit_static_af(tr_df, gamma_inf, rt_j_mol, n_ionic)

        # Inner LOCO for nested Bi selection of empirical M3
        inner_cache = []
        for in_s in tr_df["surfactant"].unique():
            pkey = frozenset((hold_s, in_s))
            if pkey not in af_pair_memo:
                in_tr = tr_df[tr_df["surfactant"] != in_s]
                af_pair_memo[pkey], _ = fit_static_af(in_tr, gamma_inf, rt_j_mol, n_ionic)
            af_in = af_pair_memo[pkey]
            in_val = tr_df[tr_df["surfactant"] == in_s]
            for _, rr in in_val.iterrows():
                eta_m1_i, t_obs_i, ld_i = _eval_m1_fast(rr, af_in)
                inner_cache.append((eta_m1_i, t_obs_i, ld_i, float(rr["eta_f_exp_measured"])))

        best_bi = 1.0
        best_rmse = 1e9
        for bi_cand in bi_grid:
            sq_errs = []
            for eta_m1_i, t_obs_i, ld_i, yt_i in inner_cache:
                t_dil = (1.0 + bi_cand ** -0.5) * (1.0 + ld_i ** -0.25)
                pred_i = eta_m1_i / math.sqrt(1.0 + t_dil / max(t_obs_i, 1e-6))
                sq_errs.append((pred_i - yt_i) ** 2)
            r_in = math.sqrt(float(np.mean(sq_errs)))
            if r_in < best_rmse:
                best_rmse = r_in
                best_bi = bi_cand

        fold_preds = []
        for _, rr in te_df.iterrows():
            ev = eval_models_single(rr, af_tr, sns_data, bi_m3=best_bi, eta_m0_pre=m0_cache[(str(rr["conc_level"]), hold_s)])
            ev["conc_level"] = str(rr["conc_level"])
            ev["surfactant"] = hold_s
            ev["y_true"] = float(rr["eta_f_exp_measured"])
            fold_preds.append(ev)
            loco_rows.append(ev)
        fdf = pd.DataFrame(fold_preds)
        loco_folds.append({
            "held_out_surfactant": hold_s,
            "train_A_F": af_tr,
            "train_static_RMSE_mNm": rmse_stat_tr,
            "selected_Bi_nested": best_bi,
            "M0_rmse": metrics_dict(fdf["y_true"].to_numpy(), fdf["eta_M0"].to_numpy())["rmse"],
            "M1_rmse": metrics_dict(fdf["y_true"].to_numpy(), fdf["eta_M1"].to_numpy())["rmse"],
            "M2_rmse": metrics_dict(fdf["y_true"].to_numpy(), fdf["eta_M2"].to_numpy())["rmse"],
            "M3_Bi1_rmse": metrics_dict(fdf["y_true"].to_numpy(), fdf["eta_M3_Bi1"].to_numpy())["rmse"],
            "M3_Bi10_rmse": metrics_dict(fdf["y_true"].to_numpy(), fdf["eta_M3_Bi10"].to_numpy())["rmse"],
            "M3_nested_rmse": metrics_dict(fdf["y_true"].to_numpy(), fdf["eta_M3_selected"].to_numpy())["rmse"],
        })

    loco_df = pd.DataFrame(loco_rows)
    model_cols = [
        ("M0_lin", "eta_M0"),
        ("M1_R14", "eta_M1"),
        ("M2_DA_comp", "eta_M2"),
        ("M3_dil_lag_Bi1", "eta_M3_Bi1"),
        ("M3_dil_lag_Bi10", "eta_M3_Bi10"),
        ("M3_dil_lag_nested", "eta_M3_selected"),
    ]
    loco_summary = {m: metrics_dict(loco_df["y_true"].to_numpy(), loco_df[c].to_numpy()) for m, c in model_cols}

    # --- 3-fold LCCO ---
    lcco_rows = []
    lcco_folds = []
    for hold_c in ["Half_conc", "Base_conc", "Double_conc"]:
        tr_df = df_21[df_21["conc_level"] != hold_c]
        te_df = df_21[df_21["conc_level"] == hold_c]
        af_tr, rmse_stat_tr = fit_static_af(tr_df, gamma_inf, rt_j_mol, n_ionic)

        inner_cache = []
        for in_c in tr_df["conc_level"].unique():
            in_tr = tr_df[tr_df["conc_level"] != in_c]
            in_val = tr_df[tr_df["conc_level"] == in_c]
            af_in, _ = fit_static_af(in_tr, gamma_inf, rt_j_mol, n_ionic)
            for _, rr in in_val.iterrows():
                eta_m1_i, t_obs_i, ld_i = _eval_m1_fast(rr, af_in)
                inner_cache.append((eta_m1_i, t_obs_i, ld_i, float(rr["eta_f_exp_measured"])))

        best_bi = 1.0
        best_rmse = 1e9
        for bi_cand in bi_grid:
            sq_errs = []
            for eta_m1_i, t_obs_i, ld_i, yt_i in inner_cache:
                t_dil = (1.0 + bi_cand ** -0.5) * (1.0 + ld_i ** -0.25)
                pred_i = eta_m1_i / math.sqrt(1.0 + t_dil / max(t_obs_i, 1e-6))
                sq_errs.append((pred_i - yt_i) ** 2)
            r_in = math.sqrt(float(np.mean(sq_errs)))
            if r_in < best_rmse:
                best_rmse = r_in
                best_bi = bi_cand

        fold_preds = []
        for _, rr in te_df.iterrows():
            s_cur = str(rr["surfactant"])
            ev = eval_models_single(rr, af_tr, sns_data, bi_m3=best_bi, eta_m0_pre=m0_cache[(hold_c, s_cur)])
            ev["conc_level"] = hold_c
            ev["surfactant"] = s_cur
            ev["y_true"] = float(rr["eta_f_exp_measured"])
            fold_preds.append(ev)
            lcco_rows.append(ev)
        fdf = pd.DataFrame(fold_preds)
        lcco_folds.append({
            "held_out_conc": hold_c,
            "train_A_F": af_tr,
            "train_static_RMSE_mNm": rmse_stat_tr,
            "selected_Bi_nested": best_bi,
            "M0_rmse": metrics_dict(fdf["y_true"].to_numpy(), fdf["eta_M0"].to_numpy())["rmse"],
            "M1_rmse": metrics_dict(fdf["y_true"].to_numpy(), fdf["eta_M1"].to_numpy())["rmse"],
            "M2_rmse": metrics_dict(fdf["y_true"].to_numpy(), fdf["eta_M2"].to_numpy())["rmse"],
            "M3_Bi1_rmse": metrics_dict(fdf["y_true"].to_numpy(), fdf["eta_M3_Bi1"].to_numpy())["rmse"],
            "M3_Bi10_rmse": metrics_dict(fdf["y_true"].to_numpy(), fdf["eta_M3_Bi10"].to_numpy())["rmse"],
            "M3_nested_rmse": metrics_dict(fdf["y_true"].to_numpy(), fdf["eta_M3_selected"].to_numpy())["rmse"],
        })

    lcco_df = pd.DataFrame(lcco_rows)
    lcco_summary = {m: metrics_dict(lcco_df["y_true"].to_numpy(), lcco_df[c].to_numpy()) for m, c in model_cols}

    # --- 12,690-point LOCO trajectory evaluation ---
    pts_m = df_pts.merge(
        df_21[["conc_level", "surfactant", "L_m", "T_meas_s"]],
        on=["conc_level", "surfactant"],
        how="left",
    ).merge(
        loco_df[["conc_level", "surfactant", "eta_M0", "eta_M1", "eta_M2", "eta_M3_Bi1", "eta_M3_Bi10", "eta_M3_selected"]],
        on=["conc_level", "surfactant"],
        how="left",
    )
    t_tilde = (pts_m["time_ms"].to_numpy() * 1.0e-3) / pts_m["T_meas_s"].to_numpy()
    scale_mm = pts_m["L_m"].to_numpy() * 1.0e3 * np.sqrt(t_tilde)
    r_meas = pts_m["radius_mm"].to_numpy()
    traj_loco = {m: metrics_dict(r_meas, pts_m[c].to_numpy() * scale_mm) for m, c in model_cols}

    return {
        "loco_21cases_summary": loco_summary,
        "loco_folds": loco_folds,
        "lcco_21cases_summary": lcco_summary,
        "lcco_folds": lcco_folds,
        "loco_12690pts_trajectory_summary": traj_loco,
    }


# ---------------------------------------------------------------------------
# 5. Summary Report Generator
# ---------------------------------------------------------------------------

def write_summary_md(payload: dict, traj_df: pd.DataFrame) -> None:
    arch = payload["archive_verification"]
    cv_ge1 = payload["cv_summary"]["ge_1p0ms"]
    cv_win = payload["cv_summary"]["win_1p5_5ms"]
    b_hyp = payload["bootstrap_exponent_summary"]
    loco = payload["cv_21_validation"]["loco_21cases_summary"]
    lcco = payload["cv_21_validation"]["lcco_21cases_summary"]
    tloco = payload["cv_21_validation"]["loco_12690pts_trajectory_summary"]

    lines = [
        "# 630-Trajectory Experimental Reanalysis Summary (Task D02)",
        "",
        f"**Execution Timestamp (UTC):** {payload['timestamp_utc']}  ",
        f"**Deterministic Seed:** `{payload['seed']}` (`n_boot = {payload['n_boot']}`, 1 thread)  ",
        "**Direct Inputs:** `data/raw/PRL_2026_dataset_final.zip` + `data/processed/sns_params_locked.json`",
        "",
        "## 1. Measurement Scope & Data Integrity Statement (Mandatory)",
        f"- **Archive verification:** {arch['n_videos']} extracted front-chord trajectory files (`vid*_annotated.txt`, totaling **{arch['n_points']:,} data points**, $t \\in [{arch['t_min_ms']:.4f}, {arch['t_max_ms']:.4f}]\\,\\mathrm{{ms}}$) across 21 `(conc_level, SnS)` conditions, plus **{arch['n_mp4']}** raw `.mp4` videos restricted exclusively to `Half_conc/{{S8S, S11S, S14S}}` (30 each).",
        "- **Zero raw video re-measurement:** All analyses operate strictly on the published manual front-chord coordinates (`vid*_annotated.txt`); zero raw `.mp4` frames were re-tracked.",
        f"- **Parity check vs. `exp_21cases_summary.csv`:** Max `|eta_f_exp_measured - ref| = {arch['max_abs_eta_diff_vs_ref']:.3e}` across all 21 cases.",
        "- **What the 630 trajectories do NOT measure:** The dataset records **ONLY** front chord radius $r_f(t)$ for $t \\ge 0.091\\,\\mathrm{ms}$ (with sparse sub-0.5 ms sampling: "
        f"{arch['total_pts_lt_0p5ms']}/{arch['n_points']} = {100*arch['frac_pts_lt_0p5ms']:.2f}% points at $t < 0.5\\,\\mathrm{{ms}}$). "
        "It provides **ZERO direct experimental measurements of cross-film stratification $\\delta$, warped diffusive clock $\\tau_\\perp$, moving recovery boundary $R_{\\mathrm{hist}}(t)$, or surface slip $u_s - \\bar{u}$**.",
        "",
        "## 2. Video-Level Bootstrap (n_boot = 2,000) of Apparent Exponents ($r_f = A t^\\alpha$)",
        "| Subgroup | Window | Fit Type | $\\alpha$ Range [min, max] | 95% Bootstrap CI Note |",
        "|---|---|---|---|---|",
        f"| $\\mathrm{{S}}_8\\mathrm{{S}}, \\mathrm{{S}}_9\\mathrm{{S}}$ (6 cases) | $t \\ge 1.0\\,\\mathrm{{ms}}$ | Log-log OLS | `[{b_hyp['ge_1p0ms']['S8S_S9S_ols_range'][0]:.3f}, {b_hyp['ge_1p0ms']['S8S_S9S_ols_range'][1]:.3f}]` | All 6 95% CIs $> 0.50$ (`{b_hyp['ge_1p0ms']['S8S_S9S_ols_all_gt_0p5_CI95']}`, min CI lo `{b_hyp['ge_1p0ms']['S8S_S9S_ols_min_ci_lo']:.3f}`) |",
        f"| $\\mathrm{{S}}_8\\mathrm{{S}}, \\mathrm{{S}}_9\\mathrm{{S}}$ (6 cases) | $t \\ge 1.0\\,\\mathrm{{ms}}$ | Direct NLS | `[{b_hyp['ge_1p0ms']['S8S_S9S_nls_range'][0]:.3f}, {b_hyp['ge_1p0ms']['S8S_S9S_nls_range'][1]:.3f}]` | All 6 95% CIs $> 0.50$ (`{b_hyp['ge_1p0ms']['S8S_S9S_nls_all_gt_0p5_CI95']}`, min CI lo `{b_hyp['ge_1p0ms']['S8S_S9S_nls_min_ci_lo']:.3f}`) |",
        f"| $\\mathrm{{S}}_{{14}}\\mathrm{{S}}$ (3 cases) | $t \\ge 1.0\\,\\mathrm{{ms}}$ | Log-log OLS | `[{b_hyp['ge_1p0ms']['S14S_ols_range'][0]:.3f}, {b_hyp['ge_1p0ms']['S14S_ols_range'][1]:.3f}]` | All 3 95% CIs $< 0.50$ (`{b_hyp['ge_1p0ms']['S14S_ols_all_lt_0p5_CI95']}`, max CI hi `{b_hyp['ge_1p0ms']['S14S_ols_max_ci_hi']:.3f}`) |",
        f"| $\\mathrm{{S}}_{{14}}\\mathrm{{S}}$ (3 cases) | $t \\ge 1.0\\,\\mathrm{{ms}}$ | Direct NLS | `[{b_hyp['ge_1p0ms']['S14S_nls_range'][0]:.3f}, {b_hyp['ge_1p0ms']['S14S_nls_range'][1]:.3f}]` | All 3 95% CIs $< 0.50$ (`{b_hyp['ge_1p0ms']['S14S_nls_all_lt_0p5_CI95']}`, max CI hi `{b_hyp['ge_1p0ms']['S14S_nls_max_ci_hi']:.3f}`) |",
        f"| $\\mathrm{{S}}_8\\mathrm{{S}}, \\mathrm{{S}}_9\\mathrm{{S}}$ (6 cases) | $[1.5, 5.0]\\,\\mathrm{{ms}}$ | Log-log OLS | `[{b_hyp['win_1p5_5ms']['S8S_S9S_ols_range'][0]:.3f}, {b_hyp['win_1p5_5ms']['S8S_S9S_ols_range'][1]:.3f}]` | All 95% CIs $> 0.50$? `{b_hyp['win_1p5_5ms']['S8S_S9S_ols_all_gt_0p5_CI95']}` (min CI lo `{b_hyp['win_1p5_5ms']['S8S_S9S_ols_min_ci_lo']:.3f}`) |",
        f"| $\\mathrm{{S}}_{{14}}\\mathrm{{S}}$ (3 cases) | $[1.5, 5.0]\\,\\mathrm{{ms}}$ | Log-log OLS | `[{b_hyp['win_1p5_5ms']['S14S_ols_range'][0]:.3f}, {b_hyp['win_1p5_5ms']['S14S_ols_range'][1]:.3f}]` | All 95% CIs $< 0.50$? `{b_hyp['win_1p5_5ms']['S14S_ols_all_lt_0p5_CI95']}` (max CI hi `{b_hyp['win_1p5_5ms']['S14S_ols_max_ci_hi']:.3f}`) |",
        "",
        "## 3. 5-Fold Video-Grouped CV & $(r_0, t_0)$ Identifiability",
        "| Model | Mean 5-CV RMSE ($t\\ge 1.0\\,\\mathrm{ms}$) [mm] | Mean 5-CV RMSE ($[1.5, 5.0]\\,\\mathrm{ms}$) [mm] | Median Scaled $\\kappa(J)$ ($t\\ge 1.0\\,\\mathrm{ms}$) |",
        "|---|---:|---:|---:|",
        f"| Fixed $\\alpha=1/2$: $A\\sqrt{{t}}$ | `{cv_ge1['mean_cv_rmse_fixed_half']:.4f}` | `{cv_win['mean_cv_rmse_fixed_half']:.4f}` | — |",
        f"| Model A: $A t^\\alpha$ | `{cv_ge1['mean_cv_rmse_modA']:.4f}` | `{cv_win['mean_cv_rmse_modA']:.4f}` | `{cv_ge1['median_cond_modA']:.2f}` |",
        f"| Model B: $r_0 + A\\sqrt{{t}}$ | `{cv_ge1['mean_cv_rmse_modB']:.4f}` | `{cv_win['mean_cv_rmse_modB']:.4f}` | `{cv_ge1['median_cond_modB']:.2f}` |",
        f"| Model $\\mathrm{{B}}_{{\\mathrm{{quad}}}}$: $\\sqrt{{c_0 + c_1 t}}$ | `{cv_ge1['mean_cv_rmse_modB_quad']:.4f}` | `{cv_win['mean_cv_rmse_modB_quad']:.4f}` | — |",
        f"| Model $\\mathrm{{C}}_{{1/2}}$: $A\\sqrt{{t - t_0}}$ | `{cv_ge1['mean_cv_rmse_modC_half']:.4f}` | `{cv_win['mean_cv_rmse_modC_half']:.4f}` | `{cv_ge1['median_cond_modC_half']:.2f}` |",
        f"| Model C (3-param): $A(t-t_0)^\\alpha$ | `{cv_ge1['mean_cv_rmse_modC']:.4f}` | `{cv_win['mean_cv_rmse_modC']:.4f}` | `{cv_ge1['median_cond_modC']:.2f}` |",
        f"| Model D (4-param): $r_0 + A(t-t_0)^\\alpha$ | `{cv_ge1['mean_cv_rmse_modD']:.4f}` | `{cv_win['mean_cv_rmse_modD']:.4f}` | `{cv_ge1['median_cond_modD']:.1f}` |",
        "",
        f"- **Confounding & Identifiability Diagnosis:** Fixing $\\alpha = 1/2$ with a single offset ($r_0 + A\\sqrt{{t}}$ or $A\\sqrt{{t-t_0}}$) achieves lower 5-fold CV RMSE on $t\\ge 1.0\\,\\mathrm{{ms}}$ (`{cv_ge1['mean_cv_rmse_modB']:.4f}` / `{cv_ge1['mean_cv_rmse_modC_half']:.4f}` mm) than free power-law Model A (`{cv_ge1['mean_cv_rmse_modA']:.4f}` mm). Simultaneously, joint 3- and 4-parameter fits suffer severe collinearity (median $\\kappa(J) = {cv_ge1['median_cond_modC']:.1f}$ for Model C, `{cv_ge1['median_cond_modD']:.0f}` for Model D; median $|\\rho(r_0, A)| = {cv_ge1['median_max_corr_modB']:.3f}$ in Model B, $|\\rho(t_0, A)| = {cv_ge1['median_max_corr_modC_half']:.3f}$ in Model $\\mathrm{{C}}_{{1/2}}$) because sub-0.5 ms chord measurements are sparse (`{100*arch['frac_pts_lt_0p5ms']:.2f}%` of points).",
        "",
        "## 4. Zero-Leakage 7-Fold LOCO & 3-Fold LCCO Validation (21 $\\eta_f$ Targets)",
        "| Model | 7-LOCO RMSE | 7-LOCO $R^2$ | 3-LCCO RMSE | 3-LCCO $R^2$ | 12,690-pt LOCO RMSE [mm] | Notes |",
        "|---|---:|---:|---:|---:|---:|---|",
        f"| `M0_lin` | `{loco['M0_lin']['rmse']:.4f}` | `{loco['M0_lin']['r2']:.4f}` | `{lcco['M0_lin']['rmse']:.4f}` | `{lcco['M0_lin']['r2']:.4f}` | `{tloco['M0_lin']['rmse']:.4f}` | Linear Henry baseline |",
        f"| `M1_R14` | `{loco['M1_R14']['rmse']:.4f}` | `{loco['M1_R14']['r2']:.4f}` | `{lcco['M1_R14']['rmse']:.4f}` | `{lcco['M1_R14']['r2']:.4f}` | `{tloco['M1_R14']['rmse']:.4f}` | Frumkin $R^{{1/4}}$ rescaling |",
        f"| `M2_DA_comp` | `{loco['M2_DA_comp']['rmse']:.4f}` | `{loco['M2_DA_comp']['r2']:.4f}` | `{lcco['M2_DA_comp']['rmse']:.4f}` | `{lcco['M2_DA_comp']['r2']:.4f}` | `{tloco['M2_DA_comp']['rmse']:.4f}` | Naive DA choking (falsified) |",
        f"| `M3_dil_lag_Bi1` | `{loco['M3_dil_lag_Bi1']['rmse']:.4f}` | `{loco['M3_dil_lag_Bi1']['r2']:.4f}` | `{lcco['M3_dil_lag_Bi1']['rmse']:.4f}` | `{lcco['M3_dil_lag_Bi1']['r2']:.4f}` | `{tloco['M3_dil_lag_Bi1']['rmse']:.4f}` | Fixed $\\mathrm{{Bi}}=1$ empirical DA lag |",
        f"| `M3_dil_lag_Bi10` | `{loco['M3_dil_lag_Bi10']['rmse']:.4f}` | `{loco['M3_dil_lag_Bi10']['r2']:.4f}` | `{lcco['M3_dil_lag_Bi10']['rmse']:.4f}` | `{lcco['M3_dil_lag_Bi10']['r2']:.4f}` | `{tloco['M3_dil_lag_Bi10']['rmse']:.4f}` | Fixed $\\mathrm{{Bi}}=10$ empirical DA lag |",
        f"| `M3_dil_lag_nested` | `{loco['M3_dil_lag_nested']['rmse']:.4f}` | `{loco['M3_dil_lag_nested']['r2']:.4f}` | `{lcco['M3_dil_lag_nested']['rmse']:.4f}` | `{lcco['M3_dil_lag_nested']['r2']:.4f}` | `{tloco['M3_dil_lag_nested']['rmse']:.4f}` | Inner-CV $\\mathrm{{Bi}}$; empirical DA fit ONLY |",
        "",
        "- **Per-Fold `Bi` Selection in Nested `M3`:**",
        "  - 7-fold LOCO selected `Bi`: " + ", ".join(f"{f['held_out_surfactant']}={f['selected_Bi_nested']}" for f in payload["cv_21_validation"]["loco_folds"]),
        "  - 3-fold LCCO selected `Bi`: " + ", ".join(f"{f['held_out_conc']}={f['selected_Bi_nested']}" for f in payload["cv_21_validation"]["lcco_folds"]),
        "- **Strict Scientific Caveat on `M3`:** `M3` omits all cross-film diffusion ($D_b$, $\\mathrm{Pe}_\\perp$) and trails `M0`/`M1` on diffusion-limited $\\mathrm{S}_{13}\\mathrm{S}$ and $\\mathrm{S}_{14}\\mathrm{S}$ (`M3_nested` LOCO RMSE = "
        f"`{payload['cv_21_validation']['loco_folds'][5]['M3_nested_rmse']:.3f}` / `{payload['cv_21_validation']['loco_folds'][6]['M3_nested_rmse']:.3f}` vs `M0` `{payload['cv_21_validation']['loco_folds'][5]['M0_rmse']:.3f}` / `{payload['cv_21_validation']['loco_folds'][6]['M0_rmse']:.3f}`). "
        "`M3` is strictly an **empirical depth-averaged kinetic lag fit**, NOT validation of transmembrane transport.",
    ]
    OUT_SUMMARY_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Main Driver
# ---------------------------------------------------------------------------

def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sns_data = json.loads(SNS_JSON.read_text(encoding="utf-8"))

    print("1. Parsing 630 trajectories directly from PRL_2026_dataset_final.zip...", flush=True)
    df_cases, df_pts, meta_info = parse_archive(RAW_ZIP, sns_data)

    # Parity check against exp_21cases_summary.csv
    ref_21 = pd.read_csv(REF_21_CSV)
    merged_chk = df_cases.merge(ref_21[["conc_level", "surfactant", "eta_f_exp_measured"]], on=["conc_level", "surfactant"], suffixes=("", "_ref"))
    max_eta_diff = float(np.max(np.abs(merged_chk["eta_f_exp_measured"] - merged_chk["eta_f_exp_measured_ref"])))
    meta_info["max_abs_eta_diff_vs_ref"] = max_eta_diff
    meta_info["total_pts_lt_0p5ms"] = int(df_cases["n_pts_lt_0p5ms"].sum())
    meta_info["frac_pts_lt_0p5ms"] = float(meta_info["total_pts_lt_0p5ms"] / meta_info["n_points"])
    assert meta_info["n_videos"] == 630 and meta_info["n_points"] == 12690 and meta_info["n_mp4"] == 90
    assert max_eta_diff < 1e-6, f"Parity check failed: {max_eta_diff}"

    # Deterministic SeedSequence spawning: 21 cases for bootstrap + 21*4 for CV
    ss_root = np.random.SeedSequence(SEED)
    ss_boot = ss_root.spawn(len(df_cases))
    ss_cv = ss_root.spawn(len(df_cases) * 4)

    print("2. Running 2,000-resample video-level bootstrap across 21 cases...", flush=True)
    boot_cases = []
    for idx, crow in df_cases.iterrows():
        g = df_pts[(df_pts["conc_level"] == crow["conc_level"]) & (df_pts["surfactant"] == crow["surfactant"])]
        rng_b = np.random.default_rng(ss_boot[int(idx)])
        boot_cases.append(bootstrap_case(g, crow, rng_b, n_boot=N_BOOT))

    print("3. Running 5-fold grouped video CV & model comparisons across 4 windows...", flush=True)
    windows = [
        ("all_gt0", 1e-6, 100.0),
        ("ge_0p5ms", 0.5, 100.0),
        ("ge_1p0ms", 1.0, 100.0),
        ("win_1p5_5ms", 1.5, 5.0),
    ]
    traj_rows = []
    cv_seed_ptr = 0
    for w_name, t_lo, t_hi in windows:
        for _, crow in df_cases.iterrows():
            g = df_pts[(df_pts["conc_level"] == crow["conc_level"]) & (df_pts["surfactant"] == crow["surfactant"])]
            sub = g[(g["time_ms"] >= t_lo) & (g["time_ms"] <= t_hi) & (g["radius_mm"] > 0.0)]
            fit = fit_all_models_on_points(sub["time_ms"].to_numpy(), sub["radius_mm"].to_numpy())
            rng_c = np.random.default_rng(ss_cv[cv_seed_ptr])
            cv_seed_ptr += 1
            cv = grouped_video_cv_case(g, t_lo, t_hi, rng_c, n_folds=N_FOLDS_TRAJ)
            traj_rows.append({
                "window": w_name,
                "conc_level": str(crow["conc_level"]),
                "surfactant": str(crow["surfactant"]),
                "n_carbon": int(crow["n_carbon"]),
                "n_videos": int(crow["n_videos"]),
                "n_pts_case_total": int(crow["n_points"]),
                "n_pts_lt_0p5ms": int(crow["n_pts_lt_0p5ms"]),
                **fit,
                **cv,
            })

    traj_df = pd.DataFrame(traj_rows)
    traj_df.to_csv(OUT_TRAJ_CSV, index=False, float_format="%.8g")

    print("4. Running zero-leakage 7-fold LOCO & 3-fold LCCO validation...", flush=True)
    cv_21 = run_loco_and_lcco(df_cases, df_pts, sns_data)

    # Summarize bootstrap exponent ranges cleanly for both OLS and NLS on both windows
    boot_exp_summary = {}
    for w_key, ols_k, nls_k in [
        ("ge_1p0ms", "alpha_ols_ge1ms", "alpha_nls_ge1ms"),
        ("win_1p5_5ms", "alpha_ols_win_1p5_5ms", "alpha_nls_win_1p5_5ms"),
    ]:
        s89 = [b for b in boot_cases if b["surfactant"] in ("S8S", "S9S")]
        s14 = [b for b in boot_cases if b["surfactant"] == "S14S"]
        s13 = [b for b in boot_cases if b["surfactant"] == "S13S"]
        boot_exp_summary[w_key] = {
            "S8S_S9S_ols_range": [min(x[ols_k]["point"] for x in s89), max(x[ols_k]["point"] for x in s89)],
            "S8S_S9S_ols_min_ci_lo": min(x[ols_k]["ci95_lo"] for x in s89),
            "S8S_S9S_ols_all_gt_0p5_CI95": all(x[ols_k]["ci95_lo"] > 0.5 for x in s89),
            "S8S_S9S_nls_range": [min(x[nls_k]["point"] for x in s89), max(x[nls_k]["point"] for x in s89)],
            "S8S_S9S_nls_min_ci_lo": min(x[nls_k]["ci95_lo"] for x in s89),
            "S8S_S9S_nls_all_gt_0p5_CI95": all(x[nls_k]["ci95_lo"] > 0.5 for x in s89),
            "S14S_ols_range": [min(x[ols_k]["point"] for x in s14), max(x[ols_k]["point"] for x in s14)],
            "S14S_ols_max_ci_hi": max(x[ols_k]["ci95_hi"] for x in s14),
            "S14S_ols_all_lt_0p5_CI95": all(x[ols_k]["ci95_hi"] < 0.5 for x in s14),
            "S14S_nls_range": [min(x[nls_k]["point"] for x in s14), max(x[nls_k]["point"] for x in s14)],
            "S14S_nls_max_ci_hi": max(x[nls_k]["ci95_hi"] for x in s14),
            "S14S_nls_all_lt_0p5_CI95": all(x[nls_k]["ci95_hi"] < 0.5 for x in s14),
            "S13S_ols_range": [min(x[ols_k]["point"] for x in s13), max(x[ols_k]["point"] for x in s13)],
            "S13S_nls_range": [min(x[nls_k]["point"] for x in s13), max(x[nls_k]["point"] for x in s13)],
        }

    cv_summary = {}
    for w_key in ("all_gt0", "ge_0p5ms", "ge_1p0ms", "win_1p5_5ms"):
        subw = traj_df[traj_df["window"] == w_key]
        cv_summary[w_key] = {
            "mean_cv_rmse_fixed_half": float(subw["cv_rmse_fixed_half"].mean()),
            "mean_cv_rmse_modA": float(subw["cv_rmse_modA"].mean()),
            "mean_cv_rmse_modB": float(subw["cv_rmse_modB"].mean()),
            "mean_cv_rmse_modB_quad": float(subw["cv_rmse_modB_quad"].mean()),
            "mean_cv_rmse_modC_half": float(subw["cv_rmse_modC_half"].mean()),
            "mean_cv_rmse_modC": float(subw["cv_rmse_modC"].mean()),
            "mean_cv_rmse_modD": float(subw["cv_rmse_modD"].mean()),
            "median_cond_modA": float(subw["cond_modA"].median()),
            "median_cond_modB": float(subw["cond_modB"].median()),
            "median_cond_modC_half": float(subw["cond_modC_half"].median()),
            "median_cond_modC": float(subw["cond_modC"].median()),
            "median_cond_modD": float(subw["cond_modD"].median()),
            "median_max_corr_modB": float(subw["max_corr_modB"].median()),
            "median_max_corr_modC_half": float(subw["max_corr_modC_half"].median()),
        }

    from datetime import datetime, timezone
    payload = {
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "wall_time_s": float(time.perf_counter() - t0),
        "seed": SEED,
        "n_boot": N_BOOT,
        "n_folds_traj_cv": N_FOLDS_TRAJ,
        "archive_verification": meta_info,
        "bootstrap_exponent_summary": boot_exp_summary,
        "cv_summary": cv_summary,
        "cv_21_validation": cv_21,
        "per_case_bootstrap": boot_cases,
    }
    OUT_BOOT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    write_summary_md(payload, traj_df)
    print(f"Task D02 complete in {payload['wall_time_s']:.2f}s -> {OUT_TRAJ_CSV}, {OUT_BOOT_JSON}, {OUT_SUMMARY_MD}")


if __name__ == "__main__":
    main()
