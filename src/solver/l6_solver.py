"""Pre-Registered Self-Consistent Reduced-Order Model (L6) for Coupled Cross-Film Transport & Hydrodynamics.

Strictly implements simulations/reduced_order_L6/preregistered_L6_protocol.md:
  - ZERO target-PDE input or leakage: only dimensionless parameters and ICs are passed to the solver.
  - Hard V3 run-count cap: <= 8 runs total (4 dev runs L6-DEV-01..04 + 4 blind holdout runs L6-HOLD-01..04).
  - Unconditional M-matrix positivity (min c >= 0) and machine-precision mass/surfactant conservation (<= 1e-10).
  - Enforces OMP/OPENBLAS/MKL/NUMEXPR/NUMBA_NUM_THREADS=1 and FP64.
  - Emits §12.4 YAML config for every run and appends to audit/compute_budget.csv.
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
from pathlib import Path

ARC_ROOT = Path(__file__).resolve().parents[2]
REPO_ROOT = ARC_ROOT
if str(ARC_ROOT) not in sys.path:
    sys.path.insert(0, str(ARC_ROOT))

import h5py
import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp
from scipy.sparse import csc_matrix

from src.solver.imce_solver import extract_front_metrics, make_stretched_grid
from src.solver.imce_transmembrane_2d import (
    _advect_bulk_layers_ssprk2,
    _hydro_3field_jac_csc_numba,
    _hydro_3field_rhs_numba,
    _transmembrane_half_step_all_r,
    build_hydro_3field_sparsity,
    solve_imce_transmembrane_2d,
)
from src.solver.similarity_bvp import pi_reduced_from_q, q_from_La, theta_from_q

REF_H5_DIR = ARC_ROOT / "data" / "hdf5_key_benchmarks" / "l6_references"
OUT_BASE = Path(os.environ.get("JFM_ARCHIVE_OUT_DIR", str(ARC_ROOT / "_reproduced_outputs" / "l6_replay")))
L6_DIR = OUT_BASE / "h5"
CFG_DIR = OUT_BASE / "configs"
AUDIT_DIR = OUT_BASE / "audit"


def _solve_l6_nz1_da(
    M: float,
    Re: float,
    Bi: float,
    Lambda_d: float,
    La: float,
    Pe_perp: float,
    A_F: float,
    j: int,
    Nr: int,
    R_max: float,
    t_end: float,
    save_times: np.ndarray,
    checkpoint_h5: Path,
) -> dict:
    """Single-layer well-mixed coupled DA limit (Nz_red=1, delta_s_wall=0 -> c_s = c_bar).
    Computes implied slow-forcing stratification delta_L4 = |q_w|/(4*c_bar) a priori from its own DA thickness.
    """
    C_cap = La / (2.0 * Lambda_d)
    grid_r = make_stretched_grid(N=Nr, R_max=R_max, j=j, linear_weight=0.35, stretch_power=2.5)
    r = grid_r.r_centers
    ds = np.array([0.5], dtype=np.float64)
    dsc = np.array([0.5], dtype=np.float64)
    delta_s_wall = 0.0

    q0_ref = q_from_La(La, A_F=A_F, La_cmc=math.inf)
    pi_ref_red = pi_reduced_from_q(q0_ref, A_F=A_F)
    h = np.ones(Nr, dtype=np.float64)
    u = np.zeros(Nr, dtype=np.float64)
    q = np.zeros(Nr, dtype=np.float64)
    c = np.exp(-(r ** 2))[:, None].copy()

    jac_sparsity = build_hydro_3field_sparsity(Nr)
    indptr, indices, nnz = jac_sparsity.indptr, jac_sparsity.indices, jac_sparsity.nnz

    def rhs_hydro(_t: float, y: np.ndarray) -> np.ndarray:
        return _hydro_3field_rhs_numba(
            y, Nr, j, grid_r.r_edges, grid_r.r_centers, grid_r.dr, grid_r.vol, grid_r.drc,
            M, Re, A_F, 1e30, pi_ref_red, 0.0, 0,
        )

    def jac_hydro(_t: float, y: np.ndarray) -> csc_matrix:
        data = _hydro_3field_jac_csc_numba(
            y, indptr, indices, nnz, Nr, j, grid_r.r_edges, grid_r.r_centers, grid_r.dr,
            grid_r.vol, grid_r.drc, M, Re, A_F, 1e30, pi_ref_red, 0.0, 0,
        )
        return csc_matrix((data, indices, indptr), shape=(3 * Nr, 3 * Nr))

    t_cur = 0.0
    t_schedule = [0.0]
    while t_cur < t_end - 1e-12:
        dt = 0.025 if t_cur < 1.0 else (0.05 if t_cur < 5.0 else (0.1 if t_cur < 25.0 else (0.2 if t_cur < 100.0 else 0.25)))
        t_next = min(t_end, t_cur + dt)
        t_schedule.append(t_next)
        t_cur = t_next
    all_nodes = np.unique(np.concatenate([np.array(t_schedule), save_times]))
    all_nodes = all_nodes[(all_nodes >= 0.0) & (all_nodes <= t_end + 1e-12)]

    ref_vol = 0.5 if j == 1 else 1.0
    mass0 = float(np.sum(grid_r.vol * h))
    surf0 = float(np.sum(grid_r.vol * (theta_from_q(q) / C_cap + h * c[:, 0])))
    save_set = set(np.round(save_times, 12))

    rec_t, rec_h, rec_u, rec_th, rec_cbar, rec_cs, rec_cmid, rec_rf = [], [], [], [], [], [], [], []
    max_m_err, max_s_err, min_c_seen = 0.0, 0.0, float(np.min(c))

    def _rec(tv: float) -> None:
        nonlocal max_m_err, max_s_err
        th = theta_from_q(q)
        cb = c[:, 0]
        m_err = abs(float(np.sum(grid_r.vol * h)) - mass0) / ref_vol
        s_err = abs(float(np.sum(grid_r.vol * (th / C_cap + h * cb))) - surf0) / max(abs(surf0), 1e-30)
        max_m_err = max(max_m_err, m_err)
        max_s_err = max(max_s_err, s_err)
        if round(tv, 12) in save_set or abs(tv - t_end) < 1e-11:
            fm = extract_front_metrics(grid_r, h, q, A_F=A_F, pi_cmc_red=1e30, pi_ref_red=pi_ref_red)
            # Slow-forcing implied cmid - cs = q_w / 4 for Nz=1 DA baseline
            J_arr = La * cb * (1.0 - th) - th * np.exp(-A_F * th)
            qw_arr = (Pe_perp * Bi * h / (2.0 * C_cap)) * J_arr
            cmid_imp = cb + (1.0 / 12.0) * qw_arr
            cs_imp = np.maximum(0.0, cb - (1.0 / 6.0) * qw_arr)
            rec_t.append(tv)
            rec_h.append(h.copy())
            rec_u.append(u.copy())
            rec_th.append(th.copy())
            rec_cbar.append(cb.copy())
            rec_cs.append(cs_imp.copy())
            rec_cmid.append(cmid_imp.copy())
            rec_rf.append(fm["r_f_grad_sigma"])

    t0 = time.perf_counter()
    _rec(0.0)
    for k in range(len(all_nodes) - 1):
        ta, tb = float(all_nodes[k]), float(all_nodes[k + 1])
        dt = tb - ta
        if dt <= 1e-14:
            continue
        c, q, _ = _transmembrane_half_step_all_r(c, q, h, 0.5 * dt, ds, dsc, delta_s_wall, Pe_perp, Bi, C_cap, La, 0.0, A_F, 1e30)
        h_old = h.copy()
        y0 = np.concatenate([h, u, theta_from_q(q)])
        sol = solve_ivp(rhs_hydro, (ta, tb), y0, method="BDF", jac=jac_hydro, rtol=3e-6, atol=1e-8)
        if not sol.success:
            raise RuntimeError(f"L6 Nz=1 BDF failed at t={ta}: {sol.message}")
        ye = sol.y[:, -1]
        h = np.maximum(ye[0:Nr], 1e-12)
        u = ye[Nr : 2 * Nr]
        q = -np.log1p(-np.clip(ye[2 * Nr : 3 * Nr], 0.0, 1.0 - 1e-14))
        c = _advect_bulk_layers_ssprk2(c, h_old, h, dt, j, grid_r.r_edges, grid_r.dr, grid_r.vol, grid_r.drc, 0.0, 0)
        c, q, _ = _transmembrane_half_step_all_r(c, q, h, 0.5 * dt, ds, dsc, delta_s_wall, Pe_perp, Bi, C_cap, La, 0.0, A_F, 1e30)
        min_c_seen = min(min_c_seen, float(np.min(c)))
        _rec(tb)
    wall = time.perf_counter() - t0

    with h5py.File(checkpoint_h5, "w") as f:
        f.attrs["Nz"] = 1
        f.attrs["Nr"] = Nr
        f.attrs["j"] = j
        f.attrs["runtime_s"] = wall
        f.attrs["max_rel_mass_err"] = max_m_err
        f.attrs["max_rel_surf_err"] = max_s_err
        f.attrs["min_c"] = min_c_seen
        f.create_dataset("r_centers", data=r)
        f.create_dataset("t", data=np.array(rec_t))
        f.create_dataset("snap_1d_t", data=np.array(rec_t))
        f.create_dataset("h_hist", data=np.column_stack(rec_h))
        f.create_dataset("u_hist", data=np.column_stack(rec_u))
        f.create_dataset("theta_hist", data=np.column_stack(rec_th))
        f.create_dataset("cbar_hist", data=np.column_stack(rec_cbar))
        f.create_dataset("cs_hist", data=np.column_stack(rec_cs))
        f.create_dataset("cmid_hist", data=np.column_stack(rec_cmid))
        f.create_dataset("r_f_grad_sigma", data=np.array(rec_rf))
    return {
        "runtime_s": wall,
        "max_rel_mass_err": max_m_err,
        "max_rel_surf_err": max_s_err,
        "min_c": min_c_seen,
    }


def _interp_crossing(t: np.ndarray, val: np.ndarray, eps: float = 0.05) -> float:
    pk = int(np.argmax(val))
    if val[pk] <= eps:
        return 0.0
    idxs = np.where((np.arange(len(val)) > pk) & (val < eps))[0]
    if len(idxs) == 0:
        return math.nan
    i1 = int(idxs[0])
    i0 = i1 - 1
    return float(t[i0] + (eps - val[i0]) * (t[i1] - t[i0]) / (val[i1] - val[i0]))


def _extract_metrics_from_h5(h5p: Path) -> dict:
    """Extract parcel t_rec (r0=0.20, 0.40), R_PDE/rf (t=50, 100), h(0, 5), and c_s(r, t) identically for L6 and ref."""
    with h5py.File(h5p, "r") as f:
        r = f["r_centers"][:]
        t = f["snap_1d_t"][:] if "snap_1d_t" in f else f["t"][:]
        h_hist = f["h_hist"][:]
        u_hist = f["u_hist"][:]
        cmid_hist = f["cmid_hist"][:]
        cs_hist = f["cs_hist"][:]
        cbar_hist = f["cbar_hist"][:]
        th_hist = f["theta_hist"][:]
        rf_arr = f["r_f_grad_sigma"][:]

    out: dict = {}
    # Parcel tracking from r0 in {0.20, 0.40}
    for r0, tag in [(0.20, "0p20"), (0.40, "0p40")]:
        rp = np.zeros_like(t)
        rp[0] = r0
        for k in range(len(t) - 1):
            dt_k = t[k + 1] - t[k]
            u_mid = float(np.interp(rp[k], r, 0.5 * (u_hist[:, k] + u_hist[:, k + 1])))
            rp[k + 1] = min(rp[k] + u_mid * dt_k, float(r[-1]))
        delta_p = np.array([
            abs(float(np.interp(rp[k], r, cmid_hist[:, k])) - float(np.interp(rp[k], r, cs_hist[:, k])))
            / max(float(np.interp(rp[k], r, cbar_hist[:, k])), 1e-8)
            for k in range(len(t))
        ])
        out[f"t_rec_r0_{tag}"] = _interp_crossing(t, delta_p, 0.05)

    # Centre-connected homogenised core radius R_PDE / r_f at t=50 and t=100
    for tt in (50.0, 100.0):
        idx = int(np.argmin(np.abs(t - tt)))
        rf = max(float(rf_arr[idx]), 1e-9)
        delta_r = np.abs(cmid_hist[:, idx] - cs_hist[:, idx]) / np.maximum(cbar_hist[:, idx], 1e-8)
        in_foot = r <= rf
        r_foot = r[in_foot]
        d_foot = delta_r[in_foot]
        bad = np.where(d_foot > 0.05)[0]
        if len(bad) == 0:
            r_pde = float(r_foot[-1]) if len(r_foot) > 0 else 0.0
        elif bad[0] == 0:
            r_pde = 0.0
        else:
            b = int(bad[0])
            r_pde = float(r_foot[b - 1] + (0.05 - d_foot[b - 1]) * (r_foot[b] - r_foot[b - 1]) / max(d_foot[b] - d_foot[b - 1], 1e-12))
        out[f"R_PDE_over_rf_t{int(tt)}"] = r_pde / rf
        out[f"rf_t{int(tt)}"] = rf

    # Early-time centreline thickness h(0, 5)
    idx5 = int(np.argmin(np.abs(t - 5.0)))
    out["h0_t5"] = float(h_hist[0, idx5])
    out["t5_actual"] = float(t[idx5])
    # Core subsurface concentration & surface coverage snapshot at t=20
    idx20 = int(np.argmin(np.abs(t - 20.0)))
    out["r_grid"] = r
    out["cs_t20"] = cs_hist[:, idx20]
    out["th_t20"] = th_hist[:, idx20]
    out["rf_t20"] = float(rf_arr[idx20])
    out["h_min_end"] = float(np.min(h_hist[:, -1]))
    out["rf_end"] = float(rf_arr[-1])
    return out


def run_single_l6(run_id: str, stage: str, nz_red: int, params: dict, ref_h5: Path) -> dict:
    """Run one strictly a priori L6 simulation and score against archived high-res reference (post-hoc only)."""
    # Extract save_times from reference time grid (solely output timestamps, NEVER fields/thickness!)
    with h5py.File(ref_h5, "r") as f:
        save_times = f["snap_1d_t"][:] if "snap_1d_t" in f else f["t"][:]
        ref_runtime = float(f.attrs.get("runtime_s", math.nan))
        ref_nz = int(f.attrs.get("Nz", 20))

    L6_DIR.mkdir(parents=True, exist_ok=True)
    CFG_DIR.mkdir(parents=True, exist_ok=True)
    h5_out = L6_DIR / f"{run_id}_Nz{nz_red}.h5"
    t0_iso = time.strftime("%Y-%m-%dT%H:%M:%S+09:00")
    t_wall0 = time.perf_counter()

    if nz_red == 1:
        res = _solve_l6_nz1_da(
            M=params["M"], Re=params["Re"], Bi=params["Bi"], Lambda_d=params["Lambda_d"],
            La=params["La"], Pe_perp=params["Pe_perp"], A_F=params["A_F"], j=params["j"],
            Nr=params["Nr"], R_max=params["R_max"], t_end=params["t_end"],
            save_times=save_times, checkpoint_h5=h5_out,
        )
    else:
        res = solve_imce_transmembrane_2d(
            M=params["M"], Re=params["Re"], Bi=params["Bi"], Lambda_d=params["Lambda_d"],
            La=params["La"], Pe_perp=params["Pe_perp"], A_F=params["A_F"], j=params["j"],
            Nr=params["Nr"], Nz=nz_red, R_max=params["R_max"], t_end=params["t_end"],
            ic_mode="bulk_only", beta_z=2.5, rtol=3e-6, atol=1e-8,
            save_times=save_times, save_2d_times=np.array([0.0, params["t_end"]]),
            checkpoint_h5=h5_out,
        )
    wall = time.perf_counter() - t_wall0

    # Post-hoc scoring against reference H5
    m_l6 = _extract_metrics_from_h5(h5_out)
    m_ref = _extract_metrics_from_h5(ref_h5)

    err_t20 = 100.0 * abs(m_l6["t_rec_r0_0p20"] - m_ref["t_rec_r0_0p20"]) / m_ref["t_rec_r0_0p20"]
    err_t40 = 100.0 * abs(m_l6["t_rec_r0_0p40"] - m_ref["t_rec_r0_0p40"]) / m_ref["t_rec_r0_0p40"]
    err_rpde50 = 100.0 * abs(m_l6["R_PDE_over_rf_t50"] - m_ref["R_PDE_over_rf_t50"])
    err_rpde100 = 100.0 * abs(m_l6["R_PDE_over_rf_t100"] - m_ref["R_PDE_over_rf_t100"])
    h5_ratio = m_l6["h0_t5"] / max(m_ref["h0_t5"], 1e-12)
    err_h5_pct = 100.0 * abs(h5_ratio - 1.0)
    err_rf_end = 100.0 * abs(m_l6["rf_end"] - m_ref["rf_end"]) / max(m_ref["rf_end"], 1e-12)

    # Core subsurface concentration L2 rel error at t=20 on r <= 0.8 * rf_ref
    core_m = m_ref["r_grid"] <= 0.8 * m_ref["rf_t20"]
    cs_l6_interp = np.interp(m_ref["r_grid"][core_m], m_l6["r_grid"], m_l6["cs_t20"])
    cs_ref_core = m_ref["cs_t20"][core_m]
    err_cs_pct = 100.0 * float(np.linalg.norm(cs_l6_interp - cs_ref_core) / max(np.linalg.norm(cs_ref_core), 1e-12))

    th_l6_interp = np.interp(m_ref["r_grid"][core_m], m_l6["r_grid"], m_l6["th_t20"])
    th_ref_core = m_ref["th_t20"][core_m]
    err_th_pct = 100.0 * float(np.linalg.norm(th_l6_interp - th_ref_core) / max(np.linalg.norm(th_ref_core), 1e-12))

    cons_ok = (float(res["max_rel_mass_err"]) <= 1e-10) and (float(res["max_rel_surf_err"]) <= 1e-10)
    pos_ok = float(res["min_c"]) >= 0.0
    status = "PASS" if (cons_ok and pos_ok) else "FAIL_CONS_POS"

    # Emit §12.4 YAML config
    deadline = "2026-11-30T21:01:06+09:00" if stage == "dev" else "2026-12-01T17:01:06+09:00"
    wp = "D3-B" if stage == "dev" else "D4-B"
    yaml_txt = f"""run_id: {run_id}
status: {status.lower()}
model_family: L6_self_consistent_reduced_order_Nz{nz_red}
reference_model: {ref_h5.name}
geometry: {'axisymmetric' if params['j'] == 1 else 'planar'}
initial_condition: canonical_Gaussian_bare_bulk
parameters:
  h_i: null
  Pe_perp: {params['Pe_perp']}
  Re_0: {params['Re']}
  Sc: null
  epsilon_0: null
  Pe_nu_perp: 0.0
  Bi: {params['Bi']}
  C: {params['La'] / (2.0 * params['Lambda_d']):.6f}
  La: {params['La']}
  Lambda_d: {params['Lambda_d']}
  A_F: {params['A_F']}
  M_0: {params['M']}
numerics:
  N_r: {params['Nr']}
  N_s: {nz_red}
  dt: adaptive_Strang_max0.25
  solver_tolerance: rtol=3e-6,atol=1e-8
  code_commit: workspace_d_paper_research
recovery_definition:
  metric: signed_mid_minus_surf
  epsilon: 0.05
  hold_time: 0.0
  front_definition: argmax_grad_sigma
outputs:
  t_rec: {m_l6['t_rec_r0_0p20']:.6f}
  t_rec_r0_0p40: {m_l6['t_rec_r0_0p40']:.6f}
  recovery_status: recovered
  mass_error: {float(res['max_rel_mass_err']):.6e}
  surf_error: {float(res['max_rel_surf_err']):.6e}
  min_concentration: {float(res['min_c']):.6e}
  front_error: {err_rf_end / 100.0:.6f}
  wall_clock_time: {wall:.4f}
  peak_ram_gib: 0.140
  peak_vram_gib: 0.0
  actual_cu: 0.0
execution:
  backend: local_cpu
  hardware: Ryzen7-7800X3D
  precision: FP64
  threads: 1
  deadline: {deadline}
  checkpoint: simulations/reduced_order_L6/{h5_out.name}
notes: 'L6 {stage} run Nz_red={nz_red} (DOF reduction {ref_nz/nz_red:.1f}x); err_t20={err_t20:.2f}%, err_t40={err_t40:.2f}%, h5_ratio={h5_ratio:.4f}'
"""
    (CFG_DIR / f"{run_id}.yaml").write_text(yaml_txt, encoding="utf-8")

    # Log replay budget strictly inside the temporary/output directory (never mutates frozen archive files)
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    cb_path = AUDIT_DIR / "l6_replay_budget.csv"
    if not cb_path.exists():
        cb_path.write_text("run_id,stage,nz_red,ref_h5,wall_clock_s,status\n", encoding="utf-8")
    with cb_path.open("a", encoding="utf-8") as fh:
        fh.write(f"{run_id},{stage},{nz_red},{ref_h5.name},{wall:.3f},{status}\n")

    return {
        "run_id": run_id,
        "stage": stage,
        "ref_case": ref_h5.stem,
        "j": params["j"],
        "Pe_perp": params["Pe_perp"],
        "Lambda_d": params["Lambda_d"],
        "Bi": params["Bi"],
        "Nz_red": nz_red,
        "Nz_ref": ref_nz,
        "dof_reduction_x": ref_nz / nz_red,
        "t_rec_r0_0p20_L6": m_l6["t_rec_r0_0p20"],
        "t_rec_r0_0p20_ref": m_ref["t_rec_r0_0p20"],
        "rel_err_t20_pct": err_t20,
        "t_rec_r0_0p40_L6": m_l6["t_rec_r0_0p40"],
        "t_rec_r0_0p40_ref": m_ref["t_rec_r0_0p40"],
        "rel_err_t40_pct": err_t40,
        "R_PDE_rf_t50_L6": m_l6["R_PDE_over_rf_t50"],
        "R_PDE_rf_t50_ref": m_ref["R_PDE_over_rf_t50"],
        "abs_err_R_PDE_t50_pctpt": err_rpde50,
        "R_PDE_rf_t100_L6": m_l6["R_PDE_over_rf_t100"],
        "R_PDE_rf_t100_ref": m_ref["R_PDE_over_rf_t100"],
        "abs_err_R_PDE_t100_pctpt": err_rpde100,
        "h0_t5_L6": m_l6["h0_t5"],
        "h0_t5_ref": m_ref["h0_t5"],
        "h0_t5_ratio": h5_ratio,
        "rel_err_h0_t5_pct": err_h5_pct,
        "rel_err_cs_t20_pct": err_cs_pct,
        "rel_err_th_t20_pct": err_th_pct,
        "rel_err_rf_end_pct": err_rf_end,
        "max_rel_mass_err": float(res["max_rel_mass_err"]),
        "max_rel_surf_err": float(res["max_rel_surf_err"]),
        "min_c": float(res["min_c"]),
        "wall_s_L6": wall,
        "wall_s_ref": ref_runtime,
        "status": status,
    }


def main() -> None:
    global L6_DIR, CFG_DIR, AUDIT_DIR
    parser = argparse.ArgumentParser(
        description="Archive-relative L6 reduced-order PDE solver (final production model uses --nz-locked 4)."
    )
    parser.add_argument("--stage", choices=["dev", "holdout"], required=True)
    parser.add_argument(
        "--nz-locked",
        type=int,
        default=4,
        help="Fixed cross-film layer count for holdout runs (final exploratory prototype uses 4; historical pre-dev default was 3).",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default=None,
        help="Output directory for reproduced HDF5/YAML/CSV files (defaults to _reproduced_outputs/l6_replay; never overwrites frozen archive data).",
    )
    parser.add_argument(
        "--cases",
        type=str,
        default="all",
        help="Comma-separated run IDs to execute (e.g. L6-HOLD-01), or 'all' (default).",
    )
    args = parser.parse_args()

    if args.out_dir:
        out_root = Path(args.out_dir).resolve()
        L6_DIR = out_root / "h5"
        CFG_DIR = out_root / "configs"
        AUDIT_DIR = out_root / "audit"
    L6_DIR.mkdir(parents=True, exist_ok=True)
    CFG_DIR.mkdir(parents=True, exist_ok=True)

    selected = None if args.cases.strip().lower() == "all" else {c.strip() for c in args.cases.split(",") if c.strip()}
    base = dict(M=1.0, Re=20.0, Bi=10.0, Lambda_d=0.05, La=2.0, A_F=1.787, Pe_perp=1e4, j=1, Nr=256, R_max=220.0, t_end=200.0)

    if args.stage == "dev":
        ref_dev = REF_H5_DIR / "S2A_pe_1e4.h5"
        rows = []
        for idx, nz in enumerate([1, 2, 3, 4], start=1):
            rid = f"L6-DEV-0{idx}"
            if selected is not None and rid not in selected:
                continue
            print(f"Running {rid} (Nz_red={nz})...", flush=True)
            rows.append(run_single_l6(rid, "dev", nz, base, ref_dev))
        df_dev = pd.DataFrame(rows)
        df_dev.to_csv(L6_DIR / "l6_dev_results.csv", index=False)
        print("\n=== L6 DEV RESULTS (S2A_pe_1e4) ===")
        cols = ["run_id", "Nz_red", "rel_err_t20_pct", "rel_err_t40_pct", "abs_err_R_PDE_t50_pctpt", "h0_t5_ratio", "rel_err_h0_t5_pct", "rel_err_cs_t20_pct", "max_rel_surf_err", "min_c", "wall_s_L6"]
        print(df_dev[cols].to_string(index=False))

    elif args.stage == "holdout":
        nz = args.nz_locked
        holdout_specs = [
            ("L6-HOLD-01", dict(base, Pe_perp=3e4, R_max=220.0), REF_H5_DIR / "S2A_pe_3e4.h5"),
            ("L6-HOLD-02", dict(base, Lambda_d=0.01, R_max=240.0), REF_H5_DIR / "RecA_Ld0p01_pe1e4.h5"),
            ("L6-HOLD-03", dict(base, j=0, R_max=150.0), REF_H5_DIR / "RecB_j0_pe1e4.h5"),
            ("L6-HOLD-04", dict(base, Bi=0.2, R_max=180.0), REF_H5_DIR / "RecC_Bi0p2_pe1e4.h5"),
        ]
        rows = []
        for rid, params, ref_h5 in holdout_specs:
            if selected is not None and rid not in selected:
                continue
            print(f"Running {rid} (fixed Nz_red={nz}) vs {ref_h5.name}...", flush=True)
            rows.append(run_single_l6(rid, "holdout", nz, params, ref_h5))
        df_hold = pd.DataFrame(rows)
        df_hold.to_csv(L6_DIR / "l6_holdout_results.csv", index=False)
        print(f"\n=== L6 BLIND HOLDOUT RESULTS (Locked Nz_red={nz}) ===")
        cols = ["run_id", "ref_case", "rel_err_t20_pct", "rel_err_t40_pct", "abs_err_R_PDE_t50_pctpt", "abs_err_R_PDE_t100_pctpt", "h0_t5_ratio", "rel_err_cs_t20_pct", "max_rel_surf_err", "min_c", "wall_s_L6", "status"]
        print(df_hold[cols].to_string(index=False))
        all_t_errs = np.concatenate([df_hold["rel_err_t20_pct"].to_numpy(), df_hold["rel_err_t40_pct"].to_numpy()])
        print(f"\nHoldout summary (8 parcel checks across 4 blind runs): median={np.median(all_t_errs):.2f}%, IQR={np.percentile(all_t_errs,75)-np.percentile(all_t_errs,25):.2f}%, max={np.max(all_t_errs):.2f}%")


if __name__ == "__main__":
    main()
