"""Generate all 10 publication-grade JFM vector PDF figures + 300-dpi 1.2:1 Graphical Abstract.

Standards enforced:
  - Okabe-Ito colorblind-safe palette
  - Serif typography matching JFM (STIX mathtext, 8.5-10 pt)
  - Strict British English labels (homogenised, normalised, centre-connected)
  - ZERO internal run codes (no B02/B03/B04/C03/IMCE/LOW_CBAR_MASK/S2A/RecA/RecB/RecC)
  - Vector PDFs (with rasterized=True on dense 2D mesh panels to keep manuscript.pdf < 6 MB)
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_v] = "1"

import json
import math
import sys
from pathlib import Path

ARC_ROOT = Path(__file__).resolve().parents[2]
SOLVER_DIR = ARC_ROOT / "src" / "solver"
if str(ARC_ROOT) not in sys.path:
    sys.path.insert(0, str(ARC_ROOT))
if str(SOLVER_DIR) not in sys.path:
    sys.path.insert(0, str(SOLVER_DIR))
REPO_ROOT = ARC_ROOT

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.colors import LogNorm
from matplotlib.ticker import NullFormatter
import numpy as np
import pandas as pd
from PIL import Image

from independent_solver import FrumkinParams, solve_robin
from run_c02_independent import _phi_self_consistent

OUT_BASE = Path(os.environ.get("JFM_ARCHIVE_OUT_DIR", str(ARC_ROOT / "_reproduced_outputs")))
FIG_DIR = OUT_BASE / "figures"
SUB_DIR = OUT_BASE / "submission"
VER_DIR = ARC_ROOT / "data" / "verification"
L6_DIR = ARC_ROOT / "data" / "reduced_order_L6"
L6_H5_DIR = ARC_ROOT / "data" / "hdf5_key_benchmarks" / "l6_outputs"
REF_H5_DIR = ARC_ROOT / "data" / "hdf5_key_benchmarks" / "l6_references"
FIG_H5_DIR = ARC_ROOT / "data" / "hdf5_key_benchmarks" / "figure_references"
UP_DIR = ARC_ROOT / "data" / "upstream_derived"
DER_DIR = ARC_ROOT / "data" / "derived"
AUDIT_DIR = ARC_ROOT / "reproduction_reports"
FIG_DIR.mkdir(parents=True, exist_ok=True)
SUB_DIR.mkdir(parents=True, exist_ok=True)

# Okabe-Ito colorblind-safe palette
OI = {
    "blue": "#0072B2",
    "vermilion": "#D55E00",
    "green": "#009E73",
    "orange": "#E69F00",
    "purple": "#CC79A7",
    "sky": "#56B4E9",
    "black": "#111111",
    "grey": "#666666",
    "lightgrey": "#CCCCCC",
}

plt.rcParams.update({
    "font.family": "serif",
    "mathtext.fontset": "stix",
    "font.size": 9.0,
    "axes.labelsize": 9.5,
    "axes.titlesize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.0,
    "axes.linewidth": 0.8,
    "lines.linewidth": 1.4,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.05,
})


def despine(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def panel_label(ax: plt.Axes, text: str, x: float = -0.14, y: float = 1.06) -> None:
    ax.text(x, y, text, transform=ax.transAxes, fontsize=10.5, fontweight="bold", va="top", ha="left")


def fig01_configuration() -> None:
    """Fig. 1: Physical schematic of Marangoni-driven thinning sheet, stretched coordinates, and core-rim partitioning."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.75), gridspec_kw={"width_ratios": [1.55, 1.0]})

    # (a) Physical cross-section of thinning sheet
    r = np.linspace(0.0, 1.0, 400)
    # Representative thickness profile: thin interior core + thickened outer rim + undisturbed outer sheet
    h = 0.08 + 0.04 * (r / 0.65) ** 2 + 0.58 * np.exp(-((r - 0.78) / 0.085) ** 2) + 0.34 / (1.0 + np.exp(-(r - 0.84) / 0.035))
    z_top = 0.5 * h
    z_bot = -0.5 * h

    # Fill sheet liquid
    ax1.fill_between(r, z_bot, z_top, color=OI["sky"], alpha=0.22, zorder=1)
    # Highlight homogenised core vs stratified rim
    m_core = r <= 0.62
    m_rim = (r >= 0.68) & (r <= 0.90)
    ax1.fill_between(r[m_core], z_bot[m_core], z_top[m_core], color=OI["green"], alpha=0.28, zorder=2, label="Homogenised core")
    ax1.fill_between(r[m_rim], z_bot[m_rim], z_top[m_rim], color=OI["vermilion"], alpha=0.26, zorder=2, label="Stratified shoulder")
    ax1.plot(r, z_top, color=OI["blue"], lw=1.6, zorder=3)
    ax1.plot(r, z_bot, color=OI["blue"], lw=1.6, zorder=3)
    ax1.axhline(0.0, color=OI["grey"], ls="--", lw=0.8, zorder=2)

    # Symmetry axis r=0
    ax1.axvline(0.0, color=OI["black"], ls="-", lw=1.0)
    # Markers for R_hist and r_f
    ax1.axvline(0.62, color=OI["green"], ls=":", lw=1.2)
    ax1.axvline(0.78, color=OI["vermilion"], ls=":", lw=1.2)
    ax1.text(0.31, -0.34, r"Homogenised core ($|\delta| \leq \varepsilon$)", color=OI["green"], ha="center", fontsize=8.0, fontweight="bold")
    ax1.text(0.31, -0.45, r"$0 \leq r \leq R_{\mathrm{hist}}(t)$", color=OI["green"], ha="center", fontsize=8.0)
    ax1.text(0.78, 0.50, r"Rim ($r \approx r_f$)", color=OI["vermilion"], ha="center", fontsize=8.0, fontweight="bold")
    ax1.text(0.93, 0.31, r"$h \to h_i$", color=OI["black"], ha="center", fontsize=8.0)

    # Marangoni stress arrows along top interface
    for rx in [0.18, 0.38, 0.55]:
        yt = float(np.interp(rx, r, z_top)) + 0.055
        ax1.annotate("", xy=(rx + 0.11, yt), xytext=(rx, yt),
                     arrowprops=dict(arrowstyle="->", color=OI["vermilion"], lw=1.3))
    ax1.text(0.36, 0.22, r"Marangoni stress $\partial_r\sigma = -\partial_r\Pi$", color=OI["vermilion"], ha="center", fontsize=7.8)

    # Cross-film adsorption arrows in core
    for rx in [0.22, 0.45]:
        yt = float(np.interp(rx, r, z_top))
        ax1.annotate("", xy=(rx, yt - 0.005), xytext=(rx, 0.01),
                     arrowprops=dict(arrowstyle="->", color=OI["blue"], lw=0.9))
    ax1.text(0.11, 0.36, r"Air ($\sigma(\Gamma)$)", color=OI["grey"], fontsize=8.0)
    ax1.text(0.02, 0.03, r"$z=0$", color=OI["grey"], fontsize=7.5)
    ax1.annotate("", xy=(0.97, 0.21), xytext=(0.97, -0.21), arrowprops=dict(arrowstyle="<->", color=OI["black"], lw=0.9))
    ax1.set_xlim(-0.03, 1.02)
    ax1.set_ylim(-0.56, 0.60)
    ax1.set_xlabel(r"Radial / streamwise coordinate $r / r_f(t)$ (schematic)")
    ax1.set_ylabel(r"Transverse coordinate $z / h_i$")
    ax1.set_yticks([-0.5, 0.0, 0.5])
    ax1.set_xticks([0.0, 0.62, 0.78, 1.0])
    ax1.set_xticklabels([r"$0$", r"$R_{\mathrm{hist}}/r_f$", r"$1$", r"$r>r_f$"])
    despine(ax1)
    panel_label(ax1, "(a)", x=-0.12, y=1.07)

    # (b) Stretched coordinate s = z/h in [-1/2, 1/2]: velocity u(s) & concentration c(s)
    s = np.linspace(-0.5, 0.5, 200)
    u_prof = 0.62 + 0.75 * (s ** 2 - 1.0 / 12.0)
    c_prof = 0.90 - 0.55 * (4.0 * s ** 2)
    ax2.fill_betweenx(s, 0.0, 1.05, color="#F7F7F7", zorder=0)
    ax2.plot(u_prof, s, color=OI["vermilion"], lw=1.6, label=r"$u(s) = \bar{u} + U_2(s^2-\frac{1}{12})$")
    ax2.axvline(0.62, color=OI["vermilion"], ls=":", lw=1.0, alpha=0.8)
    ax2.plot(c_prof, s, color=OI["blue"], lw=1.6, ls="--", label=r"$\hat{c}(s) \simeq \bar{c} - q_w(s^2-\frac{1}{12})$")
    ax2.axhline(0.5, color=OI["black"], lw=1.2)
    ax2.axhline(-0.5, color=OI["black"], lw=1.2)
    ax2.axhline(0.0, color=OI["grey"], ls="--", lw=0.7)
    ax2.annotate(r"$- \partial_s\hat{c}|_{1/2} = q_w$", xy=(0.35, 0.5), xytext=(0.42, 0.36),
                 arrowprops=dict(arrowstyle="->", color=OI["blue"], lw=0.9), fontsize=7.8, color=OI["blue"])
    ax2.annotate(r"$\Delta u = U_2/4$", xy=(0.74, 0.5), xytext=(0.68, 0.22),
                 arrowprops=dict(arrowstyle="->", color=OI["vermilion"], lw=0.9), fontsize=7.8, color=OI["vermilion"])
    ax2.set_xlim(0.20, 1.05)
    ax2.set_ylim(-0.56, 0.58)
    ax2.set_yticks([-0.5, 0.0, 0.5])
    ax2.set_yticklabels([r"$-1/2$", r"$0$", r"$+1/2$"])
    ax2.set_xlabel(r"Normalised cross-film profiles")
    ax2.set_ylabel(r"Stretched coordinate $s = z/h$")
    ax2.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=7.3)
    despine(ax2)
    panel_label(ax2, "(b)", x=-0.18, y=1.07)

    fig.tight_layout(w_pad=1.6)
    fig.savefig(FIG_DIR / "fig01_configuration.pdf")
    plt.close(fig)


def fig02_history_and_memory() -> None:
    """Fig. 2: History-dependent clock (T01) + Duhamel memory truncation (T04-001) + Sign-flip multi-metric (T04-002)."""
    fig, axes = plt.subplots(1, 3, figsize=(7.6, 2.55))

    # (a) Recompute clean T01-001 & T01-002 trajectories (0.5 s each, N_s=65, purely for dense curve plotting)
    params = FrumkinParams(Pe_perp=1e4, C=20.0, La=2.0, Bi=10.0, A_a=0.0, A_d=1.787)
    t_eval = np.unique(np.concatenate([np.geomspace(1e-2, 10.0, 60), np.linspace(10.0, 100.0, 100)]))
    r1 = solve_robin((0.0, 100.0), params, c0=1.0,
                     h=lambda t: (1.0 + 0.1 * t) ** (-1.0),
                     dh_dt=lambda t: -0.1 * (1.0 + 0.1 * t) ** (-2.0),
                     N_s=65, t_eval=t_eval, rtol=1e-9, atol=1e-11)
    r2 = solve_robin((0.0, 100.0), params, c0=1.0,
                     h=lambda t: (1.0 + 10.0 * (t / 100.0) ** 4) ** (-1.0),
                     dh_dt=lambda t: -40.0 * (t ** 3 / 100.0 ** 4) * (1.0 + 10.0 * (t / 100.0) ** 4) ** (-2.0),
                     N_s=65, t_eval=t_eval, rtol=1e-9, atol=1e-11)
    d1 = np.abs(r1.c_mid - r1.c_plus) / np.maximum(r1.c_bar, 1e-12)
    d2 = np.abs(r2.c_mid - r2.c_plus) / np.maximum(r2.c_bar, 1e-12)

    ax = axes[0]
    ax.plot(r1.h, d1, color=OI["blue"], label=r"Early power law ($\tau_\perp{=}0.443$)")
    ax.plot(r2.h, d2, color=OI["vermilion"], ls="--", label=r"Delayed quartic ($\tau_\perp{=}0.161$)")
    ax.scatter([r1.h[-1], r2.h[-1]], [d1[-1], d2[-1]], color=[OI["blue"], OI["vermilion"]], s=26, zorder=5)
    ax.annotate(r"$4.27\times$ at equal $\tilde{h}{=}0.091$", xy=(r2.h[-1], d2[-1]), xytext=(0.24, 0.36),
                arrowprops=dict(arrowstyle="->", color=OI["black"], lw=0.8), fontsize=7.6)
    ax.invert_xaxis()
    ax.set_xlabel(r"Instantaneous thickness $\tilde{h}(\tilde{t})$")
    ax.set_ylabel(r"Stratification $|\delta|$")
    ax.set_ylim(0.0, 1.02)
    ax.legend(loc="lower left", frameon=False, fontsize=7.3)
    despine(ax)
    panel_label(ax, "(a)", x=-0.20, y=1.07)

    # (b) T04-001 memory truncation errors vs tau_perp
    df_t04 = pd.read_csv(VER_DIR / "t04_memory_truncation.csv")
    d01 = df_t04[(df_t04["run_id"] == "T04-001") & (df_t04["tau"] >= 0.04)]
    ax = axes[1]
    ax.semilogy(d01["tau"], np.maximum(d01["abs_err_ord0"], 1e-10), color=OI["vermilion"], label=r"0th order ($q_w/4\bar{c}$)")
    ax.semilogy(d01["tau"], np.maximum(d01["abs_err_ord1"], 1e-10), color=OI["blue"], ls="--", label=r"1st order ($-q_w'/192\bar{c}$)")
    ax.semilogy(d01["tau"], np.maximum(d01["abs_err_ord2"], 1e-10), color=OI["green"], ls="-.", label=r"2nd order ($+q_w''/7680\bar{c}$)")
    ax.axvline(0.15, color=OI["grey"], ls=":", lw=0.9)
    ax.set_xlabel(r"Diffusive clock $\tau_\perp$")
    ax.set_ylabel(r"Absolute truncation error $|\Delta\delta|$")
    ax.set_ylim(1e-8, 2e-1)
    ax.legend(loc="lower left", frameon=False, fontsize=7.1)
    despine(ax)
    panel_label(ax, "(b)", x=-0.22, y=1.07)

    # (c) T04-002 flux sign-flip: signed delta vs delta_range & delta_rms
    d02 = df_t04[df_t04["run_id"] == "T04-002"]
    ax = axes[2]
    ax.plot(d02["tau"], d02["delta_signed_cheb"], color=OI["blue"], label=r"Signed $\delta$")
    ax.plot(d02["tau"], d02["delta_range_cheb"], color=OI["vermilion"], ls="--", label=r"Range $\delta_{\mathrm{range}}$")
    ax.plot(d02["tau"], d02["delta_rms_cheb"], color=OI["green"], ls="-.", label=r"RMS $\delta_{\mathrm{rms}}$")
    ax.axhline(0.0, color=OI["grey"], lw=0.7)
    ax.axhline(0.05, color=OI["grey"], ls=":", lw=0.8)
    ax.axhline(-0.05, color=OI["grey"], ls=":", lw=0.8)
    ax.set_xlabel(r"Diffusive clock $\tau_\perp$")
    ax.set_ylabel(r"Stratification metrics")
    ax.legend(loc="upper right", frameon=False, fontsize=7.3)
    despine(ax)
    panel_label(ax, "(c)", x=-0.20, y=1.07)

    fig.tight_layout(w_pad=1.2)
    fig.savefig(FIG_DIR / "fig02_history_and_memory.pdf")
    plt.close(fig)


def fig03_general_beta_and_bi() -> None:
    """Fig. 3: General-beta conditional collapse (T02) + finite-Bi monotonic peak_delta & Phi_eq vs Phi_dyn (T05/T06)."""
    df_t02 = pd.read_csv(VER_DIR / "t02_general_beta.csv")
    df_bi = pd.read_csv(VER_DIR / "t05_t06_bi_phi_audit.csv")

    fig, axes = plt.subplots(1, 3, figsize=(7.6, 2.55))

    # (a) Slope comparison: raw delta vs normalised delta/Phi across beta in {0.25..2.0}
    ax = axes[0]
    b = df_t02["beta"].to_numpy()
    ax.plot(b, df_t02["slope_delta_over_Phi_vs_tau"], "o-", color=OI["blue"], label=r"Normalised $\delta/\Phi_{\mathrm{eq}}$")
    ax.plot(b, df_t02["slope_raw_delta_vs_tau"], "s--", color=OI["vermilion"], label=r"Raw $\delta$")
    ax.axhline(-1.0, color=OI["black"], ls=":", lw=1.0, label=r"Theory ($-1$)")
    ax.set_xlabel(r"Thinning exponent $\beta$")
    ax.set_ylabel(r"Log--log slope vs $\tau_\perp$")
    ax.set_ylim(-1.28, -0.60)
    ax.legend(loc="lower left", frameon=False, fontsize=7.3)
    despine(ax)
    panel_label(ax, "(a)", x=-0.22, y=1.07)

    # (b) Plateau comparison: measured median (tau * delta / Phi) vs theory beta / [8(2beta+1)]
    ax = axes[1]
    b_dense = np.linspace(0.15, 2.15, 100)
    ax.plot(b_dense, b_dense / (8.0 * (2.0 * b_dense + 1.0)), color=OI["black"], lw=1.4, label=r"$\beta/[8(2\beta+1)]$")
    ax.scatter(b, df_t02["plateau_measured"], color=OI["blue"], s=36, zorder=5, label=r"Chebyshev ($N_s{=}65$)")
    ax.set_xlabel(r"Thinning exponent $\beta$")
    ax.set_ylabel(r"Normalised plateau $\tau_\perp \delta / \Phi_{\mathrm{eq}}$")
    ax.set_ylim(0.01, 0.062)
    ax.legend(loc="lower right", frameon=False, fontsize=7.5)
    despine(ax)
    panel_label(ax, "(b)", x=-0.22, y=1.07)

    # (c) Finite-Bi monotonic peak_delta (resolving A10) for beta=1 & beta=2/3
    ax = axes[2]
    b1 = df_bi[(df_bi["C"] == 20.0) & (np.isclose(df_bi["A_F"], 1.787)) & (np.isclose(df_bi["beta"], 1.0)) & (df_bi["source_type"].str.contains("1d"))].sort_values("Bi")
    b23 = df_bi[(df_bi["C"] == 20.0) & (np.isclose(df_bi["A_F"], 1.787)) & (np.isclose(df_bi["beta"], 2.0 / 3.0, atol=0.01)) & (df_bi["source_type"].str.contains("1d"))].sort_values("Bi")
    ax.semilogx(b1["Bi"], b1["peak_delta_signed"], "o-", color=OI["blue"], label=r"$\beta = 1$ (axisymmetric)")
    ax.semilogx(b23["Bi"], b23["peak_delta_signed"], "s--", color=OI["vermilion"], label=r"$\beta = 2/3$ (planar)")
    ax.set_xlabel(r"Biot number $\mathrm{Bi}$")
    ax.set_ylabel(r"Peak stratification $\delta_{\max}$")
    ax.set_ylim(0.35, 1.02)
    ax.legend(loc="lower right", frameon=False, fontsize=7.5)
    despine(ax)
    panel_label(ax, "(c)", x=-0.22, y=1.07)

    fig.tight_layout(w_pad=1.25)
    fig.savefig(FIG_DIR / "fig03_general_beta_and_bi.pdf")
    plt.close(fig)


def fig04_verification_and_error_budget() -> None:
    """Fig. 4: (a) Eshima 2026 linear benchmark (H01); (b) Grid convergence core vs non-asymptotic rim (H07); (c) 4-tier velocity modal error."""
    df_h07 = pd.read_csv(VER_DIR / "h07_h08_rim_asym_audit.csv")
    df_gci = pd.read_csv(UP_DIR / "grid_time_convergence.csv")

    fig, axes = plt.subplots(1, 3, figsize=(7.6, 2.55))

    # (a) Eshima 2026 benchmark: r_f(t) vs exact similarity BVP eta_f * sqrt(t)
    ax = axes[0]
    h01_h5 = FIG_H5_DIR / "H01_001_eshima_pe10_Nr512.h5"
    with h5py.File(h01_h5, "r") as f:
        t01 = f["t"][:]
        rf01 = f["r_f_grad_sigma"][:]
    s1_100 = FIG_H5_DIR / "S1_eshima_pe100.h5"
    with h5py.File(s1_100, "r") as f:
        t100 = f["t"][:]
        rf100 = f["r_f_grad_sigma"][:]
    eta_bvp = 1.58514065
    t_line = np.linspace(0.0, 50.0, 120)
    ax.plot(t_line, eta_bvp * np.sqrt(t_line), color=OI["black"], lw=1.3, ls="--", label=r"Similarity BVP ($\eta_f{=}1.585$)")
    ax.plot(t01, rf01, color=OI["blue"], label=r"2D PDE ($\mathrm{Pe}_\perp{=}10, N_r{=}512$)")
    ax.plot(t100, rf100, color=OI["vermilion"], ls=":", lw=1.6, label=r"2D PDE ($\mathrm{Pe}_\perp{=}100, N_r{=}256$)")
    ax.set_xlabel(r"Dimensionless time $\tilde{t}$")
    ax.set_ylabel(r"Spreading front $\tilde{r}_f(\tilde{t})$")
    ax.legend(loc="lower right", frameon=False, fontsize=7.0)
    despine(ax)
    panel_label(ax, "(a)", x=-0.20, y=1.07)

    # (b) Radial convergence Nr = 256..2048: Core D_I vs Rim D_II
    ax = axes[1]
    nr_sub = df_gci[(df_gci["Nz"] == 20) & (np.isclose(df_gci["dt_split_fixed"], 0.25)) & (np.isinf(df_gci["Pe_b"])) & (np.isclose(df_gci["Pe_perp"], 3e4))].sort_values("Nr")
    ax2 = ax.twinx()
    l1 = ax.plot(nr_sub["Nr"], 1000.0 * nr_sub["D_I_mass"], "o-", color=OI["blue"], label=r"Core $10^3 D_{\mathrm{I}}$ (conv.)")
    l2 = ax2.plot(nr_sub["Nr"], nr_sub["D_II_mass"], "s--", color=OI["vermilion"], label=r"Rim $D_{\mathrm{II}}$ (non-asymp.)")
    ax.set_xscale("log", base=2)
    ax.set_xticks([256, 512, 1024, 2048])
    ax.set_xticklabels(["256", "512", "1024", "2048"])
    ax.set_xlabel(r"Radial grid resolution $N_r$")
    ax.set_ylabel(r"Core stratification $10^3 D_{\mathrm{I}}$", color=OI["blue"])
    ax2.set_ylabel(r"Rim stratification $D_{\mathrm{II}}$", color=OI["vermilion"])
    ax.spines["top"].set_visible(False)
    ax2.spines["top"].set_visible(False)
    lines = l1 + l2
    ax.legend(lines, [l.get_label() for l in lines], loc="upper left", frameon=False, fontsize=7.0)
    panel_label(ax, "(b)", x=-0.22, y=1.07)

    # (c) 4-tier normal velocity modal hierarchy (S2A_pe_1e4 at eps_0=1.049, Re_0=20)
    ax = axes[2]
    m_rows = df_h07[df_h07["audit_group"] == "H08_FourTier_Velocity_Modal"]
    tiers = ["plug", "u2_1mode", "u2_u4_2mode"]
    tlabels = ["Plug", r"1-mode $U_2$", r"2-mode $U_2{+}U_4$"]
    vals_core = [float(m_rows[m_rows["metric"] == f"S2A_pe_1e4_RegI_eps1.049_Re20__{t}"]["fine_value"].iloc[0]) for t in tiers]
    vals_rim = [float(m_rows[m_rows["metric"] == f"S2A_pe_1e4_RegII_eps1.049_Re20__{t}"]["fine_value"].iloc[0]) for t in tiers]
    x = np.arange(len(tiers))
    w = 0.35
    ax.bar(x - w / 2, vals_core, w, color=OI["blue"], label=r"Core ($\epsilon_0{=}1.05$)")
    ax.bar(x + w / 2, vals_rim, w, color=OI["vermilion"], label=r"Rim ($\epsilon_0{=}1.05$)")
    ax.set_yscale("log")
    ax.set_ylim(2e-4, 4.0)
    ax.set_xticks(x)
    ax.set_xticklabels(tlabels, fontsize=7.8)
    ax.set_ylabel(r"Max $|\Delta\delta|$ vs full-normal")
    ax.legend(loc="upper right", frameon=False, fontsize=7.2)
    despine(ax)
    panel_label(ax, "(c)", x=-0.22, y=1.07)

    fig.tight_layout(w_pad=1.35)
    fig.savefig(FIG_DIR / "fig04_verification_and_error_budget.pdf")
    plt.close(fig)


def fig05_scaling_2d_and_frumkin() -> None:
    """Fig. 5: (a) 2D Pe_perp scaling j=1 (1/3) & j=0 (3/7) + rim capture; (b) Frumkin A_F impact on t_rec & Phi_eq; (c) Adjacent slopes."""
    df_pe = pd.read_csv(UP_DIR / "pe_scaling.csv")
    df_af = pd.read_csv(UP_DIR / "af_phi_check.csv")
    df_sl = pd.read_csv(UP_DIR / "pe_scaling_slopes.csv")

    fig, axes = plt.subplots(1, 3, figsize=(7.6, 2.55))

    # (a) t_rec vs Pe_perp for j=1 and j=0 (eps=0.05)
    ax = axes[0]
    j1_20 = df_pe[(df_pe["j"] == 1) & (df_pe["metric_source"] == "parcel_r0_0p20") & (np.isclose(df_pe["eps"], 0.05))].sort_values("Pe_perp")
    j1_40 = df_pe[(df_pe["j"] == 1) & (df_pe["metric_source"] == "parcel_r0_0p40") & (np.isclose(df_pe["eps"], 0.05))].sort_values("Pe_perp")
    j0_20 = df_pe[(df_pe["j"] == 0) & (df_pe["metric_source"] == "parcel_r0_0p20") & (np.isclose(df_pe["eps"], 0.05))].sort_values("Pe_perp")
    j0_40 = df_pe[(df_pe["j"] == 0) & (df_pe["metric_source"] == "parcel_r0_0p40") & (np.isclose(df_pe["eps"], 0.05))].sort_values("Pe_perp")

    ax.loglog(j1_20["Pe_perp"], j1_20["t_rec"], "o-", color=OI["blue"], label=r"Axisym. $r_0{=}0.20$")
    ax.loglog(j1_40["Pe_perp"], j1_40["t_rec"], "o:", color=OI["sky"], label=r"Axisym. $r_0{=}0.40$")
    ax.loglog(j0_20["Pe_perp"], j0_20["t_rec"], "s-", color=OI["vermilion"], label=r"Planar $r_0{=}0.20$")
    ax.loglog(j0_40["Pe_perp"], j0_40["t_rec"], "s:", color=OI["orange"], label=r"Planar $r_0{=}0.40$")

    pe_ref = np.array([2e2, 5e4])
    ax.loglog(pe_ref, 0.42 * (pe_ref ** (1.0 / 3.0)), color=OI["blue"], ls="--", lw=0.9, alpha=0.7)
    ax.loglog(pe_ref, 0.40 * (pe_ref ** (3.0 / 7.0)), color=OI["vermilion"], ls="--", lw=0.9, alpha=0.7)
    ax.text(2e3, 3.0, r"$\propto \mathrm{Pe}_\perp^{1/3}$", color=OI["blue"], fontsize=8.0)
    ax.text(4e2, 14.0, r"$\propto \mathrm{Pe}_\perp^{3/7}$", color=OI["vermilion"], fontsize=8.0)
    ax.annotate("Rim capture", xy=(1e5, float(j0_40["t_rec"].iloc[-1])), xytext=(3.5e3, 85.0),
                arrowprops=dict(arrowstyle="->", color=OI["black"], lw=0.8), fontsize=7.5)
    ax.set_xlabel("Cross-film Péclet number " + r"$\mathrm{Pe}_\perp$")
    ax.set_ylabel(r"Recovery time $\tilde{t}_{\mathrm{rec}}$ ($\varepsilon{=}0.05$)")
    ax.legend(loc="lower right", frameon=False, fontsize=6.8)
    despine(ax)
    panel_label(ax, "(a)", x=-0.22, y=1.07)

    # (b) Frumkin A_F sweep at Pe_perp=1e4
    ax = axes[1]
    af20 = df_af[(df_af["metric_source"] == "parcel_r0_0p20") & (np.isclose(df_af["eps"], 0.05))].sort_values("A_F")
    af40 = df_af[(df_af["metric_source"] == "parcel_r0_0p40") & (np.isclose(df_af["eps"], 0.05))].sort_values("A_F")
    ax2 = ax.twinx()
    l1 = ax.plot(af20["A_F"], af20["t_rec"], "o-", color=OI["blue"], label=r"$\tilde{t}_{\mathrm{rec}}$ ($r_0{=}0.20$)")
    l2 = ax.plot(af40["A_F"], af40["t_rec"], "s--", color=OI["sky"], label=r"$\tilde{t}_{\mathrm{rec}}$ ($r_0{=}0.40$)")
    l3 = ax2.plot(af20["A_F"], af20["Phi_unclipped_at_trec"], "^:", color=OI["vermilion"], label=r"$\Phi_{\mathrm{eq}}(\tilde{t}_{\mathrm{rec}})$")
    ax.set_xlabel(r"Frumkin cohesion parameter $A_F$")
    ax.set_ylabel(r"Recovery time $\tilde{t}_{\mathrm{rec}}$", color=OI["blue"])
    ax2.set_ylabel(r"Capacity factor $\Phi_{\mathrm{eq}}$", color=OI["vermilion"])
    ax.spines["top"].set_visible(False)
    ax2.spines["top"].set_visible(False)
    ls_all = l1 + l2 + l3
    ax.legend(ls_all, [l.get_label() for l in ls_all], loc="center left", frameon=False, fontsize=7.0)
    panel_label(ax, "(b)", x=-0.22, y=1.07)

    # (c) Global log-log slopes vs tolerance eps
    ax = axes[2]
    for jval, col, mk, lab, theo in [
        (1, OI["blue"], "o", r"Axisym. ($r_0{=}0.20$)", 1.0 / 3.0),
        (0, OI["vermilion"], "s", r"Planar ($r_0{=}0.20$)", 3.0 / 7.0),
    ]:
        sub = df_sl[(df_sl["j"] == jval) & (df_sl["metric_source"] == "parcel_r0_0p20")].sort_values("eps")
        ax.errorbar(sub["eps"], sub["global_loglog_slope"], yerr=sub["slope_se"], fmt=mk + "-", color=col, capsize=3, label=lab)
        ax.axhline(theo, color=col, ls="--", lw=0.9, alpha=0.75)
    ax.set_xlabel(r"Tolerance $\varepsilon$")
    ax.set_ylabel(r"Fitted $\mathrm{Pe}_\perp$ exponent")
    ax.set_ylim(0.28, 0.49)
    ax.set_xticks([0.02, 0.05, 0.10])
    ax.legend(loc="lower right", frameon=False, fontsize=7.2)
    despine(ax)
    panel_label(ax, "(c)", x=-0.22, y=1.07)

    fig.tight_layout(w_pad=1.35)
    fig.savefig(FIG_DIR / "fig05_scaling_2d_and_frumkin.pdf")
    plt.close(fig)


def fig06_core_rim_and_local_scales() -> None:
    """Fig. 6: (a) 2D concentration field c_hat(r/rf, s) at Pe=3e4; (b) R_PDE/rf vs R_hist/rf; (c) Local scales eps_loc & S_loc (H04)."""
    fig, axes = plt.subplots(1, 3, figsize=(7.6, 2.6))

    # (a) 2D c_hat(r/rf, s) heatmap from high-res B03_Pe3e4_Nr2048 at late snapshot
    h5p = FIG_H5_DIR / "B03_Pe3e4_Nr2048_Nz20_dt025_PeBinf.h5"
    with h5py.File(h5p, "r") as f:
        r = f["r_centers"][:]
        s = f["s_centers"][:]
        t = f["t"][:]
        rf_arr = f["r_f_grad_sigma"][:]
        c2d = f["c_2d_snaps"][:]  # (Nt2d, Nr, Nz) or (Nr, Nz, Nt2d)
        t2d = f["snap_2d_t"][:]
        cbar_h = f["cbar_hist"][:]
        cmid_h = f["cmid_hist"][:]
        cs_h = f["cs_hist"][:]
        h_h = f["h_hist"][:]
        u_h = f["u_hist"][:]

    # Determine c2d axis layout cleanly
    if c2d.shape[0] == len(t2d):
        c_snap = c2d[-1]  # (Nr, Nz)
    else:
        c_snap = c2d[:, :, -1]
    rf_end = float(rf_arr[-1])
    rrf = r / rf_end
    m_plot = rrf <= 1.30
    c_norm = c_snap[m_plot, :] / np.maximum(np.mean(c_snap[m_plot, :], axis=1, keepdims=True), 1e-4)

    ax = axes[0]
    RR, SS = np.meshgrid(rrf[m_plot], s, indexing="ij")
    pcm = ax.pcolormesh(RR, SS, c_norm, shading="auto", cmap="cividis", vmin=0.3, vmax=1.4, rasterized=True)
    ax.axvline(0.94, color=OI["vermilion"], ls="--", lw=1.2)
    ax.text(0.45, 0.25, "Homogenised\ncore", color="white", ha="center", va="center", fontsize=8.0, fontweight="bold")
    ax.text(1.10, 0.25, "Rim", color="white", ha="center", va="center", fontsize=8.0, fontweight="bold")
    cb = fig.colorbar(pcm, ax=ax, pad=0.02, fraction=0.05)
    cb.set_label(r"$\hat{c}/\bar{c}$", fontsize=8.0)
    cb.ax.tick_params(labelsize=7.2)
    ax.set_xlabel(r"Normalised radius $r / r_f$")
    ax.set_ylabel(r"Stretched coordinate $s$")
    ax.set_yticks([0.0, 0.25, 0.5])
    panel_label(ax, "(a)", x=-0.22, y=1.07)

    # (b) Time evolution of centre-connected R_PDE/rf vs R_hist/rf (from B03_Pe3e4_Nr2048)
    ax = axes[1]
    rpde_over_rf = []
    t_valid = []
    for k in range(1, len(t)):
        rf_k = float(rf_arr[k])
        if rf_k <= 0.1:
            continue
        delta_k = np.abs(cmid_h[:, k] - cs_h[:, k]) / np.maximum(cbar_h[:, k], 1e-8)
        m_f = r <= rf_k
        rf_loc = r[m_f]
        df_loc = delta_k[m_f]
        bad = np.where(df_loc > 0.05)[0]
        if len(bad) == 0:
            rpde = float(rf_loc[-1])
        elif bad[0] == 0:
            rpde = 0.0
        else:
            b = int(bad[0])
            rpde = float(rf_loc[b - 1] + (0.05 - df_loc[b - 1]) * (rf_loc[b] - rf_loc[b - 1]) / max(df_loc[b] - df_loc[b - 1], 1e-12))
        rpde_over_rf.append(rpde / rf_k)
        t_valid.append(float(t[k]))

    # Also plot R_PDE/rf from L6-HOLD-01 (S2A_pe_3e4 at Nz=4) vs full S2A_pe_3e4 (Nz=20)
    with h5py.File(L6_H5_DIR / "L6-HOLD-01_Nz4.h5", "r") as fl6:
        tl6 = fl6["t"][:]
        rl6 = fl6["r_centers"][:]
        rfl6 = fl6["r_f_grad_sigma"][:]
        cml6, csl6, cbl6 = fl6["cmid_hist"][:], fl6["cs_hist"][:], fl6["cbar_hist"][:]
    rpde_l6 = []
    for k in range(1, len(tl6)):
        rf_k = max(float(rfl6[k]), 1e-6)
        dk = np.abs(cml6[:, k] - csl6[:, k]) / np.maximum(cbl6[:, k], 1e-8)
        mf = rl6 <= rf_k
        bad = np.where(dk[mf] > 0.05)[0]
        rp = float(rl6[mf][-1]) if len(bad) == 0 else (0.0 if bad[0] == 0 else float(rl6[mf][bad[0] - 1]))
        rpde_l6.append(rp / rf_k)

    ax.plot(t_valid, rpde_over_rf, color=OI["blue"], label=r"Full 2D PDE ($N_r{=}2048$)")
    ax.plot(tl6[1:], rpde_l6, color=OI["vermilion"], ls="--", label=r"Reduced $N_z^{\mathrm{red}}{=}4$ (holdout)")
    ax.axhline(0.941, color=OI["green"], ls=":", lw=1.0, label=r"$R_{\mathrm{hist}}/r_f$ at $\tilde{t}{=}50$")
    ax.set_xlim(0.0, 52.0)
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel(r"Dimensionless time $\tilde{t}$")
    ax.set_ylabel(r"Homogenised core $R_{\mathrm{PDE}} / r_f$")
    ax.legend(loc="lower right", frameon=False, fontsize=7.0)
    despine(ax)
    panel_label(ax, "(b)", x=-0.22, y=1.07)

    # (c) Local aspect ratio eps_loc in core vs rim at eps_0 = 1.049 (H04)
    df_h04 = pd.read_csv(VER_DIR / "h04_local_scales.csv")
    ax = axes[2]
    sh = df_h04[df_h04["case_id"] == "Sh_pe1e4_dyn_hiL1p05"]
    sh_c = sh[sh["zone"] == "Core_RegI"].sort_values("t_tilde")
    sh_r = sh[sh["zone"] == "Rim_RegII"].sort_values("t_tilde")
    ax.semilogy(sh_c["t_tilde"], sh_c["eps_loc_med"], "o-", color=OI["blue"], label=r"Core $\epsilon_{\mathrm{loc,med}}$")
    ax.semilogy(sh_r["t_tilde"], sh_r["eps_loc_med"], "s--", color=OI["vermilion"], label=r"Rim $\epsilon_{\mathrm{loc,med}}$")
    ax.semilogy(sh_r["t_tilde"], sh_r["S_loc_max"], "^:", color=OI["orange"], label=r"Rim slope $S_{\mathrm{loc,max}}$")
    ax.axhline(0.1, color=OI["grey"], ls=":", lw=0.9)
    ax.text(30.0, 0.13, r"$\epsilon_{\mathrm{loc}} = 0.1$", color=OI["grey"], fontsize=7.5)
    ax.set_xlabel(r"Dimensionless time $\tilde{t}$ ($\epsilon_0{=}1.05$)")
    ax.set_ylabel(r"Local shallow-sheet scales")
    ax.set_ylim(2e-4, 15.0)
    ax.legend(loc="lower left", frameon=False, fontsize=7.0)
    despine(ax)
    panel_label(ax, "(c)", x=-0.22, y=1.07)

    fig.tight_layout(w_pad=1.25)
    fig.savefig(FIG_DIR / "fig06_core_rim_and_local_scales.pdf")
    plt.close(fig)


def fig07_hydro_feedback_and_L6() -> None:
    """Fig. 7: (a) Early-time thinning throttling h(0,t) full PDE vs DA vs L6; (b) L1-L5 vs L6 error hierarchy; (c) L6 4 blind holdouts."""
    df_g4 = pd.read_csv(UP_DIR / "g4_level_comparison_detail.csv")
    df_hold = pd.read_csv(L6_DIR / "l6_holdout_results.csv")

    fig, axes = plt.subplots(1, 3, figsize=(7.6, 2.6))

    # (a) Early-time centreline thickness h(0, t) on canonical Pe_perp=1e4
    ax = axes[0]
    with h5py.File(REF_H5_DIR / "S2A_pe_1e4.h5", "r") as f:
        t_ref, h_ref = f["t"][:], f["h_hist"][0, :]
    with h5py.File(L6_H5_DIR / "L6-DEV-01_Nz1.h5", "r") as f:
        t_da, h_da = f["t"][:], f["h_hist"][0, :]
    with h5py.File(L6_H5_DIR / "L6-DEV-04_Nz4.h5", "r") as f:
        t_l6, h_l6 = f["t"][:], f["h_hist"][0, :]

    ax.semilogy(t_ref, h_ref, color=OI["black"], lw=1.6, label=r"Full 2D PDE ($N_z{=}20$)")
    ax.semilogy(t_l6, h_l6, color=OI["blue"], ls="--", lw=1.5, label=r"Coupled L6 ($N_z^{\mathrm{red}}{=}4$)")
    ax.semilogy(t_da, h_da, color=OI["vermilion"], ls=":", lw=1.6, label=r"Depth-avg. ($N_z{=}1$)")
    ax.annotate(r"$5.9\times$ thinner", xy=(5.0, float(np.interp(5.0, t_da, h_da))), xytext=(12.0, 0.035),
                arrowprops=dict(arrowstyle="->", color=OI["vermilion"], lw=0.8), fontsize=7.6, color=OI["vermilion"])
    ax.set_xlim(0.0, 35.0)
    ax.set_ylim(2e-3, 1.3)
    ax.set_xlabel(r"Dimensionless time $\tilde{t}$")
    ax.set_ylabel(r"Centreline thickness $\tilde{h}(0,\tilde{t})$")
    ax.legend(loc="upper right", frameon=False, fontsize=7.0)
    despine(ax)
    panel_label(ax, "(a)", x=-0.22, y=1.07)

    # (b) L1-L5 (N=28) alongside strictly paired 4-case (8-check) frozen holdout L4/L5/L6
    ax = axes[1]
    sub05 = df_g4[np.isclose(df_g4["eps"], 0.05)]
    df_paired = pd.read_csv(AUDIT_DIR / "V5.1.1_paired_L4_L5_L6.csv")
    df_ph = df_paired[df_paired["stage"] == "holdout"]
    meds, q25, q75, maxs = [], [], [], []
    for lv in [1, 2, 3, 4, 5]:
        vals = 100.0 * sub05[sub05["level"] == lv]["abs_rel_err"].dropna().to_numpy()
        meds.append(float(np.median(vals)))
        q25.append(float(np.percentile(vals, 25)))
        q75.append(float(np.percentile(vals, 75)))
        maxs.append(float(np.max(vals)))
    for col in ["err_L4_pct", "err_L5_pct", "err_L6_pct"]:
        vals = df_ph[col].to_numpy(dtype=float)
        meds.append(float(np.median(vals)))
        q25.append(float(np.percentile(vals, 25)))
        q75.append(float(np.percentile(vals, 75)))
        maxs.append(float(np.max(vals)))

    x = np.array([0, 1, 2, 3, 4, 5.4, 6.4, 7.4])
    colors = [OI["grey"], OI["grey"], OI["grey"], OI["vermilion"], OI["green"],
              OI["vermilion"], OI["green"], OI["blue"]]
    ax.axvline(4.7, color=OI["black"], ls="--", lw=0.8)
    ax.bar(x, meds, color=colors, width=0.64, alpha=0.88)
    ax.errorbar(x, meds, yerr=[np.array(meds) - np.array(q25), np.array(q75) - np.array(meds)],
                fmt="none", ecolor=OI["black"], elinewidth=0.95, capsize=2.4)
    ax.scatter(x, maxs, marker="d", color=OI["black"], s=15, zorder=5, label="Max error")
    ax.text(2.0, 84.0, r"$N{=}28$ ($r_0{=}0.4$)", ha="center", fontsize=6.5, color=OI["grey"])
    ax.text(6.4, 84.0, "Paired (8 pts)", ha="center", fontsize=6.5, color=OI["black"], fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(["L1", "L2", "L3", "L4", "L5", "L4", "L5", "L6"], fontsize=7.0)
    ax.set_ylabel("Recovery-time rel. error (%)")
    ax.set_ylim(0, 91)
    ax.legend(loc="upper right", bbox_to_anchor=(1.02, 0.89), frameon=False, fontsize=6.4, handletextpad=0.25)
    despine(ax)
    panel_label(ax, "(b)", x=-0.22, y=1.07)

    # (c) L6 frozen holdout per-case breakdown (r0=0.20, r0=0.40)
    ax = axes[2]
    labels = [r"$\mathrm{Pe}_\perp{=}3{\times}10^4$", r"$\Lambda_d{=}0.01$", r"Planar ($j{=}0$)", r"$\mathrm{Bi}{=}0.2$"]
    xh = np.arange(4)
    w = 0.35
    ax.bar(xh - w / 2, df_hold["rel_err_t20_pct"], w, color=OI["blue"], label=r"Inner $r_0{=}0.20$")
    ax.bar(xh + w / 2, df_hold["rel_err_t40_pct"], w, color=OI["orange"], label=r"Outer $r_0{=}0.40$")
    ax.axhline(10.0, color=OI["green"], ls="--", lw=0.9, label="10% median target")
    ax.axhline(20.0, color=OI["vermilion"], ls=":", lw=0.9, label="20% max target")
    ax.set_xticks(xh)
    ax.set_xticklabels(labels, fontsize=7.1, rotation=12)
    ax.set_ylabel("Holdout error (%)")
    ax.set_ylim(0, 34)
    ax.legend(loc="upper right", frameon=False, fontsize=6.7)
    despine(ax)
    panel_label(ax, "(c)", x=-0.22, y=1.07)

    fig.tight_layout(w_pad=1.25)
    fig.savefig(FIG_DIR / "fig07_hydro_feedback_and_L6.pdf")
    plt.close(fig)


def fig08_regime_map_and_da_validity() -> None:
    """Fig. 8: (a) Quantitative (A, S) regime map across 165 space-time states; (b) 3-tier DA validity by zone."""
    df_rm = pd.read_csv(VER_DIR / "c_error_budget_and_regime_map.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 2.80), gridspec_kw={"width_ratios": [1.22, 1.08]})

    # (a) (A, S) scatter map coloured by radial zone
    zone_cfg = [
        ("Core_0p25rf", OI["blue"], "o", r"Core ($0.25\,r_f$)"),
        ("Mid_0p55rf", OI["green"], "^", r"Mid-sheet ($0.55\,r_f$)"),
        ("Rim_1p00rf", OI["vermilion"], "s", r"Outer rim ($1.00\,r_f$)"),
    ]
    for zkey, col, mk, lab in zone_cfg:
        sub = df_rm[df_rm["zone"] == zkey]
        ax1.scatter(np.maximum(sub["A_imbalance"], 1e-6), np.maximum(sub["S_shear"], 1e-9),
                    c=col, marker=mk, s=24, alpha=0.78, edgecolors="none", label=lab)
    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.axvline(0.05, color=OI["black"], ls="--", lw=1.0)
    ax1.axhline(0.05, color=OI["black"], ls="--", lw=1.0)
    ax1.text(2e-5, 2e-8, "Q1: Homogenised\nplug core", fontsize=7.6, color=OI["blue"], fontweight="bold")
    ax1.text(2.5, 2e-8, "Q2: Stratified\nplug", fontsize=7.6, color=OI["grey"])
    ax1.text(0.11, 1.3, "Q4: Sheared\nstratified rim", fontsize=7.5, color=OI["vermilion"], fontweight="bold")
    ax1.set_xlim(5e-6, 4e3)
    ax1.set_ylim(2e-10, 20.0)
    ax1.set_xlabel(r"Cross-film flux imbalance $\mathcal{A} = |q_w| / (4\bar{c})$")
    ax1.set_ylabel(r"Protected shear intensity $\mathcal{S} = |\Delta u| / \max(|\bar{u}|, u_{\mathrm{ref}})$")
    ax1.legend(loc="upper left", frameon=True, framealpha=0.9, fontsize=7.3)
    despine(ax1)
    panel_label(ax1, "(a)", x=-0.16, y=1.07)

    # (b) 3-tier marginal + strict joint T1∩T2∩T3 validity bar chart across Core, Mid, Rim
    zones = ["Core_0p25rf", "Mid_0p55rf", "Rim_1p00rf"]
    zlabels = [r"Core" + "\n" + r"($0.25\,r_f$)", r"Mid" + "\n" + r"($0.55\,r_f$)", r"Rim" + "\n" + r"($1.00\,r_f$)"]
    t1 = [100.0 * df_rm[df_rm["zone"] == z]["tier1_mass_valid"].mean() for z in zones]
    t2 = [100.0 * df_rm[df_rm["zone"] == z]["tier2_kinematic_valid"].mean() for z in zones]
    t3 = [100.0 * df_rm[df_rm["zone"] == z]["tier3_dynamic_valid"].mean() for z in zones]
    t123 = [
        100.0 * (
            df_rm[df_rm["zone"] == z]["tier1_mass_valid"].astype(bool)
            & df_rm[df_rm["zone"] == z]["tier2_kinematic_valid"].astype(bool)
            & df_rm[df_rm["zone"] == z]["tier3_dynamic_valid"].astype(bool)
        ).mean()
        for z in zones
    ]

    x = np.arange(3)
    w = 0.19
    ax2.bar(x - 1.5 * w, t1, w, color=OI["blue"], label=r"Tier 1: Mid-surf. ($|\delta|\leq 0.05$)")
    ax2.bar(x - 0.5 * w, t2, w, color=OI["green"], label=r"Tier 2: Kinematic ($\mathcal{S}\leq 0.05$)")
    ax2.bar(x + 0.5 * w, t3, w, color=OI["vermilion"], label=r"Tier 3: Plug equiv. ($h,r_f\leq 5\%$)")
    ax2.bar(x + 1.5 * w, t123, w, color=OI["purple"], label=r"Joint $\mathrm{T1}\cap\mathrm{T2}\cap\mathrm{T3}$")
    for i in range(3):
        ax2.text(x[i] - 1.5 * w, t1[i] + 1.5, f"{t1[i]:.0f}", ha="center", fontsize=6.5)
        ax2.text(x[i] - 0.5 * w, t2[i] + 1.5, f"{t2[i]:.0f}", ha="center", fontsize=6.5)
        ax2.text(x[i] + 0.5 * w, t3[i] + 1.5, f"{t3[i]:.0f}", ha="center", fontsize=6.5)
        ax2.text(x[i] + 1.5 * w, t123[i] + 1.5, f"{t123[i]:.0f}", ha="center", fontsize=6.5)
    ax2.set_xticks(x)
    ax2.set_xticklabels(zlabels, fontsize=7.8)
    ax2.set_ylim(0, 118)
    ax2.set_ylabel("Validity rate (%)")
    ax2.legend(loc="upper right", frameon=False, fontsize=6.4, labelspacing=0.22)
    despine(ax2)
    panel_label(ax2, "(b)", x=-0.18, y=1.07)

    fig.tight_layout(w_pad=1.5)
    fig.savefig(FIG_DIR / "fig08_regime_map_and_da_validity.pdf")
    plt.close(fig)


def fig09_experiments_630_and_loco() -> None:
    """Fig. 9: (a) Experimental exponents across S8S-S14S (630 videos); (b) Paired bootstrap Delta-RMSE; (c) 21-case LOCO error breakdown."""
    boot = json.loads((UP_DIR / "bootstrap_630.json").read_text(encoding="utf-8"))
    e02 = json.loads((DER_DIR / "e02_paired_bootstrap_loco.json").read_text(encoding="utf-8"))
    df_e02 = pd.read_csv(DER_DIR / "e02_paired_bootstrap_summary.csv")

    fig, axes = plt.subplots(1, 3, figsize=(7.6, 2.6))

    # (a) Apparent exponent alpha (NLS, t >= 1 ms) across S8S-S14S for Half, Base, Double conc
    ax = axes[0]
    cases = boot.get("cases", boot.get("per_case_bootstrap", boot.get("per_case", [])))
    if not cases:
        for v in boot.values():
            if isinstance(v, list) and len(v) == 21:
                cases = v
                break
    conc_cfg = [
        ("Half_conc", OI["sky"], "o", -0.18, r"$0.5\times$ conc."),
        ("Base_conc", OI["blue"], "s", 0.0, r"$1\times$ conc."),
        ("Double_conc", OI["vermilion"], "^", 0.18, r"$2\times$ conc."),
    ]
    for cl, col, mk, dx, lab in conc_cfg:
        sub = sorted([c for c in cases if c["conc_level"] == cl], key=lambda d: d["n_carbon"])
        nc = np.array([d["n_carbon"] for d in sub], dtype=float) + dx
        pt = np.array([d["alpha_nls_ge1ms"]["point"] for d in sub])
        lo = pt - np.array([d["alpha_nls_ge1ms"]["ci95_lo"] for d in sub])
        hi = np.array([d["alpha_nls_ge1ms"]["ci95_hi"] for d in sub]) - pt
        ax.errorbar(nc, pt, yerr=[lo, hi], fmt=mk, color=col, capsize=2.2, ms=4.2, elinewidth=0.9, label=lab)
    ax.axhline(0.5, color=OI["black"], ls="--", lw=1.0, label=r"Similarity ($\alpha{=}1/2$)")
    ax.set_xticks([8, 9, 10, 11, 12, 13, 14])
    ax.set_xticklabels([f"$\\mathrm{{S}}_{{{c}}}\\mathrm{{S}}$" for c in range(8, 15)], fontsize=7.3)
    ax.set_ylabel(r"Apparent exponent $\alpha$ ($t \geq 1\,\mathrm{ms}$)")
    ax.set_ylim(0.12, 0.85)
    ax.legend(loc="lower left", frameon=False, fontsize=6.7)
    despine(ax)
    panel_label(ax, "(a)", x=-0.22, y=1.07)

    # (b) Paired video-level bootstrap Delta-RMSE vs free-exponent A*t^alpha across 3 windows
    ax = axes[1]
    wins = [0.5, 1.0, 1.5]
    x = np.arange(3)
    for comp, col, mk, dx, lab in [
        ("A_sqrt_t_minus_t0_minus_A_t_alpha", OI["blue"], "o", -0.12, r"$A\sqrt{t-t_0} - At^\alpha$"),
        ("r0_A_sqrt_t_minus_A_t_alpha", OI["vermilion"], "s", +0.12, r"$(r_0{+}A\sqrt{t}) - At^\alpha$"),
    ]:
        sub = df_e02[df_e02["comparison"] == comp].sort_values("t_min_ms")
        y = 1000.0 * sub["diff_mm"].to_numpy()  # um
        ylo = y - 1000.0 * sub["ci95_lo_mm"].to_numpy()
        yhi = 1000.0 * sub["ci95_hi_mm"].to_numpy() - y
        ax.errorbar(x + dx, y, yerr=[ylo, yhi], fmt=mk, color=col, capsize=3, ms=5, label=lab)
    ax.axhline(0.0, color=OI["black"], ls="--", lw=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels([r"$t{\geq}0.5$", r"$t{\geq}1.0$", r"$t{\geq}1.5\,\mathrm{ms}$"], fontsize=7.6)
    ax.set_ylabel(r"Paired CV $\Delta\mathrm{RMSE}$ ($\mu\mathrm{m}$)")
    ax.set_ylim(-9.5, 1.8)
    ax.legend(loc="lower left", frameon=False, fontsize=6.8)
    despine(ax)
    panel_label(ax, "(b)", x=-0.22, y=1.07)

    # (c) LOCO relative error across S8S-S14S (M0 zero-param BVP vs M1 scale vs M2 log-Lambda_d)
    ax = axes[2]
    loco = e02["direct_loco_lcco_21cases"]["LOCO_by_chain_length"]
    snames = ["S8S", "S9S", "S10S", "S11S", "S12S", "S13S", "S14S"]
    xs = np.arange(len(snames))
    ax.plot(xs, [loco["M0_BVP_zero_param"]["by_surfactant_mean_rel_pct"][s] for s in snames], "o-", color=OI["vermilion"], label=r"Zero-param BVP")
    ax.plot(xs, [loco["M1_scale_BVP"]["by_surfactant_mean_rel_pct"][s] for s in snames], "s--", color=OI["orange"], label=r"Scaled BVP (1-par.)")
    ax.plot(xs, [loco["M2_logLd_BVP"]["by_surfactant_mean_rel_pct"][s] for s in snames], "^-", color=OI["blue"], label=r"$\ln\Lambda_d$ corr. (2-par.)")
    ax.set_xticks(xs)
    ax.set_xticklabels([f"$\\mathrm{{S}}_{{{c}}}\\mathrm{{S}}$" for c in range(8, 15)], fontsize=7.3)
    ax.set_ylabel(r"LOCO mean rel. error in $\eta_f$ (%)")
    ax.set_ylim(0, 68)
    ax.legend(loc="upper left", frameon=False, fontsize=6.7)
    despine(ax)
    panel_label(ax, "(c)", x=-0.22, y=1.07)

    fig.tight_layout(w_pad=1.25)
    fig.savefig(FIG_DIR / "fig09_experiments_630_and_loco.pdf")
    plt.close(fig)


def fig10_conserved_2x2_and_dual_paths() -> None:
    """Fig. 10: (a) Monotone r_front_05 vs argmax |dPi/dr| jump diagnosis (A09); (b) Conserved 2x2 interaction; (c) Dual-path E04."""
    df_tr = pd.read_csv(DER_DIR / "e03_front_trajectories.csv")
    df_e04 = pd.read_csv(DER_DIR / "e04_dual_path_virtual_thickness.csv")

    fig, axes = plt.subplots(1, 3, figsize=(7.6, 2.6))

    # (a) Front trajectories for sheared 2x S14S (conserved_eq & bare_bulk): argmax jump vs monotone r_front_05
    ax = axes[0]
    tr_eq = df_tr[df_tr["run_id"] == "B04_S14S_25um_dynamic_U2_conserved_eq_Bi1_PeBinf"].sort_values("t_ms")
    tr_bb = df_tr[df_tr["run_id"] == "B04_S14S_25um_dynamic_U2_bare_bulk_Bi1_PeBinf"].sort_values("t_ms")
    ax.plot(tr_eq["t_ms"], tr_eq["r_front_05_mm"], color=OI["blue"], lw=1.6, label=r"Eq. $r_{\mathrm{front},05}$ (monotone)")
    ax.plot(tr_eq["t_ms"], tr_eq["r_f_grad_sigma_mm"], color=OI["blue"], ls=":", lw=1.3, label=r"Eq. $\arg\max|\partial_r\hat{\Pi}|$")
    ax.plot(tr_bb["t_ms"], tr_bb["r_front_05_mm"], color=OI["vermilion"], lw=1.6, label=r"Bare $r_{\mathrm{front},05}$ (monotone)")
    ax.plot(tr_bb["t_ms"], tr_bb["r_f_grad_sigma_mm"], color=OI["vermilion"], ls=":", lw=1.3, label=r"Bare $\arg\max|\partial_r\hat{\Pi}|$")
    ax.axvspan(1.5, 5.0, color=OI["lightgrey"], alpha=0.25, zorder=0)
    ax.set_xlim(0.0, 5.2)
    ax.set_ylim(0.0, 0.36)
    ax.set_xlabel(r"Time $t$ ($\mathrm{ms}$)")
    ax.set_ylabel(r"Front radius $r_f$ ($\mathrm{mm}$)")
    ax.legend(loc="upper left", frameon=False, fontsize=6.5)
    despine(ax)
    panel_label(ax, "(a)", x=-0.22, y=1.07)

    # (b) Conserved M_tot=0.500 2x2 factorial (+ sensitivity lens) on r_front_05 normalised by eta_exp
    ax = axes[1]
    cats = ["Bare\nplug", "Bare\nshear", "Eq.\nplug", "Eq.\nshear", "Lens*\nshear"]
    s14_ratios = [0.2160 / 1.3898, 0.8480 / 1.3898, 0.8179 / 1.3898, 1.0585 / 1.3898, 1.3095 / 1.3898]
    s8_ratios = [3.5236 / 5.6447, 3.7705 / 5.6447, 3.6176 / 5.6447, 3.8047 / 5.6447, 3.4718 / 5.6447]
    x = np.arange(len(cats))
    w = 0.36
    ax.bar(x - w / 2, s14_ratios, w, color=OI["blue"], label=r"$2{\times}\mathrm{S}_{14}\mathrm{S}$")
    ax.bar(x + w / 2, s8_ratios, w, color=OI["vermilion"], label=r"$2{\times}\mathrm{S}_{8}\mathrm{S}$")
    ax.axhline(1.0, color=OI["black"], ls="--", lw=0.9)
    ax.axhspan(1.0 - 0.1765 / 1.3898, 1.0 + 0.1765 / 1.3898, color=OI["lightgrey"], alpha=0.35, zorder=0)
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=7.0)
    ax.set_ylabel(r"$\eta_{f,\mathrm{front05}} / \eta_f^{\mathrm{exp}}$")
    ax.set_ylim(0.0, 1.18)
    ax.legend(loc="upper left", frameon=False, fontsize=7.0)
    despine(ax)
    panel_label(ax, "(b)", x=-0.22, y=1.07)

    # (c) Dual-path E04 comparison: Path A (pure D_b at fixed 25 um) vs Path B (physical h_i = 25, 10, 5 um)
    ax = axes[2]
    pb = df_e04[(df_e04["path"] == "Path_B_Physical_hi_bare_bulk") & (df_e04["shear_mode"] == "dynamic_U2")].sort_values("Pe_perp")
    pa_base = pb[np.isclose(pb["h_i_um"], 25.0)]
    pa = pd.concat([df_e04[df_e04["path"] == "Path_A_Controlled_Pure_Db_bare_bulk"], pa_base]).sort_values("Pe_perp")
    ax2 = ax.twinx()
    l1 = ax.semilogx(pb["Pe_perp"], pb["eta_f_front_05"], "o-", color=OI["blue"], label=r"Path B (phys. $h_i$): $\eta_f$")
    l2 = ax.semilogx(pa["Pe_perp"], pa["eta_f_front_05"], "s--", color=OI["vermilion"], label=r"Path A (pure $D_b$): $\eta_f$")
    l3 = ax2.loglog(pb["Pe_perp"], pb["D_I_end"], "^:", color=OI["green"], label=r"Path B: core $D_{\mathrm{I}}$")
    l4 = ax2.loglog(pa["Pe_perp"], pa["D_I_end"], "d:", color=OI["orange"], label=r"Path A: core $D_{\mathrm{I}}$")
    ax.set_xlim(4.2e4, 8.5e2)
    ax.set_xticks([30000, 10000, 3000, 1000])
    ax.set_xticklabels([r"$3{\times}10^4$", r"$10^4$", r"$3{\times}10^3$", r"$10^3$"], fontsize=7.2)
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax2.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("Cross-film Péclet " + r"$\mathrm{Pe}_\perp$ ($\rightarrow$ lower)")
    ax.set_ylabel(r"Front prefactor $\eta_{f,\mathrm{front05}}$", color=OI["blue"])
    ax2.set_ylabel(r"Core $D_{\mathrm{I}}$ ($5.25\,\mathrm{ms}$)", color=OI["green"])
    ax.set_ylim(0.50, 1.48)
    ax2.set_ylim(1e-5, 3.0)
    ax2.set_yticks([1e-4, 1e-3, 1e-2, 1e-1, 1.0])
    ax2.yaxis.set_minor_formatter(NullFormatter())
    ax.spines["top"].set_visible(False)
    ax2.spines["top"].set_visible(False)
    ls = l1 + l2 + l3 + l4
    ax.legend(ls, [l.get_label() for l in ls], loc="lower left", frameon=True, facecolor="white", framealpha=0.92, edgecolor="none", fontsize=6.0, borderpad=0.22, labelspacing=0.18)
    panel_label(ax, "(c)", x=-0.22, y=1.07)

    fig.tight_layout(w_pad=1.50)
    fig.savefig(FIG_DIR / "fig10_conserved_2x2_and_dual_paths.pdf")
    plt.close(fig)


def build_graphical_abstract() -> None:
    """Build JFM Graphical Abstract (1.2:1 aspect ratio, 300 dpi -> 1800 x 1500 px JPEG)."""
    fig = plt.figure(figsize=(6.0, 5.0), dpi=300)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.05, 1.0], hspace=0.38, wspace=0.32, left=0.10, right=0.95, top=0.88, bottom=0.11)

    fig.suptitle("Thinning-Induced Recovery of Cross-Film Transport in Liquid Sheets", fontsize=11.5, fontweight="bold", y=0.96)

    # Top panel spanning both columns: sheet schematic
    ax_top = fig.add_subplot(gs[0, :])
    r = np.linspace(0.0, 1.0, 400)
    h = 0.08 + 0.04 * (r / 0.65) ** 2 + 0.56 * np.exp(-((r - 0.78) / 0.085) ** 2) + 0.34 / (1.0 + np.exp(-(r - 0.84) / 0.035))
    ax_top.fill_between(r, -0.5 * h, 0.5 * h, color=OI["sky"], alpha=0.22)
    ax_top.fill_between(r[r <= 0.62], -0.5 * h[r <= 0.62], 0.5 * h[r <= 0.62], color=OI["green"], alpha=0.30)
    ax_top.fill_between(r[(r >= 0.68) & (r <= 0.90)], -0.5 * h[(r >= 0.68) & (r <= 0.90)], 0.5 * h[(r >= 0.68) & (r <= 0.90)], color=OI["vermilion"], alpha=0.28)
    ax_top.plot(r, 0.5 * h, color=OI["blue"], lw=1.8)
    ax_top.plot(r, -0.5 * h, color=OI["blue"], lw=1.8)
    ax_top.axvline(0.62, color=OI["green"], ls=":", lw=1.3)
    ax_top.axvline(0.78, color=OI["vermilion"], ls=":", lw=1.3)
    ax_top.text(0.31, 0.30, r"Marangoni thinning: $\tau_\perp = \int (\mathrm{Pe}_\perp \tilde{h}_p^2)^{-1}\,\mathrm{d}\tilde{t}$",
                ha="center", fontsize=9.0, color=OI["black"], fontweight="bold")
    ax_top.text(0.31, -0.34, r"Homogenised core ($0 \leq r \leq R_{\mathrm{hist}}$)", ha="center", fontsize=8.8, color=OI["green"], fontweight="bold")
    ax_top.text(0.80, -0.42, r"Stratified rim ($r \approx r_f$)", ha="center", fontsize=8.8, color=OI["vermilion"], fontweight="bold")
    ax_top.set_xlim(0.0, 1.0)
    ax_top.set_ylim(-0.55, 0.55)
    ax_top.set_xticks([])
    ax_top.set_yticks([])
    for sp in ax_top.spines.values():
        sp.set_visible(False)

    # Bottom-left: General-beta algebraic plateau collapse
    ax_bl = fig.add_subplot(gs[1, 0])
    df_t02 = pd.read_csv(VER_DIR / "t02_general_beta.csv")
    b_d = np.linspace(0.2, 2.1, 100)
    ax_bl.plot(b_d, b_d / (8.0 * (2.0 * b_d + 1.0)), color=OI["black"], lw=1.5, label=r"$\beta/[8(2\beta+1)]$")
    ax_bl.scatter(df_t02["beta"], df_t02["plateau_measured"], color=OI["blue"], s=38, zorder=5, label="Spectral PDE")
    ax_bl.set_xlabel(r"Thinning exponent $\beta$", fontsize=9.0)
    ax_bl.set_ylabel(r"$\tau_\perp \delta / \Phi_{\mathrm{eq}}$", fontsize=9.0)
    ax_bl.set_title(r"Conditional recovery law", fontsize=9.2)
    ax_bl.legend(loc="lower right", frameon=False, fontsize=7.5)
    despine(ax_bl)

    # Bottom-right: Geometry-dependent Pe_perp scaling
    ax_br = fig.add_subplot(gs[1, 1])
    df_pe = pd.read_csv(UP_DIR / "pe_scaling.csv")
    j1 = df_pe[(df_pe["j"] == 1) & (df_pe["metric_source"] == "parcel_r0_0p20") & (np.isclose(df_pe["eps"], 0.05))].sort_values("Pe_perp")
    j0 = df_pe[(df_pe["j"] == 0) & (df_pe["metric_source"] == "parcel_r0_0p20") & (np.isclose(df_pe["eps"], 0.05))].sort_values("Pe_perp")
    ax_br.loglog(j1["Pe_perp"], j1["t_rec"], "o-", color=OI["blue"], label=r"Axisym. ($\mathrm{Pe}_\perp^{1/3}$)")
    ax_br.loglog(j0["Pe_perp"], j0["t_rec"], "s-", color=OI["vermilion"], label=r"Planar ($\mathrm{Pe}_\perp^{3/7}$)")
    ax_br.set_xlabel(r"$\mathrm{Pe}_\perp$", fontsize=9.0)
    ax_br.set_ylabel(r"$\tilde{t}_{\mathrm{rec}}$ ($\varepsilon{=}0.05$)", fontsize=9.0)
    ax_br.set_title(r"Coupled 2D scaling", fontsize=9.2)
    ax_br.legend(loc="lower right", frameon=False, fontsize=7.5)
    despine(ax_br)

    tmp_png = SUB_DIR / "_ga_tmp.png"
    with plt.rc_context({"savefig.bbox": "standard", "savefig.pad_inches": 0.0}):
        fig.savefig(tmp_png, dpi=300)
    plt.close(fig)
    im = Image.open(tmp_png).convert("RGB")
    assert im.size == (1800, 1500), f"Expected 1800x1500, got {im.size}"
    im.save(SUB_DIR / "graphical_abstract.jpg", format="JPEG", quality=95, dpi=(300, 300))
    tmp_png.unlink(missing_ok=True)


def main() -> None:
    builders = [
        ("fig01_configuration.pdf", fig01_configuration),
        ("fig02_history_and_memory.pdf", fig02_history_and_memory),
        ("fig03_general_beta_and_bi.pdf", fig03_general_beta_and_bi),
        ("fig04_verification_and_error_budget.pdf", fig04_verification_and_error_budget),
        ("fig05_scaling_2d_and_frumkin.pdf", fig05_scaling_2d_and_frumkin),
        ("fig06_core_rim_and_local_scales.pdf", fig06_core_rim_and_local_scales),
        ("fig07_hydro_feedback_and_L6.pdf", fig07_hydro_feedback_and_L6),
        ("fig08_regime_map_and_da_validity.pdf", fig08_regime_map_and_da_validity),
        ("fig09_experiments_630_and_loco.pdf", fig09_experiments_630_and_loco),
        ("fig10_conserved_2x2_and_dual_paths.pdf", fig10_conserved_2x2_and_dual_paths),
        ("graphical_abstract.jpg", build_graphical_abstract),
    ]
    for name, fn in builders:
        fn()
        target = (SUB_DIR / name) if name.endswith(".jpg") else (FIG_DIR / name)
        print(f"  [OK] {name} ({target.stat().st_size / 1024:.1f} KiB)")

    im = Image.open(SUB_DIR / "graphical_abstract.jpg")
    print(f"Graphical abstract verified: size={im.size}, aspect={im.size[0]/im.size[1]:.3f}, dpi={im.info.get('dpi')}")


if __name__ == "__main__":
    main()
