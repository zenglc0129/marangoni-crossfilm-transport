"""Generate all 4 publication-grade JFM Online Supplementary Material vector PDF figures.

All plots are generated exclusively from frozen verification and derived datasets
(ZERO new scientific simulations). Styling matches the main JFM manuscript:
  - Okabe-Ito colorblind-safe palette
  - Serif STIX mathtext typography matching jfm.cls
  - Strict British English labels (homogenised, normalised, centre-connected)
  - ZERO banned internal run codes in figure labels or legends
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_v] = "1"

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter

ARC_ROOT = Path(__file__).resolve().parents[2]
OUT_BASE = Path(os.environ.get("JFM_ARCHIVE_OUT_DIR", str(ARC_ROOT / "_reproduced_outputs")))
UP_DIR = ARC_ROOT / "data" / "upstream_derived"

VER_DIR = ARC_ROOT / "data" / "verification"
L6_DIR = ARC_ROOT / "data" / "reduced_order_L6"
DER_DIR = ARC_ROOT / "data" / "derived"
FIG_SM_DIR = OUT_BASE / "figures_sm"
FIG_SM_DIR.mkdir(parents=True, exist_ok=True)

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
    "font.size": 8.5,
    "axes.labelsize": 9.0,
    "axes.titlesize": 8.6,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 6.8,
    "axes.linewidth": 0.8,
    "lines.linewidth": 1.35,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.05,
})


def despine(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def panel_label(ax: plt.Axes, text: str, x: float = -0.20, y: float = 1.09) -> None:
    ax.text(x, y, text, transform=ax.transAxes, fontsize=9.8, fontweight="bold", va="top", ha="left")


def figS1_memory_and_asymmetry() -> None:
    """Fig. S1: Slow-forcing series truncation, flux-reversal non-monotonicity, and coupled asymmetry."""
    dft4 = pd.read_csv(VER_DIR / "t04_memory_truncation.csv")
    dfa = pd.read_csv(UP_DIR / "asymmetry.csv")

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(7.65, 2.55))
    plt.subplots_adjust(wspace=0.45)

    # (a) Order-by-order truncation error on smooth forcing (T04-001)
    d1 = dft4[(dft4["run_id"] == "T04-001") & (dft4["tau"] >= 0.15)].copy()
    ax1.semilogy(d1["tau"], np.maximum(d1["abs_err_ord0"], 1e-12), color=OI["vermilion"], lw=1.4, label=r"0th ($q_w/4\bar{c}$)")
    ax1.semilogy(d1["tau"], np.maximum(d1["abs_err_ord1"], 1e-12), color=OI["orange"], ls="--", lw=1.4, label=r"1st ($-\partial_{\tau_\perp}q_w/192\bar{c}$)")
    ax1.semilogy(d1["tau"], np.maximum(d1["abs_err_ord2"], 1e-12), color=OI["blue"], ls="-.", lw=1.4, label=r"2nd ($+\partial_{\tau_\perp}^2 q_w/7680\bar{c}$)")
    ax1.semilogy(d1["tau"], np.maximum(d1["abs_err_duhamel_vs_cheb"], 1e-12), color=OI["green"], ls=":", lw=1.6, label="Exact Duhamel")
    ax1.set_xlabel(r"Diffusive clock $\tau_\perp$")
    ax1.set_ylabel(r"$|\delta_{\mathrm{Cheb}} - \delta_{\mathrm{model}}|$")
    ax1.set_ylim(1e-8, 3e-1)
    ax1.set_xlim(0.15, 3.0)
    ax1.legend(frameon=False, loc="upper right", fontsize=6.1, handlelength=1.4, labelspacing=0.22)
    ax1.grid(True, which="major", ls=":", alpha=0.35)
    despine(ax1)
    panel_label(ax1, "(a)")

    # (b) Sign-flipping interfacial flux (T04-002): signed delta crosses zero while range/RMS stay positive
    d2 = dft4[dft4["run_id"] == "T04-002"].copy()
    ax2.axhline(0.0, color=OI["grey"], ls=":", lw=0.8)
    ax2.plot(d2["tau"], d2["delta_signed_cheb"], color=OI["blue"], lw=1.45, label=r"Signed $\delta$")
    ax2.plot(d2["tau"], d2["delta_range_cheb"], color=OI["vermilion"], ls="--", lw=1.45, label=r"$\delta_{\mathrm{range}}$")
    ax2.plot(d2["tau"], d2["delta_rms_cheb"], color=OI["green"], ls="-.", lw=1.35, label=r"$\delta_{\mathrm{rms}}$")
    nm = d2[d2["is_non_monotone_half_slab"] == True]
    if len(nm) > 0:
        ax2.scatter(nm["tau"], nm["delta_signed_cheb"], s=14, facecolors="none", edgecolors=OI["black"], lw=0.8, zorder=5, label=f"Non-monotone ({len(nm)})")
    ax2.set_xlabel(r"Diffusive clock $\tau_\perp$")
    ax2.set_ylabel("Stratification metric")
    ax2.set_xlim(0.0, 1.5)
    ax2.set_ylim(-0.013, 0.023)
    ax2.legend(frameon=False, loc="upper right", fontsize=6.3, handlelength=1.5, labelspacing=0.22)
    ax2.grid(True, ls=":", alpha=0.35)
    despine(ax2)
    panel_label(ax2, "(b)")

    # (c) Coupled free-thinning one-sided (q_- = 0) vs symmetric delta_range ratio
    df_c = dfa[(dfa["mode"] == "coupled_free_thinning") & (dfa["alpha_minus_wall"] == 0.0)].copy()
    series_spec = [
        ("baseline_am0", r"Baseline ($\mathcal{C}=20$)", OI["blue"], "o", "-"),
        ("2x_S8S_Bi1_am0", r"$2\times\mathrm{S}_8\mathrm{S}$ ($\mathcal{C}=97.7$)", OI["green"], "s", "--"),
        ("2x_S14S_Bi1_am0", r"$2\times\mathrm{S}_{14}\mathrm{S}$ ($\mathcal{C}=2.07$)", OI["vermilion"], "^", "-"),
    ]
    ax3.axhline(4.0, color=OI["black"], ls=":", lw=1.1, label=r"Fixed-$(Q,\bar{c})$ $4\times$")
    ax3.axhline(1.0, color=OI["grey"], ls="-", lw=0.7, alpha=0.6)
    for prefix, lbl, col, mk, ls in series_spec:
        sub = df_c[df_c["case_id"].str.startswith(prefix)].sort_values("tau_eval")
        ax3.plot(sub["tau_eval"], sub["ratio_delta_range_vs_sym"], color=col, marker=mk, ms=4.3, ls=ls, lw=1.35, label=lbl)
    ax3.set_xlabel(r"Diffusive clock $\tau_\perp$")
    ax3.set_ylabel(r"$\delta_{\mathrm{range}}^{\mathrm{one\text{-}sided}} / \delta_{\mathrm{range}}^{\mathrm{sym}}$")
    ax3.set_xlim(0.1, 2.15)
    ax3.set_ylim(0.5, 9.6)
    ax3.legend(frameon=False, loc="upper right", fontsize=6.1, handlelength=1.4, labelspacing=0.22)
    ax3.grid(True, ls=":", alpha=0.35)
    despine(ax3)
    panel_label(ax3, "(c)")

    out = FIG_SM_DIR / "figS1_memory_and_asymmetry_details.pdf"
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved {out.name} ({out.stat().st_size / 1024:.1f} KiB)")


def figS2_local_scales_and_rim() -> None:
    """Fig. S2: Local shallow-sheet scale restoration, omitted O(eps_0^2) remainders, and rim convergence."""
    dfh4 = pd.read_csv(VER_DIR / "h04_local_scales.csv")
    dfg = pd.read_csv(UP_DIR / "fig4_panel_a_grid_refinement.csv")

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(7.65, 2.60))
    plt.subplots_adjust(wspace=0.45)

    # (a) Time evolution of local aspect ratio eps_loc = h / l_r at eps_0 = 1.049
    for cid, pe_lbl, mk in [
        ("Sh_pe1e4_dyn_hiL1p05", r"$\mathrm{Pe}_\perp=10^4$", "o"),
        ("B03_Pe3e4_Nr2048_eps1p049", r"$\mathrm{Pe}_\perp=3\times10^4$", "s"),
    ]:
        sub_c = dfh4[(dfh4["case_id"] == cid) & (dfh4["zone"] == "Core_RegI")].sort_values("t_tilde")
        sub_r = dfh4[(dfh4["case_id"] == cid) & (dfh4["zone"] == "Rim_RegII")].sort_values("t_tilde")
        ls = "-" if "1e4" in cid else "--"
        ax1.semilogy(sub_c["t_tilde"], sub_c["eps_loc_med"], color=OI["blue"], ls=ls, marker=mk, ms=3.8, label=f"Core ({pe_lbl})")
        ax1.semilogy(sub_r["t_tilde"], sub_r["eps_loc_med"], color=OI["vermilion"], ls=ls, marker=mk, ms=3.8, label=f"Rim ({pe_lbl})")
    ax1.axhline(0.1, color=OI["grey"], ls=":", lw=1.0)
    ax1.text(32.0, 0.135, r"$\epsilon_{\mathrm{loc}} = 0.1$", fontsize=6.6, color=OI["grey"])
    ax1.set_xlabel(r"Dimensionless time $\tilde{t}$")
    ax1.set_ylabel(r"Median local aspect ratio $\epsilon_{\mathrm{loc}}$")
    ax1.set_ylim(3e-4, 5.5)
    ax1.legend(frameon=False, loc="lower left", fontsize=6.0, handlelength=1.5, labelspacing=0.22)
    ax1.grid(True, which="major", ls=":", alpha=0.35)
    despine(ax1)
    panel_label(ax1, "(a)")

    # (b) Omitted O(eps_0^2) Laplacian/BC remainders across eps_0 = 0.1, 0.5, 1.049 (late time t_tilde=50)
    cids = ["Sh_pe1e4_dyn_hiL0p1", "Sh_pe1e4_dyn_hiL0p5", "Sh_pe1e4_dyn_hiL1p05"]
    eps_vals = [0.10, 0.50, 1.049]
    x = np.arange(len(eps_vals))
    w = 0.16
    metrics = [
        ("rem_slope_ss_max", r"Slope $\epsilon_0^2 s^2 h_r^2$", OI["blue"]),
        ("rem_mixed_rs_med", r"Mixed $\partial_{rs}$", OI["orange"]),
        ("rem_curv_s_med", r"Curvature $\partial_s$", OI["purple"]),
        ("bc_jacobian_err_max", r"Tilted BC Jacobian", OI["vermilion"]),
    ]
    for i, (col, lbl, color) in enumerate(metrics):
        vals_rim, vals_core = [], []
        for cid in cids:
            sr = dfh4[(dfh4["case_id"] == cid) & (dfh4["zone"] == "Rim_RegII")].sort_values("t_tilde").iloc[-1]
            sc = dfh4[(dfh4["case_id"] == cid) & (dfh4["zone"] == "Core_RegI")].sort_values("t_tilde").iloc[-1]
            vals_rim.append(max(float(sr[col]), 1e-8))
            vals_core.append(max(float(sc[col]), 1e-8))
        ax2.bar(x + (i - 1.5) * w, vals_rim, width=w, color=color, alpha=0.88, edgecolor=OI["black"], lw=0.4, label=lbl)
        ax2.scatter(x + (i - 1.5) * w, vals_core, s=16, color=color, marker="D", edgecolors=OI["black"], lw=0.5, zorder=5)
    ax2.set_yscale("log")
    ax2.set_ylim(1e-8, 2.0)
    ax2.set_xticks(x)
    ax2.set_xticklabels([r"$0.10$", r"$0.50$", r"$1.05$"])
    ax2.set_xlabel(r"Initial aspect ratio $\epsilon_0$")
    ax2.set_ylabel(r"Omitted $\mathcal{O}(\epsilon_0^2)$ magnitude")
    ax2.text(0.03, 0.04, "Bars: Rim  |  Diamonds: Core", transform=ax2.transAxes, fontsize=6.1, color=OI["black"], bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=OI["lightgrey"], alpha=0.92))
    ax2.legend(frameon=False, loc="upper left", fontsize=6.0, handlelength=1.1, labelspacing=0.22)
    ax2.grid(True, axis="y", ls=":", alpha=0.35)
    despine(ax2)
    panel_label(ax2, "(b)")

    # (c) Adjacent radial-refinement steps: core convergence vs non-asymptotic rim drift
    nr = dfg["Nr"].values
    ax3.loglog(nr, dfg["step_pct_t_rec"], "o-", color=OI["blue"], ms=4.5, label=r"Core $\tilde{t}_{\mathrm{rec}}$")
    ax3.loglog(nr, dfg["step_pct_R_PDE_over_rf"], "s-", color=OI["green"], ms=4.5, label=r"Core $R_{\mathrm{PDE}}/r_f$")
    ax3.loglog(nr, dfg["step_pct_D_I_mass"], "^--", color=OI["sky"], ms=4.5, label=r"Core $D_{\mathrm{I}}^{\mathrm{mass}}$")
    ax3.loglog(nr, dfg["step_pct_D_II_mass"], "D-", color=OI["vermilion"], ms=4.8, lw=1.6, label=r"Rim $D_{\mathrm{II}}^{\mathrm{mass}}$ (non-asymp.)")
    ax3.axhline(5.0, color=OI["grey"], ls=":", lw=0.9)
    ax3.set_xticks([512, 1024, 2048])
    ax3.set_xticklabels(["512", "1024", "2048"])
    ax3.xaxis.set_minor_formatter(NullFormatter())
    ax3.set_xlim(440, 2350)
    ax3.set_xlabel(r"Radial grid resolution $N_r$")
    ax3.set_ylabel(r"Adjacent refinement step ($\%$)")
    ax3.set_ylim(0.03, 38.0)
    ax3.legend(frameon=False, loc="lower left", fontsize=6.1, handlelength=1.5, labelspacing=0.22)
    ax3.grid(True, which="major", ls=":", alpha=0.35)
    despine(ax3)
    panel_label(ax3, "(c)")

    out = FIG_SM_DIR / "figS2_local_shallow_scales_and_rim.pdf"
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved {out.name} ({out.stat().st_size / 1024:.1f} KiB)")


def figS3_regime_tiers_and_l6() -> None:
    """Fig. S3: Three-tier DA validity pass rates across 165 states and L6 dev/holdout diagnostics."""
    dfc = pd.read_csv(VER_DIR / "c_error_budget_and_regime_map.csv")
    df_dev = pd.read_csv(L6_DIR / "l6_dev_results.csv")
    df_hold = pd.read_csv(L6_DIR / "l6_holdout_results.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.45, 2.85), gridspec_kw={"width_ratios": [1.0, 1.22]})
    plt.subplots_adjust(wspace=0.34)

    # (a) Three-tier marginal + strict joint validity pass rates by zone
    zones = [("Core_0p25rf", "Core\n(0.25 $r_f$)"), ("Mid_0p55rf", "Mid-sheet\n(0.55 $r_f$)"), ("Rim_1p00rf", "Rim\n(1.00 $r_f$)")]
    x = np.arange(len(zones))
    w = 0.19
    t1 = [100.0 * dfc[dfc["zone"] == z]["tier1_mass_valid"].mean() for z, _ in zones]
    t2 = [100.0 * dfc[dfc["zone"] == z]["tier2_kinematic_valid"].mean() for z, _ in zones]
    t3 = [100.0 * dfc[dfc["zone"] == z]["tier3_dynamic_valid"].mean() for z, _ in zones]
    t123 = [
        100.0 * (
            dfc[dfc["zone"] == z]["tier1_mass_valid"].astype(bool)
            & dfc[dfc["zone"] == z]["tier2_kinematic_valid"].astype(bool)
            & dfc[dfc["zone"] == z]["tier3_dynamic_valid"].astype(bool)
        ).mean()
        for z, _ in zones
    ]

    b1 = ax1.bar(x - 1.5 * w, t1, width=w, color=OI["blue"], edgecolor=OI["black"], lw=0.45, label=r"Tier 1: Mid-surf. screen ($|\delta|\leq 0.05$)")
    b2 = ax1.bar(x - 0.5 * w, t2, width=w, color=OI["green"], edgecolor=OI["black"], lw=0.45, label="Tier 2: Local plug kinematics")
    b3 = ax1.bar(x + 0.5 * w, t3, width=w, color=OI["vermilion"], edgecolor=OI["black"], lw=0.45, label=r"Tier 3: Global plug equiv. (finite-$\mathrm{Pe}_\perp$)")
    b4 = ax1.bar(x + 1.5 * w, t123, width=w, color=OI["purple"], edgecolor=OI["black"], lw=0.45, label=r"Joint $\mathrm{T1}\cap\mathrm{T2}\cap\mathrm{T3}$")
    for bars in (b1, b2, b3, b4):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2.0, h + 1.6, f"{h:.0f}%", ha="center", va="bottom", fontsize=5.7)
    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in zones])
    ax1.set_ylabel("Pass rate across 55 states / zone (%)")
    ax1.set_ylim(0, 128)
    ax1.legend(frameon=False, loc="upper right", fontsize=5.8, labelspacing=0.22)
    ax1.grid(True, axis="y", ls=":", alpha=0.35)
    despine(ax1)
    panel_label(ax1, "(a)", x=-0.17, y=1.06)

    # (b) L6 development sweep (Nz=1..4) and 4 frozen holdout runs at locked Nz=4
    x_pos = np.arange(8)
    labels = [
        r"$N_z{=}1$", r"$N_z{=}2$", r"$N_z{=}3$", r"$N_z{=}4$",
        "H1\n" + r"$3{\times}10^4$",
        "H2\n" + r"$\mathcal{C}{=}100$",
        "H3\nPlanar",
        "H4\n" + r"$\mathrm{Bi}{=}0.2$",
    ]
    e20 = np.concatenate([df_dev["rel_err_t20_pct"].values, df_hold["rel_err_t20_pct"].values])
    e40 = np.concatenate([df_dev["rel_err_t40_pct"].values, df_hold["rel_err_t40_pct"].values])
    w2 = 0.34
    ax2.axvline(3.5, color=OI["black"], ls="--", lw=0.9)
    ax2.axhline(5.0, color=OI["grey"], ls=":", lw=0.9, label=r"$5\%$ target")
    ax2.bar(x_pos - w2 / 2, e20, width=w2, color=OI["blue"], edgecolor=OI["black"], lw=0.45, label=r"Interior ($r_0=0.20$)")
    ax2.bar(x_pos + w2 / 2, e40, width=w2, color=OI["orange"], edgecolor=OI["black"], lw=0.45, label=r"Outer ($r_0=0.40$)")
    ax2.annotate("28.44% outlier", xy=(5 + w2 / 2, 28.8), xytext=(5.55, 34.5),
                 fontsize=6.5, fontweight="bold", color=OI["vermilion"],
                 arrowprops=dict(arrowstyle="->", color=OI["vermilion"], lw=0.8))
    ax2.text(1.4, 42.2, "Development", ha="center", fontsize=7.0, fontweight="bold", color=OI["grey"])
    ax2.text(5.65, 42.2, r"Holdout (fixed $N_z^{\mathrm{red}}=4$)", ha="center", fontsize=6.8, fontweight="bold", color=OI["black"])
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(labels, fontsize=6.6)
    ax2.set_ylabel(r"Recovery-time error $|\Delta \tilde{t}_{\mathrm{rec}}| / \tilde{t}_{\mathrm{rec}}$ ($\%$)")
    ax2.set_ylim(0, 46.5)
    ax2.legend(frameon=False, loc="upper left", bbox_to_anchor=(0.03, 0.89), fontsize=6.2, labelspacing=0.22)
    ax2.grid(True, axis="y", ls=":", alpha=0.35)
    despine(ax2)
    panel_label(ax2, "(b)", x=-0.15, y=1.06)

    out = FIG_SM_DIR / "figS3_regime_tiers_and_l6_diagnostics.pdf"
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved {out.name} ({out.stat().st_size / 1024:.1f} KiB)")


def figS4_conserved_traces_and_dual_paths() -> None:
    """Fig. S4: Complete conserved-inventory physical-time traces and dual-path virtual-thickness comparison."""
    dft = pd.read_csv(DER_DIR / "e03_front_trajectories.csv")
    dfe4 = pd.read_csv(DER_DIR / "e04_dual_path_virtual_thickness.csv")

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(7.65, 2.65))
    plt.subplots_adjust(wspace=0.46)

    L_mm = 0.023830
    T_s14_ms = 0.04206
    T_s8_ms = 0.03762
    t_grid = np.linspace(0.05, 5.2, 200)

    # (a) 2x S14S conserved-inventory front trajectories r_front_05(t) [mm]
    ax1.axvspan(1.5, 5.0, color=OI["lightgrey"], alpha=0.28, zorder=0)
    r_exp14 = 1.390 * L_mm * np.sqrt(t_grid / T_s14_ms)
    r_exp14_lo = (1.390 - 0.176) * L_mm * np.sqrt(t_grid / T_s14_ms)
    r_exp14_hi = (1.390 + 0.176) * L_mm * np.sqrt(t_grid / T_s14_ms)
    ax1.fill_between(t_grid, r_exp14_lo, r_exp14_hi, color=OI["black"], alpha=0.12, zorder=1)
    ax1.plot(t_grid, r_exp14, color=OI["black"], ls="--", lw=1.2, label="Exp. " + r"$\eta_f^{\mathrm{exp}}\pm1\sigma$")

    specs14 = [
        ("B04_S14S_25um_plug_bare_bulk_Bi1_PeBinf", "Plug / bare bulk", OI["grey"], ":"),
        ("B04_S14S_25um_dynamic_U2_bare_bulk_Bi1_PeBinf", "Dyn. " + r"$U_2$" + " / bare bulk", OI["orange"], "-."),
        ("B04_S14S_25um_plug_conserved_eq_Bi1_PeBinf", "Plug / cons. eq.", OI["sky"], "--"),
        ("B04_S14S_25um_dynamic_U2_conserved_eq_Bi1_PeBinf", "Dyn. " + r"$U_2$" + " / cons. eq.", OI["blue"], "-"),
        ("B04_S14S_25um_dynamic_U2_conserved_lens_top_Bi1_PeBinf", "Dyn. " + r"$U_2$" + " / sym. lens", OI["vermilion"], "-"),
    ]
    for rid, lbl, col, ls in specs14:
        sub = dft[dft["run_id"] == rid].sort_values("t_ms")
        ax1.plot(sub["t_ms"], sub["r_front_05_mm"], color=col, ls=ls, lw=1.35, label=lbl)
    ax1.set_xlabel(r"Physical time $t$ (ms)")
    ax1.set_ylabel(r"Monotone front $r_{\mathrm{front},05}$ (mm)")
    ax1.set_title(r"$2\times\mathrm{S}_{14}\mathrm{S}$ ($h_i=25\,\mu\mathrm{m}$)", fontsize=8.3, pad=6)
    ax1.set_xlim(0.0, 5.25)
    ax1.set_ylim(0.0, 0.46)
    ax1.legend(frameon=False, loc="upper left", fontsize=5.8, handlelength=1.4, labelspacing=0.20)
    ax1.grid(True, ls=":", alpha=0.35)
    despine(ax1)
    panel_label(ax1, "(a)", x=-0.24, y=1.10)

    # (b) 2x S8S conserved-inventory front trajectories
    ax2.axvspan(1.5, 5.0, color=OI["lightgrey"], alpha=0.28, zorder=0)
    r_exp8 = 5.645 * L_mm * np.sqrt(t_grid / T_s8_ms)
    r_exp8_lo = (5.645 - 0.710) * L_mm * np.sqrt(t_grid / T_s8_ms)
    r_exp8_hi = (5.645 + 0.710) * L_mm * np.sqrt(t_grid / T_s8_ms)
    ax2.fill_between(t_grid, r_exp8_lo, r_exp8_hi, color=OI["black"], alpha=0.12, zorder=1)
    ax2.plot(t_grid, r_exp8, color=OI["black"], ls="--", lw=1.2, label="Exp. " + r"$\eta_f^{\mathrm{exp}}\pm1\sigma$")

    specs8 = [
        ("B04_S8S_25um_plug_bare_bulk_Bi1_PeBinf", "Plug / bare bulk", OI["grey"], ":"),
        ("B04_S8S_25um_dynamic_U2_bare_bulk_Bi1_PeBinf", "Dyn. " + r"$U_2$" + " / bare bulk", OI["orange"], "-."),
        ("B04_S8S_25um_plug_conserved_eq_Bi1_PeBinf", "Plug / cons. eq.", OI["sky"], "--"),
        ("B04_S8S_25um_dynamic_U2_conserved_eq_Bi1_PeBinf", "Dyn. " + r"$U_2$" + " / cons. eq.", OI["blue"], "-"),
        ("B04_S8S_25um_dynamic_U2_conserved_lens_top_Bi1_PeBinf", "Dyn. " + r"$U_2$" + " / sym. lens", OI["vermilion"], "-"),
    ]
    for rid, lbl, col, ls in specs8:
        sub = dft[dft["run_id"] == rid].sort_values("t_ms")
        ax2.plot(sub["t_ms"], sub["r_front_05_mm"], color=col, ls=ls, lw=1.35, label=lbl)
    ax2.set_xlabel(r"Physical time $t$ (ms)")
    ax2.set_ylabel(r"Monotone front $r_{\mathrm{front},05}$ (mm)")
    ax2.set_title(r"$2\times\mathrm{S}_{8}\mathrm{S}$ ($h_i=25\,\mu\mathrm{m}$)", fontsize=8.3, pad=6)
    ax2.set_xlim(0.0, 5.25)
    ax2.set_ylim(0.0, 1.90)
    ax2.text(1.55, 1.48, "32.6% open\nimpact deficit", fontsize=6.5, color=OI["black"], fontweight="bold")
    ax2.legend(frameon=False, loc="lower right", fontsize=5.7, handlelength=1.4, labelspacing=0.18)
    ax2.grid(True, ls=":", alpha=0.35)
    despine(ax2)
    panel_label(ax2, "(b)", x=-0.24, y=1.10)

    # (c) Dual-path virtual thickness: Path A (pure D_b) vs Path B (physical h_i)
    pB_bare = dfe4[(dfe4["path"] == "Path_B_Physical_hi_bare_bulk") & (dfe4["shear_mode"] == "dynamic_U2")].sort_values("Pe_perp", ascending=False)
    pA_base = pB_bare[np.isclose(pB_bare["h_i_um"], 25.0)]
    pA = pd.concat([dfe4[dfe4["path"].str.startswith("Path_A")], pA_base]).sort_values("Pe_perp", ascending=False)
    pB_eq = dfe4[(dfe4["path"] == "Path_B_Physical_hi_conserved_eq") & (dfe4["shear_mode"] == "dynamic_U2")].sort_values("Pe_perp", ascending=False)

    ax3.semilogx(pA["Pe_perp"], pA["eta_f_front_05"], "o--", color=OI["orange"], ms=5.0, lw=1.45, label="Path A: pure " + r"$D_b$" + " (" + r"$25\,\mu\mathrm{m}$" + ")")
    ax3.semilogx(pB_bare["Pe_perp"], pB_bare["eta_f_front_05"], "s-", color=OI["blue"], ms=5.0, lw=1.45, label="Path B: phys. " + r"$h_i$" + " (bare)")
    ax3.semilogx(pB_eq["Pe_perp"], pB_eq["eta_f_front_05"], "^-", color=OI["green"], ms=5.0, lw=1.45, label="Path B: phys. " + r"$h_i$" + " (eq.)")
    ax3.axhline(1.390, color=OI["black"], ls=":", lw=1.1, label=r"$25\,\mu\mathrm{m}$" + " exp. " + r"$\eta_f^{\mathrm{exp}}$")
    ax3.set_xlim(4.2e4, 8.5e2)
    ax3.set_xticks([30000, 10000, 3000, 1000])
    ax3.set_xticklabels([r"$3{\times}10^4$", r"$10^4$", r"$3{\times}10^3$", r"$10^3$"])
    ax3.xaxis.set_minor_formatter(NullFormatter())
    offsets = {25: (16, -2), 10: (0, -12), 5: (-4, -12)}
    for _, row in pB_bare.iterrows():
        hi = int(round(row["h_i_um"]))
        dx, dy = offsets.get(hi, (0, -11))
        ax3.annotate(f"{hi}" + r"$\,\mu\mathrm{m}$", xy=(row["Pe_perp"], row["eta_f_front_05"]),
                     xytext=(dx, dy), textcoords="offset points", ha="center", fontsize=6.3, color=OI["blue"])
    ax3.set_xlabel("Cross-film Péclet " + r"$\mathrm{Pe}_\perp$ ($\rightarrow$ lower)")
    ax3.set_ylabel(r"Monotone $\eta_{f,\mathrm{front05}}$")
    ax3.set_title("Path A vs B predictions", fontsize=8.3, pad=6)
    ax3.set_ylim(0.58, 1.58)
    ax3.legend(frameon=False, loc="lower right", fontsize=5.7, handlelength=1.4, labelspacing=0.18)
    ax3.grid(True, which="major", ls=":", alpha=0.35)
    despine(ax3)
    panel_label(ax3, "(c)", x=-0.24, y=1.10)

    out = FIG_SM_DIR / "figS4_conserved_2x2_full_traces_and_dual_paths.pdf"
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved {out.name} ({out.stat().st_size / 1024:.1f} KiB)")


def main() -> None:
    figS1_memory_and_asymmetry()
    figS2_local_scales_and_rim()
    figS3_regime_tiers_and_l6()
    figS4_conserved_traces_and_dual_paths()
    print("All 4 supplementary figures generated successfully.")


if __name__ == "__main__":
    main()
