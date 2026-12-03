"""Rebuild manuscript figures 3–11 from the archived numerical and experimental records.

Run with the research project's Python environment. Use an optional list of
figure numbers to rebuild a subset, e.g. python plot_main.py 7 10.
"""
import argparse
import json
import sys

import h5py
import numpy as np
import pandas as pd
from style import ARCHIVE, configure, save
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import NullFormatter


DATA = ARCHIVE / "data"
VER = DATA / "verification"
UP = DATA / "upstream_derived"
DER = DATA / "derived"
H5 = DATA / "hdf5_key_benchmarks"
FIG_H5 = H5 / "figure_references"
BLUE, RED, GREEN = "#176594", "#A64220", "#26765E"
BLACK, GREY, GOLD = "#222222", "#61676B", "#9F7400"
PE = r"$\mathrm{Pe}_\perp$"
TIME = r"Dimensionless time $\tilde t$"
REC = r"Recovery time $\tilde t_{\rm rec}$"
TAU = r"Diffusive clock $\tau_\perp$"


def panels(names, wide="top", height=4.7):
    fig = plt.figure(figsize=(6.86, height), layout="constrained")
    fig.set_constrained_layout_pads(w_pad=0.065, h_pad=0.045, wspace=0.10, hspace=0.11)
    if wide == "row":
        axes = fig.subplots(1, len(names))
    else:
        grid = fig.add_gridspec(2, 2)
        slots = [grid[0, :], grid[1, 0], grid[1, 1]] if wide == "top" else [
            grid[0, 0], grid[0, 1], grid[1, :]]
        axes = [fig.add_subplot(slot) for slot in slots]
    for letter, title, ax in zip("abc", names, axes):
        ax.set_title(f"$({letter})$  {title}", loc="left", fontsize=10.5, pad=7)
    return fig, axes


def key(ax, loc="best", ncol=1, **kwargs):
    return ax.legend(loc=loc, ncols=ncol, fontsize=8.1, handlelength=2.1,
                     columnspacing=1.35, labelspacing=.24, borderaxespad=.3, **kwargs)


def right_scale(ax, label, color):
    right = ax.twinx()
    right.spines["right"].set_visible(True)
    right.set_ylabel(label, color=color)
    right.tick_params(axis="y", colors=color)
    return right


def merged_key(left, right, **kwargs):
    h1, l1 = left.get_legend_handles_labels()
    h2, l2 = right.get_legend_handles_labels()
    return key(left, handles=h1 + h2, labels=l1 + l2, **kwargs)


def figure3():
    fig, (a, b, c) = panels(["Spreading-front benchmark", "Radial grid refinement",
                             "Normal-velocity approximation"], height=4.55)
    benchmark = pd.read_csv(VER / "h01_eshima_benchmark.csv")
    eta = benchmark.loc[benchmark.case_id == "H01_001_pe10_Nr512_eq",
                        "eta_f_BVP_Eshima26"].item()
    t = np.linspace(0, 50, 300)
    a.plot(t, eta * np.sqrt(t), "--", color=BLACK, label=r"Similarity $1.5851\sqrt{\tilde t}$")
    for file, color, ls, lbl in [
        ("H01_001_eshima_pe10_Nr512.h5", BLUE, "-", r"$\mathrm{Pe}_\perp=10,\ N_r=512$"),
        ("S1_eshima_pe100.h5", RED, ":", r"$\mathrm{Pe}_\perp=100,\ N_r=256$")]:
        with h5py.File(FIG_H5 / file) as f:
            a.plot(f["t"][:], f["r_f_grad_sigma"][:], ls, color=color, label=lbl)
    a.set(xlabel=TIME, ylabel=r"Front radius $\tilde r_f$", xlim=(0, 50))
    key(a, "upper left")

    grid = pd.read_csv(UP / "grid_time_convergence.csv")
    grid = grid[(grid.Nz == 20) & (grid.dt_split_fixed == .25) &
                np.isinf(grid.Pe_b) & (grid.Pe_perp == 3e4)].sort_values("Nr")
    b.plot(grid.Nr, 1000 * grid.D_I_mass, "o-", color=BLUE)
    r = right_scale(b, r"Rim $D_{\rm II}$", RED)
    r.plot(grid.Nr, grid.D_II_mass, "s--", color=RED, markerfacecolor="white")
    b.set_xscale("log", base=2)
    b.set_xticks(grid.Nr, grid.Nr.astype(str))
    b.set(xlabel=r"Radial grid size $N_r$", ylabel=r"Core $10^3 D_{\rm I}$")
    b.yaxis.label.set_color(BLUE)
    b.tick_params(axis="y", colors=BLUE)
    modal = pd.read_csv(VER / "h07_h08_rim_asym_audit.csv").set_index("metric")
    for region, label, color, marker in [("RegI", "Core", BLUE, "o"), ("RegII", "Rim", RED, "s")]:
        metrics = [f"S2A_pe_1e4_{region}_eps1.049_Re20__{mode}"
                   for mode in ("plug", "u2_1mode", "u2_u4_2mode")]
        c.semilogy(range(3), modal.loc[metrics, "fine_value"], marker=marker,
                   ls="-" if region == "RegI" else "--", color=color, label=label)
    c.set_xticks(range(3), ["Plug", r"$U_2$", r"$U_2+U_4$"])
    c.set(xlabel="Velocity model", ylabel=r"Maximum $|\Delta\delta|$ vs. full profile")
    key(c, "upper right")
    return fig


def figure4():
    # Identical inputs to the archived 65-node Chebyshev benchmark T01.
    sys.path.insert(0, str(ARCHIVE / "src" / "solver"))
    from independent_solver import FrumkinParams, solve_robin
    fig, (a, b, c) = panels(["Two routes to the same thickness", "Slow-forcing expansion",
                             "Flux reversal"], height=4.45)
    inputs = FrumkinParams(Pe_perp=1e4, C=20., La=2., Bi=10., A_a=0., A_d=1.787)
    times = np.unique(np.r_[np.geomspace(.01, 10, 60), np.linspace(10, 100, 120)])
    histories = [
        ("Early thinning", BLUE, "-", lambda t: 1/(1 + .1*t),
         lambda t: -.1/(1 + .1*t)**2),
        ("Delayed thinning", RED, "--", lambda t: 1/(1 + 10*(t/100)**4),
         lambda t: -40*t**3 / 100**4 / (1 + 10*(t/100)**4)**2)]
    audit = pd.read_csv(VER / "t01_t03_t07_metrics.csv")
    for i, (label, color, line, h, dh) in enumerate(histories, 1):
        sol = solve_robin((0., 100.), inputs, c0=1., h=h, dh_dt=dh,
                          N_s=65, t_eval=times, rtol=1e-9, atol=1e-11)
        delta = np.abs(sol.c_mid - sol.c_plus) / sol.c_bar
        row = audit[(audit.run_id == f"T01-00{i}") & (audit.t_eval == 100)].iloc[0]
        assert np.isclose(delta[-1], row.delta_abs, rtol=1e-4)
        a.plot(sol.h, delta, line, color=color,
               label=label + rf" ($\tau_\perp={row.tau_eval:.3f}$ at $\tilde t=100$)")
        a.plot(sol.h[-1], delta[-1], "o", color=color, markerfacecolor="white")
    a.set(xlim=(1.02, .06), xlabel=r"Instantaneous thickness $\tilde h$",
          ylabel=r"Stratification $|\delta|$")
    key(a, "lower left")
    ds = pd.read_csv(VER / "t04_memory_truncation.csv")
    smooth = ds[(ds.run_id == "T04-001") & (ds.tau >= .04)]
    for order, color, ls in [(0, RED, "-"), (1, BLUE, "--"), (2, GREEN, "-.")]:
        b.semilogy(smooth.tau, smooth[f"abs_err_ord{order}"], ls, color=color, label=f"Order {order}")
    b.set(xlabel=TAU, ylabel=r"Absolute error $|\Delta\delta|$")
    key(b, "upper right")
    reversal = ds[ds.run_id == "T04-002"]
    for col, lbl, color, ls in [
            ("delta_signed_cheb", r"Signed $\delta$", BLUE, "-"),
            ("delta_range_cheb", r"Range $\delta_{\rm range}$", RED, "--"),
            ("delta_rms_cheb", r"RMS $\delta_{\rm rms}$", GREEN, "-.")]:
        c.plot(reversal.tau, reversal[col], ls, color=color, label=lbl)
    c.axhline(0, color=GREY, lw=.65, zorder=0)
    c.set(xlabel=TAU, ylabel="Stratification")
    key(c, "upper right")
    return fig


def figure5():
    fig, (a, b, c) = panels(["Fitted exponents", "Asymptotic plateau", "Kinetic sensitivity"],
                             wide="row", height=2.63)
    df = pd.read_csv(VER / "t02_general_beta.csv").sort_values("beta")
    a.plot(df.beta, df.slope_raw_delta_vs_tau, "s--", color=RED, label=r"$\delta$")
    a.plot(df.beta, df.slope_delta_over_Phi_vs_tau, "o-", color=BLUE, label=r"$\delta/\Phi_{\rm eq}$")
    a.axhline(-1, color=BLACK, ls=":", lw=1.0, label="Theory")
    a.set(xlabel=r"Thinning exponent $\beta$", ylabel=r"Slope vs. $\tau_\perp$", ylim=(-1.28, -.6))
    key(a, "lower left")
    beta = np.linspace(.25, 2, 100)
    b.plot(beta, beta/(8*(2*beta + 1)), color=BLACK, label="Theory")
    b.plot(df.beta, df.plateau_measured, "o", mfc="white", color=BLUE, label="Chebyshev")
    b.set(xlabel=r"Thinning exponent $\beta$", ylabel=r"Plateau $\tau_\perp\delta/\Phi_{\rm eq}$")
    key(b, "lower right")
    kinetics = pd.read_csv(VER / "t05_t06_bi_phi_audit.csv")
    mask = ((kinetics.C == 20) & np.isclose(kinetics.A_F, 1.787) &
            kinetics.source_type.str.contains("1d"))
    for val, label, fmt, color in [(1., r"$\beta=1$", "o-", BLUE),
                                   (2/3, r"$\beta=2/3$", "s--", RED)]:
        sub = kinetics[mask & np.isclose(kinetics.beta, val, atol=.01)].sort_values("Bi")
        c.semilogx(sub.Bi, sub.peak_delta_signed, fmt, color=color, label=label,
                   ms=6.5 if val == 1 else 3.6, mfc="white")
    c.set(xlabel=r"Biot number $\mathrm{Bi}$", ylabel=r"Peak stratification $\delta_{\max}$")
    c.set_xticks([.1, 1, 10, 100], ["0.1", "1", "10", "100"])
    key(c, "lower right")
    return fig


def figure6():
    fig, (a, b, c) = panels(["Geometry and parcel location", "Frumkin cohesion",
                             "Fitted exponents"], height=4.65)
    scaling = pd.read_csv(UP / "pe_scaling.csv")
    capture = []
    for j, label, color, marker in [(1, "Axisymmetric", BLUE, "o"), (0, "Planar", RED, "s")]:
        for pos, radius, ls, fill in [("20", ".20", "-", color), ("40", ".40", "--", "white")]:
            sub = scaling[(scaling.j == j) & (scaling.eps == .05) &
                          (scaling.metric_source == f"parcel_r0_0p{pos}")].sort_values("Pe_perp")
            a.loglog(sub.Pe_perp, sub.t_rec, color=color, marker=marker, mfc=fill,
                     ls=ls, label=label + rf", $r_0=0{radius}$")
            if pos == "40":
                capture.append(sub.loc[sub.Pe_perp == 1e5, "t_rec"].item())
    a.plot([1e5, 1e5], capture, "o", ms=9, mfc="none", mec=BLACK, mew=.7,
           label="Rim capture")
    a.set(xlabel="Cross-film Péclet number " + PE, ylabel=REC)
    key(a, "upper left", ncol=2)
    fr = pd.read_csv(UP / "af_phi_check.csv")
    r = right_scale(b, r"Capacity factor $\Phi_{\rm eq}$", GREEN)
    for pos, fmt, color, label in [("20", "o-", BLUE, r"$r_0=0.20$"),
                                  ("40", "s--", BLACK, r"$r_0=0.40$")]:
        sub = fr[(fr.eps == .05) & (fr.metric_source == f"parcel_r0_0p{pos}")].sort_values("A_F")
        b.plot(sub.A_F, sub.t_rec, fmt, color=color, label=label)
        if pos == "20":
            r.plot(sub.A_F, sub.Phi_unclipped_at_trec, "^:", color=GREEN,
                   label=r"$\Phi_{\rm eq}$ at $r_0=0.20$")
    b.set(xlabel=r"Frumkin cohesion $A_F$", ylabel=REC)
    b.set_xticks([0, 1.787, 3], ["0", "1.787", "3"])
    merged_key(b, r, loc="upper left", bbox_to_anchor=(0, -.32))
    slopes = pd.read_csv(UP / "pe_scaling_slopes.csv")
    for j, label, color, marker, exp in [
            (1, r"Axisymmetric (theory $1/3$)", BLUE, "o", 1/3),
            (0, r"Planar (theory $3/7$)", RED, "s", 3/7)]:
        sub = slopes[(slopes.j == j) & (slopes.metric_source == "parcel_r0_0p20")].sort_values("eps")
        c.errorbar(sub.eps, sub.global_loglog_slope, yerr=sub.slope_se, fmt=marker+"-",
                   color=color, capsize=2.8, label=label)
        c.axhline(exp, color=color, ls="--", lw=.9)
    c.set_xticks([.02, .05, .10])
    c.set(xlabel=r"Homogenisation tolerance $\varepsilon$", ylabel=r"Fitted $\mathrm{Pe}_\perp$ exponent",
          ylim=(.28, .49))
    key(c, "upper left", bbox_to_anchor=(0, -.32))
    return fig


def figure7():
    fig, (a, b, c) = panels(["Concentration across the disturbed sheet",
                             "Centre-connected core", "Local sheet geometry"], height=4.6)
    run = "B03_Pe3e4_Nr2048_Nz20_dt025_PeBinf"
    with h5py.File(FIG_H5 / f"{run}.h5") as src:
        t, rf, r = [src[k][:] for k in ("t", "r_f_grad_sigma", "r_centers")]
        mean, mid, surface = [src[k][:] for k in ("cbar_hist", "cmid_hist", "cs_hist")]
        assert src["snap_2d_t"][-1] == t[-1] == 50
        raw = src["c_2d_snaps"][-1]
        # Include saved midplane and surface values along with cell-centre samples.
        s = np.r_[0, src["s_centers"][:], .5]
        field = np.column_stack([mid[:, -1], raw, surface[:, -1]])
    radial_ratio = r/rf[-1]
    # Include the immediate neighbour on both sides of the front for interpolation.
    n = np.searchsorted(radial_ratio, 1) + 1
    normalised = field[:n] / mean[:n, -1, None]
    field_x = np.r_[0, radial_ratio[:n]]
    field_z = np.vstack([normalised[0], normalised])
    levels = np.array([.35, .5, .65, .8, .9, .97, .99, 1.01, 1.03, 1.10, 1.20, 1.35])
    contour = a.contourf(field_x, s, field_z.T, levels=levels, cmap="RdBu_r",
                         norm=TwoSlopeNorm(1., vmin=levels[0], vmax=levels[-1]))
    cb = fig.colorbar(contour, ax=a, ticks=[.35, .65, .9, 1.01, 1.2, 1.35], pad=.015, aspect=20)
    cb.set_label(r"$\hat c/\bar c$")
    grid = pd.read_csv(UP / "grid_time_convergence.csv").set_index("run_id").loc[run]
    a.axvline(grid.R_PDE_over_rf, color=BLACK, ls="--", lw=1)
    a.text(.6, .05, "Homogenised core", ha="center", fontsize=9)
    a.set(xlabel=r"Radius $r/r_f$", ylabel=r"Cross-film coordinate $s$", xlim=(0, 1),
          ylim=(0, .5), yticks=[0, .25, .5])
    core_fraction = []
    for k in range(1, len(t)):
        inside = r <= rf[k]
        delta = np.abs(mid[inside, k] - surface[inside, k])/np.maximum(mean[inside, k], 1e-12)
        cells = np.flatnonzero(delta > .05)
        if len(cells) == 0:
            core = r[inside][-1]
        elif cells[0] == 0:
            core = 0.
        else:
            i = cells[0]
            core = np.interp(.05, delta[i-1:i+1], r[i-1:i+1])
        core_fraction.append(core/rf[k])
    assert np.isclose(core_fraction[-1], grid.R_PDE_over_rf, atol=.00002)
    b.plot(t[1:], core_fraction, color=BLUE, label=r"$R_{\rm PDE}/r_f$")
    b.plot(t[-1], grid.R_hist_over_rf, "D", color=RED, mfc="white",
           label=r"$R_{\rm hist}/r_f$ at $\tilde t=50$")
    b.set(xlabel=TIME, ylabel="Core radius / front radius", ylim=(-.04, 1.05))
    key(b, "lower right")
    geom = pd.read_csv(VER / "h04_local_scales.csv")
    geom = geom[geom.case_id == "Sh_pe1e4_dyn_hiL1p05"]
    for region, label, color in [("Core_RegI", "Core", BLUE), ("Rim_RegII", "Rim", RED)]:
        sub = geom[geom.zone == region].sort_values("t_tilde")
        c.semilogy(sub.t_tilde, sub.eps_loc_med, "o-", color=color,
                   label=label + r" $\epsilon_{\rm loc,med}$")
        c.semilogy(sub.t_tilde, sub.S_loc_max, "s--", color=color, mfc="white",
                   label=label + r" $S_{\rm loc,max}$")
    c.set(xlabel=TIME, ylabel="Aspect ratio or surface slope")
    key(c, "upper left", ncol=2, bbox_to_anchor=(-.035, -.30))
    return fig


def figure8():
    fig, (a, b, c) = panels(["Centreline thinning", "Closure errors", "Four-layer holdout errors"],
                             wide="bottom", height=4.7)
    for directory, file, label, color, ls in [
            ("l6_references", "S2A_pe_1e4", r"Reference ($N_z=20$)", BLACK, "-"),
            ("l6_outputs", "L6-DEV-04_Nz4", r"Coupled L6 ($N_z=4$)", BLUE, "--"),
            ("l6_outputs", "L6-DEV-01_Nz1", r"Depth average ($N_z=1$)", RED, ":")]:
        with h5py.File(H5 / directory / f"{file}.h5") as f:
            t, h = f["t"][:], f["h_hist"][0, :]
        window = t <= 35
        a.semilogy(t[window], h[window], ls, color=color, label=label)
    a.set(xlabel=TIME, ylabel=r"Centreline thickness $\tilde h(0,\tilde t)$", xlim=(0, 35))
    key(a, "upper right")
    full = pd.read_csv(UP / "g4_level_comparison_detail.csv")
    paired = pd.read_csv(ARCHIVE / "reproduction_reports" / "V5.1.1_paired_L4_L5_L6.csv")
    paired = paired[paired.stage == "holdout"]
    groups = [100 * full[(full.eps == .05) & (full.level == lv)].abs_rel_err.dropna()
              for lv in range(1, 6)] + [paired[f"err_L{lv}_pct"] for lv in (4, 5, 6)]
    assert [len(s) for s in groups] == [28]*5 + [8]*3
    x = np.r_[np.arange(5), 5.7, 6.7, 7.7]
    lo, med, hi, maxima = np.array([np.percentile(g, [25, 50, 75, 100]) for g in groups]).T
    b.axvline(4.85, color=GREY, lw=.8, ls="--")
    b.bar(x, med, width=.57, color=[BLUE]*5 + [GREEN]*3, alpha=.9)
    b.errorbar(x, med, [med-lo, hi-med], fmt="none", ecolor=BLACK, capsize=2.1, lw=.9)
    b.plot(x, maxima, "d", ms=3.7, color=BLACK, label="Maximum")
    b.set_xticks(x, ["L1", "L2", "L3", "L4", "L5", "L4", "L5", "L6"])
    b.tick_params(axis="x", labelsize=8.2)
    b.text(2, 89, "28 cases", ha="center", fontsize=8.6)
    b.text(6.7, 89, "8 checks", ha="center", fontsize=8.6)
    b.set(xlabel="Closure level", ylabel="Recovery-time error (%)", ylim=(0, 98))
    key(b, "upper left", bbox_to_anchor=(-.025, -.27), ncol=2,
        handles=[Patch(facecolor=GREY, label="Median, with IQR"),
                 Line2D([], [], linestyle="none", marker="d", ms=3.7,
                        color=BLACK, label="Maximum")])
    hold = pd.read_csv(DATA / "reduced_order_L6" / "l6_holdout_results.csv")
    x = np.arange(4)
    for offset, col, color, label in [
            (-.16, "rel_err_t20_pct", BLUE, r"$r_0=0.20$"),
            (.16, "rel_err_t40_pct", RED, r"$r_0=0.40$")]:
        c.bar(x + offset, hold[col], width=.31, color=color, label=label)
    outlier = hold.rel_err_t40_pct.to_numpy().argmax()
    value = hold.rel_err_t40_pct.iloc[outlier]
    c.text(outlier + .16, value + .65, f"{value:.2f}%", ha="center", fontsize=8.2)
    c.set_xticks(x, [r"$\mathrm{Pe}_\perp=3\times10^4$", r"$\mathcal{C}=100$",
                     "Planar geometry", r"$\mathrm{Bi}=0.2$"])
    c.set(xlabel="Holdout case", ylabel="Recovery-time error (%)", ylim=(0, 33))
    key(c, "upper right", ncol=2)
    return fig


def figure9():
    fig, (a, b) = panels(["Shear and flux imbalance", "Depth-averaged validity"],
                          wide="row", height=3.25)
    cases = pd.read_csv(VER / "c_error_budget_and_regime_map.csv")
    zones = [("Core_0p25rf", r"Core ($0.25r_f$)", BLUE, "o"),
             ("Mid_0p55rf", r"Mid-sheet ($0.55r_f$)", GREEN, "^"),
             ("Rim_1p00rf", r"Rim ($1.00r_f$)", RED, "s")]
    rates = []
    for zone, label, color, marker in zones:
        sub = cases[cases.zone == zone]
        assert len(sub) == 55 and (sub[["A_imbalance", "S_shear"]] > 0).all().all()
        a.scatter(sub.A_imbalance, sub.S_shear, marker=marker, s=14, facecolor="none",
                  edgecolor=color, linewidth=.75, label=label)
        tiers = sub[["tier1_mass_valid", "tier2_kinematic_valid", "tier3_dynamic_valid"]]
        assert all(t == bool for t in tiers.dtypes)
        rates.append([*tiers.mean().to_list(), tiers.all(axis=1).mean()])
    a.set(xscale="log", yscale="log", xlabel=r"Flux imbalance $\mathcal{A}=|q_w|/(4\bar c)$",
          ylabel=r"Shear intensity $\mathcal{S}=|\Delta u|/\max(|\bar u|,u_{\rm ref})$")
    a.axvline(.05, color=BLACK, lw=.85, ls="--", zorder=0)
    a.axhline(.05, color=BLACK, lw=.85, ls="--", zorder=0)
    key(a, "upper left", bbox_to_anchor=(-.02, -.23))
    rates = np.asanyarray(rates) * 100
    x = np.arange(3)
    for i, (label, color, edge) in enumerate([
            ("Tier 1 · transport", BLUE, BLUE), ("Tier 2 · kinematics", "white", GREEN),
            ("Tier 3 · dynamics", RED, RED), ("All three tiers", "#444444", BLACK)]):
        b.bar(x + .20*(i-1.5), rates[:, i], .18, color=color, label=label,
              edgecolor=edge, linewidth=.75)
    b.set_xticks(x, ["Core", "Mid-sheet", "Rim"])
    b.set(xlabel="Radial sampling region", ylabel="Fraction of states passing (%)", ylim=(0, 100))
    key(b, "upper left", ncol=2, bbox_to_anchor=(-.025, -.23))
    return fig


def intervals(ax, x, y, low, high, **kwargs):
    """Plot archived asymmetric limits about an estimate, preserving their scale."""
    y, low, high = map(np.asarray, (y, low, high))
    assert np.all(low <= y) and np.all(y <= high)
    return ax.errorbar(x, y, yerr=np.array([y-low, high-y]), capsize=3,
                       elinewidth=1, **kwargs)


def figure10():
    fig, (a, b, c) = panels(["Apparent exponents of the measured fronts",
                             "Paired cross-validation errors", "Leave-one-chain-length-out error"],
                            height=4.75)
    with (UP / "bootstrap_630.json").open(encoding="utf-8") as f:
        cases = json.load(f)["per_case_bootstrap"]
    assert len(cases) == 21
    for level, mult, dx, color, marker in [
            ("Half_conc", "0.5", -.14, GREEN, "o"), ("Base_conc", "1", 0, BLUE, "s"),
            ("Double_conc", "2", .14, RED, "^")]:
        subset = sorted((v for v in cases if v["conc_level"] == level), key=lambda v: v["n_carbon"])
        xs = [v["n_carbon"] + dx for v in subset]
        vals = pd.DataFrame([v["alpha_nls_ge1ms"] for v in subset])
        intervals(a, xs, vals.point, vals.ci95_lo, vals.ci95_hi, fmt=marker, color=color,
                  mfc="white", label=rf"{mult}$\times$ concentration")
    a.axhline(.5, color=BLACK, ls="--", lw=.9)
    ticks = range(8, 15)
    a.set_xticks(ticks, [rf"$\mathrm{{S}}_{{{i}}}\mathrm{{S}}$" for i in ticks])
    a.set(xlabel="Sodium alkyl sulfate", ylabel=r"Apparent exponent $\alpha$",
          xlim=(7.55, 14.45))
    key(a, "lower left", ncol=3)
    cv = pd.read_csv(DER / "e02_paired_bootstrap_summary.csv")
    for comp, label, dx, color, symbol in [
            ("A_sqrt_t_minus_t0_minus_A_t_alpha", r"$A\sqrt{t-t_0}$", -.025, BLUE, "o"),
            ("r0_A_sqrt_t_minus_A_t_alpha", r"$r_0+A\sqrt{t}$", .025, RED, "s")]:
        sub = cv[cv.comparison == comp].sort_values("t_min_ms")
        intervals(b, sub.t_min_ms + dx, 1000*sub.diff_mm, 1000*sub.ci95_lo_mm,
                  1000*sub.ci95_hi_mm, fmt=symbol, color=color, mfc="white", label=label)
    b.axhline(0, color=BLACK, ls="--", lw=.85)
    b.set_xticks([.5, 1, 1.5], ["0.5", "1.0", "1.5"])
    b.set(xlabel=r"Lower time limit $t_{\min}$ (ms)", ylabel=r"$\Delta$RMSE vs. $At^\alpha$ ($\mu$m)",
          xlim=(.34, 1.66))
    key(b, "upper left", bbox_to_anchor=(0, -.28), ncol=2)
    with (DER / "e02_paired_bootstrap_loco.json").open(encoding="utf-8") as f:
        loco = json.load(f)["direct_loco_lcco_21cases"]["LOCO_by_chain_length"]
    for model, label, color, fmt in [
            ("M0_BVP_zero_param", "Similarity BVP", BLACK, "o-"),
            ("M1_scale_BVP", "Scale correction", RED, "s--"),
            ("M2_logLd_BVP", r"$\ln\Lambda_d$ correction", BLUE, "^-." )]:
        mean = loco[model]["by_surfactant_mean_rel_pct"]
        c.plot(ticks, [mean[f"S{i}S"] for i in ticks], fmt, color=color, label=label, mfc="white")
    c.set_xticks(ticks)
    c.set(xlabel="Carbon number of held-out chain", ylabel=r"Mean relative error in $\eta_f$ (%)")
    c.set_ylim(bottom=0)
    key(c, "upper left", bbox_to_anchor=(0, -.28))
    return fig


def figure11():
    fig, (a, b, c) = panels(["Two front definitions in sheared S$_{14}$S",
                             "Initial state at conserved inventory", "Virtual-thickness predictions"],
                             height=5.0)
    traces = pd.read_csv(DER / "e03_front_trajectories.csv")
    for state, label, color in [("bare_bulk", "Bare", RED), ("conserved_eq", "Equilibrated", BLUE)]:
        run = f"B04_S14S_25um_dynamic_U2_{state}_Bi1_PeBinf"
        tr = traces[traces.run_id == run].sort_values("t_ms")
        a.plot(tr.t_ms, tr.r_front_05_mm, color=color, label=label+" · 5% front")
        a.plot(tr.t_ms, tr.r_f_grad_sigma_mm, ":", color=color, label=label+" · gradient peak")
    a.axvspan(1.5, 5., facecolor="#EDEEEE", zorder=-1)
    a.set(xlabel=r"Time $t$ (ms)", ylabel=r"Front radius $r_f$ (mm)", xlim=(0, 5.25), ylim=(0, None))
    key(a, "upper left", ncol=2)

    inventory = pd.read_csv(DER / "e01_e03_conserved_2x2_and_traces.csv").set_index("run_id")
    choices = [("plug", "bare_bulk"), ("dynamic_U2", "bare_bulk"),
               ("plug", "conserved_eq"), ("dynamic_U2", "conserved_eq"),
               ("dynamic_U2", "conserved_lens_top")]
    x = np.arange(len(choices))
    for surfactant, label, color, offset in [("S14S", r"$2\times\mathrm{S}_{14}\mathrm{S}$", BLUE, -.16),
                                            ("S8S", r"$2\times\mathrm{S}_{8}\mathrm{S}$", RED, .16)]:
        runs = [f"B04_{surfactant}_25um_{mode}_{ic}_Bi1_PeBinf" for mode, ic in choices]
        b.bar(x+offset, inventory.loc[runs, "ratio_eta_front05_vs_exp"],
              width=.31, color=color, label=label)
    b.axhline(1, color=BLACK, ls="--", lw=.85)
    b.set_xticks(x, ["Bare\nplug", "Bare\nshear", "Eq.\nplug", "Eq.\nshear", "Lens*\nshear"])
    b.set(ylabel=r"Front prefactor $\eta_{f,05}/\eta_f^{\rm exp}$", ylim=(0, 1.12))
    key(b, "upper left", ncol=2, bbox_to_anchor=(0, -.27))

    dual = pd.read_csv(DER / "e04_dual_path_virtual_thickness.csv")
    path_b = dual[(dual.path == "Path_B_Physical_hi_bare_bulk") & (dual.shear_mode == "dynamic_U2")]
    path_a = pd.concat([dual[dual.path == "Path_A_Controlled_Pure_Db_bare_bulk"],
                        path_b[path_b.h_i_um == 25]])
    right = right_scale(c, r"Core stratification $D_{\rm I}$", RED)
    right.set_yscale("log")
    for df, lbl, marker, ls in [(path_a, "A", "s", "--"), (path_b, "B", "o", "-")]:
        df = df.sort_values("Pe_perp")
        c.semilogx(df.Pe_perp, df.eta_f_front_05, marker=marker, ls=ls, color=BLUE,
                   label=rf"Path {lbl}, $\eta_{{f,05}}$", mfc="white")
        right.plot(df.Pe_perp, df.D_I_end, marker=marker, ls=ls, color=RED,
                   label=rf"Path {lbl}, $D_{{\rm I}}$", mfc="white")
    c.set(xlabel="Cross-film Péclet number " + PE, ylabel=r"Front prefactor $\eta_{f,05}$",
          xlim=(4e4, 8e2))
    c.yaxis.label.set_color(BLUE)
    c.tick_params(axis="y", colors=BLUE)
    c.set_xticks([3e4, 1e4, 3e3, 1e3], [r"$3\times10^4$", r"$10^4$", r"$3\times10^3$", r"$10^3$"])
    c.xaxis.set_minor_formatter(NullFormatter())
    merged_key(c, right, loc="upper left", ncol=2, bbox_to_anchor=(-.03, -.30))
    return fig


FIGURES = {3: figure3, 4: figure4, 5: figure5, 6: figure6, 7: figure7,
           8: figure8, 9: figure9, 10: figure10, 11: figure11}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("figures", nargs="*", type=int, help="figure number(s) 3–11")
    args = parser.parse_args()
    configure()
    for number in args.figures or FIGURES:
        fig = FIGURES[number]()
        save(fig, f"Fig{number}")
        plt.close(fig)
        print(f"Saved Fig{number}", flush=True)


if __name__ == "__main__":
    main()
