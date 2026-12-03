"""Draw the six supplementary figures using the archived numerical and experimental tables."""
import sys

from style import ARCHIVE, configure, save
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter
import numpy as np
import pandas as pd


BLUE, ORANGE, GREEN = "#176594", "#A64220", "#26765E"
PURPLE, GREY, BLACK = "#75538C", "#666666", "#222222"


def read(directory, filename):
    return pd.read_csv(ARCHIVE / "data" / directory / filename)


def strips(subtitles, height=6.0):
    """Leave a figure-wide legend column so keys never conceal observations."""
    fig, axes = plt.subplots(len(subtitles), 1, figsize=(6.7, height))
    fig.subplots_adjust(left=.135, right=.635, top=.95, bottom=.075, hspace=.81)
    for letter, ax, title in zip("abc", axes, subtitles):
        ax.set_title(f"$({letter})$  {title}", loc="left", fontsize=10.5, pad=5)
    return fig, axes


def key(ax, **kwargs):
    return ax.legend(loc="center left", bbox_to_anchor=(1.045, .49),
                     borderaxespad=0, labelspacing=.48, handlelength=2.3, **kwargs)


def memory():
    d = read("verification", "t04_memory_truncation.csv")
    asymmetry = read("upstream_derived", "asymmetry.csv")
    fig, (a, b, c) = strips(["Slow interfacial forcing", "Reversal of interfacial flux",
                             "One-sided versus symmetric adsorption"])
    smooth = d[(d.run_id == "T04-001") & (d.tau >= .15)]
    for col, label, colour, line in [
        ("abs_err_ord0", "Zeroth order", ORANGE, "-"),
        ("abs_err_ord1", "First order", PURPLE, "--"),
        ("abs_err_ord2", "Second order", BLUE, "-."),
        ("abs_err_duhamel_vs_cheb", "Exact Duhamel integral", GREEN, ":"),
    ]:
        a.semilogy(smooth.tau, smooth[col], color=colour, ls=line, label=label)
    a.set(xlim=(.15, 3), ylabel=r"Absolute error in $\delta$",
          xlabel=r"Diffusive clock $\tau_\perp$")
    a.set_yticks([1e-8, 1e-6, 1e-4, 1e-2])
    key(a)

    rev = d[d.run_id == "T04-002"]
    b.axhline(0, color="#aaaaaa", lw=.7)
    for col, name, colour, line in [
        ("delta_signed_cheb", r"Signed $\delta$", BLUE, "-"),
        ("delta_range_cheb", r"Range $\delta_{\rm range}$", ORANGE, "--"),
        ("delta_rms_cheb", r"RMS $\delta_{\rm rms}$", GREEN, "-."),
    ]:
        b.plot(rev.tau, rev[col], color=colour, ls=line, label=name)
    nm = rev[rev.is_non_monotone_half_slab]
    assert len(nm) == 19
    b.plot(nm.tau, nm.delta_signed_cheb, "o", ls="none", mfc="none", color=BLACK,
           mew=.65, ms=3.0, label=f"Non-monotone profile ({len(nm)})")
    b.set(xlim=(0, 1.5), ylabel="Stratification measure",
          xlabel=r"Diffusive clock $\tau_\perp$")
    key(b)

    asymmetry = asymmetry[(asymmetry["mode"] == "coupled_free_thinning") &
                          (asymmetry.alpha_minus_wall == 0)]
    for prefix, label, colour, marker, line in [
        ("baseline_am0", r"Baseline, $\mathcal{C}=20$", BLUE, "o", "-"),
        ("2x_S8S_Bi1_am0", r"$2\times{\rm S}_8{\rm S}$, $\mathcal{C}=97.7$", GREEN, "s", "--"),
        ("2x_S14S_Bi1_am0", r"$2\times{\rm S}_{14}{\rm S}$, $\mathcal{C}=2.07$", ORANGE, "^", "-."),
    ]:
        sub = asymmetry[asymmetry.case_id.str.startswith(prefix)].sort_values("tau_eval")
        assert len(sub) == 4
        c.plot(sub.tau_eval, sub.ratio_delta_range_vs_sym, marker=marker, mfc="white",
               color=colour, ls=line, label=label)
    c.axhline(4, color=BLACK, ls=":", label=r"Fixed $(Q,\bar{c})$ limit")
    c.set(xlim=(.1, 2.1), xticks=[.2, .5, 1, 1.5, 2],
          ylabel=r"$\delta_{\rm range}^{\rm one\!-\!sided}/\delta_{\rm range}^{\rm sym}$",
          xlabel=r"Diffusive clock $\tau_\perp$")
    key(c)
    return fig


def shallow_scales():
    d = read("verification", "h04_local_scales.csv")
    grid = read("upstream_derived", "fig4_panel_a_grid_refinement.csv")
    fig, (a, b, c) = strips(["Local sheet geometry", "Omitted geometric terms",
                             "Radial grid refinement"])
    for case, pe, marker, line in [
        ("Sh_pe1e4_dyn_hiL1p05", r"10^4", "o", "-"),
        ("B03_Pe3e4_Nr2048_eps1p049", r"3\times10^4", "s", "--"),
    ]:
        for zone, label, colour in [("Core_RegI", "Core", BLUE), ("Rim_RegII", "Rim", ORANGE)]:
            z = d[(d.case_id == case) & (d.zone == zone)].sort_values("t_tilde")
            a.semilogy(z.t_tilde, z.eps_loc_med, ls=line, marker=marker, ms=3.8,
                       mfc="white", color=colour, label=rf"{label}, $\mathrm{{Pe}}_\perp={pe}$")
    a.axhline(.1, color=GREY, ls=":", label=r"$\epsilon_{\rm loc}=0.1$")
    a.set(xlabel=r"Dimensionless time $\tilde{t}$", ylabel=r"Median $\epsilon_{\rm loc}$")
    key(a)

    cases = ["Sh_pe1e4_dyn_hiL0p1", "Sh_pe1e4_dyn_hiL0p5", "Sh_pe1e4_dyn_hiL1p05"]
    end = d[(d.case_id.isin(cases)) & (d.t_tilde == 50)].set_index(["case_id", "zone"])
    x = np.arange(3)
    for i, (col, label, colour) in enumerate([
        ("rem_slope_ss_max", "Slope term", BLUE), ("rem_mixed_rs_med", "Mixed derivative", ORANGE),
        ("rem_curv_s_med", "Curvature term", PURPLE), ("bc_jacobian_err_max", "Boundary Jacobian", GREEN),
    ]):
        rim = [end.at[(case, "Rim_RegII"), col] for case in cases]
        core = [end.at[(case, "Core_RegI"), col] for case in cases]
        centres = x + (i - 1.5)*.18
        b.bar(centres, rim, width=.155, color=colour, alpha=.83, label=label)
        b.scatter(centres, core, marker="D", s=17, facecolor="white", edgecolor=BLACK, linewidth=.65, zorder=4)
    b.set_yscale("log")
    b.set(xticks=x, xticklabels=["0.10", "0.50", "1.049"], xlabel=r"Initial aspect ratio $\epsilon_0$",
          ylabel="Omitted term magnitude", ylim=(1e-11, 2), yticks=[1e-10, 1e-8, 1e-6, 1e-4, 1e-2, 1])
    key(b, title="Rim (bars), core (diamonds)", title_fontsize=8)
    for col, label, colour, mk, ls in [
        ("step_pct_t_rec", r"Core $\tilde{t}_{\rm rec}$", BLUE, "o", "-"),
        ("step_pct_R_PDE_over_rf", r"Core $R_{\rm PDE}/r_f$", GREEN, "s", "--"),
        ("step_pct_D_I_mass", r"Core $D_{\rm I}^{\rm mass}$", PURPLE, "^", "-."),
        ("step_pct_D_II_mass", r"Rim $D_{\rm II}^{\rm mass}$", ORANGE, "D", "-"),
    ]:
        c.loglog(grid.Nr, grid[col], label=label, color=colour, marker=mk, mfc="white", ls=ls)
    c.axhline(5, color=GREY, ls=":", label="5% reference")
    c.set(xticks=grid.Nr, xticklabels=[str(n) for n in grid.Nr], xlim=(465, 2250),
          xlabel=r"Radial grid points $N_r$", ylabel="Adjacent change (%)")
    c.xaxis.set_minor_formatter(NullFormatter())
    key(c)
    return fig


def reduced_order():
    dev = read("reduced_order_L6", "l6_dev_results.csv").sort_values("Nz_red")
    hold = read("reduced_order_L6", "l6_holdout_results.csv").sort_values("run_id")
    d = pd.concat([dev, hold], ignore_index=True)
    assert len(dev) == len(hold) == 4 and (hold.Nz_red == 4).all()
    x = np.array([0, 1, 2, 3, 4.5, 5.5, 6.5, 7.5])
    fig, a = plt.subplots(figsize=(6.55, 2.8))
    fig.subplots_adjust(left=.11, right=.98, top=.82, bottom=.15)
    for offset, col, label, colour in [
        (-.17, "rel_err_t20_pct", r"Interior, $r_0=0.20$", BLUE),
        (.17, "rel_err_t40_pct", r"Outer, $r_0=0.40$", ORANGE),
    ]:
        a.bar(x+offset, d[col], width=.32, color=colour, label=label)
    a.axvline(3.75, color="#999999", lw=.7)
    a.axhline(5, color=BLACK, ls=":", lw=1, label="5% target")
    a.set(xticks=x, xticklabels=[r"$N_z=1$", r"$N_z=2$", r"$N_z=3$", r"$N_z=4$",
                                  r"$\mathrm{Pe}_\perp=3{\times}10^4$", r"$\mathcal{C}=100$", "Planar",
                                  r"$\mathrm{Bi}=0.2$"], ylim=(0, 41), yticks=[0,10,20,30,40],
          ylabel="Recovery-time error (%)")
    a.tick_params(axis="x", length=0, pad=6)
    a.text(1.5, 39.4, "Development", ha="center", va="top", fontsize=9.5)
    a.text(6.0, 39.4, r"Holdout ($N_z^{\rm red}=4$)", ha="center", va="top", fontsize=9.5)
    val = d.loc[5, "rel_err_t40_pct"]
    assert round(val, 2) == 28.44
    a.text(x[5]+.17, val+.8, f"{val:.2f}%", ha="center", fontsize=8)
    a.legend(loc="lower center", bbox_to_anchor=(.5, 1.02), ncol=3, borderaxespad=0)
    return fig


def fronts():
    traces = read("derived", "e03_front_trajectories.csv")
    paths = read("derived", "e04_dual_path_virtual_thickness.csv")
    measured = read("upstream_derived", "exp_21cases_summary.csv")
    measured = measured[measured.conc_level.str.lower().str.startswith("double")].set_index("surfactant")
    fig, (a, b, c) = strips([r"$2\times{\rm S}_{14}{\rm S}$, $h_i=25\,\mu{\rm m}$",
                             r"$2\times{\rm S}_8{\rm S}$, $h_i=25\,\mu{\rm m}$",
                             r"$2\times{\rm S}_{14}{\rm S}$ thickness predictions"], height=6.3)
    for ax, chemical in [(a, "S14S"), (b, "S8S")]:
        fit = measured.loc[chemical]
        t = np.linspace(0, 5.25, 301)
        scale = fit.L_m * 1000 * np.sqrt(t / (fit.T_meas_s * 1000))
        lo = (fit.eta_f_exp_measured - fit.d_eta_f_exp_measured)*scale
        hi = (fit.eta_f_exp_measured + fit.d_eta_f_exp_measured)*scale
        ax.axvspan(1.5, 5, color="#f3f3f3", zorder=0)
        ax.fill_between(t, lo, hi, color="#cecece", alpha=.8, lw=0)
        ax.plot(t, fit.eta_f_exp_measured*scale, color=BLACK, label=r"Experimental fit ($\pm1\sigma$)", lw=1)
        for shear, ic, colour, line, label in [
            ("plug","bare_bulk",GREY,":","Plug, bare bulk"),
            ("dynamic_U2","bare_bulk",ORANGE,"-.","Shear, bare bulk"),
            ("plug","conserved_eq",PURPLE,"--","Plug, equilibrium"),
            ("dynamic_U2","conserved_eq",BLUE,"-","Shear, equilibrium"),
            ("dynamic_U2","conserved_lens_top",GREEN,(0,(5,1,1,1)),"Shear, surface lens"),
        ]:
            run = f"B04_{chemical}_25um_{shear}_{ic}_Bi1_PeBinf"
            z = traces[traces.run_id == run].sort_values("t_ms")
            assert len(z) == 45 and np.all(np.diff(z.t_ms) > 0)
            ax.plot(z.t_ms, z.r_front_05_mm, color=colour, ls=line, label=label)
        ax.set(xlim=(0,5.25), ylim=(0,None), xlabel=r"Physical time $t$ (ms)",
               ylabel=r"Front $r_{\rm front,05}$ (mm)")
    key(a)
    b.text(1.05,.76,"Grey band shows uncertainty\nin the experimental prefactor.", transform=b.transAxes,
           va="center", fontsize=8.5, linespacing=1.3)
    b.text(1.05,.43,"Shading marks the fitting\nwindow (1.5–5.0 ms).", transform=b.transAxes,
           va="center", fontsize=8.5, linespacing=1.3)
    summary = read("derived", "e01_e03_conserved_2x2_and_traces.csv").set_index("run_id")
    deficit = summary.at["B04_S8S_25um_dynamic_U2_conserved_eq_Bi1_PeBinf",
                         "deficit_pct_front05_vs_exp"]
    b.text(1.05,.11,f"Shear, equilibrium prefactor\n{deficit:.1f}% below experiment.",
           transform=b.transAxes, va="center",fontsize=8.5, linespacing=1.3)

    p_b = paths[paths.path.str.startswith("Path_B") & (paths.shear_mode == "dynamic_U2")]
    bare = p_b[p_b.ic_type == "bare_bulk"]
    p_a = pd.concat([paths[paths.path.str.startswith("Path_A")], bare[bare.h_i_um == 25]])
    for arr, name, col, marker, line in [
        (p_a, r"Path A, vary $D_b$ (bare)", ORANGE,"o","--"),
        (bare, r"Path B, vary $h_i$ (bare)", BLUE,"s","-"),
        (p_b[p_b.ic_type == "conserved_eq"],r"Path B, vary $h_i$ (equilibrium)", GREEN,"^","-."),
    ]:
        arr = arr.sort_values("Pe_perp", ascending=False)
        assert len(arr) == 3, name
        c.semilogx(arr.Pe_perp, arr.eta_f_front_05, label=name, color=col,
                   marker=marker, mfc="white", ls=line)
    c.axhline(measured.loc["S14S", "eta_f_exp_measured"], color=BLACK, ls=":", label=r"$25\,\mu{\rm m}$ experiment")
    for row in bare.itertuples():
        label = f"{row.h_i_um:g}" + r"$\,\mu\mathrm{m}$"
        c.annotate(label, (row.Pe_perp,row.eta_f_front_05), xytext=(0,-11),
                   textcoords="offset points",ha="center",color=BLUE,fontsize=7.5)
    c.set(xlim=(4e4, 880), ylim=(.70,1.53), xticks=[30000,10000,3000,1000],
          xticklabels=[r"$3{\times}10^4$",r"$10^4$",r"$3{\times}10^3$",r"$10^3$"],
          xlabel=r"Cross-film Péclet number $\mathrm{Pe}_\perp$", ylabel=r"Front prefactor $\eta_{f,\rm front05}$")
    c.xaxis.set_minor_formatter(NullFormatter())
    key(c)
    return fig


def mixing():
    fig, a = plt.subplots(figsize=(6.65,2.2))
    fig.subplots_adjust(left=.015,right=.985,bottom=.02,top=.98)
    a.set(xlim=(0,10),ylim=(0,3.15))
    a.axis("off")
    a.text(.15,3.05,r"$(a)$  Thick parcel",va="top",fontsize=10.5)
    a.text(5.4,3.05,r"$(b)$  Thinned parcel",va="top",fontsize=10.5)
    mid = 1.62
    for left, right, half, depleted in [(.46,3.23,.50,True), (5.78,9.20,.23,False)]:
        a.add_patch(Rectangle((left,mid-half),right-left,2*half,color="#dcecf3",lw=0))
        for sign in [-1,1]:
            wall = mid+sign*half
            if depleted:
                a.add_patch(Rectangle((left,min(wall,wall-sign*.135)),right-left,.135,
                                      color="#fae2c7",lw=0))
            a.plot([left,right],[wall,wall],color=BLUE,lw=1.25)
            for pos in np.linspace(left+.35,right-.35,4):
                a.plot(pos,wall,"o",color=ORANGE,ms=3.6,zorder=5)
                start = mid+sign*(half*.30)
                a.annotate("",xy=(pos,wall-sign*.032),xytext=(pos,start),
                           arrowprops=dict(arrowstyle="-|>",lw=.8,mutation_scale=6,shrinkA=0,shrinkB=0,color=ORANGE))
        a.plot([left,right],[mid,mid],ls=":",lw=.7,color="#83979e")
        a.annotate("",xy=(right+.18,mid+half),xytext=(right+.18,mid-half),
                   arrowprops=dict(arrowstyle="<->",lw=.75,color=GREY,mutation_scale=6,shrinkA=0,shrinkB=0))
        a.text(right+.26,mid,r"$h_p$",ha="left",va="center",fontsize=9)
    a.annotate("",xy=(5.40,mid),xytext=(3.91,mid),arrowprops=dict(arrowstyle="->",lw=1.1,color=BLACK))
    a.text(4.64,mid+.17,"Thinning",ha="center",fontsize=9)
    a.text(1.84,2.40,"Adsorbing interfaces",ha="center",color=ORANGE,fontsize=9)
    a.text(7.49,2.25,"Continued adsorption",ha="center",color=ORANGE,fontsize=9)
    a.text(1.84,.69,"Near-interface depletion",ha="center",fontsize=9.5)
    a.text(7.49,.69,"Nearly uniform concentration",ha="center",fontsize=9.5)
    a.text(5,.12,r"Cross-film diffusion time $\sim h_p^2/D_b$",ha="center",fontsize=9.5)
    return fig


def profile():
    d = read("verification", "shear_full_profile_replay_165states.csv")
    saved = read("verification", "rim_false_pass_profile.csv")
    assert len(d) == 165 and d.T1_range.sum() == 76 and d.joint_range.sum() == 32
    target, = d[d.signed_false_pass].itertuples()
    layers = saved[saved.location == "layer_centre"]
    wall, = saved.loc[saved.location == "interface","c"] / target.cb
    s, concentration = layers.s.to_numpy(), layers.c.to_numpy()/target.cb
    np.testing.assert_allclose(np.ptp(np.r_[concentration,wall]),target.delta_range)
    np.testing.assert_allclose(concentration[0]-wall,target.delta_signed)

    fig, (a,b) = plt.subplots(1,2,figsize=(6.8,2.85))
    fig.subplots_adjust(left=.075,right=.99,top=.87,bottom=.20,wspace=.37)
    a.fill_between([0,.05],.05,44,color="#f8e5d4",lw=0)
    a.plot([0,44],[0,44],":",color=GREY,lw=.85)
    for zone, name, col, mark in [
        ("Core_0p25rf","Core",BLUE,"o"),("Mid_0p55rf","Mid-sheet",GREEN,"^"),
        ("Rim_1p00rf","Rim",ORANGE,"s"),
    ]:
        sub = d[d.zone == zone]
        a.scatter(sub.delta_signed.abs(),sub.delta_range,label=name,marker=mark,
                  s=14,color=col,alpha=.78,lw=0,zorder=3)
    x,y = abs(target.delta_signed),target.delta_range
    a.scatter(x,y,s=50,facecolor="none",edgecolor=BLACK,linewidth=.85,zorder=4)
    a.axvline(.05,ls="--",color=GREY,lw=.7)
    a.axhline(.05,ls="--",color=GREY,lw=.7)
    a.annotate("False pass",xy=(x,y),xytext=(.04,.73),textcoords="axes fraction",fontsize=8,
               arrowprops=dict(arrowstyle="->",lw=.75,shrinkB=3,color=BLACK))
    a.set_xscale("symlog",linthresh=.01)
    a.set_yscale("symlog",linthresh=.01)
    for axis in [a.xaxis,a.yaxis]:
        axis.set_major_locator(FixedLocator([0,.01,.05,.2,1,5,30]))
        axis.set_major_formatter(FuncFormatter(lambda v,_: f"{v:g}"))
    a.set(xlim=(-.001,42),ylim=(-.001,42),xlabel=r"Mid-to-surface contrast $|\delta|$",
          ylabel=r"Full-profile range $\delta_{\rm range}$")
    a.legend(loc="lower right",labelspacing=.25,handlelength=1)
    a.set_title(r"$(a)$  Uniformity tests across 165 states",loc="left",fontsize=10.5)
    b.plot(s,concentration,color=ORANGE,marker="o",ms=3,label="Layer centres")
    b.plot([s[-1],.5],[concentration[-1],wall],color=ORANGE,ls=":",lw=1)
    b.scatter(.5,wall,s=26,marker="s",edgecolor=ORANGE,facecolor="white",label="Interface",zorder=3)
    b.axhline(1,ls="--",color=GREY,lw=.8,label="Film mean")
    b.set(xlim=(0,.52),ylim=(.73,1.34),xticks=[0,.1,.2,.3,.4,.5],
          xlabel=r"Cross-film coordinate $s$",ylabel=r"Concentration $c/\bar{c}$")
    b.set_title(r"$(b)$  Rim profile at $\tilde{t}=38$",loc="left",fontsize=10.5)
    b.legend(loc="upper left",labelspacing=.23,handlelength=1.5)
    b.text(.98,.94,rf"$|\delta|={x:.4f}$"+"\n"+rf"$\delta_{{\rm range}}={y:.3f}$",
           transform=b.transAxes,ha="right",va="top",fontsize=8.5)
    return fig


if __name__ == "__main__":
    configure()
    plots = [memory, shallow_scales, reduced_order, fronts, mixing, profile]
    requested = {int(arg.removeprefix("FigS")) for arg in sys.argv[1:]}
    for n, draw in enumerate(plots, 1):
        if requested and n not in requested:
            continue
        fig = draw()
        save(fig, f"FigS{n}")
        plt.close(fig)
