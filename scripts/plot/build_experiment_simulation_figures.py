"""Additional JFM figures from the published trajectories and frozen simulations."""

from argparse import ArgumentParser
from pathlib import Path
from zipfile import ZipFile

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter
import numpy as np
import pandas as pd
import scienceplots  # noqa: F401  # Registers the plotting styles.

BLUE = "#0072B2"
GREEN = "#009E73"
ORANGE = "#D55E00"
GREY = "#777777"
DARK = "#222222"
PANEL_STYLE = dict(fontsize=10.5, weight="bold", loc="left", pad=7)


def experiments(dataset, surfactant):
    """Use the frame origin and front-chord conversion of reanalyze_630_prl.py."""
    prefix = "PRL_2026_dataset_final/Data/Experiment_data/Double_conc"
    with ZipFile(dataset) as archive:
        with archive.open(f"{prefix}/metadata_double_conc.csv") as file:
            metadata = pd.read_csv(file).set_index("Surfactant")
        px_per_mm = float(metadata.loc[surfactant, "px_per_mm"])
        trajectories = []
        for i in range(1, 31):
            with archive.open(f"{prefix}/{surfactant}/vid{i}_annotated.txt") as file:
                start = int(float(file.readline().decode("utf8").split(":")[1].split(",")[0]))
                frame, chord = np.loadtxt(
                    file, delimiter=",", skiprows=1, usecols=(0, 1), ndmin=2,
                ).T
            trajectories.append(((frame - start) * 1000 / 22000, chord / (2 * px_per_mm)))
    return trajectories


def front_comparison(dataset, derived):
    traces = pd.read_csv(derived / "e03_front_trajectories.csv")
    summary = pd.read_csv(derived / "e01_e03_conserved_2x2_and_traces.csv").set_index("run_id")
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.25), layout="constrained")
    for ax, panel, surf, carbon in zip(axes, ("a", "b"), ("S14S", "S8S"), (14, 8), strict=True):
        for i, (time, radius) in enumerate(experiments(dataset, surf)):
            ax.plot(time, radius, color="#969696", lw=0.70, alpha=0.62, zorder=1,
                    label="Experiment (30 trajectories)" if i == 0 else None)
        for ic, ic_label, color in (("bare_bulk", "Bare bulk", BLUE),
                                     ("conserved_eq", "Conserved equilibrium", ORANGE)):
            for shear, shear_label, line in (("plug", "plug", "--"),
                                              ("dynamic_U2", "shear", "-")):
                run = f"B04_{surf}_25um_{shear}_{ic}_Bi1_PeBinf"
                g = traces[traces.run_id == run].sort_values("t_ms")
                fit = g[g.in_fit_win_1p5_5p0ms]
                x = np.sqrt(fit.t_tilde)
                prefactor = np.dot(x, fit.r_front_05_tilde) / np.dot(x, x)
                np.testing.assert_allclose(prefactor, summary.loc[run, "eta_f_front_05"], rtol=1e-8)
                ax.plot(g.t_ms, g.r_front_05_mm, color=color, ls=line, lw=1.65,
                        label=f"{ic_label}, {shear_label}", zorder=3)
        ax.set_title(rf"({panel})  $2\times\mathrm{{S}}_{{{carbon}}}\mathrm{{S}}$", **PANEL_STYLE)
        ax.set(xlim=(0, 5.25), ylim=(0, None), xlabel="Time (ms)", ylabel="Front radius (mm)")
        ax.grid(axis="y", color="#dedede", lw=0.55)
    fig.suptitle(r"Measured and simulated spreading fronts at $h_i=25\,\mu$m", fontsize=10)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3, fontsize=8.3,
               frameon=False, columnspacing=1.25, handlelength=2.65)
    return fig


def thickness_paths(derived):
    data = pd.read_csv(derived / "e04_dual_path_virtual_thickness.csv")
    data = data[(data.ic_type == "bare_bulk") & (data.shear_mode == "dynamic_U2")]
    path_b = data[data.path.str.startswith("Path_B")].sort_values("Pe_perp")
    path_a = pd.concat([data[data.path.str.startswith("Path_A")],
                        path_b[path_b.h_i_um == 25]]).sort_values("Pe_perp")
    assert len(path_a) == len(path_b) == 3
    np.testing.assert_allclose(path_a.Pe_perp, path_b.Pe_perp)
    fig, axes = plt.subplots(1, 3, figsize=(10.4, 3.75), layout="constrained")
    labels = (
        ("(a) Core stratification", "D_I_end", r"$D_{\mathrm{I,mass}}$ at 5.25 ms"),
        ("(b) Rim stratification", "D_II_end", r"$D_{\mathrm{II,mass}}$ at 5.25 ms"),
        ("(c) Front response", "eta_f_front_05", r"Front prefactor $\eta_{f,05}$"),
    )
    for ax, (title, column, ylab) in zip(axes, labels, strict=True):
        ax.plot(path_a.Pe_perp, path_a[column], "--", color=BLUE, marker="o",
                mfc="white", lw=1.6, ms=5, label=r"A  Increase $D_b$ at fixed $h_i$")
        ax.plot(path_b.Pe_perp, path_b[column], "-", color=ORANGE, marker="s",
                lw=1.6, ms=4.5, label=r"B  Reduce $h_i$ at fixed $D_b$")
        ax.set(xscale="log", xlim=(45000, 800), xlabel=r"Initial $Pe_\perp$", ylabel=ylab)
        ax.xaxis.set_major_locator(FixedLocator(path_b.Pe_perp))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:,.0f}"))
        ax.tick_params(axis="x", which="minor", bottom=False)
        if column.startswith("D_"):
            ax.set_yscale("log")
        ax.set_title(title, **PANEL_STYLE)
        ax.grid(axis="y", color="#dedede", lw=0.55, which="major")
    axes[2].set_ylim(0.74, 1.43)
    for _, row in path_b.iterrows():
        dx, dy, ha = {25: (0, -13, "center"), 10: (6, 7, "left"), 5: (-6, 7, "right")}[row.h_i_um]
        axes[2].annotate(rf"{row.h_i_um:g} $\mu$m", (row.Pe_perp, row.eta_f_front_05),
                         xytext=(dx, dy), textcoords="offset points", ha=ha,
                         color="#983E0B", fontsize=8)
    handles, leg = axes[0].get_legend_handles_labels()
    fig.legend(handles, leg, loc="outside lower center", ncol=2, frameon=False, fontsize=8.8)
    fig.suptitle(r"$2\times \mathrm{S}_{14}\mathrm{S}$ numerical comparison"
                 "  |  Bare bulk and dynamic shear", fontsize=10)
    return fig


def profile_diagnostic(jfm):
    path = jfm / "simulations/verification/shear_full_profile_replay_165states.csv"
    if not path.exists():
        path = jfm / "data/verification/shear_full_profile_replay_165states.csv"
    d = pd.read_csv(path)
    assert len(d) == 165 and d.T1_range.sum() == 76 and d.joint_range.sum() == 32
    target, = d[d.signed_false_pass].itertuples()
    saved = Path(__file__).resolve().parents[2] / "data/verification/rim_false_pass_profile.csv"
    if saved.exists():
        recorded = pd.read_csv(saved)
        layers = recorded[recorded.location == "layer_centre"]
        s, c = layers.s.to_numpy(), layers.c.to_numpy()
        cs = float(recorded.loc[recorded.location == "interface", "c"].iloc[0])
    else:
        replay = jfm / "reproduction_runs/shear_profile_replay_20261130/omega"
        with h5py.File(replay / f"{target.case_id}.h5", "r") as file:
            times, radii = file["t"][:], file["r_centers"][:]
            i = int(np.argmin(abs(times - target.t_tilde)))
            j = int(np.argmin(abs(radii - target.r)))
            np.testing.assert_allclose([times[i], radii[j]], [target.t_tilde, target.r], rtol=0, atol=1e-10)
            s = file["s_centers"][:]
            c = file["c_profiles"][i, j, :]
            cs = float(file["cs_hist"][j, i])
    np.testing.assert_allclose(np.ptp(np.r_[c, cs]) / target.cb, target.delta_range)
    np.testing.assert_allclose((c[0] - cs) / target.cb, target.delta_signed)
    false_x, false_y = abs(target.delta_signed), target.delta_range

    fig, (ax, profile) = plt.subplots(1, 2, figsize=(8.9, 4.15), layout="constrained",
                                     gridspec_kw={"width_ratios": (1.15, 1)})
    ax.fill_between([0.0, 0.05], 0.05, 45, color="#f8ebdf", lw=0)
    ax.plot([0, 45], [0, 45], ":", lw=0.85, color=GREY, zorder=1)
    for zone, label, color, marker in (
        ("Core_0p25rf", "Core", BLUE, "o"), ("Mid_0p55rf", "Mid-sheet", GREEN, "^"),
        ("Rim_1p00rf", "Rim", ORANGE, "s"),
    ):
        z = d[d.zone == zone]
        ax.scatter(z.delta_signed.abs(), z.delta_range, s=18, marker=marker,
                   color=color, alpha=0.72, lw=0, label=label, zorder=2)
    ax.scatter(false_x, false_y, s=66, facecolors="none", edgecolors=DARK, lw=1.15, zorder=4)
    ax.axvline(0.05, color=GREY, ls="--", lw=0.7, zorder=1)
    ax.axhline(0.05, color=GREY, ls="--", lw=0.7, zorder=1)
    ax.annotate("False pass", (false_x, false_y), xytext=(0.18, 0.49),
                textcoords="axes fraction", fontsize=8.3,
                arrowprops=dict(arrowstyle="->", lw=0.75, color=DARK))
    ax.set_xscale("symlog", linthresh=0.01)
    ax.set_yscale("symlog", linthresh=0.01)
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_locator(FixedLocator([0, .01, .05, .2, 1, 5, 30]))
        axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set(xlim=(-0.001, 42), ylim=(-0.001, 42),
           xlabel=r"Mid-to-surface contrast $|\delta|$",
           ylabel=r"Full-profile range $\delta_{\mathrm{range}}$")
    ax.set_title("(a) Uniformity screens across 165 states", **PANEL_STYLE)
    ax.legend(loc="lower right", fontsize=8.4, frameon=True, facecolor="white",
              framealpha=1.0, edgecolor="#dddddd")

    norm = c / target.cb
    wall = cs / target.cb
    profile.plot(s, norm, color=ORANGE, lw=1.6, marker="o", ms=3.2, label="Layer centres")
    profile.plot([s[-1], 0.5], [norm[-1], wall], color=ORANGE, ls=":", lw=1.2)
    profile.scatter([0.5], [wall], s=41, marker="s", facecolor="white", edgecolor=ORANGE,
                    lw=1.2, zorder=6, label="Interface")
    profile.axhline(1, ls="--", lw=0.85, color=GREY, label="Film mean")
    profile.set_title(r"(b) Rim profile at $\tilde{t}=38$", **PANEL_STYLE)
    profile.set(xlim=(0, 0.515), ylim=(0.75, 1.29),
                xlabel="Stretched cross-film coordinate $s$",
                ylabel=r"Normalised concentration $c/\bar{c}$")
    profile.set_xticks([0, .1, .2, .3, .4, .5])
    detail = "\n".join((rf"$|\delta|={false_x:.4f}$",
                       rf"$\delta_{{\mathrm{{range}}}}={false_y:.3f}$"))
    profile.text(0.97, 0.92, detail, transform=profile.transAxes, ha="right", va="top", fontsize=9.3,
                 bbox=dict(facecolor="white", alpha=1, edgecolor="none", pad=2))
    profile.legend(loc="upper left", fontsize=8.3, frameon=False)
    profile.grid(axis="y", color="#dedede", lw=0.55)
    return fig


def save(fig, output, name):
    fig.savefig(output / f"{name}.pdf", metadata={"Title": name.replace("_", " ")})
    fig.savefig(output / f"{name}.svg", metadata={"Date": None})
    fig.savefig(output / f"{name}.png", dpi=210)
    plt.close(fig)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--project-root", type=Path, default=Path("D:/paper_research"))
    parser.add_argument("--profile-only", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    jfm = args.project_root / "jfm_revision"
    local = Path(__file__).resolve().parents[2]
    if (local / "data/verification/shear_full_profile_replay_165states.csv").exists():
        jfm = local
    data = jfm / "data/derived"
    dataset = args.project_root / "data/raw/PRL_2026_dataset_final.zip"
    with plt.style.context(["science", "no-latex"]), plt.rc_context({
        "font.family": "serif", "font.serif": ["DejaVu Serif"], "mathtext.fontset": "stix",
        "font.size": 9, "axes.labelsize": 9.5, "pdf.fonttype": 42,
        "svg.fonttype": "path", "svg.hashsalt": "jfm-experiment-simulation", "savefig.bbox": None,
    }):
        if not args.profile_only:
            save(front_comparison(dataset, data), args.output, "01_Experimental_and_Simulated_Fronts")
            save(thickness_paths(data), args.output, "02_Diffusivity_and_Physical_Thinning")
        save(profile_diagnostic(jfm), args.output, "03_Full_Profile_Uniformity")


if __name__ == "__main__":
    main()


