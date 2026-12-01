"""Render a publication-style roadmap for the JFM liquid-sheet manuscript."""

from argparse import ArgumentParser
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle
import numpy as np
import scienceplots  # noqa: F401  # Registers the SciencePlots styles.


BLUE = "#0072B2"
GREEN = "#009E73"
ORANGE = "#D55E00"
INK = "#111111"
SECONDARY = "#454545"
LINE = "#9CABB0"
FRAME = "#CCD6D9"
PAPER = "#F5F8F9"
CARD_FILLS = ("#F4F9FC", "#F3F9F7", "#FCF7F2")


def label(ax, x, y, text, *, size=10, bold=False, colour=INK):
    return ax.text(
        x, y, text, va="top", ha="left", fontsize=size,
        weight="bold" if bold else "normal", color=colour, linespacing=1.28,
    )


def rule(ax, x0, y0, x1, y1, colour=LINE, width=0.9):
    ax.plot([x0, x1], [y0, y1], color=colour, lw=width, solid_capstyle="butt")


def arrow(ax, x, top, bottom):
    ax.add_patch(FancyArrowPatch(
        (x, top), (x, bottom), arrowstyle="-|>", mutation_scale=9,
        lw=0.9, color=LINE, shrinkA=0, shrinkB=0,
    ))


def sheet_schematic(ax):
    """Show the sheet cross-section schematically at the start of the workflow."""
    x = np.linspace(8.86, 11.25, 240)
    s = (x - x[0]) / (x[-1] - x[0])
    h = 0.045 + 0.06 * s + 0.19 * np.exp(-((s - 0.78) / 0.15) ** 2)
    mid = 6.49
    ax.fill_between(x, mid - h, mid + h, color="#DCEEF6", linewidth=0)
    ax.fill_between(x, mid - h, mid + h, where=s <= 0.60, interpolate=True,
                    color="#9DD9C7", linewidth=0)
    ax.fill_between(x, mid - h, mid + h, where=(0.66 <= s) & (s <= 0.90),
                    interpolate=True, color="#F3C299", linewidth=0)
    ax.plot(x, mid + h, color=BLUE, lw=1.2)
    ax.plot(x, mid - h, color=BLUE, lw=1.2)
    ax.plot(x, np.full_like(x, mid), color="#6A7F87", ls=(0, (3, 3)), lw=0.6)


def render(output: Path):
    output.mkdir(parents=True, exist_ok=True)
    with plt.style.context(["science", "no-latex"]), plt.rc_context({
        "font.family": "serif",
        "font.serif": ["DejaVu Serif"],
        "mathtext.fontset": "stix",
        "pdf.fonttype": 42,
        "svg.fonttype": "path",
        "svg.hashsalt": "jfm-technical-roadmap",
        "savefig.bbox": None,
    }):
        fig = plt.figure(figsize=(12, 8), facecolor="white")
        ax = fig.add_axes((0, 0, 1, 1), xlim=(0, 12), ylim=(0, 8))
        ax.set_axis_off()

        left, right = 0.47, 11.53
        label(ax, left, 7.63, "Research workflow", size=24, bold=True)
        label(ax, left, 7.22, "Thinning-induced recovery of cross-film transport", size=13, colour=SECONDARY)
        rule(ax, left, 6.95, right, 6.95, BLUE, 1.2)

        ax.add_patch(Rectangle((left, 5.98), right - left, 0.83,
                               facecolor=PAPER, edgecolor=FRAME, lw=0.7))
        label(ax, 0.68, 6.67, "Physical problem", size=12.1, bold=True)
        label(ax, 0.68, 6.34,
              r"Inertial Marangoni spreading in a soluble-surfactant sheet at high $Pe_\perp$",
              size=10.5)
        sheet_schematic(ax)

        col_x = (left, 4.24, 8.01)
        width = 3.52
        centers = tuple(x + width / 2 for x in col_x)
        rule(ax, 6, 5.98, 6, 5.73)
        rule(ax, centers[0], 5.73, centers[2], 5.73)
        for center in centers:
            arrow(ax, center, 5.73, 5.48)

        branches = (
            ("Parcel transport theory", BLUE, (
                ("Governing transport", "Stretched coordinate and nonlinear adsorption",
                 r"$\tau_\perp=\int_0^t [Pe_\perp h_p^2(t^\prime)]^{-1}\,\mathrm{d}t^\prime$"),
                ("Fourier–Duhamel solution", "Decay of initial gradients and sustained\ninterfacial forcing"),
                ("Frumkin capacity scaling",
                 r"$\delta/\Phi_{\mathrm{eq}}\sim\beta/[8(2\beta+1)\tau_\perp]$"),
            )),
            ("Coupled simulations", GREEN, (
                ("Conservative finite-volume solver", "Two-dimensional spreading with plug flow\nand dynamic shear"),
                ("Numerical verification", "Independent Chebyshev benchmarks,\ngrid refinement and conservation"),
                ("Shear and closure tests", "Full-profile replay of 11 matched pairs\nFour-layer closure tested on four holdouts"),
            )),
            ("Experimental comparison", ORANGE, (
                ("Published spreading data", "630 trajectories across 21 conditions\nwith video-level resampling"),
                ("Front-to-front comparison", "Measured trajectories and simulated\n5% surface-pressure fronts"),
                ("Simulation comparisons", "Initial partitioning at fixed inventory,\nmolecular diffusivity and film thickness"),
            )),
        )
        for x, face, (title, accent, sections) in zip(col_x, CARD_FILLS, branches, strict=True):
            ax.add_patch(Rectangle((x, 2.89), width, 2.57,
                                   facecolor=face, edgecolor=FRAME, lw=0.7))
            rule(ax, x, 5.46, x + width, 5.46, accent, 2.0)
            label(ax, x + 0.18, 5.27, title, size=12.6, bold=True)
            for y, (heading, *details) in zip((4.89, 4.25, 3.60), sections, strict=True):
                label(ax, x + 0.18, y, heading, size=10.0, bold=True)
                label(ax, x + 0.18, y - 0.22, "\n".join(details), size=9.5, colour=SECONDARY)

        for center in centers:
            rule(ax, center, 2.89, center, 2.62)
        rule(ax, centers[0], 2.62, centers[2], 2.62)
        arrow(ax, 6, 2.62, 2.32)

        ax.add_patch(Rectangle((left, 0.50), right - left, 1.80,
                               facecolor="white", edgecolor=FRAME, lw=0.8))
        label(ax, 0.68, 2.14, "Recovery and model validity", size=12.2, bold=True)
        rule(ax, 0.68, 1.87, 11.32, 1.87, FRAME, 0.7)
        for x in (4.11, 7.88):
            rule(ax, x, 0.69, x, 1.70, FRAME, 0.7)

        results = (
            ("Geometry-dependent recovery", "#005D8E", (
                r"Axisymmetric: $t_{\mathrm{rec}}\propto Pe_\perp^{1/3}$",
                r"Planar: $t_{\mathrm{rec}}\propto Pe_\perp^{3/7}$",
            )),
            ("Core–rim partition", "#006A50", (
                "A homogenised core coexists with",
                "a persistently stratified outer rim.",
            )),
            ("Depth-averaged validity", "#983E0B", (
                "Full-profile uniformity, near-plug flow",
                "and trajectory agreement coincide",
                "in 32 of 165 sampled states.",
            )),
        )
        for x, (title, accent, details) in zip(col_x, results, strict=True):
            label(ax, x + 0.21, 1.65, title, size=11.1, bold=True, colour=accent)
            label(ax, x + 0.21, 1.34, "\n".join(details), size=9.8)

        stem = output / "Technical_Roadmap"
        fig.savefig(stem.with_suffix(".pdf"), metadata={"Title": "JFM research workflow"})
        fig.savefig(stem.with_suffix(".svg"), metadata={"Title": "JFM research workflow", "Date": None})
        fig.savefig(stem.with_suffix(".png"), dpi=180)
        plt.close(fig)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Directory for the PDF, SVG and PNG files.")
    render(parser.parse_args().output)


