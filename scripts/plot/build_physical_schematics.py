"""Qualitative physical schematics for the Marangoni liquid-sheet manuscript."""
from argparse import ArgumentParser
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, FancyArrowPatch, Rectangle
import numpy as np
import scienceplots  # noqa: F401

BLUE, GREEN, ORANGE = "#0072B2", "#009E73", "#D55E00"
INK, GREY = "#17262C", "#62767E"
WATER, CORE, RIM = "#DCEEF6", "#A2DCCD", "#F5CDB0"


def arrow(ax, a, b, color=INK, scale=12, width=1.3, double=False):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="<->" if double else "-|>",
                                mutation_scale=scale, lw=width, color=color,
                                shrinkA=0, shrinkB=0, zorder=6))


def label(ax, x, y, text, *, align="center", size=10, color=INK, bold=False):
    return ax.text(x, y, text, ha=align, va="center", color=color,
                   fontsize=size, weight="bold" if bold else "normal")


def canvas(height, width=9.2):
    fig = plt.figure(figsize=(width, height), facecolor="white")
    ax = fig.add_axes((0, 0, 1, 1), xlim=(0, width), ylim=(0, height))
    ax.set_axis_off()
    return fig, ax


def interface(ax, x, mid, half, colour=WATER):
    ax.fill_between(x, mid - half, mid + half, color=colour, lw=0)
    for sign in (-1, 1):
        ax.plot(x, mid + sign * half, color=BLUE, lw=1.6)


def spreading():
    fig, ax = canvas(3.55)
    label(ax, .37, 3.19, "(a) Surfactant deposition", align="left", bold=True, size=12)
    label(ax, 3.64, 3.19, "(b) Marangoni spreading", align="left", bold=True, size=12)
    x = np.linspace(.40, 2.77, 100)
    interface(ax, x, 1.41, np.full_like(x, .15))
    ax.add_patch(Ellipse((1.59, 2.40), .46, .40, facecolor=RIM, edgecolor=ORANGE, lw=1.4))
    label(ax, 1.59, 2.79, "Surfactant solution", size=9.5)
    arrow(ax, (1.59, 2.13), (1.59, 1.72), ORANGE)
    label(ax, 1.59, .92, "Free liquid sheet")
    arrow(ax, (2.98, 1.41), (3.44, 1.41), GREY)
    label(ax, 3.21, 1.64, "Time", size=8.5, color=GREY)
    x = np.linspace(3.70, 8.84, 480)
    r = np.abs(x - 6.27)
    h = .10 + .12 / (1 + np.exp(-(r - 1.82) * 9)) + .34 * np.exp(-((r - 1.92) / .25)**2)
    mid = 1.41
    ax.fill_between(x, mid-h, mid+h, color=WATER, lw=0)
    ax.fill_between(x, mid-h, mid+h, where=r<=1.44, interpolate=True, color=CORE, lw=0)
    ax.fill_between(x, mid-h, mid+h, where=(r>=1.68)&(r<=2.19), interpolate=True, color=RIM, lw=0)
    for sign in (-1, 1):
        ax.plot(x, mid+sign*h, color=BLUE, lw=1.6)
    ax.plot([3.7, 8.84], [mid, mid], ls=":", color=GREY, lw=0.8)
    for sign in (-1, 1):
        arrow(ax, (6.27+sign*.37, 2.17), (6.27+sign*1.70, 2.17), GREEN)
    label(ax, 3.64, 2.91, "Symmetric sheet model", align="left", size=8.7, color=GREY)
    label(ax, 6.27, 2.59, "Outward Marangoni stress", color="#006A50")
    label(ax, 6.27, .77, "Thinning core", color="#006A50")
    ax.plot([6.27, 6.27], [.94, 1.29], lw=0.9, color=GREEN)
    label(ax, 8.30, .47, "Thickened rim", color="#963D00")
    ax.plot([8.30, 8.20], [.61, .84], lw=0.9, color=ORANGE)
    return fig


def mixing():
    fig, ax = canvas(4.0)
    label(ax, .48, 3.63, "(a) Thick parcel", align="left", bold=True, size=12)
    label(ax, 4.99, 3.63, "(b) Thinned parcel", align="left", bold=True, size=12)
    mid = 2.10
    for left, right, half in ((.72, 3.48, .76), (5.17, 7.93, .29)):
        x = np.linspace(left, right, 100)
        interface(ax, x, mid, np.full_like(x, half), CORE if half < .5 else WATER)
        if half > .5:
            for sign in (-1, 1):
                y = mid + sign*half
                ax.add_patch(Rectangle((left, min(y, y-sign*.15)), right-left, .15,
                                       facecolor="#F5CDB0", edgecolor="none"))
                ax.plot(x, np.full_like(x, y), color=BLUE, lw=1.6)
        ax.plot([left, right], [mid, mid], color=GREY, lw=.8, ls=":")
        for x0 in np.linspace(left+.42, right-.42, 4):
            for sign in (-1, 1):
                ax.plot(x0, mid+sign*half, "o", ms=4.8, color=ORANGE, zorder=7)
                arrow(ax, (x0, mid+sign*half*.49), (x0, mid+sign*(half-.06)),
                      ORANGE, scale=9, width=1)
        arrow(ax, (right+.17, mid-half), (right+.17, mid+half),
              GREY, double=True, scale=8, width=.9)
        label(ax, right+.29, mid, r"$h_p$", align="left", color=GREY)
    label(ax, 2.10, 3.13, "Adsorbing interfaces", color="#963D00")
    label(ax, 2.10, .98, "Near-interface depletion", color="#963D00")
    label(ax, 2.10, .62, r"Longer diffusion time $\sim h_p^2/D_b$", size=9.6)
    label(ax, 6.55, 2.88, "Adsorption continues", color="#963D00")
    label(ax, 6.55, 1.30, "Nearly uniform cross-film concentration", color="#006A50")
    label(ax, 6.55, .90, r"Shorter diffusion time $\sim h_p^2/D_b$", size=9.6)
    arrow(ax, (4.05, mid), (4.80, mid), GREEN)
    label(ax, 4.42, mid+.25, "Thinning", size=8.7, color="#006A50")
    return fig


def velocities():
    fig, ax = canvas(3.9)
    label(ax, .48, 3.56, "(a) Plug flow", align="left", bold=True, size=12)
    label(ax, 4.92, 3.56, "(b) Symmetric Marangoni shear", align="left", bold=True, size=12)
    center, half = 1.92, .93
    for x0, right, shear, colour in ((.90, 4.15, False, BLUE), (5.32, 8.61, True, GREEN)):
        s = np.linspace(-.5, .5, 160)
        y = center + 2*half*s
        ref = x0 + 1.32
        end = ref + (5.1*(s**2 - 1/12) if shear else np.zeros_like(s))
        ax.add_patch(Rectangle((x0, center-half), right-x0, 2*half, color=WATER, lw=0))
        for yi in (center-half, center+half):
            ax.plot([x0, right], [yi, yi], color=BLUE, lw=1.6)
        ax.plot([x0, right], [center, center], ":", color=GREY, lw=.8)
        if shear:
            ax.plot([ref, ref], [center-half, center+half], "--", color=GREY, lw=.9)
        ax.plot(end, y, color=colour, lw=1.6)
        for si in np.linspace(-.40, .40, 7):
            yi = center + 2*half*si
            ei = ref + (5.1*(si**2-1/12) if shear else 0)
            arrow(ax, (x0+.09, yi), (ei, yi), colour, scale=8, width=1)
        arrow(ax, (x0-.15, center-.03), (x0-.15, center+.73), GREY, scale=9, width=.85)
        label(ax, x0-.23, center+.77, r"$s$", align="right", size=9.5, color=GREY)
        label(ax, x0-.03, center+.02, r"$0$", align="right", size=8, color=GREY)
        if shear:
            for sign in (-1, 1):
                arrow(ax, (right-.89, center+sign*(half+.12)),
                      (right-.12, center+sign*(half+.12)), ORANGE, scale=9)
            label(ax, 8.25, 3.18, "Surface stress", size=8.5, color="#963D00")
            ax.annotate(r"Mean $\bar u$", xy=(ref, center-half), xytext=(ref-.16, .69),
                        ha="center", fontsize=8.8, color=GREY,
                        arrowprops=dict(arrowstyle="-", lw=.65, color=GREY))
    label(ax, 2.53, .49, r"$u(s)=\bar u$ at every depth", color=BLUE)
    label(ax, 6.97, .39, r"$u(s)=\bar u+U_2(s^2-1/12)$, illustrated for $U_2>0$", color="#006A50")
    return fig


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with plt.style.context(["science", "no-latex"]), plt.rc_context({
        "font.family": "serif", "font.serif": ["DejaVu Serif"], "mathtext.fontset": "stix",
        "pdf.fonttype": 42, "svg.fonttype": "path", "svg.hashsalt": "jfm-physical-schematics",
        "savefig.bbox": None,
    }):
        for name, draw in [
            ("01_Marangoni_Spreading", spreading), ("02_Thinning_and_Mixing", mixing),
            ("03_Plug_Flow_and_Shear", velocities),
        ]:
            fig = draw()
            for ext in ("pdf", "svg", "png"):
                fig.savefig(args.output / f"{name}.{ext}", dpi=180)
            plt.close(fig)


if __name__ == "__main__":
    main()

