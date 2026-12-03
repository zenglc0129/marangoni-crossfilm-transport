"""All 630 measured front trajectories from Eshima et al., in physical units.

Numerical values are read directly from the authors' annotated chord files and
calibration metadata. Frame zero is the coalescence frame of the same video.
"""
import csv
import io
import os
from pathlib import Path
from zipfile import ZipFile

import matplotlib.pyplot as plt
import numpy as np

from style import ROOT, configure, save

DATA = Path(os.environ.get("JFM_EXPERIMENT_ZIP",
            ROOT / "data/raw/PRL_2026_dataset_final.zip"))
FRAME_RATE = 22_000


def read_condition(archive, prefix, surfactant, calibration):
    curves = []
    for video in range(1, 31):
        name = f"{prefix}/{surfactant}/vid{video}_annotated.txt"
        with archive.open(name) as stream:
            start_frame = float(stream.readline().decode("utf-8").split(":")[1].split(",")[0])
            frame, chord = np.loadtxt(stream, delimiter=",", skiprows=1, usecols=(0,1), ndmin=2).T
        time = (frame - start_frame) * 1000 / FRAME_RATE
        radius = chord / (2 * calibration)
        if not (np.isfinite(time).all() and np.isfinite(radius).all() and (radius > 0).all()):
            raise ValueError(f"Invalid observation in {name}")
        curves.append((time, radius))
    return curves


def experimental_plate():
    fig, axes = plt.subplots(3, 7, figsize=(7.6, 3.92), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.086, right=0.958, bottom=0.13, top=0.903, wspace=0.17, hspace=0.25)
    counts = []
    with ZipFile(DATA) as archive:
        for i, tier in enumerate(("Half", "Base", "Double")):
            prefix = f"PRL_2026_dataset_final/Data/Experiment_data/{tier}_conc"
            with archive.open(f"{prefix}/metadata_{tier.lower()}_conc.csv") as meta:
                records = {r["Surfactant"]: r for r in csv.DictReader(io.TextIOWrapper(meta, "utf-8-sig"))}
            for j, chain in enumerate(range(8, 15)):
                key = f"S{chain}S"
                meta = records[key]
                ax = axes[i,j]
                if i == 0:
                    ax.set_title(rf"$\mathrm{{S}}_{{{chain}}}\mathrm{{S}}$", fontsize=10.5, pad=6)
                curves = read_condition(archive, prefix, key, float(meta["px_per_mm"]))
                counts.append((len(curves), sum(len(t) for t, r in curves)))
                for video, (time, radius) in enumerate(curves, 1):
                    (line,) = ax.plot(time, radius, color="#226389", lw=0.54, alpha=0.48,
                                      marker="o" if len(time) == 1 else None, ms=2)
                    line.set_gid(f"trace-{tier}-{key}-video-{video}")
                ax.text(0.04, 0.96, f"{float(meta['Concentration_mM']):g} mM",
                        transform=ax.transAxes, ha="left", va="top", fontsize=7.5)
                ax.set(xlim=(0,7.6), ylim=(0,2.3), xticks=[0,3,6], yticks=[0,1,2])
                ax.tick_params(which="major", length=2.3, labelsize=7.6, pad=2)
                ax.spines["left"].set_linewidth(0.6)
                ax.spines["bottom"].set_linewidth(0.6)
            axes[i,-1].text(1.08, 0.5, tier, transform=axes[i,-1].transAxes, rotation=90,
                            ha="left", va="center", fontsize=9.3)
    if (len(counts),sum(n for n, _ in counts),sum(n for _, n in counts)) != (21,630,12690):
        raise ValueError("The archive differs from the 630-video reference data set.")
    fig.supxlabel(r"Time since coalescence, $t$ (ms)", fontsize=10, y=0.025)
    fig.supylabel(r"Front radius, $r_f$ (mm)", fontsize=10, x=0.014)
    return fig


if __name__ == "__main__":
    configure()
    fig = experimental_plate()
    save(fig, "Experimental_Fronts_630")
    plt.close(fig)
