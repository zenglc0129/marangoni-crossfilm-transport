"""Render published Figures 1–11, S1–S6 and the graphical abstract."""
from pathlib import Path
import os
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
PLOT = ROOT / "scripts/figures"
sys.path.insert(0, str(PLOT))


def main():
    from style import OUTPUT, configure, save
    from svg_to_drawio import convert
    from plot_schematics import geometry
    import matplotlib.pyplot as plt

    env = dict(os.environ, MPLBACKEND="Agg", PYTHONDONTWRITEBYTECODE="1")
    from mainline_panels import DATA as source_values, extract
    source_values.parent.mkdir(parents=True, exist_ok=True)
    extract(ROOT)
    subprocess.run([sys.executable, str(PLOT / "sheet_roadmap.py"), "--source", str(source_values),
                    "--out", str(OUTPUT)], env=env, check=True)
    diagrams = OUTPUT / "drawio"
    configure()
    fig = geometry()
    save(fig, "Fig2")
    plt.close(fig)
    for name in ("plot_main.py", "plot_supplement.py"):
        subprocess.run([sys.executable, str(PLOT / name)], env=env, check=True)
    for name in [f"Fig{i}" for i in range(2,12)] + [f"FigS{i}" for i in range(1,7)]:
        convert(OUTPUT / "SVG" / f"{name}.svg", diagrams / f"{name}.drawio")
    subprocess.run([sys.executable, str(PLOT / "graphical_abstract.py"),
                    "--out", str(OUTPUT / "Graphical_Abstract.jpg")], env=env, check=True)
    print(f"Completed 17 figures and the graphical abstract in {OUTPUT}.")


if __name__ == "__main__":
    main()

