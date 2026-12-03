"""Shared style and reproducible export settings for the liquid-sheet figures."""
from base64 import b64encode
from functools import lru_cache
from io import BytesIO
import os
from pathlib import Path
import re
import xml.etree.ElementTree as ET

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import findfont, FontProperties
from fontTools.ttLib import TTFont

ROOT = Path(__file__).resolve().parents[2]
ARCHIVE = ROOT
OUTPUT = ROOT / "_reproduced_outputs" / "figures"
SERIF = "Times New Roman"
try:
    findfont(FontProperties(family=SERIF), fallback_to_default=False)
except ValueError:
    SERIF = "STIXGeneral"


def configure():
    plt.rcParams.update({
        "font.family": "serif", "font.serif": [SERIF, "STIXGeneral", "DejaVu Serif"],
        "font.size": 9, "mathtext.fontset": "stix", "text.usetex": False,
        "axes.labelsize": 10, "axes.titlesize": 10, "axes.linewidth": 0.75,
        "axes.labelcolor": "#191919", "text.color": "#191919",
        "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "legend.fontsize": 8,
        "xtick.direction": "in", "ytick.direction": "in",
        "xtick.major.width": 0.7, "ytick.major.width": 0.7,
        "xtick.minor.width": 0.55, "ytick.minor.width": 0.55,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False,
        "lines.linewidth": 1.35, "lines.markersize": 4.5, "legend.frameon": False,
        "savefig.facecolor": "white", "figure.facecolor": "white",
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
        "svg.hashsalt": "liquid-sheet-jfm", "svg.image_inline": True,
    })


@lru_cache
def math_font_face(family, italic, bold):
    """Losslessly wrap each original Matplotlib STIX face as a web font."""
    prop = FontProperties(family=family, style="italic" if italic else "normal",
                          weight="bold" if bold else "normal")
    fontfile = findfont(prop, fallback_to_default=False)
    buffer = BytesIO()
    with TTFont(fontfile, recalcTimestamp=False) as font:
        font.flavor = "woff"
        font.save(buffer)
    encoded = b64encode(buffer.getvalue()).decode("ascii")
    return (f"@font-face{{font-family:'{family}';font-style:{prop.get_style()};"
            f"font-weight:{prop.get_weight()};src:url(data:font/woff;base64,{encoded}) format('woff')}}")


def embed_math_fonts(svg_file):
    """Preserve math glyphs on computers which do not have STIX installed."""
    xml = svg_file.read_text(encoding="utf-8")
    if 'id="embedded-math-fonts"' in xml:
        return
    faces = set()
    for elem in ET.fromstring(xml).iter():
        css = elem.get("style", "")
        match = re.search(r"font-family:\s*'(STIX[^']+)'", css)
        if match:
            faces.add((match[1], "font-style: italic" in css, "font-weight: bold" in css))
    if faces:
        license_file = Path(matplotlib.get_data_path()) / "fonts/ttf/LICENSE_STIX"
        license_note = license_file.read_text(encoding="utf-8")
        rules = "\n".join(math_font_face(*face) for face in sorted(faces))
        tag = ('<style id="embedded-math-fonts" type="text/css"><![CDATA[\n/*\n' +
               license_note + '\n*/\n' + rules + '\n]]></style>')
        svg_file.write_text(xml.replace("<defs>", "<defs>\n" + tag, 1), encoding="utf-8")


def save(fig, name):
    """Export each format from the same figure and use the same physical crop."""
    with plt.rc_context({"svg.fonttype": "none", "pdf.fonttype": 42,
                         "svg.hashsalt": "liquid-sheet-jfm", "svg.image_inline": True}):
        fig.canvas.draw()
        bbox = fig.get_tightbbox(fig.canvas.get_renderer()).padded(0.065)
        # Freeze a constrained layout before drawing through three different backends.
        if fig.get_layout_engine() is not None:
            fig.set_layout_engine("none")
        for fmt in ("svg", "pdf", "png"):
            out_dir = OUTPUT / fmt.upper()
            out_dir.mkdir(exist_ok=True, parents=True)
            metadata = {"Date": None} if fmt == "svg" else (
                {"Creator": "Matplotlib", "CreationDate": None} if fmt == "pdf" else {})
            fig.savefig(out_dir / f"{name}.{fmt}", format=fmt, dpi=600,
                        bbox_inches=bbox, facecolor="white", metadata=metadata)
            if fmt == "svg":
                embed_math_fonts(out_dir / f"{name}.svg")
    return fig
