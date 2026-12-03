"""Rebuild the single-scene graphical abstract from the B03 finite-volume field.

Run python scripts/figures/graphical_abstract.py from the repository root.
The CSV encodes the axisymmetric B03 sheet at dimensionless time 50. r is
normalised by the gradient-front radius, h by initial thickness. The two
marked radii and their interfacial-to-depth-mean bulk concentrations are the
locations from manuscript Figure 1b. Colour is shown through the gradient
front; grey shows the continuation of the simulated sheet outside it. Reflect
+/-h/2 about the midplane to draw the cut face. The perspective and vertical
magnification are schematic. Each exported draw.io object is editable.
"""
import argparse
from pathlib import Path
import csv
import math
import xml.etree.ElementTree as ET
from urllib.parse import quote
import zlib
import base64

import h5py
import numpy as np
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import to_hex, to_rgb
from matplotlib.patches import Polygon, Circle
from PIL import Image


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
OUT = ROOT / "_reproduced_outputs"
FIELD = DATA / "hdf5_key_benchmarks/figure_references/B03_Pe3e4_Nr2048_Nz20_dt025_PeBinf.h5"
W, H = 600, 500
INK, CORE, FRONT = "#173440", "#11766D", "#983D22"


def blend(a, b, fraction):
    a, b = np.array(to_rgb(a)), np.array(to_rgb(b))
    return to_hex((1 - fraction) * a + fraction * b)


def extract_section():
    """Sample the archived radial mesh at the locations used for the cutaway."""
    with (DATA / "figure1_surface_section.csv").open(encoding="utf-8") as stream:
        design = list(csv.DictReader(stream))
    with h5py.File(FIELD) as field:
        k, = np.flatnonzero(field["t"][:] == 50)
        radii = field["r_centers"][:] / field["r_f_grad_sigma"][k]
        heights = field["h_hist"][:, k]
        cs, mean = field["cs_hist"][:, k], field["cbar_hist"][:, k]
    records = []
    for row in design:
        r = float(row["r_over_rf"])
        i = int(np.argmin(np.abs(radii - r)))
        if r != 0:
            np.testing.assert_allclose(radii[i], r, rtol=0, atol=1e-13)
        # The symmetry axis uses the first finite-volume cell.
        records.append(dict(r_over_rf=format(radii[i] if r else 0, ".15g"),
                            h_over_hi=format(heights[i], ".15g"),
                            cs_over_cbar=format(cs[i] / mean[i], ".15g"), site=row["site"]))
    return records


def graph(entries):
    radius, height, surface = (np.array([float(row[k]) for row in entries])
                               for k in ("r_over_rf", "h_over_hi", "cs_over_cbar"))
    sites = {row["site"]: i for i, row in enumerate(entries) if row["site"]}
    front = radius[sites["front"]]
    for key, target in (("core", .998479207279), ("front", .406094112049)):
        assert abs(surface[sites[key]] - target) < 1e-10
    x_origin, y_origin = 300, 304
    angle = np.linspace(0, math.pi, 97)
    objects = []

    def project(r, theta, side=1):
        h = np.interp(r, radius, height)
        return np.array((x_origin + 168*r*np.cos(theta),
                         y_origin - 71*r*np.sin(theta) - side*31*h))

    def poly(name, xy, fill, stroke=None, width=.1):
        objects.append(("shape", name, np.asarray(xy), fill, stroke or fill, width))

    def line(name, xy, colour, width):
        objects.append(("line", name, np.asarray(xy), colour, width))

    def label(name, xy, value, size, colour, weight="normal"):
        objects.append(("text", name, np.array(xy), value, size, colour, weight))

    def node(name, xy, colour):
        objects.append(("point", name, xy, colour))

    def tint(r):
        if r <= front:
            q = np.interp(r, radius, surface)
            fraction = np.clip((1.0 - q) / .59, 0, 1)
            return blend("#75BDC1", "#DC7941", fraction)
        return blend("#CADADD", "#DCE7E8", min((r-front)/.55,1))

    # The cut exposes the front half of the meridional plane. The remaining
    # free surface is a half-disc of revolution. Each arc uses simulation h.
    for i in range(len(radius)-1, 0, -1):
        inner, outer = radius[i-1], radius[i]
        p1 = np.array([project(outer,a) for a in angle])
        p2 = np.array([project(inner,a) for a in angle[::-1]])
        poly(f"Surface strip {i}",np.vstack((p1,p2)),tint((outer+inner)/2),width=.34)

    # A few meridians and concentric contours make the cross-section legible.
    # They are coordinate lines on the surface and do not denote streamlines.
    for r in (.60, 1.17, 1.39):
        line(f"Radial contour {r}",[project(r,a) for a in angle],
             "#559A9F" if r<front else "#A5BFC4", .85)
    for a in (.16,.33,.50,.67,.84):
        line(f"Meridian {a}",[project(r,a*math.pi) for r in radius],
             "#9BB9BD", .7)
    line("Outer surface contour",[project(radius[-1],a) for a in angle],"#7D9BA1",1.4)
    line("Gradient-defined front",[project(front,a) for a in angle],FRONT,2.25)

    # Mirror the actual h values to form the two sides of the cut face.
    for theta in (0, math.pi):
        points = np.array([project(r,theta) for r in radius])
        lower = np.array([project(r,theta,-1) for r in radius])
        poly(f"Meridional cut {theta}", np.vstack((points,lower[::-1])),
             "#B3C9CD", "#748F97", 1.3)
        for frac in (.25,.5,.75):
            line(f"Section contour {theta} {frac}", points*frac+lower*(1-frac),
                 "#93B0B6", .68)
        line(f"Upper interface of section {theta}", points, "#536F79", 1.35)

    # Labels are two direct samples of the same physical quantity.
    marker_core = project(radius[sites["core"]], .72*math.pi)
    marker_front = project(front, .27*math.pi)
    line("Core sample leader",[(110,135),(130,165),marker_core],CORE,1.8)
    line("Front sample leader",[(485,135),(475,173),marker_front],FRONT,1.8)
    node("Core sample", marker_core, CORE)
    node("Front sample", marker_front, FRONT)
    for name,x,colour in (("core",106,CORE),("front",493,FRONT)):
        label(name+" location",(x,60),name.capitalize(),25,INK)
        label(name+" measurement",(x,103),f"{surface[sites[name]]:.2f}",38,colour,"bold")
    label("Shared concentration ratio",(300,403),"Surface / depth-mean",33,INK)
    label("Quantity",(300,445),"concentration",33,INK)
    return objects


def write_graphics(objects, pdf_path, jpg_path):
    plt.rcParams.update({"font.family":"DejaVu Sans","pdf.fonttype":42,
                         "svg.fonttype":"none","svg.hashsalt":"jfm-cutaway"})
    fig = plt.figure(figsize=(6,5),facecolor="white")
    ax = fig.add_axes((0,0,1,1),xlim=(0,W),ylim=(H,0),aspect="equal")
    ax.set_axis_off()
    unit = 72*6/W
    for elem in objects:
        kind, name, xy, *style = elem
        if kind == "shape":
            fill, edge, width = style
            patch = Polygon(xy, closed=True, facecolor=fill, edgecolor=edge, lw=width*unit,
                            antialiased=not name.startswith("Surface strip"), joinstyle="round")
            ax.add_patch(patch)
        elif kind == "line":
            colour,width = style
            ax.plot(*xy.T,color=colour,lw=width*unit,solid_capstyle="round",
                    solid_joinstyle="round",zorder=3)
        elif kind == "point":
            ax.add_patch(Circle(xy,radius=5,facecolor=style[0],edgecolor="white",
                                linewidth=1.6*unit,zorder=5))
        else:
            txt,size,colour,weight=style
            ax.text(*xy,txt,fontsize=size*unit,color=colour,fontweight=weight,
                    ha="center",va="center",zorder=5)
    fig.savefig(pdf_path,metadata={"Title":"Surface concentration in a spreading liquid sheet"})
    fig.savefig(jpg_path,dpi=300,pil_kwargs={"quality":96,"subsampling":0})
    plt.close(fig)
    with Image.open(jpg_path) as im:
        assert im.size==(1800,1500) and im.mode=="RGB" and im.info["dpi"]==(300,300)


def write_drawio(objects, path):
    wrapper=ET.Element("mxfile",host="app.diagrams.net")
    diagram=ET.SubElement(wrapper,"diagram",id="abstract",name="Liquid sheet")
    model=ET.SubElement(diagram,"mxGraphModel",page="1",pageScale="1",pageWidth=str(W),pageHeight=str(H),
                        grid="0",math="0",background="#FFFFFF")
    root=ET.SubElement(model,"root")
    ET.SubElement(root,"mxCell",id="0")
    ET.SubElement(root,"mxCell",id="1",parent="0")
    for index,elem in enumerate(objects,2):
        kind,name,xy,*style=elem
        geo={}
        val=""
        if kind in ("shape","line"):
            fill,stroke,width = style if kind=="shape" else ("none",*style)
            x,y=xy.min(axis=0);w,h=np.maximum(xy.max(axis=0)-[x,y],.001)
            stencil=ET.Element("shape",name=name,w=f"{w:.4f}",h=f"{h:.4f}",aspect="variable",strokewidth="inherit")
            fg=ET.SubElement(stencil,"foreground")
            p=ET.SubElement(fg,"path")
            for j,(px,py) in enumerate(xy):
                ET.SubElement(p,"line" if j else "move",x=f"{px-x:.3f}",y=f"{py-y:.3f}")
            if kind=="shape":ET.SubElement(p,"close")
            ET.SubElement(fg,"fillstroke" if kind=="shape" else "stroke")
            comp=zlib.compressobj(wbits=-15)
            data=quote(ET.tostring(stencil,encoding="unicode"),safe="~()*!.'-")
            encoded=base64.b64encode(comp.compress(data.encode())+comp.flush()).decode()
            s=f"shape=stencil({encoded});fillColor={fill};strokeColor={stroke};strokeWidth={width};"
        elif kind=="point":
            x,y=xy-5;w=h=10
            s=f"shape=ellipse;fillColor={style[0]};strokeColor=#FFFFFF;strokeWidth=1.6;"
        else:
            val,size,colour,weight=style;w=len(val)*size*.62;h=size*1.5
            x,y=xy-[w/2,h/2]
            s=(f"text;html=0;align=center;verticalAlign=middle;fontFamily=DejaVu Sans;"
               f"fontSize={size};fontColor={colour};fontStyle={int(weight=='bold')};"
               "spacing=0;strokeColor=none;fillColor=none;")
        obj=ET.SubElement(root,"object",id=str(index),label=val,component=name)
        cell=ET.SubElement(obj,"mxCell",parent="1",vertex="1",style=s)
        ET.SubElement(cell,"mxGeometry",x=f"{x:.4f}",y=f"{y:.4f}",width=f"{w:.4f}",height=f"{h:.4f}",**{"as":"geometry"})
    ET.ElementTree(wrapper).write(path,encoding="utf-8",xml_declaration=True)


def draw(destination):
    section = extract_section()
    csv_path = OUT / "figure1_panels/Surface_section.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=section[0].keys())
        writer.writeheader()
        writer.writerows(section)
    art = graph(section)
    destination.parent.mkdir(parents=True, exist_ok=True)
    pdf_path = destination.parent / "PDF" / destination.with_suffix(".pdf").name
    drawio_path = destination.parent / "drawio" / destination.with_suffix(".drawio").name
    for path in (pdf_path, drawio_path):
        path.parent.mkdir(parents=True, exist_ok=True)
    write_graphics(art, pdf_path, destination)
    write_drawio(art, drawio_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT / "figures/Graphical_Abstract.jpg")
    draw(parser.parse_args().out)
