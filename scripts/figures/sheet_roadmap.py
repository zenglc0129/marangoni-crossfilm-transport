"""Build the submitted methodology roadmap from the B03 geometry and cross-film profiles."""
import argparse

import base64
import csv
from pathlib import Path
from urllib.parse import quote
import xml.etree.ElementTree as ET
import zlib

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties, findfont
from matplotlib.patches import Rectangle, Polygon, Circle
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUTPUT = ROOT / "_reproduced_outputs/figures"
WIDTH = 470.5
PX = 96 / 72
INK = "#20282B"
MUTED = "#49555A"
RULE = "#919B9F"
TEAL = "#236775"
RUST = "#A24E2F"
BLUE = "#345A78"
PAPER = "#FFFFFF"
FONT = FontProperties(fname=findfont(FontProperties(family=["Times New Roman", "STIXGeneral"]))).get_name()
mpl.rcParams.update({"font.family": FONT, "pdf.fonttype": 42, "svg.fonttype": "none",
                     "svg.hashsalt": "jfm-routes-2026", "savefig.facecolor": PAPER})


def number(value):
    return f"{float(value):.4f}".rstrip("0").rstrip(".") or "0"


def attrs(**options):
    return ";".join(f"{key}={value}" for key, value in options.items()) + ";"


class Page:
    def __init__(self, name, height):
        self.name, self.height = name, height
        self.figure = plt.figure(figsize=(WIDTH / 72, height / 72), dpi=120)
        self.ax = self.figure.add_axes((0, 0, 1, 1), xlim=(0, WIDTH), ylim=(height, 0))
        self.ax.axis("off")
        self.document = ET.Element("mxfile", host="app.diagrams.net", type="device")
        page = ET.SubElement(self.document, "diagram", name=name, id=name.split("_")[0])
        model = ET.SubElement(page, "mxGraphModel", dx="900", dy="600", grid="0", page="1",
                              pageScale="1", pageWidth=number(WIDTH * PX), pageHeight=number(height * PX),
                              background=PAPER, math="0", shadow="0")
        self.root = ET.SubElement(model, "root")
        ET.SubElement(self.root, "mxCell", id="0")
        ET.SubElement(self.root, "mxCell", id="1", parent="0")
        self.groups = {"1": (0, 0, WIDTH, height)}
        self.serial = 1
        self.box(2, 2, WIDTH - 4, height - 4, INK, PAPER, .76)

    def cell(self, style, parent="1", value="", **extra):
        self.serial += 1
        return ET.SubElement(self.root, "mxCell", id=str(self.serial), value=value,
                             parent=parent, style=style, **extra)

    def vertex(self, bounds, style, parent="1", value=""):
        x, y, w, h = bounds
        left, top, _, _ = self.groups[parent]
        cell = self.cell(style, parent, value, vertex="1")
        ET.SubElement(cell, "mxGeometry", {"as": "geometry", "x": number((x - left) * PX),
                      "y": number((y - top) * PX), "width": number(w * PX), "height": number(h * PX)})
        return cell.get("id")

    def group(self, x, y, w, h):
        key = self.vertex((x, y, w, h), "group;html=0;")
        self.groups[key] = (x, y, w, h)
        return key

    def text(self, x, y, label, size=9, bold=False, color=INK, align="left", parent="1", italic=False):
        self.ax.text(x, y, label, fontsize=size, ha=align, va="center", color=color,
                     weight="bold" if bold else "normal", style="italic" if italic else "normal", zorder=4)
        prop = FontProperties(family=FONT, size=size, weight="bold" if bold else "normal",
                              style="italic" if italic else "normal")
        render = self.figure.canvas.get_renderer()
        measured = render.get_text_width_height_descent(label, prop, False)[0] * 72 / self.figure.dpi
        width = measured + 1.8
        start = {"left": x, "center": x-width/2, "right": x-width}[align]
        style = "text;" + attrs(html=0, align=align, verticalAlign="middle", spacing=0,
                   whiteSpace="nowrap", overflow="visible", fillColor="none", strokeColor="none",
                   fontFamily=FONT, fontSize=number(size * PX), fontColor=color, fontStyle=int(bold)+2*int(italic))
        self.vertex((start, y-size*.68, width, size*1.36), style, parent, label)

    def box(self, x, y, w, h, stroke, fill, lw=.7, parent="1"):
        self.ax.add_patch(Rectangle((x,y), w,h, facecolor=fill, edgecolor=stroke, lw=lw, zorder=0))
        self.vertex((x,y,w,h), attrs(shape="rectangle", strokeColor=stroke, fillColor=fill,
                    strokeWidth=number(lw*PX)), parent)

    def line(self, points, color=INK, lw=.7, dash=False, arrow=False, parent="1", terminals=None):
        points = [tuple(map(float, pt)) for pt in points]
        x,y = zip(*points)
        self.ax.plot(x,y,color=color,linewidth=lw,ls=(0,(3,2)) if dash else "-",zorder=2,
                     solid_joinstyle="round",solid_capstyle="round")
        if arrow:
            end, previous = np.array(points[-1]), np.array(points[-2])
            direction = (end-previous)/np.linalg.norm(end-previous)
            normal = np.array([-direction[1],direction[0]])
            self.ax.add_patch(Polygon([end,end-4.2*direction+1.95*normal,end-4.2*direction-1.95*normal],
                                      color=color,lw=.1,zorder=2))
        style = attrs(endArrow="block" if arrow else "none", endFill=1, endSize=5, startArrow="none",
                      strokeColor=color, strokeWidth=number(lw*PX), rounded=0, dashed=int(dash),
                      dashPattern="3 2", edgeStyle="none", html=0)
        pointers = {}
        if terminals:
            pointers = {"source": terminals[0], "target": terminals[1]}
            style += "exitX=1;exitY=0.5;entryX=0;entryY=0.5;exitPerimeter=0;entryPerimeter=0;"
        cell = self.cell(style,parent,edge="1",**pointers)
        geom = ET.SubElement(cell,"mxGeometry",{"relative":"1","as":"geometry"})
        left,top,_,_ = self.groups[parent]
        def point(node, pos, role=None):
            props={"x":number((pos[0]-left)*PX),"y":number((pos[1]-top)*PX)}
            if role: props["as"]=role
            ET.SubElement(node,"mxPoint",props)
        point(geom,points[0],"sourcePoint")
        point(geom,points[-1],"targetPoint")
        if len(points)>2:
            waypoints=ET.SubElement(geom,"Array",{"as":"points"})
            for pt in points[1:-1]:
                point(waypoints,pt)

    def connect(self, left, right):
        ax,ay,aw,ah = self.groups[left]
        bx,by,_,bh = self.groups[right]
        self.line([(ax+aw,ay+ah/2),(bx,by+bh/2)],color=MUTED,lw=.77,arrow=True,terminals=(left,right))

    def marker(self,x,y,shape,color,parent):
        bounds = (x-1.65,y-1.65,3.3,3.3)
        if shape == "ellipse":
            self.ax.add_patch(Circle((x,y),1.65,fc=PAPER,ec=color,lw=.95,zorder=3))
        else:
            self.ax.add_patch(Rectangle(bounds[:2],3.3,3.3,fc=PAPER,ec=color,lw=.95,zorder=3))
        self.vertex(bounds,attrs(shape=shape,strokeColor=color,fillColor=PAPER,strokeWidth=number(.95*PX)),parent)

    def fill_polygon(self,points,color,parent,boundaries=()):
        points = np.asarray(points)
        x,y = points.min(axis=0)
        w,h = points.max(axis=0)-(x,y)
        self.ax.add_patch(Polygon(points,closed=True,fc=color,ec="none",zorder=1))
        shape=ET.Element("shape",name="Simulated liquid sheet",w="100",h="100",aspect="variable")
        ET.SubElement(shape,"connections")
        fg=ET.SubElement(shape,"foreground")
        path=ET.SubElement(fg,"path")
        for i,(u,v) in enumerate(points):
            ET.SubElement(path,"move" if i==0 else "line",x=number((u-x)/w*100),y=number((v-y)/h*100))
        ET.SubElement(path,"close")
        ET.SubElement(fg,"fill")
        # Keep both open free surfaces inside the native stencil so desktop
        # export preserves their strokes even with hundreds of sample points.
        for boundary in boundaries:
            edge = ET.SubElement(fg,"path")
            for i,(u,v) in enumerate(boundary):
                ET.SubElement(edge,"move" if i==0 else "line",
                              x=number((u-x)/w*100),y=number((v-y)/h*100))
            ET.SubElement(fg,"stroke")
        compressor = zlib.compressobj(wbits=-15)
        raw=quote(ET.tostring(shape,encoding="unicode"),safe="~()*!.'-").encode("ascii")
        encoded=base64.b64encode(compressor.compress(raw)+compressor.flush()).decode("ascii")
        self.vertex((x,y,w,h), attrs(shape=f"stencil({encoded})",fillColor=color,
                    strokeColor=TEAL if boundaries else "none",strokeWidth=number(.85*PX)),parent)

    def finish(self, directory):
        for fmt, subdir, meta in [("pdf", "PDF", {"CreationDate": None}),
                                  ("svg", "SVG", {"Date": None}), ("png", "PNG", {})]:
            folder = directory / subdir
            folder.mkdir(parents=True, exist_ok=True)
            self.figure.savefig(folder / f"Fig1.{fmt}", dpi=450, metadata=meta)
        folder = directory / "drawio"
        folder.mkdir(parents=True, exist_ok=True)
        ET.indent(self.document)
        ET.ElementTree(self.document).write(folder / "Fig1.drawio", encoding="utf-8", xml_declaration=True)
        plt.close(self.figure)


def draw(source_data, destination):
    page=Page("B_Sheet_to_tests",174)
    with source_data.open(encoding="utf-8",newline="") as source:
        data=list(csv.DictReader(source))
    def series(panel,key):
        pairs=sorted((float(row["x"]),float(row["y"])) for row in data if row["panel"]==panel and row["series"]==key)
        return np.array(pairs).T
    for x,letter,title in [(12,"(a)","Simulate the sheet"),(166,"(b)","Resolve the profiles"),(322,"(c)","Test the models")]:
        page.text(x,15,letter,10,italic=True)
        page.text(x+16,15,title,10,bold=True)
    g1=page.group(12,26,135,104)
    page.text(13,29,"Conservative finite-volume model",8.5,color=MUTED,parent=g1)
    page.text(13,40,"Cross-film Pe = 30 000,  t̃ = 50",8.5,color=MUTED,parent=g1)
    radius,thick=series("a","t50")
    tx=lambda r:18+60*r
    ty=lambda h:77-12.2*h
    top=np.column_stack((tx(radius),ty(thick)))
    bot=np.column_stack((tx(radius),ty(-thick)))
    page.fill_polygon(np.vstack((top,bot[::-1])),"#DCE9E9",g1,boundaries=(top,bot))
    page.line(top,TEAL,.85,parent=g1)
    page.line(bot,TEAL,.85,parent=g1)
    page.line([(18,77),(138,77)],"#6D7C80",.5,dash=True,parent=g1)
    for loc,label,col,marker,dx in [(.25,"Core",TEAL,"ellipse",-5),(1,"Front",RUST,"rectangle",0)]:
        x=tx(loc);y=ty(np.interp(loc,radius,thick))
        page.text(x+dx,53,label,8.8,bold=True,color=col,align="center",parent=g1)
        page.line([(x+dx,59),(x,y-2.3)],col,.65,parent=g1)
        page.marker(x,y,marker,col,g1)
    page.line([(18,106),(138,106)],MUTED,.6,parent=g1)
    for k in [0,1,2]:
        page.line([(tx(k),106),(tx(k),109)],MUTED,.6,parent=g1)
        page.text(tx(k),115,str(k),8.1,align="center",parent=g1)
    page.text(78,127,"Radius / front radius",8.5,align="center",parent=g1)
    page.line([(145,76),(159,76)],MUTED,.82,arrow=True)
    g2=page.group(166,26,139,103)
    page.text(167,31,"Concentration / local depth mean",8.5,color=MUTED,parent=g2)
    lx,rx,base=185,296,106
    px=lambda s: lx+(rx-lx)*s/.5
    py=lambda c: base-(c-.32)*62
    page.line([(lx,46),(lx,base),(rx,base)],MUTED,.68,parent=g2)
    for level in (.4,1.):
        y=py(level)
        page.line([(lx-3,y),(lx,y)],MUTED,.6,parent=g2)
        page.text(lx-5,y,f"{level:.1f}",8.2,align="right",parent=g2)
    for name,col,shape in [("core",TEAL,"ellipse"),("front",RUST,"rectangle")]:
        s,c=series("b",name)
        page.line(list(zip(px(s),py(c))),col,1.25,dash=name=="front",parent=g2)
        page.marker(px(s[-1]),py(c[-1]),shape,col,g2)
    page.text(204,45,"Front",8.7,True,RUST,parent=g2)
    page.text(204,73,"Core",8.7,True,TEAL,parent=g2)
    page.text(lx,116,"Midplane",8.1,align="center",parent=g2)
    page.text(rx-2,116,"Surface",8.1,align="center",parent=g2)
    page.text((lx+rx)/2,127,"Cross-film position",8.5,align="center",parent=g2)
    page.line([(313,30),(313,126)],RULE,.55)
    g3=page.group(321,27,137,102)
    for y,heading,ln1,ln2 in [(45,"Recovery scaling","Compare parcel recovery times","with Fourier–Duhamel theory."),
                              (91,"Depth averaging","Test uniformity, shear and","trajectory agreement in 165 states.")]:
        page.text(323,y,heading,9.5,True,parent=g3)
        page.text(323,y+13,ln1,8.6,color=MUTED,parent=g3)
        page.text(323,y+23.5,ln2,8.6,color=MUTED,parent=g3)
    page.line([(323,78),(457,78)],RULE,.52,parent=g3)
    page.line([(12,137),(458,137)],INK,.72)
    groups=[]
    for x,w,title,detail in [(12,135,"Published front tracks","630 videos in 21 conditions"),
                             (164,137,"Video-grouped fits","Power laws and origin offsets"),
                             (319,138,"Front kinematics","Compare spreading models")]:
        g=page.group(x,144,w,21)
        page.text(x+3,149,title,9.5,True,RUST if not groups else INK,parent=g)
        page.text(x+3,160.5,detail,8.45,color=MUTED,parent=g)
        groups.append(g)
    page.connect(groups[0],groups[1])
    page.connect(groups[1],groups[2])
    page.finish(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "data/figure1_source.csv")
    parser.add_argument("--out", type=Path, default=OUTPUT)
    args = parser.parse_args()
    draw(args.source, args.out)
