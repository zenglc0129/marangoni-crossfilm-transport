"""Convert a Matplotlib text-preserving SVG into an editable diagrams.net page.

Usage: python svg_to_drawio.py path/to/Fig1.svg path/to/Fig1.drawio
Install fonttools, matplotlib and pillow. Export SVG with svg.fonttype = 'none'.
Lines use editable connector waypoints; filled shapes retain editable stencil
geometry. Mathematics is a group of ordinary text runs at their SVG baselines.
Only source raster layers, such as a dense concentration field, stay raster.
"""

import argparse
import base64
from functools import lru_cache
from math import atan2, ceil, cos, degrees, floor, hypot, radians, sin, sqrt
from pathlib import Path
import re
from urllib.parse import quote
import xml.etree.ElementTree as ET
import zlib

from fontTools.pens.recordingPen import RecordingPen
from fontTools.svgLib.path import parse_path
from matplotlib.font_manager import FontProperties, findfont
from PIL import ImageFont


NUMBER = r"[-+]?(?:\d*\.\d+|\d+\.?\d*)(?:[eE][-+]?\d+)?"
UNITS = 2.0  # Diagram units per SVG viewBox unit
IDENTITY = (1, 0, 0, 1, 0, 0)
STYLE_KEYS = {
    "fill", "stroke", "stroke-width", "stroke-dasharray", "stroke-opacity",
    "fill-opacity", "opacity", "font", "font-size", "font-family", "font-style",
    "font-weight", "text-anchor", "display", "visibility", "clip-path", "color",
}
XLINK = "{http://www.w3.org/1999/xlink}href"


def numbers(s):
    return [float(x) for x in re.findall(NUMBER, str(s or ""))]


def fmt(x):
    return f"{x:.4f}".rstrip("0").rstrip(".") if abs(x) > 0.00005 else "0"


def name(el):
    return el.tag.rsplit("}", 1)[-1] if isinstance(el.tag, str) else ""


def mul(a, b):
    A, B, C, D, E, F = a
    a, b, c, d, e, f = b
    return A*a+C*b, B*a+D*b, A*c+C*d, B*c+D*d, A*e+C*f+E, B*e+D*f+F


def point(m, x, y):
    a,b,c,d,e,f = m
    return a*x+c*y+e, b*x+d*y+f


def transform(s):
    m = IDENTITY
    for k, raw in re.findall(r"([a-zA-Z]+)\(([^)]*)\)", s or ""):
        v = numbers(raw)
        if k == "matrix":
            local = tuple(v)
        elif k == "translate":
            local = (1, 0, 0, 1, v[0], v[1] if len(v)>1 else 0)
        elif k == "scale":
            local = (v[0], 0, 0, v[-1], 0, 0)
        elif k == "rotate":
            a = radians(v[0])
            local = (cos(a), sin(a), -sin(a), cos(a), 0, 0)
            if len(v) == 3:
                x,y = v[1:]
                local = mul(mul((1,0,0,1,x,y),local),(1,0,0,1,-x,-y))
        else:
            raise ValueError(f"Unsupported Matplotlib transform {k}")
        m = mul(m, local)
    return m


def styles(el, parent):
    style = parent.copy()
    style.update((k,v) for k,v in el.attrib.items() if k in STYLE_KEYS)
    for item in el.get("style","").split(";"):
        if ":" in item:
            k,v = item.split(":",1)
            style[k.strip()] = v.strip()
    shorthand = style.pop("font", "")
    if shorthand:
        size = re.search(rf"({NUMBER})px\s+", shorthand)
        if size:
            prefix = shorthand[:size.start()]
            style.update({"font-size": size[1], "font-family": shorthand[size.end():]})
            style["font-style"] = "italic" if "italic" in prefix else "normal"
            style["font-weight"] = "bold" if "bold" in prefix else "normal"
    return style


def bbox(points):
    xs,ys = zip(*points)
    return min(xs),min(ys),max(xs),max(ys)


def inside(p, box):
    return box[0]-1e-6 <= p[0] <= box[2]+1e-6 and box[1]-1e-6 <= p[1] <= box[3]+1e-6


def clip_segment(a, b, box):
    """Liang–Barsky clipping in document coordinates."""
    dx,dy = b[0]-a[0], b[1]-a[1]
    lo,hi = 0.0,1.0
    for p,q in ((-dx,a[0]-box[0]), (dx,box[2]-a[0]),
                (-dy,a[1]-box[1]), (dy,box[3]-a[1])):
        if p == 0:
            if q < 0:
                return None
            continue
        if p < 0:
            lo = max(lo,q/p)
        else:
            hi = min(hi,q/p)
        if lo > hi:
            return None
    return ((a[0]+lo*dx,a[1]+lo*dy),(a[0]+hi*dx,a[1]+hi*dy))


def clip_polygon(pts, box):
    for axis, limit, side in ((0,box[0],1),(0,box[2],-1),(1,box[1],1),(1,box[3],-1)):
        out = []
        for a,b in zip(pts[-1:]+pts[:-1],pts):
            pa,pb = (a[axis]-limit)*side >= 0, (b[axis]-limit)*side >= 0
            if pa != pb:
                t = (limit-a[axis])/(b[axis]-a[axis])
                out.append((a[0]+t*(b[0]-a[0]),a[1]+t*(b[1]-a[1])))
            if pb:
                out.append(b)
        pts = out
    return pts


@lru_cache(maxsize=1200)
def path_commands(d):
    pen = RecordingPen()
    parse_path(d,pen)
    out = []
    for op,pts in pen.value:
        if op != "endPath":
            k = {"moveTo":"M","lineTo":"L","qCurveTo":"Q","curveTo":"C","closePath":"Z"}[op]
            out.append((k,pts))
    return out


def flatten(commands):
    result, pts = [], []
    for k,v in commands:
        if k == "M":
            if pts:
                result.append((pts,False))
            pts = [v[0]]
        elif k == "L":
            pts.append(v[0])
        elif k == "Z":
            if pts:
                result.append((pts,True))
            pts = []
        else:
            p = [pts[-1],*v]
            count = max(4,min(40,ceil(sum(hypot(a[0]-b[0],a[1]-b[1]) for a,b in zip(p,p[1:]))/2)))
            for i in range(1,count+1):
                u = i/count
                work = p
                while len(work)>1:
                    work = [((1-u)*a[0]+u*b[0],(1-u)*a[1]+u*b[1]) for a,b in zip(work,work[1:])]
                pts.append(work[0])
    if pts:
        result.append((pts,False))
    return result


def clipped(commands, box, fill):
    flat = [p for _,ps in commands for p in ps]
    if not flat:
        return []
    bounds = bbox(flat)
    if not box or (inside(bounds[:2],box) and inside(bounds[2:],box)):
        return commands
    if bounds[0]>box[2] or bounds[2]<box[0] or bounds[1]>box[3] or bounds[3]<box[1]:
        return []
    out = []
    for points,closed in flatten(commands):
        if fill:
            pts = clip_polygon(points,box)
            if len(pts)>2:
                out.extend([("M",(pts[0],)),*(("L",(p,)) for p in pts[1:]),("Z",())])
        else:
            last = None
            for a,b in zip(points,points[1:]+(points[:1] if closed else [])):
                pair = clip_segment(a,b,box)
                if pair and pair[0] != pair[1]:
                    if not last or hypot(last[0]-pair[0][0],last[1]-pair[0][1])>0.0001:
                        out.append(("M",(pair[0],)))
                    out.append(("L",(pair[1],)))
                    last = pair[1]
                else:
                    last = None
    return out


def style_string(props):
    return ";".join(f"{k}={v}" for k,v in props.items())+";"


def paint(style, scale):
    fill, stroke = style.get("fill","#000000"),style.get("stroke","none")
    width = float(style.get("stroke-width",1))*scale
    result = {"fillColor":fill,"strokeColor":stroke,"strokeWidth":fmt(width),
              "opacity":fmt(100*float(style.get("opacity",1))),
              "fillOpacity":fmt(100*float(style.get("fill-opacity",1))),
              "strokeOpacity":fmt(100*float(style.get("stroke-opacity",1)))}
    dash = numbers(style.get("stroke-dasharray",""))
    if dash and width:
        result.update(dashed=1,dashPattern=" ".join(fmt(x*scale/width) for x in dash))
    return result


@lru_cache(maxsize=400)
def encode_stencil(stencil):
    packed = zlib.compressobj(8,zlib.DEFLATED,-15)
    raw = quote(stencil,safe="~()*!.'-").encode("ascii")
    return base64.b64encode(packed.compress(raw)+packed.flush()).decode("ascii")


@lru_cache(maxsize=250)
def font(family, bold, italic, size):
    prop = FontProperties(family=[family],weight="bold" if bold else "normal",
                          style="italic" if italic else "normal")
    return ImageFont.truetype(findfont(prop),max(1,round(size*16)))


def font_spec(style):
    family = style.get("font-family","Times New Roman").split(",")[0].strip("' \"")
    size = numbers(style.get("font-size","10"))[0]
    bold = style.get("font-weight") in {"bold","600","700","800","900"}
    italic = style.get("font-style") in {"italic","oblique"}
    return family,bold,italic,size


def text_width(text, spec):
    return font(*spec).getlength(text)/16


def portable_glyph(char, style):
    # Matplotlib's STIXNonUnicode mathcal capitals live in a private-use range.
    # Replace them with the corresponding standard Unicode script capitals.
    idx = ord(char) - 0xE22D
    if "STIXNonUnicode" in style.get("font-family", "") and 0 <= idx < 26:
        exceptions = {1:0x212C,4:0x2130,5:0x2131,7:0x210B,8:0x2110,
                      11:0x2112,12:0x2133,17:0x211B}
        return chr(exceptions.get(idx,0x1D49C+idx)), {
            **style, "font-family":"Cambria Math", "font-style":"normal"}
    return char, style


class Page:
    def __init__(self, svg, title):
        self.refs = {e.get("id"):e for e in svg.iter() if e.get("id")}
        self.doc = ET.Element("mxfile",host="app.diagrams.net")
        diagram = ET.SubElement(self.doc,"diagram",id="figure",name=title)
        x,y,w,h = numbers(svg.get("viewBox"))
        self.model = ET.SubElement(diagram,"mxGraphModel",grid="0",guides="1",page="1",
                                   pageScale="1",pageWidth=fmt(w*UNITS),pageHeight=fmt(h*UNITS),
                                   background="#ffffff",math="0",shadow="0")
        self.root = ET.SubElement(self.model,"root")
        self.counter=1
        ET.SubElement(self.root,"mxCell",id="0")
        ET.SubElement(self.root,"mxCell",id="1",parent="0",value="Figure")
        self.parent = "1"
        self.source_id = ""
        self.transform_root = (UNITS,0,0,UNITS,-x*UNITS,-y*UNITS)

    def cell(self, style, **attrs):
        self.counter+=1
        return ET.SubElement(self.root,"mxCell",id=str(self.counter),parent=self.parent,
                             style=style,value=attrs.pop("value",""),**attrs)

    def vertex(self,props,box,label=""):
        cell = self.cell(style_string(props),vertex="1",value=label)
        x,y,w,h = box
        ET.SubElement(cell,"mxGeometry",x=fmt(x),y=fmt(y),width=fmt(w),height=fmt(h),
                      attrib={"as":"geometry"})
        return cell

    def edge(self,points,props):
        if len(points)<2 or all(p==points[0] for p in points):
            return
        style={"edgeStyle":"none","endArrow":"none","startArrow":"none",
               "rounded":"0","curved":"0","orthogonalLoop":"0",**props}
        cell=self.cell(style_string(style),edge="1")
        geom=ET.SubElement(cell,"mxGeometry",relative="1",attrib={"as":"geometry"})
        for point_type,p in (("sourcePoint",points[0]),("targetPoint",points[-1])):
            ET.SubElement(geom,"mxPoint",x=fmt(p[0]),y=fmt(p[1]),attrib={"as":point_type})
        if len(points)>2:
            arr=ET.SubElement(geom,"Array",attrib={"as":"points"})
            for x,y in points[1:-1]:
                ET.SubElement(arr,"mxPoint",x=fmt(x),y=fmt(y))

    def hatch(self,commands,style,m,clip,pattern):
        """Tile Matplotlib line hatches within rectangular bars and legend keys."""
        pts=[p for _,ps in commands for p in ps]
        x,y,u,v=bbox(pts)
        if set(pts)!={(x,y),(u,y),(u,v),(x,v)}:
            raise ValueError("Expected a rectangular hatched patch")
        if abs(m[1])+abs(m[2])>0.00001:
            raise ValueError("Rotated plot hatches are not supported")
        bg=next(el for el in pattern if name(el)=="rect")
        self.shape(commands,{**style,"fill":bg.get("fill","#ffffff")},m,clip)
        w=float(pattern.get("width"))
        h=float(pattern.get("height"))
        for ix in range(floor(x/w),ceil(u/w)):
            for iy in range(floor(y/h),ceil(v/h)):
                xx,yy=ix*w,iy*h
                tile=bbox([point(m,max(x,xx),max(y,yy)),point(m,min(u,xx+w),min(v,yy+h))])
                if clip:
                    tile=(max(tile[0],clip[0]),max(tile[1],clip[1]),
                          min(tile[2],clip[2]),min(tile[3],clip[3]))
                if tile[0]>=tile[2] or tile[1]>=tile[3]:
                    continue
                tm=mul(m,(1,0,0,1,xx,yy))
                for el in pattern:
                    if name(el)=="path":
                        hatch_style=styles(el,style)
                        hatch_style["fill"]="none"
                        self.shape(path_commands(el.get("d","")),hatch_style,tm,tile)

    def shape(self,commands,style,m,clip):
        match=re.fullmatch(r"url\(#([^)]+)\)",style.get("fill",""))
        if match:
            self.hatch(commands,style,m,clip,self.refs[match[1]])
            return
        transformed=[(k,tuple(point(m,*p) for p in pts)) for k,pts in commands]
        scale=sqrt(abs(m[0]*m[3]-m[1]*m[2]))
        props=paint(style,scale)
        commands=clipped(transformed,clip,props["fillColor"]!="none")
        if not commands or (props["fillColor"]=="none" and props["strokeColor"]=="none"):
            return
        pts=[p for _,ps in commands for p in ps]
        # Native polylines retain each data point as an editable waypoint.
        # Filled open SVG line marks (ticks, hatching) have zero enclosed area.
        linear=all(k in {"M","L","Z"} for k,_ in commands)
        if linear and (props["fillColor"]=="none" or len(pts)==2):
            if props["strokeColor"]!="none":
                for path,closed in flatten(commands):
                    self.edge(path+(path[:1] if closed else []),props)
            return
        x,y,x2,y2 = bbox(pts)
        w,h=max(0.01,x2-x),max(0.01,y2-y)
        if (linear and commands[-1][0]=="Z" and len(set(pts))==4 and
                all((round(p[0]-x,5) in (0,round(w,5)) and round(p[1]-y,5) in (0,round(h,5))) for p in pts)):
            self.vertex({"shape":"rectangle","rounded":"0",**props},(x,y,w,h))
            return
        stencil=ET.Element("shape",name="Plot shape",w=fmt(w),h=fmt(h),aspect="variable",strokewidth="inherit")
        fg=ET.SubElement(stencil,"foreground")
        line=ET.SubElement(fg,"path")
        for k,ps in commands:
            attrs={}
            for i,p in enumerate(ps,1):
                sub="" if len(ps)==1 else str(i)
                attrs["x"+sub]=fmt(p[0]-x)
                attrs["y"+sub]=fmt(p[1]-y)
            ET.SubElement(line,{"M":"move","L":"line","Q":"quad","C":"curve","Z":"close"}[k],attrs)
        has_fill=props["fillColor"]!="none"
        has_stroke=props["strokeColor"]!="none"
        ET.SubElement(fg,"fillstroke" if has_fill and has_stroke else "fill" if has_fill else "stroke")
        encoded=encode_stencil(ET.tostring(stencil,encoding="unicode"))
        self.vertex({"shape":f"stencil({encoded})",**props},(x,y,w,h))

    def text_run(self,value,x,y,style,m):
        if not value.strip():
            return None
        family,bold,italic,fs=spec=font_spec(style)
        width=text_width(value,spec)
        anchor=style.get("text-anchor","start")
        dx={"start":0,"middle":-width/2,"end":-width}.get(anchor,0)
        center=point(m,x+dx+width/2,y-0.36*fs)
        sx,sy=hypot(m[0],m[1]),hypot(m[2],m[3])
        w,h=width*sx,fs*1.2*sy
        # STIXGeneral is bundled with Matplotlib; Times is a close fallback on
        # machines that lack that font. Explicit runs keep every index editable.
        display_font={"STIXGeneral":"Times New Roman","DejaVu Serif":"DejaVu Serif,Times New Roman",
                      "DejaVu Sans":"DejaVu Sans,Arial"}.get(family,family)
        angle=degrees(atan2(m[1],m[0]))
        props={"text":"1","html":"0","strokeColor":"none","fillColor":"none","align":"center",
               "verticalAlign":"middle","spacing":"0","spacingLeft":"0","spacingRight":"0",
               "whiteSpace":"nowrap","overflow":"visible","fontFamily":display_font,
               "fontColor":style.get("fill","#000000"),"fontSize":fmt(fs*sy),
               "fontStyle":str(int(bold)+2*int(italic)),"rotation":fmt(angle)}
        cell=self.vertex(props,(center[0]-w/2,center[1]-h/2,w,h),value)
        ar=radians(angle)
        bw,bh=abs(cos(ar))*w+abs(sin(ar))*h,abs(sin(ar))*w+abs(cos(ar))*h
        return cell,(center[0]-bw/2,center[1]-bh/2,center[0]+bw/2,center[1]+bh/2)

    def text_element(self,el,st,m):
        spans=[t for t in el if name(t)=="tspan"]
        if not spans:
            self.text_run("".join(el.itertext()),float(el.get("x","0")),float(el.get("y","0")),st,m)
            return
        # MathText emits glyphs sorted by typeface, not necessarily reading
        # order. Join consecutive glyphs only when their printed positions agree.
        chars=[]
        for span in spans:
            style=styles(span,st)
            spec=font_spec(style)
            xs,ys=numbers(span.get("x")),numbers(span.get("y"))
            value="".join(span.itertext())
            cursor=xs[0] if xs else 0
            for i,c in enumerate(value):
                xx=xs[i] if i<len(xs) else cursor
                yy=ys[min(i,len(ys)-1)] if ys else 0
                cw=text_width(c,spec)
                glyph, face=portable_glyph(c,style)
                chars.append((xx,yy,glyph,cw,face,spec))
                cursor=xx+cw
        runs=[]
        for x,y,c,width,style,spec in chars:
            if (runs and runs[-1][4]==style and abs(runs[-1][1]-y)<0.01 and
                    abs(runs[-1][3]-x)<0.065*spec[3]):
                runs[-1][2]+=c
                runs[-1][3]=x+width
            else:
                runs.append([x,y,c,x+width,style])
        chunks=[self.text_run(value,x,y,s,m) for x,y,value,_,s in runs]
        chunks=[c for c in chunks if c is not None]
        if len(chunks)<2:
            return
        b=bbox([p for _,(x,y,u,v) in chunks for p in ((x,y),(u,v))])
        group=self.vertex({"group":"1","connectable":"0","strokeColor":"none",
                           "fillColor":"none"},(b[0],b[1],b[2]-b[0],b[3]-b[1]))
        group.set("style","group;"+group.get("style"))
        # Parents precede children in the serialized model and children use
        # coordinates relative to the upper-left of their label group.
        self.root.remove(group)
        self.root.insert(list(self.root).index(chunks[0][0]),group)
        for cell,_ in chunks:
            cell.set("parent",group.get("id"))
            g=cell.find("mxGeometry")
            g.set("x",fmt(float(g.get("x"))-b[0]))
            g.set("y",fmt(float(g.get("y"))-b[1]))

    def image(self,el,m):
        x,y,w,h=(float(el.get(k,0)) for k in ("x","y","width","height"))
        cx,cy=point(m,x+w/2,y+h/2)
        sx,sy=hypot(m[0],m[1]),hypot(m[2],m[3])
        href="".join((el.get(XLINK) or el.get("href") or "").split())
        if not href.startswith("data:image/"):
            raise ValueError("Expected an embedded Matplotlib raster layer")
        href=href.replace(";base64,",",",1)
        props={"shape":"image","image":href,"imageAspect":"0",
               "flipV":"1" if m[0]*m[3]-m[1]*m[2]<0 else "0",
               "rotation":fmt(degrees(atan2(m[1],m[0])))}
        self.vertex(props,(cx-w*sx/2,cy-h*sy/2,w*sx,h*sy))

    def visit(self,el,st,m,clip=None):
        kind=name(el)
        if kind in {"","defs","metadata","style","title","desc","clipPath"}:
            return
        st=styles(el,st)
        if st.get("display")=="none" or st.get("visibility")=="hidden":
            return
        m=mul(m,transform(el.get("transform")))
        clip_ref=st.pop("clip-path","")
        if clip_ref:
            match=re.search(r"#([^)]+)",clip_ref)
            target=self.refs[match[1]] if match else None
            r=next((r for r in target if name(r)=="rect"),None) if target is not None else None
            if r is None:
                raise ValueError(f"Unsupported nonrectangular plot clip {clip_ref}")
            x,y,w,h=(float(r.get(k,0)) for k in ("x","y","width","height"))
            rect=bbox([point(m,x,y),point(m,x+w,y+h)])
            clip=rect if not clip else (max(clip[0],rect[0]),max(clip[1],rect[1]),
                                        min(clip[2],rect[2]),min(clip[3],rect[3]))
        if kind in {"svg","g","a"}:
            for child in el:
                self.visit(child,st,m,clip)
        elif kind=="use":
            href=el.get(XLINK) or el.get("href")
            self.visit(self.refs[href[1:]],st,mul(m,(1,0,0,1,float(el.get("x",0)),float(el.get("y",0)))),clip)
        elif kind=="path":
            self.shape(path_commands(el.get("d","")),st,m,clip)
        elif kind=="text":
            self.text_element(el,st,m)
        elif kind=="image":
            self.image(el,m)
        elif kind=="rect":
            x,y,w,h=(float(el.get(k,0)) for k in ("x","y","width","height"))
            self.shape([("M",((x,y),)),("L",((x+w,y),)),("L",((x+w,y+h),)),("L",((x,y+h),)),("Z",())],st,m,clip)
        elif kind in {"line","polygon","polyline"}:
            vals=numbers(el.get("points")) if kind!="line" else [float(el.get(k,0)) for k in ("x1","y1","x2","y2")]
            pts=list(zip(vals[::2],vals[1::2]))
            self.shape([("M",(pts[0],)),*(("L",(p,)) for p in pts[1:]),*([("Z",())] if kind=="polygon" else [])],st,m,clip)
        else:
            raise ValueError(f"Unsupported SVG element {kind}")


def convert(src,dst):
    """Write an uncompressed .drawio page from a Matplotlib SVG."""
    src,dst=Path(src),Path(dst)
    svg=ET.parse(src).getroot()
    page=Page(svg,src.stem)
    page.visit(svg,{},page.transform_root)
    if not any(c.get("value","").strip() for c in list(page.root)[2:]):
        raise ValueError("No editable SVG text found. Export with svg.fonttype='none'.")
    dst.parent.mkdir(parents=True,exist_ok=True)
    ET.indent(page.doc,space="  ")
    ET.ElementTree(page.doc).write(dst,encoding="utf-8",xml_declaration=True)
    return dst


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("svg",type=Path)
    parser.add_argument("drawio",type=Path)
    args=parser.parse_args()
    convert(args.svg,args.drawio)
