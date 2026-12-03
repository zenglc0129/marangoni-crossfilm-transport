"""Rebuild the overview from Source_data.csv. Use --refresh-data to read the archive.

For the original Nature Figure layout audit, pass --audit-dir pointing to the
nature-figure/scripts directory. The editable diagram uses the project's SVG
converter. All plotted coordinates, counts and intervals are in Source_data.csv.
"""
import argparse
import json
from pathlib import Path
import sys

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / "_reproduced_outputs" / "figure1_panels"
STEM = "Fig1_Nature_Mainline"
DATA = OUT / "Source_data.csv"
BLUE = "#226785"
TEAL = "#18756F"
RUST = "#A64E29"
INK = "#202930"
SLATE = "#647581"
PALE = "#D8E7EB"
GRID = "#BBC6CB"


def extract(archive):
    import h5py
    base = archive / "data"
    rows = []

    def add(panel, series, x, y, **extras):
        rows.append(dict(panel=panel, series=series, x=x, y=y, **extras))

    benchmark = base / "hdf5_key_benchmarks/figure_references/B03_Pe3e4_Nr2048_Nz20_dt025_PeBinf.h5"
    with h5py.File(benchmark) as f:
        time, r = f["t"][:], f["r_centers"][:]
        for t in (5, 50):
            k, = np.flatnonzero(time == t)
            x = r / f["r_f_grad_sigma"][k]
            h = f["h_hist"][:, k]
            assert np.all(np.diff(x)>0) and x[-1]>2
            # Endpoints are interpolated; the symmetry-axis value uses the first cell.
            coords = np.r_[0, x[(x > 0) & (x < 2)], 2]
            for radius, thickness in zip(coords, np.interp(coords, x, h)):
                add("a", f"t{t}", radius, thickness)
        k, = np.flatnonzero(time == 50)
        snapshot, = np.flatnonzero(f["snap_2d_t"][:] == 50)
        x = r / f["r_f_grad_sigma"][k]
        for series, position in (("core", .25), ("front", 1)):
            i = np.abs(x - position).argmin()
            s = np.r_[0, f["s_centers"][:], .5]
            c = np.r_[f["cmid_hist"][i, k], f["c_2d_snaps"][snapshot, i, :],
                      f["cs_hist"][i, k]]
            for coordinate, value in zip(s, c / f["cbar_hist"][i, k]):
                add("b", series, coordinate, value, sampled_radius_ratio=x[i])
    scaling = pd.read_csv(base / "upstream_derived/pe_scaling.csv")
    scaling = scaling[(scaling.eps == .05) & (scaling.metric_source == "parcel_r0_0p20")]
    assert len(scaling) == 10 and not scaling.RIGHT_CENSORED.any()
    for r in scaling.itertuples():
        add("c", "axisymmetric" if r.j == 1 else "planar", r.Pe_perp, r.t_rec)
    states = pd.read_csv(base / "verification/shear_full_profile_replay_165states.csv")
    assert len(states) == 165 and states.case_id.nunique() == 11
    assert (states.joint_range == (states.T1_range & states.T2 & states.T3)).all()
    for i, key in enumerate(("T1_range", "T2", "T3", "joint_range")):
        passed = int(states[key].sum())
        add("d", key, i, 100*passed/len(states), count=passed, total=len(states))
    with (base / "upstream_derived/bootstrap_630.json").open(encoding="utf-8") as stream:
        cases = json.load(stream)["per_case_bootstrap"]
    assert len(cases) == 21 and sum(v["n_videos"] for v in cases) == 630
    for v in cases:
        ci = v["alpha_nls_ge1ms"]
        add("e", v["conc_level"].split("_")[0].lower(), v["n_carbon"], ci["point"],
            ci_lo=ci["ci95_lo"], ci_hi=ci["ci95_hi"], total=v["n_videos"])
    pd.DataFrame(rows).to_csv(DATA, index=False, float_format="%.15g")


def configure():
    mpl.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "mathtext.fontset": "dejavusans", "font.size": 7.4, "text.color": INK,
        "axes.labelcolor": INK, "axes.edgecolor": INK, "axes.labelsize": 7.5,
        "axes.labelpad": 2.5, "axes.spines.right": False, "axes.spines.top": False,
        "axes.linewidth": .60, "xtick.color": INK, "ytick.color": INK,
        "xtick.labelsize": 6.7, "ytick.labelsize": 6.7,
        "xtick.direction": "out", "ytick.direction": "out",
        "xtick.major.width": .6, "ytick.major.width": .6,
        "xtick.major.size": 2.2, "ytick.major.size": 2.2,
        "xtick.major.pad": 2, "ytick.major.pad": 2, "lines.linewidth": 1.15,
        "legend.frameon": False, "legend.fontsize": 6.5,
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
        "svg.hashsalt": "jfm-mainline-figure", "figure.facecolor": "white",
        "savefig.facecolor": "white",
    })


def heading(ax, letter, title):
    ax.text(0, 1.30, letter, transform=ax.transAxes, fontsize=10, fontweight="bold",
            va="baseline", ha="left")
    ax.annotate(title, xy=(0, 1.30), xycoords=ax.transAxes, xytext=(11,0),
                textcoords="offset points", ha="left", va="baseline",
                fontsize=8.1, fontweight="bold")


def key(ax, handles=None, columns=2):
    return ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0,1.07),
                     borderpad=0, borderaxespad=0, ncol=columns, handlelength=1.5,
                     columnspacing=.92, handletextpad=.42)


def get(d, series):
    return d[d.series == series].sort_values("x")


def geometry(ax, data):
    early, late = get(data, "t5"), get(data, "t50")
    assert np.all(np.diff(late.x)>0)
    ax.fill_between(late.x, -late.y/2, late.y/2, facecolor=PALE, linewidth=0)
    for df, colour, dash in ((early, SLATE, (0,(3,2.2))), (late, BLUE, "-")):
        for sign in (-1, 1):
            ax.plot(df.x, sign*df.y/2, color=colour, ls=dash, lw=1.15)
    ax.plot([0,2],[0,0], ls=":", color="#86969D", lw=.55, zorder=0)
    for x, height, text, colour, marker in [
            (.25, .62, "Thinned core", TEAL, "o"), (1.0, -.63, "Spreading front", RUST, "s")]:
        direction = np.sign(height)
        edge = np.interp(x, late.x, late.y)/2
        ax.plot([x,x], [direction*(edge+.04),height-direction*.10], color=colour, lw=.68)
        ax.plot(x, direction*edge, marker=marker, ms=3.4, mfc="white", mec=colour, mew=.85)
        ax.text(x if height>0 else x+.025, height, text, fontsize=7, color=colour,
                ha="center" if height>0 else "right",
                va="bottom" if height>0 else "top")
    ax.text(1.46,.06,"Thickness ridge", ha="center", fontsize=7.1, color=INK)
    ax.set(xlim=(0,2),ylim=(-1.08,1.08),xticks=[0,.5,1,1.5,2],yticks=[-1,0,1],
           xlabel=r"Radius, $r/r_f(t)$",ylabel=r"Height, $z/h_i$")
    key(ax, [Line2D([],[],color=SLATE,ls=(0,(3,2.2)),label="Early  ·  t̃ = 5"),
             Line2D([],[],color=BLUE,label="Late  ·  t̃ = 50")])
    ax.text(1,1.09,r"Cross-film diffusion time $\propto h^2/D_b$",ha="right",
            transform=ax.transAxes,fontsize=7.5)


def profiles(ax, data):
    for name, label, colour, marker, line in (
        ("core","Core",TEAL,"o","-"),("front","Front",RUST,"s","--")):
        df = get(data, name)
        ax.plot(df.x,df.y,line,color=colour,lw=1.4,label=label)
        ax.plot(df.x.iloc[-1],df.y.iloc[-1],marker=marker,ms=3.6,mfc="white",
                mec=colour,mew=.85,clip_on=False)
    ax.set(xlim=(0,.5),ylim=(.32,1.3),xticks=[0,.25,.5],yticks=[.4,.8,1.2],
           xlabel=r"Midplane to interface, $z/h$",ylabel=r"Concentration, $c/\bar{c}$")
    key(ax)


def recovery(ax, data):
    guide = np.geomspace(100,1e5,100)
    for name, label, expo, colour, symbol, line in [
        ("axisymmetric","Axisym. · 1/3",1/3,BLUE,"o","-"),
        ("planar","Planar · 3/7",3/7,RUST,"s","--")]:
        df = get(data,name)
        ref = df.loc[df.x==1e4,"y"].item()
        ax.plot(guide, ref*(guide/1e4)**expo, color=colour, ls=line, lw=.9)
        ax.plot(df.x,df.y,ls="none",marker=symbol,mfc="white",mec=colour,ms=4,
                mew=.9,label=label,zorder=3)
    ax.set(xscale="log",yscale="log",xlim=(65,1.5e5),ylim=(1.6,89),
           xticks=[1e2,1e3,1e4,1e5],xticklabels=["10²","10³","10⁴","10⁵"],
           yticks=[2,5,10,20,50],yticklabels=["2","5","10","20","50"],
           xlabel=r"Cross-film Péclet number, $Pe_\perp$",ylabel=r"Recovery time, $\tilde{t}_{\rm rec}$")
    ax.xaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_minor_locator(NullLocator())
    key(ax)


def validity(ax, data):
    d=data.sort_values("x")
    colours=["#BCD1D8","#BCD1D8","#BCD1D8",BLUE]
    ax.bar(d.x,d.y,.57,color=colours,edgecolor=[SLATE,SLATE,SLATE,BLUE],linewidth=.60)
    for v in d.itertuples():
        ax.text(v.x,v.y+3,f"{v.y:.0f}%", ha="center", va="bottom",fontsize=6.8,
                fontweight="bold" if v.series=="joint_range" else "normal")
    ax.set(xlim=(-.52,3.53),ylim=(0,83),yticks=[0,20,40,60,80],
           xticks=range(4),xticklabels=["Profile","Plug","History","All"],ylabel="States passing (%)")
    ax.text(0,1.09,"165 states · 11 matched pairs",transform=ax.transAxes,fontsize=6.5)
    ax.set_xlabel("Validity criterion")


def measurements(ax, data):
    for name, label, dx, marker, colour in [
            ("half","½×",-.20,"o",TEAL),("base","1×",0,"s",BLUE),
            ("double","2×",.20,"^",RUST)]:
        df = get(data, name)
        ax.errorbar(df.x+dx,df.y,yerr=np.vstack([df.y-df.ci_lo,df.ci_hi-df.y]),
                    fmt=marker,ms=2.8,mfc="white",mec=colour,mew=.65,
                    color=colour,elinewidth=.65,capsize=1.35,label=label)
    ax.axhline(.5,color=SLATE,ls=(0,(2.5,2)),lw=.7,zorder=0)
    ax.set(xlim=(7.45,14.55),ylim=(.115,.91),xticks=range(8,15),yticks=[.2,.4,.6,.8],
           xlabel="Surfactant carbon number",ylabel=r"Apparent front exponent, $\alpha$")
    key(ax,columns=3)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh-data", action="store_true")
    parser.add_argument("--archive",type=Path,default=ROOT)
    parser.add_argument("--audit-dir",type=Path)
    parser.add_argument("--audit-output",type=Path)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.refresh_data:
        extract(args.archive)
    configure()
    data=pd.read_csv(DATA if args.refresh_data else ROOT / "data/figure1_source.csv")
    fig=plt.figure(figsize=(183/25.4,115/25.4))
    gs=fig.add_gridspec(2,3,left=.078,right=.982,top=.854,bottom=.130,
                        wspace=.47,hspace=.85,height_ratios=[1.08,1])
    cells=[gs[0,:2],gs[0,2],gs[1,0],gs[1,1],gs[1,2]]
    titles=["Marangoni thinning of a free liquid sheet","Cross-film concentration",
            "Recovery scaling","Depth-averaged validity","Measured front exponents"]
    for letter, cell, title, draw in zip("abcde",cells,titles,
                                         [geometry,profiles,recovery,validity,measurements]):
        ax=fig.add_subplot(cell)
        ax.set_gid(letter)
        heading(ax,letter,title)
        draw(ax,data[data.panel==letter])
    if args.audit_dir:
        sys.path.insert(0,str(args.audit_dir.resolve()))
        from audit_panel_alignment import require_matplotlib_panel_alignment
        report = args.audit_output or HERE/"Fig1_alignment.json"
        require_matplotlib_panel_alignment(fig,json_out=report,strict=True,require_panel_labels=True)
    fig.savefig(OUT/(STEM+".svg"),metadata={"Date":None})
    fig.savefig(OUT/(STEM+".pdf"),metadata={"CreationDate":None})
    fig.savefig(OUT/(STEM+".png"),dpi=600)
    fig.savefig(OUT/(STEM+".tiff"),dpi=600,pil_kwargs={"compression":"tiff_lzw"})
    plt.close(fig)


if __name__=="__main__":
    main()
