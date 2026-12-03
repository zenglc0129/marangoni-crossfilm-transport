"""Figure 2. Geometries and profile amplitudes are schematic."""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

from style import configure, save

INK = "#202020"
BLUE = "#246286"
RUST = "#A94C24"
TEAL = "#276C61"
GREY = "#647078"


def arrow(ax, a, b, colour=INK, both=False, size=9):
    ax.annotate("", xy=b, xytext=a, arrowprops={
        "arrowstyle": "<->" if both else "-|>", "mutation_scale": size,
        "lw": 0.85, "color": colour, "shrinkA": 0, "shrinkB": 0,
    })


def geometry():
    fig = plt.figure(figsize=(7.0, 2.88))
    fig.subplots_adjust(left=0.032, right=0.983, top=0.875, bottom=0.21, wspace=0.32)
    left, right = fig.subplots(1, 2, gridspec_kw={"width_ratios": [1.65, 1]})
    left.set(xlim=(-0.07, 1.44), ylim=(-0.55, 0.77))
    left.axis("off")
    left.set_title("(a)  Sheet cross-section", loc="left", pad=9)
    right.set_title("(b)  Cross-film profiles", loc="left", pad=9)

    r = np.linspace(0, 1.42, 500)
    half = 0.055 + 0.035*r**2 + 0.16/(1+np.exp(-(r-1.04)/0.047))
    half += 0.215*np.exp(-((r-0.99)/0.10)**2)
    # The far-field sheet returns to a constant thickness.
    half -= 0.035*np.maximum(0, r*r - 1.16**2)
    left.fill_between(r, -half, half, color="#DFEAF0", lw=0)
    for cond, colour in ((r <= 0.72, "#B9DAD4"), ((r > 0.80) & (r < 1.11), "#EBC9AF")):
        left.fill_between(r, -half, half, where=cond, interpolate=True, color=colour, lw=0)
    for sign in (-1, 1):
        left.plot(r, sign*half, color=BLUE, lw=1.35)
    left.plot([0,1.42],[0,0], color=GREY, ls=":", lw=0.7)
    left.plot([0,0],[-0.39,0.49],color=INK,lw=0.7)
    arrow(left, (0,0.46), (0,0.58), size=7)
    left.text(-0.01,0.62,r"$z$", ha="center",fontsize=10)
    left.text(0.09,-0.117,r"$z=0$",fontsize=8.6,color=GREY, va="top")
    left.text(0.43,0.40,"Marangoni stress",ha="center",color=RUST,fontsize=9)
    for x in (0.13,0.34,0.55):
        y=float(np.interp(x,r,half))+0.06
        arrow(left,(x,y),(x+0.145,y+0.006),RUST,size=8)
    arrow(left,(1.32,-half[-1]+0.012),(1.32,half[-1]-0.012),both=True,size=7)
    left.text(1.31,0.43,r"$h\to h_i$",ha="center",fontsize=9)
    left.annotate("Stratified rim",xy=(0.99,0.34),xytext=(0.98,0.60),ha="center",
                  color=RUST,fontsize=9,arrowprops=dict(arrowstyle="-",color=RUST,lw=0.7))
    left.plot([0,0.72],[-0.28,-0.28],color=TEAL,lw=0.8)
    for x in (0,0.72):
        left.plot([x,x],[-0.30,-0.24],color=TEAL,lw=0.8)
    left.text(0.36,-0.34,"Homogenised core",ha="center",va="top",color=TEAL,fontsize=9)
    left.plot([0.72,0.72],[-0.23,-0.095],ls=":",color=TEAL,lw=0.65)
    left.text(0.72,-0.49,r"$R_{\rm PDE}$",ha="center",fontsize=9)
    left.text(1.0,-0.49,r"$r_f$",ha="center",fontsize=9)
    left.plot([1,1],[-0.40,-0.31],ls=":",color=RUST,lw=0.65)
    arrow(left,(1.18,-0.46),(1.41,-0.46),size=7)
    left.text(1.41,-0.54,r"$r$",ha="right",fontsize=10)
    s = np.linspace(-0.5,0.5,151)
    basis = s*s-1/12
    u = 0.34+1.21*basis
    c = 0.80-1.03*basis
    right.set(xlim=(0.12,0.98),ylim=(-0.51,0.51),yticks=[-0.5,0,0.5],
              yticklabels=[r"$-1/2$","0",r"$1/2$"],xticks=[],ylabel=r"$s=z/h$")
    right.set_xlabel("Profile amplitude (schematic)",labelpad=6,fontsize=9)
    right.plot(u,s,color=RUST,lw=1.5,label=r"$u(s)$")
    right.plot(c,s,color=BLUE,lw=1.5,ls="--",label=r"$\hat c(s)$")
    right.axhline(0,color=GREY,ls=":",lw=0.65)
    for y in [-0.5,0.5]:
        right.axhline(y,color=INK,lw=0.7)
    right.spines["bottom"].set_visible(False)
    right.legend(loc="center",bbox_to_anchor=(0.53,0.68),ncol=1,frameon=True,facecolor="white",
                 edgecolor="none",borderpad=0.15,handlelength=1.25,fontsize=8.4)
    fig.text(0.035,0.05,r"$u=\bar{u}+U_2(s^2-1/12)$",fontsize=9.6)
    fig.text(0.465,0.05,r"$\hat{c}\simeq\bar{c}-q_w(s^2-1/12)$",fontsize=9.6)
    return fig


if __name__ == "__main__":
    configure()
    fig = geometry()
    save(fig, "Fig2")
    plt.close(fig)
