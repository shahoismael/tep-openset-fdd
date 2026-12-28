"""R13 - conceptual schematics: Supplementary Figures S1 (overconfidence) and S2 (architecture). No data are used.

Run:  python r13_schematics.py
Out:  figures/figS1_overconfidence.png/.pdf, figures/figS2_architecture.png/.pdf
"""
from pathlib import Path
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT = Path(__file__).resolve().parent / "figures"; OUT.mkdir(exist_ok=True)
BLUE, ORANGE, GREEN, GREY = "#0072B2", "#E69F00", "#009E73", "#999999"

# ------------------------------------------------------------------ Fig S1
with plt.rc_context({"font.size": 11, "axes.titlesize": 12, "axes.labelsize": 11, "axes.spines.top": False,
                     "axes.spines.right": False, "font.family": "DejaVu Sans"}):
    rng = np.random.default_rng(0)
    x = np.linspace(0, 1, 200)                      # normalized drift from training manifold
    softmax_conf = 0.97 - 0.05 * x + rng.normal(0, 0.01, x.size)   # stays high (wrong)
    correct = 1 / (1 + np.exp(12 * (x - 0.35)))     # accuracy collapses as input drifts
    uncertainty = 1 / (1 + np.exp(-10 * (x - 0.5))) # uncertainty-aware score rises

    fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
    ax[0].plot(x, softmax_conf, color=BLUE, lw=2.4, label="softmax confidence")
    ax[0].plot(x, correct, color=GREY, lw=2.0, ls="--", label="actual correctness")
    ax[0].fill_between(x, correct, softmax_conf, where=softmax_conf > correct,
                       color=ORANGE, alpha=0.25, label="overconfidence gap")
    ax[0].set_title("Softmax classifier")
    ax[0].set_xlabel("input drift from training distribution")
    ax[0].set_ylabel("confidence / correctness")
    ax[0].set_ylim(0, 1.05); ax[0].legend(fontsize=8, loc="lower left")

    ax[1].plot(x, uncertainty, color=GREEN, lw=2.4, label="uncertainty score")
    ax[1].axvline(0.5, color=GREY, ls=":", lw=1.2)
    ax[1].text(0.52, 0.08, "leaves training manifold", fontsize=8, color=GREY)
    ax[1].set_title("Uncertainty-aware model")
    ax[1].set_xlabel("input drift from training distribution")
    ax[1].set_ylabel("uncertainty")
    ax[1].set_ylim(0, 1.05); ax[1].legend(fontsize=8, loc="upper left")
    fig.suptitle("Conceptual schematic (illustrative, not measured)", fontsize=9, style="italic", y=1.02)
    fig.tight_layout()
    for ext in ("png", "pdf"): fig.savefig(OUT / f"figS1_overconfidence.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)

# ------------------------------------------------------------------ Fig S2
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "pdf.fonttype": 42, "savefig.dpi": 300})
OI=["#0072B2","#E69F00","#009E73","#D55E00","#CC79A7","#56B4E9"]
fig,ax=plt.subplots(figsize=(7.2,3.4)); ax.set_xlim(0,100); ax.set_ylim(0,48); ax.axis("off")
def box(x,y,w,h,txt,fc,ec="0.25",fs=7.4,bold=False):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.4,rounding_size=1.2",fc=fc,ec=ec,lw=0.9))
    ax.text(x+w/2,y+h/2,txt,ha="center",va="center",fontsize=fs,fontweight="bold" if bold else "normal",linespacing=1.25)
def arr(x1,y1,x2,y2,c="0.25",ls="-"):
    ax.annotate("",xy=(x2,y2),xytext=(x1,y1),arrowprops=dict(arrowstyle="-|>",color=c,lw=0.9,ls=ls,shrinkA=0,shrinkB=0))
yc=24
box(1,yc-5,13,10,"Input\nwindow $X$\n$(W \\times d)$","#F2F2F2")
box(17,yc-5,14,10,"Conv 64\nReLU, BN\nMaxPool","#DCEBF7")
box(35,yc-5,13,10,"Conv 128\nReLU\nGAP","#DCEBF7")
box(52,yc-5,11,10,"Features\n$h$ (128)","#D9F0E6",bold=True)
arr(14.4,yc,16.6,yc); arr(31.4,yc,34.6,yc); arr(48.4,yc,51.6,yc)
# heads
hx,hw,hh=69,30,9.0
H=[(39.5,"Diagnosis\nsoftmax over 18 known classes",OI[0]),
   (28.5,"Threshold-calibrated detection\n$s = 1-p_{\\mathrm{normal}} \\geq \\tau$\nτ from validation, β = 0.05",OI[2]),
   (17.5,"Rejection of unknown faults\nMahalanobis or nearest-neighbour\ndistance on $h$",OI[1]),
   (6.5,"Attribution\ngradient of the predicted-class\nlogit with respect to the input",OI[4])]
for y,t,c in H: box(hx,y-hh/2,hw,hh,t,"white",ec=c,fs=6.8)
# logits node
box(57.5,34.5,6.5,5,"logits\n$z$","#FFF6E0",fs=6.8)
arr(57.5,29.4,59.5,34.1)           # h -> logits
arr(64.4,38.0,68.6,39.5); arr(64.4,36.0,68.6,29.5)   # logits -> diagnosis, detection
arr(63.4,yc-1,68.6,18.0)           # h -> rejection
arr(68.6,6.5,7.5,6.5,c=OI[4],ls="--"); arr(7.5,6.5,7.5,18.6,c=OI[4],ls="--")   # attribution back to input
ax.text(38,7.6,"gradient with respect to the input",ha="center",fontsize=6.6,color="0.3")
fig.savefig(OUT / "figS2_architecture.png",bbox_inches="tight"); fig.savefig(OUT / "figS2_architecture.pdf",bbox_inches="tight")
