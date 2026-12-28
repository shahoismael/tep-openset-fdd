"""R11 - Supplementary Figure S3: streaming alarm rules, from saved results only (no training).

(a) mean detection delay vs time between false alarms for every rule; (b) delay per incipient and unknown
fault (EWMA, lambda = 0.2) against the chance delay.
Run:  python r11_streaming_figure.py
Out:  figures/figS3_streaming.png/.pdf
"""
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
R2 = HERE / "results_R2"; OUT = HERE / "figures"; OUT.mkdir(exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5,
                     "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5, "pdf.fonttype": 42,
                     "ps.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 300})
OI = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9", "#F0E442", "#000000"]
SEEDS = [42, 7, 123, 2024, 2025]; FINAL = "fixes_cnn_focal_sqrt_valsel_W50_s"
def save(fig, name):
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight"); fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight"); plt.close(fig)
    print("saved", OUT / name)

# ------------------------------------------------------------------ Fig S3
S = pd.read_csv(R2 / "r8_summary.csv", header=[0, 1], index_col=0)
PF = pd.read_csv(R2 / "r8_per_fault.csv", index_col=0)
lab = {"raw": "Single threshold", "3of3": "3-of-3", "ewma0.05": "EWMA λ=0.05", "ewma0.1": "EWMA λ=0.1",
       "ewma0.2": "EWMA λ=0.2", "ewma0.3": "EWMA λ=0.3", "cusum": "CUSUM*"}
col = {"raw": OI[0], "3of3": OI[3], "ewma0.05": OI[4], "ewma0.1": OI[5], "ewma0.2": OI[2], "ewma0.3": OI[1], "cusum": "0.5"}
mk = {"raw": "o", "3of3": "s", "ewma0.05": "v", "ewma0.1": "^", "ewma0.2": "D", "ewma0.3": "<", "cusum": "o"}
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw={"width_ratios": [1.15, 1]})
for r in lab:
    x, xs = S.loc[r, ("hours_per_false_alarm", "mean")], S.loc[r, ("hours_per_false_alarm", "std")]
    y, ys = S.loc[r, ("mean_delay", "mean")], S.loc[r, ("mean_delay", "std")]
    hollow = r == "cusum"
    ax[0].errorbar(x, y, xerr=xs, yerr=ys, fmt=mk[r], ms=5, color=col[r], mfc="white" if hollow else col[r],
                   capsize=2, lw=0.8, label=lab[r])
ax[0].legend(frameon=False, loc="center left", fontsize=6.5, bbox_to_anchor=(0.0, 0.62))
ax[0].set_xscale("log"); ax[0].set_xlabel("Hours between false alarms (fault-free test runs)")
ax[0].set_ylabel("Mean detection delay (min)"); ax[0].set_title("(a)", loc="left")
ax[0].text(0.02, 0.97, "*test false-alarm rate 0.14 vs budget 0.05", transform=ax[0].transAxes, fontsize=6.5,
           va="top", color="0.35")
faults = [3, 9, 15, 16, 17, 18]
PF.index = PF.index.astype(str)
d = [float(PF.loc[str(f), "ewma0.2"]) for f in faults]
null = S.loc["ewma0.2", ("null_delay", "mean")]
xb = np.arange(len(faults))
ax[1].bar(xb, d, 0.6, color=[OI[0]] * 3 + [OI[1]] * 3)
ax[1].axhline(null, ls="--", color="0.3", lw=1)
ax[1].text(len(faults) - 0.5, null * 1.02, f"chance delay ({null:.0f} min)", ha="right", va="bottom", fontsize=7)
for i, v in zip(xb, d): ax[1].text(i, v + 12, f"{v:.0f}", ha="center", fontsize=7)
ax[1].set_xticks(xb); ax[1].set_xticklabels([f"F{f}" for f in faults])
ax[1].set_ylabel("Delay, EWMA λ=0.2 (min)"); ax[1].set_title("(b)", loc="left")
ax[1].set_ylim(0, max(max(d), null) * 1.15)
ax[1].legend(handles=[plt.Rectangle((0, 0), 1, 1, color=OI[0]), plt.Rectangle((0, 0), 1, 1, color=OI[1])],
             labels=["Incipient", "Unknown"], loc="center left", bbox_to_anchor=(0.0, 0.5),
             frameon=False, fontsize=7)
fig.tight_layout(); save(fig, "figS3_streaming")
