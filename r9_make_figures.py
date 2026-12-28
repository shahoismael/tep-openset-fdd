"""R9 - main figures (Figures 1-5), from saved results only (no training).

Fig 1  (a) windows per class and split; (b) macro-F1 of all models on the canonical test split
Fig 2  detection operating characteristic of the final model, calibrated threshold and argmax points
Fig 3  (a) reliability diagram, (b) target vs achieved false-alarm rate, (c) false-alarm rate under simulated drift
Fig 4  open-set recognition: AUROC for three negative sets and the operating point
Fig 5  input-gradient attribution of the final model vs an untrained network

Run:  python r9_make_figures.py [--r2 <results_R2>] [--orig <results_original>] [--proc <processed>] [--out <dir>]
Out:  figures/fig1..fig5 .png (300 dpi) and .pdf
"""
import argparse, json, glob, os
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("--r2", default=str(HERE / "results_R2"))
ap.add_argument("--orig", default=str(HERE / "results_original"))
ap.add_argument("--proc", default=str(HERE / "data" / "tep_extended" / "processed"))
ap.add_argument("--out", default=str(HERE / "figures"))
A = ap.parse_args()
R2, ORIG, PROC, OUT = Path(A.r2), Path(A.orig), Path(A.proc), Path(A.out); OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5,
                     "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5, "pdf.fonttype": 42,
                     "ps.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 300})
OI = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9", "#F0E442", "#000000"]   # Okabe-Ito
UNK = [16, 17, 18]; FINAL = "fixes_cnn_focal_sqrt_valsel_W50_s"; SEEDS = [42, 7, 123, 2024, 2025]
units = {Path(p).stem: json.load(open(p)) for p in glob.glob(str(R2 / "units" / "*.json"))}
def save(fig, name):
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight"); fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight"); plt.close(fig)
    print("saved", OUT / name)
def softmax(L): e = np.exp(L - L.max(1, keepdims=True)); return e / e.sum(1, keepdims=True)
def group(prefix): return [u for n, u in units.items() if n.startswith(prefix)]

# ------------------------------------------------------------------ Fig 1
ytr, yval, yte = (np.load(PROC / f"y_{k}.npy") for k in ("train", "val", "test"))
cls = np.arange(21)
cnt = {k: np.array([(y == c).sum() for c in cls]) for k, y in (("Train", ytr), ("Validation", yval), ("Test", yte))}
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw={"width_ratios": [1.55, 1]})
w = 0.27
for i, (k, v) in enumerate(cnt.items()):
    ax[0].bar(cls + (i - 1) * w, v, w, label=k, color=OI[i], edgecolor="none")
for c in UNK: ax[0].axvspan(c - 0.45, c + 0.45, color="0.88", zorder=0)
ax[0].set_xticks(cls); ax[0].set_xticklabels(["N"] + [str(c) for c in cls[1:]], fontsize=6.5)
ax[0].set_xlabel("Class (N = normal)"); ax[0].set_ylabel("Windows"); ax[0].set_ylim(0, 2500)
ax[0].text(17, 1680, "unknown", ha="center", va="bottom", fontsize=6.3, color="0.25")
ax[0].legend(loc="upper left", ncol=3, frameon=False, fontsize=7, columnspacing=1.0, handlelength=1.4); ax[0].set_title("(a)", loc="left")
base = pd.read_csv(ORIG / "baselines_canonical_known.csv").set_index("model")["macro_f1"]
rows = [("PCA + nearest centroid", base["PCA+NearestCentroid"], 0), ("Linear SVM", base["LinearSVM"], 0),
        ("Random forest", base["RandomForest"], 0), ("Multilayer perceptron", base["MLP"], 0)]
def ms(pref):
    v = [u["macroF1_all18"] for u in group(pref)]; return (np.mean(v), np.std(v, ddof=1)) if v else (np.nan, 0)
for lab, pref in (("BiLSTM †", "baselines_bilstm"), ("2-D CNN, after Wu & Zhao †", "baselines_dcnn"),
                  ("1-D CNN (this work) †", "main_cnn"),
                  ("ResNet1D ‡", "baselines2_resnet1d"), ("InceptionTime ‡", "baselines2_inceptiontime"),
                  ("1-D CNN (this work) ‡", "fixes_cnn_focal_sqrt_valsel_")):
    m, s = ms(pref)
    if not np.isnan(m): rows.append((lab, m, s))
lab, m, s = zip(*rows); y = np.arange(len(lab))
col = [OI[7] if ("this work" in l and "‡" in l) else (OI[0] if v > 0 else "0.6") for l, v in zip(lab, s)]
ax[1].barh(y, m, xerr=s, color=col, height=0.62, error_kw={"elinewidth": 0.8, "capsize": 2})
for yi, mi, si in zip(y, m, s): ax[1].text(mi + si + 0.02, yi, f"{mi:.2f}", va="center", fontsize=7)
ax[1].set_yticks(y); ax[1].set_yticklabels(lab); ax[1].set_xlim(0, 1.12); ax[1].set_xlabel("Macro-F1, canonical test split")
ax[1].set_title("(b)", loc="left")
fig.tight_layout(); save(fig, "fig1_data_baselines")

# ------------------------------------------------------------------ Fig 2
meta = pd.read_csv(PROC / "test_meta.csv"); unk = np.isin(yte, UNK); nor = yte == 0; kf = ~unk & ~nor; kval = ~np.isin(yval, UNK)
grid = np.logspace(-3, 0, 200); curves = []; cal = []; argm = []
for s in SEEDS:
    z = np.load(R2 / "units" / f"{FINAL}{s}.npz"); kcl = z["kcl"]; c0 = list(kcl).index(0)
    st, sv = 1 - softmax(z["Lte"])[:, c0], 1 - softmax(z["Lval"])[:, c0]
    thr_all = np.unique(np.concatenate([st[nor], [np.inf]]))
    far = np.array([(st[nor] >= t).mean() for t in thr_all]); fdr = np.array([(st[kf] >= t).mean() for t in thr_all])
    o = np.argsort(far); curves.append(np.interp(grid, far[o], fdr[o]))
    t = np.quantile(sv[yval == 0], 0.95); cal.append(((st[nor] >= t).mean(), (st[kf] >= t).mean()))
    pred = kcl[z["Lte"].argmax(1)]; argm.append(((pred[nor] != 0).mean(), (pred[kf] != 0).mean()))
C = np.array(curves); cal = np.array(cal); argm = np.array(argm)
fig, ax = plt.subplots(figsize=(4.2, 3.1))
ax.fill_between(grid, C.min(0), C.max(0), color=OI[0], alpha=0.18, lw=0, label="Range over 5 seeds")
ax.plot(grid, C.mean(0), color=OI[0], lw=1.6, label="Mean FDR–FAR curve")
ax.scatter(cal[:, 0], cal[:, 1], s=28, marker="o", color=OI[2], edgecolor="k", lw=0.5, zorder=3,
           label=f"Validation-calibrated (β = 0.05): FAR {cal[:,0].mean():.3f}, FDR {cal[:,1].mean():.3f}")
ax.scatter(argm[:, 0], argm[:, 1], s=34, marker="X", color=OI[3], edgecolor="k", lw=0.5, zorder=3,
           label=f"Argmax rule: FAR {argm[:,0].min():.2f}–{argm[:,0].max():.2f}")
ax.axvline(0.05, color="0.5", ls=":", lw=0.9)
ax.set_xscale("log"); ax.set_xlim(1e-3, 1); ax.set_ylim(0.8, 1.0)
ax.set_xlabel("False-alarm rate (normal test windows)"); ax.set_ylabel("Fault-detection rate (known faults)")
leg = ax.legend(loc="lower right", frameon=True, framealpha=1, edgecolor="none", fontsize=6.8)
fig.tight_layout(); save(fig, "fig2_operating_point")

# ------------------------------------------------------------------ Fig 3 (calibration and drift)
J = [json.load(open(R2 / "units" / f"{FINAL}{s}.json")) for s in SEEDS]
Z = [np.load(R2 / "units" / f"{FINAL}{s}.npz") for s in SEEDS]
def pool(key):
    agg = {}                                       # bin lower edge -> [sum conf*n, sum acc*n, n]
    for z in Z:                                    # rows: (lo, hi, conf, acc, n); only non-empty bins saved
        for lo, hi, c, a, n in z[key]:
            k = round(float(lo), 4); s = agg.setdefault(k, [0.0, 0.0, 0.0])
            s[0] += c * n; s[1] += a * n; s[2] += n
    ks = sorted(agg); n = np.array([agg[k][2] for k in ks])
    return np.array([agg[k][0] for k in ks]) / n, np.array([agg[k][1] for k in ks]) / n, n
fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.5))
for key, c, nm, e in (("rel", OI[1], "Before", "ECE"), ("rel_T", OI[0], "After scaling", "ECE_T")):
    conf, acc, n = pool(key); m = n >= 50          # drop near-empty bins (fewer than 50 windows over 5 seeds)
    ece = np.mean([j[e] for j in J])
    ax[0].plot(conf[m], acc[m], "o-", ms=3, color=c, label=f"{nm}\nECE {ece:.3f}")
ax[0].plot([0, 1], [0, 1], ls="--", color="0.6", lw=0.8)
ax[0].set_xlabel("Confidence"); ax[0].set_ylabel("Accuracy"); ax[0].set_title("(a)", loc="left")
ax[0].legend(frameon=False, loc="lower right", fontsize=6.3, handlelength=1.4, borderaxespad=0.2); ax[0].set_xlim(0, 1); ax[0].set_ylim(0, 1)
bs = [0.01, 0.02, 0.05, 0.1]
far = np.array([[j[f"FAR_b{b}"] for b in bs] for j in J])
ax[1].errorbar(bs, far.mean(0), yerr=far.std(0, ddof=1), fmt="o-", color=OI[0], capsize=2, ms=4, lw=1)
ax[1].plot([0, 0.11], [0, 0.11], ls="--", color="0.6", lw=0.8)
ax[1].set_xlabel("Target false-alarm rate β"); ax[1].set_ylabel("Test false-alarm rate"); ax[1].set_title("(b)", loc="left")
ax[1].set_xlim(0, 0.11); ax[1].set_ylim(0, 0.13)
kinds = [("FAR_b0.05", "No\ndrift"), ("drift_gain1.1_FAR", "Gain\n×1.1"), ("drift_noise0.1_FAR", "Noise\nσ=0.1"),
         ("drift_noise0.3_FAR", "Noise\nσ=0.3"), ("drift_bias0.5x5_FAR", "Bias\n+0.5")]
v = np.array([[j[k] for k, _ in kinds] for j in J])
ax[2].bar(range(len(kinds)), v.mean(0), 0.6, yerr=v.std(0, ddof=1), capsize=2,
          color=[OI[2]] + [OI[3]] * (len(kinds) - 1))
ax[2].axhline(0.05, ls="--", color="0.3", lw=1); ax[2].text(0, 0.09, "budget\n0.05", ha="center", va="bottom", fontsize=6)
ax[2].set_xticks(range(len(kinds))); ax[2].set_xticklabels([n for _, n in kinds], fontsize=6.8)
ax[2].set_ylabel("Test false-alarm rate\n(τ fixed)"); ax[2].set_title("(c)", loc="left"); ax[2].set_ylim(0, 1.08)
fig.tight_layout(); save(fig, "fig3_calibration_drift")

# ------------------------------------------------------------------ Fig 4 (open set)
fin = group("fixes_cnn_focal_sqrt_valsel_W50")
scores = [("MSP / conformal", "MSP"), ("Entropy", "Entropy"), ("Energy", "Energy"), ("Mahalanobis", "Mahalanobis"), ("KNN (k = 5)", "KNN")]
negs = [("vs known faults", "vsKnownFaults"), ("vs normal", "vsNormal"), ("vs all known", "vsAllKnown")]
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8), gridspec_kw={"width_ratios": [1.6, 1]})
x = np.arange(len(scores)); w = 0.26
for j, (nl, nk) in enumerate(negs):
    v = np.array([[u[f"OS_{sk}_{nk}_AUROC"] for u in fin] for _, sk in scores])
    ax[0].bar(x + (j - 1) * w, v.mean(1), w, yerr=v.std(1, ddof=1), color=OI[j], label=nl, error_kw={"elinewidth": 0.7, "capsize": 1.5})
ax[0].axhline(0.5, color="k", ls="--", lw=0.8); ax[0].text(-0.45, 0.52, "chance", ha="left", fontsize=7)
ax[0].set_xticks(x); ax[0].set_xticklabels([s for s, _ in scores], rotation=20, ha="right")
ax[0].set_ylim(0, 1.22); ax[0].set_yticks(np.arange(0, 1.01, 0.2)); ax[0].set_ylabel("AUROC, unknown faults 16–18")
ax[0].legend(frameon=False, ncol=3, loc="upper left", fontsize=7); ax[0].set_title("(a)", loc="left")
tpr = np.array([[u[f"OS_{sk}_TPRunk_valthr"] for u in fin] for _, sk in scores])
fpr = np.array([[u[f"OS_{sk}_FPRknownfault_valthr"] for u in fin] for _, sk in scores])
ax[1].bar(x - 0.19, tpr.mean(1), 0.38, yerr=tpr.std(1, ddof=1), color=OI[2], label="Unknown windows flagged",
          error_kw={"elinewidth": 0.7, "capsize": 1.5})
ax[1].bar(x + 0.19, fpr.mean(1), 0.38, yerr=fpr.std(1, ddof=1), color="0.6", label="Known-fault windows flagged",
          error_kw={"elinewidth": 0.7, "capsize": 1.5})
ax[1].set_xticks(x); ax[1].set_xticklabels([s.split(" ")[0] for s, _ in scores], rotation=30, ha="right")
ax[1].set_ylim(0, 1.0); ax[1].set_ylabel("Fraction at validation threshold")
ax[1].legend(frameon=False, loc="upper left", fontsize=6.8); ax[1].set_title("(b)", loc="left")
fig.tight_layout(); save(fig, "fig4_openset")

# ------------------------------------------------------------------ Fig 5 (attribution)
TEP = [f"xmeas_{i}" for i in range(1, 42)] + [f"xmv_{i}" for i in range(1, 12)]
z = np.load(R2 / "units" / f"{FINAL}42.npz"); st = z["sal_trained"] / z["sal_trained"].sum(); sr = z["sal_random"] / z["sal_random"].sum()
o = np.argsort(-st)[:10]; y = np.arange(len(o))[::-1]
rho = units[f"{FINAL}42"]["attr_spearman_trained_vs_random"]
fig, ax = plt.subplots(figsize=(4.2, 3.1))
ax.barh(y + 0.19, st[o], 0.38, color=OI[0], label="Trained network")
ax.barh(y - 0.19, sr[o], 0.38, color="0.65", label=f"Random network (rank corr. ρ = {rho:.2f})".replace("-0", "−0"))
ax.axvline(1 / 52, color="k", ls=":", lw=0.8); ax.text(1 / 52 + 0.002, y[-1] - 0.6, "uniform", fontsize=6.5)
ax.set_yticks(y); ax.set_yticklabels([TEP[i] for i in o]); ax.set_xlabel("Share of total input-gradient attribution")
ax.legend(frameon=False, loc="lower right", fontsize=6.8)
fig.tight_layout(); save(fig, "fig5_attribution")
