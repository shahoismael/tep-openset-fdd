"""R12 - Supplementary Table S4 (per-class precision/recall/F1, 18 known classes incl. normal) and
Supplementary Figure S4 (row-normalized confusion matrix) for the final model, from saved results.
Run:  python r12_perclass_confusion.py
Out:  results_R2/tableS4_perclass.csv, figures/figS4_confusion.png/.pdf
"""
import json
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent; R2 = HERE / "results_R2"; OUT = HERE / "figures"
SEEDS = [42, 7, 123, 2024, 2025]; FINAL = "fixes_cnn_focal_sqrt_valsel_W50_s"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "pdf.fonttype": 42, "savefig.dpi": 300})
J = [json.load(open(R2 / "units" / f"{FINAL}{s}.json")) for s in SEEDS]
Z = [np.load(R2 / "units" / f"{FINAL}{s}.npz") for s in SEEDS]
kcl = [int(c) for c in Z[0]["kcl"]]
rows = []
for c in kcl:
    r = {"class": "Normal" if c == 0 else f"Fault {c}"}
    for m in ("P", "R", "F1"):
        v = np.array([j[f"{m}_{c}"] for j in J]); r[f"{m}_mean"] = round(v.mean(), 3); r[f"{m}_std"] = round(v.std(ddof=1), 3)
    rows.append(r)
pd.DataFrame(rows).to_csv(R2 / "tableS4_perclass.csv", index=False)
print(pd.DataFrame(rows).to_string(index=False))
cm = sum(z["cm"].astype(float) for z in Z); cm = cm / cm.sum(1, keepdims=True)
fig, ax = plt.subplots(figsize=(6.2, 5.4))
im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
lab = ["N" if c == 0 else str(c) for c in kcl]
ax.set_xticks(range(len(kcl))); ax.set_xticklabels(lab); ax.set_yticks(range(len(kcl))); ax.set_yticklabels(lab)
ax.set_xlabel("Predicted class (argmax)"); ax.set_ylabel("True class")
for i in range(len(kcl)):
    for j in range(len(kcl)):
        if cm[i, j] >= 0.01:
            ax.text(j, i, f"{cm[i, j]:.2f}".lstrip("0"), ha="center", va="center", fontsize=5.5,
                    color="white" if cm[i, j] > 0.6 else "black")
fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03, label="Share of true-class windows (5 seeds pooled)")
fig.tight_layout(); fig.savefig(OUT / "figS4_confusion.png", bbox_inches="tight"); fig.savefig(OUT / "figS4_confusion.pdf", bbox_inches="tight")
print("saved", OUT / "figS4_confusion")
