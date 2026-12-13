"""R1 Step 1 - re-analysis of saved step09 arrays (no retraining).

Open-set AUROC with three negative sets + operating point + detection of unknown faults
Detection delay measured at window CLOSE (causal) vs window START (as published)
Also: class counts per split and a test-set sanity check of the saved arrays.

Run:  python r1_reanalysis.py
Out:  results_R1\r1_openset_3way.csv, r1_unknown_detection.csv, r1_delay.csv, r1_class_counts.csv
"""
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

HERE = Path(__file__).resolve().parent
RES = HERE / "results_original"
PROC = Path(__file__).resolve().parent / "data" / "tep_extended" / "processed"
OUT = HERE / "results_R1"; OUT.mkdir(exist_ok=True)
W, ONSET, MIN_PER_SAMPLE = 50, 160, 3
UNKNOWN = [16, 17, 18]

# ---------------- load ----------------
yte = np.load(PROC / "y_test.npy"); ytr = np.load(PROC / "y_train.npy"); yval = np.load(PROC / "y_val.npy")
meta = pd.read_csv(PROC / "test_meta.csv")
fs   = np.load(RES / "arr_fault_score.npy"); thr = float(np.load(RES / "arr_thr.npy")[0])
maha = np.load(RES / "arr_maha.npy"); energy = np.load(RES / "arr_energy.npy"); ent = np.load(RES / "arr_entropy.npy")
assert len(yte) == len(fs) == len(meta) == len(maha), "array/label length mismatch"

# ---------------- class counts ----------------
cc = pd.DataFrame({s: pd.Series(y).value_counts().sort_index() for s, y in
                   [("train", ytr), ("val", yval), ("test", yte)]}).fillna(0).astype(int)
cc.index.name = "class"; cc.to_csv(OUT / "r1_class_counts.csv")
print("Class counts (windows):\n", cc.T.to_string())
print(f"normal share: train {np.mean(ytr==0):.3f}  test {np.mean(yte==0):.3f}")

# ---------------- Open-set, three negative sets ----------------
unk = np.isin(yte, UNKNOWN); nor = yte == 0; kfault = (~unk) & (~nor)
scores = {"Mahalanobis": maha, "Energy": energy, "Entropy": ent}
negs = {"(i) vs known faults": kfault, "(ii) vs normal": nor, "(iii) vs all known": kfault | nor}
rows = []
for sname, s in scores.items():
    for nname, neg in negs.items():
        m = unk | neg; y = unk[m].astype(int); x = s[m]
        auc = roc_auc_score(y, x)
        fpr, tpr, _ = roc_curve(y, x)
        tpr5 = float(np.interp(0.05, fpr, tpr))  # unknown windows flagged at 5% false-unknown on negatives
        rows.append({"score": sname, "negatives": nname, "AUROC": round(auc, 3), "TPR@FPR5%": round(tpr5, 3),
                     "n_unknown": int(y.sum()), "n_negative": int((1 - y).sum())})
os3 = pd.DataFrame(rows); os3.to_csv(OUT / "r1_openset_3way.csv", index=False)
print("\nOpen-set (single seed, step09 arrays):\n", os3.to_string(index=False))
print("NOTE: MSP not saved in step09 arrays; MSP/conformal recomputed in Step 2.")

# ---------------- detection of unknown faults 16-18 ----------------
det = [{"fault": f, "detected_frac(score>=thr)": round(float(np.mean(fs[yte == f] >= thr)), 3),
        "n_windows": int((yte == f).sum())} for f in UNKNOWN]
det.append({"fault": "16-18 pooled", "detected_frac(score>=thr)": round(float(np.mean(fs[unk] >= thr)), 3),
            "n_windows": int(unk.sum())})
det.append({"fault": "known faults (FDR)", "detected_frac(score>=thr)": round(float(np.mean(fs[kfault] >= thr)), 3),
            "n_windows": int(kfault.sum())})
det.append({"fault": "normal (FAR)", "detected_frac(score>=thr)": round(float(np.mean(fs[nor] >= thr)), 3),
            "n_windows": int(nor.sum())})
dd = pd.DataFrame(det); dd.to_csv(OUT / "r1_unknown_detection.csv", index=False)
print("\nDetection at calibrated threshold:\n", dd.to_string(index=False))

# ---------------- delay at window start vs window close ----------------
rows = []; first_starts = []
for f in sorted(set(yte[kfault])):
    sub = meta[(meta["fault"] == f)]
    nrun = 0; ndet = 0; d_start = []; d_close = []
    for run, g in sub.groupby("run"):
        nrun += 1
        idx = g.index.values
        hit = idx[fs[idx] >= thr]
        first_starts.append(int(g["start"].min()))
        if len(hit):
            ndet += 1
            st = int(meta.loc[hit[0], "start"])
            d_start.append(max(0, st - ONSET))
            d_close.append(max(0, st + W - 1 - ONSET))
    rows.append({"fault": f, "runs": nrun, "runs_detected": ndet,
                 "delay_start_min": round(np.mean(d_start) * MIN_PER_SAMPLE, 1) if d_start else np.nan,
                 "delay_close_min": round(np.mean(d_close) * MIN_PER_SAMPLE, 1) if d_close else np.nan})
dl = pd.DataFrame(rows)
tot_det = dl["runs_detected"].sum()
wmean = lambda c: round(float(np.nansum(dl[c] * dl["runs_detected"]) / tot_det), 1)
dl.loc[len(dl)] = {"fault": "ALL (run-weighted)", "runs": dl["runs"].sum(), "runs_detected": tot_det,
                   "delay_start_min": wmean("delay_start_min"), "delay_close_min": wmean("delay_close_min")}
dl.to_csv(OUT / "r1_delay.csv", index=False)
print("\nDelay (minutes):\n", dl.to_string(index=False))
print(f"\nFirst window start in faulty test runs (min over runs): {min(first_starts)}  "
      f"(published delay assumed onset={ONSET})")
print("\nR1 Step 1 done. Outputs in", OUT)
