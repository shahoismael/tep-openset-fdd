"""R10 - empirical coverage of split-conformal prediction sets for the final model. No training.

Uses the saved logits of the final model (fixes, validation-selected checkpoint, 5 seeds).
Calibration: known-class validation windows. Non-conformity of a window with label y: a = 1 - p_y.
q_hat = ceil((n+1)(1-eps))/n empirical quantile. Prediction set: {c : 1 - p_c <= q_hat}.
Reported on known test windows: coverage (true class in set), mean set size, share of singleton sets.
Reported on unknown test windows (faults 16-18): mean set size and share of empty sets.

Run:  python r10_conformal_coverage.py
Out:  results_R2/r10_conformal_coverage.csv
"""
import numpy as np, pandas as pd
from pathlib import Path
import r2_rerun as R

UNITS = R.OUT / "units"
SEEDS = [42, 7, 123, 2024, 2025]
EPS = (0.01, 0.05, 0.10)

def softmax(L):
    z = L - L.max(1, keepdims=True); e = np.exp(z); return e / e.sum(1, keepdims=True)

yte = np.load(R.PROC / "y_test.npy"); yval = np.load(R.PROC / "y_val.npy")
rows = []
for s in SEEDS:
    d = np.load(UNITS / f"fixes_cnn_focal_sqrt_valsel_W50_s{s}.npz")
    kcl = d["kcl"]; kmap = {c: i for i, c in enumerate(kcl)}
    Pv, Pt = softmax(d["Lval"].astype(np.float64)), softmax(d["Lte"].astype(np.float64))
    kv = np.isin(yval, kcl); kt = np.isin(yte, kcl); ut = np.isin(yte, R.UNKNOWN)
    yv_i = np.array([kmap[v] for v in yval[kv]]); yt_i = np.array([kmap[v] for v in yte[kt]])
    a = 1 - Pv[kv][np.arange(kv.sum()), yv_i]; n = len(a)
    for eps in EPS:
        k = int(np.ceil((n + 1) * (1 - eps)))
        q = np.sort(a)[min(k, n) - 1]
        Sk = (1 - Pt[kt]) <= q; Su = (1 - Pt[ut]) <= q
        rows.append({"seed": s, "eps": eps, "target": 1 - eps, "n_cal": n,
                     "coverage_known": float(Sk[np.arange(len(yt_i)), yt_i].mean()),
                     "set_size_known": float(Sk.sum(1).mean()), "singleton_known": float((Sk.sum(1) == 1).mean()),
                     "set_size_unknown": float(Su.sum(1).mean()), "empty_unknown": float((Su.sum(1) == 0).mean())})
df = pd.DataFrame(rows); df.to_csv(R.OUT / "r10_conformal_coverage.csv", index=False)
print(df.groupby("eps")[["target", "coverage_known", "set_size_known", "singleton_known",
                         "set_size_unknown", "empty_unknown"]].agg(["mean", "std"]).round(3).to_string())
