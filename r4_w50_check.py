"""R4 - consistency check: are the published processed W=50 arrays identical to a fresh
rebuild from the raw CSVs with the same loader (the way the W=25 / W=100 caches were built)?

Reason: W=25 and W=100 (fresh rebuilds) give normal recall 1.000 and FDR 1.000, while the
processed W=50 data give 0.92 / 0.92. That non-monotonic jump needs an explanation before
any window-length result is used.

Run:  python r4_w50_check.py      (reads raw CSVs once, ~5-10 min; no training)
Out:  results_R2\cache\W50\ (fresh rebuild) + printed comparison, results_R2\r4_w50_check.json
"""
import json, numpy as np, pandas as pd
from pathlib import Path
import r2_rerun as R

PROC = R.PROC
R.build_window_cache(50)
C = R.CACHE / "W50"
out = {}
for k in ("y_train", "y_val", "y_test"):
    a, b = np.load(PROC / f"{k}.npy"), np.load(C / f"{k}.npy")
    out[k] = {"processed_n": int(len(a)), "rebuild_n": int(len(b)),
              "identical": bool(len(a) == len(b) and np.array_equal(a, b))}
for k in ("X_train", "X_val", "X_test"):
    a, b = np.load(PROC / f"{k}.npy", mmap_mode="r"), np.load(C / f"{k}.npy", mmap_mode="r")
    if a.shape != b.shape:
        out[k] = {"processed_shape": list(a.shape), "rebuild_shape": list(b.shape), "identical": False}
        continue
    md = 0.0
    for i in range(0, len(a), 2000):
        md = max(md, float(np.max(np.abs(np.asarray(a[i:i + 2000]) - np.asarray(b[i:i + 2000])))))
    out[k] = {"shape": list(a.shape), "max_abs_diff": md, "identical": md < 1e-5}
for k, f in (("mean", "scaler_mean"), ("std", "scaler_std")):
    a, b = np.load(PROC / f"{f}.npy"), np.load(C / f"{k}.npy")
    out[k] = {"max_abs_diff": float(np.max(np.abs(a - b)))}
ma, mb = pd.read_csv(PROC / "test_meta.csv"), pd.read_csv(C / "test_meta.csv")
out["test_meta_identical"] = bool(ma.shape == mb.shape and (ma.values == mb.values).all())
# per-class mean of the first window feature block, normal vs fault 3 (artefact probe)
yt = np.load(C / "y_test.npy"); Xt = np.load(C / "X_test.npy", mmap_mode="r")
def cls_mean(c): return np.asarray(Xt[np.where(yt == c)[0][:300]]).mean((0, 1))
d03 = np.abs(cls_mean(0) - cls_mean(3))
out["rebuild_normal_vs_fault3_top_vars"] = {int(i): float(d03[i]) for i in np.argsort(-d03)[:5]}
print(json.dumps(out, indent=1))
(R.OUT / "r4_w50_check.json").write_text(json.dumps(out, indent=1))
