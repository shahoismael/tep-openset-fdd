import sys, numpy as np, pandas as pd
sys.path.insert(0, "src")
from config import TEP_FILES, TEP_FEATURES, TEP_ONSET, DATA
from sklearn.model_selection import GroupShuffleSplit
W, S = 50, 25
OUT = DATA / "tep_extended" / "processed"; OUT.mkdir(parents=True, exist_ok=True)
def win(a, l):
    o = [a[i:i+W] for i in range(0, len(a)-W+1, S)]
    return (np.stack(o), np.full(len(o), l, int)) if o else (np.empty((0,W,a.shape[1])), np.empty((0,), int))
ff = pd.read_csv(TEP_FILES["faultfree_training"], usecols=["simulationRun","sample"]+TEP_FEATURES, nrows=60000)
fy = pd.read_csv(TEP_FILES["faulty_training"], usecols=["faultNumber","simulationRun","sample"]+TEP_FEATURES, nrows=350000)
Xs, ys, gs = [], [], []
for r, g in ff.groupby("simulationRun"):
    x, y = win(g.sort_values("sample")[TEP_FEATURES].to_numpy(np.float32), 0); Xs+=[x]; ys+=[y]; gs+=[np.full(len(y), f"ff{r}")]
on = TEP_ONSET["training"]
for (fn, r), g in fy.groupby(["faultNumber","simulationRun"]):
    g = g[g["sample"]>=on]; x, y = win(g.sort_values("sample")[TEP_FEATURES].to_numpy(np.float32), int(fn)); Xs+=[x]; ys+=[y]; gs+=[np.full(len(y), f"f{fn}_{r}")]
X = np.concatenate([a for a in Xs if len(a)]); y = np.concatenate([a for a in ys if len(a)]); Gg = np.concatenate([a for a in gs if len(a)])
d, te = next(GroupShuffleSplit(1, test_size=0.15, random_state=42).split(X, y, Gg))
tr, va = next(GroupShuffleSplit(1, test_size=0.18, random_state=42).split(X[d], y[d], Gg[d]))
Xtr, ytr = X[d][tr], y[d][tr]; Xva, yva = X[d][va], y[d][va]; Xte, yte = X[te], y[te]
m = Xtr.reshape(-1,52).mean(0); s = Xtr.reshape(-1,52).std(0)+1e-8
nz = lambda A: ((A-m)/s).astype(np.float32)
for nm, A in [("X_train",nz(Xtr)),("X_val",nz(Xva)),("X_test",nz(Xte))]: np.save(OUT/f"{nm}.npy", A)
for nm, A in [("y_train",ytr),("y_val",yva),("y_test",yte)]: np.save(OUT/f"{nm}.npy", A)
np.save(OUT/"scaler_mean.npy", m); np.save(OUT/"scaler_std.npy", s)
print("proc built:", Xtr.shape, "classes", np.unique(y).size, "faults", sorted(np.unique(y).tolist()))
