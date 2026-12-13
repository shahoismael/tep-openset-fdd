import sys, numpy as np, pandas as pd
sys.path.insert(0, "src")
from config import TEP_FILES, TEP_FEATURES, TEP_ONSET
from sklearn.model_selection import GroupShuffleSplit
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
W, S = 50, 25
def win(a, l):
    o = [a[i:i+W] for i in range(0, len(a)-W+1, S)]
    return (np.stack(o), np.full(len(o), l, int)) if o else (np.empty((0,W,a.shape[1])), np.empty((0,), int))
ff = pd.read_csv(TEP_FILES["faultfree_training"], usecols=["simulationRun","sample"]+TEP_FEATURES, nrows=80000)
fy = pd.read_csv(TEP_FILES["faulty_training"], usecols=["faultNumber","simulationRun","sample"]+TEP_FEATURES, nrows=400000)
Xs, ys, gs = [], [], []
for r, g in ff.groupby("simulationRun"):
    x, y = win(g.sort_values("sample")[TEP_FEATURES].to_numpy(np.float32), 0); Xs+=[x]; ys+=[y]; gs+=[np.full(len(y), f"ff{r}")]
on = TEP_ONSET["training"]
for (fn, r), g in fy.groupby(["faultNumber","simulationRun"]):
    g = g[g["sample"]>=on]; x, y = win(g.sort_values("sample")[TEP_FEATURES].to_numpy(np.float32), int(fn)); Xs+=[x]; ys+=[y]; gs+=[np.full(len(y), f"f{fn}_{r}")]
X = np.concatenate([a for a in Xs if len(a)]); y = np.concatenate([a for a in ys if len(a)]); Gg = np.concatenate([a for a in gs if len(a)])
tr, te = next(GroupShuffleSplit(1, test_size=0.3, random_state=42).split(X, y, Gg))
m = X[tr].reshape(-1,52).mean(0); s = X[tr].reshape(-1,52).std(0)+1e-8
Xtr = ((X[tr]-m)/s).reshape(len(tr),-1); Xte = ((X[te]-m)/s).reshape(len(te),-1)
leak = len(set(Gg[tr]) & set(Gg[te]))
from sklearn.decomposition import PCA
pca = PCA(n_components=30, random_state=42).fit(Xtr)
Xtr, Xte = pca.transform(Xtr), pca.transform(Xte)
rf = RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=42).fit(Xtr, y[tr])
p = rf.predict(Xte)
with open("results/_smoke.txt","w") as f:
    f.write(f"windows {X.shape} classes {np.unique(y).size} train {len(tr)} test {len(te)}\n")
    f.write(f"leak_groups {leak} (0=OK)\n")
    f.write("RandomForest acc=%.4f macroF1=%.4f\n" % (accuracy_score(y[te],p), f1_score(y[te],p,average='macro',zero_division=0)))
print("done")
