"""Main experiment runner (resumable).

Safe against power loss / shutdown:
  * work is split into units (one model x one seed); a finished unit writes units/<name>.json
    and is skipped on the next start
  * training saves a checkpoint after EVERY epoch (ckpt/<name>.pt) and resumes from it
  * every file is written to a temp name first and then renamed (no half-written files)
  * data caches (window lengths, stride-1 stream) are built once and reused
Just run the same command again after an interruption.

Run:   python r2_rerun.py                      (all groups, priority order)
       python r2_rerun.py --groups main        (one group; groups: main,ablation,baselines,imbalance,window)
       python r2_rerun.py --aggregate          (only rebuild summary tables from finished units)
Out:   results_R2\  (units\, models\, ckpt\, cache\, summary_*.csv, r2_log.txt)

Analyses:
- per-class P/R/F1 incl. normal, confusion matrix, argmax FAR, cause of normal errors
- imposed-imbalance training (5 seeds) + alarm precision at realistic prevalence
- stride-1 streaming time-to-alarm (single and 3-of-3 persistence) + window-close delay
- open-set: 6 scores x 3 negative sets, val-calibrated operating point, detection of 16-18
- ablation over 5 seeds (2x2 loss x weighting + inverse-frequency), paired tests
- ECE + temperature scaling, beta sweep, calibration-set size, simple drift tests
- two deep baselines (2-D DCNN after Wu & Zhao 2018, BiLSTM) under the identical protocol
- null attribution baseline (random network)
- params, FLOPs, latency
- window length 25 / 50 / 100
"""
import os, sys, json, time, argparse
from pathlib import Path
import numpy as np, pandas as pd

ORIG_SRC = Path(__file__).resolve().parent / "src"      # original code (read only)
sys.path.insert(0, str(ORIG_SRC))
import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import (f1_score, recall_score, precision_recall_fscore_support,
                             confusion_matrix, roc_auc_score, roc_curve, accuracy_score)
from sklearn.neighbors import NearestNeighbors
from scipy import stats

HERE = Path(__file__).resolve().parent
OUT = HERE / "results_R2"
UNITS, MODELS, CKPT, CACHE = (OUT / d for d in ("units", "models", "ckpt", "cache"))
for d in (OUT, UNITS, MODELS, CKPT, CACHE): d.mkdir(parents=True, exist_ok=True)
PROC = Path(__file__).resolve().parent / "data" / "tep_extended" / "processed"
LOG = OUT / "r2_log.txt"

SEEDS = [42, 7, 123, 2024, 2025]
WIN_SEEDS = [42, 7, 123]
UNKNOWN = [16, 17, 18]; RARE = [3, 9, 15]
EPOCHS, BS, LR, GAMMA = 15, 128, 1e-3, 2.0
BETA = 0.05; ONSET = 160; MIN_PER_SAMPLE = 3
STREAM_RUNS = 10
torch.set_num_threads(max(1, os.cpu_count() or 1))

# ------------------------------------------------------------------ io helpers (atomic)
def log(msg):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f: f.write(line + "\n")

def save_json(p, obj):
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=float), encoding="utf-8"); os.replace(tmp, p)

def save_npz(p, **arrs):
    tmp = p.with_name(p.name + ".tmp")
    with open(tmp, "wb") as f: np.savez_compressed(f, **arrs)
    os.replace(tmp, p)

def save_torch(p, obj):
    tmp = p.with_name(p.name + ".tmp"); torch.save(obj, tmp); os.replace(tmp, p)

def save_npy(p, a):
    tmp = p.with_name(p.name + ".tmp")
    with open(tmp, "wb") as f: np.save(f, a)
    os.replace(tmp, p)

# ------------------------------------------------------------------ data
def load_w50():
    g = lambda n: np.load(PROC / n)
    return dict(W=50, Xtr=g("X_train.npy"), ytr=g("y_train.npy"), Xval=g("X_val.npy"), yval=g("y_val.npy"),
                Xte=g("X_test.npy"), yte=g("y_test.npy"), meta=pd.read_csv(PROC / "test_meta.csv"),
                mean=g("scaler_mean.npy"), std=g("scaler_std.npy"))

def build_window_cache(W):
    d = CACHE / f"W{W}"; d.mkdir(exist_ok=True)
    if (d / "done.json").exists(): return
    log(f"building window cache W={W} (reads raw CSVs, several minutes) ...")
    from sklearn.model_selection import GroupShuffleSplit
    from tep_loader import load_tep, load_tep_ordered
    stride = W // 2
    X, y, grp = load_tep("training", max_runs=100, window=W, stride=stride)
    tr, va = next(GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=42).split(X, y, grp))
    Xte, yte, meta = load_tep_ordered("testing", max_runs=50, window=W, stride=stride)
    mean = X[tr].reshape(-1, X.shape[-1]).mean(0); std = X[tr].reshape(-1, X.shape[-1]).std(0) + 1e-8
    nrm = lambda a: ((a - mean) / std).astype(np.float32)
    for k, a in [("X_train", nrm(X[tr])), ("y_train", y[tr]), ("X_val", nrm(X[va])), ("y_val", y[va]),
                 ("X_test", nrm(Xte)), ("y_test", yte), ("mean", mean), ("std", std)]:
        save_npy(d / f"{k}.npy", a)
    meta.to_csv(d / "test_meta.csv.tmp", index=False); os.replace(d / "test_meta.csv.tmp", d / "test_meta.csv")
    save_json(d / "done.json", {"W": W, "stride": stride, "n_train": int(len(tr)), "n_test": int(len(yte))})

def load_wcache(W):
    build_window_cache(W); d = CACHE / f"W{W}"; g = lambda n: np.load(d / f"{n}.npy")
    return dict(W=W, Xtr=g("X_train"), ytr=g("y_train"), Xval=g("X_val"), yval=g("y_val"),
                Xte=g("X_test"), yte=g("y_test"), meta=pd.read_csv(d / "test_meta.csv"),
                mean=g("mean"), std=g("std"))

# ---- phase-aligned windows (fix for the analyser sample-and-hold artefact, see r5_stream_check) ----
# TEP analyser channels are held for 2 samples (6 min) and 5 samples (15 min). If normal and fault
# windows start on different sample phases, a network can separate them by phase alone. Here every
# window, of every class and split, starts on an absolute sample index that is a multiple of 10
# (lcm of 2 and 5), and the stride is a multiple of 10, so all classes share the same phase.
ALIGN = 10
ASTRIDE = {25: 10, 50: 20, 100: 50}

def _aligned_windows(kind, max_runs, W, stride):
    from config import TEP_FILES, TEP_FEATURES, TEP_ONSET
    from tep_loader import _read_runs
    onset = TEP_ONSET[kind]
    ff = _read_runs(TEP_FILES[f"faultfree_{kind}"], max_runs, faults={0})
    fy = _read_runs(TEP_FILES[f"faulty_{kind}"], max_runs)
    Xs, ys, gs, meta = [], [], [], []
    def add(g, fault, run, keep_from):
        g = g.sort_values("sample"); g = g[g["sample"] >= keep_from]
        arr = g[TEP_FEATURES].to_numpy(np.float32); smp = g["sample"].to_numpy()
        first = int(smp[0]) + (-int(smp[0])) % ALIGN            # first sample index that is a multiple of 10
        for i in range(len(arr) - W + 1):
            if smp[i] >= first and (smp[i] - first) % stride == 0 and smp[i] % ALIGN == 0:
                Xs.append(arr[i:i + W]); ys.append(fault); gs.append(f"f{fault}_{run}")
                meta.append((int(fault), int(run), int(smp[i])))
    for run, g in ff.groupby("simulationRun"): add(g, 0, run, 1)
    for (fa, run), g in fy.groupby(["faultNumber", "simulationRun"]): add(g, int(fa), run, onset)
    return np.stack(Xs), np.array(ys, int), np.array(gs), pd.DataFrame(meta, columns=["fault", "run", "start"])

def build_aligned_cache(W):
    d = CACHE / f"A{W}"; d.mkdir(exist_ok=True)
    if (d / "done.json").exists(): return
    log(f"building PHASE-ALIGNED window cache W={W} stride={ASTRIDE[W]} (raw CSVs, several minutes) ...")
    from sklearn.model_selection import GroupShuffleSplit
    X, y, grp, _ = _aligned_windows("training", 100, W, ASTRIDE[W])
    tr, va = next(GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=42).split(X, y, grp))
    Xte, yte, _, meta = _aligned_windows("testing", 50, W, ASTRIDE[W])
    mean = X[tr].reshape(-1, X.shape[-1]).mean(0); std = X[tr].reshape(-1, X.shape[-1]).std(0) + 1e-8
    nrm = lambda a: ((a - mean) / std).astype(np.float32)
    for k, a in [("X_train", nrm(X[tr])), ("y_train", y[tr]), ("X_val", nrm(X[va])), ("y_val", y[va]),
                 ("X_test", nrm(Xte)), ("y_test", yte), ("mean", mean), ("std", std)]:
        save_npy(d / f"{k}.npy", a)
    meta.to_csv(d / "test_meta.csv.tmp", index=False); os.replace(d / "test_meta.csv.tmp", d / "test_meta.csv")
    save_json(d / "done.json", {"W": W, "stride": ASTRIDE[W], "align": ALIGN, "n_train": int(len(tr)), "n_test": int(len(yte)),
                                "start_mod10_unique": sorted(set(int(s) % ALIGN for s in meta.start))})

def load_acache(W):
    build_aligned_cache(W); d = CACHE / f"A{W}"; g = lambda n: np.load(d / f"{n}.npy")
    return dict(W=W, Xtr=g("X_train"), ytr=g("y_train"), Xval=g("X_val"), yval=g("y_val"),
                Xte=g("X_test"), yte=g("y_test"), meta=pd.read_csv(d / "test_meta.csv"),
                mean=g("mean"), std=g("std"))

def build_stream_cache():
    p = CACHE / "stream_runs.npz"
    if p.exists(): return
    log(f"building stride-1 stream cache ({STREAM_RUNS} test runs per class, raw CSVs) ...")
    from config import TEP_FILES, TEP_FEATURES
    from tep_loader import _read_runs
    mean = np.load(PROC / "scaler_mean.npy"); std = np.load(PROC / "scaler_std.npy")
    ff = _read_runs(TEP_FILES["faultfree_testing"], STREAM_RUNS, faults={0})
    fy = _read_runs(TEP_FILES["faulty_testing"], STREAM_RUNS)
    arrs = {}
    for run, g in ff.groupby("simulationRun"):
        arrs[f"f0_r{int(run)}"] = ((g.sort_values("sample")[TEP_FEATURES].to_numpy(np.float32) - mean) / std).astype(np.float32)
    for (fa, run), g in fy.groupby(["faultNumber", "simulationRun"]):
        arrs[f"f{int(fa)}_r{int(run)}"] = ((g.sort_values("sample")[TEP_FEATURES].to_numpy(np.float32) - mean) / std).astype(np.float32)
    save_npz(p, **arrs)

# ------------------------------------------------------------------ models
class CNN(nn.Module):                      # the paper's backbone (unchanged)
    def __init__(s, f, c):
        super().__init__()
        s.body = nn.Sequential(nn.Conv1d(f, 64, 3, padding=1), nn.ReLU(), nn.BatchNorm1d(64), nn.MaxPool1d(2),
                               nn.Conv1d(64, 128, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool1d(1), nn.Flatten(),
                               nn.Dropout(0.3))
        s.head = nn.Linear(128, c)
    def features(s, x): return s.body(x.transpose(1, 2))
    def forward(s, x): return s.head(s.features(x))

class DCNN(nn.Module):                     # 2-D CNN on the W x 52 window (after Wu & Zhao, 2018)
    def __init__(s, f, c):
        super().__init__()
        s.body = nn.Sequential(nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
                               nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
                               nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                               nn.Dropout(0.3))
        s.head = nn.Linear(128, c)
    def features(s, x): return s.body(x.unsqueeze(1))
    def forward(s, x): return s.head(s.features(x))

class BiLSTM(nn.Module):
    def __init__(s, f, c):
        super().__init__()
        s.lstm = nn.LSTM(f, 64, batch_first=True, bidirectional=True); s.drop = nn.Dropout(0.3)
        s.head = nn.Linear(128, c)
    def features(s, x):
        _, (h, _) = s.lstm(x); return s.drop(torch.cat([h[0], h[1]], 1))
    def forward(s, x): return s.head(s.features(x))

ARCH = {"cnn": CNN, "dcnn": DCNN, "bilstm": BiLSTM}

def focal(logits, t, w=None, g=GAMMA):
    ce = F.cross_entropy(logits, t, weight=w, reduction="none")
    return ((1 - torch.exp(-ce)) ** g * ce).mean()

def class_weights(kind, y_enc, C):
    cnt = np.clip(np.bincount(y_enc, minlength=C).astype(float), 1, None)
    if kind == "sqrt": w = np.sqrt(cnt.sum() / (C * cnt))
    elif kind == "inv": w = cnt.sum() / (C * cnt)
    else: return None
    return torch.tensor(w, dtype=torch.float32)

LOSSES = {  # name: (focal?, weighting)
    "ce": (False, None), "ce_sqrt": (False, "sqrt"), "focal": (True, None),
    "focal_sqrt": (True, "sqrt"), "focal_inv": (True, "inv")}

# ------------------------------------------------------------------ training (resumable)
def train(name, model, X, y_enc, loss_name, seed):
    final = MODELS / f"{name}.pt"; ck = CKPT / f"{name}.pt"
    if final.exists():
        model.load_state_dict(torch.load(final, weights_only=True)); return model
    torch.manual_seed(seed); np.random.seed(seed)
    gen = torch.Generator(); gen.manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=LR); start = 0
    if ck.exists():
        st = torch.load(ck, weights_only=False)
        model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"]); start = st["epoch"]
        torch.set_rng_state(st["rng"]); gen.set_state(st["gen"]); np.random.set_state(st["np"])
        log(f"  resume {name} from epoch {start}")
    use_focal, wk = LOSSES[loss_name]
    w = class_weights(wk, y_enc, int(y_enc.max()) + 1)
    dl = DataLoader(TensorDataset(torch.from_numpy(X), torch.from_numpy(y_enc.astype(np.int64))),
                    batch_size=BS, shuffle=True, generator=gen)
    for ep in range(start, EPOCHS):
        model.train(); t0 = time.time(); tot = 0.0
        for xb, yb in dl:
            opt.zero_grad(); out = model(xb)
            loss = focal(out, yb, w) if use_focal else F.cross_entropy(out, yb, weight=w)
            loss.backward(); opt.step(); tot += float(loss) * len(yb)
        save_torch(ck, {"model": model.state_dict(), "opt": opt.state_dict(), "epoch": ep + 1,
                        "rng": torch.get_rng_state(), "gen": gen.get_state(), "np": np.random.get_state()})
        log(f"  {name} epoch {ep+1}/{EPOCHS} loss {tot/len(y_enc):.4f} ({time.time()-t0:.0f}s)")
    save_torch(final, model.state_dict()); ck.unlink(missing_ok=True)
    return model

@torch.no_grad()
def infer(model, X, bs=1024, feats=False):
    model.eval(); L, Fe = [], []
    for i in range(0, len(X), bs):
        xb = torch.from_numpy(np.ascontiguousarray(X[i:i + bs]))
        f = model.features(xb); L.append(model.head(f)); Fe.append(f) if feats else None
    L = torch.cat(L).numpy()
    return (L, torch.cat(Fe).numpy()) if feats else L

# ------------------------------------------------------------------ metric helpers
def softmax(L): e = np.exp(L - L.max(1, keepdims=True)); return e / e.sum(1, keepdims=True)

def ece(P, y, nb=15):
    conf = P.max(1); acc = (P.argmax(1) == y).astype(float); e = 0.0; rows = []
    for lo, hi in zip(np.linspace(0, 1, nb + 1)[:-1], np.linspace(0, 1, nb + 1)[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs(acc[m].mean() - conf[m].mean())
            rows.append((float(lo), float(hi), float(conf[m].mean()), float(acc[m].mean()), int(m.sum())))
    return float(e), rows

def fit_temperature(L, y):
    t = torch.zeros(1, requires_grad=True); Lt = torch.from_numpy(L); yt = torch.from_numpy(y.astype(np.int64))
    opt = torch.optim.LBFGS([t], lr=0.1, max_iter=200)
    def cl():
        opt.zero_grad(); l = F.cross_entropy(Lt / t.exp(), yt); l.backward(); return l
    opt.step(cl); return float(t.exp())

def delay_window_close(scores, meta, thr, W, faults):
    rows = []
    for f in faults:
        sub = meta[meta["fault"] == f]; d = []; n = 0
        for _, g in sub.groupby("run"):
            n += 1; idx = g.index.values; hit = idx[scores[idx] >= thr]
            if len(hit): d.append(max(0, int(meta.loc[hit[0], "start"]) + W - 1 - ONSET) * MIN_PER_SAMPLE)
        rows.append({"fault": int(f), "runs": n, "detected": len(d), "delay_close_min": float(np.mean(d)) if d else np.nan})
    df = pd.DataFrame(rows)
    mean = float(np.nansum(df.delay_close_min * df.detected) / max(1, df.detected.sum()))
    return mean, int(df.detected.sum()), int(df.runs.sum()), df

def maha_fit(Ftr, ytr_enc, C):
    mus = np.stack([Ftr[ytr_enc == i].mean(0) for i in range(C)])
    cov = np.cov((Ftr - mus[ytr_enc]).T) + 1e-6 * np.eye(Ftr.shape[1])
    return mus, np.linalg.pinv(cov)

def maha_score(Fx, mus, prec, bs=4096):
    out = []
    for i in range(0, len(Fx), bs):
        d = Fx[i:i + bs, None, :] - mus[None]; out.append(np.einsum("ncd,de,nce->nc", d, prec, d).min(1))
    return np.concatenate(out)

def count_flops(model, W, f):
    tot = [0]
    def hk(m, i, o):
        if isinstance(m, nn.Conv1d): tot[0] += 2 * o.numel() * m.in_channels * m.kernel_size[0] // m.groups
        elif isinstance(m, nn.Conv2d): tot[0] += 2 * o.numel() * m.in_channels * m.kernel_size[0] * m.kernel_size[1] // m.groups
        elif isinstance(m, nn.Linear): tot[0] += 2 * m.in_features * m.out_features * o.shape[0]
        elif isinstance(m, nn.LSTM): tot[0] += 2 * 2 * W * 4 * (m.input_size * m.hidden_size + m.hidden_size ** 2)
    hs = [m.register_forward_hook(hk) for m in model.modules() if isinstance(m, (nn.Conv1d, nn.Conv2d, nn.Linear, nn.LSTM))]
    model.eval()
    with torch.no_grad(): model(torch.zeros(1, W, f))
    for h in hs: h.remove()
    return tot[0]

# ------------------------------------------------------------------ evaluation of one unit
def evaluate(u, model, D, Xtr_used, ytr_enc, kcl):
    C = len(kcl); kmap = {c: i for i, c in enumerate(kcl)}; c0 = kmap[0]; W = D["W"]
    yte, yval, meta = D["yte"], D["yval"], D["meta"]
    Lte, Fte = infer(model, D["Xte"], feats=True)
    Lval, Fval = infer(model, D["Xval"], feats=True)
    Pte, Pval = softmax(Lte), softmax(Lval)
    unk = np.isin(yte, UNKNOWN); nor = yte == 0; kf = ~unk & ~nor
    kval = ~np.isin(yval, UNKNOWN)
    pred = kcl[Pte.argmax(1)]
    r = {"unit": u["name"], "group": u["group"], "arch": u["arch"], "loss": u["loss"], "seed": u["seed"],
         "W": W, "imbalanced": u.get("imb", False)}
    # ---- closed set on known test windows (normal included) ----
    yk, pk = yte[~unk], pred[~unk]
    r["accuracy"] = accuracy_score(yk, pk)
    r["macroF1_all18"] = f1_score(yk, pk, average="macro", labels=kcl, zero_division=0)
    r["macroF1_faults17"] = f1_score(yk, pk, average="macro", labels=[c for c in kcl if c != 0], zero_division=0)
    pr, rc, f1, sup = precision_recall_fscore_support(yk, pk, labels=kcl, zero_division=0)
    for c, a, b, cc in zip(kcl, pr, rc, f1):
        r[f"P_{c}"], r[f"R_{c}"], r[f"F1_{c}"] = float(a), float(b), float(cc)
    cm = confusion_matrix(yk, pk, labels=kcl)
    r["argmax_FAR"] = float(np.mean(pred[nor] != 0)); r["argmax_FDR"] = float(np.mean(pred[kf] != 0))
    row0 = cm[list(kcl).index(0)].astype(float); row0 /= row0.sum()
    top = np.argsort(-row0)[:4]
    r["normal_pred_as"] = "; ".join(f"{kcl[i]}:{row0[i]:.3f}" for i in top)
    r["val_normal_recall"] = float(np.mean(kcl[Pval.argmax(1)][yval == 0] == 0))
    # ---- detection at val-calibrated threshold ----
    s_te, s_val = 1 - Pte[:, c0], 1 - Pval[:, c0]
    thr = float(np.quantile(s_val[yval == 0], 1 - BETA))
    r["thr"] = thr; r["FAR"] = float(np.mean(s_te[nor] >= thr)); r["FDR"] = float(np.mean(s_te[kf] >= thr))
    for b in (0.01, 0.02, 0.05, 0.10):
        t = float(np.quantile(s_val[yval == 0], 1 - b))
        r[f"FAR_b{b}"] = float(np.mean(s_te[nor] >= t)); r[f"FDR_b{b}"] = float(np.mean(s_te[kf] >= t))
    known_faults = [c for c in kcl if c != 0]
    r["delay_close_min"], r["runs_detected"], r["runs_total"], ddf = delay_window_close(s_te, meta, thr, W, known_faults)
    for _, row in ddf.iterrows(): r[f"delay_f{int(row.fault)}"] = row.delay_close_min
    for f in RARE: r[f"recall_{f}"] = r[f"R_{f}"]
    arrays = {"Lte": Lte.astype(np.float32), "Lval": Lval.astype(np.float32), "cm": cm, "kcl": kcl}
    if not u.get("full"):
        return r, arrays
    # ---- calibration ----
    r["ECE"], rel = ece(Pte[~unk], np.array([kmap[v] for v in yte[~unk]]))
    T = fit_temperature(Lval[kval], np.array([kmap[v] for v in yval[kval]]))
    r["temperature"] = T
    r["ECE_T"], rel_T = ece(softmax(Lte / T)[~unk], np.array([kmap[v] for v in yte[~unk]]))
    rng = np.random.RandomState(u["seed"]); vn = s_val[yval == 0]
    for frac in (0.1, 0.25, 0.5, 1.0):
        fars = []
        for _ in range(20 if frac < 1 else 1):
            sub = rng.choice(vn, max(5, int(len(vn) * frac)), replace=False)
            fars.append(np.mean(s_te[nor] >= np.quantile(sub, 1 - BETA)))
        r[f"calset{frac}_FAR_mean"], r[f"calset{frac}_FAR_std"] = float(np.mean(fars)), float(np.std(fars))
    rd = np.random.RandomState(0); bias_vars = rd.choice(D["Xte"].shape[-1], 5, replace=False)
    def pert(kind):
        out = []
        for i in range(0, len(D["Xte"]), 1024):
            xb = D["Xte"][i:i + 1024].copy()
            if kind == "noise0.1": xb += rd.normal(0, 0.1, xb.shape).astype(np.float32)
            if kind == "noise0.3": xb += rd.normal(0, 0.3, xb.shape).astype(np.float32)
            if kind == "bias0.5x5": xb[:, :, bias_vars] += 0.5
            if kind == "gain1.1": xb *= 1.1
            out.append(xb)
        return np.concatenate(out)
    for kind in ("noise0.1", "noise0.3", "bias0.5x5", "gain1.1"):
        sp = 1 - softmax(infer(model, pert(kind)))[:, c0]
        r[f"drift_{kind}_FAR"] = float(np.mean(sp[nor] >= thr)); r[f"drift_{kind}_FDR"] = float(np.mean(sp[kf] >= thr))
    # ---- open set: 6 scores x 3 negative sets ----
    Ftr = infer(model, Xtr_used, feats=True)[1]
    mus, prec = maha_fit(Ftr, ytr_enc, C)
    nn_ = NearestNeighbors(n_neighbors=5, algorithm="brute", n_jobs=-1).fit(Ftr)
    knn = lambda Fx: nn_.kneighbors(Fx)[0].mean(1)
    a_val = 1 - Pval[kval].max(1); a_sorted = np.sort(a_val)
    def conf_score(P):
        a = 1 - P.max(1); ge = len(a_sorted) - np.searchsorted(a_sorted, a, side="left")
        return 1 - (1 + ge) / (len(a_sorted) + 1)
    lse = lambda L: (L.max(1) + np.log(np.exp(L - L.max(1, keepdims=True)).sum(1)))
    ent = lambda P: -(np.clip(P, 1e-12, 1) * np.log(np.clip(P, 1e-12, 1))).sum(1)
    S_te = {"MSP": -Pte.max(1), "Entropy": ent(Pte), "Energy": -lse(Lte), "Conformal": conf_score(Pte),
            "Mahalanobis": maha_score(Fte, mus, prec), "KNN": knn(Fte)}
    S_val = {"MSP": -Pval.max(1), "Entropy": ent(Pval), "Energy": -lse(Lval), "Conformal": conf_score(Pval),
             "Mahalanobis": maha_score(Fval, mus, prec), "KNN": knn(Fval)}
    negs = {"vsKnownFaults": kf, "vsNormal": nor, "vsAllKnown": kf | nor}
    for sn, s in S_te.items():
        t = float(np.quantile(S_val[sn][kval], 1 - BETA))            # val-calibrated 5% false-unknown
        r[f"OS_{sn}_TPRunk_valthr"] = float(np.mean(s[unk] >= t))
        r[f"OS_{sn}_FPRknownfault_valthr"] = float(np.mean(s[kf] >= t))
        r[f"OS_{sn}_FPRnormal_valthr"] = float(np.mean(s[nor] >= t))
        for nn_name, neg in negs.items():
            m = unk | neg; yy = unk[m].astype(int)
            r[f"OS_{sn}_{nn_name}_AUROC"] = float(roc_auc_score(yy, s[m]))
            fpr, tpr, _ = roc_curve(yy, s[m]); r[f"OS_{sn}_{nn_name}_TPR@5"] = float(np.interp(0.05, fpr, tpr))
    for f in UNKNOWN: r[f"detect_unknown_{f}"] = float(np.mean(s_te[yte == f] >= thr))
    r["detect_unknown_pooled"] = float(np.mean(s_te[unk] >= thr))
    arrays.update({f"S_{k}": v.astype(np.float32) for k, v in S_te.items()})
    arrays.update({"rel": np.array(rel), "rel_T": np.array(rel_T)})
    # ---- stride-1 streaming ----
    build_stream_cache(); runs = np.load(CACHE / "stream_runs.npz")
    st_rows = []
    for key in runs.files:
        f = int(key.split("_")[0][1:]); arr = runs[key]
        win = np.lib.stride_tricks.sliding_window_view(arr, W, axis=0).transpose(0, 2, 1)
        s = 1 - softmax(infer(model, np.ascontiguousarray(win, dtype=np.float32)))[:, c0]
        t_end = np.arange(W, W + len(s))                      # 1-based sample index at window end
        al = s >= thr; al3 = al & np.roll(al, 1) & np.roll(al, 2); al3[:2] = False
        if f == 0:
            ev3 = int(np.sum(al3[1:] & ~al3[:-1]) + al3[0])
            st_rows.append({"fault": 0, "run": key, "FAR_single": float(al.mean()), "FAR_3of3": float(al3.mean()),
                            "alarm_events_3of3": ev3, "hours": len(s) * MIN_PER_SAMPLE / 60})
        else:
            post = t_end >= ONSET; pre = t_end < ONSET
            def first(a):
                h = np.where(a & post)[0]; return float((t_end[h[0]] - ONSET) * MIN_PER_SAMPLE) if len(h) else np.nan
            st_rows.append({"fault": f, "run": key, "delay_single": first(al), "delay_3of3": first(al3),
                            "pre_onset_FAR_single": float(al[pre].mean()) if pre.any() else np.nan})
    st = pd.DataFrame(st_rows); st.to_csv(UNITS / f"{u['name']}_stream.csv", index=False)
    kn = st[st.fault.isin(known_faults)]; nr = st[st.fault == 0]
    r["stream_detected_frac"] = float(kn.delay_single.notna().mean())
    r["stream_delay_single_min"] = float(kn.delay_single.mean()); r["stream_delay_3of3_min"] = float(kn.delay_3of3.mean())
    r["stream_delay_single_median"] = float(kn.delay_single.median())
    r["stream_FAR_single"] = float(nr.FAR_single.mean()); r["stream_FAR_3of3"] = float(nr.FAR_3of3.mean())
    r["stream_hours_per_false_alarm_3of3"] = float(nr.hours.sum() / max(1, nr.alarm_events_3of3.sum()))
    for f in RARE + UNKNOWN:
        r[f"stream_delay_f{f}"] = float(st[st.fault == f].delay_single.mean())
    # ---- cost + null attribution (one seed) ----
    if u["seed"] == SEEDS[0]:
        nthr = torch.get_num_threads(); torch.set_num_threads(1)
        r["params"] = int(sum(p.numel() for p in model.parameters())); r["FLOPs"] = int(count_flops(model, W, D["Xte"].shape[-1]))
        x1 = torch.from_numpy(D["Xte"][:1]); model.eval()
        with torch.no_grad():
            for _ in range(20): model(x1)
            t0 = time.perf_counter()
            for i in range(200): model(torch.from_numpy(D["Xte"][i:i + 1]))
            r["latency_ms_per_window"] = (time.perf_counter() - t0) / 200 * 1e3
        f1x = Fte[:200]
        t0 = time.perf_counter(); [maha_score(f1x[i:i + 1], mus, prec) for i in range(200)]
        r["maha_ms_per_window"] = (time.perf_counter() - t0) / 200 * 1e3
        nn1 = NearestNeighbors(n_neighbors=5, algorithm="brute", n_jobs=1).fit(Ftr)
        t0 = time.perf_counter(); [nn1.kneighbors(f1x[i:i + 1]) for i in range(200)]
        r["knn_ms_per_window"] = (time.perf_counter() - t0) / 200 * 1e3
        r["maha_memory_kB"] = (mus.nbytes + prec.nbytes) / 1024; r["knn_memory_kB"] = Ftr.astype(np.float32).nbytes / 1024
        torch.set_num_threads(nthr)
        idx = np.random.RandomState(u["seed"]).choice(len(D["Xte"]), 1500, replace=False)
        def sal(m):
            xb = torch.from_numpy(D["Xte"][idx]).requires_grad_(True); m.eval()
            m(xb).max(1).values.sum().backward(); return xb.grad.abs().mean(dim=(0, 1)).numpy()
        torch.manual_seed(0); rnd = CNN(D["Xte"].shape[-1], C)
        s_tr, s_rn = sal(model), sal(rnd)
        r["attr_spearman_trained_vs_random"] = float(stats.spearmanr(s_tr, s_rn).correlation)
        r["attr_windows"] = 1500
        arrays.update({"sal_trained": s_tr, "sal_random": s_rn})
    return r, arrays

# ------------------------------------------------------------------ unit list (priority order)
def make_units():
    U = []
    for s in SEEDS: U.append(dict(group="main", arch="cnn", loss="focal_sqrt", seed=s, data="W50", full=True))
    for l in ("ce", "ce_sqrt", "focal", "focal_inv"):
        for s in SEEDS: U.append(dict(group="ablation", arch="cnn", loss=l, seed=s, data="W50"))
    for a in ("dcnn", "bilstm"):
        for s in SEEDS: U.append(dict(group="baselines", arch=a, loss="ce", seed=s, data="W50"))
    for l in ("ce", "focal_sqrt"):
        for s in SEEDS: U.append(dict(group="imbalance", arch="cnn", loss=l, seed=s, data="W50", imb=True))
    for w in (25, 100):
        for s in WIN_SEEDS: U.append(dict(group="window", arch="cnn", loss="focal_sqrt", seed=s, data=f"W{w}"))
    for w in (25, 50, 100):          # phase-aligned windows (artefact-free window-length test)
        for s in WIN_SEEDS: U.append(dict(group="window_aligned", arch="cnn", loss="focal_sqrt", seed=s, data=f"A{w}"))
    for u in U:
        u["name"] = f"{u['group']}_{u['arch']}_{u['loss']}_{u['data']}_s{u['seed']}"
    return U

def run_units(groups):
    D = None; cur = None
    for u in [u for u in make_units() if u["group"] in groups]:
        if (UNITS / f"{u['name']}.json").exists():
            continue
        log(f"UNIT {u['name']}")
        if cur != u["data"]:
            D = None
            if u["data"] == "W50": D = load_w50()
            elif u["data"].startswith("A"): D = load_acache(int(u["data"][1:]))
            else: D = load_wcache(int(u["data"][1:]))
            cur = u["data"]
        known = ~np.isin(D["ytr"], UNKNOWN)
        Xk, yk = D["Xtr"][known], D["ytr"][known]
        if u.get("imb"):
            rng = np.random.RandomState(u["seed"]); keep = np.ones(len(yk), bool)
            for f in RARE:
                idx = np.where(yk == f)[0]; keep[rng.choice(idx, int(len(idx) * 0.95), replace=False)] = False
            Xk, yk = Xk[keep], yk[keep]
        kcl = np.unique(yk); kmap = {c: i for i, c in enumerate(kcl)}; ye = np.array([kmap[v] for v in yk])
        torch.manual_seed(u["seed"])
        model = ARCH[u["arch"]](D["Xtr"].shape[-1], len(kcl))
        model = train(u["name"], model, Xk, ye, u["loss"], u["seed"])
        t0 = time.time()
        r, arrays = evaluate(u, model, D, Xk, ye, kcl)
        save_npz(UNITS / f"{u['name']}.npz", **arrays)
        save_json(UNITS / f"{u['name']}.json", r)          # written LAST = unit complete
        log(f"  done {u['name']}  acc={r['accuracy']:.3f} mF1(18)={r['macroF1_all18']:.3f} "
            f"argmaxFAR={r['argmax_FAR']:.3f} FAR={r['FAR']:.3f} FDR={r['FDR']:.3f} (eval {time.time()-t0:.0f}s)")
    aggregate()

# ------------------------------------------------------------------ summaries
def ci95(x):
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    return float(stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 else np.nan

def aggregate():
    rows = [json.loads(p.read_text()) for p in sorted(UNITS.glob("*.json"))]
    if not rows: return
    df = pd.DataFrame(rows); df.to_csv(OUT / "all_units.csv", index=False)
    key = ["group", "arch", "loss", "W", "imbalanced"]
    num = [c for c in df.columns if c not in key + ["unit", "seed", "normal_pred_as"] and pd.api.types.is_numeric_dtype(df[c])]
    g = df.groupby(key)
    summ = g[num].mean().add_suffix("_mean").join(g[num].std().add_suffix("_std")).join(
        g[num].agg(ci95).add_suffix("_ci95")).join(g.size().rename("n_seeds"))
    summ = summ[sorted(summ.columns)]; summ.to_csv(OUT / "summary_all.csv")
    # paired tests vs main config (same seeds)
    base = df[(df.group == "main")].set_index("seed")
    tests = []
    for (grp, arch, loss, W, imb), sub in g:
        if grp == "main": continue
        sub = sub.set_index("seed"); common = base.index.intersection(sub.index)
        if len(common) < 3 or grp.startswith("window"): continue
        for m in ("macroF1_all18", "recall_3", "recall_9", "recall_15", "R_0", "FAR", "FDR"):
            a, b = base.loc[common, m].values, sub.loc[common, m].values
            tt = stats.ttest_rel(a, b); wx = stats.wilcoxon(a, b) if np.any(a != b) else None
            tests.append({"vs": f"{grp}:{arch}:{loss}", "metric": m, "main_mean": a.mean(), "other_mean": b.mean(),
                          "diff": (a - b).mean(), "t_p": tt.pvalue, "wilcoxon_p": wx.pvalue if wx else np.nan, "n": len(common)})
    pd.DataFrame(tests).to_csv(OUT / "summary_paired_tests.csv", index=False)
    # alarm precision at realistic fault prevalence (from main FAR/FDR)
    if len(base):
        far, fdr = base.FAR.mean(), base.FDR.mean()
        pd.DataFrame([{"fault_prevalence": p, "FDR": fdr, "FAR": far,
                       "alarm_precision": fdr * p / (fdr * p + far * (1 - p))} for p in (0.01, 0.02, 0.05, 0.10, 0.20)]
                     ).to_csv(OUT / "summary_prevalence.csv", index=False)
        # mean normalised confusion matrix of the main model
        cms = [np.load(UNITS / f"{n}.npz")["cm"] for n in base.unit]
        kcl = np.load(UNITS / f"{base.unit.iloc[0]}.npz")["kcl"]
        cmn = np.mean([c / c.sum(1, keepdims=True) for c in cms], 0)
        pd.DataFrame(cmn, index=kcl, columns=kcl).round(3).to_csv(OUT / "summary_confusion_main.csv")
    log(f"aggregate: {len(df)} units -> summary_all.csv, summary_paired_tests.csv, summary_prevalence.csv")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--groups", default="main,ablation,baselines,imbalance,window,window_aligned")
    ap.add_argument("--aggregate", action="store_true")
    a = ap.parse_args()
    if a.aggregate: aggregate()
    else: run_units(set(a.groups.split(",")))
