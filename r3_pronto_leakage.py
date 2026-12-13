"""PRONTO leakage check (resumable, ~10-20 min on CPU).

Code inspection of the published pipeline (step06 loader + step23 split) found three risks:
  (a) normal / fault rows of a test-day file are FILTERED and then windowed, so a window can
      glue together two segments that were not contiguous in time;
  (b) windows overlap by 50% (W=50, stride 25) and the 70/30 split is cut inside the window
      sequence, so the last training window and the first test window share 25 samples;
  (c) the split is per class in file order, so the fault types in test may differ from train.
This script measures each risk and re-evaluates the same CNN under clean protocols:
  A  published protocol (reproduction)
  B  contiguous-segment windows + purged time-ordered split (gap of one window at the boundary)
  C  leave-one-test-day-out (grouped by file), contiguous windows, no overlap across splits

Run:  python r3_pronto_leakage.py
Out:  results_R3\  (units\*.json, pronto_windows_inventory.csv, summary_pronto.csv, r3_log.txt)
"""
import os, sys, json, time
from pathlib import Path
import numpy as np, pandas as pd
ORIG_SRC = Path(__file__).resolve().parent / "src"; sys.path.insert(0, str(ORIG_SRC))
import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from config import PRONTO_ALIGNED, PRONTO_MERGED_GLOB, PRONTO_LABEL, PRONTO_PROC_VARS, WINDOW, STRIDE
from step06_sim2real_pronto import NORMAL_TOKENS, FAULT_TOKENS, load_merged, align

HERE = Path(__file__).resolve().parent
OUT = HERE / "results_R3"; UNITS = OUT / "units"
for d in (OUT, UNITS): d.mkdir(parents=True, exist_ok=True)
LOG = OUT / "r3_log.txt"
SEEDS = [42, 7, 123, 2024, 2025]; EPOCHS, BS, LR = 20, 64, 1e-3
torch.set_num_threads(max(1, os.cpu_count() or 1))

def log(m):
    line = f"[{time.strftime('%H:%M:%S')}] {m}"; print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f: f.write(line + "\n")

def save_json(p, o):
    t = p.with_name(p.name + ".tmp"); t.write_text(json.dumps(o, indent=1, default=float)); os.replace(t, p)

class CNN(nn.Module):           # identical to step23
    def __init__(s, f, c=2):
        super().__init__()
        s.net = nn.Sequential(nn.Conv1d(f, 64, 3, padding=1), nn.ReLU(), nn.BatchNorm1d(64), nn.MaxPool1d(2),
                              nn.Conv1d(64, 128, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool1d(1), nn.Flatten(),
                              nn.Dropout(0.3), nn.Linear(128, c))
    def forward(s, x): return s.net(x.transpose(1, 2))

def fit_eval(seed, Xtr, ytr, Xte, yte):
    m = Xtr.reshape(-1, Xtr.shape[-1]).mean(0); s = Xtr.reshape(-1, Xtr.shape[-1]).std(0) + 1e-8
    Xtr = ((Xtr - m) / s).astype(np.float32); Xte = ((Xte - m) / s).astype(np.float32)
    torch.manual_seed(seed); np.random.seed(seed)
    net = CNN(Xtr.shape[-1]); opt = torch.optim.Adam(net.parameters(), lr=LR)
    cnt = np.bincount(ytr, minlength=2); w = torch.tensor(cnt.sum() / (2 * np.clip(cnt, 1, None)), dtype=torch.float32)
    g = torch.Generator(); g.manual_seed(seed)
    dl = DataLoader(TensorDataset(torch.from_numpy(Xtr), torch.from_numpy(ytr.astype(np.int64))), batch_size=BS, shuffle=True, generator=g)
    for _ in range(EPOCHS):
        net.train()
        for xb, yb in dl:
            opt.zero_grad(); F.cross_entropy(net(xb), yb, weight=w).backward(); opt.step()
    net.eval()
    with torch.no_grad():
        P = torch.cat([F.softmax(net(torch.from_numpy(Xte[i:i + 256])), 1) for i in range(0, len(Xte), 256)]).numpy()
    pred = P.argmax(1)
    auc = float(roc_auc_score(yte, P[:, 1])) if len(np.unique(yte)) == 2 else np.nan
    return {"accuracy": accuracy_score(yte, pred), "macro_f1": f1_score(yte, pred, average="macro", zero_division=0),
            "AUROC": auc, "n_train": int(len(ytr)), "n_test": int(len(yte))}

# ------------------------------------------------ clean loader: contiguous segments only
def load_segments():
    """Per file: contiguous runs of rows with the same label (normal or one fault type)."""
    base = Path(PRONTO_ALIGNED); recs = []
    files = sorted(base.glob(PRONTO_MERGED_GLOB))
    common = None
    for f in files:
        df = pd.read_csv(f); df.columns = [str(c).strip() for c in df.columns]
        if PRONTO_LABEL not in df.columns: continue
        vh = [c for c in PRONTO_PROC_VARS if c in df.columns]
        if len(vh) < 8: continue
        common = set(vh) if common is None else common & set(vh)
        recs.append((f.name, df))
    common = [c for c in PRONTO_PROC_VARS if c in common]
    segs = []
    for fname, df in recs:
        X = df[common].apply(pd.to_numeric, errors="coerce")
        lab = df[PRONTO_LABEL].astype(str).str.strip().str.lower()
        ok = (lab.isin(NORMAL_TOKENS) | lab.isin(FAULT_TOKENS)) & X.notna().all(1)
        key = (lab != lab.shift()) | (ok != ok.shift())
        seg_id = key.cumsum()
        for sid, idx in df.index[ok].to_series().groupby(seg_id[ok]).groups.items():
            idx = np.array(sorted(idx))
            parts = np.split(idx, np.where(np.diff(idx) != 1)[0] + 1)
            for p in parts:
                l = lab.loc[p[0]]
                segs.append({"file": fname, "label": l, "y": int(l in FAULT_TOKENS), "rows": p,
                             "X": X.loc[p].to_numpy(np.float32)})
    return segs, common

def window_segs(segs):
    Xs, ys, meta = [], [], []
    for k, s in enumerate(segs):
        a = s["X"]
        for st in range(0, len(a) - WINDOW + 1, STRIDE):
            Xs.append(a[st:st + WINDOW]); ys.append(s["y"])
            meta.append((s["file"], s["label"], k, int(s["rows"][st]), int(s["rows"][st + WINDOW - 1])))
    return np.stack(Xs).astype(np.float32), np.array(ys), pd.DataFrame(meta, columns=["file", "label", "seg", "row_start", "row_end"])

def count_straddle():
    """Exact count of published-protocol windows whose rows are not contiguous in time
    (or that mix two fault types), using the same filtering as step06.load_merged."""
    base = Path(PRONTO_ALIGNED); res = {"normal": [0, 0], "fault": [0, 0], "fault_mixed_types": 0}
    for f in sorted(base.glob(PRONTO_MERGED_GLOB)):
        df = pd.read_csv(f); df.columns = [str(c).strip() for c in df.columns]
        vh = [c for c in PRONTO_PROC_VARS if c in df.columns]
        if PRONTO_LABEL not in df.columns or len(vh) < 8: continue
        X = df[vh].apply(pd.to_numeric, errors="coerce")
        lab = df[PRONTO_LABEL].astype(str).str.strip().str.lower()
        for cls, toks in (("normal", NORMAL_TOKENS), ("fault", FAULT_TOKENS)):
            sub = X[lab.isin(toks)].dropna(); rows = sub.index.values; labs = lab.loc[rows].values
            for st in range(0, len(rows) - WINDOW + 1, STRIDE):
                r = rows[st:st + WINDOW]; res[cls][0] += 1
                if np.any(np.diff(r) != 1): res[cls][1] += 1
                if cls == "fault" and len(set(labs[st:st + WINDOW])) > 1: res["fault_mixed_types"] += 1
    return {"normal_windows": res["normal"][0], "normal_windows_straddling_gap": res["normal"][1],
            "fault_windows": res["fault"][0], "fault_windows_straddling_gap": res["fault"][1],
            "fault_windows_mixing_two_fault_types": res["fault_mixed_types"]}

def main():
    # ---------------- A: published protocol (reproduction) ----------------
    normal, fault = load_merged()
    Xn, common_pub = align(normal); Xf, _ = align(fault)
    XA = np.concatenate([Xn, Xf]).astype(np.float32); yA = np.r_[np.zeros(len(Xn)), np.ones(len(Xf))].astype(int)
    def order_split(y, frac=0.7, gap=0):
        tr, te = [], []
        for c in np.unique(y):
            idx = np.where(y == c)[0]; k = int(len(idx) * frac)
            tr += list(idx[:k]); te += list(idx[k + gap:])
        return np.array(tr), np.array(te)
    trA, teA = order_split(yA)
    # ---------------- clean windows + inventory ----------------
    segs, common = load_segments()
    XC, yC, meta = window_segs(segs)
    inv = meta.groupby(["file", "label"]).size().rename("windows").reset_index()
    inv.to_csv(OUT / "pronto_windows_inventory.csv", index=False)
    info = {"published_windows": int(len(XA)), "clean_windows": int(len(XC)),
            "published_train_test": [int(len(trA)), int(len(teA))],
            "window": WINDOW, "stride": STRIDE, "overlap_samples_between_neighbours": WINDOW - STRIDE,
            "published_boundary_overlap": f"last train / first test window share {WINDOW - STRIDE} samples per class",
            "variables": common}
    info.update(count_straddle())
    log(f"inventory: {info}")
    save_json(OUT / "pronto_info.json", info)
    # ---------------- B: clean windows, time-ordered per class, purged boundary ----------------
    order = np.lexsort((meta.row_start.values, meta.file.values))   # file then time
    XB, yB = XC[order], yC[order]
    gap = int(np.ceil(WINDOW / STRIDE))                               # drop windows that overlap the last train window
    trB, teB = order_split(yB, gap=gap)
    # fault types present in train/test (risk c)
    mB = meta.iloc[order].reset_index(drop=True)
    info2 = {"B_train_labels": mB.iloc[trB].label.value_counts().to_dict(), "B_test_labels": mB.iloc[teB].label.value_counts().to_dict(),
             "A_split_note": "per class 70/30 in file order, no gap"}
    save_json(OUT / "pronto_split_labels.json", info2); log(f"labels per split: {info2}")
    # ---------------- run units ----------------
    jobs = [("A_published", s, XA[trA], yA[trA], XA[teA], yA[teA]) for s in SEEDS]
    jobs += [("B_clean_purged", s, XB[trB], yB[trB], XB[teB], yB[teB]) for s in SEEDS]
    files = sorted(meta.file.unique())
    for fname in files:                                              # C: leave one test day out
        te = (meta.file == fname).values
        if len(np.unique(yC[te])) < 2 or len(np.unique(yC[~te])) < 2: continue
        for s in SEEDS[:3]:
            jobs.append((f"C_LODO_{fname}", s, XC[~te], yC[~te], XC[te], yC[te]))
    for name, s, Xtr, ytr, Xte, yte in jobs:
        p = UNITS / f"{name}_s{s}.json"
        if p.exists(): continue
        t0 = time.time(); r = fit_eval(s, Xtr, ytr, Xte, yte); r.update({"protocol": name, "seed": s})
        save_json(p, r); log(f"{name} s{s}: AUROC {r['AUROC']:.3f} acc {r['accuracy']:.3f} ({time.time()-t0:.0f}s)")
    # ---------------- summary ----------------
    df = pd.DataFrame([json.loads(p.read_text()) for p in UNITS.glob("*.json")])
    df["family"] = df.protocol.str.extract(r"^(A_published|B_clean_purged|C_LODO)")[0]
    summ = df.groupby("family")[["AUROC", "accuracy", "macro_f1"]].agg(["mean", "std", "count"]).round(4)
    summ.to_csv(OUT / "summary_pronto.csv"); df.to_csv(OUT / "all_pronto_units.csv", index=False)
    print(summ.to_string()); log("R3 done")

if __name__ == "__main__":
    main()
