"""R7 - recent deep baselines under the IDENTICAL protocol as the final model. RESUMABLE.

Baselines (standard, widely used time-series classifiers):
  ResNet1D       Wang, Yan & Oates (2017), 'Time series classification from scratch with deep neural networks'
  InceptionTime  Ismail Fawaz et al. (2020), 'InceptionTime: Finding AlexNet for time series classification'
Identical to the final model in everything except the architecture: same canonical TEP split (W=50, stride 25),
same known classes, same focal + sqrt-weight objective, 15 epochs, checkpoint chosen on validation macro-F1,
same five seeds, same evaluation (closed set, calibrated detection, open set, streaming, cost).

Run:  python r7_recent_baselines.py
Then: python r2_rerun.py --aggregate
"""
import copy, numpy as np, torch, torch.nn as nn
import r2_rerun as R
from r6_fixes import train_valsel

class ResNet1D(nn.Module):
    def __init__(s, f, c):
        super().__init__()
        def block(i, o):
            return nn.ModuleDict({"m": nn.Sequential(
                nn.Conv1d(i, o, 7, padding=3), nn.BatchNorm1d(o), nn.ReLU(),
                nn.Conv1d(o, o, 5, padding=2), nn.BatchNorm1d(o), nn.ReLU(),
                nn.Conv1d(o, o, 3, padding=1), nn.BatchNorm1d(o)),
                "sc": nn.Sequential(nn.Conv1d(i, o, 1), nn.BatchNorm1d(o))})
        s.blocks = nn.ModuleList([block(f, 64), block(64, 128), block(128, 128)])
        s.pool = nn.AdaptiveAvgPool1d(1); s.drop = nn.Dropout(0.3); s.head = nn.Linear(128, c)
    def features(s, x):
        h = x.transpose(1, 2)
        for b in s.blocks: h = torch.relu(b["m"](h) + b["sc"](h))
        return s.drop(s.pool(h).flatten(1))
    def forward(s, x): return s.head(s.features(x))

class Inception(nn.Module):
    def __init__(s, i, nf=32, ks=(9, 19, 39)):
        super().__init__()
        s.bott = nn.Conv1d(i, nf, 1, bias=False) if i > 1 else nn.Identity()
        bi = nf if i > 1 else i
        s.convs = nn.ModuleList([nn.Conv1d(bi, nf, k, padding=k // 2, bias=False) for k in ks])
        s.mp = nn.Sequential(nn.MaxPool1d(3, 1, 1), nn.Conv1d(i, nf, 1, bias=False))
        s.bn = nn.BatchNorm1d(nf * 4)
    def forward(s, x):
        b = s.bott(x)
        return torch.relu(s.bn(torch.cat([c(b) for c in s.convs] + [s.mp(x)], 1)))

class InceptionTime(nn.Module):
    def __init__(s, f, c, depth=6, nf=32):
        super().__init__()
        s.mods = nn.ModuleList([Inception(f if d == 0 else nf * 4, nf) for d in range(depth)])
        s.res = nn.ModuleList([nn.Sequential(nn.Conv1d(f, nf * 4, 1, bias=False), nn.BatchNorm1d(nf * 4)),
                               nn.Sequential(nn.Conv1d(nf * 4, nf * 4, 1, bias=False), nn.BatchNorm1d(nf * 4))])
        s.pool = nn.AdaptiveAvgPool1d(1); s.drop = nn.Dropout(0.3); s.head = nn.Linear(nf * 4, c)
    def features(s, x):
        h = x.transpose(1, 2); r = h
        for d, m in enumerate(s.mods):
            h = m(h)
            if d % 3 == 2: h = torch.relu(h + s.res[d // 3](r)); r = h
        return s.drop(s.pool(h).flatten(1))
    def forward(s, x): return s.head(s.features(x))

R.ARCH.update({"resnet1d": ResNet1D, "inceptiontime": InceptionTime})   # so r5 can reload them

def main():
    D = R.load_w50()
    known = ~np.isin(D["ytr"], R.UNKNOWN); Xk, yk = D["Xtr"][known], D["ytr"][known]
    kcl = np.unique(yk); kmap = {c: i for i, c in enumerate(kcl)}; ye = np.array([kmap[v] for v in yk]); C = len(kcl)
    kv = ~np.isin(D["yval"], R.UNKNOWN); Xv = D["Xval"][kv]; yv = np.array([kmap[v] for v in D["yval"][kv]])
    for arch in ("resnet1d", "inceptiontime"):
        for s in R.SEEDS:
            name = f"baselines2_{arch}_focal_sqrt_valsel_W50_s{s}"
            if (R.UNITS / f"{name}.json").exists(): continue
            R.log(f"UNIT {name}")
            torch.manual_seed(s); model = R.ARCH[arch](D["Xtr"].shape[-1], C)
            model, meta = train_valsel(name, model, Xk, ye, Xv, yv, C, s)
            u = dict(name=name, group="baselines2", arch=arch, loss="focal_sqrt_valsel", seed=s, data="W50", full=True)
            r, arrays = R.evaluate(u, model, D, Xk, ye, kcl)
            r.update({"best_epoch": meta["best_epoch"], "best_val_macroF1": meta["best_val_macroF1"],
                      "params": int(sum(p.numel() for p in model.parameters()))})
            R.save_npz(R.UNITS / f"{name}.npz", **arrays); R.save_json(R.UNITS / f"{name}.json", r)
            R.log(f"  done {name} best_epoch={meta['best_epoch']} acc={r['accuracy']:.3f} mF1(18)={r['macroF1_all18']:.3f} "
                  f"FAR={r['FAR']:.3f} FDR={r['FDR']:.3f}")
    R.aggregate()

if __name__ == "__main__":
    main()
