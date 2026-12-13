"""R6 - pre-specified fixes for the unstable normal-class (argmax) behaviour.

Both fixes are chosen on the VALIDATION split only; the test set is never used for any choice.
  F1 'valsel'    : checkpoint selection. Train 15 epochs as before, evaluate validation macro-F1
                   (18 known classes incl. normal) after every epoch, keep the best epoch.
  F2 'valsel_la' : F1 + normal-class logit adjustment. A bias b is added to the normal logit;
                   b is chosen on validation to maximise macro-F1 (grid -6..6, step 0.1,
                   ties -> smallest |b|). Implemented by shifting the head bias, so every
                   downstream score (detection, open set, streaming) uses the adjusted model.
Same backbone, loss (focal + sqrt weights), data (W=50) and five seeds as the main model, so
results are paired with the main group. RESUMABLE like r2 (per-epoch checkpoint, per-unit json).

Run:  python r6_fixes.py
Then: python r2_rerun.py --aggregate      (adds 'fixes' to the summaries and paired tests)
Out:  results_R2/units/fixes_*.json and .npz; progress in results_R2/r2_log.txt
"""
import copy, time, numpy as np, torch, torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import f1_score
import r2_rerun as R

def val_f1(model, Xv, yv_enc, C, bias=0.0, c0=None):
    L = R.infer(model, Xv)
    if bias and c0 is not None: L = L.copy(); L[:, c0] += bias
    return f1_score(yv_enc, L.argmax(1), average="macro", labels=list(range(C)), zero_division=0), L

def train_valsel(name, model, X, y_enc, Xv, yv_enc, C, seed):
    final = R.MODELS / f"{name}.pt"; info = R.MODELS / f"{name}_valsel.json"; ck = R.CKPT / f"{name}.pt"
    if final.exists() and info.exists():
        model.load_state_dict(torch.load(final, weights_only=True)); return model, R.json.loads(info.read_text())
    torch.manual_seed(seed); np.random.seed(seed)
    gen = torch.Generator(); gen.manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=R.LR); start = 0; best = (-1.0, 0, None); curve = []
    if ck.exists():
        st = torch.load(ck, weights_only=False)
        model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"]); start = st["epoch"]
        torch.set_rng_state(st["rng"]); gen.set_state(st["gen"]); np.random.set_state(st["np"])
        best = (st["best_f1"], st["best_epoch"], st["best_state"]); curve = st["curve"]
        R.log(f"  resume {name} from epoch {start}")
    w = R.class_weights("sqrt", y_enc, C)
    dl = DataLoader(TensorDataset(torch.from_numpy(X), torch.from_numpy(y_enc.astype(np.int64))),
                    batch_size=R.BS, shuffle=True, generator=gen)
    for ep in range(start, R.EPOCHS):
        model.train(); t0 = time.time()
        for xb, yb in dl:
            opt.zero_grad(); R.focal(model(xb), yb, w).backward(); opt.step()
        f, _ = val_f1(model, Xv, yv_enc, C); curve.append(float(f))
        if f > best[0]: best = (float(f), ep + 1, copy.deepcopy(model.state_dict()))
        R.save_torch(ck, {"model": model.state_dict(), "opt": opt.state_dict(), "epoch": ep + 1,
                          "rng": torch.get_rng_state(), "gen": gen.get_state(), "np": np.random.get_state(),
                          "best_f1": best[0], "best_epoch": best[1], "best_state": best[2], "curve": curve})
        R.log(f"  {name} epoch {ep+1}/{R.EPOCHS} val macro-F1 {f:.4f} (best {best[0]:.4f} @ {best[1]}) ({time.time()-t0:.0f}s)")
    model.load_state_dict(best[2]); R.save_torch(final, model.state_dict())
    meta = {"best_epoch": best[1], "best_val_macroF1": best[0], "val_curve": curve}
    R.save_json(info, meta); ck.unlink(missing_ok=True)
    return model, meta

def main():
    D = R.load_w50()
    known = ~np.isin(D["ytr"], R.UNKNOWN); Xk, yk = D["Xtr"][known], D["ytr"][known]
    kcl = np.unique(yk); kmap = {c: i for i, c in enumerate(kcl)}; ye = np.array([kmap[v] for v in yk]); C = len(kcl)
    kv = ~np.isin(D["yval"], R.UNKNOWN); Xv = D["Xval"][kv]; yv = np.array([kmap[v] for v in D["yval"][kv]])
    c0 = kmap[0]; grid = np.round(np.arange(-6, 6.0001, 0.1), 2)
    for s in R.SEEDS:
        base = f"fixes_cnn_focal_sqrt_valsel_W50_s{s}"; la = f"fixes_cnn_focal_sqrt_valselLA_W50_s{s}"
        if (R.UNITS / f"{base}.json").exists() and (R.UNITS / f"{la}.json").exists(): continue
        R.log(f"UNIT {base}")
        torch.manual_seed(s); model = R.CNN(D["Xtr"].shape[-1], C)
        model, meta = train_valsel(base, model, Xk, ye, Xv, yv, C, s)
        for name, use_la in ((base, False), (la, True)):
            if (R.UNITS / f"{name}.json").exists(): continue
            m = copy.deepcopy(model); b = 0.0
            if use_la:
                L = R.infer(m, Xv); scores = []
                for g in grid:
                    Lg = L.copy(); Lg[:, c0] += g
                    scores.append(f1_score(yv, Lg.argmax(1), average="macro", labels=list(range(C)), zero_division=0))
                scores = np.array(scores); cand = np.where(scores >= scores.max() - 1e-12)[0]
                b = float(grid[cand[np.argmin(np.abs(grid[cand]))]])
                with torch.no_grad(): m.head.bias[c0] += b
            u = dict(name=name, group="fixes", arch="cnn", loss="focal_sqrt_valsel" + ("LA" if use_la else ""),
                     seed=s, data="W50", full=True)
            r, arrays = R.evaluate(u, m, D, Xk, ye, kcl)
            r.update({"best_epoch": meta["best_epoch"], "best_val_macroF1": meta["best_val_macroF1"], "logit_adj_b": b})
            R.save_npz(R.UNITS / f"{name}.npz", **arrays); R.save_json(R.UNITS / f"{name}.json", r)
            R.log(f"  done {name}  best_epoch={meta['best_epoch']} b={b:+.1f} acc={r['accuracy']:.3f} "
                  f"mF1(18)={r['macroF1_all18']:.3f} argmaxFAR={r['argmax_FAR']:.3f} FAR={r['FAR']:.3f} FDR={r['FDR']:.3f}")
    R.aggregate()

if __name__ == "__main__":
    main()
