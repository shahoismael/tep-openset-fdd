"""R5 - stride-1 artefact and chance-alarm check for all saved TEP models (no training, ~10 min).

Two questions:
 1. Artefact: the first 159 samples of every faulty test run are normal operation (onset = 160).
    A sound monitor flags these pre-onset windows at about its normal false-alarm rate. If it flags
    them far more often, it recognises the simulation file, not the fault, and its FDR is not real.
 2. Chance alarms: in streaming, a first alarm after onset can be a false alarm. The 'null delay'
    is the time to the first alarm after sample 160 on FAULT-FREE runs; a fault counts as detected
    beyond chance only if its delay is clearly shorter than the null delay.

Run:  python r5_stream_check.py
Out:  results_R2\r5_stream_check.csv (one row per model x fault), results_R2\r5_summary.csv
"""
import json, numpy as np, pandas as pd, torch
import r2_rerun as R

runs = np.load(R.CACHE / "stream_runs.npz")
m50, s50 = np.load(R.PROC / "scaler_mean.npy"), np.load(R.PROC / "scaler_std.npy")
raw = {k: runs[k] * s50 + m50 for k in runs.files}           # back to engineering units

def scaler_for(tag):
    if tag == "W50": return m50, s50
    d = R.CACHE / tag; return np.load(d / "mean.npy"), np.load(d / "std.npy")

PART = R.OUT / "r5_units"; PART.mkdir(exist_ok=True)      # one csv per model -> resumable
rows = []
for jp in sorted(R.UNITS.glob("*.json")):
    u = json.loads(jp.read_text())
    if u["group"] not in ("main", "fixes", "window", "window_aligned", "ablation", "baselines"): continue
    if "valselLA" in u["unit"]: continue          # rejected variant; shares the valsel model (head bias shift only)
    if u["group"] == "ablation" and u["seed"] != 42: continue
    W = int(u["W"]); name = u["unit"]
    pp = PART / f"{name}.csv"
    if pp.exists():                                         # already done in an earlier run
        rows += pd.read_csv(pp).to_dict("records"); print(f"{name}: done earlier"); continue
    n0 = len(rows)
    z = np.load(R.UNITS / f"{name}.npz"); kcl = z["kcl"]; c0 = list(kcl).index(0)
    model = R.ARCH[u["arch"]](52, len(kcl)); model.load_state_dict(torch.load(R.MODELS / f"{name}.pt", weights_only=True))
    mu, sd = scaler_for(name.split("_")[-2]); thr = u["thr"]
    per = {}
    for key, a in raw.items():
        f = int(key.split("_")[0][1:]); x = ((a - mu) / sd).astype(np.float32)
        win = np.ascontiguousarray(np.lib.stride_tricks.sliding_window_view(x, W, axis=0).transpose(0, 2, 1))
        s = 1 - R.softmax(R.infer(model, win))[:, c0]; t_end = np.arange(W, W + len(s))
        al = s >= thr; pre = t_end < R.ONSET; post = t_end >= R.ONSET
        h = np.where(al & post)[0]; first = float((t_end[h[0]] - R.ONSET) * 3) if len(h) else np.nan
        per.setdefault(f, []).append((float(al[pre].mean()) if pre.any() else np.nan, float(al.mean()), first))
    null = np.nanmean([p[2] for p in per[0]]); far_n = np.mean([p[1] for p in per[0]])
    for f, lst in per.items():
        pre_far = np.nanmean([p[0] for p in lst]); d = np.array([p[2] for p in lst])
        rows.append({"unit": name, "group": u["group"], "arch": u["arch"], "W": W, "seed": u["seed"], "fault": f,
                     "normal_run_FAR": far_n, "pre_onset_FAR": pre_far if f else np.nan,
                     "mean_delay_min": float(np.nanmean(d)) if f else np.nan, "null_delay_min": null,
                     "detected_runs": int(np.sum(~np.isnan(d))), "runs": len(d)})
    tmp = pp.with_name(pp.name + ".tmp"); pd.DataFrame(rows[n0:]).to_csv(tmp, index=False); R.os.replace(tmp, pp)
    print(f"{name}: normal FAR {far_n:.3f} | pre-onset FAR (faulty runs) {np.nanmean([r['pre_onset_FAR'] for r in rows if r['unit']==name and r['fault']>0]):.3f} | null delay {null:.0f} min")
df = pd.DataFrame(rows); df.to_csv(R.OUT / "r5_stream_check.csv", index=False)
k = df[df.fault > 0]
summ = k.groupby(["group", "arch", "W"]).agg(normal_FAR=("normal_run_FAR", "mean"), pre_onset_FAR=("pre_onset_FAR", "mean"),
                                             null_delay=("null_delay_min", "mean")).round(3)
summ.to_csv(R.OUT / "r5_summary.csv"); print(summ.to_string())
f3 = k[k.fault.isin([3, 9, 15, 16, 17, 18])].groupby(["group", "W", "fault"])[["mean_delay_min", "null_delay_min"]].mean().round(1)
print("\nIncipient faults: delay vs chance (null) delay\n", f3.to_string())
