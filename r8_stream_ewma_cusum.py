"""R8 - streaming detection with EWMA and CUSUM on the final model's fault score. No training. RESUMABLE.

Per-sample evaluation with sequential detectors (EWMA, CUSUM) on the fault score.
The network is unchanged; only the alarm rule applied to its score s_t = 1 - p_normal changes.

Calibration (independent of training and test): fault-free TRAINING runs 101-150. They are never used for
training (training uses runs 1-100) and are not test data. Every alarm rule gets its threshold from these runs
at the same budget: 5% of calibration samples in alarm (beta = 0.05), i.e. the same budget as the window detector.

Rules:  raw      alarm if s_t >= h
        3of3     alarm if s_t, s_t-1, s_t-2 >= h (h of raw)
        EWMA     z_t = lam*s_t + (1-lam)*z_t-1, alarm if z_t >= h      lam in {0.05, 0.1, 0.2, 0.3}; lam = 0.2 primary
        CUSUM    C_t = max(0, C_t-1 + s_t - k), alarm if C_t >= h        k = median of calibration s (pre-specified)
Test: stride-1 streams of 10 testing runs per class (same cache as r2/r5). Reported per rule: FAR on fault-free
test runs, pre-onset FAR on faulty runs, time between false alarms, null (chance) delay, delay and detected
fraction per fault.

Run:  python r8_stream_ewma_cusum.py
Out:  results_R2/r8_units/*.csv, results_R2/r8_summary.csv, results_R2/r8_per_fault.csv
"""
import json, numpy as np, pandas as pd, torch
import r2_rerun as R

PART = R.OUT / "r8_units"; PART.mkdir(exist_ok=True)
CAL = R.CACHE / "calib_runs_101_150.npz"
BETA = 0.05; LAMS = (0.05, 0.1, 0.2, 0.3); W = 50

def build_calib():
    if CAL.exists(): return
    R.log("building calibration cache: fault-free TRAINING runs 101-150 (raw CSV) ...")
    from config import TEP_FILES, TEP_FEATURES
    from tep_loader import _read_runs
    m, s = np.load(R.PROC / "scaler_mean.npy"), np.load(R.PROC / "scaler_std.npy")
    ff = _read_runs(TEP_FILES["faultfree_training"], 150, faults={0})
    arrs = {f"r{int(r)}": ((g.sort_values("sample")[TEP_FEATURES].to_numpy(np.float32) - m) / s).astype(np.float32)
            for r, g in ff.groupby("simulationRun") if int(r) > 100}
    R.save_npz(CAL, **arrs)

def stream_scores(model, c0, a):
    win = np.ascontiguousarray(np.lib.stride_tricks.sliding_window_view(a, W, axis=0).transpose(0, 2, 1))
    return 1 - R.softmax(R.infer(model, win))[:, c0]          # score at window end t = W..len

def ewma(s, lam, z0):
    z = np.empty_like(s); p = z0
    for i, v in enumerate(s): p = lam * v + (1 - lam) * p; z[i] = p
    return z

def cusum(s, k):
    c = np.empty_like(s); p = 0.0
    for i, v in enumerate(s): p = max(0.0, p + v - k); c[i] = p
    return c

def main():
    build_calib()
    cal = np.load(CAL); runs = np.load(R.CACHE / "stream_runs.npz")
    rows = []
    for s in R.SEEDS:
        name = f"fixes_cnn_focal_sqrt_valsel_W50_s{s}"; pp = PART / f"{name}.csv"
        if pp.exists(): rows += pd.read_csv(pp).to_dict("records"); continue
        z = np.load(R.UNITS / f"{name}.npz"); kcl = z["kcl"]; c0 = list(kcl).index(0)
        model = R.CNN(52, len(kcl)); model.load_state_dict(torch.load(R.MODELS / f"{name}.pt", weights_only=True))
        cs = [stream_scores(model, c0, cal[k]) for k in cal.files]
        call = np.concatenate(cs); mu0 = float(np.median(call)); k_cus = mu0
        stat = {"raw": lambda x: x, "3of3": lambda x: x,
                **{f"ewma{l}": (lambda l: lambda x: ewma(x, l, mu0))(l) for l in LAMS},
                "cusum": lambda x: cusum(x, k_cus)}
        thr = {n: float(np.quantile(np.concatenate([f(c) for c in cs]), 1 - BETA)) for n, f in stat.items()}
        def alarms(n, x):
            v = stat[n](x) >= thr[n]
            if n == "3of3":
                v = v & np.roll(v, 1) & np.roll(v, 2); v[:2] = False
            return v
        per = {}
        for key in runs.files:
            f = int(key.split("_")[0][1:]); sc = stream_scores(model, c0, runs[key]); t_end = np.arange(W, W + len(sc))
            for n in stat:
                al = alarms(n, sc); post = t_end >= R.ONSET; pre = ~post
                h = np.where(al & post)[0]; first = float((t_end[h[0]] - R.ONSET) * 3) if len(h) else np.nan
                ev = int(np.sum(al[1:] & ~al[:-1]) + al[0])
                per.setdefault((n, f), []).append((float(al.mean()), float(al[pre].mean()), first, ev, len(sc) * 3 / 60))
        for (n, f), lst in per.items():
            a = np.array(lst, dtype=float)
            rows.append({"seed": s, "rule": n, "fault": f, "alarm_frac": a[:, 0].mean(), "pre_onset_FAR": a[:, 1].mean(),
                         "delay_min": np.nanmean(a[:, 2]) if np.any(~np.isnan(a[:, 2])) else np.nan,
                         "detected": int(np.sum(~np.isnan(a[:, 2]))), "runs": len(a),
                         "alarm_events": int(a[:, 3].sum()), "hours": a[:, 4].sum(), "thr": thr[n]})
        tmp = pp.with_name(pp.name + ".tmp"); pd.DataFrame([r for r in rows if r["seed"] == s]).to_csv(tmp, index=False)
        R.os.replace(tmp, pp); R.log(f"r8 done seed {s}")
    df = pd.DataFrame(rows)
    nor = df[df.fault == 0].groupby(["seed", "rule"]).agg(FAR=("alarm_frac", "mean"), null_delay=("delay_min", "mean"),
                                                          ev=("alarm_events", "sum"), hrs=("hours", "sum")).reset_index()
    nor["hours_per_false_alarm"] = nor.hrs / nor.ev.clip(lower=1)
    kf = df[(df.fault > 0) & ~df.fault.isin(R.UNKNOWN)].groupby(["seed", "rule"]).agg(
        mean_delay=("delay_min", "mean"), detected_frac=("detected", "sum"), runs=("runs", "sum"),
        pre_onset_FAR=("pre_onset_FAR", "mean")).reset_index()
    kf["detected_frac"] = kf.detected_frac / kf.runs
    summ = nor.merge(kf, on=["seed", "rule"]).groupby("rule")[
        ["FAR", "pre_onset_FAR", "hours_per_false_alarm", "null_delay", "mean_delay", "detected_frac"]].agg(["mean", "std"]).round(3)
    summ.to_csv(R.OUT / "r8_summary.csv"); print(summ.to_string())
    pf = df[df.fault > 0].groupby(["rule", "fault"])["delay_min"].mean().unstack("rule").round(1)
    pf.loc["null(normal)"] = nor.groupby("rule").null_delay.mean().round(1)
    pf.to_csv(R.OUT / "r8_per_fault.csv"); print("\nDelay per fault (min), mean over seeds:\n", pf.to_string())

if __name__ == "__main__":
    main()
