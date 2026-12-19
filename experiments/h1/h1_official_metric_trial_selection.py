"""Official-metric one-trial selection for FALCON H1 output calibration.

All 13 held-in sessions, all 156 ordered cross-day pairs. For each pair and
feature space (raw/EA), evaluate calibrating on each possible target trial and
test on the remaining target trials using the official-style variance-weighted
R2 on the full eval_mask. Selection heuristics use only predictions/features
(no target labels); the oracle is an upper bound using target labels.
"""

from pathlib import Path
import json

import numpy as np
import pandas as pd
from pynwb import NWBHDF5IO
from scipy.signal import convolve
from scipy import stats
from sklearn.linear_model import RidgeCV
from sklearn.metrics import r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from h1_config import DATA_ROOT, OUTPUT_ROOT

DATA = DATA_ROOT / "downloads" / "sub-HumanPitt-held-in-calib"
OUT = OUTPUT_ROOT / "h1_official_metric_trial_selection_results"
OUT.mkdir(parents=True, exist_ok=True)


def exp_filter(X, tau_ms=240.0, bin_ms=20.0, extent=1):
    t = np.arange(0, extent * tau_ms, bin_ms)
    kernel = np.exp(-t / tau_ms)
    kernel /= kernel.sum()
    return np.stack(
        [convolve(X[:, c], kernel, mode="full")[: len(X)] for c in range(X.shape[1])],
        axis=1,
    ).astype(np.float32)


def load_session(path):
    with NWBHDF5IO(str(path), "r") as io:
        nwb = io.read()
        V = np.asarray(nwb.acquisition["OpenLoopKinematicsVelocity"].data[:], dtype=np.float32)
        trial = np.asarray(nwb.acquisition["TrialNum"].data[:])
        mask = np.asarray(nwb.acquisition["eval_mask"].data[:]).astype(bool)
        spikes = nwb.units["spike_times"][:]
        n_bins = len(mask)
        edges = np.arange(n_bins + 1) * 0.02
        S = np.zeros((n_bins, len(spikes)), dtype=np.float32)
        for i, st in enumerate(spikes):
            counts, _ = np.histogram(st, bins=edges)
            S[:, i] = counts
    F = exp_filter(S)
    still = np.all(np.abs(V) < 0.001, axis=1)
    return {
        "F": F, "y": V, "trial": trial, "mask": mask,
        "valid": mask & ~still,
        "date": path.stem.split("ses-")[1].split("T")[0],
        "name": path.stem,
    }


def fit_whitener(X, reg=1e-4):
    mu = X.mean(axis=0)
    Xc = X - mu
    C = (Xc.T @ Xc) / len(Xc) + reg * np.eye(X.shape[1])
    vals, vecs = np.linalg.eigh(C)
    W = vecs @ np.diag(1.0 / np.sqrt(np.maximum(vals, 1e-9))) @ vecs.T
    return mu, W


def fit_model(X, y):
    m = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 13)))
    m.fit(X, y)
    return m


def diag_affine(yp, y):
    a = np.zeros(yp.shape[1])
    b = np.zeros(yp.shape[1])
    for d in range(yp.shape[1]):
        a[d], b[d] = np.polyfit(yp[:, d], y[:, d], 1)
    return a, b


def main():
    sessions = []
    for path in sorted(DATA.glob("*.nwb")):
        if path.stat().st_size < 2_000_000:
            continue
        s = load_session(path)
        sessions.append(s)
        print("loaded", s["name"], "trials", len(np.unique(s["trial"])), flush=True)

    rows = []
    for si, src in enumerate(sessions):
        raw_model = fit_model(src["F"][src["valid"]], src["y"][src["valid"]])
        smu, sW = fit_whitener(src["F"][src["valid"]])
        ea_model = fit_model((src["F"][src["valid"]] - smu) @ sW, src["y"][src["valid"]])
        sd_true = src["y"][src["valid"]].std(axis=0)
        sd_true[sd_true == 0] = 1
        for ti, tgt in enumerate(sessions):
            if si == ti or src["date"] == tgt["date"]:
                continue
            tmu, tW = fit_whitener(tgt["F"][tgt["valid"]])
            preds = {
                "raw": raw_model.predict(tgt["F"]),
                "ea": ea_model.predict((tgt["F"] - tmu) @ tW),
            }
            trials = np.unique(tgt["trial"])
            for method, yp in preds.items():
                stats_rows = []
                yp_norm = yp / sd_true
                for tr in trials:
                    cal = tgt["mask"] & (tgt["trial"] == tr)
                    test = tgt["mask"] & ~(tgt["trial"] == tr)
                    if cal.sum() < 2 or test.sum() < 2:
                        continue
                    a, b = diag_affine(yp[cal], tgt["y"][cal])
                    r2 = float(r2_score(tgt["y"][test], a * yp[test] + b, multioutput="variance_weighted"))
                    ypn = yp_norm[cal]
                    stats_rows.append({
                        "trial": int(tr),
                        "n_cal_bins": int(cal.sum()),
                        "cal_r2": r2,
                        "pred_var": float(np.mean(np.var(ypn, axis=0))),
                        "pred_range": float(np.mean(np.max(ypn, axis=0) - np.min(ypn, axis=0))),
                        "pred_speed": float(np.mean(np.linalg.norm(ypn, axis=1))),
                    })
                ts = pd.DataFrame(stats_rows)
                if ts.empty:
                    continue
                row = {
                    "source": src["name"], "target": tgt["name"],
                    "source_date": src["date"], "target_date": tgt["date"],
                    "method": method,
                    "random_mean_r2": float(ts.cal_r2.mean()),
                    "oracle_r2": float(ts.cal_r2.max()),
                    "max_pred_var_r2": float(ts.loc[ts.pred_var.idxmax(), "cal_r2"]),
                    "max_pred_range_r2": float(ts.loc[ts.pred_range.idxmax(), "cal_r2"]),
                    "max_pred_speed_r2": float(ts.loc[ts.pred_speed.idxmax(), "cal_r2"]),
                    "max_calib_bins_r2": float(ts.loc[ts.n_cal_bins.idxmax(), "cal_r2"]),
                }
                rows.append(row)
            print("pair", src["date"], "->", tgt["date"], flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "selection_pairs.csv", index=False)
    summary = {"n_sessions": len(sessions), "n_pairs": int(len(df) // 2), "conditions": {}}
    for method in ["raw", "ea"]:
        sub = df[df.method == method]
        for col in ["random_mean_r2", "oracle_r2", "max_pred_var_r2", "max_pred_range_r2",
                    "max_pred_speed_r2", "max_calib_bins_r2"]:
            summary["conditions"][f"{method}_{col}"] = {
                "mean": float(sub[col].mean()), "sd": float(sub[col].std()),
            }
        for col in ["oracle_r2", "max_pred_var_r2", "max_pred_range_r2",
                    "max_pred_speed_r2", "max_calib_bins_r2"]:
            t, p = stats.ttest_rel(sub["random_mean_r2"], sub[col])
            summary["conditions"][f"{method}_{col}_vs_random"] = {
                "mean_diff_pp": float((sub[col] - sub["random_mean_r2"]).mean() * 100),
                "paired_p": float(p),
            }
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
