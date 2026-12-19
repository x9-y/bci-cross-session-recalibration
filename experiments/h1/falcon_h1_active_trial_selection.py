"""Active selection of one target trial for FALCON H1 output calibration.

Data: 6 sessions (one per date), 30 ordered cross-day pairs. For each pair and
feature space (raw/EA), fit a source decoder and evaluate one-trial output
affine calibration for every possible target trial. Selection heuristics only
use predictions/features, not target labels:
- max_pred_var: highest mean per-dim variance of normalized predicted velocity
- max_pred_range: highest mean per-dim range of normalized predicted velocity
- max_pred_speed: highest mean norm of normalized predicted velocity
- max_calib_bins: longest calibration trial
- random baseline: mean over all possible trial choices (expected random)
- oracle: best trial by actual calibration R2 (upper bound, uses target labels)
"""

from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import RidgeCV
from sklearn.metrics import r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from h1_config import FEATURE_CACHE, OUTPUT_ROOT

CACHE = FEATURE_CACHE
OUT = OUTPUT_ROOT / "falcon_h1_active_trial_results"
OUT.mkdir(exist_ok=True)


def whiten(X, reg=1e-4):
    mu = X.mean(axis=0)
    Xc = X - mu
    C = (Xc.T @ Xc) / len(Xc) + reg * np.eye(X.shape[1])
    vals, vecs = np.linalg.eigh(C)
    W = vecs @ np.diag(1.0 / np.sqrt(np.maximum(vals, 1e-9))) @ vecs.T
    return (Xc @ W).astype(np.float32)


def fit_source(X, y):
    model = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 13)))
    model.fit(X, y)
    return model


def diag_affine(yp_cal, y_cal, yp_test):
    out = np.empty_like(yp_test)
    for d in range(yp_cal.shape[1]):
        slope, intercept = np.polyfit(yp_cal[:, d], y_cal[:, d], 1)
        out[:, d] = slope * yp_test[:, d] + intercept
    return out


def main():
    files = sorted(CACHE.glob("*.npz"))
    by_date = {}
    for f in files:
        d = np.load(f, allow_pickle=True)
        date = str(d["date"])
        if date not in by_date or len(d["X"]) > len(by_date[date]["X"]):
            by_date[date] = d
    sessions = [by_date[k] for k in sorted(by_date)]

    rows = []
    per_trial_rows = []
    for i, src in enumerate(sessions):
        for j, tgt in enumerate(sessions):
            if i == j:
                continue
            Xs, ys = src["X"], src["y"]
            Xt, yt, trial_t = tgt["X"], tgt["y"], tgt["trial"]
            for method, Fs, Ft in [("raw", Xs, Xt), ("ea", whiten(Xs), whiten(Xt))]:
                model = fit_source(Fs, ys)
                yp = model.predict(Ft)
                sd_true = ys.std(axis=0)
                sd_true[sd_true == 0] = 1
                yp_norm = yp / sd_true
                trials = np.unique(trial_t)
                trial_stats = []
                for tr in trials:
                    cal = trial_t == tr
                    test = ~cal
                    if cal.sum() < 2 or test.sum() < 2:
                        continue
                    pred = diag_affine(yp[cal], yt[cal], yp[test])
                    r2 = float(np.mean(r2_score(yt[test], pred, multioutput="raw_values")))
                    ypn = yp_norm[cal]
                    trial_stats.append({
                        "participant_pair": f"{src['date']}->{tgt['date']}",
                        "method": method,
                        "trial": int(tr),
                        "n_cal_bins": int(cal.sum()),
                        "cal_r2": r2,
                        "pred_var": float(np.mean(np.var(ypn, axis=0))),
                        "pred_range": float(np.mean(np.max(ypn, axis=0) - np.min(ypn, axis=0))),
                        "pred_speed": float(np.mean(np.linalg.norm(ypn, axis=1))),
                    })
                ts = pd.DataFrame(trial_stats)
                if ts.empty:
                    continue
                per_trial_rows.append(ts)
                row = {
                    "source_date": str(src["date"]),
                    "target_date": str(tgt["date"]),
                    "method": method,
                    "random_mean_r2": float(ts.cal_r2.mean()),
                    "oracle_r2": float(ts.cal_r2.max()),
                    "max_pred_var_r2": float(ts.loc[ts.pred_var.idxmax(), "cal_r2"]),
                    "max_pred_range_r2": float(ts.loc[ts.pred_range.idxmax(), "cal_r2"]),
                    "max_pred_speed_r2": float(ts.loc[ts.pred_speed.idxmax(), "cal_r2"]),
                    "max_calib_bins_r2": float(ts.loc[ts.n_cal_bins.idxmax(), "cal_r2"]),
                }
                rows.append(row)
            print(str(src["date"]), "->", str(tgt["date"]), flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "selection_pairs.csv", index=False)
    pd.concat(per_trial_rows, ignore_index=True).to_csv(OUT / "trial_metrics.csv", index=False)
    summary = {"n_pairs": int(len(sessions) * (len(sessions) - 1)), "conditions": {}}
    for method in ["raw", "ea"]:
        sub = df[df.method == method]
        for col in ["random_mean_r2", "oracle_r2", "max_pred_var_r2", "max_pred_range_r2",
                    "max_pred_speed_r2", "max_calib_bins_r2"]:
            summary["conditions"][f"{method}_{col}"] = {
                "mean": float(sub[col].mean()), "sd": float(sub[col].std())
            }
        # paired comparisons vs random expected mean
        for col in ["oracle_r2", "max_pred_var_r2", "max_pred_range_r2",
                    "max_pred_speed_r2", "max_calib_bins_r2"]:
            t, p = stats.ttest_rel(sub["random_mean_r2"], sub[col])
            summary["conditions"][f"{method}_{col}_vs_random"] = {
                "mean_diff_pp": float((sub[col] - sub["random_mean_r2"]).mean() * 100),
                "paired_p": float(p),
            }
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))

    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    labels = []
    means = []
    for method in ["raw", "ea"]:
        for name, key in [("random", "random_mean_r2"), ("var", "max_pred_var_r2"),
                          ("range", "max_pred_range_r2"), ("speed", "max_pred_speed_r2"),
                          ("bins", "max_calib_bins_r2"), ("oracle", "oracle_r2")]:
            labels.append(f"{method}\n{name}")
            means.append(df[df.method == method][key].mean())
    bars = ax.bar(labels, means, color=["#A6A6A6", "#4472C4", "#4472C4", "#4472C4", "#4472C4", "#70AD47"] * 2)
    ax.axhline(0, color="black", lw=.8)
    ax.set_ylim(-0.2, 0.5)
    ax.set_ylabel("R² after 1-trial output calibration")
    ax.set_title("FALCON H1: selecting one target trial for calibration")
    for b, v in zip(bars, means):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.3f}",
                ha="center", va="bottom", fontsize=7)
    plt.xticks(rotation=35, ha="right", fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "active_trial_compare.png", dpi=160)
    plt.close(fig)
    print("saved", OUT)


if __name__ == "__main__":
    main()
