"""Combine EA, label-free output alignment, and supervised output calibration.

FALCON H1, 6 sessions (one per date), 30 ordered cross-day pairs, 3 seeds, k=1/3
target trials. Methods:
- raw / EA source decoder
- optional label-free output alignment (match target predicted mean/std to
  source predicted mean/std)
- optional supervised diagonal affine calibration using k target trials

All conditions within a (pair, seed, k) use the same held-out target trials.
"""

from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.metrics import r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from h1_config import FEATURE_CACHE, OUTPUT_ROOT

CACHE = FEATURE_CACHE
OUT = OUTPUT_ROOT / "falcon_h1_combined_results"
OUT.mkdir(exist_ok=True)
K_VALUES = [1, 3]
SEEDS = [0, 1, 2]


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


def align_stats(yp, y_ref):
    mu = yp.mean(axis=0)
    sd = yp.std(axis=0)
    sd[sd == 0] = 1
    mu_ref = y_ref.mean(axis=0)
    sd_ref = y_ref.std(axis=0)
    return (yp - mu) / sd * sd_ref + mu_ref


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
    for i, src in enumerate(sessions):
        for j, tgt in enumerate(sessions):
            if i == j:
                continue
            Xs, ys = src["X"], src["y"]
            Xt, yt, trial_t = tgt["X"], tgt["y"], tgt["trial"]
            for method, Fs, Ft in [
                ("raw", Xs, Xt),
                ("ea", whiten(Xs), whiten(Xt)),
            ]:
                model = fit_source(Fs, ys)
                yp_src = model.predict(Fs)
                yp_tgt = model.predict(Ft)
                yp_lf = align_stats(yp_tgt, yp_src)
                base_row = {
                    "source_date": str(src["date"]),
                    "target_date": str(tgt["date"]),
                    "method": method,
                    "zero_shot_r2": float(np.mean(r2_score(yt, yp_tgt, multioutput="raw_values"))),
                    "label_free_r2": float(np.mean(r2_score(yt, yp_lf, multioutput="raw_values"))),
                }
                for seed in SEEDS:
                    rng = np.random.default_rng(seed)
                    for k in K_VALUES:
                        chosen = rng.choice(np.unique(trial_t), size=k, replace=False)
                        cal_mask = np.isin(trial_t, chosen)
                        test_mask = ~cal_mask
                        y_test = yt[test_mask]
                        row = dict(base_row)
                        row.update({"seed": seed, "k_trials": k, "n_test_bins": int(test_mask.sum())})
                        # supervised affine on raw predictions
                        pred = diag_affine(yp_tgt[cal_mask], yt[cal_mask], yp_tgt[test_mask])
                        row["cal_r2"] = float(np.mean(r2_score(y_test, pred, multioutput="raw_values")))
                        # label-free aligned predictions + supervised affine
                        pred2 = diag_affine(yp_lf[cal_mask], yt[cal_mask], yp_lf[test_mask])
                        row["lf_plus_cal_r2"] = float(np.mean(r2_score(y_test, pred2, multioutput="raw_values")))
                        # raw zero-shot on the same held-out trials
                        row["zero_shot_same_test_r2"] = float(np.mean(r2_score(y_test, yp_tgt[test_mask], multioutput="raw_values")))
                        rows.append(row)
            print(str(src["date"]), "->", str(tgt["date"]), flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "combined_pairs.csv", index=False)
    summary = {"n_sessions": len(sessions), "n_pairs": len(sessions) * (len(sessions) - 1),
               "seeds": SEEDS, "k_values": K_VALUES, "conditions": {}}
    # label-free/zero-shot are duplicated per seed/k; summarize one copy via groupby
    base = df.drop_duplicates(subset=["source_date", "target_date", "method"])
    for method in ["raw", "ea"]:
        sub0 = base[base.method == method]
        for col in ["zero_shot_r2", "label_free_r2"]:
            summary["conditions"][f"{method}_{col}"] = {
                "mean": float(sub0[col].mean()), "sd": float(sub0[col].std()),
            }
    for k in K_VALUES:
        sub = df[df.k_trials == k]
        for method in ["raw", "ea"]:
            sub_m = sub[sub.method == method]
            for col in ["zero_shot_same_test_r2", "cal_r2", "lf_plus_cal_r2"]:
                summary["conditions"][f"{method}_{col}_{k}trial"] = {
                    "mean": float(sub_m[col].mean()), "sd": float(sub_m[col].std()),
                }
            gain = (sub_m["lf_plus_cal_r2"] - sub_m["cal_r2"]) * 100
            summary["conditions"][f"{method}_lf_gain_over_cal_{k}trial_pp"] = {
                "mean": float(gain.mean()), "sd": float(gain.std()),
                "n_improved": int((gain > 0).sum()), "n": int(len(gain)),
            }
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))

    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    labels = ["raw\nzero-shot", "raw\n1 trial", "raw\nLF + 1 trial", "raw\n3 trials", "raw\nLF + 3 trials",
              "EA\nzero-shot", "EA\n1 trial", "EA\nLF + 1 trial", "EA\n3 trials", "EA\nLF + 3 trials"]
    # use same-test zero-shot for the first,1,3 bars; LF+cal from combined
    means = []
    for method in ["raw", "ea"]:
        means.append(float(df[(df.method == method) & (df.k_trials == 1)]["zero_shot_same_test_r2"].mean()))
        for k in K_VALUES:
            sub = df[(df.method == method) & (df.k_trials == k)]
            means.append(float(sub["cal_r2"].mean()))
            means.append(float(sub["lf_plus_cal_r2"].mean()))
    # This loop creates 5 means per method? 1 + 2*2 =5: yes
    # labels list order: raw zero, raw 1, raw LF+1, raw 3, raw LF+3 ...
    bars = ax.bar(labels, means, color=["#A6A6A6", "#4472C4", "#4472C4", "#4472C4", "#4472C4",
                                        "#A6A6A6", "#ED7D31", "#ED7D31", "#ED7D31", "#ED7D31"])
    ax.axhline(0, color="black", lw=.8)
    ax.set_ylim(-0.7, 0.4)
    ax.set_ylabel("Velocity decoding R²")
    ax.set_title("FALCON H1: label-free output alignment + supervised output calibration")
    for b, v in zip(bars, means):
        ax.text(b.get_x() + b.get_width() / 2, v + (0.015 if v >= 0 else -0.025), f"{v:.3f}",
                ha="center", va="bottom" if v >= 0 else "top", fontsize=7)
    plt.xticks(rotation=25, ha="right", fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "combined_compare.png", dpi=160)
    plt.close(fig)
    print("saved", OUT)


if __name__ == "__main__":
    main()
