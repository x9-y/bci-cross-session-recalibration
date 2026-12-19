"""Output-layer calibration on FALCON H1 cross-day pairs.

For each source->target pair (6 sessions, one per date; 30 ordered cross-day
pairs), fit a decoder on the source, predict target velocities, and use k=1 or 3
target trials to fit a simple affine correction from predicted to true velocity:
- diag: one independent affine map per velocity dimension
- full: multivariate linear map from 7 predicted dims to 7 true dims

Compares zero-shot on the same held-out target trials, and records whether the
correction improves over the raw/EA source model.
"""

from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.metrics import r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from h1_config import FEATURE_CACHE, OUTPUT_ROOT

CACHE = FEATURE_CACHE
OUT = OUTPUT_ROOT / "falcon_h1_output_calibration_results"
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


def affine_diag(yp_cal, y_cal, yp_test):
    out = np.empty_like(yp_test)
    for d in range(yp_cal.shape[1]):
        slope, intercept = np.polyfit(yp_cal[:, d], y_cal[:, d], 1)
        out[:, d] = slope * yp_test[:, d] + intercept
    return out


def affine_full(yp_cal, y_cal, yp_test):
    model = LinearRegression().fit(yp_cal, y_cal)
    return model.predict(yp_test)


def main():
    files = sorted(CACHE.glob("*.npz"))
    by_date = {}
    for f in files:
        d = np.load(f, allow_pickle=True)
        date = str(d["date"])
        if date not in by_date or len(d["X"]) > len(by_date[date]["X"]):
            by_date[date] = d
    sessions = [by_date[k] for k in sorted(by_date)]
    print("selected sessions:", len(sessions), [(str(s["date"]), len(s["X"])) for s in sessions])

    rows = []
    for i, src in enumerate(sessions):
        for j, tgt in enumerate(sessions):
            if i == j:
                continue
            Xs, ys = src["X"], src["y"]
            Xt, yt, trial_t = tgt["X"], tgt["y"], tgt["trial"]
            feature_sets = {
                "raw": (Xs, Xt),
                "ea": (whiten(Xs), whiten(Xt)),
            }
            for method, (F_s, F_t) in feature_sets.items():
                model = fit_source(F_s, ys)
                yp = model.predict(F_t)
                for seed in SEEDS:
                    rng = np.random.default_rng(seed)
                    for k in K_VALUES:
                        chosen = rng.choice(np.unique(trial_t), size=k, replace=False)
                        cal_mask = np.isin(trial_t, chosen)
                        test_mask = ~cal_mask
                        y_test = yt[test_mask]
                        yp_test = yp[test_mask]
                        row = {
                            "source": str(src["name"]),
                            "target": str(tgt["name"]),
                            "source_date": str(src["date"]),
                            "target_date": str(tgt["date"]),
                            "seed": seed,
                            "k_trials": k,
                            "method": method,
                            "n_test_bins": int(test_mask.sum()),
                            "zero_shot_r2": float(np.mean(r2_score(y_test, yp_test, multioutput="raw_values"))),
                        }
                        for cal_name, fn in [("diag_affine", affine_diag), ("full_affine", affine_full)]:
                            yp_cal = yp[cal_mask]
                            pred = fn(yp_cal, yt[cal_mask], yp_test)
                            row[f"{cal_name}_r2"] = float(np.mean(r2_score(y_test, pred, multioutput="raw_values")))
                        rows.append(row)
            print(str(src["date"]), "->", str(tgt["date"]), flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "output_calibration.csv", index=False)

    summary = {"n_sessions": len(sessions), "n_pairs": len(sessions) * (len(sessions) - 1),
               "k_values": K_VALUES, "seeds": SEEDS, "conditions": {}}
    for k in K_VALUES:
        sub = df[df.k_trials == k]
        for method in ["raw", "ea"]:
            sub_m = sub[sub.method == method]
            for col in ["zero_shot_r2", "diag_affine_r2", "full_affine_r2"]:
                vals = sub_m[col]
                summary["conditions"][f"{method}_{col}_{k}trial"] = {
                    "mean": float(vals.mean()),
                    "sd": float(vals.std()),
                }
            for col in ["diag_affine_r2", "full_affine_r2"]:
                diff = (sub_m[col] - sub_m["zero_shot_r2"]) * 100
                summary["conditions"][f"{method}_{col}_gain_{k}trial_pp"] = {
                    "mean": float(diff.mean()),
                    "sd": float(diff.std()),
                    "n_improved": int((diff > 0).sum()),
                    "n": int(len(diff)),
                }
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))

    fig, ax = plt.subplots(figsize=(8.0, 4.3))
    labels = ["raw zero-shot", "raw diag\n+1 trial", "raw full\n+1 trial",
              "raw diag\n+3 trials", "raw full\n+3 trials",
              "EA zero-shot", "EA diag\n+1 trial", "EA full\n+1 trial",
              "EA diag\n+3 trials", "EA full\n+3 trials"]
    means = []
    for method in ["raw", "ea"]:
        for k in [0] + K_VALUES:
            sub = df[(df.method == method) & (df.k_trials == K_VALUES[0])]
            if k == 0:
                means.append(float(sub["zero_shot_r2"].mean()))
            else:
                sub = df[(df.method == method) & (df.k_trials == k)]
                means.append(float(sub["diag_affine_r2"].mean()))
                means.append(float(sub["full_affine_r2"].mean()))
    # The loop above adds 1 zero-shot + 2 cal per k; we need labels count 1+2+2=5 per method = 10
    labels = ["raw zero-shot", "raw diag +1", "raw full +1", "raw diag +3", "raw full +3",
              "EA zero-shot", "EA diag +1", "EA full +1", "EA diag +3", "EA full +3"]
    # recompute means cleanly
    means = []
    for method in ["raw", "ea"]:
        sub0 = df[(df.method == method) & (df.k_trials == 1)]
        means.append(float(sub0["zero_shot_r2"].mean()))
        for k in K_VALUES:
            sub = df[(df.method == method) & (df.k_trials == k)]
            means.append(float(sub["diag_affine_r2"].mean()))
            means.append(float(sub["full_affine_r2"].mean()))
    bars = ax.bar(labels, means, color=["#A6A6A6", "#4472C4", "#4472C4", "#4472C4", "#4472C4",
                                        "#A6A6A6", "#ED7D31", "#ED7D31", "#ED7D31", "#ED7D31"])
    ax.axhline(0, color="black", lw=0.8)
    ax.set_ylim(-0.7, 0.4)
    ax.set_ylabel("Velocity decoding R²")
    ax.set_title("FALCON H1: output-layer affine calibration with 1 or 3 target trials")
    for b, v in zip(bars, means):
        ax.text(b.get_x() + b.get_width() / 2, v + (0.015 if v >= 0 else -0.025), f"{v:.3f}",
                ha="center", va="bottom" if v >= 0 else "top", fontsize=7)
    plt.xticks(rotation=25, ha="right", fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "output_calibration_compare.png", dpi=160)
    plt.close(fig)
    print("saved", OUT)


if __name__ == "__main__":
    main()
