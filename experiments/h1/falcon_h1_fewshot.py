"""Few-shot target-session calibration on FALCON H1 cross-day pairs.

Uses one session per recorded date (6 sessions -> 30 ordered cross-day pairs).
For k in {1, 3} target trials (20 ms bins), compares:
- zero-shot source-only decoder on the same held-out target trials
- source + k target trials, raw features
- source + k target trials, Euclidean-aligned features
All models are RidgeCV; features/target follow the H1 starter-style preprocessing
already cached in external/falcon_h1/features/*.npz.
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
OUT = OUTPUT_ROOT / "falcon_h1_fewshot_results"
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


def fit_ridge(X, y):
    model = make_pipeline(
        StandardScaler(),
        RidgeCV(alphas=np.logspace(-3, 3, 13)),
    )
    model.fit(X, y)
    return model


def main():
    files = sorted(CACHE.glob("*.npz"))
    by_date = {}
    for f in files:
        d = np.load(f, allow_pickle=True)
        date = str(d["date"])
        if date not in by_date or len(d["X"]) > len(by_date[date]["X"]):
            by_date[date] = d
    sessions = [by_date[k] for k in sorted(by_date)]
    print("selected sessions:", [(str(s["name"]), len(s["X"]), len(np.unique(s["trial"]))) for s in sessions], flush=True)

    rows = []
    for i, src in enumerate(sessions):
        for j, tgt in enumerate(sessions):
            if i == j:
                continue
            Xs, ys = src["X"], src["y"]
            Xt, yt, trial_t = tgt["X"], tgt["y"], tgt["trial"]
            Xs_ea = whiten(Xs)
            Xt_ea = whiten(Xt)
            trials = np.unique(trial_t)
            for seed in SEEDS:
                rng = np.random.default_rng(seed)
                for k in K_VALUES:
                    chosen = rng.choice(trials, size=k, replace=False)
                    cal_mask = np.isin(trial_t, chosen)
                    test_mask = ~cal_mask
                    split_id = (str(src["name"]), str(tgt["name"]), seed, k)
                    row = {
                        "source": str(src["name"]),
                        "target": str(tgt["name"]),
                        "source_date": str(src["date"]),
                        "target_date": str(tgt["date"]),
                        "seed": seed,
                        "k_trials": k,
                        "n_test_bins": int(test_mask.sum()),
                    }
                    # Source-only predictions (same held-out target trials).
                    for method, Xa, Xb in [
                        ("raw", Xs, Xt),
                        ("ea", Xs_ea, Xt_ea),
                    ]:
                        base_model = fit_ridge(Xa, ys)
                        r2_base = r2_score(
                            yt[test_mask], base_model.predict(Xb[test_mask]),
                            multioutput="raw_values",
                        )
                        # Retrain with source + target calibration bins.
                        X_train = np.concatenate([Xa, Xb[cal_mask]], axis=0)
                        y_train = np.concatenate([ys, yt[cal_mask]], axis=0)
                        cal_model = fit_ridge(X_train, y_train)
                        r2_cal = r2_score(
                            yt[test_mask], cal_model.predict(Xb[test_mask]),
                            multioutput="raw_values",
                        )
                        row[f"{method}_zero_shot_r2"] = float(np.mean(r2_base))
                        row[f"{method}_cal_r2"] = float(np.mean(r2_cal))
                    rows.append(row)
            print(str(src["date"]), "->", str(tgt["date"]), "done", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "fewshot_pairs.csv", index=False)
    summary = {"n_source_sessions": len(sessions), "n_ordered_pairs": len(sessions) * (len(sessions) - 1),
               "k_values": K_VALUES, "seeds": SEEDS, "conditions": {}}
    for k in K_VALUES:
        for method in ["raw", "ea"]:
            sub = df[df.k_trials == k]
            for kind in ["zero_shot", "cal"]:
                vals = sub[f"{method}_{kind}_r2"]
                summary["conditions"][f"{method}_{kind}_{k}trial"] = {
                    "mean": float(vals.mean()),
                    "sd": float(vals.std()),
                }
            diff = (sub[f"{method}_cal_r2"] - sub[f"{method}_zero_shot_r2"]) * 100
            summary["conditions"][f"{method}_improvement_{k}trial_pp"] = {
                "mean": float(diff.mean()),
                "sd": float(diff.std()),
            }
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))

    # Plot: zero-shot vs 1-trial vs 3-trial calibration, raw and EA.
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    labels = ["raw\nzero-shot", "raw\n1 trial", "raw\n3 trials",
              "EA\nzero-shot", "EA\n1 trial", "EA\n3 trials"]
    vals, errs = [], []
    for method in ["raw", "ea"]:
        for k in [0] + K_VALUES:
            if k == 0:
                # zero-shot is repeated per seed/k; average its repeated values
                v = df[df.k_trials == K_VALUES[0]][f"{method}_zero_shot_r2"]
            else:
                v = df[df.k_trials == k][f"{method}_zero_shot_r2"]
            vals.append(float(v.mean()))
            errs.append(float(v.std()))
        # replace zero-shot bars: above loop adds 3 zero-shot means (same repeated); fix below by using all
    # simpler recompute: zero-shot from any k group, calibration from specific k
    base_raw = float(df[df.k_trials == 1]["raw_zero_shot_r2"].mean())
    base_ea = float(df[df.k_trials == 1]["ea_zero_shot_r2"].mean())
    means = [base_raw,
             float(df[df.k_trials == 1]["raw_cal_r2"].mean()),
             float(df[df.k_trials == 3]["raw_cal_r2"].mean()),
             base_ea,
             float(df[df.k_trials == 1]["ea_cal_r2"].mean()),
             float(df[df.k_trials == 3]["ea_cal_r2"].mean())]
    bars = ax.bar(labels, means, yerr=[0, 0, 0, 0, 0, 0],
                  color=["#A6A6A6", "#4472C4", "#4472C4", "#A6A6A6", "#ED7D31", "#ED7D31"])
    ax.axhline(0, color="black", lw=0.8)
    ax.set_ylim(-0.8, 0.8)
    ax.set_ylabel("Velocity decoding R²")
    ax.set_title("FALCON H1: zero-shot vs few-shot target-session calibration")
    for b, v in zip(bars, means):
        ax.text(b.get_x() + b.get_width() / 2, v + (0.02 if v >= 0 else -0.03), f"{v:.3f}",
                ha="center", va="bottom" if v >= 0 else "top", fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "fewshot_compare.png", dpi=160)
    plt.close(fig)
    print("saved", OUT)


if __name__ == "__main__":
    main()
