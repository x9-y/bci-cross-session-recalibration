"""Label-free output distribution alignment for FALCON H1 cross-day decoding.

Uses the 6 sessions (one per date; 30 ordered cross-day pairs) and cached
features. Source decoder is RidgeCV. Two output-space, label-free alignments
of target predictions are tested:
- to_source_true: match per-dim mean/std of target predictions to source TRUE
  velocity mean/std (known from source labels).
- to_source_pred: match per-dim mean/std of target predictions to source
  predictions on source data.
Also compares zero-shot raw/EA and previous output-calibration reference points.
No target labels are used by the alignment.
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
OUT = OUTPUT_ROOT / "falcon_h1_output_alignment_results"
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


def align_stats(yp, y_ref):
    """Match each dimension's mean/std of yp to reference y_ref."""
    mu = yp.mean(axis=0)
    sd = yp.std(axis=0)
    sd[sd == 0] = 1
    mu_ref = y_ref.mean(axis=0)
    sd_ref = y_ref.std(axis=0)
    return (yp - mu) / sd * sd_ref + mu_ref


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
            Xt, yt = tgt["X"], tgt["y"]
            for method, Fs, Ft in [
                ("raw", Xs, Xt),
                ("ea", whiten(Xs), whiten(Xt)),
            ]:
                model = fit_source(Fs, ys)
                yp_src = model.predict(Fs)
                yp_tgt = model.predict(Ft)
                row = {
                    "source_date": str(src["date"]),
                    "target_date": str(tgt["date"]),
                    "method": method,
                    "n_target_bins": len(yt),
                    "zero_shot_r2": float(np.mean(r2_score(yt, yp_tgt, multioutput="raw_values"))),
                }
                for name, ref in [("to_source_true", ys), ("to_source_pred", yp_src)]:
                    yp_aligned = align_stats(yp_tgt, ref)
                    row[f"{name}_r2"] = float(np.mean(r2_score(yt, yp_aligned, multioutput="raw_values")))
                rows.append(row)
            print(str(src["date"]), "->", str(tgt["date"]), flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "output_alignment_pairs.csv", index=False)
    summary = {"n_sessions": len(sessions), "n_pairs": len(sessions) * (len(sessions) - 1), "conditions": {}}
    for method in ["raw", "ea"]:
        sub = df[df.method == method]
        for col in ["zero_shot_r2", "to_source_true_r2", "to_source_pred_r2"]:
            summary["conditions"][f"{method}_{col}"] = {
                "mean": float(sub[col].mean()),
                "sd": float(sub[col].std()),
                "median": float(sub[col].median()),
            }
        for col in ["to_source_true_r2", "to_source_pred_r2"]:
            gain = (sub[col] - sub["zero_shot_r2"]) * 100
            summary["conditions"][f"{method}_{col}_gain_pp"] = {
                "mean": float(gain.mean()),
                "sd": float(gain.std()),
                "n_improved": int((gain > 0).sum()),
                "n": int(len(gain)),
            }
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))

    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    labels = ["raw\nzero-shot", "raw\n→source true", "raw\n→source pred",
              "EA\nzero-shot", "EA\n→source true", "EA\n→source pred"]
    means = [
        df[df.method == "raw"]["zero_shot_r2"].mean(),
        df[df.method == "raw"]["to_source_true_r2"].mean(),
        df[df.method == "raw"]["to_source_pred_r2"].mean(),
        df[df.method == "ea"]["zero_shot_r2"].mean(),
        df[df.method == "ea"]["to_source_true_r2"].mean(),
        df[df.method == "ea"]["to_source_pred_r2"].mean(),
    ]
    bars = ax.bar(labels, means, color=["#A6A6A6", "#4472C4", "#4472C4", "#A6A6A6", "#ED7D31", "#ED7D31"])
    ax.axhline(0, color="black", lw=.8)
    ax.set_ylim(-0.8, 0.4)
    ax.set_ylabel("Velocity decoding R²")
    ax.set_title("FALCON H1: label-free output distribution alignment")
    for b, v in zip(bars, means):
        ax.text(b.get_x() + b.get_width() / 2, v + (0.015 if v >= 0 else -0.025), f"{v:.3f}",
                ha="center", va="bottom" if v >= 0 else "top", fontsize=8)
    plt.xticks(rotation=15, ha="right")
    fig.tight_layout()
    fig.savefig(OUT / "output_alignment_compare.png", dpi=160)
    plt.close(fig)
    print("saved", OUT)


if __name__ == "__main__":
    main()
