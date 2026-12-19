"""Official-style FALCON H1 held-out-calib local evaluation.

Source decoder: trained on all 13 public held-in-calib sessions (RidgeCV).
Target: 14 public held-out-calib sessions (each has 3 trials; fewer trials, as
intended for few-shot recalibration). For each target session, use each single
trial as calibration (k=1) or two trials (k=2), test on the remaining trials.
Compare:
- zero-shot source decoder
- per-output-dim affine calibration on the k target calibration trials

NOTE: this is a local proxy for FALCON few-shot evaluation, not the official
hidden held-out test set / evaluator.
"""

from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pynwb import NWBHDF5IO
from scipy.signal import convolve
from sklearn.linear_model import RidgeCV
from sklearn.metrics import r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from h1_config import DATA_ROOT, FEATURE_CACHE, OUTPUT_ROOT

H1 = DATA_ROOT
IN_CACHE = FEATURE_CACHE
OUT_CACHE = H1 / "features_heldout"
OUT = OUTPUT_ROOT / "falcon_h1_heldout_results"
OUT.mkdir(exist_ok=True)
OUT_CACHE.mkdir(exist_ok=True)


def exp_filter(X, tau_ms=240.0, bin_ms=20.0, extent=1):
    t = np.arange(0, extent * tau_ms, bin_ms)
    kernel = np.exp(-t / tau_ms)
    kernel = kernel / kernel.sum()
    return np.stack(
        [convolve(X[:, c], kernel, mode="full")[: len(X)] for c in range(X.shape[1])],
        axis=1,
    ).astype(np.float32)


def load_features(path, cache_dir):
    cache = cache_dir / (path.stem + ".npz")
    if cache.exists():
        d = np.load(cache, allow_pickle=True)
        return d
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
        valid = mask & (~still)
        out = {
            "X": F[valid],
            "y": V[valid],
            "trial": trial[valid],
            "name": np.array(path.stem),
        }
    np.savez_compressed(cache, **out)
    return out


def diagonal_affine(yp_cal, y_cal, yp_test):
    out = np.empty_like(yp_test)
    for d in range(yp_cal.shape[1]):
        slope, intercept = np.polyfit(yp_cal[:, d], y_cal[:, d], 1)
        out[:, d] = slope * yp_test[:, d] + intercept
    return out


def main():
    held_in_files = sorted((H1 / "downloads" / "sub-HumanPitt-held-in-calib").glob("*.nwb"))
    Xs, ys = [], []
    for f in held_in_files:
        if f.stat().st_size < 2_000_000:
            continue
        d = load_features(f, IN_CACHE)
        Xs.append(d["X"])
        ys.append(d["y"])
    X_train = np.concatenate(Xs, axis=0)
    y_train = np.concatenate(ys, axis=0)
    print("source sessions", len(Xs), "train bins", X_train.shape, flush=True)
    source_model = make_pipeline(
        StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 13))
    ).fit(X_train, y_train)

    held_out_files = sorted((H1 / "downloads" / "sub-HumanPitt-held-out-calib").glob("*.nwb"))
    rows = []
    for f in held_out_files:
        if f.stat().st_size < 1_000_000:
            continue
        d = load_features(f, OUT_CACHE)
        Xt, yt, trial = d["X"], d["y"], d["trial"]
        trials = np.unique(trial)
        yp = source_model.predict(Xt)
        for k in [1, 2]:
            # k=1: each trial serves once as calibration (test = other 2)
            # k=2: each trial serves once as held-out test (cal = other 2)
            for chosen in trials:
                if k == 1:
                    cal_mask = trial == chosen
                    test_mask = ~cal_mask
                else:
                    test_mask = trial == chosen
                    cal_mask = ~test_mask
                test_ok = test_mask
                y_test = yt[test_ok]
                yp_test = yp[test_ok]
                zero = float(np.mean(r2_score(y_test, yp_test, multioutput="raw_values")))
                yp_cal = yp[cal_mask]
                pred = diagonal_affine(yp_cal, yt[cal_mask], yp_test)
                cal = float(np.mean(r2_score(y_test, pred, multioutput="raw_values")))
                rows.append({
                    "target": str(d["name"]),
                    "k_trials": k,
                    "test_trial": chosen,
                    "n_test_bins": int(test_ok.sum()),
                    "zero_shot_r2": zero,
                    "diag_affine_r2": cal,
                })
        print(f.stem, "done", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "heldout_calibration.csv", index=False)
    summary = {"n_heldout_sessions": int(df.target.nunique()), "k_values": [1, 2], "conditions": {}}
    for k in [1, 2]:
        sub = df[df.k_trials == k]
        for col in ["zero_shot_r2", "diag_affine_r2"]:
            summary["conditions"][f"{col}_{k}trial"] = {
                "mean": float(sub[col].mean()),
                "sd": float(sub[col].std()),
            }
        diff = (sub["diag_affine_r2"] - sub["zero_shot_r2"]) * 100
        summary["conditions"][f"gain_{k}trial_pp"] = {
            "mean": float(diff.mean()),
            "sd": float(diff.std()),
            "n_improved": int((diff > 0).sum()),
            "n": int(len(diff)),
        }
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))

    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    labels = ["zero-shot", "diag affine\n1 trial", "diag affine\n2 trials"]
    means = [
        float(df[df.k_trials == 1]["zero_shot_r2"].mean()),
        float(df[df.k_trials == 1]["diag_affine_r2"].mean()),
        float(df[df.k_trials == 2]["diag_affine_r2"].mean()),
    ]
    bars = ax.bar(labels, means, color=["#A6A6A6", "#4472C4", "#4472C4"])
    ax.axhline(0, color="black", lw=.8)
    ax.set_ylim(-0.7, 0.5)
    ax.set_ylabel("Velocity decoding R²")
    ax.set_title("FALCON H1 held-out-calib: zero-shot vs output calibration")
    for b, v in zip(bars, means):
        ax.text(b.get_x() + b.get_width() / 2, v + (0.02 if v >= 0 else -0.03), f"{v:.3f}",
                ha="center", va="bottom" if v >= 0 else "top", fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "heldout_calibration.png", dpi=160)
    plt.close(fig)
    print("saved", OUT)


if __name__ == "__main__":
    main()
