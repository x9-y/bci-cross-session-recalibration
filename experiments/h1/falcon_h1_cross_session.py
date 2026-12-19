"""Cross-session velocity decoding on FALCON H1 (draft, open assets).

Preprocessing follows the official falcon-challenge H1 starter:
- 20 ms spike-count bins
- causal exponential filter (tau = 240 ms, extent = 1)
- target: OpenLoopKinematicsVelocity
- exclude eval_mask == False and "still" bins (|velocity| < 0.001 in all dims)

Compares:
- raw: standardize each source session's features and fit RidgeCV
- ea: Euclidean alignment of each session's feature covariance (unlabeled),
      then standardize and fit RidgeCV on the source
- within-session reference: random 80/20 split of a single session
"""

from pathlib import Path
import json

import numpy as np
import pandas as pd
from pynwb import NWBHDF5IO
from scipy.signal import convolve
from sklearn.linear_model import RidgeCV
from sklearn.metrics import r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from h1_config import DATA_ROOT, FEATURE_CACHE, OUTPUT_ROOT

ROOT = DATA_ROOT / "downloads" / "sub-HumanPitt-held-in-calib"
CACHE = FEATURE_CACHE
OUT = OUTPUT_ROOT / "falcon_h1_cross_session_results"
OUT.mkdir(exist_ok=True)
CACHE.mkdir(parents=True, exist_ok=True)
RNG = np.random.default_rng(42)


def exp_filter(X, tau_ms=240.0, bin_ms=20.0, extent=1):
    t = np.arange(0, extent * tau_ms, bin_ms)
    kernel = np.exp(-t / tau_ms)
    kernel = kernel / kernel.sum()
    return np.stack(
        [convolve(X[:, c], kernel, mode="full")[: len(X)] for c in range(X.shape[1])],
        axis=1,
    ).astype(np.float32)


def load_session(path):
    cache = CACHE / (path.stem + ".npz")
    if cache.exists():
        d = np.load(cache, allow_pickle=True)
        return {k: d[k] for k in d.files}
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
            "date": np.array(path.stem.split("ses-")[1].split("T")[0]),
            "name": np.array(path.stem),
        }
    np.savez_compressed(cache, **out)
    return out


def whiten(X, reg=1e-4):
    mu = X.mean(axis=0)
    Xc = X - mu
    C = (Xc.T @ Xc) / len(Xc) + reg * np.eye(X.shape[1])
    vals, vecs = np.linalg.eigh(C)
    W = vecs @ np.diag(1.0 / np.sqrt(np.maximum(vals, 1e-9))) @ vecs.T
    return Xc @ W


def fit_ridge(X_train, y_train, X_test):
    model = make_pipeline(
        StandardScaler(),
        RidgeCV(alphas=np.logspace(-3, 3, 13)),
    )
    model.fit(X_train, y_train)
    return model.predict(X_test), model


def main():
    files = sorted(ROOT.glob("*.nwb"))
    sessions = []
    for p in files:
        if p.stat().st_size < 2_000_000:
            continue
        try:
            d = load_session(p)
        except Exception as exc:
            print("skip", p.name, type(exc).__name__)
            continue
        sessions.append(d)
        print(p.name, d["X"].shape, "valid_bins", len(d["X"]), flush=True)

    # Within-session random 80/20 reference.
    within = []
    for s in sessions:
        n = len(s["X"])
        idx = RNG.permutation(n)
        cut = int(0.8 * n)
        tr, te = idx[:cut], idx[cut:]
        pred, _ = fit_ridge(s["X"][tr], s["y"][tr], s["X"][te])
        r2 = r2_score(s["y"][te], pred, multioutput="raw_values")
        within.append(float(np.mean(r2)))
    within_summary = {"mean": float(np.mean(within)), "sd": float(np.std(within))}
    print("within-session R2", within_summary, flush=True)

    rows = []
    for i, src in enumerate(sessions):
        for j, tgt in enumerate(sessions):
            if i == j:
                continue
            same_day = bool(src["date"] == tgt["date"])
            for method in ["raw", "ea"]:
                if method == "raw":
                    Xs, Xt = src["X"], tgt["X"]
                else:
                    Xs, Xt = whiten(src["X"]), whiten(tgt["X"])
                pred, model = fit_ridge(Xs, src["y"], Xt)
                r2 = float(np.mean(r2_score(tgt["y"], pred, multioutput="raw_values")))
                rows.append({
                    "source": str(src["name"]),
                    "target": str(tgt["name"]),
                    "source_date": str(src["date"]),
                    "target_date": str(tgt["date"]),
                    "same_day": same_day,
                    "method": method,
                    "r2": r2,
                    "alpha": float(model.named_steps["ridgecv"].alpha_),
                })
        if (i + 1) % 2 == 0:
            pd.DataFrame(rows).to_csv(OUT / "pairs.csv", index=False)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "pairs.csv", index=False)

    summary = {
        "n_sessions": len(sessions),
        "within_session": within_summary,
        "pairs": {},
    }
    for scope, sub in [("all", df), ("same_day", df[df.same_day]),
                       ("cross_day", df[~df.same_day])]:
        summary["pairs"][scope] = {}
        for method in ["raw", "ea"]:
            vals = sub[sub.method == method]["r2"]
            summary["pairs"][scope][method] = {
                "mean": float(vals.mean()),
                "sd": float(vals.std()),
                "n_pairs": int(len(vals)),
            }
    # pair-level EA vs raw comparison
    pivot = df.pivot_table(
        index=["source", "target", "same_day"], columns="method", values="r2"
    ).reset_index()
    for scope, sub in [("all", pivot),
                       ("same_day", pivot[pivot["same_day"]]),
                       ("cross_day", pivot[~pivot["same_day"]])]:
        diff = (sub["ea"] - sub["raw"]) * 100
        summary["pairs"][scope]["ea_minus_raw_pp"] = {
            "mean": float(diff.mean()),
            "sd": float(diff.std()),
            "n_ea_better": int((diff > 0).sum()),
            "n_pairs": int(len(diff)),
        }
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("saved", OUT)


if __name__ == "__main__":
    main()
