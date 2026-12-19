"""Re-evaluate FALCON H1 held-in cross-session raw/EA with the official-style metric.

Unlike the earlier valid-bin R2 analysis, this script:
- loads all timesteps of each session (not just moving bins);
- evaluates on the full eval_mask with variance-weighted R2 (official FALCON metric);
- also reports the older moving-bin, per-dimension mean R2 for comparison.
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

from h1_config import DATA_ROOT, OUTPUT_ROOT

DATA = DATA_ROOT / "downloads" / "sub-HumanPitt-held-in-calib"
OUT = OUTPUT_ROOT / "h1_official_metric_results"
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
    valid = mask & ~still
    return {
        "F": F,
        "y": V,
        "mask": mask,
        "valid": valid,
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


def official_r2(y, yp, mask):
    return float(r2_score(y[mask], yp[mask], multioutput="variance_weighted"))


def old_r2(y, yp, valid):
    return float(r2_score(y[valid], yp[valid], multioutput="raw_values").mean())


def main():
    files = sorted(DATA.glob("*.nwb"))
    sessions = []
    for path in files:
        if path.stat().st_size < 2_000_000:
            continue
        s = load_session(path)
        sessions.append(s)
        print("loaded", s["name"], s["F"].shape, int(s["valid"].sum()), flush=True)

    rows = []
    for si, src in enumerate(sessions):
        # raw model trained on source moving bins
        raw_model = fit_model(src["F"][src["valid"]], src["y"][src["valid"]])
        # EA: whiten source/target with their own moving-bin covariance
        smu, sW = fit_whitener(src["F"][src["valid"]])
        S_ea_train = (src["F"][src["valid"]] - smu) @ sW
        ea_model = fit_model(S_ea_train, src["y"][src["valid"]])
        for ti, tgt in enumerate(sessions):
            if si == ti:
                continue
            if src["date"] == tgt["date"]:
                continue
            tmu, tW = fit_whitener(tgt["F"][tgt["valid"]])
            T_ea = (tgt["F"] - tmu) @ tW
            pred_raw = raw_model.predict(tgt["F"])
            pred_ea = ea_model.predict(T_ea)
            for method, pred in [("raw", pred_raw), ("ea", pred_ea)]:
                rows.append({
                    "source": src["name"],
                    "target": tgt["name"],
                    "source_date": src["date"],
                    "target_date": tgt["date"],
                    "method": method,
                    "n_eval_bins": int(tgt["mask"].sum()),
                    "n_moving_bins": int(tgt["valid"].sum()),
                    "r2_official_evalmask": official_r2(tgt["y"], pred, tgt["mask"]),
                    "r2_old_valid_mean": old_r2(tgt["y"], pred, tgt["valid"]),
                })
        print("source done", src["name"], flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "official_metric_pairs.csv", index=False)
    summary = {"n_sessions": len(sessions), "n_pairs": len(df) // 2, "conditions": {}}
    for method in ["raw", "ea"]:
        sub = df[df.method == method]
        for col in ["r2_official_evalmask", "r2_old_valid_mean"]:
            summary["conditions"][f"{method}_{col}"] = {
                "mean": float(sub[col].mean()),
                "sd": float(sub[col].std()),
                "median": float(sub[col].median()),
            }
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
