"""Official-metric re-evaluation of H1 1/3-trial output calibration.

Selects one held-in session per date (6 sessions; 30 ordered cross-day pairs),
uses the same base Ridge model and output affine calibration as before, but
evaluates on the full eval_mask with variance-weighted R2.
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
OUT = OUTPUT_ROOT / "h1_official_metric_fewshot_results"
OUT.mkdir(parents=True, exist_ok=True)
K_VALUES = [1, 3]
SEEDS = [0, 1, 2]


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
    all_sessions = []
    for path in sorted(DATA.glob("*.nwb")):
        if path.stat().st_size < 2_000_000:
            continue
        s = load_session(path)
        all_sessions.append(s)
        print("loaded", s["name"], int(s["valid"].sum()), flush=True)
    by_date = {}
    for s in all_sessions:
        if s["date"] not in by_date or s["valid"].sum() > by_date[s["date"]]["valid"].sum():
            by_date[s["date"]] = s
    sessions = [by_date[k] for k in sorted(by_date)]
    print("selected", [s["name"] for s in sessions], flush=True)

    rows = []
    for si, src in enumerate(sessions):
        raw_model = fit_model(src["F"][src["valid"]], src["y"][src["valid"]])
        smu, sW = fit_whitener(src["F"][src["valid"]])
        ea_model = fit_model((src["F"][src["valid"]] - smu) @ sW, src["y"][src["valid"]])
        for ti, tgt in enumerate(sessions):
            if si == ti:
                continue
            tmu, tW = fit_whitener(tgt["F"][tgt["valid"]])
            pred_by_method = {
                "raw": raw_model.predict(tgt["F"]),
                "ea": ea_model.predict((tgt["F"] - tmu) @ tW),
            }
            trials = np.unique(tgt["trial"])
            for seed in SEEDS:
                rng = np.random.default_rng(seed)
                for k in K_VALUES:
                    chosen = rng.choice(trials, size=k, replace=False)
                    cal = tgt["mask"] & np.isin(tgt["trial"], chosen)
                    test = tgt["mask"] & ~np.isin(tgt["trial"], chosen)
                    for method, pred in pred_by_method.items():
                        a, b = diag_affine(pred[cal], tgt["y"][cal])
                        y_test = tgt["y"][test]
                        base_r2 = float(r2_score(y_test, pred[test], multioutput="variance_weighted"))
                        cal_r2 = float(r2_score(y_test, a * pred[test] + b, multioutput="variance_weighted"))
                        rows.append({
                            "source": src["name"], "target": tgt["name"],
                            "source_date": src["date"], "target_date": tgt["date"],
                            "seed": seed, "k_trials": k, "method": method,
                            "n_cal_bins": int(cal.sum()), "n_test_bins": int(test.sum()),
                            "base_r2": base_r2, "cal_r2": cal_r2,
                        })
            print("pair done", src["date"], "->", tgt["date"], flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "pairs.csv", index=False)
    summary = {"n_sessions": len(sessions), "n_pairs": len(sessions) * (len(sessions) - 1), "conditions": {}}
    for k in K_VALUES:
        sub = df[df.k_trials == k]
        for method in ["raw", "ea"]:
            sm = sub[sub.method == method]
            for col in ["base_r2", "cal_r2"]:
                summary["conditions"][f"{method}_{col}_{k}trial"] = {
                    "mean": float(sm[col].mean()), "sd": float(sm[col].std())
                }
            gain = (sm["cal_r2"] - sm["base_r2"]) * 100
            summary["conditions"][f"{method}_gain_{k}trial_pp"] = {
                "mean": float(gain.mean()), "sd": float(gain.std()),
                "n_improved": int((gain > 0).sum()), "n": int(len(gain))
            }
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
