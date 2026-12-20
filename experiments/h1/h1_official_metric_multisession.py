"""H1 calibration with multi-session source decoders (official-style metric).

Conditions:
- loso: train on all other 12 held-in sessions, test target session.
- lodo: train on all sessions from other dates, test target session (no same-day data).

For target-session few-shot calibration: 1/2/3/5 target trials, 3 seeds, output
diagonal affine, evaluate on the remaining target eval_mask bins with
variance-weighted R2 (official FALCON metric style).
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
OUT = OUTPUT_ROOT / "h1_official_metric_multisession_results"
OUT.mkdir(parents=True, exist_ok=True)
K_VALUES = [1, 2, 3, 5]
SEEDS = [0, 1, 2]
CONDITIONS = ["loso", "lodo"]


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
        print("loaded", s["name"], "date", s["date"], "trials", len(np.unique(s["trial"])), flush=True)
    dates = sorted({s["date"] for s in sessions})
    print("dates", dates, flush=True)

    rows = []
    for cond in CONDITIONS:
        for ti, tgt in enumerate(sessions):
            if cond == "loso":
                sources = [s for j, s in enumerate(sessions) if j != ti]
            else:
                sources = [s for s in sessions if s["date"] != tgt["date"]]
            X = np.concatenate([s["F"][s["valid"]] for s in sources], axis=0)
            y = np.concatenate([s["y"][s["valid"]] for s in sources], axis=0)
            model = fit_model(X, y)
            yp = model.predict(tgt["F"])
            trials = np.unique(tgt["trial"])
            print(f"{cond} target {tgt['name']} source_sessions={len(sources)} source_bins={len(X)}", flush=True)
            for seed in SEEDS:
                rng = np.random.default_rng(seed)
                for k in K_VALUES:
                    chosen = rng.choice(trials, size=k, replace=False)
                    cal = tgt["mask"] & np.isin(tgt["trial"], chosen)
                    test = tgt["mask"] & ~np.isin(tgt["trial"], chosen)
                    a, b = diag_affine(yp[cal], tgt["y"][cal])
                    y_test = tgt["y"][test]
                    base_r2 = float(r2_score(y_test, yp[test], multioutput="variance_weighted"))
                    cal_r2 = float(r2_score(y_test, a * yp[test] + b, multioutput="variance_weighted"))
                    rows.append({
                        "condition": cond, "source": ";".join(s["name"] for s in sources),
                        "target": tgt["name"], "target_date": tgt["date"],
                        "n_source_sessions": len(sources),
                        "n_source_bins": int(len(X)),
                        "seed": seed, "k_trials": k,
                        "n_cal_bins": int(cal.sum()), "n_test_bins": int(test.sum()),
                        "base_r2": base_r2, "cal_r2": cal_r2,
                    })
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "targets.csv", index=False)
    summary = {"n_targets": len(sessions), "n_dates": len(dates), "conditions": {}}
    for cond in CONDITIONS:
        for k in K_VALUES:
            sub = df[(df.condition == cond) & (df.k_trials == k)]
            summary["conditions"][f"{cond}_{k}trial"] = {
                "n": int(len(sub)),
                "base_r2_mean": float(sub.base_r2.mean()),
                "base_r2_sd": float(sub.base_r2.std()),
                "cal_r2_mean": float(sub.cal_r2.mean()),
                "cal_r2_sd": float(sub.cal_r2.std()),
                "gain_pp_mean": float(((sub.cal_r2 - sub.base_r2) * 100).mean()),
                "n_improved": int((sub.cal_r2 > sub.base_r2).sum()),
            }
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
