"""Multi-session source decoders with full (transductive) Euclidean alignment.

Checks whether feature alignment helps on top of the multi-session source model,
before implementing a causal streaming version.
"""

from pathlib import Path
import json

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score

from h1_official_metric_multisession import (
    DATA,
    CONDITIONS,
    fit_model,
    load_session,
)

from h1_config import OUTPUT_ROOT

OUT = OUTPUT_ROOT / "h1_official_metric_multisession_ea_results"
OUT.mkdir(parents=True, exist_ok=True)


def fit_whitener(X, reg=1e-4):
    mu = X.mean(axis=0)
    Xc = X - mu
    C = (Xc.T @ Xc) / len(Xc) + reg * np.eye(X.shape[1])
    vals, vecs = np.linalg.eigh(C)
    W = vecs @ np.diag(1.0 / np.sqrt(np.maximum(vals, 1e-9))) @ vecs.T
    return mu, W


def apply_whitener(X, mu, W):
    return (X - mu) @ W


def main():
    sessions = []
    for path in sorted(DATA.glob("*.nwb")):
        if path.stat().st_size < 2_000_000:
            continue
        s = load_session(path)
        sessions.append(s)
        print("loaded", s["name"], flush=True)

    rows = []
    for cond in CONDITIONS:
        for ti, tgt in enumerate(sessions):
            sources = [s for j, s in enumerate(sessions) if j != ti] if cond == "loso" else [
                s for s in sessions if s["date"] != tgt["date"]
            ]
            Xs, ys, Xraw = [], [], []
            for s in sources:
                # source whitening uses all features (no target labels)
                mu_s, W_s = fit_whitener(s["F"])
                Xs.append(apply_whitener(s["F"][s["valid"]], mu_s, W_s))
                ys.append(s["y"][s["valid"]])
                Xraw.append(s["F"][s["valid"]])
            X_ea = np.concatenate(Xs, axis=0)
            y = np.concatenate(ys, axis=0)
            model_ea = fit_model(X_ea, y)
            model_raw = fit_model(np.concatenate(Xraw, axis=0), y)
            # full transductive target whitening using all target bins
            mu_t, W_t = fit_whitener(tgt["F"])
            pred_ea = model_ea.predict(apply_whitener(tgt["F"], mu_t, W_t))
            pred_raw = model_raw.predict(tgt["F"])
            for method, pred in [("raw", pred_raw), ("ea_full", pred_ea)]:
                r2 = float(r2_score(tgt["y"][tgt["mask"]], pred[tgt["mask"]], multioutput="variance_weighted"))
                rows.append({
                    "condition": cond, "target": tgt["name"], "target_date": tgt["date"],
                    "method": method, "n_source_sessions": len(sources),
                    "r2_evalmask": r2,
                })
            print(cond, tgt["name"], rows[-1]["r2_evalmask"], rows[-2]["r2_evalmask"], flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "ea_full_pairs.csv", index=False)
    summary = {"n_targets": len(sessions), "conditions": {}}
    for cond in CONDITIONS:
        for method in ["raw", "ea_full"]:
            sub = df[(df.condition == cond) & (df.method == method)]
            summary["conditions"][f"{cond}_{method}"] = {
                "n": int(len(sub)), "r2_mean": float(sub.r2_evalmask.mean()),
                "r2_sd": float(sub.r2_evalmask.std()),
            }
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
