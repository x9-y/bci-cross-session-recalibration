"""Try more stable causal streaming EA variants for H1.

Variants use only target bins before each block:
- diag: diagonal covariance (running mean/variance)
- shrink_0.5: full covariance shrunk 50% toward its diagonal
- shrink_0.9: full covariance shrunk 90% toward its diagonal
- ledoit: Ledoit-Wolf covariance on all past bins
- source_prior_0.5: 50% running target covariance + 50% pooled source covariance
"""

from pathlib import Path
import json

import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf
from sklearn.metrics import r2_score

from h1_official_metric_multisession import DATA, CONDITIONS, fit_model, load_session
from h1_official_metric_multisession_ea import fit_whitener, apply_whitener
from h1_config import OUTPUT_ROOT

OUT = OUTPUT_ROOT / "h1_official_metric_causal_ea_variants_results"
OUT.mkdir(parents=True, exist_ok=True)
BURN_IN = 500
BLOCK = 100
REG = 1e-4
VARIANTS = ["diag", "shrink_0.5", "shrink_0.9", "ledoit", "source_prior_0.25", "source_prior_0.5", "source_prior_0.75", "source_prior_0.9", "source_prior_1.0"]


def invsqrt(C):
    vals, vecs = np.linalg.eigh(C)
    return vecs @ np.diag(1.0 / np.sqrt(np.maximum(vals, 1e-9))) @ vecs.T


def w_transform(X, mu, C):
    return (X - mu) @ invsqrt(C + REG * np.eye(C.shape[0]))


def source_cov(sources):
    # pooled raw-feature covariance across source sessions (for prior variant)
    Fs = [s["F"] for s in sources]
    mu = np.mean(np.concatenate([f.mean(axis=0) for f in Fs], axis=0), axis=0)
    # weighted by number of bins
    d = Fs[0].shape[1]
    total = sum(len(f) for f in Fs)
    C = np.zeros((d, d))
    for f in Fs:
        fc = f - f.mean(axis=0)
        C += fc.T @ fc
    return mu, C / total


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
                mu_s, W_s = fit_whitener(s["F"])
                Xs.append(apply_whitener(s["F"][s["valid"]], mu_s, W_s))
                Xraw.append(s["F"][s["valid"]])
                ys.append(s["y"][s["valid"]])
            y = np.concatenate(ys, axis=0)
            model_ea = fit_model(np.concatenate(Xs), y)
            model_raw = fit_model(np.concatenate(Xraw), y)
            mu_t_full, W_t_full = fit_whitener(tgt["F"])
            pred_full = model_ea.predict(apply_whitener(tgt["F"], mu_t_full, W_t_full))
            pred_raw = model_raw.predict(tgt["F"])
            _, C_src = source_cov(sources)
            F = tgt["F"]
            T = len(F)
            preds = {v: np.zeros((T, 7), dtype=np.float32) for v in VARIANTS}
            for start in range(BURN_IN, T, BLOCK):
                end = min(T, start + BLOCK)
                Ft = F[:start]
                mu = Ft.mean(axis=0)
                Fc = Ft - mu
                C_run = (Fc.T @ Fc) / len(Fc)
                for v in VARIANTS:
                    if v == "diag":
                        C = np.diag(np.diag(C_run))
                    elif v == "shrink_0.5":
                        C = 0.5 * C_run + 0.5 * np.diag(np.diag(C_run))
                    elif v == "shrink_0.9":
                        C = 0.1 * C_run + 0.9 * np.diag(np.diag(C_run))
                    elif v == "ledoit":
                        C = LedoitWolf().fit(Ft).covariance_
                    elif v.startswith("source_prior_"):
                        lam = float(v.split("_")[-1])
                        C = (1.0 - lam) * C_run + lam * C_src
                    else:
                        raise ValueError(v)
                    preds[v][start:end] = model_ea.predict(w_transform(F[start:end], mu, C))
            score = tgt["mask"].copy()
            score[:BURN_IN] = False
            for name, pred in [("raw", pred_raw), ("ea_full", pred_full)]:
                rows.append({
                    "condition": cond, "target": tgt["name"], "method": name,
                    "n_score_bins": int(score.sum()),
                    "r2": float(r2_score(tgt["y"][score], pred[score], multioutput="variance_weighted")),
                })
            for v in VARIANTS:
                rows.append({
                    "condition": cond, "target": tgt["name"], "method": f"causal_{v}",
                    "n_score_bins": int(score.sum()),
                    "r2": float(r2_score(tgt["y"][score], preds[v][score], multioutput="variance_weighted")),
                })
            print(cond, tgt["name"], flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "causal_ea_variants_pairs.csv", index=False)
    summary = {"n_targets": len(sessions), "burn_in": BURN_IN, "block": BLOCK, "conditions": {}}
    for cond in CONDITIONS:
        for method in ["raw", "ea_full"] + [f"causal_{v}" for v in VARIANTS]:
            sub = df[(df.condition == cond) & (df.method == method)]
            summary["conditions"][f"{cond}_{method}"] = {
                "n": int(len(sub)), "r2_mean": float(sub.r2.mean()), "r2_sd": float(sub.r2.std())
            }
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
