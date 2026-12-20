"""Causal streaming EA burn-in / full-eval-mask validation.

Uses the source-prior covariance blend (lambda=0.75) selected in the variants
experiment. Tests burn-ins of 250, 500, and 1000 bins. For the warm-up period
we optionally fall back to the raw model, producing predictions for the full
eval_mask; we also report scores on the post-burn-in subset.
"""

from pathlib import Path
import json

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score

from h1_official_metric_multisession import DATA, CONDITIONS, fit_model, load_session
from h1_official_metric_multisession_ea import fit_whitener, apply_whitener
from h1_config import OUTPUT_ROOT

OUT = OUTPUT_ROOT / "h1_official_metric_causal_ea_burnin_results"
OUT.mkdir(parents=True, exist_ok=True)
BURN_INS = [250, 500, 1000]
BLOCK = 100
LAM = 0.75
REG = 1e-4


def invsqrt(C):
    vals, vecs = np.linalg.eigh(C)
    return vecs @ np.diag(1.0 / np.sqrt(np.maximum(vals, 1e-9))) @ vecs.T


def source_cov(sources):
    Fs = [s["F"] for s in sources]
    total = sum(len(f) for f in Fs)
    d = Fs[0].shape[1]
    C = np.zeros((d, d))
    for f in Fs:
        fc = f - f.mean(axis=0)
        C += fc.T @ fc
    return C / total


def causal_predict(F, model, C_src, burn_in):
    T = len(F)
    pred = np.zeros((T, 7), dtype=np.float32)
    C_src = C_src.copy()
    for start in range(burn_in, T, BLOCK):
        end = min(T, start + BLOCK)
        past = F[:start]
        mu = past.mean(axis=0)
        Fc = past - mu
        C_run = (Fc.T @ Fc) / len(Fc)
        C = (1.0 - LAM) * C_run + LAM * C_src
        W = invsqrt(C + REG * np.eye(C.shape[0]))
        pred[start:end] = model.predict((F[start:end] - mu) @ W)
    return pred


def eval_r2(y, pred, mask, start=0):
    m = mask.copy()
    m[:start] = False
    return float(r2_score(y[m], pred[m], multioutput="variance_weighted"))


def main():
    sessions = []
    for path in sorted(DATA.glob("*.nwb")):
        if path.stat().st_size < 2_000_000:
            continue
        s = load_session(path)
        sessions.append(s)
        print("loaded", s["name"], "length", len(s["F"]), flush=True)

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
            mu_t, W_t = fit_whitener(tgt["F"])
            pred_full_ea = model_ea.predict(apply_whitener(tgt["F"], mu_t, W_t))
            pred_raw = model_raw.predict(tgt["F"])
            C_src = source_cov(sources)
            for burn_in in BURN_INS:
                if burn_in >= len(tgt["F"]):
                    continue
                pred_causal = causal_predict(tgt["F"], model_ea, C_src, burn_in)
                pred_hybrid = pred_raw.copy()
                pred_hybrid[burn_in:] = pred_causal[burn_in:]
                row = {
                    "condition": cond, "target": tgt["name"], "target_date": tgt["date"],
                    "burn_in": burn_in,
                    "raw_subset": eval_r2(tgt["y"], pred_raw, tgt["mask"], burn_in),
                    "full_ea_subset": eval_r2(tgt["y"], pred_full_ea, tgt["mask"], burn_in),
                    "causal_subset": eval_r2(tgt["y"], pred_causal, tgt["mask"], burn_in),
                    "raw_full": eval_r2(tgt["y"], pred_raw, tgt["mask"], 0),
                    "full_ea_full": eval_r2(tgt["y"], pred_full_ea, tgt["mask"], 0),
                    "causal_hybrid_full": eval_r2(tgt["y"], pred_hybrid, tgt["mask"], 0),
                    "n_eval_bins": int(tgt["mask"].sum()),
                    "n_eval_after_burn": int((tgt["mask"] & (np.arange(len(tgt["F"])) >= burn_in)).sum()),
                }
                rows.append(row)
            print(cond, tgt["name"], flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "burnin_targets.csv", index=False)
    summary = {"n_targets": len(sessions), "lambdas": LAM, "burn_ins": BURN_INS, "conditions": {}}
    for cond in CONDITIONS:
        for burn in BURN_INS:
            sub = df[(df.condition == cond) & (df.burn_in == burn)]
            summary["conditions"][f"{cond}_burn{burn}"] = {
                "n": int(len(sub)),
                "raw_subset": float(sub.raw_subset.mean()),
                "full_ea_subset": float(sub.full_ea_subset.mean()),
                "causal_subset": float(sub.causal_subset.mean()),
                "raw_full": float(sub.raw_full.mean()),
                "full_ea_full": float(sub.full_ea_full.mean()),
                "causal_hybrid_full": float(sub.causal_hybrid_full.mean()),
                "mean_eval_after_burn": float(sub.n_eval_after_burn.mean()),
            }
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
