"""Causal streaming Euclidean alignment for multi-session H1 source decoders.

Full EA uses all target bins (transductive) and is not directly usable in a
streaming submission. Here each target block is transformed using only target
bins observed before that block; initial whitening uses the first B bins.
Evaluate raw, full EA, and causal EA on the same post-burn-in eval_mask subset.
"""

from pathlib import Path
import json

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score

from h1_official_metric_multisession import DATA, CONDITIONS, fit_model, load_session
from h1_official_metric_multisession_ea import fit_whitener, apply_whitener
from h1_config import OUTPUT_ROOT

OUT = OUTPUT_ROOT / "h1_official_metric_causal_ea_results"
OUT.mkdir(parents=True, exist_ok=True)
BURN_INS = [250, 500]
BLOCK = 100
REG = 1e-4


def causal_whiten(F, burn_in, block=BLOCK):
    """Return whitened target features using only past target bins.

    Predictions for bins before burn_in are left as zero/not scored.
    """
    T, d = F.shape
    out = np.zeros_like(F, dtype=np.float64)
    s1 = F[:burn_in].sum(axis=0)
    s2 = F[:burn_in].T @ F[:burn_in]
    n = burn_in
    start = burn_in
    while start < T:
        end = min(T, start + block)
        mu = s1 / n
        C = s2 / n - np.outer(mu, mu) + REG * np.eye(d)
        vals, vecs = np.linalg.eigh(C)
        W = vecs @ np.diag(1.0 / np.sqrt(np.maximum(vals, 1e-9))) @ vecs.T
        out[start:end] = (F[start:end] - mu) @ W
        blockF = F[start:end]
        s1 += blockF.sum(axis=0)
        s2 += blockF.T @ blockF
        n += len(blockF)
        start = end
    return out


def eval_r2(y, pred, score_mask):
    return float(r2_score(y[score_mask], pred[score_mask], multioutput="variance_weighted"))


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
            mu_t, W_t = fit_whitener(tgt["F"])
            pred_full_ea = model_ea.predict(apply_whitener(tgt["F"], mu_t, W_t))
            pred_raw = model_raw.predict(tgt["F"])
            for burn_in in BURN_INS:
                # use only eval_mask bins at/after burn-in for all methods
                score_mask = tgt["mask"].copy()
                score_mask[:burn_in] = False
                pred_causal = model_ea.predict(causal_whiten(tgt["F"], burn_in))
                for method, pred in [("raw", pred_raw), ("ea_full", pred_full_ea), ("ea_causal", pred_causal)]:
                    rows.append({
                        "condition": cond, "target": tgt["name"], "target_date": tgt["date"],
                        "burn_in_bins": burn_in, "method": method,
                        "n_score_bins": int(score_mask.sum()),
                        "r2_evalmask": eval_r2(tgt["y"], pred, score_mask),
                    })
            print(cond, tgt["name"], flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "causal_ea_pairs.csv", index=False)
    summary = {"n_targets": len(sessions), "burn_ins": BURN_INS, "conditions": {}}
    for cond in CONDITIONS:
        for burn_in in BURN_INS:
            for method in ["raw", "ea_full", "ea_causal"]:
                sub = df[(df.condition == cond) & (df.burn_in_bins == burn_in) & (df.method == method)]
                summary["conditions"][f"{cond}_{burn_in}_{method}"] = {
                    "n": int(len(sub)),
                    "r2_mean": float(sub.r2_evalmask.mean()),
                    "r2_sd": float(sub.r2_evalmask.std()),
                }
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
