"""Label-free output distribution alignment for multi-session H1 sources.

Compares raw predictions, label-free alignment of target predictions to source
predictions (or source true velocities), and 1-trial supervised calibration,
under the official-style metric on the full target eval_mask.
"""

from pathlib import Path
import json

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score

from h1_official_metric_multisession import DATA, CONDITIONS, fit_model, diag_affine, load_session
from h1_config import OUTPUT_ROOT

OUT = OUTPUT_ROOT / "h1_official_metric_label_free_results"
OUT.mkdir(parents=True, exist_ok=True)
CAL_SEEDS = [0, 1, 2]


def align_stats(yp, mu_ref, sd_ref):
    mu = yp.mean(axis=0)
    sd = yp.std(axis=0)
    sd[sd == 0] = 1
    return (yp - mu) / sd * sd_ref + mu_ref


def eval_official(y, pred, mask):
    return float(r2_score(y[mask], pred[mask], multioutput="variance_weighted"))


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
            X = np.concatenate([s["F"][s["valid"]] for s in sources], axis=0)
            y = np.concatenate([s["y"][s["valid"]] for s in sources], axis=0)
            model = fit_model(X, y)
            yp = model.predict(tgt["F"])
            yp_src = model.predict(X)
            refs = {
                "to_source_pred": (yp_src.mean(axis=0), yp_src.std(axis=0)),
                "to_source_true": (y.mean(axis=0), y.std(axis=0)),
            }
            aligned = {k: align_stats(yp, mu, sd) for k, (mu, sd) in refs.items()}
            trials = np.unique(tgt["trial"])
            for cseed in CAL_SEEDS:
                rng = np.random.default_rng(cseed)
                chosen = rng.choice(trials, size=1, replace=False)
                cal = tgt["mask"] & np.isin(tgt["trial"], chosen)
                test = tgt["mask"] & ~np.isin(tgt["trial"], chosen)
                # raw + 1 trial
                a, b = diag_affine(yp[cal], tgt["y"][cal])
                raw_cal_r2 = eval_official(tgt["y"], a * yp + b, test)
                # aligned to source pred + 1 trial
                a2, b2 = diag_affine(aligned["to_source_pred"][cal], tgt["y"][cal])
                aligned_cal_r2 = eval_official(tgt["y"], a2 * aligned["to_source_pred"] + b2, test)
                rows.append({
                    "condition": cond, "target": tgt["name"], "target_date": tgt["date"],
                    "cal_seed": cseed,
                    "raw_zero_shot": eval_official(tgt["y"], yp, tgt["mask"]),
                    "to_source_pred": eval_official(tgt["y"], aligned["to_source_pred"], tgt["mask"]),
                    "to_source_true": eval_official(tgt["y"], aligned["to_source_true"], tgt["mask"]),
                    "raw_plus_1trial": raw_cal_r2,
                    "to_source_pred_plus_1trial": aligned_cal_r2,
                })
            print(cond, tgt["name"], flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "label_free_targets.csv", index=False)
    summary = {"n_targets": len(sessions), "conditions": {}}
    methods = ["raw_zero_shot", "to_source_pred", "to_source_true", "raw_plus_1trial", "to_source_pred_plus_1trial"]
    for cond in CONDITIONS:
        for method in methods:
            sub = df[df.condition == cond]
            summary["conditions"][f"{cond}_{method}"] = {
                "n": int(len(sub)), "r2_mean": float(sub[method].mean()), "r2_sd": float(sub[method].std())
            }
        base = df[df.condition == cond]["raw_zero_shot"]
        for method in ["to_source_pred", "to_source_true"]:
            sub = df[df.condition == cond]
            gain = (sub[method] - sub["raw_zero_shot"]) * 100
            summary["conditions"][f"{cond}_{method}_gain_pp"] = {
                "mean": float(gain.mean()), "n_improved": int((gain > 0).sum()), "n": int(len(gain))
            }
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
