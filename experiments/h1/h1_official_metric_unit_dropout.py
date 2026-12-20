"""H1 robustness to missing units at test time.

Multi-session source decoders (LOSO/LODO). For a fraction p of the 176 units,
we replace the target feature with the source training mean (neutral after
standardization), fit output calibration on 1 or 3 target trials, and evaluate
on the remaining target eval_mask bins using official-style R2.
"""

from pathlib import Path
import json

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score

from h1_official_metric_multisession import DATA, CONDITIONS, fit_model, diag_affine, load_session
from h1_config import OUTPUT_ROOT

OUT = OUTPUT_ROOT / "h1_official_metric_unit_dropout_results"
OUT.mkdir(parents=True, exist_ok=True)
DROP_FRACS = [0.0, 0.1, 0.2, 0.3, 0.5]
DROP_SEEDS = [0, 1, 2, 3, 4]
CAL_SEEDS = [0, 1, 2]
K_VALUES = [1, 3]


def main():
    sessions = []
    for path in sorted(DATA.glob("*.nwb")):
        if path.stat().st_size < 2_000_000:
            continue
        s = load_session(path)
        sessions.append(s)
        print("loaded", s["name"], flush=True)
    n_units = sessions[0]["F"].shape[1]

    rows = []
    for cond in CONDITIONS:
        for ti, tgt in enumerate(sessions):
            sources = [s for j, s in enumerate(sessions) if j != ti] if cond == "loso" else [
                s for s in sessions if s["date"] != tgt["date"]
            ]
            X = np.concatenate([s["F"][s["valid"]] for s in sources], axis=0)
            y = np.concatenate([s["y"][s["valid"]] for s in sources], axis=0)
            source_mean = X.mean(axis=0)
            model = fit_model(X, y)
            trial_ids = np.unique(tgt["trial"])
            for p in DROP_FRACS:
                seeds = [0] if p == 0 else DROP_SEEDS
                for dseed in seeds:
                    rng = np.random.default_rng(dseed)
                    drop = np.zeros(n_units, dtype=bool)
                    if p > 0:
                        drop[rng.choice(n_units, size=int(round(p * n_units)), replace=False)] = True
                    F = tgt["F"].copy()
                    F[:, drop] = source_mean[drop]
                    yp = model.predict(F)
                    for k in K_VALUES:
                        for cseed in CAL_SEEDS:
                            rng2 = np.random.default_rng(cseed)
                            chosen = rng2.choice(trial_ids, size=k, replace=False)
                            cal = tgt["mask"] & np.isin(tgt["trial"], chosen)
                            test = tgt["mask"] & ~np.isin(tgt["trial"], chosen)
                            a, b = diag_affine(yp[cal], tgt["y"][cal])
                            y_test = tgt["y"][test]
                            base_r2 = float(r2_score(y_test, yp[test], multioutput="variance_weighted"))
                            cal_r2 = float(r2_score(y_test, a * yp[test] + b, multioutput="variance_weighted"))
                            rows.append({
                                "condition": cond, "target": tgt["name"], "drop_frac": p,
                                "drop_seed": dseed, "k": k, "cal_seed": cseed,
                                "n_units_dropped": int(drop.sum()),
                                "n_test_bins": int(test.sum()),
                                "base_r2": base_r2, "cal_r2": cal_r2,
                            })
            print(cond, tgt["name"], flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "unit_dropout.csv", index=False)
    summary = {"n_targets": len(sessions), "n_units": n_units, "conditions": {}}
    for cond in CONDITIONS:
        for p in DROP_FRACS:
            for k in K_VALUES:
                sub = df[(df.condition == cond) & (df.drop_frac == p) & (df.k == k)]
                summary["conditions"][f"{cond}_drop{int(p*100)}pct_{k}trial"] = {
                    "n": int(len(sub)),
                    "base_r2_mean": float(sub.base_r2.mean()),
                    "cal_r2_mean": float(sub.cal_r2.mean()),
                    "gain_pp_mean": float(((sub.cal_r2 - sub.base_r2) * 100).mean()),
                    "n_improved": int((sub.cal_r2 > sub.base_r2).sum()),
                }
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
