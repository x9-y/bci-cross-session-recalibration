"""Sequential/online H1 output calibration with multi-session source decoders.

For each held-in target session and source condition (LOSO/LODO), target trials
arrive in a random order. After each labelled trial, we fit the diagonal affine
calibration on the cumulatively labelled trials and evaluate on all remaining
target eval_mask bins (official-style variance-weighted R2).
"""

from pathlib import Path
import json

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score

from h1_official_metric_multisession import (
    DATA,
    CONDITIONS,
    K_VALUES,
    fit_model,
    diag_affine,
    load_session,
)
from h1_config import OUTPUT_ROOT

OUT = OUTPUT_ROOT / "h1_official_metric_online_results"
OUT.mkdir(parents=True, exist_ok=True)
PERMUTATIONS = 5


def main():
    sessions = []
    for path in sorted(DATA.glob("*.nwb")):
        if path.stat().st_size < 2_000_000:
            continue
        s = load_session(path)
        sessions.append(s)
        print("loaded", s["name"], "trials", len(np.unique(s["trial"])), flush=True)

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
            trials = np.unique(tgt["trial"])
            print(f"{cond} target {tgt['name']} source_sessions={len(sources)}", flush=True)
            for perm in range(PERMUTATIONS):
                rng = np.random.default_rng(perm)
                order = rng.permutation(trials)
                for k in K_VALUES:
                    if k >= len(order):
                        continue
                    chosen = order[:k]
                    cal = tgt["mask"] & np.isin(tgt["trial"], chosen)
                    test = tgt["mask"] & ~np.isin(tgt["trial"], chosen)
                    a, b = diag_affine(yp[cal], tgt["y"][cal])
                    y_test = tgt["y"][test]
                    base = float(r2_score(y_test, yp[test], multioutput="variance_weighted"))
                    cal_r2 = float(r2_score(y_test, a * yp[test] + b, multioutput="variance_weighted"))
                    rows.append({
                        "condition": cond, "target": tgt["name"], "target_date": tgt["date"],
                        "permutation": perm, "k": k,
                        "base_r2": base, "cal_r2": cal_r2,
                    })
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "online_curve.csv", index=False)
    summary = {"n_targets": len(sessions), "n_permutations": PERMUTATIONS, "conditions": {}}
    for cond in CONDITIONS:
        for k in K_VALUES:
            sub = df[(df.condition == cond) & (df.k == k)]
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
