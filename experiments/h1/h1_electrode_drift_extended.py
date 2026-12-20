"""More realistic H1 electrode-drift simulations:

1. Shared unit loss: the same random subset of units is missing from source
   training and target testing (source decoders are retrained).
2. Per-unit multiplicative gain drift at the target.
Both use multi-session source decoders (LOSO/LODO) and output calibration.
"""

from pathlib import Path
import json

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score

from h1_official_metric_multisession import DATA, CONDITIONS, fit_model, diag_affine, load_session
from h1_config import OUTPUT_ROOT

OUT = OUTPUT_ROOT / "h1_electrode_drift_extended_results"
OUT.mkdir(parents=True, exist_ok=True)
SHARED_FRACS = [0.0, 0.25, 0.5]
GAIN_SIGMAS = [0.0, 0.1, 0.2, 0.3]
MASK_SEEDS = [0, 1, 2]
CAL_SEEDS = [0, 1, 2]
K_VALUES = [1, 3]


def eval_calibration(model, F, tgt):
    yp = model.predict(F)
    trials = np.unique(tgt["trial"])
    out = []
    for k in K_VALUES:
        for cseed in CAL_SEEDS:
            rng = np.random.default_rng(cseed)
            chosen = rng.choice(trials, size=k, replace=False)
            cal = tgt["mask"] & np.isin(tgt["trial"], chosen)
            test = tgt["mask"] & ~np.isin(tgt["trial"], chosen)
            a, b = diag_affine(yp[cal], tgt["y"][cal])
            out.append({
                "k": k, "cal_seed": cseed,
                "base_r2": float(r2_score(tgt["y"][test], yp[test], multioutput="variance_weighted")),
                "cal_r2": float(r2_score(tgt["y"][test], a * yp[test] + b, multioutput="variance_weighted")),
            })
    return out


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
            full_model = fit_model(X, y)
            # gain drift on target, source trained on all units
            for sigma in GAIN_SIGMAS:
                seeds = [0] if sigma == 0 else MASK_SEEDS
                for gseed in seeds:
                    rng = np.random.default_rng(gseed)
                    if sigma == 0:
                        F = tgt["F"]
                    else:
                        F = tgt["F"] * np.exp(sigma * rng.standard_normal(n_units))[None, :]
                    for r in eval_calibration(full_model, F, tgt):
                        rows.append({"experiment": "gain_drift", "condition": cond, "target": tgt["name"],
                                     "level": sigma, "mask_seed": gseed, **r})
            # shared unit loss, source and target use the same kept units
            for frac in SHARED_FRACS:
                seeds = [0] if frac == 0 else MASK_SEEDS
                for mseed in seeds:
                    rng = np.random.default_rng(100 + mseed)
                    keep = np.arange(n_units) if frac == 0 else np.sort(
                        rng.choice(n_units, size=int(round((1 - frac) * n_units)), replace=False)
                    )
                    model = full_model if frac == 0 else fit_model(X[:, keep], y)
                    F = tgt["F"] if frac == 0 else tgt["F"][:, keep]
                    for r in eval_calibration(model, F, tgt):
                        rows.append({"experiment": "shared_unit_loss", "condition": cond, "target": tgt["name"],
                                     "level": frac, "mask_seed": mseed, **r})
            print(cond, tgt["name"], flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "extended_drift.csv", index=False)
    summary = {"n_targets": len(sessions), "n_units": n_units, "results": {}}
    for exp in ["shared_unit_loss", "gain_drift"]:
        levels = SHARED_FRACS if exp == "shared_unit_loss" else GAIN_SIGMAS
        for cond in CONDITIONS:
            for level in levels:
                for k in K_VALUES:
                    sub = df[(df.experiment == exp) & (df.condition == cond) & (df.level == level) & (df.k == k)]
                    summary["results"][f"{exp}_{cond}_{level}_{k}trial"] = {
                        "n": int(len(sub)),
                        "base_r2": float(sub.base_r2.mean()),
                        "cal_r2": float(sub.cal_r2.mean()),
                        "gain_pp": float(((sub.cal_r2 - sub.base_r2) * 100).mean()),
                    }
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
