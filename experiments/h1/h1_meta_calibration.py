"""Exploratory cross-session meta-calibration for H1.

For each target session (LODO source model), fit diagnostic affine parameters
on the target labels as meta-targets, build label-free shift features from
target/source prediction distributions, and learn a Ridge meta-model that maps
shift features to affine parameters. Evaluation uses leave-one-date-out groups,
so the target date's labels never train the meta-model. Also compares a global
mean calibration prior and per-target k-trial calibration.
"""

from pathlib import Path
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.metrics import r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from h1_official_metric_multisession import DATA, fit_model, diag_affine, load_session
from h1_config import OUTPUT_ROOT

OUT = OUTPUT_ROOT / "h1_meta_calibration_results"
OUT.mkdir(parents=True, exist_ok=True)
K_VALUES = [1, 3, 5]
CAL_SEEDS = [0, 1, 2]


def official_r2(y, pred, mask):
    return float(r2_score(y[mask], pred[mask], multioutput="variance_weighted"))


def affine_params(yp, y, mask):
    return diag_affine(yp[mask], y[mask])


def apply_affine(yp, a, b):
    return a[None, :] * yp + b[None, :]


def main():
    sessions = []
    for path in sorted(DATA.glob("*.nwb")):
        if path.stat().st_size < 2_000_000:
            continue
        s = load_session(path)
        sessions.append(s)
        print("loaded", s["name"], flush=True)

    items = []
    for ti, tgt in enumerate(sessions):
        sources = [s for s in sessions if s["date"] != tgt["date"]]
        X = np.concatenate([s["F"][s["valid"]] for s in sources], axis=0)
        y = np.concatenate([s["y"][s["valid"]] for s in sources], axis=0)
        model = fit_model(X, y)
        yp = model.predict(tgt["F"])
        yp_src = model.predict(X)
        mu_t, sd_t = yp.mean(axis=0), yp.std(axis=0)
        mu_s, sd_s = yp_src.mean(axis=0), yp_src.std(axis=0)
        feat = np.concatenate([mu_t - mu_s, sd_t - sd_s, np.log((sd_t + 1e-8) / (sd_s + 1e-8))])
        a, b = affine_params(yp, tgt["y"], tgt["mask"])
        theta = np.concatenate([a, b])
        item = {"target": tgt["name"], "date": tgt["date"], "feat": feat, "theta": theta,
                "yp": yp, "y": tgt["y"], "mask": tgt["mask"], "trials": np.unique(tgt["trial"])}
        for k in K_VALUES:
            scores = []
            for cseed in CAL_SEEDS:
                rng = np.random.default_rng(cseed)
                chosen = rng.choice(item["trials"], size=k, replace=False)
                cal = tgt["mask"] & np.isin(tgt["trial"], chosen)
                test = tgt["mask"] & ~np.isin(tgt["trial"], chosen)
                ak, bk = diag_affine(yp[cal], tgt["y"][cal])
                scores.append(official_r2(tgt["y"], apply_affine(yp, ak, bk), test))
            item[f"target_{k}trial"] = float(np.mean(scores))
        item["zero_shot"] = official_r2(tgt["y"], yp, tgt["mask"])
        item["oracle_full"] = official_r2(tgt["y"], apply_affine(yp, a, b), tgt["mask"])
        items.append(item)
        print("prepared", tgt["name"], flush=True)

    # leave-one-date-out meta evaluation
    rows = []
    for item in items:
        train = [x for x in items if x["date"] != item["date"]]
        Xmeta = np.array([x["feat"] for x in train])
        Tmeta = np.array([x["theta"] for x in train])
        meta = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 4, 13)))
        meta.fit(Xmeta, Tmeta)
        theta_pred = meta.predict(item["feat"][None, :])[0]
        a_pred, b_pred = theta_pred[:7], theta_pred[7:]
        global_theta = Tmeta.mean(axis=0)
        a_glob, b_glob = global_theta[:7], global_theta[7:]
        rows.append({
            "target": item["target"], "date": item["date"],
            "zero_shot": item["zero_shot"],
            "meta_ridge": official_r2(item["y"], apply_affine(item["yp"], a_pred, b_pred), item["mask"]),
            "global_affine": official_r2(item["y"], apply_affine(item["yp"], a_glob, b_glob), item["mask"]),
            "target_1trial": item["target_1trial"],
            "target_3trial": item["target_3trial"],
            "target_5trial": item["target_5trial"],
            "oracle_full": item["oracle_full"],
            "n_train": len(train),
        })
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "meta_targets.csv", index=False)
    summary = {"n_targets": len(items), "n_dates": len(set(x["date"] for x in items)),
               "methods": {}}
    for m in ["zero_shot", "meta_ridge", "global_affine", "target_1trial", "target_3trial",
              "target_5trial", "oracle_full"]:
        summary["methods"][m] = {"mean": float(df[m].mean()), "sd": float(df[m].std())}
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(df.to_string(index=False))
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
