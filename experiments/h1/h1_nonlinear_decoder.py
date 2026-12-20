"""Exploratory H1 nonlinear-decoder comparison under leave-one-date-out (LODO) transfer.

Target data: 13 held-in sessions of ``sub-HumanPitt-held-in-calib`` (6 dates).
For each target session, source models are trained on all valid bins of all
held-in sessions from *other* dates (same-date sessions excluded).  No held-out
or hidden test data is used.

Models compared
---------------
1. ``ridge``: existing helper baseline (``fit_model``: StandardScaler + RidgeCV).
2. ``mlp``: StandardScaler + MLPRegressor(hidden_layer_sizes=(128, 64), relu,
   alpha=0.01, batch_size=256, max_iter=60, no early stopping, random_state=0).
3. ``nystroem_ridge``: StandardScaler + Nystroem(rbf, gamma=1/n_features,
   n_components=1024) + RidgeCV(alphas=logspace(-2, 5, 15)).

Evaluation (official-style metric)
----------------------------------
* Zero-shot: variance-weighted R2 (``r2_score(..., multioutput='variance_weighted')``)
  on the target's **full eval_mask**.
* Output calibration: diagonal affine calibration (``diag_affine`` from the
  helper) fitted on 1 or 3 randomly chosen target trials (seeds 0/1/2, trial
  sampling order identical to ``h1_official_metric_multisession.py``), then
  evaluated on the remaining eval_mask bins (calibration trials excluded).
  The zero-shot R2 on those same held-out bins is also stored for paired gains.
"""

from pathlib import Path
import json
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.kernel_approximation import Nystroem
from sklearn.linear_model import RidgeCV
from sklearn.metrics import r2_score
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from h1_official_metric_multisession import (
    CONDITIONS,
    DATA,
    diag_affine,
    fit_model,
    load_session,
)
from h1_config import OUTPUT_ROOT

ROOT = Path(__file__).resolve().parent
OUT = OUTPUT_ROOT / "h1_nonlinear_decoder_results"
MODELS = ["ridge", "mlp", "nystroem_ridge"]
SEEDS = [0, 1, 2]
REPORT_K = [1, 3]
# Same draw order as the helper so k=1 / k=3 calibration trial sets match.
DRAW_K = [1, 2, 3, 5]


class RidgeModel:
    """Thin wrapper so the helper's ``fit_model`` fits the same interface."""

    def __init__(self):
        self.model = None
        self.opt_alpha = None

    def fit(self, X, y):
        self.model = fit_model(X, y)
        self.opt_alpha = float(self.model.named_steps["ridgecv"].alpha_)
        return self

    def predict(self, X):
        return self.model.predict(X)


class MLPModel:
    def __init__(self):
        self.model = None
        self.n_iter = None

    def fit(self, X, y):
        self.model = make_pipeline(
            StandardScaler(),
            MLPRegressor(
                hidden_layer_sizes=(128, 64),
                activation="relu",
                alpha=0.01,
                batch_size=256,
                learning_rate_init=1e-3,
                max_iter=60,
                early_stopping=False,
                random_state=0,
            ),
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            self.model.fit(X, y)
        self.n_iter = int(self.model.named_steps["mlpregressor"].n_iter_)
        return self

    def predict(self, X):
        return self.model.predict(X)


class NystroemRidgeModel:
    def __init__(self, n_components=1024):
        self.n_components = n_components
        self.model = None
        self.opt_alpha = None

    def fit(self, X, y):
        n_features = X.shape[1]
        self.model = make_pipeline(
            StandardScaler(),
            Nystroem(
                kernel="rbf",
                gamma=1.0 / n_features,
                n_components=self.n_components,
                random_state=0,
            ),
            RidgeCV(alphas=np.logspace(-2, 5, 15)),
        )
        self.model.fit(X, y)
        self.opt_alpha = float(self.model.named_steps["ridgecv"].alpha_)
        return self

    def predict(self, X):
        return self.model.predict(X)


def make_model(name):
    if name == "ridge":
        return RidgeModel()
    if name == "mlp":
        return MLPModel()
    if name == "nystroem_ridge":
        return NystroemRidgeModel(n_components=1024)
    raise ValueError(name)


def main():
    OUT.mkdir(exist_ok=True)
    t_start = time.time()
    sessions = []
    for path in sorted(DATA.glob("*.nwb")):
        if path.stat().st_size < 2_000_000:
            continue
        s = load_session(path)
        sessions.append(s)
        print(
            "loaded", s["name"], "date", s["date"],
            "valid_bins", int(s["valid"].sum()),
            "eval_bins", int(s["mask"].sum()),
            "trials", len(np.unique(s["trial"])),
            flush=True,
        )
    dates = sorted({s["date"] for s in sessions})
    print(f"targets={len(sessions)} dates={dates}", flush=True)

    rows = []
    fit_times = {}
    for model_name in MODELS:
        for ti, tgt in enumerate(sessions):
            sources = [s for s in sessions if s["date"] != tgt["date"]]
            assert all(s["date"] != tgt["date"] for s in sources)
            assert len(sources) == len(sessions) - sum(
                s["date"] == tgt["date"] for s in sessions
            )
            X = np.concatenate([s["F"][s["valid"]] for s in sources], axis=0)
            y = np.concatenate([s["y"][s["valid"]] for s in sources], axis=0)
            model = make_model(model_name)
            t_fit = time.time()
            model.fit(X, y)
            fit_sec = time.time() - t_fit
            fit_times.setdefault(model_name, []).append(fit_sec)
            yp = np.asarray(model.predict(tgt["F"]), dtype=np.float64)

            mask = tgt["mask"]
            y_true = tgt["y"]
            base_full_r2 = float(
                r2_score(y_true[mask], yp[mask], multioutput="variance_weighted")
            )
            trials = np.unique(tgt["trial"])
            print(
                f"[{model_name}] target={tgt['name']} date={tgt['date']} "
                f"sources={len(sources)} source_bins={len(X)} "
                f"fit={fit_sec:.1f}s zero_shot_full_R2={base_full_r2:.4f}",
                flush=True,
            )
            for seed in SEEDS:
                rng = np.random.default_rng(seed)
                for k in DRAW_K:
                    chosen = rng.choice(trials, size=k, replace=False)
                    if k not in REPORT_K:
                        continue
                    cal = mask & np.isin(tgt["trial"], chosen)
                    test = mask & ~np.isin(tgt["trial"], chosen)
                    a, b = diag_affine(yp[cal], y_true[cal])
                    base_test_r2 = float(
                        r2_score(
                            y_true[test], yp[test], multioutput="variance_weighted"
                        )
                    )
                    cal_r2 = float(
                        r2_score(
                            y_true[test], a * yp[test] + b,
                            multioutput="variance_weighted",
                        )
                    )
                    rows.append({
                        "model": model_name,
                        "target": tgt["name"],
                        "target_date": tgt["date"],
                        "n_source_sessions": len(sources),
                        "n_source_bins": int(len(X)),
                        "fit_time_sec": round(fit_sec, 2),
                        "opt_alpha": getattr(model, "opt_alpha", None),
                        "mlp_n_iter": getattr(model, "n_iter", None),
                        "seed": seed,
                        "k_trials": k,
                        "n_cal_bins": int(cal.sum()),
                        "n_test_bins": int(test.sum()),
                        "base_full_r2": base_full_r2,
                        "base_test_r2": base_test_r2,
                        "cal_r2": cal_r2,
                        "gain_pp": (cal_r2 - base_test_r2) * 100.0,
                        "cal_minus_zeroshot_full_pp": (cal_r2 - base_full_r2) * 100.0,
                    })
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "targets.csv", index=False)

    # Target-level aggregation: average the 3 calibration seeds per target.
    per_target = {}
    zero_shot = {}
    for model_name in MODELS:
        sub = df[df.model == model_name]
        targets_in = sorted(sub.target.unique())
        per_target[model_name] = {}
        for tname in targets_in:
            st = sub[sub.target == tname]
            trow = {"date": str(st.target_date.iloc[0])}
            trow["zero_shot_full_r2"] = float(st.base_full_r2.iloc[0])
            for k in REPORT_K:
                sk = st[st.k_trials == k]
                trow[f"base_test_r2_k{k}_mean"] = float(sk.base_test_r2.mean())
                trow[f"cal_r2_k{k}_mean"] = float(sk.cal_r2.mean())
                trow[f"gain_pp_k{k}_mean"] = float(sk.gain_pp.mean())
            per_target[model_name][tname] = trow
        zs = np.array([per_target[model_name][t]["zero_shot_full_r2"] for t in targets_in])
        zero_shot[model_name] = {
            "n_targets": int(len(zs)),
            "mean": float(zs.mean()),
            "sd": float(zs.std(ddof=1)),
            "median": float(np.median(zs)),
            "min": float(zs.min()),
            "max": float(zs.max()),
            "per_target": {t: per_target[model_name][t]["zero_shot_full_r2"] for t in targets_in},
        }

    calibration = {}
    for model_name in MODELS:
        calibration[model_name] = {}
        sub = df[df.model == model_name]
        for k in REPORT_K:
            sk = sub[sub.k_trials == k]
            target_means = sk.groupby("target").agg(
                base=("base_test_r2", "mean"),
                cal=("cal_r2", "mean"),
                gain=("gain_pp", "mean"),
            )
            zs_by_target = pd.Series({
                t: per_target[model_name][t]["zero_shot_full_r2"]
                for t in target_means.index
            })
            calibration[model_name][f"{k}trial"] = {
                "n_rows": int(len(sk)),
                "base_test_r2_mean": float(sk.base_test_r2.mean()),
                "base_test_r2_sd": float(sk.base_test_r2.std(ddof=1)),
                "cal_r2_mean": float(sk.cal_r2.mean()),
                "cal_r2_sd": float(sk.cal_r2.std(ddof=1)),
                "gain_pp_mean": float(sk.gain_pp.mean()),
                "gain_pp_sd": float(sk.gain_pp.std(ddof=1)),
                "cal_minus_zeroshot_full_pp_mean": float(sk.cal_minus_zeroshot_full_pp.mean()),
                "target_level": {
                    t: {
                        "base_test_r2_mean": float(r["base"]),
                        "cal_r2_mean": float(r["cal"]),
                        "gain_pp_mean": float(r["gain"]),
                    }
                    for t, r in target_means.iterrows()
                },
                "n_seed_target_improved": int((sk.cal_r2 > sk.base_test_r2).sum()),
                "n_seed_target_total": int(len(sk)),
                "n_targets_cal_gt_zeroshot_full": int(
                    (target_means["cal"] > zs_by_target).sum()
                ),
            }

    comparison = {}
    for model_name in MODELS:
        if model_name == "ridge":
            continue
        comp = {}
        zs_diff = np.array([
            per_target[model_name][t]["zero_shot_full_r2"]
            - per_target["ridge"][t]["zero_shot_full_r2"]
            for t in sorted(per_target[model_name])
        ])
        comp["zero_shot_full"] = {
            "model_minus_ridge_pp_mean": float(zs_diff.mean() * 100.0),
            "model_minus_ridge_pp_sd": float(zs_diff.std(ddof=1) * 100.0),
            "n_targets_model_better": int((zs_diff > 0).sum()),
            "n_targets": int(len(zs_diff)),
        }
        for k in REPORT_K:
            cal_diff = np.array([
                per_target[model_name][t][f"cal_r2_k{k}_mean"]
                - per_target["ridge"][t][f"cal_r2_k{k}_mean"]
                for t in sorted(per_target[model_name])
            ])
            comp[f"cal_r2_{k}trial"] = {
                "model_minus_ridge_pp_mean": float(cal_diff.mean() * 100.0),
                "model_minus_ridge_pp_sd": float(cal_diff.std(ddof=1) * 100.0),
                "n_targets_model_better": int((cal_diff > 0).sum()),
                "n_targets": int(len(cal_diff)),
            }
        comparison[model_name] = comp

    runtime_sec = time.time() - t_start
    summary = {
        "meta": {
            "experiment": "exploratory H1 nonlinear-decoder comparison (LODO)",
            "dataset": "sub-HumanPitt-held-in-calib (13 held-in sessions, 6 dates)",
            "n_targets": len(sessions),
            "n_dates": len(dates),
            "dates": dates,
            "protocol": (
                "For each target session, train on valid bins of all sessions from "
                "other dates (same-date sessions excluded), zero-shot predict target "
                "F, evaluate official-style variance-weighted R2 on full eval_mask; "
                "then fit diagonal affine output calibration on 1 or 3 target trials "
                "(seeds 0,1,2; same trial draws as helper) and evaluate on remaining "
                "eval_mask bins."
            ),
            "metric": "r2_score(y_true, y_pred, multioutput='variance_weighted')",
            "model_specs": {
                "ridge": "h1_official_metric_multisession.fit_model: StandardScaler + RidgeCV(alphas=logspace(-3,3,13))",
                "mlp": "StandardScaler + MLPRegressor(hidden=(128,64), relu, alpha=0.01, batch_size=256, lr=1e-3, max_iter=60, early_stopping=False, random_state=0), raw 7-dim velocity targets",
                "nystroem_ridge": "StandardScaler + Nystroem(rbf, gamma=1/n_features=1/176, n_components=1024, random_state=0) + RidgeCV(alphas=logspace(-2,5,15))",
            },
            "seeds": SEEDS,
            "k_trials": REPORT_K,
            "runtime_sec": round(runtime_sec, 1),
            "fit_time_sec_mean": {
                m: float(np.mean(v)) for m, v in fit_times.items()
            },
            "hidden_test_used": False,
            "note": "Exploratory held-in target comparison only; not hidden-test validation.",
        },
        "zero_shot_full_eval_r2": zero_shot,
        "calibration": calibration,
        "per_target": per_target,
        "paired_comparison_vs_ridge": comparison,
        "limitations": [
            "Only the 13 held-in calibration sessions are evaluated; no hidden/held-out FALCON test set was touched, so these numbers are not hidden-test validation.",
            "MLP/Nystroem hyperparameters were chosen from a small exploratory sweep on 3 of the 13 held-in targets, so absolute numbers may be mildly optimistic relative to a fully nested/pre-registered tuning protocol.",
            "MLP is trained with one fixed initialization (random_state=0) and fixed 60 epochs; no early stopping and no cross-session validation split, so seed variance of the decoder itself is not characterized.",
            "Calibration uses only a diagonal affine map per output dimension (7-D velocity); full matrix/MLP-based calibration was not explored.",
            "Zero-shot source training uses all valid bins from other-date sessions pooled equally; session-length weighting is implicit in bin counts and no per-session balancing or domain adaptation is applied.",
            "LODO has only 6 target dates and overlapping same-date sessions, so target-level means are correlated across sessions from the same date.",
        ],
    }
    (OUT / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps({
        "runtime_sec": round(runtime_sec, 1),
        "zero_shot": {m: {k: zero_shot[m][k] for k in ["mean", "sd"]} for m in MODELS},
        "calibration": {
            m: {f"{k}trial": {
                "cal_r2_mean": calibration[m][f"{k}trial"]["cal_r2_mean"],
                "gain_pp_mean": calibration[m][f"{k}trial"]["gain_pp_mean"],
            } for k in REPORT_K}
            for m in MODELS
        },
        "comparison_vs_ridge": comparison,
    }, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
