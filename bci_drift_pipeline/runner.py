"""Evaluation runner for the reusable BCI drift pipeline."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold, cross_val_score

from .core import (
    DEFAULT_SEEDS,
    baseline_accuracy,
    calibration_and_combo,
    coral_accuracy,
    ea_accuracy,
    euclidean_align,
    make_csp_model,
    ra_ts_accuracy,
)
from .datasets import get_spec

mne.set_log_level("ERROR")

DEFAULT_METHODS = ["baseline", "ea", "ra_ts", "coral", "csp_cal", "ra_ts_cal"]
LABEL_FREE_METHODS = {"baseline", "ea", "ra_ts", "coral"}
CAL_METHODS = {"csp_cal", "ra_ts_cal"}


def _sorted_sessions(data):
    return sorted(data.keys())


def load_subject_sessions(dataset, subject: int, spec):
    data = dataset.get_data(subjects=[subject])[subject]
    sessions = []
    for sess in _sorted_sessions(data):
        all_epochs = []
        for run_id, raw in data[sess].items():
            raw = raw.copy()
            raw.pick_types(eeg=True)
            raw.set_eeg_reference("average", projection=False, verbose=False)
            raw.filter(8.0, 30.0, fir_design="firwin", verbose=False)
            if abs(float(raw.info["sfreq"]) - spec.target_sfreq) > 1e-6:
                raw.resample(spec.target_sfreq, npad="auto", verbose=False)
            events, event_id = mne.events_from_annotations(
                raw, event_id=dataset.event_id, verbose=False
            )
            epochs = mne.Epochs(
                raw,
                events,
                event_id,
                tmin=spec.tmin,
                tmax=spec.tmax,
                baseline=None,
                preload=True,
                verbose=False,
            )
            all_epochs.append(epochs)
        epochs = mne.concatenate_epochs(all_epochs)
        X = epochs.get_data(copy=True).astype(np.float64)
        y = epochs.events[:, 2].astype(int) - 1
        sessions.append({"session": sess, "X": X, "y": y})
    return sessions


def evaluate_subject(spec, subject: int, methods=None, cal_fracs=(0.10,),
                     pair_limit: int | None = None, seeds=DEFAULT_SEEDS):
    methods = list(methods or DEFAULT_METHODS)
    bad = [m for m in methods if m not in LABEL_FREE_METHODS | CAL_METHODS]
    if bad:
        raise ValueError(f"Unknown methods: {bad}")

    dataset = spec.build()
    sessions = load_subject_sessions(dataset, subject, spec)
    print(
        f"[subject {subject}] sessions={[s['session'] for s in sessions]} "
        f"shapes={[s['X'].shape for s in sessions]}",
        flush=True,
    )
    row = {
        "subject": subject,
        "n_sessions": len(sessions),
        "session_names": ";".join(s["session"] for s in sessions),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    within = []
    for s in sessions:
        n_comp = min(spec.n_components, s["X"].shape[1])
        within.append(
            cross_val_score(
                make_csp_model(s["X"].shape[1], n_comp), s["X"], s["y"], cv=cv
            ).mean()
        )
    row["within_avg"] = float(np.mean(within))

    pairs = [
        (i, j)
        for i in range(len(sessions))
        for j in range(len(sessions))
        if i != j
    ]
    if pair_limit is not None and pair_limit > 0:
        pairs = pairs[:pair_limit]
    if not pairs:
        raise ValueError("Need at least two sessions to evaluate cross-session drift")

    for method in methods:
        scores = []
        for i, j in pairs:
            Xa, ya = sessions[i]["X"], sessions[i]["y"]
            Xb, yb = sessions[j]["X"], sessions[j]["y"]
            if method == "baseline":
                val = baseline_accuracy(Xa, ya, Xb, yb, spec.n_components)
            elif method == "ea":
                val = ea_accuracy(Xa, ya, Xb, yb, spec.n_components)
            elif method == "ra_ts":
                val = ra_ts_accuracy(Xa, ya, Xb, yb)
            elif method == "coral":
                val = coral_accuracy(Xa, ya, Xb, yb, spec.n_components)
            else:
                continue
            scores.append(val)
        if method in LABEL_FREE_METHODS:
            row[method] = float(np.mean(scores))

    if any(m in CAL_METHODS for m in methods):
        for frac in cal_fracs:
            key = f"{int(round(frac * 100))}pct"
            csp_scores, ts_scores, ts_no_label_scores = [], [], []
            for i, j in pairs:
                csp_s, ts_s, ts_base = calibration_and_combo(
                    sessions[i]["X"],
                    sessions[i]["y"],
                    sessions[j]["X"],
                    sessions[j]["y"],
                    frac,
                    seeds=seeds,
                    n_components=spec.n_components,
                )
                csp_scores.append(csp_s)
                ts_scores.append(ts_s)
                ts_no_label_scores.append(ts_base)
            if "csp_cal" in methods:
                row[f"csp_cal_{key}"] = float(np.mean(csp_scores))
            if "ra_ts_cal" in methods:
                row[f"ra_ts_cal_{key}"] = float(np.mean(ts_scores))
                row[f"ra_ts_same_test_{key}"] = float(np.mean(ts_no_label_scores))

    print(row, flush=True)
    return row


def summarize(df: pd.DataFrame, spec, methods):
    """Return summary dict and column ordering."""
    numeric_cols = [
        c for c in df.columns
        if c not in ("subject", "n_sessions", "session_names")
    ]
    summary = {
        "dataset": spec.name,
        "description": spec.description,
        "chance": spec.chance,
        "n_subjects": int(len(df)),
        "conditions": {},
    }
    for c in numeric_cols:
        summary["conditions"][c] = {
            "mean": float(df[c].mean()),
            "sd": float(df[c].std()),
        }
    for c in numeric_cols:
        if c in ("within_avg", "baseline"):
            continue
        if "baseline" in df.columns:
            t, p = stats.ttest_rel(df["baseline"], df[c])
            summary["conditions"][f"baseline_vs_{c}"] = {
                "mean_diff_pp": float((df[c] - df["baseline"]).mean() * 100),
                "paired_t": float(t),
                "paired_p": float(p),
            }
    # Calibration vs same-test no-label reference, if present.
    for c in numeric_cols:
        if c.startswith("ra_ts_cal_"):
            base_key = c.replace("ra_ts_cal_", "ra_ts_same_test_")
            if base_key in df.columns:
                t, p = stats.ttest_rel(df[base_key], df[c])
                summary["conditions"][f"{base_key}_vs_{c}"] = {
                    "mean_diff_pp": float((df[c] - df[base_key]).mean() * 100),
                    "paired_t": float(t),
                    "paired_p": float(p),
                }
    return summary, numeric_cols


def plot_results(df, summary, spec, numeric_cols, out_file: Path):
    # Show main methods and calibration conditions; skip ra_ts same-test in bars.
    cols = [
        c for c in numeric_cols
        if c != "within_avg" and not c.startswith("ra_ts_same_test_")
    ]
    if not cols:
        return
    labels = [c.replace("_", " ") for c in cols]
    vals = [df[c].mean() for c in cols]
    errs = [df[c].std() for c in cols]
    colors = []
    for c in cols:
        if c == "baseline":
            colors.append("#4472C4")
        elif c in ("ea", "ra_ts", "coral"):
            colors.append("#70AD47")
        elif c.startswith("csp_cal"):
            colors.append("#5B9BD5")
        else:
            colors.append("#ED7D31")
    fig, ax = plt.subplots(figsize=(max(7.0, 1.35 * len(cols)), 4.4))
    bars = ax.bar(range(len(cols)), vals, yerr=errs, capsize=3, color=colors)
    ax.axhline(spec.chance, color="gray", ls="--", lw=1,
               label=f"chance ({spec.chance:.0%})")
    within = df["within_avg"].mean()
    ax.axhline(within, color="green", ls=":", lw=1.2,
               label=f"within-session mean ({within:.3f})")
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylim(max(0.0, spec.chance - 0.25), 1.0)
    ax.set_ylabel("Accuracy")
    ax.set_title(f"{spec.name}: cross-session accuracy (mean ± SD across subjects)")
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.015, f"{v:.3f}",
                ha="center", va="bottom", fontsize=8)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_file, dpi=160)
    plt.close(fig)


def run_experiment(
    dataset_name: str,
    subjects: list[int],
    methods=None,
    cal_fracs=(0.10,),
    pair_limit: int | None = None,
    output_dir: str | Path = "bci_drift_runs",
):
    spec = get_spec(dataset_name)
    methods = list(methods or DEFAULT_METHODS)
    out_dir = Path(output_dir) / spec.name
    out_dir.mkdir(parents=True, exist_ok=True)
    dataset = spec.build()
    rows = []
    for subject in subjects:
        row = evaluate_subject(
            spec,
            subject,
            methods=methods,
            cal_fracs=cal_fracs,
            pair_limit=pair_limit,
            seeds=DEFAULT_SEEDS,
        )
        rows.append(row)
        pd.DataFrame(rows).to_csv(out_dir / "results.csv", index=False)

    df = pd.DataFrame(rows).sort_values("subject").reset_index(drop=True)
    df.to_csv(out_dir / "results.csv", index=False)
    summary, numeric_cols = summarize(df, spec, methods)
    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    plot_results(df, summary, spec, numeric_cols, out_dir / "methods.png")
    return df, summary, out_dir
