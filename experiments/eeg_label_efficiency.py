"""Target-label efficiency curve for RA-TS across the four cached EEG datasets.

New analysis only: no datasets are downloaded. For each ordered cross-session
pair, RA-TS features are computed once and reused across label fractions.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from bci_drift_pipeline.core import make_ts_classifier, riemannian_ts_features
from bci_drift_pipeline.datasets import DATASET_SPECS, get_spec
from bci_drift_pipeline.runner import load_subject_sessions

OUT = REPO / "results" / "eeg_label_efficiency"
OUT.mkdir(parents=True, exist_ok=True)
FRACTIONS = [0.025, 0.05, 0.10, 0.20, 0.40]
SEEDS = [0, 1, 2]
DATASETS = ["BNCI2014_001", "BNCI2015_001", "BNCI2014_004", "Zhou2016"]


def main():
    per_subject = []
    for name in DATASETS:
        spec = get_spec(name)
        dataset = spec.build()
        for subject in dataset.subject_list:
            sessions = load_subject_sessions(dataset, subject, spec)
            if len(sessions) < 2:
                continue
            print(f"{name} subject {subject} sessions={len(sessions)}", flush=True)
            pairs = [(i, j) for i in range(len(sessions)) for j in range(len(sessions)) if i != j]
            scores = {f: [] for f in FRACTIONS}
            base_scores = {f: [] for f in FRACTIONS}
            for i, j in pairs:
                Xs, ys = sessions[i]["X"], sessions[i]["y"]
                Xt, yt = sessions[j]["X"], sessions[j]["y"]
                Fs, Ft = riemannian_ts_features(Xs, Xt)
                for frac in FRACTIONS:
                    idx = np.arange(len(yt))
                    for seed in SEEDS:
                        cal, test = train_test_split(
                            idx, test_size=frac, random_state=seed, stratify=yt
                        )
                        model = make_ts_classifier().fit(
                            np.concatenate([Fs, Ft[cal]], axis=0),
                            np.concatenate([ys, yt[cal]], axis=0),
                        )
                        scores[frac].append(
                            float(accuracy_score(yt[test], model.predict(Ft[test])))
                        )
                        base = make_ts_classifier().fit(Fs, ys)
                        base_scores[frac].append(
                            float(accuracy_score(yt[test], base.predict(Ft[test])))
                        )
            row = {
                "dataset": name,
                "subject": subject,
                "n_sessions": len(sessions),
                "n_pairs": len(pairs),
            }
            for frac in FRACTIONS:
                row[f"cal_{frac:.3f}"] = float(np.mean(scores[frac]))
                row[f"base_{frac:.3f}"] = float(np.mean(base_scores[frac]))
            per_subject.append(row)
            print(row, flush=True)

    df = pd.DataFrame(per_subject)
    df.to_csv(OUT / "per_subject.csv", index=False)
    summary = {}
    for name in DATASETS:
        sub = df[df.dataset == name]
        if sub.empty:
            continue
        summary[name] = {}
        for frac in FRACTIONS:
            col = f"cal_{frac:.3f}"
            bcol = f"base_{frac:.3f}"
            summary[name][f"cal_{int(frac*1000)/10:g}pct"] = {
                "mean": float(sub[col].mean()),
                "sd": float(sub[col].std()),
            }
            summary[name][f"base_{int(frac*1000)/10:g}pct"] = {
                "mean": float(sub[bcol].mean()),
                "sd": float(sub[bcol].std()),
            }
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
