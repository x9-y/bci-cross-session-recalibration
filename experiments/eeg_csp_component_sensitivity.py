"""CSP component-count sensitivity for the four-dataset EEG benchmark."""

import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from bci_drift_pipeline.core import make_csp_model
from bci_drift_pipeline.datasets import get_spec
from bci_drift_pipeline.runner import load_subject_sessions

OUT = REPO / "results" / "eeg_csp_component_sensitivity"
OUT.mkdir(parents=True, exist_ok=True)
DATASETS = ["BNCI2014_001", "BNCI2015_001", "BNCI2014_004", "Zhou2016"]
N_COMPS = [4, 8, 12]


def run_one(task):
    dname, subject = task
    spec = get_spec(dname)
    dataset = spec.build()
    sessions = load_subject_sessions(dataset, subject, spec)
    pairs = [(i, j) for i in range(len(sessions)) for j in range(len(sessions)) if i != j]
    rows = []
    for ncomp in N_COMPS:
        base_scores, cal_scores = [], []
        for i, j in pairs:
            Xa, ya = sessions[i]["X"], sessions[i]["y"]
            Xb, yb = sessions[j]["X"], sessions[j]["y"]
            model = make_csp_model(Xa.shape[1], ncomp).fit(Xa, ya)
            base_scores.append(accuracy_score(yb, model.predict(Xb)))
            for seed in (0, 1, 2):
                idx = np.arange(len(yb))
                cal_idx, test_idx = train_test_split(idx, test_size=0.10, random_state=seed, stratify=yb)
                fit_model = make_csp_model(Xa.shape[1], ncomp).fit(
                    np.concatenate([Xa, Xb[cal_idx]], axis=0),
                    np.concatenate([ya, yb[cal_idx]], axis=0),
                )
                cal_scores.append(accuracy_score(yb[test_idx], fit_model.predict(Xb[test_idx])))
        rows.append({
            "dataset": dname, "subject": subject, "n_components": ncomp,
            "effective_components": min(ncomp, sessions[0]["X"].shape[1]),
            "n_pairs": len(pairs),
            "baseline": float(np.mean(base_scores)),
            "csp_cal_10pct": float(np.mean(cal_scores)),
        })
    return rows


def main():
    tasks = []
    for dname in DATASETS:
        spec = get_spec(dname)
        dataset = spec.build()
        for subject in dataset.subject_list:
            tasks.append((dname, subject))
    rows = []
    with ProcessPoolExecutor(max_workers=8) as ex:
        futures = {ex.submit(run_one, t): t for t in tasks}
        for fut in as_completed(futures):
            r = fut.result()
            rows.extend(r)
            print(len(rows), len(tasks) * len(N_COMPS), futures[fut], flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "per_subject.csv", index=False)
    summary = {"components": N_COMPS, "datasets": {}}
    for dname in DATASETS:
        summary["datasets"][dname] = {}
        for ncomp in N_COMPS:
            sub = df[(df.dataset == dname) & (df.n_components == ncomp)]
            summary["datasets"][dname][str(ncomp)] = {
                "n_subjects": int(len(sub)),
                "effective_components": int(sub.effective_components.iloc[0]),
                "baseline_mean": float(sub.baseline.mean()),
                "csp_cal_10pct_mean": float(sub.csp_cal_10pct.mean()),
            }
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
