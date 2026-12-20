"""Parallel EEG preprocessing sensitivity for the four-dataset RA-TS benchmark."""

import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import sys

import mne
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from bci_drift_pipeline.core import baseline_accuracy, calibration_and_combo, ra_ts_accuracy
from bci_drift_pipeline.datasets import get_spec

OUT = REPO / "results" / "eeg_preprocessing_sensitivity"
OUT.mkdir(parents=True, exist_ok=True)
DATASETS = ["BNCI2014_001", "BNCI2015_001", "BNCI2014_004", "Zhou2016"]
CONFIGS = {
    "default_8-30_0.5-3.5": {"band": (8.0, 30.0), "tmin": 0.5, "tmax": 3.5},
    "band_4-40": {"band": (4.0, 40.0), "tmin": 0.5, "tmax": 3.5},
    "window_0.2-2.8": {"band": (8.0, 30.0), "tmin": 0.2, "tmax": 2.8},
    "band_4-40_window_0.2-2.8": {"band": (4.0, 40.0), "tmin": 0.2, "tmax": 2.8},
}


def load_sessions(dataset, subject, spec, band, tmin, tmax):
    data = dataset.get_data(subjects=[subject])[subject]
    sessions = []
    for sess in sorted(data.keys()):
        all_epochs = []
        for _, raw in data[sess].items():
            raw = raw.copy()
            raw.pick_types(eeg=True)
            raw.set_eeg_reference("average", projection=False, verbose=False)
            raw.filter(band[0], band[1], fir_design="firwin", verbose=False)
            if abs(float(raw.info["sfreq"]) - spec.target_sfreq) > 1e-6:
                raw.resample(spec.target_sfreq, npad="auto", verbose=False)
            events, event_id = mne.events_from_annotations(raw, event_id=dataset.event_id, verbose=False)
            epochs = mne.Epochs(raw, events, event_id, tmin=tmin, tmax=tmax, baseline=None, preload=True, verbose=False)
            all_epochs.append(epochs)
        epochs = mne.concatenate_epochs(all_epochs)
        X = epochs.get_data(copy=True).astype(np.float64)
        y = epochs.events[:, 2].astype(int) - 1
        sessions.append({"session": sess, "X": X, "y": y})
    return sessions


def run_one(task):
    cname, dname, subject = task
    mne.set_log_level("ERROR")
    cfg = CONFIGS[cname]
    spec = get_spec(dname)
    dataset = spec.build()
    sessions = load_sessions(dataset, subject, spec, cfg["band"], cfg["tmin"], cfg["tmax"])
    pairs = [(i, j) for i in range(len(sessions)) for j in range(len(sessions)) if i != j]
    base, ra, cal, cal_ref = [], [], [], []
    for i, j in pairs:
        Xa, ya = sessions[i]["X"], sessions[i]["y"]
        Xb, yb = sessions[j]["X"], sessions[j]["y"]
        base.append(baseline_accuracy(Xa, ya, Xb, yb, spec.n_components))
        ra.append(ra_ts_accuracy(Xa, ya, Xb, yb))
        csp, ts, ts_base = calibration_and_combo(Xa, ya, Xb, yb, 0.10, seeds=(0, 1, 2), n_components=spec.n_components)
        cal.append(ts)
        cal_ref.append(ts_base)
    return {
        "config": cname, "dataset": dname, "subject": subject,
        "n_sessions": len(sessions), "n_pairs": len(pairs),
        "baseline": float(np.mean(base)), "ra_ts": float(np.mean(ra)),
        "ra_ts_cal_10pct": float(np.mean(cal)),
        "ra_ts_same_test_10pct": float(np.mean(cal_ref)),
    }


def main():
    tasks = []
    for cname in CONFIGS:
        for dname in DATASETS:
            spec = get_spec(dname)
            dataset = spec.build()
            for subject in dataset.subject_list:
                tasks.append((cname, dname, subject))
    rows = []
    with ProcessPoolExecutor(max_workers=8) as ex:
        futures = {ex.submit(run_one, t): t for t in tasks}
        for fut in as_completed(futures):
            row = fut.result()
            rows.append(row)
            print(len(rows), len(tasks), row["config"], row["dataset"], row["subject"], flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "per_subject.csv", index=False)
    summary = {"configs": {}, "datasets": DATASETS}
    for cname in CONFIGS:
        summary["configs"][cname] = {}
        for dname in DATASETS:
            sub = df[(df.config == cname) & (df.dataset == dname)]
            summary["configs"][cname][dname] = {
                "n_subjects": int(len(sub)),
                "baseline_mean": float(sub.baseline.mean()),
                "ra_ts_mean": float(sub.ra_ts.mean()),
                "ra_ts_cal_10pct_mean": float(sub.ra_ts_cal_10pct.mean()),
            }
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
