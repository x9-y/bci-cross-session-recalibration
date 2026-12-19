"""Participant-level association between cross-session drift and recalibration gains."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

REPO = Path(__file__).resolve().parents[1]
RUNS = REPO / "results"
OUT = REPO / "results" / "eeg_drift_vs_gain"
OUT.mkdir(parents=True, exist_ok=True)

DATASETS = {
    "BNCI2014_001": "BCI IV 2a",
    "BNCI2015_001": "BNCI2015-001",
    "BNCI2014_004": "BCI IV 2b",
    "Zhou2016": "Zhou2016",
}


def main():
    rows = []
    for name, label in DATASETS.items():
        path = RUNS / name / "results.csv"
        df = pd.read_csv(path)
        for _, r in df.iterrows():
            rows.append({
                "dataset": label,
                "subject": int(r["subject"]),
                "within": float(r["within_avg"]),
                "baseline": float(r["baseline"]),
                "ra_ts": float(r["ra_ts"]),
                "ra_ts_cal_10pct": float(r["ra_ts_cal_10pct"]),
                "ra_ts_same_test_10pct": float(r["ra_ts_same_test_10pct"]),
            })
    df = pd.DataFrame(rows)
    df["drift"] = (df.within - df.baseline) * 100
    df["ra_ts_gain"] = (df.ra_ts - df.baseline) * 100
    df["cal_gain_vs_base"] = (df.ra_ts_cal_10pct - df.baseline) * 100
    df["cal_gain_over_same_test"] = (df.ra_ts_cal_10pct - df.ra_ts_same_test_10pct) * 100
    df.to_csv(OUT / "per_subject.csv", index=False)

    summary = {"n_subjects": int(len(df)), "associations": {}}
    for y in ["ra_ts_gain", "cal_gain_over_same_test"]:
        for scope, data in [("pooled", df), *[(ds, g) for ds, g in df.groupby("dataset")]]:
            rho, p = stats.spearmanr(data["drift"], data[y])
            r, pearson_p = stats.pearsonr(data["drift"], data[y])
            summary["associations"][f"{y}__{scope}"] = {
                "n": int(len(data)),
                "spearman_rho": float(rho),
                "spearman_p": float(p),
                "pearson_r": float(r),
                "pearson_p": float(pearson_p),
            }
    # Residualize both variables by dataset mean for a fixed-effect style pooled association.
    for y in ["ra_ts_gain", "cal_gain_over_same_test"]:
        dr = df["drift"] - df.groupby("dataset")["drift"].transform("mean")
        yr = df[y] - df.groupby("dataset")[y].transform("mean")
        rho, p = stats.spearmanr(dr, yr)
        r, pp = stats.pearsonr(dr, yr)
        summary["associations"][f"{y}__dataset_centered"] = {
            "n": int(len(df)), "spearman_rho": float(rho), "spearman_p": float(p),
            "pearson_r": float(r), "pearson_p": float(pp),
        }
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(df.groupby("dataset")[["drift", "ra_ts_gain", "cal_gain_over_same_test"]].agg(["mean", "std"]))


if __name__ == "__main__":
    main()
