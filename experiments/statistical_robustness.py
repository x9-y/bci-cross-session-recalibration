"""Statistical robustness for main EEG and H1 claims.

- paired t-tests on subject/target-level means;
- Holm-Bonferroni correction within pre-defined families;
- paired bootstrap 95% CI for mean differences;
- paired Cohen's d_z.
"""

from pathlib import Path
import json

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "statistical_robustness"
OUT.mkdir(parents=True, exist_ok=True)
RNG = np.random.default_rng(12345)
N_BOOT = 10000

EEG_DATASETS = ["BNCI2014_001", "BNCI2015_001", "BNCI2014_004", "Zhou2016"]


def paired_stats(base, cal, decimals=6):
    base = np.asarray(base, dtype=float)
    cal = np.asarray(cal, dtype=float)
    diff = cal - base
    t, p = stats.ttest_rel(cal, base)
    boot = RNG.choice(diff, size=(N_BOOT, len(diff)), replace=True).mean(axis=1)
    ci = np.percentile(boot, [2.5, 97.5])
    sd = diff.std(ddof=1)
    dz = float(diff.mean() / sd) if sd > 0 else float("nan")
    return {
        "n": int(len(diff)),
        "mean_diff": float(diff.mean()),
        "mean_diff_pp": float(diff.mean() * 100),
        "ci95_low_pp": float(ci[0] * 100),
        "ci95_high_pp": float(ci[1] * 100),
        "paired_t": float(t),
        "p": float(p),
        "cohen_dz": dz,
    }


def holm_adjust(pvals):
    p = np.asarray(pvals, dtype=float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        val = (m - rank) * p[idx]
        running = max(running, val)
        adj[idx] = min(1.0, running)
    return adj


def main():
    rows = []
    # EEG core comparisons
    for ds in EEG_DATASETS:
        df = pd.read_csv(ROOT / "results" / ds / "results.csv")
        for name, base_col, cal_col in [
            ("baseline_vs_ra_ts", "baseline", "ra_ts"),
            ("ra_ts_same_test_vs_cal_10pct", "ra_ts_same_test_10pct", "ra_ts_cal_10pct"),
        ]:
            res = paired_stats(df[base_col], df[cal_col])
            rows.append({"family": "EEG_core", "comparison": name, "dataset": ds, **res})
    # EEG label efficiency 5% vs 10%
    le = pd.read_csv(ROOT / "results" / "eeg_label_efficiency" / "per_subject.csv")
    for ds in EEG_DATASETS:
        sub = le[le.dataset == ds]
        res = paired_stats(sub["cal_0.050"], sub["cal_0.100"])
        rows.append({"family": "EEG_label_efficiency", "comparison": "5pct_vs_10pct", "dataset": ds, **res})

    # H1 multi-session target-level (average seeds per target)
    ms = pd.read_csv(ROOT / "results" / "h1_official_metric" / "multisession_targets.csv")
    for cond in ["loso", "lodo"]:
        for k in [1, 2, 3, 5]:
            sub = ms[(ms.condition == cond) & (ms.k_trials == k)]
            g = sub.groupby("target")[["base_r2", "cal_r2"]].mean()
            res = paired_stats(g.base_r2, g.cal_r2)
            rows.append({"family": "H1_multisession", "comparison": f"{cond}_{k}trial",
                         "dataset": "targets", **res})

    # H1 online target-level (average permutations per target)
    on = pd.read_csv(ROOT / "results" / "h1_official_metric" / "online_curve.csv")
    for cond in ["loso", "lodo"]:
        for k in [1, 2, 3, 5]:
            sub = on[(on.condition == cond) & (on.k == k)]
            g = sub.groupby("target")[["base_r2", "cal_r2"]].mean()
            res = paired_stats(g.base_r2, g.cal_r2)
            rows.append({"family": "H1_online", "comparison": f"{cond}_{k}trial",
                         "dataset": "targets", **res})

    df = pd.DataFrame(rows)
    for family, idx in df.groupby("family").groups.items():
        df.loc[idx, "p_holm"] = holm_adjust(df.loc[idx, "p"].values)
    df.to_csv(OUT / "tests.csv", index=False)
    summary = {}
    for family, g in df.groupby("family"):
        summary[family] = g[["comparison", "dataset", "n", "mean_diff_pp",
                             "ci95_low_pp", "ci95_high_pp", "paired_t", "p", "p_holm", "cohen_dz"]].to_dict("records")
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
