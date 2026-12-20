# Example results

`BNCI2014_001/`, `BNCI2015_001/`, `BNCI2014_004/`, and `Zhou2016/` contain per-subject runs used in the report:

- `results.csv` — per-subject scores;
- `summary.json` — mean/SD, paired tests, chance level;
- `methods.png` — method comparison.

Headline results for all five datasets are summarized in [../docs/results-summary.md](../docs/results-summary.md). The `eeg_label_efficiency/` folder contains the target-label sweep on the original four datasets, `eeg_drift_vs_gain/` contains the exploratory participant-level drift analysis, `Kaya2018/` contains the fifth-dataset run, and `h1_official_metric/` contains the FALCON H1 official-style metric analyses. Public datasets are not included; the pipeline downloads them through MOABB/NEMAR.
