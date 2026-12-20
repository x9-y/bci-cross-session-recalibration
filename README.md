# BCI Cross-Session Recalibration

A compact, reproducible benchmark for **cross-session drift in EEG motor-imagery BCIs**, together with material and analyses on **label-efficient recalibration for intracortical BCIs**.

> Research prototype only. Not a medical device, not a clinical claim, and not an official FALCON submission.

## What is in this repository

- `bci_drift_pipeline/`: an installable Python package for EEG cross-session evaluation:
  - MOABB data loading / preprocessing for four public motor-imagery datasets;
  - CSP+LDA baseline, Euclidean alignment (EA), Riemannian alignment + tangent space (RA-TS), CORAL;
  - optional target-session calibration (`csp_cal`, `ra_ts_cal`) with same-test reference;
  - CLI, CSV/JSON outputs and a summary plot.
- `experiments/h1/`: FALCON H1 analysis scripts (data not included; data-use agreement applies), including an official local minival custom-decoder adapter under `official_eval/`.
- `experiments/eeg_label_efficiency.py` and `results/eeg_label_efficiency/`: target-label efficiency sweep for RA-TS on the four EEG datasets.
- `experiments/eeg_preprocessing_sensitivity.py` and `results/eeg_preprocessing_sensitivity/`: band-pass and epoch-window sensitivity for the four-dataset benchmark.
- `experiments/statistical_robustness.py` and `results/statistical_robustness/`: paired tests, Holm correction, bootstrap CIs, and effect sizes.
- `experiments/eeg_csp_component_sensitivity.py` and `results/eeg_csp_component_sensitivity/`: CSP component-count sensitivity (4/8/12; BCI IV 2b clamped to 3 channels).
- `experiments/eeg_drift_vs_gain.py` and `results/eeg_drift_vs_gain/`: exploratory participant-level analysis of cross-session drift versus calibration benefit.
- `submission/h1_fewshot/`: streaming `BCIDecoder` with per-session output calibration, fitting/validation scripts, and a Dockerfile for FALCON EvalAI submission (binary assets not included).
- `results/`: per-subject runs for all four datasets, including full example runs on BCI IV 2b (9 subjects) and Zhou2016 (4 subjects).
- `docs/results-summary.md`: EEG and invasive H1 result summary.
- `docs/technical-report-draft.md`: English technical report / preprint draft (working draft; not peer reviewed).
- `docs/figures/`: figures used in the draft.
- `docs/collaboration-brief-en.md` / `docs/collaboration-brief-zh.md`: a 1–2 page collaboration proposal.
- `docs/data-and-ethics.md`: data sources, licenses, and limits.
- `tests/`: smoke/unit tests.
- `examples/run_bnci2014_001.ps1`: example command.

## Quick start

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e .
bci-drift --list-datasets
```

Or run as a module:

```powershell
python -m bci_drift_pipeline --list-datasets
python -m bci_drift_pipeline --dataset BNCI2014_001 --subjects 1 `
  --methods baseline,ea,ra_ts,coral,csp_cal,ra_ts_cal --cal-fracs 0.10
```

The first run downloads public data via MOABB/NEMAR into the MNE data cache. Full 2a/2b runs can take a while on CPU.

## Example outputs

Each run writes to `--output-dir` (default: `bci_drift_runs/<dataset>/`):

- `results.csv`: per-subject scores;
- `summary.json`: means, SDs, paired tests, chance level;
- `methods.png`: method comparison.

## Headline EEG results

Mean cross-session accuracy:

| Dataset | Within-session | Baseline | EA | RA-TS | RA-TS + 10% labels |
|---|---:|---:|---:|---:|---:|
| BCI IV 2a (9 subjects, 4-class) | 68.2% | 60.6% | 63.7% | 70.4% | **75.2%** |
| BNCI2015-001 (12 subjects, 2-class) | 81.4% | 75.6% | 78.8% | 81.6% | **83.4%** |
| BCI IV 2b (9 subjects, 2-class) | 67.0% | 62.6% | 64.3% | 65.8% | **68.9%** |
| Zhou2016 (4 subjects, 3-class) | 80.0% | 67.2% | 75.2% | 79.3% | **82.0%** |

See [docs/results-summary.md](docs/results-summary.md) for details and limitations.

A target-label efficiency sweep showed that **5% target-session labels matched 10%** on all four EEG datasets; see [docs/results-summary.md](docs/results-summary.md) and `results/eeg_label_efficiency/`.

## Related invasive-BCI analyses

The project also contains exploratory analyses on FALCON H1 (intracortical Utah arrays) and a 20-year BrainGate summary:

- FALCON H1 (draft; T5, 176 units, 7-D velocity): under the official-style metric (full eval_mask, variance-weighted R²), raw cross-day R² is −1.71 and EA reduces this to −0.60. Across all 13 held-in sessions (156 ordered cross-day pairs), per-dimension output affine calibration with 1/2/3/5 target trials raises raw from about −1.56 to +0.023/+0.051/+0.061/+0.067 and EA from −0.58 to +0.017/+0.040/+0.050/+0.055 (all 468/468 cases improved at every budget). Multi-session source decoders show the same direction: leave-one-session-out 0.106 → 0.128/0.186 and leave-one-date-out −0.011 → 0.114/0.167 with 1/5 trials. With a one-trial budget, maximum predicted variance gave R² 0.026 versus 0.018 for a random trial (oracle 0.048). A stricter held-out-calib cross-file test did not show a gain, so the hidden test remains decisive.
- Official FALCON local minival baseline (official sklearn sample decoder): **Held In R² Mean = 0.1937 ± 0.0405**.
- Official hidden held-out test data are not available locally; the FALCON H1 data are subject to a Data Use Agreement and are not redistributed here.

The H1 analysis scripts are included under [experiments/h1/](experiments/h1/). The raw FALCON data are not redistributed; users must obtain them under the Data Use Agreement. Detailed Chinese reports are maintained separately. Key results are summarized in [docs/results-summary.md](docs/results-summary.md).

## Status and limitations

- Research code; no clinical use.
- The evaluated methods are transductive where noted (they use unlabeled target-session data), not "zero target data".
- Headline EEG numbers come from public datasets with a specific preprocessing and simple classifiers; they are not state-of-the-art claims.
- The invasive H1 results are exploratory, use draft data and simple linear models, and are not official FALCON leaderboard results.
- Media/figures and labels are provided as-is; no guarantee of fitness for a particular purpose.

## Data and license

- **Code**: MIT License (see `LICENSE`).
- **Datasets**: not included. Public EEG datasets are downloaded through MOABB/NEMAR and remain under their original licenses. FALCON data are under a Data Use Agreement and must not be redistributed.
- **Reports/docs**: please cite the repository if you reuse substantial text or figures.

## Collaboration

We are looking for collaborators with access to **longitudinal intracortical BCI data** and a clinical/engineering setting to test label-efficient cross-session recalibration. See the collaboration briefs:

- [English](docs/collaboration-brief-en.md)
- [中文](docs/collaboration-brief-zh.md)

## Citation

For now, cite this repository as:

```bibtex
@software{bci_cross_session_recalibration_2026,
  title  = {BCI Cross-Session Recalibration},
  year   = {2026},
  note   = {Research prototype and benchmark},
  version = {0.2.1}
}
```

Update author and repository URL before public release.
