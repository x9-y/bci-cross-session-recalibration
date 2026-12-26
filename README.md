# BCI Cross-Session Recalibration

A compact, reproducible benchmark for **cross-session drift in EEG motor-imagery BCIs**, together with material and analyses on **label-efficient recalibration for intracortical BCIs**.

**Project homepage:** <https://x9-y.github.io/bci-cross-session-recalibration/>

**Author:** Bingqi Xiong (熊柄棋), Anxiang County Vocational Secondary School · [GitHub](https://github.com/x9-y)

> Research prototype only. Not a medical device and not a clinical claim. Official FALCON EvalAI minival and hidden-test scores are reported; see `results/h1_official_metric/evalai_hidden_test.json`.

## What is in this repository

- `bci_drift_pipeline/`: an installable Python package for EEG cross-session evaluation:
  - data loading / preprocessing for five public motor-imagery datasets (four MOABB datasets plus Kaya2018 via NEMAR);
  - CSP+LDA baseline, Euclidean alignment (EA), Riemannian alignment + tangent space (RA-TS), CORAL;
  - optional target-session calibration (`csp_cal`, `ra_ts_cal`) with same-test reference;
  - CLI, CSV/JSON outputs and a summary plot.
- `experiments/h1/`: FALCON H1 analysis scripts (data not included; data-use agreement applies), including an official local minival custom-decoder adapter under `official_eval/`.
- `bci_drift_pipeline/kaya_nemar.py` and `results/Kaya2018/`: fifth EEG dataset adapter (NEMAR nm000137 task-imagery) and its five-participant cross-session run.
- `experiments/eeg_label_efficiency.py` and `results/eeg_label_efficiency/`: target-label efficiency sweep for RA-TS on the original four EEG datasets.
- `experiments/eeg_preprocessing_sensitivity.py` and `results/eeg_preprocessing_sensitivity/`: band-pass and epoch-window sensitivity for the original four-dataset benchmark.
- `experiments/statistical_robustness.py` and `results/statistical_robustness/`: paired tests, Holm correction, bootstrap CIs, and effect sizes.
- `experiments/eeg_csp_component_sensitivity.py` and `results/eeg_csp_component_sensitivity/`: CSP component-count sensitivity (4/8/12; BCI IV 2b clamped to 3 channels).
- `experiments/eeg_drift_vs_gain.py` and `results/eeg_drift_vs_gain/`: exploratory participant-level analysis of cross-session drift versus calibration benefit.
- `experiments/h1/h1_electrode_drift_extended.py` and `h1_meta_calibration.py`: shared-unit/gain-drift simulations and label-free meta-calibration.
- `submission/h1_fewshot/`: streaming `BCIDecoder` with per-session output calibration, fitting/validation scripts, and a Dockerfile for FALCON EvalAI submission (binary assets not included).
- `results/`: per-subject runs for all five datasets, including Kaya2018 (5 cross-session participants) and full example runs on BCI IV 2b (9 subjects) and Zhou2016 (4 subjects).
- `docs/results-summary.md`: EEG and invasive H1 result summary.
- `docs/technical-report-draft.md`: English technical report / preprint draft (working draft; not peer reviewed).
- `docs/manuscript.md`: clean formal manuscript draft (versioned with this repository; not peer reviewed).
- `docs/figures/`: figures used in the draft.
- `docs/collaboration-brief-en.md` / `docs/collaboration-brief-zh.md`: a 1–2 page collaboration proposal.
- `docs/data-and-ethics.md`: data sources, licenses, and limits.
- `docs/h2-feasibility.md`: scoped FALCON H2 data/environment feasibility assessment (no H2 decoding result).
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

For Kaya2018, the original Figshare host was unavailable from our environment; the processed run uses the NEMAR mirror (dataset `nm000137`, task-imagery). Download and point the adapter at it:

```powershell
python -m nemar download nm000137 --tag v1.2.0 --task imagery --datatype eeg --output .\external\kaya2018_nemar
$env:KAYA2018_NEMAR_DIR = (Resolve-Path .\external\kaya2018_nemar)
python -m bci_drift_pipeline --dataset Kaya2018 --subjects 2,3,5,6,7 `
  --methods baseline,ea,ra_ts,csp_cal,ra_ts_cal --cal-fracs 0.10 --output-dir results\Kaya2018_run
```

The NEMAR download includes only core files with `--datatype eeg` in some runs; the small BrainVision/event sidecars are needed by the adapter.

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
| Kaya2018 (5 subjects, 3-class) | 55.7% | 43.2% | 45.8% | 49.9% | **58.9%** |

See [docs/results-summary.md](docs/results-summary.md) for details and limitations.

A target-label efficiency sweep on the original four datasets showed that **5% target-session labels matched 10%**; on Kaya2018 (fifth dataset; 1 s trials) we evaluated the default 10% budget, where RA-TS+10% reached 58.9%. See [docs/results-summary.md](docs/results-summary.md).

## Related invasive-BCI analyses

The project also contains exploratory analyses on FALCON H1 (intracortical Utah arrays) and a 20-year BrainGate summary:

- FALCON H1 (draft; T5, 176 units, 7-D velocity): under the official-style metric (full eval_mask, variance-weighted R²), raw cross-day R² is −1.71 and EA reduces this to −0.60. Across all 13 held-in sessions (156 ordered cross-day pairs), per-dimension output affine calibration with 1/2/3/5 target trials raises raw from about −1.56 to +0.023/+0.051/+0.061/+0.067 and EA from −0.58 to +0.017/+0.040/+0.050/+0.055 (all 468/468 cases improved at every budget). Multi-session source decoders show the same direction: leave-one-session-out 0.106 → 0.128/0.186 and leave-one-date-out −0.011 → 0.114/0.167 with 1/5 trials. With a one-trial budget, maximum predicted variance gave R² 0.026 versus 0.018 for a random trial (oracle 0.048). A stricter held-out-calib cross-file test did not show a gain, so the hidden test remains decisive.
- Official FALCON local minival baseline (official sklearn sample decoder): **Held In R² Mean = 0.1937 ± 0.0405**.
- **Official EvalAI hidden test (2026-12-26):** calibrated image Held Out R² = **0.1266 ± 0.0251** vs base 0.1261 ± 0.0221 (difference +0.0005, essentially tied); Held In R² = 0.1709 for both. Held-in calibration gains did not transfer to the hidden held-out sessions. Minival Docker score matched EvalAI (0.193676 vs 0.193678). Exact results: `results/h1_official_metric/evalai_hidden_test.json`.
- Exploratory LODO nonlinear comparison: MLP zero-shot R² 0.161 vs Ridge −0.009; MLP +3 target trials 0.298 (Ridge 0.160). Hyperparameters were tuned on held-in targets; see `docs/results-summary.md`.
- Official hidden held-out test data are not available locally; the FALCON H1 data are subject to a Data Use Agreement and are not redistributed here.

The H1 analysis scripts are included under [experiments/h1/](experiments/h1/). The raw FALCON data are not redistributed; users must obtain them under the Data Use Agreement. Detailed Chinese reports are maintained separately. Key results are summarized in [docs/results-summary.md](docs/results-summary.md).

## Status and limitations

- Research code; no clinical use.
- The evaluated methods are transductive where noted (they use unlabeled target-session data), not "zero target data".
- Headline EEG numbers come from public datasets with a specific preprocessing and simple classifiers; they are not state-of-the-art claims.
- The official FALCON EvalAI test-phase scores are reported in `docs/results-summary.md`; other H1 analyses are exploratory and are not separate leaderboard submissions.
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
@software{xiong_bci_cross_session_recalibration_2026,
  author = {Xiong, Bingqi},
  title  = {BCI Cross-Session Recalibration},
  year   = {2026},
  note   = {Research prototype and benchmark},
  version = {0.2.3},
  url = {https://github.com/x9-y/bci-cross-session-recalibration}
}
```
