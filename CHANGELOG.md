# Changelog

## 0.2.3 — 2026-12-26

- Submitted FALCON H1 calibrated and base images to the official EvalAI test phase (challenge 2319).
- Minival integration check matched the local Docker score: Held In R² 0.193678 remote vs 0.193676 local.
- Official hidden test: calibrated Held Out R² 0.1266 ± 0.0251 vs base 0.1261 ± 0.0221 (difference +0.0005, essentially tied); Held In R² 0.1709 for both. Held-in calibration gains did not transfer to hidden held-out sessions.
- Added `results/h1_official_metric/evalai_hidden_test.json`, updated submission README, paper, results summary, README, and website.
- Dockerfile now accepts build-time `PHASE` (`minival` or `test`) so minival and test images can be built correctly.

## 0.2.2 — 2026-12-20

- Added Kaya2018 as a fifth public EEG dataset via the NEMAR mirror (five cross-session participants; 1 s trials): baseline 43.2%, RA-TS 49.9%, RA-TS + 10% labels 58.9%.
- Added a FALCON H2 data/environment feasibility note (local data are insufficient for a cross-session H2 experiment; no H2 score is claimed).
- Added shared-unit-loss and per-unit gain-drift robustness simulations for H1.
- Added label-free cross-session meta-calibration and a global affine prior.
- Added exploratory Ridge vs MLP and Nystroem-RBF nonlinear decoder comparison (LODO; 13 targets).
- Added a clean formal manuscript draft (`docs/manuscript.md`).

## 0.2.1 — 2026-12-20

- Added multi-session source decoders for FALCON H1 calibration: leave-one-session-out and leave-one-date-out, with 1/2/3/5 target trials under the official-style metric.
- Added sequential online calibration curves with multi-session source decoders.
- Added an exploratory causal streaming EA experiment: naive running covariance failed, while a source-covariance-prior blend (λ=0.75) outperformed raw and full EA on held-in post-burn-in bins.
- Added EEG preprocessing sensitivity across band-pass (8–30 / 4–40 Hz) and epoch windows (0.5–3.5 / 0.2–2.8 s).
- Added statistical robustness analysis (Holm correction, bootstrap CIs, paired effect sizes).
- Added H1 test-time unit-dropout robustness (0–50% units removed) for output calibration.
- Added causal EA burn-in (250/500/1000 bins) and full-eval-mask hybrid validation.
- Added official-metric label-free output alignment comparison.
- Added CSP component-count sensitivity (4/8/12; BCI IV 2b clamped to 3 channels).

## 0.2.0 — 2026-12-19

- Added Zhou2016 (4 participants, 3-class motor imagery, 3 sessions) as a fourth public EEG dataset; RA-TS 67.2% → 79.3%, +10% labels 82.0%.
- Added target-label efficiency sweep (2.5%–40%) across all four EEG datasets; 5% labels matched 10% on all four.
- Added participant-level analysis of cross-session drift versus calibration benefit (exploratory; n = 34).
- Added official-style metric re-evaluation for FALCON H1:
  - all 13 held-in sessions, 156 ordered cross-day pairs;
  - 1/2/3/5 target-trial calibration budget curve;
  - one-trial selection heuristics (140 cross-day pairs);
  - the earlier 6-session moving-bin analysis is retained as a diagnostic comparison.
- Added reproducible scripts and archived results for all new analyses.
- Updated README, result summary, technical report draft, collaboration briefs, and data/ethics notes.
- Public H1 submission images (calibrated and baseline) and a contact email to the FALCON team remain local/private; no hidden-test score is available yet.

## 0.1.0 — 2026-12-18

- Initial EEG cross-session drift benchmark (BCI IV 2a, BNCI2015-001, BCI IV 2b).
- RA-TS, EA, CORAL, CSP+LDA, and target-label calibration.
- Initial FALCON H1 exploratory analyses and official local baseline.
- Streaming H1 submission code and Dockerfile.
