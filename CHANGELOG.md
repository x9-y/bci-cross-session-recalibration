# Changelog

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
