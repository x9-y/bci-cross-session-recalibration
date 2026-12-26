# Expression of Interest — Label-Efficient Cross-Session Recalibration for Intracortical BCI

## The problem

Intracortical BCI decoders degrade across days: neural activity, electrode yield, and tuning change, while collecting large labelled calibration sets in a clinical or home setting is expensive. We are looking for a collaborator with access to **longitudinal intracortical BCI data** to test label-efficient recalibration methods on real multi-session recordings.

## What we have

- A reproducible EEG cross-session benchmark across five public datasets:
  - **RA-TS** (Riemannian alignment + tangent space) improved cross-session accuracy on BCI IV 2a from 60.6% to 70.4%, on BNCI2015-001 from 75.6% to 81.6%, and on BCI IV 2b from 62.6% to 65.8%.
  - Adding **10% target-session labels** further improved RA-TS to 75.2%, 83.4%, and 68.9% respectively.
  - A fourth dataset, Zhou2016 (4 participants, 3-class, 3 sessions), replicated the direction: RA-TS 67.2% → 79.3% and RA-TS + 10% labels 82.0%.
  - A fifth dataset, Kaya2018 (5 cross-session participants; 1 s trials), replicated the direction: baseline 43.2%, RA-TS 49.9%, RA-TS + 10% labels 58.9%.
  - A label-efficiency sweep showed that **5% target labels matched 10%** on the original four datasets; Kaya2018 was evaluated at 10%.
  - An installable pipeline, tests, and example results: this repository.
- Exploratory FALCON H1 analyses (T5, Utah arrays):
  - Under the official-style metric (full eval_mask, variance-weighted R²), EA reduced severe cross-day negative transfer (raw −1.71 → EA −0.60 R²).
  - A simple **per-dimension output affine calibration** with 1/2/3/5 target trials gave raw R² +0.023/+0.051/+0.061/+0.067 and EA +0.017/+0.040/+0.050/+0.055; all 468/468 pair-seed cases improved at each budget. Most of the gain was obtained by three trials.
  - With multi-session source decoders the gains persisted: leave-one-date-out baseline R² −0.011 improved to +0.114/+0.167 with 1/5 target trials; leave-one-session-out 0.106 improved to 0.128/0.186.
  - With a one-trial budget, selecting the trial with maximum predicted variance gave R² 0.026 versus 0.018 for a random trial (oracle 0.048); trial selection helped only modestly.
  - The official FALCON local minival baseline was **Held In R² = 0.1937 ± 0.0405** (official sklearn sample decoder).
  - These are held-in cross-day results; a stricter held-out-calib cross-file test did not show a calibration gain, so external/hidden validation is still required.
- A clear negative result: naive label-free output distribution alignment helps, but is absorbed by supervised per-dimension affine calibration; and naive pseudo-labelling did not help on EEG.
- A clean manuscript draft: `docs/manuscript.md` in this repository (with `docs/technical-report-draft.md` retained as the detailed working draft). It is not peer reviewed and is intended as a basis for discussion.

## Proposed collaboration

**Study question:** On real longitudinal intracortical recordings, how much cross-session decoding degradation can be recovered with (a) unsupervised alignment, (b) a small number of target-session labelled trials, and (c) output-layer affine calibration — and how do these compare with task-level / target-inference adaptation?

**Design (retrospective secondary analysis):**

1. Evaluate across all available repeated sessions for each participant.
2. Methods to compare: raw baseline, EA, Riemannian/feature alignment, output-layer affine calibration, decoder retraining on target trials, and a target-inference / self-training baseline.
3. Vary calibration budget (e.g. 1, 3, 10 trials or equivalent time) and calibration-trial selection strategies.
4. Primary outcome: held-out session decoding R² (or task-appropriate metric). Secondary: calibration curves, failure modes, robustness to time gap and electrode yield.
5. If results are promising, write a pre-specified protocol for a prospective online recalibration test.

We can bring: code, analysis, benchmark design, reproducibility infrastructure, and manuscript drafting. We would need: access under an appropriate data-use agreement, clinical/engineering input, and co-authorship/IRB guidance.

## What this could change

If the methods hold on independent longitudinal data, this would turn a promising public-data observation into **externally validated evidence** for low-burden recalibration. That is a meaningful step toward practical long-term BCI use — not a clinical treatment.

## What we are not claiming

- This is not a medical device or treatment.
- We have accessed the official FALCON hidden test through EvalAI: calibrated and base H1 submissions are essentially tied (Held Out R² 0.1266 vs 0.1261), so we do not claim hidden-test calibration gain.
- Current results are partly exploratory and based on simple linear decoders; the positive official-style calibration result is held-in cross-day evidence only.

## Timing and next step

We propose a 30-minute call to discuss data availability, scope, and feasibility. If there is a fit, a 6–12 month retrospective study could be scoped with clear milestones.

**Contact:** Bingqi Xiong, Anxiang County Vocational Secondary School, 2182883968@qq.com  
**Repository:** https://github.com/x9-y/bci-cross-session-recalibration
