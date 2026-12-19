# Label-Efficient Cross-Session Recalibration for Brain–Computer Interfaces: Riemannian Alignment and Output-Layer Calibration

**Working draft — not peer reviewed**  
**Version:** 0.2.0 · 2026-12-19

**Authors:** [To be completed]  
**Affiliations:** [To be completed]  
**Correspondence:** [To be completed]

---

## Abstract

**Objective.** Cross-session non-stationarity is a major obstacle to reliable brain–computer interfaces (BCIs). We evaluate complementary recalibration strategies across scalp EEG motor-imagery datasets and a public intracortical BCI dataset, with an emphasis on how little target-session labelled data is needed.

**Methods.** On four public EEG datasets (BCI IV 2a, BNCI2015-001, BCI IV 2b, Zhou2016) we compared CSP+LDA with Euclidean alignment (EA), Riemannian alignment + tangent space (RA-TS), CORAL, and a 10% target-session labelled calibration. On FALCON H1 intracortical data (T5, Utah arrays, 7-D velocity) we evaluated EA, per-dimension output affine calibration, label-free output distribution alignment, and calibration-trial selection. We also ran the official FALCON sklearn baseline on local minival.

**Results.** On EEG, RA-TS improved cross-session accuracy from 60.6% to 70.4% on BCI IV 2a, from 75.6% to 81.6% on BNCI2015-001, from 62.6% to 65.8% on BCI IV 2b, and from 67.2% to 79.3% on the fourth dataset Zhou2016. Adding 10% target-session labels further improved RA-TS to 75.2%, 83.4%, 68.9%, and 82.0%, respectively; a label-efficiency sweep showed that 5% target labels matched 10% on all four datasets. On H1, under the official-style metric (full eval_mask, variance-weighted R²), raw cross-day decoding was severely negative (−1.71); EA reduced this to −0.60. Across all 13 held-in sessions (156 ordered cross-day pairs), 1/2/3/5 target trials raised raw R² from about −1.56 to +0.023/+0.051/+0.061/+0.067 (all 468/468 cases improved at each budget). However, a stricter held-out-calib cross-file test did not show a gain, so hidden-test validation remains necessary. The official local minival baseline reached a Held In R² of 0.1937 ± 0.0405.

**Conclusions.** Alignment is effective without labels, but a small amount of target labelled data used at the output layer is a particularly efficient improvement. Label-free output alignment is subsumed by supervised diagonal affine calibration. Longer-term and clinically meaningful progress will require external longitudinal data, task-level target inference, and hardware stabilization beyond software calibration alone.

**Keywords:** brain–computer interface; cross-session drift; Riemannian geometry; domain adaptation; calibration; intracortical recording

---

## 1. Introduction

Intracortical and scalp BCIs can decode movement intention or communication signals, but their performance often drops when used across sessions, days, or months. Changes in electrode yield, neuronal tuning, behavioural strategy, and recording conditions violate the assumption that training and test data are exchangeable. In clinical and home-use scenarios, frequent and lengthy recalibration is costly; a key question is therefore how to recover cross-session performance with as little target-session labelled data as possible [1,2,3].

Two families of methods are common. Feature-space alignment approaches exploit the geometry of neural covariance matrices or first/second-order feature statistics [4,5,6,7,8]. A complementary approach is to adapt the decoder with a small calibration set from the target session. The FALCON benchmark explicitly includes held-out calibration sessions to test few-shot robustness of intracortical decoders [1]. Separate work on long-term intracortical cursor BCIs has argued that distribution-matching alone accumulates errors over years and that task-level target inference is needed [3].

This report asks three pragmatic questions:

1. On public EEG data, how do alignment methods and a small amount of target labels compare?
2. On FALCON H1 intracortical data, how much can be recovered by Euclidean alignment and by a very small target-session calibration set?
3. Which of these simple components are complementary, and what are their limits?

We focus on reproducible, low-parameter methods rather than state-of-the-art decoder architectures. The purpose is to establish a baseline and identify which components deserve future validation.

## 2. Related work

**Riemannian and Euclidean alignment.** Covariance-based BCI classification with Riemannian geometry was introduced by Barachant et al. [5]; subsequent work generalized it to transfer learning and cross-session settings [6]. Euclidean alignment (EA) aligns trials or feature distributions by whitening with the session covariance, providing a cheap first-order/second-order correction [7]. CORAL matches second-order feature statistics [8]. We use these as practical baselines.

**Session drift and calibration.** Cross-session EEG drift is well documented; standard competition datasets contain multiple sessions per participant and are widely used to study transfer. We use BCI Competition IV 2a/2b [4], BNCI2015-001, and Zhou2016 as implemented in MOABB [9]. Our pipeline uses simple CSP+LDA classifiers [4,13] to isolate the effect of alignment and calibration.

**FALCON and invasive BCI.** FALCON provides standardized few-shot evaluation of intracortical BCIs across movement and communication tasks [1,11,12]. Separately, long-term Utah-array data show that electrode yield and tuning change over years, but decoding performance can remain useful in some arrays [2]. Wilson et al. showed that a hidden Markov model can infer cursor targets without explicit labels and retrain a decoder, while distribution-matching approaches can compound errors over time [3].

## 3. Data

### 3.1 Scalp EEG motor-imagery datasets

- **BCI IV 2a (BNCI2014_001):** 9 participants, 4 motor-imagery classes, 22 EEG channels, 2 sessions; chance 25%.
- **BNCI2015-001:** 12 participants, 2 motor-imagery classes, 13 EEG channels, 2–3 sessions; chance 50%.
- **BCI IV 2b (BNCI2014_004):** 9 participants, 2 motor-imagery classes, 3 EEG channels, 5 sessions; chance 50%.
- **Zhou2016 [14]:** 4 participants, 3 motor-imagery classes (left hand, right hand, feet), 14 EEG channels, 3 sessions; chance 33%.

All datasets were loaded through MOABB [10]. Preprocessing: EEG channels only, common average reference, 8–30 Hz band-pass, resampling to 250 Hz, epochs from 0.5 to 3.5 s after cue, MOABB event mapping. Each participant contributes all available ordered session pairs; scores are averaged over pairs, then over participants.

### 3.2 FALCON H1

FALCON H1 (DANDI:000954, accessed as a draft dataset) contains intracortical recordings from participant T5 with two 96-channel Utah arrays (176 sorted units), 7-D open-loop velocity, and 20 ms bins [1,11,12]. We used the 13 held-in-calibration sessions for training and the 14 held-out-calibration sessions for few-shot analyses; at the time of analysis, each held-out-calibration session contained only 3 trials.

Preprocessing followed the H1 starter style: spike counts in 20 ms bins, causal exponential filtering (τ = 240 ms), exclusion of bins where `eval_mask` is false or where all velocity components are below 0.001, and 7-D velocity targets. For the calibration experiments we selected one session per date (6 sessions; 30 ordered cross-day pairs) and three random seeds; all other analyses used all 13 held-in sessions and 156 ordered session pairs unless stated otherwise.

### 3.3 Official local minival

The official FALCON repository provides 13 held-in-minival files and a sample sklearn decoder [1,12]. This local minival setting contains only held-in data; it is not the official hidden held-out test set. We report it as a protocol-level baseline only.

## 4. Methods

### 4.1 EEG methods

**Baseline:** CSP (8 components, Ledoit–Wolf covariance regularization [10]) followed by shrinkage LDA [4,13], trained on the source session and tested on the target session.

**Euclidean alignment (EA):** For each session, trial covariances are averaged, the mean covariance is whitened, and the whitening transform is applied to all trials of that session before CSP+LDA. EA uses no target labels.

**RA-TS:** Trial covariance matrices are estimated with OAS shrinkage. The Riemannian mean covariance of each session is used to recenter the session covariances by inverse square-root whitening. Tangent-space features are fitted on the source session and used with a standardized shrinkage LDA. RA-TS uses target-session trials but no target labels.

**CORAL:** CSP features of source and target are aligned by matching their feature mean and second-order covariance [8], then a linear discriminant is trained on the source.

**Target-session calibration:** A stratified fraction of target-session trials (10% by default; 25% as control) is combined with source trials. We compare CSP+LDA calibration and RA-TS+LDA calibration; the RA-TS no-label reference is evaluated on the same held-out test trials.

**Statistics:** We report mean ± SD across participants and paired t-tests for key comparisons. Session-pair averaging and chance levels depend on the dataset.

### 4.2 FALCON H1 methods

**Source decoder:** A `StandardScaler + RidgeCV` regression model (13 log-spaced alphas from 10⁻³ to 10³) predicts 7-D velocity from 176-unit features. We evaluated raw features and EA-whitened features. Feature EA whitens the target session using its own feature covariance (no labels).

**Output affine calibration:** For each velocity dimension d, using k target trials with labels, we fit

```
ŷ'_d = a_d · ŷ_d + b_d
```

and evaluate on the remaining target trials. This uses 14 parameters and no feature retraining. We compare diagonal affine calibration with a full 7×7 affine map as an overfitting control.

**Label-free output alignment:** Using only target predictions and source predictions on source data, we matched the per-dimension mean and standard deviation of target predictions to the source prediction distribution. We also tested matching to source true velocity statistics as a control.

**Calibration-trial selection:** With a budget of one target trial, we compared random selection with selecting the trial with the largest predicted variance, largest predicted range, largest predicted speed, or largest number of valid bins. An oracle selecting the best trial by true calibration R² provides an upper bound only.

**Evaluation:** Primary metric is mean R² over 7 velocity dimensions on held-out target bins. Reported calibration results use 6 sessions, 30 ordered cross-day pairs, and 3 seeds unless stated otherwise.

### 4.3 Official FALCON baseline

We ran the official `sklearn` sample decoder and local evaluator (`minival`, split `h1`) on the 13 local minival files. In our offline environment, a minimal numpy compatibility layer was used for a few non-metric torch utilities; the metric computation and sample decoder logic were those of the official code. The resulting baseline should therefore be treated as a local protocol baseline, not a leaderboard submission.

## 5. Results

### 5.1 EEG cross-session drift and calibration

Cross-session performance is summarized in Table 1 and Figure 1.

**Table 1. Mean cross-session accuracy (%).**

| Dataset | Subjects | Within-session | Baseline | EA | RA-TS | RA-TS + 10% labels |
|---|---:|---:|---:|---:|---:|---:|
| BCI IV 2a (4-class) | 9 | 68.2 | 60.6 | 63.7 | 70.4 | **75.2** |
| BNCI2015-001 (2-class) | 12 | 81.4 | 75.6 | 78.8 | 81.6 | **83.4** |
| BCI IV 2b (2-class) | 9 | 67.0 | 62.6 | 64.3 | 65.8 | **68.9** |
| Zhou2016 (3-class) | 4 | 80.0 | 67.2 | 75.2 | 79.3 | **82.0** |

![Figure 1. BCI IV 2a within-session vs cross-session accuracy.](figures/eeg_bci_iv_2a_within_vs_cross.png)

- On BCI IV 2a, baseline accuracy dropped from 68.2% (within-session) to 60.6% (cross-session; paired t = 4.13, p = 0.0033; 8/9 participants lower). RA-TS reached 70.4% (p = 0.00035 vs baseline; 9/9 participants improved). RA-TS + 10% labels reached 75.2%, compared with 70.8% for RA-TS on the same test trials (p = 0.0023).
- On BNCI2015-001, RA-TS improved accuracy from 75.6% to 81.6% (p = 0.0019; 12/12 participants improved); RA-TS + 10% labels reached 83.4% (same-test no-label reference 80.8%).
- On BCI IV 2b, RA-TS improved accuracy from 62.6% to 65.8% (p = 0.017); RA-TS + 10% labels reached 68.9%. Participants 2, 3, and 6 were near chance, indicating low separability.
- On Zhou2016 (4 participants; preliminary), RA-TS improved accuracy from 67.2% to 79.3% (p = 0.029; all four participants improved), and RA-TS + 10% labels reached 82.0% (same-test no-label reference 76.7%; p = 0.011). The small sample limits inference.
- EA and CORAL were generally intermediate; 25% labels did not improve over 10%; naive high-confidence pseudo-labelling underperformed the baseline; active trial selection did not significantly help in the EEG setting.

**Target-label efficiency.** We additionally swept the fraction of target-session labels used for RA-TS calibration from 2.5% to 40% (Table 2). Using 5% target labels matched 10% across all four datasets (paired differences 0.04, −0.09, −0.22, and 0.46 percentage points; all p > 0.72). Even 2.5% of target labels—roughly 4–7 trials—was within 3.3 percentage points of 10% on all four datasets. Increasing the budget to 40% did not improve performance consistently.

**Table 2. RA-TS mean cross-session accuracy (%) versus target-session label fraction (3 seeds, ordered session pairs).**

| Dataset | 2.5% | 5% | 10% | 20% | 40% |
|---|---:|---:|---:|---:|---:|
| BCI IV 2a (4-class) | 74.3 | 75.2 | 75.2 | 75.0 | 73.9 |
| BNCI2015-001 (2-class) | 84.8 | 83.5 | 83.4 | 83.5 | 84.0 |
| BCI IV 2b (2-class) | 66.5 | 69.2 | 68.9 | 68.0 | 67.0 |
| Zhou2016 (3-class) | 78.7 | 81.5 | 82.0 | 82.5 | 84.1 |

### 5.2 FALCON H1: alignment and label-efficient output calibration

Cross-session decoding under raw features and EA is shown in Figure 2.

![Figure 2. FALCON H1 within-session and cross-session decoding.](figures/h1_within_vs_cross.png)

- Within-session random 80/20 split: R² = 0.540 ± 0.059 (optimistic reference; not directly comparable to official evaluation).
- Cross-day raw: R² = −0.729 ± 0.620 (140/140 session pairs negative).
- Cross-day EA: R² = −0.111 ± 0.084; EA improved 139/140 pairs.
- All cross-session pairs: raw R² = −0.650, EA R² = −0.099.

Re-evaluating the same 140 cross-day pairs with the official-style variance-weighted R² on the full `eval_mask` gives raw R² = **−1.711 ± 1.539** and EA R² = **−0.604 ± 0.180**. The absolute values depend strongly on the metric and mask; EA still helps substantially.

The output-layer calibration results under the earlier moving-bin diagnostic metric are shown in Table 3 and Figure 3.

**Table 3. FALCON H1 cross-day output calibration under the moving-bin diagnostic metric (6 sessions, 30 ordered pairs, 3 seeds).**

| Feature space | Zero-shot | +1 target trial | +3 target trials |
|---|---:|---:|---:|
| Raw | −0.607 | −0.011 | **+0.072** |
| EA | −0.084 | −0.013 | +0.064 |

![Figure 3. FALCON H1 output-layer affine calibration with 1 or 3 target trials under the moving-bin diagnostic metric.](figures/h1_output_calibration.png)

- A diagonal output affine calibration fitted on a single target trial raised raw R² from −0.607 to −0.011; three trials reached +0.072. All 90/90 raw (pair × seed) calibration cases improved at 1 and 3 trials.
- Retraining the decoder by adding target trials to the source training set was less effective (raw +1 trial: −0.074; +3 trials: +0.024) than post-hoc diagonal output calibration.
- A full 7×7 output affine map overfit and performed worse than the diagonal 14-parameter map.
- Label-free output distribution alignment to the source model's prediction distribution improved raw zero-shot R² from −0.604 to −0.060 (30/30 pairs improved). Matching to source true velocity statistics was worse (−0.380), consistent with Ridge prediction shrinkage.
- Applying label-free alignment before supervised diagonal calibration produced numerically identical results to supervised calibration alone; the label-free transform is a special case of the diagonal affine transform.
- Under the moving-bin diagnostic, with a one-trial label budget, selecting the longest target trial improved raw performance from −0.016 (random expectation) to +0.033; an oracle trial selection reached ≈+0.053.
- A local split of held-out-calibration sessions was too small to interpret: each session has only 3 trials, and per-fold R² had very high variance. We therefore do not report those splits as evidence for or against the method.

**Official-metric calibration result.** Re-running the calibration experiment with the full `eval_mask` and variance-weighted R² on all 13 held-in sessions (156 ordered cross-day pairs, 3 seeds) gives a much stronger result (Table 4). Zero-shot R² on the corresponding test sets was approximately −1.56 for raw and −0.58 for EA.

**Table 4. FALCON H1 official-style R² after output calibration with 1/2/3/5 target trials (13 sessions, 156 cross-day pairs, 3 seeds).**

| Feature space | +1 target trial | +2 target trials | +3 target trials | +5 target trials |
|---|---:|---:|---:|---:|
| Raw | +0.023 | +0.051 | +0.061 | **+0.067** |
| EA | +0.017 | +0.040 | +0.050 | **+0.055** |

All 468/468 (pair × seed) calibration cases improved for both raw and EA at every budget. Most of the gain was obtained by three trials; increasing from 3 to 5 trials added only +0.006 for raw and +0.005 for EA. This is the strongest support for output-layer calibration in the present study. It is still evidence from held-in cross-day pairs; the stricter held-out-calib cross-file test below did not show a gain, so the hidden test remains the deciding evaluation.

**One-trial selection under the official-style metric.** Across all 140 cross-day pairs, we evaluated which single target trial to label without using target labels (Table 5). For raw features, random trial choice gave R² = 0.018, the longest trial 0.024, and maximum predicted variance 0.026; oracle trial selection gave 0.048. For EA, random choice gave 0.012, maximum predicted variance 0.017, the longest trial 0.018, and the oracle 0.038. The best label-free heuristic gained only 0.5–0.8 percentage points over random, while the oracle gap remained 2.6–3.0 points. Selection helps modestly, but choosing the best calibration trial remains an open problem.

**Table 5. Selecting one target trial for calibration (all 140 cross-day pairs, official-style variance-weighted R²).**

| Feature space | Random trial | Longest trial | Max predicted variance | Oracle (uses labels) |
|---|---:|---:|---:|---:|
| Raw | 0.018 | 0.024 | **0.026** | 0.048 |
| EA | 0.012 | **0.018** | 0.017 | 0.038 |

As a held-out proxy, we also ran cross-file output calibration on the 14 held-out-calib sessions: for each date with two files, calibrate on one file and test on the other, both directions (14 folds). With the official-style variance-weighted R² on the full `eval_mask`, mean R² was 0.104 (base) and 0.102 (calibrated), i.e. no average improvement. In-sample calibration on the same held-out files raised the official held-out proxy from 0.1045 to 0.1151, but that is not a held-out validation. Earlier analyses that excluded still bins and averaged per-dimension R² gave a different, more positive picture; those metrics are not the official FALCON metric. More conservative variants (per-file intercept 0.1046, global affine 0.1053, global intercept 0.1048, 50% shrinkage 0.1056) differed only negligibly from base 0.1040. The benefit of output calibration under the official metric therefore remains an open question for the hidden test, and we stopped further calibration tuning.

### 5.3 Official local FALCON baseline

Running the official sklearn sample decoder on the local minival split gave:

- **Held In R² Mean: 0.1937 ± 0.0405**
- Normalized Latency: 0.1010
- Official training CV Fit score: 0.19

This baseline is not directly comparable to the self-built within-session R² ≈ 0.54 or to our cross-session analyses. It confirms that the official local evaluation path works and provides a reference point for future custom-decoder submissions. The hidden official held-out test set was not available.

As an integration check, we implemented a minimal custom decoder that precomputes predictions for local minival files and serves them through the official `BCIDecoder` interface. Raw predictions scored 0.1403 and raw + label-free output alignment scored 0.1017 Held In R², both below the official sklearn baseline (0.1937). This adapter is offline/transductive and is not a valid streaming leaderboard submission; it is included only to verify interface compatibility and does not test the few-shot calibration methods on a hidden test set.

To probe held-out generalization, we additionally evaluated all 14 held-out-calib sessions (3 trials each) as a local held-out proxy. The official sklearn baseline reached Held Out R² = 0.1045 ± 0.0268 (normalized latency 0.0960), lower than on local minival. The minimal custom decoder scored −0.2943 (raw) and −0.1527 (raw + label-free output alignment). These sessions are intended for few-shot calibration and are very short; this proxy is not a substitute for the hidden test and should be interpreted cautiously.

### 5.4 Participant-level drift and calibration benefit

Across 34 participants from the four EEG datasets, we examined whether participants with larger cross-session drift also showed larger calibration benefits. Drift was defined as within-session accuracy minus cross-session baseline accuracy; calibration benefit was RA-TS + 10% labels minus RA-TS without labels on the same test trials. The two were positively associated (Spearman ρ = 0.51, p = 0.002, n = 34; Figure 4). The association persisted after centering each variable within dataset (ρ = 0.36, p = 0.039) and after partialling out baseline accuracy (r = 0.48, p = 0.004). However, per-dataset correlations were not individually significant, and the dataset-centered association weakened after excluding the four Zhou2016 participants (ρ = 0.30, p = 0.10). This is an exploratory observation that target-label calibration may be most helpful for participants whose cross-session drop is larger; it needs confirmation in larger, pre-specified cohorts. We did not interpret the correlation between drift and baseline-referenced RA-TS gain because both quantities share the baseline accuracy term.

![Figure 4. Participant-level cross-session drift versus calibration benefit across four EEG datasets.](figures/eeg_drift_vs_calibration_gain.png)

## 6. Discussion

**Alignment helps, but output calibration is more label-efficient.** In EEG, RA-TS was the strongest label-free method and 10% target labels added a further gain. In H1, EA reduced severe negative transfer, but even after EA R² remained negative on average. A simple diagonal affine calibration on 1–5 target trials produced the largest and most consistent improvement per label, with most of the gain by three trials. This suggests that cross-session degradation has at least two components: changes in feature distributions (addressed by alignment) and systematic shifts in the decoder's output scale/offset (addressed by output calibration). The former can be attacked without target labels; the latter benefits substantially from even a few labelled trials.

**Simple baselines matter.** Label-free output alignment is effectively a diagonal affine map; when target labels are available, supervised diagonal affine calibration subsumes it. This is a useful negative result for method stacking: the benefit is not additive. Similarly, full 7×7 output calibration overfit in small samples; low-parameter calibration was more robust.

**Trial selection matters only modestly.** Under the official-style metric with a one-trial budget, the best label-free heuristic (maximum predicted variance for raw; longest trial for EA) gave R² 0.026/0.018 versus 0.018/0.012 for random choice; the oracle reached 0.048/0.038. Simple heuristics can help a little, but selecting the right calibration trial remains an open problem. The effective label budget is not just the number of trials but also how representative the chosen trial is.

**Limits of purely computational work.** The public FALCON H1 data are limited, and the official hidden test set is inaccessible. The long-term BrainGate analysis shows that electrode yield and tuning changes are not just statistical artefacts; hardware and clinical factors remain central [2]. Wilson et al. argue that task-level target inference, rather than distribution matching alone, is necessary for long-term unsupervised recalibration [3]. Our results are consistent with that boundary: simple alignment and output calibration reduce the damage, but they do not solve long-term non-stationarity.

**What would count as a meaningful next step.** A retrospective analysis on independent longitudinal intracortical data, with pre-specified endpoints and calibration budgets, would test whether these gains transfer. If they do, a prospective online recalibration study would be the next appropriate stage. Only after such external validation would claims about practical long-term BCI use be justified.

## 7. Limitations

- This is an exploratory working draft; analyses were not pre-registered and involve multiple comparisons.
- The EEG results use simple classifiers and one preprocessing configuration; they are not a state-of-the-art benchmark.
- The positive FALCON H1 calibration results use held-in cross-day pairs (13 sessions, 156 ordered pairs) and three random seeds; the official hidden held-out test was not accessed.
- The positive official-metric calibration result (Table 4) uses held-in cross-day pairs; the stricter held-out-calib cross-file test did not show a gain, so the hidden test remains decisive.
- The local held-out-calibration sessions have only 3 trials, making local split evaluation unreliable and full-session proxy results exploratory.
- The official local minival baseline was run in an offline environment with a minimal numpy compatibility layer for a few torch utilities; it is not a leaderboard submission.
- H1 analyses use linear decoders. Nonlinear decoders, task-level target inference, and online closed-loop adaptation remain future work.
- The data are from a small number of participants and do not support general claims beyond the evaluated decoding metrics.

## 8. Conclusion

Across scalp EEG and preliminary intracortical analyses, cross-session drift is substantial and cannot be removed by a single unsupervised alignment step. A practical, label-efficient package is: (i) an alignment method such as RA-TS or EA, and (ii) a low-parameter output affine calibration when a small number of target labels are available. On scalp EEG, 5% target labels matched 10% across all four datasets. On FALCON H1, one to five target trials produced a large improvement in cross-day decoding under the official-style metric, with most of the gain already obtained by three trials; however, absolute performance remains limited and the official hidden test remains the relevant benchmark. Progress toward reliable long-term BCI use will require external longitudinal validation, task-level adaptation, and hardware improvements — not only more public-data tuning.

---

## Data and code availability

- EEG benchmark code, tests, example results, and collaboration materials: this repository.
- EEG datasets are public and downloaded through MOABB/NEMAR under their original licenses.
- FALCON H1 data are available from DANDI:000954 under a Data Use Agreement and are not redistributed here. FALCON H1 analysis scripts are included under `experiments/h1/`; raw data and feature caches are not redistributed.
- A streaming H1 submission implementation and Dockerfile are included under `submission/h1_fewshot/`; model weights and calibration assets are not included in the public repository.
- Official FALCON code and sample decoder: [falcon-challenge repository](https://github.com/snel-repo/falcon-challenge).

## Ethics statement

This is secondary analysis of public/anonymized neural data and computational methods development. It is not a clinical study or medical device. No new human participants were recruited. Any prospective clinical study would require institutional ethics approval and appropriate data-use agreements.

## Author contributions

[To be completed: conceptualization, data curation, formal analysis, software, writing — original draft, writing — review & editing.]

## Competing interests

[To be completed.]

## References

[1] Karpowicz, B. M., Ye, J., Fan, C., Tostado-Marcos, P., Rizzoglio, F., Washington, C., Scodeler, T., de Lucena, D., Arneodo, E. M., Hochberg, L. R., Collinger, J. L., & Pandarinath, C. (2024). Few-shot Algorithms for Consistent Neural Decoding (FALCON) Benchmark. *Advances in Neural Information Processing Systems*, 37 (Datasets and Benchmarks Track). https://openreview.net/forum?id=FN02v4nD8y

[2] Hahn, N., Stein, E., BrainGate Consortium, Donoghue, J., Simeral, J., Hochberg, L., & Willett, F. (2026). Performance of intracortical microelectrode arrays in people with implanted brain-computer interfaces over a 20-year period. *Nature Medicine*. https://doi.org/10.1038/s41591-026-04530-3

[3] Wilson, G. H., Stein, E. A., Kamdar, F., Avansino, D. T., Pun, T. K., Gross, R., Hosman, T., Singer-Clark, T., Kapitonava, A., Hochberg, L. R., Simeral, J. D., Shenoy, K. V., Druckmann, S., Henderson, J. M., & Willett, F. R. (2025). Long-term unsupervised recalibration of cursor-based intracortical brain-computer interfaces using a hidden Markov model. *Nature Biomedical Engineering*. https://doi.org/10.1038/s41551-025-01536-z

[4] Tangermann, M., Müller-Putz, G. R., Aertsen, A., et al. (2012). Review of the BCI Competition IV. *Frontiers in Neuroscience*, 6, 55. https://doi.org/10.3389/fnins.2012.00055

[5] Barachant, A., Bonnet, S., Congedo, M., & Jutten, C. (2012). Multiclass brain–computer interface classification by Riemannian geometry. *IEEE Transactions on Biomedical Engineering*, 59(4), 920–928. https://doi.org/10.1109/TBME.2011.2172210

[6] Zanini, P., Congedo, M., Jutten, C., Said, S., & Berthoumieu, Y. (2018). Transfer learning: A Riemannian geometry framework with applications to brain–computer interfaces. *IEEE Transactions on Biomedical Engineering*, 65(5), 1107–1116.

[7] He, H., & Wu, D. (2020). Transfer learning for brain–computer interfaces: A Euclidean space data alignment approach. *IEEE Transactions on Biomedical Engineering*, 67(2), 399–410.

[8] Sun, B., & Saenko, K. (2016). Return of frustratingly easy domain adaptation. *Proceedings of the AAAI Conference on Artificial Intelligence*, 30(1), 2058–2065.

[9] Jayaram, V., & Barachant, A. (2018). MOABB: trustworthy algorithm benchmarking for BCIs. *Journal of Neural Engineering*, 15(6), 066011.

[10] Ledoit, O., & Wolf, M. (2004). A well-conditioned estimator for large-dimensional covariance matrices. *Journal of Multivariate Analysis*, 88(2), 365–411.

[11] FALCON H1 dataset. DANDI:000954 (draft). https://dandiarchive.org/dandiset/000954

[12] FALCON benchmark and challenge repository. https://github.com/snel-repo/falcon-challenge

[13] Ang, K. K., Chin, Z. Y., Zhang, H., & Guan, C. (2008). Filter bank common spatial pattern (FBCSP) in brain-computer interface. In *2008 IEEE International Joint Conference on Neural Networks (IEEE World Congress on Computational Intelligence)* (pp. 2390–2397).

[14] Zhou, B., Wu, X., Lv, Z., Zhang, L., & Guo, X. (2016). A fully automated trial selection method for optimization of motor imagery based brain-computer interface. *PLoS ONE*, 11(9), e0162657. https://doi.org/10.1371/journal.pone.0162657

---

### Draft notes (remove before submission)

- Fill author/affiliation/contact/contributions/competing interests.
- If target venue requires a specific format, convert to LaTeX/Word and move figures to the required format.
- H1 analysis scripts are included under `experiments/h1/`; verify DUA compliance before releasing any derivative features or raw data.
- Confirm journal citation details for references [1], [6], [7], and [9] against the target reference style.
