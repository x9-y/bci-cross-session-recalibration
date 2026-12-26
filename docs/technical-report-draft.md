# Label-Efficient Cross-Session Recalibration for Brain–Computer Interfaces: Riemannian Alignment and Output-Layer Calibration

**Working draft — not peer reviewed**  
**Version:** 0.2.3 · 2026-12-26

**Authors:** Bingqi Xiong (熊柄棋)  
**Affiliations:** Anxiang County Vocational Secondary School, Anxiang, Hunan, China  
**Correspondence:** 2182883968@qq.com  
**GitHub:** [x9-y](https://github.com/x9-y)

---

## Abstract

**Objective.** Cross-session non-stationarity is a major obstacle to reliable brain–computer interfaces (BCIs). We evaluate complementary recalibration strategies across scalp EEG motor-imagery datasets and a public intracortical BCI dataset, with an emphasis on how little target-session labelled data is needed.

**Methods.** On five public EEG datasets (BCI IV 2a, BNCI2015-001, BCI IV 2b, Zhou2016, and Kaya2018) we compared CSP+LDA with Euclidean alignment (EA), Riemannian alignment + tangent space (RA-TS), CORAL, and a 10% target-session labelled calibration. On FALCON H1 intracortical data (T5, Utah arrays, 7-D velocity) we evaluated EA, per-dimension output affine calibration, label-free output distribution alignment, and calibration-trial selection, and extended the analysis to multi-session source decoders, sequential online calibration, a source-prior causal streaming EA variant, meta-calibration, and shared-unit/gain-drift robustness. We also ran the official FALCON sklearn baseline on local minival.

**Results.** On EEG, RA-TS improved cross-session accuracy from 60.6% to 70.4% on BCI IV 2a, from 75.6% to 81.6% on BNCI2015-001, from 62.6% to 65.8% on BCI IV 2b, and from 67.2% to 79.3% on the fourth dataset Zhou2016. Adding 10% target-session labels further improved RA-TS to 75.2%, 83.4%, 68.9%, and 82.0%, respectively; a label-efficiency sweep showed that 5% target labels matched 10% on the original four datasets, and positive RA-TS/calibration gains persisted under alternative band-pass and epoch-window settings; CSP component count affected only the CSP comparison baseline. A fifth dataset, Kaya2018 (five cross-session participants, 1 s trials), reproduced the ordering: 43.2% baseline, 49.9% RA-TS, and 58.9% with 10% labels. On H1, under the official-style metric (full eval_mask, variance-weighted R²), raw cross-day decoding was severely negative (−1.71); EA reduced this to −0.60. Across all 13 held-in sessions (156 ordered cross-day pairs), 1/2/3/5 target trials raised raw R² from about −1.56 to +0.023/+0.051/+0.061/+0.067 (all 468/468 cases improved at each budget). With multi-session source decoders the gains persisted: leave-one-date-out baseline R² −0.011 improved to +0.114 with one target trial and +0.167 with five trials, and leave-one-session-out baseline 0.106 improved to 0.128 and 0.186. Calibration remained beneficial when up to 50% of units were removed at test time, and under shared unit loss and gain drift. A label-free meta-calibration model reached R² 0.138 versus −0.009 zero-shot. An exploratory MLP source decoder reached 0.161 zero-shot R² (Ridge −0.009) and 0.298 with three calibration trials, though its hyperparameters were tuned on held-in targets. An exploratory causal streaming EA variant reached 0.146/0.127 R² after a 500-bin burn-in (0.138/0.116 on the full eval_mask with raw warm-up), versus 0.114/−0.002 for raw. On the official EvalAI hidden test, the calibrated and base versions were essentially tied (Held Out R² 0.1266 vs 0.1261), so the held-in calibration gain did not transfer to the hidden held-out sessions. The official local minival baseline reached a Held In R² of 0.1937 ± 0.0405.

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
- **Kaya2018 [15]:** 7 participants, 3 motor-imagery classes (left hand, right hand, passive), 19 EEG channels, 200 Hz, 1 s trials, 3 sessions for five participants; chance 33%. Accessed through the NEMAR mirror (nm000137, task-imagery); subjects with only one session (1 and 4) and the two-class subject-6 session 0 are excluded from cross-session evaluation.

The original four datasets were loaded through MOABB [10]; Kaya2018 was loaded from the NEMAR BrainVision/BIDS mirror. Preprocessing: EEG channels only, common average reference, 8–30 Hz band-pass, resampling to 250 Hz, epochs from 0.5 to 3.5 s after cue (Kaya2018: 0 to 1.0 s because its trials are 1 s), event mapping. Each participant contributes all available ordered session pairs; scores are averaged over pairs, then over participants.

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
| Kaya2018 (3-class, 1 s) | 5 | 55.7 | 43.2 | 45.8 | 49.9 | **58.9** |

![Figure 1. BCI IV 2a within-session vs cross-session accuracy.](figures/eeg_bci_iv_2a_within_vs_cross.png)

- On BCI IV 2a, baseline accuracy dropped from 68.2% (within-session) to 60.6% (cross-session; paired t = 4.13, p = 0.0033; 8/9 participants lower). RA-TS reached 70.4% (p = 0.00035 vs baseline; 9/9 participants improved). RA-TS + 10% labels reached 75.2%, compared with 70.8% for RA-TS on the same test trials (p = 0.0023).
- On BNCI2015-001, RA-TS improved accuracy from 75.6% to 81.6% (p = 0.0019; 12/12 participants improved); RA-TS + 10% labels reached 83.4% (same-test no-label reference 80.8%).
- On BCI IV 2b, RA-TS improved accuracy from 62.6% to 65.8% (p = 0.017); RA-TS + 10% labels reached 68.9%. Participants 2, 3, and 6 were near chance, indicating low separability.
- On Zhou2016 (4 participants; preliminary), RA-TS improved accuracy from 67.2% to 79.3% (p = 0.029; all four participants improved), and RA-TS + 10% labels reached 82.0% (same-test no-label reference 76.7%; p = 0.011). The small sample limits inference.
- On Kaya2018 (5 cross-session participants; 1 s trials), RA-TS improved accuracy from 43.2% to 49.9% (p = 0.0069), and RA-TS + 10% labels reached 58.9% (same-test no-label reference 50.6%; p = 0.0059). This fifth dataset is exploratory and was not included in the multiple-comparison families.
- EA and CORAL were generally intermediate; 25% labels did not improve over 10%; naive high-confidence pseudo-labelling underperformed the baseline; active trial selection did not significantly help in the EEG setting.

**Target-label efficiency.** We additionally swept the fraction of target-session labels used for RA-TS calibration from 2.5% to 40% on the original four datasets (Table 2). Using 5% target labels matched 10% across all four (paired differences 0.04, −0.09, −0.22, and 0.46 percentage points; all p > 0.72). Even 2.5% of target labels—roughly 4–7 trials—was within 3.3 percentage points of 10% on all four. Increasing the budget to 40% did not improve performance consistently. Kaya2018 was evaluated at the 10% budget only.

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

All 468/468 (pair × seed) calibration cases improved for both raw and EA at every budget. Most of the gain was obtained by three trials; increasing from 3 to 5 trials added only +0.006 for raw and +0.005 for EA. This is the strongest support for output-layer calibration in the present study. It is still evidence from held-in cross-day pairs; the official EvalAI hidden test later showed essentially no calibration gain (Held Out R² 0.1266 vs 0.1261), consistent with the stricter held-out-calib proxy.

**One-trial selection under the official-style metric.** Across all 140 cross-day pairs, we evaluated which single target trial to label without using target labels (Table 5). For raw features, random trial choice gave R² = 0.018, the longest trial 0.024, and maximum predicted variance 0.026; oracle trial selection gave 0.048. For EA, random choice gave 0.012, maximum predicted variance 0.017, the longest trial 0.018, and the oracle 0.038. The best label-free heuristic gained only 0.5–0.8 percentage points over random, while the oracle gap remained 2.6–3.0 points. Selection helps modestly, but choosing the best calibration trial remains an open problem.

**Table 5. Selecting one target trial for calibration (all 140 cross-day pairs, official-style variance-weighted R²).**

| Feature space | Random trial | Longest trial | Max predicted variance | Oracle (uses labels) |
|---|---:|---:|---:|---:|
| Raw | 0.018 | 0.024 | **0.026** | 0.048 |
| EA | 0.012 | **0.018** | 0.017 | 0.038 |

**Multi-session source decoders.** The official FALCON baseline is trained on all held-in sessions, so we repeated the official-style calibration test using multi-session source decoders (Table 6, Figure 5). For each held-in target session, we trained Ridge on either all other 12 sessions (**leave-one-session-out**) or all sessions from other recording dates (**leave-one-date-out**); we then calibrated on 1/2/3/5 target trials (3 seeds, 39 target × seed cases per budget) and evaluated on the remaining target `eval_mask` bins.

**Table 6. FALCON H1 multi-session source calibration (13 held-in targets; official-style variance-weighted R²).**

| Source protocol | Zero-shot | +1 target trial | +2 target trials | +3 target trials | +5 target trials |
|---|---:|---:|---:|---:|---:|
| Leave-one-session-out | 0.106 | 0.128 | 0.162 | 0.177 | **0.186** |
| Leave-one-date-out | −0.011 | 0.114 | 0.145 | 0.160 | **0.167** |

Calibration improved 27/39, 36/39, 38/39, and 39/39 target × seed cases for leave-one-session-out at 1/2/3/5 trials, and 39/39 at every budget for leave-one-date-out. Target-level paired tests (n = 13) were significant for every budget (leave-one-session-out p = 0.045, 1.1 × 10⁻⁵, 1.1 × 10⁻⁷, 1.6 × 10⁻⁶; leave-one-date-out all p < 1.4 × 10⁻⁸). The multi-session baseline is much stronger than the single-session source baseline, yet 1–3 target trials still add consistent gains. The harder leave-one-date-out condition—where no same-day session is available—shows the largest benefit.

![Figure 5. FALCON H1 multi-session source calibration under the official-style metric.](figures/h1_multisession_calibration.png)

**Sequential online calibration.** We next simulated a deployment-like sequence in which target trials arrive one by one in random order (5 permutations per target) and the affine calibration is refitted after each newly labelled trial. Table 7 and Figure 6 show the resulting online curves with multi-session source decoders. For leave-one-session-out, mean R² increased from 0.131 after one trial to 0.168 after two and 0.186 after five; for leave-one-date-out it increased from 0.116 to 0.150 and 0.167. Target-level paired tests (n = 13) were significant at every step (leave-one-session-out p = 0.014, 9.0 × 10⁻⁷, 8.8 × 10⁻⁷, 4.9 × 10⁻⁸; leave-one-date-out all p < 3.9 × 10⁻⁹). Most of the online gain was again obtained by two to three trials, and sequential trial accumulation did not degrade performance on average.

**Table 7. Sequential online calibration with multi-session source decoders (mean official-style R²; 13 targets × 5 permutations).**

| Source protocol | +1 trial | +2 trials | +3 trials | +5 trials |
|---|---:|---:|---:|---:|
| Leave-one-session-out | 0.131 | 0.168 | 0.175 | **0.186** |
| Leave-one-date-out | 0.116 | 0.150 | 0.157 | **0.167** |

![Figure 6. Sequential online calibration with multi-session source decoders.](figures/h1_online_calibration.png)

**Meta-calibration across sessions.** We tested whether calibration parameters can be transferred without target-session labels. With leave-one-date-out source models, we built label-free features from differences between target and source prediction mean/std and trained a Ridge meta-model on other dates to predict the 14 diagonal affine parameters. Trained and evaluated with leave-one-date-out dates, the meta-model reached R² = 0.138 versus −0.009 for zero-shot; a global affine prior (mean calibration of other dates) reached 0.137. Target-specific calibration reached 0.114 with one trial, 0.158 with three, and 0.164 with five; the full-target oracle was 0.185. Meta-calibration therefore gives a label-free gain comparable to one-to-two target trials, but nearly all of it comes from the global affine prior rather than the shift features. This is exploratory (13 targets, 6 dates) and needs independent validation.

**Causal streaming EA (exploratory).** Full EA uses all target bins, so it is transductive. A naive causal version that estimated target whitening from a burn-in block and then updated the running covariance in 100-bin blocks performed far worse than raw and full EA on the common post-burn-in `eval_mask` subset (Table 8), likely because 176-dimensional covariance estimates from 250–500 bins are very noisy. We therefore tested a stabilized variant that blends the target running covariance with a pooled raw source covariance:

```
C_aug = (1 − λ) C_target + λ C_source
```

with λ=0.75 the best compromise. On the same post-500-bin subset, this causal variant reached R² = 0.146 (leave-one-session-out) and 0.127 (leave-one-date-out), exceeding raw (0.114/−0.002) and full transductive EA (0.094/0.066); target-level paired tests vs raw were p = 4.0×10⁻⁶ and 4.4×10⁻¹⁰, and vs full EA p = 7.4×10⁻⁹ and 2.0×10⁻⁹. λ=0.75 and 0.9 were statistically indistinguishable; λ=1.0 (source covariance only, no target covariance) dropped to 0.142/0.116, indicating that both the source prior and some target covariance adaptation contribute. This is an exploratory result with a 500-bin burn-in and λ selected on the same 13 held-in targets; external validation is still required.

**Table 8. Causal streaming EA exploratory comparison (R² on the common post-500-bin eval_mask subset; 13 targets).**

| Source protocol | Raw | Full EA | Naive causal EA | Source-prior λ=0.5 | Source-prior λ=0.75 | Source-prior λ=0.9 |
|---|---:|---:|---:|---:|---:|---:|
| Leave-one-session-out | 0.114 | 0.094 | −0.277 | 0.130 | **0.146** | 0.147 |
| Leave-one-date-out | −0.002 | 0.066 | −0.309 | 0.110 | **0.127** | 0.126 |

**Burn-in and full-eval validation.** With the source-prior λ=0.75 variant, post-burn-in R² was stable across burn-ins of 250/500/1000 bins: 0.145/0.146/0.152 for leave-one-session-out and 0.125/0.127/0.132 for leave-one-date-out. To cover the warm-up period, we used the raw model's predictions for the first B bins and switched to causal EA afterwards; this hybrid gave full eval_mask R² = 0.138/0.139/0.138 (LOSO) and 0.116/0.114/0.108 (LODO) at B=250/500/1000, compared with raw full-eval 0.108/−0.009 and full transductive EA 0.090/0.062. The source-prior causal variant therefore remains stronger on the full eval_mask with raw warm-up, but these results are exploratory and tuned on the same 13 targets.

**Label-free output alignment under the official metric.** With multi-session source decoders, matching target prediction mean/std to source-prediction mean/std changed official R² from 0.108 to 0.067 (LOSO; 0/39 target cases improved) and from −0.009 to +0.028 (LODO; 39/39 improved). Matching to source true velocity statistics was much worse (−0.658/−0.718). After one supervised calibration trial, label-free alignment plus calibration gave numerically identical results to raw plus calibration (0.128 LOSO, 0.114 LODO), confirming that affine output alignment is absorbed by supervised diagonal calibration. Label-free alignment is therefore not a free improvement: it helps when the zero-shot baseline is severely mis-scaled (LODO) but can hurt a stronger baseline (LOSO).

**Robustness to missing units.** We simulated test-time loss of recorded units by replacing a fraction p of target-session features with the source training mean, which becomes a neutral zero after source standardization; source decoders were still trained on all units. For p=0, 10, 20, 30, and 50%, we tested five random dropout masks (for p>0), three target-label seeds, and 1 or 3 target trials (Table 9, Figure 7). At 50% dropout, leave-one-session-out zero-shot R² fell from 0.106 to 0.012 and leave-one-date-out from −0.011 to −0.044, while 3-trial calibration still reached 0.086 and 0.077. Calibration gains remained positive at every dropout level: at 3 trials, gains were 6.3–7.9 percentage points for leave-one-session-out and 12.1–17.3 points for leave-one-date-out. Target-level paired tests were significant for every non-zero dropout level at 3 trials; at 1 trial, leave-one-session-out at 30% dropout was the only non-significant case (p=0.066).

**Table 9. H1 robustness to missing units (test-time unit dropout; mean official-style R²; 13 targets).**

| Target units dropped | LOSO zero-shot | LOSO +1 | LOSO +3 | LODO zero-shot | LODO +1 | LODO +3 |
|---|---:|---:|---:|---:|---:|---:|
| 0% | 0.106 | 0.128 | 0.176 | −0.011 | 0.114 | 0.158 |
| 10% | 0.088 | 0.114 | 0.165 | −0.014 | 0.101 | 0.147 |
| 20% | 0.087 | 0.102 | 0.151 | 0.005 | 0.089 | 0.135 |
| 30% | 0.077 | 0.094 | 0.139 | 0.005 | 0.084 | 0.126 |
| 50% | 0.012 | 0.046 | 0.086 | −0.041 | 0.039 | 0.077 |

![Figure 7. H1 output calibration robustness to test-time unit dropout.](figures/h1_unit_dropout.png)

**Shared unit loss and gain drift.** We additionally simulated two more realistic hardware-drift scenarios. In shared unit loss, the same random subset of units was removed from both source training and target testing, and source decoders were retrained; with 25%/50% of units dropped, leave-one-session-out zero-shot R² was 0.073/0.037 and 3-trial calibrated R² was 0.142/0.096; leave-one-date-out zero-shot was −0.048/−0.070 and calibrated 0.126/0.084. Under per-unit multiplicative gain drift (log-normal σ=0.1/0.2/0.3), leave-one-session-out zero-shot R² dropped to 0.051/−0.117/−0.434 but 3-trial calibration restored 0.175/0.170/0.162; leave-one-date-out zero-shot was −0.077/−0.259/−0.594 and calibrated 0.157/0.153/0.146. Output calibration therefore remains effective even under substantial hardware gain drift.

As a held-out proxy, we also ran cross-file output calibration on the 14 held-out-calib sessions: for each date with two files, calibrate on one file and test on the other, both directions (14 folds). With the official-style variance-weighted R² on the full `eval_mask`, mean R² was 0.104 (base) and 0.102 (calibrated), i.e. no average improvement. In-sample calibration on the same held-out files raised the official held-out proxy from 0.1045 to 0.1151, but that is not a held-out validation. Earlier analyses that excluded still bins and averaged per-dimension R² gave a different, more positive picture; those metrics are not the official FALCON metric. More conservative variants (per-file intercept 0.1046, global affine 0.1053, global intercept 0.1048, 50% shrinkage 0.1056) differed only negligibly from base 0.1040. The official EvalAI hidden test subsequently confirmed no meaningful calibration gain (see below), and we stopped further calibration tuning.

### 5.3 Official local FALCON baseline

Running the official sklearn sample decoder on the local minival split gave:

- **Held In R² Mean: 0.1937 ± 0.0405**
- Normalized Latency: 0.1010
- Official training CV Fit score: 0.19

This baseline is not directly comparable to the self-built within-session R² ≈ 0.54 or to our cross-session analyses. It confirms that the official local evaluation path works and provides a reference point for future custom-decoder submissions.

As an integration check, we implemented a minimal custom decoder that precomputes predictions for local minival files and serves them through the official `BCIDecoder` interface. Raw predictions scored 0.1403 and raw + label-free output alignment scored 0.1017 Held In R², both below the official sklearn baseline (0.1937). This adapter is offline/transductive and is not a valid streaming leaderboard submission; it is included only to verify interface compatibility and does not test the few-shot calibration methods on a hidden test set.

To probe held-out generalization, we additionally evaluated all 14 held-out-calib sessions (3 trials each) as a local held-out proxy. The official sklearn baseline reached Held Out R² = 0.1045 ± 0.0268 (normalized latency 0.0960), lower than on local minival. The minimal custom decoder scored −0.2943 (raw) and −0.1527 (raw + label-free output alignment). These sessions are intended for few-shot calibration and are very short; this proxy is not a substitute for the hidden test and should be interpreted cautiously.

**Official EvalAI hidden test (2026-12-26).** We submitted both the calibrated (`falcon-h1-fewshot`, ID 592674) and base (`falcon-h1-base`, ID 592676) H1 images to the official FALCON test phase (challenge 2319, test split H1). The minival Docker run matched EvalAI's minival score (local Held In R² 0.193676 vs remote 0.193678), confirming the integration. On the hidden test, the calibrated image reached Held Out R² = 0.1266 ± 0.0251, Held In R² = 0.1709 ± 0.0258, and normalized latency 0.1987; the base image reached Held Out R² = 0.1261 ± 0.0221, Held In R² = 0.1709 ± 0.0258, and latency 0.1683. The calibrated-minus-base difference on Held Out R² was only +0.0005. Per-session output calibration therefore did **not** improve official hidden held-out performance; the held-in calibration gains did not transfer. The official scores are recorded in `results/h1_official_metric/evalai_hidden_test.json`.

### 5.4 Participant-level drift and calibration benefit

Across 34 participants from the original four EEG datasets, we examined whether participants with larger cross-session drift also showed larger calibration benefits. Drift was defined as within-session accuracy minus cross-session baseline accuracy; calibration benefit was RA-TS + 10% labels minus RA-TS without labels on the same test trials. The two were positively associated (Spearman ρ = 0.51, p = 0.002, n = 34; Figure 4). The association persisted after centering each variable within dataset (ρ = 0.36, p = 0.039) and after partialling out baseline accuracy (r = 0.48, p = 0.004). However, per-dataset correlations were not individually significant, and the dataset-centered association weakened after excluding the four Zhou2016 participants (ρ = 0.30, p = 0.10). This is an exploratory observation that target-label calibration may be most helpful for participants whose cross-session drop is larger; it needs confirmation in larger, pre-specified cohorts. We did not interpret the correlation between drift and baseline-referenced RA-TS gain because both quantities share the baseline accuracy term.

![Figure 4. Participant-level cross-session drift versus calibration benefit across the original four EEG datasets.](figures/eeg_drift_vs_calibration_gain.png)

### 5.5 EEG preprocessing sensitivity

We repeated the original four-dataset evaluation under alternative band-pass and epoch windows: 4–40 Hz, 0.2–2.8 s, and their combination, compared with the default 8–30 Hz and 0.5–3.5 s (Table 10). Absolute accuracies decreased under the wider band and shorter window, but the method ordering was unchanged: RA-TS improved over baseline and 10% target labels improved over RA-TS in all 16 configuration × dataset combinations. RA-TS gains ranged from 2.6 to 14.0 percentage points and calibration gains from 1.4 to 4.9 points.

**Table 10. EEG preprocessing sensitivity: RA-TS gain over baseline / calibration gain over RA-TS (percentage points).**

| Configuration | BCI IV 2a | BNCI2015-001 | BCI IV 2b | Zhou2016 |
|---|---:|---:|---:|---:|
| 8–30 Hz, 0.5–3.5 s (default) | 9.8 / 4.9 | 6.0 / 1.8 | 3.2 / 3.2 | 12.2 / 2.6 |
| 4–40 Hz, 0.5–3.5 s | 10.4 / 4.0 | 6.1 / 2.5 | 3.4 / 3.3 | 13.9 / 3.6 |
| 8–30 Hz, 0.2–2.8 s | 10.6 / 2.4 | 5.0 / 1.4 | 2.6 / 2.1 | 14.0 / 1.9 |
| 4–40 Hz, 0.2–2.8 s | 10.2 / 4.2 | 6.1 / 2.8 | 3.1 / 2.1 | 13.4 / 4.2 |

**CSP component count.** We also varied the number of CSP components (4, 8, 12) for the CSP+LDA baseline and CSP+10%-label calibration. CSP performance generally improved with more components on BCI IV 2a (baseline 58.1/60.6/60.5%; calibrated 63.0/69.7/71.1% for 4/8/12), BNCI2015-001 (72.0/75.6/76.4%; 74.3/80.1/81.7%), and Zhou2016 (66.6/67.2/68.5%; 70.3/79.9/78.5%; CSP calibration peaked at 8). BCI IV 2b has only 3 EEG channels, so all requested component counts were clamped to 3 and results were identical. RA-TS does not use CSP components, so this sensitivity affects only the CSP comparison baseline.

### 5.6 Statistical robustness

We complemented the main analyses with paired tests on subject/target-level means, Holm–Bonferroni correction within pre-defined families, 10,000-resample paired bootstrap 95% confidence intervals, and paired Cohen's d_z (Table 11). For the 8 EEG core comparisons on the original four datasets (baseline→RA-TS and same-test RA-TS→+10% labels across four datasets), all Holm-adjusted p-values were ≤0.0395, all bootstrap CIs excluded zero, and |d_z| ranged from 0.96 to 2.82. The 5% vs 10% label-efficiency tests were not statistically distinguishable (all p_holm = 1.0; bootstrap CIs spanned zero from −1.83 to +2.07 pp); this is evidence of no detected difference in this small sample, not proof of equivalence. All 8 multi-session H1 calibration tests and all 8 online H1 tests remained significant after Holm correction (maximum p_holm = 0.045 and 0.014, respectively; all CIs excluded zero).

**Table 11. Statistical robustness summary.**

| Family (number of tests) | max Holm-adjusted p | Bootstrap 95% CI range (pp) | Cohen's d_z range | CIs crossing zero |
|---|---:|---:|---:|---:|
| EEG core (8) | 0.0395 | 0.67 to 17.12 | 0.96 to 2.82 | 0/8 |
| EEG label efficiency, 5% vs 10% (4) | 1.00 | −1.83 to 2.07 | −0.09 to 0.20 | 4/4 |
| H1 multi-session calibration (8) | 0.0447 | 0.45 to 19.77 | 0.62 to 4.55 | 0/8 |
| H1 online calibration (8) | 0.0140 | 0.79 to 19.08 | 0.80 to 6.45 | 0/8 |

### 5.7 Nonlinear decoders (exploratory)

We compared the linear Ridge source decoder with an MLP and Nystroem-RBF Ridge under the same LODO multi-session protocol (13 targets; official-style metric; 3 seeds for 1/3-trial calibration). Zero-shot R² was −0.009 for Ridge, 0.161 for MLP, and 0.166 for Nystroem-Ridge (Table 12). MLP improved over Ridge on 12/13 targets; Nystroem-Ridge on 13/13. Output calibration remained effective for MLP: 1/3-trial R² was 0.230/0.298, versus 0.114/0.160 for Ridge; calibration improved MLP on 29/39 target-seed cases at 1 trial and 39/39 at 3 trials. Nystroem-Ridge had a strong zero-shot baseline but little headroom for calibration (0.126/0.177). These hyperparameters were selected on a small exploratory sweep over three held-in targets, without nested CV, so the nonlinear numbers are optimistic and must be validated externally.

**Table 12. Nonlinear H1 decoder comparison (LODO; mean official-style R²; 13 targets).**

| Model | Zero-shot full eval_mask | +1 trial | +3 trials |
|---|---:|---:|---:|
| Ridge (linear baseline) | −0.009 | 0.114 | 0.160 |
| MLP (128, 64) | 0.161 | 0.230 | 0.298 |
| Nystroem-RBF Ridge | 0.166 | 0.126 | 0.177 |

## 6. Discussion

**Alignment helps, but output calibration is more label-efficient.** In EEG, RA-TS was the strongest label-free method and 10% target labels added a further gain. In H1, EA reduced severe negative transfer, but even after EA R² remained negative on average. A simple diagonal affine calibration on 1–5 target trials produced the largest and most consistent improvement per label, with most of the gain by three trials. Calibration gains persisted when the source decoder was trained on other held-in sessions or other dates, indicating that the effect is not an artifact of single-session source training. This suggests that cross-session degradation has at least two components: changes in feature distributions (addressed by alignment) and systematic shifts in the decoder's output scale/offset (addressed by output calibration). The former can be attacked without target labels; the latter benefits substantially from even a few labelled trials.

**Simple baselines matter.** Label-free output alignment is effectively a diagonal affine map; when target labels are available, supervised diagonal affine calibration subsumes it. This is a useful negative result for method stacking: the benefit is not additive. Similarly, full 7×7 output calibration overfit in small samples; low-parameter calibration was more robust.

**Trial selection matters only modestly.** Under the official-style metric with a one-trial budget, the best label-free heuristic (maximum predicted variance for raw; longest trial for EA) gave R² 0.026/0.018 versus 0.018/0.012 for random choice; the oracle reached 0.048/0.038. Simple heuristics can help a little, but selecting the right calibration trial remains an open problem. The effective label budget is not just the number of trials but also how representative the chosen trial is.

**Limits of purely computational work.** The public FALCON H1 data are limited; we accessed the official hidden test through EvalAI, but it remains a fixed benchmark without per-session error analysis in this study. The long-term BrainGate analysis shows that electrode yield and tuning changes are not just statistical artefacts; hardware and clinical factors remain central [2]. Wilson et al. argue that task-level target inference, rather than distribution matching alone, is necessary for long-term unsupervised recalibration [3]. Our results are consistent with that boundary: simple alignment and output calibration reduce the damage, but they do not solve long-term non-stationarity.

**What would count as a meaningful next step.** A retrospective analysis on independent longitudinal intracortical data, with pre-specified endpoints and calibration budgets, would test whether these gains transfer. If they do, a prospective online recalibration study would be the next appropriate stage. Only after such external validation would claims about practical long-term BCI use be justified.

## 7. Limitations

- This is an exploratory working draft; analyses were not pre-registered and involve multiple comparisons.
- The EEG results use simple classifiers; preprocessing sensitivity was tested separately and is not a state-of-the-art benchmark.
- The FALCON H1 calibration gains are from held-in cross-day pairs (13 sessions, 156 ordered pairs, three seeds). The official EvalAI hidden test showed no meaningful gain over the uncalibrated base (Held Out R² 0.1266 vs 0.1261).
- The official hidden test was accessed on 2026-12-26; its Held In R² (0.1709) is lower than local minival (0.1937), so the two protocols are not interchangeable.
- The local held-out-calibration sessions have only 3 trials, making local split evaluation unreliable and full-session proxy results exploratory.
- The official local minival baseline was run in an offline environment with a minimal numpy compatibility layer for a few torch utilities; it is not a leaderboard submission.
- Nonlinear H1 decoders were exploratory and their hyperparameters were selected on held-in targets without nested CV; task-level target inference and closed-loop adaptation remain future work.
- The causal streaming EA result is exploratory: it uses a 500-bin burn-in, and λ was selected on the same 13 held-in targets; it needs external validation.
- The unit-dropout experiment simulates missing units by replacing target features with the source mean; real electrode loss may differ in its spatial and temporal structure.
- The meta-calibration analysis uses 13 targets and 6 dates; most of its label-free gain comes from the global affine prior.
- FALCON H2 was not analysed: only 1 of 21 held-in-minival files was available locally, and the H2 sequence-decoding task has a different metric and decoder stack.
- The data are from a small number of participants and do not support general claims beyond the evaluated decoding metrics.

## 8. Conclusion

Across scalp EEG and preliminary intracortical analyses, cross-session drift is substantial and cannot be removed by a single unsupervised alignment step. A practical, label-efficient package is: (i) an alignment method such as RA-TS or EA, and (ii) a low-parameter output affine calibration when a small number of target labels are available. On scalp EEG, 5% target labels matched 10% across the original four datasets, and the ordering replicated in a fifth dataset (Kaya2018). On FALCON H1 held-in cross-day pairs, one to five target trials produced a large improvement under the official-style metric, with most of the gain already obtained by three trials; these gains persisted with multi-session source decoders. However, on the official EvalAI hidden test the calibrated and base versions were essentially tied (Held Out R² 0.1266 vs 0.1261), so the calibration benefit did not transfer to hidden held-out sessions. Absolute performance remains limited. Progress toward reliable long-term BCI use will require external longitudinal validation, task-level adaptation, and hardware improvements — not only more public-data tuning.

---

## Data and code availability

- EEG benchmark code, tests, example results, and collaboration materials: https://github.com/x9-y/bci-cross-session-recalibration (release v0.2.3).
- EEG datasets are public and downloaded through MOABB/NEMAR under their original licenses.
- FALCON H1 data are available from DANDI:000954 under a Data Use Agreement and are not redistributed here. FALCON H1 analysis scripts are included under `experiments/h1/`; raw data and feature caches are not redistributed.
- A streaming H1 submission implementation and Dockerfile are included under `submission/h1_fewshot/`; model weights and calibration assets are not included in the public repository.
- Official FALCON code and sample decoder: [falcon-challenge repository](https://github.com/snel-repo/falcon-challenge).

## Ethics statement

This is secondary analysis of public/anonymized neural data and computational methods development. It is not a clinical study or medical device. No new human participants were recruited. Any prospective clinical study would require institutional ethics approval and appropriate data-use agreements.

## Author contributions

**Bingqi Xiong:** conceptualization, data curation, formal analysis, software, writing — original draft, writing — review & editing.

## Competing interests

The author declares no competing interests.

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

[15] Kaya, M., Binli, M. K., Ozbay, E., Yanar, H., & Mishchenko, Y. (2018). A large electroencephalographic motor imagery dataset for electroencephalographic brain computer interfaces. *Scientific Data*, 5, 180211. https://doi.org/10.1038/sdata.2018.211

---

### Draft notes (remove before submission)

- Fill author/affiliation/contact/contributions/competing interests.
- If target venue requires a specific format, convert to LaTeX/Word and move figures to the required format.
- H1 analysis scripts are included under `experiments/h1/`; verify DUA compliance before releasing any derivative features or raw data.
- Confirm journal citation details for references [1], [6], [7], and [9] against the target reference style.
