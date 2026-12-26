# Results summary

> Most numbers are from exploratory analyses; section 2.4 reports official EvalAI test-phase scores. None are clinical claims.

## 1. Scalp EEG cross-session drift

Five public datasets: the original four MOABB datasets plus Kaya2018 (NEMAR nm000137, task-imagery), with CSP+LDA / Riemannian classifiers. Kaya2018 has five participants with multiple sessions (subjects 1 and 4 are single-session; subject 6 session 0 lacks passive trials and is excluded); its 1 s trials require a shorter epoch.

| Dataset | Subjects | Within-session | Baseline | EA | RA-TS | RA-TS + 10% labels |
|---|---:|---:|---:|---:|---:|---:|
| BCI IV 2a (4-class MI) | 9 | 68.2% | 60.6% | 63.7% | 70.4% | **75.2%** |
| BNCI2015-001 (2-class MI) | 12 | 81.4% | 75.6% | 78.8% | 81.6% | **83.4%** |
| BCI IV 2b (2-class MI) | 9 | 67.0% | 62.6% | 64.3% | 65.8% | **68.9%** |
| Zhou2016 (3-class MI) | 4 | 80.0% | 67.2% | 75.2% | 79.3% | **82.0%** |
| Kaya2018 (3-class MI, 1 s) | 5 | 55.7% | 43.2% | 45.8% | 49.9% | **58.9%** |

Key comparisons:

- BCI IV 2a: baseline → RA-TS: 60.6% → 70.4% (p ≈ 0.00035; 9/9 subjects improved).
  RA-TS + 10% target labels: 75.2% vs 70.8% for RA-TS on the same test trials (p ≈ 0.0023).
- BNCI2015-001: baseline → RA-TS: 75.6% → 81.6% (p ≈ 0.0019; 12/12 improved).
  RA-TS + 10% labels: 83.4% (same-test RA-TS no-label: 80.8%).
- BCI IV 2b: baseline → RA-TS: 62.6% → 65.8% (p ≈ 0.017); RA-TS + 10% labels: 68.9%.
- Zhou2016: baseline → RA-TS: 67.2% → 79.3% (p ≈ 0.029; 4/4 participants improved); RA-TS + 10% labels: 82.0% vs 76.7% same-test no-label (p ≈ 0.011). Small n = 4; preliminary.
- Kaya2018: baseline → RA-TS: 43.2% → 49.9% (6.8 pp; paired p ≈ 0.0069; 5 cross-session participants); RA-TS + 10% labels: 58.9% vs 50.6% same-test no-label (8.3 pp; p ≈ 0.0059). Small n = 5; exploratory and not part of the multiple-comparison family.
- EA is generally smaller and less stable than RA-TS; CORAL is intermediate.
- Naive high-confidence pseudo-labelling of top-30 trials underperformed the baseline.
- Active trial selection did not significantly outperform random trial selection in the 2a experiment.
- More labels (25%) did not improve over 10% for RA-TS.

**Target-label efficiency sweep (RA-TS).** Mean cross-session accuracy (%) with different fractions of target-session labels used for calibration (3 seeds, ordered session pairs):

| Dataset | 2.5% | 5% | 10% | 20% | 40% |
|---|---:|---:|---:|---:|---:|
| BCI IV 2a (4-class) | 74.3 | 75.2 | 75.2 | 75.0 | 73.9 |
| BNCI2015-001 (2-class) | 84.8 | 83.5 | 83.4 | 83.5 | 84.0 |
| BCI IV 2b (2-class) | 66.5 | 69.2 | 68.9 | 68.0 | 67.0 |
| Zhou2016 (3-class) | 78.7 | 81.5 | 82.0 | 82.5 | 84.1 |

Using 5% target labels matched 10% on the original four datasets (paired differences: 0.04 pp, −0.09 pp, −0.22 pp, 0.46 pp; all p > 0.72). Even 2.5% (roughly 4–7 target trials) was within 3.3 pp of 10%; increasing to 40% did not help consistently. This supports a practical recipe of around 5% target-session labels. Kaya2018 was evaluated only at the 10% budget.

![Target-label efficiency curve](figures/eeg_label_efficiency.png)

**Preprocessing sensitivity.** RA-TS gain over baseline / calibration gain over RA-TS (percentage points) under alternative filters and epoch windows:

| Configuration | BCI IV 2a | BNCI2015-001 | BCI IV 2b | Zhou2016 |
|---|---:|---:|---:|---:|
| 8–30 Hz, 0.5–3.5 s (default) | 9.8 / 4.9 | 6.0 / 1.8 | 3.2 / 3.2 | 12.2 / 2.6 |
| 4–40 Hz, 0.5–3.5 s | 10.4 / 4.0 | 6.1 / 2.5 | 3.4 / 3.3 | 13.9 / 3.6 |
| 8–30 Hz, 0.2–2.8 s | 10.6 / 2.4 | 5.0 / 1.4 | 2.6 / 2.1 | 14.0 / 1.9 |
| 4–40 Hz, 0.2–2.8 s | 10.2 / 4.2 | 6.1 / 2.8 | 3.1 / 2.1 | 13.4 / 4.2 |

All 16 configuration × dataset combinations remained positive. Absolute accuracy decreased under the wider band and shorter window, but the method ordering did not change.

**CSP component count.** CSP+LDA baseline / CSP + 10% labels (%) for 4/8/12 components: BCI IV 2a 58.1/60.6/60.5 and 63.0/69.7/71.1; BNCI2015-001 72.0/75.6/76.4 and 74.3/80.1/81.7; Zhou2016 66.6/67.2/68.5 and 70.3/79.9/78.5. BCI IV 2b has only 3 EEG channels, so all counts clamp to 3. RA-TS is CSP-free and unchanged by this factor.

**Statistical robustness.** Paired tests on subject/target-level means with Holm–Bonferroni correction, 10,000-resample bootstrap 95% CIs, and Cohen's d_z:

- All 8 EEG core comparisons remained significant after Holm correction (max p_holm = 0.0395; all CIs excluded 0; |d_z| 0.96–2.82).
- The 5% vs 10% label-efficiency tests were not statistically distinguishable (all p_holm = 1.0; CIs −1.83 to +2.07 pp), which is absence of evidence for a difference, not proof of equivalence.
- All 8 multi-session H1 and all 8 online H1 calibration tests remained significant after Holm correction (max p_holm = 0.045 and 0.014; all CIs excluded 0).

Caveats: simple classifiers, public data, per-subject averages; preprocessing sensitivity varied band-pass/window and CSP components separately rather than in a full factorial design; Zhou2016 has only 4 participants and Kaya2018 has 5 cross-session participants with 1 s trials; not a state-of-the-art comparison.

### 1.1 Participant-level drift and calibration benefit (exploratory)

Across 34 participants from the original four datasets, larger cross-session drift (within-session minus baseline accuracy) was associated with a larger calibration benefit (RA-TS + 10% labels minus RA-TS on the same test trials): Spearman ρ = 0.51, p = 0.002. The association remained after dataset-centering (ρ = 0.36, p = 0.039) and after partialling out baseline accuracy (r = 0.48, p = 0.004), but it weakened after excluding the four Zhou2016 participants (dataset-centered ρ = 0.30, p = 0.10), and per-dataset correlations were not individually significant. Treat this as exploratory; it suggests calibration may be most useful for participants with larger drift. See `results/eeg_drift_vs_gain/` and Figure 4 in the draft.

## 2. Invasive FALCON H1 (draft data)

FALCON H1: T5 participant, two 96-channel Utah arrays, 176 sorted units, 7-D velocity, 20 ms bins. Data are under a Data Use Agreement and are not redistributed.

### 2.1 Self-built cross-session analysis

All 13 held-in-calib sessions, 156 ordered session pairs:

- within-session random 80/20: R² ≈ 0.54 (optimistic reference);
- cross-day raw: −0.729 ± 0.620 (140/140 pairs negative);
- cross-day EA: −0.111 ± 0.084 (EA improved 139/140 pairs);
- all cross-session: raw −0.650, EA −0.099.

Re-evaluating the same 140 cross-day pairs with the official-style metric (full `eval_mask`, variance-weighted R²) gives raw **−1.711 ± 1.539** and EA **−0.604 ± 0.180**. Absolute values are much lower than the moving-bin diagnostic values above; EA still provides a large improvement.

### 2.2 Label-efficient output calibration (6 sessions, 30 ordered cross-day pairs, 3 seeds)

A per-dimension affine calibration (14 parameters: 7 scales + 7 intercepts) fitted on k target trials:

| Feature space | Zero-shot | +1 target trial | +3 target trials |
|---|---:|---:|---:|
| raw | −0.607 | −0.011 | +0.072 |
| EA | −0.084 | −0.013 | +0.064 |

- Retraining the full decoder with target trials mixed into source was less effective; simple output calibration is more label-efficient.
- A full 7×7 output linear map overfit with 1–3 trials; diagonal affine was better.
- Label-free output distribution alignment to the source model's prediction distribution improved raw from −0.604 to −0.060, but not to positive; alignment to source true velocities was worse.
- Choosing the longest target trial for 1-trial calibration improved raw from −0.016 (random expectation) to +0.033; oracle trial selection gave ≈ +0.053.
- Applying label-free output alignment before supervised affine calibration gave numerically identical results to supervised affine calibration alone; the former is absorbed by the latter.
- Held-out local splits are unreliable: each public held-out-calib session has only 3 trials, and mean R² was highly unstable.

**Official-metric re-evaluation.** Re-running the calibration experiment with the full `eval_mask` and variance-weighted R² on all 13 held-in sessions (156 ordered cross-day pairs, 3 seeds) gives a strong positive result:

| Feature space | +1 trial | +2 trials | +3 trials | +5 trials |
|---|---:|---:|---:|---:|
| raw | +0.023 | +0.051 | +0.061 | **+0.067** |
| EA | +0.017 | +0.040 | +0.050 | **+0.055** |

All 468/468 (pair × seed) calibration cases improved for both raw and EA at every budget. Most of the gain was obtained by 3 trials; 5 trials added only +0.006 (raw) and +0.005 (EA). This is held-in cross-day evidence under the official-style metric; the stricter held-out-calib cross-file test below did not show a gain, so hidden-test validation is still required.

**Multi-session source decoders.** Because the official H1 baseline is trained on all held-in sessions, we repeated calibration with leave-one-session-out and leave-one-date-out source training (13 targets, 3 seeds; Table 6):

| Source protocol | Zero-shot | +1 trial | +2 trials | +3 trials | +5 trials |
|---|---:|---:|---:|---:|---:|
| Leave-one-session-out | 0.106 | 0.128 | 0.162 | 0.177 | **0.186** |
| Leave-one-date-out | −0.011 | 0.114 | 0.145 | 0.160 | **0.167** |

All 39/39 target × seed cases improved for leave-one-date-out at every budget; leave-one-session-out improved 27/39, 36/39, 38/39, and 39/39 at 1/2/3/5 trials. Target-level paired tests (n = 13) were significant across budgets (leave-one-session-out p ≤ 0.045; leave-one-date-out all p < 1.4 × 10⁻⁸).

**Test-time unit dropout.** Replacing 10–50% of target-session units with the source training mean reduced zero-shot R² but did not eliminate calibration gains. At 50% dropout, leave-one-session-out zero-shot R² fell from 0.106 to 0.012 and 3-trial calibration reached 0.086; leave-one-date-out fell from −0.011 to −0.044 and calibrated to 0.077. At 3 trials, gains were 6.3–7.9 pp (LOSO) and 12.1–17.3 pp (LODO) across dropout levels.

**More realistic hardware drift.** In shared unit loss, the same units were removed from source training and target testing, and source models were retrained. With 25%/50% units dropped, 3-trial calibration reached 0.142/0.096 (LOSO) and 0.126/0.084 (LODO), versus zero-shot 0.073/0.037 and −0.048/−0.070. Under per-unit multiplicative gain drift (σ=0.1/0.2/0.3), 3-trial calibration reached 0.175/0.170/0.162 (LOSO) and 0.157/0.153/0.146 (LODO), despite severe zero-shot degradation (up to −0.434/−0.594).

**Sequential online calibration.** With target trials arriving in random order and the affine calibration refitted after each labelled trial (13 targets × 5 permutations, multi-session source), mean R² increased from 0.131/0.116 after 1 trial to 0.186/0.167 after 5 trials for leave-one-session-out/leave-one-date-out. Target-level paired tests were significant at each step; most gain was obtained by 2–3 trials.

**FALCON H2 feasibility.** No H2 decoding result is reported. Only 1 of 21 held-in-minival sessions was available locally; the full dataset is 1.225 GB and transfers were very slow. H2 is a sequence-decoding (CER/WER) task with no H2 decoder in the public repo. See [h2-feasibility.md](h2-feasibility.md).

**Meta-calibration (label-free calibration transfer).** A leave-one-date-out Ridge meta-model mapping target/source prediction-shift features to 14 affine parameters reached R² 0.138 versus −0.009 zero-shot; a global affine prior reached 0.137. Target-specific calibration reached 0.114/0.158/0.164 with 1/3/5 trials and 0.185 with full-target oracle calibration. Nearly all label-free gain came from the global prior rather than shift features. Exploratory (13 targets, 6 dates).

**Nonlinear decoders (exploratory, LODO).** Zero-shot / +1 trial / +3 trials official-style R²: Ridge −0.009 / 0.114 / 0.160; MLP 0.161 / 0.230 / 0.298; Nystroem-RBF Ridge 0.166 / 0.126 / 0.177. MLP improved over Ridge on 12/13 targets zero-shot and 13/13 with calibration; Nystroem-Ridge had little room for calibration. Hyperparameters were selected on three held-in targets without nested CV; no hidden test.

**Causal streaming EA (exploratory).** Full transductive EA helped only in the leave-one-date-out setting (all-eval R² 0.062 vs −0.009 raw; leave-one-session-out 0.090 vs 0.108 raw). A naive causal running-covariance EA performed much worse than raw and full EA. Blending the target running covariance with pooled source covariance, C = (1−λ)C_target + λC_source, stabilized the estimate; at λ=0.75, post-500-bin R² was 0.146 (LOSO) and 0.127 (LODO), vs raw 0.114/−0.002 and full EA 0.094/0.066. λ=0.75 and 0.9 were indistinguishable; λ=1.0 dropped to 0.142/0.116. This is exploratory, with 500-bin burn-in and λ selected on the same held-in targets.

Burn-in validation at 250/500/1000 bins gave post-burn-in causal R² 0.145/0.146/0.152 (LOSO) and 0.125/0.127/0.132 (LODO). Using raw predictions during the warm-up and causal EA afterwards gave full-eval R² 0.138/0.139/0.138 (LOSO) and 0.116/0.114/0.108 (LODO), above raw full-eval 0.108/−0.009 and full EA 0.090/0.062.

**Label-free output alignment (official metric).** With multi-session sources, matching target prediction mean/std to source-prediction mean/std changed R² from 0.108 to 0.067 (LOSO; 0/39 improved) and from −0.009 to +0.028 (LODO; 39/39 improved); matching to source true velocities was much worse (−0.658/−0.718). After one supervised calibration trial, alignment-plus-calibration was numerically identical to raw-plus-calibration. Label-free alignment is therefore not a free improvement.

**Selecting one target trial under the official-style metric (all 140 cross-day pairs).** When only one calibration trial is affordable, selection heuristics were evaluated without target labels:

| Feature space | Random trial | Longest trial | Max predicted variance | Oracle (uses labels) |
|---|---:|---:|---:|---:|
| Raw | 0.018 | 0.024 | **0.026** | 0.048 |
| EA | 0.012 | **0.018** | 0.017 | 0.038 |

The best label-free heuristic gained only 0.5–0.8 percentage points over random trial choice, while the oracle remained 2.6–3.0 points higher. Trial selection helps modestly; choosing the right calibration trial is not solved.

### 2.2.1 Streaming submission and held-out-calib local proxy

The `submission/h1_fewshot/` folder contains a self-contained streaming `BCIDecoder` using the official-style H1 model, plus a Dockerfile for EvalAI submission. The streaming implementation reproduces the official sklearn local minival baseline (Held In R² 0.193676 vs 0.193678).

As a local held-out proxy, output affine calibration was fitted on one held-out-calib file and evaluated on the other file from the same date, both directions (14 folds; official-style variance-weighted R² on the full `eval_mask`):

- base: 0.104
- calibrated: 0.102
- 14 folds: no average improvement

In-sample calibration on the same held-out files raised the official held-out proxy from 0.1045 to 0.1151, but this is not a held-out validation. An earlier analysis using a custom per-dimension R² that excluded still bins gave 0.125 → 0.144; that is not the official FALCON metric and should not be used as evidence for the official benchmark.

A small robustness sweep was also run under the same official-style metric: per-file intercept 0.1046, global affine 0.1053, global intercept 0.1048, and a 50% shrinkage toward the per-file affine 0.1056, compared with base 0.1040. These differences are negligible, so we stopped further calibration tuning. The calibrated and uncalibrated images were later submitted as an A/B pair to the official hidden test (section 2.4).

### 2.3 Official FALCON local evaluation

Official sklearn sample decoder and evaluator, local minival:

- **Held In R² Mean: 0.1937 ± 0.0405**
- Normalized Latency: 0.1010
- Official training CV Fit score: 0.19

This baseline is not directly comparable to the self-built within-session R² ≈ 0.54 or to the cross-session numbers above: it uses the official protocol, and local minival contains only held-in data. The official hidden test was later accessed via EvalAI; results are in section 2.4.

As an integration check, a minimal custom decoder was served through the official evaluator: raw predictions scored 0.1403 and raw + label-free output alignment scored 0.1017 Held In R². Both were below the official sklearn baseline (0.1937). The custom decoder is an offline/transductive adapter for local integration testing, not a streaming leaderboard submission, and this comparison does not test the few-shot calibration methods.

As a local held-out proxy, all 14 held-out-calib sessions (each with 3 trials) were evaluated with the official evaluator (tags S6–S12; no target labels used for calibration):

- Official sklearn baseline: **Held Out R² Mean = 0.1045 ± 0.0268** (normalized latency 0.0960).
- Minimal custom decoder: raw **−0.2943**, raw + label-free output alignment **−0.1527**.

This is a local proxy, not the official hidden held-out test. Held-out-calib sessions are intended for few-shot calibration and are very short; these numbers should therefore be treated as exploratory.

For the streaming sklearn-base submission (`submission/h1_fewshot/`), a cross-file output-calibration test was run under the official-style variance-weighted R² on the full `eval_mask`: base 0.104 → calibrated 0.102 (14 folds), i.e. no average improvement. In-sample calibration on the same held-out files raised the official held-out proxy from 0.1045 to 0.1151, but this is not a held-out validation. The official hidden test later confirmed that the calibration did not improve held-out performance.

### 2.4 Official FALCON EvalAI hidden test (2026-12-26)

Team `xai` submitted both H1 images to the official FALCON test phase (challenge 2319):

| Submission | Held Out R² Mean | Held Out R² Std. | Held In R² Mean | Held In R² Std. | Normalized Latency |
|---|---:|---:|---:|---:|---:|
| Calibrated (`falcon-h1-fewshot`, ID 592674) | 0.12662 | 0.02513 | 0.17092 | 0.02583 | 0.19872 |
| Base / identity (`falcon-h1-base`, ID 592676) | 0.12611 | 0.02214 | 0.17092 | 0.02583 | 0.16832 |

- Minival integration check: local Docker Held In R² 0.193676 vs EvalAI minival 0.193678.
- Hidden-test calibrated-minus-base Held Out R² difference: **+0.00052** (essentially tied).
- Held In R² is identical for the two images (the calibration only targets held-out sessions).
- Therefore, per-session output calibration did **not** transfer to hidden held-out sessions, despite strong held-in gains. The stricter held-out-calib cross-file proxy had already suggested this.
- Exact results: `results/h1_official_metric/evalai_hidden_test.json`.

## 3. Long-term intracortical data (BrainGate, 20 years)

Summary of Hahn et al. 2026 (Nature Medicine):

- 20 Utah arrays, 14 participants, up to ~7.3 years;
- median yearly yield roughly 30–35%; array-level slope median about −2.7 percentage points/year (11 down, 4 up);
- dSNR slopes across 729 closed-loop sessions: median +0.03/year; 8 arrays positive, 5 negative;
- tuning similarity declined from 0.69 (~3.5 days) to 0.37 (~248.5 days), a relative drop of ≈45.8%;
- decoding dSNR relates to electrode count and yield (yield–dSNR r ≈ 0.59, n=1142).

Implication: long-term BCI stability depends on hardware yield, tuning stability, and adaptive recalibration; software cannot replace hardware or clinical validation.
