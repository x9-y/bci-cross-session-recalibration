# FALCON H2 feasibility — local assessment

**Date:** 2026-12-20
**Scope:** read-only inspection of the local H2 NWB + a local evaluator smoke test. No H2 decoding experiment was run and no task-score claims are made. The public FALCON repo and existing files were not modified.

## Bottom line

- Locally we have **1 of the 21 official H2 held-in-minival files** (session 2022-05-18; **2 trials, 104.46 s** of 20 ms neural bins). There is **no held-in-calib** (training), **no held-out-calib** (few-shot), and **no second session**.
- H2 is a **sequence-decoding** task (attempted handwriting → character string, scored by CER/WER), not continuous regression. It needs a trial-buffering sequence decoder. The FALCON repo has **no H2 decoder/baseline**; its H2 demo depends on the external CORP `NeuralDecoder` (TensorFlow) and an external checkpoint. The local Python env has **no torch, TensorFlow, or dandi** (only a numpy torch shim for the evaluator).
- The official **local minival scoring requires predictions for all 21 held-in sessions**; our 1/21 subset fails before scoring. With an in-memory 1-session reduction, the official evaluator + a deliberately trivial empty-string decoder completes (`CER = WER = 1.0`) — this verifies the pipeline only, not decoding skill.
- Download metadata works, but H2 asset transfer measured **~10–15 KiB/s per connection** (8 parallel range connections: ~36 KiB/s aggregate). The remaining 20 minival files (~66 MB) would take ~30+ min; full held-in-calib (1.14 GB) ~9 h at that aggregate rate. Not practical to acquire ad hoc.
- **Verdict: H2 is not currently feasible as a cross-session experiment on local data.** It is feasible only as a scoped development pilot after background-downloading missing files and implementing/wrapping a sequence decoder.

## 1. Local NWB — concrete contents

Inspected with pynwb 4.2.0 (script `h2_nwb_inspect.py`; dump `h2_feasibility_tmp/h2_nwb_inspect.json`).

| Item | Value |
|---|---|
| File | `external/falcon_h2/sub-T5-held-in-minival_ses-20220518.nwb` |
| Size | 4,296,815 bytes |
| SHA-256 | `d0f7b60e60c7d35432e85e2c726d103ad595418adeff8487c778c3e45359edba` |
| Matches DANDI | yes — DANDI asset `36fdb0cb-86aa-4181-b258-3262178fdfb4` has the same size and `dandi:sha2-256` |
| NWB identifier | `T5_2022.05.18_held_in_minival` (NWB 2.6.0) |
| Session / subject | 2022-05-18; T5; “attempted handwriting” |
| Acquisition | `binned_spikes` TimeSeries **5223 × 192**, float32, 20 ms bins (50 Hz), integer-valued threshold-crossing counts 0–10 (mean 0.206/bin; 205,225 counts total; ≈10.2 Hz/channel) |
| `eval_mask` | TimeSeries, 5223 bool, **all True** |
| Units / electrodes | **0 / 0** — no spike-time `units` table; data are pre-binned in acquisition |
| Trials | **2** rows: start/stop `[0.0, 53.72]` and `[63.74, 114.44]` s; 2687 and 2536 bins; 10.02 s gap between trials; both `block_num=14` |
| Cues | `there>just>might>be>too>many>people>there~` (42 chars) and `he>was>an>important>man>in>his>village~` (39 chars) |
| Target stats | 81 target chars total; 21 unique symbols in this file (`> a b e g h i j l m n o p r s t u v w y ~`) |

**What it supports:** H2's target is the per-trial prompted character sequence (`cue`), encoded as int32 code points. Evaluation aligns a decoded string against the cue with Levenshtein edit distance (CER and word-level WER). The cue uses `>` as the space token and `~` as a sentence terminator; the H2 demo notebook reports **31 unique symbols** across its cues (`a–z` plus `' , > ? ~`). Character timing/segmentation within a trial is latent, so a decoder must discover/emit character boundaries itself. The local 2-trial file alone supports only data inspection and format/debug checks, not training or cross-session evaluation.

## 2. What the FALCON H2 protocol requires (from repo code)

- `FalconTask.h2 = "falcon_h2_writing"`, **192 channels**, **20 ms** bin, **batch size 1** (`config.py`, `evaluator.py`).
- `load_nwb(..., h2)` returns `(binned_spikes [T,192], targets = list[int32 char array per trial], trial_change, eval_mask)`, where `trial_change = [diff(timestamps) > 0.021, True]` — i.e. True on the **last bin of each trial** (verified: indices 2686 at t=53.72 and 5222 at t=114.44 for this file).
- Decoder contract (`BCIDecoder`): `reset(dataset_tags)` at file start; `predict(neural_observations)` once per 20 ms bin with shape `(1, 192)` on eval-mask bins; `on_done(dones)` at the end of each trial, **returning the decoded character string** for that trial (the evaluator appends it to `trial_preds`). So a decoder must buffer within-trial inputs, finalize a decoded string at `on_done`, and carry no leakage into the next trial.
- Scoring (`compute_metrics_edit_distance`): per-session **CER = Σ Levenshtein(pred, target) / Σ len(target)**, averaged over sessions; **WER** after replacing `>` with a space and splitting `~ , ! ?`; plus `WER/CER Std.` and `Normalized Latency = Σ decode time / Σ neural time`. Hidden test data include held-out sessions; local minival is held-in only.
- `FalconConfig.out_dim = 28` is **not used** by the H2 scoring path; do not infer a 28-class alphabet from it (the H2 branch never calls the regression shape assertion). Outputs are strings.
- Local evaluator globs `data/h2/minival/*val*.nwb` (or `data/000950/minival`). The official `evaluate(phase='minival')` then checks that predictions cover **all 21 held-in session keys** (`DATASET_HELDINOUT_MAP['h2']['held_in']`); only after that does it score.
- **Decoder availability:** `decoder_demos/` has sklearn/NDT2/Ensong decoders for regression/vocal tasks; none implements H2. `data_demos/h2.ipynb` says to install CORP's `NeuralDecoder` (`github.com/cffan/CORP/tree/master/NeuralDecoder`, TensorFlow), prepare TFRecords, and download a pretrained model from a Stanford OneDrive link — none is vendored. By inspection, `sklearn_decoder.py` assumes continuous 2D covariates and cannot consume H2's list of ragged int32 character targets.
- **Environment:** Python 3.12.14 with pynwb 4.2.0, h5py 3.16.0, numpy 2.3.5, pandas 3.0.1, scipy, scikit-learn, `edit_distance`, omegaconf, hydra, tqdm. `torch`, `tensorflow`, and `dandi` are **not installed**; `external/torch_stub` (numpy shim) is sufficient for the evaluator’s `pad_sequence`/`Dataset`/`DataLoader` imports and worked for the H2 per-file path.

## 3. Data inventory vs local (DANDI 000950, queried 2026-12-20)

Dandiset: **“FALCON Benchmark H2: Human Handwriting iBCI”**, license **CC-BY-4.0**, draft and published version `0.241029.1403` both have **47 assets / 1,224,956,736 bytes (1.225 GB)**.

| Split | Files | Total bytes (MB) | Local files |
|---|---:|---:|---:|
| `sub-T5-held-in-calib` (seed training) | 21 | 1,135,747,851 (1,135.7 MB) | **0** |
| `sub-T5-held-in-minival` (format/local eval) | 21 | 70,396,165 (70.4 MB) | **1** (4,296,815 B; ses-20220518) |
| `sub-T5-held-out-calib` (few-shot calibration) | 5 | 18,812,720 (18.8 MB) | **0** |
| Total | 47 | 1,224,956,736 (1,225.0 MB) | 1 |

- `held_in_eval` / `held_out_eval` / `held_out_oracle` are **not** in the public DANDI release; the actual held-out test data exist only in the remote evaluation phase. `held-out-calib` has 5 files × 3 trials (from `h2_preproc.py`: `n_fewshot_trials=3`); `held-in-minival` has 21 files × 2 trials (`n_smoketest_trials=2`).
- DANDI’s own description: *“held-in-minival … is a small subset of the held-in-calib data intended for FALCON models to validate submission format”*, and *“held-out-calib … separate sessions … much fewer trials, intended … few-shot recalibration”*. `h2_preproc.py` also makes minival the first 2 trials and held-in-calib the first 60% of trials, so minival overlaps held-in-calib; it is **not** an independent held-out test set if the same session’s calib data are used for training.
- **Cross-session implication:** with one 2-trial session there is no cross-session H2 experiment. At minimum, 2 sessions of data are required; for the official-style few-shot setup you need the 21 held-in-calib sessions (train seed) + the 5 held-out-calib sessions (few-shot) + hidden held-out eval (EvalAI only). For a local pseudo-cross-session study you could split the 21 held-in-calib sessions (leave-one-session-out), but you still need to download the ~1.14 GB calibration set.
- **Download probe:** `curl` against the DANDI API works (metadata in ~2–3 s; asset endpoint returns a 302 to S3). Transfer is slow: a 1.23 MB minival asset timed out at 90 s after 922 KB (~10 KiB/s); a 1 MB S3 range request took 40 s (626 KB, ~15.6 KiB/s); 8 parallel range connections fetched 1.23 MB in 33.1 s (~36 KiB/s aggregate). Another (Kaya) dataset download was running concurrently at ~1 MB/s aggregate, so contention may be a factor; observed H2 transfer is still slow. Extrapolation: missing 20 minival files (~66.1 MB) ≈ 30 min at 36 KiB/s; all 21 held-in-calib (1.14 GB) ≈ 9 h at 36 KiB/s (20–30 h single-stream). These are estimates, not guarantees.

## 4. Local smoke test actually run

Command: `python h2_smoke_eval.py` (results: `h2_feasibility_tmp/smoke_eval_result.json`, stderr: `h2_feasibility_tmp/smoke_eval_stderr.log`). It copies the single NWB into a scratch `EVAL_DATA_PATH`, sets `PREDICTION_PATH_LOCAL`/`GT_PATH` to scratch files, and uses the official `FalconEvaluator` via `PYTHONPATH=external/falcon-challenge-main;external/torch_stub`. Nothing in the public repo was written.

1. **Official `FalconEvaluator.evaluate(phase='minival')` with 1/21 files:** fails before metric computation because predictions cover only 1 of the 21 expected held-in sessions. The error-formatting line itself then raises `KeyError: 'h2'` at `evaluator.py:273` (`HELDIN_OR_OUT_MAP[datasplit][in_or_out]`; the dict is keyed by `held_in`/`held_out`, not `h2`) — an upstream bug in the *error message*, not the data blocker. With all 21 files and a real decoder this branch would not be reached (untested locally because the 20 files are missing).
2. **Same official `evaluate()` path with the expected held-in key list temporarily reduced *in memory* to the 1 local session (explicitly NOT official protocol, smoke test only):** completes and yields `Held In WER = 1.0`, `Held In CER = 1.0`, `WER Std. = 0.0`, `CER Std. = 0.0`, `Normalized Latency ≈ 9.65e-06` for the deliberately trivial empty-string decoder. This validates the official dataloader → trial-end hook → payload → CER/WER path on this file.
3. **Per-file path (`predict_files` + `compute_metrics_edit_distance`):** 1 files found; 5223 `predict` calls with shape `(1, 192)`; 2 `on_done` calls; targets padded to `(2, 42)`; empty predictions → CER/WER 1.0. Runtime < 1 s.

**Interpretation:** only the pipeline is validated. The “decoder” emits `""` for every trial; its 1.0 CER/WER is expected by construction and is **not** an H2 decoding baseline or task result. No learned H2 baseline can be trained/evaluated from the single 2-trial file.

## 5. Feasibility assessment and blockers

| Blocker | Status with current local data |
|---|---|
| Enough sessions for cross-session study | **No** — 1 session (2022-05-18), 2 trials, 104.46 s; no second date |
| Training data for a seed decoder | **No** — 0 of 21 held-in-calib files; minival is only 2 trials/session and is a subset of held-in-calib |
| Few-shot calibration / held-out evaluation | **No** — 0 of 5 held-out-calib; hidden held-out eval not public |
| Official local minival runnable | **No** — 20 of 21 minival files missing (completeness check requires all 21) |
| H2 decoder available | **No** — no H2 implementation in FALCON repo; CORP NeuralDecoder + TFRecords + checkpoint external; torch/TF not installed |
| Compute environment | Partial — pynwb/sklearn/edit-distance present; evaluator runs via numpy torch shim; no real torch/TF for a neural sequence decoder |
| Download feasibility | Poor for full dataset — ~10–15 KiB/s single stream; 1.225 GB total; parallel fetch ~36 KiB/s observed |

**What “minimal baseline” could mean here:** (a) with the current single file, only the trivial pipeline smoke decoder (done); (b) after fetching the 20 missing minival files (~66 MB), the official local minival can be run with a real decoder, but still no training data; (c) for a real H2 baseline you need at least 2 held-in-calib sessions to train/test, and ideally all 21 held-in-calib + 5 held-out-calib. H2’s minival is explicitly for submission-format validation, not training.

**Protocol mismatch with the current H1 study:** H1 analyses (EA, output affine calibration, trial budget, R²) operate on continuous 7-D velocity regression and 13 minival sessions. H2 is discrete sequence decoding with CER/WER, 2-trial minival sessions, batch size 1, and a trial-end string output. The existing H1 calibration methods do **not** transfer directly; H2 recalibration is typically session-specific input normalization/layers or few-shot sequence-model fine-tuning (the CORP setting), evaluated with CER/WER. Any H2 addition is a separate sub-project, not a plug-in to the H1 pipeline.

## 6. Recommended next step

1. **Decide scope first.** If H2 is a side branch and time-boxed, **defer it** and keep H1 as the main study; H2 adds a 1.2 GB dataset, an external sequence-decoder stack (TensorFlow/CORP), and a different metric. If H2 is strategically needed, run the bounded pilot below.
2. **Pilot data fetch (background, resumable):** fetch all 21 `held-in-minival` + 5 `held-out-calib` NWB files (89.2 MB) with resumable multi-connection range downloads and verify each against the DANDI `sha2-256`. These are the minimum for official local minival format validation and 3-trial few-shot calibration. Expect ~40+ min at the observed 8-way aggregate; use a background job, not a foreground command.
3. **Only if the pilot passes:** fetch 2 held-in-calib sessions (e.g. 2022-05-18 49.9 MB + 2022-05-23 84.8 MB = 134.7 MB) for a first train-on-one-session / test-on-another prototype; full seed training needs all 21 (~1.14 GB, hours).
4. **Implement an H2 adapter in new code (do not modify the public repo):** `H2Decoder(BCIDecoder)` with `batch_size=1`; per-bin state buffer; `predict` consumes `(1,192)`; `on_done` returns one decoded Python `str` per trial; `reset` clears state. Start with a cheap non-neural baseline (e.g. per-bin 31-class linear classifier + greedy segmentation/CTC-style decoding) or install CPU PyTorch and train a small GRU/CTC model. If using the official CORP baseline, verify the external checkpoint/TFRecords and license/availability first; it is a TensorFlow dependency not in this environment.
5. **Validate incrementally and report only real runs:** first per-file against `compute_metrics_edit_distance` (works now); then official 21-file `FalconEvaluator.evaluate(phase='minival')`; then hidden held-out only via EvalAI. Do not present the empty-string smoke result as a decoding score.

## 7. Artifacts

| Path | Purpose |
|---|---|
| `h2_feasibility_report.md` | this note |
| `h2_feasibility_report.json` | compact machine-readable summary |
| `h2_nwb_inspect.py`, `h2_feasibility_tmp/h2_nwb_inspect.json` | read-only NWB inspection script/output |
| `h2_smoke_eval.py`, `h2_feasibility_tmp/smoke_eval_result.json`, `h2_feasibility_tmp/smoke_eval_stderr.log` | local evaluator smoke test |
| `h2_feasibility_tmp/h2_dandi_assets.json`, `h2_feasibility_tmp/h2_dandiset_version_meta.json` | DANDI inventory/metadata snapshots from 2026-12-20 |
| `h2_feasibility_tmp/data/h2/minival/…20220518.nwb` | scratch copy of the existing local file used by the smoke test |
| `external/falcon-challenge-main/` | unmodified public repo; `local_gt.pkl`/`local_prediction.pkl` timestamps unchanged |
