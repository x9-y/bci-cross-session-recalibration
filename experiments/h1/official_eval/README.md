# Official FALCON local minival integration

`minival_custom_decoder.py` implements a minimal `BCIDecoder` adapter and runs it with the official FALCON evaluator on the local `minival` split.

## What it does

- Loads the 13 held-in-calib sessions (FALCON H1, DUA) and fits a `StandardScaler + RidgeCV` model on filtered spike features.
- Precomputes predictions for the 13 local held-in-minival files.
- Serves those predictions through the official streaming interface (`reset` / `predict`) so the official evaluator computes metrics.
- Two modes:
  - `FALCON_H1_MODE=raw`: raw model predictions;
  - `FALCON_H1_MODE=align`: optional label-free output distribution alignment to the source prediction distribution.

This is an **offline/transductive adapter** for local integration checking, not a valid streaming leaderboard submission. The local minival set is a held-in subset, not the official hidden held-out test.

## Requirements

- Official `falcon-challenge` package (normally with PyTorch), or the official repository on `PYTHONPATH`.
- FALCON H1 data under `external/falcon_h1/` or `FALCON_H1_ROOT`.
- `EVAL_DATA_PATH` pointing to the local data root containing `h1/minival/*.nwb` (e.g. `official_eval_data`).
- `experiments/h1/requirements-h1.txt`.

## Run

```powershell
$env:FALCON_H1_ROOT='D:\data\falcon_h1'
$env:EVAL_DATA_PATH='D:\data\eval_data'
$env:FALCON_H1_MODE='raw'
python experiments/h1/official_eval/minival_custom_decoder.py
```

## Local integration results

Using the official evaluator (local minival, held-in only):

| Decoder | Held In R² Mean | Held In R² Std. |
|---|---:|---:|
| Official sklearn sample baseline | 0.1937 | 0.0405 |
| Custom raw Ridge (this script) | 0.1403 | 0.0730 |
| Custom raw + label-free output alignment | 0.1017 | 0.0801 |

Notes:

- The custom decoder was run with a minimal local numpy compatibility layer for a few torch utilities because CPU PyTorch installation was unavailable in the original environment. Use real `falcon-challenge` dependencies for formal experiments.
- Normalized latency is not reported for the precomputed adapter: it is not a meaningful streaming latency measurement.
- These numbers are from a local held-in-minival integration check. They are **not** official leaderboard results and do not validate the few-shot calibration methods on a hidden test set.
- The custom raw model is not expected to match the official baseline: it uses a different training/split and preprocessing pipeline.

## Held-out-calib proxy (exploratory)

To probe held-out performance, the 14 held-out-calib sessions (each 3 trials) can be evaluated as a local proxy. For evaluator discovery, copies were named to contain `minival` (for example, `sub-HumanPitt-held-out-minival_ses-...nwb`); the underlying dates/tags are unchanged. Set `FALCON_H1_EVAL_DIR` to that directory and `EVAL_DATA_PATH` to its parent data root.

| Decoder | Held Out R² Mean | Held Out R² Std. |
|---|---:|---:|
| Official sklearn sample baseline (zero-shot) | 0.1045 | 0.0268 |
| Custom raw Ridge | −0.2943 | 0.2242 |
| Custom raw + label-free output alignment | −0.1527 | 0.0792 |

These held-out-calib sessions are intended for few-shot calibration, not as an official test set; the proxy is local and exploratory. The custom adapter remains offline/transductive.
