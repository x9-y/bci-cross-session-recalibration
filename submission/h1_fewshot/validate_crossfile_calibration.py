"""Cross-file local validation of output calibration on held-out-calib.

For each date with two held-out-calib files, fit diagonal output affine on one
file's streaming predictions and evaluate on the other file, and vice versa.
This is a local held-out proxy (the actual hidden-test trials are unavailable).
"""

from pathlib import Path
import argparse
import os
import pickle

import numpy as np
from sklearn.metrics import r2_score
from falcon_challenge.config import FalconConfig, FalconTask
from falcon_challenge.dataloaders import load_nwb

from streaming_decoder import H1CalibratedDecoder

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
DEFAULT_DATA_ROOT = Path(
    os.environ.get("FALCON_H1_ROOT", REPO_ROOT / "external" / "falcon_h1")
)


def r2_mean(y, yp):
    # Match the official FALCON H1 metric (variance-weighted R² over columns).
    return float(r2_score(y, yp, multioutput="variance_weighted"))


def diagonal_affine(yp, y):
    a = np.zeros(yp.shape[1])
    b = np.zeros(yp.shape[1])
    for d in range(yp.shape[1]):
        a[d], b[d] = np.polyfit(yp[:, d], y[:, d], 1)
    return a, b


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument(
        "--held-out-dir",
        default=str(DEFAULT_DATA_ROOT / "downloads" / "sub-HumanPitt-held-out-calib"),
    )
    args = parser.parse_args()
    cfg = FalconConfig(task=FalconTask.h1)
    decoder = H1CalibratedDecoder(cfg, model_path=args.model, batch_size=1)
    files = sorted(Path(args.held_out_dir).glob("*.nwb"))

    data = {}
    for path in files:
        tag = cfg.hash_dataset(path)
        day = tag.split("_")[0]
        decoder.reset([path])
        neural, targets, _, eval_mask = load_nwb(path, FalconTask.h1)
        preds = np.zeros((neural.shape[0], 7), dtype=np.float32)
        for t in range(neural.shape[0]):
            preds[t] = decoder.predict(neural[t : t + 1])[0]
        valid = eval_mask
        data.setdefault(day, []).append(
            (tag, preds[valid], targets[valid])
        )
        print("pred", tag, int(valid.sum()), flush=True)

    base_scores, cal_scores = [], []
    for day, items in sorted(data.items()):
        if len(items) != 2:
            continue
        for k in [0, 1]:
            cal_item = items[k]
            test_item = items[1 - k]
            a, b = diagonal_affine(cal_item[1], cal_item[2])
            yp_test = test_item[1]
            y_test = test_item[2]
            base = r2_mean(y_test, yp_test)
            cal = r2_mean(y_test, a * yp_test + b)
            base_scores.append(base)
            cal_scores.append(cal)
            print(
                f"{cal_item[0]} -> {test_item[0]}: base {base:.3f} cal {cal:.3f}",
                flush=True,
            )
    print(
        f"mean across {len(base_scores)} folds: base {np.mean(base_scores):.3f}, "
        f"calibrated {np.mean(cal_scores):.3f}"
    )


if __name__ == "__main__":
    main()
