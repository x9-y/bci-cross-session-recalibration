"""Fit per-session / per-day diagonal output calibration for FALCON H1.

The base decoder is the official-style sklearn H1 model pickle. For each
held-out-calib session, stream the raw NWB data through H1CalibratedDecoder,
then fit y_true_d = a_d * y_pred_d + b_d on valid bins. Parameters are saved as
a pickle keyed by exact session tag and by day tag (S6, S7, ...).
"""

from pathlib import Path
import argparse
import os
import pickle

import numpy as np
from falcon_challenge.config import FalconConfig, FalconTask
from falcon_challenge.dataloaders import load_nwb

from streaming_decoder import H1CalibratedDecoder

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
DEFAULT_DATA_ROOT = Path(
    os.environ.get("FALCON_H1_ROOT", REPO_ROOT / "external" / "falcon_h1")
)


def diagonal_affine(yp, y):
    a = np.zeros(yp.shape[1], dtype=np.float64)
    b = np.zeros(yp.shape[1], dtype=np.float64)
    for d in range(yp.shape[1]):
        a[d], b[d] = np.polyfit(yp[:, d], y[:, d], 1)
    return {"a": a.astype(np.float32), "b": b.astype(np.float32)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument(
        "--held-out-dir",
        default=str(DEFAULT_DATA_ROOT / "downloads" / "sub-HumanPitt-held-out-calib"),
    )
    parser.add_argument("--output", default=str(HERE / "h1_output_calibration.pkl"))
    args = parser.parse_args()

    cfg = FalconConfig(task=FalconTask.h1)
    decoder = H1CalibratedDecoder(cfg, model_path=args.model, batch_size=1)
    files = sorted(Path(args.held_out_dir).glob("*.nwb"))
    if not files:
        raise FileNotFoundError(f"No NWB files in {args.held_out_dir}")

    per_tag = {}
    per_day_data = {}
    for path in files:
        tag = cfg.hash_dataset(path)
        decoder.reset([path])
        neural, targets, _, eval_mask = load_nwb(path, FalconTask.h1)
        preds = np.zeros((neural.shape[0], cfg.out_dim), dtype=np.float32)
        for t in range(neural.shape[0]):
            preds[t] = decoder.predict(neural[t : t + 1])[0]
        # The official FALCON regression metric is computed on eval_mask,
        # including bins where the subject is still. Fit on the same mask so
        # the affine calibration optimizes the metric that is actually scored.
        valid = eval_mask
        yp = preds[valid]
        y = targets[valid]
        per_tag[tag] = diagonal_affine(yp, y)
        day = tag.split("_")[0]
        if day not in per_day_data:
            per_day_data[day] = {"pred": [], "true": []}
        per_day_data[day]["pred"].append(yp)
        per_day_data[day]["true"].append(y)
        pred_r2 = np.mean(
            [1 - np.sum((y[:, d] - yp[:, d]) ** 2) / np.sum((y[:, d] - y.mean(axis=0)[d]) ** 2) for d in range(7)]
        )
        print(f"{tag}: {len(y)} valid bins, in-sample R2 before cal={pred_r2:.3f}", flush=True)

    calibration = dict(per_tag)
    for day, data in per_day_data.items():
        calibration[day] = diagonal_affine(
            np.concatenate(data["pred"], axis=0),
            np.concatenate(data["true"], axis=0),
        )

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "wb") as f:
        pickle.dump(calibration, f)
    print("saved", out, "keys", sorted(calibration))


if __name__ == "__main__":
    main()
