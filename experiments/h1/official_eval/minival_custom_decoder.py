"""Minimal custom FALCON H1 decoder for local minival evaluation.

This is an offline/transductive adapter: it precomputes predictions for each
minival session, then serves them through the official BCIDecoder interface.
It is intended to verify integration with the official evaluator and to compare
simple variants (raw vs label-free output distribution alignment).

Requirements:
  pip install falcon-challenge  (or provide the official repo on PYTHONPATH)
  FALCON H1 data under <repo>/external/falcon_h1 or FALCON_H1_ROOT.

Run from the repository root:
  python experiments/h1/official_eval/minival_custom_decoder.py

Optional:
  FALCON_H1_MODE=raw|align       (default: align)
"""

from pathlib import Path
import os
import sys

import numpy as np
from scipy.signal import convolve
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from h1_config import DATA_ROOT  # noqa: E402

from falcon_challenge.config import FalconConfig, FalconTask  # noqa: E402
from falcon_challenge.dataloaders import load_nwb  # noqa: E402
from falcon_challenge.evaluator import FalconEvaluator  # noqa: E402
from falcon_challenge.interface import BCIDecoder  # noqa: E402


def exp_filter(X, tau_ms=240.0, bin_ms=20.0, extent=1):
    t = np.arange(0, extent * tau_ms, bin_ms)
    kernel = np.exp(-t / tau_ms)
    kernel = kernel / kernel.sum()
    return np.stack(
        [convolve(X[:, c], kernel, mode="full")[: len(X)] for c in range(X.shape[1])],
        axis=1,
    ).astype(np.float32)


def load_filtered(path):
    neural_data, kinematics, trial_change, eval_mask = load_nwb(path, FalconTask.h1)
    F = exp_filter(np.asarray(neural_data, dtype=np.float32))
    return F, np.asarray(kinematics, dtype=np.float32), eval_mask


def build_decoder_model():
    files = sorted(
        (DATA_ROOT / "downloads" / "sub-HumanPitt-held-in-calib").glob("*.nwb")
    )
    Xs, ys = [], []
    for f in files:
        if f.stat().st_size < 2_000_000:
            continue
        F, kin, mask = load_filtered(f)
        still = np.all(np.abs(kin) < 0.001, axis=1)
        valid = mask & (~still)
        Xs.append(F[valid])
        ys.append(kin[valid])
        print("train", f.name, int(valid.sum()), flush=True)
    X = np.concatenate(Xs, axis=0)
    y = np.concatenate(ys, axis=0)
    print("training", X.shape, flush=True)
    model = make_pipeline(
        StandardScaler(),
        RidgeCV(alphas=np.logspace(-3, 3, 13)),
    )
    model.fit(X, y)
    source_pred = model.predict(X)
    return model, source_pred.mean(axis=0), source_pred.std(axis=0)


def align_to_source(yp, src_mean, src_std):
    mu = yp.mean(axis=0)
    sd = yp.std(axis=0)
    sd[sd == 0] = 1
    return (yp - mu) / sd * src_std + src_mean


class PrecomputedH1Decoder(BCIDecoder):
    """Serve offline predictions in the official streaming interface."""

    def __init__(self, task_config, pred_by_tag):
        super().__init__(task_config=task_config, batch_size=1)
        self.pred_by_tag = pred_by_tag
        self.current = None
        self.ptr = 0

    def reset(self, dataset_tags):
        tags = [
            self._task_config.hash_dataset(Path(tag).stem)
            if isinstance(tag, (str, Path))
            else str(tag)
            for tag in dataset_tags
        ]
        missing = [t for t in tags if t not in self.pred_by_tag]
        if missing:
            raise KeyError(f"Missing predictions for tags: {missing}")
        self.current = [self.pred_by_tag[t] for t in tags]
        self.ptr = 0

    def predict(self, neural_observations):
        assert self.current is not None, "reset must be called first"
        batch = len(self.current)
        out = np.stack([self.current[i][self.ptr] for i in range(batch)], axis=0)
        self.ptr += 1
        return out.astype(np.float32)

    def on_done(self, dones):
        pass


def main():
    cfg = FalconConfig(task=FalconTask.h1)
    mode = os.environ.get("FALCON_H1_MODE", "align").lower()
    assert mode in {"raw", "align"}, "FALCON_H1_MODE must be 'raw' or 'align'"

    model, src_mean, src_std = build_decoder_model()
    eval_dir = Path(
        os.environ.get(
            "FALCON_H1_EVAL_DIR",
            DATA_ROOT / "downloads" / "sub-HumanPitt-held-in-minival",
        )
    )
    files = sorted(eval_dir.glob("*.nwb"))
    pred_by_tag = {}
    for f in files:
        F, kin, mask = load_filtered(f)
        yp = model.predict(F)
        if mode == "align":
            # Label-free: use all timesteps of the target session; no target
            # velocities are used.
            yp = align_to_source(yp, src_mean, src_std)
        pred_by_tag[cfg.hash_dataset(f.stem)] = yp.astype(np.float32)
        print("pred", f.name, yp.shape, flush=True)

    decoder = PrecomputedH1Decoder(cfg, pred_by_tag)
    evaluator = FalconEvaluator(eval_remote=False, split="h1", dataloader_workers=0)
    result = evaluator.evaluate(decoder, phase="minival")
    print("mode:", mode)
    print("result:", result)


if __name__ == "__main__":
    main()
