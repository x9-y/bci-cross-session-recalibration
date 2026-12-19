"""Self-contained streaming H1 decoder with optional per-session output calibration.

Uses the official FALCON H1 model pickle format (decoder, x_mean, x_std,
history), reproduces the official streaming exponential-filter normalization,
and optionally applies a per-tag / per-day diagonal affine correction to the
predicted velocity.

The calibration parameters are fitted offline on target-session labelled trials
(held-out-calib); no target labels are used at inference time.
"""

from pathlib import Path
import pickle

import numpy as np
from scipy.signal import convolve

from falcon_challenge.interface import BCIDecoder

NEURAL_TAU_MS = 240.0


def apply_exponential_filter(x, tau=NEURAL_TAU_MS, bin_size=20, extent=1):
    """Causal exponential filter, matching FALCON H1 starter filtering."""
    t = np.arange(0, extent * tau, bin_size)
    kernel = np.exp(-t / tau)
    kernel /= np.sum(kernel)
    return np.array(
        [
            convolve(x[..., ch], kernel, mode="full")[: len(x)]
            for ch in range(x.shape[-1])
        ]
    ).T


class H1CalibratedDecoder(BCIDecoder):
    def __init__(self, task_config, model_path, calibration_path=None, batch_size=1):
        super().__init__(task_config=task_config, batch_size=batch_size)
        with open(model_path, "rb") as f:
            payload = pickle.load(f)
        assert payload["task"] == task_config.task
        self.clf = payload["decoder"]
        self.history = payload["history"] + 1
        self.x_mean = payload["x_mean"]
        self.x_std = payload["x_std"]
        max_history = int(NEURAL_TAU_MS / task_config.bin_size_ms) * 5
        self.raw_history_buffer = np.zeros(
            (max_history, batch_size, task_config.n_channels)
        )
        self.observation_buffer = np.zeros(
            (self.history, batch_size, task_config.n_channels)
        )
        self.calibration = {}
        if calibration_path:
            with open(calibration_path, "rb") as f:
                self.calibration = pickle.load(f)
        self.local_x_mean = None
        self.local_x_std = None
        self.local_clf = None
        self.current_tags = None

    def reset(self, dataset_tags=[""]):
        tags = [
            self._task_config.hash_dataset(Path(tag))
            if isinstance(tag, (str, Path))
            else str(tag)
            for tag in dataset_tags
        ]
        if isinstance(self.x_mean, dict):
            for tag in tags:
                if tag not in self.x_mean:
                    raise ValueError(
                        f"Dataset tag {tag} not found in calibration set "
                        f"{list(self.x_mean.keys())}"
                    )
            self.local_x_mean = [self.x_mean[tag] for tag in tags]
            self.local_x_std = [self.x_std[tag] for tag in tags]
        else:
            self.local_x_mean = self.x_mean
            self.local_x_std = self.x_std

        if isinstance(self.clf, dict):
            for tag in tags:
                if tag not in self.clf:
                    raise ValueError(
                        f"Dataset tag {tag} not found in decoder set {list(self.clf.keys())}"
                    )
            self.local_clf = [self.clf[tag] for tag in tags]
        else:
            self.local_clf = self.clf

        self.current_tags = tags
        self.raw_history_buffer = np.zeros_like(self.raw_history_buffer)
        self.observation_buffer = np.zeros_like(self.observation_buffer)

    def on_done(self, dones):
        pass

    def observe(self, neural_observations):
        if neural_observations.shape[0] < self.batch_size:
            neural_observations = np.pad(
                neural_observations,
                ((0, self.batch_size - neural_observations.shape[0]), (0, 0)),
            )
        self.raw_history_buffer = np.roll(self.raw_history_buffer, -1, axis=0)
        self.raw_history_buffer[-1] = neural_observations
        self.observation_buffer = np.roll(self.observation_buffer, -1, axis=0)
        for idx in range(len(self.local_x_mean)):
            smth_history_idx = apply_exponential_filter(
                self.raw_history_buffer[:, idx], NEURAL_TAU_MS
            )
            self.observation_buffer[-1, idx] = (
                smth_history_idx[-1] - self.local_x_mean[idx]
            ) / self.local_x_std[idx]

    def _lookup_calibration(self, tag):
        if not self.calibration:
            return None
        for key in (tag, tag.split("_")[0]):
            if key in self.calibration:
                return self.calibration[key]
        return None

    def predict(self, neural_observations):
        self.observe(neural_observations)
        decoder_in = (
            self.observation_buffer[::-1]
            .copy()
            .transpose(1, 0, 2)
            .reshape(self.observation_buffer.shape[1], -1)
        )
        if isinstance(self.local_clf, list):
            out = [
                self.local_clf[idx].predict(decoder_in[idx : idx + 1])[0]
                for idx in range(len(self.local_clf))
            ]
            out = np.stack(out, 0)
        else:
            out = self.local_clf.predict(decoder_in[: neural_observations.shape[0]])
        out = np.asarray(out, dtype=np.float32).copy()
        if self.current_tags is not None and self.calibration:
            for i, tag in enumerate(self.current_tags):
                params = self._lookup_calibration(tag)
                if params is not None:
                    a = np.asarray(params["a"], dtype=np.float32)
                    b = np.asarray(params["b"], dtype=np.float32)
                    out[i] = a * out[i] + b
        return out
