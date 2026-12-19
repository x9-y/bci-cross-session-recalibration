"""Preprocessing, features, and drift-mitigation methods."""

from __future__ import annotations

import warnings

import mne
import numpy as np
from mne.decoding import CSP
from pyriemann.estimation import Covariances
from pyriemann.geometry.base import invsqrtm
from pyriemann.geometry.mean import mean_covariance
from pyriemann.tangentspace import TangentSpace
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
mne.set_log_level("ERROR")

DEFAULT_SEEDS = (0, 1, 2)


def make_csp_model(n_channels: int, n_components: int = 8):
    n_comp = max(1, min(int(n_components), int(n_channels)))
    return make_pipeline(
        CSP(n_components=n_comp, reg="ledoit_wolf", log=True),
        LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"),
    )


def make_ts_classifier():
    return make_pipeline(
        StandardScaler(),
        LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"),
    )


def euclidean_align(X: np.ndarray) -> np.ndarray:
    """Whiten one session's trials by their mean trial covariance."""
    n, c, t = X.shape
    covs = np.einsum("nct,ndt->ncd", X, X) / t
    R = covs.mean(axis=0)
    R = R + 1e-6 * np.trace(R) / c * np.eye(c)
    vals, vecs = np.linalg.eigh(R)
    W = vecs @ np.diag(1.0 / np.sqrt(np.maximum(vals, 1e-12))) @ vecs.T
    return np.einsum("cd,ndt->nct", W, X)


def riemannian_ts_features(X_src: np.ndarray, X_tgt: np.ndarray):
    """Riemannian recentering + tangent-space features fitted on source."""
    cov = Covariances(estimator="oas")
    Cs = cov.fit_transform(X_src)
    Ct = cov.fit_transform(X_tgt)
    Rs = mean_covariance(Cs, metric="riemann")
    Rt = mean_covariance(Ct, metric="riemann")
    Ws, Wt = invsqrtm(Rs), invsqrtm(Rt)
    Cs_a = np.einsum("ij,njk,kl->nil", Ws, Cs, Ws)
    Ct_a = np.einsum("ij,njk,kl->nil", Wt, Ct, Wt)
    ts = TangentSpace(metric="riemann")
    Fs = ts.fit_transform(Cs_a)
    Ft = ts.transform(Ct_a)
    return Fs, Ft


def baseline_accuracy(X_src, y_src, X_tgt, y_tgt, n_components=8) -> float:
    model = make_csp_model(X_src.shape[1], n_components)
    model.fit(X_src, y_src)
    return float(accuracy_score(y_tgt, model.predict(X_tgt)))


def ea_accuracy(X_src, y_src, X_tgt, y_tgt, n_components=8) -> float:
    model = make_csp_model(X_src.shape[1], n_components)
    model.fit(euclidean_align(X_src), y_src)
    return float(accuracy_score(y_tgt, model.predict(euclidean_align(X_tgt))))


def ra_ts_accuracy(X_src, y_src, X_tgt, y_tgt) -> float:
    Fs, Ft = riemannian_ts_features(X_src, X_tgt)
    model = make_ts_classifier().fit(Fs, y_src)
    return float(accuracy_score(y_tgt, model.predict(Ft)))


def _semidef_power(C, power):
    vals, vecs = np.linalg.eigh(C)
    vals = np.maximum(vals, 1e-12)
    return vecs @ np.diag(vals ** power) @ vecs.T


def coral_accuracy(X_src, y_src, X_tgt, y_tgt, n_components=8) -> float:
    csp = CSP(
        n_components=max(1, min(int(n_components), X_src.shape[1])),
        reg="ledoit_wolf",
        log=True,
    )
    F_s = csp.fit_transform(X_src, y_src)
    F_t = csp.transform(X_tgt)
    mu_s, mu_t = F_s.mean(axis=0), F_t.mean(axis=0)
    F_s0, F_t0 = F_s - mu_s, F_t - mu_t
    Cs = np.cov(F_s0, rowvar=False) + 1e-6 * np.eye(F_s.shape[1])
    Ct = np.cov(F_t0, rowvar=False) + 1e-6 * np.eye(F_t.shape[1])
    aligned = (F_s0 @ _semidef_power(Cs, -0.5) @ _semidef_power(Ct, 0.5)) + mu_t
    model = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
    model.fit(aligned, y_src)
    return float(accuracy_score(y_tgt, model.predict(F_t)))


def calibration_and_combo(
    X_src,
    y_src,
    X_tgt,
    y_tgt,
    frac: float,
    seeds=DEFAULT_SEEDS,
    n_components: int = 8,
):
    """Return (CSP+LDA+labels, RA-TS+labels, RA-TS no-label same-test)."""
    Fs, Ft = riemannian_ts_features(X_src, X_tgt)
    csp_scores, ts_scores, ts_no_label_scores = [], [], []
    n_channels = X_src.shape[1]
    for seed in seeds:
        idx = np.arange(len(y_tgt))
        cal_idx, test_idx = train_test_split(
            idx, test_size=frac, random_state=seed, stratify=y_tgt
        )
        y_train = np.concatenate([y_src, y_tgt[cal_idx]], axis=0)

        X_train = np.concatenate([X_src, X_tgt[cal_idx]], axis=0)
        csp_model = make_csp_model(n_channels, n_components).fit(X_train, y_train)
        csp_scores.append(
            accuracy_score(y_tgt[test_idx], csp_model.predict(X_tgt[test_idx]))
        )

        F_train = np.concatenate([Fs, Ft[cal_idx]], axis=0)
        ts_model = make_ts_classifier().fit(F_train, y_train)
        ts_scores.append(
            accuracy_score(y_tgt[test_idx], ts_model.predict(Ft[test_idx]))
        )

        ts_base = make_ts_classifier().fit(Fs, y_src)
        ts_no_label_scores.append(
            accuracy_score(y_tgt[test_idx], ts_base.predict(Ft[test_idx]))
        )
    return (
        float(np.mean(csp_scores)),
        float(np.mean(ts_scores)),
        float(np.mean(ts_no_label_scores)),
    )
