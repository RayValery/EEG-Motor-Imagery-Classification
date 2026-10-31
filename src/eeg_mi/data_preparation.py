"""Standardisation and reshaping of epochs for EEGNet."""
import numpy as np
from sklearn.preprocessing import StandardScaler


def fit_scaler(X_train):
    """Fit a StandardScaler on the training set only (no information from val/test).

    Every (channel, time-sample) position is standardised separately, i.e. the
    scaler holds n_channels * n_samples means and variances.
    """
    scaler = StandardScaler()
    scaler.fit(X_train.reshape(len(X_train), -1))
    return scaler


def transform(X, scaler):
    """Apply a fitted scaler and add the trailing channel axis EEGNet expects.

    (n_trials, n_channels, n_samples) -> (n_trials, n_channels, n_samples, 1)
    """
    X_scaled = scaler.transform(X.reshape(len(X), -1)).reshape(X.shape)
    return X_scaled[..., np.newaxis].astype(np.float32)
