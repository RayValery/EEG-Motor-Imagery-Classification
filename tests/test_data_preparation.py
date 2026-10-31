"""Standardisation must use statistics of the training subjects only."""
import numpy as np
import pytest

from eeg_mi.data_preparation import fit_scaler, transform


@pytest.fixture
def train_data():
    rng = np.random.default_rng(0)
    return rng.normal(size=(50, 4, 10)).astype(np.float32)


def test_scaler_statistics_come_from_training_data(train_data):
    scaler = fit_scaler(train_data)
    np.testing.assert_allclose(scaler.mean_, train_data.reshape(50, -1).mean(axis=0),
                               rtol=1e-5, atol=1e-6)
    # Data from other subjects is transformed with the training statistics, not re-centred.
    shifted = train_data[:5] + 100.0
    assert transform(shifted, scaler).mean() > 50


def test_transform_output_shape_and_dtype(train_data):
    out = transform(train_data, fit_scaler(train_data))
    assert out.shape == (50, 4, 10, 1)
    assert out.dtype == np.float32
    assert abs(out.mean()) < 1e-5
