"""Checks on real recordings. Skipped if the data has not been downloaded."""
import mne
import numpy as np
import pytest

from eeg_mi.config import config
from eeg_mi.preprocessing import load_subject

pytestmark = pytest.mark.skipif(not (config.DATA_DIR / "S001").exists(),
                                reason="EEG data not downloaded (python scripts/download_data.py)")


def test_epochs_have_expected_shape_and_labels():
    X, y, run_type = load_subject(1)
    assert X.shape[1:] == (config.N_CHANNELS, config.n_samples())
    assert X.dtype == np.float32
    assert set(np.unique(y)) == {0, 1}
    assert set(np.unique(run_type)) == {"execution", "imagery"}
    assert 80 <= len(y) <= 90  # ~15 cues per run, 6 runs


def test_T1_is_left_and_T2_is_right():
    path = config.DATA_DIR / "S001" / "S001R03.edf"
    descriptions = mne.io.read_raw_edf(path).annotations.description
    _, y, _ = load_subject(1, runs=[3])
    assert np.sum(y == 0) == np.sum(descriptions == "T1")
    assert np.sum(y == 1) == np.sum(descriptions == "T2")


def test_128_hz_subject_is_resampled_not_dropped():
    X, y, _ = load_subject(100)  # S100 was recorded at 128 Hz
    assert X is not None and len(y) > 0
    assert X.shape[2] == config.n_samples()
