import numpy as np
import pytest

pytest.importorskip("tensorflow")

from eeg_mi.models import EEGNet  # noqa: E402


def test_eegnet_shape_and_size():
    model = EEGNet(nb_classes=2, Chans=64, Samples=641)
    out = model.predict(np.zeros((3, 64, 641, 1), dtype=np.float32), verbose=0)
    assert out.shape == (3, 2)
    np.testing.assert_allclose(out.sum(axis=1), 1.0, rtol=1e-5)
    assert model.count_params() == 2850  # compact by design
