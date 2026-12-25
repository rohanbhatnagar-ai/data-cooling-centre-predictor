import importlib.util

import pytest


TENSORFLOW_AVAILABLE = importlib.util.find_spec("tensorflow") is not None


@pytest.mark.skipif(not TENSORFLOW_AVAILABLE, reason="TensorFlow is not installed")
def test_ann_input_and_output_shapes():
    from ml.models.ann_model import build_ann_model

    model = build_ann_model((12, 10))
    assert model.input_shape == (None, 12, 10)
    assert model.output_shape == (None, 2)
    assert len(model.layers) >= 6


@pytest.mark.skipif(not TENSORFLOW_AVAILABLE, reason="TensorFlow is not installed")
def test_ann_predicts_two_temperature_horizons():
    import numpy as np
    from ml.models.ann_model import build_ann_model

    model = build_ann_model((12, 10))
    predictions = model.predict(np.zeros((3, 12, 10), dtype=np.float32), verbose=0)
    assert predictions.shape == (3, 2)