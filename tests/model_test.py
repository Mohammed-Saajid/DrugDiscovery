# test_titans.py

import pytest
import numpy as np
import tensorflow as tf
from tensorflow import keras

# Import the class
from src.model import TitansModel  # adjust to your actual module path


@pytest.fixture
def tiny_model():
    """Small Titans instance for quick tests."""
    return TitansModel(
        embedding_dim=8,
        sequence_length=6,
        num_heads=2,
        dff=16,
        vocab_size=20,
    )


def test_build_and_call_shapes(tiny_model):
    batch_size = 4
    x = np.random.randint(0, 20, size=(batch_size, 6))

    y = tiny_model(x)

    # Should produce logits over vocab
    assert isinstance(y, tf.Tensor)
    assert y.shape == (batch_size, 6, 20)

def test_training_step(tiny_model):
    model = tiny_model
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy")

    x = np.random.randint(0, 20, size=(8, 6))
    y = np.random.randint(0, 20, size=(8, 6))

    history = model.fit(x, y, epochs=1, batch_size=4, verbose=0)

    assert "loss" in history.history
    assert len(history.history["loss"]) == 1


def test_get_config_and_from_config(tiny_model):
    config = tiny_model.get_config()
    clone = TitansModel.from_config(config)

    assert isinstance(config, dict)
    assert isinstance(clone, TitansModel)
    assert clone.embedding_dim == tiny_model.embedding_dim
    assert clone.vocab_size == tiny_model.vocab_size
