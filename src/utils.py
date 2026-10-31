import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")  # hide TensorFlow info logs


def set_random_seeds(seed: int = 42):
    """Seed Python, NumPy and TensorFlow for repeatable runs."""
    from tensorflow import keras
    keras.utils.set_random_seed(seed)
