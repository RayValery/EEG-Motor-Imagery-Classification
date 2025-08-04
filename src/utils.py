import numpy as np
import tensorflow as tf

def set_random_seeds(seed: int = 42):
    np.random.seed(seed)
    tf.random.set_seed(seed)
