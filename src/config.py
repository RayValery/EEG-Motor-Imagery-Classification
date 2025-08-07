import os
from pathlib import Path

import numpy as np
import pandas as pd
import mne
from scipy import signal
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import tensorflow as tf
from tensorflow.keras import layers, models, optimizers, callbacks
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.constraints import max_norm

# Plotly imports for enhanced visualization
import plotly.graph_objects as go
import plotly.figure_factory as ff
from plotly.subplots import make_subplots


class Config:
    """Centralized configuration class for all parameters."""

    # Set random seeds for reproducibility
    RANDOM_SEED = 42 # Call set_random_seeds() from utils.py

    # Data Configuration
    BASE_DIR = Path(__file__).resolve().parent.parent
    BASE_PATH = BASE_DIR / 'data' / 'Physio-Net' / 'MNE-eegbci-data' / 'files' / 'eegmmidb' / '1.0.0'
    SAMPLING_RATE = 160 # Hz
    N_CHANNELS = 64 # Number of EEG channels
    N_CLASSES = 2 # Left vs. Right hand imagery

    # Subject Configuration (Robust Splitting)
    # Total subjects: 109. We use a subject-wise split for robust validation.
    ALL_SUBJECTS = list(range(1, 110))
    TRAIN_SUBJECTS = list(range(1, 80)) # Subjects 1-80 for training (approx. 75%)
    VALID_SUBJECTS = list(range(81, 95)) # Subjects 81-95 for validation (approx. 15%)
    TEST_SUBJECTS = list(range(96, 110)) # Subjects 96-110 for final testing (approx. 15%)

    # Signal Processing Parameters
    LOW_CUT = 8.0 # Lower cutoff frequency (Hz) for Mu rhythm
    HIGH_CUT = 30.0 # Upper cutoff frequency (Hz) for Beta rhythm
    FILTER_ORDER = 5 # Butterworth filter order
    WINDOW_SIZE = 4.0 # Time window in seconds (full imagery period)
    T_MIN = 0.0 # Start time of the epoch relative to the event
    T_MAX = 4.0 # End time of the epoch

    # EEGNet Architecture Parameters
    F1 = 8 # Number of temporal filters
    D = 2 # Number of spatial filters
    F2 = 16 # Number of pointwise filters
    KERNEL_LENGTH = 64 # Length of the temporal convolution kernel
    DROPOUT_RATE = 0.5 # Dropout rate for regularization

    # Model saving configuration
    MODEL_DIR = BASE_DIR / "models"
    os.makedirs(MODEL_DIR, exist_ok=True)
    BEST_MODEL_PATH = MODEL_DIR / "best_eegnet_model.keras"

    # Training Parameters
    BATCH_SIZE = 16 # Smaller batch size for better generalization on EEG data
    EPOCHS = 200 # Max epochs, with early stopping
    LEARNING_RATE = 0.001
    EARLY_STOPPING_PATIENCE = 30 # Increased patience for EEGNet

    # Visualization with Plotly
    PLOTLY_TEMPLATE = 'plotly_dark'

config = Config()
print("✅ Configuration parameters loaded successfully")
print(f"📁 Dataset path: {config.BASE_PATH}")
print(f"🧠 Training Subjects: {len(config.TRAIN_SUBJECTS)}")
print(f"📊 Validation Subjects: {len(config.VALID_SUBJECTS)}")
print(f"🔬 Test Subjects: {len(config.TEST_SUBJECTS)}")
print(f"🕒 Epoch duration: {config.T_MAX - config.T_MIN}s at {config.SAMPLING_RATE} Hz")