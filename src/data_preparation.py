"""
Data Preparation for Deep Learning
====================================
This cell standardizes the data and reshapes it for EEGNet.
"""
import numpy as np
from sklearn.preprocessing import StandardScaler
from tensorflow.python.keras.utils.np_utils import to_categorical

from config import config


def prepare_data_for_eegnet(X_train, y_train, X_val, y_val, augment=False):
    """
    Scales, augments (optional), and reshapes data for the EEGNet model.
    A single scaler is fitted on the training data and applied to all sets.
    """
    # Reshape for scaling: (trials, channels * samples)
    X_train_flat = X_train.reshape(X_train.shape[0], -1)
    X_val_flat = X_val.reshape(X_val.shape[0], -1)

    # Fit scaler ONLY on training data to prevent data leakage
    scaler = StandardScaler()
    X_train_scaled_flat = scaler.fit_transform(X_train_flat)

    # Apply the same scaler to validation data
    X_val_scaled_flat = scaler.transform(X_val_flat)

    # Reshape back to (trials, channels, samples)
    X_train_scaled = X_train_scaled_flat.reshape(X_train.shape)
    X_val_scaled = X_val_scaled_flat.reshape(X_val.shape)

    # Data Augmentation: Add Gaussian noise (currently off)
    if augment:
        print("🔧 Applying data augmentation (noise injection)...")
        noise_factor = 0.1
        X_train_aug = X_train_scaled + noise_factor * np.random.normal(loc=0.0, scale=1.0, size=X_train_scaled.shape)
        y_train_aug = y_train
    else:
        X_train_aug, y_train_aug = X_train_scaled, y_train

    # Reshape for EEGNet: (trials, channels, samples, 1)
    X_train_final = X_train_aug[:, :, :, np.newaxis]
    X_val_final = X_val_scaled[:, :, :, np.newaxis]

    # Convert labels to categorical format
    y_train_final = to_categorical(y_train_aug, config.N_CLASSES)
    y_val_final = to_categorical(y_val, config.N_CLASSES)

    return X_train_final, y_train_final, X_val_final, y_val_final, scaler

