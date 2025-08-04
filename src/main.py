import numpy as np

from config import config
from preprocessing import load_dataset_for_subjects
from src.utils import set_random_seeds

set_random_seeds(42)

# --- Load Datasets ---
# Load training data
print("\n--- Loading Training Data ---")
X_train, y_train = load_dataset_for_subjects(config.TRAIN_SUBJECTS, config.BASE_PATH)

# Load validation data
print("\n--- Loading Validation Data ---")
X_val, y_val = load_dataset_for_subjects(config.VALID_SUBJECTS, config.BASE_PATH)

# --- Data Summary ---
if X_train.size > 0 and X_val.size > 0:
    print("\n📊 Data Loading Summary:")
    print(f" Training data shape: {X_train.shape}")
    print(f" Training labels shape: {y_train.shape} (Left: {np.sum(y_train == 0)}, Right: {np.sum(y_train == 1)})\")")
    print(f" Validation data shape: {X_val.shape}")
    print(f" Validation labels shape: {y_val.shape} (Left: {np.sum(y_val == 0)}, Right: {np.sum(y_val == 1)})\")")
else:
    print("\n❌ Critical error: No training or validation data was loaded. Please check paths and subject IDs.")