import numpy as np
from tensorflow.keras import optimizers

from config import config
from data_preparation import prepare_data_for_eegnet
from models import EEGNet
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



# --- Data Preparation Pipeline ---
print("\n--- Preparing Data for EEGNet ---")
X_train_final, y_train_final, X_val_final, y_val_final, scaler = prepare_data_for_eegnet(
    X_train, y_train, X_val, y_val, augment=False # Augmentation is often better done on-the-fly or as a Keras layer
)
print("✅ Data preparation complete!")
print(f" Final Training Shape: {X_train_final.shape}")
print(f" Final Validation Shape: {X_val_final.shape}")


# Instantiate the model
input_shape = X_train_final.shape[1:]  # (Chans, Samples, 1)
model = EEGNet(
    nb_classes=config.N_CLASSES,
    Chans=input_shape[0],
    Samples=input_shape[1],
    dropoutRate=config.DROPOUT_RATE,
    kernLength=config.KERNEL_LENGTH,
    F1=config.F1, D=config.D, F2=config.F2
)

# Compile the model
optimizer = optimizers.Adam(learning_rate=config.LEARNING_RATE)
model.compile(loss='categorical_crossentropy', optimizer=optimizer, metrics=['accuracy'])

# Summary
print("📄 EEGNet Model Summary:")
model.summary()