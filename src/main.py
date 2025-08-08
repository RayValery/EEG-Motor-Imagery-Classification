import joblib
import numpy as np
from tensorflow.keras import optimizers
from tensorflow.keras import models

from config import config
from data_preparation import prepare_data_for_eegnet
from evaluate import evaluate_model
from preprocessing import load_dataset_for_subjects
from src.utils import set_random_seeds
from test import evaluate_on_test_set
from train import train_model
from visualize_model import visualize_model_architecture


def main(mode="train_and_test"):
    set_random_seeds(42)

    if mode == "train_and_test":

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

        # --- Save Scaler ---
        joblib.dump(scaler, config.SCALER_PATH)
        print(f"💾 Saved scaler to: {config.SCALER_PATH}")

        # --- Train model ---
        model, history = train_model(X_train_final, y_train_final, X_val_final, y_val_final)

        # --- Visualize model architecture---
        visualize_model_architecture(config.BEST_MODEL_PATH)

        # --- Evaluation ---
        report = evaluate_model(history, X_val_final, y_val_final)

        # --- Final test evaluation ---
        print("\n--- Loading Best Saved Model for Test ---")
        best_model = models.load_model(config.BEST_MODEL_PATH)
        evaluate_on_test_set(best_model, scaler)

    elif mode == "test":
        print("\n--- Loading Best Saved Model for Test ---")
        best_model = models.load_model(config.BEST_MODEL_PATH)

        print("\n--- Fitting scaler on training data (for test normalization) ---")
        X_train, _ = load_dataset_for_subjects(config.TRAIN_SUBJECTS, config.BASE_PATH)
        X_train_flat = X_train.reshape(X_train.shape[0], -1)
        scaler = joblib.load(config.SCALER_PATH)
        print(f"📥 Loaded saved scaler from: {config.SCALER_PATH}")

        # Evaluation on test set
        evaluate_on_test_set(best_model, scaler)


if __name__ == "__main__":
    main(mode="train_and_test")