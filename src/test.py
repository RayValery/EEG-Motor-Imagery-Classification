import numpy as np
from tensorflow.keras import models
from tensorflow.keras.utils import to_categorical
from sklearn.metrics import classification_report, confusion_matrix
import plotly.figure_factory as ff
from src.preprocessing import load_dataset_for_subjects
from src.config import config
from visualize_model import visualize_test_predictions_grid


def evaluate_on_test_set(best_model, scaler):
    print("\n--- Testing on Final Hold-Out Test Set ---")
    X_test, y_test = load_dataset_for_subjects(config.TEST_SUBJECTS, config.BASE_PATH)

    if X_test.size > 0:
        print(f"\n✅ Test data loaded successfully. Found {X_test.shape[0]} trials.")
        print(f" Test data shape: {X_test.shape}")
        print(f" Test labels shape: {y_test.shape} (Left: {np.sum(y_test == 0)}, Right: {np.sum(y_test == 1)})")

        # Preprocess with training scaler
        X_test_flat = X_test.reshape(X_test.shape[0], -1)
        X_test_scaled_flat = scaler.transform(X_test_flat)  # only transform
        X_test_scaled = X_test_scaled_flat.reshape(X_test.shape)
        X_test_final = X_test_scaled[:, :, :, np.newaxis]
        y_test_final = to_categorical(y_test, config.N_CLASSES)

        # Evaluate model
        print("\n🧠 Evaluating model on the test set...")
        test_loss, test_accuracy = best_model.evaluate(X_test_final, y_test_final,
                                                       verbose=0, batch_size=config.BATCH_SIZE)
        print(f"\n🎯 Final Test Accuracy: {test_accuracy*100:.2f}%")
        print(f"   Final Test Loss: {test_loss:.4f}")

        # Predictions + metrics
        y_pred_test = best_model.predict(X_test_final, batch_size=config.BATCH_SIZE)
        y_pred_test_classes = np.argmax(y_pred_test, axis=1)
        y_true_test_classes = y_test

        print("\n📋 Classification Report (Test Set):")
        print(classification_report(y_true_test_classes, y_pred_test_classes,
                                    target_names=['Left Hand', 'Right Hand']))

        # Confusion Matrix
        """Visualizes the confusion matrix for the test set using Plotly."""
        cm = confusion_matrix(y_true_test_classes, y_pred_test_classes)
        print(cm)
        # fig = ff.create_annotated_heatmap(z=cm,
        #                                   x=['Left Hand', 'Right Hand'],
        #                                   y=['Left Hand', 'Right Hand'],
        #                                   colorscale='Greens')
        # fig.update_layout(title_text="Confusion Matrix (Final Test Set)",
        #                   xaxis_title="Predicted Label", yaxis_title="True Label",
        #                   template=config.PLOTLY_TEMPLATE)
        # fig.show()
        #
        # visualize_test_predictions_grid(
        #     X_test_final,
        #     y_true_test_classes,
        #     y_pred_test_classes,
        #     config,
        #     trials_per_row=4,
        #     rows_to_show=4
        # )
    else:
        print("\n❌ Critical error: Could not load test data. Skipping final evaluation.")
