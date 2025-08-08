import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow.keras import models
from src.config import config


def plot_training_history(history):
    """Visualizes training & validation accuracy and loss using Plotly."""
    fig = make_subplots(rows=1, cols=2, subplot_titles=("Model Accuracy", "Model Loss"))

    # Accuracy
    fig.add_trace(go.Scatter(y=history.history['accuracy'],
                             name='Train Accuracy', mode='lines+markers'),
                  row=1, col=1)
    fig.add_trace(go.Scatter(y=history.history['val_accuracy'],
                             name='Validation Accuracy', mode='lines+markers'),
                  row=1, col=1)

    # Loss
    fig.add_trace(go.Scatter(y=history.history['loss'],
                             name='Train Loss', mode='lines+markers'),
                  row=1, col=2)
    fig.add_trace(go.Scatter(y=history.history['val_loss'],
                             name='Validation Loss', mode='lines+markers'),
                  row=1, col=2)

    fig.update_layout(title_text="Model Training History",
                      template=config.PLOTLY_TEMPLATE, height=400)
    fig.update_xaxes(title_text="Epoch")
    fig.update_yaxes(title_text="Metric Value")
    fig.show()


def plot_confusion_matrix(y_true, y_pred):
    """Visualizes the confusion matrix using an annotated Plotly heatmap."""
    cm = confusion_matrix(y_true, y_pred)
    labels = ['Left Hand', 'Right Hand']

    # Add annotations
    annotations = []
    for i, row in enumerate(cm):
        for j, value in enumerate(row):
            annotations.append(dict(x=labels[j], y=labels[i],
                                    text=str(value), showarrow=False))

    fig = go.Figure(data=go.Heatmap(z=cm, x=labels, y=labels, colorscale='Blues'))
    fig.update_layout(title_text="Confusion Matrix (Validation Set)",
                      xaxis_title="Predicted Label",
                      yaxis_title="True Label",
                      template=config.PLOTLY_TEMPLATE,
                      annotations=annotations)
    fig.show()


def evaluate_model(history, X_val_final, y_val_final, model_path=config.BEST_MODEL_PATH):
    """
    Evaluate trained model on validation set and visualize results.

    Args:
        history: Keras training history object
        X_val_final, y_val_final: validation data and labels
        model_path: path to saved best model

    Returns:
        classification report as string
    """
    # print("\n--- Training History Visualization ---")
    # plot_training_history(history)

    print("\n--- Evaluating Performance on Validation Set ---")
    best_model = models.load_model(model_path)

    # Predictions
    y_pred_val = best_model.predict(X_val_final, batch_size=config.BATCH_SIZE)
    y_pred_classes = np.argmax(y_pred_val, axis=1)
    y_true_classes = np.argmax(y_val_final, axis=1)

    # Report
    print("\n📋 Classification Report (Validation Set):")
    class_report = classification_report(y_true_classes, y_pred_classes,
                                         target_names=['Left Hand', 'Right Hand'])
    print(class_report)

    # print("\n--- Confusion Matrix Visualization ---")
    # plot_confusion_matrix(y_true_classes, y_pred_classes)

    return class_report
