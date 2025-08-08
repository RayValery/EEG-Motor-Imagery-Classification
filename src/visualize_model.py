# --- Install necessary system and Python libraries ---
# graphviz is a system dependency for plotting, pydot is the Python interface.
# !sudo apt-get install graphviz -y
# !pip install pydot pydotplus

import numpy as np
import tensorflow as tf
from IPython.display import Image, display
from plotly.subplots import make_subplots
import plotly.graph_objects as go

from config import config


def visualize_model_architecture(model_path=config.BEST_MODEL_PATH,
                                 output_image_file="eegnet_model_visualization.png"):
    """
    Loads a saved EEGNet model and generates its architecture plot.

    Args:
        model_path (str): Path to the saved Keras model.
        output_image_file (str): File name to save the generated plot.

    Returns:
        None
    """
    try:
        # Load best model
        best_model = tf.keras.models.load_model(model_path)
        print("🧠 Best model loaded successfully.")

        # Generate plot
        print("\n🎨 Generating model plot with TensorFlow's built-in utility...")
        tf.keras.utils.plot_model(
            best_model,
            to_file=output_image_file,
            show_shapes=True,
            show_dtype=False,
            show_layer_names=True,
            rankdir='TB',
            expand_nested=True,
            dpi=96,
            show_layer_activations=True
        )
        print(f"✅ Model plot saved to '{output_image_file}'")

        # Display in notebook (optional)
        print("\n🖼️ Displaying the generated model architecture:")
        display(Image(filename=output_image_file))

    except FileNotFoundError:
        print(f"❌ ERROR: '{model_path}' not found. Please ensure the model has been trained and saved.")
    except Exception as e:
        print(f"❌ An unexpected error occurred: {e}")
        print("ℹ️ If you still encounter issues, ensure 'graphviz' was installed correctly.")



def visualize_test_predictions_grid(X_test_data, y_true, y_pred, config_params,
                                    trials_per_row=3, rows_to_show=5):
    """
    Visualizes a grid of EEG data for test set trials, showing both
    ground truth and prediction for each trial. Subplot titles are colored
    based on prediction correctness.
    """
    class_labels = {0: 'Left Hand', 1: 'Right Hand'}
    total_trials = X_test_data.shape[0]
    num_plots = min(total_trials, trials_per_row * rows_to_show)

    if num_plots == 0:
        print("No test data available to visualize.")
        return

    print(f"\n📊 Visualizing {num_plots} Test Set Predictions vs. Ground Truth in a Grid...")

    total_rows = (num_plots + trials_per_row - 1) // trials_per_row
    subplot_titles = []

    # Titles with color depending on correctness
    for i in range(num_plots):
        true_label = class_labels.get(y_true[i], 'Unknown')
        predicted_label = class_labels.get(y_pred[i], 'Unknown')
        color = "green" if true_label == predicted_label else "red"
        title = f'<span style="color:{color};">Trial {i+1}: True: {true_label}, Pred: {predicted_label}</span>'
        subplot_titles.append(title)

    fig = make_subplots(
        rows=total_rows, cols=trials_per_row,
        subplot_titles=subplot_titles,
        vertical_spacing=0.08, horizontal_spacing=0.05
    )

    # Ensure format (trials, channels, samples, 1)
    if X_test_data.shape[-1] != 1:
        print("Warning: Reshaping test data to (trials, channels, samples, 1).")
        X_test_data = X_test_data[:, :, :, np.newaxis]

    # Select key motor imagery channels
    channels_to_plot = {'C3': 10, 'Cz': 12, 'C4': 14}
    time_axis = np.linspace(config_params.T_MIN, config_params.T_MAX, X_test_data.shape[2])

    for i in range(num_plots):
        row = (i // trials_per_row) + 1
        col = (i % trials_per_row) + 1
        eeg_trial = X_test_data[i]

        for ch_name, ch_idx in channels_to_plot.items():
            if ch_idx < eeg_trial.shape[0]:
                fig.add_trace(
                    go.Scatter(x=time_axis, y=eeg_trial[ch_idx, :, 0],
                               mode='lines', name=ch_name if i == 0 else '',
                               showlegend=(i == 0)),
                    row=row, col=col
                )

    fig.update_layout(
        title_text=f"EEG Data with Predictions vs. Ground Truth (First {num_plots} Test Trials)",
        template=config_params.PLOTLY_TEMPLATE,
        height=total_rows * 300,
        width=trials_per_row * 400,
        showlegend=True
    )

    for i in range(total_rows):
        for j in range(trials_per_row):
            fig.update_xaxes(title_text="Time (s)", row=i + 1, col=j + 1)
            fig.update_yaxes(title_text="Amplitude (Scaled μV)", row=i + 1, col=j + 1)

    fig.show()