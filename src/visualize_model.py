# --- Step 1: Install necessary system and Python libraries ---
# graphviz is a system dependency for plotting, pydot is the Python interface.
# !sudo apt-get install graphviz -y
# !pip install pydot pydotplus

# --- Step 2: Import necessary libraries ---
import tensorflow as tf
from IPython.display import Image, display

print("✅ Necessary libraries installed.")

# --- Step 3: Load your best model ---
# Ensure the 'best_eegnet_model.keras' file is available.
try:
    best_model = tf.keras.models.load_model('best_eegnet_model.keras')
    print("🧠 Best model loaded successfully.")

    # --- Step 4: Generate and display the model plot using tf.keras.utils.plot_model ---

    # Define the output file name
    output_image_file = 'eegnet_model_visualization.png'

    print("\n🎨 Generating model plot with TensorFlow's built-in utility...")
    tf.keras.utils.plot_model(
        best_model,
        to_file=output_image_file,
        show_shapes=True,
        show_dtype=False,
        show_layer_names=True,
        rankdir='TB',  # 'TB' for top-to-bottom, 'LR' for left-to-right
        expand_nested=True,
        dpi=96,
        show_layer_activations=True
    )
    print(f"✅ Model plot saved to '{output_image_file}'")

    # --- Step 5: Display the generated image in the notebook ---
    print("\n🖼️ Displaying the generated model architecture:")
    display(Image(filename=output_image_file))

except FileNotFoundError:
    print("❌ ERROR: 'best_eegnet_model.keras' not found. Please ensure the model has been trained and saved.")
except Exception as e:
    print(f"❌ An unexpected error occurred: {e}")
    print("ℹ️ If you still encounter issues, ensure 'graphviz' was installed correctly.")

