"""EEGNet (Lawhern et al., 2018, https://arxiv.org/abs/1611.08024) in Keras."""
from tensorflow.keras import layers, models
from tensorflow.keras.constraints import max_norm


def EEGNet(nb_classes, Chans=64, Samples=641, dropoutRate=0.5,
           kernLength=64, F1=8, D=2, F2=16, norm_rate=0.25):
    """Compact CNN for EEG: temporal conv -> depthwise spatial conv -> separable conv."""
    inputs = layers.Input(shape=(Chans, Samples, 1), name="input_layer")

    # Block 1: temporal filters (band-pass-like), then one set of spatial filters per
    # temporal filter (CSP-like), constrained to unit norm.
    x = layers.Conv2D(F1, (1, kernLength), padding="same", use_bias=False)(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.DepthwiseConv2D((Chans, 1), use_bias=False, depth_multiplier=D,
                               depthwise_constraint=max_norm(1.0))(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("elu")(x)
    x = layers.AveragePooling2D((1, 4))(x)
    x = layers.Dropout(dropoutRate)(x)

    # Block 2: separable conv mixes the feature maps over time.
    x = layers.SeparableConv2D(F2, (1, 16), use_bias=False, padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("elu")(x)
    x = layers.AveragePooling2D((1, 8))(x)
    x = layers.Dropout(dropoutRate)(x)

    # Classifier
    x = layers.Flatten(name="flatten")(x)
    x = layers.Dense(nb_classes, name="dense", kernel_constraint=max_norm(norm_rate))(x)
    outputs = layers.Activation("softmax", name="softmax")(x)

    return models.Model(inputs=inputs, outputs=outputs, name="EEGNet")
