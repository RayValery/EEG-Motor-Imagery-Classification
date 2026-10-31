"""Training loop for EEGNet."""
import json

from tensorflow.keras import callbacks, optimizers
from tensorflow.keras.utils import to_categorical

from .config import config
from .models import EEGNet


def train_model(X_train, y_train, X_val, y_val):
    """Train EEGNet; keep the weights with the best validation accuracy.

    X arrays must already be scaled and shaped (n, channels, samples, 1); y are
    integer labels. Saves the best model and the training history to ``models/``.
    """
    model = EEGNet(
        nb_classes=config.N_CLASSES,
        Chans=X_train.shape[1],
        Samples=X_train.shape[2],
        dropoutRate=config.DROPOUT_RATE,
        kernLength=config.KERNEL_LENGTH,
        F1=config.F1, D=config.D, F2=config.F2,
    )
    model.compile(loss="categorical_crossentropy",
                  optimizer=optimizers.Adam(learning_rate=config.LEARNING_RATE),
                  metrics=["accuracy"])
    model.summary()

    config.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    cbs = [
        callbacks.EarlyStopping(monitor="val_accuracy", mode="max",
                                patience=config.EARLY_STOPPING_PATIENCE,
                                restore_best_weights=True, verbose=1),
        callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                                    patience=config.LR_PATIENCE, min_lr=1e-7, verbose=1),
        callbacks.ModelCheckpoint(filepath=str(config.BEST_MODEL_PATH),
                                  monitor="val_accuracy", mode="max",
                                  save_best_only=True, verbose=0),
    ]

    history = model.fit(
        X_train, to_categorical(y_train, config.N_CLASSES),
        validation_data=(X_val, to_categorical(y_val, config.N_CLASSES)),
        batch_size=config.BATCH_SIZE, epochs=config.EPOCHS,
        callbacks=cbs, shuffle=True, verbose=2,
    )

    hist = {k: [float(v) for v in vals] for k, vals in history.history.items()}
    with open(config.HISTORY_PATH, "w") as f:
        json.dump(hist, f, indent=1)
    print(f"Saved best model to {config.BEST_MODEL_PATH} and history to {config.HISTORY_PATH}")
    return model, hist
