from src.models import EEGNet
from src.config import config
from tensorflow.keras import optimizers
from tensorflow.keras import callbacks

def train_model(X_train_final, y_train_final, X_val_final, y_val_final):
    """
    Train EEGNet model on prepared data.

    Args:
        X_train_final, y_train_final: training data and labels
        X_val_final, y_val_final: validation data and labels

    Returns:
        model, history
    """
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

    # Callbacks for robust training
    training_callbacks = [
        callbacks.EarlyStopping(
            monitor='val_accuracy',
            patience=config.EARLY_STOPPING_PATIENCE,
            restore_best_weights=True,
            verbose=1,
            mode='max'
        ),
        callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=15, # Increased patience for learning rate reduction
            min_lr=1e-7,
            verbose=1
        ),
        callbacks.ModelCheckpoint(
            filepath=str(config.BEST_MODEL_PATH),
            monitor='val_accuracy',
            save_best_only=True,
            verbose=1,
            mode='max'
        )
    ]

    print("\n🚀 Starting EEGNet model training...")
    history = model.fit(
        X_train_final,
        y_train_final,
        batch_size=config.BATCH_SIZE,
        epochs=config.EPOCHS,
        validation_data=(X_val_final, y_val_final),
        callbacks=training_callbacks,
        verbose=1,
        shuffle=True
    )

    print("\n✅ EEGNet training completed!")

    return model, history