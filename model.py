"""
model.py
--------
CNN architecture for single-character recognition (MNIST/EMNIST), plus a
CRNN (CNN + BiLSTM + CTC) architecture stub for extending to full word/
sentence recognition on sequences of characters.
"""

from tensorflow.keras import layers, models


def build_cnn_model(input_shape=(28, 28, 1), num_classes: int = 10):
    """Standard CNN classifier for single handwritten characters/digits."""
    model = models.Sequential([
        layers.Input(shape=input_shape),

        layers.Conv2D(32, (3, 3), activation="relu", padding="same"),
        layers.BatchNormalization(),
        layers.Conv2D(32, (3, 3), activation="relu", padding="same"),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),

        layers.Conv2D(64, (3, 3), activation="relu", padding="same"),
        layers.BatchNormalization(),
        layers.Conv2D(64, (3, 3), activation="relu", padding="same"),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),

        layers.Flatten(),
        layers.Dense(256, activation="relu"),
        layers.BatchNormalization(),
        layers.Dropout(0.5),
        layers.Dense(num_classes, activation="softmax"),
    ], name="handwritten_char_cnn")

    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def build_crnn_model(input_shape=(32, 128, 1), num_classes: int = 27, max_label_len: int = 16):
    """
    CRNN (CNN + BiLSTM) for extending to full WORD/SENTENCE recognition, where
    the input is a variable-width image containing a sequence of characters,
    trained with CTC (Connectionist Temporal Classification) loss.

    NOTE: this is an architecture reference/stub for extension beyond single
    characters. Wiring up full CTC training requires a word-level dataset
    (e.g. IAM Handwriting Database) with variable-length label sequences and a
    custom CTC loss layer + decoder — see the README for details and pointers.
    """
    inputs = layers.Input(shape=input_shape, name="image")

    # --- CNN feature extractor ---
    x = layers.Conv2D(32, (3, 3), activation="relu", padding="same")(inputs)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Conv2D(64, (3, 3), activation="relu", padding="same")(x)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Conv2D(128, (3, 3), activation="relu", padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D((2, 1))(x)  # preserve width (time) resolution

    # --- Reshape feature maps into a sequence over the width (time) axis ---
    shape = x.shape  # (batch, height, width, channels)
    x = layers.Permute((2, 1, 3))(x)  # (batch, width, height, channels)
    x = layers.Reshape((shape[2], shape[1] * shape[3]))(x)  # (batch, time_steps, features)
    x = layers.Dense(64, activation="relu")(x)

    # --- BiLSTM sequence modeling ---
    x = layers.Bidirectional(layers.LSTM(128, return_sequences=True))(x)
    x = layers.Bidirectional(layers.LSTM(64, return_sequences=True))(x)

    # softmax over (num_classes + 1) for CTC blank token
    outputs = layers.Dense(num_classes + 1, activation="softmax", name="ctc_logits")(x)

    model = models.Model(inputs, outputs, name="crnn_word_recognizer")
    # Training this model requires a CTC loss wrapper (labels, input_length,
    # label_length) -- see README.md "Extending to Words/Sentences" section.
    return model
