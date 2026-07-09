"""
predict.py
----------
Loads the trained model and predicts the character for a given image file.
The image should be a single handwritten character, ideally already
roughly cropped to the character (any size -- it will be resized to 28x28).

Usage:
    python predict.py path/to/character.png
"""

import sys
import numpy as np
from PIL import Image
from tensorflow import keras

MODEL_PATH = "handwritten_char_model.keras"
CLASS_NAMES_PATH = "class_names.txt"


def load_class_names():
    with open(CLASS_NAMES_PATH) as f:
        return [line.strip() for line in f if line.strip()]


def preprocess_image(filepath: str, img_size: int = 28) -> np.ndarray:
    img = Image.open(filepath).convert("L")  # grayscale
    img = img.resize((img_size, img_size))
    arr = np.array(img).astype("float32") / 255.0

    # MNIST convention: white strokes on black background.
    # If the input looks like black-on-white, invert it.
    if arr.mean() > 0.5:
        arr = 1.0 - arr

    return arr[np.newaxis, ..., np.newaxis]  # (1, 28, 28, 1)


def predict_character(filepath: str):
    model = keras.models.load_model(MODEL_PATH)
    class_names = load_class_names()

    img = preprocess_image(filepath)
    probs = model.predict(img)[0]
    predicted_idx = np.argmax(probs)

    print(f"Predicted character: '{class_names[predicted_idx]}'  ({probs[predicted_idx]:.2%} confidence)")

    top5 = np.argsort(probs)[::-1][:5]
    print("\nTop 5 predictions:")
    for idx in top5:
        print(f"  '{class_names[idx]}': {probs[idx]:.2%}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python predict.py path/to/character.png")
        sys.exit(1)
    predict_character(sys.argv[1])
