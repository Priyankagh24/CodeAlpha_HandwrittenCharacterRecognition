"""
train.py
--------
Trains a CNN on MNIST (digits), EMNIST (letters), or a synthetic fallback
dataset, then evaluates and saves the model.

Usage:
    python train.py --dataset mnist
    python train.py --dataset emnist --epochs 10
    python train.py --dataset synthetic     # no internet / dataset needed
"""

import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.metrics import classification_report, confusion_matrix

from data_utils import load_mnist, load_emnist, generate_synthetic_character_dataset
from model import build_cnn_model

MODEL_PATH = "handwritten_char_model.keras"


def preprocess(X_train, X_test):
    X_train = X_train.astype("float32") / 255.0
    X_test = X_test.astype("float32") / 255.0
    X_train = X_train[..., np.newaxis]
    X_test = X_test[..., np.newaxis]
    return X_train, X_test


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["mnist", "emnist", "synthetic"], default="mnist")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=128)
    args = parser.parse_args()

    if args.dataset == "mnist":
        (X_train, y_train, X_test, y_test), class_names = load_mnist()
    elif args.dataset == "emnist":
        (X_train, y_train, X_test, y_test), class_names = load_emnist(split="letters")
    else:
        print("Using synthetic dataset (no internet / dataset download required).")
        (X_train, y_train, X_test, y_test), class_names = generate_synthetic_character_dataset()

    print(f"Train shape: {X_train.shape}, Test shape: {X_test.shape}, Classes: {len(class_names)}")

    X_train, X_test = preprocess(X_train, X_test)
    input_shape = X_train.shape[1:]
    num_classes = len(class_names)

    model = build_cnn_model(input_shape=input_shape, num_classes=num_classes)
    model.summary()

    history = model.fit(
        X_train, y_train,
        validation_split=0.1,
        epochs=args.epochs,
        batch_size=args.batch_size,
        verbose=2,
    )

    # --- Evaluation ---
    y_pred_probs = model.predict(X_test)
    y_pred = np.argmax(y_pred_probs, axis=1)

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=class_names, digits=3))

    print("Confusion Matrix (first 10 classes shown if many):")
    cm = confusion_matrix(y_test, y_pred)
    print(cm[:10, :10])

    test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
    print(f"\nTest Accuracy: {test_acc:.4f}  |  Test Loss: {test_loss:.4f}")

    model.save(MODEL_PATH)
    print(f"Model saved to {MODEL_PATH}")

    # Save class names alongside the model for predict.py
    with open("class_names.txt", "w") as f:
        f.write("\n".join(class_names))

    # Training curves
    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.plot(history.history["accuracy"], label="train")
    plt.plot(history.history["val_accuracy"], label="val")
    plt.title("Accuracy")
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(history.history["loss"], label="train")
    plt.plot(history.history["val_loss"], label="val")
    plt.title("Loss")
    plt.legend()

    plt.tight_layout()
    plt.savefig("training_curves.png")
    print("Training curves saved to training_curves.png")


if __name__ == "__main__":
    main()
