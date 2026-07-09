"""
data_utils.py
-------------
Data loading utilities for handwritten character recognition.

Supports:
  - MNIST (digits 0-9) via tensorflow.keras.datasets.mnist (auto-downloads)
  - EMNIST (letters/full alphanumeric) via the `emnist` pip package (auto-downloads)
  - A synthetic fallback in case internet access to dataset mirrors is unavailable
    in your environment, so the pipeline can still be smoke-tested end-to-end.
"""

import numpy as np


def load_mnist():
    """Loads MNIST digits (0-9). Returns (X_train, y_train, X_test, y_test), class_names."""
    from tensorflow.keras.datasets import mnist
    (X_train, y_train), (X_test, y_test) = mnist.load_data()
    class_names = [str(i) for i in range(10)]
    return (X_train, y_train, X_test, y_test), class_names


def load_emnist(split: str = "letters"):
    """
    Loads EMNIST via the `emnist` package (pip install emnist).
    split: 'letters' (26 classes, a-z), 'balanced', 'byclass', 'bymerge', 'digits', 'mnist'
    Returns (X_train, y_train, X_test, y_test), class_names
    """
    from emnist import extract_training_samples, extract_test_samples
    X_train, y_train = extract_training_samples(split)
    X_test, y_test = extract_test_samples(split)

    if split == "letters":
        # EMNIST 'letters' labels are 1-indexed (1=a ... 26=z)
        y_train = y_train - 1
        y_test = y_test - 1
        class_names = [chr(ord('a') + i) for i in range(26)]
    else:
        class_names = [str(i) for i in sorted(set(y_train.tolist()))]

    return (X_train, y_train, X_test, y_test), class_names


def generate_synthetic_character_dataset(n_classes: int = 10, n_per_class: int = 200,
                                          img_size: int = 28, random_state: int = 42):
    """
    Generates synthetic 28x28 'character-like' images (blob/stroke patterns with
    class-dependent structure) purely so the CNN pipeline can be exercised without
    network access to download real datasets. NOT a substitute for real training data.
    """
    rng = np.random.default_rng(random_state)
    X, y = [], []

    for class_idx in range(n_classes):
        # Each class gets a distinct random "template" stroke pattern
        template = rng.random((img_size, img_size)) > 0.85
        cy, cx = rng.integers(8, 20, 2)

        for _ in range(n_per_class):
            img = template.astype(np.float32).copy()
            # jitter: random shift + noise per sample
            shift_y, shift_x = rng.integers(-2, 3, 2)
            img = np.roll(img, shift=(shift_y, shift_x), axis=(0, 1))
            noise = rng.random((img_size, img_size)) < 0.03
            img = np.clip(img + noise, 0, 1) * 255
            X.append(img.astype(np.uint8))
            y.append(class_idx)

    X = np.array(X)
    y = np.array(y)
    idx = rng.permutation(len(X))
    X, y = X[idx], y[idx]

    split = int(0.8 * len(X))
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]
    class_names = [str(i) for i in range(n_classes)]

    return (X_train, y_train, X_test, y_test), class_names
