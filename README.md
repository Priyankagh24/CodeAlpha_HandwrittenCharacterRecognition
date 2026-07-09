# Task 3: Handwritten Character Recognition

Identifies handwritten digits/characters using a CNN, trained on MNIST
(digits) or EMNIST (full alphabet), with an included CRNN architecture
reference for extending to full word/sentence recognition.

## Project Structure
```
task3_handwritten_recognition/
├── data_utils.py    # MNIST / EMNIST loaders + synthetic fallback
├── model.py          # CNN (single character) + CRNN (word-level) architectures
├── train.py           # Training + evaluation
├── predict.py          # Predict a character from an image file
├── requirements.txt
└── README.md
```

## Setup
```bash
pip install -r requirements.txt
```

## Datasets
- **MNIST** (10 digit classes): auto-downloads via
  `tensorflow.keras.datasets.mnist` the first time you run training —
  no manual setup needed (requires internet access).
- **EMNIST** (26 letter classes, `letters` split by default): auto-downloads
  via the `emnist` pip package the first time it's used.
- **Synthetic fallback**: if your environment has no internet access to
  the dataset mirrors, `--dataset synthetic` generates class-structured
  placeholder images so you can verify the full pipeline runs correctly.
  This is for pipeline testing only — train on real MNIST/EMNIST for
  meaningful accuracy.

## Train
```bash
python train.py --dataset mnist --epochs 10
python train.py --dataset emnist --epochs 10
python train.py --dataset synthetic --epochs 5   # no internet needed
```

This will:
1. Load/download the dataset and normalize pixel values
2. Train a CNN (Conv-BN-Conv-Pool ×2 blocks + dense head)
3. Print classification report (precision/recall/F1) and confusion matrix
4. Save the model to `handwritten_char_model.keras` and class labels to
   `class_names.txt`
5. Save training curves to `training_curves.png`

Expected accuracy: MNIST typically reaches ~99% test accuracy within 10
epochs on this architecture; EMNIST-letters typically reaches ~88-92%.

## Predict on a New Image
```bash
python predict.py path/to/character.png
```
The image is auto-converted to grayscale, resized to 28×28, and
auto-inverted if it looks like black-strokes-on-white (MNIST convention is
white-strokes-on-black).

## Extending to Full Word / Sentence Recognition (CRNN)
`model.py` includes `build_crnn_model()` — a CNN + Bidirectional-LSTM
architecture that outputs a per-timestep character distribution, intended
to be trained with **CTC (Connectionist Temporal Classification) loss** so
it can recognize variable-length sequences of characters (words/sentences)
without needing each character pre-segmented.

To wire this up fully you would need:
1. A word-level handwriting dataset with (image, transcription) pairs —
   e.g. the **IAM Handwriting Database** (https://fki.tuwien.ac.at/databases/iam-handwriting-database).
2. A `keras.backend.ctc_batch_cost` loss layer wrapping the model output,
   fed `(y_true, y_pred, input_length, label_length)`.
3. A CTC greedy or beam-search decoder at inference time
   (`keras.backend.ctc_decode`) to turn the per-timestep output into text.

This is intentionally left as a documented extension point rather than
bundled with a large external dataset, since IAM requires a manual
registration + download step.
