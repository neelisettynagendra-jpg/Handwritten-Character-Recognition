# ✍️ Handwritten Character Recognition System

**Recognising handwritten digits (0–9) and English letters (A–Z, a–z) with a Convolutional Neural Network, OpenCV and Streamlit**

A complete, self-contained deep-learning project that reads a single handwritten character from an uploaded image or a live drawing pad and predicts which of **62 classes** it is: digits `0–9`, uppercase `A–Z` and lowercase `a–z`.

Everything is free and open-source. The CNN is **built and trained from scratch** (no pretrained weights, no transfer learning, no paid APIs) on **MNIST** and **EMNIST ByClass**, and every prediction comes from the trained model's softmax output.

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Problem Statement](#2-problem-statement)
3. [Objectives](#3-objectives)
4. [Technologies Used](#4-technologies-used)
5. [Dataset Information](#5-dataset-information)
6. [System Architecture](#6-system-architecture)
7. [OpenCV Preprocessing Pipeline](#7-opencv-preprocessing-pipeline)
8. [CNN Architecture and Explanation](#8-cnn-architecture-and-explanation)
9. [Installation Instructions (Windows CMD)](#9-installation-instructions-windows-cmd)
10. [Training Instructions (Windows CMD)](#10-training-instructions-windows-cmd)
11. [Application Execution Instructions (Windows CMD)](#11-application-execution-instructions-windows-cmd)
12. [Model Evaluation and Results](#12-model-evaluation-and-results)
13. [Testing](#13-testing)
14. [Screenshots](#14-screenshots)
15. [Project Structure](#15-project-structure)
16. [Limitations and Future Improvements](#16-limitations-and-future-improvements)
17. [Troubleshooting](#17-troubleshooting)
18. [References](#18-references)

---

## 1. Project Overview

Handwritten character recognition is a classic computer-vision problem with direct practical value: digitising forms, reading postal codes and cheques, indexing handwritten notes, or building accessible input tools. This project delivers an end-to-end, reproducible system:

1. **Data pipeline** — automatically downloads MNIST and EMNIST ByClass, repairs the EMNIST image orientation, combines them into a 62-class dataset, makes a stratified train/validation split, and keeps a large held-out test set completely untouched.
2. **OpenCV preprocessing** — converts any uploaded photo, scan or screenshot into a clean, centred, normalized 28×28 grayscale character in the exact layout used by MNIST/EMNIST.
3. **From-scratch CNN** — three convolutional blocks (`Conv2D → BatchNorm → ReLU → MaxPool`), `Flatten`, two `Dropout` layers, a `Dense` feature layer and a 62-way `Softmax` output, trained with Adam and sparse categorical cross-entropy.
4. **Evaluation** — accuracy and loss curves, a 62×62 confusion matrix, a per-character classification report, and sample test predictions, all saved as files and visualised in the app.
5. **Streamlit application** — four pages: **Home**, **Character Recognition** (image upload), **Drawing Pad** (mouse/touch drawing), and **Model Performance** (graphs and reports).
6. **Command-line tools** — `train.py`, `evaluate.py`, and `predict.py` for training, re-evaluation and single-image prediction outside the browser.
7. **Automated tests** — 39 pytest tests covering preprocessing, dataset helpers, the CNN architecture, model save/load, prediction logic, and evaluation outputs.

The repository already contains a **fully trained model** (`models/character_model.keras`), its evaluation graphs (`outputs/`) and browser-captured UI screenshots (`screenshots/`), so the Streamlit app can be started immediately.

---

## 2. Problem Statement

Given a single image containing one handwritten character — a digit or an English letter — the system must:

- accept real-world inputs in **PNG, JPG or JPEG** format, including variations in size, background brightness, colour, slight rotation, uneven lighting and noise;
- isolate the character from the background automatically, without manual cropping;
- classify it into **one of 62 classes** (`0–9`, `A–Z`, `a–z`);
- report a **confidence score** (the softmax probability of the predicted class) and the top alternative characters;
- run entirely on a regular CPU-only computer using free and open-source software, with **no pretrained models, no hard-coded predictions and no paid APIs**;
- degrade gracefully with clear error messages when the image is blank, corrupt, in the wrong format, or when the trained model is missing.

This is harder than the usual 10-class MNIST digit task because several characters are genuinely ambiguous across cases in a single isolated image (`0`/`O`/`o`, `1`/`I`/`l`, `5`/`S`/`s`, `2`/`Z`/`z`, `c`/`C`, `p`/`P`, `u`/`U`, `v`/`V`, `w`/`W`, `x`/`X`, `y`/`Y`), and because lowercase letters are much rarer in the training data than digits.

---

## 3. Objectives

- Build a reproducible data pipeline for **MNIST + EMNIST ByClass** that yields all 62 classes with no data leakage between training, validation and test splits.
- Implement a robust **OpenCV preprocessing pipeline**: grayscale conversion, noise removal, illumination correction, automatic polarity detection (dark-on-light and light-on-dark), Otsu thresholding, connected-component cleaning, cropping, aspect-preserving resize, centre-of-mass centring and normalization.
- Implement and train a **Convolutional Neural Network from scratch** that contains `Conv2D`, ReLU, `MaxPooling2D`, `Flatten`, `Dense`, `Dropout` and `Softmax` layers.
- Evaluate the trained model honestly on a held-out test set with **accuracy, loss, precision, recall, F1, a confusion matrix and sample predictions**.
- Provide an interactive **Streamlit UI** with image upload, a drawing pad, and a model-performance dashboard.
- Provide a **CLI** for prediction and re-evaluation, plus a **test suite** that verifies preprocessing and the full model/inference/evaluation pipeline.
- Document exact **Windows CMD** commands for installation, training, evaluation and running the app.

---

## 4. Technologies Used

| Area | Tools / libraries |
|---|---|
| Language | Python 3.11+ (verified on Python 3.13.15) |
| Deep learning | TensorFlow 2.22.1, Keras 3.16.0 |
| Image preprocessing | OpenCV (`opencv-python-headless` 4.14.0.94) |
| Numerical / data handling | NumPy 2.5.5, pandas 3.1.2, scikit-learn 1.10.0 |
| Visualisation | Matplotlib 3.11.2 |
| Web interface | Streamlit 1.68.0 + a self-contained vanilla HTML/CSS/JS custom component for the drawing pad |
| Downloading datasets | `requests` |
| Testing | pytest 9.2.0 |
| Datasets | MNIST and EMNIST ByClass (both free and open) |

All libraries are free and open-source. No paid API, cloud service, GPU or pretrained model is required.

---

## 5. Dataset Information

### 5.1 Sources

| Dataset | Content | Train | Test | Image size |
|---|---|---|---|---|
| **MNIST** | Handwritten digits 0–9 | 60,000 | 10,000 | 28×28 grayscale |
| **EMNIST ByClass** | Handwritten digits, uppercase and lowercase letters (62 classes) | 697,932 | 116,323 | 28×28 grayscale |
| **Combined (this project)** | Digits 0–9, uppercase A–Z, lowercase a–z | **757,932** | **126,323** | 28×28 grayscale |

- MNIST is fetched from `https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz` (~11 MB).
- EMNIST ByClass is fetched from `https://biometrics.nist.gov/cs_links/EMNIST/gzip.zip` (~562 MB archive). Only the four ByClass IDX files and the mapping file are extracted into `dataset/emnist_byclass/`; the downloaded archive is removed after successful extraction.
- Downloads happen automatically the first time `train.py` or `evaluate.py` needs them. `predict.py` and the Streamlit app do not download the datasets — they only need the saved files in `models/`. The raw dataset files are excluded from Git by `.gitignore`.

### 5.2 Why EMNIST ByClass instead of EMNIST Balanced?

EMNIST is published in several splits. The commonly used **Balanced** split contains only **47 classes** — it omits 19 lowercase letters (for example `c`, `i`, `j`, `l`, `o`, `s`, `v`, `w`, `x`, `z` are merged into uppercase or missing). That makes a 62-class digit + uppercase + lowercase recogniser impossible. **ByClass** contains all **62 classes** in the exact order `0–9`, `A–Z`, `a–z`, which matches the label convention used by this project. Digits already share the same labels in both datasets, so no label remapping is required.

### 5.3 EMNIST orientation fix

The raw EMNIST IDX files store images transposed relative to MNIST (NIST wrote them in column-major order). `src/dataset.py` corrects every EMNIST image with `np.transpose(images, (0, 2, 1))`, restoring normal upright reading orientation. This was verified visually on real samples before training.

### 5.4 Training pool, stratified cap and splits

| Stage | Images | Notes |
|---|---|---|
| Combined training pool (EMNIST ByClass train + MNIST train) | 757,932 | All 62 classes present |
| After **stratified cap** of 10,000 images per class | 388,564 | Every class keeps up to 10,000 samples; rare lowercase letters are untouched; digits are capped |
| Training split (90% of the capped pool, stratified) | 349,709 | Used for gradient updates |
| Validation split (10% of the capped pool, stratified) | 38,855 | Used for checkpointing, early stopping and LR scheduling |
| **Held-out test set** (EMNIST ByClass test + MNIST test) | **126,323** | **Never capped, never used for training or model selection** |

Why the cap? The uncapped pool is dominated by digits (about 405k of 758k images), which makes each CPU epoch slow (~7+ minutes) and over-represents digits. Keeping at most 10,000 images per class before the split keeps every one of the 62 classes (the rarest training class, `j`, still contributes 1,706 training images), gives a more balanced training signal, and keeps one epoch practical on a CPU (~3.2 minutes). The test set is always evaluated in full. Pass `--max-per-class 0` to `train.py` to train on all 757,932 images.

Per-split, per-character counts are written to [`outputs/class_distribution.csv`](outputs/class_distribution.csv).

### 5.5 Data augmentation

Only during training, Keras preprocessing layers apply light random affine transformations that are disabled automatically at inference time:

- `RandomRotation(0.04)` — small random rotations;
- `RandomTranslation(0.06, 0.06)` — small horizontal/vertical shifts;
- `RandomZoom(0.06, 0.06)` — small zoom in/out;
- `fill_value=0.0` keeps the background black after transformation (foreground is white = 1.0).

This makes the classifier more tolerant of the slightly tilted or off-centre characters produced by real photos and by drawing with a mouse.

### 5.6 Class list and order

`config.CLASS_NAMES = list("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz")`, saved to `models/class_names.json` during training. Every output index maps to exactly this order.

---

## 6. System Architecture

```
                 ┌──────────────────────────────┐
                 │  PNG / JPG / JPEG upload     │
                 │  or Drawing Pad PNG data URL │
                 └──────────────┬───────────────┘
                                ▼
                 ┌──────────────────────────────┐
                 │  OpenCV preprocessing        │
                 │  src/preprocessing.py        │
                 │  grayscale → denoise →       │
                 │  polarity → illumination →   │
                 │  Otsu → component clean →    │
                 │  crop → 20×20 → 28×28 → /255  │
                 └──────────────┬───────────────┘
                                ▼  float32 (1, 28, 28, 1) in [0, 1]
                 ┌──────────────────────────────┐
                 │  Trained CNN                 │
                 │  models/character_model.keras│
                 │  171,446 parameters          │
                 └──────────────┬───────────────┘
                                ▼  62 softmax probabilities
        ┌───────────────────────┼────────────────────────┐
        ▼                       ▼                        ▼
  Streamlit UI            CLI predict.py          tests / evaluation
  (Home, Upload,          (ranked top-k           (confusion matrix,
   Drawing Pad,            predictions +           precision / recall /
   Performance)            confidence)             F1, sample gallery)
```

**Training flow** (`train.py`):

1. Set random seeds (Python, NumPy, TensorFlow) for reproducibility.
2. Download/load MNIST + EMNIST ByClass, fix orientation, concatenate.
3. Apply the stratified per-class cap, then make a stratified 90/10 train/validation split.
4. Build `tf.data` pipelines that scale `uint8` images to `float32 [0, 1]` on the fly and shuffle training batches.
5. Build the CNN from scratch and train with callbacks: best-checkpoint saving on `val_accuracy`, early stopping, learning-rate reduction on `val_loss` plateau, CSV logging and NaN termination.
6. Reload the best validation checkpoint, evaluate it on the untouched 126,323-image test set, and write graphs, reports, metrics and sample predictions to `outputs/`.

**Inference flow** (`src/prediction.py`, used by both `app.py` and `predict.py`):

1. Decode bytes to an image with OpenCV, preprocess it, validate shape/range.
2. Run the model with `training=False`; normalise the softmax output to sum to 1.
3. Pick `argmax` → predicted character and confidence; return the top-k ranked alternatives.

---

## 7. OpenCV Preprocessing Pipeline

Implemented in [`src/preprocessing.py`](src/preprocessing.py). Every uploaded image or drawing goes through the same deterministic pipeline:

| Step | Operation | Purpose |
|---|---|---|
| 1 | **Decode & grayscale** — `cv2.imdecode` → grayscale; RGBA images are composited onto white (dark ink) or black (light ink) based on the opaque pixels; floating-point images are scaled to 8-bit | Accepts PNG/JPG/JPEG, grayscale, BGR, BGRA, transparent PNGs |
| 2 | **Denoise** — Gaussian blur (3×3) | Removes sensor noise and paper grain without erasing thin strokes |
| 3 | **Polarity detection** — median intensity of the image border; if the background is dark (< 127), the image is inverted | Handles both dark ink on light paper and light ink on a dark board |
| 4 | **Illumination correction** — for images at least 64 px, divide by a heavily blurred estimate of the background and re-blur lightly | Removes shadows and uneven page lighting in photos |
| 5 | **Otsu thresholding** — `THRESH_BINARY_INV + THRESH_OTSU` | Automatically separates ink (white = foreground) from background (black) |
| 6 | **Connected-component noise removal** — keep components whose area is at least `max(4 px, 1% of the largest component)` | Deletes specks and scan artefacts while preserving dots on `i` and `j` (verified by a test) |
| 7 | **Crop** to the union bounding box of the kept components | Removes empty margins, making the input scale-invariant |
| 8 | **Resize & pad** — scale the crop (preserving aspect ratio) to fit a 20×20 box inside a 28×28 black canvas (area interpolation when shrinking, cubic when enlarging) | Matches the 20-pixel glyph size used by MNIST/EMNIST |
| 9 | **Centre by centre of mass** — shift the glyph so its centre of mass is at the canvas centre, clipped to at most ±4 px | Aligns asymmetric characters (`7`, `L`, `P`, …) consistently with the training data |
| 10 | **Normalize** — convert to `float32` in `[0, 1]` and add a channel dimension → shape `(28, 28, 1)` | Input expected by the CNN |

Intermediate images (`grayscale`, `thresholded`, `cropped`, `padded`) are stored in a `PreprocessResult` dataclass and displayed step by step on the Character Recognition page.

**Error handling:** empty files, corrupt or fake images, fully transparent PNGs, blank/constant images, tiny noise-only images, images without recoverable strokes and invalid parameters all raise a `PreprocessingError` with a user-friendly message instead of crashing.

---

## 8. CNN Architecture and Explanation

### 8.1 Network diagram

```
Input (28, 28, 1)  — normalised grayscale character
   │  training only: RandomRotation → RandomTranslation → RandomZoom
   ▼
Conv2D(24, 3×3) → BatchNorm → ReLU → MaxPool(2×2)      → (14, 14, 24)
   ▼
Conv2D(48, 3×3) → BatchNorm → ReLU → MaxPool(2×2)      → (7, 7, 48)
   ▼
Conv2D(96, 3×3) → BatchNorm → ReLU → MaxPool(2×2)      → (3, 3, 96)
   ▼
Flatten                                                → (864)
   ▼
Dropout(0.35) → Dense(128, ReLU) → Dropout(0.35)       → (128)
   ▼
Dense(62, Softmax)                                     → 62 character probabilities
```

### 8.2 Layer-by-layer summary

| Stage | Layers | Output shape | Parameters | Role |
|---|---|---|---|---|
| Input | `character_image` | (28, 28, 1) | 0 | Normalised grayscale character |
| Augmentation (training only) | `RandomRotation(0.04)`, `RandomTranslation(0.06)`, `RandomZoom(0.06)` | (28, 28, 1) | 0 | Regularisation; disabled at inference |
| Block 1 | `Conv2D(24, 3×3, same)` + BatchNorm + ReLU + `MaxPooling2D(2×2)` | (14, 14, 24) | 312 | Detects edges and stroke ends |
| Block 2 | `Conv2D(48, 3×3, same)` + BatchNorm + ReLU + `MaxPooling2D(2×2)` | (7, 7, 48) | 10,560 | Combines edges into corners, curves and junctions |
| Block 3 | `Conv2D(96, 3×3, same)` + BatchNorm + ReLU + `MaxPooling2D(2×2)` | (3, 3, 96) | 41,856 | Learns higher-level shape parts (loops, bars, hooks) |
| Feature vector | `Flatten` | (864) | 0 | Unrolls the 3×3×96 feature maps |
| Regularisation | `Dropout(0.35)` | (864) | 0 | Prevents co-adaptation of features |
| Dense features | `Dense(128, ReLU)` | (128) | 110,720 | Combines features into character concepts |
| Regularisation | `Dropout(0.35)` | (128) | 0 | Further reduces overfitting |
| Output | `Dense(62, Softmax)` | (62) | 7,998 | Probability distribution over the 62 characters |
| **Total** | | | **171,446** | All weights trained from scratch |

### 8.3 What each component does

- **Convolution (`Conv2D`)** — a 3×3 learnable filter slides over the image and fires when it sees a local pattern. Multiple filters produce multiple feature maps. Three stacked stages with 24 → 48 → 96 filters learn increasingly complex features; `padding="same"` keeps spatial size unchanged inside a block.
- **ReLU** — `max(0, x)` introduces non-linearity, letting the network model curves, loops and stroke intersections instead of only linear combinations.
- **Batch Normalization** — stabilises activations and speeds up convergence on a compact CPU-friendly network.
- **MaxPooling** — takes the strongest activation in each 2×2 window, halving the spatial size (28 → 14 → 7 → 3). This reduces computation, enlarges the receptive field and gives small tolerance to shifts and distortions.
- **Flatten** — converts the final 3×3×96 feature maps into an 864-value vector for the dense classifier.
- **Dropout (35%)** — randomly switches off 35% of activations during training, forcing the network to learn redundant representations and generalise better.
- **Dense layers** — a 128-unit ReLU layer combines the extracted features, and the final 62-unit layer produces one score per character.
- **Softmax** — turns the 62 scores into probabilities that sum to 1. The predicted character is the class with the highest probability; that probability is reported as **confidence**.

### 8.4 Training configuration

| Setting | Value |
|---|---|
| Loss function | Sparse categorical cross-entropy |
| Optimizer | Adam, initial learning rate `1e-3` |
| Metric | Accuracy |
| Batch size | 256 |
| Maximum epochs | 10 |
| Validation fraction | 10% of the capped training pool, stratified per class |
| Learning-rate schedule | `ReduceLROnPlateau` on `val_loss`: factor 0.5, patience 2, min LR `1e-5` |
| Early stopping | Monitor `val_accuracy`, patience 3, `min_delta=1e-4`, restore best weights |
| Checkpointing | `ModelCheckpoint` saves only the epoch with the best `val_accuracy` to `models/character_model.keras` |
| Other callbacks | `CSVLogger` (per-epoch log), `TerminateOnNaN` |
| Random seed | 42 (Python, NumPy, TensorFlow) |
| Data augmentation | On by default (`--no-augmentation` to disable) |

**Training environment used for the delivered model:** Windows 11, Intel Core i3-1315U (6 cores / 8 threads), 15.7 GB RAM, CPU only (no GPU), Python 3.13.15, TensorFlow 2.22.1. The compact channel widths keep the network at ~171k parameters so training is feasible on a laptop CPU.

### 8.5 Saved artifacts

| File | Contents |
|---|---|
| `models/character_model.keras` | Complete Keras model: architecture + trained weights (reloadable with `keras.models.load_model(..., compile=False)`) |
| `models/class_names.json` | Ordered list of the 62 class names |
| `models/model_metadata.json` | Architecture description, dataset sizes, cap, hyperparameters, epochs completed, training time, seed, TensorFlow version, timestamp |

---

## 9. Installation Instructions (Windows CMD)

### 9.1 Prerequisites

- Windows 10 or Windows 11 (64-bit).
- **Python 3.11 or newer, 64-bit** (the delivered model was trained with Python 3.13.15). During installation, tick *"Add python.exe to PATH"*.
- About **3 GB free disk space** (datasets ~800 MB extracted, TensorFlow and packages ~1–2 GB).
- An internet connection for the first dependency installation and the first dataset download.

### 9.2 Exact Windows CMD steps

Open **Command Prompt** (`cmd.exe`) and run:

```bat
cd /d D:\codealpatasks\handwritten-recognition

py -3.13 -m venv .venv
.venv\Scripts\activate.bat

python -m pip install --upgrade pip
pip install -r requirements.txt
```

Notes:

- If the `py` launcher is not installed, replace `py -3.13 -m venv .venv` with `python -m venv .venv` (or use the Python version you have: `py -3.11 -m venv .venv`, `py -3.12 -m venv .venv`).
- After activating the virtual environment, the prompt starts with `(.venv)` and `python` / `pip` refer to the environment's Python.
- `requirements.txt` installs TensorFlow, Keras, OpenCV (headless), NumPy, pandas, Matplotlib, scikit-learn, Streamlit, requests and pytest. No extra system packages are needed (the headless OpenCV wheel avoids GUI dependencies).

---

## 10. Training Instructions (Windows CMD)

From the project root with the virtual environment activated:

```bat
cd /d D:\codealpatasks\handwritten-recognition
.venv\Scripts\activate.bat

python train.py
```

What happens on the first run:

1. MNIST (~11 MB) is downloaded to `dataset\mnist.npz`.
2. EMNIST ByClass (~562 MB archive) is downloaded to `dataset\downloads\emnist-gzip.zip`; the four `.gz` IDX files and the mapping are extracted to `dataset\emnist_byclass\` and the archive is deleted.
3. The data are combined, capped per class, split into training/validation, and the CNN is trained for up to 10 epochs (with early stopping, best-checkpoint saving and learning-rate reduction).
4. The best checkpoint is reloaded and evaluated on the full 126,323-image held-out test set.
5. All artifacts are written to `models\` and `outputs\`.

In the delivered run (CPU only: Intel Core i3-1315U, 6 cores / 8 threads) training completed **10 epochs in 31.7 minutes** (about 3.2 minutes per epoch), followed by test-set evaluation; the whole script took **32.1 minutes**.

### 10.1 Useful training options

| Command | Effect |
|---|---|
| `python train.py` | Default run: up to 10 epochs, batch 256, LR 1e-3, stratified cap 10,000/class, augmentation on |
| `python train.py --epochs 15` | Train for up to 15 epochs |
| `python train.py --max-per-class 0` | Use the **full** 757,932-image training pool (no cap; slower, roughly 7+ minutes per epoch on this CPU) |
| `python train.py --max-per-class 5000` | Stronger cap (5,000 images per class) for faster experiments |
| `python train.py --batch-size 128 --learning-rate 0.0005` | Change batch size / initial learning rate |
| `python train.py --patience 4` | Change early-stopping patience |
| `python train.py --no-augmentation` | Disable random rotation/translation/zoom layers |
| `python train.py --val-fraction 0.15 --seed 123` | Change validation fraction / random seed |
| `python evaluate.py` | Re-evaluate the saved model on the test set **without retraining** (regenerates graphs and reports) |
| `python train.py --epochs 1 --max-per-class 64 --batch-size 128 --patience 1` | Very fast smoke run (a couple of minutes, mostly data loading and test evaluation) that overwrites the model with a weak one — useful only to verify the pipeline works |

> ⚠️ A smoke run or a short training run **overwrites** `models\character_model.keras` and the files in `outputs\`. Re-run the full `python train.py` afterwards to restore a strong model.

### 10.2 Outputs written by training and evaluation

| File | Description |
|---|---|
| `models\character_model.keras` | Best-validation checkpoint of the trained CNN |
| `models\class_names.json` | Ordered 62 class names |
| `models\model_metadata.json` | Training configuration and dataset metadata |
| `outputs\accuracy.png` | Training vs validation accuracy per epoch |
| `outputs\loss.png` | Training vs validation loss per epoch |
| `outputs\confusion_matrix.png` | Row-normalised 62×62 confusion matrix on the test set |
| `outputs\confusion_matrix_counts.csv` | Raw counts for every true/predicted pair |
| `outputs\classification_report.csv` | Per-character precision, recall, F1 and support |
| `outputs\sample_predictions.png` | 16 held-out test images with predicted vs true labels |
| `outputs\metrics.json` | Headline metrics (accuracy, loss, macro/weighted precision/recall/F1, history) |
| `outputs\training_history.json` | Per-epoch accuracy/loss values |
| `outputs\training_log.csv` | Epoch-by-epoch log written during training |
| `outputs\class_distribution.csv` | Per-character sample counts for train, validation and test splits |

---

## 11. Application Execution Instructions (Windows CMD)

### 11.1 Start the Streamlit app

```bat
cd /d D:\codealpatasks\handwritten-recognition
.venv\Scripts\activate.bat

streamlit run app.py
```

Streamlit prints a local URL (by default **http://localhost:8501**) and normally opens it in your default browser. If it does not open automatically, copy that URL into Chrome/Edge/Firefox. Press `Ctrl+C` in the terminal to stop the server.

### 11.2 Pages in the app

| Page | What it does |
|---|---|
| **Home** | Project introduction, supported characters (all 62), an illustrated explanation of how the CNN recognises a character, dataset and training summary |
| **Character Recognition** | Upload a PNG, JPG or JPEG (max 10 MB); shows the uploaded image, the OpenCV preprocessing stages (grayscale, thresholded + denoised, cropped, centred 28×28 model input), the predicted character, confidence, confidence badge, top-5 probabilities and bounding-box details |
| **Drawing Pad** | Draw a single character with the mouse, trackpad, stylus or touchscreen; **Clear** erases the pad and resets the result; **Predict** sends the drawing to the model and shows the predicted character, confidence, top-5 probabilities and the preprocessed 28×28 input |
| **Model Performance** | Headline metrics (training/validation/test accuracy, macro F1, test loss) and four tabs: **Training Curves** (accuracy + loss graphs and epoch table), **Confusion Matrix** (heatmap, most frequent confusions, CSV/PNG downloads), **Per-Class Metrics** (filterable table and bar chart for digits/uppercase/lowercase), **Test Examples** (sample predictions gallery) plus model architecture/training details |

The sidebar shows whether the trained model is loaded (with test accuracy) and lets you switch pages. Every page handles missing artifacts gracefully with instructions instead of crashing.

### 11.3 Sample images for testing the upload page

The `samples\` folder contains eight ready-to-upload PNGs (280×280, dark ink on lightly tinted paper, slightly rotated):

| File | Expected character |
|---|---|
| `samples\digit_3.png` | `3` |
| `samples\digit_7.png` | `7` |
| `samples\uppercase_A.png` | `A` |
| `samples\uppercase_G.png` | `G` |
| `samples\lowercase_a.png` | `a` |
| `samples\lowercase_e.png` | `e` |
| `samples\lowercase_g.png` | `g` |
| `samples\lowercase_k.png` | `k` |

### 11.4 Command-line prediction

```bat
python predict.py samples\digit_3.png
python predict.py samples\uppercase_A.png --top-k 3
python predict.py samples\lowercase_g.png --top-k 5 --model models\character_model.keras
```

The command prints the detected bounding box, whether the background was inverted, the predicted character, the confidence and the ranked top-k probabilities. It exits with a clear error message and non-zero status for missing files, unsupported extensions, corrupt images, blank images or a missing model.

### 11.5 Re-evaluate, test and inspect

```bat
python evaluate.py
python -m pytest -q
python -m pytest tests\test_preprocessing.py -v
python -m pytest tests\test_pipeline.py -v
```

- `python evaluate.py` reloads `models\character_model.keras` and recomputes every test-set artifact in `outputs\` without retraining.
- `python -m pytest -q` runs the full test suite (39 tests; takes about 15–20 seconds, most of it spent importing TensorFlow for the model tests).
- The trained model can also be loaded directly in Python:

```python
from src.model import load_trained_model
model = load_trained_model("models/character_model.keras")
model.summary()
```

---

## 12. Model Evaluation and Results

All numbers below were produced by the delivered training run (`python train.py`, seed 42, 10,000/class cap, 10 epochs requested, 10 completed) on the **untouched 126,323-image held-out test set** and are stored in [`outputs/metrics.json`](outputs/metrics.json). They are generated by the code, never hard-coded.

### 12.1 Headline metrics

| Metric | Value |
|---|---|
| Test accuracy | **85.73%** (14.27% error rate) |
| Test loss (sparse categorical cross-entropy) | 0.3860 |
| Macro precision (62 classes) | 72.97% |
| Macro recall (62 classes) | 71.39% |
| Macro F1 (62 classes) | **69.64%** |
| Weighted F1 | 83.86% |
| Best validation accuracy | 80.70% (epoch 10) |
| Final training accuracy / validation accuracy | 79.82% / 80.70% |
| Test samples evaluated | 126,323 |
| Training / validation samples | 349,709 / 38,855 |

The model was selected by validation accuracy only; the test set was never used for tuning, early stopping or checkpoint selection.

**Why is test accuracy (85.73%) higher than validation accuracy (80.70%)?** Because the two sets have different class mixes. The validation split is drawn from the per-class-capped training pool, where every class contributes at most 10,000 images, so digits make up only 25.7% of it (100,000 of 388,564 images). The untouched test set keeps the natural EMNIST + MNIST distribution: digits 67,918 (53.8%), uppercase 31,346 (24.8%) and lowercase 27,059 (21.4%). Digits are by far the easiest group (95.10% accuracy, see §12.5), so the test average is higher. Macro F1 (69.64%) weights all 62 characters equally and is the better summary of performance across the rarer lowercase letters.

### 12.2 Training and validation curves

![Training and validation accuracy](outputs/accuracy.png)

![Training and validation loss](outputs/loss.png)

### 12.3 Epoch-by-epoch history

| Epoch | Train loss | Train accuracy | Val loss | Val accuracy | Learning rate |
|---:|---:|---:|---:|---:|---:|
| 1 | 1.3087 | 60.67% | 0.5939 | 78.50% | 1e-03 |
| 2 | 0.7465 | 74.31% | 0.6243 | 77.39% | 1e-03 |
| 3 | 0.6751 | 76.24% | 0.5359 | 79.62% | 1e-03 |
| 4 | 0.6390 | 77.29% | 0.5587 | 79.20% | 1e-03 |
| 5 | 0.6143 | 78.06% | 0.5366 | 79.31% | 1e-03 |
| 6 | 0.5858 | 78.91% | 0.5090 | 80.14% | 5e-04 |
| 7 | 0.5733 | 79.26% | 0.5072 | 80.22% | 5e-04 |
| 8 | 0.5654 | 79.45% | 0.4962 | 80.47% | 5e-04 |
| 9 | 0.5605 | 79.65% | 0.5119 | 79.96% | 5e-04 |
| 10 | 0.5531 | 79.82% | 0.4961 | 80.70% | 5e-04 |

### 12.4 Confusion matrix

![Normalized confusion matrix on the test set](outputs/confusion_matrix.png)

Rows are true characters, columns are predicted characters; each row is normalised by its true-class count (diagonal = recall). With 62 classes the grid is dense, so diagonal values and off-diagonal cells of at least 0.05 are labelled; exact counts for every pair are in [`outputs/confusion_matrix_counts.csv`](outputs/confusion_matrix_counts.csv). The full matrix is also browsable at high resolution in the **Model Performance → Confusion Matrix** tab.

**Most frequent confusions on the test set:**

| True character | Predicted as | Count | % of true class | True class total |
|:---:|:---:|---:|---:|---:|
| `O` | `0` | 2,843 | 68.41% | 4,156 |
| `l` | `1` | 1,750 | 69.03% | 2,535 |
| `I` | `1` | 1,171 | 57.18% | 2,048 |
| `1` | `l` | 779 | 10.44% | 7,465 |
| `S` | `5` | 520 | 14.82% | 3,508 |
| `m` | `M` | 463 | 99.78% | 464 |
| `u` | `U` | 439 | 91.08% | 482 |
| `c` | `C` | 420 | 97.22% | 432 |
| `f` | `F` | 375 | 93.75% | 400 |
| `s` | `S` | 348 | 79.63% | 437 |

### 12.5 Per-character analysis

**By character group** (computed from [`outputs/classification_report.csv`](outputs/classification_report.csv)):

| Group | Classes | Test images | Accuracy (row sum) | Macro precision | Macro recall | Macro F1 |
|---|---:|---:|---:|---:|---:|---:|
| Digits (0–9) | 10 | 67,918 | 95.10% | 90.44% | 95.18% | 92.45% |
| Uppercase (A–Z) | 26 | 31,346 | 80.73% | 77.41% | 88.53% | 81.27% |
| Lowercase (a–z) | 26 | 27,059 | 68.00% | 61.82% | 45.11% | 49.23% |
| **All 62 characters** | 62 | 126,323 | 85.73% | 72.97% | 71.39% | 69.64% |

- **Strongest characters (highest F1):** `3` (99.2% F1, 99.3% recall), `7` (98.7% F1, 98.9% recall), `e` (97.8% F1, 97.1% recall), `8` (97.5% F1, 97.2% recall), `4` (97.1% F1, 97.1% recall), `d` (97.0% F1, 98.6% recall)
- **Hardest characters (lowest F1):** `s` (0.0% F1, 437 test images), `o` (0.0% F1, 466 test images), `m` (0.0% F1, 464 test images), `c` (0.0% F1, 432 test images), `f` (0.0% F1, 400 test images), `u` (4.0% F1, 482 test images), `p` (10.6% F1, 368 test images), `y` (26.1% F1, 381 test images)

**Why the remaining errors happen:** a single isolated handwritten character often carries no context to disambiguate case. `0`/`O`/`o`, `1`/`I`/`l`, `5`/`S`/`s`, `2`/`Z`/`z`, `c`/`C`, `p`/`P`, `u`/`U`, `v`/`V`, `w`/`W`, `x`/`X` and `y`/`Y` can be drawn almost identically. In addition, lowercase letters such as `j`, `q`, `z`, `f` and `g` have far fewer training examples than digits. Test-set accuracy is a weighted average, so it is dominated by digits and uppercase letters (which have the most samples); macro F1 weights all 62 classes equally and is therefore lower.

### 12.6 Sample predictions on unseen test images

![Sample predictions on held-out test images](outputs/sample_predictions.png)

Green titles are correct predictions, red titles are mistakes. All images are from the held-out test set and were never seen during training.

### 12.7 Reproducibility

- Fixed seed 42 for Python, NumPy and TensorFlow; deterministic stratified cap and split.
- All figures and tables in this section can be regenerated from the saved model with `python evaluate.py` (the `evaluated_at_utc` timestamp in `metrics.json` changes, the metric values do not).
- The evaluation pipeline was independently checked by `evaluate.py` after training: accuracy, loss, macro/weighted F1 and the confusion matrix matched the values written by `train.py`.

---

## 13. Testing

The test suite lives in `tests\` and is configured by `pytest.ini` (`testpaths = tests`, `pythonpath = .`). **All 39 tests pass.**

```bat
cd /d D:\codealpatasks\handwritten-recognition
.venv\Scripts\activate.bat
python -m pytest -q
```

Expected summary: `39 passed` (about 15–20 seconds; most of the time is the TensorFlow import for the model tests).

| Test file | Tests | What is covered |
|---|---|---|
| `tests\test_preprocessing.py` | 19 | Output shape/dtype/range, convenience wrapper, dark-on-light vs light-on-dark equivalence, crop/scale/centring and centre of mass, noise-speck removal, preservation of the dot on `i`, uneven illumination gradient, BGR colour images, transparent PNGs (dark ink on white, light ink on dark, fully transparent rejected), blank/constant images, empty/invalid/NaN inputs, decoding valid/invalid/fake-extension bytes, PNG and JPEG file loading, missing/corrupt files, custom output size and float inputs, invalid parameters — each error raises a clear `PreprocessingError` |
| `tests\test_pipeline.py` | 20 | `limit_per_class` keeps every class and is deterministic; stratified split is disjoint, stratified and preserves totals; `tf.data` dataset normalisation and batching; CNN has 3 Conv2D, 3 MaxPooling2D, Flatten, 2 Dense, 2 Dropout, ReLU and a 62-way Softmax output producing valid probabilities; model save/load round-trip matches outputs; missing model raises `ModelNotFoundError`; prediction uses the model's probabilities (changing the model output changes the prediction) and validates inputs; `predict_from_image` integrates preprocessing + prediction; class-name validation; `is_model_available`; training-history JSON/CSV and curve plotting; confusion matrix, classification report and sample gallery generation |

**Manual and automated UI verification performed for this delivery:**

- `streamlit.testing.v1.AppTest` rendered all four pages without exceptions; the image-upload flow returned the expected character and confidence; corrupt and blank uploads produced friendly errors instead of tracebacks.
- A real headless Chrome session (Playwright) against the running Streamlit server verified: Home page content (`62` classes, `126,323` test images, `85.7%` test accuracy), uploading `samples\digit_3.png` (predicted `3`, 100.00%), uploading a corrupt `.png` (friendly error), drawing an `A` (predicted `A`, 99.79%) and a `7` (predicted `7`, 99.94%) on the drawing pad with the mouse and predicting both correctly, the pad status returning to "Ready - press Predict" after each prediction, **Clear** resetting the canvas and result, pressing **Predict** on an empty pad showing "Draw a character first", and all four Model Performance tabs rendering their charts/tables. The screenshots in [`screenshots/`](screenshots/) were captured during this verification, with zero browser console errors.
- `python predict.py` was tested on the provided sample images (8/8 correct) and on invalid inputs (missing file, unsupported extension, corrupt bytes, blank image, missing model, corrupt model).
- The app was also tested with `models\character_model.keras` temporarily renamed: Character Recognition, Drawing Pad and Model Performance show the "Trained model not found" callout with the exact `python train.py` / `streamlit run app.py` code block, and Home shows a "Model not trained yet" callout plus the sidebar "Model not trained" badge — no page crashes. With `outputs\metrics.json` missing, Home shows an informational message and Model Performance shows "Evaluation results not found" with `python evaluate.py`. With a corrupt model file, uploading an image produces a friendly "Prediction failed" alert instead of a traceback.

---

## 14. Screenshots

The following screenshots were captured from the running Streamlit app in headless Chrome at 1440 px width (see `screenshots\`).

### Home page

![Home page – hero and supported characters](screenshots/01_home_top.png)

### Character Recognition (uploaded image)

![Character Recognition – predicted character and confidence](screenshots/02_upload_result.png)

![Character Recognition – OpenCV preprocessing steps](screenshots/02_upload_preprocessing.png)

### Drawing Pad

![Drawing Pad – drawn "A" recognised with high confidence](screenshots/03_drawing_result.png)

### Model Performance

![Model Performance – headline metrics and training curves](screenshots/04_performance_overview.png)

![Model Performance – confusion matrix tab](screenshots/04_performance_confusion.png)

![Model Performance – per-class metrics tab](screenshots/04_performance_per_class.png)

![Model Performance – test examples tab](screenshots/04_performance_examples.png)

---

## 15. Project Structure

```
handwritten-recognition/
├── app.py                              # Streamlit UI (Home, Character Recognition, Drawing Pad, Model Performance)
├── train.py                            # Download → cap → split → train → checkpoint → evaluate
├── evaluate.py                         # Re-evaluate the saved model on the test set without retraining
├── predict.py                          # CLI prediction for a single image (top-k ranked output)
├── config.py                           # Paths, class names, hyperparameters, upload limits
├── requirements.txt                    # Python dependencies
├── pytest.ini                          # pytest configuration (testpaths, pythonpath)
├── README.md                           # This document
├── .gitignore                          # Excludes caches, virtualenvs, downloaded datasets and scratch files
├── .streamlit/
│   └── config.toml                     # Light theme, 10 MB upload limit, telemetry off
├── src/
│   ├── __init__.py
│   ├── dataset.py                      # Dataset download, EMNIST orientation fix, cap, stratified split, tf.data helpers
│   ├── preprocessing.py                # OpenCV preprocessing pipeline + PreprocessResult/PreprocessingError
│   ├── model.py                        # CNN builder (from scratch), save/load helpers, model errors
│   ├── prediction.py                   # Cached model loader, prediction logic, top-k formatting
│   ├── evaluation.py                   # Metrics, confusion matrix, classification report, training curves, sample gallery
│   └── components/
│       └── drawing_pad/
│           └── index.html              # Self-contained drawing canvas (HTML/CSS/JS) for the Streamlit component
├── models/
│   ├── character_model.keras           # Trained CNN (architecture + weights, 171,446 parameters)
│   ├── class_names.json                # Ordered 62 class names
│   └── model_metadata.json             # Training configuration, dataset sizes, environment
├── outputs/
│   ├── accuracy.png                    # Training vs validation accuracy curve
│   ├── loss.png                        # Training vs validation loss curve
│   ├── confusion_matrix.png            # Row-normalised 62×62 confusion matrix
│   ├── confusion_matrix_counts.csv     # Raw confusion-matrix counts
│   ├── classification_report.csv       # Per-character precision / recall / F1 / support
│   ├── sample_predictions.png          # 16 test predictions (green = correct, red = wrong)
│   ├── metrics.json                    # Headline metrics + history
│   ├── training_history.json           # Per-epoch metrics
│   ├── training_log.csv                # CSVLogger output
│   └── class_distribution.csv          # Per-character counts for train/val/test
├── samples/                            # 8 ready-to-upload handwritten PNGs (digits, uppercase, lowercase)
├── screenshots/                        # Browser-captured UI screenshots
├── tests/
│   ├── test_preprocessing.py           # 19 preprocessing tests
│   └── test_pipeline.py                # 20 model / prediction / evaluation / dataset tests
└── dataset/                            # Created automatically at first run (git-ignored)
    ├── mnist.npz
    └── emnist_byclass/
        ├── emnist-byclass-train-images-idx3-ubyte.gz
        ├── emnist-byclass-train-labels-idx1-ubyte.gz
        ├── emnist-byclass-test-images-idx3-ubyte.gz
        ├── emnist-byclass-test-labels-idx1-ubyte.gz
        └── emnist-byclass-mapping.txt
```

---

## 16. Limitations and Future Improvements

### Limitations

- **Single isolated characters only.** The app recognises exactly one digit or letter per image. It does not segment words, sentences or multiple characters on one page.
- **No language or context model.** Ambiguous shapes (`0`/`O`/`o`, `1`/`I`/`l`, `5`/`S`/`s`, …) cannot be disambiguated without context; the model returns its best single-character guess with probabilities.
- **Closed set of 62 classes.** Punctuation, accented letters and non-English scripts are not supported and will be misclassified as the nearest-looking supported character.
- **Preprocessing assumptions.** The pipeline expects reasonable contrast and one main character. Decorative fonts, ruled/grid paper, heavy shadows, multiple characters, very thin or very large ink blots can confuse the cropping or the classifier. The drawing pad is also inherently limited by mouse/touch drawing quality.
- **Training-data cap.** For CPU practicality the training pool was capped at 10,000 images per class (388,564 of 757,932). Training without the cap (`--max-per-class 0`) should improve rare-letter and overall accuracy at the cost of much longer CPU training.
- **CPU-only training.** Full training took 32.1 minutes (10 epochs) on the reference laptop CPU; a GPU would be faster.
- **Handwriting style bias.** The model is trained on MNIST/EMNIST handwriting; accuracy may drop on unusual styles, children's handwriting or characters drawn with very different stroke thickness.
- **No guarantee of correctness.** Predictions are statistical estimates; low-confidence outputs should be reviewed by a human before being used in any important workflow.

### Future improvements

- Add an optional **character segmentation** stage for multi-character words and lines, with a sequence/CTC model.
- Train on the **full uncapped dataset** and/or ensemble several seeds; explore stronger architectures (residual blocks, spatial transformers, squeeze-and-excitation) and label smoothing for better calibration.
- Add **test-time augmentation** and confidence calibration; support rejection/“uncertain” output when confidence is below a threshold.
- Expand preprocessing with **deskewing, perspective correction, rule-line removal** and automatic multi-character detection.
- Collect a small set of real-world user uploads to evaluate domain shift (photos, scans, phone screenshots) beyond MNIST/EMNIST test images.
- Add **sentence/word context** (n-gram or small language model) to resolve case ambiguity like `0`/`O` and `1`/`l`.
- Package the app with a `Dockerfile` / desktop wrapper and add continuous integration (GitHub Actions) to run training smoke tests and the pytest suite on every push.

---

## 17. Troubleshooting

| Symptom | Solution |
|---|---|
| `'python' is not recognized` or `'py' is not recognized` | Reinstall Python 3.11+ (64-bit) and enable *"Add python.exe to PATH"*; or call `py -3.13` instead of `python` when creating the venv. |
| `pip install -r requirements.txt` fails building a package | Make sure you are using 64-bit Python 3.11–3.13 and the venv is active (`(.venv)` in the prompt). Upgrade pip first: `python -m pip install --upgrade pip`. |
| `ModuleNotFoundError: No module named 'tensorflow'` or `'streamlit'` | The virtual environment is not active or dependencies were installed into another interpreter. Run `.venv\Scripts\activate.bat`, then `pip install -r requirements.txt`. |
| App shows **"Trained model not found"** or **"Model not trained yet"** | `models\character_model.keras` is missing (for example after deleting `models\`). Train it with `python train.py` (or use the delivered model if present) and refresh the page. |
| App shows **"Evaluation results not found"** | The model exists but `outputs\metrics.json` is missing. Run `python evaluate.py` to regenerate all evaluation artifacts. |
| `Invalid image file` / `Preprocessing failed` in the UI | Upload a genuine PNG/JPG/JPEG (max 10 MB) containing one clear, contrasting character. Blank or fully transparent images, corrupt files and tiny noise-only images are rejected with an explanation. |
| Streamlit starts but the browser shows nothing / port in use | Open the exact URL printed in the terminal (for example `http://localhost:8501`), or choose another port: `streamlit run app.py --server.port 8502`. |
| Training is slow | It is CPU-bound: expect ~3.2 minutes per epoch with the default cap on the reference i3-1315U. Reduce epochs (`--epochs 5`), lower the cap (`--max-per-class 5000`), or use a GPU machine. |
| First `train.py` run appears stuck at "Loading ... datasets" | It is downloading EMNIST ByClass (~562 MB). Check your internet connection and free disk space (`dataset\downloads\emnist-gzip.zip` grows during the download). |
| `python -m pytest` seems slow to start | The model tests import TensorFlow, which takes several seconds; total runtime is about 15–20 seconds. Use `-q` for a concise summary. |
| Windows console shows TensorFlow / oneDNN messages on stderr | These are informational TensorFlow logs, not errors. Setting `set TF_CPP_MIN_LOG_LEVEL=2` before running reduces them. |

---

## 18. References

1. LeCun, Y., Cortes, C., & Burges, C. J. C. *The MNIST Database of Handwritten Digits.* http://yann.lecun.com/exdb/mnist/
2. Cohen, G., Afshar, S., Tapson, J., & van Schaik, A. (2017). *EMNIST: Extending MNIST to handwritten letters.* International Joint Conference on Neural Networks (IJCNN), 2921–2926. https://doi.org/10.1109/IJCNN.2017.7966217 — dataset page: https://biometrics.nist.gov/cs_links/EMNIST/
3. Otsu, N. (1979). *A Threshold Selection Method from Gray-Level Histograms.* IEEE Transactions on Systems, Man, and Cybernetics, 9(1), 62–66.
4. Srivastava, N., Hinton, G., Krizhevsky, A., Sutskever, I., & Salakhutdinov, R. (2014). *Dropout: A Simple Way to Prevent Neural Networks from Overfitting.* JMLR, 15(1), 1929–1958.
5. Ioffe, S., & Szegedy, C. (2015). *Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift.* ICML.
6. Kingma, D. P., & Ba, J. (2015). *Adam: A Method for Stochastic Optimization.* ICLR.
7. Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning.* MIT Press.
8. TensorFlow / Keras documentation — https://www.tensorflow.org/ and https://keras.io/
9. OpenCV documentation — https://docs.opencv.org/
10. Streamlit documentation — https://docs.streamlit.io/
11. scikit-learn metrics documentation (`classification_report`, `confusion_matrix`) — https://scikit-learn.org/stable/modules/model_evaluation.html

---

## GitHub Submission (optional)

The following commands publish the project to a new GitHub repository (the large downloaded datasets are ignored by `.gitignore`; the trained model, outputs, samples and screenshots are included):

```bat
cd /d D:\codealpatasks\handwritten-recognition
git init
git add .
git commit -m "Handwritten Character Recognition System (CNN + OpenCV + Streamlit)"
git branch -M main
git remote add origin https://github.com/<your-username>/handwritten-character-recognition.git
git push -u origin main
```
