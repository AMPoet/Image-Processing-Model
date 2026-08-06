<div align="center">

# 🔤 Image Processing Model — English Font & Character Recognition

**A CNN-based deep learning pipeline for recognizing digits and letters (0–9, A–Z, a–z) from grayscale images.**

[![Python](https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-FF6F00?logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/AMPoet/Image-Processing-Model/blob/main/Image_processing_project.ipynb)
[![Stars](https://img.shields.io/github/stars/AMPoet/Image-Processing-Model?style=social)](https://github.com/AMPoet/Image-Processing-Model/stargazers)
[![Issues](https://img.shields.io/github/issues/AMPoet/Image-Processing-Model)](https://github.com/AMPoet/Image-Processing-Model/issues)

**Character recognition • OCR research • Convolutional Neural Networks • Font classification**

</div>

---

## ✨ Why this project?

Optical character recognition (OCR) and font classification are foundational computer vision problems. This repo provides a **clean, reproducible, single-notebook pipeline** that takes raw grayscale character images all the way to a trained CNN with ~92% validation accuracy.

It's built for:
- 🎓 **Students & researchers** learning image classification fundamentals
- 🧪 **Practitioners** who want a clean, well-tuned CNN reference implementation
- 🔧 **Builders** looking for a starting point to extend into full OCR or font-style recognition systems

---

## 📋 Table of Contents

- [Overview](#-overview)
- [Dataset](#-dataset)
- [Methodology](#-methodology)
- [Results](#-results)
- [Installation](#-installation)
- [Usage](#-usage)
- [Screenshots](#-screenshots)
- [Research Directions](#-research-directions)
- [Contributing](#-contributing)
- [License](#-license)

---

## 🔎 Overview

The goal of this project is to build a reproducible pipeline for **character and font recognition** from grayscale images, covering:

- Dataset extraction and preprocessing
- Label encoding
- CNN model training
- Evaluation and visualization

Built with **TensorFlow/Keras**, **NumPy**, **pandas**, and **scikit-learn**.

**Main objectives:**
- ✅ Train a CNN across **62 classes** (digits 0–9, uppercase A–Z, lowercase a–z)
- ✅ Provide a clear, well-documented workflow extensible to OCR and font-style research

---

## 🗂 Dataset

The dataset is provided as a compressed archive plus a labels file:

| File | Description |
|---|---|
| `archive.zip` | Original dataset package |
| `train.csv` | Metadata and labels for each image |

**Key columns in `train.csv`:**

| Column | Description |
|---|---|
| `filepaths` | Relative path to each image file under the dataset root |
| `Font` | Categorical label representing the character (0–9, A–Z, a–z) |

**Directory layout after extraction (Colab default):**

```
/content/image_dataset/
    archive.zip
    train.csv
    Font/
        ...
```

The notebook strips the original path prefix from `filepaths` and re-joins it with the local `image_dataset` directory so images load correctly regardless of environment.

---

## 🧠 Methodology

### Preprocessing

1. Extract `archive.zip` into `/content/image_dataset`
2. Read `train.csv` and clean the `filepaths` column
3. Load images from `Font/` in **grayscale**
4. Resize each image to **64×64**
5. Normalize pixel values to **[0, 1]**

**Label handling:**
- Encode `Font` labels with `LabelEncoder`
- Convert integer labels to one-hot vectors with `OneHotEncoder`

**Final tensor shapes:**
- Images: `(62992, 64, 64, 1)`
- Labels: `(62992, 62)`

**Split strategy:**
- 80% train / 20% validation
- Stratified split on integer labels

### CNN Architecture

```
Input: (64, 64, 1)

Conv2D(32, 3x3, relu) → MaxPooling2D(2x2) → Dropout(0.25)
Conv2D(64, 3x3, relu) → MaxPooling2D(2x2) → Dropout(0.25)
Conv2D(128, 3x3, relu) → MaxPooling2D(2x2) → Dropout(0.25)

Flatten → Dense(256, relu) → Dropout(0.5)
Output: Dense(62, softmax)
```

**Training configuration:**
- Loss: categorical cross-entropy
- Optimizer: Adam (learning rate = 0.001)
- Metric: accuracy

**Callbacks:**
- `EarlyStopping` on validation loss (patience=10, restores best weights)
- `ReduceLROnPlateau` on validation loss (factor=0.2, patience=5, min LR=1e-5)

---

## 📊 Results

| Metric | Value |
|---|---|
| **Validation Accuracy** | **~92.05%** |
| **Validation Loss** | **~0.1963** |

Metrics are reported from the best checkpoint selected via early stopping. Training/validation accuracy and loss curves are plotted in the notebook to inspect convergence.

---

## ⚙️ Installation

```bash
git clone https://github.com/AMPoet/Image-Processing-Model.git
cd Image-Processing-Model
pip install tensorflow scikit-learn pandas numpy matplotlib pillow
```

**Dependencies:**
- TensorFlow / Keras
- NumPy & pandas
- Matplotlib
- Pillow (PIL)
- scikit-learn (`LabelEncoder`, `OneHotEncoder`, `train_test_split`)

---

## 🚀 Usage

### Run in Google Colab

1. Upload `archive.zip` to `/content/archive.zip`
2. Open `Image_processing_project.ipynb`
3. Run cells sequentially: extraction → preprocessing → encoding → splitting → modeling → evaluation

The notebook will:
1. Extract the dataset
2. Load and preprocess images
3. Encode labels
4. Train the CNN model
5. Report validation metrics and plot training curves

### Load a Saved Model

```python
import tensorflow as tf

model = tf.keras.models.load_model("font_recognition_model.keras")
```

> Inference images must be preprocessed identically: grayscale, resized to 64×64, normalized to [0, 1], and reshaped to `(1, 64, 64, 1)`.

---

## 🖼 Screenshots

> Add these to a `docs/` folder to boost engagement — repos with visuals get significantly more stars and forks.

```markdown
![Sample predictions](docs/sample_predictions.png)
![Training curves](docs/training_curves.png)
```

Suggested visuals:
- Grid of sample images with predicted vs. true labels
- Training/validation accuracy and loss curves
- Confusion matrix heatmap

---

## 🔭 Research Directions

This project is a solid foundation for extending into:

- **Data augmentation** — rotation, scale, and noise robustness
- **Font style recognition** — multi-task learning across style + character
- **Transfer learning** — deeper backbones like ResNet or EfficientNet
- **Domain adaptation** — synthetic fonts → handwritten/scanned text
- **Full OCR pipeline integration**

---

## 🤝 Contributing

Contributions are welcome!

1. Open an issue for bugs, questions, or feature requests
2. Fork the repo and create a feature branch
3. Submit a pull request with a clear description of your changes and any experiments run

**Good first contributions:**
- Improved architectures / regularization
- Better evaluation (confusion matrices, per-class metrics)
- Additional notebooks or tutorials

If this project helped you, consider giving it a ⭐ — it helps others discover it too.

---

## 📄 License

Licensed under the **MIT License**. See [LICENSE](LICENSE) for details.

---

<div align="center">

**Keywords:** character recognition · CNN · OCR · font classification · TensorFlow · Keras · deep learning · image processing · Python

</div>
