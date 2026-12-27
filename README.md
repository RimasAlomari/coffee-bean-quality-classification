# Coffee Bean Classification Using Image Processing and Machine Learning

**Course:** CCDS 323 – Multimedia Data Analysis
**University:** University of Jeddah

This project classifies green coffee bean images into four quality grades: **Defect**, **Longberry**, **Peaberry** and **Premium**. The pipeline uses classical image processing (preprocessing plus hand-crafted edge, shape and texture features) and two traditional machine learning classifiers, **Support Vector Machine (SVM)** and **Random Forest**.

> **Note:** The notebook title says "using DL", but the implemented models are SVM and Random Forest trained on hand-crafted features. No deep learning model is trained in this project.

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Problem Statement](#2-problem-statement)
3. [Project Objectives](#3-project-objectives)
4. [Dataset Description](#4-dataset-description)
5. [Image Pre-processing](#5-image-pre-processing)
6. [Feature Extraction](#6-feature-extraction)
7. [Classification Models](#7-classification-models)
8. [Evaluation Results](#8-evaluation-results)
9. [Project Structure](#9-project-structure)
10. [Installation and Usage](#10-installation-and-usage)
11. [Technologies Used](#11-technologies-used)
12. [Team Members](#12-team-members)

---

## 1. Project Overview

The project has four phases, all implemented in a single Google Colab notebook:

| Phase | Description |
|---|---|
| 1. Dataset Exploration | Verify the folder structure and count images per split and per class |
| 2. Image Pre-processing | Resize, denoise, enhance contrast (CLAHE) and convert to grayscale |
| 3. Feature Extraction | Canny edge density + HOG + LBP, giving 8,111 features per image |
| 4. Classification & Evaluation | Train SVM and Random Forest, compare on validation, evaluate on the held-out test set |

## 2. Problem Statement

Manual coffee bean sorting is slow, costly and prone to human fatigue. Defective beans that go undetected reduce batch quality and market value. This project explores how well classical image processing features combined with traditional classifiers can separate coffee beans into quality grades.

## 3. Project Objectives

- Standardize and enhance raw coffee bean images through a preprocessing pipeline.
- Extract discriminative edge, shape and texture features from each image.
- Train and evaluate SVM and Random Forest classifiers across the 4 bean classes.
- Report results honestly on a held-out test set, including per-class behaviour and common confusions.

## 4. Dataset Description

The project uses the **USK-Coffee** dataset of green Arabica coffee bean images.

| Property | Value |
|---|---|
| Total images | 8,000 RGB images (256 × 256 px) |
| Classes | Defect, Longberry, Peaberry, Premium (2,000 images each) |
| Train | 4,800 images (1,200 per class), 60% |
| Validation | 1,600 images (400 per class), 20% |
| Test | 1,600 images (400 per class), 20% |

![Sample images from each class](images/dataset/sample_classes.png)

The dataset is **not included** in this repository because of its size and because its redistribution license has not been verified. See [`data/README.md`](data/README.md) for the expected folder layout and how to provide it.

## 5. Image Pre-processing

Each image goes through the `preprocess_image()` function in sequence:

1. **Resizing** from 256 × 256 to **128 × 128** pixels.
2. **Gaussian Blur** (5 × 5 kernel) to smooth minor surface noise.
3. **CLAHE** (`clipLimit=2.0`, `tileGridSize=(8, 8)`) applied to the L-channel in LAB color space, which improves contrast without shifting bean colors.
4. **Grayscale conversion** to produce single-channel images for edge, shape and texture extraction.

All 8,000 images are processed and saved to `preprocessed_coffee_data.npz`.

![Preprocessing steps comparison](images/preprocessing/preprocessing_comparison.png)

## 6. Feature Extraction

Three feature types are extracted from each preprocessed grayscale image and concatenated into one vector:

| Feature | Settings | Features |
|---|---|---|
| Canny Edge Density | Thresholds 50 and 150; ratio of edge pixels to all pixels | 1 |
| HOG (Histogram of Oriented Gradients) | 9 orientations, 8 × 8 pixels per cell, 2 × 2 cells per block | 8,100 |
| LBP (Local Binary Pattern) | Radius 1, 8 points, `uniform` method; normalized 10-bin histogram | 10 |
| **Total** | | **8,111 per image** |

Feature matrices: train `(4800, 8111)`, validation `(1600, 8111)`, test `(1600, 8111)`. They are checked for correct shape and finite values, then saved to `coffee_features.npz`.

| Canny Edge Detection | HOG Visualization |
|---|---|
| ![Canny edges](images/feature_extraction/canny_edges.png) | ![HOG visualization](images/feature_extraction/hog_visualization.png) |

| LBP Visualization |
|---|
| ![LBP visualization](images/feature_extraction/lbp_visualization.png) |

**Feature comparison across classes** (one training sample per class):

![Features by class](images/feature_extraction/features_by_class.png)

## 7. Classification Models

| Model | Configuration |
|---|---|
| SVM | `StandardScaler` → `SVC(kernel="rbf", C=10, gamma="scale", class_weight="balanced")` |
| Random Forest | `RandomForestClassifier(n_estimators=300, random_state=42, class_weight="balanced", n_jobs=-1)` |

Both models are trained on the training split. The validation split is used to compare the models, and the held-out test split is used for the final evaluation.

## 8. Evaluation Results

### Validation set

| Model | Accuracy | Precision (macro) | Recall (macro) | F1-score (macro) |
|---|---|---|---|---|
| SVM | 54.94% | 56.81% | 54.94% | 55.45% |
| Random Forest | 45.12% | 46.19% | 45.12% | 44.82% |

SVM had the higher validation macro F1-score.

### Test set (held-out)

| Model | Accuracy | Precision (macro) | Recall (macro) | F1-score (macro) |
|---|---|---|---|---|
| SVM | **51.56%** | 55.68% | 51.56% | **52.15%** |
| Random Forest | **51.56%** | 53.63% | 51.56% | **50.27%** |

Both models made 775 incorrect predictions out of 1,600 test images (48.44% error rate).

### Per-class test recall

| Class | SVM | Random Forest |
|---|---|---|
| Defect | 41.75% | 36.50% |
| Longberry | 66.00% | 76.50% |
| Peaberry | 65.00% | 71.25% |
| Premium | 33.50% | 22.00% |

### Confusion matrices

![Test confusion matrices](images/evaluation/confusion_matrices.png)

### Interpretation

- Overall accuracy is moderate (about 52%), well above the 25% chance level for 4 balanced classes but far from reliable for real-world sorting.
- SVM is slightly better overall by macro F1-score. Random Forest has higher recall for Longberry and Peaberry.
- Longberry and Peaberry are recognized best. **Defect** and **Premium** are the most confused classes; both are often predicted as Peaberry or as each other.
- These results come from hand-crafted grayscale features (edges, gradients, texture). The model is a course project baseline and is **not** suitable for industrial use as is.

## 9. Project Structure

```
coffee-bean-quality-classification/
├── README.md
├── requirements.txt
├── .gitignore
├── notebooks/
│   └── Multi_Media_Analysis_Project_DL2.ipynb   # original notebook with saved outputs
├── presentation/
│   └── Final_Presentation.pdf                   # final presentation (exported from Canva)
├── images/                                      # figures extracted from the notebook outputs
│   ├── dataset/
│   ├── preprocessing/
│   ├── feature_extraction/
│   └── evaluation/
└── data/
    └── README.md                                # how to obtain and place the dataset
```

The final written report is not included yet (see the note in [Team Members](#12-team-members)).

## 10. Installation and Usage

### Option A: Google Colab (recommended, as originally run)

1. Upload or open `notebooks/Multi_Media_Analysis_Project_DL2.ipynb` in [Google Colab](https://colab.research.google.com/).
2. Place the USK-Coffee dataset in your Google Drive at:
   ```
   /content/drive/MyDrive/USK-Coffee
   ```
   with `train/`, `val/` and `test/` subfolders, each containing `defect/`, `longberry/`, `peaberry/` and `premium/` (see [`data/README.md`](data/README.md)).
3. Run all cells. The notebook mounts Google Drive with `drive.mount('/content/drive')` and asks you to authorize access.

The required libraries are preinstalled in Colab.

### Option B: Local environment

```bash
git clone https://github.com/RimasAlomari/coffee-bean-quality-classification.git
cd coffee-bean-quality-classification
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook notebooks/Multi_Media_Analysis_Project_DL2.ipynb
```

When running locally, adjust two things in your own working copy:

- Skip or remove the `from google.colab import drive` import and the `drive.mount(...)` call (they only work in Colab).
- Change `base_dir` to your local dataset path, for example `base_dir = "data/USK-Coffee"`.

Running the full pipeline extracts features for all 8,000 images and trains both models, which can take a while on a CPU. The notebook writes `preprocessed_coffee_data.npz`, `coffee_features.npz`, `sample_classes.png` and `preprocessing_comparison.png` to the working directory. These generated files are excluded from version control.

## 11. Technologies Used

- **Python 3** in **Google Colab**
- **OpenCV** for image loading, resizing, Gaussian blur, CLAHE, color conversion and Canny edges
- **scikit-image** for HOG and LBP
- **NumPy** for arrays and feature vectors
- **scikit-learn** for SVM, Random Forest, scaling and evaluation metrics
- **pandas** for result tables
- **Matplotlib** for visualizations
- **Canva** for the presentation

## 12. Team Members

| Name |
|---|
| Jody Bokhary |
| Rimas Alomari |
| Solafa Kabli |

Phase 1 and Phase 2 (Dataset Exploration and Image Pre-processing) are marked in the notebook as prepared by Jody Bokhary.

**Report:** The final written report was not in the provided sources, so it is not included in this repository yet. It can be added to a `report/` folder later.

---

*Academic project for CCDS 323 – Multimedia Data Analysis, University of Jeddah.*
