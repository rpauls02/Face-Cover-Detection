# Face Mask Detection

A multiclass computer vision system for detecting face coverings, comparing three different CV pipelines on a dataset of 2,800+ images.

## Overview

Designed and evaluated three separate computer vision approaches to classify face mask status, applying preprocessing, feature engineering, and hyperparameter tuning throughout. A custom CNN outperformed the alternative pipelines.

## Results

Held-out test set: 458 images, heavily imbalanced (388 mask / 51 no mask / 19 improper).

| Pipeline | Test accuracy | Macro F1 |
|---|---|---|
| Majority-class baseline | 85% | — |
| **Custom CNN (best)** | **91%** | 0.67* |
| HOG-SVM | 90% | 0.67 |
| SIFT-MLP | 85% | 0.43 |

\* from the re-run of the committed weights.

Accuracy and SIFT-MLP figures are as recorded in the training notebooks. Re-running the committed CNN weights through `test_functions.ipynb` gives 93% accuracy and 0.67 macro F1; the HOG-SVM re-run matches (90%, 0.67).

**"In the wild" test** (24 personal images, balanced across the three classes): custom CNN 46%, HOG-SVM 25%.

The gap is the main lesson of the project: with 85% of training images in one class, all three models learned the majority class well and the minority classes poorly ("improper" recall was 26% at best). Class weighting or targeted augmentation would be the next step.

## Approach

- **Dataset**: 2,800+ labelled images across mask-status classes, including a personal test set for real-world evaluation ("in the wild" testing).
- **Preprocessing & feature engineering**: applied to prepare images consistently across all three pipelines.
- **Models compared**: three distinct CV pipelines, including a custom CNN, evaluated on the same held-out data for a fair comparison.
- **Hyperparameter tuning**: applied to each pipeline to give a like-for-like best-case comparison.
- **Testing**: includes both standard held-out evaluation and a "wild" test against a personal dataset to check real-world generalisation.

## Project structure

```
Face-Cover-Detection/
└── CW_Folder_UG/
    ├── Code/
    │   ├── hog-svm.ipynb       # HOG feature extraction + SVM (grid search)
    │   ├── sift-mlp.ipynb      # SIFT bag-of-visual-words + MLP (grid search)
    │   └── cnn.ipynb           # custom CNN (PyTorch)
    ├── Models/                 # trained hog_svm.joblib, sift_mlp.joblib, cnn.pth
    ├── CW_Dataset/             # train/test images and labels
    ├── Personal_Dataset/       # "in the wild" test images and labels
    └── test_functions.ipynb    # loads the trained models and runs MaskDetection on test sets
```

## Running it

1. Load required packages.
2. Load the trained models.
3. Run the mask detection function against the test set to reproduce evaluation results.
4. Run the "in the wild" section to test against a personal/custom image set.

## Tech stack

Python, OpenCV, scikit-learn, PyTorch.

---
**Note:** built as coursework for a Computer Vision module; identifying details have been removed from the notebook before publishing.
