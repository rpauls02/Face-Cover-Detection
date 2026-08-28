# Face Mask Detection

A multiclass computer vision system for detecting face coverings, comparing three different CV pipelines on a dataset of 2,800+ images.

## Overview

Designed and evaluated three separate computer vision approaches to classify face mask status, applying preprocessing, feature engineering, and hyperparameter tuning throughout. A custom CNN outperformed the alternative pipelines.

## Results

| Pipeline | Accuracy |
|---|---|
| **Custom CNN (best)** | **91%** |
| Alternative CV pipeline 1 | — |
| Alternative CV pipeline 2 | — |

*(Fill in the two comparison pipeline names/accuracies from your report before publishing — e.g. classical feature-based classifier and a pretrained-backbone model.)*

## Approach

- **Dataset**: 2,800+ labelled images across mask-status classes, including a personal test set for real-world evaluation ("in the wild" testing).
- **Preprocessing & feature engineering**: applied to prepare images consistently across all three pipelines.
- **Models compared**: three distinct CV pipelines, including a custom CNN, evaluated on the same held-out data for a fair comparison.
- **Hyperparameter tuning**: applied to each pipeline to give a like-for-like best-case comparison.
- **Testing**: includes both standard held-out evaluation and a "wild" test against a personal dataset to check real-world generalisation.

## Project structure

```
Face-Cover-Detection/
├── face_mask_detection.ipynb   # full pipeline: setup, model loading, testing, wild-set evaluation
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
