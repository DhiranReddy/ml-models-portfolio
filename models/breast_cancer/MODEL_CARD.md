# Model card: Breast cancer classifier

**Model:** `StandardScaler` + logistic regression. Exported as `model.skops`.
**Data:** [Breast Cancer Wisconsin (Diagnostic)](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic), 569 patients (212 malignant), bundled with scikit-learn. 30 features describing cell nuclei in a digitised fine-needle aspirate (FNA) image.
**Split:** stratified 80/20 (455 / 114), seed 42. 5-fold CV on train. Positive class = malignant.

## Decision threshold
At the default 0.5 threshold the model **missed 3 of 42 cancers**. A missed cancer costs far more than a false alarm, so the threshold is chosen from out-of-fold cross-validation predictions on the training set (the test set is never used for this) as the highest value that still catches ≥98% of malignant cases. That gives **0.21**.

## Results (held-out test)

| Metric | Threshold 0.21 (used) | Threshold 0.5 |
|---|---|---|
| Recall / sensitivity (malignant caught) | **0.976** (41/42) | 0.929 (39/42) |
| Specificity | 0.958 | 0.986 |
| Precision | 0.932 | 0.975 |
| ROC AUC | 0.996 (CV 0.996 ± 0.005) | same |

Confusion matrix at 0.21 (rows true, cols predicted):

| | pred benign | pred malignant |
|---|---|---|
| **benign** | 69 | 3 |
| **malignant** | 1 | 41 |

## Limitations
- Still 1 missed cancer, in exchange for 3 false alarms instead of 1. That trade-off is a choice; change `threshold_rule` in `train.py` to move it.
- One hospital, 1990s, 569 cases. A 114-case test set means each error moves recall by ~2.4 points.
- Inputs are measurements from FNA cytology, not mammograms. You can't feed it an image.
- Not a medical device. Educational use only.
