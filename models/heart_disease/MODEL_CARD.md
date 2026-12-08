# Model card: Heart disease predictor

**Model:** median/mode imputation, scaling, one-hot for `cp`, `restecg`, `slope`, `thal`, then L2 logistic regression (C=0.3). Exported as `model.skops`.
**Data:** original UCI [Heart Disease](https://archive.ics.uci.edu/dataset/45/heart+disease) `processed.cleveland.data` (Detrano et al., 1989), 303 patients. Target = any angiographic disease (`num > 0`), 46% positive. Six missing values (`ca`, `thal`) are imputed. The popular Kaggle `heart.csv` was avoided because it re-encodes several columns inconsistently.
**Split:** stratified 80/20 (242 / 61), seed 42. 5-fold CV on train.

## Decision threshold
The threshold is chosen from out-of-fold cross-validation predictions on the training set (never the test set) as the highest value that catches ≥95% of disease cases. That gives **0.19**, which buys sensitivity with a lot of false alarms.

## Results (positive = disease)

| Metric | Threshold 0.19 (used) | Threshold 0.5 |
|---|---|---|
| ROC AUC, 5-fold CV | **0.908 ± 0.020** | same |
| ROC AUC, test | 0.959 | same |
| Recall / sensitivity | 1.00 (28/28) | 0.929 (26/28) |
| Specificity | 0.606 (20/33) | 0.818 (27/33) |
| Precision | 0.683 | 0.812 |

Confusion matrix at 0.19 (rows true, cols predicted):

| | pred no disease | pred disease |
|---|---|---|
| **no disease** | 20 | 13 |
| **disease** | 0 | 28 |

## Limitations
- **The test set is only 61 people.** The test AUC (0.96) is luckier than the CV estimate (0.91); quote the CV number.
- Patients were referred for angiography at one clinic in 1981-84 and 68% are male. Risk in the general population is much lower, so probabilities won't be calibrated for anyone else.
- Several inputs (`ca` from fluoroscopy, `thal` from a thallium stress test) only exist after cardiology work-up, so this is not a screening tool.
- Not a medical device. Educational use only.
