"""Breast cancer (Wisconsin Diagnostic): scaled logistic regression on 30 FNA cell features."""
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common.tabular import run

data = load_breast_cancer(as_frame=True)  # ships with scikit-learn, no download
X = data.data
y = 1 - data.target  # sklearn encodes malignant as 0; we make malignant the positive class

model = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000))
run("breast_cancer", X, y, model, "classification", labels=["benign", "malignant"],
    threshold_rule=("recall", 0.98),  # a missed cancer costs far more than a false alarm
    notes="569 samples from one hospital (Wisconsin, 1990s). Features come from digitised FNA images, not mammograms.")
