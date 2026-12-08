"""Heart disease (UCI Cleveland): logistic regression with one-hot categorical features."""
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from common.tabular import fetch, run

# Original UCI processed.cleveland.data (Detrano et al., 1989), not the re-encoded Kaggle "heart.csv".
path = fetch(
    "https://raw.githubusercontent.com/lanpa/tensorboardX/master/examples/processed.cleveland.data",
    "processed.cleveland.data",
    "a74b7efa387bc9d108d7d0115d831fe9b414b29ae7124f331b622b4efa0427c8",
)
cols = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg", "thalach",
        "exang", "oldpeak", "slope", "ca", "thal", "num"]
df = pd.read_csv(path, names=cols, na_values="?")
X, y = df.drop(columns="num"), (df.num > 0).astype(int)  # num 1-4 = any disease

categorical = ["cp", "restecg", "slope", "thal"]
numeric = [c for c in X.columns if c not in categorical]
pre = ColumnTransformer([
    ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
    ("cat", make_pipeline(SimpleImputer(strategy="most_frequent"),
                          OneHotEncoder(handle_unknown="ignore", sparse_output=False)), categorical),
])
model = make_pipeline(pre, LogisticRegression(C=0.3, max_iter=2000))

run("heart_disease", X, y, model, "classification", labels=["no disease", "disease"],
    threshold_rule=("recall", 0.95),
    notes="Only 303 patients (1981-84, Cleveland Clinic), 68% male. Test set is ~61 people, so metrics are noisy; trust the CV numbers more.")
