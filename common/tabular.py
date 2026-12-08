"""Shared train -> evaluate -> export pipeline for the scikit-learn models."""
import hashlib
import json
import urllib.request
from pathlib import Path

import numpy as np
import zipfile

import skops.io as sio
from sklearn import metrics
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_predict, cross_val_score, train_test_split

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
ARTIFACTS = ROOT / "artifacts"
SEED = 42


def fetch(url, name, sha256):
    """Download once into data/, refuse anything whose hash doesn't match."""
    path = DATA / name
    if not path.exists():
        DATA.mkdir(exist_ok=True)
        urllib.request.urlretrieve(url, path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != sha256:
        path.unlink()
        raise ValueError(f"{name}: sha256 {digest} != expected {sha256}")
    return path


def classification_report(y_true, proba, labels, threshold=0.5):
    """Binary metrics with the positive class (index 1) as the one we care about."""
    pred = (proba >= threshold).astype(int)
    cm = metrics.confusion_matrix(y_true, pred)
    tn, fp, fn, tp = cm.ravel()
    return {
        "threshold": threshold,
        "accuracy": metrics.accuracy_score(y_true, pred),
        "recall_sensitivity": tp / (tp + fn),
        "specificity": tn / (tn + fp),
        "precision": metrics.precision_score(y_true, pred, zero_division=0),
        "f1": metrics.f1_score(y_true, pred),
        "roc_auc": metrics.roc_auc_score(y_true, proba),
        "pr_auc": metrics.average_precision_score(y_true, proba),
        "confusion_matrix": {"labels": labels, "rows_true_cols_pred": cm.tolist()},
    }


def pick_threshold(y, proba, rule):
    """Choose a decision threshold from out-of-fold train predictions (never the test set).
    rule = ("recall", 0.98): highest threshold that still catches >= 98% of positives.
    rule = ("specificity", 0.995): lowest threshold that keeps >= 99.5% of negatives."""
    kind, target = rule
    y = np.asarray(y)
    candidates = np.unique(proba)
    if kind == "recall":
        ok = [t for t in candidates if (proba[y == 1] >= t).mean() >= target]
        return float(max(ok))
    ok = [t for t in candidates if (proba[y == 0] < t).mean() >= target]
    return float(min(ok))


def regression_report(y_true, pred, y_train):
    baseline = np.full_like(y_true, np.median(y_train), dtype=float)
    return {
        "mae": metrics.mean_absolute_error(y_true, pred),
        "rmse": metrics.root_mean_squared_error(y_true, pred),
        "r2": metrics.r2_score(y_true, pred),
        "baseline_median_mae": metrics.mean_absolute_error(y_true, baseline),
    }


def run(name, X, y, model, task, labels=None, threshold_rule=None, notes=""):
    """Hold out 20% test, 5-fold CV on train (also used to pick the threshold), fit, evaluate, export."""
    clf = task == "classification"
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y if clf else None, random_state=SEED)

    folds = (StratifiedKFold if clf else KFold)(5, shuffle=True, random_state=SEED)
    cv_scoring = "roc_auc" if clf else "neg_mean_absolute_error"
    cv = cross_val_score(model, X_tr, y_tr, cv=folds, scoring=cv_scoring)
    threshold = 0.5
    if threshold_rule:
        oof = cross_val_predict(model, X_tr, y_tr, cv=folds, method="predict_proba")[:, 1]
        threshold = pick_threshold(y_tr, oof, threshold_rule)

    model.fit(X_tr, y_tr)
    # TfidfVectorizer keeps every pruned term in stop_words_ (introspection only); it's 30 MB for spam.
    for est in model.get_params(deep=True).values():
        if hasattr(est, "stop_words_"):
            del est.stop_words_
    if clf:
        proba = model.predict_proba(X_te)[:, 1]
        test = classification_report(y_te, proba, labels, threshold)
        if threshold != 0.5:
            test["at_default_0.5"] = classification_report(y_te, proba, labels)
    else:
        test = regression_report(y_te, model.predict(X_te), y_tr)

    out = ARTIFACTS / name
    out.mkdir(parents=True, exist_ok=True)
    sio.dump(model, out / "model.skops", compression=zipfile.ZIP_DEFLATED, compresslevel=9)
    example = X_te[:1] if isinstance(X_te, list) else X_te.iloc[:1]
    meta = {
        "name": name,
        "task": task,
        "labels": labels,
        "threshold": threshold,
        "threshold_rule": threshold_rule,
        "n_train": len(y_tr),
        "n_test": len(y_te),
        "cv": {"scoring": cv_scoring, "mean": cv.mean(), "std": cv.std()},
        "test": test,
        "example_input": example if isinstance(example, list) else example.to_dict(orient="records"),
        "notes": notes,
    }
    (out / "metrics.json").write_text(json.dumps(meta, indent=2, default=float))
    print(json.dumps({"name": name, "cv": meta["cv"], "test": test}, indent=2, default=float))
    return meta


# Types skops doesn't trust by default but our pipelines legitimately contain. Anything else is refused.
TRUSTED = ["numpy.dtype", "sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor"]


def load(name):
    path = ARTIFACTS / name / "model.skops"
    bad = [t for t in sio.get_untrusted_types(file=path) if t not in TRUSTED]
    if bad:
        raise ValueError(f"Refusing to load {path}: unexpected types {bad}")
    return sio.load(path, trusted=TRUSTED)
