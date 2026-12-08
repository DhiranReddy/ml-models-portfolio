# ML models portfolio

Seven models, one repo: a shared **train → evaluate → export** pipeline, a model card per model, and one Streamlit app that serves them all.

| Model | Data | Approach | Headline test result | Card |
|---|---|---|---|---|
| SMS spam filter | UCI SMS Spam (5.2k, deduplicated) | TF-IDF + logistic regression | AUC 0.996, spam recall 0.92, 0.9% real messages flagged | [card](models/spam/MODEL_CARD.md) |
| House price | California Housing, 1990 census | Gradient-boosted trees | MAE $30.7k vs $87.4k baseline, R² 0.84 | [card](models/house_price/MODEL_CARD.md) |
| Breast cancer | Wisconsin Diagnostic (569) | Logistic regression | AUC 0.996, malignant recall 0.98 (1 of 42 missed) at a CV-chosen threshold | [card](models/breast_cancer/MODEL_CARD.md) |
| Heart disease | UCI Cleveland (303) | Logistic regression | CV AUC 0.91 ± 0.02, recall 1.00 / specificity 0.61 at a CV-chosen threshold | [card](models/heart_disease/MODEL_CARD.md) |
| Pneumonia | PneumoniaMNIST (5.9k X-rays) | Fine-tuned ResNet-18, 64 px | AUC 0.990, pneumonia recall 0.997, normal recall 0.77 | [card](models/pneumonia/MODEL_CARD.md) |
| Skin lesion | DermaMNIST / HAM10000 (10k) | Fine-tuned ResNet-18, 64 px | AUC 0.951, balanced acc 0.74, melanoma recall 0.67 | [card](models/skin_lesion/MODEL_CARD.md) |
| Diabetic retinopathy | RetinaMNIST / DeepDRiD (1.6k) | Fine-tuned ResNet-18, 64 px | AUC 0.765, accuracy 0.50, QW kappa 0.58 | [card](models/retinopathy/MODEL_CARD.md) |

Medical models are educational demos, not diagnostic tools. Each card says where its model breaks.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
make tabular        # trains the 4 tabular models (a few minutes)
make check          # 30-second check that every pipeline runs, no downloads
make images         # fine-tunes the 3 image models, ~30 min on an Apple-silicon laptop
make app            # streamlit run app.py
```

Or skip training and pull released weights: `make weights`.

No `make` (e.g. Windows)? Every target is `python -m models.<name>.train`, run from the repo root.

## Layout

```
common/tabular.py   download + sha256 check, split, 5-fold CV, metrics, skops export, safe load
common/vision.py    MedMNIST loader, ResNet-18 fine-tuning, val-based checkpointing, metrics, .pt export
models/<name>/      train.py (data + model choice only) and MODEL_CARD.md
app.py              one Streamlit app for all seven models
scripts/            fetch_weights.py (release download), package_weights.sh (release upload)
```

Each `train.py` is ~20 lines: it picks the data and the model, and the shared pipeline does the rest, so every model is evaluated the same way.

## How models are evaluated

- **Held-out test set** (stratified 20%, or the official MedMNIST test split), touched once at the end.
- **5-fold cross-validation** on the training set for the tabular models, reported as mean ± std. On small data (heart disease: 61 test patients) quote the CV number.
- Classification reports **recall/sensitivity, specificity, precision, ROC AUC, PR AUC and the confusion matrix**, not just accuracy. Image models add balanced accuracy, per-class recall and, for retinopathy grading, quadratic weighted kappa.
- **Medical classifiers don't use 0.5 blindly.** The decision threshold is picked from out-of-fold CV predictions on the training set to hit a target sensitivity (98% for breast cancer, 95% for heart disease), then reported on test next to the 0.5 result.
- Regression is compared against a predict-the-median baseline.
- Everything lands in `artifacts/<name>/metrics.json`.

## Exports

- scikit-learn models are saved with **[skops](https://skops.readthedocs.io/)**, not pickle. Loading a pickle runs arbitrary code; `common.tabular.load` refuses any type outside an explicit two-item allowlist.
- CNNs are saved as PyTorch **state dicts** (`model.pt`) and loaded with `weights_only=True`.
- Datasets and weights are **not in git**. Datasets download (with checksums) on first run into `data/`; weights go to `artifacts/` and are published as GitHub release assets (`scripts/package_weights.sh`, then attach `dist/*.zip` to release `weights-v1`).

## Image models on a CPU

There's no GPU assumed. The image models use [MedMNIST v2](https://medmnist.com/) versions of the public datasets (pre-cropped, 64 px) and fine-tune a small ImageNet-pretrained ResNet-18 for 8 epochs. On a 4-core CPU that's about 35 s per epoch for the largest set, so ~10 minutes for all three; a CUDA or Apple-silicon GPU is used automatically, at the cost of resolution: these are pipeline demos, not state-of-the-art. With a GPU, try `make pneumonia ARGS="--size 224 --epochs 20"`. On a slow machine, `ARGS="--max-train 2000"` trains on a random subset.
