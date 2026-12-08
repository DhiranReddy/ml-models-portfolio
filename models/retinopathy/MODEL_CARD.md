# Model card: Diabetic retinopathy grader

**Model:** ImageNet-pretrained ResNet-18, fully fine-tuned at 64x64 px on CPU (uses a CUDA or Apple-silicon GPU automatically if there is one) (`make retinopathy`; flags: `--size`, `--epochs`, `--max-train`). Class-weighted cross-entropy, AdamW, cosine schedule, best epoch picked on the **validation** split by AUC. Augmentation: rotation ±10° and horizontal/vertical flips. Exported as `model.pt` (PyTorch state dict).
**Data:** [RetinaMNIST](https://medmnist.com/) (MedMNIST v2), derived from DeepDRiD: 1,600 retinal fundus images graded 0-4, 1,080 / 120 / 400.
**Split:** the official MedMNIST train / val / test splits.

## Results

Test set (400 images). ResNet-18 ImageNet-pretrained, 64 px, 8 epochs, trained on Apple MPS; best epoch chosen by validation AUC (best val AUC 0.812).

| Metric | Value |
|---|---|
| ROC AUC | 0.765 |
| Accuracy | 0.500 |
| Balanced accuracy | 0.426 |
| Quadratic weighted kappa | 0.577 |

| Class | Recall |
|---|---|
| 0 | 0.690 |
| 1 | 0.370 |
| 2 | 0.293 |
| 3 | 0.426 |
| 4 | 0.350 |

Confusion matrix (rows = true, columns = predicted):

| true \ pred | 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| **0** | 120 | 19 | 18 | 12 | 5 |
| **1** | 12 | 17 | 9 | 7 | 1 |
| **2** | 10 | 28 | 27 | 21 | 6 |
| **3** | 3 | 10 | 11 | 29 | 15 |
| **4** | 1 | 3 | 4 | 5 | 7 |

Accuracy 0.50 and quadratic weighted kappa 0.58. Validation AUC was noisy across epochs (0.70-0.81) because the validation set is only 120 images, so the best-epoch pick is itself noisy.

For context, the MedMNIST v2 paper reports test AUC ≈0.71-0.72 (accuracy ≈0.5) for ResNet-18 trained from scratch, so landing in that range is normal.

## Limitations
- Only 1,080 training images for a 5-grade task. Expect roughly 50% accuracy; quadratic weighted kappa is the fairer metric because confusing grade 3 with 4 is less wrong than 0 with 4.
- One dataset and camera setup; won't generalise to other fundus cameras without retraining.
- Small images (64 px) throw away detail a clinician would use. Small backbone and short training, so this is a demonstration of the pipeline, not a competitive model.
- Not a medical device. Educational use only.
