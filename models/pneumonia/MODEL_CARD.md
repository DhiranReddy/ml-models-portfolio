# Model card: Pneumonia from chest X-rays

**Model:** ImageNet-pretrained ResNet-18, fully fine-tuned at 64x64 px on CPU (uses a CUDA or Apple-silicon GPU automatically if there is one) (`make pneumonia`; flags: `--size`, `--epochs`, `--max-train`). Class-weighted cross-entropy, AdamW, cosine schedule, best epoch picked on the **validation** split by AUC. Augmentation: rotation ±10° only (no flips: a mirrored chest X-ray puts the heart on the wrong side). Exported as `model.pt` (PyTorch state dict).
**Data:** [PneumoniaMNIST](https://medmnist.com/) (MedMNIST v2), derived from Kermany et al. 2018: 5,856 pediatric chest X-rays (normal vs pneumonia), 4,708 / 524 / 624.
**Split:** the official MedMNIST train / val / test splits.

## Results

**Not trained yet.** Run `make pneumonia`; the test metrics (AUC, accuracy, balanced accuracy, per-class recall, confusion matrix) are written to `artifacts/pneumonia/metrics.json`. Copy them here.

For context, the MedMNIST v2 paper reports test AUC ≈0.94-0.96 for ResNet-18 trained from scratch, so landing in that range is normal.

## Limitations
- All images are of children aged 1-5 from one hospital in Guangzhou. Expect it to fail on adult or portable X-rays.
- The classes are imbalanced (~74% pneumonia in train); look at specificity, not only recall.
- Small images (64 px) throw away detail a clinician would use. Trained on a CPU with a small backbone, so this is a demonstration of the pipeline, not a competitive model.
- Not a medical device. Educational use only.
