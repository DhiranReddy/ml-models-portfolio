# Model card: Skin lesion classifier

**Model:** ImageNet-pretrained ResNet-18, fully fine-tuned at 64x64 px on CPU (uses a CUDA or Apple-silicon GPU automatically if there is one) (`make skin_lesion`; flags: `--size`, `--epochs`, `--max-train`). Class-weighted cross-entropy, AdamW, cosine schedule, best epoch picked on the **validation** split by AUC. Augmentation: rotation ±10° and horizontal/vertical flips. Exported as `model.pt` (PyTorch state dict).
**Data:** [DermaMNIST](https://medmnist.com/) (MedMNIST v2), derived from HAM10000: 10,015 dermatoscope images, 7 classes, 7,007 / 1,003 / 2,005.
**Split:** the official MedMNIST train / val / test splits.

## Results

**Not trained yet.** Run `make skin_lesion`; the test metrics (AUC, accuracy, balanced accuracy, per-class recall, confusion matrix) are written to `artifacts/skin_lesion/metrics.json`. Copy them here.

For context, the MedMNIST v2 paper reports test AUC ≈0.92 for ResNet-18 trained from scratch, so landing in that range is normal.

## Limitations
- 67% of images are benign nevi. Accuracy is misleading; the number to watch is **melanoma recall** in `recall_per_class`.
- Dermatoscope images of mostly fair-skinned patients. Phone photos and darker skin tones are out of distribution.
- Small images (64 px) throw away detail a clinician would use. Trained on a CPU with a small backbone, so this is a demonstration of the pipeline, not a competitive model.
- Not a medical device. Educational use only.
