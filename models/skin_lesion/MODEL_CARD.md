# Model card: Skin lesion classifier

**Model:** ImageNet-pretrained ResNet-18, fully fine-tuned at 64x64 px on CPU (uses a CUDA or Apple-silicon GPU automatically if there is one) (`make skin_lesion`; flags: `--size`, `--epochs`, `--max-train`). Class-weighted cross-entropy, AdamW, cosine schedule, best epoch picked on the **validation** split by AUC. Augmentation: rotation ±10° and horizontal/vertical flips. Exported as `model.pt` (PyTorch state dict).
**Data:** [DermaMNIST](https://medmnist.com/) (MedMNIST v2), derived from HAM10000: 10,015 dermatoscope images, 7 classes, 7,007 / 1,003 / 2,005.
**Split:** the official MedMNIST train / val / test splits.

## Results

Test set (2,005 images). ResNet-18 ImageNet-pretrained, 64 px, 8 epochs, trained on Apple MPS; best epoch chosen by validation AUC (best val AUC 0.947).

| Metric | Value |
|---|---|
| ROC AUC | 0.951 |
| Accuracy | 0.750 |
| Balanced accuracy | 0.737 |

| Class | Recall |
|---|---|
| actinic keratoses and intraepithelial carcinoma | 0.636 |
| basal cell carcinoma | 0.728 |
| benign keratosis-like lesions | 0.636 |
| dermatofibroma | 0.739 |
| melanoma | 0.673 |
| melanocytic nevi | 0.784 |
| vascular lesions | 0.966 |

Confusion matrix (rows = true, columns = predicted):

| true \ pred | actinic keratoses and intraepithelial carcinoma | basal cell carcinoma | benign keratosis-like lesions | dermatofibroma | melanoma | melanocytic nevi | vascular lesions |
|---|---|---|---|---|---|---|---|
| **actinic keratoses and intraepithelial carcinoma** | 42 | 13 | 8 | 1 | 1 | 1 | 0 |
| **basal cell carcinoma** | 14 | 75 | 6 | 2 | 4 | 0 | 2 |
| **benign keratosis-like lesions** | 23 | 16 | 140 | 3 | 22 | 16 | 0 |
| **dermatofibroma** | 3 | 3 | 0 | 17 | 0 | 0 | 0 |
| **melanoma** | 10 | 9 | 20 | 1 | 150 | 28 | 5 |
| **melanocytic nevi** | 17 | 28 | 81 | 13 | 141 | 1051 | 10 |
| **vascular lesions** | 0 | 1 | 0 | 0 | 0 | 0 | 28 |

Melanoma recall is 0.67: about 1 in 3 melanomas is missed. The main confusion is between nevi and melanoma (141 nevi called melanoma, 28 melanomas called nevi).

For context, the MedMNIST v2 paper reports test AUC ≈0.92 for ResNet-18 trained from scratch, so landing in that range is normal.

## Limitations
- 67% of images are benign nevi. Accuracy is misleading; the number to watch is **melanoma recall** in `recall_per_class`.
- Dermatoscope images of mostly fair-skinned patients. Phone photos and darker skin tones are out of distribution.
- Small images (64 px) throw away detail a clinician would use. Small backbone and short training, so this is a demonstration of the pipeline, not a competitive model.
- Not a medical device. Educational use only.
