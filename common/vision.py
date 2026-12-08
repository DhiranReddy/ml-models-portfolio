"""Shared train -> evaluate -> export pipeline for the MedMNIST image models.

Fine-tunes an ImageNet-pretrained ResNet-18 on CPU-sized images (64 px by default).
"""
import argparse
import json

import medmnist
import numpy as np
import torch
from sklearn import metrics
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import models, transforms

from common.tabular import ARTIFACTS, DATA, SEED

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


def build_model(n_classes, pretrained):
    net = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
    net.fc = nn.Linear(net.fc.in_features, n_classes)
    return net


def to_rgb(im):  # grayscale X-rays -> 3 channels; module-level so DataLoader workers can pickle it
    return im.convert("RGB")


def make_transform(train, flip=True):
    aug = ([transforms.RandomHorizontalFlip(), transforms.RandomVerticalFlip()] if flip else []) + [transforms.RandomRotation(10)]
    return transforms.Compose([
        to_rgb,
        *(aug if train else []),
        *aug,
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])


def device():
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def predict_proba(net, loader):
    net.eval()
    dev = next(net.parameters()).device
    probs, ys = [], []
    with torch.no_grad():
        for x, y in loader:
            probs.append(torch.softmax(net(x.to(dev)), 1).cpu().numpy())
            ys.append(y.view(-1).numpy())
    return np.concatenate(probs), np.concatenate(ys)


def auc(y, p):
    return metrics.roc_auc_score(y, p[:, 1]) if p.shape[1] == 2 else metrics.roc_auc_score(y, p, multi_class="ovr")


def report(y, p, labels, ordinal):
    pred = p.argmax(1)
    cm = metrics.confusion_matrix(y, pred, labels=range(len(labels)))
    out = {
        "accuracy": metrics.accuracy_score(y, pred),
        "balanced_accuracy": metrics.balanced_accuracy_score(y, pred),
        "roc_auc": auc(y, p),
        "recall_per_class": dict(zip(labels, metrics.recall_score(y, pred, average=None, labels=range(len(labels)), zero_division=0))),
        "confusion_matrix": {"labels": labels, "rows_true_cols_pred": cm.tolist()},
    }
    if ordinal:  # standard metric for diabetic retinopathy grading
        out["quadratic_weighted_kappa"] = metrics.cohen_kappa_score(y, pred, weights="quadratic")
    return out


def main(name, flag, ordinal=False, flip=True, notes=""):
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--size", type=int, default=64, choices=[28, 64, 128, 224])
    ap.add_argument("--max-train", type=int, default=None, help="random subset of the training split, for slow CPUs")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()

    torch.manual_seed(SEED)
    np.random.seed(SEED)
    dev = device()
    print(f"training on {dev}", flush=True)
    info = medmnist.INFO[flag]
    labels = [info["label"][str(i)] for i in range(len(info["label"]))]
    DataClass = getattr(medmnist, info["python_class"])
    DATA.mkdir(exist_ok=True)
    ds = {s: DataClass(split=s, root=str(DATA), download=True, size=args.size, transform=make_transform(s == "train", flip))
          for s in ("train", "val", "test")}

    train = ds["train"]
    if args.max_train and args.max_train < len(train):
        train = Subset(train, np.random.default_rng(SEED).choice(len(train), args.max_train, replace=False))
    y_train = ds["train"].labels.reshape(-1)[train.indices] if isinstance(train, Subset) else ds["train"].labels.reshape(-1)

    loaders = {
        "train": DataLoader(train, batch_size=args.batch, shuffle=True, num_workers=args.workers,
                            generator=torch.Generator().manual_seed(SEED)),
        "val": DataLoader(ds["val"], batch_size=256, num_workers=args.workers),
        "test": DataLoader(ds["test"], batch_size=256, num_workers=args.workers),
    }

    net = build_model(len(labels), not args.no_pretrained).to(dev)
    # Inverse-frequency class weights so rare classes (e.g. melanoma) aren't ignored.
    counts = np.bincount(y_train, minlength=len(labels)).clip(min=1)
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(len(y_train) / (len(labels) * counts), dtype=torch.float32, device=dev))
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)

    out = ARTIFACTS / name
    out.mkdir(parents=True, exist_ok=True)
    best, history = -1.0, []
    for epoch in range(args.epochs):
        net.train()
        for x, y in loaders["train"]:
            opt.zero_grad()
            loss_fn(net(x.to(dev)), y.view(-1).long().to(dev)).backward()
            opt.step()
        sched.step()
        val_auc = auc(*reversed(predict_proba(net, loaders["val"])))
        history.append(val_auc)
        print(f"epoch {epoch + 1}/{args.epochs} val_auc={val_auc:.4f}", flush=True)
        if val_auc > best:  # keep the epoch with the best validation AUC, never peek at test
            best = val_auc
            torch.save(net.state_dict(), out / "model.pt")

    net.load_state_dict(torch.load(out / "model.pt", weights_only=True))
    p, y = predict_proba(net, loaders["test"])
    meta = {
        "name": name,
        "task": "image",
        "dataset": f"MedMNIST v2 {flag}",
        "labels": labels,
        "arch": "resnet18",
        "image_size": args.size,
        "pretrained": not args.no_pretrained,
        "device": dev,
        "augment_flip": flip,
        "epochs": args.epochs,
        "n_train": len(train),
        "n_val": len(ds["val"]),
        "n_test": len(y),
        "val_auc_history": history,
        "test": report(y, p, labels, ordinal),
        "notes": notes,
    }
    (out / "metrics.json").write_text(json.dumps(meta, indent=2, default=float))
    print(json.dumps(meta["test"], indent=2, default=float))


def load(name):
    meta = json.loads((ARTIFACTS / name / "metrics.json").read_text())
    net = build_model(len(meta["labels"]), pretrained=False)
    net.load_state_dict(torch.load(ARTIFACTS / name / "model.pt", weights_only=True))
    net.eval()
    tf = transforms.Compose([transforms.Resize((meta["image_size"], meta["image_size"])), make_transform(False)])
    return net, tf, meta
