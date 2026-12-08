"""Run before a long training session: `make check`.
Loads every trained tabular model, and runs each image pipeline for 1 epoch on random
images in a temp dir (no downloads), so a bug shows up in 2 minutes, not 2 hours."""
import json
import sys
import tempfile
from pathlib import Path

import medmnist
import numpy as np
import pandas as pd
from PIL import Image

import common.tabular as tab
import common.vision as vis

for name in ["spam", "house_price", "breast_cancer", "heart_disease"]:
    meta_path = tab.ARTIFACTS / name / "metrics.json"
    if not meta_path.exists():
        print(f"skip {name}: not trained (make {name})")
        continue
    meta = json.loads(meta_path.read_text())
    out = tab.load(name).predict(pd.DataFrame(meta["example_input"]))
    assert len(out) == 1
    print(f"ok   {name}")

with tempfile.TemporaryDirectory() as tmp:
    tmp = Path(tmp)
    vis.DATA, vis.ARTIFACTS = tmp / "data", tmp / "artifacts"
    vis.DATA.mkdir()
    medmnist.dataset.MedMNIST.download = lambda self: None  # we write fake files instead
    rng = np.random.default_rng(0)
    for name, flag, kwargs in [("pneumonia", "pneumoniamnist", {"flip": False}),
                               ("skin_lesion", "dermamnist", {}),
                               ("retinopathy", "retinamnist", {"ordinal": True})]:
        info = medmnist.INFO[flag]
        shape = (64, 64, 3) if info["n_channels"] == 3 else (64, 64)
        n_cls = len(info["label"])
        arrays = {}
        for split, n in info["n_samples"].items():
            arrays[f"{split}_images"] = rng.integers(0, 255, (n, *shape), dtype=np.uint8)
            arrays[f"{split}_labels"] = (np.arange(n) % n_cls).reshape(-1, 1)
        np.savez(vis.DATA / f"{flag}_64.npz", **arrays)
        sys.argv = ["x", "--epochs", "1", "--max-train", "128", "--no-pretrained", "--workers", "0"]
        vis.main(name, flag, **kwargs)
        net, tf, meta = vis.load(name)
        logits = net(tf(Image.fromarray(arrays["test_images"][0])).unsqueeze(0))
        assert logits.shape == (1, n_cls) and "roc_auc" in meta["test"]
        print(f"ok   {name} pipeline")
print("all checks passed")
