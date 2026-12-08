"""Download trained models from the GitHub release into artifacts/ (weights are kept out of git)."""
import io
import sys
import urllib.request
import zipfile
from pathlib import Path

REPO = "DhiranReddy/ml-models-portfolio"
TAG = "weights-v1"
NAMES = ["spam", "house_price", "breast_cancer", "heart_disease", "pneumonia", "skin_lesion", "retinopathy"]
ARTIFACTS = Path(__file__).resolve().parents[1] / "artifacts"

for name in sys.argv[1:] or NAMES:
    url = f"https://github.com/{REPO}/releases/download/{TAG}/{name}.zip"
    try:
        data = urllib.request.urlopen(url).read()
    except Exception as e:  # image models may not be released yet
        print(f"skip {name}: {e}")
        continue
    zipfile.ZipFile(io.BytesIO(data)).extractall(ARTIFACTS / name)
    print(f"ok   {name}")
