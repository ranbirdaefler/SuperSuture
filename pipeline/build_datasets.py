"""Rebuild datasets/tools (train) and datasets/tools_test from every export in data/labels.

    python pipeline/build_datasets.py

A clip whose video is in data/train/ goes to the training set; a clip whose
video is directly in data/ goes to the test set. Pre-fill files are ignored
(only frames you confirmed are in *.labels.json).
"""
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
labels = sorted((ROOT / "data" / "labels").glob("*.labels.json"))
for d in ("tools", "tools_test"):
    shutil.rmtree(ROOT / "datasets" / d, ignore_errors=True)
for lab in labels:
    clip = lab.name[: -len(".labels.json")]
    train, test = ROOT / "data" / "train" / f"{clip}.mp4", ROOT / "data" / f"{clip}.mp4"
    if train.exists():
        video, out = train, "tools"
    elif test.exists():
        video, out = test, "tools_test"
    else:
        print(f"skip {lab.name}: no video {clip}.mp4 in data/train or data/"); continue
    subprocess.run([sys.executable, str(ROOT / "pipeline" / "labels_to_dataset.py"), "--labels", str(lab),
                    "--video", str(video), "--out", str(ROOT / "datasets" / out)], check=True)
