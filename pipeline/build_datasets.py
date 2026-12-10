"""Rebuild datasets/tools (train) and datasets/tools_test from every export in data/labels.

    python pipeline/build_datasets.py

A clip whose video is in data/train/ (or in the pseudo_label.py pool folder) goes to the training set; a clip whose
video is directly in data/ goes to the test set. Pre-fill files are ignored
(only frames you confirmed are in *.labels.json).

Training clips also get propagated frames: each labelled frame's points are
carried 0.2, 0.4, 0.6 and 1.0 s before and after by optical flow (with a
forward-backward check), which multiplies the training frames for the same
clicks. Test clips are never propagated.  Set SUPERSUTURE_PROPAGATE= (empty) to turn it off.
"""
import os
import shutil
import subprocess
import sys
from pathlib import Path

PROP = os.environ.get("SUPERSUTURE_PROPAGATE", "0.2,0.4,0.6,1.0")
ROOT = Path(__file__).resolve().parent.parent
POOL = Path(os.environ.get("SUPERSUTURE_POOL", Path.home() / "SuperSutureData" / "pool"))
labels = sorted((ROOT / "data" / "labels").glob("*.labels.json"))
for d in ("tools", "tools_test"):
    shutil.rmtree(ROOT / "datasets" / d, ignore_errors=True)
for lab in labels:
    clip = lab.name[: -len(".labels.json")]
    train, test = ROOT / "data" / "train" / f"{clip}.mp4", ROOT / "data" / f"{clip}.mp4"
    pooled = POOL / f"{clip}.mp4"
    if train.exists():
        video, out = train, "tools"
    elif pooled.exists():  # a review-queue clip you labelled (pseudo_label.py put it there)
        video, out = pooled, "tools"
    elif test.exists():
        video, out = test, "tools_test"
    else:
        print(f"skip {lab.name}: no video {clip}.mp4 in data/train or data/"); continue
    extra = ["--propagate", PROP] if out == "tools" and PROP else []
    subprocess.run([sys.executable, str(ROOT / "pipeline" / "labels_to_dataset.py"), "--labels", str(lab),
                    "--video", str(video), "--out", str(ROOT / "datasets" / out)] + extra, check=True)
