"""Rebuild datasets/tools (train) and datasets/tools_test from every export in data/labels.

    python pipeline/build_datasets.py

data_split.json decides: its test clips go to datasets/tools_test, its val clips to datasets/tools_val, every other
labelled clip to datasets/tools (training). Videos are looked up in data/, data/train, data/spare and the pool. Pre-fill files are ignored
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
sys.path.insert(0, str(ROOT / "pipeline"))
from split import TEST, VAL, find_video  # noqa: E402

for d in ("tools", "tools_test", "tools_val"):
    shutil.rmtree(ROOT / "datasets" / d, ignore_errors=True)
for lab in labels:
    clip = lab.name[: -len(".labels.json")]
    video = find_video(clip)
    if video is None:
        print(f"skip {lab.name}: no video {clip}.mp4 in data/, data/train, data/spare or the pool"); continue
    out = "tools_test" if clip in TEST else "tools_val" if clip in VAL else "tools"
    extra = ["--propagate", PROP] if out == "tools" and PROP else []
    subprocess.run([sys.executable, str(ROOT / "pipeline" / "labels_to_dataset.py"), "--labels", str(lab),
                    "--video", str(video), "--out", str(ROOT / "datasets" / out)] + extra, check=True)
