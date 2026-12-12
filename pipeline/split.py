"""Train / val / test split by student, from data_split.json at the repo root (one AIxSuture video per student).

    from split import TEST, VAL, HELD_OUT, find_video
"""
from __future__ import annotations

import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
POOL = Path(os.environ.get("SUPERSUTURE_POOL", Path.home() / "SuperSutureData" / "pool"))
_s = json.load(open(ROOT / "data_split.json"))
TEST: list[str] = _s["test"]
VAL: list[str] = _s["val"]
HELD_OUT = set(TEST) | set(VAL)


def find_video(clip: str) -> Path | None:
    """data/, data/train/, data/spare/, then the pseudo-label pool."""
    for d in (ROOT / "data", ROOT / "data" / "train", ROOT / "data" / "spare", POOL):
        p = d / f"{clip}.mp4"
        if p.exists():
            return p
    return None
