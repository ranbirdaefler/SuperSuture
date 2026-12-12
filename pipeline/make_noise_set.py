"""Blank re-label files for measuring label noise: 5 already-labelled frames per test clip (60 for 12 clips).

    python pipeline/make_noise_set.py          -> data/labels_noise/aix_<clip>.blank.json

Label them blind in the label page (clear storage first, import only the blank file), export, and save the export as
data/labels_noise/aix_<clip>.relabel.json. Never save it into data/labels. Then
    python pipeline/make_noise_set.py --score  -> per-point disagreement in px (the noise floor for HOTA at sigma 10)
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "pipeline"))
from split import TEST  # noqa: E402

LAB, OUT = ROOT / "data" / "labels", ROOT / "data" / "labels_noise"
NAMES = {"driver": ["tip", "joint", "back"], "forceps": ["tip", "grip", "back"], "needle": ["point", "middle", "tail"]}


def make(per_clip: int) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rng = random.Random(12)
    for clip in TEST:
        p = LAB / f"{clip}.labels.json"
        if not p.exists():
            print("no labels yet:", clip); continue
        d = json.load(open(p))
        frames = sorted(d["frames"], key=lambda f: f["frame"])
        dense = [f for f in frames if any(abs(f["frame"] - g["frame"]) <= 31 and g is not f for g in frames)] or frames
        pick = sorted(rng.sample(dense, min(per_clip, len(dense))), key=lambda f: f["frame"])
        blank = [{"frame": f["frame"], "t": f["t"], "w": f.get("w"), "h": f.get("h"),
                  "tools": {n: [None, None, None] for n in NAMES}} for f in pick]
        json.dump({**{k: d[k] for k in ("format", "video", "fps", "tools", "keypoints")}, "prefill": True, "frames": blank},
                  open(OUT / f"{clip}.blank.json", "w"), indent=1)
        print(f"{clip}: {len(blank)} frames -> {OUT / (clip + '.blank.json')}")


def score() -> None:
    err = {(n, i): [] for n in NAMES for i in range(3)}; flag = agree = 0
    for clip in TEST:
        r = OUT / f"{clip}.relabel.json"
        if not r.exists():
            continue
        a = {f["frame"]: f for f in json.load(open(LAB / f"{clip}.labels.json"))["frames"]}
        for f in json.load(open(r))["frames"]:
            g = a.get(f["frame"])
            if not g:
                continue
            for n in NAMES:
                for i in range(3):
                    p, q = (g["tools"].get(n) or [None] * 3)[i], (f["tools"].get(n) or [None] * 3)[i]
                    vp, vq = bool(p and p[2]), bool(q and q[2])
                    flag += 1; agree += vp == vq
                    if vp and vq:
                        err[(n, i)].append(float(np.hypot(p[0] - q[0], p[1] - q[1])))
    print(f"seen/unseen flag agreement {agree}/{flag}")
    for (n, i), e in err.items():
        if e:
            print(f"  {n:8s} {NAMES[n][i]:6s} n={len(e):3d}  median {np.median(e):5.1f} px  p90 {np.percentile(e, 90):5.1f} px")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--score", action="store_true"); ap.add_argument("--per-clip", type=int, default=5)
    a = ap.parse_args()
    score() if a.score else make(a.per_clip)
