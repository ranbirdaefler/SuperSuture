"""Convert downloaded external sets into our keypoint format.

    python pipeline/convert_external.py            # -> datasets/external_needle

BBlab needle detection (CC BY 4.0, Roboflow): each needle has a mask plus small
boxes on its sharp and blunt ends. We turn that into our needle keypoints:
point = sharp end, tail = blunt end, middle = the mask point furthest from the
point-tail chord (the top of the arc). Needles missing either end are skipped.
Only needle annotations are written; driver and forceps are absent.

The Suturing Kit Tools set is not converted: single tools photographed on white
paper, no tip positions, and several look-alike clamps that would teach the
wrong thing.
"""
from __future__ import annotations

import json
import random
import shutil
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
KP = ["tip", "joint", "back"]


def inside(pt, box, pad=6):
    x, y, w, h = box
    return x - pad <= pt[0] <= x + w + pad and y - pad <= pt[1] <= y + h + pad


def convert_bblab(src: Path, out: Path, max_images: int, seed: int = 0) -> None:
    images, anns = [], []
    (out / "images").mkdir(parents=True, exist_ok=True)
    rows = []
    for split in ("train", "valid", "test"):
        f = src / split / "_annotations.coco.json"
        if not f.exists():
            continue
        d = json.load(open(f))
        names = {c["id"]: c["name"].strip("-").replace("_", "-") for c in d["categories"]}
        by: dict[int, list] = {}
        for a in d["annotations"]:
            by.setdefault(a["image_id"], []).append(a)
        for im in d["images"]:
            needles, sharp, blunt = [], [], []
            for a in by.get(im["id"], []):
                n = names[a["category_id"]]
                x, y, w, h = a["bbox"]; c = (x + w / 2, y + h / 2)
                if n == "surgical-needle":
                    needles.append(a)
                elif n == "sharp-end":
                    sharp.append(c)
                elif n == "blunt-end":
                    blunt.append(c)
            kept = []
            for a in needles:
                s = [p for p in sharp if inside(p, a["bbox"])]
                b = [p for p in blunt if inside(p, a["bbox"])]
                seg = a.get("segmentation")
                if len(s) != 1 or len(b) != 1 or not seg or not isinstance(seg, list):
                    continue
                poly = np.concatenate([np.array(p, float).reshape(-1, 2) for p in seg if len(p) >= 6])
                p0, p1 = np.array(s[0]), np.array(b[0])
                u = p1 - p0; L = np.linalg.norm(u)
                if L < 8:
                    continue
                nrm = np.array([-u[1], u[0]]) / L
                mid = poly[np.argmax(np.abs((poly - p0) @ nrm))]
                kept.append((a["bbox"], [*p0, 2, *mid, 2, *p1, 2]))
            if kept:
                rows.append((src / split / im["file_name"], im["width"], im["height"], kept))
    random.Random(seed).shuffle(rows)
    rows = rows[:max_images]
    for i, (path, w, h, kept) in enumerate(rows, 1):
        name = f"ext_bblab_{i:05d}{path.suffix}"
        shutil.copy(path, out / "images" / name)
        images.append({"id": i, "file_name": name, "width": w, "height": h})
        for bbox, kp in kept:
            anns.append({"id": len(anns) + 1, "image_id": i, "category_id": 3, "keypoints": [round(float(v), 1) for v in kp],
                         "num_keypoints": 3, "bbox": [round(float(v), 1) for v in bbox], "area": float(bbox[2] * bbox[3]), "iscrowd": 0})
    cats = [{"id": i + 1, "name": n, "keypoints": KP, "skeleton": [[1, 2], [2, 3]]} for i, n in enumerate(["driver", "forceps", "needle"])]
    json.dump({"images": images, "annotations": anns, "categories": cats}, open(out / "annotations.json", "w"), indent=1)
    print(f"bblab: {len(images)} images, {len(anns)} needles -> {out}")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-images", type=int, default=400, help="cap so external data doesn't drown our own clips")
    a = ap.parse_args()
    src = ROOT / "data" / "external" / "bblab_needle"
    out = ROOT / "datasets" / "external_needle"
    shutil.rmtree(out, ignore_errors=True)
    convert_bblab(src, out, a.max_images)
