"""Second-stage set: full-resolution crops around each tool tip.

    python pipeline/make_tip_crops.py --data datasets/tools --out datasets/tip_crops

The whole-frame model shrinks 1080p frames, so tips land 50+ px off and the
needle (3-6 px thick) vanishes. Stage two looks at a full-resolution window
around each coarse tip. Training crops are centred on the labelled driver and
forceps tips (jittered, so the model doesn't learn "tip = centre") and carry
every tool's keypoints that fall inside, same classes as the main model.
Optional --external adds BBlab images shrunk so their needles match our scale.
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
from pathlib import Path

import cv2
import numpy as np


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", required=True, help="our COCO sets (labels_to_dataset.py output)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--crop", type=int, default=448, help="crop side in source pixels")
    ap.add_argument("--per-frame", type=int, default=3, help="jittered crops per labelled frame")
    ap.add_argument("--external", default=None, help="datasets/external_needle (optional)")
    ap.add_argument("--external-max", type=int, default=150)
    a = ap.parse_args()
    rng = random.Random(0)
    out = Path(a.out); shutil.rmtree(out, ignore_errors=True); (out / "images").mkdir(parents=True)
    images, anns = [], []
    S = a.crop

    NAMES = ["driver", "forceps", "needle"]

    def add(img, name, kps):
        h, w = img.shape[:2]
        iid = len(images) + 1
        cv2.imwrite(str(out / "images" / name), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
        images.append({"id": iid, "file_name": name, "width": w, "height": h})
        for cname, kp in kps.items():
            pts = np.array(kp, float).reshape(3, 3)
            vis = pts[pts[:, 2] > 0, :2]
            if len(vis) == 0:
                continue
            x0, y0 = vis.min(0); x1, y1 = vis.max(0)
            m = max(6.0, 0.15 * max(x1 - x0, y1 - y0))
            x0, y0 = max(0, x0 - m), max(0, y0 - m); x1, y1 = min(w, x1 + m), min(h, y1 + m)
            anns.append({"id": len(anns) + 1, "image_id": iid, "category_id": NAMES.index(cname) + 1, "keypoints": [round(float(v), 1) for v in pts.ravel()],
                         "num_keypoints": int((pts[:, 2] > 0).sum()), "bbox": [round(float(v), 1) for v in (x0, y0, x1 - x0, y1 - y0)],
                         "area": float((x1 - x0) * (y1 - y0)), "iscrowd": 0})

    n_pos = n_neg = 0
    for d in a.data:
        d = Path(d)
        coco = json.load(open(d / "annotations.json"))
        cat = {c["id"]: c["name"] for c in coco["categories"]}
        by: dict[int, dict] = {}
        for an in coco["annotations"]:
            by.setdefault(an["image_id"], {})[cat[an["category_id"]]] = np.array(an["keypoints"], float).reshape(3, 3)
        for im in coco["images"]:
            g = by.get(im["id"], {})
            centres = [g[k][0, :2] for k in ("driver", "forceps") if k in g and g[k][0, 2] > 0]
            if not centres and "needle" in g and (g["needle"][:, 2] > 0).any():
                centres = [g["needle"][g["needle"][:, 2] > 0, :2].mean(0)]
            if not centres:
                continue
            img = cv2.imread(str(d / "images" / im["file_name"]))
            H, W = img.shape[:2]
            for ci, centre in enumerate(centres):
                for k in range(a.per_frame):
                    cx = centre[0] + rng.uniform(-0.3, 0.3) * S; cy = centre[1] + rng.uniform(-0.3, 0.3) * S
                    x0 = int(np.clip(cx - S / 2, 0, max(0, W - S))); y0 = int(np.clip(cy - S / 2, 0, max(0, H - S)))
                    crop = img[y0:y0 + S, x0:x0 + S]
                    kps = {}
                    for name, pts in g.items():
                        p = pts.copy(); p[:, 0] -= x0; p[:, 1] -= y0
                        inside = (p[:, 0] >= 0) & (p[:, 0] < S) & (p[:, 1] >= 0) & (p[:, 1] < S)
                        p[~inside | (p[:, 2] == 0)] = 0
                        if (p[:, 2] > 0).any():
                            kps[name] = p.ravel().tolist()
                    n_pos += "needle" in kps; n_neg += "needle" not in kps
                    add(crop, f"{Path(im['file_name']).stem}_t{ci}{k}.jpg", kps)
    if a.external and (Path(a.external) / "annotations.json").exists():
        e = Path(a.external); coco = json.load(open(e / "annotations.json"))
        by = {}
        for an in coco["annotations"]:
            by.setdefault(an["image_id"], []).append(an["keypoints"])
        ims = coco["images"][:]; rng.shuffle(ims)
        for im in ims[: a.external_max]:
            img = cv2.imread(str(e / "images" / im["file_name"]))
            # BBlab needles span ~150-300 px; ours ~40-90 px at 1080p -> shrink
            f = rng.uniform(0.25, 0.45)
            small = cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
            canvas = cv2.resize(img, (S, S), interpolation=cv2.INTER_AREA)  # same scene, blurred-in background
            canvas = cv2.GaussianBlur(canvas, (0, 0), 3)
            oy = rng.randint(0, S - small.shape[0]); ox = rng.randint(0, S - small.shape[1])
            canvas[oy:oy + small.shape[0], ox:ox + small.shape[1]] = small
            kps = {}
            for kp in by.get(im["id"], [])[:1]:
                p = np.array(kp, float).reshape(3, 3); p[:, :2] = p[:, :2] * f + [ox, oy]
                kps["needle"] = p.ravel().tolist()
            add(canvas, f"ext_{Path(im['file_name']).stem}.jpg", kps)
    cats = [{"id": i + 1, "name": n, "keypoints": ["tip", "joint", "back"], "skeleton": [[1, 2], [2, 3]]} for i, n in enumerate(NAMES)]
    json.dump({"images": images, "annotations": anns, "categories": cats}, open(out / "annotations.json", "w"), indent=1)
    print(f"tip crops: {n_pos} with a needle, {n_neg} without, {len(images)} images total -> {out}")


if __name__ == "__main__":
    main()
