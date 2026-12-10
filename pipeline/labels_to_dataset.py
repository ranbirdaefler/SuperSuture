"""Turn label.html exports into a training set.

    python pipeline/labels_to_dataset.py --labels data/clip.labels.json --video data/clip.mp4 --out datasets/tools

Writes datasets/tools/images/<clip>_<frame>.jpg and appends to
datasets/tools/annotations.json (COCO keypoints: one category per tool, three
keypoints tip/joint/back, visibility 2 = seen, 1 = occluded but placed, 0 = unknown). Re-running with the
same clip replaces that clip's entries, so you can label more and re-export.

Only put footage you are allowed to train on here (your own recordings). Do not
use AIxSuture (CC BY-NC-ND) for training; label it into a separate --out folder
for evaluation only.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2


def check(clip: str, fr: dict, tool: str, pts: list, w: int, h: int) -> list[str]:
    """Catch clicks that are probably mistakes before they reach training."""
    msgs = []
    placed = [(i, p) for i, p in enumerate(pts) if p and p[2]]
    for i, p in placed:
        if not (0 <= p[0] <= w and 0 <= p[1] <= h):
            msgs.append(f"point {i} outside the image")
    for (i, p), (j, q) in [(a, b) for k, a in enumerate(placed) for b in placed[k + 1:]]:
        if abs(p[0] - q[0]) + abs(p[1] - q[1]) < 4:
            msgs.append(f"points {i} and {j} on top of each other")
    if len(placed) == 3:
        (_, a), (_, b), (_, c) = placed
        d = lambda u, v: ((u[0] - v[0]) ** 2 + (u[1] - v[1]) ** 2) ** 0.5
        if tool != "needle" and d(a, c) < d(a, b):
            msgs.append("tip is closer to the back than to the joint (order swapped?)")
    return [f"  check {clip} t={fr['t']:.1f}s {tool}: {m}" for m in msgs]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True)
    ap.add_argument("--video", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--pad", type=float, default=0.15, help="box margin around keypoints, as a fraction of tool length")
    a = ap.parse_args()

    lab = json.load(open(a.labels))
    out = Path(a.out); (out / "images").mkdir(parents=True, exist_ok=True)
    ann_path = out / "annotations.json"
    tools = lab["tools"]; kps = lab["keypoints"]
    coco = json.load(open(ann_path)) if ann_path.exists() else {
        "images": [], "annotations": [],
        "categories": [{"id": i + 1, "name": t, "keypoints": kps, "skeleton": [[1, 2], [2, 3]]} for i, t in enumerate(tools)],
    }
    clip = Path(a.video).stem
    drop = {im["id"] for im in coco["images"] if im["file_name"].startswith(clip + "_")}
    coco["images"] = [im for im in coco["images"] if im["id"] not in drop]
    coco["annotations"] = [an for an in coco["annotations"] if an["image_id"] not in drop]
    next_img = max([im["id"] for im in coco["images"]], default=0) + 1
    next_ann = max([an["id"] for an in coco["annotations"]], default=0) + 1

    cap = cv2.VideoCapture(a.video)
    fps = cap.get(cv2.CAP_PROP_FPS) or lab.get("fps", 30)
    n_tools = 0
    for fr in lab["frames"]:
        cap.set(cv2.CAP_PROP_POS_MSEC, fr["t"] * 1000.0)
        ok, img = cap.read()
        if not ok:
            print(f"skip frame {fr['frame']}: could not read"); continue
        h, w = img.shape[:2]
        sx, sy = w / fr.get("w", w), h / fr.get("h", h)
        name = f"{clip}_{fr['frame']:06d}.jpg"
        cv2.imwrite(str(out / "images" / name), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
        coco["images"].append({"id": next_img, "file_name": name, "width": w, "height": h, "t": fr["t"]})
        for ci, t in enumerate(tools):
            pts = fr["tools"].get(t) or []
            for m in check(clip, fr, t, pts, fr.get("w", w), fr.get("h", h)):
                print(m)
            flat, seen = [], []
            for p in pts:
                if p and p[2]:
                    # label page: 1 = seen, 2 = behind a hand but placed with confidence
                    # COCO: 2 = visible, 1 = labelled but occluded
                    x, y = p[0] * sx, p[1] * sy
                    flat += [round(x, 1), round(y, 1), 2 if p[2] == 1 else 1]; seen.append((x, y))
                else:
                    flat += [0, 0, 0]
            if not seen:
                continue
            xs, ys = [p[0] for p in seen], [p[1] for p in seen]
            span = max(max(xs) - min(xs), max(ys) - min(ys), 40.0)
            m = a.pad * span
            x0, y0 = max(0, min(xs) - m), max(0, min(ys) - m)
            x1, y1 = min(w, max(xs) + m), min(h, max(ys) + m)
            coco["annotations"].append({"id": next_ann, "image_id": next_img, "category_id": ci + 1,
                                        "keypoints": flat, "num_keypoints": len(seen),
                                        "bbox": [round(x0, 1), round(y0, 1), round(x1 - x0, 1), round(y1 - y0, 1)],
                                        "area": round((x1 - x0) * (y1 - y0), 1), "iscrowd": 0})
            next_ann += 1; n_tools += 1
        next_img += 1
    json.dump(coco, open(ann_path, "w"), indent=1)
    print(f"{clip}: {len(lab['frames'])} frames, {n_tools} tool instances -> {out}")


if __name__ == "__main__":
    main()
