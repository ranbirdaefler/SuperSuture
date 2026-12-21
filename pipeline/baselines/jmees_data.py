"""Write our training / validation sets in the input format of the OSS 2025 Task 3 winner (team Jmees,
github.com/ShunsukeKikuchi/oss25_sol), so their own training code runs on our data unchanged.

    python pipeline/baselines/jmees_data.py --out data/oss_jmees

Reads the same COCO sets our detector trains on (datasets/tools from build_datasets.py, i.e. the labelled
frames of the training students plus the optical-flow propagated neighbours; datasets/tools_val for model
selection) and the videos (split.find_video). Writes

    <out>/train/frames/<clip>_frame_<f>.png   (+ <clip>_frame_<f-1>.png, the frame before: their flow input)
    <out>/train/mot/<clip>_frame_<f>.txt      one MOT line per tool:  f,tid,cls,-1,-1,-1,-1, x,y,v, x,y,v, x,y,v
    <out>/val/frames/<clip>/<clip>_frame_<f>.png, <out>/val/frames/<clip>_frame_<f-1>.png
    <out>/val/mot/<clip>.txt

Class mapping onto their 6-class / 27-channel layout (their code is not changed):
    driver  -> class 4 needle_holder (tip, joint, back)
    forceps -> class 3 tweezers      (tip, joint, back)
    needle  -> class 5 needle        (point, middle, tail)
Hands and scissors are never labelled in our data, so those channels only ever see "out of frame".
Visibility: COCO 2 seen -> 2 visible, 1 hidden-but-placed -> 1 occluded, 0 unknown -> 0 (their "outside").

Frames are stored at 960x540 (their recipe resizes every frame to 540x960 before anything else, flow
included), so this changes nothing but disk use; keypoints are scaled to match.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "pipeline"))
from split import find_video  # noqa: E402

CLS = {"driver": 4, "forceps": 3, "needle": 5}
W, H = 960, 540


def read_pair(cap, f: int):
    """frames f-1 and f (BGR); f-1 = f when f == 0."""
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, f - 1))
    ok, a = cap.read()
    if not ok:
        return None, None
    if f == 0:
        return a, a
    ok, b = cap.read()
    return (a, b) if ok else (None, None)


def mot_lines(f: int, anns: list, cats: dict, sx: float, sy: float) -> list[str]:
    out = []
    for an in anns:
        tool = cats[an["category_id"]]
        if tool not in CLS:
            continue
        k = an["keypoints"]
        trip = []
        for j in range(3):
            x, y, v = k[3 * j: 3 * j + 3]
            v = int(v)
            trip += [f"{x * sx:.1f}", f"{y * sy:.1f}", str(v)] if v > 0 else ["0", "0", "0"]
        cls = CLS[tool]
        out.append(f"{f},{cls},{cls},-1,-1,-1,-1," + ",".join(trip))
    return out


def convert(coco_dir: Path, out: Path, split: str) -> int:
    coco = json.load(open(coco_dir / "annotations.json"))
    cats = {c["id"]: c["name"] for c in coco["categories"]}
    anns = defaultdict(list)
    for an in coco["annotations"]:
        anns[an["image_id"]].append(an)
    by_clip = defaultdict(list)
    for im in coco["images"]:
        stem = Path(im["file_name"]).stem          # <clip>_<frame:06d>
        clip, f = stem.rsplit("_", 1)
        by_clip[clip].append((int(f), im))
    fr_dir, mot_dir = out / split / "frames", out / split / "mot"
    fr_dir.mkdir(parents=True, exist_ok=True); mot_dir.mkdir(parents=True, exist_ok=True)
    n = 0
    for clip, items in sorted(by_clip.items()):
        video = find_video(clip)
        if video is None:
            print(f"skip {clip}: video not found"); continue
        cap = cv2.VideoCapture(str(video))
        val_lines = []
        for f, im in sorted(items, key=lambda t: t[0]):
            prev, cur = read_pair(cap, f)
            if cur is None:
                print(f"skip {clip} frame {f}: could not read"); continue
            sx, sy = W / im["width"], H / im["height"]
            name = f"{clip}_frame_{f}"
            dst = (fr_dir / clip) if split == "val" else fr_dir
            dst.mkdir(exist_ok=True)
            cv2.imwrite(str(dst / f"{name}.png"), cv2.resize(cur, (W, H), interpolation=cv2.INTER_AREA))
            if f > 0:   # their loader looks for the previous frame flat in frames/
                cv2.imwrite(str(fr_dir / f"{clip}_frame_{f - 1}.png"), cv2.resize(prev, (W, H), interpolation=cv2.INTER_AREA))
            lines = mot_lines(f, anns[im["id"]], cats, sx, sy)
            if split == "train":
                (mot_dir / f"{name}.txt").write_text("\n".join(lines) + "\n")
            else:
                val_lines += lines
            n += 1
        if split == "val":
            (mot_dir / f"{clip}.txt").write_text("\n".join(val_lines) + "\n")
        print(f"{split} {clip}: {len(items)} frames")
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", nargs="+", default=[str(ROOT / "datasets" / "tools")],
                    help="COCO set(s) to train on (default: datasets/tools, the same set our detector trains on)")
    ap.add_argument("--val", default=str(ROOT / "datasets" / "tools_val"))
    ap.add_argument("--out", default=str(ROOT / "data" / "oss_jmees"))
    a = ap.parse_args()
    out = Path(a.out)
    n = sum(convert(Path(d), out, "train") for d in a.train)
    m = convert(Path(a.val), out, "val")
    print(f"done: {n} training frames, {m} validation frames -> {out}")


if __name__ == "__main__":
    main()
