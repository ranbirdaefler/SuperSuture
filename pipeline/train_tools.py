"""Train the instrument keypoint detector from labels_to_dataset.py output.

    pip install ultralytics
    python pipeline/train_tools.py --data datasets/tools --epochs 80
    python pipeline/train_tools.py --data datasets/tools --val datasets/tools_test   # train + score on held-out clips

Converts COCO keypoints to the YOLO-pose layout (classes: driver, forceps;
keypoints: tip, joint, back), fine-tunes a small pretrained pose model and
copies the best weights to pipeline/models/tools.pt.

Licence notes: Ultralytics is AGPL-3.0 (fine for this prototype; a closed
commercial product needs their licence or a swap to an Apache-licensed model).
A model trained on AIxSuture inherits its non-commercial limit.
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
from pathlib import Path


def coco_to_yolo(src: Path, dst: Path, split: str) -> list[str]:
    coco = json.load(open(src / "annotations.json"))
    names = [c["name"] for c in sorted(coco["categories"], key=lambda c: c["id"])]
    by_img: dict[int, list] = {}
    for an in coco["annotations"]:
        by_img.setdefault(an["image_id"], []).append(an)
    (dst / "images" / split).mkdir(parents=True, exist_ok=True)
    (dst / "labels" / split).mkdir(parents=True, exist_ok=True)
    for im in coco["images"]:
        w, h = im["width"], im["height"]
        shutil.copy(src / "images" / im["file_name"], dst / "images" / split / im["file_name"])
        lines = []
        for an in by_img.get(im["id"], []):
            x, y, bw, bh = an["bbox"]
            kp = an["keypoints"]
            vals = [an["category_id"] - 1, (x + bw / 2) / w, (y + bh / 2) / h, bw / w, bh / h]
            for i in range(0, len(kp), 3):
                v = kp[i + 2]
                vals += [kp[i] / w if v else 0, kp[i + 1] / h if v else 0, 2 if v else 0]
            lines.append(" ".join(f"{v:.6f}" if isinstance(v, float) else str(v) for v in vals))
        (dst / "labels" / split / (Path(im["file_name"]).stem + ".txt")).write_text("\n".join(lines))
    return names


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="training set from labels_to_dataset.py")
    ap.add_argument("--val", help="held-out set (other clips). Default: hold out 15%% of training clips")
    ap.add_argument("--model", default="yolo11n-pose.pt")
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--work", default="outputs/train_tools")
    a = ap.parse_args()

    from ultralytics import YOLO

    work = Path(a.work); shutil.rmtree(work / "yolo", ignore_errors=True)
    yolo = work / "yolo"
    names = coco_to_yolo(Path(a.data), yolo, "train")
    if a.val:
        coco_to_yolo(Path(a.val), yolo, "val")
    else:
        # hold out whole clips, never single frames, so near-duplicate frames don't leak
        imgs = sorted((yolo / "images" / "train").glob("*.jpg"))
        clips = sorted({p.stem.rsplit("_", 1)[0] for p in imgs})
        random.Random(0).shuffle(clips)
        hold = set(clips[: max(1, round(len(clips) * 0.15))])
        (yolo / "images" / "val").mkdir(parents=True, exist_ok=True); (yolo / "labels" / "val").mkdir(parents=True, exist_ok=True)
        for p in imgs:
            if p.stem.rsplit("_", 1)[0] in hold:
                shutil.move(p, yolo / "images" / "val" / p.name)
                shutil.move(yolo / "labels" / "train" / (p.stem + ".txt"), yolo / "labels" / "val" / (p.stem + ".txt"))
        print("validation clips:", sorted(hold))
    cfg = yolo / "data.yaml"
    cfg.write_text(f"path: {yolo.resolve()}\ntrain: images/train\nval: images/val\nkpt_shape: [3, 3]\nflip_idx: [0, 1, 2]\n"
                   f"names:\n" + "".join(f"  {i}: {n}\n" for i, n in enumerate(names)))

    model = YOLO(a.model)
    model.train(data=str(cfg), epochs=a.epochs, imgsz=a.imgsz, batch=8, project=str(work), name="run", exist_ok=True,
                fliplr=0.5, degrees=10, scale=0.3, hsv_v=0.4, mosaic=0.5, patience=25, plots=False)
    best = work / "run" / "weights" / "best.pt"
    out = Path(__file__).parent / "models" / "tools.pt"; out.parent.mkdir(exist_ok=True)
    shutil.copy(best, out)
    print("saved", out)


if __name__ == "__main__":
    main()
