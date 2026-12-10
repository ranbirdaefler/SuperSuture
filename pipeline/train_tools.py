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


def motion_blur(img, rng):
    """Directional blur like a fast-moving instrument (kernel 9-31 px at a random angle)."""
    import cv2
    import numpy as np
    k = int(rng.integers(4, 16)) * 2 + 1
    ker = np.zeros((k, k), np.float32); ker[k // 2, :] = 1.0
    rot = cv2.getRotationMatrix2D((k / 2 - 0.5, k / 2 - 0.5), float(rng.uniform(0, 180)), 1.0)
    ker = cv2.warpAffine(ker, rot, (k, k)); ker /= max(ker.sum(), 1e-6)
    return cv2.filter2D(img, -1, ker)


def coco_to_yolo(src: Path, dst: Path, split: str, blur_frac: float = 0.0) -> list[str]:
    coco = json.load(open(src / "annotations.json"))
    names = [c["name"] for c in sorted(coco["categories"], key=lambda c: c["id"])]
    import numpy as np
    rng = np.random.default_rng(0)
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
        if blur_frac > 0 and rng.random() < blur_frac and lines:
            # extra motion-blurred copy (same labels): fast moves are where the detector drops tools
            import cv2
            stem = Path(im["file_name"]).stem + "_mb"
            cv2.imwrite(str(dst / "images" / split / (stem + ".jpg")),
                        motion_blur(cv2.imread(str(src / "images" / im["file_name"])), rng), [cv2.IMWRITE_JPEG_QUALITY, 90])
            (dst / "labels" / split / (stem + ".txt")).write_text("\n".join(lines))
    return names


AUG = {
    "strong": dict(degrees=180, fliplr=0.5, flipud=0.5, scale=0.4, translate=0.15,
                   hsv_h=0.1, hsv_s=0.7, hsv_v=0.45, mosaic=1.0, close_mosaic=15, mixup=0.05),
    "moderate": dict(degrees=30, fliplr=0.5, flipud=0.5, scale=0.3, translate=0.1,
                     hsv_h=0.05, hsv_s=0.6, hsv_v=0.4, mosaic=0.5, close_mosaic=10, mixup=0.0),
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", required=True, help="training set(s); our clips first, extra sets after")
    ap.add_argument("--val", help="held-out set (other clips). Default: hold out 15%% of training clips")
    ap.add_argument("--model", default="yolo11s-pose.pt", help="n=fast/rough, s=default, m=best if you have a GPU")
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--work", default="outputs/train_tools")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--device", default=None, help="e.g. 0 for the first GPU; CPU if omitted")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--aug", choices=["strong", "moderate"], default="strong")
    ap.add_argument("--out", default=None, help="where to copy the best weights (default pipeline/models/tools.pt)")
    ap.add_argument("--cache", default="ram", help="ram (fast), disk, or none")
    ap.add_argument("--blur-copies", type=float, default=0.25, help="share of training images that also get a motion-blurred copy")
    a = ap.parse_args()

    from ultralytics import YOLO

    work = Path(a.work); shutil.rmtree(work / "yolo", ignore_errors=True)
    yolo = work / "yolo"
    names = None
    for d in a.data:
        n = coco_to_yolo(Path(d), yolo, "train", a.blur_copies)
        assert names is None or n == names, f"class mismatch in {d}"
        names = n
    if a.val:
        coco_to_yolo(Path(a.val), yolo, "val")
    else:
        # hold out whole clips, never single frames, so near-duplicate frames don't leak
        # only our own clips are held out; external images (ext_*) always train
        imgs = sorted(p for p in (yolo / "images" / "train").glob("*.jpg") if not p.name.startswith("ext_"))
        clips = sorted({"_".join(p.stem.split("_")[:2]) for p in imgs})
        random.Random(0).shuffle(clips)
        hold = set(clips[: max(1, round(len(clips) * 0.15))])
        (yolo / "images" / "val").mkdir(parents=True, exist_ok=True); (yolo / "labels" / "val").mkdir(parents=True, exist_ok=True)
        for p in imgs:
            if "_".join(p.stem.split("_")[:2]) in hold:
                shutil.move(p, yolo / "images" / "val" / p.name)
                shutil.move(yolo / "labels" / "train" / (p.stem + ".txt"), yolo / "labels" / "val" / (p.stem + ".txt"))
        print("validation clips:", sorted(hold))
    cfg = yolo / "data.yaml"
    cfg.write_text(f"path: {yolo.resolve()}\ntrain: images/train\nval: images/val\nkpt_shape: [3, 3]\nflip_idx: [0, 1, 2]\n"
                   f"names:\n" + "".join(f"  {i}: {n}\n" for i, n in enumerate(names)))

    model = YOLO(a.model)
    # Overhead camera: any in-plane rotation and either flip is a valid view, so
    # augment hard. Keypoints have no left/right pairs, so flip_idx is identity.
    # Strong hue jitter recolours the drape/pad (steel has little hue) so the
    # model cannot lean on AIxSuture's green-and-white background.
    model.train(data=str(cfg), epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, device=a.device,
                project=str(work.resolve()), name="run", exist_ok=True,
                workers=a.workers, cache=(a.cache if a.cache != "none" else False),
                **AUG[a.aug],
                pose=16.0, kobj=2.0, patience=40, cos_lr=True, plots=False)
    best = Path(model.trainer.best)
    out = Path(a.out) if a.out else Path(__file__).parent / "models" / "tools.pt"; out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(best, out)
    print("saved", out)


if __name__ == "__main__":
    main()
