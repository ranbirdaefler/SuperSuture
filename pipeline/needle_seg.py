"""Build the needle segmentation set and train the needle model (stage 3).

    python pipeline/needle_seg.py --data datasets/tools --bblab data/external/bblab_needle \
        --out datasets/needle_seg --train --device 0

Crops (448 px at full resolution, the same size the tracker uses) come from:
  * our labels: a crop around every labelled needle (jittered), the mask drawn
    as a thin arc through point / middle / tail;
  * negatives: crops around driver / forceps tips in frames with no needle
    labelled, so the model learns that steel jaws are not a needle;
  * copy-paste: BBlab (CC BY 4.0) needle cut-outs, scaled to the needle size in
    our footage, pasted into our tool-tip crops with a little blur, so more
    needles appear against our pads. (Plain BBlab crops: --bblab-direct.)
Labels are YOLO-seg polygons, one class "needle". The trained weights go to
pipeline/models/needle_seg.pt; tools.py, eval_tools.py and prefill use them
automatically when present.
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
from pathlib import Path
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from split import VAL  # noqa: E402

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
S = 448


def arc_points(p, m, q, n=24):
    a, b, c = map(np.asarray, (p, m, q))
    d = 2 * (a[0] * (b[1] - c[1]) + b[0] * (c[1] - a[1]) + c[0] * (a[1] - b[1]))
    if abs(d) < 1e-6:
        return np.array([a, b, c])
    sq = lambda v: v @ v
    ux = (sq(a) * (b[1] - c[1]) + sq(b) * (c[1] - a[1]) + sq(c) * (a[1] - b[1])) / d
    uy = (sq(a) * (c[0] - b[0]) + sq(b) * (a[0] - c[0]) + sq(c) * (b[0] - a[0])) / d
    r = np.hypot(a[0] - ux, a[1] - uy)
    if r > 400:
        return np.array([a, b, c])
    ang = lambda v: np.arctan2(v[1] - uy, v[0] - ux)
    t0, t1, t2 = ang(a), ang(b), ang(c)
    norm = lambda x: x % (2 * np.pi)
    span = norm(t2 - t0)
    if norm(t1 - t0) > span:
        span -= 2 * np.pi
    t = t0 + span * np.linspace(0, 1, n)
    return np.c_[ux + r * np.cos(t), uy + r * np.sin(t)]


def mask_to_polys(mask):
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return [c.reshape(-1, 2) for c in cs if len(c) >= 3 and cv2.contourArea(c) >= 4]


def write(out, split, name, img, polys):
    cv2.imwrite(str(out / "images" / split / (name + ".jpg")), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    h, w = img.shape[:2]
    lines = ["0 " + " ".join(f"{x / w:.5f} {y / h:.5f}" for x, y in p) for p in polys]
    (out / "labels" / split / (name + ".txt")).write_text("\n".join(lines))


def crop_at(img, cx, cy):
    H, W = img.shape[:2]
    x0 = int(np.clip(cx - S / 2, 0, max(0, W - S))); y0 = int(np.clip(cy - S / 2, 0, max(0, H - S)))
    return img[y0:y0 + S, x0:x0 + S].copy(), x0, y0


def build(a):
    rng = random.Random(0)
    out = Path(a.out); shutil.rmtree(out, ignore_errors=True)
    for sp in ("train", "val"):
        (out / "images" / sp).mkdir(parents=True); (out / "labels" / sp).mkdir(parents=True)
    n = {"ours": 0, "neg": 0, "bblab": 0, "paste": 0}
    sizes, hosts = [], []   # needle chord lengths in our footage; crops to paste into
    for d in a.data:
        d = Path(d)
        if not (d / "annotations.json").exists():
            print(f"skip {d}: no annotations.json"); continue
        coco = json.load(open(d / "annotations.json"))
        cats = {c["id"]: c["name"] for c in coco["categories"]}
        by = {}
        for an in coco["annotations"]:
            by.setdefault(an["image_id"], {})[cats[an["category_id"]]] = np.array(an["keypoints"], float).reshape(3, 3)
        val_clips = set(a.val_clips)
        for im in coco["images"]:
            t = by.get(im["id"], {})
            clip = "_".join(Path(im["file_name"]).stem.split("_")[:2])
            split = "val" if clip in val_clips else "train"
            img = None
            nd = t.get("needle")
            if nd is not None and (nd[:, 2] > 0).sum() >= 2:
                img = cv2.imread(str(d / "images" / im["file_name"]))
                pts = nd[nd[:, 2] > 0][:, :2]
                line = arc_points(*nd[:, :2]) if (nd[:, 2] > 0).all() else pts
                sizes.append(float(np.linalg.norm(pts[0] - pts[-1])))
                for k in range(a.per_needle):
                    c = pts.mean(0) + np.array([rng.uniform(-0.3, 0.3) * S, rng.uniform(-0.3, 0.3) * S])
                    cr, x0, y0 = crop_at(img, *c)
                    m = np.zeros(cr.shape[:2], np.uint8)
                    cv2.polylines(m, [np.round(line - [x0, y0]).astype(np.int32)], False, 1, a.thickness)
                    polys = mask_to_polys(m)
                    if polys:
                        write(out, split, f"{Path(im['file_name']).stem}_n{k}", cr, polys); n["ours"] += 1
            else:
                for tool in ("driver", "forceps"):
                    tp = t.get(tool)
                    if tp is None or tp[0, 2] == 0 or rng.random() > a.neg_rate:
                        continue
                    img = img if img is not None else cv2.imread(str(d / "images" / im["file_name"]))
                    cr, _, _ = crop_at(img, tp[0, 0] + rng.uniform(-60, 60), tp[0, 1] + rng.uniform(-60, 60))
                    write(out, split, f"{Path(im['file_name']).stem}_{tool}_neg", cr, []); n["neg"] += 1
                    if split == "train":
                        hosts.append(cr)
    med = float(np.median(sizes)) if sizes else 90.0
    print(f"needle chord in our footage: median {med:.0f}px over {len(sizes)} labels")
    # BBlab: needle polygons, rescaled to our needle size
    cut = []
    src = Path(a.bblab) if a.bblab else None
    if src and src.exists():
        items = []
        for sp in ("train", "valid", "test"):
            f = src / sp / "_annotations.coco.json"
            if not f.exists():
                continue
            dd = json.load(open(f))
            names = {c["id"]: c["name"] for c in dd["categories"]}
            ims = {i["id"]: i for i in dd["images"]}
            for an in dd["annotations"]:
                if "needle" in names[an["category_id"]] and an.get("segmentation") and len(an["segmentation"][0]) >= 6:
                    items.append((src / sp / ims[an["image_id"]]["file_name"], an))
        rng.shuffle(items)
        for path, an in items[: a.bblab_max]:
            img = cv2.imread(str(path))
            if img is None:
                continue
            poly = np.array(an["segmentation"][0], float).reshape(-1, 2)
            chord = max(np.ptp(poly[:, 0]), np.ptp(poly[:, 1]), 1)
            sc = med * rng.uniform(0.7, 1.4) / chord
            img = cv2.resize(img, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA if sc < 1 else cv2.INTER_LINEAR)
            poly = poly * sc
            canvas = cv2.GaussianBlur(cv2.resize(img, (S, S)), (31, 31), 0) if min(img.shape[:2]) < S else None
            c = poly.mean(0)
            if canvas is not None:
                h, w = img.shape[:2]
                ox, oy = S // 2 - int(c[0]), S // 2 - int(c[1])
                xs0, ys0 = max(0, -ox), max(0, -oy); xd0, yd0 = max(0, ox), max(0, oy)
                ww, hh = min(w - xs0, S - xd0), min(h - ys0, S - yd0)
                canvas[yd0:yd0 + hh, xd0:xd0 + ww] = img[ys0:ys0 + hh, xs0:xs0 + ww]
                cr, p2 = canvas, poly + [ox, oy]
            else:
                cr, x0, y0 = crop_at(img, *c); p2 = poly - [x0, y0]
            m = np.zeros((S, S), np.uint8); cv2.fillPoly(m, [np.round(p2).astype(np.int32)], 1)
            polys = mask_to_polys(m)
            if polys:
                if a.bblab_direct:
                    # off by default: BBlab frames often show more needle than the polygon covers,
                    # and the enlarged background repeats the scene, so they'd teach needles as background
                    write(out, "train", f"ext_bblab_{n['bblab']:04d}", cr, polys); n["bblab"] += 1
                # cut-out for copy-paste: only the masked pixels travel, so nothing unlabelled comes along
                x, y, w, h = cv2.boundingRect(np.round(p2).astype(np.int32))
                if w > 4 and h > 4 and x >= 0 and y >= 0 and x + w <= S and y + h <= S:
                    cut.append((cr[y:y + h, x:x + w].copy(), m[y:y + h, x:x + w].copy()))
    # copy-paste BBlab needles into our tool-tip crops
    for k in range(min(a.paste, len(hosts) if cut else 0)):
        host = hosts[k % len(hosts)].copy()
        patch, pm = cut[rng.randrange(len(cut))]
        if rng.random() < 0.5:
            patch, pm = patch[:, ::-1], pm[:, ::-1]
        rot = rng.choice([None, cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_180, cv2.ROTATE_90_COUNTERCLOCKWISE])
        if rot is not None:
            patch, pm = cv2.rotate(np.ascontiguousarray(patch), rot), cv2.rotate(np.ascontiguousarray(pm), rot)
        h, w = pm.shape
        if h >= S or w >= S:
            continue
        x0 = rng.randrange(0, S - w); y0 = rng.randrange(0, S - h)
        reg = host[y0:y0 + h, x0:x0 + w]
        alpha = cv2.GaussianBlur(pm.astype(np.float32), (3, 3), 0)[..., None]
        host[y0:y0 + h, x0:x0 + w] = (alpha * patch + (1 - alpha) * reg).astype(np.uint8)
        host = cv2.GaussianBlur(host, (3, 3), 0.6)
        m = np.zeros((S, S), np.uint8); m[y0:y0 + h, x0:x0 + w] = pm
        polys = mask_to_polys(m)
        if polys:
            write(out, "train", f"ext_paste_{k:04d}", host, polys); n["paste"] += 1
    (out / "data.yaml").write_text(f"path: {out.resolve()}\ntrain: images/train\nval: images/val\nnames:\n  0: needle\n")
    print("needle-seg crops:", n, "->", out)
    if not any((out / "images" / "val").iterdir()):
        print("warning: no validation crops (no --val-clips with needles)")


def train(a):
    from ultralytics import YOLO
    model = YOLO(a.model)
    work = Path(a.work)
    model.train(data=str(Path(a.out) / "data.yaml"), epochs=a.epochs, imgsz=640, batch=a.batch, device=a.device,
                project=str(work.resolve()), name="run", exist_ok=True, workers=4, cache="ram",
                degrees=180, fliplr=0.5, flipud=0.5, scale=0.3, translate=0.1, hsv_h=0.08, hsv_s=0.6, hsv_v=0.4,
                mosaic=0.5, mixup=0.0, patience=30, cos_lr=True, plots=False, overlap_mask=False)
    dst = Path(a.dest); dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(Path(model.trainer.best), dst)
    print("saved", dst)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", default=[str(ROOT / "datasets" / "tools")])
    ap.add_argument("--bblab", default=str(ROOT / "data" / "external" / "bblab_needle"))
    ap.add_argument("--bblab-max", type=int, default=400)
    ap.add_argument("--paste", type=int, default=600)
    ap.add_argument("--bblab-direct", action="store_true", help="also train on BBlab crops directly (not recommended)")
    ap.add_argument("--per-needle", type=int, default=2)
    ap.add_argument("--neg-rate", type=float, default=0.3)
    ap.add_argument("--thickness", type=int, default=7, help="needle mask width in full-res pixels")
    ap.add_argument("--val-clips", nargs="*", default=VAL, help="clips whose crops validate instead of train")
    ap.add_argument("--out", default=str(ROOT / "datasets" / "needle_seg"))
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--model", default="yolo11s-seg.pt")
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default=None)
    ap.add_argument("--work", default=str(ROOT / "outputs" / "train_needle"))
    ap.add_argument("--dest", default=str(Path(__file__).resolve().parent / "models" / "needle_seg.pt"))
    a = ap.parse_args()
    build(a)
    if a.train:
        train(a)


if __name__ == "__main__":
    main()
