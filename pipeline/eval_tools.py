"""Score the instrument model on held-out labelled clips.

    python pipeline/eval_tools.py --data datasets/tools_test [--model pipeline/models/tools.pt]

For each tool: how often it is found when labelled (recall), how often it is
reported when not labelled (false alarms), and the pixel error of each
keypoint (median and 90th percentile, in source-video pixels; 1080p).
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", nargs="+", default=[os.path.join(HERE, "models", "tools.pt")], help="one or more weights to compare")
    ap.add_argument("--imgsz", type=int, default=None, help="default: the resolution each model was trained at")
    ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument("--kp-conf", type=float, default=0.3)
    ap.add_argument("--no-refine", action="store_true", help="ignore tips.pt next to the model")
    ap.add_argument("--no-needle-seg", action="store_true", help="ignore needle_seg.pt next to the model")
    ap.add_argument("--no-needle-hm", action="store_true", help="ignore needle_hm.pt (close-up heatmap needle model) next to the model")
    a = ap.parse_args()
    for w in a.model:
        if os.path.exists(w):
            evaluate(w, a)
        else:
            print(f"(no {w})")


def evaluate(weights, a) -> None:
    from ultralytics import YOLO
    model = YOLO(weights)
    imgsz = a.imgsz or int(model.overrides.get("imgsz") or 960)
    refiner = None
    tw = os.path.join(os.path.dirname(weights), "tips.pt")
    if not a.no_refine and os.path.exists(tw):
        import sys; sys.path.insert(0, HERE)
        from supersuture.tip_refiner import TipRefiner
        refiner = TipRefiner(tw)
    nseg = None
    sw = os.path.join(os.path.dirname(weights), "needle_seg.pt")
    if not a.no_refine and not a.no_needle_seg and os.path.exists(sw):
        import sys; sys.path.insert(0, HERE)
        from supersuture.needle_seg import NeedleSeg
        nseg = NeedleSeg(sw)
    nhm = None
    hw = os.path.join(os.path.dirname(weights), "needle_hm.pt")
    if not a.no_refine and not a.no_needle_hm and os.path.exists(hw):
        import sys; sys.path.insert(0, HERE)
        from supersuture.needle_hm import NeedleHM
        nhm = NeedleHM(hw)
        nseg = None   # the heatmap model replaces the segmenter
    coco = json.load(open(Path(a.data) / "annotations.json"))
    cats = {c["id"]: c for c in coco["categories"]}
    gt: dict[int, dict] = {}
    for an in coco["annotations"]:
        gt.setdefault(an["image_id"], {})[cats[an["category_id"]]["name"]] = np.array(an["keypoints"], float).reshape(-1, 3)
    stats = {c["name"]: {"n": 0, "found": 0, "fa": 0, "neg": 0, "err": [[], [], []],
                         "n_seen": 0, "f_seen": 0} for c in cats.values()}
    for im in coco["images"]:
        img = cv2.imread(str(Path(a.data) / "images" / im["file_name"]))
        r = model.predict(img, imgsz=imgsz, conf=a.conf, verbose=False)[0]
        pred = {}
        for i, c in enumerate(r.boxes.cls.cpu().numpy().astype(int)):
            n = model.names[int(c)]; cf = float(r.boxes.conf[i])
            if n not in pred or cf > pred[n][0]:
                pred[n] = (cf, r.keypoints.xy[i].cpu().numpy(), r.keypoints.conf[i].cpu().numpy())
        if refiner is not None:
            coarse = {n: pred[n][1][0] for n in ("driver", "forceps") if n in pred and pred[n][2][0] >= a.kp_conf}
            for n, pts in refiner.refine(img, coarse).items():
                pred[n] = (pred.get(n, (1.0,))[0], np.array([p[:2] if p else [0, 0] for p in pts], float),
                           np.array([1.0 if p else 0.0 for p in pts]))
        if nhm is not None and "needle" not in pred:
            centres = [tuple(pred[n][1][0]) for n in ("driver", "forceps") if n in pred]
            res = nhm.find(img, None, centres) if centres else None   # single images: no previous frame
            if res is not None and res[0] >= 0.5:
                pred["needle"] = (res[0], np.array([p[:2] for p in res[1]], float), np.array([p[2] for p in res[1]]))
        if nseg is not None and "needle" not in pred:
            centres = [tuple(pred[n][1][0]) for n in ("driver", "forceps") if n in pred]
            res = nseg.find(img, centres) if centres else None
            if res is not None and res[0] >= 0.3:
                pred["needle"] = (res[0], np.array(res[1], float), np.ones(3))
        for name, s in stats.items():
            g = gt.get(im["id"], {}).get(name)
            if g is None:
                s["neg"] += 1; s["fa"] += name in pred; continue
            s["n"] += 1
            seen = bool((g[:, 2] == 2).any())   # at least one point marked as seen (not only placed behind something)
            s["n_seen"] += seen
            if name not in pred:
                continue
            s["found"] += 1
            s["f_seen"] += seen
            _, xy, kc = pred[name]
            if name == "needle" and g[0, 2] > 0 and g[2, 2] > 0 and kc[0] >= a.kp_conf and kc[2] >= a.kp_conf:
                # the segmenter can't tell point from tail: score the needle in its better orientation
                if np.linalg.norm(xy[0] - g[2, :2]) + np.linalg.norm(xy[2] - g[0, :2]) < \
                        np.linalg.norm(xy[0] - g[0, :2]) + np.linalg.norm(xy[2] - g[2, :2]):
                    xy, kc = xy[[2, 1, 0]], kc[[2, 1, 0]]
            for k in range(3):
                if g[k, 2] > 0 and kc[k] >= a.kp_conf:
                    s["err"][k].append(float(np.linalg.norm(xy[k] - g[k, :2])))
    kp_names = coco["categories"][0]["keypoints"]
    print(f"{len(coco['images'])} frames, model {weights} @ {imgsz}px" + (" + tip refiner" if refiner else "") + (" + needle seg" if nseg else "") + (" + needle close-up model" if nhm else ""))
    for name, s in stats.items():
        rec = s["found"] / max(s["n"], 1); fa = s["fa"] / max(s["neg"], 1)
        errs = "  ".join(f"{kp_names[k]} {np.median(e):.0f}/{np.percentile(e, 90):.0f}px" if e else f"{kp_names[k]} -"
                         for k, e in enumerate(s["err"]))
        print(f"  {name:8s} found {s['found']}/{s['n']} ({rec:.0%})  false alarms {s['fa']}/{s['neg']} ({fa:.0%})  error median/90%: {errs}")
        nc, fc = s["n"] - s["n_seen"], s["found"] - s["f_seen"]
        print(f"  {'':8s}   when seen: {s['f_seen']}/{s['n_seen']}   when only placed behind something: {fc}/{nc}")


if __name__ == "__main__":
    main()
