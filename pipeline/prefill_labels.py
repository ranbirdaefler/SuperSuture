"""Pre-fill label.html points with the current model so labelling is only correcting.

    python pipeline/prefill_labels.py --video data/train/aix_A36O.mp4 --out data/labels/aix_A36O.prefill.json

Open the clip in label.html, click Import and pick the .prefill.json. Frames are
spaced --every seconds (match the page's Jump box). Points the model is unsure
of are left blank for you to click.
"""
from __future__ import annotations

import argparse
import json
import os

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REFINER = None
KP_MIN = 0.4


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", nargs="+", required=True, help="one or more clips")
    ap.add_argument("--out", required=True, help="output file, or a folder when several clips are given")
    ap.add_argument("--model", default=os.path.join(HERE, "models", "tools.pt"))
    ap.add_argument("--every", type=float, default=10.0)
    ap.add_argument("--conf", type=float, default=0.3)
    a = ap.parse_args()
    from ultralytics import YOLO
    model = YOLO(a.model)
    global REFINER
    tw = os.path.join(os.path.dirname(a.model), "tips.pt")
    if os.path.exists(tw):
        import sys; sys.path.insert(0, HERE)
        from supersuture.tip_refiner import TipRefiner
        REFINER = TipRefiner(tw)
        print("using tip refiner", tw)
    for v in a.video:
        out = a.out if len(a.video) == 1 and a.out.endswith(".json") else os.path.join(a.out, os.path.splitext(os.path.basename(v))[0] + ".prefill.json")
        prefill(model, v, out, a.every, a.conf)


def prefill(model, video, out_path, every, conf) -> None:
    tools = ["driver", "forceps", "needle"]
    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 29.97
    dur = cap.get(cv2.CAP_PROP_FRAME_COUNT) / fps
    frames = []
    for t in np.arange(0, max(dur - 0.1, 0), every):
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
        ok, img = cap.read()
        if not ok:
            continue
        h, w = img.shape[:2]
        r = model.predict(img, conf=conf, imgsz=int(model.overrides.get("imgsz") or 960), verbose=False)[0]
        rec = {t_: [None, None, None] for t_ in tools}
        best = {}
        if r.boxes is not None:
            for i, c in enumerate(r.boxes.cls.cpu().numpy().astype(int)):
                n = model.names[int(c)]; cf = float(r.boxes.conf[i])
                if n in rec and cf > best.get(n, (0,))[0]:
                    best[n] = (cf, r.keypoints.xy[i].cpu().numpy(), r.keypoints.conf[i].cpu().numpy())
        for n, (_, xy, kc) in best.items():
            rec[n] = [[round(float(x), 1), round(float(y), 1), 1] if c >= KP_MIN else None for (x, y), c in zip(xy, kc)]
        if REFINER is not None:
            coarse = {n: rec[n][0][:2] for n in ("driver", "forceps") if rec[n][0]}
            rec.update(REFINER.refine(img, coarse))
        frames.append({"frame": int(round(t * 29.97)), "t": float(t), "w": w, "h": h, "tools": rec})
    out = {"format": "supersuture-labels/1", "video": os.path.basename(video), "fps": 29.97,
           "tools": tools, "keypoints": ["tip", "joint", "back"], "prefill": True, "frames": frames}
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    json.dump(out, open(out_path, "w"), indent=1)
    print(f"{len(frames)} frames pre-filled -> {out_path}")


if __name__ == "__main__":
    main()
