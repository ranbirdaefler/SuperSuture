"""Record raw detector output for whole clips, so the live tracker can be tuned offline.

    .venv\\Scripts\\python pipeline\\dump_detections.py            (all training + test clips)
    python pipeline/dump_detections.py --video data/aix_A31H.mp4 --out outputs/dets

For every analysed frame (--rate per second, default 10, the same as
extract_state.py) it saves, per tool, the top --topk stage-1 candidates
(box confidence and the three keypoints with their confidences), plus the
stage-2 close-up re-read of the best driver / forceps tip and the needle.
Output: outputs/dets/<clip>.dets.json (small, a few MB per clip).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
TOOLS = ["driver", "forceps", "needle"]


def r1(v):
    return round(float(v), 1)


def r2(v):
    return round(float(v), 2)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", nargs="*", help="default: every clip in data/train and data/")
    ap.add_argument("--out", default=str(ROOT / "outputs" / "dets"))
    ap.add_argument("--model", default=str(HERE / "models" / "tools.pt"))
    ap.add_argument("--rate", type=float, default=10.0, help="frames analysed per second")
    ap.add_argument("--topk", type=int, default=5)
    ap.add_argument("--conf", type=float, default=0.05)
    ap.add_argument("--split", choices=["test", "val"], help="all clips of that split in data_split.json that have labels")
    a = ap.parse_args()
    if a.split:
        import split as sp
        a.video = [str(v) for c in (sp.TEST if a.split == "test" else sp.VAL)
                   if (ROOT / "data" / "labels" / f"{c}.labels.json").exists() and (v := sp.find_video(c)) is not None]
        print(f"{a.split} clips:", " ".join(Path(v).stem for v in a.video))
    from ultralytics import YOLO
    model = YOLO(a.model)
    imgsz = int(model.overrides.get("imgsz") or 960)
    refiner = None
    tw = Path(a.model).with_name("tips.pt")
    if tw.exists():
        from supersuture.tip_refiner import TipRefiner
        refiner = TipRefiner(str(tw))
        print("using tip refiner", tw)
    nhm = None
    hw = Path(a.model).with_name("needle_hm.pt")
    if hw.exists():
        from supersuture.needle_hm import NeedleHM
        nhm = NeedleHM(str(hw))
        print("using needle close-up model", hw)
    videos = a.video or sorted(str(p) for p in list((ROOT / "data" / "train").glob("*.mp4")) + list((ROOT / "data").glob("aix_*.mp4")))
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    for v in videos:
        clip = Path(v).stem
        dst = out / f"{clip}.dets.json"
        cap = cv2.VideoCapture(v)
        fps = cap.get(cv2.CAP_PROP_FPS) or 29.97
        step = max(1, int(round(fps / a.rate)))
        W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        frames, f, t0 = [], -1, time.time()
        prev_img, last_nh = None, None
        while True:
            ok = cap.grab()
            if not ok:
                break
            f += 1
            if f % step:
                continue
            ok, img = cap.retrieve()
            if not ok:
                break
            r = model.predict(img, conf=a.conf, imgsz=imgsz, verbose=False)[0]
            cand = {t: [] for t in TOOLS}
            if r.boxes is not None and len(r.boxes):
                cls = r.boxes.cls.cpu().numpy().astype(int)
                cf = r.boxes.conf.cpu().numpy()
                kxy = r.keypoints.xy.cpu().numpy()
                kc = r.keypoints.conf.cpu().numpy()
                for i in np.argsort(-cf):
                    n = model.names[int(cls[i])]
                    if n in cand and len(cand[n]) < a.topk:
                        cand[n].append([r2(cf[i])] + [x for (px, py), c in zip(kxy[i], kc[i]) for x in (r1(px), r1(py), r2(c))])
            rec = {"f": f, "c": {k: v_ for k, v_ in cand.items() if v_}}
            if refiner is not None:
                coarse = {n: cand[n][0][1:3] for n in ("driver", "forceps") if cand[n] and cand[n][0][3] >= 0.3}
                ref = refiner.refine(img, coarse)
                rr = {n: [x for p in pts for x in ((r1(p[0]), r1(p[1])) if p else (None, None))] for n, pts in ref.items()}
                if "needle" in rr:
                    rr["needle_conf"] = r2(refiner.needle_conf)
                if rr:
                    rec["r"] = rr
            if nhm is not None:
                # close-up needle model around the best driver / forceps tips and the last needle it found
                centres = [tuple(cand[n][0][1:3]) for n in ("driver", "forceps") if cand[n] and cand[n][0][3] >= 0.3]
                if last_nh is not None:
                    centres.append(last_nh)
                res = nhm.find(img, prev_img, centres) if centres else None
                if res is not None:
                    rec["nh"] = [r2(res[0])] + [x for (px, py, c) in res[1] for x in (r1(px), r1(py), r2(c))]
                    last_nh = tuple(np.mean([p[:2] for p in res[1]], 0)) if res[0] >= 0.5 else None
                prev_img = img
            frames.append(rec)
        json.dump({"clip": clip, "fps": fps, "step": step, "w": W, "h": H, "topk": a.topk,
                   "cand_format": "conf, then x y kpconf for tip joint back",
                   "frames": frames}, open(dst, "w"))
        print(f"{clip}: {len(frames)} frames in {time.time() - t0:.0f}s -> {dst}")


if __name__ == "__main__":
    main()
