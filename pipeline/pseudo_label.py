"""Let the model label the clips nobody has labelled, and pick the frames a person should check.

    python pipeline/pseudo_label.py --zip "AlxSuture/Package 01.zip"

For every clip in the zip that is not already a training or test clip
(data/train/, data/), it:

1. extracts the clip to --pool (default: %USERPROFILE%/SuperSutureData/pool,
   outside OneDrive so 5 GB of video isn't uploaded);
2. runs the current models (tools.pt + tips.pt) every --every seconds, and
   also 0.2 s before and after each of those moments;
3. keeps a frame as a pseudo-label only when it is unambiguous: driver and
   forceps both found with high confidence, all their points confident, the
   tools straight (shape check), the same tools found 0.2 s before and after
   in nearly the same place, and no half-confident detection anywhere in the
   frame (that would be a tool the pseudo-label leaves out and the model would
   learn as background). At most --max-per-clip frames per clip, spread out.
   These go to datasets/pseudo (COCO, same format as datasets/tools);
4. ranks the other frames by how unsure the model was and writes the
   --review most unsure ones (at least 5 s apart) as
   data/labels/<clip>.prefill.json for the label page. Label those, export
   <clip>.labels.json as usual, and build_datasets.py picks them up from the
   pool folder.

Test clips are never touched, so the A31H / C56Y score shows whether the
pseudo-labels helped or hurt.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
TOOLS = ["driver", "forceps", "needle"]
DEFAULT_POOL = Path(os.environ.get("SUPERSUTURE_POOL", Path.home() / "SuperSutureData" / "pool"))


def detect(model, refiner, img):
    """name -> (box conf, xy (3,2), kp conf (3,)) using stage 1, with tips re-read by stage 2."""
    r = model.predict(img, conf=0.1, imgsz=int(model.overrides.get("imgsz") or 960), verbose=False)[0]
    best = {}
    if r.boxes is not None and len(r.boxes):
        for i, c in enumerate(r.boxes.cls.cpu().numpy().astype(int)):
            n = model.names[int(c)]; cf = float(r.boxes.conf[i])
            if n in TOOLS and cf > best.get(n, (0,))[0]:
                best[n] = (cf, r.keypoints.xy[i].cpu().numpy().copy(), r.keypoints.conf[i].cpu().numpy().copy())
    if refiner is not None:
        coarse = {n: best[n][1][0] for n in ("driver", "forceps") if n in best and best[n][2][0] >= 0.3}
        ref = refiner.refine(img, coarse)
        for n in ("driver", "forceps"):
            if n in ref:
                cf, xy, kc = best[n]
                for j, p in enumerate(ref[n]):
                    if p:
                        xy[j] = p[:2]
        if "needle" in ref:
            pts = ref["needle"]
            best["needle"] = (refiner.needle_conf,
                              np.array([p[:2] if p else [0, 0] for p in pts], float),
                              np.array([0.9 if p else 0.0 for p in pts]))
    return best


def straight(xy) -> bool:
    a, b = xy[0] - xy[1], xy[2] - xy[1]
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < 1 or nb < 1:
        return False
    return np.degrees(np.arccos(np.clip(a @ b / (na * nb), -1, 1))) >= 150


def judge(d0, dm, dp, hi: float, kp: float, move_px: float):
    """Return (accepted tools or None, uncertainty score)."""
    unsure = 0.0
    acc = {}
    for n in TOOLS:
        cf = d0.get(n, (0.0,))[0]
        if 0.1 <= cf < hi:
            unsure += 1.0 - abs(cf - 0.5) * 2 + 0.5   # half-confident detection
        if cf < hi:
            continue
        _, xy, kc = d0[n]
        need = 3 if n != "needle" else 2
        if (kc >= kp).sum() < need:
            unsure += 0.5; continue
        if n != "needle" and not straight(xy):
            unsure += 1.0; continue
        ok_t = True
        for dn in (dm, dp):
            if n not in dn or np.linalg.norm(dn[n][1][0] - xy[0]) > move_px:
                ok_t = False
        if not ok_t:
            unsure += 1.0; continue
        acc[n] = [[float(x), float(y), 2] if c >= kp else None for (x, y), c in zip(xy, kc)]
    # a tool missing in this frame but present around it is a likely miss
    for n in ("driver", "forceps"):
        if n not in d0 and (n in dm or n in dp):
            unsure += 1.0
    good = "driver" in acc and "forceps" in acc and unsure == 0
    return (acc if good else None), unsure


def read_at(cap, frame_no):
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_no)
    ok, img = cap.read()
    return img if ok else None


def coco_add(coco, out_dir, name, img, tools_px, pad=0.15):
    h, w = img.shape[:2]
    cv2.imwrite(str(out_dir / "images" / name), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    iid = max([i["id"] for i in coco["images"]], default=0) + 1
    coco["images"].append({"id": iid, "file_name": name, "width": w, "height": h, "pseudo": True})
    aid = max([a["id"] for a in coco["annotations"]], default=0)
    for ci, t in enumerate(TOOLS):
        pts = tools_px.get(t)
        if not pts:
            continue
        seen = [p for p in pts if p]
        flat = sum(([round(p[0], 1), round(p[1], 1), 2] if p else [0, 0, 0] for p in pts), [])
        xs, ys = [p[0] for p in seen], [p[1] for p in seen]
        span = max(max(xs) - min(xs), max(ys) - min(ys), 40.0); m = pad * span
        x0, y0, x1, y1 = max(0, min(xs) - m), max(0, min(ys) - m), min(w, max(xs) + m), min(h, max(ys) + m)
        aid += 1
        coco["annotations"].append({"id": aid, "image_id": iid, "category_id": ci + 1, "keypoints": flat,
                                    "num_keypoints": len(seen), "iscrowd": 0,
                                    "bbox": [round(x0, 1), round(y0, 1), round(x1 - x0, 1), round(y1 - y0, 1)],
                                    "area": round((x1 - x0) * (y1 - y0), 1)})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", default=str(ROOT / "AlxSuture" / "Package 01.zip"))
    ap.add_argument("--pool", default=str(DEFAULT_POOL), help="where unlabelled clips are extracted (keep outside OneDrive)")
    ap.add_argument("--out", default=str(ROOT / "datasets" / "pseudo"))
    ap.add_argument("--labels", default=str(ROOT / "data" / "labels"))
    ap.add_argument("--model", default=str(HERE / "models" / "tools.pt"))
    ap.add_argument("--every", type=float, default=2.0)
    ap.add_argument("--max-per-clip", type=int, default=25)
    ap.add_argument("--review", type=int, default=8, help="frames per clip for a person to label")
    ap.add_argument("--hi", type=float, default=0.25, help="box confidence for a pseudo-label (YOLO-pose box scores run low; 0.2 detections were right on checks)")
    ap.add_argument("--kp", type=float, default=0.5, help="keypoint confidence for a pseudo-label")
    ap.add_argument("--move-px", type=float, default=60.0, help="max tip move over 0.2 s")
    ap.add_argument("--clips", nargs="*", help="only these clip ids (e.g. A61V B53D)")
    a = ap.parse_args()

    from ultralytics import YOLO
    model = YOLO(a.model)
    refiner = None
    tw = Path(a.model).with_name("tips.pt")
    if tw.exists():
        from supersuture.tip_refiner import TipRefiner
        refiner = TipRefiner(str(tw))
        print("using tip refiner", tw)

    used = {p.stem for p in (ROOT / "data" / "train").glob("*.mp4")} | {p.stem for p in (ROOT / "data").glob("*.mp4")}
    sys.path.insert(0, str(ROOT / "pipeline")); from split import HELD_OUT
    used |= HELD_OUT  # test and val students are never pseudo-labelled
    pool = Path(a.pool); pool.mkdir(parents=True, exist_ok=True)
    out = Path(a.out)
    shutil.rmtree(out, ignore_errors=True)
    (out / "images").mkdir(parents=True)
    coco = {"images": [], "annotations": [],
            "categories": [{"id": i + 1, "name": t, "keypoints": ["tip", "joint", "back"], "skeleton": [[1, 2], [2, 3]]}
                           for i, t in enumerate(TOOLS)]}
    labels_dir = Path(a.labels); labels_dir.mkdir(parents=True, exist_ok=True)

    z = zipfile.ZipFile(a.zip)
    members = [m for m in z.namelist() if m.lower().endswith(".mp4")]
    total_p = 0
    for m in sorted(members):
        cid = Path(m).stem
        clip = f"aix_{cid}"
        if clip in used or (a.clips and cid not in a.clips):
            continue
        video = pool / f"{clip}.mp4"
        spare = ROOT / "data" / "spare" / f"{clip}.mp4"
        if not video.exists():
            if spare.exists():
                shutil.copy(spare, video)
            else:
                print(f"extracting {m} -> {video}")
                with z.open(m) as src, open(video, "wb") as dst:
                    shutil.copyfileobj(src, dst, 1 << 22)
        cap = cv2.VideoCapture(str(video))
        fps = cap.get(cv2.CAP_PROP_FPS) or 29.97
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        dt = max(1, int(round(0.2 * fps)))
        cands, scored = [], []
        for t in np.arange(1.0, n / fps - 1.0, a.every):
            f0 = int(round(t * fps))
            imgs = [read_at(cap, f) for f in (f0 - dt, f0, f0 + dt)]
            if any(i is None for i in imgs):
                continue
            dm, d0, dp = (detect(model, refiner, i) for i in imgs)
            acc, unsure = judge(d0, dm, dp, a.hi, a.kp, a.move_px)
            if acc is not None:
                cands.append((f0, t, acc))
            scored.append((unsure, f0, t, d0, imgs[1].shape))
        # pseudo-labels: spread over the clip
        if len(cands) > a.max_per_clip:
            idx = np.linspace(0, len(cands) - 1, a.max_per_clip).round().astype(int)
            cands = [cands[i] for i in idx]
        for f0, t, acc in cands:
            coco_add(coco, out, f"{clip}_{f0:06d}.jpg", read_at(cap, f0), acc)
        total_p += len(cands)
        # review queue: most unsure frames, at least 5 s apart
        pick = []
        for unsure, f0, t, d0, shp in sorted(scored, key=lambda s: -s[0]):
            if unsure <= 0 or len(pick) >= a.review:
                break
            if all(abs(t - q[2]) >= 5.0 for q in pick):
                pick.append((unsure, f0, t, d0, shp))
        frames = []
        for unsure, f0, t, d0, (h, w, _) in sorted(pick, key=lambda s: s[2]):
            rec = {}
            for nme in TOOLS:
                if nme in d0:
                    _, xy, kc = d0[nme]
                    rec[nme] = [[round(float(x), 1), round(float(y), 1), 1] if c >= 0.4 else None for (x, y), c in zip(xy, kc)]
                else:
                    rec[nme] = [None, None, None]
            frames.append({"frame": f0, "t": round(f0 / fps, 3), "w": w, "h": h, "tools": rec})
        pre = labels_dir / f"{clip}.prefill.json"
        if not (labels_dir / f"{clip}.labels.json").exists():
            json.dump({"format": "supersuture-labels/1", "video": video.name, "fps": fps, "tools": TOOLS,
                       "keypoints": ["tip", "joint", "back"], "prefill": True, "review": True, "frames": frames},
                      open(pre, "w"), indent=1)
        print(f"{clip}: {len(scored)} moments checked, {len(cands)} pseudo-labelled, {len(frames)} to review -> {pre.name}")
        cap.release()
    json.dump(coco, open(out / "annotations.json", "w"), indent=1)
    print(f"{total_p} pseudo-labelled frames -> {out}.  Clips are in {pool} (open them from there in the label page).")


if __name__ == "__main__":
    main()
