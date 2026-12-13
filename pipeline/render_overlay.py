"""Overlay video: what the detector sees, what the live tracker keeps, and the hand labels.

    python pipeline/render_overlay.py --video data/aix_C56Y.mp4 --dets outputs/dets/aix_C56Y.dets.json \
        --labels data/labels/aix_C56Y.labels.json --start 60 --dur 60 --out outputs/overlay_C56Y.mp4

Needs only OpenCV + numpy (uses the recorded detections from dump_detections.py).
  small hollow circles  = top raw candidates (thin = low confidence)
  filled dot + line     = live Kalman tip and the tool's axis (hollow ring = coasting)
  green arc             = needle (stage-2 close-up)
  white cross + label   = your hand label (shown for 1 s around labelled frames)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from supersuture.kalman import DEFAULT_PARAMS, KalmanTip  # noqa: E402

COL = {"driver": (60, 60, 230), "forceps": (230, 140, 40), "needle": (60, 200, 60)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--dets", required=True)
    ap.add_argument("--labels")
    ap.add_argument("--start", type=float, default=0)
    ap.add_argument("--dur", type=float, default=60)
    ap.add_argument("--out", required=True)
    ap.add_argument("--scale", type=float, default=0.5)
    ap.add_argument("--clean", action="store_true", help="only what the tracker outputs (the points HOTA scores): tool skeletons + needle")
    ap.add_argument("--nh-thresh", type=float, default=0.95)
    a = ap.parse_args()
    if a.clean:
        return clean(a)
    d = json.load(open(a.dets))
    fps, step = d["fps"], d["step"]
    labs = {}
    if a.labels and Path(a.labels).exists():
        for fr in json.load(open(a.labels))["frames"]:
            labs[fr["frame"]] = fr
    kf = {n: KalmanTip(**DEFAULT_PARAMS[n]) for n in ("driver", "forceps")}
    base = {}
    cap = cv2.VideoCapture(a.video)
    out = None
    f0, f1 = int(a.start * fps), int((a.start + a.dur) * fps)
    for rec in d["frames"]:
        f = rec["f"]
        cands = {}
        for n in ("driver", "forceps"):
            cs = [c for c in rec.get("c", {}).get(n, []) if c[3] >= 0.3]
            r = rec.get("r", {}).get(n)
            lst = []
            for j, c in enumerate(cs):
                x, y = (r[0], r[1]) if (j == 0 and r and r[0] is not None) else (c[1], c[2])
                lst.append((c[0], x, y, c))
            cands[n] = lst
        tracked = {}
        for n in ("driver", "forceps"):
            p, coast = kf[n].step(cands[n])
            if p is not None:
                c = kf[n].last[3] if kf[n].last is not None else None
                if c is not None:
                    bx, by, bk = c[7], c[8], c[9]
                    jb = (c[4], c[5]) if bk < 0.3 else (bx, by)
                    base[n] = np.array(jb)
                tracked[n] = (p, coast, base.get(n))
            else:
                base.pop(n, None)
        if f < f0:
            continue
        if f > f1:
            break
        cap.set(cv2.CAP_PROP_POS_FRAMES, f)
        ok, img = cap.read()
        if not ok:
            break
        # raw candidates
        for n, lst in cands.items():
            for conf, x, y, _ in lst[:3]:
                cv2.circle(img, (int(x), int(y)), 14, COL[n], max(1, int(conf * 6)))
        # tracked tips + axis
        for n, (p, coast, b) in tracked.items():
            pt = (int(p[0]), int(p[1]))
            if b is not None:
                cv2.line(img, pt, (int(b[0]), int(b[1])), COL[n], 4)
            if coast:
                cv2.circle(img, pt, 11, COL[n], 3)
            else:
                cv2.circle(img, pt, 9, COL[n], -1)
            cv2.putText(img, n + (" (coast)" if coast else ""), (pt[0] + 16, pt[1] - 12), 0, 1.1, COL[n], 3)
        # needle
        nd = rec.get("r", {}).get("needle")
        if nd:
            pts = [(int(nd[i]), int(nd[i + 1])) for i in (0, 2, 4) if nd[i] is not None]
            for q in pts:
                cv2.circle(img, q, 6, COL["needle"], -1)
            if len(pts) >= 2:
                cv2.polylines(img, [np.array(pts)], False, COL["needle"], 3)
        # hand labels nearby (within 0.5 s)
        near = [fr for lf, fr in labs.items() if abs(lf - f) <= fps * 0.5]
        for fr in near:
            sx = img.shape[1] / fr.get("w", img.shape[1])
            for n, pts in fr["tools"].items():
                for k, p in enumerate(pts or []):
                    if p and p[2]:
                        q = (int(p[0] * sx), int(p[1] * sx))
                        cv2.drawMarker(img, q, (255, 255, 255), cv2.MARKER_CROSS, 26, 3)
                        if k == 0:
                            cv2.putText(img, "label " + n, (q[0] + 12, q[1] + 30), 0, 0.9, (255, 255, 255), 2)
        t = f / fps
        cv2.rectangle(img, (0, 0), (760, 50), (0, 0, 0), -1)
        cv2.putText(img, f"{d['clip']}  t={t:6.1f}s   red=driver  blue=forceps  green=needle  white=label",
                    (10, 35), 0, 0.9, (255, 255, 255), 2)
        img = cv2.resize(img, None, fx=a.scale, fy=a.scale, interpolation=cv2.INTER_AREA)
        if out is None:
            out = cv2.VideoWriter(a.out, cv2.VideoWriter_fourcc(*"mp4v"), fps / step, (img.shape[1], img.shape[0]))
        out.write(img)
    if out:
        out.release()
    print("wrote", a.out)


def clean(a):
    """Draw exactly what hota_kp's replay outputs: tip-joint-back per tool and the needle's point-middle-tail."""
    from hota_kp import replay
    d = json.load(open(a.dets))
    fps, step = d["fps"], d["step"]
    preds = replay(d, tracked=True, nh_thresh=a.nh_thresh)
    cap = cv2.VideoCapture(a.video)
    f0, f1 = int(a.start * fps), int((a.start + a.dur) * fps)
    out, pos = None, 0
    for rec, pr in zip(d["frames"], preds):
        f = rec["f"]
        if f < f0:
            continue
        if f > f1:
            break
        if f != pos:
            if f - pos < 30:
                for _ in range(f - pos):
                    cap.grab()
            else:
                cap.set(cv2.CAP_PROP_POS_FRAMES, f)
        ok, img = cap.read(); pos = f + 1
        if not ok:
            break
        lw = max(2, img.shape[1] // 400)
        for n in ("driver", "forceps", "needle"):
            if n not in pr:
                continue
            kp = np.asarray(pr[n][1], float)
            pts = [(int(x), int(y)) for x, y in kp if np.isfinite(x) and (x or y)]
            if len(pts) >= 2:
                cv2.polylines(img, [np.array(pts)], False, COL[n], lw + 1, cv2.LINE_AA)
            for k, q in enumerate(pts):
                cv2.circle(img, q, lw * (4 if k == 0 else 3), COL[n], -1, cv2.LINE_AA)
                cv2.circle(img, q, lw * (4 if k == 0 else 3), (255, 255, 255), 1, cv2.LINE_AA)
            if pts:
                cv2.putText(img, n, (pts[0][0] + 14, pts[0][1] - 10), 0, 0.5 * lw, COL[n], lw, cv2.LINE_AA)
        t = f / fps
        cv2.rectangle(img, (0, 0), (img.shape[1], 18 * lw), (0, 0, 0), -1)
        cv2.putText(img, f"t={t:6.1f}s  red=driver blue=forceps green=needle  (big dot = tip)",
                    (8, 13 * lw), 0, 0.4 * lw, (255, 255, 255), max(1, lw // 2), cv2.LINE_AA)
        img = cv2.resize(img, None, fx=a.scale, fy=a.scale, interpolation=cv2.INTER_AREA)
        if out is None:
            out = cv2.VideoWriter(a.out, cv2.VideoWriter_fourcc(*"mp4v"), fps / step, (img.shape[1], img.shape[0]))
        out.write(img)
    if out:
        out.release()
    print("wrote", a.out)


if __name__ == "__main__":
    main()
