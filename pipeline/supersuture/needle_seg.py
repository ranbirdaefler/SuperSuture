"""Stage 3 for the needle: segment it as a thin curve in close-up crops, then fit an arc.

Weights: pipeline/models/needle_seg.pt (YOLO-seg, one class), trained by
pipeline/needle_seg.py. Crops are taken around the driver tip, the forceps tip
and the last known needle position, at full resolution.

The fitted arc gives two ends and a middle. A mask can't tell the sharp point
from the tail, so ends are ordered to match the previous needle (or a
stage-2 keypoint guess) when there is one.
"""
from __future__ import annotations

import numpy as np


def fit_arc(xy: np.ndarray):
    """Least-squares circle through mask pixels (N,2). Returns (end_a, middle, end_b) or None."""
    if len(xy) < 8:
        return None
    c = xy.mean(0)
    # principal direction, used if the needle looks straight (edge-on)
    u, s, vt = np.linalg.svd(xy - c, full_matrices=False)
    d = vt[0]
    proj = (xy - c) @ d
    if s[1] < 0.08 * s[0]:
        a, b = c + d * proj.min(), c + d * proj.max()
        return a, (a + b) / 2, b
    A = np.c_[2 * xy, np.ones(len(xy))]
    rhs = (xy ** 2).sum(1)
    sol, *_ = np.linalg.lstsq(A, rhs, rcond=None)
    cx, cy = sol[0], sol[1]
    r = float(np.sqrt(max(sol[2] + cx ** 2 + cy ** 2, 1e-6)))
    if r > 20 * (proj.max() - proj.min() + 1):   # nearly straight
        a, b = c + d * proj.min(), c + d * proj.max()
        return a, (a + b) / 2, b
    ang = np.arctan2(xy[:, 1] - cy, xy[:, 0] - cx)
    # unwrap around the mean direction so the arc doesn't straddle -pi/pi
    m = np.arctan2(np.sin(ang).mean(), np.cos(ang).mean())
    rel = (ang - m + np.pi) % (2 * np.pi) - np.pi
    lo, hi = np.percentile(rel, 2), np.percentile(rel, 98)
    pt = lambda t: np.array([cx + r * np.cos(m + t), cy + r * np.sin(m + t)])
    return pt(lo), pt((lo + hi) / 2), pt(hi)


class NeedleSeg:
    def __init__(self, weights: str, crop: int = 448, conf: float = 0.25):
        from ultralytics import YOLO
        self.model = YOLO(weights)
        self.crop, self.conf = crop, conf
        self.imgsz = int(self.model.overrides.get("imgsz") or 640)

    def find(self, frame, centres, prev=None):
        """centres: list of (x, y) crop centres in frame pixels. prev: previous needle pts (3,2) or None.
        Returns (conf, [point, middle, tail] as (x, y)) or None."""
        H, W = frame.shape[:2]; S = self.crop
        best = None
        for cx, cy in centres:
            x0 = int(np.clip(cx - S / 2, 0, max(0, W - S))); y0 = int(np.clip(cy - S / 2, 0, max(0, H - S)))
            r = self.model.predict(frame[y0:y0 + S, x0:x0 + S], imgsz=self.imgsz, conf=self.conf, verbose=False,
                                   retina_masks=True)[0]
            if r.masks is None or not len(r.masks):
                continue
            i = int(np.argmax(r.boxes.conf.cpu().numpy()))
            cf = float(r.boxes.conf[i])
            if best is not None and cf <= best[0]:
                continue
            m = r.masks.data[i].cpu().numpy() > 0.5
            ys, xs = np.nonzero(m)
            if len(xs) < 8:
                continue
            sx, sy = S / m.shape[1], S / m.shape[0]
            xy = np.c_[xs * sx + x0, ys * sy + y0].astype(float)
            arc = fit_arc(xy)
            if arc is None:
                continue
            best = (cf, list(arc))
        if best is None:
            return None
        cf, (a, mid, b) = best
        if prev is not None and prev[0] is not None and prev[2] is not None:
            # keep the point/tail order consistent with the last needle
            if np.linalg.norm(a - prev[2]) + np.linalg.norm(b - prev[0]) < np.linalg.norm(a - prev[0]) + np.linalg.norm(b - prev[2]):
                a, b = b, a
        return cf, [a, mid, b]
