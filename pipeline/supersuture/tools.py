"""Instrument tracking, v0 heuristic.

Finds elongated, low-saturation (steel-ish) foreground blobs and takes the end
nearest the pad centre as the tip. It's deliberately simple so the viewer has
something to render; the planned replacement is a small YOLO-pose model
trained on SAM 2 auto-labels (see README).
"""
from __future__ import annotations

import cv2
import numpy as np

from .geometry import apply_h, ellipse


class ToolTracker:
    def __init__(self, bg_bgr: np.ndarray, pad, work_width: int = 640):
        self.scale = work_width / bg_bgr.shape[1]
        self.bg = cv2.resize(bg_bgr, None, fx=self.scale, fy=self.scale, interpolation=cv2.INTER_AREA)
        self.bg_lab = cv2.cvtColor(self.bg, cv2.COLOR_BGR2LAB)
        self.pad = pad
        c = pad.corners_px.mean(0) * self.scale
        self.center = c
        self.prev: dict[str, np.ndarray] = {}
        self.min_len = 0.12 * min(self.bg.shape[:2])

    def detect(self, frame_bgr: np.ndarray, hand_px: list[np.ndarray] | None = None) -> list[dict]:
        f = cv2.resize(frame_bgr, (self.bg.shape[1], self.bg.shape[0]), interpolation=cv2.INTER_AREA)
        d = cv2.cvtColor(f, cv2.COLOR_BGR2LAB).astype(np.float32) - self.bg_lab.astype(np.float32)
        diff = np.sqrt((d ** 2).sum(axis=2))
        hsv = cv2.cvtColor(f, cv2.COLOR_BGR2HSV)
        steel = (hsv[..., 1] < 45) & (hsv[..., 2] > 60)
        m = ((diff > max(14.0, float(np.median(diff)) + 8)) & steel).astype(np.uint8)
        if hand_px:
            for pts in hand_px:
                hull = cv2.convexHull((pts * self.scale).astype(np.int32))
                cv2.fillConvexPoly(m, hull, 0)
                cv2.polylines(m, [hull], True, 0, thickness=9)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, ellipse(3))
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, ellipse(7))
        n, cc, stats, _ = cv2.connectedComponentsWithStats(m)
        cands = []
        for i in range(1, n):
            if stats[i, cv2.CC_STAT_AREA] < 60:
                continue
            ys, xs = np.nonzero(cc == i)
            pts = np.stack([xs, ys], 1).astype(np.float32)
            (cx, cy), (rw, rh), ang = cv2.minAreaRect(pts)
            L, wd = max(rw, rh), max(min(rw, rh), 1.0)
            if L < self.min_len or L / wd < 3.0:
                continue
            X = pts - pts.mean(0)
            _, _, vt = np.linalg.svd(X, full_matrices=False)
            u = vt[0]
            t = X @ u
            e1 = pts.mean(0) + t.min() * u
            e2 = pts.mean(0) + t.max() * u
            tip, base = (e1, e2) if np.linalg.norm(e1 - self.center) < np.linalg.norm(e2 - self.center) else (e2, e1)
            cands.append(dict(tip=tip / self.scale, base=base / self.scale, length=L))
        cands.sort(key=lambda c: -c["length"])
        cands = cands[:2]
        return self._assign(cands)

    def _assign(self, cands: list[dict]) -> list[dict]:
        out = []
        tips_mm = [apply_h(self.pad.H, c["tip"])[0] for c in cands]
        bases_mm = [apply_h(self.pad.H, c["base"])[0] for c in cands]
        ids = []
        free = ["R", "L"]
        # keep identities by proximity to last positions
        for tm in tips_mm:
            best, bd = None, 40.0
            for k, p in self.prev.items():
                if k in ids:
                    continue
                dd = np.linalg.norm(tm - p)
                if dd < bd:
                    best, bd = k, dd
            ids.append(best)
        unassigned = [i for i, k in enumerate(ids) if k is None]
        if unassigned:
            # by x-order: rightmost tool -> "R" (needle driver for a right-hander)
            order = sorted(unassigned, key=lambda i: -tips_mm[i][0])
            avail = [k for k in free if k not in ids]
            for i, k in zip(order, avail):
                ids[i] = k
        for i, k in enumerate(ids):
            if k is None:
                continue
            tip, base = tips_mm[i], bases_mm[i]
            if k in self.prev:  # light smoothing
                tip = 0.5 * tip + 0.5 * self.prev[k]
            self.prev[k] = tip
            out.append(dict(id=k, tip=tip.round(2).tolist(), base=base.round(2).tolist()))
        for k in list(self.prev):
            if k not in ids:
                del self.prev[k]
        return out
