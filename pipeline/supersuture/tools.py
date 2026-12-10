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


class ModelToolTracker:
    """Learned instrument tracker (YOLO-pose weights from train_tools.py).

    Classes: driver -> id "R", forceps -> id "L", needle (kept separately in
    self.needle). Keypoints are tip/joint/back (needle: point/middle/tail).
    Per tool it keeps the most confident detection, rejects one-frame jumps
    of more than `jump_mm`, and smooths the tip lightly.
    """

    IDS = {"driver": "R", "forceps": "L"}

    def __init__(self, weights: str, pad, conf: float = 0.35, imgsz: int | None = None, jump_mm: float = 35.0):
        from ultralytics import YOLO  # optional dependency
        self.model = YOLO(weights)
        self.names = self.model.names
        # predict at the resolution the model was trained at (thin tips vanish if smaller)
        imgsz = imgsz or int(self.model.overrides.get("imgsz") or 960)
        self.pad, self.conf, self.imgsz, self.jump = pad, conf, imgsz, jump_mm
        self.prev: dict[str, np.ndarray] = {}
        self.pending: dict[str, np.ndarray] = {}
        self.needle: dict | None = None
        import os
        tw = os.path.join(os.path.dirname(weights), "tips.pt")
        self.refiner = None
        if os.path.exists(tw):
            from .tip_refiner import TipRefiner
            self.refiner = TipRefiner(tw)
            print(f"[tools] tip refiner {tw}")

    def _mm(self, xy):
        return apply_h(self.pad.H, np.asarray(xy, float))[0]

    def detect(self, frame_bgr: np.ndarray, hand_px=None) -> list[dict]:
        r = self.model.predict(frame_bgr, imgsz=self.imgsz, conf=self.conf, verbose=False)[0]
        best: dict[str, tuple] = {}
        if r.boxes is not None and len(r.boxes):
            cls = r.boxes.cls.cpu().numpy().astype(int)
            cf = r.boxes.conf.cpu().numpy()
            kxy = r.keypoints.xy.cpu().numpy()
            kc = r.keypoints.conf.cpu().numpy() if r.keypoints.conf is not None else np.ones(kxy.shape[:2])
            for i, c in enumerate(cls):
                n = self.names[int(c)]
                if n not in best or cf[i] > best[n][0]:
                    best[n] = (float(cf[i]), kxy[i], kc[i])
        if self.refiner is not None:
            coarse = {n: best[n][1][0] for n in self.IDS if n in best and best[n][2][0] >= 0.3}
            for n, pts in self.refiner.refine(frame_bgr, coarse).items():
                xy = np.array([p[:2] if p else [0, 0] for p in pts], float)
                kc = np.array([1.0 if p else 0.0 for p in pts])
                best[n] = (best.get(n, (1.0,))[0], xy, kc)
        out = []
        for name, k in self.IDS.items():
            if name not in best or best[name][2][0] < 0.3:
                self.prev.pop(k, None); continue
            conf, xy, kc = best[name]
            tip = self._mm(xy[0])
            back_i = 2 if kc[2] >= 0.3 else 1
            base = self._mm(xy[back_i])
            if k in self.prev and np.linalg.norm(tip - self.prev[k]) > self.jump:
                # big jump: accept only if the next frame agrees
                if k in self.pending and np.linalg.norm(tip - self.pending[k]) < self.jump / 2:
                    self.pending.pop(k)
                else:
                    self.pending[k] = tip
                    tip = self.prev[k]
            elif k in self.prev:
                tip = 0.6 * tip + 0.4 * self.prev[k]
            self.prev[k] = tip
            out.append(dict(id=k, tip=tip.round(2).tolist(), base=base.round(2).tolist(), conf=round(conf, 2)))
        self.needle = None
        if "needle" in best:
            conf, xy, kc = best["needle"]
            self.needle = dict(conf=round(conf, 2), pts=[self._mm(p).round(2).tolist() if c >= 0.3 else None
                                                          for p, c in zip(xy, kc)])
        return out


def make_tool_tracker(bg_bgr, pad, weights: str | None):
    """Use the learned model when weights exist and ultralytics is installed, else the colour rule."""
    import os
    if weights and os.path.exists(weights):
        try:
            t = ModelToolTracker(weights, pad)
            print(f"[tools] learned model {weights}")
            return t
        except Exception as e:  # noqa: BLE001
            print(f"[tools] model unavailable ({e}); using colour rule")
    return ToolTracker(bg_bgr, pad)
