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

    On top of the raw detections it applies a shape-and-time filter:
      * shape: tip, joint and back of a rigid tool lie roughly on one line, and
        the tip-to-back length stays close to the tool's running median (in pad
        mm), so a tip that jumps onto the wrong steel is rejected;
      * needle: its visible span may shrink (in the pad, edge-on) but never
        exceed the needle's full size (running 90th percentile, max 45 mm);
      * time: each tip runs through a Kalman filter (supersuture/kalman.py,
        parameters fitted by fit_tracker.py, tracker.json next to the weights
        overrides them). It picks, among the top candidates, the one that fits
        its prediction; with none in the gate it coasts (flagged "coast": true)
        for a few frames, and a confident detection that keeps appearing
        elsewhere restarts it there.
    """

    IDS = {"driver": "R", "forceps": "L"}

    def __init__(self, weights: str, pad, conf: float = 0.35, imgsz: int | None = None, jump_mm: float = 35.0,
                 coast: int = 4, len_tol: float = 0.4, min_angle: float = 135.0):
        from ultralytics import YOLO  # optional dependency
        self.model = YOLO(weights)
        self.names = self.model.names
        # predict at the resolution the model was trained at (thin tips vanish if smaller)
        imgsz = imgsz or int(self.model.overrides.get("imgsz") or 960)
        self.pad, self.conf, self.imgsz, self.jump = pad, conf, imgsz, jump_mm
        self.coast, self.len_tol, self.min_angle = coast, len_tol, min_angle
        self.state: dict[str, dict] = {}       # id -> tip, base (pad mm), conf
        import json, os as _os
        from .kalman import DEFAULT_PARAMS, KalmanTip
        params = DEFAULT_PARAMS
        pj = _os.path.join(_os.path.dirname(weights), "tracker.json")
        if _os.path.exists(pj):
            params = {**params, **json.load(open(pj)).get("params", {})}
        self.kf = {n: KalmanTip(**params[n]) for n in self.IDS}
        self.pending: dict[str, np.ndarray] = {}
        self.lengths: dict[str, list] = {}     # id -> recent tip-back lengths (mm)
        self.radii: list[float] = []           # recent visible needle spans (mm)
        self.max_needle_mm = 45.0
        # needle-in-the-driver prior: the needle's points in the driver's own frame
        # (origin at the driver tip, x axis from the back towards the tip) while it is held
        self.grip: np.ndarray | None = None      # (3, 2) local coords, NaN for unknown points
        self.grip_conf = 0.0
        self.free_needle: tuple | None = None    # (pts, frames since seen) for a needle lying still
        self.grasp_mm, self.free_hold = 8.0, 30   # needle counts as held within 8 mm of the tip; a loose one is kept 3 s
        self.needle: dict | None = None
        import os
        tw = os.path.join(os.path.dirname(weights), "tips.pt")
        self.nseg, self.last_needle_px = None, None
        sw = os.path.join(os.path.dirname(weights), "needle_seg.pt")
        self.nhm, self.prev_frame = None, None
        hw = os.path.join(os.path.dirname(weights), "needle_hm.pt")
        if os.path.exists(hw):
            from .needle_hm import NeedleHM
            self.nhm = NeedleHM(hw)
            print(f"[tools] needle close-up model {hw}")
        elif os.path.exists(sw):
            from .needle_seg import NeedleSeg
            self.nseg = NeedleSeg(sw)
            print(f"[tools] needle segmenter {sw}")
        self.refiner = None
        if os.path.exists(tw):
            from .tip_refiner import TipRefiner
            self.refiner = TipRefiner(tw)
            print(f"[tools] tip refiner {tw}")

    def _mm(self, xy):
        return apply_h(self.pad.H, np.asarray(xy, float))[0]

    # ---- shape checks -------------------------------------------------
    def _tool_shape_ok(self, k: str, pts_mm: list, record: bool = True) -> bool:
        tip, joint, back = pts_mm
        if tip is None:
            return False
        if joint is not None and back is not None:
            a, b = tip - joint, back - joint
            na, nb = np.linalg.norm(a), np.linalg.norm(b)
            if na > 1e-6 and nb > 1e-6:
                ang = np.degrees(np.arccos(np.clip(a @ b / (na * nb), -1, 1)))
                if ang < self.min_angle:
                    return False
        if back is not None:
            L = float(np.linalg.norm(tip - back))
            hist = self.lengths.setdefault(k, [])
            if len(hist) >= 8:
                med = float(np.median(hist))
                if abs(L - med) > self.len_tol * med:
                    return False
            if record:
                hist.append(L)
                del hist[:-60]
        return True

    def _needle_ok(self, pts_mm: list) -> bool:
        """The needle is one rigid arc: its visible extent can shrink (part of it
        is in the pad, or it is seen edge-on and looks straight) but never grow
        past its full size. Reject detections longer than that."""
        seen = [p for p in pts_mm if p is not None]
        if len(seen) < 2:
            return False
        span = max(float(np.linalg.norm(p - q)) for i, p in enumerate(seen) for q in seen[i + 1:])
        if span > self.max_needle_mm:
            return False
        if len(self.radii) >= 8 and span > 1.6 * float(np.percentile(self.radii, 90)):
            return False
        self.radii.append(span)
        del self.radii[:-60]
        return True

    # ---- main -----------------------------------------------------------
    def detect(self, frame_bgr: np.ndarray, hand_px=None) -> list[dict]:
        r = self.model.predict(frame_bgr, imgsz=self.imgsz, conf=min(self.conf, 0.25), verbose=False)[0]
        best: dict[str, tuple] = {}
        cands: dict[str, list] = {n: [] for n in self.IDS}
        if r.boxes is not None and len(r.boxes):
            cls = r.boxes.cls.cpu().numpy().astype(int)
            cf = r.boxes.conf.cpu().numpy()
            kxy = r.keypoints.xy.cpu().numpy()
            kc = r.keypoints.conf.cpu().numpy() if r.keypoints.conf is not None else np.ones(kxy.shape[:2])
            for i in np.argsort(-cf):
                n = self.names[int(cls[i])]
                if n not in best:
                    best[n] = (float(cf[i]), kxy[i], kc[i])
                if n in cands and kc[i][0] >= 0.3 and len(cands[n]) < 5:
                    cands[n].append([float(cf[i]), kxy[i].copy(), kc[i].copy()])
        if self.refiner is not None:
            coarse = {n: cands[n][0][1][0] for n in self.IDS if cands[n]}
            for n, pts in self.refiner.refine(frame_bgr, coarse).items():
                if n in cands and cands[n]:
                    for j, p in enumerate(pts):
                        if p:
                            cands[n][0][1][j] = p[:2]
                if n == "needle":
                    best[n] = (best.get(n, (1.0,))[0], np.array([p[:2] if p else [0, 0] for p in pts], float),
                               np.array([1.0 if p else 0.0 for p in pts]))
        # re-detection: the detector missed a tool the tracker is still following (fast move,
        # blur, partly covered) -> look again with the close-up model where the tip should be
        if self.refiner is not None and getattr(self, "redetect", True):
            for name in self.IDS:
                kf = self.kf[name]
                if cands[name] or kf.x is None:
                    continue
                pred = (kf.F @ kf.x)[:2]
                same = [d for d in self.refiner._run(frame_bgr, pred) if d[0] == name and d[3][0] >= 0.3]
                if same:
                    dn = max(same, key=lambda d: d[1])
                    cands[name].append([0.8 * dn[1], dn[2], dn[3]])
        out = []
        for name, k in self.IDS.items():
            # shape check on each candidate, then the Kalman filter picks the one that fits its track
            ok = []
            for c in cands[name]:
                pts = [self._mm(p) if q >= 0.3 else None for p, q in zip(c[1], c[2])]
                if self._tool_shape_ok(k, pts, record=False):
                    ok.append((c[0], float(c[1][0][0]), float(c[1][0][1]), pts))
            kf = self.kf[name]
            tip_px, coast = kf.step(ok)
            if tip_px is None:
                self.state.pop(k, None); continue
            tip = self._mm(tip_px)
            st = self.state.get(k)
            if kf.last is not None:
                conf, pts = kf.last[0], kf.last[3]
                self._tool_shape_ok(k, pts, record=True)
                base = pts[2] if pts[2] is not None else (pts[1] if pts[1] is not None else None)
                if base is None:
                    base = st["base"] if st else tip
                elif st is not None and np.linalg.norm(tip - st["tip"]) < 20:
                    base = 0.6 * base + 0.4 * st["base"]   # no smoothing across a restart
            else:
                conf = (st["conf"] if st else 0.3) * 0.7
                base = st["base"] + (tip - st["tip"]) if st else tip
            st = dict(tip=tip, base=base, conf=conf)
            self.state[k] = st
            rec = dict(id=k, tip=tip.round(2).tolist(), base=np.asarray(base).round(2).tolist(), conf=round(conf, 2))
            if coast:
                rec["coast"] = True
            out.append(rec)
        # stage 3: needle segmentation + arc fit around the tool tips (and where the needle was)
        if "needle" not in best and self.nhm is not None:
            centres = [tuple(self.kf[n].x[:2]) for n in self.IDS if self.kf[n].x is not None]
            if self.last_needle_px is not None:
                centres.append(tuple(np.nanmean(self.last_needle_px, 0)))
            res = self.nhm.find(frame_bgr, self.prev_frame, centres) if centres else None
            if res is not None and res[0] >= 0.5:
                best["needle"] = (res[0], np.array([p[:2] for p in res[1]], float), np.array([p[2] for p in res[1]]))
        self.prev_frame = frame_bgr
        if "needle" not in best and self.nseg is not None:
            centres = [tuple(self.kf[n].x[:2]) for n in self.IDS if self.kf[n].x is not None]
            if self.last_needle_px is not None:
                centres.append(tuple(np.nanmean(self.last_needle_px, 0)))
            if centres:
                res = self.nseg.find(frame_bgr, centres, prev=self.last_needle_px)
                if res is not None and res[0] >= 0.3:
                    best["needle"] = (res[0], np.array(res[1], float), np.ones(3))
        if "needle" in best:
            self.last_needle_px = np.array(best["needle"][1], float)
        self.needle = self._needle_update(best)
        return out

    # ---- needle: detection, or inferred from the driver's grip -----------------
    def _driver_frame(self):
        st = self.state.get(self.IDS["driver"])
        if st is None:
            return None
        ax = st["tip"] - st["base"]
        L = float(np.linalg.norm(ax))
        if L < 1e-3:
            return None
        ux = ax / L
        return st["tip"], np.array([ux, [-ux[1], ux[0]]])   # origin, rows = local x / y axes

    def _needle_update(self, best) -> dict | None:
        fr = self._driver_frame()
        if "needle" in best:
            conf, xy, kc = best["needle"]
            pts = [self._mm(p) if c >= 0.3 else None for p, c in zip(xy, kc)]
            if self._needle_ok(pts):
                seen = [p for p in pts if p is not None]
                held = fr is not None and min(float(np.linalg.norm(p - fr[0])) for p in seen) < self.grasp_mm
                if held:
                    o, R = fr
                    loc = np.array([R @ (p - o) if p is not None else [np.nan, np.nan] for p in pts])
                    if self.grip is not None:
                        # keep points the new detection doesn't see; light smoothing of the grip
                        same = ~np.isnan(loc[:, 0]) & ~np.isnan(self.grip[:, 0])
                        loc[same] = 0.6 * loc[same] + 0.4 * self.grip[same]
                        miss = np.isnan(loc[:, 0]) & ~np.isnan(self.grip[:, 0])
                        loc[miss] = self.grip[miss]
                    self.grip, self.grip_conf, self.free_needle = loc, conf, None
                else:
                    self.grip, self.free_needle = None, (pts, 0)
                return dict(conf=round(conf, 2), held=bool(held),
                            pts=[p.round(2).tolist() if p is not None else None for p in pts])
        # not detected this frame
        if self.grip is not None and fr is not None:
            o, R = fr
            pts = [None if np.isnan(q[0]) else (o + R.T @ q) for q in self.grip]
            self.grip_conf *= 0.98
            return dict(conf=round(self.grip_conf, 2), held=True, inferred=True,
                        pts=[p.round(2).tolist() if p is not None else None for p in pts])
        if self.grip is not None and fr is None:
            self.grip = None   # driver lost too: nothing to hang the needle on
        if self.free_needle is not None:
            pts, age = self.free_needle
            if age < self.free_hold:
                self.free_needle = (pts, age + 1)
                return dict(conf=0.0, held=False, inferred=True,
                            pts=[p.round(2).tolist() if p is not None else None for p in pts])
            self.free_needle = None
        return None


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
