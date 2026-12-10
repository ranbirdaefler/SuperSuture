"""Stage two: re-read keypoints on a full-resolution crop around each coarse tip.

Weights from train_tools.py on make_tip_crops.py output, saved as
pipeline/models/tips.pt. The tracker and prefill_labels.py use it when present.
"""
from __future__ import annotations

import numpy as np


class TipRefiner:
    def __init__(self, weights: str, crop: int = 448, conf: float = 0.2, kp_conf: float = 0.3):
        from ultralytics import YOLO
        self.model = YOLO(weights)
        self.crop, self.conf, self.kp_conf = crop, conf, kp_conf
        self.imgsz = int(self.model.overrides.get("imgsz") or 640)

    def _run(self, frame, centre):
        H, W = frame.shape[:2]; S = self.crop
        x0 = int(np.clip(centre[0] - S / 2, 0, max(0, W - S))); y0 = int(np.clip(centre[1] - S / 2, 0, max(0, H - S)))
        r = self.model.predict(frame[y0:y0 + S, x0:x0 + S], imgsz=self.imgsz, conf=self.conf, verbose=False)[0]
        dets = []
        if r.boxes is not None:
            for i, c in enumerate(r.boxes.cls.cpu().numpy().astype(int)):
                xy = r.keypoints.xy[i].cpu().numpy() + [x0, y0]
                kc = r.keypoints.conf[i].cpu().numpy()
                dets.append((self.model.names[int(c)], float(r.boxes.conf[i]), xy, kc))
        return dets

    def refine(self, frame: np.ndarray, coarse: dict) -> dict:
        """coarse: name -> tip (x, y) in frame pixels for 'driver' / 'forceps'.
        Returns name -> [[x, y, 1] | None] * 3 for each tool found near its tip, plus 'needle'."""
        out, needle = {}, None
        for name, tip in coarse.items():
            dets = self._run(frame, tip)
            same = [d for d in dets if d[0] == name and d[3][0] >= self.kp_conf]
            if same:
                # the instance whose tip is closest to the coarse tip
                d = min(same, key=lambda d: np.linalg.norm(d[2][0] - np.asarray(tip)))
                if np.linalg.norm(d[2][0] - np.asarray(tip)) < 0.4 * self.crop:
                    out[name] = [[round(float(x), 1), round(float(y), 1), 1] if c >= self.kp_conf else None for (x, y), c in zip(d[2], d[3])]
            nd = [d for d in dets if d[0] == "needle"]
            if nd:
                d = max(nd, key=lambda d: d[1])
                if needle is None or d[1] > needle[0]:
                    needle = (d[1], [[round(float(x), 1), round(float(y), 1), 1] if c >= self.kp_conf else None for (x, y), c in zip(d[2], d[3])])
        self.needle_conf = needle[0] if needle else 0.0
        if needle and any(needle[1]):
            out["needle"] = needle[1]
        return out
