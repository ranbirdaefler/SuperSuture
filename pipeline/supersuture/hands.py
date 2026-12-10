"""Hand landmarks with MediaPipe (21 points per hand)."""
from __future__ import annotations

import os
import urllib.request

import cv2
import numpy as np

MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
             "hand_landmarker/float16/1/hand_landmarker.task")


def ensure_model(path: str) -> str | None:
    if os.path.exists(path) and os.path.getsize(path) > 1_000_000:
        return path
    os.makedirs(os.path.dirname(path), exist_ok=True)
    try:
        print(f"[hands] downloading MediaPipe hand model -> {path}")
        urllib.request.urlretrieve(MODEL_URL, path)
        if os.path.getsize(path) > 1_000_000:
            return path
    except Exception as e:  # noqa: BLE001
        print(f"[hands] could not download model ({e}); continuing without hands")
    return None


class HandTracker:
    def __init__(self, model_path: str, work_width: int = 960):
        import mediapipe as mp
        from mediapipe.tasks import python as mpt
        from mediapipe.tasks.python import vision

        self.mp = mp
        opts = vision.HandLandmarkerOptions(
            base_options=mpt.BaseOptions(model_asset_path=model_path),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=2,
            min_hand_detection_confidence=0.4,
            min_hand_presence_confidence=0.4,
            min_tracking_confidence=0.4,
        )
        self.lm = vision.HandLandmarker.create_from_options(opts)
        self.work_width = work_width
        self.last_ms = -1

    def detect(self, frame_bgr: np.ndarray, t_ms: float) -> list[dict]:
        h, w = frame_bgr.shape[:2]
        s = self.work_width / w
        small = cv2.resize(frame_bgr, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else frame_bgr
        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        img = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        t = int(max(t_ms, self.last_ms + 1))
        self.last_ms = t
        res = self.lm.detect_for_video(img, t)
        out = []
        for lms, hd in zip(res.hand_landmarks, res.handedness):
            arr = np.array([[l.x * w, l.y * h, l.z * w] for l in lms], dtype=np.float64)
            out.append(dict(side=hd[0].category_name, score=float(hd[0].score), px=arr))
        return out
