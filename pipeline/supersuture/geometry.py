"""Geometry helpers: pad coordinate frame, homographies, polyline projection.

Pad coordinates are millimetres with the origin at the pad's top-left corner
(as seen by the camera), x to the right, y down. Everything the viewer draws
lives in this frame.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


def order_corners(pts) -> np.ndarray:
    """Return 4 points ordered top-left, top-right, bottom-right, bottom-left."""
    pts = np.asarray(pts, dtype=np.float64).reshape(4, 2)
    s = pts.sum(1)
    d = pts[:, 1] - pts[:, 0]
    tl = pts[np.argmin(s)]
    br = pts[np.argmax(s)]
    tr = pts[np.argmin(d)]
    bl = pts[np.argmax(d)]
    out = np.array([tl, tr, br, bl])
    if len({tuple(p) for p in out.round(3)}) < 4:  # degenerate ordering, fall back to angle sort
        c = pts.mean(0)
        ang = np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0])
        out = pts[np.argsort(ang)]
        start = np.argmin(out.sum(1))
        out = np.roll(out, -start, axis=0)
    return out


@dataclass
class PadFrame:
    corners_px: np.ndarray      # (4,2) tl,tr,br,bl in original video pixels
    width_mm: float
    height_mm: float
    px_per_mm: float            # resolution of the rectified raster
    H: np.ndarray               # video px -> pad mm
    Hinv: np.ndarray            # pad mm -> video px
    mm_assumed: bool = True
    fills_frame: bool = False

    @property
    def H_rect(self) -> np.ndarray:
        """video px -> rectified raster px."""
        S = np.diag([self.px_per_mm, self.px_per_mm, 1.0])
        return S @ self.H

    @property
    def rect_size(self) -> tuple[int, int]:
        return int(round(self.width_mm * self.px_per_mm)), int(round(self.height_mm * self.px_per_mm))

    def warp(self, frame: np.ndarray) -> np.ndarray:
        return cv2.warpPerspective(frame, self.H_rect, self.rect_size, flags=cv2.INTER_LINEAR,
                                   borderMode=cv2.BORDER_REPLICATE)

    def mm_per_px_video(self) -> float:
        c = self.corners_px
        wpx = (np.linalg.norm(c[1] - c[0]) + np.linalg.norm(c[2] - c[3])) / 2
        return self.width_mm / max(wpx, 1e-6)

    def to_json(self) -> dict:
        return {
            "corners_px": self.corners_px.round(2).tolist(),
            "width_mm": round(self.width_mm, 2),
            "height_mm": round(self.height_mm, 2),
            "H_px_to_mm": self.H.tolist(),
            "H_mm_to_px": self.Hinv.tolist(),
            "mm_assumed": self.mm_assumed,
            "fills_frame": self.fills_frame,
        }


def make_pad_frame(corners_px, long_side_mm: float = 150.0, px_per_mm: float = 4.0,
                   mm_assumed: bool = True, fills_frame: bool = False,
                   short_side_mm: float | None = None) -> PadFrame:
    """short_side_mm: give it when the pad's real size is known; otherwise the
    short side is estimated from the pad's apparent aspect ratio (slightly off
    when the camera is not straight above the pad)."""
    c = order_corners(corners_px)
    wpx = (np.linalg.norm(c[1] - c[0]) + np.linalg.norm(c[2] - c[3])) / 2
    hpx = (np.linalg.norm(c[3] - c[0]) + np.linalg.norm(c[2] - c[1])) / 2
    if wpx >= hpx:
        W, Hh = long_side_mm, (short_side_mm or long_side_mm * hpx / wpx)
    else:
        W, Hh = (short_side_mm or long_side_mm * wpx / hpx), long_side_mm
    dst = np.array([[0, 0], [W, 0], [W, Hh], [0, Hh]], dtype=np.float64)
    H = cv2.getPerspectiveTransform(c.astype(np.float32), dst.astype(np.float32)).astype(np.float64)
    return PadFrame(c, float(W), float(Hh), px_per_mm, H, np.linalg.inv(H), mm_assumed, fills_frame)


def apply_h(H: np.ndarray, pts) -> np.ndarray:
    pts = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    hom = np.concatenate([pts, np.ones((len(pts), 1))], 1) @ H.T
    return hom[:, :2] / hom[:, 2:3]


def polyline_length(poly: np.ndarray) -> float:
    return float(np.linalg.norm(np.diff(poly, axis=0), axis=1).sum())


def project_to_polyline(P: np.ndarray, poly: np.ndarray):
    """Project points onto a polyline.

    Returns (s, d, tangent): arc length of the projection, signed perpendicular
    distance (positive to the left of the walking direction in image coords),
    and the unit tangent at the projection.
    """
    P = np.asarray(P, dtype=np.float64).reshape(-1, 2)
    poly = np.asarray(poly, dtype=np.float64)
    A, B = poly[:-1], poly[1:]
    AB = B - A
    L2 = (AB ** 2).sum(1) + 1e-12
    AP = P[:, None, :] - A[None]
    t = np.clip((AP * AB[None]).sum(-1) / L2[None], 0.0, 1.0)
    proj = A[None] + t[..., None] * AB[None]
    dist2 = ((P[:, None, :] - proj) ** 2).sum(-1)
    j = dist2.argmin(1)
    idx = np.arange(len(P))
    seglen = np.sqrt(L2)
    cum = np.concatenate([[0.0], np.cumsum(seglen)])
    s = cum[j] + t[idx, j] * seglen[j]
    tang = AB[j] / seglen[j][:, None]
    normal = np.stack([-tang[:, 1], tang[:, 0]], 1)
    d = ((P - proj[idx, j]) * normal).sum(1)
    return s, d, tang


def point_at_arclength(poly: np.ndarray, s: float):
    """Point and unit tangent on a polyline at arc length s."""
    poly = np.asarray(poly, dtype=np.float64)
    seg = np.diff(poly, axis=0)
    seglen = np.linalg.norm(seg, axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seglen)])
    s = float(np.clip(s, 0, cum[-1]))
    j = int(np.clip(np.searchsorted(cum, s) - 1, 0, len(seg) - 1))
    t = (s - cum[j]) / max(seglen[j], 1e-9)
    p = poly[j] + t * seg[j]
    return p, seg[j] / max(seglen[j], 1e-9)


def ellipse(k: int) -> np.ndarray:
    k = max(1, int(k))
    if k % 2 == 0:
        k += 1
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
