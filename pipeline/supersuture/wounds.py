"""Wound (incision) detection on the rectified, clean pad image.

Incisions show up as long, thin, dark structures. A black-hat filter picks out
thin dark things regardless of pad colour, then we keep long elongated blobs
and fit a centre-line polyline to each.
"""
from __future__ import annotations

import cv2
import numpy as np

from .geometry import ellipse, polyline_length


def blackhat(rect_bgr: np.ndarray, px_per_mm: float, size_mm: float = 6.0) -> np.ndarray:
    gray = cv2.cvtColor(rect_bgr, cv2.COLOR_BGR2GRAY)
    return cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, ellipse(int(size_mm * px_per_mm)))


def _centerline(pts_px: np.ndarray, px_per_mm: float, step_mm: float = 2.0) -> np.ndarray:
    mean = pts_px.mean(0)
    X = pts_px - mean
    _, _, vt = np.linalg.svd(X, full_matrices=False)
    u, v = vt[0], vt[1]
    t = X @ u
    e = X @ v
    step = step_mm * px_per_mm
    edges = np.arange(t.min(), t.max() + step, step)
    out = []
    for a, b in zip(edges[:-1], edges[1:]):
        sel = (t >= a) & (t < b)
        if sel.sum() >= 3:
            out.append(mean + ((a + b) / 2) * u + np.median(e[sel]) * v)
    out = np.array(out)
    if len(out) >= 5:  # light smoothing of the perpendicular wobble
        sm = out.copy()
        sm[1:-1] = (out[:-2] + out[1:-1] + out[2:]) / 3
        out = sm
    # extend to the true extremes
    if len(out) >= 2:
        out[0] = mean + t.min() * u + np.median(e[t < t.min() + step]) * v
        out[-1] = mean + t.max() * u + np.median(e[t > t.max() - step]) * v
    return out


def detect_wounds(rect_bg: np.ndarray, px_per_mm: float, min_len_mm: float = 12.0,
                  margin_mm: float = 4.0) -> tuple[list[dict], np.ndarray]:
    bh = blackhat(rect_bg, px_per_mm)
    lab = cv2.cvtColor(rect_bg, cv2.COLOR_BGR2LAB).astype(np.float32)
    pad_a = float(np.median(lab[..., 1]))
    thr = max(18.0, float(np.percentile(bh, 97)))
    m = (bh > thr).astype(np.uint8)
    mg = int(margin_mm * px_per_mm)
    m[:mg, :] = 0
    m[-mg:, :] = 0
    m[:, :mg] = 0
    m[:, -mg:] = 0
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, ellipse(int(1.5 * px_per_mm)))
    n, cc, stats, _ = cv2.connectedComponentsWithStats(m)
    wounds = []
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] < 20:
            continue
        ys, xs = np.nonzero(cc == i)
        pts = np.stack([xs, ys], 1).astype(np.float64)
        (_, _), (rw, rh), _ = cv2.minAreaRect(pts.astype(np.float32))
        L, wd = max(rw, rh), max(min(rw, rh), 1.0)
        if L / px_per_mm < min_len_mm or L / wd < 4.0:
            continue
        poly = _centerline(pts, px_per_mm) / px_per_mm
        if len(poly) < 2:
            continue
        a_star = float(np.median(lab[ys, xs, 1]))
        wounds.append(dict(polyline=poly, width_mm=float(wd / px_per_mm), redness=a_star - pad_a))
    # Pads often carry other thin dark lines (a handwritten label, its underline,
    # pen marks, loose thread). Incisions are reddish: if any candidate is, keep
    # only those.
    if any(w["redness"] > 4 for w in wounds):
        wounds = [w for w in wounds if w["redness"] > 4]
    wounds = _merge_collinear(wounds)
    wounds.sort(key=lambda w: -polyline_length(w["polyline"]))
    for i, w in enumerate(wounds):
        w["id"] = i
        w["length_mm"] = polyline_length(w["polyline"])
    return wounds, bh


def _merge_collinear(wounds: list[dict], gap_mm: float = 5.0, max_angle_deg: float = 20.0) -> list[dict]:
    changed = True
    while changed and len(wounds) > 1:
        changed = False
        for i in range(len(wounds)):
            for j in range(i + 1, len(wounds)):
                a, b = wounds[i]["polyline"], wounds[j]["polyline"]
                da = (a[-1] - a[0]) / (np.linalg.norm(a[-1] - a[0]) + 1e-9)
                db = (b[-1] - b[0]) / (np.linalg.norm(b[-1] - b[0]) + 1e-9)
                ang = np.degrees(np.arccos(np.clip(abs(da @ db), 0, 1)))
                if ang > max_angle_deg:
                    continue
                if da @ db < 0:
                    b = b[::-1]
                ends = [(np.linalg.norm(a[-1] - b[0]), "ab"), (np.linalg.norm(b[-1] - a[0]), "ba")]
                dmin, order = min(ends)
                if dmin <= gap_mm:
                    merged = np.vstack([a, b]) if order == "ab" else np.vstack([b, a])
                    wounds[i] = dict(polyline=merged, width_mm=max(wounds[i]["width_mm"], wounds[j]["width_mm"]),
                                     redness=max(wounds[i]["redness"], wounds[j]["redness"]))
                    wounds.pop(j)
                    changed = True
                    break
            if changed:
                break
    return wounds


def wound_band_mask(wounds: list[dict], shape: tuple[int, int], px_per_mm: float, band_mm: float = 15.0) -> np.ndarray:
    m = np.zeros(shape, np.uint8)
    for w in wounds:
        pts = (w["polyline"] * px_per_mm).round().astype(np.int32)
        cv2.polylines(m, [pts], False, 1, thickness=max(1, int(2 * band_mm * px_per_mm)))
    return m
