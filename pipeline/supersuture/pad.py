"""Pad-agnostic pad detection.

No template and no markers: the pad is found as the most "pad-like" colour
region in a clean background frame (central, solid, roughly rectangular).
If detection is wrong, pass the four corners by hand (--pad-corners) or
click them in the viewer, which prints the exact command to re-run.
"""
from __future__ import annotations

import cv2
import numpy as np

from .geometry import ellipse, order_corners


def _quad_from_mask(mask: np.ndarray) -> np.ndarray | None:
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    cnt = max(cnts, key=cv2.contourArea)
    hull = cv2.convexHull(cnt)
    peri = cv2.arcLength(hull, True)
    for eps in np.linspace(0.01, 0.08, 15):
        approx = cv2.approxPolyDP(hull, eps * peri, True)
        if len(approx) == 4:
            return approx.reshape(4, 2).astype(np.float64)
    box = cv2.boxPoints(cv2.minAreaRect(hull))
    return box.astype(np.float64)


def _score_component(comp, ci, sh, sw, cy0, cy1, cx0, cx1, scale):
    # fill interior holes (wounds, thread) so they don't hurt the score
    cnts, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(comp)
    cv2.drawContours(filled, cnts, -1, 1, -1)
    area = comp.sum() / comp.size
    if area < 0.04:
        return None
    hull = cv2.convexHull(max(cnts, key=cv2.contourArea))
    hull_area = max(cv2.contourArea(hull), 1.0)
    fill = comp.sum() / hull_area                    # background with a pad-shaped hole scores low
    rect = cv2.minAreaRect(hull)
    rectangularity = hull_area / max(rect[1][0] * rect[1][1], 1.0)
    center_cov = comp[cy0:cy1, cx0:cx1].mean()
    border = np.concatenate([comp[0], comp[-1], comp[:, 0], comp[:, -1]]).mean()
    quad = _quad_from_mask(filled)
    if quad is None:
        return None
    quad_area = cv2.contourArea(quad.astype(np.float32)) / (sh * sw)
    # solid, rectangular, central, not touching the frame edge (drapes and tables do)
    score = center_cov * fill ** 2 * rectangularity * (1.0 - border) ** 2 * min(area / 0.06, 1.0)
    return dict(cluster=ci, score=float(score), quad=quad / scale, area=float(quad_area),
                fill=float(fill), center=float(center_cov), border=float(border))


def _grow(small: np.ndarray, cluster_mask: np.ndarray, cand: dict, scale: float):
    """k-means can split one pad into two shades (light falloff). Re-grow the
    pad from its own colour so a darker corner isn't cut off."""
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.float32)
    q = (cand["quad"] * scale).astype(np.int32)
    inside = np.zeros(small.shape[:2], np.uint8)
    cv2.fillConvexPoly(inside, q, 1)
    ref = lab[(inside > 0) & cluster_mask]
    if len(ref) < 50:
        return None
    mu = np.median(ref, 0)
    spread = np.percentile(np.linalg.norm(ref - mu, axis=1), 90)
    m = (np.linalg.norm(lab - mu, axis=2) < max(14.0, 1.8 * spread)).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, ellipse(9))
    n, cc, stats, cent = cv2.connectedComponentsWithStats(m)
    cy, cx = q[:, 1].mean(), q[:, 0].mean()
    j = cc[int(np.clip(cy, 0, m.shape[0] - 1)), int(np.clip(cx, 0, m.shape[1] - 1))]
    if j == 0:
        return None
    comp = (cc == j).astype(np.uint8)
    old_area = cv2.contourArea(q.astype(np.float32))
    if comp.sum() > 2.5 * old_area:  # leaked into the surroundings
        return None
    cnts, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(comp)
    cv2.drawContours(filled, cnts, -1, 1, -1)
    quad = _quad_from_mask(filled)
    return None if quad is None else quad / scale


def detect_pad(bg_bgr: np.ndarray, k: int = 4) -> dict:
    """Find the pad in a clean background frame.

    Returns dict(corners=(4,2) px, fills_frame=bool, score=float, candidates=[...]).
    """
    h, w = bg_bgr.shape[:2]
    scale = 480.0 / max(h, w)
    small = cv2.resize(bg_bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (5, 5), 0)
    sh, sw = small.shape[:2]
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)

    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 0.5)
    sample = lab[:: 5].copy()
    _, _, centers = cv2.kmeans(sample, k, None, crit, 4, cv2.KMEANS_PP_CENTERS)
    dist = ((lab[:, None, :] - centers[None]) ** 2).sum(-1)
    labels = dist.argmin(1).reshape(sh, sw)

    cy0, cy1, cx0, cx1 = int(sh * .3), int(sh * .7), int(sw * .3), int(sw * .7)
    cands = []
    for ci in range(k):
        m = (labels == ci).astype(np.uint8)
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, ellipse(11))
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, ellipse(5))
        n, cc, stats, _ = cv2.connectedComponentsWithStats(m)
        if n <= 1:
            continue
        # a few biggest blobs per colour: a white pad and a white wall share a
        # colour cluster but are separate blobs
        for idx in 1 + np.argsort(-stats[1:, cv2.CC_STAT_AREA])[:3]:
            comp = (cc == idx).astype(np.uint8)
            c = _score_component(comp, ci, sh, sw, cy0, cy1, cx0, cx1, scale)
            if c is not None:
                cands.append(c)

    full = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float64)
    if not cands:
        return dict(corners=full, fills_frame=True, score=0.0, candidates=[])
    cands.sort(key=lambda c: -c["score"])
    best = cands[0]
    grown = _grow(small, labels == best["cluster"], best, scale)
    if grown is not None:
        best = {**best, "quad": grown}
    if best["area"] > 0.9:
        return dict(corners=full, fills_frame=True, score=best["score"], candidates=cands)
    q = order_corners(best["quad"])
    side = min(np.linalg.norm(q[1] - q[0]), np.linalg.norm(q[3] - q[0]))
    for search in (max(14, int(0.12 * side)), 10):  # coarse snap, then fine
        q = refine_quad(bg_bgr, q, search_px=search)
    return dict(corners=q, fills_frame=False,
                score=best["score"], candidates=cands)


def refine_quad(bg_bgr: np.ndarray, quad: np.ndarray, search_px: int = 14, samples: int = 40) -> np.ndarray:
    """Snap a coarse quad (found on a downscaled image) to the real pad edges.

    For each side, look along the normal at many points for the strongest
    colour edge, fit a line through those hits, and intersect neighbouring lines.
    """
    lab = cv2.cvtColor(cv2.GaussianBlur(bg_bgr, (3, 3), 0), cv2.COLOR_BGR2LAB).astype(np.float32)
    h, w = lab.shape[:2]
    q = order_corners(quad)
    lines = []
    for i in range(4):
        p0, p1 = q[i], q[(i + 1) % 4]
        t = p1 - p0
        L = np.linalg.norm(t)
        if L < 20:
            return q
        t /= L
        n = np.array([-t[1], t[0]])
        hits = []
        for u in np.linspace(0.1, 0.9, samples):
            c = p0 + u * L * t
            offs = np.arange(-search_px, search_px + 1)
            pts = c[None] + offs[:, None] * n[None]
            xi = np.clip(pts[:, 0].round().astype(int), 0, w - 1)
            yi = np.clip(pts[:, 1].round().astype(int), 0, h - 1)
            prof = lab[yi, xi]
            g = np.linalg.norm(prof[2:] - prof[:-2], axis=1)
            k = int(np.argmax(g))
            if g[k] > 12:
                hits.append(pts[k + 1])
        if len(hits) < samples // 3:
            return q
        H = np.array(hits)
        m = H.mean(0)
        _, _, vt = np.linalg.svd(H - m)
        lines.append((m, vt[0]))
    out = []
    for i in range(4):
        (m1, d1), (m2, d2) = lines[i - 1], lines[i]
        A = np.array([d1, -d2]).T
        if abs(np.linalg.det(A)) < 1e-6:
            return q
        a, _ = np.linalg.solve(A, m2 - m1)
        out.append(m1 + a * d1)
    out = np.array(out)
    if np.max(np.linalg.norm(out - q, axis=1)) > 3 * search_px:  # refinement went somewhere odd
        return q
    return out


def parse_corners(text: str) -> np.ndarray:
    """'x,y;x,y;x,y;x,y' -> (4,2)."""
    pts = [[float(v) for v in p.split(",")] for p in text.strip().split(";") if p.strip()]
    if len(pts) != 4:
        raise ValueError("--pad-corners needs exactly 4 points 'x,y;x,y;x,y;x,y'")
    return order_corners(pts)
