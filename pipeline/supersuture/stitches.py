"""Stitch detection on "quiet" frames (hands and tools off the wound).

New thread = thin dark structure that wasn't in the clean background. For each
wound we work in wound-local coordinates (s = distance along the wound,
d = signed distance across it). A stitch is a place where new thread sits on
both sides of the wound; its entry/exit points are the far ends of the thread
bar inside a narrow corridor (so knot tails don't count as the bite).
"""
from __future__ import annotations

import cv2
import numpy as np

from .geometry import ellipse, point_at_arclength, project_to_polyline
from .wounds import blackhat


def register_to_bg(rect: np.ndarray, rect_bg: np.ndarray) -> np.ndarray:
    """Remove small pad shifts with ECC (euclidean) on a downsampled image."""
    try:
        f = 0.25
        a = cv2.cvtColor(cv2.resize(rect_bg, None, fx=f, fy=f), cv2.COLOR_BGR2GRAY).astype(np.float32)
        b = cv2.cvtColor(cv2.resize(rect, None, fx=f, fy=f), cv2.COLOR_BGR2GRAY).astype(np.float32)
        warp = np.eye(2, 3, dtype=np.float32)
        crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 40, 1e-4)
        _, warp = cv2.findTransformECC(a, b, warp, cv2.MOTION_EUCLIDEAN, crit, None, 3)
        warp[:, 2] /= f
        return cv2.warpAffine(rect, warp, (rect.shape[1], rect.shape[0]),
                              flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
    except cv2.error:
        return rect


def new_thread_mask(rect: np.ndarray, rect_bg: np.ndarray, bh_bg: np.ndarray, px_per_mm: float) -> np.ndarray:
    bh = blackhat(rect, px_per_mm)
    thr = max(16.0, float(np.percentile(bh_bg, 97)) * 0.8)
    lab_f = cv2.cvtColor(rect, cv2.COLOR_BGR2LAB)
    lab_b = cv2.cvtColor(rect_bg, cv2.COLOR_BGR2LAB)
    diff = cv2.absdiff(lab_f, lab_b).max(axis=2)
    darker = bh.astype(np.int16) - bh_bg.astype(np.int16)
    m = ((bh > thr) & ((darker > 10) | (diff > 28))).astype(np.uint8)
    # bridge the small gap where thread lies over the (already dark) incision
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, ellipse(int(2.5 * px_per_mm)))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, ellipse(2))
    return m


def detect_candidates(mask: np.ndarray, wounds: list[dict], px_per_mm: float,
                      band_mm: float = 15.0) -> list[dict]:
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return []
    P = np.stack([xs, ys], 1).astype(np.float64) / px_per_mm
    out = []
    for w in wounds:
        poly = np.asarray(w["polyline"], float)
        L = w["length_mm"]
        hw = 0.5 * w.get("width_mm", 1.5) + 0.4   # ignore the incision itself
        s, d, _ = project_to_polyline(P, poly)
        sel = (np.abs(d) < band_mm) & (np.abs(d) > hw) & (s > -2) & (s < L + 2)
        if sel.sum() < 10:
            continue
        s, d, Q = s[sel], d[sel], P[sel]
        bins = np.arange(-2, L + 3, 1.0)
        near = np.abs(d) < hw + 4
        ha, _ = np.histogram(s[near & (d < 0)], bins)
        hb, _ = np.histogram(s[near & (d > 0)], bins)
        k = np.array([1, 2, 1], float) / 4
        ha, hb = np.convolve(ha, k, "same"), np.convolve(hb, k, "same")
        min_px = 1.0 * px_per_mm
        both = (ha > min_px) & (hb > min_px)
        runs, start = [], None
        for i, v in enumerate(both):
            if v and start is None:
                start = i
            if (not v or i == len(both) - 1) and start is not None:
                runs.append((start, i if v else i - 1))
                start = None
        centres = bins[:-1] + 0.5
        for a, b in runs:
            wts = ha[a:b + 1] + hb[a:b + 1]
            sc = float((centres[a:b + 1] * wts).sum() / max(wts.sum(), 1e-9))
            cand = _measure_crossing(Q, s, d, sc, poly)
            if cand is not None:
                cand["wound_id"] = w["id"]
                out.append(cand)
    return out


def _measure_crossing(Q, s, d, sc, poly, win_mm=6.0, corridor_mm=0.9, max_bite_mm=12.0):
    """Find the stitch bar through the wound at arc length sc.

    The bar direction is chosen by voting (which line through the crossing
    point collects the most thread pixels), so knot tails can't skew it, and
    each endpoint is the end of the continuous run of thread along that line.
    """
    sel = np.abs(s - sc) < win_mm
    if sel.sum() < 8:
        return None
    Qw, dw = Q[sel], d[sel]
    p_w, tang = point_at_arclength(poly, sc)
    normal = np.array([-tang[1], tang[0]])
    best = None
    for off in np.arange(-3.0, 3.01, 0.5):          # crossing point may sit a little off sc
        p0 = p_w + off * tang
        rel = Qw - p0
        for th in np.radians(np.arange(-50, 51, 2)):
            u = np.cos(th) * normal + np.sin(th) * tang
            along = rel @ u
            perp = rel @ np.array([-u[1], u[0]])
            inl = (np.abs(perp) < corridor_mm) & (np.abs(along) < max_bite_mm)
            na, nb = (inl & (dw < 0)).sum(), (inl & (dw > 0)).sum()
            # must cover both sides; ties go to the more perpendicular, more centred line
            score = min(na, nb) - 0.01 * abs(np.degrees(th)) - 0.01 * abs(off)
            if best is None or score > best[0]:
                best = (score, u, along, inl, p0)
    score, u, along, inl, p_w = best
    if min((inl & (dw < 0)).sum(), (inl & (dw > 0)).sum()) < 4:
        return None
    def run_end(vals, sign, step=0.5, max_gap=3):
        v = np.sort(sign * vals[vals * sign > 0])
        if len(v) == 0:
            return None
        h = np.zeros(int(max_bite_mm / step) + 2, int)
        np.add.at(h, np.clip((v / step).astype(int), 0, len(h) - 1), 1)
        last, gap = None, 0
        for i, c in enumerate(h):
            if c > 0:
                last, gap = i, 0
            elif last is not None:
                gap += 1
                if gap > max_gap:
                    break
        if last is None or last >= len(h) - 3:
            return None  # no thread, or it runs on past any sensible bite: a loose tail, not a stitch
        return sign * (last + 1) * step

    ta = run_end(along[inl & (dw < 0)], -1 if (u @ normal) > 0 else 1)
    tb = run_end(along[inl & (dw > 0)], 1 if (u @ normal) > 0 else -1)
    if ta is None or tb is None:
        return None
    A = p_w + ta * u
    B = p_w + tb * u
    span = float(np.linalg.norm(B - A))
    if span < 3 or span > 2 * max_bite_mm:
        return None
    ang = float(np.degrees(np.arccos(np.clip(abs(u @ tang), 0, 1))))
    knot = _densest(Qw)
    return dict(s=sc, a=A, b=B, knot=knot, angle_deg=ang)


def _densest(Q: np.ndarray, res: float = 0.5, sigma_mm: float = 1.2) -> np.ndarray:
    lo = Q.min(0) - 3
    hi = Q.max(0) + 3
    shape = (int((hi[1] - lo[1]) / res) + 1, int((hi[0] - lo[0]) / res) + 1)
    img = np.zeros(shape, np.float32)
    ij = ((Q - lo) / res).astype(int)
    np.add.at(img, (ij[:, 1], ij[:, 0]), 1.0)
    img = cv2.GaussianBlur(img, (0, 0), sigma_mm / res)
    y, x = np.unravel_index(int(np.argmax(img)), img.shape)
    return lo + np.array([x, y]) * res


class StitchTracker:
    """Associates per-frame stitch candidates into persistent stitches."""

    def __init__(self, match_mm: float = 3.0, confirm_hits: int = 3):
        self.match_mm = match_mm
        self.confirm_hits = confirm_hits
        self.tracks: list[dict] = []

    def update(self, t: float, cands: list[dict]):
        used = set()
        for c in cands:
            best, bd = None, self.match_mm
            for i, tr in enumerate(self.tracks):
                if tr["wound_id"] != c["wound_id"] or i in used:
                    continue
                dd = abs(np.median(tr["s"]) - c["s"])
                if dd < bd:
                    best, bd = i, dd
            if best is None:
                self.tracks.append(dict(wound_id=c["wound_id"], s=[c["s"]], a=[c["a"]], b=[c["b"]],
                                        knot=[c["knot"]], angle=[c["angle_deg"]], t=[t]))
                used.add(len(self.tracks) - 1)
            else:
                tr = self.tracks[best]
                for key, val in (("s", c["s"]), ("a", c["a"]), ("b", c["b"]), ("knot", c["knot"]),
                                 ("angle", c["angle_deg"]), ("t", t)):
                    tr[key].append(val)
                used.add(best)

    def n_confirmed(self) -> int:
        return sum(len(tr["t"]) >= self.confirm_hits for tr in self.tracks)

    def finalize(self) -> list[dict]:
        out = []
        for tr in self.tracks:
            if len(tr["t"]) < self.confirm_hits:
                continue
            last = slice(-8, None)  # most recent sightings are the settled stitch
            out.append(dict(
                wound_id=tr["wound_id"],
                s=float(np.median(tr["s"][last])),
                a=np.median(np.array(tr["a"][last]), 0).round(2).tolist(),
                b=np.median(np.array(tr["b"][last]), 0).round(2).tolist(),
                knot=np.median(np.array(tr["knot"][last]), 0).round(2).tolist(),
                t_first=round(float(tr["t"][0]), 2),
                t_last=round(float(tr["t"][-1]), 2),
                hits=len(tr["t"]),
            ))
        out.sort(key=lambda x: x["t_first"])
        for i, st in enumerate(out):
            st["id"] = i + 1
        return out
