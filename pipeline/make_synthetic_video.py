"""Make a synthetic overhead suturing clip with known ground truth.

Used to sanity-check the pipeline end to end before running on real video.
    python pipeline/make_synthetic_video.py --out data/synthetic.mp4
"""
from __future__ import annotations

import argparse
import json
import subprocess

import cv2
import numpy as np

PAD_W, PAD_H = 150.0, 100.0
WOUND = np.array([[32, 54], [55, 51], [75, 49.5], [95, 49.5], [118, 51]], float)
# (x along pad, bite side A, bite side B, tilt deg, knot side)
TRUTH = [(44, 5.0, 5.0, 0, 1), (56, 5.0, 5.5, 4, 1), (68, 4.0, 7.0, 0, 1), (83, 5.0, 5.0, -12, 1), (96, 6.0, 5.0, 0, 1)]


def wound_y(x):
    return float(np.interp(x, WOUND[:, 0], WOUND[:, 1]))


def make_H(w, h):
    src = np.float32([[0, 0], [PAD_W, 0], [PAD_W, PAD_H], [0, PAD_H]])
    dst = np.float32([[250, 95], [1060, 128], [1030, 650], [228, 610]])
    return cv2.getPerspectiveTransform(src, dst)


def to_px(H, pts):
    pts = np.asarray(pts, np.float64).reshape(-1, 2)
    hom = np.c_[pts, np.ones(len(pts))] @ H.T
    return hom[:, :2] / hom[:, 2:3]


def stitch_geom(x, ba, bb, tilt, ks):
    y = wound_y(x)
    tang = np.array([1.0, (wound_y(x + 1) - wound_y(x - 1)) / 2])
    tang /= np.linalg.norm(tang)
    nrm = np.array([-tang[1], tang[0]])
    th = np.radians(tilt)
    dirv = np.cos(th) * nrm + np.sin(th) * tang
    c = np.array([x, y])
    a = c - dirv * ba / np.cos(th)
    b = c + dirv * bb / np.cos(th)
    knot = c + dirv * 2.8 * ks
    return a, b, knot


def render_static(w, h, H, rng):
    img = np.zeros((h, w, 3), np.uint8)
    img[:] = (80, 68, 59)
    noise = rng.normal(0, 6, (h, w, 1)).astype(np.int16)
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    poly = to_px(H, [[0, 0], [PAD_W, 0], [PAD_W, PAD_H], [0, PAD_H]]).astype(np.int32)
    # shadow
    cv2.fillPoly(img, [poly + np.array([10, 14])], (55, 47, 41), lineType=cv2.LINE_AA)
    img = cv2.GaussianBlur(img, (0, 0), 3)
    cv2.fillPoly(img, [poly], (168, 190, 236), lineType=cv2.LINE_AA)
    tex = rng.normal(0, 3, (h, w, 1)).astype(np.int16)
    mask = np.zeros((h, w), np.uint8)
    cv2.fillPoly(mask, [poly], 1)
    img = np.where(mask[..., None] > 0, np.clip(img.astype(np.int16) + tex, 0, 255), img).astype(np.uint8)
    # wound
    xs = np.linspace(WOUND[0, 0], WOUND[-1, 0], 80)
    wp = to_px(H, np.c_[xs, [wound_y(x) for x in xs]]).astype(np.int32)
    cv2.polylines(img, [wp], False, (150, 160, 215), 9, cv2.LINE_AA)
    cv2.polylines(img, [wp], False, (55, 40, 110), 5, cv2.LINE_AA)
    cv2.polylines(img, [wp], False, (35, 25, 70), 2, cv2.LINE_AA)
    return img


def draw_stitch(img, H, geom):
    a, b, knot = geom
    col = (95, 45, 30)
    pa, pb, pk = to_px(H, [a, b, knot]).astype(int)
    cv2.line(img, tuple(pa), tuple(pb), col, 3, cv2.LINE_AA)
    cv2.circle(img, tuple(pk), 5, col, -1, cv2.LINE_AA)
    for ang in (0.5, -0.4):
        tail = knot + 4.5 * np.array([np.cos(ang), np.sin(ang) + 0.3])
        pt = to_px(H, [tail])[0].astype(int)
        cv2.line(img, tuple(pk), tuple(pt), col, 2, cv2.LINE_AA)


def draw_tool(img, H, tip_mm, ang, length=110, color=(200, 200, 196)):
    d = np.array([np.cos(ang), np.sin(ang)])
    n = np.array([-d[1], d[0]])
    base = tip_mm + d * length
    poly = [tip_mm + n * 1.2, base + n * 3, base - n * 3, tip_mm - n * 1.2]
    p = to_px(H, poly).astype(np.int32)
    cv2.fillPoly(img, [p], color, cv2.LINE_AA)
    cv2.polylines(img, [p], True, (120, 120, 118), 1, cv2.LINE_AA)
    for sgn in (1, -1):
        rc = to_px(H, [base + d * 8 + n * 7 * sgn])[0].astype(int)
        cv2.circle(img, tuple(rc), 16, color, 5, cv2.LINE_AA)
    return base


def draw_hand(img, H, at_mm, ang):
    c = to_px(H, [at_mm])[0].astype(int)
    cv2.ellipse(img, tuple(c), (70, 50), np.degrees(ang), 0, 360, (205, 150, 95), -1, cv2.LINE_AA)
    for k in range(4):
        fa = ang + np.radians(-30 + 20 * k)
        e = c + (np.array([np.cos(fa), np.sin(fa)]) * 105).astype(int)
        cv2.line(img, tuple(c), tuple(e), (205, 150, 95), 26, cv2.LINE_AA)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/synthetic.mp4")
    ap.add_argument("--fps", type=int, default=30)
    args = ap.parse_args()
    w, h, fps = 1280, 720, args.fps
    rng = np.random.default_rng(0)
    H = make_H(w, h)
    static = render_static(w, h, H, rng)
    geoms = [stitch_geom(*t) for t in TRUTH]
    cycle, quiet_start, lead = 9.0, 6.5, 3.0
    dur = lead + cycle * len(TRUTH) + 2
    proc = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
                             "-s", f"{w}x{h}", "-r", str(fps), "-i", "-", "-c:v", "libx264", "-pix_fmt",
                             "yuv420p", "-crf", "20", "-preset", "veryfast", args.out], stdin=subprocess.PIPE)
    truth = []
    for i in range(int(dur * fps)):
        t = i / fps
        img = static.copy()
        k = int((t - lead) // cycle) if t >= lead else -1
        ph = (t - lead) - k * cycle if k >= 0 else -1
        done = [j for j in range(len(geoms)) if j < k or (j == k and ph >= quiet_start)]
        for j in done:
            draw_stitch(img, H, geoms[j])
        if 0 <= k < len(geoms) and ph < quiet_start:
            a, b, knot = geoms[k]
            u = ph / quiet_start
            tip = a + (b - a) * min(1, u * 1.6) + np.array([np.sin(t * 5) * 3, np.cos(t * 4) * 2]) * (u > 0.6)
            base = draw_tool(img, H, tip, np.radians(-35 + 10 * np.sin(t)))
            draw_hand(img, H, base + np.array([8, -4]), np.radians(150))
            ftip = a + np.array([-4, -6]) + np.array([np.sin(t * 3) * 2, 0])
            fbase = draw_tool(img, H, ftip, np.radians(205), length=95, color=(185, 188, 190))
            draw_hand(img, H, fbase + np.array([-6, -2]), np.radians(20))
        proc.stdin.write(img.tobytes())
    proc.stdin.close()
    proc.wait()
    for j, (a, b, knot) in enumerate(geoms):
        truth.append(dict(id=j + 1, a=a.round(2).tolist(), b=b.round(2).tolist(), knot=knot.round(2).tolist(),
                          t_appear=lead + j * cycle + quiet_start))
    with open(args.out.rsplit(".", 1)[0] + ".truth.json", "w") as f:
        json.dump(dict(pad_mm=[PAD_W, PAD_H], corners_px=to_px(H, [[0, 0], [PAD_W, 0], [PAD_W, PAD_H], [0, PAD_H]]).round(1).tolist(),
                       wound=WOUND.tolist(), stitches=truth), f, indent=1)
    print(f"wrote {args.out} ({dur:.0f}s)")


if __name__ == "__main__":
    main()
