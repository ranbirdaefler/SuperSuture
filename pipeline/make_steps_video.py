"""Synthetic overhead clip with a ground-truth *step timeline*.

Like make_synthetic_video.py, but the instruments act out every tutorial step
(approach, bite, pull, tie, cut) on a fixed schedule, so the step machine in
supersuture/phases.py can be scored, not only the stitch positions.

    python pipeline/make_steps_video.py --out samples/steps_demo.mp4 --stitches 4

Writes <out>.mp4 and <out>.truth.json (stitch entry/exit/knot in pad mm and
the phase schedule). Score a run with pipeline/eval_synth.py.
"""
import argparse
import json
import math
import os
import sys

import cv2
import numpy as np

W, H = 1280, 720
FPS = 30
PAD_MM = (150.0, 100.0)  # width, height of the pad in mm
BG = (64, 56, 52)        # BGR dark slate
PAD = (165, 190, 232)    # BGR peach skin
WOUND = (40, 30, 110)    # BGR dark red
THREAD = (110, 40, 20)   # BGR navy (typical blue 3-0 nylon)
METAL = (196, 196, 192)
GLOVE = (214, 150, 90)   # BGR light blue nitrile


def pad_homography(rng):
    """mm -> pixel homography for a pad seen roughly from above."""
    pw, ph = PAD_MM
    src = np.float32([[0, 0], [pw, 0], [pw, ph], [0, ph]])
    cx, cy, s = W / 2, H / 2 + 10, 5.4  # ~5.4 px per mm
    dst = np.float32([[cx - pw / 2 * s, cy - ph / 2 * s],
                      [cx + pw / 2 * s, cy - ph / 2 * s],
                      [cx + pw / 2 * s, cy + ph / 2 * s],
                      [cx - pw / 2 * s, cy + ph / 2 * s]])
    ang = math.radians(rng.uniform(-3, 3))
    R = np.array([[math.cos(ang), -math.sin(ang)], [math.sin(ang), math.cos(ang)]])
    dst = (dst - [cx, cy]) @ R.T + [cx, cy]
    dst += rng.normal(0, 6, dst.shape)  # mild perspective
    return cv2.getPerspectiveTransform(src, dst.astype(np.float32))


def to_px(Hm, pts):
    pts = np.asarray(pts, np.float32).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(pts, Hm).reshape(-1, 2)


def wound_curve(n=60):
    pw, ph = PAD_MM
    xs = np.linspace(pw * 0.2, pw * 0.8, n)
    ys = ph * 0.5 - 3.0 * np.sin((xs - pw * 0.2) / (pw * 0.6) * math.pi)
    return np.stack([xs, ys], 1)


def point_on(curve, s):
    """Point and unit normal at arc fraction s in [0,1]."""
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(curve, axis=0), axis=1))]
    t = s * d[-1]
    i = min(np.searchsorted(d, t), len(curve) - 1)
    i = max(i, 1)
    p = curve[i - 1] + (curve[i] - curve[i - 1]) * ((t - d[i - 1]) / (d[i] - d[i - 1] + 1e-9))
    tan = curve[i] - curve[i - 1]
    tan /= np.linalg.norm(tan)
    nrm = np.array([-tan[1], tan[0]])
    if nrm[1] > 0:  # make normal point "up" (towards y=0, the far side)
        nrm = -nrm
    return p, tan, nrm


def lerp(a, b, t):
    return np.asarray(a) * (1 - t) + np.asarray(b) * t


def ease(t):
    return 0.5 - 0.5 * math.cos(math.pi * min(max(t, 0), 1))


def draw_tool(img, tip_px, handle_px, width, glove=True):
    tip = tuple(int(v) for v in tip_px)
    hnd = tuple(int(v) for v in handle_px)
    cv2.line(img, hnd, tip, (90, 90, 90), width + 3, cv2.LINE_AA)
    cv2.line(img, hnd, tip, METAL, width, cv2.LINE_AA)
    if glove:
        d = np.asarray(handle_px) - np.asarray(tip_px)
        d = d / (np.linalg.norm(d) + 1e-9)
        c = np.asarray(handle_px) + d * 30
        cv2.circle(img, tuple(int(v) for v in c), 48, GLOVE, -1, cv2.LINE_AA)
        perp = np.array([-d[1], d[0]])
        for k in (-1.5, -0.5, 0.5, 1.5):
            f0 = c - d * 30 + perp * k * 20
            f1 = f0 - d * 40
            cv2.line(img, tuple(int(v) for v in f0), tuple(int(v) for v in f1), GLOVE, 18, cv2.LINE_AA)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="samples/steps_demo.mp4")
    ap.add_argument("--stitches", type=int, default=4)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    Hm = pad_homography(rng)
    curve = wound_curve()

    # Planned stitches with some human-like error.
    stitches = []
    for i in range(a.stitches):
        s = 0.18 + i * (0.64 / max(a.stitches - 1, 1)) + rng.normal(0, 0.015)
        p, tan, nrm = point_on(curve, s)
        ba, bb = rng.uniform(3.0, 5.5), rng.uniform(3.0, 5.5)
        tilt = math.radians(rng.normal(0, 8))
        dirv = nrm * math.cos(tilt) + tan * math.sin(tilt)
        entry = p + dirv * ba          # far side (towards y=0)
        exit_ = p - dirv * bb          # near side
        knot = exit_ + dirv * 1.2 + tan * 0.5
        stitches.append(dict(s=float(s), entry=entry.tolist(), exit=exit_.tolist(),
                             knot=knot.tolist(), bite_far=float(ba), bite_near=float(bb)))

    # Timeline (seconds) per stitch.
    phases = [("approach", 1.0), ("bite", 1.0), ("pull", 1.2), ("tie", 2.2), ("cut", 0.8), ("rest", 0.8)]
    per = sum(d for _, d in phases)
    lead = 1.5
    total = lead + per * len(stitches) + 1.0
    nframes = int(total * FPS)

    rest_driver = np.array([PAD_MM[0] * 0.85, -25.0])
    rest_forceps = np.array([PAD_MM[0] * 0.1, -25.0])
    handle_off_driver = np.array([330.0, -300.0])
    handle_off_forceps = np.array([-340.0, -230.0])

    tmp = a.out + ".tmp.avi"
    vw = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*"MJPG"), FPS, (W, H))
    pad_px = to_px(Hm, [[0, 0], [PAD_MM[0], 0], [PAD_MM[0], PAD_MM[1]], [0, PAD_MM[1]]])
    for f in range(nframes):
        t = f / FPS
        img = np.full((H, W, 3), BG, np.uint8)
        shadow = pad_px + [8, 10]
        cv2.fillConvexPoly(img, shadow.astype(np.int32), (40, 36, 34), cv2.LINE_AA)
        cv2.fillConvexPoly(img, pad_px.astype(np.int32), PAD, cv2.LINE_AA)
        cv2.polylines(img, [to_px(Hm, curve).astype(np.int32)], False, WOUND, 7, cv2.LINE_AA)

        idx = int((t - lead) // per) if t >= lead else -1
        local = (t - lead) - idx * per if idx >= 0 else 0
        phase = "idle"
        drv, frc = rest_driver.copy(), rest_forceps.copy()
        pull_line = None
        done = min(max(idx, 0), len(stitches))
        if 0 <= idx < len(stitches):
            st = stitches[idx]
            e, x, k = map(np.array, (st["entry"], st["exit"], st["knot"]))
            acc = 0
            for name, dur in phases:
                if local < acc + dur:
                    phase, u = name, ease((local - acc) / dur)
                    break
                acc += dur
            if phase == "approach":
                drv = lerp(rest_driver, e, u); frc = lerp(rest_forceps, e + [-6, -4], u)
            elif phase == "bite":
                drv = lerp(e, x, u); frc = e + [-6, -4]
            elif phase == "pull":
                drv = lerp(x, x + [25, 18], u); frc = lerp(e + [-6, -4], x + [-8, 6], u)
                pull_line = (x, drv)
            elif phase == "tie":
                ang = u * 4 * math.pi
                drv = k + [9 * math.cos(ang), 9 * math.sin(ang)]
                frc = k + [-10 + 3 * math.sin(ang), 3 * math.cos(ang)]
            elif phase == "cut":
                drv = lerp(k + [9, 0], rest_driver, u); frc = lerp(k + [-10, 0], rest_forceps, u)
            else:
                drv, frc = rest_driver, rest_forceps
            if phase == "cut" and u > 0.0:
                done = idx + 1
        for st in stitches[:done]:
            e, x, k = (to_px(Hm, [st[n]])[0] for n in ("entry", "exit", "knot"))
            cv2.line(img, tuple(e.astype(int)), tuple(x.astype(int)), THREAD, 4, cv2.LINE_AA)
            cv2.circle(img, tuple(k.astype(int)), 6, THREAD, -1, cv2.LINE_AA)
            for dv in ((14, 10), (16, -4)):
                cv2.line(img, tuple(k.astype(int)), tuple((k + dv).astype(int)), THREAD, 3, cv2.LINE_AA)
        if 0 <= idx < len(stitches) and phase in ("bite", "pull", "tie"):
            st = stitches[idx]
            e = to_px(Hm, [st["entry"]])[0]
            end = to_px(Hm, [pull_line[1] if pull_line is not None else (st["exit"] if phase != "bite" else drv)])[0]
            if phase == "tie":
                end = to_px(Hm, [drv])[0]
            cv2.line(img, tuple(e.astype(int)), tuple(end.astype(int)), THREAD, 3, cv2.LINE_AA)

        dp, fp = to_px(Hm, [drv, frc])
        draw_tool(img, fp, fp + handle_off_forceps * 1.0, 9)
        draw_tool(img, dp, dp + handle_off_driver * 1.0, 11)
        img = cv2.GaussianBlur(img, (3, 3), 0)
        noise = rng.normal(0, 3, img.shape)
        img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        vw.write(img)
    vw.release()

    import shutil
    import subprocess
    if not shutil.which("ffmpeg"):
        os.replace(tmp, a.out.rsplit(".", 1)[0] + ".avi")
        sys.exit("ffmpeg not found: wrote an .avi instead (browsers can't play it; install ffmpeg for .mp4)")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", tmp, "-c:v", "libx264",
                    "-pix_fmt", "yuv420p", "-crf", "26", "-preset", "slow", a.out], check=True)
    os.remove(tmp)
    gt = dict(pad_mm=PAD_MM, fps=FPS, frames=nframes, homography_mm_to_px=Hm.tolist(),
              wound=curve.tolist(), stitches=stitches,
              timeline=dict(lead=lead, per_stitch=per, phases=phases))
    with open(a.out.rsplit(".", 1)[0] + ".truth.json", "w") as fh:
        json.dump(gt, fh, indent=1)
    print(f"wrote {a.out} ({nframes} frames)")


if __name__ == "__main__":
    main()
