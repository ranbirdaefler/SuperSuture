"""Turn label.html exports into a training set.

    python pipeline/labels_to_dataset.py --labels data/clip.labels.json --video data/clip.mp4 --out datasets/tools

Writes datasets/tools/images/<clip>_<frame>.jpg and appends to
datasets/tools/annotations.json (COCO keypoints: one category per tool, three
keypoints tip/joint/back, visibility 2 = seen, 1 = occluded but placed, 0 = unknown). Re-running with the
same clip replaces that clip's entries, so you can label more and re-export.

--propagate 0.3,0.6,1.0 also writes neighbouring frames with the labels carried
there by optical flow (forward-backward checked); build_datasets.py uses it for
training clips only.

Licence note: AIxSuture is CC BY-NC-ND, so a model trained on it is for
research / non-commercial use; a product model needs our own footage.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

LK = dict(winSize=(31, 31), maxLevel=4, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))


def read_window(cap, t: float, half: float, fps: float):
    """Frames from t-half to t+half (seconds). Returns (frames, index of the frame at t)."""
    n = int(round(half * fps))
    start = max(0, int(round(t * fps)) - n)
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    frames = []
    for _ in range(2 * n + 1):
        ok, img = cap.read()
        if not ok:
            break
        frames.append(img)
    return frames, int(round(t * fps)) - start


def track_chain(grays: list, pts: np.ndarray) -> list:
    """Track pts through consecutive grey frames; returns positions per frame and an ok mask."""
    out, cur, ok = [pts.copy()], pts.astype(np.float32).reshape(-1, 1, 2), np.ones(len(pts), bool)
    for a, b in zip(grays[:-1], grays[1:]):
        nxt, st, _ = cv2.calcOpticalFlowPyrLK(a, b, cur, None, **LK)
        ok &= st.ravel() == 1
        cur = nxt
        out.append(cur.reshape(-1, 2).copy())
    return out, ok


def propagate(frames: list, centre: int, pts: np.ndarray, offsets: list, fb_px: float) -> dict:
    """Carry points from frames[centre] to centre+offset with a forward-backward check.
    Returns offset -> (positions (N,2), ok mask (N,)) per point."""
    grays = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames]
    res = {}
    for sign in (1, -1):
        want = sorted((o for o in offsets if o * sign > 0 and 0 <= centre + o < len(frames)), key=abs)
        if not want:
            continue
        far = centre + want[-1]
        seq = grays[centre:far + 1] if sign > 0 else grays[far:centre + 1][::-1]
        fwd, ok_f = track_chain(seq, pts)
        for o in want:
            i = abs(o)
            back, ok_b = track_chain(seq[: i + 1][::-1], fwd[i])
            err = np.linalg.norm(back[-1] - pts, axis=1)
            res[o] = (fwd[i], ok_f & ok_b & (err < fb_px))
    return res


def check(clip: str, fr: dict, tool: str, pts: list, w: int, h: int) -> list[str]:
    """Catch clicks that are probably mistakes before they reach training."""
    msgs = []
    placed = [(i, p) for i, p in enumerate(pts) if p and p[2]]
    for i, p in placed:
        if not (0 <= p[0] <= w and 0 <= p[1] <= h):
            msgs.append(f"point {i} outside the image")
    for (i, p), (j, q) in [(a, b) for k, a in enumerate(placed) for b in placed[k + 1:]]:
        if abs(p[0] - q[0]) + abs(p[1] - q[1]) < 4:
            msgs.append(f"points {i} and {j} on top of each other")
    if len(placed) == 3:
        (_, a), (_, b), (_, c) = placed
        d = lambda u, v: ((u[0] - v[0]) ** 2 + (u[1] - v[1]) ** 2) ** 0.5
        if tool != "needle" and d(a, c) < d(a, b):
            msgs.append("tip is closer to the back than to the joint (order swapped?)")
    return [f"  check {clip} t={fr['t']:.1f}s {tool}: {m}" for m in msgs]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True)
    ap.add_argument("--video", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--pad", type=float, default=0.15, help="box margin around keypoints, as a fraction of tool length")
    ap.add_argument("--propagate", type=str, default="",
                    help="seconds, e.g. 0.3,0.6,1.0: also write the frames this far before and after each labelled "
                         "frame, with the labels carried there by optical flow (training sets only)")
    ap.add_argument("--fb-px", type=float, default=2.5, help="forward-backward tracking error allowed (pixels)")
    a = ap.parse_args()

    lab = json.load(open(a.labels))
    out = Path(a.out); (out / "images").mkdir(parents=True, exist_ok=True)
    ann_path = out / "annotations.json"
    tools = lab["tools"]; kps = lab["keypoints"]
    coco = json.load(open(ann_path)) if ann_path.exists() else {
        "images": [], "annotations": [],
        "categories": [{"id": i + 1, "name": t, "keypoints": kps, "skeleton": [[1, 2], [2, 3]]} for i, t in enumerate(tools)],
    }
    clip = Path(a.video).stem
    drop = {im["id"] for im in coco["images"] if im["file_name"].startswith(clip + "_")}
    coco["images"] = [im for im in coco["images"] if im["id"] not in drop]
    coco["annotations"] = [an for an in coco["annotations"] if an["image_id"] not in drop]
    next_img = max([im["id"] for im in coco["images"]], default=0) + 1
    next_ann = max([an["id"] for an in coco["annotations"]], default=0) + 1

    cap = cv2.VideoCapture(a.video)
    fps = cap.get(cv2.CAP_PROP_FPS) or lab.get("fps", 30)
    offs_s = [float(x) for x in a.propagate.split(",") if x.strip()]
    n_tools = n_prop = 0

    def emit(name, img, t, tools_px, propagated, box_extra=None):
        """tools_px: tool -> [[x, y, v] | None]*3 in image pixels (v = COCO visibility)."""
        nonlocal next_img, next_ann, n_tools
        h, w = img.shape[:2]
        cv2.imwrite(str(out / "images" / name), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
        im = {"id": next_img, "file_name": name, "width": w, "height": h, "t": round(t, 3)}
        if propagated:
            im["propagated"] = True
        coco["images"].append(im)
        for ci, tname in enumerate(tools):
            pts = tools_px.get(tname)
            if not pts:
                continue
            flat, seen = [], []
            for p in pts:
                if p:
                    flat += [round(p[0], 1), round(p[1], 1), p[2]]; seen.append(p[:2])
                else:
                    flat += [0, 0, 0]
            if not seen:
                continue
            ext = seen + [q for q in (box_extra or {}).get(tname, []) if 0 <= q[0] < w and 0 <= q[1] < h]
            xs, ys = [p[0] for p in ext], [p[1] for p in ext]
            span = max(max(xs) - min(xs), max(ys) - min(ys), 40.0)
            m = a.pad * span
            x0, y0 = max(0, min(xs) - m), max(0, min(ys) - m)
            x1, y1 = min(w, max(xs) + m), min(h, max(ys) + m)
            coco["annotations"].append({"id": next_ann, "image_id": next_img, "category_id": ci + 1,
                                        "keypoints": flat, "num_keypoints": len(seen),
                                        "bbox": [round(x0, 1), round(y0, 1), round(x1 - x0, 1), round(y1 - y0, 1)],
                                        "area": round((x1 - x0) * (y1 - y0), 1), "iscrowd": 0})
            next_ann += 1; n_tools += 1
        next_img += 1

    written = {fr["frame"] for fr in lab["frames"]}
    for fr in lab["frames"]:
        if offs_s:
            frames, ci0 = read_window(cap, fr["t"], max(offs_s), fps)
            if not frames or ci0 >= len(frames):
                print(f"skip frame {fr['frame']}: could not read"); continue
            img = frames[ci0]
        else:
            cap.set(cv2.CAP_PROP_POS_MSEC, fr["t"] * 1000.0)
            ok, img = cap.read()
            if not ok:
                print(f"skip frame {fr['frame']}: could not read"); continue
        h, w = img.shape[:2]
        sx, sy = w / fr.get("w", w), h / fr.get("h", h)
        tools_px = {}
        for t in tools:
            pts = fr["tools"].get(t) or []
            for m in check(clip, fr, t, pts, fr.get("w", w), fr.get("h", h)):
                print(m)
            # label page: 1 = seen, 2 = behind a hand but placed with confidence
            # COCO: 2 = visible, 1 = labelled but occluded
            tools_px[t] = [[p[0] * sx, p[1] * sy, 2 if p[2] == 1 else 1] if (p and p[2]) else None for p in pts]
        name = f"{clip}_{fr['frame']:06d}.jpg"
        emit(name, img, fr["t"], tools_px, False)
        if not offs_s:
            continue
        if any(any(pts) and not any(p and p[2] == 2 for p in pts) for pts in tools_px.values()):
            continue  # a tool placed only behind a hand would vanish from the neighbours: skip
        # propagation: only points marked seen are tracked; placed-but-covered points can't be
        # followed by optical flow, so a frame is kept only if every seen point survives and the
        # covered ones are dropped to "unknown" there.
        seen = [(t, i, p) for t, pts in tools_px.items() for i, p in enumerate(pts) if p and p[2] == 2]
        if not seen:
            continue
        P = np.array([p[:2] for _, _, p in seen], np.float32)
        offsets = sorted({int(round(s_ * fps)) * sg for s_ in offs_s for sg in (1, -1)})
        for o, (Q, okm) in propagate(frames, ci0, P, offsets, a.fb_px).items():
            fno = fr["frame"] + o
            if fno in written:
                continue
            # keep the frame only if every tool still has at least 2 of its seen points;
            # points that failed the check become "unknown" (no loss), and the box is
            # completed by moving the lost points with the tool's median shift.
            moved, box_extra, good = {t: [None, None, None] for t in tools_px}, {}, True
            for t in tools_px:
                idx = [j for j, (tt, _, _) in enumerate(seen) if tt == t]
                if not idx:
                    continue
                kept = [j for j in idx if okm[j] and 0 <= Q[j][0] < w and 0 <= Q[j][1] < h]
                if len(kept) < min(2, len(idx)):
                    good = False; break
                shift = np.median([Q[j] - P[j] for j in kept], axis=0)
                for j in idx:
                    i = seen[j][1]
                    if j in kept:
                        moved[t][i] = [float(Q[j][0]), float(Q[j][1]), 2]
                    else:
                        box_extra.setdefault(t, []).append((P[j] + shift).tolist())
            if not good:
                continue
            emit(f"{clip}_{fno:06d}.jpg", frames[ci0 + o], fr["t"] + o / fps, moved, True, box_extra)
            written.add(fno); n_prop += 1
    json.dump(coco, open(ann_path, "w"), indent=1)
    print(f"{clip}: {len(lab['frames'])} frames (+{n_prop} propagated), {n_tools} tool instances -> {out}")


if __name__ == "__main__":
    main()
