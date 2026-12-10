"""SuperSuture MVP: video -> state.json in pad coordinates.

Usage (from the SuperSuture folder):
    python pipeline/extract_state.py --video data/clip.mp4 --out outputs/clip.state.json

Then open the viewer and load the same video + state file.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from supersuture.geometry import apply_h, ellipse, make_pad_frame, project_to_polyline  # noqa: E402
from supersuture.metrics import stitch_metrics  # noqa: E402
from supersuture.phases import PhaseMachine, smooth_phases  # noqa: E402
from supersuture.pad import detect_pad, parse_corners  # noqa: E402
from supersuture.stitches import StitchTracker, detect_candidates, new_thread_mask, register_to_bg  # noqa: E402
from supersuture.tools import make_tool_tracker  # noqa: E402
from supersuture.wounds import detect_wounds, wound_band_mask  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))


def read_frames_at(cap, times, fps):
    out = []
    for t in times:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(t * fps)))
        ok, f = cap.read()
        if ok:
            out.append(f)
    return out


def lab_dist(bgr, lab_ref):
    """Per-pixel Euclidean distance in Lab between an image and a reference (already Lab)."""
    d = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.int16) - lab_ref.astype(np.int16)
    return np.sqrt((d.astype(np.float32) ** 2).sum(axis=2))


def drop_small(mask, min_area):
    n, cc, stats, _ = cv2.connectedComponentsWithStats(mask)
    keep = np.zeros(n, np.uint8)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_area
    return keep[cc]


def r2(a):
    return np.round(np.asarray(a, float), 2).tolist()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fps", type=float, default=10.0, help="analysis frame rate (default 10)")
    ap.add_argument("--start", type=float, default=0.0, help="start time in seconds")
    ap.add_argument("--end", type=float, default=None, help="end time in seconds")
    ap.add_argument("--pad-mm", type=float, default=150.0,
                    help="real length of the pad's long side in mm (default 150, assumed)")
    ap.add_argument("--pad-short-mm", type=float, default=None,
                    help="real length of the pad's short side in mm (default: estimated from the video)")
    ap.add_argument("--pad-corners", type=str, default=None,
                    help="manual pad corners in video pixels 'x,y;x,y;x,y;x,y' (the viewer can give you this)")
    ap.add_argument("--no-hands", action="store_true", help="skip MediaPipe hand tracking")
    ap.add_argument("--tools-model", type=str, default=os.path.join(HERE, "models", "tools.pt"),
                    help="instrument keypoint weights (train_tools.py); colour rule if missing")
    ap.add_argument("--debug-dir", type=str, default=None, help="write debug images here")
    args = ap.parse_args()

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        sys.exit(f"Could not open {args.video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    nframes = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    Hh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    duration = nframes / fps if nframes > 0 else 0
    t0 = max(0.0, args.start)
    if duration <= 0:
        duration = float("inf")
    t1 = min(duration, args.end) if args.end else duration
    print(f"[video] {W}x{Hh} @ {fps:.2f} fps, {duration:.1f}s; analysing {t0:.1f}-{t1:.1f}s at {args.fps} fps")
    dbg = args.debug_dir
    if dbg:
        os.makedirs(dbg, exist_ok=True)

    # 1) clean background. For each pixel take a high percentile over frames
    #    spread across the whole clip: the pad is the brightest thing in its
    #    spot, while hands, instruments and thread are darker and come and go,
    #    so they drop out even if someone rests a hand on the pad most of the time.
    #    (Assumes a light pad, which practice pads almost always are.)
    bg_frames = read_frames_at(cap, np.linspace(t0, max(t0, min(t1, t0 + 3600) - 1.0), 40), fps)
    if not bg_frames:
        sys.exit("Could not read frames from the video")
    bg = np.percentile(np.stack(bg_frames), 85, axis=0).astype(np.uint8)
    del bg_frames

    # 2) pad frame
    if args.pad_corners:
        corners, fills, how = parse_corners(args.pad_corners), False, "manual"
    else:
        det = detect_pad(bg)
        corners, fills, how = det["corners"], det["fills_frame"], "auto"
    pad = make_pad_frame(corners, long_side_mm=args.pad_mm, px_per_mm=4.0, mm_assumed=True, fills_frame=fills,
                         short_side_mm=args.pad_short_mm)
    print(f"[pad] {how}: {pad.width_mm:.0f} x {pad.height_mm:.0f} mm (assumed scale){' — fills frame' if fills else ''}")
    rect_bg = pad.warp(bg)
    ppm = pad.px_per_mm

    # 3) wounds
    wounds, bh_bg = detect_wounds(rect_bg, ppm)
    print(f"[wounds] found {len(wounds)}: " + ", ".join(f"#{w['id']} {w['length_mm']:.0f}mm" for w in wounds))
    band = wound_band_mask(wounds, rect_bg.shape[:2], ppm) if wounds else np.ones(rect_bg.shape[:2], np.uint8)
    band_area = max(int(band.sum()), 1)
    band_small = cv2.resize(band, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_NEAREST)
    # wound-local bins (2 mm along each wound) so a hand resting on one end of
    # the wound doesn't stop us measuring stitches at the other end
    bin_mm = 2.0
    bin_map = np.full(band_small.shape, -1, np.int32)
    bins = []  # (wound_id, s_centre)
    if wounds:
        ys, xs = np.nonzero(band_small)
        P = np.stack([xs, ys], 1).astype(np.float64) * 4 / ppm  # small raster -> mm
        best_d = np.full(len(P), np.inf)
        best_b = np.full(len(P), -1)
        for w in wounds:
            sw, dw, _ = project_to_polyline(P, np.asarray(w["polyline"]))
            nb = int(np.ceil(w["length_mm"] / bin_mm)) + 1
            b = len(bins) + np.clip((sw / bin_mm).astype(int), 0, nb - 1)
            closer = np.abs(dw) < best_d
            best_d[closer], best_b[closer] = np.abs(dw[closer]), b[closer]
            bins += [(w["id"], (k + 0.5) * bin_mm) for k in range(nb)]
        bin_map[ys, xs] = best_b
    nbins = max(len(bins), 1)
    prev_clear = np.zeros(nbins, bool)
    lab_bg = cv2.cvtColor(rect_bg, cv2.COLOR_BGR2LAB)

    # 4) per-frame pass
    hands = None
    if not args.no_hands:
        try:
            from supersuture.hands import HandTracker, ensure_model
            mp_path = ensure_model(os.path.join(HERE, "models", "hand_landmarker.task"))
            if mp_path:
                hands = HandTracker(mp_path)
        except Exception as e:  # noqa: BLE001
            print(f"[hands] disabled: {e}")
    tools = make_tool_tracker(bg, pad, args.tools_model)
    tracker = StitchTracker()
    phases = PhaseMachine(wounds)

    step = max(1, int(round(fps / args.fps)))
    cap.release()
    cap = cv2.VideoCapture(args.video)  # re-open: seeking back after reading near the end is unreliable
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(t0 * fps)))
    fidx = int(round(t0 * fps))
    frames_out = []
    prev_small = None
    last_check = -1e9
    last_quiet_rect = None
    tic = time.time()
    while True:
        ok = cap.grab()
        if not ok:
            break
        t = fidx / fps
        if t > t1:
            break
        if (fidx - int(round(t0 * fps))) % step != 0:
            fidx += 1
            continue
        ok, frame = cap.retrieve()
        fidx += 1
        if not ok:
            break

        rec = {"t": round(t, 3)}
        hand_px = []
        if hands is not None:
            try:
                hs = hands.detect(frame, t * 1000)
            except Exception as e:  # noqa: BLE001
                print(f"[hands] frame {t:.1f}s skipped: {e}")
                hs = []
            rec["hands"] = []
            mmpp = pad.mm_per_px_video()
            for h in hs:
                hand_px.append(h["px"][:, :2])
                mm = apply_h(pad.H, h["px"][:, :2])
                z_mm = -h["px"][:, 2] * mmpp  # + = towards camera
                rec["hands"].append({"side": h["side"], "score": round(h["score"], 2),
                                     "pts": np.round(np.concatenate([mm, z_mm[:, None]], 1), 1).tolist()})
        rec["tools"] = tools.detect(frame, hand_px or None)
        if getattr(tools, "needle", None):
            rec["needle"] = tools.needle

        rect = pad.warp(frame)
        diff = lab_dist(rect, lab_bg)
        # fixed threshold with a capped allowance for exposure drift: a hand that
        # covers most of the pad must not raise the bar until it's invisible
        thr = 22.0 + min(float(np.median(diff)), 12.0)
        # thin things (thread) are removed by the opening; hands/instruments survive
        blobs = cv2.morphologyEx((diff > thr).astype(np.uint8), cv2.MORPH_OPEN, ellipse(int(1.5 * ppm)))
        blobs = drop_small(blobs, int(25 * ppm * ppm))  # knots/stitch blobs are small; hands/tools are not
        occ = float((blobs & band).sum() / band_area)
        small = cv2.resize(rect, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
        if prev_small is not None:
            mv = (lab_dist(small, cv2.cvtColor(prev_small, cv2.COLOR_BGR2LAB)) > 14).astype(np.uint8)
            motion = float((mv & band_small).sum() / max(int(band_small.sum()), 1))
        else:
            motion = 0.0
        prev_small = small
        # which 2 mm stretches of wound are free of hands/tools/motion, two frames running
        busy = cv2.resize(blobs, (band_small.shape[1], band_small.shape[0]), interpolation=cv2.INTER_NEAREST)
        if prev_small is not None and motion > 0:
            busy = busy | mv
        hit = bin_map[(busy > 0) & (bin_map >= 0)]
        clear_now = np.ones(nbins, bool)
        if len(hit):
            clear_now[np.unique(hit)] = False
        # a busy bin also blocks its neighbours within 4 mm (hands cast blur/shadow)
        blocked = ~clear_now
        for k in (1, 2):
            blocked[k:] |= ~clear_now[:-k]
            blocked[:-k] |= ~clear_now[k:]
        clear = ~blocked & prev_clear
        prev_clear = ~blocked
        clear_frac = float(clear.mean()) if bins else 0.0
        quiet = clear_frac >= 0.999
        rec["occ"] = round(occ, 4)
        rec["motion"] = round(motion, 2)
        rec["clear"] = round(clear_frac, 2)
        rec["quiet"] = bool(quiet)

        n_before = tracker.n_confirmed()
        if wounds and clear_frac >= 0.2 and t - last_check >= 0.5:
            last_check = t
            reg = register_to_bg(rect, rect_bg)
            mask = new_thread_mask(reg, rect_bg, bh_bg, ppm)
            ok_bins = {(bins[i][0], int(bins[i][1] // bin_mm)) for i in np.nonzero(clear)[0]}

            def visible(c):  # the whole +-6 mm around the crossing must be clear
                k = int(c["s"] // bin_mm)
                return all((c["wound_id"], j) in ok_bins for j in range(k - 3, k + 4))
            tracker.update(t, [c for c in detect_candidates(mask, wounds, ppm) if visible(c)])
            last_quiet_rect = (reg, mask)
        rec["phase"] = phases.update(t, rec["tools"], n_before, tracker.n_confirmed())
        frames_out.append(rec)
        if len(frames_out) % 200 == 0:
            el = time.time() - tic
            print(f"  t={t:6.1f}s  frames={len(frames_out)}  {len(frames_out) / max(el, 1e-6):.1f} fps")
    cap.release()

    if not np.isfinite(duration):
        duration = t1 = frames_out[-1]["t"] if frames_out else 0.0
    events = smooth_phases(frames_out, phases.events)
    stitches = tracker.finalize()
    wounds_json = [{"id": w["id"], "polyline": r2(w["polyline"]), "length_mm": round(w["length_mm"], 1),
                    "width_mm": round(w["width_mm"], 2)} for w in wounds]
    metrics = stitch_metrics([{**w, "polyline": np.array(w["polyline"])} for w in wounds_json], stitches)
    state = {
        "version": 1,
        "source": {"video": os.path.basename(args.video), "fps": fps, "width": W, "height": Hh,
                   "duration": round(duration, 2), "t0": t0, "t1": round(t1, 2), "analysis_fps": args.fps},
        "pad": pad.to_json(),
        "wounds": wounds_json,
        "stitches": stitches,
        "metrics": metrics,
        "events": events,
        "frames": frames_out,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(state, f, separators=(",", ":"))
    nq = sum(fr["quiet"] for fr in frames_out)
    print(f"[done] {len(frames_out)} frames ({nq} quiet), {len(stitches)} stitches -> {args.out}")

    if dbg:
        _write_debug(dbg, bg, rect_bg, pad, wounds, stitches, last_quiet_rect)
        print(f"[debug] images in {dbg}")


def _write_debug(dbg, bg, rect_bg, pad, wounds, stitches, last_quiet):
    ppm = pad.px_per_mm
    img = bg.copy()
    cv2.polylines(img, [pad.corners_px.astype(np.int32)], True, (60, 40, 220), 3)
    for w in wounds:
        px = apply_h(pad.Hinv, w["polyline"]).astype(np.int32)
        cv2.polylines(img, [px], False, (255, 220, 0), 2)
    for st in stitches:
        a, b = apply_h(pad.Hinv, [st["a"], st["b"]]).astype(int)
        cv2.line(img, tuple(a), tuple(b), (0, 255, 0), 2)
    cv2.imwrite(os.path.join(dbg, "1_background_pad.jpg"), img)
    r = rect_bg.copy()
    for w in wounds:
        cv2.polylines(r, [(w["polyline"] * ppm).astype(np.int32)], False, (255, 220, 0), 2)
    cv2.imwrite(os.path.join(dbg, "2_rectified_wounds.jpg"), r)
    if last_quiet is not None:
        reg, mask = last_quiet
        vis = reg.copy()
        vis[mask > 0] = (0.4 * vis[mask > 0] + 0.6 * np.array([255, 0, 255])).astype(np.uint8)
        for st in stitches:
            a = tuple((np.array(st["a"]) * ppm).astype(int))
            b = tuple((np.array(st["b"]) * ppm).astype(int))
            k = tuple((np.array(st["knot"]) * ppm).astype(int))
            cv2.circle(vis, a, 5, (0, 0, 255), 2)
            cv2.circle(vis, b, 5, (255, 0, 0), 2)
            cv2.circle(vis, k, 4, (0, 255, 255), -1)
            cv2.putText(vis, str(st["id"]), (k[0] + 6, k[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
        cv2.imwrite(os.path.join(dbg, "3_last_quiet_stitches.jpg"), vis)


if __name__ == "__main__":
    main()
