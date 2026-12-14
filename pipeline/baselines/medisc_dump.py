"""Run the trained MediSC-style baseline (RTMDet tool detector + HRNet-W32 top-down keypoints) over whole clips and
save our dets format, so graph_eval.py scores it like everything else. Runs in .venv_mmpose (baseline_medisc.bat).

    python pipeline/baselines/medisc_dump.py --work outputs/medisc --split test --out outputs/dets_medisc_test

Per frame (10 per second): detector boxes of each tool class (top --topk, score >= --conf), then HRNet on each
box; candidate = [box score, then x y keypoint-score for the 3 keypoints of that tool].
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "pipeline"))
DET_TO_OURS = {2: "driver", 1: "forceps", 3: "needle"}   # 0-based labels of (Scissors, Tweezers, Needle Holder, Needle)
SLOT = {"driver": 0, "forceps": 1, "needle": 2}


def best_ckpt(d: Path) -> str:
    c = sorted(glob.glob(str(d / "best_*.pth")))
    if not c:
        raise SystemExit(f"no best_*.pth in {d}")
    return c[-1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=str(ROOT / "third_party" / "MediSC_OyeSS"))
    ap.add_argument("--work", default=str(ROOT / "outputs" / "medisc"))
    ap.add_argument("--split", choices=["test", "val"])
    ap.add_argument("--video", nargs="*")
    ap.add_argument("--out", required=True)
    ap.add_argument("--rate", type=float, default=10.0)
    ap.add_argument("--topk", type=int, default=5)
    ap.add_argument("--conf", type=float, default=0.05)
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    from mmdet.apis import inference_detector, init_detector
    from mmpose.apis import inference_topdown, init_model

    if a.split:
        import split as sp
        a.video = [str(v) for c in (sp.TEST if a.split == "test" else sp.VAL)
                   if (ROOT / "data" / "labels" / f"{c}.labels.json").exists() and (v := sp.find_video(c)) is not None]
        print(f"{a.split} clips:", " ".join(Path(v).stem for v in a.video))
    cfg = Path(a.repo) / "Task3" / "configs" / "ours"
    work = Path(a.work)
    det = init_detector(str(cfg / "det.py"), best_ckpt(work / "det"), device=a.device)
    pose = init_model(str(cfg / "pose.py"), best_ckpt(work / "pose"), device=a.device)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    for v in a.video:
        clip = Path(v).stem
        cap = cv2.VideoCapture(v)
        fps = cap.get(cv2.CAP_PROP_FPS) or 29.97
        step = max(1, int(round(fps / a.rate)))
        W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        frames, f, t0 = [], -1, time.time()
        while cap.grab():
            f += 1
            if f % step:
                continue
            ok, img = cap.retrieve()
            if not ok:
                break
            r = inference_detector(det, img).pred_instances
            boxes, scores, labels = r.bboxes.cpu().numpy(), r.scores.cpu().numpy(), r.labels.cpu().numpy()
            keep, tools = [], []
            for lab, tool in DET_TO_OURS.items():
                idx = [i for i in np.argsort(-scores) if labels[i] == lab and scores[i] >= a.conf][: a.topk]
                keep += idx; tools += [tool] * len(idx)
            cand = {}
            if keep:
                res = inference_topdown(pose, img, boxes[keep], bbox_format="xyxy")
                for i, tool, ps in zip(keep, tools, res):
                    kx = ps.pred_instances.keypoints[0]; ks = ps.pred_instances.keypoint_scores[0]
                    s = 3 * SLOT[tool]
                    cand.setdefault(tool, []).append(
                        [round(float(scores[i]), 2)] + [q for j in range(s, s + 3)
                                                        for q in (round(float(kx[j, 0]), 1), round(float(kx[j, 1]), 1), round(float(min(ks[j], 1.0)), 2))])
            frames.append({"f": f, "c": cand})
        json.dump({"clip": clip, "fps": fps, "step": step, "w": W, "h": H, "topk": a.topk,
                   "cand_format": "conf, then x y kpconf for tip joint back", "model": "medisc_rtmdet_hrnet",
                   "frames": frames}, open(out / f"{clip}.dets.json", "w"))
        print(f"{clip}: {len(frames)} frames in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
