"""Run a trained Jmees KPNet (OSS 2025 Task 3 winner) over whole clips and save its output in our dets format,
so graph_eval.py / hota_kp.py score it exactly like our detector (per-frame, Kalman, RTS, SutureGraph).

    python pipeline/baselines/jmees_dump.py --repo third_party/oss25_sol --ckpt outputs/jmees/finetune/best.pt \
        --split test --out outputs/dets_jmees_test

Input building and decoding are theirs (oss25.Task_C: resize to 540x960, Farneback flow + frame difference to
the previous video frame, timm mean/std, refine_coords_sigmoid_fast for the keypoint, 3-way visibility softmax).
Their submission ran the detector frame by frame with no tracking, which is our "per-frame" row.

Mapped back: needle_holder -> driver, tweezers -> forceps, needle slot 1 (slot 2 = a second candidate) -> needle.
Candidate 1 per tool = their decode; kpconf = P(not out of frame), conf = mean kpconf over the 3 points.
Candidates 2..topk = the next heatmap peaks per channel (for the trackers' max-mixture association only;
candidate 1 alone is their published output).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "pipeline"))
CH = {"driver": [18, 19, 20], "forceps": [15, 16, 17], "needle": [21, 22, 23], "needle2": [24, 25, 26]}


def r1(v):
    return round(float(v), 1)


def r2(v):
    return round(float(v), 2)


def peaks(prob, k: int, rad: int):
    """top-k local maxima of a (C,H,W) torch prob map -> (C,k) values, (C,k,2) xy (heatmap px)."""
    import torch
    import torch.nn.functional as F
    mx = F.max_pool2d(prob[None], 2 * rad + 1, stride=1, padding=rad)[0]
    keep = prob * (prob == mx)
    C, H, W = prob.shape
    v, idx = keep.reshape(C, -1).topk(k, dim=-1)
    xy = torch.stack([(idx % W).float(), (idx // W).float()], -1)
    return v.cpu().numpy(), xy.cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=str(ROOT / "third_party" / "oss25_sol"))
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--split", choices=["test", "val"])
    ap.add_argument("--video", nargs="*")
    ap.add_argument("--out", required=True)
    ap.add_argument("--image-size", default="540,960")
    ap.add_argument("--rate", type=float, default=10.0)
    ap.add_argument("--topk", type=int, default=5)
    ap.add_argument("--peak-radius", type=int, default=15, help="heatmap px between extra candidates")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--encoder", default="convnext_large_mlp.clip_laion2b_soup_ft_in12k_in1k_384")
    a = ap.parse_args()

    sys.path.insert(0, str((Path(a.repo) / "src").resolve()))
    import timm
    import torch
    from oss25.Task_C import compute_flow_pair, parse_hw, refine_coords_sigmoid_fast
    from oss25.models.kpnet import KPNet

    if a.split:
        import split as sp
        a.video = [str(v) for c in (sp.TEST if a.split == "test" else sp.VAL)
                   if (ROOT / "data" / "labels" / f"{c}.labels.json").exists() and (v := sp.find_video(c)) is not None]
        print(f"{a.split} clips:", " ".join(Path(v).stem for v in a.video))
    dev = torch.device(a.device if torch.cuda.is_available() else "cpu")
    ih, iw = parse_hw(a.image_size)
    sd = torch.load(a.ckpt, map_location="cpu")
    wts = sd["model"] if isinstance(sd, dict) and "model" in sd else sd
    in_ch = next(v.shape[1] for k, v in wts.items() if k.endswith(("stem_0.weight", "stem.conv.weight")))
    model = KPNet(encoder_name=a.encoder, image_size=(ih, iw), heatmap_size=(ih, iw), in_chans=in_ch)   # their training forces heatmap = image
    missing = model.load_state_dict(wts, strict=False)
    if missing.missing_keys:
        print("warning: missing keys", missing.missing_keys[:5])
    model = model.to(dev).eval()
    cfg = timm.data.resolve_model_data_config(model.encoder)
    mean = torch.tensor(cfg.get("mean", (0.5,) * 3), dtype=torch.float32, device=dev).view(1, 3, 1, 1)
    std = torch.tensor(cfg.get("std", (0.5,) * 3), dtype=torch.float32, device=dev).view(1, 3, 1, 1)

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    for v in a.video:
        clip = Path(v).stem
        cap = cv2.VideoCapture(v)
        fps = cap.get(cv2.CAP_PROP_FPS) or 29.97
        step = max(1, int(round(fps / a.rate)))
        W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        sx, sy = W / iw, H / ih
        frames, f, prev, t0 = [], -1, None, time.time()
        while True:
            if not cap.grab():
                break
            f += 1
            if (f + 1) % step and f % step:      # only the analysed frames and the frame before each
                continue
            ok, img = cap.retrieve()
            if not ok:
                break
            cur = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), (iw, ih), interpolation=cv2.INTER_CUBIC)
            if f % step:
                prev = cur; continue
            flow, fg = compute_flow_pair(prev if prev is not None else cur, cur, 1)
            x = torch.from_numpy(cur).to(dev).permute(2, 0, 1)[None].float().div_(255.0)
            x = torch.cat([(x - mean) / std, torch.from_numpy(flow)[None].to(dev), torch.from_numpy(fg)[None].to(dev)], 1)
            if in_ch == 3:
                x = x[:, :3]
            with torch.inference_mode():
                hm, vl = model(x)
            hm = hm.float()
            xy0, _ = refine_coords_sigmoid_fast(hm)
            xy0 = xy0[0].cpu().numpy()
            p_in = 1.0 - vl.softmax(-1)[0, :, 0].float().cpu().numpy()
            pv, pxy = peaks(hm[0].sigmoid(), a.topk, a.peak_radius)
            cand = {}
            for tool, chs in CH.items():
                kc = [p_in[c] for c in chs]
                conf = float(np.mean(kc))
                c1 = [r2(conf)] + [q for c, k in zip(chs, kc) for q in (r1(xy0[c, 0] * sx), r1(xy0[c, 1] * sy), r2(k))]
                cs = [c1]
                for j in range(1, a.topk if tool != "needle2" else 0):
                    rel = [pv[c, j] / max(pv[c, 0], 1e-6) for c in chs]
                    cs.append([r2(conf * np.mean(rel))] + [q for c, k, rr in zip(chs, kc, rel)
                                                          for q in (r1(pxy[c, j, 0] * sx), r1(pxy[c, j, 1] * sy), r2(k * rr))])
                cand[tool] = cs
            cand["needle"] = cand["needle"][:1] + cand.pop("needle2") + cand["needle"][1:]
            cand["needle"] = cand["needle"][: a.topk]
            frames.append({"f": f, "c": cand})
            prev = cur
        json.dump({"clip": clip, "fps": fps, "step": step, "w": W, "h": H, "topk": a.topk,
                   "cand_format": "conf, then x y kpconf for tip joint back", "model": "jmees_kpnet",
                   "frames": frames}, open(out / f"{clip}.dets.json", "w"))
        print(f"{clip}: {len(frames)} frames in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
