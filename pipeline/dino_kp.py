"""DINOv3 heatmap keypoint detector (our own code, no Ultralytics / AGPL).

    python pipeline/dino_kp.py --train  [--data datasets/tools --val datasets/tools_val]
    python pipeline/dino_kp.py --dump --split test --out outputs/dets_dino_test

Backbone: DINOv3 ViT-B/16 (timm vit_base_patch16_dinov3.lvd1689m, DINOv3 licence: research + commercial allowed,
attribution). The first --freeze blocks stay frozen, the rest is fine-tuned at a low learning rate.
Head: features of 4 ViT blocks (stride 16) -> small conv decoder -> 9 heatmaps at stride 4
(tip/joint/back of driver, forceps, needle point/middle/tail). One instance per tool and frame, so no boxes:
each heatmap's peaks are that keypoint's candidates. Hidden-but-placed points (Shift labels) are trained as
positives, i.e. amodal. Loss: CenterNet focal loss on Gaussian targets (sigma 2 heatmap px = 8 px at 1280).

Training data = the same COCO sets our YOLO detector and the baselines train on (build_datasets.py output).
Model selection on datasets/tools_val (the 4 val students), never on test.
Output of --dump: our dets format (graph_eval.py / hota_kp.py): per tool up to --topk candidates.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
TOOLS = ["driver", "forceps", "needle"]
NK = 9
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


# ---------------------------------------------------------------- data
def load_coco(d: Path):
    coco = json.load(open(d / "annotations.json"))
    cats = {c["id"]: c["name"] for c in coco["categories"]}
    kps = {im["id"]: np.zeros((NK, 3), np.float32) for im in coco["images"]}
    for an in coco["annotations"]:
        t = cats[an["category_id"]]
        if t not in TOOLS:
            continue
        s = 3 * TOOLS.index(t)
        kps[an["image_id"]][s:s + 3] = np.array(an["keypoints"], np.float32).reshape(3, 3)
    return [(str(d / "images" / im["file_name"]), kps[im["id"]]) for im in coco["images"]]


class KPData(torch.utils.data.Dataset):
    def __init__(self, items, size, train: bool, sigma: float = 2.0):
        self.items, (self.W, self.H), self.train, self.sigma = items, size, train, sigma

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, kp = self.items[i]
        img = cv2.imread(path)
        h0, w0 = img.shape[:2]
        sx, sy = self.W / w0, self.H / h0
        A = np.array([[sx, 0, 0], [0, sy, 0]], np.float32)
        if self.train:      # random scale / rotation / shift around the image centre
            s = random.uniform(0.75, 1.3); r = random.uniform(-12, 12)
            M = cv2.getRotationMatrix2D((self.W / 2, self.H / 2), r, s)
            M[:, 2] += [random.uniform(-0.12, 0.12) * self.W, random.uniform(-0.12, 0.12) * self.H]
            A = M @ np.vstack([A, [0, 0, 1]])
        im = cv2.warpAffine(img, A, (self.W, self.H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        if self.train:
            hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV).astype(np.float32)
            hsv[..., 0] = (hsv[..., 0] + random.uniform(-6, 6)) % 180
            hsv[..., 1] *= random.uniform(0.7, 1.3); hsv[..., 2] *= random.uniform(0.7, 1.3)
            im = cv2.cvtColor(np.clip(hsv, 0, 255).astype(np.uint8), cv2.COLOR_HSV2BGR)
            if random.random() < 0.25:     # motion blur, the main failure mode on fast tools
                k = random.choice([5, 7, 9]); ker = np.zeros((k, k), np.float32)
                ker[k // 2] = 1.0 / k
                ker = cv2.warpAffine(ker, cv2.getRotationMatrix2D((k / 2 - .5, k / 2 - .5), random.uniform(0, 180), 1), (k, k))
                im = cv2.filter2D(im, -1, ker / max(ker.sum(), 1e-6))
        x = torch.from_numpy(((im[..., ::-1].astype(np.float32) / 255 - MEAN) / STD).transpose(2, 0, 1).copy())
        hw, hh = self.W // 4, self.H // 4
        hm = np.zeros((NK, hh, hw), np.float32)
        ys, xs = np.mgrid[0:hh, 0:hw]
        pts = np.zeros((NK, 3), np.float32)
        for k in range(NK):
            if kp[k, 2] <= 0:
                continue
            p = A @ np.array([kp[k, 0], kp[k, 1], 1.0])
            pts[k] = [p[0], p[1], kp[k, 2]]
            cx, cy = p[0] / 4, p[1] / 4
            if 0 <= cx < hw and 0 <= cy < hh:
                hm[k] = np.exp(-((xs - cx) ** 2 + (ys - cy) ** 2) / (2 * self.sigma ** 2))
        return x, torch.from_numpy(hm), torch.from_numpy(pts)


# ---------------------------------------------------------------- model
class DinoKP(nn.Module):
    def __init__(self, backbone="vit_base_patch16_dinov3.lvd1689m", pretrained=True, freeze=4, layers=(2, 5, 8, 11)):
        super().__init__()
        import timm
        self.vit = timm.create_model(backbone, pretrained=pretrained, dynamic_img_size=True, num_classes=0)
        n = len(self.vit.blocks)
        self.layers = [l if l < n else n - 1 for l in layers]
        C = self.vit.embed_dim
        self.lat = nn.ModuleList([nn.Conv2d(C, 128, 1) for _ in self.layers])
        def blk(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.GELU())
        self.fuse = blk(128 * len(self.layers), 256)
        self.up1 = blk(256, 128); self.up2 = blk(128, 64)
        self.out = nn.Conv2d(64, NK, 1)
        nn.init.constant_(self.out.bias, -4.6)          # start at p = 0.01 (CenterNet init)
        for p in self.vit.patch_embed.parameters():
            p.requires_grad = False
        for b in self.vit.blocks[:freeze]:
            for p in b.parameters():
                p.requires_grad = False

    def forward(self, x):
        fs = self.vit.forward_intermediates(x, indices=self.layers, output_fmt="NCHW", intermediates_only=True)
        y = self.fuse(torch.cat([l(f) for l, f in zip(self.lat, fs)], 1))
        y = self.up1(F.interpolate(y, scale_factor=2, mode="bilinear", align_corners=False))
        y = self.up2(F.interpolate(y, scale_factor=2, mode="bilinear", align_corners=False))
        return self.out(y)                                 # logits, stride 4


def focal(logits, gt, a=2.0, b=4.0):
    p = logits.float().sigmoid().clamp(1e-4, 1 - 1e-4)
    pos = gt.ge(0.99).float()
    lp = -torch.log(p) * (1 - p) ** a * pos
    ln = -torch.log(1 - p) * p ** a * (1 - gt) ** b * (1 - pos)
    return (lp.sum() + ln.sum()) / pos.sum().clamp(min=1)


def peaks(prob, k=5, rad=3):
    """prob (C,H,W) -> values (C,k), xy (C,k,2) in heatmap px with 3x3 weighted sub-pixel refinement."""
    C, H, W = prob.shape
    mx = F.max_pool2d(prob[None], 2 * rad + 1, stride=1, padding=rad)[0]
    v, idx = (prob * (prob == mx)).reshape(C, -1).topk(k, -1)
    x0, y0 = idx % W, idx // W
    flat = F.pad(prob, (1, 1, 1, 1)).reshape(C, -1)
    ox = torch.zeros_like(v); oy = torch.zeros_like(v); ws = torch.zeros_like(v)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            w = flat.gather(1, (y0 + 1 + dy) * (W + 2) + (x0 + 1 + dx))
            ox += w * dx; oy += w * dy; ws += w
    return v, torch.stack([x0 + ox / ws.clamp(min=1e-6), y0 + oy / ws.clamp(min=1e-6)], -1)


# ---------------------------------------------------------------- train / eval
@torch.no_grad()
def evaluate(model, loader, dev, amp):
    model.eval(); errs = [[] for _ in range(NK)]; hits = 0; n = 0
    for x, _, pts in loader:
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp):
            lg = model(x.to(dev))
        pr = lg.float().sigmoid()
        for b in range(x.shape[0]):
            v, xy = peaks(pr[b], 1)
            for k in range(NK):
                if pts[b, k, 2] > 0:
                    e = float(torch.dist(xy[k, 0] * 4, pts[b, k, :2].to(dev)))
                    errs[k].append(e); n += 1; hits += (e <= 20 and v[k, 0] >= 0.1)
    med = [float(np.median(e)) if e else float("nan") for e in errs]
    return hits / max(n, 1), med


def train(a):
    dev = torch.device(a.device if torch.cuda.is_available() or a.device == "cpu" else "cpu")
    amp = dev.type == "cuda"
    size = tuple(int(s) for s in a.size.split("x"))
    tr = sum((load_coco(Path(d)) for d in a.data), [])
    va = load_coco(Path(a.val)) if a.val and (Path(a.val) / "annotations.json").exists() else []
    print(f"train {len(tr)} frames, val {len(va)} frames, input {size[0]}x{size[1]}")
    dl = torch.utils.data.DataLoader(KPData(tr, size, True), a.batch, shuffle=True, num_workers=a.workers,
                                     drop_last=True, persistent_workers=a.workers > 0)
    dv = torch.utils.data.DataLoader(KPData(va, size, False), a.batch, num_workers=a.workers) if va else None
    model = DinoKP(a.backbone, not a.no_pretrained, a.freeze).to(dev)
    if a.grad_ckpt:
        model.vit.set_grad_checkpointing(True)
    bb = [p for p in model.vit.parameters() if p.requires_grad]
    hd = [p for n, p in model.named_parameters() if not n.startswith("vit.")]
    opt = torch.optim.AdamW([{"params": bb, "lr": a.lr_backbone}, {"params": hd, "lr": a.lr}], weight_decay=0.05)
    steps = a.epochs * len(dl); warm = min(500, steps // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / max(warm, 1)) * 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps)))
    out = Path(a.weights); out.parent.mkdir(parents=True, exist_ok=True)
    best = -1.0; t0 = time.time()
    for ep in range(1, a.epochs + 1):
        model.train(); tot = 0.0
        for x, hm, _ in dl:
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp):
                lg = model(x.to(dev, non_blocking=True))
            loss = focal(lg, hm.to(dev, non_blocking=True))
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step(); sched.step(); tot += float(loss.detach())
        msg = f"epoch {ep}/{a.epochs} loss {tot / len(dl):.3f}  {time.time() - t0:.0f}s"
        if dv is not None and (ep % a.val_every == 0 or ep == a.epochs):
            pck, med = evaluate(model, dv, dev, amp)
            msg += f"  val PCK@20px {pck:.3f}  median px driver {med[0]:.0f}/{med[1]:.0f}/{med[2]:.0f} " \
                   f"forceps {med[3]:.0f}/{med[4]:.0f}/{med[5]:.0f} needle {med[6]:.0f}"
            if pck > best:
                best = pck; torch.save({"model": model.state_dict(), "backbone": a.backbone, "size": a.size, "epoch": ep}, out)
                msg += "  (best, saved)"
        elif dv is None:
            torch.save({"model": model.state_dict(), "backbone": a.backbone, "size": a.size, "epoch": ep}, out)
        print(msg, flush=True)
    print(f"done, best val PCK@20px {best:.3f} -> {out}")


# ---------------------------------------------------------------- inference
class DinoDetector:
    def __init__(self, weights, device="cuda", pretrained_shape_only=True):
        ck = torch.load(weights, map_location="cpu")
        self.dev = torch.device(device if torch.cuda.is_available() or device == "cpu" else "cpu")
        self.model = DinoKP(ck["backbone"], pretrained=False).to(self.dev).eval()
        self.model.load_state_dict(ck["model"])
        self.W, self.H = (int(s) for s in ck["size"].split("x"))

    @torch.no_grad()
    def __call__(self, img, k=5):
        h0, w0 = img.shape[:2]
        im = cv2.resize(img, (self.W, self.H), interpolation=cv2.INTER_AREA)
        x = torch.from_numpy(((im[..., ::-1].astype(np.float32) / 255 - MEAN) / STD).transpose(2, 0, 1).copy())[None].to(self.dev)
        with torch.autocast(self.dev.type, dtype=torch.bfloat16, enabled=self.dev.type == "cuda"):
            lg = self.model(x)
        v, xy = peaks(lg[0].float().sigmoid(), k)
        xy = xy.cpu().numpy() * 4; xy[..., 0] *= w0 / self.W; xy[..., 1] *= h0 / self.H
        return v.cpu().numpy(), xy


def dump(a):
    import split as sp
    vids = a.video or [str(v) for c in (sp.TEST if a.split == "test" else sp.VAL)
                       if (ROOT / "data" / "labels" / f"{c}.labels.json").exists() and (v := sp.find_video(c)) is not None]
    det = DinoDetector(a.weights, a.device)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    r1 = lambda q: round(float(q), 1); r2 = lambda q: round(float(q), 2)
    for v in vids:
        clip = Path(v).stem; cap = cv2.VideoCapture(v)
        fps = cap.get(cv2.CAP_PROP_FPS) or 29.97; step = max(1, int(round(fps / a.rate)))
        W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        frames, f, t0 = [], -1, time.time()
        while cap.grab():
            f += 1
            if f % step:
                continue
            ok, img = cap.retrieve()
            if not ok:
                break
            val, xy = det(img, a.topk)
            cand = {}
            for ti, tool in enumerate(TOOLS):
                ch = [3 * ti, 3 * ti + 1, 3 * ti + 2]
                cs = []
                for j in range(a.topk):        # candidate j = j-th peak of each of the 3 keypoints
                    conf = float(np.mean([val[c, j] for c in ch]))
                    if j and conf < a.conf:
                        break
                    cs.append([r2(conf)] + [q for c in ch for q in (r1(xy[c, j, 0]), r1(xy[c, j, 1]), r2(val[c, j]))])
                cand[tool] = cs
            frames.append({"f": f, "c": cand})
        json.dump({"clip": clip, "fps": fps, "step": step, "w": W, "h": H, "topk": a.topk,
                   "cand_format": "conf, then x y kpconf for tip joint back", "model": "dinov3_kp",
                   "frames": frames}, open(out / f"{clip}.dets.json", "w"))
        print(f"{clip}: {len(frames)} frames in {time.time() - t0:.0f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", action="store_true"); ap.add_argument("--dump", action="store_true")
    ap.add_argument("--data", nargs="+", default=[str(ROOT / "datasets" / "tools")])
    ap.add_argument("--val", default=str(ROOT / "datasets" / "tools_val"))
    ap.add_argument("--weights", default=str(HERE / "models" / "dino_kp.pt"))
    ap.add_argument("--backbone", default="vit_base_patch16_dinov3.lvd1689m")
    ap.add_argument("--no-pretrained", action="store_true", help="random init (smoke tests only)")
    ap.add_argument("--size", default="1280x720", help="input WxH, multiples of 16")
    ap.add_argument("--freeze", type=int, default=4, help="ViT blocks kept frozen (0 = fine-tune all)")
    ap.add_argument("--epochs", type=int, default=60); ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--lr-backbone", type=float, default=2e-5)
    ap.add_argument("--workers", type=int, default=4); ap.add_argument("--val-every", type=int, default=5)
    ap.add_argument("--grad-ckpt", action="store_true", help="less GPU memory, ~30%% slower")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--split", choices=["test", "val"], default="test"); ap.add_argument("--video", nargs="*")
    ap.add_argument("--out", default=str(ROOT / "outputs" / "dets_dino"))
    ap.add_argument("--rate", type=float, default=10.0); ap.add_argument("--topk", type=int, default=5)
    ap.add_argument("--conf", type=float, default=0.05)
    a = ap.parse_args()
    if a.train:
        train(a)
    if a.dump:
        dump(a)


if __name__ == "__main__":
    main()
