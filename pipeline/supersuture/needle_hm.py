"""Close-up needle finder: heatmap keypoints on full-resolution crops (stage 3).

Weights: pipeline/models/needle_hm.pt, trained by pipeline/needle_hm.py. Own
PyTorch code (torchvision ResNet backbone, BSD), so not AGPL.

Input: a 384 px crop of the current frame plus the difference to the frame
0.1 s earlier (6 channels; motion helps the thin needle stand out, as the
needle moves with the tools). Output: three heatmaps (point, middle, tail) at
1/4 resolution and a "needle in this crop" probability. Crops are cut where
the tracker expects the needle: around the driver tip, the forceps tip and
the last needle position.
"""
from __future__ import annotations

import numpy as np

S = 384          # crop size in source pixels (full resolution)
STRIDE = 4       # heatmap stride


def _torch():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    return torch, nn, F


def build_net(pretrained: bool = True):
    torch, nn, F = _torch()
    import torchvision

    class NeedleNet(nn.Module):
        def __init__(self):
            super().__init__()
            w = None
            if pretrained:
                try:
                    w = torchvision.models.ResNet34_Weights.IMAGENET1K_V1
                except Exception:
                    w = None
            try:
                r = torchvision.models.resnet34(weights=w)
            except Exception:          # no internet for the pretrained weights
                r = torchvision.models.resnet34(weights=None)
            c1 = nn.Conv2d(6, 64, 7, 2, 3, bias=False)
            with torch.no_grad():
                c1.weight[:, :3] = r.conv1.weight
                c1.weight[:, 3:] = r.conv1.weight * 0.5
            self.stem = nn.Sequential(c1, r.bn1, r.relu, r.maxpool)
            self.l1, self.l2, self.l3, self.l4 = r.layer1, r.layer2, r.layer3, r.layer4
            self.lat = nn.ModuleList([nn.Conv2d(c, 128, 1) for c in (64, 128, 256, 512)])
            self.head = nn.Sequential(nn.Conv2d(128, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(inplace=True),
                                      nn.Conv2d(128, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(inplace=True),
                                      nn.Conv2d(128, 3, 1))
            self.head[-1].bias.data.fill_(-4.0)
            self.pres = nn.Linear(512 + 128, 1)

        def forward(self, x):
            c2 = self.l1(self.stem(x)); c3 = self.l2(c2); c4 = self.l3(c3); c5 = self.l4(c4)
            p = self.lat[3](c5)
            for lat, c in ((self.lat[2], c4), (self.lat[1], c3), (self.lat[0], c2)):
                p = F.interpolate(p, size=c.shape[-2:], mode="bilinear", align_corners=False) + lat(c)
            hm = self.head(p)                                  # (B, 3, S/4, S/4) logits
            g = torch.cat([c5.mean((2, 3)), p.amax((2, 3))], 1)
            return hm, self.pres(g).squeeze(1)

    return NeedleNet()


MEAN = np.array([0.485, 0.456, 0.406], np.float32) * 255
STD = np.array([0.229, 0.224, 0.225], np.float32) * 255


def to_input(cur_bgr: np.ndarray, prev_bgr: np.ndarray | None) -> np.ndarray:
    """(S,S,3) uint8 BGR crops -> (6,S,S) float32: normalised RGB + frame difference (zeros if no previous frame)."""
    rgb = cur_bgr[..., ::-1].astype(np.float32)
    a = (rgb - MEAN) / STD
    if prev_bgr is None:
        d = np.zeros_like(a)
    else:
        d = (rgb - prev_bgr[..., ::-1].astype(np.float32)) / 64.0
    return np.concatenate([a, d], 2).transpose(2, 0, 1).copy()


def decode(hm: np.ndarray):
    """(3,h,w) probabilities -> list of (x, y, peak) in crop pixels, sub-pixel by a 3x3 weighted mean."""
    out = []
    for c in hm:
        i = int(np.argmax(c)); y, x = divmod(i, c.shape[1])
        y0, y1, x0, x1 = max(0, y - 1), min(c.shape[0], y + 2), max(0, x - 1), min(c.shape[1], x + 2)
        w = c[y0:y1, x0:x1]; ys, xs = np.mgrid[y0:y1, x0:x1]
        sx, sy = (w * xs).sum() / max(w.sum(), 1e-6), (w * ys).sum() / max(w.sum(), 1e-6)
        out.append(((sx + 0.5) * STRIDE - 0.5, (sy + 0.5) * STRIDE - 0.5, float(c[y, x])))
    return out


def crop_xy(W, H, cx, cy):
    return int(np.clip(round(cx - S / 2), 0, max(0, W - S))), int(np.clip(round(cy - S / 2), 0, max(0, H - S)))


class NeedleHM:
    def __init__(self, weights: str, device: str | None = None):
        torch, _, _ = _torch()
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.net = build_net(pretrained=False)
        ck = torch.load(weights, map_location="cpu")
        self.net.load_state_dict(ck["model"] if "model" in ck else ck)
        self.net.to(self.device).eval()

    def find(self, frame, prev, centres, min_kp: float = 0.1):
        """centres: crop centres (x, y) in frame pixels. Returns (presence, [(x, y, kpconf) x3]) of the
        most confident crop, or None."""
        if not centres:
            return None
        H, W = frame.shape[:2]
        xs, origins = [], []
        for cx, cy in centres:
            x0, y0 = crop_xy(W, H, cx, cy)
            c = frame[y0:y0 + S, x0:x0 + S]
            if c.shape[:2] != (S, S):
                continue
            p = prev[y0:y0 + S, x0:x0 + S] if prev is not None else None
            xs.append(to_input(c, p)); origins.append((x0, y0))
        if not xs:
            return None
        torch = self.torch
        with torch.no_grad():
            hm, pres = self.net(torch.from_numpy(np.stack(xs)).to(self.device))
            hm = torch.sigmoid(hm).cpu().numpy(); pres = torch.sigmoid(pres).cpu().numpy()
        i = int(np.argmax(pres))
        x0, y0 = origins[i]
        pts = [(x + x0, y + y0, k if k >= min_kp else 0.0) for x, y, k in decode(hm[i])]
        return float(pres[i]), pts
