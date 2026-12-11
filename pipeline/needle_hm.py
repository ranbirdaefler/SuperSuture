"""Build, train and score the close-up needle heatmap model (stage 3).

    python pipeline/needle_hm.py --build                 (crops from data/labels + videos; OpenCV only)
    python pipeline/needle_hm.py --train --device 0      (needs torch; writes pipeline/models/needle_hm.pt)
    python pipeline/needle_hm.py --eval                  (test clips, crops at the labelled tool tips)

Crops: 448 px at full resolution (training cuts a random 384 window from them
for translation jitter), centred on the labelled driver tip, forceps tip and
needle centre with ~50 px jitter, i.e. where the tracker will look. With each
crop goes the same window 0.1 s (3 frames) earlier, for the motion channel.
A crop is positive when a labelled needle point lies inside it; frames with
no needle labelled give negatives. Test clips (videos directly in data/) are
never used for training; aix_B36R is held out for validation.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import sys
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from supersuture.needle_hm import S, STRIDE  # noqa: E402

B = 448                    # stored crop size
POOL = Path(os.environ.get("SUPERSUTURE_POOL", Path.home() / "SuperSutureData" / "pool"))
TEST = ["aix_A31H", "aix_C56Y", "aix_A40E", "aix_B12G"]


def find_video(clip):
    for p in (ROOT / "data" / "train" / f"{clip}.mp4", POOL / f"{clip}.mp4", ROOT / "data" / f"{clip}.mp4"):
        if p.exists():
            return p
    return None


def read_pair(cap, f, lag=3):
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, f - lag))
    ok, prev = cap.read()
    for _ in range(lag - 1):
        cap.grab()
    ok2, cur = cap.read()
    return (cur, prev) if ok and ok2 else (None, None)


def tool_tip(tools, n):
    p = (tools.get(n) or [None])[0]
    return (p[0], p[1]) if p and p[2] else None


# ---------------------------------------------------------------- build
def build(a):
    rng = random.Random(0)
    out = Path(a.out); shutil.rmtree(out, ignore_errors=True)
    (out / "img").mkdir(parents=True)
    ann = {"train": [], "val": []}
    for lab_p in sorted((ROOT / "data" / "labels").glob("*.labels.json")):
        clip = lab_p.name[: -len(".labels.json")]
        if clip in TEST:
            continue
        vid = find_video(clip)
        if vid is None or vid.parent == ROOT / "data":
            continue
        split = "val" if clip in a.val else "train"
        lab = json.load(open(lab_p)); cap = cv2.VideoCapture(str(vid))
        W, H = int(cap.get(3)), int(cap.get(4))
        npos = nneg = 0
        for fr in lab["frames"]:
            tools = fr["tools"]; sc = W / fr.get("w", W)
            nd = tools.get("needle") or [None, None, None]
            has_pos = any(p and p[2] for p in nd)
            explicitly_none = nd and all(p is not None and not p[2] for p in nd)   # T pressed: no needle in view
            if not has_pos and not explicitly_none:
                continue                                   # needle never clicked, or only marked unknown (X): skip
            centres = [tool_tip(tools, "driver"), tool_tip(tools, "forceps")]
            if has_pos:
                xy = np.array([[p[0], p[1]] for p in nd if p and p[2]]); centres.append(tuple(xy.mean(0)))
            elif rng.random() > a.neg_rate:
                continue
            centres = [c for c in centres if c is not None]
            if not centres:
                continue
            cur, prev = read_pair(cap, fr["frame"])
            if cur is None:
                continue
            for k, (cx, cy) in enumerate(centres):
                cx, cy = cx * sc + rng.gauss(0, 50), cy * sc + rng.gauss(0, 50)
                x0 = int(np.clip(round(cx - B / 2), 0, W - B)); y0 = int(np.clip(round(cy - B / 2), 0, H - B))
                kps = []
                for p in nd:
                    if p and p[2]:
                        kps.append([round(p[0] * sc - x0, 1), round(p[1] * sc - y0, 1), int(p[2])])
                    else:
                        kps.append([0, 0, 0])
                inside = any(v and 8 <= x < B - 8 and 8 <= y < B - 8 for x, y, v in kps)
                if has_pos and not inside:
                    # the needle is just outside this crop: an unclear case, skip rather than call it absent
                    if any(v and -40 < x < B + 40 and -40 < y < B + 40 for x, y, v in kps):
                        continue
                name = f"{clip}_{fr['frame']:06d}_{k}"
                cv2.imwrite(str(out / "img" / f"{name}.jpg"), cur[y0:y0 + B, x0:x0 + B], [cv2.IMWRITE_JPEG_QUALITY, 94])
                cv2.imwrite(str(out / "img" / f"{name}_p.jpg"), prev[y0:y0 + B, x0:x0 + B], [cv2.IMWRITE_JPEG_QUALITY, 94])
                ann[split].append({"name": name, "present": bool(has_pos and inside), "kps": kps if inside else [[0, 0, 0]] * 3})
                npos += bool(has_pos and inside); nneg += not (has_pos and inside)
        print(f"{clip}: {npos} needle crops, {nneg} without ({split})")
    json.dump(ann, open(out / "annotations.json", "w"))
    for sp in ann:
        print(f"{sp}: {len(ann[sp])} crops, {sum(x['present'] for x in ann[sp])} with a needle")


# ---------------------------------------------------------------- train
try:
    import torch
    _Base = torch.utils.data.Dataset
except ImportError:          # building crops needs only OpenCV
    torch, _Base = None, object


class NeedleCrops(_Base):
    """module level so DataLoader workers can pickle it on Windows"""

    def __init__(self, root, items, train):
        self.root, self.items, self.train = Path(root), items, train

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        from supersuture.needle_hm import to_input
        hs = S // STRIDE
        it, root, train = self.items[i], self.root, self.train
        cur = cv2.imread(str(root / "img" / f"{it['name']}.jpg")); prev = cv2.imread(str(root / "img" / f"{it['name']}_p.jpg"))
        if train:
            ox, oy = random.randint(0, B - S), random.randint(0, B - S)
        else:
            ox = oy = (B - S) // 2
        cur, prev = cur[oy:oy + S, ox:ox + S], prev[oy:oy + S, ox:ox + S]
        kps = np.array(it["kps"], float); kps[:, 0] -= ox; kps[:, 1] -= oy
        if train:
            if random.random() < 0.5:
                cur, prev = cur[:, ::-1], prev[:, ::-1]; kps[:, 0] = S - 1 - kps[:, 0]
            if random.random() < 0.5:
                cur, prev = cur[::-1], prev[::-1]; kps[:, 1] = S - 1 - kps[:, 1]
            if random.random() < 0.5:
                cur, prev = cur.transpose(1, 0, 2), prev.transpose(1, 0, 2); kps[:, :2] = kps[:, [1, 0]]
            g = random.uniform(0.7, 1.3); b = random.uniform(-25, 25)
            cur = np.clip(cur.astype(np.float32) * g + b, 0, 255).astype(np.uint8)
            prev = np.clip(prev.astype(np.float32) * g + b, 0, 255).astype(np.uint8)
            if random.random() < 0.2:
                k = random.choice([3, 5]); cur = cv2.GaussianBlur(cur, (k, k), 0); prev = cv2.GaussianBlur(prev, (k, k), 0)
            if random.random() < 0.3:
                prev = None                                   # also works without a previous frame
        x = to_input(np.ascontiguousarray(cur), None if prev is None else np.ascontiguousarray(prev))
        tgt = np.zeros((3, hs, hs), np.float32); msk = np.ones(3, np.float32)
        present = it["present"]
        if present:
            ys, xs = np.mgrid[0:hs, 0:hs]
            for c in range(3):
                x_, y_, v = kps[c]
                if not v or not (0 <= x_ < S and 0 <= y_ < S):
                    msk[c] = 0; continue
                hx, hy = (x_ + 0.5) / STRIDE - 0.5, (y_ + 0.5) / STRIDE - 0.5
                tgt[c] = np.exp(-((xs - hx) ** 2 + (ys - hy) ** 2) / (2 * 1.5 ** 2))
                tgt[c, int(round(np.clip(hy, 0, hs - 1))), int(round(np.clip(hx, 0, hs - 1)))] = 1.0
            if msk.sum() == 0:
                present = False; msk[:] = 1   # all needle points left this window: it is a negative here
        return (torch.from_numpy(x), torch.from_numpy(tgt), torch.from_numpy(msk),
                torch.tensor(float(present)), torch.from_numpy(kps.astype(np.float32)))


def make_dataset(root, items, train):
    return NeedleCrops(root, items, train)


def focal(logits, tgt, msk):
    p = torch.sigmoid(logits).clamp(1e-4, 1 - 1e-4)
    m = msk[:, :, None, None]
    pos = (tgt == 1).float() * m
    neg = (1 - pos) * m
    lp = -((1 - p) ** 2) * torch.log(p) * pos
    ln = -((1 - tgt) ** 4) * (p ** 2) * torch.log(1 - p) * neg
    return (lp.sum() + ln.sum()) / pos.sum().clamp(min=1)


def evaluate(net, dl, dev):
    import torch
    from supersuture.needle_hm import decode
    net.eval(); tp = fn = fp = tn = 0; errs = []
    with torch.no_grad():
        for x, tgt, msk, pres, kps in dl:
            kps, msk, pres = kps.numpy(), msk.numpy(), pres.numpy()
            hm, pl = net(x.to(dev))
            hm = torch.sigmoid(hm).cpu().numpy(); pp = torch.sigmoid(pl).cpu().numpy()
            for i in range(len(pp)):
                yes = pp[i] >= 0.5
                if pres[i] > 0.5:
                    tp += yes; fn += not yes
                    if yes:
                        for c, (x_, y_, _) in enumerate(decode(hm[i])):
                            if msk[i, c] > 0:
                                errs.append(float(np.hypot(x_ - kps[i, c, 0], y_ - kps[i, c, 1])))
                else:
                    fp += yes; tn += not yes
    net.train()
    return dict(found=tp / max(1, tp + fn), false_alarm=fp / max(1, fp + tn),
                err=float(np.median(errs)) if errs else float("nan"), n_pos=tp + fn, n_neg=fp + tn)


def train(a):
    import torch
    from supersuture.needle_hm import build_net
    root = Path(a.out); ann = json.load(open(root / "annotations.json"))
    dev = f"cuda:{a.device}" if a.device not in ("cpu", "") and torch.cuda.is_available() else "cpu"
    items = ann["train"] if not a.max_items else ann["train"][: a.max_items]
    pos = [it for it in items if it["present"]]
    # every needle crop twice per epoch, negatives once
    tr = make_dataset(root, items + pos, True)
    va = make_dataset(root, ann["val"], False)
    dl = torch.utils.data.DataLoader(tr, batch_size=a.batch, shuffle=True, num_workers=a.workers, drop_last=True)
    dv = torch.utils.data.DataLoader(va, batch_size=a.batch, shuffle=False, num_workers=a.workers)
    net = build_net(pretrained=True).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    steps = a.epochs * max(1, len(dl)); sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps, pct_start=0.1)
    scaler = torch.amp.GradScaler("cuda", enabled=dev.startswith("cuda"))
    bce = torch.nn.BCEWithLogitsLoss()
    best, t0 = -1e9, time.time()
    out = Path(a.weights); out.parent.mkdir(parents=True, exist_ok=True)
    print(f"train {len(tr)} crops ({len(pos)} with a needle, doubled), val {len(va)}, device {dev}")
    for ep in range(a.epochs):
        tot = 0.0
        for x, tgt, msk, pres, _ in dl:
            x, tgt, msk, pres = x.to(dev), tgt.to(dev), msk.to(dev), pres.to(dev)
            with torch.autocast(device_type="cuda" if dev.startswith("cuda") else "cpu", enabled=dev.startswith("cuda")):
                hm, pl = net(x)
            hm, pl = hm.float(), pl.float()
            m = msk * pres[:, None]                         # heatmap peaks only where a needle is present
            mneg = (1 - pres)[:, None].expand_as(msk)       # absent: the whole map should stay dark
            loss = focal(hm, tgt, m + mneg) + bce(pl, pres)
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
            tot += loss.item()
        if (ep + 1) % a.val_every == 0 or ep + 1 == a.epochs:
            r = evaluate(net, dv, dev)
            score = r["found"] - r["false_alarm"] - (0 if np.isnan(r["err"]) else r["err"] / 100)
            tag = ""
            if score > best:
                best = score; torch.save({"model": net.state_dict(), "S": S, "val": {k: float(v) for k, v in r.items()}}, out); tag = "  saved"
            print(f"epoch {ep + 1}/{a.epochs}  loss {tot / max(1, len(dl)):.3f}  val found {r['found']:.0%} of {r['n_pos']}"
                  f"  false alarms {r['false_alarm']:.0%} of {r['n_neg']}  point error {r['err']:.1f}px  ({time.time() - t0:.0f}s){tag}")
    print(f"saved {out}")


# ---------------------------------------------------------------- eval on the test clips
def eval_test(a):
    from supersuture.needle_hm import NeedleHM
    nh = NeedleHM(a.weights, None if a.device in ("", None) else (f"cuda:{a.device}" if a.device != "cpu" else "cpu"))
    found = miss = fa = tn = 0; err = {0: [], 1: [], 2: []}
    for clip in a.clips:
        lab = json.load(open(ROOT / "data" / "labels" / f"{clip}.labels.json")); cap = cv2.VideoCapture(str(ROOT / "data" / f"{clip}.mp4"))
        for fr in lab["frames"]:
            tools = fr["tools"]; nd = tools.get("needle") or [None] * 3
            has = any(p and p[2] == 1 for p in nd)
            centres = [c for c in (tool_tip(tools, "driver"), tool_tip(tools, "forceps")) if c]
            if not centres:
                continue
            cur, prev = read_pair(cap, fr["frame"])
            if cur is None:
                continue
            r = nh.find(cur, None if a.no_motion else prev, centres)
            yes = r is not None and r[0] >= a.thr
            if has:
                found += yes; miss += not yes
                if yes:
                    P = np.array([p[:2] for p in r[1]])
                    for c, p in enumerate(nd):
                        if p and p[2] == 1:
                            err[c].append(float(np.hypot(*(P[c] - p[:2]))))
            elif not any(p and p[2] for p in nd):
                fa += yes; tn += not yes
    print(f"needle close-up model on {', '.join(a.clips)} (crops at the labelled tool tips, threshold {a.thr}):")
    print(f"  found {found}/{found + miss} ({found / max(1, found + miss):.0%})   false alarms {fa}/{fa + tn}")
    print("  error median/90%: " + "  ".join(f"{n} {np.median(e):.0f}/{np.percentile(e, 90):.0f}px" for n, e in
                                             zip(("point", "middle", "tail"), err.values()) if e))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true"); ap.add_argument("--train", action="store_true"); ap.add_argument("--eval", action="store_true")
    ap.add_argument("--out", default=str(ROOT / "datasets" / "needle_hm"))
    ap.add_argument("--weights", default=str(HERE / "models" / "needle_hm.pt"))
    ap.add_argument("--val", nargs="*", default=["aix_B36R"])
    ap.add_argument("--neg-rate", type=float, default=0.5, help="share of needle-free frames used as negatives")
    ap.add_argument("--epochs", type=int, default=60); ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--val-every", type=int, default=5); ap.add_argument("--max-items", type=int, default=0)
    ap.add_argument("--device", default="0")
    ap.add_argument("--clips", nargs="+", default=TEST); ap.add_argument("--thr", type=float, default=0.5)
    ap.add_argument("--no-motion", action="store_true")
    a = ap.parse_args()
    if a.build:
        build(a)
    if a.train:
        train(a)
    if a.eval:
        eval_test(a)


if __name__ == "__main__":
    main()
