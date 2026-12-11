"""Keypoint HOTA, computed the way the EndoVis 2025 OSS Task 3 evaluation does it.

    python pipeline/hota_kp.py --dets outputs/dets --labels data/labels --clips aix_A31H aix_C56Y aix_A40E aix_B12G

Port of the metric in github.com/amuck667/TrackEval (branch devel-kp,
trackeval/metrics/hota.py + datasets/mot_challenge_2d_keypoints.py):
  * object distance = mean Euclidean distance (px, source resolution) over the
    object's keypoints; similarity = exp(-d^2 / (2 * sigma^2)), sigma = 10 px;
  * ground-truth objects with no visible keypoint are dropped;
  * per frame: Hungarian matching on (global alignment score x similarity);
    HOTA_alpha = sqrt(DetA_alpha * AssA_alpha), averaged over
    alpha = 0.05, 0.10, ..., 0.95; classes are averaged.
Our labels: 1 = seen (their "visible"), 2 = placed behind something (their
"hidden"), X = unknown (no position, left out of the mean distance).

Predictions come from replaying the live (past-only) tracker over the
detection dumps of pipeline/dump_detections.py: driver and forceps tips go
through the same KalmanTip as ModelToolTracker (one id per tool: there is one
driver and one forceps, so a filter restart is the same instrument; --split-ids
gives each restart a new id instead),
joint and back come from the candidate it picked; the needle is the best
needle detection (one id). Scored only at the labelled frames, like OSS
(they label at 1 fps; our test labels are every 10 s, which makes association
easier, so AssA here is optimistic).

Not directly comparable with the OSS leaderboard (0.20): different test
videos, our 3 tools x 3 keypoints vs their 6 classes (incl. hands, scissors).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from supersuture.kalman import DEFAULT_PARAMS, KalmanTip  # noqa: E402

TOOLS = ["driver", "forceps", "needle"]
ALPHAS = np.arange(0.05, 0.99, 0.05)


KP_USE = [0, 1, 2]
ONE_ID = True   # one driver and one forceps on the table: a filter restart is still the same instrument


def obj_dist(g, gv, p):
    """mean distance over the gt keypoints that have a position"""
    m = gv > 0
    m = m & np.isin(np.arange(len(gv)), KP_USE)
    return float(np.mean(np.linalg.norm(g[m] - p[m], axis=1))) if m.any() else np.inf


def hota(gt, pr, sigma=10.0):
    """gt / pr: per frame, list of (id, kps (K,2), vis (K,)) / (id, kps (K,2)). Ids are ints >= 0."""
    gt = [[o for o in fr if (o[2][KP_USE] == 1).any()] for fr in gt]   # drop objects with nothing visible
    gids = sorted({o[0] for fr in gt for o in fr}); tids = sorted({o[0] for fr in pr for o in fr})
    gmap = {g: i for i, g in enumerate(gids)}; tmap = {t: i for i, t in enumerate(tids)}
    nA = len(ALPHAS)
    TP, FN, FP, LocA = np.zeros(nA), np.zeros(nA), np.zeros(nA), np.zeros(nA)
    if not tids:
        FN[:] = sum(len(f) for f in gt)
        return dict(HOTA=0.0, DetA=0.0, AssA=0.0, LocA=0.0, TP=0, FN=int(FN[0]), FP=0)
    pot = np.zeros((len(gids), len(tids))); gcount = np.zeros((len(gids), 1)); tcount = np.zeros((1, len(tids)))
    sims = []
    for g, p in zip(gt, pr):
        S = np.array([[np.exp(-obj_dist(a[1], a[2], b[1]) ** 2 / (2 * sigma ** 2)) for b in p] for a in g]).reshape(len(g), len(p))
        sims.append(S)
        gi = np.array([gmap[a[0]] for a in g], int); ti = np.array([tmap[b[0]] for b in p], int)
        if len(g) and len(p):
            pot[gi[:, None], ti[None, :]] += S
        gcount[gi] += 1; tcount[0, ti] += 1
    align = pot / np.maximum(1e-12, gcount + tcount - pot)
    matches = [np.zeros_like(pot) for _ in ALPHAS]
    for g, p, S in zip(gt, pr, sims):
        if not g:
            FP += len(p); continue
        if not p:
            FN += len(g); continue
        gi = np.array([gmap[a[0]] for a in g], int); ti = np.array([tmap[b[0]] for b in p], int)
        r, c = linear_sum_assignment(-(align[gi[:, None], ti[None, :]] * S))
        for a, al in enumerate(ALPHAS):
            ok = S[r, c] >= al - 1e-12
            n = int(ok.sum())
            TP[a] += n; FN[a] += len(g) - n; FP[a] += len(p) - n
            if n:
                LocA[a] += S[r[ok], c[ok]].sum()
                matches[a][gi[r[ok]], ti[c[ok]]] += 1
    AssA = np.zeros(nA)
    for a in range(nA):
        m = matches[a]
        AssA[a] = np.sum(m * (m / np.maximum(1, gcount + tcount - m))) / max(1, TP[a])
    DetA = TP / np.maximum(1, TP + FN + FP)
    H = np.sqrt(DetA * AssA)
    LocA = np.where(TP > 0, LocA / np.maximum(1e-10, TP), 0)
    return dict(HOTA=float(H.mean()), DetA=float(DetA.mean()), AssA=float(AssA.mean()), LocA=float(LocA.mean()),
                TP=int(TP[0]), FN=int(FN[0]), FP=int(FP[0]))


# ------------------------------------------------------------------ predictions
def replay(dets, tracked=True, needle_conf=0.25):
    """per dets frame: {tool: (id, kps (3,2))}"""
    out = []
    kf = {n: KalmanTip(**DEFAULT_PARAMS[n]) for n in ("driver", "forceps")}
    tid = {n: 0 for n in kf}
    for n, k in kf.items():  # a (re)start of the filter = a new track id
        orig = k._init
        def _init(c, _o=orig, _n=n):
            tid[_n] += 1; _o(c)
        k._init = _init
    last = {}
    for fr in dets["frames"]:
        rec = {}
        for n in ("driver", "forceps"):
            cs = []
            for i, c in enumerate(fr.get("c", {}).get(n, [])):
                if c[3] < 0.3:
                    continue
                kp = np.array([[c[1], c[2]], [c[4], c[5]], [c[7], c[8]]], float)
                cs.append([c[0], kp[0, 0], kp[0, 1], kp])
            r = fr.get("r", {}).get(n)
            if cs and r:
                for j in range(3):
                    if r[2 * j] is not None:
                        cs[0][3][j] = (r[2 * j], r[2 * j + 1])
                cs[0][1], cs[0][2] = cs[0][3][0]
            if not tracked:
                if cs and cs[0][0] >= 0.25:
                    rec[n] = (1, np.array(cs[0][3], float))
                continue
            tip, coast = kf[n].step([tuple(c) for c in cs])
            if tip is None:
                last.pop(n, None); continue
            if kf[n].last is not None:
                kp = np.array(kf[n].last[3], float); kp = kp + (tip - kp[0])  # joint/back follow the filtered tip
            elif n in last:
                kp = last[n] + (tip - last[n][0])
            else:
                continue
            last[n] = kp
            rec[n] = (1 if ONE_ID else tid[n], kp)
        nc = fr.get("c", {}).get("needle", [])
        r = fr.get("r", {}).get("needle")
        if r and all(v is not None for v in r[:6]):
            rec["needle"] = (1, np.array(r[:6], float).reshape(3, 2))
        elif nc and nc[0][0] >= needle_conf:
            c = nc[0]; rec["needle"] = (1, np.array([[c[1], c[2]], [c[4], c[5]], [c[7], c[8]]], float))
        out.append(rec)
    return out


def load_gt(lab, fidx, step, scale):
    """labelled frames -> (dets frame index, {tool: (kps, vis)})"""
    rows = []
    for fr in lab["frames"]:
        i = int(np.argmin(np.abs(fidx - fr["frame"])))
        if abs(fidx[i] - fr["frame"]) > step:
            continue
        objs = {}
        for n in TOOLS:
            pts = fr["tools"].get(n) or []
            if not pts or not any(p and p[2] for p in pts):
                continue
            kps = np.array([[p[0] * scale, p[1] * scale] if p and p[2] else [0, 0] for p in pts], float)
            vis = np.array([int(p[2]) if p else 0 for p in pts])
            objs[n] = (kps, vis)
        rows.append((i, objs))
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dets", default=str(HERE.parent / "outputs" / "dets"))
    ap.add_argument("--labels", default=str(HERE.parent / "data" / "labels"))
    ap.add_argument("--clips", nargs="+", default=["aix_A31H", "aix_C56Y", "aix_A40E", "aix_B12G"])
    ap.add_argument("--sigma", type=float, default=10.0)
    ap.add_argument("--split-ids", action="store_true", help="a Kalman restart starts a new track id")
    ap.add_argument("--kps", default="0,1,2", help="keypoints in the distance: 0 tip, 1 joint, 2 back (OSS: all)")
    a = ap.parse_args()
    KP_USE[:] = [int(v) for v in a.kps.split(",")]
    global ONE_ID
    ONE_ID = not a.split_ids
    for mode in ("tracked", "per-frame"):
        gt_all = {n: [] for n in TOOLS}; pr_all = {n: [] for n in TOOLS}
        for k, clip in enumerate(a.clips):
            dets = json.load(open(Path(a.dets) / f"{clip}.dets.json"))
            lab = json.load(open(Path(a.labels) / f"{clip}.labels.json"))
            fidx = np.array([f["f"] for f in dets["frames"]])
            preds = replay(dets, tracked=mode == "tracked")
            for i, objs in load_gt(lab, fidx, dets["step"], dets["w"] / lab["frames"][0].get("w", dets["w"])):
                for n in TOOLS:
                    gt_all[n].append([(1000 * k, *objs[n])] if n in objs else [])
                    p = preds[i].get(n)
                    pr_all[n].append([(1000 * k + p[0], p[1])] if p else [])
        res = {n: hota(gt_all[n], pr_all[n], a.sigma) for n in TOOLS}
        mean = {m: np.mean([res[n][m] for n in TOOLS]) for m in ("HOTA", "DetA", "AssA", "LocA")}
        print(f"\n{mode} ({len(gt_all['driver'])} labelled frames, sigma {a.sigma:g} px)")
        for n in TOOLS:
            r = res[n]
            print(f"  {n:8s} HOTA {r['HOTA']:.3f}  DetA {r['DetA']:.3f}  AssA {r['AssA']:.3f}  LocA {r['LocA']:.3f}"
                  f"   (alpha 0.05: TP {r['TP']} FN {r['FN']} FP {r['FP']})")
        print(f"  {'mean':8s} HOTA {mean['HOTA']:.3f}  DetA {mean['DetA']:.3f}  AssA {mean['AssA']:.3f}  LocA {mean['LocA']:.3f}")


if __name__ == "__main__":
    main()
