"""Compare tracking back-ends on detector dumps with the OSS-style keypoint HOTA (pipeline/hota_kp.py).

    python pipeline/graph_eval.py --dets outputs/dets --labels data/labels --split val      # pick tau on val
    python pipeline/graph_eval.py --dets outputs/dets --labels data/labels --split test --tau 0.4
    python pipeline/graph_eval.py ... --oracle            # which keypoint would gain most if it were perfect
    python pipeline/graph_eval.py --labels data/labels --geometry   # does a rigid shaft fit the labels?

Methods (all read the same dumps):
  perframe  best candidate per frame (hota_kp per-frame)
  kalman    the live past-only Kalman tracker (hota_kp tracked)
  rts       every keypoint smoothed on its own over the whole clip (batch constant-velocity smoother),
            same candidate association as the graph: the "generic smoothing" baseline
  graph     SutureGraph shaft model (rigid tip-joint-back with per-clip ratio) over the whole clip
For rts and graph an object is emitted only where detections back it (support >= tau): abstention.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import hota_kp as hk  # noqa: E402
from supersuture import graph as sg  # noqa: E402

TOOLS = hk.TOOLS


def load_clip(dets_dir, labels_dir, clip):
    dets = json.load(open(Path(dets_dir) / f"{clip}.dets.json"))
    lab = json.load(open(Path(labels_dir) / f"{clip}.labels.json"))
    fidx = np.array([f["f"] for f in dets["frames"]])
    scale = dets["w"] / lab["frames"][0].get("w", dets["w"])
    gt = hk.load_gt(lab, fidx, dets["step"], scale)
    return dets, gt


def run_method(dets, method, P, nh_thresh=0.5):
    """-> per frame {tool: kps (3,2)}, per tool support (T,) or None"""
    T = len(dets["frames"])
    if method in ("kalman", "perframe"):
        rep = hk.replay(dets, tracked=method == "kalman", nh_thresh=nh_thresh)
        return [{n: v[1] for n, v in fr.items()} for fr in rep], None
    out = [dict() for _ in range(T)]
    sup = {}
    # needle: same as the live tracker for every method until the needle grip/arc model lands,
    # so rts vs graph differences come from the tool model only
    rep = hk.replay(dets, tracked=True, nh_thresh=nh_thresh)
    for t, fr in enumerate(rep):
        if "needle" in fr:
            out[t]["needle"] = fr["needle"][1]
    sup["needle"] = None
    tool_kps = {}
    for n in ("driver", "forceps"):
        meas = sg.tool_measurements(dets["frames"], n)
        if method.startswith("graph"):
            kps, _ = sg.solve_tool(meas, P)
        else:
            kps = sg.solve_points(meas, P)
        if kps is None:
            sup[n] = np.zeros(T)
            continue
        sup[n] = sg.support(meas, kps)
        tool_kps[n] = kps
        for t in range(T):
            out[t][n] = kps[t]
    if method == "graph+needle":
        nmeas = sg.needle_measurements(dets["frames"], nh_thresh)
        nk, _, _ = sg.solve_needle(nmeas, tool_kps)
        for t in range(T):
            out[t].pop("needle", None)
            if nk[t] is not None:
                out[t]["needle"] = nk[t]
    return out, sup


def score(clips_data, preds_all, taus, sigma=10.0, oracle=None):
    """clips_data: list of (dets, gt); preds_all: list of (preds, sup). Returns {tool: hota dict}"""
    gt_all = {n: [] for n in TOOLS}; pr_all = {n: [] for n in TOOLS}
    for k, ((dets, gt), (preds, sup)) in enumerate(zip(clips_data, preds_all)):
        for i, objs in gt:
            for n in TOOLS:
                gt_all[n].append([(1000 * k, *objs[n])] if n in objs else [])
                p = preds[i].get(n)
                if p is not None and sup is not None and sup.get(n) is not None and sup[n][i] < (taus.get(n) or 0):
                    p = None
                if p is not None and oracle:
                    p = apply_oracle(p, objs.get(n), n, oracle)
                    if p is None:
                        pr_all[n].append([]); continue
                elif p is None and oracle and oracle.get("fill") and n in objs:
                    p = objs[n][0].copy()
                pr_all[n].append([(1000 * k + 1, p)] if p is not None else [])
    return {n: hk.hota(gt_all[n], pr_all[n], sigma) for n in TOOLS}


def apply_oracle(p, g, n, oracle):
    """oracle: {'kps': {tool: [k...]}, 'emit': bool}"""
    if oracle.get("emit") and g is None:
        return None
    p = np.array(p, float).copy()
    if g is not None:
        kps, vis = g
        for k in oracle.get("kps", {}).get(n, []):
            if vis[k] > 0:
                p[k] = kps[k]
    return p


def fmt(res):
    m = np.mean([res[n]["HOTA"] for n in TOOLS])
    return f"{m:.3f}  " + "  ".join(f"{n[:4]} {res[n]['HOTA']:.3f}" for n in TOOLS)


def geometry(labels_dir, clips):
    """Fit check of the rigid-shaft prior on the labels themselves (all three points seen)."""
    print("\nGeometry check on labels (frames with tip, joint and back all seen):")
    print("  clip        tool     n   ratio med  CV     bend deg med  back-from-ratio err px med/p90")
    allerr = {"driver": [], "forceps": []}
    for clip in clips:
        p = Path(labels_dir) / f"{clip}.labels.json"
        if not p.exists():
            continue
        lab = json.load(open(p))
        for n in ("driver", "forceps"):
            R, B, rows = [], [], []
            for fr in lab["frames"]:
                pts = fr["tools"].get(n) or []
                if len(pts) < 3 or not all(q and q[2] == 1 for q in pts):
                    continue
                a = np.array([q[:2] for q in pts], float)
                l1 = np.linalg.norm(a[1] - a[0]); l2 = np.linalg.norm(a[2] - a[1])
                if l1 < 5:
                    continue
                R.append(l2 / l1)
                u1 = (a[1] - a[0]) / l1; u2 = (a[2] - a[1]) / max(l2, 1e-6)
                B.append(np.degrees(np.arccos(np.clip(u1 @ u2, -1, 1))))
                rows.append(a)
            if len(R) < 3:
                continue
            R = np.array(R); rho = np.median(R)
            # leave-one-out: predict back from tip, joint and the clip median ratio of the other frames
            err = []
            for i, a in enumerate(rows):
                r = np.median(np.delete(R, i))
                pred = a[1] + r * (a[1] - a[0])
                err.append(np.linalg.norm(pred - a[2]))
            allerr[n] += err
            print(f"  {clip:11s} {n:8s} {len(R):3d}   {rho:5.2f}    {R.std() / R.mean():.2f}   {np.median(B):5.1f}"
                  f"         {np.median(err):5.1f} / {np.percentile(err, 90):5.1f}")
    for n, e in allerr.items():
        if e:
            print(f"  ALL {n:8s} back from tip+joint+clip ratio: median {np.median(e):.1f} px, p90 {np.percentile(e, 90):.1f} px (n={len(e)})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dets", default=str(HERE.parent / "outputs" / "dets"))
    ap.add_argument("--labels", default=str(HERE.parent / "data" / "labels"))
    ap.add_argument("--split", choices=["test", "val"], default="val")
    ap.add_argument("--clips", nargs="*")
    ap.add_argument("--methods", default="perframe,kalman,rts,graph")
    ap.add_argument("--tau", type=float, default=None, help="emission threshold for rts/graph; default: grid search (only on val!)")
    ap.add_argument("--tau-driver", type=float, default=None, help="separate emission threshold for the driver")
    ap.add_argument("--nh-thresh", type=float, default=0.5)
    ap.add_argument("--oracle", action="store_true")
    ap.add_argument("--geometry", action="store_true")
    ap.add_argument("--sigma", type=float, default=10.0)
    a = ap.parse_args()
    if a.clips:
        clips = a.clips
    else:
        import split as spl
        clips = spl.TEST if a.split == "test" else spl.VAL
    if a.geometry:
        geometry(a.labels, clips)
        return
    clips = [c for c in clips if (Path(a.dets) / f"{c}.dets.json").exists() and (Path(a.labels) / f"{c}.labels.json").exists()]
    if not clips:
        sys.exit("no clips with both a dets dump and labels")
    print("clips:", " ".join(clips))
    data = [load_clip(a.dets, a.labels, c) for c in clips]
    print("labelled frames:", sum(len(g) for _, g in data))
    P = sg.Params()
    results = {}
    for m in a.methods.split(","):
        preds = [run_method(d, m, P, a.nh_thresh) for d, _ in data]
        results[m] = preds
        if m in ("rts", "graph", "graph+needle"):
            if a.tau is not None:
                taus = {n: a.tau for n in ("driver", "forceps")}
                if a.tau_driver is not None:
                    taus["driver"] = a.tau_driver
            else:
                if a.split == "test" and not a.clips:
                    print("  WARNING: picking tau on the test split; use --split val, then pass --tau")
                taus = {}
                for n in ("driver", "forceps"):
                    best = max(np.arange(0, 0.96, 0.05), key=lambda t: score(data, preds, {n: t}, a.sigma)[n]["HOTA"])
                    taus[n] = float(best)
            res0 = score(data, preds, {}, a.sigma)
            res = score(data, preds, taus, a.sigma)
            print(f"{m:9s} no abstention {fmt(res0)}")
            print(f"{m:9s} abstain {', '.join(f'{n[:4]}>={taus[n]:.2f}' for n in ('driver', 'forceps'))}  {fmt(res)}")
        else:
            print(f"{m:9s} {fmt(score(data, preds, {}, a.sigma))}")
    if a.oracle:
        base = a.methods.split(",")[1] if "kalman" in a.methods else a.methods.split(",")[0]
        preds = results[base]
        print(f"\nOracle table on '{base}' (ground truth swapped in; mean HOTA then per tool):")
        rows = [("none", {}),
                ("tool tips", {"kps": {"driver": [0], "forceps": [0]}}),
                ("tool joints", {"kps": {"driver": [1], "forceps": [1]}}),
                ("tool backs", {"kps": {"driver": [2], "forceps": [2]}}),
                ("driver back", {"kps": {"driver": [2]}}),
                ("all tool points", {"kps": {"driver": [0, 1, 2], "forceps": [0, 1, 2]}}),
                ("needle points", {"kps": {"needle": [0, 1, 2]}}),
                ("emit only when GT has object", {"emit": True}),
                ("emit oracle + fill missed with GT", {"emit": True, "fill": True}),
                ("needle points + emit oracle", {"kps": {"needle": [0, 1, 2]}, "emit": True})]
        for name, o in rows:
            print(f"  {name:36s} {fmt(score(data, preds, {}, a.sigma, oracle=o))}")


if __name__ == "__main__":
    main()
