"""Score a state.json against a synthetic clip's ground truth.

    python pipeline/eval_synth.py samples/steps_demo.state.json samples/steps_demo.truth.json

Works with both generators: make_synthetic_video.py (stitch positions) and
make_steps_video.py (stitch positions + step timeline).
"""
import json
import sys

import numpy as np


def truth_stitches(g):
    out = []
    for s in g["stitches"]:
        a = s.get("a", s.get("entry")); b = s.get("b", s.get("exit"))
        out.append((np.array(a, float), np.array(b, float)))
    return out


def main(state_path, truth_path):
    r = json.load(open(state_path)); g = json.load(open(truth_path))
    gt = truth_stitches(g)
    print(f"stitches: found {len(r['stitches'])}, truth {len(gt)}")
    errs = []
    for st in r["stitches"]:
        a, b = np.array(st["a"]), np.array(st["b"])
        # endpoints may be reported in either order; match by the best pairing
        best = min(((min(np.linalg.norm(a - ta) + np.linalg.norm(b - tb), np.linalg.norm(a - tb) + np.linalg.norm(b - ta)), i)
                    for i, (ta, tb) in enumerate(gt)))
        ta, tb = gt[best[1]]
        e = sorted([np.linalg.norm(a - ta), np.linalg.norm(b - tb)]) if np.linalg.norm(a - ta) + np.linalg.norm(b - tb) <= \
            np.linalg.norm(a - tb) + np.linalg.norm(b - ta) else sorted([np.linalg.norm(a - tb), np.linalg.norm(b - ta)])
        errs += e
        print(f"  #{st['id']} t={st['t_first']:5.1f}s  endpoint error {e[0]:.2f} / {e[1]:.2f} mm")
    if errs:
        print(f"endpoint error: median {np.median(errs):.2f} mm, max {np.max(errs):.2f} mm")

    tl = g.get("timeline")
    if not tl:
        return
    per, lead = tl["per_stitch"], tl["lead"]

    def truth_phase(t):
        if t < lead:
            return "idle"
        k = int((t - lead) // per); loc = (t - lead) - k * per
        if k >= len(gt):
            return "idle"
        acc = 0
        for name, d in tl["phases"]:
            if loc < acc + d:
                return {"cut": "done", "rest": "done"}.get(name, name)
            acc += d
        return "idle"

    hit = tot = 0
    conf = {}
    for f in r["frames"]:
        tp, p = truth_phase(f["t"]), f.get("phase", "idle")
        if tp in ("approach", "bite", "pull", "tie"):
            tot += 1; hit += p == tp
            conf.setdefault(tp, {}).setdefault(p, 0)
            conf[tp][p] += 1
    print(f"step agreement on active frames: {hit}/{tot} = {hit / max(tot, 1):.0%}")
    for k, v in conf.items():
        print(f"  truth {k:9s} -> " + ", ".join(f"{p} {n}" for p, n in sorted(v.items(), key=lambda x: -x[1])))


if __name__ == "__main__":
    main(*sys.argv[1:3])
