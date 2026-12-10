"""Tune the live (past-only) tip tracker on recorded detections.

    python pipeline/fit_tracker.py --dets outputs/dets --labels data/labels \
        --train aix_A36O aix_A59Z ... --test aix_A31H aix_C56Y

1. Reference tracks (uses the future): per tool, the Viterbi path through the
   top-k candidates of every frame (cost = -log confidence + squared motion),
   pinned to the hand labels wherever they exist, short gaps interpolated.
2. The live tracker (`KalmanTip`): constant-velocity Kalman filter with a
   gate. It takes the candidate that best fits its prediction; with nothing in
   the gate it coasts, and if a confident detection keeps appearing outside the
   gate in the same place for `patience` frames it starts over there.
3. Grid search of the tracker's parameters on the training clips against the
   reference, then a report on the test clips against the hand labels (and the
   reference), next to today's simple filter.

All in image pixels of 1080p AIxSuture video (scale with the pad for other footage).
"""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np

TOOLS = ["driver", "forceps"]


# ---------------------------------------------------------------- data
def load_clip(dets_path: Path, labels_dir: Path | None):
    d = json.load(open(dets_path))
    frames = d["frames"]
    meas = {}  # tool -> list per frame of [(conf, x, y), ...] best first
    for n in TOOLS:
        per = []
        for fr in frames:
            cs = [(c[0], c[1], c[2]) for c in fr.get("c", {}).get(n, []) if c[3] >= 0.3]
            r = fr.get("r", {}).get(n)
            if cs and r and r[0] is not None:
                # stage-2 close-up re-read replaces the best candidate's tip
                cs[0] = (cs[0][0], r[0], r[1])
            per.append(cs)
        meas[n] = per
    fidx = np.array([fr["f"] for fr in frames])
    labels = {}
    if labels_dir is not None:
        lp = labels_dir / f"{d['clip']}.labels.json"
        if lp.exists():
            lab = json.load(open(lp))
            for fr in lab["frames"]:
                i = int(np.argmin(np.abs(fidx - fr["frame"])))
                if abs(fidx[i] - fr["frame"]) > d["step"]:
                    continue
                sx = d["w"] / fr.get("w", d["w"])
                for n in TOOLS:
                    pts = fr["tools"].get(n) or []
                    tip = pts[0] if pts else None
                    if tip and tip[2]:
                        labels.setdefault(n, {})[i] = (tip[0] * sx, tip[1] * sx)
                    elif not any(pts):
                        labels.setdefault(n, {})[i] = None   # tool not in view
    return d, meas, labels


# ---------------------------------------------------------------- reference
def reference(cands: list, anchors: dict, sigma: float = 40.0, miss_cost: float = 2.5,
              enter_cost: float = 3.0, max_gap: int = 10):
    """Viterbi over candidates + a 'missing' state. Returns (N,2) with NaN where absent."""
    N = len(cands)
    states, costs = [], []
    for i in range(N):
        cs = list(cands[i])
        if i in anchors:
            a = anchors[i]
            cs = [] if a is None else [(0.99, a[0], a[1])]
            mc = miss_cost if a is None else 1e6
        else:
            mc = miss_cost
        states.append([(c[1], c[2]) for c in cs] + [None])
        costs.append(np.array([-np.log(max(c[0], 1e-3)) for c in cs] + [mc]))
    acc = costs[0].copy(); back = []
    for i in range(1, N):
        P, C = states[i - 1], states[i]
        tr = np.empty((len(P), len(C)))
        for a_, p in enumerate(P):
            for b_, c in enumerate(C):
                if p is None and c is None:
                    tr[a_, b_] = 0.0
                elif p is None:
                    tr[a_, b_] = enter_cost
                elif c is None:
                    tr[a_, b_] = 0.5
                else:
                    tr[a_, b_] = ((p[0] - c[0]) ** 2 + (p[1] - c[1]) ** 2) / (2 * sigma ** 2)
        tot = acc[:, None] + tr
        back.append(tot.argmin(0))
        acc = tot.min(0) + costs[i]
    path = [int(acc.argmin())]
    for b in reversed(back):
        path.append(int(b[path[-1]]))
    path.reverse()
    out = np.full((N, 2), np.nan)
    for i, s in enumerate(path):
        if states[i][s] is not None:
            out[i] = states[i][s]
    # fill short gaps (hand over the tip) by interpolation
    ok = ~np.isnan(out[:, 0]); idx = np.where(ok)[0]
    for a_, b_ in zip(idx[:-1], idx[1:]):
        if 1 < b_ - a_ <= max_gap:
            for k in range(a_ + 1, b_):
                w = (k - a_) / (b_ - a_)
                out[k] = (1 - w) * out[a_] + w * out[b_]
    return out


# ---------------------------------------------------------------- live trackers
class KalmanTip:
    """Past-only tip tracker. Params: q (accel noise px/step^2), r (meas noise px),
    gate (chi2 on 2 dof), c_init (conf to start), patience (frames to jump), coast (frames)."""

    def __init__(self, q=8.0, r=12.0, gate=9.2, c_init=0.3, patience=2, coast=4, jump_px=40.0):
        self.q, self.r, self.gate, self.c_init = q, r, gate, c_init
        self.patience, self.coast, self.jump_px = patience, coast, jump_px
        self.x = None; self.P = None; self.missed = 0; self.out_hist = []
        F = np.eye(4); F[0, 2] = F[1, 3] = 1.0; self.F = F
        G = np.array([[0.5, 0], [0, 0.5], [1, 0], [0, 1]]); self.Q = G @ G.T * q ** 2
        self.Hm = np.eye(2, 4)

    def _init(self, c):
        self.x = np.array([c[1], c[2], 0.0, 0.0])
        self.P = np.diag([self.r ** 2, self.r ** 2, 30.0 ** 2, 30.0 ** 2]); self.missed = 0; self.out_hist = []

    def step(self, cands):
        if self.x is None:
            good = [c for c in cands if c[0] >= self.c_init]
            if good:
                self._init(good[0]); return self.x[:2].copy(), False
            return None, False
        x = self.F @ self.x; P = self.F @ self.P @ self.F.T + self.Q
        best, bestc = None, None
        for c in cands:
            R = np.eye(2) * (self.r / max(c[0], 0.05) ** 0.5) ** 2
            S = self.Hm @ P @ self.Hm.T + R
            v = np.array([c[1], c[2]]) - x[:2]
            d2 = float(v @ np.linalg.solve(S, v))
            score = d2 - 2 * np.log(max(c[0], 1e-3))
            if d2 < self.gate and (best is None or score < best[0]):
                best, bestc = (score, v, S, R), c
        if best is not None:
            _, v, S, R = best
            K = P @ self.Hm.T @ np.linalg.inv(S)
            self.x = x + K @ v; self.P = (np.eye(4) - K @ self.Hm) @ P
            self.missed = 0; self.out_hist = []
            return self.x[:2].copy(), False
        # nothing fits the prediction: coast, and watch for a consistent new place
        self.x, self.P = x, P; self.x[2:] *= 0.7
        self.missed += 1
        top = next((c for c in cands if c[0] >= self.c_init), None)
        if top is not None:
            if self.out_hist and np.hypot(top[1] - self.out_hist[-1][1], top[2] - self.out_hist[-1][2]) < self.jump_px:
                self.out_hist.append(top)
            else:
                self.out_hist = [top]
            if len(self.out_hist) >= self.patience:
                self._init(top); return self.x[:2].copy(), False
        else:
            self.out_hist = []
        if self.missed > self.coast:
            self.x = None; return None, False
        return self.x[:2].copy(), True


class SimpleTip:
    """Today's ModelToolTracker filter (best detection, EMA 0.6/0.4, 1-frame jump hold, coast) in pixels."""

    def __init__(self, jump=150.0, coast=4, conf=0.35):
        self.jump, self.coast, self.conf = jump, coast, conf
        self.tip = None; self.vel = np.zeros(2); self.pending = None; self.missed = 0

    def step(self, cands):
        c = cands[0] if cands and cands[0][0] >= self.conf else None
        meas = None if c is None else np.array([c[1], c[2]])
        if meas is not None and self.tip is not None and np.linalg.norm(meas - (self.tip + self.vel)) > self.jump:
            if self.pending is not None and np.linalg.norm(meas - self.pending) < self.jump / 2:
                self.pending = None; self.tip = None
            else:
                self.pending = meas; meas = None
        if meas is not None:
            if self.tip is None:
                self.tip, self.vel = meas, np.zeros(2)
            else:
                new = 0.6 * meas + 0.4 * (self.tip + self.vel)
                self.vel = 0.5 * (new - self.tip) + 0.5 * self.vel; self.tip = new
            self.missed = 0
            return self.tip.copy(), False
        if self.tip is not None and self.missed < self.coast:
            self.missed += 1; self.vel *= 0.5; self.tip = self.tip + self.vel
            return self.tip.copy(), True
        self.tip = None
        return None, False


def run(tracker, cands):
    out = np.full((len(cands), 2), np.nan)
    for i, cs in enumerate(cands):
        p, _ = tracker.step(cs)
        if p is not None:
            out[i] = p
    return out


def score(track, ref):
    has_r = ~np.isnan(ref[:, 0]); has_t = ~np.isnan(track[:, 0])
    both = has_r & has_t
    err = np.linalg.norm(track[both] - ref[both], axis=1) if both.any() else np.array([np.nan])
    cover = both.sum() / max(has_r.sum(), 1)
    false = (has_t & ~has_r).sum() / max((~has_r).sum(), 1)
    acc = track[2:] - 2 * track[1:-1] + track[:-2]
    jit = np.nanmedian(np.linalg.norm(acc, axis=1)) if (~np.isnan(acc[:, 0])).any() else np.nan
    return dict(med=float(np.median(err)), p90=float(np.percentile(err, 90)), cover=float(cover), false=float(false),
                jitter=float(jit), n=int(both.sum()))


def loss(s):
    return s["med"] + 0.5 * s["p90"] + 150 * (1 - s["cover"]) + 100 * s["false"] + 1.0 * s["jitter"]


def at_labels(track, anchors):
    errs, miss, fa = [], 0, 0
    for i, a in anchors.items():
        t = track[i]
        if a is None:
            fa += int(not np.isnan(t[0]))
        elif np.isnan(t[0]):
            miss += 1
        else:
            errs.append(np.hypot(t[0] - a[0], t[1] - a[1]))
    n = sum(a is not None for a in anchors.values())
    return dict(found=f"{n - miss}/{n}", med=float(np.median(errs)) if errs else np.nan,
                p90=float(np.percentile(errs, 90)) if errs else np.nan, false=fa)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dets", default="outputs/dets")
    ap.add_argument("--labels", default="data/labels")
    ap.add_argument("--train", nargs="+", required=True)
    ap.add_argument("--test", nargs="+", required=True)
    ap.add_argument("--out", default="pipeline/models/tracker.json")
    ap.add_argument("--trials", type=int, default=200, help="random parameter sets tried (of 972)")
    a = ap.parse_args()
    D, L = Path(a.dets), Path(a.labels)
    data = {}
    for c in a.train + a.test:
        d, meas, labels = load_clip(D / f"{c}.dets.json", L)
        refs = {n: reference(meas[n], labels.get(n, {})) for n in TOOLS}
        data[c] = (meas, labels, refs)
        print(f"{c}: {len(meas['driver'])} frames, labels at {len(labels.get('driver', {}))} frames, reference "
              + ", ".join(f"{n} {np.mean(~np.isnan(refs[n][:, 0])):.0%}" for n in TOOLS))

    grid = dict(q=[3, 6, 12, 24], r=[6, 12, 24], gate=[6.0, 9.2, 16.0], c_init=[0.2, 0.3, 0.45],
                patience=[1, 2, 3], coast=[2, 4, 8])
    keys = list(grid)
    combos = list(itertools.product(*grid.values()))
    rng = np.random.default_rng(0)
    pick = rng.choice(len(combos), size=min(a.trials, len(combos)), replace=False)
    best = {}
    for n in TOOLS:
        results = []
        for ci in pick:
            p = dict(zip(keys, combos[ci]))
            L_ = [loss(score(run(KalmanTip(**p), data[c][0][n]), data[c][2][n])) for c in a.train]
            results.append((float(np.mean(L_)), p))
        results.sort(key=lambda r: r[0])
        best[n] = results[0][1]
        print(f"\n{n}: best params {best[n]}  (train loss {results[0][0]:.1f}; next {results[1][0]:.1f}, {results[2][0]:.1f})")

    print("\n=== Test clips (never used for tuning) ===")
    for c in a.test:
        meas, labels, refs = data[c]
        for n in TOOLS:
            k = run(KalmanTip(**best[n]), meas[n]); s = run(SimpleTip(), meas[n])
            raw = np.array([[m[0][1], m[0][2]] if m and m[0][0] >= 0.35 else [np.nan, np.nan] for m in meas[n]])
            print(f"{c} {n}")
            for name, tr in (("raw detector", raw), ("simple filter", s), ("Kalman", k)):
                sr = score(tr, refs[n]); sl = at_labels(tr, labels.get(n, {}))
                print(f"  {name:13s} vs labels: found {sl['found']:>6s} err {sl['med']:5.1f}/{sl['p90']:5.1f}px false {sl['false']}"
                      f" | vs reference: err {sr['med']:5.1f}/{sr['p90']:6.1f}px cover {sr['cover']:.0%} false {sr['false']:.0%} jitter {sr['jitter']:.1f}px")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump({"units": "px at 1080p", "params": best}, open(a.out, "w"), indent=1)
    print("saved", a.out)


if __name__ == "__main__":
    main()
