"""Past-only Kalman tracker for one tool tip, in image pixels.

Tuned by pipeline/fit_tracker.py against future-aware reference tracks;
pipeline/models/tracker.json holds the fitted parameters per tool.
Candidates are (confidence, x, y, ...) tuples, best first; extra fields are
carried through, so the caller can see which candidate was used (self.last).
"""
from __future__ import annotations

import numpy as np

# fitted 10 Dec 2026 on 8 AIxSuture training clips (jitter weight 4), px at 1080p
DEFAULT_PARAMS = {
    "driver": {"q": 3, "r": 3, "gate": 6.0, "c_init": 0.3, "patience": 2, "coast": 2},
    "forceps": {"q": 6, "r": 12, "gate": 6.0, "c_init": 0.45, "patience": 2, "coast": 2},
}


class KalmanTip:
    """Past-only tip tracker. Params: q (accel noise px/step^2), r (meas noise px),
    gate (chi2 on 2 dof), c_init (conf to start), patience (frames to jump), coast (frames)."""

    def __init__(self, q=8.0, r=12.0, gate=9.2, c_init=0.3, patience=2, coast=4, jump_px=40.0):
        self.q, self.r, self.gate, self.c_init = q, r, gate, c_init
        self.patience, self.coast, self.jump_px = patience, coast, jump_px
        self.x = None; self.P = None; self.missed = 0; self.out_hist = []; self.last = None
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
                self._init(good[0]); self.last = good[0]; return self.x[:2].copy(), False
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
            self.missed = 0; self.out_hist = []; self.last = bestc
            return self.x[:2].copy(), False
        # nothing fits the prediction: coast, and watch for a consistent new place
        self.last = None
        self.x, self.P = x, P; self.x[2:] *= 0.7
        self.missed += 1
        top = next((c for c in cands if c[0] >= self.c_init), None)
        if top is not None:
            if self.out_hist and np.hypot(top[1] - self.out_hist[-1][1], top[2] - self.out_hist[-1][2]) < self.jump_px:
                self.out_hist.append(top)
            else:
                self.out_hist = [top]
            if len(self.out_hist) >= self.patience:
                self._init(top); self.last = top; return self.x[:2].copy(), False
        else:
            self.out_hist = []
        if self.missed > self.coast:
            self.x = None; return None, False
        return self.x[:2].copy(), True


