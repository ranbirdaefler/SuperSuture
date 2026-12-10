"""Tutorial step detection from instrument motion (v0 state machine).

The user has already chosen the stitch, so we don't need to recognise arbitrary
actions, only confirm the expected sequence:

    idle -> approach -> bite -> pull -> tie -> done -> (next stitch)

Signals: the needle driver tip's distance to the wound (and whether it is
closing in) and which side of it it
is on (a sign flip close to the wound = the needle crossed = a bite), the gap
between the two instrument tips (tying), and new stitches being confirmed on
quiet frames (done). It's coarse, but enough to drive a tutorial that advances
by itself; the viewer always keeps a manual "next step" fallback.
"""
from __future__ import annotations

import numpy as np

from .geometry import project_to_polyline

PHASES = ("idle", "approach", "bite", "pull", "tie", "done")


class PhaseMachine:
    def __init__(self, wounds: list[dict], approach_mm=25.0, bite_mm=5.0, cross_mm=8.0,
                 tie_gap_mm=30.0, hold_s=1.0):
        self.wounds = wounds
        self.phase = "idle"
        self.since = 0.0
        self.prev_d = None
        self.prev_dist = None
        self.last_seen = {}
        self.last_tip = {}
        self.events: list[dict] = []
        self.approach_mm, self.bite_mm, self.cross_mm = approach_mm, bite_mm, cross_mm
        self.tie_gap_mm, self.hold_s = tie_gap_mm, hold_s

    def _go(self, t, p):
        if p != self.phase:
            self.events.append(dict(t=round(t, 2), type="phase", phase=p))
            self.phase, self.since = p, t

    def _nearest(self, tip):
        best = None
        for w in self.wounds:
            s, d, _ = project_to_polyline(np.asarray(tip)[None], np.asarray(w["polyline"]))
            if best is None or abs(d[0]) < abs(best[2]):
                best = (w["id"], float(s[0]), float(d[0]))
        return best

    def update(self, t: float, tools: list[dict], n_confirmed_before: int, n_confirmed: int) -> str:
        for tl in tools:
            self.last_seen[tl["id"]] = t
            self.last_tip[tl["id"]] = np.asarray(tl["tip"], float)
        # instruments flicker out when they cross; hold the last position briefly
        tip = {k: v for k, v in self.last_tip.items() if t - self.last_seen[k] < self.hold_s}
        drv, frc = tip.get("R"), tip.get("L")
        if not self.wounds:
            return self.phase
        if drv is None:
            wid, s_tip, dsign, dist = None, None, 0.0, 1e9
        else:
            wid, s_tip, dsign = self._nearest(drv)
            dist = abs(dsign)
        gap = float(np.linalg.norm(drv - frc)) if drv is not None and frc is not None else 1e9
        closing = self.prev_dist is not None and dist < 70 and self.prev_dist - dist > 0.8
        self.prev_dist = dist if dist < 1e8 else None
        crossed = (self.prev_d is not None and dsign != 0 and np.sign(dsign) != np.sign(self.prev_d)
                   and dist < self.cross_mm and abs(self.prev_d) < self.cross_mm)
        if dsign != 0:
            self.prev_d = dsign
        if crossed:
            self.events.append(dict(t=round(t, 2), type="needle_cross", wound_id=wid, s=round(s_tip, 1)))

        p = self.phase
        if n_confirmed > n_confirmed_before:
            self.events.append(dict(t=round(t, 2), type="stitch_done", count=n_confirmed))
            self._go(t, "done")
        elif p in ("idle", "done"):
            if not (p == "done" and t - self.since < 0.3) and (dist < self.approach_mm or closing):
                self._go(t, "approach")
        elif p == "approach":
            if crossed or dist < self.bite_mm:
                self._go(t, "bite")
            elif dist > 70:
                self._go(t, "idle")
        elif p == "bite":
            if dist > 6 and t - self.since > 0.3:
                self._go(t, "pull")
        elif p == "pull":
            if gap < self.tie_gap_mm and dist < 15 and t - self.since > 0.4:
                self._go(t, "tie")
            elif dist > 60:
                self._go(t, "idle")
        elif p == "tie":
            if dist > 30 and gap > 40:
                self._go(t, "idle")
        return self.phase


def smooth_phases(frames: list[dict], events: list[dict], min_s: float = 0.4) -> list[dict]:
    """Real video makes the step machine flicker (a tool tip drops out for a
    frame, the driver hovers at the approach radius). Absorb any step shorter
    than ``min_s`` into the step before it, then rebuild the phase events.
    'done' is always kept: it is tied to a confirmed stitch."""
    if not frames:
        return events
    runs = []  # [phase, first_idx, last_idx]
    for i, f in enumerate(frames):
        if runs and runs[-1][0] == f["phase"]:
            runs[-1][2] = i
        else:
            runs.append([f["phase"], i, i])
    out = []
    for r in runs:
        dur = frames[r[2]]["t"] - frames[r[1]]["t"]
        if out and r[0] != "done" and dur < min_s:
            out[-1][2] = r[2]
        elif out and out[-1][0] == r[0]:
            out[-1][2] = r[2]
        else:
            out.append(r)
    for p, a, b in out:
        for i in range(a, b + 1):
            frames[i]["phase"] = p
    kept = [e for e in events if e["type"] != "phase"]
    kept += [dict(t=frames[a]["t"], type="phase", phase=p) for p, a, b in out
             if not (a == 0 and p == "idle")]
    return sorted(kept, key=lambda e: e["t"])
