"""Stitch quality metrics (the simple input -> output map).

Reference rule used for spacing: stitch spacing ~ bite (entry-to-edge distance),
with entry and exit equidistant from the wound edge.
"""
from __future__ import annotations

import numpy as np

from .geometry import project_to_polyline


def stitch_metrics(wounds: list[dict], stitches: list[dict]) -> dict:
    by_id = {w["id"]: w for w in wounds}
    per = []
    for st in stitches:
        w = by_id.get(st["wound_id"])
        if w is None:
            continue
        poly = np.asarray(w["polyline"], float)
        pts = np.array([st["a"], st["b"], st["knot"]], float)
        s, d, tang = project_to_polyline(pts, poly)
        ab = pts[1] - pts[0]
        ab /= np.linalg.norm(ab) + 1e-9
        angle = float(np.degrees(np.arccos(np.clip(abs(ab @ tang[0]), 0, 1))))
        bite_a, bite_b = abs(d[0]), abs(d[1])
        per.append(dict(
            id=st["id"], wound_id=st["wound_id"], s=float(np.mean(s[:2])),
            bite_a=round(bite_a, 2), bite_b=round(bite_b, 2),
            asymmetry=round(abs(bite_a - bite_b), 2),
            angle_deg=round(angle, 1),
            knot_offset=round(abs(d[2]), 2),
            length=round(float(np.linalg.norm(pts[1] - pts[0])), 2),
            t=st.get("t_first"),
        ))
    # spacing along each wound
    for wid in {p["wound_id"] for p in per}:
        row = sorted([p for p in per if p["wound_id"] == wid], key=lambda p: p["s"])
        for i, p in enumerate(row):
            gaps = []
            if i > 0:
                gaps.append(p["s"] - row[i - 1]["s"])
            if i < len(row) - 1:
                gaps.append(row[i + 1]["s"] - p["s"])
            p["spacing"] = round(float(np.mean(gaps)), 2) if gaps else None
    summary = {}
    if per:
        bites = [(p["bite_a"] + p["bite_b"]) / 2 for p in per]
        sp = [p["spacing"] for p in per if p["spacing"] is not None]
        times = sorted(p["t"] for p in per if p["t"] is not None)
        summary = dict(
            count=len(per),
            mean_bite=round(float(np.mean(bites)), 2),
            mean_asymmetry=round(float(np.mean([p["asymmetry"] for p in per])), 2),
            mean_angle_dev=round(float(np.mean([abs(90 - p["angle_deg"]) for p in per])), 1),
            mean_spacing=round(float(np.mean(sp)), 2) if sp else None,
            spacing_cv=round(float(np.std(sp) / np.mean(sp)), 3) if len(sp) > 1 else None,
            spacing_to_bite=round(float(np.mean(sp) / np.mean(bites)), 2) if sp else None,
            sec_per_stitch=round(float(np.mean(np.diff(times))), 1) if len(times) > 1 else None,
        )
    return dict(per_stitch=sorted(per, key=lambda p: p["id"]), summary=summary)
