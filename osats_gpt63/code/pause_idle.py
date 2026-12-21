"""Addendum A, G3 (pause grounding): idle share (instrument speed < 5 mm/s) in the time
window of each observation that mentions a pause, hesitation, stop, wait or delay (column
`pa`), against the same point's time-shifted windows (`idle0`). Each video's observations are
averaged first, so every video counts equally; 95% percentile interval from 10,000 bootstrap
resamples of students (a student's two identifiers mirror each other, e.g. M45P / P54M).
Run from the release folder:  python code/pause_idle.py"""
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SEED, B = 20261219, 10000

o = pd.read_csv(ROOT / "results" / "grounding_observations.csv")
p = o[o["pa"].astype(bool)].copy()
p["student"] = [min(v, v[::-1]) for v in p["video"]]
pv = p.groupby("video").agg(idle=("idle", "mean"), idle0=("idle0", "mean"),
                            student=("student", "first"))
pv["diff"] = pv["idle"] - pv["idle0"]
studs = pv["student"].unique()
groups = [pv.index[pv["student"] == s].to_numpy() for s in studs]
rng = np.random.default_rng(SEED)
bs = np.empty((B, 3))
for b in range(B):
    rows = pv.loc[np.concatenate([groups[i] for i in rng.integers(0, len(studs), len(studs))])]
    bs[b] = [rows["idle"].mean(), rows["idle0"].mean(), rows["diff"].mean()]
lo, hi = np.percentile(bs, [2.5, 97.5], axis=0)
out = {"description": "Pause observations: mean idle share in cited windows vs time-shifted windows, video-weighted",
       "observations": int(len(p)), "videos": int(len(pv)), "students": int(len(studs)),
       "resamples": B, "seed": SEED}
for j, k in enumerate(["cited", "shifted", "difference"]):
    v = [pv["idle"], pv["idle0"], pv["diff"]][j].mean()
    out[k] = {"value": float(v), "ci_low": float(lo[j]), "ci_high": float(hi[j])}
(ROOT / "results" / "pause_idle.json").write_text(json.dumps(out, indent=1) + "\n")
print(json.dumps(out, indent=1))
