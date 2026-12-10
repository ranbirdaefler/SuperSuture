"""Repair label files hit by the old label-page seek bug (fixed 10 Dec 2026).

When the page asked the video for a time it was already at, no "seeked" event
came, so a frame's record (with its time "t") stayed loaded while the person
moved on and clicked points on another frame. Those records were then saved
under the new frame number but kept the old "t", and labels_to_dataset.py reads
the image at "t": several different point sets ended up on one image.

For each record whose frame number and t disagree by more than 0.2 s:
- same points as the genuine record at that t -> an untouched copy, dropped
- different points -> they were clicked on the frame-number image, t := frame / fps
(checked by eye on C48S and A41X: the points fit the frame-number image).

Writes a backup next to each changed file (<name>.bak-times).
    python pipeline/fix_label_times.py data/labels data/labels_rechecked
"""
import json, shutil, sys
from pathlib import Path


def fix(path: Path) -> str:
    d = json.loads(path.read_text())
    fps = d.get("fps") or 29.97
    fr = d.get("frames", [])
    ok = lambda x: abs(x["frame"] / fps - x["t"]) <= 0.2
    genuine = {round(x["t"], 1): x for x in fr if ok(x)}
    out, dropped, retimed = [], 0, 0
    for x in fr:
        if ok(x):
            out.append(x); continue
        g = genuine.get(round(x["t"], 1))
        if g is not None and json.dumps(g["tools"]) == json.dumps(x["tools"]):
            dropped += 1; continue
        x["t"] = round(x["frame"] / fps, 3); retimed += 1; out.append(x)
    if dropped or retimed:
        shutil.copy2(path, path.with_name(path.name + ".bak-times"))
        d["frames"] = sorted(out, key=lambda x: x["frame"])
        path.write_text(json.dumps(d, indent=1))
    return f"{path.name}: {len(fr)} frames, {retimed} re-timed, {dropped} duplicate copies dropped"


if __name__ == "__main__":
    for folder in sys.argv[1:] or ["data/labels"]:
        for p in sorted(Path(folder).glob("*.labels.json")):
            print(fix(p))
