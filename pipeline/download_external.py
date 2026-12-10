"""Download the CC BY 4.0 Roboflow sets we may mix into training.

    .venv\\Scripts\\python -m pip install roboflow
    .venv\\Scripts\\python pipeline\\download_external.py

Asks for your Roboflow API key (roboflow.com > Settings > API Keys; free
account) unless ROBOFLOW_API_KEY is set. The key is not saved. Each set lands in
data/external/<name>/ in COCO format.
"""
import getpass
import os
from pathlib import Path

SETS = [  # (workspace, project, folder)
    ("bblab", "needle-detection-frz22", "bblab_needle"),
    ("practicum-ii-iii", "suturing-kit-tools-final", "suturing_kit_tools"),
]


def main() -> None:
    from roboflow import Roboflow
    key = os.environ.get("ROBOFLOW_API_KEY") or getpass.getpass("Roboflow API key (not shown, not saved): ").strip()
    rf = Roboflow(api_key=key)
    root = Path(__file__).resolve().parent.parent / "data" / "external"
    for ws, proj, folder in SETS:
        p = rf.workspace(ws).project(proj)
        versions = sorted(int(v.version.split("/")[-1]) for v in p.versions())
        v = versions[-1]
        print(f"{ws}/{proj}: downloading version {v} ...")
        p.version(v).download("coco", location=str(root / folder), overwrite=True)
    print("done ->", root)


if __name__ == "__main__":
    main()
