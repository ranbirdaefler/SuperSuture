"""MediSC-style baseline (team MediSC_OyeSS, OSS 2025 Task 3, HOTA 0.16): RTMDet tool detector + top-down
HRNet keypoints, in their MMPose fork (github.com/Dan-Dan-99/MediSC_OyeSS, Apache-2.0).

    python pipeline/baselines/medisc_data.py --repo third_party/MediSC_OyeSS

What they published for Task 3: the detector config (configs/Co-DETR_tools.py, which despite its name is an RTMDet-m
recipe: 640 px, batch 16, AdamW 4e-3, 200 epochs, EMA) and a vanilla MMPose fork. The keypoint stage config was not
released, so we use the stock MMPose HRNet-W32 top-down recipe from their fork
(td-hm_hrnet-w32_8xb64-210e_coco-256x192.py) with one 9-keypoint head (tip/joint/back of each of our 3 tools).

Writes, from the same COCO sets our detector trains on (datasets/tools = training students, datasets/tools_val):
    data/medisc/det_{train,val}.json    boxes, their class names (Scissors, Tweezers, Needle Holder, Needle)
    data/medisc/pose_{train,val}.json   one category "tool", 9 keypoints, only the 3 of the box's tool filled
    <repo>/Task3/configs/ours/det.py, pose.py, tools9_info.py
Class mapping: driver -> Needle Holder, forceps -> Tweezers, needle -> Needle (Scissors never present).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DET_CLASSES = ["Scissors", "Tweezers", "Needle Holder", "Needle"]
OURS_TO_DET = {"driver": 3, "forceps": 2, "needle": 4}          # category ids (1-based) in DET_CLASSES
SLOT = {"driver": 0, "forceps": 1, "needle": 2}                 # keypoints 3*slot .. 3*slot+2
KP_NAMES = [f"{t}_{k}" for t in ("driver", "forceps", "needle") for k in ("tip", "joint", "back")]


def convert(src: Path, dst_det: Path, dst_pose: Path):
    coco = json.load(open(src / "annotations.json"))
    cats = {c["id"]: c["name"] for c in coco["categories"]}
    det = {"images": coco["images"], "annotations": [],
           "categories": [{"id": i + 1, "name": n} for i, n in enumerate(DET_CLASSES)]}
    pose = {"images": coco["images"], "annotations": [],
            "categories": [{"id": 1, "name": "tool", "keypoints": KP_NAMES, "skeleton": []}]}
    for an in coco["annotations"]:
        tool = cats[an["category_id"]]
        if tool not in OURS_TO_DET:
            continue
        det["annotations"].append({**an, "category_id": OURS_TO_DET[tool], "keypoints": None})
        kp = [0.0] * 27
        s = SLOT[tool] * 9
        kp[s:s + 9] = an["keypoints"]
        pose["annotations"].append({**an, "category_id": 1, "keypoints": kp})
    for d in det["annotations"]:
        d.pop("keypoints", None)
    json.dump(det, open(dst_det, "w")); json.dump(pose, open(dst_pose, "w"))
    return len(det["images"]), len(det["annotations"])


DET_CFG = """_base_ = ['../Co-DETR_tools.py']
# their detector recipe unchanged; only data paths, no wandb, Windows-safe worker start
data_root = {data_root!r}
metainfo = dict(classes=('Scissors', 'Tweezers', 'Needle Holder', 'Needle'),
                palette=[(255,0,0), (0,255,0), (0,0,255), (255,255,0)])
train_dataloader = dict(dataset=dict(data_root=data_root, ann_file={det_train!r}, data_prefix=dict(img='tools/images/')))
val_dataloader = dict(dataset=dict(data_root=data_root, ann_file={det_val!r}, data_prefix=dict(img='tools_val/images/')))
test_dataloader = val_dataloader
val_evaluator = dict(ann_file={det_val!r})
test_evaluator = val_evaluator
visualizer = dict(_delete_=True, type='DetLocalVisualizer', vis_backends=[dict(type='LocalVisBackend')], name='visualizer')
env_cfg = dict(mp_cfg=dict(mp_start_method='spawn'))
"""

POSE_CFG = """_base_ = ['./hrnet_w32_base.py']
# stock HRNet-W32 top-down recipe (their fork); 9 keypoints = tip/joint/back of driver, forceps, needle
data_root = {data_root!r}
metainfo = dict(from_file={info!r})
model = dict(head=dict(out_channels=9))
train_dataloader = dict(dataset=dict(data_root=data_root, metainfo=metainfo, ann_file={pose_train!r},
                                     data_prefix=dict(img='tools/images/')))
val_dataloader = dict(dataset=dict(data_root=data_root, metainfo=metainfo, ann_file={pose_val!r}, bbox_file=None,
                                   data_prefix=dict(img='tools_val/images/')))
test_dataloader = val_dataloader
val_evaluator = dict(ann_file={pose_val!r})
test_evaluator = val_evaluator
env_cfg = dict(mp_cfg=dict(mp_start_method='spawn'))
"""

INFO = """dataset_info = dict(
    dataset_name='supersuture_tools9',
    paper_info=dict(),
    keypoint_info={{{kps}}},
    skeleton_info={{}},
    joint_weights=[1.0] * 9,
    sigmas=[0.025] * 9)
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=str(ROOT / "third_party" / "MediSC_OyeSS"))
    ap.add_argument("--out", default=str(ROOT / "data" / "medisc"))
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    ds = ROOT / "datasets"
    for split, src in (("train", ds / "tools"), ("val", ds / "tools_val")):
        n, m = convert(src, out / f"det_{split}.json", out / f"pose_{split}.json")
        print(f"{split}: {n} images, {m} tool boxes")
    cfg = Path(a.repo) / "Task3" / "configs" / "ours"
    cfg.mkdir(parents=True, exist_ok=True)
    p = lambda q: str(Path(q).resolve()).replace("\\", "/")
    kps = ", ".join(f"{i}: dict(name='{n}', id={i}, color=[255, 0, 0], type='upper', swap='')" for i, n in enumerate(KP_NAMES))
    (cfg / "tools9_info.py").write_text(INFO.format(kps=kps))
    # their fork renamed _base_/default_runtime.py to default_runtime_pose.py; the stock HRNet config still
    # points at the old name, so copy it with only that line changed
    hr = (Path(a.repo) / "Task3" / "configs" / "body_2d_keypoint" / "topdown_heatmap" / "coco"
          / "td-hm_hrnet-w32_8xb64-210e_coco-256x192.py").read_text()
    hr = hr.replace("_base_ = ['../../../_base_/default_runtime.py']", "_base_ = ['../_base_/default_runtime_pose.py']")
    (cfg / "hrnet_w32_base.py").write_text(hr)
    (cfg / "det.py").write_text(DET_CFG.format(data_root=p(ds) + "/", det_train=p(out / "det_train.json"), det_val=p(out / "det_val.json")))
    (cfg / "pose.py").write_text(POSE_CFG.format(data_root=p(ds) + "/", info=p(cfg / "tools9_info.py"),
                                                 pose_train=p(out / "pose_train.json"), pose_val=p(out / "pose_val.json")))
    print("configs ->", cfg)


if __name__ == "__main__":
    main()
