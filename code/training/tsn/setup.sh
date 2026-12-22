#!/usr/bin/env bash
# Addendum H setup (lambda-h100-2): AIxSuture videos from Zenodo (md5-checked), the AIxSuture authors' code at a
# fixed commit, a Python environment, Kinetics-400 weights, and frames at 5 fps made with the authors' preprocessing.py.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
W=${W:-$HOME/workH}; mkdir -p "$W"/data/zips "$W"/data/videos "$W"/logs "$W"/weights; cd "$W"
log() { echo "$(date -u +%FT%TZ)  $*" | tee -a logs/setup.log; }
log "GPU: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader)"

# 1. AIxSuture (Zenodo 7940583, CC BY-NC-ND 4.0), every file md5-checked
python3 - <<'PY'
import json, urllib.request
r = json.load(urllib.request.urlopen('https://zenodo.org/api/records/7940583'))
with open('data/zips/urls.txt', 'w') as fh, open('data/zips/md5.txt', 'w') as m:
    for f in r['files']:
        name = f.get('key') or f.get('filename')
        url = (f.get('links') or {}).get('self') or (f.get('links') or {}).get('content')
        fh.write(f"{url}\t{name}\n"); m.write(f"{f['checksum'].split(':')[-1]}  {name}\n")
print(len(r['files']), 'files listed')
PY
log "downloading AIxSuture"
python3 "$HERE/fastdl.py" data/zips 48 | tee -a logs/download.log && log "AIxSuture md5 OK"
cp data/zips/OSATS.xlsx data/OSATS.xlsx
for z in data/zips/*.zip; do unzip -q -o "$z" -d data/unzipped; done
find data/unzipped -name '*.mp4' -exec mv -n {} data/videos/ \;
log "videos: $(ls data/videos/*.mp4 | wc -l)"
rm -rf data/unzipped data/zips/*.zip

# 2. the authors' code at the commit read for Addendum H
git clone -q https://gitlab.com/nct_tso_public/aixsuture.git code && git -C code checkout -q 521a6db5ac737a85213a626ba9a0d72d6db93038
log "code: $(git -C code rev-parse HEAD)"

# 3. environment: the machine's PyTorch plus the packages the code imports
python3 -m venv --system-site-packages .venv
.venv/bin/pip install -q "numpy==$(/usr/bin/python3 -c 'import numpy;print(numpy.__version__)')" "opencv-python-headless<4.11" parse torchmetrics tensorboard openpyxl seaborn tqdm
.venv/bin/pip freeze > logs/pip_freeze.txt
.venv/bin/python -c "import torch,torchvision,torchmetrics,cv2;print('torch',torch.__version__,'torchvision',torchvision.__version__,'torchmetrics',torchmetrics.__version__,'cv2',cv2.__version__)" | tee -a logs/setup.log

# 4. weights: I3D Kinetics-400 (pytorch-i3d rgb_imagenet.pt, as in the README) and torchvision's Swin3D-T KINETICS400_V1
curl -sSL -o weights/rgb_imagenet.pt https://github.com/piergiaj/pytorch-i3d/raw/master/models/rgb_imagenet.pt
sha256sum weights/rgb_imagenet.pt | tee -a logs/setup.log
.venv/bin/python -c "from torchvision.models.video import swin3d_t; swin3d_t(weights='KINETICS400_V1'); print('swin3d_t weights cached')" | tee -a logs/setup.log

# 5. frames at 5 fps (paper) with the authors' extract_frames, one video per process; then the labels file beside them
mkdir -p frames
ls data/videos/*.mp4 | xargs -P "$(nproc)" -I{} .venv/bin/python -I "$HERE/extract_one.py" "$W/code" {} "$W/frames" > logs/extract.log 2>&1
cp data/OSATS.xlsx frames/frames_5fps/OSATS.xlsx
log "frame folders: $(ls -d frames/frames_5fps/*/ | wc -l); frames: $(find frames/frames_5fps -name '*.jpg' | wc -l)"
log "setup finished"
