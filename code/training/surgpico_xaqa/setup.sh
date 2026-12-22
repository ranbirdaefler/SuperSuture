#!/usr/bin/env bash
# Addendum F server setup: AIxSuture from Zenodo, Surg-Pico (pinned, hash-checked) and X-AQA-9B.
# Run once on the rented Ubuntu GPU machine:  bash setup.sh  (expects REPO_SHA256.txt and
# save_test_predictions.py beside it, copied from the PC's surgpico folder).
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
W=${W:-$HOME/work}
mkdir -p "$W"/data/zips "$W"/data/videos "$W"/logs "$W"/surgpico/hook "$W"/predictions
cd "$W"
log() { echo "$(date -u +%FT%TZ)  $*" | tee -a logs/setup.log; }

log "GPUs:"; nvidia-smi --query-gpu=index,name,memory.total --format=csv | tee -a logs/setup.log
for t in ffmpeg ffprobe unzip curl; do command -v $t >/dev/null || { log "missing $t"; exit 1; }; done
log "ffmpeg $(ffmpeg -version | head -1 | cut -d' ' -f3)"

# 1. AIxSuture (Zenodo record 7940583, CC BY-NC-ND 4.0): every file, md5-checked
python3 - <<'EOF'
import json, urllib.request
r = json.load(urllib.request.urlopen('https://zenodo.org/api/records/7940583'))
with open('data/zips/urls.txt', 'w') as fh, open('data/zips/md5.txt', 'w') as m:
    for f in r['files']:
        name = f.get('key') or f.get('filename')
        url = (f.get('links') or {}).get('self') or (f.get('links') or {}).get('content')
        fh.write(f"{url}\t{name}\n")
        m.write(f"{f['checksum'].split(':')[-1]}  {name}\n")
print(len(r['files']), 'files listed')
EOF
log "downloading AIxSuture"
python3 "$HERE/fastdl.py" data/zips 48 | tee -a logs/download.log && log "AIxSuture md5 OK"
cp data/zips/OSATS.xlsx data/OSATS.xlsx
for z in data/zips/*.zip; do unzip -q -o "$z" -d data/unzipped; done
find data/unzipped -name '*.mp4' -exec mv -n {} data/videos/ \;
log "videos: $(ls data/videos/*.mp4 | wc -l)"

# 2. Surg-Pico at the pinned commit, every file checked against the PC's hashes
git clone -q https://github.com/JK-rez/Surg-Pico surgpico/repo
git -C surgpico/repo checkout -q 1bbbcefb20bfab8e6082c35e9a5a702ac0706f5d
cp "$HERE/REPO_SHA256.txt" surgpico/ && cp "$HERE/save_test_predictions.py" surgpico/hook/
(cd surgpico/repo && sha256sum -c --quiet ../REPO_SHA256.txt) && log "Surg-Pico code matches the PC's hashes"
python3 -m venv --system-site-packages .venv_sp
.venv_sp/bin/pip install -q -r surgpico/repo/requirements.txt
.venv_sp/bin/python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())" | tee -a logs/setup.log
# clips with the repository's prepare.py, one process per video (each video's output is independent)
mkdir -p surgpico/clips tmp
ls "$W"/data/videos/*.mp4 | xargs -P "$(nproc)" -I{} bash -c 'v=$(basename {} .mp4); mkdir -p tmp/$v; ln -sf {} tmp/$v/; .venv_sp/bin/python surgpico/repo/prepare.py --src tmp/$v --out surgpico/clips >/dev/null'
log "clips: $(ls surgpico/clips/*.npy | wc -l)"

# 3. X-AQA at a pinned commit, its released weights, vLLM
git clone -q https://github.com/Kelly510/X-AQA xaqa
git -C xaqa checkout -q 631ac9869dd9f9aa9286fe1a9b11cd3baac57dfd
python3 -m venv .venv_xaqa
.venv_xaqa/bin/pip install -q vllm opencv-python-headless pyarrow pandas openpyxl nltk huggingface_hub
.venv_xaqa/bin/python -c "from huggingface_hub import snapshot_download; snapshot_download('Kelly0510/X-AQA-9B', local_dir='xaqa/models/X-AQA-9B')" >/dev/null
mkdir -p xaqa/datasets/AIxSuture/videos
cp data/OSATS.xlsx xaqa/datasets/AIxSuture/
for f in data/videos/*.mp4; do ln -sf "$W/$f" xaqa/datasets/AIxSuture/videos/; done
cp "$HERE/xaqa_run.py" .
.venv_xaqa/bin/python xaqa_run.py xaqa predictions --build-only | tee -a logs/setup.log
# keep the dataset, clips and weights on the shared filesystem for the next machine (background)
P=/lambda/nfs/claude/work; mkdir -p $P
nohup bash -c "rsync -a data/OSATS.xlsx data/videos surgpico/clips $P/ && rsync -a xaqa/models $P/xaqa_models/ && echo copied > $P/COPY_DONE" > logs/persist.log 2>&1 &
log "setup finished"
