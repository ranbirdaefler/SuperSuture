#!/usr/bin/env bash
# One training run of the AIxSuture authors' TSN, through run_tsn.py.  usage: run_one.sh swin|i3d <run number> [extra train.py args]
set -euo pipefail
W=$HOME/workH; HERE=$(cd "$(dirname "$0")" && pwd)
m=$1; r=$2; shift 2
case $m in
  swin) A=(--exp swin_tiny --arch SWINTransformer_T) ;;
  i3d)  A=(--exp i3d --arch Inception3D --pretrain_path "$W/weights/rgb_imagenet.pt") ;;
  *) echo "unknown model $m"; exit 1 ;;
esac
OUT=$W/runs/${m}_run$r; mkdir -p "$OUT"
cd "$W/code"
exec "$W/.venv/bin/python" "$HERE/run_tsn.py" "$W/code" "$OUT/test_probs.csv" -- \
  "${A[@]}" --data_path "$W/frames/frames_5fps" --out "$OUT" --split 70_15_15 \
  --snippet_length 64 --num_segments 12 --epochs 400 --do_test True "$@" > "$OUT/console.log" 2>&1
