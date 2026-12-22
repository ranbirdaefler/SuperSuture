#!/usr/bin/env bash
# Addendum I lane: waits for the Addendum H run now in this slot, then runs the listed rounds one after another on GPU 0.
#   usage: rounds_lane.sh <i3d run number to wait for> <job> [<job> ...]     job = i3d:round1 | i3d:round2 | surgpico:round1 | surgpico:round2
# Arguments of every run are those of the official-split runs (Addenda F and H); only the split lists differ.
set -u
H=$(cd "$(dirname "$0")" && pwd); W=$HOME/workH; O=$HOME/workI; J=$H/rounds_addendum_I.json
P=/lambda/nfs/claude/addendumI_results; mkdir -p "$O/logs" "$O/runs" "$P"
L() { echo "$(date -u +%FT%TZ)  $*" | tee -a "$O/logs/lane.log"; }

i3d() {
  cd "$W/code" && CUDA_VISIBLE_DEVICES=0 "$W/.venv/bin/python" "$H/run_tsn_round.py" "$J" "$1" "$W/code" "$2/test_probs.csv" -- \
    --exp i3d --arch Inception3D --pretrain_path "$W/weights/rgb_imagenet.pt" --data_path "$W/frames/frames_5fps" --out "$2" \
    --split 70_15_15 --snippet_length 64 --num_segments 12 --epochs 400 --do_test True --data_preloading False -j 16 > "$2/console.log" 2>&1
}
surgpico() {
  cd "$HOME/work/surgpico/repo" && CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1 "$HOME/work/.venv_sp/bin/python" "$H/run_surgpico_round.py" "$J" "$1" \
    --dataset aixsuture --labels "$HOME/work/data/OSATS.xlsx" --clips "$HOME/work/surgpico/clips" --protocol official --level_cap 4 --seed 0 \
    --out "$2" > "$2/console.log" 2>&1
}

w=$1; shift
L "waiting for I3D run $w; then: $*"
while pgrep -f "run_tsn.py.*/i3d_run$w/" >/dev/null; do sleep 20; done
L "I3D run $w is no longer running; its test predictions: $(( $(cat "$W/runs/i3d_run$w/test_probs.csv" 2>/dev/null | wc -l) - 1 )) videos"
for job in "$@"; do
  m=${job%%:*}; r=${job##*:}; d=$O/runs/${m}_$r
  if [ -e "$d/DONE" ]; then L "$job already done"; continue; fi
  [ -d "$d" ] && { mv "$d" "$d.failed.$(date +%s)"; L "$job had started before without finishing; moved aside"; }
  mkdir -p "$d"; L "$job started"
  "$m" "$r" "$d"; code=$?
  n=$(cat "$d"/*test_probs.csv "$d"/*_test_predictions.csv 2>/dev/null | wc -l)
  L "$job exited with $code; prediction rows incl. header: $n"
  [ $code -eq 0 ] && touch "$d/DONE"
  rsync -a --exclude '*.pth.tar' "$d" "$P"/ && rsync -a "$O/logs/lane.log" "$P/lane_$(hostname).log" && L "$job copied to $P"
done
L "lane finished"
