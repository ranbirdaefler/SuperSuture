#!/usr/bin/env bash
# Runs the listed Addendum H runs of one backbone one after another on GPU 0. Waits for a run that is already going,
# skips one that has finished, and copies each finished run (without the 100-epoch checkpoints) to the shared filesystem.
#   usage: lane.sh swin|i3d "1 2" [extra train.py args]
W=$HOME/workH; HERE=$(cd "$(dirname "$0")" && pwd); m=$1; runs=$2; shift 2
# Swin-T beside I3D on one machine: read frames from disk (preloading needs ~130 GB RAM; Addendum H allows this for speed)
[ $# -eq 0 ] && [ "$m" = swin ] && set -- --data_preloading False -j 8
L() { echo "$(date -u +%FT%TZ)  $*" | tee -a "$W/logs/lanes.log"; }
P=/lambda/nfs/claude/addendumH_results; mkdir -p "$P"
for r in $runs; do
  d=$W/runs/${m}_run$r
  while pgrep -f "run_tsn.py.*/${m}_run$r/" >/dev/null; do sleep 60; done
  if [ -s "$d/test_probs.csv" ]; then
    L "$m run $r finished"
  else
    [ -d "$d" ] && { L "$m run $r has no test predictions; moving it aside and running it again"; mv "$d" "$d.failed.$(date +%s)"; }
    L "$m run $r started ($*)"
    CUDA_VISIBLE_DEVICES=0 bash "$HERE/run_one.sh" "$m" "$r" "$@"
    L "$m run $r exited with $?; test videos: $(( $(cat "$d/test_probs.csv" 2>/dev/null | wc -l) - 1 ))"
  fi
  rsync -a --exclude '*.pth.tar' "$d" "$P"/ && L "$m run $r copied to $P"
done
L "$m lane done: $runs"
