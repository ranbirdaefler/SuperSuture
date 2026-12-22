#!/usr/bin/env bash
# After seed 0 finishes, train Surg-Pico seeds 1 and 2 one after the other on GPU 0 (same command and settings),
# then copy every prediction file to the shared filesystem.
W=$HOME/work; cd "$W"
L() { echo "$(date -u +%FT%TZ)  $*" | tee -a logs/chain.log; }
run_seed() {
  s=$1
  while pgrep -f "save_test_predictions.py.*--seed" >/dev/null; do sleep 60; done
  L "Surg-Pico seed $s started"
  (cd surgpico/repo && CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1 "$W"/.venv_sp/bin/python \
     "$W"/surgpico/hook/save_test_predictions.py --dataset aixsuture --labels "$W"/data/OSATS.xlsx \
     --clips "$W"/surgpico/clips --protocol official --level_cap 4 --seed $s --out "$W"/surgpico/results \
     > "$W"/logs/seed$s.log 2>&1)
  L "Surg-Pico seed $s exited with $?; prediction files: $(ls surgpico/results/*seed${s}_test_predictions.csv 2>/dev/null | wc -l)"
}
L "chain waiting for seed 0"
run_seed 1
run_seed 2
P=/lambda/nfs/claude/work/addendumF_results; mkdir -p $P
rsync -a surgpico/results predictions logs $P/ && L "results copied to $P"
L "chain finished"
