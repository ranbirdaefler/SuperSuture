#!/usr/bin/env bash
# Starts each Addendum F job as soon as setup.sh has prepared what it needs (1x H100: both on GPU 0).
W=$HOME/work; cd "$W"
L() { echo "$(date -u +%FT%TZ)  $*" | tee -a logs/autostart.log; }
until grep -q "clips: " logs/setup.log 2>/dev/null; do sleep 30; done
n=$(ls surgpico/clips/*.npy 2>/dev/null | wc -l)
if [ "$n" -ne 314 ]; then L "STOP: $n clips, expected 314"; exit 1; fi
(cd surgpico/repo && CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1 nohup "$W"/.venv_sp/bin/python \
   "$W"/surgpico/hook/save_test_predictions.py --dataset aixsuture --labels "$W"/data/OSATS.xlsx \
   --clips "$W"/surgpico/clips --protocol official --level_cap 4 --seed 0 --out "$W"/surgpico/results \
   > "$W"/logs/seed0.log 2>&1 &)
L "Surg-Pico seed 0 started"
until grep -q "setup finished" logs/setup.log 2>/dev/null; do sleep 30; done
CUDA_VISIBLE_DEVICES=0 nohup .venv_xaqa/bin/python -m vllm.entrypoints.openai.api_server \
  --model xaqa/models/X-AQA-9B --served-model-name X-AQA-9B --host 127.0.0.1 --port 8019 \
  --dtype bfloat16 --max-model-len 65536 --gpu-memory-utilization 0.55 --max-num-seqs 4 \
  --max-num-batched-tokens 8192 --limit-mm-per-prompt '{"image":1,"video":1}' \
  --trust-remote-code --enforce-eager > logs/vllm.log 2>&1 &
for i in $(seq 180); do curl -sf http://127.0.0.1:8019/v1/models >/dev/null && break; sleep 10; done
if ! curl -sf http://127.0.0.1:8019/v1/models >/dev/null; then L "STOP: vLLM did not start (logs/vllm.log)"; exit 1; fi
L "vLLM up"
nohup .venv_xaqa/bin/python xaqa_run.py xaqa predictions > logs/xaqa.log 2>&1 &
L "X-AQA scoring started"
