#!/usr/bin/env bash
# vLLM 0.35 refuses per-request media_io_kwargs unless --trust-request-mm-kwargs is set; X-AQA's own client sends them
# (frame count, fps and indices for each 32-s window). Same server settings as autostart.sh otherwise.
W=$HOME/work; cd "$W"
L() { echo "$(date -u +%FT%TZ)  $*" | tee -a logs/autostart.log; }
CUDA_VISIBLE_DEVICES=0 nohup .venv_xaqa/bin/python -m vllm.entrypoints.openai.api_server \
  --model xaqa/models/X-AQA-9B --served-model-name X-AQA-9B --host 127.0.0.1 --port 8019 \
  --dtype bfloat16 --max-model-len 65536 --gpu-memory-utilization 0.55 --max-num-seqs 4 \
  --max-num-batched-tokens 8192 --limit-mm-per-prompt '{"image":1,"video":1}' \
  --trust-remote-code --enforce-eager --trust-request-mm-kwargs > logs/vllm.log 2>&1 &
for i in $(seq 180); do curl -sf http://127.0.0.1:8019/v1/models >/dev/null && break; sleep 10; done
if ! curl -sf http://127.0.0.1:8019/v1/models >/dev/null; then L "STOP: vLLM did not restart (logs/vllm.log)"; exit 1; fi
L "vLLM restarted with --trust-request-mm-kwargs"
.venv_xaqa/bin/python xaqa_run.py xaqa predictions > logs/xaqa.log 2>&1
L "X-AQA scoring exited with $?"
