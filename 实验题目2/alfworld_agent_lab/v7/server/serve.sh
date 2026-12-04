#!/bin/bash
# usage: bash serve.sh GPU PORT
cd /home/zhangbo/workspace/alfworld_v7
source venv/bin/activate
export CUDA_VISIBLE_DEVICES=$1 VLLM_NO_USAGE_STATS=1 HF_HUB_OFFLINE=1
exec vllm serve models/Qwen2.5-7B-Instruct --served-model-name qwen2.5-7b-instruct \
  --host 127.0.0.1 --port $2 --dtype bfloat16 --max-model-len 8192 \
  --gpu-memory-utilization 0.45 --seed 42 --generation-config vllm \
  --max-num-seqs 4 --structured-outputs-config '{"backend":"guidance","disable_any_whitespace":true}'
