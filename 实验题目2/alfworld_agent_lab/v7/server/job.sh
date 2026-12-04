#!/bin/bash
# usage: bash job.sh GPU PORT LOGNAME -- <v7.run args without --port>
# Starts a private vLLM on one GPU, runs the experiment, then always stops vLLM to release the card.
cd /home/zhangbo/workspace/alfworld_v7
GPU=$1; PORT=$2; NAME=$3; shift 4
mkdir -p logs/jobs
bash serve.sh $GPU $PORT > logs/jobs/$NAME.vllm.log 2>&1 &
VPID=$!
trap "kill $VPID 2>/dev/null; wait $VPID 2>/dev/null" EXIT
for i in $(seq 1 60); do curl -s -m 3 http://127.0.0.1:$PORT/v1/models >/dev/null && break; kill -0 $VPID || { echo "vLLM died"; exit 1; }; sleep 5; done
source venv/bin/activate
export ALFWORLD_DATA=/home/zhangbo/workspace/alfworld_v7/data
export WEIGHTS_SHA256=$(sha256sum models/Qwen2.5-7B-Instruct.sha256 | cut -c1-64)
cd code
python -m v7.run --port $PORT "$@" 2>&1 | grep --line-buffered -v -E "Warning|it/s\]|Initializ|Overall we|Evaluating with"
echo "JOB_EXIT ${PIPESTATUS[0]}"
