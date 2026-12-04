#!/bin/bash
# usage: bash worker.sh GPU PORT QUEUE LABEL
# One vLLM per GPU; pops "manifest policy" lines from QUEUE (with a lock) and runs them one game at a time.
cd /home/zhangbo/workspace/alfworld_v7
GPU=$1; PORT=$2; QUEUE=$3; LABEL=$4
LOG=logs/jobs/worker_$GPU.log
bash serve.sh $GPU $PORT > logs/jobs/worker_$GPU.vllm.log 2>&1 &
VPID=$!
trap "kill $VPID 2>/dev/null; wait $VPID 2>/dev/null" EXIT
for i in $(seq 1 60); do curl -s -m 3 http://127.0.0.1:$PORT/v1/models >/dev/null && break; kill -0 $VPID || { echo "vLLM died" >> $LOG; exit 1; }; sleep 5; done
source venv/bin/activate
export ALFWORLD_DATA=/home/zhangbo/workspace/alfworld_v7/data
export WEIGHTS_SHA256=$(sha256sum models/Qwen2.5-7B-Instruct.sha256 | cut -c1-64)
while true; do
  JOB=$(flock $QUEUE.lock bash -c "head -1 $QUEUE; sed -i 1d $QUEUE")
  [ -z "$JOB" ] && break
  set -- $JOB
  echo "$(date +%T) START $JOB" >> $LOG
  (cd code && python -m v7.run --port $PORT --manifest v7/manifests/$1.json --policy $2 --label $LABEL 2>&1 | grep --line-buffered -v -E "Warning|it/s\]|Initializ|Overall we|Evaluating with" >> ../$LOG)
  echo "$(date +%T) END $JOB rc=${PIPESTATUS[0]}" >> $LOG
done
echo "$(date +%T) QUEUE EMPTY" >> $LOG
