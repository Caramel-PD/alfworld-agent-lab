#!/bin/bash
cd /home/zhangbo/workspace/alfworld_v7
bash serve.sh 7 18790 > logs/jobs/voc.vllm.log 2>&1 &
VPID=$!
trap "kill $VPID 2>/dev/null; wait $VPID 2>/dev/null" EXIT
for i in $(seq 1 60); do curl -s -m 3 http://127.0.0.1:18790/v1/models >/dev/null && break; kill -0 $VPID || exit 1; sleep 5; done
source venv/bin/activate
export ALFWORLD_DATA=/home/zhangbo/workspace/alfworld_v7/data
cd code && python -m v7.voc --port 18790 --points 240 2>&1 | grep --line-buffered -v -E "Warning|it/s\]|Initializ|Overall we|Evaluating with|Training with"
echo "VOC_EXIT ${PIPESTATUS[0]}"
