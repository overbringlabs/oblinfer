#!/bin/bash
# flat-form serve smoke (v1's nested bash -c quoting died before exec). One boot per invocation;
# gpu-run.sh wraps THIS script so the lock spans boot+calls+kill.
SNAP=/DATA/llm/huggingface/hub/models--RadixArk--DaisyRose-27B-NVFP4/snapshots/d7a485994f1cc0c756efb9f157a9842b2df703fc
SRV=/home/tisaak/work/ob-38/native/build-q38srv/apps/serve/ingine-serve
LOG=/home/tisaak/inkling-bar/serve2-$TAG.log
$SRV --engine --host 127.0.0.1 --port 10095 --model-id qwen38-27b --model-dir "$SNAP" \
  --max-ctx 262144 --dense-fp8 --kv-fp8 --spec --no-vision --park-mb 0 --log-level INFO > $LOG 2>&1 &
PID=$!
OK=0
for i in $(seq 1 80); do
  sleep 3
  kill -0 $PID 2>/dev/null || break
  if curl -s -m 3 http://127.0.0.1:10095/health | grep -q ok; then OK=1; break; fi
done
echo "HEALTH=$OK pid=$PID" >> $LOG
if [ $OK = 1 ]; then
  curl -s -m 300 http://127.0.0.1:10095/v1/chat/completions -H 'Content-Type: application/json' \
    -d '{"messages":[{"role":"user","content":"Name the capital of France in one word."}],"temperature":0,"max_tokens":8}' >> $LOG
  echo >> $LOG
  curl -s -m 300 http://127.0.0.1:10095/v1/chat/completions -H 'Content-Type: application/json' \
    -d '{"messages":[{"role":"user","content":"Name the capital of France in one word."},{"role":"assistant","content":"Paris"},{"role":"user","content":"And its country, one word."}],"temperature":0,"max_tokens":8}' >> $LOG
  echo >> $LOG
  curl -s -m 300 http://127.0.0.1:10095/v1/chat/completions -H 'Content-Type: application/json' \
    -d '{"messages":[{"role":"user","content":"Name an Italian city famous for its leaning tower, one word."}],"temperature":0,"max_tokens":8}' >> $LOG
  echo >> $LOG
fi
kill $PID 2>/dev/null
wait $PID 2>/dev/null
echo BOOT-CLOSED >> $LOG
