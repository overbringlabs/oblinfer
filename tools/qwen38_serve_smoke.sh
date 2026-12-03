#!/bin/bash
# qwen38 generator-port serving smoke (R3 window). The server HOLDS the gpu lock for its whole
# lifecycle (boot + calls + kill) via gpu-run.sh wrapping a subshell - declared on the board:
# <=10 min per boot, two boots. Own process, killed by pid. Artifacts on DISK (C-20261203-01).
BAR=/home/tisaak/inkling-bar
SNAP=/DATA/llm/huggingface/hub/models--RadixArk--DaisyRose-27B-NVFP4/snapshots/d7a485994f1cc0c756efb9f157a9842b2df703fc
SRV=/home/tisaak/work/ob-38/native/build-q38srv/apps/serve/ingine-serve
LOG=$BAR/serve-smoke.log
rm -f $LOG $BAR/SERVE-DONE
boot() {
  local envs="$1" tag="$2"
  echo "== boot $tag $(date -u +%FT%TZ)" >> $LOG
  timeout 660 /tmp/gpu-run.sh bash -c "
    env $envs $SRV --engine --host 127.0.0.1 --port 10095 --model-id qwen38-27b --model-dir $SNAP \
      --max-ctx 262144 --dense-fp8 --kv-fp8 --spec --no-vision --park-mb 0 --log-level INFO \
      > $LOG.$tag.server.log 2>&1 &
    pid=\$!
    ok=0
    for i in \$(seq 1 100); do
      sleep 3
      kill -0 \$pid 2>/dev/null || break
      curl -s -m 3 http://127.0.0.1:10095/health 2>/dev/null | grep -q ok && { ok=1; break; }
    done
    if [ \$ok != 1 ]; then echo '$tag BOOT-FAIL' >> $LOG; kill \$pid 2>/dev/null; exit 1; fi
    echo '$tag HEALTH-OK' >> $LOG
    for body in \
      '{\"messages\":[{\"role\":\"user\",\"content\":\"Name the capital of France in one word.\"}],\"temperature\":0,\"max_tokens\":8}' \
      '{\"messages\":[{\"role\":\"user\",\"content\":\"Name the capital of France in one word.\"},{\"role\":\"assistant\",\"content\":\"Paris\"},{\"role\":\"user\",\"content\":\"And its country, one word.\"}],\"temperature\":0,\"max_tokens\":8}' \
      '{\"messages\":[{\"role\":\"user\",\"content\":\"Name an Italian city famous for its leaning tower, one word.\"}],\"temperature\":0,\"max_tokens\":8}'; do
      curl -s -m 300 http://127.0.0.1:10095/v1/chat/completions -H 'Content-Type: application/json' -d \"\$body\" >> $LOG
      echo >> $LOG
    done
    kill \$pid 2>/dev/null
    wait \$pid 2>/dev/null
  "
  echo "$tag RC=$?" >> $LOG
}
boot "" default
boot "QWEN38_GDN_SPLIT=1" split
echo DONE > $BAR/SERVE-DONE
