#!/usr/bin/env bash
# One Nemotron-H benchmark row: start llama.cpp or oblinfer on port 8936, measure, stop, write JSON.
#   bash tools/nemotron_h/parity.sh llama light 1024 0
#   bash tools/nemotron_h/parity.sh oblinfer light 524288 1
#
# Paths can be overridden: LLAMA_SERVER, OBLINFER_SERVE, LIGHT_GGUF, LIGHT_DRAFT_GGUF, BOLT_GGUF,
# LIGHT_SNAPSHOT, BOLT_SNAPSHOT, DFLASH_SNAPSHOT, HF_HOME, PORT, LOAD_TIMEOUT.
set -euo pipefail

usage() {
  echo "usage: $0 <llama|oblinfer> <light|bolt> <context> <0|1 (spec)>" >&2
  exit 2
}
[[ $# -eq 4 ]] || usage
ENGINE=$1 MODEL=$2 CONTEXT=$3 SPEC=$4
[[ $ENGINE == llama || $ENGINE == oblinfer ]] || usage
[[ $MODEL == light || $MODEL == bolt ]] || usage
[[ $SPEC == 0 || $SPEC == 1 ]] || usage
[[ $CONTEXT =~ ^[1-9][0-9]*$ ]] || usage

# On turbo, physical GPU0 carries an auxiliary audio worker; put the free card first when unset.
[[ $ENGINE == oblinfer ]] && export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-1,0}

HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
ROOT=$(cd -- "$HERE/../.." && pwd)
PORT=${PORT:-8936}
HOST=127.0.0.1
LOAD_TIMEOUT=${LOAD_TIMEOUT:-3600}
HF=${HF_MODELS:-${HF_HOME:-/mnt/nvme/llm/huggingface}}
[[ -d $HF/hub ]] && HF=$HF/hub

LLAMA_SERVER=${LLAMA_SERVER:-$HOME/.unsloth/llama.cpp/llama-server}
OBLINFER_SERVE=${OBLINFER_SERVE:-$ROOT/native/build-nh/apps/serve/oblinfer}
PYTHON=${PYTHON:-python3}

snapshot() {  # snapshot <org--repo>; newest snapshot directory
  local dirs
  dirs=$(find "$HF/models--$1/snapshots" -mindepth 1 -maxdepth 1 -type d 2>/dev/null | sort)
  [[ -n $dirs ]] || { echo "parity.sh: no snapshot for $1 under $HF" >&2; exit 1; }
  echo "$dirs" | tail -1
}

if [[ $ENGINE == llama ]]; then
  if [[ $MODEL == light ]]; then
    GGUF_SNAPSHOT=$(snapshot ggml-org--NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF)
    LIGHT_GGUF=${LIGHT_GGUF:-$GGUF_SNAPSHOT/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4.gguf}
    LIGHT_DRAFT_GGUF=${LIGHT_DRAFT_GGUF:-$GGUF_SNAPSHOT/dflash-NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4.gguf}
  else
    BOLT_GGUF_SNAPSHOT=$(snapshot nvidia--NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB-GGUF)
    BOLT_GGUF=${BOLT_GGUF:-$BOLT_GGUF_SNAPSHOT/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB.gguf}
  fi
else
  if [[ $MODEL == light ]]; then
    LIGHT_SNAPSHOT=${LIGHT_SNAPSHOT:-$(snapshot nvidia--NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4)}
    [[ $SPEC == 0 ]] || DFLASH_SNAPSHOT=${DFLASH_SNAPSHOT:-$(snapshot nvidia--NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4-DFlash)}
  else
    BOLT_SNAPSHOT=${BOLT_SNAPSHOT:-$(snapshot nvidia--NVIDIA-Nemotron-3.5-Bolt-74B-A9B)}
  fi
fi

need_file() { [[ -f $1 ]] || { echo "parity.sh: missing file: $1" >&2; exit 1; }; }

LOG_DIR=${LOG_DIR:-/tmp/opencode/nh-task14/logs}
REPORT_DIR=${REPORT_DIR:-$HERE/reports}
mkdir -p "$LOG_DIR" "$REPORT_DIR"
LABEL="$ENGINE-$MODEL-$CONTEXT-spec$SPEC"
LOG="$LOG_DIR/$LABEL.log"
OUT="$REPORT_DIR/$LABEL.json"

SERVER_PID=
TRACE_ARGS=()
cleanup() {
  if [[ -n $SERVER_PID ]] && kill -0 "$SERVER_PID" 2>/dev/null; then
    kill -TERM "$SERVER_PID" 2>/dev/null || true
    for _ in $(seq 1 30); do kill -0 "$SERVER_PID" 2>/dev/null || break; sleep 1; done
    kill -KILL "$SERVER_PID" 2>/dev/null || true
    wait "$SERVER_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

# Servers here do not set SO_REUSEADDR; a just-finished row leaves 8936 in TIME-WAIT.
port_bindable() {
  "$PYTHON" - "$PORT" <<'PY'
import socket, sys
s = socket.socket()
try:
    s.bind(("127.0.0.1", int(sys.argv[1])))
except OSError:
    sys.exit(1)
finally:
    s.close()
PY
}
if ! port_bindable; then
  echo "parity.sh: waiting for $PORT to become bindable" >&2
  for _ in $(seq 1 90); do
    port_bindable && break
    sleep 1
  done
fi

if curl -sf -m 2 "http://$HOST:$PORT/health" >/dev/null 2>&1; then
  echo "parity.sh: something is already serving on $HOST:$PORT" >&2
  exit 1
fi

if [[ $ENGINE == llama ]]; then
  need_file "$LLAMA_SERVER"
  if [[ $MODEL == bolt ]]; then
    need_file "$BOLT_GGUF"
    ARGS=(-m "$BOLT_GGUF" -ngl 99 -sm layer -fit off -c "$CONTEXT" --host "$HOST" --port "$PORT")
    [[ $SPEC == 0 ]] || { echo "parity.sh: no Bolt draft GGUF is downloaded" >&2; exit 1; }
  else
    need_file "$LIGHT_GGUF"
    ARGS=(-m "$LIGHT_GGUF" -ngl 99 -sm layer -fit off -c "$CONTEXT" --host "$HOST" --port "$PORT")
    if [[ $SPEC == 1 ]]; then
      need_file "$LIGHT_DRAFT_GGUF"
      # block 6 = the drafter's own n_extract, the same value the operator's live Nemotron-H recipe uses.
      ARGS+=(-md "$LIGHT_DRAFT_GGUF" --spec-draft-ngl 999 --spec-draft-n-max 6)
    fi
  fi
  echo "parity.sh: $LABEL -> $LLAMA_SERVER ${ARGS[*]}" | tee "$LOG"
  "$LLAMA_SERVER" "${ARGS[@]}" >>"$LOG" 2>&1 &
else
  need_file "$OBLINFER_SERVE"
  if [[ $MODEL == light ]]; then
    MODEL_DIR=$LIGHT_SNAPSHOT
  else
    MODEL_DIR=$BOLT_SNAPSHOT
    need_file "$MODEL_DIR/model.safetensors.index.json"
  fi
  need_file "$MODEL_DIR/tokenizer.json"
  # FP8 modes currently fault on Nemotron-H; smaller prefill chunks keep long rows within 16 GB.
  ARGS=(--engine --model-dir "$MODEL_DIR" --host "$HOST" --port "$PORT" --second-gpu 1 --max-ctx "$CONTEXT"
        --prefill-chunk "${PREFILL_CHUNK:-3072}")
  if [[ $SPEC == 1 ]]; then
    # The published DFlash checkpoint is a separate repo; the loader only tries drafters when asked.
    [[ $MODEL == light ]] || { echo "parity.sh: no Bolt drafter is downloaded" >&2; exit 1; }
    need_file "$DFLASH_SNAPSHOT/config.json"
    ARGS+=(--spec)
    export NEMOTRON_H_LOAD_DRAFTER=1
    export NEMOTRON_H_DFLASH_SNAPSHOT="$DFLASH_SNAPSHOT"
    # One JSONL line per draft round, next to the report, so a zero-acceptance row can be diagnosed without
    # another GPU run.
    SPEC_TRACE=${SPEC_TRACE:-${OUT%.json}.spec-trace.jsonl}
    rm -f "$SPEC_TRACE"
    export NEMOTRON_H_SPEC_TRACE="$SPEC_TRACE"
    TRACE_ARGS=(--spec-trace "$SPEC_TRACE")
  else
    unset NEMOTRON_H_LOAD_DRAFTER NEMOTRON_H_DFLASH_SNAPSHOT NEMOTRON_H_SPEC_TRACE
  fi
  echo "parity.sh: $LABEL -> $OBLINFER_SERVE ${ARGS[*]}" | tee "$LOG"
  "$OBLINFER_SERVE" "${ARGS[@]}" >>"$LOG" 2>&1 &
fi
SERVER_PID=$!

ready=0
for _ in $(seq 1 "$LOAD_TIMEOUT"); do
  if curl -sf -m 2 "http://$HOST:$PORT/health" >/dev/null 2>&1; then ready=1; break; fi
  if ! kill -0 "$SERVER_PID" 2>/dev/null; then
    echo "parity.sh: server exited before /health" >&2
    tail -40 "$LOG" >&2
    exit 1
  fi
  sleep 1
done
if [[ $ready == 0 ]]; then
  echo "parity.sh: server not ready after ${LOAD_TIMEOUT}s" >&2
  tail -40 "$LOG" >&2
  exit 1
fi

TOKENIZER_ARG=()
[[ $ENGINE == oblinfer ]] && TOKENIZER_ARG=(--tokenizer "$MODEL_DIR/tokenizer.json")
"$PYTHON" "$HERE/measure.py" --engine "$ENGINE" --model "$MODEL" --context "$CONTEXT" --spec "$SPEC" \
    --base-url "http://$HOST:$PORT" --out "$OUT" "${TOKENIZER_ARG[@]}" "${TRACE_ARGS[@]}"

echo "parity.sh: wrote $OUT"
[[ ${#TRACE_ARGS[@]} -eq 0 || ! -s $SPEC_TRACE ]] || "$PYTHON" "$HERE/spec_trace.py" "$SPEC_TRACE"
