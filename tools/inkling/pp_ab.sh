#!/usr/bin/env bash
# Per-run A/B for the 64/64 hop-return compaction. Loop lives OUTSIDE the GPU lock (C-20261128-02).
#   GPU_RUN=/tmp/gpu-run.sh BENCH=<build>/apps/bench/oblinfer-bench bash tools/inkling/pp_ab.sh
# Rows: compact=0 (full T*8 return) vs compact=1 (owned pairs only), at 3072 and 250k.
set -uo pipefail

GPU_RUN=${GPU_RUN:-/tmp/gpu-run.sh}
BENCH=${BENCH:?set BENCH}
MODEL=${OBLINFER_MODEL_DIR:-/DATA/llm/oblinfer/Inkling-2-Mini}
ABL=${ABL:-$MODEL/inkling-2-mini-abliterated.safetensors}
OUT=${OUT:-/tmp/inkling-pp-ab}
mkdir -p "$OUT"

run() {  # run <tag> <compact> <depth> <tokens> <runs>
  local tag=$1 compact=$2 depth=$3 toks=$4 runs=$5
  local log=$OUT/$tag.log
  echo "== $tag compact=$compact depth=$depth $(date -u +%H:%M:%S)" | tee "$log"
  timeout 1800 $GPU_RUN env OBLINFER_HOP_COMPACT=$compact "$BENCH" \
    --model-dir "$MODEL" --ablation "$ABL" \
    --second-gpu 1 --expert-split 64 --kv-split --dense-fp8 --kv-fp8 --spec \
    --max-ctx 8192 --long-prompt "$depth" --tokens "$toks" --runs "$runs" >>"$log" 2>&1
  echo "rc=$?" | tee -a "$log"
  rg -n "prefill |decode |error|failed" "$log" || true
}

run c0-3072 0 3072 8 3
run c1-3072 1 3072 8 3
run c0-250k 0 250000 32 1
run c1-250k 1 250000 32 1

echo "logs in $OUT"
