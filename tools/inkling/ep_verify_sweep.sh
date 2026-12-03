#!/usr/bin/env bash
# Per-run A/B for the EP DSpark verify path. Loop lives OUTSIDE the GPU lock (C-20261128-02).
#
#   # on supra, once cards are free:
#   bash tools/inkling/ep_verify_sweep.sh
#   GPU_RUN='/tmp/gpu-run.sh' BENCH=./native/build/apps/bench/oblinfer-bench bash tools/inkling/ep_verify_sweep.sh
#
# Rows:
#   1. switch  — new default (capture_switch + kStep hop children)
#   2. readback — OBLINFER_EP_VERIFY_READBACK=1 (old extra host sync)
#   3. ep_spec  — model_ep_spec token-match vs plain decode
#   4. depth    — manifest profile at 250k, switch path only (regression vs 311.5 tok/s)
#
# Kill the sweep if row 1 logs "EP verify switch capture failed" or "decode capture failed".
set -euo pipefail

ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
GPU_RUN=${GPU_RUN:-}
if [[ -z $GPU_RUN && -x /tmp/gpu-run.sh ]]; then GPU_RUN=/tmp/gpu-run.sh; fi
BENCH=${BENCH:-$ROOT/native/build/apps/bench/oblinfer-bench}
EP_SPEC=${EP_SPEC:-$ROOT/native/build/tests/model/model_ep_spec}
MODEL_DIR=${OBLINFER_MODEL_DIR:-$ROOT/models/Inkling-2-Mini}
OUT=${OUT:-/tmp/inkling-ep-verify}
mkdir -p "$OUT"

run() {  # run <tag> <env assignments...> -- <binary+args>
  local tag=$1; shift
  local env=()
  while [[ $# -gt 0 && $1 != -- ]]; do env+=("$1"); shift; done
  [[ ${1:-} == -- ]] && shift
  local log=$OUT/$tag.log
  echo "== $tag  ${env[*]}  $*" | tee "$log"
  local rc=0
  set +e
  if [[ -n $GPU_RUN ]]; then
    env "${env[@]}" "$GPU_RUN" "$@" >>"$log" 2>&1
  else
    env "${env[@]}" "$@" >>"$log" 2>&1
  fi
  rc=$?
  set -e
  echo "rc=$rc  log=$log"
  if grep -E 'decode capture failed|EP verify switch capture failed' "$log"; then
    echo "FAIL $tag: capture fell back" >&2
    return 1
  fi
  return $rc
}

FLAGS=(--model-dir "$MODEL_DIR" --second-gpu 1 --expert-split 64 --kv-split --dense-fp8 --kv-fp8 --spec)

# Short A/B: host-sync tax is per round, not depth. 4k fill + 64 decode is enough.
run switch -- "$BENCH" "${FLAGS[@]}" --max-ctx 8192 --long-prompt 4096 --tokens 64 --runs 3
run readback OBLINFER_EP_VERIFY_READBACK=1 -- "$BENCH" "${FLAGS[@]}" --max-ctx 8192 --long-prompt 4096 --tokens 64 --runs 3

if [[ -x $EP_SPEC ]]; then
  run ep_spec OBLINFER_RESIDENCY_TEST=1 OBLINFER_MODEL_DIR="$MODEL_DIR" -- "$EP_SPEC"
fi

# Depth confirmation of the switch path vs the banked 311.5 @250k (bar 100-120).
run depth -- "$BENCH" "${FLAGS[@]}" --max-ctx 262144 --long-prompt 250000 --tokens 64 --runs 1

echo "logs in $OUT"
for f in "$OUT"/*.log; do
  echo "---- $(basename "$f")"
  grep -E 'decode |tok/s|tokens/verify|EP verify|rc=|PASS|FAIL|OK' "$f" || true
done
