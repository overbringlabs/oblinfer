#!/usr/bin/env bash
# Greedy-ids anchor capture for the qwen4 pack, from BASALT (not llama.cpp): basalt converts the
# RadixArk NVFP4 checkpoint bit-exactly for the experts but rounds dense to Q8_0 and the PLE table
# to q8_0, so ids agree with oblinfer's BF16-dense path only up to the first near-tie - the gate
# consumes this as a first-divergence diagnostic (test_lfm3_ids.cpp convention), not as 24/24 exact.
#   usage: anchor_basalt.sh <pack.basalt> <prompt-ids-file> <out-golden.json> [n]
# Runs in the basalt tree on the gate host (turbo); --spec 0 keeps basalt plain-greedy, --kv fp16
# matches oblinfer's BF16 cache class.
set -euo pipefail
PACK="${1:?pack.basalt}"
IDS="${2:?prompt ids file (comma separated)}"
OUT="${3:?out golden json}"
N="${4:-24}"
cd "$HOME/build/basalt"
RAW=$(mktemp)
# "generate" is the documented mode name, not a subcommand: only "serve" dispatches (startup.cpp:120).
# This pack runs its experts in verify windows: --spec 0 is refused; --spec 8 is used instead, which the
# model doc guarantees bitwise-identical for greedy ("Greedy output is bitwise the same with drafting
# on or off"). --prefill is required alongside.
./bin/basalt --model "$PACK" --tokens-file "$IDS" --temperature 0 --max-new "$N" \
    --spec 8 --prefill 2048 --kv fp16 >"$RAW" 2>/dev/null || { echo "basalt generate failed"; tail -5 "$RAW"; exit 1; }
python3 - "$RAW" "$IDS" "$OUT" <<'PY'
import json, re, sys
raw, ids_path, out = sys.argv[1:4]
prompt = [int(x) for x in open(ids_path).read().replace("\n", ",").split(",") if x.strip()]
m = re.search(r"^output\s*:\s*([0-9 ]+)$", open(raw).read(), re.M)
if not m:
    raise SystemExit(f"no 'output : <ids>' line in generate output:\n{open(raw).read()[-600:]}")
gen = [int(x) for x in m.group(1).split()]
json.dump({"model": "Qwen4-35B-A3B-NVFP4.basalt",
           "server": "basalt --spec 8 --prefill 2048 --kv fp16 (flags in this script header)",
           "prompt_tokens": prompt, "completion_tokens": gen}, open(out, "w"))
print(f"wrote {out}: {len(gen)} generated ids, first10={gen[:10]}")
PY
rm -f "$RAW"
