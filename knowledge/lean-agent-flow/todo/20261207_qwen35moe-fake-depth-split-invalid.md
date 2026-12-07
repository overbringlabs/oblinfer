---
id: T-20261207-06
date: 2026-12-07
status: open
trigger: next agent that needs synthetic-depth decode rows (or the decode-graph owner's next pass)
areas: [qwen35moe, decode, graphs]
question: QWEN35MOE_FAKE_DEPTH=D fails "meg attn split: invalid argument" on BOTH hosts at every
  D >= 32768; the serving path (real-depth decode after prefill) is unaffected.
---

# FAKE_DEPTH synthetic positions fail in meg attn split

Repro (both hosts, ob-mm tree at 761f609, unsloth arm, K8V8):

```
QWEN35MOE_SNAPSHOT=<unsloth snap> QWEN35MOE_CTK=q8_0 QWEN35MOE_CT_V=q8_0 \
QWEN35MOE_FAKE_DEPTH=32768 QWEN35MOE_GEN=8 ./tests/model/model_qwen35moe_bench
FAIL decode: meg attn split: invalid argument
```

Facts:
- Identical failure on turbo (x4+x8) and supra (x8/x8) at D=32768/105472/258048 - not topology,
  not the ring fix (real-depth decode at the SAME positions passes in the rows run: tg 122.9 @105k
  supra 199.9).
- The serving path is fine; only the synthetic jump (step at position D against a zeroed cache,
  no prefill) breaks. First suspect: splits_at(D) exceeds the captured graph variant's splits
  (capture line says splits=18 pos=1) or the eager fallback's grid from band pos_begin/pos_end at
  a position the bands were never grown to.
- The campaign's tg rows do NOT need it (real-depth decode from the rows run works), so this is
  diagnostic-only. Root-cause when someone needs depth-sweep decode without prefill again.
