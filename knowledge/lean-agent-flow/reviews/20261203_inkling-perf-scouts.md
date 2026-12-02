---
id: R-20261203-01
date: 2026-12-03
status: standing
areas: [inkling, serving, gpu]
question: Where does inkling-2-mini still leave tok/s on the table at the shipped EP64+kv-split+DSpark profile?
---

# inkling leftovers after three read-only scouts

Baseline (supra, 2026-12-02): EP 64/64 + kv-split + DSpark, 262k. Decode **316.3 tok/s @250k**
(7.33 tok/verify), prefill **2568 tok/s**. Bar 100–120 already 2.6×. Parent re-derived load-bearing
rows against the files. No nsys; ceilings are modelled.

## Keep (ranked)

| # | lever | where | vs | ceiling | first action |
|---|---|---|---|---|---|
| 1 | Prefill 64/64 hop return is 113 MB/visit × 48, one `hop_back_` | `prefill.cpp:590,624-636` | 2568 pp | +10–16% pp | nsys the chunk; then sub-batch the return |
| 2 | Full-attn grid is CS=8 × heads (40 vs 24 blocks on 70-SM cards) | `attn.cu:1237,1250-1261` | 316 tg | +8–15% tg modelled | `INGINE_ATTN_CS=16` probe (may still InvalidClusterSize) |
| 3 | KV split 3/8 leaves GPU0 with 15/24 attn heads + dense | `model_data.h:65` | both | +~10% modelled | 4/8 only if 262k still fits |
| 4 | PDL edges vs ordinary graph edges after kStep capture | `runtime.cpp` capture; `pdl.cuh` | 316 tg | +0–6% | nsys `--cuda-graph-trace=node` |
| 5 | Draft bytes on the shared stream after verify | `drafter.h:47-49`; `spec.cpp:217` | 316 tg | +2–3% modelled | price `draft_ms` on greedy (today only filled under `--forced`) |

## Killed this pass

- EP verify `capture_switch` (L-20261202-03).
- `spec_threshold` (device already picks m=8; 7.33 is near the 8 cap).
- Verify width > 8 (expert uniqueness does not amortize).
- Drafter/LM-head onto GPU1 (serial in the round).
- Prefill CUDA graphs / native W4A4 tensor path.
- cuBLASLt in the DSpark *round* (commit/prefill only; draft is FP8 GEMV).

## Next measurement (when supra is free)

One nsys of a 3072-token prefill chunk (prices #1). One `INGINE_ATTN_CS=16` decode row plus graph-trace
(prices #2 and #4). Do not code hop sub-batch until the first nsys shows the 113 MB return on the
critical path.
