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
rows against the files. nsys 2026-12-03 on supra (T-20261203-01).

## Keep (ranked)

| # | lever | where | vs | ceiling | first action |
|---|---|---|---|---|---|
| 1 | Prefill 64/64 hop return is 113 MB/visit × 48, one `hop_back_` | `prefill.cpp:590,624-636` | 2568 pp | **MEASURED ~15% pp** if D2H‖H2D | 48×113.246 MB D2H GPU1 187 ms then H2D GPU0 189 ms; 1% overlap with GPU0 kernels; 10 µs gap |
| 2 | Full-attn grid is CS=8 × heads (40 vs 24 blocks on 70-SM cards) | `attn.cu:1237,1250-1261` | 316 tg | **KILL env CS=16** | `INGINE_ATTN_CS=16` → `cudaErrorInvalidClusterSize` at `attn.cu:1369`. 2nd grid axis is new kernel work |
| 3 | KV split 3/8 leaves GPU0 with 15/24 attn heads + dense | `model_data.h:65` | both | +~10% modelled | 4/8 only if 262k still fits |
| 4 | PDL edges vs ordinary graph edges after kStep capture | `runtime.cpp` capture; `pdl.cuh` | 316 tg | unpriced | `--cuda-graph-trace=node` → `cudaGraphUpload` launch failure; graph replay kernels invisible |
| 5 | Draft bytes on the shared stream after verify | `drafter.h:47-49`; `spec.cpp:217` | 316 tg | +2–3% modelled | price `draft_ms` on greedy (today only filled under `--forced`) |

## Killed this pass

- EP verify `capture_switch` (L-20261202-03).
- `spec_threshold` (device already picks m=8; 7.33 is near the 8 cap).
- Verify width > 8 (expert uniqueness does not amortize).
- Drafter/LM-head onto GPU1 (serial in the round).
- Prefill CUDA graphs / native W4A4 tensor path.
- cuBLASLt in the DSpark *round* (commit/prefill only; draft is FP8 GEMV).

## Measured 2026-12-03 (supra, isolated `ob-ink-ep` bench)

Prefill 3072, nsys `--delay=11 --duration=20`: **2405 tok/s** (nsys tax vs 2568). 48 D2H + 48 H2D
of exactly 113,246,208 B (`T*8*H*2`). D2H 3.90 ms avg on GPU1, H2D 3.93 ms on GPU0, back-to-back.
The two x8 links run sequentially. Sub-batch so GPU1→host overlaps host→GPU0.

CS=16: abort. Decode graph-trace: abort.

## Shipped 2026-12-03: hop-return sub-batch (default 8, `INGINE_HOP_PARTS`)

3072 median of 3 process runs: parts=1 **2979** / parts=4 **3151** / parts=8 **3190** tok/s.
250k: parts=1 **2572** / parts=8 **2722** (+5.8% pp). Decode unchanged (334 vs 335).
