---
id: R-20261203-02
date: 2026-12-03
status: standing
areas: [inkling, serving, gpu]
question: Do the three proposed pp strikes survive adversarial review, and what is the corrected pp ceiling?
---

# inkling pp strikes — adversarial verdicts

Three sequential DeepSeek-Flash adversaries (2026-12-03), one per strike. Parent re-derived every
load-bearing row against the files and against R-20261203-01.

## Verdicts

| Strike | Verdict | Corrected ceiling | Reason |
|---|---|---|---|
| 1. Overlap hop with next visit's compute | **KILL** | 0 | Visit v+1's first mix reads `y2_` written from this hop (`prefill.cpp:379-404`, `mix.cu:174`). The overlap window is the consumer. |
| 2. Return only GPU1-owned slots | **REWORK** | ~2920–2970 (**+7–9%**) | Real 2× byte waste (all 8 slots returned; ~half unowned), but sizes are host constants. Needs a 4 B count readback + fused rank write in the down epilogue. |
| 3. GPU1 partial combine, return T×H | **KILL** | ~+0.3% and illegal | `moe_combine` is an ordered fp32 fold seeded at k=0 (`moe.cu:98-106`); GPU1's owned set is data-dependent. Exact combine gate is 0.0/0.0 (`test_moe.cpp:215`); prefill fills KV. |

## Corrected physics

Chunk wall `3072/2405 = 1277 ms` (nsys). Hop copies `48 × 7.83 = 376 ms`, **29% of the chunk**.
Parts=8 recovered ~62 ms of it. Zero-idle ceiling is `3072/561 ms = 5476`; at 250k the kernel-bound
ceiling is **~4670 (+72%)**. 5500 needs 558 ms of span on a 561 ms kernel floor — impossible.

The strike-3 adversary's line "the hop is 0.6% of a 61 s nsys run" is **wrong**; the nsys window was
one chunk. Do not reuse it.

## Revised pp order

1. **I3 KV 3/8 → 4/8**: one constant, fit re-derived 2.15/2.15 GB, +5–12% pp. Cheapest real win.
2. **I1 compaction** (reworked): +7–9% pp, bitwise, one-day patch.
3. Bitwise byte-shape work ends here. Anything past it is a **kernel project** (occupancy / MMA /
   A-resident tiles), not a hop-schedule change.
4. Kill-pool: next-visit overlap, GPU1 partial combine, `<T,H>` returns of any dtype, slot-owns
   (needs duplicate expert residency, 13.8 GB/card — impossible).

I0 (llama.cpp Inkling pp row on the same box) is still the missing bar.

## Executed 2026-12-03 (supra, isolated `ob-ink-ep`; `models/` symlink)

| row | 3072 pp | 250k pp | decode |
|---|---:|---:|---:|
| 3/8 KV + full 8-slot return (pre-change) | — | 2722 | 335 |
| 4/8 KV + full return (`INGINE_HOP_COMPACT=0`) | 3131 | 2841 | 332.5 |
| 3/8 KV + compact return | 3819–4031 | 3158 | 323 |
| **4/8 KV + compact return (shipped default)** | **3796–4014** | **3336** | 332 / 278* |

*decode trajectory-dependent: 4/8 vs 3/8 accept 4.10 vs 4.38 tok/verify after the ulp re-roll.

Gains: compact **+17.4% pp @250k**, KV 4/8 **+5.6%**, combined **+22.5%** (2722 → 3336).

Gates:
- `prefill_moe` compact case: scatter == full merge, **0 differing words**, NVFP4 and MXFP8.
- End-to-end greedy ids: `INGINE_HOP_COMPACT=0` vs `1` **bitwise identical** at 16 ids/3072 and 32 ids/250k.
- KV 3/8 vs 4/8 ids agree for 16 tokens, diverge at 64. No-split vs either also diverges, so any KV
  split re-rolls ulp ties — a pre-existing class, not introduced here.
- 262k fit: device-0 residency 15.70 → 15.16 GB at 250k (−0.54 GB, as predicted).

## I0 bar (llama.cpp, same box, IQ4_XS 4.25 bpw, `-sm layer`)

| test | llama.cpp | engine |
|---|---:|---:|
| pp512 | 2878 ± 178 | — |
| pp3072 | 2354 ± 9 | 3796–4014 |
| pp16384 | not obtained (bench exceeded 1200 s) | 4241 |
| pp32768 | not obtained | 4390 |
| pp250k | not obtained | 3336 |

Engine is **~1.6–1.7×** llama.cpp pp at 3072 on the same pair, at a different quant (NVFP4) and
parallel strategy (EP vs layer). The 16k/32k depth rows for llama are still missing.

Parent check on the "4/4 shipped since 0b4804a" correction: false. `0b4804a^:native/src/model/model_data.h:65`
is `= 3`, and `HEAD` was `= 3` before this change.
