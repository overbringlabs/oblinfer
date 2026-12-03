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
