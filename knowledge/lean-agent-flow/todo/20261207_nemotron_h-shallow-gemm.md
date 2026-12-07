---
id: T-20261207-07
date: 2026-12-07
status: parked
trigger: Q1 answered (T-20261207-06) and wave 1+2 landed, OR a serving profile where prompts stay
  under ~40k rows and the 1024-context pp figure becomes the user-visible one.
areas: [nemotron_h, gpu, moe, serving, spec]
question: Remove the ~850-launch decode token and the per-row projection re-reads — which needs the
  grouped expert GEMM, and which is the only way speculative decoding turns positive.
---

# nemotron_h below ~40k rows: batched projections, grouped experts, graphs, batched verify

Plan: `plans/20261207_nemotron_h-ludicrous-b-c.md` (P-20261207-04), waves 3-4 = C1, C2, C3, B4, B5, C4.
Research: `reviews/20261207_nemotron_h-depth-anatomy.md` (R-20261207-03) §3, §3b, §6.

## Parked because

- **Q1 gates C1/C2** (qwen38 prefill GEMM reuse vs inkling's `wgemm.cu`) — see T-20261207-06.
- **C4 (batched spec verify, N8) gates on C2.** `spec_round.h` verifies draft i only if i-1 matched,
  so it steps the trunk per token by contract: 8-wide costs up to 8 full steps plus 7 drafter steps.
  Measured effect today is **-12%** (82.4 -> 72.3 at 1024) against llama's **+53%**. No host-side
  trick replaces the grouped forward that emits per-row logits.
- **B4 (CUDA graphs) gates on C3**, and C3 needs the Q2 ruling: delete `moe_step`'s per-layer
  `cudaStreamSynchronize` (one entry point, rewrite one test oracle) or keep a host-visible sibling
  (2x maintenance). Recommended: one entry point.

## Why it is still worth doing

- 8192-row prefill: `nvfp4_gemv` 50.6% + `fp8_gemv` 20.3% = 71% of GPU time; both re-read the whole
  weight per row today.
- decode token = ~850 launches with ~7 ms kernel time inside a 12.1 ms token at 1k, against a
  0.59 ms weight floor; 23 host syncs and one 993 KB logits D2H per token.
- MoE prefill stage 3809 ms per 1000 tokens after the router fix; the grouped path's bench bar is
  <= 800 ms.
