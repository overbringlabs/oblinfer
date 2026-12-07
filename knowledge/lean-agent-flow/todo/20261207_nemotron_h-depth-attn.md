---
id: T-20261207-06
date: 2026-12-07
status: open
trigger: Isaak fixes the "far surpass" bar and funds wave 1+2; Q1 (below) must be answered before B3 only.
areas: [nemotron_h, gpu, attention, serving]
question: How does nemotron_h get pp AND tg at 258048 past llama.cpp, when the depth wall is the two
  naive attention kernels (1.91 us of decode per context position) and nothing else depends on context?
---

# nemotron_h at depth: measure the bar, then tile the attention

Plan: `plans/20261207_nemotron_h-ludicrous-b-c.md` (P-20261207-04), waves 1-2 = T0, B1, B2, B3.
Research: `reviews/20261207_nemotron_h-depth-anatomy.md` (R-20261207-03).

## Why this is a decision, not a task

Three things are not free to assume:

1. **The bar.** "FAR surpass llama.cpp" has no number. The plan proposes tg >= 2x and pp >= 1.5x
   llama at 258048 and **refuses to claim either before T0 prints the four rows**. Today the
   honest depth state is ~2 tok/s decode (extrapolated from a measured 1.91 us/position slope,
   now confirmed across 1k/4k/8k) against llama's 48 at 524288.
2. **Q1, the qwen38 prefill GEMM.** `qwen38/kernels/prefill/prefill_gemm.cu` already carries a native
   Blackwell NVFP4 tensor-core kernel whose block-scale layout is exactly our experts', plus an FP8
   QMMA sibling for mamba. The standing ban is on qwen38's *A-resident tile residency*, not on this
   file's arithmetic — that reading (Q1a) makes C1/C2 cheaper by the tuning already done. Q1b (ban
   the whole pack) builds from `inkling/kernels/prefill/wgemm.cu` instead, ~equal work, ~20% more
   retuning. B3 does not need the answer; C1/C2 do.
3. **Sequencing.** B1 is independent and is the single biggest number on the board; B2/B3 need each
   other's tiling only. If only one wave is funded, fund this one — it is the only wave that changes
   the depth verdict.

## Evidence in one line each

- decode 93.2 / 82.5 / 56.0 / 38.9 tok/s at 256 / 1024 / 4096 / 8192 (linear, 1.91 us/position).
- prefill attention 20.0 ms a launch at n=1000, 444 ms at ~2731 rows — barrier-bound, and reading
  GQA-shared K/V 16x more than a query-tiled kernel needs.
- at 8192 rows prefill is 71% GEMMs and 14% attention; the two cross at ~40k rows, so tensor-core
  attention (B3) is what matters at 258048 and batched GEMMs (C1/C2, T-20261207-07) matter below.
