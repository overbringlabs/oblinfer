---
id: L-20261129-01
date: 2026-11-29
status: standing
areas: [gpu, benchmarking, method]
rule: "Attribute a bandwidth claim to the bytes THAT kernel reads, over THAT kernel's time, per card — never total model bytes over one kernel's time, never the two-card sum over a one-card duration."
---

# Aggregate-vs-per-card, and whole-model-by-one-kernel: how I called a 46% kernel "peak"

The Phase-3 nsys table decomposed 24.2 ms as nvfp4_gemv 12.6 + fp8_gemv 4.7 + exchange 4.3 + rest.
I concluded "GEMVs at ~920 GB/s ≈ peak DRAM, weights are not the gap" and retired the kernel track.
Wrong on two counts, one arithmetic: (1) 11.6 GB/card is ALL weights (fp8+nvfp4+bf16) — divided by
the NVFP4 kernel's 12.6 ms ALONE; its own tensors are MLP+head = 5.17 GB/card, so the rate is
410 GB/s = 46% of peak while FP8 runs ~766 (85%). (2) "920" used the two-card byte sum against a
per-card duration; aggregate and per-card must never mix in the same ratio.

Cost: a day of the wrong "weights are optimal" belief, and the pack's biggest lever (−5.8 ms/step,
~+13 spec tok/s) nearly went untracked. The scout synthesis caught it (`20261129_qwen38-vs-llamacpp_gap-synthesis.md` §1).

Rule: for every BW claim, state the three numbers it is built from — kernel's own bytes, kernel's own
time, one card — and sanity it against a sibling kernel in the same profile. A kernel cannot be "at
peak" if a kernel of the same op on different bytes is 87% faster in the same table.

SECOND LAYER (scout A falsified my "fix", same day): across ENCODINGS, normalize to ELEMENTS or to
pass-time, never to GB/s. NVFP4 = 0.5625 B/val vs FP8 = 1.0, so 410 GB/s nvfp4 = 729 G-val/s ≈ 95%
of the fp8 kernel — the "issue-bound, −5.8 ms lever" was a units artifact stacked on the aggregate
error above. The residual real suspect the corrected lens exposed: ~7 bytes of fp32 x re-read per
weight byte (20 KB x per 2.9 KB row) — a staging problem, not a decode problem. Both errors were
mine, both survived into committed ledgers, both died only when a scout ran the numbers.
