---
id: T-20261128-01
date: 2026-11-28
status: open
trigger: the concurrent investigation reports its ranked hypotheses
areas: [gpu, prefill]
question: What does it take to get prefill from 150 to several thousand tok/s?
---

# Prefill as batched GEMM

Measured on supra, 2× RTX 5070 Ti: **ours ~150 tok/s, llama.cpp 6,288 at 3.3k and 6,693 at 7.1k** through
llama-swap with decode-only timings separated. That is roughly 40×, and a 262k prompt is 29 minutes for us against
39 seconds for them.

The mechanism is not subtle: the engine has no batched prefill, so a prompt is ingested by calling `step()` per
token. Every prompt token re-reads all 2.2 GB of weights, which puts us on the bandwidth bound at ~1 TFLOP/s of
useful work, where llama.cpp's 512-token ubatch reads the weights once and runs GEMMs on tensor cores at ~40
TFLOP/s.

The decision this todo is waiting on: which of the three routes to take, and in what order.
(a) n-row GEMV over the existing kernels — cheapest, bounded by the fact that a GEMV at n=512 still re-reads
nothing but is instruction-bound; (b) a wave-tiled fp32/fp16 GEMM per span; (c) tensor-core `mma.sync` GEMMs with
per-block quantised dequantisation, which is what llama.cpp's MMQ does and the only route to their 40 TFLOP/s.

Note the interaction with tensor parallel: prefill wants large batches through one card's planes, which is a
different split from the decode path's row split, and the ring's payload grows with n.
