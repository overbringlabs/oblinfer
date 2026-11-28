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

## P0 landed, gate failing, under audit (2026-11-28)

The chunk driver works and the speed is real: prefill **166.9 → 432.1 tok/s at 1024** (2.59x), 429.4 at 4096,
419.0 at 16384 under `tp`, and 413.5 / 407.1 / 387.2 under `ep`, with decode unchanged after either prefill. Chunk
is 8 (`BATCH_MAX`), head and readback only for the requested rows.

It is **not committed**: the id gate fails at tp/1024. The last prompt row's logits differ by **1.72 of a 23.7
maximum (7.3e-2 relative)**, which is three orders of magnitude above the 3.1e-7 a single 8-row block produces, and
the chunked run emits the prompt's own tail ("Paris.") where the per-token run does not, then re-aligns exactly. Five
of six mode x length cells are identical; ep passes all three lengths.

Under audit now: dump and compare KV rows, GDN recurrent and conv state, and the residual after both paths on the
same 1024 ids, report the first position that differs, and check the head-row scatter at a non-zero row and the
per-row store position. A 7.3e-2 delta is not reduction order; either the last rows land at the wrong position or the
head reads the wrong row.

What P0 also told us about the ceiling: an 8-row block costs **3.05x one token** (18.50 vs 6.09 ms), so each extra
row costs ~2.1 ms — the expert reads do not amortise at all, because 8 tokens x top-8 gives 64 pairs over 256 experts
(0.25 rows per expert). Chunking to 8 amortises only the dense weights. The way past ~430 tok/s is bigger chunks with
grouped expert GEMMs (P3/P4), which is the module now being built.
