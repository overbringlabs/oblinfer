---
id: R-20261203-01
date: 2026-12-03
status: standing
areas: [qwen35moe, serving, gpu]
source: skyline/Tiel-Coder-35B-A3B-MiniPlus-131k-vision static audit of ~/build/llama.cpp (f6d944f6d-matching build, 48 tool calls)
question: What does llama.cpp do differently to win pp at depth — and what still applies to OUR product config (layer-split, not ep)?
---

# Llama.cpp pp-race audit (parent synthesis inline)

Agent's ranked mechanisms, with corrections applied where the audit was ep-centric while our
adopted config is LAYER mode:

1. **Per-block overhead amortization** — they run 512-row ubatches in whole-graph captures; ours
   ~980x 256-row blocks pay ~37us/unit of launch+sync+handshake. Chunk-512 was falsified ONCE,
   in ep, pre-fp8, pre-layer (`plans/20261130_chunk-attention-rewrite.md` rows); the amortization
   story makes it worth a 30-min re-test in layer+fp8 — the original null's conditions don't carry.
2. **TP row-shard of dense GEMMs** (half DRAM traffic per card). CORRECTION: layer mode already
   achieves the same per-card bytes (each card reads only its own 20 layers' dense). Applies to
   ep only; skip for the product config. Their own fused top-k+norm+bias router (topk-moe.cu) is
   the copyable half here: we run router_select + fused_experts as separate payments, ~-10% MoE.
3. **Attention pipelining — the audit's real gem**: Q-in-registers + K/V PRE-DEQUANTIZED to f16
   in scratch + nstages=2 cp.async (`fattn-mma-f16.cuh:39-52`, `fattn.cu:810-830`). Our six
   falsified variants never tried this COMBINATION — the pre-dequant pass is the piece we refused
   (K8V4 tested cache format, not staging position). Targets our 62 ms/block attn stage directly;
   the only remaining kernel-shaped pp lever.
4. **Their "rest bucket" answer**: the agent maps our 37 ms ep rest to per-layer cross-card
   handshake (events + activation swaps + setDevice churn) — which is almost exactly the
   ep->layer delta (118.5->86.4 ms/blk). LAYER MODE ALREADY COLLECTED THIS WIN; the audit
   re-litigates a race we finished. What layer mode did NOT collect: items 1 and 3.
5. Skip with receipts: allreduce-ring adoption (their ring syncs 2x/ubatch; layer mode syncs 2x
   per TOKEN at the span boundary and needs nothing more) and cuBLASLt (their own-matmul is
   ~60-70 TFLOP/s; ours is 92 with e4m3).

Net pp plan for the product config (layer + fp8-flag), ranked: (A) attn pre-dequant+Q-reg+nstages
port [62 ms stage, biggest]; (B) chunk-512 layer-mode re-test [cheap config A/B]; (C) router
fusion [-10% of the 19.5 ms MoE]; (D) then re-measure vs their 4,039. Remaining honest gap to
close: 2,963->4,039 is +36%; A+B+C arithmetic covers the 62 ms attn stage and the block-overhead
share — sufficient on paper, unproven on hardware, which is the whole history of this file.
