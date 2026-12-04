---
id: W-20261204-01
date: 2026-12-04
status: standing
areas: [qwen38, serving, gpu]
rule: "Do not requantize the qwen38 FP8 attention/GDN projection planes to NVFP4 to buy decode bandwidth. Softmax amplifies error in q/k and the GDN recurrence accumulates it over 117k positions; the inkling NVFP4 precedent measured a different tensor class."
---

# No NVFP4 on the qwen38 attention/GDN planes

Isaak, 2026-12-04, on seeing it proposed as lever 6 of `reviews/20261204_qwen38-pp-tg-headroom.md`:
"NVFP4 for attention is likely to increase perplexity." The mechanism supports the call, so it is
recorded here rather than left as an open idea that the next agent re-derives.

The proposal was arithmetically attractive and is worth stating plainly so the rejection is not
mistaken for a missed opportunity: the FP8 planes are `fp8_gemv` = 4.7 of the 17.3 ms weight term
(27%), so halving their bytes is worth an estimated +12-20% greedy tg, and greedy tg is otherwise
near its DRAM wall.

Why it does not transfer from inkling:

- **Different tensor class.** The inkling gate that made NVFP4 look safe (`prefill_quality`, PPL
  −1.28%, KL 2.31e-2, 96.2% top-1) measured the **MoE `wgemm` / `xm` hop**: 128 experts with top-8
  routing, so any one expert's quantization error touches ~6% of tokens and averages out across the
  ensemble. qwen38's FP8 planes are `q/k/v/o` and `in_qkv/in_z/out_proj` — the residual-stream
  critical path, every token, no ensemble to hide in.
- **Softmax amplifies.** Error in `q` or `k` enters a 256-dim dot product and then exponentiates:
  attention weights scale as `exp(δ·‖q‖‖k‖/√d)`. A relative error that is inert in an MLP residual
  becomes a re-ranked attention distribution.
- **The GDN recurrence has a memory.** The gated delta-rule state is a running sum over positions;
  per-step quantization error compounds across 117k positions instead of averaging. This is the one
  place in the model where error accumulates rather than washes out.
- **Less redundancy per head.** head_dim 256 with only 4 KV heads and partial rotary (64 of 256 dims)
  leaves far less averaging per head than a 17,408-wide MLP plane.

The tg byte-reduction story does not depend on this lever. Ranked above it and accuracy-free:
GDN-split round reduction (D-20261203-02, ~1.08 ms/token), the `batch_gemv` n=1 geometry lag
(410 vs 556 GB/s measured, portfolio T1/T4), spec chain depth (Finding 7), and MMA verify attention
at depth (T-20261129-01).

**Reopen only on measurement, not on argument:** a real-model multi-slice gate (the inkling
`prefill_quality` recipe) run with the attention/GDN planes at NVFP4, showing PPL and mean KL inside
the inkling envelope *and* GDN state drift bounded at 117k. If someone wants the bandwidth, that gate
is the price; absent it, this stays out of the portfolio.
